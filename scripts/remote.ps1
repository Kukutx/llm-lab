# Run llm-lab on another Windows machine's WSL over PowerShell remoting, so heavy AI work (training, eval,
# LM Studio with a real GPU) runs there and this machine stays free.
#
#   scripts\remote.ps1 -Computer <host> doctor
#   scripts\remote.ps1 -Computer <host> -Detach -Name run004 run configs/experiments/x.toml
#   scripts\remote.ps1 -Computer <host> -Logs run004        # follow a detached job
#   scripts\remote.ps1 -Computer <host> -Sh 'nvidia-smi'    # any shell command in the lab folder
#
# Requirements on the remote side: WinRM reachable with your account, WSL with systemd, the lab cloned at
# ~/llm-lab with its .venv-train (see docs/remote-gpu.md). Commands travel base64-encoded, so quoting is safe.
# -Detach starts the job as a systemd user unit: it survives this session ending and stops only with
# `-Stop <name>`. Set defaults once with $env:LLMLAB_REMOTE (computer) and $env:LLMLAB_REMOTE_USER (WSL user).
[CmdletBinding(DefaultParameterSetName = 'Cli')]
param(
    [string]$Computer = $env:LLMLAB_REMOTE,
    [string]$Distro = 'Ubuntu',
    [string]$User = $(if ($env:LLMLAB_REMOTE_USER) { $env:LLMLAB_REMOTE_USER } else { 'dev' }),
    [string]$Dir = '~/llm-lab',
    [Parameter(ParameterSetName = 'Cli')][switch]$Detach,
    [Parameter(ParameterSetName = 'Cli')][string]$Name,
    [Parameter(ParameterSetName = 'Sh', Mandatory)][string]$Sh,
    [Parameter(ParameterSetName = 'Logs', Mandatory)][string]$Logs,
    [Parameter(ParameterSetName = 'Stop', Mandatory)][string]$Stop,
    [Parameter(ParameterSetName = 'Jobs', Mandatory)][switch]$Jobs,
    [Parameter(ParameterSetName = 'Cli', ValueFromRemainingArguments)][string[]]$CliArgs
)
$ErrorActionPreference = 'Stop'
if (-not $Computer) { throw 'Pass -Computer <host> or set $env:LLMLAB_REMOTE.' }

function Quote([string]$s) { "'" + ($s -replace "'", "'\''") + "'" }
function UnitName([string]$n) {
    if ($n -cnotmatch '^[a-z0-9][a-z0-9-]{0,40}\z') { throw "job name: lowercase letters, digits and hyphens: $n" }
    "llmlab-$n"
}

$prelude = "set -e; export XDG_RUNTIME_DIR=/run/user/`$(id -u) PYTHONUTF8=1 PATH=`$HOME/.local/bin:`$HOME/.lmstudio/bin:/usr/local/bin:/usr/bin:/bin:/usr/lib/wsl/lib; cd $Dir; "
switch ($PSCmdlet.ParameterSetName) {
    'Cli' {
        $cmd = '.venv-train/bin/python -m llmlab ' + (($CliArgs | ForEach-Object { Quote $_ }) -join ' ')
        if ($Detach) {
            if (-not $Name) { throw '-Detach needs -Name <job>' }
            $unit = UnitName $Name
            $log = "/tmp/$unit.log"
            $script = $prelude + "systemd-run --user --unit=$unit --collect --working-directory=`$PWD " +
                "-p StandardOutput=file:$log -p StandardError=file:$log -E PYTHONUTF8=1 -E PATH=`"`$PATH`" " +
                "`$PWD/.venv-train/bin/python -m llmlab " + (($CliArgs | ForEach-Object { Quote $_ }) -join ' ') +
                "; echo `"started $unit; logs: scripts\remote.ps1 -Logs $Name`""
        } else { $script = $prelude + $cmd }
    }
    'Sh' { $script = $prelude + $Sh }
    'Logs' { $u = UnitName $Logs; $script = "systemctl --user --no-pager status $u 2>/dev/null | head -3 || true; tail -n 40 /tmp/$u.log" }
    'Stop' { $u = UnitName $Stop; $script = "export XDG_RUNTIME_DIR=/run/user/`$(id -u); systemctl --user stop $u && echo stopped $u" }
    'Jobs' { $script = "export XDG_RUNTIME_DIR=/run/user/`$(id -u); systemctl --user list-units 'llmlab-*' --all --no-pager --no-legend" }
}

$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
$marker = '__LLMLAB_EXIT__='
$code = 1
Invoke-Command -ComputerName $Computer -ArgumentList $Distro, $User, $b64, $marker -ScriptBlock {
    param($distro, $user, $b64, $marker)
    $psi = New-Object Diagnostics.ProcessStartInfo 'wsl.exe', "-d $distro -u $user -- bash -lc `"echo $b64 | base64 -d | bash`""
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
    $p = [Diagnostics.Process]::Start($psi)
    $err = $p.StandardError.ReadToEndAsync()
    while ($null -ne ($line = $p.StandardOutput.ReadLine())) { $line -replace "`0", '' }
    $p.WaitForExit()
    ($err.Result -replace "`0", '').TrimEnd() -split "`r?`n" | Where-Object { $_ }
    "$marker$($p.ExitCode)"
} | ForEach-Object {
    $s = [string]$_
    if ($s.StartsWith($marker)) { $code = [int]$s.Substring($marker.Length) } else { $s }
}
exit $code
