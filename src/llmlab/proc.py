"""Run child processes that cannot outlive the lab process.

On Windows the child is put in a Job Object with KILL_ON_JOB_CLOSE, so if this process dies for any reason
the OS ends the whole child tree. On Linux the child gets PDEATHSIG. This removes the "orphaned trainer keeps
writing after a crash" failure mode instead of asking the user to confirm by hand.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_job = None


def _windows_job():
    global _job
    if _job is not None:
        return _job
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):  # JobObjectExtendedLimitInformation
        raise ctypes.WinError(ctypes.get_last_error())
    _job = (k32, job)
    return _job


def _assign(pid_handle) -> None:
    k32, job = _windows_job()
    import ctypes

    if not k32.AssignProcessToJobObject(job, pid_handle):
        raise ctypes.WinError(ctypes.get_last_error())


def _linux_pdeathsig():
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def run_logged(args: list[str], log_path: Path, cwd: Path | None = None, env: dict | None = None) -> int:
    """Run args with stdout+stderr appended to log_path; the child dies with this process. Returns the exit code."""
    full_env = {**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + subprocess.list2cmdline(args) + "\n")
        log.flush()
        kw: dict = {}
        if sys.platform.startswith("linux"):
            kw["preexec_fn"] = _linux_pdeathsig
        p = subprocess.Popen(args, cwd=cwd, env=full_env, stdout=log, stderr=subprocess.STDOUT, **kw)
        if os.name == "nt":
            try:
                _assign(int(p._handle))  # type: ignore[attr-defined]
            except OSError:
                p.kill()
                raise
        try:
            return p.wait()
        except BaseException:
            p.kill()
            p.wait()
            raise
