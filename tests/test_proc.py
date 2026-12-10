from __future__ import annotations

import subprocess
import sys
import textwrap
import time


def test_child_dies_with_parent(tmp_path):
    """V6 audit C07: after the parent was killed, the trainer kept running and writing. Here it must not."""
    marker = tmp_path / "child-wrote"
    started = tmp_path / "child-started"
    child = f"import time, pathlib; pathlib.Path({str(started)!r}).touch(); time.sleep(6); pathlib.Path({str(marker)!r}).touch()"
    parent = textwrap.dedent(f"""
        import sys
        from pathlib import Path
        from llmlab.proc import run_logged
        run_logged([sys.executable, "-c", {child!r}], Path({str(tmp_path / 'log.txt')!r}))
    """)
    p = subprocess.Popen([sys.executable, "-c", parent])
    deadline = time.time() + 30
    while not started.exists() and time.time() < deadline:
        time.sleep(0.1)
    assert started.exists(), "child never started"
    p.kill()
    p.wait(10)
    time.sleep(8)
    assert not marker.exists(), "child outlived its parent"


def test_exit_code_and_log(tmp_path):
    from llmlab.proc import run_logged

    log = tmp_path / "log.txt"
    code = run_logged([sys.executable, "-c", "print('hello'); raise SystemExit(3)"], log)
    assert code == 3
    assert "hello" in log.read_text(encoding="utf-8")
