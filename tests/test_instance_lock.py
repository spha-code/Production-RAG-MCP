# tests/test_instance_lock.py
import pathlib
import subprocess
import sys

import pytest

from backend.instance_lock import InstanceLock

HOLDER = """
import sys

from backend.instance_lock import InstanceLock

lock = InstanceLock(sys.argv[1])
lock.acquire()
print("locked", flush=True)
sys.stdin.readline()
"""


def test_lock_can_be_released_and_reacquired(tmp_path):
    path = tmp_path / "data" / "app.lock"
    first = InstanceLock(path).acquire()
    assert path.exists()
    first.release()

    second = InstanceLock(path).acquire()
    second.release()


def test_second_instance_is_refused(tmp_path):
    path = tmp_path / "app.lock"
    held = InstanceLock(path).acquire()
    try:
        with pytest.raises(RuntimeError, match="already using"):
            InstanceLock(path).acquire()
    finally:
        held.release()

    # Once the holder is gone the next instance may start.
    InstanceLock(path).acquire().release()


def test_another_process_cannot_take_the_lock(tmp_path):
    root = pathlib.Path(__file__).resolve().parents[1]
    path = tmp_path / "app.lock"
    proc = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(path)],
        cwd=root,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "locked", proc.stderr.read()
        with pytest.raises(RuntimeError, match="already using"):
            InstanceLock(path).acquire()
    finally:
        if proc.poll() is None:
            try:
                proc.communicate("\n", timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()

    assert proc.returncode == 0
    InstanceLock(path).acquire().release()
