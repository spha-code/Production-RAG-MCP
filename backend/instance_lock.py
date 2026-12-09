# backend/instance_lock.py - one app instance per data folder
"""A cross-process lock around the data folder.

Chroma keeps an SQLite file and HNSW segment files in `chroma/`. Two
processes (say a stale dev server and a freshly started backend) can both
open and write them, which corrupts the index and makes every search fail
with "Error finding id". This lock makes the second instance stop at startup
with a clear message instead.

The lock is an OS file lock, not a marker file: the operating system releases
it when the process exits, even after a crash or a forced kill. A stale lock
therefore cannot block the next start, and `data/app.lock` may be left on disk.
"""
import os
import pathlib


class InstanceLock:
    """Exclusive lock on `<data>/app.lock`, held while the app is running."""

    def __init__(self, path: str | pathlib.Path):
        self.path = pathlib.Path(path)
        self._file = None

    def acquire(self) -> "InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # O_CREAT without O_TRUNC: never shorten a file another instance may be
        # locking, and don't truncate below the locked first byte.
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        f = os.fdopen(fd, "r+b")
        try:
            # Windows byte-range locks need a byte to exist before locking.
            if f.seek(0, os.SEEK_END) == 0:
                f.write(b"\0")
                f.flush()
            f.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            f.close()
            raise RuntimeError(
                f"Another app instance is already using {self.path}. "
                "Chroma and the SQLite store must be opened by one process only; "
                "stop the other backend/dev server and start this one again."
            ) from e

        # Only the lock holder writes the owner PID, for troubleshooting.
        owner = f"pid {os.getpid()}\n".encode()
        f.seek(0)
        f.write(owner)
        f.truncate(len(owner))
        f.flush()
        self._file = f
        return self

    def release(self) -> None:
        if self._file is None:
            return
        try:
            self._file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None
