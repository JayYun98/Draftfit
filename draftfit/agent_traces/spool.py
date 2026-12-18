"""Private atomic storage for bounded producer payloads."""

import fcntl
import hashlib
import json
import os
import stat
import tempfile
from pathlib import Path

MAX_BATCH = 8 * 1024 * 1024


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("output must be an owned, private directory (chmod 700)")
    return path


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".pending-", delete=False
    ) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def encode(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def required_env(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"set {name}")
    return value


def publish_capture(directory, ident, data):
    """Enforce the shared per-directory limits before committing one OTLP batch."""
    if len(data) > MAX_BATCH:
        raise ValueError("The captured OTLP batch exceeds 8 MiB.")
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(dir_fd, fcntl.LOCK_EX)
        size = len(data)
        for count, path in enumerate(directory.glob("*.json"), 1):
            size += path.stat().st_size
            if count >= 10000 or size > 1 << 30:
                raise ValueError("Capture directory is full.")
        atomic_write(directory / (ident + ".json"), data)
    finally:
        os.close(dir_fd)
