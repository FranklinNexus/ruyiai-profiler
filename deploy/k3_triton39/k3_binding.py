"""Private, stable identity for comparing two separate runs of a board command."""
import hashlib
import hmac
import json
import os
from pathlib import Path
import stat


def _secret(path):
    # The board account owns this secret. Never export it with a recording.
    if not os.path.lexists(path):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "wb") as fh:
                fh.write(os.urandom(32))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as fh:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or info.st_size != 32):
            raise ValueError("Unsafe or incomplete private pairing key")
        data = fh.read(33)
        if len(data) != 32:
            raise ValueError("Incomplete private pairing key")
        return data


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def binding(argv):
    root = Path(__file__).resolve().parent
    return _binding(root, argv, _secret(root / ".command-pairing.key"))


def _binding(root, argv, key):
    # JSON retains argument boundaries, empty strings, ordering and non-ASCII.
    script = Path(argv[0]).resolve(strict=True)
    inputs = ["ruyi.command.v1", str(Path.cwd()), str(script), list(argv)]
    command = json.dumps(inputs, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    backend = root / "active/triton/backends/triton_shared"
    result = {"command_hmac": hmac.new(key, command, hashlib.sha256).hexdigest(),
              "driver_sha256": _digest(backend / "driver.py"),
              "adapter_sha256": _digest(backend / "auto_cpu.py"),
              "compiler_sha256": _digest(backend / "compiler.py")}
    base = root.parent / "ruyi-k3-profiler"
    parts = {name: result[name] for name in result if name.endswith("_sha256")}
    for path in (root / "ruyi-cpu.sh", root / "probe.json", base / "env.sh",
                 backend / "dispatch.py", Path(__file__)):
        parts[path.name] = _digest(path)
    for path in (root / "lib-panels.so", base / "our_v2/lib-panel32.so"):
        parts[path.name] = _digest(path) if path.is_file() else None
    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode("ascii")
    result["runtime_sha256"] = hashlib.sha256(encoded).hexdigest()
    return result
