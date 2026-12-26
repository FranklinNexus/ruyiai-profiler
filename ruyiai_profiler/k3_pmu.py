"""Post-run Linux/riscv64 PMU check on the calling thread only.

Each event covers a separate piece of synthetic work, never the recorded
kernel or its workers. A zero reading is inconclusive.
"""
import errno
import os
import struct
import sys


# Linux uapi/linux/perf_event.h, PERF_TYPE_HARDWARE.
_EVENTS = {
    "cycles": 0,
    "instructions": 1,
    "cache_references": 2,
    "cache_misses": 3,
    "stalled_frontend": 7,
    "stalled_backend": 8,
}
_PERF_EVENT_OPEN = 241  # asm-generic/unistd.h on riscv64
_CLOEXEC = 1 << 3
_USER_ONLY = (1 << 5) | (1 << 6)  # exclude_kernel, exclude_hv
_TIMES = 1 | 2  # PERF_FORMAT_TOTAL_TIME_ENABLED and TOTAL_TIME_RUNNING
_ATTR = struct.Struct("=IIQ16xQQ16x")  # perf_event_attr, VER0 (64 bytes)
_READ = struct.Struct("=QQQ")


def _opener():
    import ctypes

    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    syscall.argtypes = [ctypes.c_long]

    def open_event(config):
        attr = ctypes.create_string_buffer(_ATTR.size)
        _ATTR.pack_into(attr, 0, 0, _ATTR.size, config, _TIMES, _USER_ONLY)
        # Enabled immediately. pid=0, cpu=-1, group_fd=-1, no inheritance.
        fd = syscall(_PERF_EVENT_OPEN, attr, 0, -1, -1, _CLOEXEC)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "perf_event_open")
        return fd

    return open_event


def _check(open_event, config):
    fd = open_event(config)
    try:
        # Fixed work per event. No retries or waiting for a positive reading.
        sum(range(4096))
        data = os.read(fd, _READ.size)
    finally:
        os.close(fd)
    if not data:
        return "not_running"
    if len(data) != _READ.size:
        return "unavailable"
    count, enabled, running = _READ.unpack(data)
    if not enabled or not running:
        return "not_running"
    if running > enabled:
        return "unavailable"
    return "counted" if count else "zero"


def probe():
    """Return only event statuses. Positive readings require scheduling time."""
    result = dict.fromkeys(_EVENTS, "unavailable")
    try:
        if (sys.platform != "linux" or sys.byteorder != "little"
                or struct.calcsize("P") != 8 or os.uname().machine != "riscv64"):
            return result
        open_event = _opener()
    except (AttributeError, ImportError, OSError):
        return result
    for name, config in _EVENTS.items():
        try:
            result[name] = _check(open_event, config)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EPERM):
                result[name] = "denied"
            elif exc.errno in (errno.EINVAL, errno.ENOENT, errno.ENODEV,
                               errno.ENOSYS, errno.EOPNOTSUPP):
                result[name] = "unsupported"
    return result
