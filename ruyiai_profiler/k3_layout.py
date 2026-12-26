"""Choose the build fingerprint for K3 environment checks."""
import os


def selected_layout():
    value = os.environ.get("RUYI_K3_LAYOUT", "panel32")
    if value not in ("wide64", "panel32"):
        raise ValueError("RUYI_K3_LAYOUT must be wide64 or panel32")
    return value
