"""Run the offline profiler with a temporary session on loopback."""
import argparse
from pathlib import Path
import sys
import tempfile


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or later is required.")
    from ruyiai_profiler import k3_live

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true", help="Only print the local URL")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="ruyiai-review-") as directory:
        return k3_live.serve("offline.invalid", None, Path(directory), k3_live.DEFAULT_VIEWER,
                             port=0, open_browser=not args.no_browser, offline=True)


if __name__ == "__main__":
    raise SystemExit(main())
