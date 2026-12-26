"""Prepare a private K3 profiler environment using the caller's SSH configuration."""
import argparse
import io
from pathlib import Path
import re
import shlex
import subprocess
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="SSH configuration alias for your K3")
    parser.add_argument("--directory", default="ruyi-k3-profiler",
                        help="new directory name under your board account's home")
    parser.add_argument("--cache", help="optional absolute board path containing the pinned downloads")
    parser.add_argument("--panel32", action="store_true",
                        help="add the verified panel32 kernel beside wide64 in a prepared workspace")
    parser.add_argument("--wide64-only", action="store_true",
                        help="prepare only the legacy wide64 benchmark (default: both builds)")
    args = parser.parse_args()
    if args.panel32 and (args.cache or args.wide64_only):
        parser.error("--panel32 uses existing dependencies; omit --cache and --wide64-only")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.host):
        parser.error("--host must be an SSH alias")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,75}", args.directory):
        parser.error("--directory must be a single directory name")
    assets = Path(__file__).with_name("k3_setup_assets")
    archive = io.BytesIO()
    files = ["install.py", "packages.json", "env.sh", "verify.py", "mm_only.py",
             "upstream.cpp", "wide64.S", "kmajor-pack.S", "tile_probe.hpp"]
    installer = 'python3 -u "$stage/install.py" '
    if args.panel32:
        installer = 'bash "$stage/install_panel32.sh" '
        files = ["install_panel32.sh", "panel32-worker.cpp", "panel32-pack.S", "panel32-micro.S"]
    elif not args.wide64_only:
        files += ["install_panel32.sh", "panel32-worker.cpp", "panel32-pack.S", "panel32-micro.S"]
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name in files:
            tar.add(assets / name, arcname=name, recursive=False)
    command = (
        'set -eu; umask 077; stage=$(mktemp -d); trap \'rm -rf -- "$stage"\' EXIT; '
        'tar -xzf - -C "$stage"; ' + installer
        + shlex.join([args.directory, *([args.cache] if args.cache else [])]))
    if not args.wide64_only and not args.panel32:
        command += '\nbash "$stage/install_panel32.sh" ' + shlex.quote(args.directory)
    code = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                           args.host, command], input=archive.getvalue()).returncode
    raise SystemExit(code)


if __name__ == "__main__":
    main()
