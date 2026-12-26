"""SSH transport and workspace checks shared by K3 recording tools."""
import re
import shlex
import shutil

from .k3_layout import selected_layout


CHECK_WORKSPACE = """
set -eu
umask 077
if [ -z "$CAPTURE_DIR" ]; then
  count=0
  for entry in "$HOME"/ruyi-spacemit-b1.*; do
    if [ -r "$entry/env.sh" ] && [ -r "$entry/our_v2/lib-wide64.so" ]; then
      CAPTURE_DIR=$entry
      count=$((count+1))
    fi
  done
  if [ "$count" != 1 ]; then
    echo "Set the board environment directory: found $count prepared K3 environments under your home." >&2
    exit 2
  fi
fi
cd -- "$CAPTURE_DIR" || { echo "Board environment directory does not exist or is inaccessible." >&2; exit 2; }
for f in env.sh mm_only.py tile_probe.hpp our_v2/lib-wide64.so; do
  if [ ! -r "$f" ]; then echo "Missing $f in the prepared board environment." >&2; exit 2; fi
done
if [ ! -r "our_v2/lib-$RUYI_K3_LAYOUT.so" ]; then
  echo "Missing selected kernel: $RUYI_K3_LAYOUT. Run deploy/k3_board_setup.py --panel32 with the same --host and --directory." >&2; exit 2
fi
"""


def _environment(remote_dir):
    if remote_dir is not None and remote_dir != "":
        if any(ord(c) < 32 for c in remote_dir) or (not remote_dir.startswith("/") and
                not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", remote_dir)):
            raise ValueError("Set an absolute board directory or the name of a directory in your SSH home")
    return "CAPTURE_DIR=" + shlex.quote(remote_dir or "") + "\nexport RUYI_K3_LAYOUT=" + selected_layout() + "\n"


def ssh_command(host):
    if not isinstance(host, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._@-]{0,160}", host):
        raise ValueError("Enter an SSH host alias, hostname, or user@hostname")
    ssh = shutil.which("ssh")
    if not ssh:
        raise RuntimeError("Install the OpenSSH client to connect to K3")
    # K3 is commonly reached through a jump host. Allow time for both handshakes.
    return [ssh, "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=45",
            "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", host, "bash -s"]
