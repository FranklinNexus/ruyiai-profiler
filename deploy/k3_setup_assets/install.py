"""Install a reproducible K3 board environment under the calling user's home."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request

ASSETS = Path(__file__).resolve().parent
PACKAGES = json.loads((ASSETS / "packages.json").read_text())
COMMIT = "b547a41ee162a3d83ac22c8459596c4f9acba5b6"


def download_url(name, expected):
    filename = Path(name).name
    if name == "flag-gems.tar.gz":
        return f"https://codeload.github.com/flagos-ai/FlagGems/tar.gz/{COMMIT}"
    if filename.endswith(".deb"):
        package, version, arch = urllib.parse.unquote(filename).rsplit("_", 2)
        output = subprocess.check_output(
            ["apt-get", "--print-uris", "download", f"{package}={version}"], text=True)
        urls = [shlex.split(line)[0] for line in output.splitlines() if line.startswith("'")]
        if len(urls) != 1:
            raise RuntimeError(f"Board apt source did not return the pinned package {filename}")
        return urls[0]
    if not filename.endswith("py3-none-any.whl"):
        return ("https://git.spacemit.com/api/v4/projects/33/packages/pypi/files/"
                + expected + "/" + urllib.parse.quote(filename))
    package, version = filename.split("-")[:2]
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30) as f:
        records = json.load(f)["urls"]
    return next(r["url"] for r in records if r["filename"] == filename and r["digests"]["sha256"] == expected)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(root, cache):
    downloads = root / "downloads"
    def acquire(item):
        name, expected = item
        target = downloads / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and digest(target) == expected:
            return target
        if cache and (cache / name).is_file():
            src = cache / name
            if digest(src) != expected:
                raise RuntimeError(f"Unexpected cache SHA256 for {name}")
            return src
        print(f"Downloading {name}", flush=True)
        temp = target.with_suffix(target.suffix + ".part")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                        "--connect-timeout", "20", "--max-time", "3600", "--output", str(temp),
                        download_url(name, expected)], check=True)
        if digest(temp) != expected:
            raise RuntimeError(f"Unexpected download SHA256 for {name}")
        temp.replace(target)
        return target

    with ThreadPoolExecutor(max_workers=3) as pool:
        files = list(pool.map(acquire, PACKAGES.items()))
    for name, source in zip(PACKAGES, files):
        if name.endswith(".deb"):
            destination = "py" if name.startswith("debs/") else "libs"
            subprocess.run(["dpkg-deb", "-x", str(source), destination], check=True)
        elif name.endswith(".whl"):
            subprocess.run(["unzip", "-oq", str(source), "-d", "site"], check=True)
        else:
            subprocess.run(["tar", "-xzf", str(source)], check=True)


def main():
    if platform.machine() != "riscv64":
        raise SystemExit("This capture environment needs a SpacemiT K3 board with Bianbu 4.0.1.")
    name = sys.argv[1]
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("Expected a new directory name")
    root = Path.home() / name
    if root.is_symlink():
        raise SystemExit(f"Use a fresh directory instead of this symlink: {root}")
    root.mkdir(mode=0o700, exist_ok=True)
    marker = root / ".ruyi-k3-setup-v1"
    if not marker.exists() and any(root.iterdir()):
        raise SystemExit(f"Use --directory to choose an empty directory; {root} already has files")
    marker.touch()
    os.chdir(root)
    lock = marker.open("r")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f"Preparing board workspace {root}", flush=True)
    for path in ("site", "our_v2", "py", "libs", "own/lib", "dumps"):
        Path(path).mkdir(parents=True, exist_ok=True)
    cache = Path(sys.argv[2]).resolve(strict=True) if len(sys.argv) > 2 else None
    if not (root / ".verified-dependencies-v1").exists():
        if shutil.disk_usage(root).free < (4 if cache else 5) * 1024**3:
            raise SystemExit("Allow at least 5 GiB free on the board for setup")
        print("Verifying pinned dependencies and extracting Python, Triton, Torch, FlagGems", flush=True)
        prepare(root, cache)
        (root / ".verified-dependencies-v1").touch()
    for filename in ("env.sh", "mm_only.py", "tile_probe.hpp", "verify.py"):
        shutil.copyfile(ASSETS / filename, root / filename)
    runtime = Path("own/lib/libspert.so.1")
    if not runtime.is_symlink():
        runtime.symlink_to("../../site/triton/backends/spine_triton/lib/libspert.so.0.6.3")
    backend = Path("site/triton/backends/spine_triton")
    for asm in ("kmajor-pack", "wide64"):
        subprocess.run(["gcc", "-fPIC", "-march=rv64gcv_zfh_zvfh_xsmtvdotii", "-c",
                        str(ASSETS / (asm + ".S")), "-o", f"our_v2/{asm}.o"], check=True)
    subprocess.run(["g++", "-O3", "-std=c++17", "-fPIC", "-march=rv64gcv_zfh_zvfh",
                    "-I" + str(backend / "include/SpineRuntime"), "-shared", "-DOUR_WIDE",
                    str(ASSETS / "upstream.cpp"), "our_v2/kmajor-pack.o", "our_v2/wide64.o",
                    "-L" + str(backend / "lib"), "-Wl,-rpath,$ORIGIN/../own/lib", "-Wl,-z,defs",
                    "-l:libspert.so.0.6.3", "-pthread", "-o", "our_v2/lib-wide64.so"], check=True)
    print("Running both GEMM implementations on the board (first call compiles b1)", flush=True)
    subprocess.run(["bash", "-c", ". ./env.sh && python3.13 -u verify.py"], check=True)


if __name__ == "__main__":
    main()
