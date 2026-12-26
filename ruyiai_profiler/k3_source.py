"""Find local source for one verified CPU launch. Never execute or export it."""
import ast
from hashlib import sha256
from pathlib import Path
import re

from .k3.dispatch import FAMILY_SHA256, PANEL32_SHA256
from .k3_review import read_bounded

# Both shipped recipes check their output ELF. Only show the corresponding
# inputs if they still match this release. No path supplied by a client or IR.
_PANEL = {
    "panel32-worker.cpp": "f4003803d759145673d509f7568a46507e1dc80c462906dd99e4abb1c636df57",
    "panel32-pack.S": "b9ec1c2f1795eecdc19eff27aab04e410d88565acb39ee11085c765be3b83217",
    "panel32-micro.S": "20f468d9ed1d773b18eada4d1e6cb0c568e999c212189bc518dda9992b3b3d09",
}


def panel_files(digest):
    if digest not in (PANEL32_SHA256, FAMILY_SHA256):
        return []
    package = Path(__file__).resolve().parent
    assets = package / "board_setup/k3_setup_assets"
    if not assets.is_dir():
        assets = package.parent / "deploy/k3_setup_assets"
    files = []
    for name, expected in _PANEL.items():
        data = read_bounded(assets / name, 1 << 20).replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected:
            return []
        files.append(dict(name=name, text=data.decode("utf-8")))
    return files


class SourceIndex:
    """Only index individual .py files the user supplied for this session."""
    def __init__(self, paths=()):
        self.functions = {}
        for path in map(Path, paths):
            if path.suffix.lower() != ".py":
                raise ValueError("--source requires an individual .py file")
            data = read_bounded(path, 1 << 20)
            source = data.decode("utf-8-sig")
            digest = sha256(data).hexdigest()
            for fn in ast.walk(ast.parse(source)):
                if isinstance(fn, ast.FunctionDef):
                    self.functions.setdefault(fn.name, []).append((digest, path.name, source, fn.lineno))

    def lookup(self, recording, index):
        run = recording.manifest
        event = run["events"][index]
        result = dict(trace=run["files"]["trace.pftrace"], executed=event["executed_sha256"], files=[])
        if event["selected"] == "panel32":
            result.update(files=panel_files(event["executed_sha256"]), match="recipe")
            return result
        candidates = self.functions.get(event.get("kernel"), [])
        if not candidates:
            return result
        expected = event.get("kernel_source_sha256")
        if expected:
            candidates = [c for c in candidates if c[0] == expected]
        elif any(c[0] == run["script_sha256"] for c in candidates):
            candidates = [c for c in candidates if c[0] == run["script_sha256"]]
        else:
            # Legacy recordings: require a unique function definition location.
            # A match is still a local reference, never a verified revision.
            key = event.get("compile_id", event["compiled_object_sha256"])
            name = f"artifacts/{key}.ttir"
            if name not in run["files"]:
                return result
            ttir = recording.read(name).decode("utf-8")
            closing = re.findall(r"^  \} loc\((#loc\d*)\)\s*$", ttir, re.M)
            symbols = re.findall(r"^\s*tt\.func public @(\w+)\(", ttir, re.M)
            if len(closing) != 1 or symbols != [event["kernel"]]:
                return result
            lines = re.findall(rf'^{closing[0]} = loc\("[^\n"]+":(\d{{1,8}}):\d+\)', ttir, re.M)
            candidates = [c for c in candidates if lines == [str(c[3])]]
        if len(candidates) == 1:
            digest, label, source, line = candidates[0]
            confidence = "kernel" if expected else "script" if digest == run["script_sha256"] else "reference"
            result.update(files=[dict(name=label, text=source, line=line)], match=confidence)
        return result
