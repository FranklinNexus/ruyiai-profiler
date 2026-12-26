"""Create a private CPU backend overlay. Never edit or relink the installed wheel."""
from hashlib import sha256
import os
from pathlib import Path
import tempfile

DRIVER = "161365f5e1059a50d53567a4f40d5c68d47e2cd9c736168576a8ea9d6175dd7f"
COMPILER = "b2755594a7c194ae8c86a2b22a85db5cd26467d34b084b651253e3f8c1890c64"


def install(root):
    original = root / "runtime"
    driver = Path("triton/backends/triton_shared/driver.py")
    for extra in ("auto_cpu.py", "dispatch.py"):
        if os.path.lexists(original / driver.parent / extra):
            raise ValueError(f"Unexpected file in upstream backend: {extra}")
    for path, digest in [(driver, DRIVER), (driver.with_name("compiler.py"), COMPILER)]:
        if sha256((original / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unrecognized {path}; keep using the stock runtime")
    patched = patch_driver((original / driver).read_text())
    compile(patched, str(driver), "exec")
    with tempfile.TemporaryDirectory(dir=root) as stage:
        layer = Path(stage) / "layer"
        layer.mkdir()
        current = Path()
        for part in driver.parts:
            for source_path in (original / current).iterdir():
                if source_path.name not in (part, "__pycache__"):
                    (layer / current / source_path.name).symlink_to(source_path)
            current /= part
            if current != driver:
                (layer / current).mkdir()
        (layer / driver).write_text(patched)
        for filename in ("auto_cpu.py", "dispatch.py"):
            buf = (root / filename).read_bytes()
            compile(buf, filename, "exec")
            with (layer / driver.parent / filename).open("xb") as output:
                output.write(buf)
        version = sha256(b"".join((layer / driver.parent / name).read_bytes()
                                  for name in ("driver.py", "auto_cpu.py", "dispatch.py"))).hexdigest()
        dest = root / ("layer-" + version)
        if not dest.exists():
            layer.rename(dest)
        else:
            for file in ("driver.py", "auto_cpu.py", "dispatch.py"):
                rel = driver.parent / file
                if (dest / rel).read_bytes() != (layer / rel).read_bytes():
                    raise ValueError(f"Existing overlay differs: {file}")
        link = Path(stage) / "active"
        link.symlink_to(dest)
        os.replace(link, root / "active")
        print(dest.name)


def patch_driver(source):
    init = "        kernel_placeholder_name = \"KERNEL_NAME_PLACEHOLDER\""
    launch = "        self.launch(*args, **kwargs)"
    native = "        launch_fn = mod.launch"
    generate = "        launcher_src = _generate_launcher(constants, signature, kernel_placeholder_name)"
    if any(source.count(marker) != 1 for marker in (init, launch, native, generate)):
        raise ValueError("CPU driver structure changed")
    cache = "        self.launch = _launcher_signature_cache.get(launcher_key)"
    if source.count(cache) != 1:
        raise ValueError("CPU driver cache structure changed")
    source = source.replace(cache, """
        trace_grid = self._ruyi_observer.get() is not None and os.getenv("RUYI_CAPTURE_BLOCKS") == "1"
        launcher_key += (trace_grid, trace_grid and os.getenv("RUYI_CAPTURE_COUNTERS") == "1")
""" + cache).replace(generate, generate + """
        if trace_grid:
            from .auto_cpu import instrument_blocks
            launcher_src = instrument_blocks(launcher_src, kernel_placeholder_name)""")
    # Bind after exec_module, before both caches store the same native entry.
    return source.replace(native, """        from .auto_cpu import observed_launcher
        launch_fn = observed_launcher(mod.launch)""").replace(init, """        from .auto_cpu import Selection, observer, candidate_shape
        self._ruyi_observer = observer
        self._ruyi_shape = candidate_shape
        # This is only a negative filter. Positive decisions still require
        # the exact object bytes and complete runtime guards on every launch.
        self._ruyi_candidate = getattr(metadata, 'name', None) == 'matmul_kernel_aligned'
        self._ruyi_selection = Selection(metadata)
""" + init).replace(launch, """        if self._ruyi_observer.get() is None and (
                not self._ruyi_candidate or not self._ruyi_shape(args)):
            self.launch(*args, **kwargs)
        else:
            self._ruyi_selection(self.launch, args, kwargs, _get_openmp_num_threads())""")


if __name__ == "__main__":
    install(Path(__file__).resolve().parent)
