"""Exercise the exact two live-capture operator entry points, checking every output."""
import ctypes as ct
from pathlib import Path

import torch
from mm_only import load

mm = load()
import triton
from triton.backends.spine_triton.driver import CPUDriver

triton.runtime.driver.set_active(CPUDriver())
library = ct.CDLL(str(Path("our_v2/lib-wide64.so").resolve()))
kernel = library.our_mm_out
kernel.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 3
kernel.restype = ct.c_int
m, n, k = 512, 256, 2048
generator = torch.Generator().manual_seed(21)
a = torch.randint(-2, 3, (m,k), generator=generator).half()
b = torch.randint(-2, 3, (k,n), generator=generator).half()
expected = torch.mm(a.float(), b.float()).half()
out = torch.full((m,n), float('nan'), dtype=torch.float16)
mm.mm_out(a, b, out=out)
if not torch.equal(out, expected):
    raise RuntimeError("FlagGems b1 result differs from the reference")
out.fill_(float('nan'))
status = kernel(a.data_ptr(), b.data_ptr(), out.data_ptr(), m, k, n)
if status or not torch.equal(out, expected):
    raise RuntimeError(f"RuyiAI K3 Specialized result differs from reference (status {status})")
print(f"READY {Path.cwd()} | FlagGems b1 and RuyiAI K3 Specialized each verified {m*n} FP16 elements")
