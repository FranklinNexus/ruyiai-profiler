"""Text-only phase probes for the reviewed K3 fp16 matmul lowering.

Each program (output tile) reports [1, 2, 3, 4, 5] per explicit K step, then
[6, 7]. With the K loop folded away, the sequence is [1, 2, 4, 6, 7] and
the A/B intervals include their own scratch allocations. Carry, if present,
includes allocation, accumulation, cleanup and loop control. Writeback includes
conversion, stores and final frees. The caller supplies C void ruyi_phase(int32_t).
"""

from hashlib import sha256
import re


# Hash the complete reviewed LLVM module, keeping SSA, control flow, types,
# strides, tile sizes and all instructions. Only the launch geometry and K
# limit vary within a template. Re-audit the CFG before adding any lowering.
_TILES = {
    "4e2d26fee131c66a0cbbaf668b5a0d45165cae35d45dcf011481b962099bdd56": (64, 128, 512),
    "a4cbb326d29525fb50424b82cc5527b348f0f422ab9fdda18c83a74613a1796f": (64, 256, 512),
}
# The single-step variants have no K test to normalize. Their reduction
# width is fixed in the conversion bounds and all the dot loops.
_SINGLE_TILES = {
    "caff8619a9ea9d1d7ed09439a7069fa685d70b32dc73e6ad1ec29a6c011f237f": (64, 64, 256),
    "bd12e81039b043748b2fe2b095e16e9d7a9a777aa47d91cb8734fee24e45a201": (64, 64, 512),
    "2e0d6f4859164cf554c71f4123986b58de28d7528e0f733cd30205ed473f0182": (64, 64, 128),
}


def _geometry(code):
    text = "\n".join(code)
    sizes = re.findall(r"(?m) = (?:sdiv|srem|icmp slt) i32 %\d+, ([1-9][0-9]*)$", text)
    rows = re.findall(r" = sub i32 ([1-9][0-9]*), %", text)
    if len(sizes) not in (2, 3) or len(rows) != 1 or any(len(x) > 10 for x in sizes + rows):
        raise ValueError("unsupported static grid or K limit")
    group, remainder = map(int, sizes[:2])
    if group != remainder or group % 8:
        raise ValueError("inconsistent grid or K limit")

    template = re.sub(r"(?m)( = (?:sdiv|srem) i32 %\d+, | = icmp slt i32 %\d+, )[1-9][0-9]*$",
                      r"\g<1>SIZE", text)
    template = re.sub(r" = sub i32 [1-9][0-9]*, %", " = sub i32 M, %", template)
    folded = len(sizes) == 2
    tile = (_SINGLE_TILES if folded else _TILES).get(sha256(template.encode()).hexdigest())
    if tile is None:
        raise ValueError("unreviewed matmul_kernel_aligned fp16 LLVM structure")
    limit = tile[2] if folded else int(sizes[2])
    if limit % tile[2]:
        raise ValueError("K limit is not a whole number of tiles")
    # In this aligned lowering, num_pid_in_group = 8 * num_pid_n.
    # Both div and rem use that constant. The sub uses num_pid_m.
    # The caller must still check these *full-tile* extents against the
    # recorded dimensions and one-dimensional launch grid.
    m_tiles, n_tiles = int(rows[0]), group // 8
    shape = [m_tiles * tile[0], n_tiles * tile[1], limit]
    if max(*shape, m_tiles * n_tiles) >= 2**31:
        raise ValueError("tile geometry exceeds signed i32")
    return tile, shape, limit // tile[2], folded


def instrument(llir: str) -> tuple[str, dict]:
    """Return marked IR and 1-based original source sites, or reject unknown IR."""
    if not isinstance(llir, str) or "\x00" in llir or "ruyi_phase" in llir:
        raise ValueError("expected uninstrumented LLVM text")
    lines = llir.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in llir else "\n"
    source = [(i, s) for i, line in enumerate(lines) if (s := line.partition(";")[0].strip())]
    code = [s for _, s in source]
    tile, shape, steps, folded = _geometry(code)

    def find(token, start=0):
        return next(i for i in range(start, len(code)) if token in code[i])

    def call(phase):
        return f"  call void @ruyi_phase(i32 {phase}){newline}"

    def split_exit(preheader, name, phase):
        # The destination is itself a loop header. Split only the preceding
        # loop's exit edge, retaining the destination's unmarked backedge.
        prev = code[preheader].split("%")[1]
        branch = find("br i1 ", preheader)
        header = code[branch].rsplit("%", 1)[1]
        pos = code.index(header + ":")
        phi = code[pos + 1]
        incoming = f"[ 0, %{prev} ]"
        if incoming not in phi:
            raise ValueError("unexpected entry to " + name)
        split = "ruyi." + name
        lines[source[branch][0]] = "  " + code[branch].rsplit("%", 1)[0] + "%" + split + newline
        lines[source[pos + 1][0]] = "  " + phi.replace(incoming, f"[ 0, %{split} ]") + newline
        lines[source[pos][0]] = (
            f"{split}:{newline}" + call(phase) + f"  br label %{header}{newline}{newline}{header}:{newline}"
        )
        return pos

    if folded:
        # The two copies have separate allocation blocks. The first float
        # alloca before launch indexing belongs to the accumulator, not A.
        allocation = "call ptr @malloc(" if tile[2] == 512 else "alloca float,"
        copy_a = find(allocation, find(" = sdiv i32 "))
        copy_b = find(allocation, copy_a + 1)
        dot = split_exit(find("br label %", copy_b), "dot", 4)
        writeback = find(" = sext i32 ", dot)
        anchors = {1: copy_a, 2: copy_b, 4: dot, 6: writeback}
        split_phase = 4
    else:
        copy_a = find("br label %", find(" = icmp slt i32 "))
        copy_b = split_exit(copy_a, "copy_b", 2)
        # The earlier memcpy before the K loop initializes a separate buffer.
        prepare = find("call void @llvm.memcpy.", copy_b)
        dot = find("br label %", prepare)
        carry = find("call ptr @malloc(", dot)
        writeback = find(" = sext i32 ", find(" = add nsw i32 ", carry))
        anchors = {1: copy_a, 2: copy_b, 3: prepare, 4: dot, 5: carry, 6: writeback}
        split_phase = 2

    for phase, pos in (*anchors.items(), (7, code.index("ret void"))):
        if phase != split_phase:
            idx = source[pos][0]
            lines[idx] = call(phase) + lines[idx]
    kernel = source[find("define void @matmul_kernel_aligned(")][0]
    lines[kernel] = f"declare void @ruyi_phase(i32){newline}{newline}" + lines[kernel]
    names = ("copy_a", "copy_b", "prepare", "dot", "carry", "writeback")
    sites = {names[phase-1]: source[pos][0] + 1 for phase, pos in anchors.items()}
    return "".join(lines), {"k_steps": steps, "tile_mnk": list(tile), "shape_mnk": shape, "sites": sites}
