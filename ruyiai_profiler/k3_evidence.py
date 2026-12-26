"""Known build IDs for checking historical sessions and the installed libraries."""
from .k3_layout import selected_layout


# Build identities only. No workload, timing, source or assembly is loaded.
_SPECIALIZED_SHA256 = {
    "panel32": "dec967de624b617c323256c64443b11ce85b1b7c2c700742eb54c0c647243abb",
    "wide64": "bc9d887ad4dcd9d5110d94aeb81abe38450b295e538a6764c43744378d0d3d1d",
}


def build_evidence(layout=None):
    return dict(specialized_sha256=_SPECIALIZED_SHA256[layout or selected_layout()],
                vendor_compiler_hash="34317ce63abf46c3fd76b201b3cae95352167e3d1053a04064ec41f1eb7aa532")
