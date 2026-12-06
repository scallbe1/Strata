"""Read-only byte addressing for native Q8_0 Strata expert packs.

This is loader groundwork, not an executable split-engine model adapter.
It does not reconstruct GGUF, change quantization, or enable a packed launch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import BinaryIO

Q8_0 = 8
LAYERS = 48
EXPERTS = 512
HIDDEN = 2560
FF = 640
ROLES = ("gate", "up", "down")


def q8_matrix_bytes(width: int, rows: int) -> int:
    if width <= 0 or width % 32 or rows <= 0:
        raise ValueError("Q8_0 matrices require complete 32-value blocks")
    return width // 32 * 34 * rows


@dataclass(frozen=True)
class Q8ExpertLayout:
    offsets: tuple[int, ...]
    experts: int
    role_bytes: tuple[int, int, int]
    total_bytes: int

    @property
    def blob_bytes(self) -> int:
        return sum(self.role_bytes)

    def span(self, layer: int, expert: int, role: str) -> tuple[int, int]:
        if not 0 <= layer < len(self.offsets) or not 0 <= expert < self.experts:
            raise IndexError("expert layer or index out of range")
        if role not in ROLES:
            raise ValueError("unknown expert role")
        i = ROLES.index(role)
        return self.offsets[layer] + expert * self.blob_bytes + sum(self.role_bytes[:i]), self.role_bytes[i]

    def read_role(self, file: BinaryIO, layer: int, expert: int, role: str) -> bytes:
        offset, size = self.span(layer, expert, role)
        file.seek(offset)
        data = file.read(size)
        if len(data) != size:
            raise ValueError("truncated packed expert")
        return data


def _parse_layout(text: str, file_size: int, *, layers: int, experts: int,
                  hidden: int, ff: int) -> Q8ExpertLayout:
    lines = text.splitlines()
    if not lines or not re.match(r"^# strata native experts v[34]:", lines[0]):
        raise ValueError("expected native_experts.txt v3/v4; transformed or unknown packs are not supported")
    gate = q8_matrix_bytes(hidden, ff)
    down = q8_matrix_bytes(ff, hidden)
    role_bytes = (gate, gate, down)
    blob = sum(role_bytes)
    offsets = []
    for line in lines[1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split()
        # Legacy raw v3 Q8 packs store only the five geometry fields. The
        # gate/up/down offsets follow directly from the Q8 matrix dimensions.
        if len(cols) not in ((5, 8, 9) if lines[0].startswith("# strata native experts v3:") else (8, 9)):
            raise ValueError("invalid native expert row")
        layer, gu, dn, offset, size, *_ = map(int, cols[:8])
        if gu != Q8_0 or dn != Q8_0:
            raise ValueError("only untransformed Q8_0 experts are supported")
        if layer != len(offsets) or offset != layer * experts * blob or size != blob:
            raise ValueError("non-contiguous or incompatible Q8_0 expert layout")
        offsets.append(offset)
    total = layers * experts * blob
    if len(offsets) != layers or file_size != total:
        raise ValueError("packed expert count or file size does not match Qwen geometry")
    return Q8ExpertLayout(tuple(offsets), experts, role_bytes, total)


def inspect_q8_pack(pack_dir: str | Path) -> Q8ExpertLayout:
    """Validate the index and size without touching model bytes or allocating weights.

    The consumer must separately verify dense tensors and embedding sidecars.
    """
    root = Path(pack_dir)
    if (root / "hadamard.txt").exists():
        raise ValueError("rotated expert packs are unsupported")
    index = root / "native_experts.txt"
    if index.stat().st_size > 1024 * 1024:
        raise ValueError("unexpectedly large expert layout")
    return _parse_layout(index.read_text(encoding="utf-8"), (root / "experts.bin").stat().st_size,
                         layers=LAYERS, experts=EXPERTS, hidden=HIDDEN, ff=FF)
