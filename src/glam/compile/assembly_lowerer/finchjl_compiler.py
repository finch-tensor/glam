"""Extended FinchJLCompiler

We extend the FinchJLCompiler to support functionality needed by GLAM. The
additional features are:

    Follow Protocol: A read of a SparseByteMap level in a loop that also 
    steps through a SparseList level is emitted as A[follow(i)], so the 
    sparse list drives the loop and the bytemap is looked up at random 
    instead of being merged with it.

    Sizes as Values: A dimension of an argument may be read as a value, such
    as by size, and not only bound a loop, so it is passed to the kernel too.
"""

from __future__ import annotations

from finch import finch_notation as ntn
from finch.compile_jl import compiler as jl_compiler
from finch.compile_jl.compiler import FinchJLCompiler, FinchJLGenerator
from finch.symbolic import PostOrderDFS
from finch.tensor import (
    FiberTensorFType,
    SparseByteMapLevelFType,
    SparseListLevelFType,
)


def _level_at(access: ntn.Access, idx: ntn.Variable):
    """The level of the tensor access reads that idx indexes, or None."""
    tensor_type = access.tns.result_type
    if not isinstance(tensor_type, FiberTensorFType) or idx not in access.idxs:
        return None
    lvl = tensor_type.lvl_t
    # Python indices run from the outermost level inward.
    for _ in range(access.idxs.index(idx)):
        lvl = lvl.lvl_t
    return lvl


def _followed_reads(idx: ntn.Variable, body: ntn.NotationNode) -> list[ntn.Access]:
    """The SparseByteMap reads in body to follow along idx."""
    reads = [
        node
        for node in PostOrderDFS(body)
        if isinstance(node, ntn.Access) and isinstance(node.mode, ntn.Read)
    ]
    levels = [_level_at(read, idx) for read in reads]
    if not any(isinstance(lvl, SparseListLevelFType) for lvl in levels):
        return []
    return [
        read
        for read, lvl in zip(reads, levels, strict=True)
        if isinstance(lvl, SparseByteMapLevelFType)
    ]


class ExtendedFinchJLGenerator(FinchJLGenerator):
    """Julia generator that follows SparseByteMap reads along SparseList loops,
    and passes the dimensions the kernel reads as values."""

    def __init__(self):
        super().__init__()
        # id of each followed read, mapped to the index it follows.
        self.followed: dict[int, ntn.Variable] = {}

    def __call__(self, prgm):
        self.followed.clear()
        return super().__call__(prgm)

    def generate_julia(self, prgm, nestingLvl=0):
        match prgm:
            case ntn.Loop(idx, _, body):
                for read in _followed_reads(idx, body):
                    self.followed[id(read)] = idx
            case ntn.Variable():
                name = super().generate_julia(prgm, nestingLvl)
                if any(extent == name for extent, _, _ in self.extents):
                    self.used_extents.add(name)
                return name
            case ntn.Access(tns, _, idxs) if id(prgm) in self.followed:
                followed = self.followed[id(prgm)]
                idx_strs = [
                    f"Finch.follow({self.generate_julia(idx, nestingLvl)})"
                    if idx == followed
                    else self.generate_julia(idx, nestingLvl)
                    for idx in reversed(idxs)
                ]
                tns_str = self.generate_julia(tns, nestingLvl)
                return f"{tns_str}[{','.join(idx_strs)}]"
        return super().generate_julia(prgm, nestingLvl)


class ExtendedFinchJLCompiler(FinchJLCompiler):
    """FinchJLCompiler that generates Julia with ExtendedFinchJLGenerator."""

    def __call__(self, prgm: ntn.Module):
        original = jl_compiler.FinchJLGenerator
        jl_compiler.FinchJLGenerator = ExtendedFinchJLGenerator
        try:
            return super().__call__(prgm)
        finally:
            jl_compiler.FinchJLGenerator = original
