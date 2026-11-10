"""Extended FinchJLCompiler

We extend the FinchJLCompiler to support functionality needed by GLAM. The
additional features are:

    Follow Protocol: A read of a SparseByteMap level in a loop that also 
    steps through a SparseList level is emitted as A[follow(i)], so the 
    sparse list drives the loop and the bytemap is looked up at random 
    instead of being merged with it.

    Positions as Indices: A tensor may be written at a position, such as by
    an index assignment, and not only at loop indices. Positions are 0-based,
    so each is shifted to Julia's 1-based indices as identity(position + 1),
    since Finch.jl reads a bare position + 1 as an offset of the tensor.

    Indices as Values: A loop index read as a value, such as the index
    argmin= writes, is shifted back to 0-based as (i - 1).

    GLAM Operators: Operators GLAM adds, such as xorshift64, are Julia
    functions of backend/kernels, loaded into Main before the kernels that
    call them are compiled there.
"""

from __future__ import annotations

from functools import partial

from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.compile_jl import compiler as jl_compiler
from finch.compile_jl.compiler import FinchJLCompiler, FinchJLGenerator
from finch.symbolic import PostOrderDFS, PostWalk, Rewrite
from finch.tensor import (
    FiberTensorFType,
    SparseByteMapLevelFType,
    SparseListLevelFType,
)

from ...backend.runtime import load_julia_kernels
from ...ir.notation_nodes import Let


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


def _index_value(
    arg: ntn.NotationExpression, loop_idxs: set[ntn.Variable]
) -> ntn.NotationExpression:
    """arg as a value, shifted to 0-based if it is a loop index."""
    if arg not in loop_idxs:
        return arg
    return ntn.Call(ntn.Literal(ffuncs.sub), (arg, ntn.Literal(1)))


def _shift_index_value(
    loop_idxs: set[ntn.Variable], node: ntn.NotationNode
) -> ntn.NotationNode | None:
    match node:
        case ntn.Call(op, args) if any(arg in loop_idxs for arg in args):
            return ntn.Call(op, tuple(_index_value(arg, loop_idxs) for arg in args))
        case ntn.Increment(lhs, rhs) if rhs in loop_idxs:
            return ntn.Increment(lhs, _index_value(rhs, loop_idxs))
    return None


def _shift_index_values(prgm: ntn.NotationNode) -> ntn.NotationNode:
    """prgm with each loop index read as a value shifted to 0-based."""
    loop_idxs = {node.idx for node in PostOrderDFS(prgm) if isinstance(node, ntn.Loop)}
    return Rewrite(PostWalk(partial(_shift_index_value, loop_idxs)))(prgm)


class ExtendedFinchJLGenerator(FinchJLGenerator):
    """Julia generator that follows SparseByteMap reads along SparseList loops,
    and writes tensors at positions."""

    def __init__(self):
        super().__init__()
        # id of each followed read, mapped to the index it follows.
        self.followed: dict[int, ntn.Variable] = {}
        # The indices bound by loops, which Julia already numbers from 1.
        self.loop_idxs: set[ntn.Variable] = set()

    def __call__(self, prgm):
        self.followed.clear()
        self.loop_idxs.clear()
        return super().__call__(_shift_index_values(prgm))

    def generate_julia(self, prgm, nestingLvl=0):
        match prgm:
            case ntn.Loop(idx, _, body):
                self.loop_idxs.add(idx)
                for read in _followed_reads(idx, body):
                    self.followed[id(read)] = idx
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
            case ntn.Access(tns, ntn.Update(), idxs) if any(
                idx not in self.loop_idxs for idx in idxs
            ):
                idx_strs = [
                    self.generate_julia(idx, nestingLvl)
                    if idx in self.loop_idxs
                    else f"identity({self.generate_julia(idx, nestingLvl)} + 1)"
                    for idx in reversed(idxs)
                ]
                tns_str = self.generate_julia(tns, nestingLvl)
                return f"{tns_str}[{','.join(idx_strs)}]"
            case Let(var, val, body):
                tab_str = "    " * nestingLvl
                var_str = self.generate_julia(var, nestingLvl)
                val_str = self.generate_julia(val, nestingLvl)
                body_str = self.generate_julia(body, nestingLvl + 1)
                return f"{tab_str}let {var_str} = {val_str}\n{body_str}\n{tab_str}end"
        return super().generate_julia(prgm, nestingLvl)


class ExtendedFinchJLCompiler(FinchJLCompiler):
    """FinchJLCompiler that generates Julia with ExtendedFinchJLGenerator."""

    def __call__(self, prgm: ntn.Module):
        load_julia_kernels()
        original = jl_compiler.FinchJLGenerator
        jl_compiler.FinchJLGenerator = ExtendedFinchJLGenerator
        try:
            return super().__call__(prgm)
        finally:
            jl_compiler.FinchJLGenerator = original
