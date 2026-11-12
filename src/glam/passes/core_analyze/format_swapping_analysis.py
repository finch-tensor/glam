"""Find the tensors FormatSwapping keeps in whichever of their formats suits
their density, and the loops in which it does.

A tensor X declared with the formats fmt1 | fmt2 is swapped in a loop L when

    1. X is a vector or a matrix, and its two formats have the same fill,
       one dense, Dense or Dense(Dense), while the other is the same around
       an innermost SparseList or SparseByteMap, e.g. SparseList or
       Dense(SparseByteMap),
    2. L is an innermost loop writing X: its body writes X, directly or in
       branches, and no loop nested in it does,
    3. every write of X in L is an Einsum, which writes all of X, so the
       write itself can move X into the other format, and L creates X
       nowhere,
    4. X is defined before L, is not a tensor of L when L is a fixpoint
       loop, and L returns nowhere, so X is copied back after L.
"""

from __future__ import annotations

from collections.abc import Mapping

from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Alias,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Node,
    Return,
    While,
)
from ...ir.formats import level_names
from ..passes import GlamPassContext, Pass
from ..utils import nested_statements
from .liveness_analysis import get_definitions_in_stmt

SPARSE_LEVELS = ("SparseList", "SparseByteMap")

# The dimensions of the tensors which are swapped: vectors and matrices.
SWAPPED_NDIMS = (1, 2)

# The tensors swapped in each loop, by the id of the loop, with their dense
# and sparse formats.
Swaps = dict[int, list[tuple[Alias, FiberTensorFType, FiberTensorFType]]]


def dense_and_sparse(
    fmts: tuple[FiberTensorFType, ...],
) -> tuple[FiberTensorFType, FiberTensorFType] | None:
    """The dense and sparse formats of fmts when they are the formats of a
    vector or matrix of the same fill, one all Dense and the other Dense
    around an innermost SparseList or SparseByteMap, and None otherwise."""
    if len(fmts) != 2 or fmts[0].fill_value != fmts[1].fill_value:
        return None
    ndim = fmts[0].ndim
    if ndim not in SWAPPED_NDIMS:
        return None
    by_levels = {level_names(fmt): fmt for fmt in fmts}
    outer = ("Dense",) * (ndim - 1)
    dense = by_levels.get((*outer, "Dense"))
    sparse = [by_levels.get((*outer, level)) for level in SPARSE_LEVELS]
    sparse = [fmt for fmt in sparse if fmt is not None]
    if dense is None or not sparse:
        return None
    return dense, sparse[0]


def _loop_writes(bodies: tuple[Node, ...]) -> set[Alias]:
    """The aliases written in the loops nested in bodies."""
    return {
        alias
        for statement in nested_statements(bodies)
        if isinstance(statement, (While, FixpointLoop))
        for inner in nested_statements(statement.bodies)
        for alias in get_definitions_in_stmt(inner)
    }


def _swappable(tns: Alias, loop: While | FixpointLoop, defined: set[Alias]) -> bool:
    """Whether tns may be swapped in loop, given the aliases defined before it."""
    statements = nested_statements(loop.bodies)
    writes = [s for s in statements if tns in get_definitions_in_stmt(s)]
    if not writes or tns not in defined or tns in _loop_writes(loop.bodies):
        return False
    if isinstance(loop, FixpointLoop) and tns in loop.tnss:
        return False
    if any(isinstance(s, Return) for s in statements):
        return False
    return all(isinstance(s, Einsum) and not s.is_store for s in writes)


class FormatSwappingAnalysisPass(Pass[Function]):
    """Pass that finds the loops in which tensors of several formats are
    swapped between them."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.candidates: Mapping[Alias, tuple[FiberTensorFType, FiberTensorFType]] = {
            tns: pair
            for tns, fmts in context.alternate_formats.items()
            if (pair := dense_and_sparse(fmts)) is not None
        }
        self.swaps: Swaps = {}
        self._visit(program.body.bodies, set(program.args))
        context.set_result(self, self.swaps)
        return program

    def _visit(self, bodies: tuple[Node, ...], defined: set[Alias]) -> None:
        """Record the swaps of the loops in bodies, where defined holds the
        aliases defined before bodies. Adds the aliases bodies define."""
        for statement in bodies:
            match statement:
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                    swapped = [
                        (tns, *pair)
                        for tns, pair in self.candidates.items()
                        if _swappable(tns, statement, defined)
                    ]
                    if swapped:
                        self.swaps[id(statement)] = swapped
                    self._visit(loop_bodies, set(defined))
                case IfElse(_, if_bodies, else_bodies):
                    self._visit(if_bodies, set(defined))
                    self._visit(else_bodies, set(defined))
            for inner in nested_statements((statement,)):
                defined |= get_definitions_in_stmt(inner)
