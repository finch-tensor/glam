"""Find the reductions whose loop order is picked at runtime, and the loop
orders each may run in.

A statement A[out] f= g(operands...) in a loop is a candidate when g merges
its operands by intersection, each operand reads at most two indices, the
write has at most two indices, and a loop invariant matrix it reads can be
transposed. A Dense(SparseList) matrix is transposed by a custom kernel, and
a Dense(Dense) matrix by a copy.

A matrix is fixed when it is only visited in storage order: it is loop
dependent, cannot be transposed, or is the sparse matrix the statement
writes. The other matrices are free, as each is read either directly or
through its transpose. The statements have few indices, so every loop order
of their indices is tried, and those which visit a fixed matrix against its
storage order are rejected.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs, is_annihilator, is_dynamic, np_dtype

from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Function,
    Index,
    Literal,
)
from ...ir.formats import level_names
from ..passes import Pass, GlamPassContext
from ..utils import element_type, expression_idxs, is_dense_sparse_list
from .loop_dependence_analysis import LoopDependenceAnalysisPass, LoopDependenceInfo

# Candidates with more loop orders than this, or more indices than are cheap
# to enumerate the orders of, are left to the static loop order.
MAX_VARIANTS = 24
MAX_INDICES = 5


def flatten_operands(call: Call) -> tuple[Expression, ...]:
    """The args of call, with nested calls of the same op flattened, e.g.
    and(and(x, y), z) gives (x, y, z)."""
    return tuple(
        operand
        for arg in call.args
        for operand in (
            flatten_operands(arg)
            if isinstance(arg, Call) and arg.op == call.op
            else (arg,)
        )
    )


def operand_fill(operand: Expression, formats: Mapping[Alias, TensorFType]) -> Any:
    """The value of operand where the tensors it reads hold their fill, or
    None if a tensor it reads has a dynamic fill."""
    match operand:
        case Literal(val):
            return val
        case Access(tns, _):
            fill = formats[tns].fill_value
            return None if is_dynamic(fill) else fill.value
        case Call(Literal(op), args):
            fills = [operand_fill(arg, formats) for arg in args]
            return None if any(fill is None for fill in fills) else op(*fills)
        case _:
            return None


def is_intersection_operand(
    g: Any, operand: Expression, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether operand only contributes to g where it is not g's annihilator,
    so g merges it by intersection. A boolean operand is either its fill or
    the other boolean, so one of the two is the annihilator when g has a
    boolean annihilator."""
    types = {alias: fmt.element_type for alias, fmt in formats.items()}
    if np_dtype(element_type(operand, types)) == np.bool_:
        return is_annihilator(g.ftype, False) or is_annihilator(g.ftype, True)
    fill = operand_fill(operand, formats)
    return fill is not None and is_annihilator(g.ftype, fill)


def is_transposable(fmt: TensorFType) -> bool:
    """Whether a matrix of fmt has a transpose: by the transpose kernel for
    Dense(SparseList), and by a copy for Dense(Dense)."""
    return is_dense_sparse_list(fmt) or level_names(fmt) == ("Dense", "Dense")


def _is_matrix(operand: Expression) -> bool:
    return isinstance(operand, Access) and len(operand.idxs) == 2


def _has_valid_operands(
    statement: Einsum, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether g merges each operand by intersection, each operand reads at
    most two indices, and each matrix reads two distinct indices."""
    g = statement.arg.op.val
    for operand in flatten_operands(statement.arg):
        idxs = expression_idxs(operand)
        if not is_intersection_operand(g, operand, formats) or len(idxs) > 2:
            return False
        if len(idxs) == 2 and not (_is_matrix(operand) and idxs[0] != idxs[1]):
            return False
    return True


def _edges(
    statement: Einsum,
    loop_dependent: Set[Alias],
    formats: Mapping[Alias, TensorFType],
) -> tuple[tuple[Access, ...], tuple[tuple[Index, Index], ...]]:
    """The matrices of the free edges of statement, and the fixed edges, each
    from the outer to the inner index of its storage order."""
    free: list[Access] = []
    fixed: list[tuple[Index, Index]] = []
    for operand in flatten_operands(statement.arg):
        if not _is_matrix(operand):
            continue
        if operand.tns in loop_dependent or not is_transposable(formats[operand.tns]):
            fixed.append(operand.idxs)
        else:
            free.append(operand)
    write = formats[statement.tns]
    if len(statement.idxs) == 2 and any(n != "Dense" for n in level_names(write)):
        fixed.append(statement.idxs)
    return tuple(free), tuple(fixed)


def _respects(order: tuple[Index, ...], fixed: tuple[tuple[Index, Index], ...]) -> bool:
    """Whether order visits the outer index of each fixed edge first."""
    return all(order.index(a) < order.index(b) for a, b in fixed)


def valid_orders(
    nodes: tuple[Index, ...], fixed: tuple[tuple[Index, Index], ...]
) -> tuple[tuple[Index, ...], ...]:
    """The loop orders of nodes which visit each fixed edge in storage order,
    in the order of permutations of nodes."""
    return tuple(order for order in permutations(nodes) if _respects(order, fixed))


def push_pull_orders(
    statement: Any,
    loop_dependence: LoopDependenceInfo,
    formats: Mapping[Alias, TensorFType],
) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]] | None:
    """The matrices statement reads through either orientation and the loop
    orders it may run in, written indices first, or None if it is not a
    candidate."""
    if (
        not isinstance(statement, Einsum)
        or statement.op.val is ffuncs.overwrite
        or not isinstance(statement.arg, Call)
        or loop_dependence.loop_info.get_loop_for_stmt(statement) is None
        or not _has_valid_operands(statement, formats)
    ):
        return None
    nodes = tuple(
        dict.fromkeys((*statement.idxs, *expression_idxs(statement.arg)))
    )
    if (
        len(statement.idxs) > 2
        or len(set(statement.idxs)) != len(statement.idxs)
        or len(nodes) != len(expression_idxs(statement.arg))
        or len(nodes) > MAX_INDICES
    ):
        return None
    loop_dependent = loop_dependence.get_loop_dependent_args(statement)
    free, fixed = _edges(statement, loop_dependent, formats)
    orders = valid_orders(nodes, fixed)
    if not 1 < len(orders) <= MAX_VARIANTS:
        return None
    return free, orders


@dataclass
class PushPullInfo:
    """The free matrices and loop orders of each candidate."""

    orders: dict[int, tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]]]

    def get_orders(
        self, statement: Einsum
    ) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]] | None:
        """The free matrices and loop orders of statement, if it is a
        candidate."""
        return self.orders.get(id(statement))


class PushPullAnalysisPass(Pass[Function]):
    """Pass that records the loop orders of each push-pull candidate."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        orders = {}
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                found = push_pull_orders(statement, loop_dependence, context.formats)
                if found is not None:
                    orders[id(statement)] = found
        context.set_result(self, PushPullInfo(orders))
        return program
