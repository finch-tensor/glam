"""Find the reductions whose loop order is picked at runtime, and the loop
orders each may run in.

A statement A[out] f= g(operands...) in a loop is a candidate when g merges
its operands by intersection, as each fill annihilates g, or by union, as
each fill is the identity of g, each operand which reads several indices is
an access of distinct indices, and it reads a loop invariant tensor of
several dimensions.

A tensor of several dimensions is fixed when it is only visited in storage
order: it is loop dependent, is the tensor the statement writes, or is not
named by push_pull_transposes when the user gives it. The
other tensors are free, as each is read either directly or through a
transpose. The statements have few indices, so every
loop order of their indices is tried, and those which visit a fixed tensor
against its storage order are rejected.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np
from finch.algebra import (
    TensorFType,
    ffuncs,
    is_annihilator,
    is_dynamic,
    is_identity,
    np_dtype,
)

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
from ..passes import Pass, GlamPassContext
from ..utils import element_type, expression_idxs
from .loop_dependence_analysis import LoopDependenceAnalysisPass, LoopDependenceInfo

# Candidates with more loop orders than this, or more indices than are cheap
# to enumerate the orders of, are left to the static loop order.
MAX_VARIANTS = 24
MAX_INDICES = 5

# The metadata key naming the arguments whose transposes the caller provides,
# which are then the only tensors read through a transpose.
PUSH_PULL_TRANSPOSES = "push_pull_transposes"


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


def is_union_operand(
    g: Any, operand: Expression, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether operand holds the identity of g where the tensors it reads
    hold their fill, so g merges it by union."""
    fill = operand_fill(operand, formats)
    return fill is not None and is_identity(g.ftype, fill)


def _is_tensor(operand: Expression) -> bool:
    """Whether operand reads a tensor of several dimensions."""
    return isinstance(operand, Access) and len(operand.idxs) > 1


def _is_distinct_access(operand: Expression) -> bool:
    """Whether operand reads at most one index, or is an access of distinct
    indices."""
    idxs = expression_idxs(operand)
    return len(idxs) <= 1 or (_is_tensor(operand) and len(set(idxs)) == len(idxs))


def merge_op(statement: Einsum, formats: Mapping[Alias, TensorFType]) -> Any:
    """How the costs of the tensors which read an index combine: min when g
    merges every operand by intersection, max when by union, and
    None when neither, or an operand which reads several indices is not an
    access of distinct indices. Union is checked first, as every boolean
    operand counts as an intersection operand of or."""
    g = statement.arg.op.val
    operands = flatten_operands(statement.arg)
    if not all(_is_distinct_access(operand) for operand in operands):
        return None
    if all(is_union_operand(g, operand, formats) for operand in operands):
        return ffuncs.max
    if all(is_intersection_operand(g, operand, formats) for operand in operands):
        return ffuncs.min
    return None


def _tensors(
    statement: Einsum,
    loop_dependent: Set[Alias],
    candidates: Set[str] | None,
) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]]:
    """The free tensors of statement, and the indices of each fixed tensor in
    storage order. Only tensors named by candidates are free, unless it is
    None."""
    free: list[Access] = []
    fixed: list[tuple[Index, ...]] = []
    for operand in flatten_operands(statement.arg):
        if not _is_tensor(operand):
            continue
        if operand.tns in loop_dependent or (
            candidates is not None and operand.tns.name not in candidates
        ):
            fixed.append(operand.idxs)
        else:
            free.append(operand)
    fixed.append(statement.idxs)
    return tuple(free), tuple(fixed)


def _respects(order: tuple[Index, ...], fixed: tuple[tuple[Index, ...], ...]) -> bool:
    """Whether order visits the indices of each fixed tensor in storage
    order."""
    for idxs in fixed:
        positions = [order.index(idx) for idx in idxs]
        if positions != sorted(positions):
            return False
    return True


def valid_orders(
    nodes: tuple[Index, ...], fixed: tuple[tuple[Index, ...], ...]
) -> tuple[tuple[Index, ...], ...]:
    """The loop orders of nodes which visit the indices of each fixed tensor
    in storage order, in the order of permutations of nodes."""
    return tuple(order for order in permutations(nodes) if _respects(order, fixed))


def push_pull_orders(
    statement: Any,
    loop_dependence: LoopDependenceInfo,
    formats: Mapping[Alias, TensorFType],
    candidates: Set[str] | None = None,
) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...], Any] | None:
    """The tensors statement reads in any orientation, the loop orders it
    may run in, written indices first, and how the costs of the tensors
    which read an index combine, or None if it is not a candidate. Only
    tensors named by candidates are read through a transpose, unless it is
    None."""
    if (
        not isinstance(statement, Einsum)
        or statement.op.val is ffuncs.overwrite
        or not isinstance(statement.arg, Call)
        or loop_dependence.loop_info.get_loop_for_stmt(statement) is None
    ):
        return None
    merge = merge_op(statement, formats)
    if merge is None:
        return None
    nodes = tuple(
        dict.fromkeys((*statement.idxs, *expression_idxs(statement.arg)))
    )
    if (
        len(set(statement.idxs)) != len(statement.idxs)
        or len(nodes) != len(expression_idxs(statement.arg))
        or len(nodes) > MAX_INDICES
    ):
        return None
    loop_dependent = loop_dependence.get_loop_dependent_args(statement)
    free, fixed = _tensors(statement, loop_dependent, candidates)
    orders = valid_orders(nodes, fixed)
    if not 1 < len(orders) <= MAX_VARIANTS:
        return None
    return free, orders, merge


@dataclass
class PushPullInfo:
    """The free tensors and loop orders of each candidate, and how the costs
    of the tensors which read an index combine."""

    orders: dict[int, tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]]]
    merges: dict[int, Any]

    def get_orders(
        self, statement: Einsum
    ) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]] | None:
        """The free tensors and loop orders of statement, if it is a
        candidate."""
        return self.orders.get(id(statement))

    def get_merge(self, statement: Einsum) -> Any:
        """min if statement merges its operands by intersection, and max if
        by union."""
        return self.merges.get(id(statement))


class PushPullAnalysisPass(Pass[Function]):
    """Pass that records the loop orders of each push-pull candidate."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        names = context.metadata.get(PUSH_PULL_TRANSPOSES)
        candidates = None if names is None else frozenset(names)
        orders = {}
        merges = {}
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                found = push_pull_orders(
                    statement, loop_dependence, context.formats, candidates
                )
                if found is not None:
                    free, statement_orders, merge = found
                    orders[id(statement)] = (free, statement_orders)
                    merges[id(statement)] = merge
        context.set_result(self, PushPullInfo(orders, merges))
        return program
