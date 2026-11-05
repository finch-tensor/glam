"""Find the reductions whose loop order is picked at runtime, and the loop
orders each may run in.

A statement A[out] f= g(operands...) in a loop is a candidate when g merges
its operands by intersection, each operand which reads several indices is an
access of distinct indices, and it reads a loop invariant tensor of several
dimensions.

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


def _is_tensor(operand: Expression) -> bool:
    """Whether operand reads a tensor of several dimensions."""
    return isinstance(operand, Access) and len(operand.idxs) > 1


def _has_valid_operands(
    statement: Einsum, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether g merges each operand by intersection, and each operand which
    reads several indices is an access of distinct indices."""
    g = statement.arg.op.val
    for operand in flatten_operands(statement.arg):
        idxs = expression_idxs(operand)
        if not is_intersection_operand(g, operand, formats):
            return False
        if len(idxs) > 1 and not (_is_tensor(operand) and len(set(idxs)) == len(idxs)):
            return False
    return True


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
) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]] | None:
    """The tensors statement reads in any orientation and the loop orders it
    may run in, written indices first, or None if it is not a candidate.
    Only tensors named by candidates are read through a transpose, unless it
    is None."""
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
    return free, orders


@dataclass
class PushPullInfo:
    """The free tensors and loop orders of each candidate."""

    orders: dict[int, tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]]]

    def get_orders(
        self, statement: Einsum
    ) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]] | None:
        """The free tensors and loop orders of statement, if it is a
        candidate."""
        return self.orders.get(id(statement))


class PushPullAnalysisPass(Pass[Function]):
    """Pass that records the loop orders of each push-pull candidate."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        names = context.metadata.get(PUSH_PULL_TRANSPOSES)
        candidates = None if names is None else frozenset(names)
        orders = {}
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                found = push_pull_orders(
                    statement, loop_dependence, context.formats, candidates
                )
                if found is not None:
                    orders[id(statement)] = found
        context.set_result(self, PushPullInfo(orders))
        return program
