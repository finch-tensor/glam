"""Find the reductions whose loop order is picked at runtime, and the loop
orders each may run in.

A statement A[out] f= g(operands...) in a loop is a candidate when each
operand which reads an index is an access of distinct indices, or the
negation of one of a boolean when g is and, whose fill is either 1_S, the
identity of g, or 0_S, the annihilator of g which is the identity of f. The
operands with fill 1_S are merged by union and those with fill 0_S by
intersection.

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
    PointwiseCall,
    Einsum,
    Expression,
    Function,
    Index,
    Literal,
)
from ..passes import Pass, GlamPassContext
from ..utils import expression_idxs
from .loop_dependence_analysis import LoopDependenceAnalysisPass, LoopDependenceInfo

# Candidates with more loop orders than this, or more indices than are cheap
# to enumerate the orders of, are left to the static loop order.
MAX_VARIANTS = 24
MAX_INDICES = 5

# The metadata key naming the arguments whose transposes the caller provides,
# which are then the only tensors read through a transpose.
PUSH_PULL_TRANSPOSES = "push_pull_transposes"


def flatten_operands(call: PointwiseCall) -> tuple[Expression, ...]:
    """The args of call, with nested calls of the same op flattened, e.g.
    and(and(x, y), z) gives (x, y, z)."""
    return tuple(
        operand
        for arg in call.args
        for operand in (
            flatten_operands(arg)
            if isinstance(arg, PointwiseCall) and arg.op == call.op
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
        case PointwiseCall(Literal(op), args):
            fills = [operand_fill(arg, formats) for arg in args]
            return None if any(fill is None for fill in fills) else op(*fills)
        case _:
            return None


def _is_tensor(operand: Expression) -> bool:
    """Whether operand reads a tensor of several dimensions."""
    return isinstance(operand, Access) and len(operand.idxs) > 1


def _is_distinct_access(operand: Expression) -> bool:
    """Whether operand is an access of distinct indices."""
    return isinstance(operand, Access) and len(set(operand.idxs)) == len(operand.idxs)


def negated_access(
    operand: Expression, formats: Mapping[Alias, TensorFType]
) -> Access | None:
    """The access B[idxs] of a boolean B of distinct indices which operand,
    not B[idxs], negates, or None."""
    match operand:
        case PointwiseCall(Literal(op), (Access(tns, _) as access,)) if (
            op is ffuncs.logical_not
            and _is_distinct_access(access)
            and np_dtype(formats[tns].element_type) == np.bool_
        ):
            return access
    return None


def operand_groups(
    statement: Einsum, formats: Mapping[Alias, TensorFType]
) -> frozenset[Access] | None:
    """The operands of statement which read an index and have fill 1_S, or
    None unless each other operand which reads an index has fill 0_S. Each
    must be an access of distinct indices, or the negation of one of a
    boolean when g is and. 1_S is checked first, so an
    operand whose fill is both, as 0.0 for += of +, is merged by union. An
    overwrite has no f, so 0_S is only the annihilator of g."""
    f = statement.op.val
    g = statement.arg.op.val
    ones = []
    for operand in flatten_operands(statement.arg):
        if not expression_idxs(operand):
            continue
        if not _is_distinct_access(operand) and not (
            g is ffuncs.logical_and and negated_access(operand, formats)
        ):
            return None
        fill = operand_fill(operand, formats)
        if fill is None:
            return None
        if is_identity(g.ftype, fill):
            ones.append(operand)
        elif not (
            is_annihilator(g.ftype, fill)
            and (f is ffuncs.overwrite or is_identity(f.ftype, fill))
        ):
            return None
    return frozenset(ones)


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


def statement_orders(
    statement: Einsum,
    loop_dependent: Set[Alias],
    formats: Mapping[Alias, TensorFType],
    candidates: Set[str] | None = None,
) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...], frozenset[Access]] | None:
    """The tensors statement, a reduction in a loop reading the loop
    dependent aliases, reads in any orientation, the loop orders it may run
    in, the order its arg reads its indices in first, and its operands with
    fill 1_S, or None if it
    is not a candidate. Only tensors named by candidates are read through a
    transpose, unless it is None."""
    ones = operand_groups(statement, formats)
    if ones is None:
        return None
    nodes = tuple(
        dict.fromkeys((*expression_idxs(statement.arg), *statement.idxs))
    )
    if (
        len(set(statement.idxs)) != len(statement.idxs)
        or len(nodes) != len(expression_idxs(statement.arg))
        or len(nodes) > MAX_INDICES
    ):
        return None
    free, fixed = _tensors(statement, loop_dependent, candidates)
    orders = valid_orders(nodes, fixed)
    if not 1 < len(orders) <= MAX_VARIANTS:
        return None
    return free, orders, ones


def is_reduction_in_loop(statement: Any, loop_dependence: LoopDependenceInfo) -> bool:
    """Whether statement reduces a call in a loop."""
    return (
        isinstance(statement, Einsum)
        and statement.op.val is not ffuncs.overwrite
        and isinstance(statement.arg, PointwiseCall)
        and loop_dependence.loop_info.get_loop_for_stmt(statement) is not None
    )


def push_pull_orders(
    statement: Any,
    loop_dependence: LoopDependenceInfo,
    formats: Mapping[Alias, TensorFType],
    candidates: Set[str] | None = None,
) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...], frozenset[Access]] | None:
    """statement_orders of statement, or None if it is not a reduction in a
    loop."""
    if not is_reduction_in_loop(statement, loop_dependence):
        return None
    loop_dependent = loop_dependence.get_loop_dependent_args(statement)
    return statement_orders(statement, loop_dependent, formats, candidates)


@dataclass
class PushPullInfo:
    """The free tensors and loop orders of each candidate, and its operands
    with fill 1_S."""

    orders: dict[int, tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]]]
    ones: dict[int, frozenset[Access]]

    def get_orders(
        self, statement: Einsum
    ) -> tuple[tuple[Access, ...], tuple[tuple[Index, ...], ...]] | None:
        """The free tensors and loop orders of statement, if it is a
        candidate."""
        return self.orders.get(id(statement))

    def get_ones(self, statement: Einsum) -> frozenset[Access]:
        """The operands of statement with fill 1_S, merged by union. Its
        other operands have fill 0_S, and are merged by intersection."""
        return self.ones.get(id(statement), frozenset())


class PushPullAnalysisPass(Pass[Function]):
    """Pass that records the loop orders of each push-pull candidate."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        loop_dependence = context.get_result(LoopDependenceAnalysisPass)
        names = context.metadata.get(PUSH_PULL_TRANSPOSES)
        candidates = None if names is None else frozenset(names)
        orders = {}
        ones = {}
        for block in context.cfg.blocks.values():
            for statement in block.statements:
                found = push_pull_orders(
                    statement, loop_dependence, context.formats, candidates
                )
                if found is not None:
                    free, statement_orders, statement_ones = found
                    orders[id(statement)] = (free, statement_orders)
                    ones[id(statement)] = statement_ones
        context.set_result(self, PushPullInfo(orders, ones))
        return program
