"""Choose the loop order of a reduction in a loop at runtime.

A statement A[out] f= g(operands...) in a loop, where g merges its operands
by intersection and each reads at most two indices, may read

    1. a loop invariant matrix and loop dependent vectors, as BFS does,
    2. several loop invariant matrices and vectors, or
    3. those and loop dependent matrices too.

A loop invariant matrix with a transpose may be read in either orientation,
so the cheapest loop order may differ on each iteration. PushPullAnalysisPass
finds the loop orders which visit each matrix that is only read in storage
order in that order. This pass then

    1. computes the cost of each of those loop orders, and
    2. dispatches to the variant of the statement in the cheapest one, which
       reads the transpose of each matrix visited against its storage
       order.

The cost of a loop order is the product of the cost of its levels. A level
costs the fewest entries any filter on its index lets through:

    1. a vector over the index, which costs its stored entries when the
       vector is sparse and nonzero only where it stores entries, and its
       extent otherwise,
    2. a matrix from an index of a level above, which costs the entries of
       the rows the filters of that level let through, over the cost of that
       level, so the two levels cost those entries together.

The reductions after the last written index short circuit, so they are free.

This is an approximation. Dense filters cost their extent, which
overestimates the entries they let through, and matrices which are only read
in storage order do not filter.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transposes and degree
counts out of loops.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs, is_annihilator, np_dtype
from finch.compile import size
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Call,
    CustomKernelCall,
    Einsum,
    Expression,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
)
from ...ir.formats import fiber_ftype, level_names
from ..core_analyze.push_pull_analysis import (
    PushPullAnalysisPass,
    flatten_operands,
    operand_fill,
)
from ..core_normalize.scalar_expr_hoisting import INIT_ARG_ALIAS_PREFIX
from ..passes import Pass, GlamPassContext
from ..utils import (
    element_type,
    expression_accesses,
    expression_idxs,
    is_dense_sparse_list,
    scalar_format,
    substitute,
)
from .loop_ordering import LOOP_ORDER

# The format of the counts the custom kernels return.
COUNT_FORMAT = fiber_ftype((), np.int64(0))
OUT_DEGREE_FORMAT = fiber_ftype(("Dense",), np.int64(0))


def _define_extent(
    source: Alias, k: int, formats: dict[Alias, TensorFType]
) -> tuple[Einsum, Access]:
    """Define a scalar as the extent of dimension k of source."""
    extent = Call(Literal(size), (source, Literal(k)))
    alias = Alias(gensym(INIT_ARG_ALIAS_PREFIX))
    formats[alias] = scalar_format(extent, formats)
    return Einsum(Literal(ffuncs.overwrite), alias, (), extent), Access(alias, ())


def _with_loop_order(statement: Einsum, order: tuple[Index, ...]) -> Einsum:
    metadata = (
        *((key, val) for key, val in statement.metadata if key != LOOP_ORDER),
        (LOOP_ORDER, order),
    )
    return replace(statement, metadata=metadata)


def transpose(
    matrix: Access, formats: dict[Alias, TensorFType]
) -> tuple[tuple[Node, ...], Alias]:
    """The statements which create a transpose of the tensor matrix reads, and
    the transpose. A Dense(SparseList) matrix is transposed by a custom
    kernel, and any other by a copy. The format of the transpose is added to
    formats."""
    source = matrix.tns
    fresh = Alias(gensym(f"{source.name}_T"))
    formats[fresh] = formats[source]
    if is_dense_sparse_list(formats[source]):
        return (CustomKernelCall(fresh, Literal("transpose"), (source,)),), fresh
    idx0, idx1 = matrix.idxs
    rows, rows_extent = _define_extent(source, 1, formats)
    cols, cols_extent = _define_extent(source, 0, formats)
    copy = Einsum(Literal(ffuncs.overwrite), fresh, (idx1, idx0), matrix)
    return (rows, cols, Allocation(fresh, (rows_extent, cols_extent)), copy), fresh


def einsum_variant_for_order(
    statement: Einsum,
    order: tuple[Index, ...],
    transposes: Mapping[Alias, Alias],
) -> Einsum:
    """statement in the loop order order, reading the transpose of each
    matrix of transposes which order visits against its storage order."""
    arg = statement.arg
    for matrix in expression_accesses(statement.arg):
        if matrix.tns not in transposes:
            continue
        a, b = matrix.idxs
        if order.index(b) < order.index(a):
            arg = substitute(arg, matrix, Access(transposes[matrix.tns], (b, a)))
    return _with_loop_order(replace(statement, arg=arg), order)


def free_levels(order: tuple[Index, ...], writes: tuple[Index, ...]) -> set[Index]:
    """The reductions visited in order which short circuit: those after the
    last written index."""
    written = [k for k, idx in enumerate(order) if idx in writes]
    start = written[-1] + 1 if written else 0
    return set(order[start:])


def _scalar(alias: Alias) -> Access:
    return Access(alias, ())


def _call(op: Any, *args: Expression) -> Call:
    return Call(Literal(op), args)


def _fold(op: Any, args: list[Expression]) -> Expression:
    """args combined left to right by op."""
    folded = args[0]
    for arg in args[1:]:
        folded = _call(op, folded, arg)
    return folded


class InsertPushPullTraversal(Pass[Function]):
    """Pass that picks the loop order of reductions in loops at runtime."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.push_pull = context.get_result(PushPullAnalysisPass)
        self.formats = context.formats
        self.changed = False
        bodies = self._rewrite(program.body.bodies)
        if not self.changed:
            return program
        program = replace(program, body=Body(bodies))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While(_, loop_bodies):
                    rewritten = self._rewrite(loop_bodies)
                    statements.append(replace(statement, bodies=rewritten))
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies),
                            else_bodies=self._rewrite(else_bodies),
                        )
                    )
                case Einsum() if self.push_pull.get_orders(statement):
                    self.changed = True
                    self._insert_push_pull(statement, statements)
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _insert_push_pull(self, statement: Einsum, statements: list[Node]) -> None:
        free, orders = self.push_pull.get_orders(statement)
        self.statement = statement
        self.g = statement.arg.op.val
        operands = flatten_operands(statement.arg)
        self.filters = {
            idx: [op for op in operands if expression_idxs(op) == (idx,)]
            for idx in expression_idxs(statement.arg)
        }
        self.filter_costs: dict[Expression, Expression] = {}
        self.fan_outs: dict[tuple[Alias, Index], Expression] = {}
        self.transposes: dict[Alias, Alias] = {}
        self.degrees: dict[Alias, Alias] = {}
        self.free = free
        for matrix in free:
            if matrix.tns not in self.transposes:
                created, self.transposes[matrix.tns] = transpose(matrix, self.formats)
                statements.extend(created)
        costs = [self._order_cost(order, statements) for order in orders]
        flags = self._cheapest_flags(costs, statements)
        statements.extend(self._dispatch(orders, flags))

    def _dispatch(
        self, orders: tuple[tuple[Index, ...], ...], flags: list[Alias]
    ) -> tuple[Node, ...]:
        """The variant of the statement in the first of orders whose flag is
        set, and in the last of orders if none is."""
        variants = [
            einsum_variant_for_order(self.statement, order, self.transposes)
            for order in orders
        ]
        dispatch: tuple[Node, ...] = (variants[-1],)
        for variant, flag in reversed(list(zip(variants, flags))):
            dispatch = (IfElse(_scalar(flag), (variant,), dispatch),)
        return dispatch

    def _cheapest_flags(
        self, costs: list[Expression], statements: list[Node]
    ) -> list[Alias]:
        """Flags of whether each cost but the last is the least, the first of
        any ties. The last is taken when no other is."""
        aliases = []
        for cost in costs:
            alias = Alias(gensym("push_pull_cost"))
            self.formats[alias] = scalar_format(cost, self.formats)
            statements.append(Einsum(Literal(ffuncs.overwrite), alias, (), cost))
            aliases.append(alias)
        cheapest = []
        for p, alias in enumerate(aliases[:-1]):
            wins = [
                _call(ffuncs.le if q > p else ffuncs.lt, _scalar(alias), _scalar(other))
                for q, other in enumerate(aliases)
                if q != p
            ]
            condition = _fold(ffuncs.logical_and, wins)
            flag = Alias(gensym("push_pull_condition"))
            self.formats[flag] = scalar_format(condition, self.formats)
            statements.append(Einsum(Literal(ffuncs.overwrite), flag, (), condition))
            cheapest.append(flag)
        return cheapest

    def _order_cost(
        self, order: tuple[Index, ...], statements: list[Node]
    ) -> Expression:
        """The product of the costs of the levels of order. The free levels
        are a suffix of order, so no level below reads their cost."""
        free_idxs = free_levels(order, self.statement.idxs)
        level_costs: dict[Index, Expression] = {}
        for k, idx in enumerate(order):
            if idx in free_idxs:
                break
            filters = [self._filter_cost(op, statements) for op in self.filters[idx]]
            for matrix in self.free:
                if idx not in matrix.idxs:
                    continue
                (other,) = (i for i in matrix.idxs if i != idx)
                if other in order[:k]:
                    fan_out = self._fan_out(matrix, other, statements)
                    if fan_out is not None:
                        level = _call(ffuncs.max, level_costs[other], Literal(1))
                        filters.append(_call(ffuncs.truediv, fan_out, level))
            if not filters:
                filters = [self._extent(idx)]
            level_costs[idx] = _fold(ffuncs.min, filters)
        paid = list(level_costs.values())
        return _fold(ffuncs.mul, paid) if paid else Literal(1)

    def _extent(self, idx: Index) -> Expression:
        """The extent of idx, read from the first tensor of the statement
        accessed with it."""
        access = next(
            a for a in expression_accesses(self.statement.arg) if idx in a.idxs
        )
        return _call(size, access.tns, Literal(access.idxs.index(idx)))

    def _filter_cost(self, operand: Expression, statements: list[Node]) -> Expression:
        """The entries operand, a vector over one index, lets through: the
        stored entries of the vector it reads if that vector is sparse and
        operand is nonzero only there, and the extent of the vector
        otherwise."""
        if operand in self.filter_costs:
            return self.filter_costs[operand]
        (idx,) = expression_idxs(operand)
        vectors = [a for a in expression_accesses(operand) if a.idxs]
        fill = operand_fill(operand, self.formats)
        through_stored = fill is not None and is_annihilator(self.g.ftype, fill)
        cost: Expression = self._extent(idx)
        if len(vectors) == 1:
            (vector,) = vectors
            dense = level_names(self.formats[vector.tns]) == ("Dense",)
            if through_stored and not dense:
                cost = self._stored(vector.tns, statements)
            else:
                cost = _call(size, vector.tns, Literal(0))
        self.filter_costs[operand] = cost
        return cost

    def _stored(self, tns: Alias, statements: list[Node]) -> Access:
        """The stored entries of tns, counted into a fresh scalar."""
        count = Alias(gensym(f"{tns.name}_stored"))
        self.formats[count] = COUNT_FORMAT
        statements.append(CustomKernelCall(count, Literal("stored"), (tns,)))
        return _scalar(count)

    def _fan_out(
        self, matrix: Access, above: Index, statements: list[Node]
    ) -> Expression | None:
        """The entries of the rows of matrix, oriented with above outermost,
        which the filters on above let through, or None for a dense matrix,
        whose rows hold every entry."""
        if not is_dense_sparse_list(self.formats[matrix.tns]):
            return None
        key = (matrix.tns, above)
        if key in self.fan_outs:
            return self.fan_outs[key]
        oriented = matrix.tns
        if matrix.idxs[0] != above:
            oriented = self.transposes[matrix.tns]
        filters = self.filters[above]
        if not filters:
            fan_out = self._stored(oriented, statements)
        else:
            degrees = self._degrees(oriented, statements)
            fan_out = self._degree_sum(degrees, above, filters, statements)
        self.fan_outs[key] = fan_out
        return fan_out

    def _degrees(self, matrix: Alias, statements: list[Node]) -> Alias:
        """The out degrees of matrix, computed by a custom kernel."""
        if matrix not in self.degrees:
            degrees = Alias(gensym(f"{matrix.name}_degree"))
            self.formats[degrees] = OUT_DEGREE_FORMAT
            call = CustomKernelCall(degrees, Literal("out_degree"), (matrix,))
            statements.append(call)
            self.degrees[matrix] = degrees
        return self.degrees[matrix]

    def _degree_sum(
        self,
        degrees: Alias,
        idx: Index,
        filters: list[Expression],
        statements: list[Node],
    ) -> Access:
        """Sum the degrees of the rows idx visits where every filter on idx is
        nonzero into a fresh scalar."""
        types = {alias: fmt.element_type for alias, fmt in self.formats.items()}
        conditions: list[Expression] = []
        for operand in filters:
            zero = np_dtype(element_type(operand, types)).type(0).item()
            conditions.append(_call(ffuncs.ne, operand, Literal(zero)))
        total = Alias(gensym("push_pull_fan_out"))
        self.formats[total] = COUNT_FORMAT
        degree = Access(degrees, (idx,))
        condition = _fold(ffuncs.logical_and, conditions)
        visited = _call(ffuncs.where, condition, degree, Literal(0))
        statements.append(Einsum(Literal(ffuncs.add), total, (), visited))
        return _scalar(total)
