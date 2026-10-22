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
costs the least of the sizes of the tensors its index reads:

    1. a dense vector costs its extent, and a sparse one its stored entries,
    2. a matrix, in the orientation the order reads it, costs its rows on
       its first dimension, and on its second its columns when dense, or its
       stored entries per row when Dense(SparseList).

The reductions after the last written index short circuit, so they are free.

This is an approximation. Dense vectors cost their extent, which
overestimates the entries they let through, and a sparse row costs the
average row of its matrix.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transposes and counts
out of loops.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs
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
from ..core_analyze.push_pull_analysis import PushPullAnalysisPass
from ..core_normalize.scalar_expr_hoisting import INIT_ARG_ALIAS_PREFIX
from ..passes import Pass, GlamPassContext
from ..utils import (
    expression_accesses,
    is_dense_sparse_list,
    scalar_format,
    substitute,
)
from .loop_ordering import LOOP_ORDER

# The format of the counts the stored kernel returns.
COUNT_FORMAT = fiber_ftype((), np.int64(0))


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
        self.transposes: dict[Alias, Alias] = {}
        self.stored: dict[Alias, Access] = {}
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
        are a suffix of order, so they are skipped."""
        free_idxs = free_levels(order, self.statement.idxs)
        accesses = [
            a for a in dict.fromkeys(expression_accesses(self.statement.arg)) if a.idxs
        ]
        paid: list[Expression] = []
        for idx in order:
            if idx in free_idxs:
                break
            costs = [
                self._access_cost(access, idx, order, statements)
                for access in accesses
                if idx in access.idxs
            ]
            paid.append(_fold(ffuncs.min, costs))
        return _fold(ffuncs.mul, paid) if paid else Literal(1)

    def _access_cost(
        self,
        access: Access,
        idx: Index,
        order: tuple[Index, ...],
        statements: list[Node],
    ) -> Expression:
        """The size of the dimension of access idx reads, with access in the
        orientation order reads it."""
        fmt = self.formats[access.tns]
        if len(access.idxs) == 1:
            if level_names(fmt) == ("Dense",):
                return _call(size, access.tns, Literal(0))
            return self._stored(access.tns, statements)
        oriented, idxs = access.tns, access.idxs
        a, b = access.idxs
        if access.tns in self.transposes and order.index(b) < order.index(a):
            oriented, idxs = self.transposes[access.tns], (b, a)
        # TODO: We assume sparse x dense is not an option
        if idxs[0] == idx:
            return _call(size, oriented, Literal(0))
        if is_dense_sparse_list(fmt):
            rows = _call(ffuncs.max, _call(size, oriented, Literal(0)), Literal(1))
            return _call(ffuncs.truediv, self._stored(access.tns, statements), rows)
        return _call(size, oriented, Literal(1))

    def _stored(self, tns: Alias, statements: list[Node]) -> Access:
        """The stored entries of tns, counted into a fresh scalar once."""
        if tns not in self.stored:
            count = Alias(gensym(f"{tns.name}_stored"))
            self.formats[count] = COUNT_FORMAT
            statements.append(CustomKernelCall(count, Literal("stored"), (tns,)))
            self.stored[tns] = _scalar(count)
        return self.stored[tns]
