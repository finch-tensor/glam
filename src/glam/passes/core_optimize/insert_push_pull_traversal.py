"""Choose the loop order of a reduction in a loop at runtime.

A statement A[out] f= g(operands...) in a loop, whose operands have fill 1_S
or 0_S of the semiring of f and g, may read

    1. a loop invariant tensor and loop dependent vectors, as BFS does,
    2. several loop invariant tensors and vectors, or
    3. those and loop dependent tensors too.

A loop invariant tensor with a transpose may be read in any orientation, so
the cheapest loop order may differ on each iteration. PushPullAnalysisPass
finds the loop orders which visit each tensor that is only read in storage
order in that order. This pass then

    1. computes the cost of each of those loop orders, and
    2. dispatches to the variant of the statement in the cheapest one, which
       reads each free tensor through the transpose whose storage order is
       the order it visits the indices of the tensor in.

The cost of a loop order is the product of the costs of its levels. A level
costs the least of the sum of the costs of the levels of the tensors with
fill 1_S which read its index, at most the extent of the index, and the costs
of those with fill 0_S, and at least 1. With each tensor in the orientation
the order reads it, its level of the index costs

    1. the extent of the level when it is dense, or
    2. the positions the level stores, over the positions the level above it
       stores, when it is sparse: the entries it stores per position above.

This is an approximation. Dense vectors cost their extent, which
overestimates the entries they let through.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transposes and counts
out of loops.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from finch.algebra import TensorFType, ffuncs
from finch.compile import size
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Call,
    CustomConstructor,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
)
from ...ir.formats import level_names
from ..core_analyze.push_pull_analysis import PushPullAnalysisPass
from ..core_normalize.normalize_push_pull_operands import PUSH_PULL_OPERAND
from ..core_analyze.verify_custom_constructors import STORED_FORMAT
from ..passes import Pass, GlamPassContext
from ..utils import (
    expression_accesses,
    make_transpose,
    nested_statements,
    reduced_idxs,
    scalar_format,
    substitute,
)
from .loop_ordering import LOOP_ORDER

# The perm of the axes of a tensor and the tensor it reads, by its source.
Transposes = Mapping[tuple[Alias, tuple[int, ...]], Alias]


def _with_loop_order(statement: Einsum, order: tuple[Index, ...]) -> Einsum:
    metadata = (
        *((key, val) for key, val in statement.metadata if key != LOOP_ORDER),
        (LOOP_ORDER, order),
    )
    return replace(statement, metadata=metadata)


def oriented_perm(access: Access, order: tuple[Index, ...]) -> tuple[int, ...]:
    """The perm of the axes of the tensor access reads whose storage order is
    the order order visits its indices in: axis d of the transpose is axis
    perm[d] of the tensor."""
    positions = [order.index(idx) for idx in access.idxs]
    return tuple(sorted(range(len(positions)), key=positions.__getitem__))


def _is_identity(perm: tuple[int, ...]) -> bool:
    return perm == tuple(range(len(perm)))


def transpose(
    source: Alias, perm: tuple[int, ...], formats: dict[Alias, TensorFType]
) -> tuple[CustomConstructor, Alias]:
    """The statement which creates the transpose of source by perm, and the
    transpose. The format of the transpose is added to formats, e.g.

        G_T = transpose(G, 1, 0)
    """
    fresh = Alias(gensym(f"{source.name}_T"))
    formats[fresh] = formats[source]
    return make_transpose(fresh, source, perm), fresh


def oriented(
    access: Access, order: tuple[Index, ...], transposes: Transposes
) -> Access:
    """access read through the transpose of transposes which order visits in
    storage order, or access if there is none, e.g. G[i, j] in the order
    (j, i) is

        G_T[j, i]
    """
    perm = oriented_perm(access, order)
    if (access.tns, perm) not in transposes:
        return access
    return Access(transposes[access.tns, perm], tuple(access.idxs[a] for a in perm))


def einsum_variant_for_order(
    statement: Einsum, order: tuple[Index, ...], transposes: Transposes
) -> Einsum:
    """statement in the loop order order, reading each tensor of transposes
    which order visits against its storage order through its transpose, e.g.
    the BFS frontier update in the order (j, i) is

        frontier[j] or= frontier[i] and G_T[j, i] and not visited[j]

    with LOOP_ORDER (j, i) in its metadata."""
    arg = statement.arg
    for access in expression_accesses(statement.arg):
        arg = substitute(arg, access, oriented(access, order, transposes))
    return _with_loop_order(replace(statement, arg=arg), order)


def reduces_innermost(order: tuple[Index, ...], reduced: tuple[Index, ...]) -> bool:
    """Whether the innermost indices of order are the reduced indices."""
    return set(order[len(order) - len(reduced) :]) == set(reduced)


def reduced_innermost_first(
    statement: Einsum, orders: tuple[tuple[Index, ...], ...]
) -> tuple[tuple[Index, ...], ...]:
    """orders, those whose innermost indices are the indices statement
    reduces first. Ties of cost pick the first order, so of loop orders of
    equal cost one which reduces innermost runs, e.g. for the BFS frontier
    update, which reduces i, (j, i) before (i, j)."""
    reduced = reduced_idxs(statement)
    innermost = [order for order in orders if reduces_innermost(order, reduced)]
    rest = [order for order in orders if not reduces_innermost(order, reduced)]
    return (*innermost, *rest)


def _scalar(alias: Alias) -> Access:
    return Access(alias, ())


def stored_count(
    tns: Alias, level: int, formats: dict[Alias, TensorFType]
) -> tuple[CustomConstructor, Access]:
    """The statement which counts the positions level of tns stores per
    position of the level above it into a fresh scalar, and the scalar. Its
    format is added to formats, e.g.

        G_stored = stored(G, 1)
    """
    count = Alias(gensym(f"{tns.name}_stored"))
    formats[count] = STORED_FORMAT
    call = CustomConstructor(count, Literal("stored"), (tns, Literal(level)))
    return call, _scalar(count)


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
        self.hoisted = {
            statement.tns
            for statement in nested_statements(program.body.bodies)
            if isinstance(statement, Einsum)
            and statement.get_metadata(PUSH_PULL_OPERAND)
        }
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
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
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
        """Append to statements the transposes, costs and flags statement
        needs, then its dispatch, e.g. for the BFS frontier update

            G_T = transpose(G, 1, 0)
            frontier_stored = stored(frontier, 0)
            G_T_stored = stored(G_T, 1)
            G_stored = stored(G, 1)
            push_pull_cost_0[] = max(min(size(unvisited, 0), size(G_T, 0)), 1)
                * max(min(frontier_stored[], G_T_stored[]), 1)
            push_pull_cost_1[] = max(min(frontier_stored[], size(G, 0)), 1)
                * max(min(size(unvisited, 0), G_stored[]), 1)
            push_pull_condition[] = push_pull_cost_0[] <= push_pull_cost_1[]
            if push_pull_condition[]
                frontier[j] or= frontier[i] and G_T[j, i] and unvisited[j]
            else
                frontier[j] or= frontier[i] and G[i, j] and unvisited[j]
            end

        where unvisited[j] = not visited[j] is hoisted by
        NormalizePushPullOperands.
        """
        free, orders = self.push_pull.get_orders(statement)
        orders = reduced_innermost_first(statement, orders)
        self.statement = statement
        self.ones = self.push_pull.get_ones(statement)
        self.transposes: dict[tuple[Alias, tuple[int, ...]], Alias] = {}
        self.stored: dict[tuple[Alias, int], Access] = {}
        for order in orders:
            for access in free:
                perm = oriented_perm(access, order)
                if _is_identity(perm) or (access.tns, perm) in self.transposes:
                    continue
                created, fresh = transpose(access.tns, perm, self.formats)
                statements.append(created)
                self.transposes[access.tns, perm] = fresh
        costs = [self._order_cost(order, statements) for order in orders]
        flags = self._cheapest_flags(costs, statements)
        statements.extend(self._dispatch(orders, flags))

    def _dispatch(
        self, orders: tuple[tuple[Index, ...], ...], flags: list[Alias]
    ) -> tuple[Node, ...]:
        """The variant of the statement in the first of orders whose flag is
        set, and in the last of orders if none is, e.g. for three orders

            if flag_0[]
                variant_0
            else
                if flag_1[]
                    variant_1
                else
                    variant_2
                end
            end
        """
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
        any ties, which reduces innermost. The last is taken when no other
        is. Appends to statements,
        e.g. for three costs

            push_pull_cost_0[] = cost_0
            push_pull_cost_1[] = cost_1
            push_pull_cost_2[] = cost_2
            flag_0[] = push_pull_cost_0[] <= push_pull_cost_1[]
                and push_pull_cost_0[] <= push_pull_cost_2[]
            flag_1[] = push_pull_cost_1[] < push_pull_cost_0[]
                and push_pull_cost_1[] <= push_pull_cost_2[]
        """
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
        """The product of the costs of the levels of order, each the least of
        the sum of the costs of its tensors with fill 1_S, at most the extent
        of the index, and the costs of those with fill 0_S, e.g. for the BFS
        frontier update in the order (i, j)

            max(min(frontier_stored[], size(G, 0)), 1)
                * max(min(size(unvisited, 0), G_stored[]), 1)
        """
        accesses = [
            a for a in dict.fromkeys(expression_accesses(self.statement.arg)) if a.idxs
        ]
        cost_per_level: list[Expression] = []
        for idx in order:
            reads = [access for access in accesses if idx in access.idxs]
            ones = [read for read in reads if read in self.ones]
            zeros = [read for read in reads if read not in self.ones]
            costs = [self._read_cost(read, order, idx, statements) for read in zeros]
            if ones:
                union = _fold(
                    ffuncs.add,
                    [self._read_cost(read, order, idx, statements) for read in ones],
                )
                if len(ones) > 1:
                    union = _call(ffuncs.min, union, self._extent(ones, order, idx))
                costs.insert(0, union)
            cost_per_level.append(
                _call(ffuncs.max, _fold(ffuncs.min, costs), Literal(1))
            )
        return _fold(ffuncs.mul, cost_per_level)

    def _read_cost(
        self,
        access: Access,
        order: tuple[Index, ...],
        idx: Index,
        statements: list[Node],
    ) -> Expression:
        """The cost of the level of access which idx reads, in the
        orientation order reads it."""
        read = oriented(access, order, self.transposes)
        return self._level_cost(read, idx, statements)

    def _extent(
        self, accesses: list[Access], order: tuple[Index, ...], idx: Index
    ) -> Call:
        """The extent of idx, read from the first of accesses which
        NormalizePushPullOperands did not hoist, if any, as
        InlinePushPullBooleanOperands rewrites the sizes of those."""
        access = next((a for a in accesses if a.tns not in self.hoisted), accesses[0])
        read = oriented(access, order, self.transposes)
        return _call(size, read.tns, Literal(read.idxs.index(idx)))

    def _level_cost(
        self, access: Access, idx: Index, statements: list[Node]
    ) -> Expression:
        """The cost of the level of the tensor access reads which idx reads:
        its extent when dense, and otherwise the positions it stores per
        position the level above it stores, e.g. for G[i, j] of
        Dense(SparseList) at i and j

            size(G, 0)
            G_stored[]
        """
        level = access.idxs.index(idx)
        if level_names(self.formats[access.tns])[level] == "Dense":
            return _call(size, access.tns, Literal(level))
        return self._stored(access.tns, level, statements)

    def _stored(self, tns: Alias, level: int, statements: list[Node]) -> Access:
        """The positions level of tns stores per position of the level above
        it, counted into a fresh scalar once. Appends to statements, e.g.

            G_stored = stored(G, 1)
        """
        if (tns, level) not in self.stored:
            call, count = stored_count(tns, level, self.formats)
            statements.append(call)
            self.stored[tns, level] = count
        return self.stored[tns, level]
