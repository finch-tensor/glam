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

The cost of a loop order is that of SemiringCost, the product of the costs
of its levels, each costed from the tensors which read its index. This is an
approximation. Dense tensors the program does not write, such as its
arguments, cost their extent, which overestimates the entries they let
through. The dense tensors of one format which the program writes, such as
the unvisited mask of BFS, are registered in the DenseNnzRegistry instead, so
their kernels count their entries and the costs read those counts, as they
do for the dense buffers FormatSwapping registers.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transposes and counts
out of loops.
"""

from __future__ import annotations

from dataclasses import replace

from finch.algebra import TensorFType, ffuncs
from finch.symbolic import gensym
from finch.tensor.fiber_tensor import FiberTensorFType

from ...ir.core_nodes import (
    Alias,
    Body,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
    FunctionCall,
)
from ...ir.formats import level_names
from ..core_analyze.push_pull_analysis import PushPullAnalysisPass
from ..core_normalize.normalize_semiring_einsums import SEMIRING_OPERAND
from ..passes import Pass, GlamPassContext
from ..utils import (
    expression_accesses,
    make_transpose,
    nested_statements,
    scalar_format,
    substitute,
)
from .loop_ordering import LOOP_ORDER
from .semiring_cost import (
    SemiringCost,
    Transposes,
    call,
    fold,
    oriented,
    oriented_perm,
    scalar,
)


def _with_loop_order(statement: Einsum, order: tuple[Index, ...]) -> Einsum:
    metadata = (
        *((key, val) for key, val in statement.metadata if key != LOOP_ORDER),
        (LOOP_ORDER, order),
    )
    return replace(statement, metadata=metadata)


def _is_identity(perm: tuple[int, ...]) -> bool:
    return perm == tuple(range(len(perm)))


def transpose(
    source: Alias, perm: tuple[int, ...], formats: dict[Alias, TensorFType]
) -> tuple[FunctionCall, Alias]:
    """The statement which creates the transpose of source by perm, and the
    transpose. The format of the transpose is added to formats, e.g.

        G_T = transpose(G, 1, 0)
    """
    fresh = Alias(gensym(f"{source.name}_T"))
    formats[fresh] = formats[source]
    return make_transpose(fresh, source, perm), fresh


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


def countable_dense_tensors(
    program: Function,
    formats: dict[Alias, TensorFType],
    alternates: set[Alias],
    hoisted: set[Alias],
) -> frozenset[Alias]:
    """The tensors whose kernels can count their entries which are not fill
    for the costs: those of one format with only dense levels which an einsum
    of program writes. The arguments of program are excluded, as no kernel
    sets their counts, and so are the tensors of two formats, which
    FormatSwapping registers, and the operands NormalizeSemiringEinsums
    hoisted, whose sizes InlineSemiringBooleanOperands costs from the
    tensors they read."""
    written = {
        statement.tns
        for statement in nested_statements(program.body.bodies)
        if isinstance(statement, Einsum) and not statement.is_store
    }
    countable = set()
    for tns in written - set(program.args) - alternates - hoisted:
        fmt = formats.get(tns)
        if isinstance(fmt, FiberTensorFType) and fmt.ndim > 0:
            if all(name == "Dense" for name in level_names(fmt)):
                countable.add(tns)
    return frozenset(countable)


class InsertPushPullTraversal(Pass[Function]):
    """Pass that picks the loop order of reductions in loops at runtime."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.push_pull = context.get_result(PushPullAnalysisPass)
        self.formats = context.formats
        self.alternates = set(context.alternate_formats)
        self.hoisted = {
            statement.tns
            for statement in nested_statements(program.body.bodies)
            if isinstance(statement, Einsum)
            and statement.get_metadata(SEMIRING_OPERAND)
        }
        self.registry = context.dense_nnz
        self.countable = countable_dense_tensors(
            program, self.formats, self.alternates, self.hoisted
        )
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
            G_size = size(G, 0)
            unvisited_size = size(unvisited, 0)
            push_pull_cost_0[] = max(min(frontier_stored[], G_size[]), 1)
                * max(min(unvisited_size[], G_stored[]), 1)
            G_T_size = size(G_T, 0)
            push_pull_cost_1[] = max(min(unvisited_size[], G_T_size[]), 1)
                * max(min(frontier_stored[], G_T_stored[]), 1)
            push_pull_condition[] = push_pull_cost_0[] <= push_pull_cost_1[]
            if push_pull_condition[]
                frontier[j] or= frontier[i] and G[i, j] and unvisited[j]
            else
                frontier[j] or= frontier[i] and G_T[j, i] and unvisited[j]
            end

        where unvisited[j] = not visited[j] is hoisted by
        NormalizeSemiringEinsums.
        """
        free, orders = self.push_pull.get_orders(statement)
        self.statement = statement
        self.transposes: dict[tuple[Alias, tuple[int, ...]], Alias] = {}
        for order in orders:
            for access in free:
                perm = oriented_perm(access, order)
                if _is_identity(perm) or (access.tns, perm) in self.transposes:
                    continue
                created, fresh = transpose(access.tns, perm, self.formats)
                statements.append(created)
                self.transposes[access.tns, perm] = fresh
        cost = SemiringCost(
            statement,
            self.push_pull.get_ones(statement),
            self.formats,
            self.transposes,
            self.hoisted,
            self.alternates,
            {},
            self.countable,
            self.registry,
        )
        costs = [cost.order_cost(order, statements) for order in orders]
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
            dispatch = (IfElse(scalar(flag), (variant,), dispatch),)
        return dispatch

    def _cheapest_flags(
        self, costs: list[Expression], statements: list[Node]
    ) -> list[Alias]:
        """Flags of whether each cost but the last is the least, the first of
        any ties. The last is taken when no other is. Appends to statements,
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
                call(ffuncs.le if q > p else ffuncs.lt, scalar(alias), scalar(other))
                for q, other in enumerate(aliases)
                if q != p
            ]
            condition = fold(ffuncs.logical_and, wins)
            flag = Alias(gensym("push_pull_condition"))
            self.formats[flag] = scalar_format(condition, self.formats)
            statements.append(Einsum(Literal(ffuncs.overwrite), flag, (), condition))
            cheapest.append(flag)
        return cheapest
