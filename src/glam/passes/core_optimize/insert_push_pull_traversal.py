"""Choose the loop order of a semiring reduction in a loop at runtime.

A statement A[out] f= g(operands...) in a loop, where f and g form a
semiring and whose operands have fill 1_S or 0_S of it, may read

    1. a loop invariant tensor and loop dependent vectors, as BFS does,
    2. several loop invariant tensors and vectors, or
    3. those and loop dependent tensors too.

A loop invariant tensor with a transpose may be read in any orientation, so
the cheapest loop order may differ on each iteration.

Such a statement is a candidate when each operand which reads an index is an access of distinct indices, or the
negation of one of a boolean when g is and, whose fill is either 1_S, the
identity of g, or 0_S, the annihilator of g which is the identity of f. The
operands with fill 1_S are merged by union and those with fill 0_S by
intersection.

A tensor of several dimensions is fixed when it is only visited in storage
order: it is loop dependent, is the tensor the statement writes, or is not
named by push_pull_transposes when the user gives it. The other tensors are
free, as each is read either directly or through a transpose. The
statements have few indices, so every loop order of their indices is tried,
and those which visit a fixed tensor against its storage order are
rejected. The pass then

    1. computes the cost of each of those loop orders, and
    2. dispatches to the variant of the statement in the cheapest one, which
       reads each free tensor through the transpose whose storage order is
       the order it visits the indices of the tensor in.

The cost of a loop order is that of SemiringCost, the product of the costs
of its indices, each max(min(sum(union costs) + min(intersection costs),
extent), 1) over the levels of the tensors which read it, each level costing
stored(tensor, level), or its size for a dense level of the innermost loop
index, which filters nothing. This is an approximation. A dense level costs
its extent, which overestimates the entries it lets through, unless it is the
innermost level of a dense tensor of one format which the program writes. Those are registered in the
DenseNnzRegistry instead, so their kernels count their entries and the costs
read those counts, as they do for the dense buffers FormatSwapping registers.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transposes and counts
out of loops.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from itertools import permutations
from typing import Any

from finch.algebra import TensorFType, ffuncs
from finch.symbolic import gensym
from finch.tensor.fiber_tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    PointwiseCall,
    Einsum,
    Expression,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
    FunctionCall,
)
from ...ir.formats import level_names
from ...ir.semirings import SEMIRINGS
from ..core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
    LoopDependenceInfo,
)
from ..passes import Pass, GlamPassContext
from ..utils import (
    PUSH_PULL_TRANSPOSES,
    expression_accesses,
    expression_idxs,
    flatten_operands,
    make_transpose,
    nested_statements,
    operand_groups,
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

# Candidates with more loop orders than this, or more indices than are cheap
# to enumerate the orders of, are left to the static loop order.
MAX_VARIANTS = 24
MAX_INDICES = 5


def _is_tensor(operand: Expression) -> bool:
    """Whether operand reads a tensor of several dimensions."""
    return isinstance(operand, Access) and len(operand.idxs) > 1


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
    """Whether statement is a semiring einsum reduction in a loop."""
    return (
        isinstance(statement, Einsum)
        and isinstance(statement.arg, PointwiseCall)
        and (statement.op.val, statement.arg.op.val) in SEMIRINGS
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


def find_push_pull(context: GlamPassContext) -> PushPullInfo:
    """The free tensors, loop orders and operands with fill 1_S of each
    candidate of the program of context."""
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
                free, loop_orders, statement_ones = found
                orders[id(statement)] = (free, loop_orders)
                ones[id(statement)] = statement_ones
    return PushPullInfo(orders, ones)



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
) -> frozenset[Alias]:
    """The tensors whose kernels can count their entries which are not fill
    for the costs: those of one format with only dense levels which an einsum
    of program writes. The arguments of program are excluded, as no kernel
    sets their counts, and so are the tensors of two formats, which
    FormatSwapping registers."""
    written = {
        statement.tns
        for statement in nested_statements(program.body.bodies)
        if isinstance(statement, Einsum) and not statement.is_store
    }
    countable = set()
    for tns in written - set(program.args) - alternates:
        fmt = formats.get(tns)
        if isinstance(fmt, FiberTensorFType) and fmt.ndim > 0:
            if all(name == "Dense" for name in level_names(fmt)):
                countable.add(tns)
    return frozenset(countable)


class InsertPushPullTraversal(Pass[Function]):
    """Pass that picks the loop order of reductions in loops at runtime."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.push_pull = find_push_pull(context)
        self.formats = context.formats
        self.alternates = set(context.alternate_formats)
        self.registry = context.dense_nnz
        self.countable = countable_dense_tensors(
            program, self.formats, self.alternates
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
        """Append to statements the transposes, costs and flags statement
        needs, then its dispatch, e.g. for the BFS frontier update

            G_T = transpose(G, 1, 0)
            frontier_stored = stored(frontier, 0)
            G_stored = stored(G, 0)
            G_stored_1 = stored(G, 1)
            unvisited_stored = stored(unvisited, 0)
            push_pull_cost_0[] = max(min(frontier_stored[], G_stored[]), 1)
                * max(min(G_stored_1[], unvisited_stored[]), 1)
            G_T_stored = stored(G_T, 0)
            G_T_stored_1 = stored(G_T, 1)
            push_pull_cost_1[] = max(min(G_T_stored[], unvisited_stored[]), 1)
                * max(min(frontier_stored[], G_T_stored_1[]), 1)
            push_pull_condition[] = push_pull_cost_0[] <= push_pull_cost_1[]
            if push_pull_condition[]
                frontier[j] or= frontier[i] and G[i, j] and unvisited[j]
            else
                frontier[j] or= frontier[i] and G_T[j, i] and unvisited[j]
            end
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
