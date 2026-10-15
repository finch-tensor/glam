"""Choose between loop orders of a reduction at runtime, as push-pull BFS does.

A statement A[out] f= g(args...) in a loop, where some args change between
iterations (loop dependent) and others don't (loop invariant), may be cheapest
in a different loop order on each iteration. The pass

    1. finds statements: an f= reduction of g over at least two args in
       a loop, with a loop dependent arg and a loop invariant matrix, where
       the fill of each arg is the annihilator of g (an intersection merge).

    2. enumerates the loop orders: list all possible orders such that 
       the write and the loop dependent args are read in storage order.

    3. generate statement variants per loop order: list versions of the 
       statement with varying loop order, the only components of the
       expression that change are the loop-independent variables.

    4. builds the iteration graph of each variant: an edge i -> j labelled A
       for each access A[.., i, .., j, ..],

    5. compares the topological orders of each pair of graphs: at the first
       index where they differ, the variant whose loop dependent arg there
       has fewer nonzeros wins, and

    6. replaces the statement with a count of the nonzeros of those args and
       a chain of if-elses which runs the variant that wins every comparison.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transposes out of loops.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs, is_annihilator, is_dynamic, np_dtype
from finch.compile import size
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Call,
    Einsum,
    Expression,
    Function,
    IfElse,
    Index,
    Literal,
    Node,
    While,
)
from ...ir.formats import fiber_ftype
from ..core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
    LoopDependenceInfo,
)
from ..core_normalize.scalar_expr_hoisting import INIT_ARG_ALIAS_PREFIX
from ..passes import Pass, GlamPassContext
from ..utils import (
    element_type,
    expression_accesses,
    expression_idxs,
    reduced_idxs,
    scalar_format,
    substitute,
)
from .loop_ordering import LOOP_ORDER


@dataclass(frozen=True)
class Candidate:
    """A statement whose loop order is chosen at runtime."""

    statement: Einsum
    # The args of g, with nested calls of g flattened.
    operands: tuple[Expression, ...]
    loop_dependent: frozenset[Alias]

    @classmethod
    def from_statement(
        cls, statement: Einsum, loop_dependence: LoopDependenceInfo
    ) -> Candidate:
        assert isinstance(statement.arg, Call)
        return cls(
            statement,
            _operands(statement.arg),
            frozenset(loop_dependence.get_loop_dependent_args(statement)),
        )

    @property
    def idxs(self) -> tuple[Index, ...]:
        return (*self.statement.idxs, *reduced_idxs(self.statement))

    @property
    def dependent_operands(self) -> tuple[Expression, ...]:
        return tuple(
            operand
            for operand in self.operands
            if any(a.tns in self.loop_dependent for a in expression_accesses(operand))
        )

    @property
    def dependent_accesses(self) -> tuple[Access, ...]:
        accesses = expression_accesses(self.statement.arg)
        return tuple(a for a in accesses if a.tns in self.loop_dependent)

    @property
    def invariant_accesses(self) -> tuple[Access, ...]:
        accesses = expression_accesses(self.statement.arg)
        return tuple(
            dict.fromkeys(a for a in accesses if a.tns not in self.loop_dependent)
        )


@dataclass(frozen=True)
class Variant:
    """The statement of a candidate in one loop order, and the statements
    which create the transposes it reads."""

    order: tuple[Index, ...]
    prelude: tuple[Node, ...]
    einsum: Einsum


# Iteration graph edges (i, j, A): A is accessed with i before j.
Edge = tuple[Index, Index, Alias]


@dataclass(frozen=True)
class IterationGraph:
    """The iteration graph of a candidate in a loop order. Its nodes are the
    indices of the candidate."""

    order: tuple[Index, ...]
    edges: frozenset[Edge]

    def topological_order(self) -> tuple[Index, ...]:
        """A topological sort of the graph, which breaks ties by order."""
        preds = {idx: {i for i, j, _ in self.edges if j == idx} for idx in self.order}
        sorted_idxs: list[Index] = []
        while preds:
            ready = [idx for idx, before in preds.items() if not before]
            if not ready:
                raise ValueError("The iteration graph has a cycle")
            idx = min(ready, key=self.order.index)
            sorted_idxs.append(idx)
            del preds[idx]
            for before in preds.values():
                before.discard(idx)
        return tuple(sorted_idxs)

# A comparison (lhs, rhs) holds when the fewest nonzeros of the operands in
# lhs is less than the fewest nonzeros of the operands in rhs.
Comparison = tuple[tuple[Expression, ...], tuple[Expression, ...]]


def _operands(call: Call) -> tuple[Expression, ...]:
    return tuple(
        operand
        for arg in call.args
        for operand in (
            _operands(arg) if isinstance(arg, Call) and arg.op == call.op else (arg,)
        )
    )


def _fill(operand: Expression, formats: Mapping[Alias, TensorFType]) -> Any:
    """The fill of operand, or None if a tensor it reads has a dynamic fill."""
    match operand:
        case Literal(val):
            return val
        case Access(tns, _):
            fill = formats[tns].fill_value
            return None if is_dynamic(fill) else fill.value
        case Call(Literal(op), args):
            fills = [_fill(arg, formats) for arg in args]
            return None if any(fill is None for fill in fills) else op(*fills)
        case _:
            return None


def _is_intersection_operand(
    g: Any, operand: Expression, formats: Mapping[Alias, TensorFType]
) -> bool:
    """Whether operand only contributes to g where it is not g's annihilator,
    so g merges it by intersection. A boolean operand is either its fill or
    the other boolean, so one of the two is the annihilator when g has a
    boolean annihilator."""
    types = {alias: fmt.element_type for alias, fmt in formats.items()}
    if np_dtype(element_type(operand, types)) == np.bool_:
        return is_annihilator(g.ftype, False) or is_annihilator(g.ftype, True)
    fill = _fill(operand, formats)
    return fill is not None and is_annihilator(g.ftype, fill)


def is_push_pull_candidate(
    statement: Node,
    loop_dependence: LoopDependenceInfo,
    formats: Mapping[Alias, TensorFType],
) -> bool:
    """Stage 1: whether statement is an f= reduction of g over at least two
    args in a loop, with a loop dependent arg and a loop invariant arg of more
    than one dimension, where g merges its args by intersection: the fill of
    each arg is the annihilator of g."""
    if (
        not isinstance(statement, Einsum)
        or statement.op.val is ffuncs.overwrite
        or not isinstance(statement.arg, Call)
        or loop_dependence.loop_info.get_loop_for_stmt(statement) is None
    ):
        return False
    accesses = expression_accesses(statement.arg)
    if not all(isinstance(idx, Index) for a in accesses for idx in a.idxs):
        return False
    operands = _operands(statement.arg)
    loop_dependent = loop_dependence.get_loop_dependent_args(statement)
    g = statement.arg.op.val
    return (
        len(operands) >= 2
        and all(_is_intersection_operand(g, operand, formats) for operand in operands)
        and any(a.tns in loop_dependent for a in accesses)
        and any(
            formats[a.tns].ndim > 1 for a in accesses if a.tns not in loop_dependent
        )
    )


def concordant(idxs: Sequence[Index], order: Sequence[Index]) -> bool:
    """Whether order visits idxs in the order they are listed."""
    positions = [order.index(idx) for idx in idxs]
    return positions == sorted(positions)


def _reads_in_storage_order(candidate: Candidate, order: tuple[Index, ...]) -> bool:
    """Whether order visits the write and the loop dependent accesses of
    candidate in storage order, and the indices of each loop invariant access
    which no loop dependent access indexes in storage order."""
    dependent = candidate.dependent_accesses
    bound = {idx for a in dependent for idx in a.idxs}
    return (
        concordant(candidate.statement.idxs, order)
        and all(concordant(a.idxs, order) for a in dependent)
        and all(
            concordant([idx for idx in a.idxs if idx not in bound], order)
            for a in candidate.invariant_accesses
        )
    )


def get_valid_iteration_graphs_for_candidate(
    candidate: Candidate,
) -> list[IterationGraph]:
    """Stage 2: the iteration graphs of the loop orders worth trying for
    candidate. Of two graphs which first differ at an index where only one has
    a loop dependent operand starting, the other is dropped."""
    graphs = [
        build_iteration_graph(candidate, order)
        for order in permutations(candidate.idxs)
        if _reads_in_storage_order(candidate, order)
    ]
    return [
        graph
        for graph in graphs
        if not any(_loses_leading_operand(candidate, graph, other) for other in graphs)
    ]


def _loses_leading_operand(
    candidate: Candidate, graph: IterationGraph, other: IterationGraph
) -> bool:
    """Whether, at the first index where graph and other differ, no loop
    dependent operand starts in graph but one does in other."""
    if graph == other:
        return False
    i, j = _divergence(graph, other)
    return not _leading_operands(candidate, graph, i) and bool(
        _leading_operands(candidate, other, j)
    )


def _size(source: Alias, k: int, formats: dict[Alias, TensorFType]) -> tuple[Einsum, Access]:
    """Define a scalar as the extent of dimension k of source."""
    extent = Call(Literal(size), (source, Literal(k)))
    alias = Alias(gensym(INIT_ARG_ALIAS_PREFIX))
    formats[alias] = scalar_format(extent, formats)
    return Einsum(Literal(ffuncs.overwrite), alias, (), extent), Access(alias, ())


def make_variant(
    candidate: Candidate,
    order: tuple[Index, ...],
    formats: dict[Alias, TensorFType],
) -> Variant:
    """Stage 3: candidate in order. Each loop invariant access that order
    visits out of storage order reads a transpose instead, whose format is
    added to formats."""
    statement = candidate.statement
    prelude: list[Node] = []
    arg = statement.arg
    for access in candidate.invariant_accesses:
        if concordant(access.idxs, order):
            continue
        source = access.tns
        dims = sorted(range(len(access.idxs)), key=lambda k: order.index(access.idxs[k]))
        fresh = Alias(gensym(f"{source.name}_T"))
        formats[fresh] = formats[source]
        extents = []
        for k in dims:
            definition, extent = _size(source, k, formats)
            prelude.append(definition)
            extents.append(extent)
        idxs = tuple(access.idxs[k] for k in dims)
        prelude.append(Allocation(fresh, tuple(extents)))
        prelude.append(Einsum(Literal(ffuncs.overwrite), fresh, idxs, access))
        arg = substitute(arg, access, Access(fresh, idxs))
    metadata = (
        *((key, val) for key, val in statement.metadata if key != LOOP_ORDER),
        (LOOP_ORDER, order),
    )
    einsum = Einsum(statement.op, statement.tns, statement.idxs, arg, metadata=metadata)
    return Variant(order, tuple(prelude), einsum)


def build_iteration_graph(
    candidate: Candidate, order: tuple[Index, ...]
) -> IterationGraph:
    """Stage 4: the iteration graph of candidate in order. A loop invariant
    access which order visits out of storage order is read through its
    transpose, so its edges follow order."""
    statement = candidate.statement
    invariant = set(candidate.invariant_accesses)
    accesses = [(statement.tns, statement.idxs)]
    for a in expression_accesses(statement.arg):
        idxs = a.idxs
        if a in invariant and not concordant(idxs, order):
            idxs = tuple(sorted(idxs, key=order.index))
        accesses.append((a.tns, idxs))
    edges = frozenset(
        (i, j, tns)
        for tns, idxs in accesses
        for i, j in combinations(idxs, 2)
        if i != j
    )
    return IterationGraph(order, edges)


def _divergence(graph: IterationGraph, other: IterationGraph) -> tuple[Index, Index]:
    """The indices at the first position where the topological orders of
    graph and other differ."""
    return next(
        (i, j)
        for i, j in zip(graph.topological_order(), other.topological_order())
        if i != j
    )


def _leading_operands(
    candidate: Candidate, graph: IterationGraph, idx: Index
) -> tuple[Expression, ...]:
    """The loop dependent operands of candidate whose outermost index in the
    topological order of graph is idx."""
    order = graph.topological_order()
    return tuple(
        operand
        for operand in candidate.dependent_operands
        if min(expression_idxs(operand), key=order.index, default=None) == idx
    )


def variant_conditions(
    candidate: Candidate, graphs: Sequence[IterationGraph]
) -> list[tuple[Comparison, ...]]:
    """Stage 5: for each graph, the comparisons under which its variant beats
    every other variant."""
    conditions = []
    for graph in graphs:
        comparisons: dict[Comparison, None] = {}
        for other in graphs:
            if other == graph:
                continue
            i, j = _divergence(graph, other)
            lhs = _leading_operands(candidate, graph, i)
            rhs = _leading_operands(candidate, other, j)
            if not lhs or not rhs:
                raise ValueError(
                    f"No loop dependent operand of {candidate.statement} starts at "
                    f"{i if not lhs else j}"
                )
            comparisons.setdefault((lhs, rhs))
        conditions.append(tuple(comparisons))
    return conditions


def _tail_reduction_access(
    candidate: Candidate, graphs: Sequence[IterationGraph]
) -> tuple[int, Access] | None:
    """The first graph whose topological order ends with the reduced indices,
    and the access whose indices in that order run from the outermost reduced
    index to the innermost index, or None if there is no such graph."""
    reduced = set(reduced_idxs(candidate.statement))
    if not reduced:
        return None
    for k, graph in enumerate(graphs):
        order = graph.topological_order()
        tail = order[len(order) - len(reduced) :]
        if set(tail) != reduced:
            continue
        for access in expression_accesses(candidate.statement.arg):
            idxs = sorted(access.idxs, key=order.index)
            if idxs and idxs[0] == tail[0] and idxs[-1] == order[-1]:
                return k, access
    return None


def _fold(op: Any, args: Sequence[Expression]) -> Expression:
    """args combined left to right with the binary op."""
    result = args[0]
    for arg in args[1:]:
        result = Call(Literal(op), (result, arg))
    return result


class InsertPushPullTraversal(Pass[Function]):
    """Pass that picks the loop order of reductions in loops at runtime."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.loop_dependence = context.get_result(LoopDependenceAnalysisPass)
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
                    statements.append(replace(statement, bodies=self._rewrite(loop_bodies)))
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies),
                            else_bodies=self._rewrite(else_bodies),
                        )
                    )
                case Einsum() if is_push_pull_candidate(
                    statement, self.loop_dependence, self.formats
                ):
                    candidate = Candidate.from_statement(statement, self.loop_dependence)
                    graphs = get_valid_iteration_graphs_for_candidate(candidate)
                    if len(graphs) < 2:
                        statements.append(statement)
                        continue
                    self.changed = True
                    variants = [
                        make_variant(candidate, graph.order, self.formats)
                        for graph in graphs
                    ]
                    conditions = variant_conditions(candidate, graphs)

                    # The variant whose reduced indices are innermost is taken
                    # first, whenever its tail access is denser than 0.1.
                    dense = _tail_reduction_access(candidate, graphs)
                    if dense is not None:
                        k, access = dense
                        variants.insert(0, variants.pop(k))
                        conditions.insert(0, conditions.pop(k))

                    # Stage 6: count the nonzeros the conditions compare, and
                    # branch to the variant whose condition holds.
                    counts: dict[Expression, Access] = {}
                    flags = []
                    for n, comparisons in enumerate(conditions[:-1]):
                        condition = _fold(
                            ffuncs.logical_and,
                            [
                                Call(
                                    Literal(ffuncs.lt),
                                    (
                                        self._fewest_nonzeros(lhs, counts, statements),
                                        self._fewest_nonzeros(rhs, counts, statements),
                                    ),
                                )
                                for lhs, rhs in comparisons
                            ],
                        )
                        if n == 0 and dense is not None:
                            condition = Call(
                                Literal(ffuncs.logical_or),
                                (self._is_dense(access, counts, statements), condition),
                            )
                        flag = Alias(gensym("push_pull_condition"))
                        self.formats[flag] = scalar_format(condition, self.formats)
                        statements.append(
                            Einsum(Literal(ffuncs.overwrite), flag, (), condition)
                        )
                        flags.append(flag)

                    last = variants[-1]
                    chain: tuple[Node, ...] = (*last.prelude, last.einsum)
                    for flag, variant in reversed(list(zip(flags, variants))):
                        branch = (*variant.prelude, variant.einsum)
                        chain = (IfElse(Access(flag, ()), branch, chain),)
                    statements.extend(chain)
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _fewest_nonzeros(
        self,
        operands: tuple[Expression, ...],
        counts: dict[Expression, Access],
        statements: list[Node],
    ) -> Expression:
        """The fewest nonzeros of operands. Each operand is counted into a
        scalar by a statement appended to statements the first time it is
        needed, and counts maps it to that scalar."""
        for operand in operands:
            if operand not in counts:
                counts[operand] = self._count_nonzeros(operand, statements)
        return _fold(ffuncs.min, [counts[operand] for operand in operands])

    def _is_dense(
        self, access: Access, counts: dict[Expression, Access], statements: list[Node]
    ) -> Expression:
        """Whether the nonzeros of access over the extent of its first
        dimension exceed 0.1."""
        nnz = self._fewest_nonzeros((access,), counts, statements)
        definition, extent = _size(access.tns, 0, self.formats)
        statements.append(definition)
        density = Call(Literal(ffuncs.truediv), (nnz, extent))
        return Call(Literal(ffuncs.gt), (density, Literal(0.1)))

    def _count_nonzeros(self, operand: Expression, statements: list[Node]) -> Access:
        """Sum the nonzeros of operand into a fresh scalar."""
        types = {alias: fmt.element_type for alias, fmt in self.formats.items()}
        zero = np_dtype(element_type(operand, types)).type(0).item()
        nnz = Alias(gensym("nnz"))
        self.formats[nnz] = fiber_ftype((), np.int64(0))
        is_nonzero = Call(Literal(ffuncs.ne), (operand, Literal(zero)))
        statements.append(
            Einsum(
                Literal(ffuncs.add),
                nnz,
                (),
                Call(Literal(ffuncs.where), (is_nonzero, Literal(1), Literal(0))),
            )
        )
        return Access(nnz, ())
