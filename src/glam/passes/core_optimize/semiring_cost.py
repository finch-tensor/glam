"""The cost of a loop order of a semiring einsum A[out] f= g(operands...),
whose operands have fill 1_S or 0_S of the semiring of f and g, which
approximates the iterations of its innermost loop and so bounds the entries
it writes.

The cost of a loop order is the product of the costs of its levels. A level
costs the least of the sum of the costs of the levels of the tensors with
fill 1_S which read its index, at most the extent of the index, and the costs
of those with fill 0_S, and at least 1. With each tensor in the orientation
the order reads it, its level of the index costs

    1. the extent of the level when it is dense, or
    2. the positions the level stores, over the positions the level above it
       stores, when it is sparse: the entries it stores per position above.

A tensor of two formats is counted as sparse, as stored gives the extent of
a dense level, so the cost holds for whichever format FormatSwapping holds
it in.

An operand not B[idxs] of a boolean B costs, at a level of B, its extent
when it is dense, and otherwise its extent less the positions it stores, the
positions where B is false, e.g. for the BFS unvisited update

    unvisited[i] and= not frontier[i]

    frontier_size = size(frontier, 0)
    frontier_stored = stored(frontier, 0)
    frontier_negated[] = frontier_size[] - frontier_stored[]

The innermost level of a dense tensor of one format which the program writes,
such as the unvisited mask of BFS, is counted too: it is registered in the
DenseNnzRegistry, whose kernels count its entries which are not fill, and
costs its stored count, which UseDenseNnzCounts reads from that count, e.g.

    nnz(unvisited, 0)

rather than its extent, which would count every entry as unvisited.

A reduction over the innermost loops of a semiring einsum stops at the first
entry which reaches the annihilator of its reduction. Its innermost level
iterates its cheapest tensor and probes the others, each entry hitting about
as often as the densest of them, c / extent for a level of cost c, so it
costs at most extent / c, e.g. for the pull of the BFS frontier update

    min(min(frontier_stored[], G_T_stored[]),
        G_T_size[] / max(max(frontier_stored[], G_T_stored[]), 1))

with G_T_size = size(G_T, 1)

which is the scan of a row of G_T until a parent in the frontier.
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from typing import Any

from finch.algebra import TensorFType, ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    Expression,
    Index,
    Literal,
    Node,
    FunctionCall,
)
from ...ir.formats import level_names
from ...ir.semirings import SEMIRINGS
from ..core_analyze.push_pull_analysis import flatten_operands, negated_access
from ..core_analyze.verify_custom_constructors import STORED_FORMAT
from ..dense_nnz import DenseNnzRegistry
from ..utils import define_extent, expression_idxs, reduced_idxs, scalar_format

# The perm of the axes of a tensor and the tensor it reads, by its source.
Transposes = Mapping[tuple[Alias, tuple[int, ...]], Alias]


def scalar(alias: Alias) -> Access:
    return Access(alias, ())


def call(op: Any, *args: Expression) -> PointwiseCall:
    return PointwiseCall(Literal(op), args)


def fold(op: Any, args: list[Expression]) -> Expression:
    """args combined left to right by op."""
    folded = args[0]
    for arg in args[1:]:
        folded = call(op, folded, arg)
    return folded


def oriented_perm(access: Access, order: tuple[Index, ...]) -> tuple[int, ...]:
    """The perm of the axes of the tensor access reads whose storage order is
    the order order visits its indices in: axis d of the transpose is axis
    perm[d] of the tensor."""
    positions = [order.index(idx) for idx in access.idxs]
    return tuple(sorted(range(len(positions)), key=positions.__getitem__))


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


def stored_count(
    tns: Alias, level: int, formats: dict[Alias, TensorFType]
) -> tuple[FunctionCall, Access]:
    """The statement which counts the positions level of tns stores per
    position of the level above it into a fresh scalar, and the scalar. Its
    format is added to formats, e.g.

        G_stored = stored(G, 1)
    """
    count = Alias(gensym(f"{tns.name}_stored"))
    formats[count] = STORED_FORMAT
    constructor = FunctionCall(count, Literal("stored"), (tns, Literal(level)))
    return constructor, scalar(count)


class SemiringCost:
    """The costs of the loop orders of a semiring einsum, reading each tensor
    through the transpose of transposes its order visits in storage order.
    alternates holds the tensors of two formats. The counts the costs read
    are kept in stored, so each is counted once. countable holds the dense
    tensors of one format which kernels of the program write, whose innermost
    level is costed from the count of the registry rather than its extent.
    The sizes and counts of the booleans of negated operands are appended to
    outer and kept in outer_counts when given, so a caller costing a
    statement in several branches can count them once before the branches."""

    def __init__(
        self,
        statement: Einsum,
        ones: Set[Access],
        formats: dict[Alias, TensorFType],
        transposes: Transposes,
        alternates: Set[Alias],
        stored: dict[tuple[Alias, int], Access],
        countable: Set[Alias] = frozenset(),
        registry: DenseNnzRegistry | None = None,
        outer: list[Node] | None = None,
        outer_counts: dict[tuple[str, Alias, int], Access] | None = None,
    ):
        self.statement = statement
        self.ones = ones
        self.formats = formats
        self.transposes = transposes
        self.alternates = alternates
        self.countable = countable
        self.registry = registry
        self.stored = stored
        self.outer = outer
        self.outer_counts = {} if outer_counts is None else outer_counts
        # The scalar bound to each extent the costs read, by tensor and axis.
        self.sizes: dict[tuple[Alias, int], Access] = {}

    def order_cost(
        self, order: tuple[Index, ...], statements: list[Node]
    ) -> Expression:
        """The product of the costs of the levels of order, each the least of
        the sum of the costs of its tensors with fill 1_S, at most the extent
        of the index, and the costs of those with fill 0_S. Appends the counts
        and sizes it reads to statements, e.g. for the BFS frontier update in
        the order (i, j)

            max(min(frontier_stored[], G_size[]), 1)
                * max(min(unvisited_size[], G_stored[]), 1)

        with G_size = size(G, 0) and unvisited_size = size(unvisited, 0)
        """
        operands = self._operands()
        stops_early = self._stops_early(order)
        cost_per_level: list[Expression] = []
        for idx in order:
            reads = [
                operand for operand in operands if idx in expression_idxs(operand)
            ]
            ones = [read for read in reads if read in self.ones]
            zeros = [read for read in reads if read not in self.ones]
            costs = [self._read_cost(read, order, idx, statements) for read in zeros]
            if ones:
                union = fold(
                    ffuncs.add,
                    [self._read_cost(read, order, idx, statements) for read in ones],
                )
                if len(ones) > 1:
                    union = call(
                        ffuncs.min, union, self._extent(ones, order, idx, statements)
                    )
                costs.insert(0, union)
            level_cost = fold(ffuncs.min, costs)
            if idx in stops_early and not ones and len(costs) > 1:
                densest = call(ffuncs.max, fold(ffuncs.max, costs), Literal(1))
                until_hit = call(
                    ffuncs.truediv,
                    self._extent(zeros, order, idx, statements),
                    densest,
                )
                level_cost = call(ffuncs.min, level_cost, until_hit)
            cost_per_level.append(call(ffuncs.max, level_cost, Literal(1)))
        return fold(ffuncs.mul, cost_per_level)

    def _operands(self) -> list[Expression]:
        """The distinct operands of the statement which read an index: its arg
        when it is an access or a negation, and else the args of its call."""
        arg = self.statement.arg
        if isinstance(arg, Access) or negated_access(arg, self.formats):
            operands: tuple[Expression, ...] = (arg,)
        else:
            operands = flatten_operands(arg)
        return [
            operand for operand in dict.fromkeys(operands) if expression_idxs(operand)
        ]

    def _stops_early(self, order: tuple[Index, ...]) -> set[Index]:
        """The reduced indices of the statement, when order visits them
        innermost and the statement is a semiring reduction, which stops at
        the annihilator of its reduction; else none, as for
        is_short_circuit_eligible."""
        match self.statement:
            case Einsum(op, _, _, PointwiseCall(g, _)) if (
                op.val is not ffuncs.overwrite and (op.val, g.val) in SEMIRINGS
            ):
                reduced = reduced_idxs(self.statement)
                if reduced and set(order[-len(reduced) :]) == set(reduced):
                    return set(reduced)
        return set()

    def _read_cost(
        self,
        operand: Expression,
        order: tuple[Index, ...],
        idx: Index,
        statements: list[Node],
    ) -> Expression:
        """The cost of the level of operand which idx reads, in the
        orientation order reads it."""
        negated = negated_access(operand, self.formats)
        if negated is not None:
            read = oriented(negated, order, self.transposes)
            return self._negated_cost(read, idx, statements)
        read = oriented(operand, order, self.transposes)
        return self._level_cost(read, idx, statements)

    def _negated_cost(
        self, access: Access, idx: Index, statements: list[Node]
    ) -> Expression:
        """The cost of the level of not B[idxs], for access B[idxs], which idx
        reads: its extent when it is dense, and otherwise its extent less the
        positions it stores. The size and count of B go to outer, e.g.

            frontier_negated[] = frontier_size[] - frontier_stored[]
        """
        tns = access.tns
        level = access.idxs.index(idx)
        outer = statements if self.outer is None else self.outer
        extent = self._outer_count("size", tns, level, outer)
        if level_names(self.formats[tns])[level] == "Dense":
            return extent
        count = self._outer_count("stored", tns, level, outer)
        difference = call(ffuncs.sub, extent, count)
        negated = Alias(gensym(f"{tns.name}_negated"))
        self.formats[negated] = scalar_format(difference, self.formats)
        statements.append(Einsum(Literal(ffuncs.overwrite), negated, (), difference))
        return scalar(negated)

    def _outer_count(
        self, kind: str, tns: Alias, level: int, outer: list[Node]
    ) -> Access:
        """The extent of level of tns, or the positions it stores when kind is
        stored, bound to a fresh scalar once, appended to outer."""
        key = (kind, tns, level)
        if key not in self.outer_counts:
            if kind == "size":
                definition, count = define_extent(
                    tns, level, self.formats, f"{tns.name}_size"
                )
            else:
                definition, count = stored_count(tns, level, self.formats)
            outer.append(definition)
            self.outer_counts[key] = count
        return self.outer_counts[key]

    def _extent(
        self,
        operands: list[Expression],
        order: tuple[Index, ...],
        idx: Index,
        statements: list[Node],
    ) -> Access:
        """The extent of idx, read from the first of operands which is an
        access, if any, and else from the boolean the first negates."""
        access = next(
            (operand for operand in operands if isinstance(operand, Access)),
            None,
        ) or negated_access(operands[0], self.formats)
        read = oriented(access, order, self.transposes)
        return self._size(read.tns, read.idxs.index(idx), statements)

    def _size(self, tns: Alias, axis: int, statements: list[Node]) -> Access:
        """The extent of axis of tns, bound to a fresh scalar once. Appends to
        statements, e.g.

            G_size = size(G, 0)
        """
        if (tns, axis) not in self.sizes:
            definition, extent = define_extent(
                tns, axis, self.formats, f"{tns.name}_size"
            )
            statements.append(definition)
            self.sizes[tns, axis] = extent
        return self.sizes[tns, axis]

    def _level_cost(
        self, access: Access, idx: Index, statements: list[Node]
    ) -> Expression:
        """The cost of the level of the tensor access reads which idx reads:
        its extent when dense, and otherwise the positions it stores per
        position the level above it stores, e.g. for G[i, j] of
        Dense(SparseList) at i and j

            G_size[]
            G_stored[]

        The innermost level of a countable dense tensor costs its stored
        count too, which the registry counts, e.g. unvisited_stored[]."""
        tns = access.tns
        level = access.idxs.index(idx)
        names = level_names(self.formats[tns])
        if tns not in self.alternates and names[level] == "Dense":
            if self.registry is None or tns not in self.countable:
                return self._size(tns, level, statements)
            if level < len(names) - 1:
                return self._size(tns, level, statements)
            self.registry.register(tns, self.formats)
        return self._stored(tns, level, statements)

    def _stored(self, tns: Alias, level: int, statements: list[Node]) -> Access:
        """The positions level of tns stores per position of the level above
        it, counted into a fresh scalar once. Appends to statements, e.g.

            G_stored = stored(G, 1)
        """
        if (tns, level) not in self.stored:
            constructor, count = stored_count(tns, level, self.formats)
            statements.append(constructor)
            self.stored[tns, level] = count
        return self.stored[tns, level]
