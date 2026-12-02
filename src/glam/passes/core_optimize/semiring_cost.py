"""The cost of a loop order of a semiring einsum A[out] f= g(operands...),
whose operands have fill 1_S or 0_S of the semiring of f and g, which
approximates the iterations of its innermost loop and so bounds the entries
it writes.

The cost of a loop order is the product of the costs of its indices. The
operands with fill 1_S which read an index are merged by union, and those
with fill 0_S by intersection, so the index costs

    max(min(sum(union costs) + min(intersection costs), extent), 1)

where the extent bounds the sum only when it has several terms. With each
tensor in the orientation the order reads it, its level of the index costs
stored(tensor, level), the positions the level stores per position the level
above it stores:

    1. the extent of the level when it is dense, or
    2. the entries it stores per position above when it is sparse.

A dense level of the innermost loop index costs its size instead, as the
innermost loop iterates every position of it and so it filters nothing.

A tensor of two formats is counted as sparse, so the cost holds for
whichever format FormatSwapping holds it in.

An operand not B[idxs] of a boolean B costs, at a level of B, its extent
when it is dense, and otherwise its extent less the positions it stores, the
positions where B is false, e.g. for the BFS unvisited update

    unvisited[i] and= not frontier[i]

    frontier_size = size(frontier, 0)
    frontier_stored = stored(frontier, 0)
    frontier_negated[] = frontier_size[] - frontier_stored[]

The innermost level of a dense tensor of one format which the program writes,
such as the unvisited mask of BFS, is registered in the DenseNnzRegistry,
whose kernels count its entries which are not fill. UseDenseNnzCounts then
reads its stored count from that count, e.g.

    nnz(unvisited, 0)

rather than its extent, which would count every entry as unvisited.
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
from ..core_analyze.verify_custom_constructors import STORED_FORMAT
from ..dense_nnz import DenseNnzRegistry
from ..utils import (
    define_extent,
    expression_idxs,
    flatten_operands,
    negated_access,
    scalar_format,
)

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
    alternates holds the tensors of two formats, counted as sparse. The
    counts the costs read are kept in stored, so each is counted once.
    countable holds the dense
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
        """The product of the costs of the levels of order. A level costs the
        sum of the costs of its tensors with fill 1_S plus the least of the
        costs of those with fill 0_S, at most the extent of the index and at
        least 1. Appends the counts and sizes it reads to statements, e.g. for
        the BFS frontier update in the order (i, j)

            max(min(frontier_stored[], G_stored[]), 1)
                * max(min(G_stored_1[], unvisited_stored[]), 1)

        with G_stored = stored(G, 0) and G_stored_1 = stored(G, 1)
        """
        operands = self._operands()
        cost_per_level: list[Expression] = []
        for idx in order:
            reads = [
                operand for operand in operands if idx in expression_idxs(operand)
            ]
            zeros = [
                self._read_cost(read, order, idx, statements)
                for read in reads
                if read not in self.ones
            ]
            terms = [
                self._read_cost(read, order, idx, statements)
                for read in reads
                if read in self.ones
            ]
            if zeros:
                terms.append(fold(ffuncs.min, zeros))
            level_cost = fold(ffuncs.add, terms)
            if len(terms) > 1:
                level_cost = call(
                    ffuncs.min, level_cost, self._extent(reads, order, idx, statements)
                )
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
        return self._level_cost(read, idx, idx == order[-1], statements)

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
                definition, extent = define_extent(
                    tns, level, self.formats, f"{tns.name}_size"
                )
                count = Access(extent, ())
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
            self.sizes[tns, axis] = Access(extent, ())
        return self.sizes[tns, axis]

    def _level_cost(
        self, access: Access, idx: Index, innermost: bool, statements: list[Node]
    ) -> Expression:
        """The cost of the level of the tensor access reads which idx reads:
        the positions it stores per position the level above it stores, e.g.
        for G[i, j] of Dense(SparseList) at i and j

            G_stored[]
            G_stored_1[]

        This is the extent of a dense level. The innermost level of a
        countable dense tensor is registered, so its count is read as its
        entries which are not fill. A dense level read by the innermost loop
        iterates every position, as it filters nothing, so it costs its size
        instead."""
        tns = access.tns
        level = access.idxs.index(idx)
        if (
            innermost
            and tns not in self.alternates
            and level_names(self.formats[tns])[level] == "Dense"
        ):
            return self._size(tns, level, statements)
        if (
            self.registry is not None
            and tns in self.countable
            and level == self.formats[tns].ndim - 1
        ):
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
