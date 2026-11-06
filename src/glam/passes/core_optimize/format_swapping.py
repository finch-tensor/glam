"""Keep a tensor of two formats in whichever suits its density.

A tensor X declared with the formats fmt1 | fmt2, one dense and one sparse,
is held in X, of fmt1, until FormatSwappingAnalysisPass finds a loop in which
it is swapped. Before the loop, a buffer X_alt of fmt2 is created, and a flag
records whether the dense buffer holds X. The loop is peeled as ActiveSetPass
peels it, so its first iteration B1 runs unchanged on X. In the rest B2,

    1. each write of X writes the buffer holding X, then tests the density
       of what it wrote. When more than the format_swap_density of the
       metadata, 0.1 by default, of the entries of X are not fill, X
       belongs in the dense buffer, and otherwise in the sparse one. If it
       belongs in the other buffer, it is copied there, and the flag is
       updated.
    2. the statements reading X run in one branch on the flag, from the
       first to the last of them between two writes, reading the buffer
       holding X.

e.g. for X of Dense(Dense) | Dense(SparseList)

    X[i, j] min= Y[i, j]
    s[] += X[i, j]

becomes

    if X_in_dense[]
        X[i, j] min= Y[i, j]
        X_nnz[] += X[i0, i1] != fill
        X_use_dense[] = X_nnz[] > 0.1 * (size(X, 0) * size(X, 1))
        X_to_sparse[] = not X_use_dense[]
        if X_to_sparse[]
            X_alt[i0, i1] = X[i0, i1]
        end
    else
        X_alt[i, j] min= Y[i, j]
        X_stored = stored(X_alt, 1)
        X_use_dense[] = X_stored[] > 0.1 * size(X_alt, 1)
        if X_use_dense[]
            X[i0, i1] = X_alt[i0, i1]
        end
    end
    X_in_dense[] = X_use_dense[]
    if X_in_dense[]
        s[] += X[i, j]
    else
        s[] += X_alt[i, j]
    end

After the loop, X is copied back from X_alt if X_alt holds it.

The pass runs in normalization, on the tensors the user declares, and
after ActiveSetPass, on the active sets it declares. Each tensor is swapped
by the first run which sees its formats.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import ffuncs
from finch.compile import size
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Break,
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
    Return,
    While,
)
from ...ir.formats import fiber_ftype, level_names
from ..core_analyze.format_swapping_analysis import FormatSwappingAnalysisPass
from ..core_analyze.monotone_swap_analysis import MonotoneSwapAnalysisPass
from ..core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ..core_analyze.verify_custom_constructors import STORED_FORMAT
from ..passes import GlamPassContext, Pass
from ..utils import clone, define_extent, nested_statements, rename, rename_reads

# The metadata key of the fraction of the entries of a tensor which are not
# fill above which it is kept in its dense format, and its default.
FORMAT_SWAP_DENSITY = "format_swap_density"
DEFAULT_FORMAT_SWAP_DENSITY = 0.1

FLAG_FORMAT = fiber_ftype((), np.False_)
COUNT_FORMAT = fiber_ftype((), np.int64(0))

# A swapped tensor, its dense and sparse buffers, one of which is the tensor,
# and the flag of whether the dense buffer holds it.
Swap = tuple[Alias, Alias, Alias, Alias]


def _scalar(alias: Alias) -> Access:
    return Access(alias, ())


def _call(op: Any, *args: Expression) -> Call:
    return Call(Literal(op), args)


def _overwrite(tns: Alias, idxs: tuple[Index, ...], arg: Expression) -> Einsum:
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


def _reads(statement: Node) -> set[Alias]:
    """The aliases statement reads, with the conditions of its loops and
    branches."""
    reads: set[Alias] = set()
    for inner in nested_statements((statement,)):
        match inner:
            case While(cond, _) | IfElse(cond, _, _):
                reads |= get_variables_in_expr(cond)
            case _:
                reads |= get_variables_in_stmt(inner)
    return reads


def _writes(statement: Node) -> set[Alias]:
    return {
        alias
        for inner in nested_statements((statement,))
        for alias in get_definitions_in_stmt(inner)
    }


def rename_statement(statement: Node, renames: dict[Alias, Alias]) -> Node:
    """statement, and the statements nested in it, reading the aliases
    renames maps instead of its keys."""
    match statement:
        case While(cond, bodies):
            return replace(
                statement,
                cond=rename(cond, renames),
                bodies=tuple(rename_statement(s, renames) for s in bodies),
            )
        case FixpointLoop(tnss, bodies):
            return replace(
                statement,
                tnss=tuple(renames.get(tns, tns) for tns in tnss),
                bodies=tuple(rename_statement(s, renames) for s in bodies),
            )
        case IfElse(cond, if_bodies, else_bodies):
            return replace(
                statement,
                cond=rename(cond, renames),
                if_bodies=tuple(rename_statement(s, renames) for s in if_bodies),
                else_bodies=tuple(rename_statement(s, renames) for s in else_bodies),
            )
        case Return(args):
            return replace(statement, args=tuple(renames.get(a, a) for a in args))
        case _:
            return rename_reads(statement, renames)


def _on_buffer(statement: Einsum, tns: Alias, buffer: Alias) -> Einsum:
    """statement writing and reading buffer in place of tns."""
    return replace(rename_statement(statement, {tns: buffer}), tns=buffer)


def _split_at_writes(
    bodies: tuple[Node, ...], tns: Alias
) -> list[tuple[Einsum | IfElse | None, list[Node]]]:
    """bodies split at the statements writing tns, Einsums and branches
    holding them, as (write, statements up to the next write) pairs. The
    statements before the first write have no write."""
    chunks: list[tuple[Einsum | IfElse | None, list[Node]]] = [(None, [])]
    for statement in bodies:
        if tns in _writes(statement):
            chunks.append((statement, []))
        else:
            chunks[-1][1].append(statement)
    return chunks


def _reader_span(
    statements: list[Node], tns: Alias
) -> tuple[list[Node], list[Node], list[Node]]:
    """statements split into those before the first reading tns, those from
    it to the last reading tns, and those after."""
    positions = [k for k, s in enumerate(statements) if tns in _reads(s)]
    if not positions:
        return statements, [], []
    first, last = positions[0], positions[-1] + 1
    return statements[:first], statements[first:last], statements[last:]


class FormatSwapping(Pass[Function]):
    """Pass that keeps tensors of two formats in the one suiting their
    density in the loops which write them."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.swaps = context.get_result(FormatSwappingAnalysisPass)
        # The tensors of each loop which, once dense, stay dense in it, when
        # MonotoneSwapAnalysisPass has run.
        try:
            self.monotone = context.get_result(MonotoneSwapAnalysisPass)
        except LookupError:
            self.monotone = {}
        self.stays_dense: set[Alias] = set()
        # Each tensor is swapped by the first FormatSwapping which sees its
        # formats, so a later one leaves the loops this one swaps.
        context.alternate_formats.clear()
        if not self.swaps:
            return program
        self.formats = context.formats
        self.recomputed = context.recomputed
        self.density = context.metadata.get(
            FORMAT_SWAP_DENSITY, DEFAULT_FORMAT_SWAP_DENSITY
        )
        program = replace(program, body=Body(self._rewrite(program.body.bodies)))
        context.rebuild_cfg(program)
        return program

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[Node, ...]:
        statements: list[Node] = []
        for statement in bodies:
            match statement:
                case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                    loop = replace(statement, bodies=self._rewrite(loop_bodies))
                    if id(statement) in self.swaps:
                        self.stays_dense = self.monotone.get(id(statement), set())
                        statements.extend(self._swap(loop, self.swaps[id(statement)]))
                    else:
                        statements.append(loop)
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            statement,
                            if_bodies=self._rewrite(if_bodies),
                            else_bodies=self._rewrite(else_bodies),
                        )
                    )
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _swap(
        self,
        loop: While | FixpointLoop,
        tensors: list[tuple[Alias, FiberTensorFType, FiberTensorFType]],
    ) -> list[Node]:
        """The buffers and flags of tensors, loop peeled with its later
        iterations writing tensors into the buffers suiting them, and the
        copies of tensors back from their other buffers."""
        statements: list[Node] = []
        copies: list[Node] = []
        bodies = loop.bodies
        for tns, dense_format, sparse_format in tensors:
            swap, created = self._buffers(tns, dense_format, sparse_format)
            statements.extend(created)
            bodies = self._swap_bodies(bodies, swap)
            copies.extend(self._copy_back(swap))
        # The peeled iteration runs in a copy of the loop which breaks after
        # it, so a break in it leaves the loop, as ActiveSetPass peels.
        peeled = (*clone(loop.bodies), replace(loop, bodies=bodies), Break())
        statements.append(replace(loop, bodies=peeled))
        statements.extend(copies)
        return statements

    def _buffers(
        self, tns: Alias, dense_format: FiberTensorFType, sparse_format: FiberTensorFType
    ) -> tuple[Swap, list[Node]]:
        """The swap of tns and the statements creating its other buffer and
        its flag, e.g. for X of Dense(Dense) | Dense(SparseList)

            X_alt = Tensor(size(X, 0), size(X, 1))
            X_in_dense[] = true
        """
        primary_dense = self.formats[tns] == dense_format
        alt = Alias(gensym(f"{tns.name}_alt"))
        self.formats[alt] = sparse_format if primary_dense else dense_format
        statements: list[Node] = []
        extents: list[Expression] = []
        for k in range(self.formats[tns].ndim):
            definition, extent = define_extent(tns, k, self.formats)
            statements.append(definition)
            extents.append(extent)
        statements.append(Allocation(alt, tuple(extents)))
        flag = Alias(gensym(f"{tns.name}_in_dense"))
        self.formats[flag] = FLAG_FORMAT
        statements.append(_overwrite(flag, (), Literal(primary_dense)))
        # The buffers and flag of a tensor each iteration recomputes only hold
        # it, so they are recomputed too.
        if tns in self.recomputed:
            self.recomputed.update((alt, flag))
        dense, sparse = (tns, alt) if primary_dense else (alt, tns)
        return (tns, dense, sparse, flag), statements

    def _swap_bodies(self, bodies: tuple[Node, ...], swap: Swap) -> tuple[Node, ...]:
        """bodies writing the tensor of swap into the buffer holding it,
        moving it to the buffer suiting its density after each write, and
        reading it from the buffer holding it."""
        tns = swap[0]
        statements: list[Node] = []
        for write, following in _split_at_writes(bodies, tns):
            match write:
                case Einsum():
                    statements.extend(self._swap_write(write, swap))
                case IfElse(_, if_bodies, else_bodies):
                    statements.append(
                        replace(
                            write,
                            if_bodies=self._swap_bodies(if_bodies, swap),
                            else_bodies=self._swap_bodies(else_bodies, swap),
                        )
                    )
            statements.extend(self._read_holder(following, swap))
        return tuple(statements)

    @staticmethod
    def _read_holder(statements: list[Node], swap: Swap) -> list[Node]:
        """statements, those from the first to the last reading the tensor
        of swap in one branch on the flag reading the buffer holding it."""
        tns, dense, sparse, flag = swap
        before, readers, after = _reader_span(statements, tns)
        if not readers:
            return before
        branch = IfElse(
            _scalar(flag),
            tuple(rename_statement(s, {tns: dense}) for s in readers),
            tuple(rename_statement(s, {tns: sparse}) for s in readers),
        )
        return [*before, branch, *after]

    def _swap_write(self, statement: Einsum, swap: Swap) -> list[Node]:
        """statement writing the buffer holding its tensor, the density test
        of that buffer, the copy of the tensor into the other buffer when it
        belongs there, and the flag of the buffer holding it."""
        tns, dense, sparse, flag = swap
        use_dense = Alias(gensym(f"{tns.name}_use_dense"))
        self.formats[use_dense] = FLAG_FORMAT
        if tns in self.stays_dense:
            # Its entries which are not fill only grow, so once dense it
            # stays dense, without reading all of it to test its density.
            in_dense = (
                _on_buffer(statement, tns, dense),
                _overwrite(use_dense, (), Literal(True)),
            )
        else:
            to_sparse, negated = self._negated(use_dense, f"{tns.name}_to_sparse")
            in_dense = (
                _on_buffer(statement, tns, dense),
                *self._dense_test(swap, use_dense),
                negated,
                IfElse(_scalar(to_sparse), (self._copy(sparse, dense),), ()),
            )
        in_sparse = (
            _on_buffer(statement, tns, sparse),
            *self._sparse_test(swap, use_dense),
            IfElse(_scalar(use_dense), (self._copy(dense, sparse),), ()),
        )
        return [
            IfElse(_scalar(flag), in_dense, in_sparse),
            _overwrite(flag, (), _scalar(use_dense)),
        ]

    def _negated(self, flag: Alias, name: str) -> tuple[Alias, Einsum]:
        """A fresh flag and the statement setting it to not flag, as a
        branch condition is a scalar."""
        negated = Alias(gensym(name))
        self.formats[negated] = FLAG_FORMAT
        return negated, _overwrite(
            negated, (), _call(ffuncs.logical_not, _scalar(flag))
        )

    def _copy(self, dst: Alias, src: Alias) -> Einsum:
        """dst[i0, ...] = src[i0, ...]."""
        idxs = tuple(Index(f"i{k}") for k in range(self.formats[src].ndim))
        return _overwrite(dst, idxs, Access(src, idxs))

    def _dense_test(self, swap: Swap, use_dense: Alias) -> tuple[Node, ...]:
        """Whether the dense buffer of swap is dense enough to keep, from
        the entries it holds which are not fill, e.g.

            X_nnz[] += X[i0, i1] != fill
            X_use_dense[] = X_nnz[] > 0.1 * (size(X, 0) * size(X, 1))
        """
        tns, dense, _, _ = swap
        fmt = self.formats[dense]
        nnz = Alias(gensym(f"{tns.name}_nnz"))
        self.formats[nnz] = COUNT_FORMAT
        idxs = tuple(Index(f"i{k}") for k in range(fmt.ndim))
        non_fill = _call(ffuncs.ne, Access(dense, idxs), Literal(fmt.fill_value.value))
        extent = _call(size, dense, Literal(0))
        for k in range(1, fmt.ndim):
            extent = _call(ffuncs.mul, extent, _call(size, dense, Literal(k)))
        threshold = _call(ffuncs.mul, Literal(self.density), extent)
        return (
            Einsum(Literal(ffuncs.add), nnz, (), non_fill),
            _overwrite(use_dense, (), _call(ffuncs.gt, _scalar(nnz), threshold)),
        )

    def _sparse_test(self, swap: Swap, use_dense: Alias) -> tuple[Node, ...]:
        """Whether the sparse buffer of swap is dense enough to move to the
        dense buffer, from the entries its innermost level stores per
        position of the level above it,
        e.g.

            X_stored = stored(X_alt, 1)
            X_use_dense[] = X_stored[] > 0.1 * size(X_alt, 1)
        """
        tns, _, sparse, _ = swap
        level = len(level_names(self.formats[sparse])) - 1
        stored = Alias(gensym(f"{tns.name}_stored"))
        self.formats[stored] = STORED_FORMAT
        threshold = _call(
            ffuncs.mul,
            Literal(self.density),
            _call(size, sparse, Literal(level)),
        )
        return (
            CustomConstructor(stored, Literal("stored"), (sparse, Literal(level))),
            _overwrite(use_dense, (), _call(ffuncs.gt, _scalar(stored), threshold)),
        )

    def _copy_back(self, swap: Swap) -> list[Node]:
        """The copy of the tensor of swap from its other buffer, when that
        holds it, e.g. for X of Dense(Dense) | Dense(SparseList)

            X_in_alt[] = not X_in_dense[]
            if X_in_alt[]
                X[i0, i1] = X_alt[i0, i1]
            end
        """
        tns, dense, sparse, flag = swap
        if dense != tns:
            return [IfElse(_scalar(flag), (self._copy(tns, dense),), ())]
        in_alt, negated = self._negated(flag, f"{tns.name}_in_alt")
        return [negated, IfElse(_scalar(in_alt), (self._copy(tns, sparse),), ())]
