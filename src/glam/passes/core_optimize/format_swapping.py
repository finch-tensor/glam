"""Keep a tensor of two formats in whichever suits its density.

A tensor X declared with the formats fmt1 | fmt2, one dense and one sparse,
is held in X, of fmt1, until a loop in which it is swapped. Before the loop,
a buffer X_alt of fmt2 is created, and a flag records whether the dense
buffer holds X. In the loop,

    1. each write of X estimates the entries it leaves which are not fill,
       and writes the dense buffer when more than the format_swap_density of
       the metadata, 0.05 by default, of the entries of X are, and otherwise
       the sparse one. As the estimate over-approximates, a write to the
       sparse buffer keeps X there, while a write to the dense buffer reads
       the entries it left which are not fill, and copies X to the sparse
       buffer unless more than that fraction are. The flag is updated.
    2. the statements reading X run in one branch on the flag, from the
       first to the last of them between two writes, reading the buffer
       holding X.

A tensor X declared with the formats fmt1 | fmt2 is swapped in a loop L when

    1. X is a vector or a matrix, and its two formats have the same fill,
       one dense, Dense or Dense(Dense), while the other is the same around
       an innermost SparseList or SparseByteMap, e.g. SparseList or
       Dense(SparseByteMap),
    2. L is an innermost loop writing X: its body writes X, directly or in
       branches, and no loop nested in it does,
    3. every write of X in L is an Einsum, which writes all of X, so the
       write itself can move X into the other format, and L creates X
       nowhere,
    4. X is defined before L, is not a tensor of L when L is a fixpoint
       loop, and L returns nowhere, so X is copied back after L.

The estimate of a write X[out] f= g(operands...) is the SemiringCost of its
loop order, which bounds the iterations of its innermost loop, at most the
size of X. An in-place update adds the entries X holds, the positions it
stores. The dense buffer is registered in the DenseNnzRegistry, so the
positions it stores are read as its entries which are not fill, which the
kernels writing it count. A write whose operands are not those of a semiring
einsum is estimated as the size of X, and so writes the dense buffer.

e.g. for X of Dense | SparseList, with X[i] = Y[i] and Z[i]

    X[i] = Y[i] and Z[i]
    s[] += X[i]

becomes

    if X_in_dense[]
        X_size = size(X, 0)
        X_est[] = min(max(min(Y_stored[], Z_stored[]), 1), X_size[])
        X_use_dense[] = X_est[] > 0.05 * X_size[]
        if X_use_dense[]
            X[i] = Y[i] and Z[i]
            X_stored = stored(X, 0)
            X_size_1 = size(X, 0)
            X_use_dense[] = X_stored[] > 0.05 * X_size_1[]
            X_to_sparse[] = not X_use_dense[]
            if X_to_sparse[]
                X_alt[i0] = X[i0]
            end
        else
            X_alt[i] = Y[i] and Z[i]
        end
    else
        ... the same, reading X_alt for any read of X
    end
    X_in_dense[] = X_use_dense[]
    if X_in_dense[]
        s[] += X[i]
    else
        s[] += X_alt[i]
    end

After the loop, X is copied back from X_alt if X_alt holds it. X_alt is
only read once a write has moved X into it, as the flag starts on X before
each run of the loop, so X_alt is recorded in the swap_buffers of the
context, whose creations LoopInvariantCodeMotion then moves out of the loops
around the loop, rather than creating X_alt afresh before each run. The pass runs
in finalization, after the loops of each Einsum are ordered, on the tensors
the user declares and the active sets ActiveSetPass declares.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import ffuncs, is_annihilator, is_identity
from finch.symbolic import gensym
from finch.tensor import FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    PointwiseCall,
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
    FunctionCall,
    TENSOR,
)
from ...ir.formats import fiber_ftype, level_names
from ..core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ..passes import GlamPassContext, Pass
from ..utils import (
    SWAPPED_NDIMS,
    define_extent,
    expression_accesses,
    negated_access,
    nested_statements,
    operand_groups,
    rename,
    rename_reads,
    scalar_format,
)
from .loop_ordering import loop_order
from .semiring_cost import SemiringCost, fold, stored_count

# The metadata key of the fraction of the entries of a tensor which are not
# fill above which it is kept in its dense format, and its default.
FORMAT_SWAP_DENSITY = "format_swap_density"
DEFAULT_FORMAT_SWAP_DENSITY = 0.04

FLAG_FORMAT = fiber_ftype((), np.False_)

# A swapped tensor, its dense and sparse buffers, one of which is the tensor,
# and the flag of whether the dense buffer holds it.
Swap = tuple[Alias, Alias, Alias, Alias]

SPARSE_LEVELS = ("SparseList", "SparseByteMap")

# The tensors swapped in each loop, by the id of the loop, with their dense
# and sparse formats.
Swaps = dict[int, list[tuple[Alias, FiberTensorFType, FiberTensorFType]]]


def dense_and_sparse(
    fmts: tuple[FiberTensorFType, ...],
) -> tuple[FiberTensorFType, FiberTensorFType] | None:
    """The dense and sparse formats of fmts when they are the formats of a
    vector or matrix of the same fill, one all Dense and the other Dense
    around an innermost SparseList or SparseByteMap, and None otherwise."""
    if len(fmts) != 2 or fmts[0].fill_value != fmts[1].fill_value:
        return None
    ndim = fmts[0].ndim
    if ndim not in SWAPPED_NDIMS:
        return None
    by_levels = {level_names(fmt): fmt for fmt in fmts}
    outer = ("Dense",) * (ndim - 1)
    dense = by_levels.get((*outer, "Dense"))
    sparse = [by_levels.get((*outer, level)) for level in SPARSE_LEVELS]
    sparse = [fmt for fmt in sparse if fmt is not None]
    if dense is None or not sparse:
        return None
    return dense, sparse[0]


def _loop_writes(bodies: tuple[Node, ...]) -> set[Alias]:
    """The aliases written in the loops nested in bodies."""
    return {
        alias
        for statement in nested_statements(bodies)
        if isinstance(statement, (While, FixpointLoop))
        for inner in nested_statements(statement.bodies)
        for alias in get_definitions_in_stmt(inner)
    }


def _swappable(tns: Alias, loop: While | FixpointLoop, defined: set[Alias]) -> bool:
    """Whether tns may be swapped in loop, given the aliases defined before it."""
    statements = nested_statements(loop.bodies)
    writes = [s for s in statements if tns in get_definitions_in_stmt(s)]
    if not writes or tns not in defined or tns in _loop_writes(loop.bodies):
        return False
    if isinstance(loop, FixpointLoop) and tns in loop.tnss:
        return False
    if any(isinstance(s, Return) for s in statements):
        return False
    return all(isinstance(s, Einsum) and not s.is_store for s in writes)


def _find_swaps(
    bodies: tuple[Node, ...],
    defined: set[Alias],
    candidates: dict[Alias, tuple[FiberTensorFType, FiberTensorFType]],
    swaps: Swaps,
) -> None:
    """Record the swaps of the loops in bodies, where defined holds the
    aliases defined before bodies. Adds the aliases bodies define."""
    for statement in bodies:
        match statement:
            case While(_, loop_bodies) | FixpointLoop(_, loop_bodies):
                swapped = [
                    (tns, *pair)
                    for tns, pair in candidates.items()
                    if _swappable(tns, statement, defined)
                ]
                if swapped:
                    swaps[id(statement)] = swapped
                _find_swaps(loop_bodies, set(defined), candidates, swaps)
            case IfElse(_, if_bodies, else_bodies):
                _find_swaps(if_bodies, set(defined), candidates, swaps)
                _find_swaps(else_bodies, set(defined), candidates, swaps)
        for inner in nested_statements((statement,)):
            defined |= get_definitions_in_stmt(inner)


def find_swaps(
    program: Function,
    alternate_formats: Mapping[Alias, tuple[FiberTensorFType, ...]],
) -> Swaps:
    """The tensors swapped in each loop of program, by the id of the loop."""
    candidates = {
        tns: pair
        for tns, fmts in alternate_formats.items()
        if (pair := dense_and_sparse(fmts)) is not None
    }
    swaps: Swaps = {}
    _find_swaps(program.body.bodies, set(program.args), candidates, swaps)
    return swaps


def _scalar(alias: Alias) -> Access:
    return Access(alias, ())


def _call(op: Any, *args: Expression) -> PointwiseCall:
    return PointwiseCall(Literal(op), args)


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


def _on_buffer(statement: Einsum, tns: Alias, holder: Alias, target: Alias) -> Einsum:
    """statement reading holder and writing target in place of tns."""
    return replace(rename_statement(statement, {tns: holder}), tns=target)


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
    statements: list[Node], aliases: set[Alias]
) -> tuple[list[Node], list[Node], list[Node]]:
    """statements split into those before the first reading any of aliases,
    those from it to the last reading any of them, and those after."""
    positions = [k for k, s in enumerate(statements) if aliases & _reads(s)]
    if not positions:
        return statements, [], []
    first, last = positions[0], positions[-1] + 1
    return statements[:first], statements[first:last], statements[last:]


class FormatSwapping(Pass[Function]):
    """Pass that keeps tensors of two formats in the one suiting their
    density in the loops which write them."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.swaps = find_swaps(program, context.alternate_formats)
        if not self.swaps:
            return program
        self.formats = context.formats
        self.dense_nnz = context.dense_nnz
        self.swap_buffers = context.swap_buffers
        self.alternates = set(context.alternate_formats)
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
        """The buffers and flags of tensors, loop writing tensors into the
        buffers suiting them, and the copies of tensors back from their other
        buffers."""
        statements: list[Node] = []
        copies: list[Node] = []
        bodies = loop.bodies
        for tns, dense_format, sparse_format in tensors:
            swap, created = self._buffers(tns, dense_format, sparse_format)
            statements.extend(created)
            bodies = self._swap_bodies(bodies, swap)
            copies.extend(self._copy_back(swap))
        statements.append(replace(loop, bodies=bodies))
        statements.extend(copies)
        return statements

    def _buffers(
        self, tns: Alias, dense_format: FiberTensorFType, sparse_format: FiberTensorFType
    ) -> tuple[Swap, list[Node]]:
        """The swap of tns and the statements creating its other buffer and
        its flag, e.g. for X of Dense(Dense) | Dense(SparseList)

            n0 = size(X, 0)
            n1 = size(X, 1)
            X_alt = Tensor(n0[], n1[])
            X_in_dense[] = true
        """
        primary_dense = self.formats[tns] == dense_format
        alt = Alias(gensym(f"{tns.name}_alt"))
        self.formats[alt] = sparse_format if primary_dense else dense_format
        self.swap_buffers.add(alt)
        statements: list[Node] = []
        extents: list[Expression] = []
        for k in range(self.formats[tns].ndim):
            definition, extent = define_extent(tns, k, self.formats)
            statements.append(definition)
            extents.append(extent)
        statements.append(FunctionCall(alt, Literal(TENSOR), tuple(extents)))
        flag = Alias(gensym(f"{tns.name}_in_dense"))
        self.formats[flag] = FLAG_FORMAT
        statements.append(_overwrite(flag, (), Literal(primary_dense)))
        # The buffers and flag of a tensor each iteration recomputes only hold
        # it, so they are recomputed too.
        if tns in self.recomputed:
            self.recomputed.update((alt, flag))
        dense, sparse = (tns, alt) if primary_dense else (alt, tns)
        self.dense_nnz.register(dense, self.formats)
        return (tns, dense, sparse, flag), statements

    def _swap_bodies(self, bodies: tuple[Node, ...], swap: Swap) -> tuple[Node, ...]:
        """bodies writing the tensor of swap into the buffer holding it,
        moving it to the buffer suiting its density after each write, and
        reading it from the buffer holding it."""
        tns = swap[0]
        statements: list[Node] = []
        for write, following in _split_at_writes(bodies, tns):
            match write:
                case Einsum() if not write.is_store:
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

    def _read_holder(self, statements: list[Node], swap: Swap) -> list[Node]:
        """statements, those from the first to the last reading the tensor
        of swap in one branch on the flag reading the buffer holding it."""
        tns, dense, sparse, flag = swap
        before, readers, after = _reader_span(statements, {tns})
        if not readers:
            return before
        branch = IfElse(
            _scalar(flag),
            tuple(rename_statement(s, {tns: dense}) for s in readers),
            tuple(rename_statement(s, {tns: sparse}) for s in readers),
        )
        return [*before, branch, *after]

    def _swap_write(self, statement: Einsum, swap: Swap) -> list[Node]:
        """statement writing the buffer its estimate suits, from the buffer
        holding its tensor, and the flag of the buffer holding it. The sizes
        and counts of the booleans its estimates negate are counted once,
        before the estimates."""
        tns, dense, sparse, flag = swap
        use_dense = Alias(gensym(f"{tns.name}_use_dense"))
        self.formats[use_dense] = FLAG_FORMAT
        set_flag = _overwrite(flag, (), _scalar(use_dense))
        self.outer: list[Node] = []
        self.outer_counts: dict[tuple[str, Alias, int], Access] = {}
        # A statement which does not read its tensor writes it alike from
        # either buffer.
        if tns not in get_variables_in_stmt(statement):
            write = self._estimated_write(statement, swap, sparse, use_dense)
            return [*self.outer, *write, set_flag]
        branch = IfElse(
            _scalar(flag),
            self._estimated_write(statement, swap, dense, use_dense),
            self._estimated_write(statement, swap, sparse, use_dense),
        )
        return [*self.outer, branch, set_flag]

    def _estimated_write(
        self, statement: Einsum, swap: Swap, holder: Alias, use_dense: Alias
    ) -> tuple[Node, ...]:
        """statement, with holder holding its tensor, writing the dense
        buffer when its estimate is dense and otherwise the sparse one,
        moving it to the sparse buffer when the dense one holds too few
        entries which are not fill. An in-place update of the dense buffer whose op has the fill as its
        identity is estimated as the size of the tensor, so stays in it."""
        tns, dense, sparse, _ = swap
        if (
            statement.is_inplace
            and holder == dense
            and is_identity(statement.op.val.ftype, self.formats[dense].fill_value)
        ):
            return (
                self._write(statement, tns, dense, dense),
                _overwrite(use_dense, (), Literal(True)),
            )
        statements: list[Node] = []
        entries = self._size(dense, statements)
        written = self._estimate(
            rename_statement(statement, {tns: holder}), holder, dense, statements
        )
        bounded = _call(ffuncs.min, written, entries)
        estimate = Alias(gensym(f"{tns.name}_est"))
        self.formats[estimate] = scalar_format(bounded, self.formats)
        statements.append(_overwrite(estimate, (), bounded))
        threshold = _call(ffuncs.mul, Literal(self.density), entries)
        statements.append(
            _overwrite(use_dense, (), _call(ffuncs.gt, _scalar(estimate), threshold))
        )
        statements.append(
            IfElse(
                _scalar(use_dense),
                (
                    self._write(statement, tns, holder, dense),
                    *self._dense_test(swap, use_dense),
                ),
                (self._write(statement, tns, holder, sparse),),
            )
        )
        return tuple(statements)

    def _write(
        self, statement: Einsum, tns: Alias, holder: Alias, target: Alias
    ) -> Einsum:
        """statement reading holder and writing target in place of tns. An
        in-place update X[idxs] f= e of another buffer than holder is
        target[idxs] = f(holder[idxs], e)."""
        if not statement.is_inplace or holder == target:
            return _on_buffer(statement, tns, holder, target)
        renamed = rename_statement(statement, {tns: holder})
        arg = PointwiseCall(statement.op, (Access(holder, statement.idxs), renamed.arg))
        return replace(renamed, op=Literal(ffuncs.overwrite), tns=target, arg=arg)

    def _size(self, tns: Alias, statements: list[Node]) -> Expression:
        """The entries of tns, the product of its extents. Appends the sizes
        binding the extents to statements."""
        extents = []
        for k in range(self.formats[tns].ndim):
            definition, extent = define_extent(
                tns, k, self.formats, f"{tns.name}_size"
            )
            statements.append(definition)
            extents.append(extent)
        return fold(ffuncs.mul, extents)

    def _estimate(
        self, statement: Einsum, holder: Alias, dense: Alias, statements: list[Node]
    ) -> Expression:
        """The entries statement, reading holder for the tensor it writes,
        leaves which are not fill. An in-place update X[idxs] f= e unions the
        entries holder holds, its size when it is the dense buffer, with
        those of e when the fill is the identity of f, and intersects them
        when it is the annihilator. Appends the counts the estimate reads to
        statements."""
        if not statement.is_inplace:
            return (
                self._cost(statement, statements)
                or self._selected(statement, holder, statements)
                or self._size(holder, statements)
            )
        f = statement.op.val
        fill = self.formats[holder].fill_value
        update = Einsum(Literal(ffuncs.overwrite), holder, statement.idxs, statement.arg)
        cost = self._cost(update, statements, f)
        annihilates = is_annihilator(f.ftype, fill)
        if cost is None and not annihilates:
            return self._size(holder, statements)
        held = self._held(holder, statements)
        # An update the fill annihilates only drops entries, so it keeps at
        # most those holder holds, even when e has no cost.
        if annihilates:
            return held if cost is None else _call(ffuncs.min, held, cost)
        if is_identity(f.ftype, fill):
            return _call(ffuncs.add, held, cost)
        return self._size(holder, statements)

    def _selected(
        self, statement: Einsum, holder: Alias, statements: list[Node]
    ) -> Expression | None:
        """For statement X[idxs] = where(c, v, fill), with fill the fill of X,
        the fewest entries any tensor A holds which bounds where it leaves
        entries which are not fill: A[idxs] when v is A[idxs] and A has fill
        fill, or A[idxs] != a when c is a conjunction with that term and a is
        the fill of A, or A[idxs] itself when c is a conjunction with that
        term and A has fill false, which is A[idxs] != false. None for any
        other statement, or when no tensor bounds it. Appends the counts the
        estimate reads to statements."""
        match statement.arg:
            case PointwiseCall(Literal(op), (cond, value, Literal(other))) if (
                op is ffuncs.where
            ):
                pass
            case _:
                return None
        fill = self.formats[holder].fill_value.value
        if not np.array_equal(other, fill):
            return None
        bounds: list[Alias] = []
        if self._holds_fill(value, statement.idxs, fill):
            bounds.append(value.tns)
        for term in self._conjuncts(cond):
            match term:
                case Access() as access if self._holds_fill(
                    access, statement.idxs, False
                ):
                    # A mask A[idxs] of fill false holds wherever it is true.
                    bounds.append(access.tns)
                case PointwiseCall(Literal(ne), (Access() as access, Literal(a))) | PointwiseCall(
                    Literal(ne), (Literal(a), Access() as access)
                ) if ne is ffuncs.ne and self._holds_fill(
                    access, statement.idxs, a
                ):
                    bounds.append(access.tns)
        if not bounds:
            return None
        return fold(
            ffuncs.min,
            [self._held(tns, statements) for tns in dict.fromkeys(bounds)],
        )

    def _holds_fill(self, expression: Expression, idxs: tuple[Index, ...], fill: Any) -> bool:
        """Whether expression is A[idxs] for a tensor A of fill fill."""
        if not isinstance(expression, Access) or expression.idxs != idxs:
            return False
        fmt = self.formats.get(expression.tns)
        return (
            fmt is not None
            and fmt.ndim == len(idxs)
            and np.array_equal(fmt.fill_value.value, fill)
        )

    @staticmethod
    def _conjuncts(expression: Expression) -> list[Expression]:
        """The terms of expression, when it is a conjunction, or expression."""
        match expression:
            case PointwiseCall(Literal(op), args) if op is ffuncs.logical_and:
                return [term for arg in args for term in FormatSwapping._conjuncts(arg)]
        return [expression]

    def _held(self, tns: Alias, statements: list[Node]) -> Expression:
        """The positions tns stores, the product of those each of its levels
        stores per position above. Appends the counts to statements."""
        counts = []
        for level in range(self.formats[tns].ndim):
            constructor, count = stored_count(tns, level, self.formats)
            statements.append(constructor)
            counts.append(count)
        return fold(ffuncs.mul, counts)

    def _cost(
        self, statement: Einsum, statements: list[Node], op: Any = None
    ) -> Expression | None:
        """The SemiringCost of the loop order of statement, which is not in
        place, or None unless it is a semiring einsum reading a tensor, or the
        negation of a boolean when op, the f of the update statement is the e
        of, is and. Appends the counts the cost reads to statements, and the sizes
        and counts of the negated booleans to self.outer."""
        if not any(access.idxs for access in expression_accesses(statement.arg)):
            return None
        match statement.arg:
            case Access():
                ones = frozenset()
            case PointwiseCall() if negated_access(statement.arg, self.formats):
                ones = frozenset() if op is ffuncs.logical_and else None
            case PointwiseCall():
                ones = operand_groups(statement, self.formats)
            case _:
                ones = None
        if ones is None:
            return None
        cost = SemiringCost(
            statement,
            ones,
            self.formats,
            {},
            self.alternates,
            {},
            outer=self.outer,
            outer_counts=self.outer_counts,
        )
        return cost.order_cost(loop_order(statement), statements)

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
        """Whether the dense buffer of swap holds enough entries which are
        not fill to keep its tensor, which otherwise moves to the sparse
        buffer. The positions the dense buffer stores are read as its
        registered nnz, e.g.

            X_stored = stored(X, 0)
            X_stored_1 = stored(X, 1)
            X_size = size(X, 0)
            X_size_1 = size(X, 1)
            X_use_dense[] = X_stored[] * X_stored_1[] > 0.05 * (X_size[] * X_size_1[])
            X_to_sparse[] = not X_use_dense[]
            if X_to_sparse[]
                X_alt[i0, i1] = X[i0, i1]
            end
        """
        tns, dense, sparse, _ = swap
        statements: list[Node] = []
        held = self._held(dense, statements)
        threshold = _call(ffuncs.mul, Literal(self.density), self._size(dense, statements))
        to_sparse, negated = self._negated(use_dense, f"{tns.name}_to_sparse")
        return (
            *statements,
            _overwrite(use_dense, (), _call(ffuncs.gt, held, threshold)),
            negated,
            IfElse(_scalar(to_sparse), (self._copy(sparse, dense),), ()),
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
