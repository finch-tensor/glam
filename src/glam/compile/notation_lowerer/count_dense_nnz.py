"""Make a kernel block count the entries of the registered dense tensors it
writes which are not fill.

Each tensor X of the DenseNnzRegistry has a hidden count, which the kernel
blocks writing X return, so nnz(X) can read it. No statement of the program
writes the count. Here each statement writing X sets it from 0:

    1. a pointwise write of X, or a reduction whose reduced loops are the
       innermost and short-circuit, adds X[out] != fill to the count as it
       writes each entry, which NotationLowerer lowers in the same loop. A
       position the loops skip keeps the fill X is declared with, so the
       count is exact.
    2. an in-place boolean update X[idxs] logical_and= e or logical_or= e of
       X with fill false stays in place, after a loop which applies the
       count of the entries it changes to the count of X:

           X_nnz_count[] add= neg(X[idxs] && !e)    # logical_and=
           X_nnz_count[] add= !X[idxs] && e         # logical_or=

       Both iterate only the entries e can change, such as the entries of a
       sparse frontier, so neither touches every entry of X (see
       inplace_count_change).
    3. any other in-place update X[idxs] f= e reads X while writing it, which
       a Finch loop cannot, so it writes a fresh X_next[idxs] = f(X[idxs], e)
       counted as in 1. The statements after it read X_next, and the block
       returns X_next as X, so the storage of X goes back to the free pool.
    4. any other write of X, such as a reduction whose reduced loop is outside
       a loop over X, a masked write or a store, counts X after it
       in the same kernel:

           X_nnz_count[] += X[i0, ...] != fill

remove_redundant_copies drops copies X[i...] = Y[i...] out of the block. When
X takes the tensor of Y, before the call or as the alias the block returns, X
takes the count of Y too, or a count of X when Y is not registered.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from finch.algebra import TensorFType, ffuncs
from finch.symbolic import PostOrderDFS, gensym

from ...ir.core_nodes import Access, Alias, PointwiseCall, Einsum, Expression, Index, Literal
from ...ir.operators import argmin
from ...passes.core_optimize.loop_ordering import LOOP_ORDER
from ...passes.dense_nnz import NNZ_COUNT_FORMAT, DenseNnzRegistry
from ...passes.utils import Statements, masked_write, reduced_idxs
from .remove_redundant_copies import rename_operands
from .short_circuit import is_short_circuit_eligible

# The init of a count, which add reduces into.
COUNT_INIT = np.int64(0)


def _copy_count(dst: Alias, src: Alias) -> Einsum:
    """dst[] = src[]."""
    return Einsum(Literal(ffuncs.overwrite), dst, (), Access(src, ()))


def recount(
    count: Alias, tns: Alias, ftypes: Mapping[Alias, TensorFType]
) -> Einsum:
    """count[] += tns[i0, ...] != fill, in the storage order of tns."""
    fmt = ftypes[tns]
    idxs = tuple(Index(f"i{k}") for k in range(fmt.ndim))
    non_fill = PointwiseCall(
        Literal(ffuncs.ne), (Access(tns, idxs), Literal(fmt.fill_value.value))
    )
    return Einsum(
        Literal(ffuncs.add), count, (), non_fill, metadata=((LOOP_ORDER, idxs),)
    )


def counts_inline(statement: Einsum, init: Any) -> bool:
    """Whether statement writes each entry of its tensor once, with its final
    value, so it can count the entries as it writes them."""
    if statement.op.val is argmin or masked_write(statement) is not None:
        return False
    if not reduced_idxs(statement):
        return True
    order = statement.get_metadata(LOOP_ORDER)
    return order is not None and is_short_circuit_eligible(statement, init, order)


def _negate(expr: Expression) -> Expression:
    """logical_not(expr), dropping a double negation, so the expression keeps
    the sparsity of an operand which was negated."""
    match expr:
        case PointwiseCall(Literal(op), (inner,)) if op is ffuncs.logical_not:
            return inner
    return PointwiseCall(Literal(ffuncs.logical_not), (expr,))


def inplace_count_change(
    statement: Einsum, ftypes: Mapping[Alias, TensorFType]
) -> tuple[Expression, Any] | None:
    """For an in-place boolean update X[idxs] logical_and= e or logical_or= e
    of X with fill false, the entries it changes and the op, sub or add, which
    applies their count to the count of X; None for any other statement.

    logical_and= clears the entries X[idxs] && !e, and logical_or= sets the
    entries !X[idxs] && e. Either expression is false wherever the update
    leaves X as it is, so counting it iterates the sparsity of e: for
    unvisited[i] logical_and= logical_not(frontier[i]) it counts
    unvisited[i] && frontier[i] over the entries of frontier, while the update
    stays in place, rather than writing and counting a fresh buffer. The
    masks of the update only skip entries it keeps, which the count of the
    changed entries skips too, so the update keeps its masks."""
    if not statement.is_inplace:
        return None
    tns = statement.tns
    fill = ftypes[tns].fill_value.value
    if not isinstance(fill, (bool, np.bool_)) or bool(fill):
        return None
    if any(
        isinstance(node, Access) and node.tns == tns
        for node in PostOrderDFS(statement.arg)
    ):
        return None
    entry = Access(tns, statement.idxs)
    logical_and = Literal(ffuncs.logical_and)
    match statement.op.val:
        case ffuncs.logical_and:
            return PointwiseCall(logical_and, (entry, _negate(statement.arg))), ffuncs.sub
        case ffuncs.logical_or:
            return PointwiseCall(logical_and, (_negate(entry), statement.arg)), ffuncs.add
    return None


def _next_buffer(
    statement: Einsum, holder: Alias, ftypes: dict[Alias, TensorFType]
) -> Einsum:
    """The in-place update statement of the tensor holder holds, as the write
    of a fresh buffer of its format X_next[idxs] = f(holder[idxs], e). Its
    masks skip the entries the update keeps, which the fresh buffer must
    write, so they are dropped."""
    tns = statement.tns
    target = Alias(gensym(f"{tns.name}_next"))
    ftypes[target] = ftypes[tns]
    arg = PointwiseCall(statement.op, (Access(holder, statement.idxs), statement.arg))
    order = statement.get_metadata(LOOP_ORDER)
    metadata = () if order is None else ((LOOP_ORDER, order),)
    return Einsum(
        Literal(ffuncs.overwrite), target, statement.idxs, arg, metadata=metadata
    )


class _Counter:
    """The statements of a block, built in order, counting the registered
    tensors it writes."""

    def __init__(self, registry: DenseNnzRegistry, ftypes: dict[Alias, TensorFType]):
        self.registry = registry
        self.ftypes = ftypes
        self.statements: list[Einsum] = []
        self.inits: list[Any] = []
        # The count each statement counting inline adds to, by id.
        self.counted: dict[int, Alias] = {}
        # The counts set so far, and those read before they are set, which
        # the block takes as arguments.
        self.defined: set[Alias] = set()
        self.inputs: set[Alias] = set()
        # The statement counting each count inline whose count nothing has
        # read since, by id.
        self.unread: dict[Alias, int] = {}

    def emit(self, statement: Einsum, init: Any) -> None:
        self.statements.append(statement)
        self.inits.append(init)

    def set_count(self, count: Alias) -> None:
        """Note that the block sets count from scratch. A statement which
        counted it inline with nothing reading it since no longer counts:
        its count is dead, and Finch cannot lower a second declare of the
        count while the first is still being written."""
        dead = self.unread.pop(count, None)
        if dead is not None:
            del self.counted[dead]
        self.defined.add(count)

    def count_inline(self, statement: Einsum, init: Any, count: Alias) -> None:
        self.set_count(count)
        self.emit(statement, init)
        self.counted[id(statement)] = count
        self.unread[count] = id(statement)

    def read_count(self, count: Alias) -> None:
        """Note that the block reads count, which it takes as an argument
        unless it set it before."""
        self.unread.pop(count, None)
        if count not in self.defined:
            self.inputs.add(count)
            self.ftypes[count] = NNZ_COUNT_FORMAT

    def update_in_place(
        self, statement: Einsum, init: Any, count: Alias, changed: Expression, op: Any
    ) -> None:
        """Emit the in-place update statement, first applying to count, by
        op, the count of the entries changed it changes:

            delta[] add= changed
            count[] add= delta[]          # or add= neg(delta[]) for sub

        A reduction starts from its init, so the entries are counted into a
        fresh delta, which count then takes in place. The update leaves the
        other entries as they are, so the count stays exact."""
        self.read_count(count)
        delta = Alias(gensym(f"{statement.tns.name}_nnz_delta"))
        self.ftypes[delta] = NNZ_COUNT_FORMAT
        order = statement.get_metadata(LOOP_ORDER)
        metadata = () if order is None else ((LOOP_ORDER, order),)
        self.emit(
            Einsum(Literal(ffuncs.add), delta, (), changed, metadata=metadata),
            COUNT_INIT,
        )
        term: Expression = Access(delta, ())
        if op is ffuncs.sub:
            term = PointwiseCall(Literal(ffuncs.neg), (term,))
        self.emit(
            Einsum(
                Literal(ffuncs.add), count, (), term, metadata=((LOOP_ORDER, ()),)
            ),
            None,
        )
        self.emit(statement, init)
        self.defined.add(count)

    def recount(self, count: Alias, tns: Alias) -> None:
        self.set_count(count)
        self.emit(recount(count, tns, self.ftypes), COUNT_INIT)

    def copy_count(self, dst: Alias, src: Alias, holder: Alias) -> None:
        """Set the count of dst from that of src, or else by counting the
        tensor holder."""
        count = self.registry.count(dst)
        source = self.registry.count(src)
        if source is None:
            self.recount(count, holder)
            return
        self.read_count(source)
        self.set_count(count)
        self.emit(_copy_count(count, source), None)


def count_dense_nnz(
    statements: Statements,
    inits: tuple[Any, ...],
    produces: tuple[Alias, ...],
    returns: tuple[Alias, ...],
    ftypes: dict[Alias, TensorFType],
    swaps: tuple[tuple[Alias, Alias], ...],
    written: frozenset[Alias],
    registry: DenseNnzRegistry,
) -> tuple[
    Statements,
    tuple[Any, ...],
    tuple[Alias, ...],
    tuple[Alias, ...],
    dict[Alias, TensorFType],
    dict[int, Alias],
    frozenset[Alias],
]:
    """The block of statements counting the registered tensors it writes.
    written holds the aliases the block wrote before its copies were removed.

    Returns the statements and their inits, the aliases the block produces
    and those it returns for them, its counts included, the ftypes of its
    aliases, the count each statement counting inline adds to, by id, and
    the counts the statements define inline rather than as the tensor they
    write, which are not read before."""
    tracked = {tns for tns in written if tns in registry}
    if not tracked:
        return statements, inits, produces, returns, ftypes, {}, frozenset()
    ftypes = dict(ftypes)
    for tns in tracked:
        ftypes[registry.count(tns)] = NNZ_COUNT_FORMAT
    counter = _Counter(registry, ftypes)
    # A destination which takes the tensor of its source before the call
    # takes its count too.
    for dst, src in swaps:
        if dst in tracked:
            counter.copy_count(dst, src, dst)
    # The buffer each tensor updated in place is in, once updated.
    renames: dict[Alias, Alias] = {}
    for statement, init in zip(statements, inits, strict=True):
        statement = rename_operands(statement, renames)
        tns = statement.tns
        if tns not in tracked:
            counter.emit(statement, init)
            continue
        count = registry.count(tns)
        change = (
            inplace_count_change(statement, ftypes)
            if not statement.is_store and tns not in renames
            else None
        )
        if change is not None:
            counter.update_in_place(statement, init, count, *change)
            continue
        holder = renames.pop(tns, tns)
        if statement.is_inplace:
            statement, init = _next_buffer(statement, holder, ftypes), None
            renames[tns] = statement.tns
        if not statement.is_store and counts_inline(statement, init):
            counter.count_inline(statement, init, count)
        else:
            counter.emit(statement, init)
            counter.recount(count, statement.tns)
    # A produced alias returns the last buffer written for the tensor it
    # returns, and one returning another tensor takes its count.
    returned = tuple(renames.get(ret, ret) for ret in returns)
    for alias, ret in zip(produces, returns, strict=True):
        if alias in tracked and ret != alias:
            counter.copy_count(alias, ret, renames.get(ret, ret))
    counts = tuple(registry.count(alias) for alias in produces if alias in tracked)
    return (
        tuple(counter.statements),
        tuple(counter.inits),
        (*produces, *counts),
        (*returned, *counts),
        ftypes,
        counter.counted,
        frozenset(counter.defined - counter.inputs),
    )
