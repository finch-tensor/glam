"""Choose between the two loop orders of a reduction at runtime.

A statement A[out] f= g(M[idx0, idx1], filters...) in a loop reads a loop
invariant matrix M and loop dependent vectors. A filter is an operand of g over a single
index which changes between iterations, e.g. frontier[i] or not visited[j] in
BFS. The cheapest loop order may differ on each iteration. The pass

    1. finds statements: an f= reduction of g over M and at least one filter
       on each of idx0 and idx1, where the fill of each operand is the
       annihilator of g (an intersection merge).

    2. builds the two variants: (1) visit (idx0, idx1) and reads M or (2)
       visit (idx1, idx0) and reads a transpose of M.

    3. replaces the statement with a count of the nonzeros of the filters and
       an if-else which picks (idx1, idx0) when the fewest nonzeros of the
       filters on idx1 is less than that on idx0. When the write is a
       vector, whichever variant visits the reduced index innermost is
       also taken when the filters on that index are denser than 0.1.

The aliases the rewrite introduces are created right above the statements
which write them. LoopInvariantCodeMotion moves the transpose out of loops.

DISCLAIMER:
The pass assumes the statement reads a single loop invariant tensor, a matrix.
A statement which mixes loop invariant vectors and matrices could be brought
into this form by hoisting their product out of the loop, but the pass does
not do so and leaves such statements unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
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
    is_dense_sparse_list,
    scalar_format,
    substitute,
)
from .loop_ordering import LOOP_ORDER


@dataclass(frozen=True)
class Candidate:
    """A statement whose loop order is chosen at runtime."""

    statement: Einsum
    loop_invariant_matrix: Access
    filters_idx0: tuple[Expression, ...]
    filters_idx1: tuple[Expression, ...]

    @classmethod
    def from_statement(
        cls, statement: Einsum, loop_dependence: LoopDependenceInfo
    ) -> Candidate:
        assert isinstance(statement.arg, Call)
        loop_dependent = loop_dependence.get_loop_dependent_args(statement)
        loop_invariant_matrix = next(
            a for a in expression_accesses(statement.arg) if a.tns not in loop_dependent
        )
        idx0, idx1 = loop_invariant_matrix.idxs
        filters = [
            op for op in _flatten_operands(statement.arg) if op != loop_invariant_matrix
        ]
        return cls(
            statement,
            loop_invariant_matrix,
            tuple(f for f in filters if expression_idxs(f) == (idx0,)),
            tuple(f for f in filters if expression_idxs(f) == (idx1,)),
        )

    @property
    def idx0(self) -> Index:
        return self.loop_invariant_matrix.idxs[0]

    @property
    def idx1(self) -> Index:
        return self.loop_invariant_matrix.idxs[1]


def _flatten_operands(call: Call) -> tuple[Expression, ...]:
    """The args of call, with nested calls of the same op flattened, e.g.
    and(and(x, y), z) gives (x, y, z)."""
    return tuple(
        operand
        for arg in call.args
        for operand in (
            _flatten_operands(arg)
            if isinstance(arg, Call) and arg.op == call.op
            else (arg,)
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
    """Stage 1: whether statement is an f= reduction of g in a loop over a
    single loop invariant matrix M[idx0, idx1] and loop dependent filters, each
    over idx0 or idx1, with at least one filter on each. The write has at most
    one index, and g merges its args by intersection."""
    if (
        not isinstance(statement, Einsum)
        or statement.op.val is ffuncs.overwrite
        or not isinstance(statement.arg, Call)
        or loop_dependence.loop_info.get_loop_for_stmt(statement) is None
    ):
        return False
    operands = _flatten_operands(statement.arg)
    g = statement.arg.op.val
    if not all(_is_intersection_operand(g, operand, formats) for operand in operands):
        return False
    loop_dependent = loop_dependence.get_loop_dependent_args(statement)
    invariant = {
        a for a in expression_accesses(statement.arg) if a.tns not in loop_dependent
    }
    if len(invariant) != 1:
        return False
    (loop_invariant_matrix,) = invariant
    # Each other operand is a filter over exactly one index of the matrix, and
    # each index of the matrix has a filter. An operand which reads the matrix
    # has both of its indices, so it is not a filter.
    filter_idxs = {
        expression_idxs(operand)
        for operand in operands
        if operand != loop_invariant_matrix
    }
    return (
        len(statement.idxs) <= 1
        and len(set(loop_invariant_matrix.idxs)) == 2
        and filter_idxs == {(idx,) for idx in loop_invariant_matrix.idxs}
    )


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


def storage_order_variant(candidate: Candidate) -> Einsum:
    """Stage 2: candidate in the order (idx0, idx1), which reads M."""
    return _with_loop_order(candidate.statement, (candidate.idx0, candidate.idx1))


def transposed_variant(
    candidate: Candidate, formats: dict[Alias, TensorFType]
) -> tuple[Node, ...]:
    """Stage 2: candidate in the order (idx1, idx0), which reads a transpose of
    M, preceded by the statements which create the transpose. A
    Dense(SparseList) M is transposed by a custom kernel, and any other M by
    a copy. The format of the transpose is added to formats."""
    idx0, idx1 = candidate.idx0, candidate.idx1
    source = candidate.loop_invariant_matrix.tns
    fresh = Alias(gensym(f"{source.name}_T"))
    formats[fresh] = formats[source]
    statement = candidate.statement
    transpose = Access(fresh, (idx1, idx0))
    arg = substitute(statement.arg, candidate.loop_invariant_matrix, transpose)
    variant = _with_loop_order(replace(statement, arg=arg), (idx1, idx0))
    if is_dense_sparse_list(formats[source]):
        call = CustomKernelCall(fresh, Literal("transpose"), (source,))
        return call, variant
    rows, rows_extent = _define_extent(source, 1, formats)
    cols, cols_extent = _define_extent(source, 0, formats)
    copy = Einsum(
        Literal(ffuncs.overwrite), fresh, (idx1, idx0), candidate.loop_invariant_matrix
    )
    return rows, cols, Allocation(fresh, (rows_extent, cols_extent)), copy, variant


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
                    self.changed = True
                    candidate = Candidate.from_statement(statement, self.loop_dependence)
                    self._insert_push_pull(candidate, statements)
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _insert_push_pull(self, candidate: Candidate, statements: list[Node]) -> None:
        nnz_idx1 = self._fewest_nonzeros(candidate.filters_idx1, statements)
        nnz_idx0 = self._fewest_nonzeros(candidate.filters_idx0, statements)
        condition: Expression = Call(Literal(ffuncs.lt), (nnz_idx1, nnz_idx0))
        # Whichever variant visits the reduced index innermost is also taken
        # when the filters on that index are dense.
        if candidate.statement.idxs == (candidate.idx1,):
            # The transposed variant, (idx1, idx0), reduces idx0 innermost.
            dense = self._is_dense(nnz_idx0, candidate.filters_idx0, statements)
            condition = Call(Literal(ffuncs.logical_or), (dense, condition))
        elif candidate.statement.idxs == (candidate.idx0,):
            # The storage order variant, (idx0, idx1), reduces idx1 innermost.
            dense = self._is_dense(nnz_idx1, candidate.filters_idx1, statements)
            sparse = Call(Literal(ffuncs.logical_not), (dense,))
            condition = Call(Literal(ffuncs.logical_and), (sparse, condition))
        flag = Alias(gensym("push_pull_condition"))
        self.formats[flag] = scalar_format(condition, self.formats)
        statements.append(Einsum(Literal(ffuncs.overwrite), flag, (), condition))
        transposed = transposed_variant(candidate, self.formats)
        storage_order = (storage_order_variant(candidate),)
        statements.append(IfElse(Access(flag, ()), transposed, storage_order))

    def _fewest_nonzeros(
        self, filters: tuple[Expression, ...], statements: list[Node]
    ) -> Expression:
        """The fewest nonzeros of filters, each counted into a scalar by a
        statement appended to statements."""
        first, *rest = [self._count_nonzeros(f, statements) for f in filters]
        fewest: Expression = first
        for nnz in rest:
            fewest = Call(Literal(ffuncs.min), (fewest, nnz))
        return fewest

    def _is_dense(
        self, nnz: Expression, filters: tuple[Expression, ...], statements: list[Node]
    ) -> Expression:
        """Whether nnz over the extent of the first filter exceeds 0.1."""
        (vector, *_) = expression_accesses(filters[0])
        definition, extent = _define_extent(vector.tns, 0, self.formats)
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
