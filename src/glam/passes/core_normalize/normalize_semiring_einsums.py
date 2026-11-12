"""Hoist the operands of the einsums in loops which are not accesses into
tensors of their own, so each is a semiring einsum A[out] f= g(B1, B2, ...)
whose operands Bk have fill either 0_S, the annihilator of g which is the
identity of f, or 1_S, the identity of g. The cost of each operand is then the
cost of a tensor, e.g. the BFS frontier update

    frontier[j] or= frontier[i] and G[i, j] and not visited[j]

becomes

    n = size(visited, 0)
    unvisited = Tensor(n[])
    unvisited[j] = not visited[j]
    frontier[j] or= frontier[i] and G[i, j] and unvisited[j]

where unvisited is Dense, holding not false, the identity of and. An operand
whose fill is dynamic, or neither 0_S nor 1_S, is hoisted with fill 1_S, as a
dense tensor is costed by its extent whatever its fill. An overwrite
A[out] = g(B1, B2, ...) takes the fills of g alone. An in-place update
A[out] f= e(B[out]) of a boolean B, which reads one operand, has e hoisted
with f as its g, so the entries it keeps are costed by those B stores. A statement is only
rewritten when it is then a semiring einsum, which push-pull and format
swapping cost. The definitions of the hoisted tensors hold the g of the
statement reading them under SEMIRING_OPERAND, so
InlineSemiringBooleanOperands can inline those of booleans back once they are
costed.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from finch.algebra import ffuncs, init_value, is_annihilator, is_identity, np_dtype
from finch.algebra.algebra import FinchOperatorFType
from finch.symbolic import gensym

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
    While,
    FunctionCall,
    TENSOR,
)
from ...ir.formats import fiber_ftype
from ..core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from ..core_analyze.push_pull_analysis import (
    flatten_operands,
    operand_fill,
    operand_groups,
)
from ..passes import Pass, GlamPassContext
from ..utils import define_extent, element_type, expression_accesses, expression_idxs

# The metadata key of the einsums which define hoisted operands, holding the g
# of the statement which reads them.
SEMIRING_OPERAND = "semiring_operand"


def _replace(expression: Expression, old: Expression, new: Expression) -> Expression:
    """expression with each occurrence of old replaced by new."""
    if expression == old:
        return new
    if isinstance(expression, PointwiseCall):
        return replace(
            expression, args=tuple(_replace(arg, old, new) for arg in expression.args)
        )
    return expression


def _hoisted_operands(statement: Einsum) -> tuple[Expression, ...]:
    """The operands of statement which read an index but are not accesses."""
    return tuple(
        dict.fromkeys(
            operand
            for operand in flatten_operands(statement.arg)
            if expression_idxs(operand) and not isinstance(operand, Access)
        )
    )


def evaluate_at(expression: Expression, access: Access, value: bool) -> Any:
    """expression where access holds value, or None if it reads anything
    but literals and access."""
    match expression:
        case Literal(val):
            return val
        case Access() if expression == access:
            return value
        case PointwiseCall(Literal(op), args):
            vals = [evaluate_at(arg, access, value) for arg in args]
            return None if any(val is None for val in vals) else op(*vals)
        case _:
            return None


def is_monoid(op: Any) -> bool:
    """Whether op is associative and has an identity, as the g of a
    semiring."""
    fty = op.ftype
    return (
        fty.is_associative
        and type(fty).init_value is not FinchOperatorFType.init_value
    )


def is_einsum_in_loop(statement: Any, loop_dependence) -> bool:
    """Whether statement is an Einsum in a loop of a call of a monoid."""
    return (
        isinstance(statement, Einsum)
        and not statement.is_store
        and isinstance(statement.arg, PointwiseCall)
        and is_monoid(statement.arg.op.val)
        and loop_dependence.loop_info.get_loop_for_stmt(statement) is not None
    )


def is_update_in_loop(statement: Any, loop_dependence) -> bool:
    """Whether statement is an in-place X[idxs] f= e in a loop, f a monoid
    and e a call which is not of a monoid, so it has one operand."""
    return (
        isinstance(statement, Einsum)
        and not statement.is_store
        and statement.is_inplace
        and is_monoid(statement.op.val)
        and isinstance(statement.arg, PointwiseCall)
        and not is_monoid(statement.arg.op.val)
        and loop_dependence.loop_info.get_loop_for_stmt(statement) is not None
    )


class NormalizeSemiringEinsums(Pass[Function]):
    """Pass that hoists the operands of the einsums in loops which are not
    accesses, making them semiring einsums."""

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
                case Einsum() if is_einsum_in_loop(statement, self.loop_dependence):
                    statements.extend(self._normalize(statement))
                case Einsum() if is_update_in_loop(statement, self.loop_dependence):
                    statements.extend(self._normalize_update(statement))
                case _:
                    statements.append(statement)
        return tuple(statements)

    def _fill(self, operand: Expression, g: Any) -> Any:
        """The fill of the tensor operand is hoisted into: its value where
        the tensors it reads hold their fill when that is 0_S or 1_S of g, and
        1_S otherwise."""
        fill = operand_fill(operand, self.formats)
        if fill is not None and (
            is_identity(g.ftype, fill) or is_annihilator(g.ftype, fill)
        ):
            return fill
        types = {alias: fmt.element_type for alias, fmt in self.formats.items()}
        dtype = element_type(operand, types)
        return np_dtype(dtype).type(init_value(g.ftype, dtype))

    def _normalize(self, statement: Einsum) -> list[Node]:
        """statement with its operands which are not accesses hoisted, after
        their definitions, or statement alone if it would not be a semiring
        einsum or has no such operands."""
        operands = _hoisted_operands(statement)
        if not operands:
            return [statement]
        g = statement.arg.op.val
        formats = dict(self.formats)
        arg = statement.arg
        hoisted = []
        for operand in operands:
            idxs = expression_idxs(operand)
            tns = Alias(gensym("semiring_operand"))
            formats[tns] = fiber_ftype(("Dense",) * len(idxs), self._fill(operand, g))
            arg = _replace(arg, operand, Access(tns, idxs))
            hoisted.append((tns, idxs, operand))
        rewritten = replace(statement, arg=arg)
        if operand_groups(rewritten, formats) is None:
            return [statement]
        self.changed = True
        statements: list[Node] = []
        for tns, idxs, operand in hoisted:
            self.formats[tns] = formats[tns]
            statements.extend(self._define(tns, idxs, operand, g))
        statements.append(rewritten)
        return statements

    def _normalize_update(self, statement: Einsum) -> list[Node]:
        """An in-place X[idxs] f= e(Y[idxs]) of a boolean Y with e hoisted
        into an operand f reads, after its definition, so the update is
        costed as a semiring einsum of f. Only such an e is hoisted, which
        InlineSemiringBooleanOperands inlines back, e.g.

            unvisited[i] and= not frontier[i]

        becomes

            n = size(frontier, 0)
            semiring_operand = Tensor(n[])
            semiring_operand[i] = not frontier[i]
            unvisited[i] and= semiring_operand[i]
        """
        operand = statement.arg
        accesses = set(expression_accesses(operand))
        if len(accesses) != 1:
            return [statement]
        (access,) = accesses
        if (
            access.idxs != statement.idxs
            or np_dtype(self.formats[access.tns].element_type) != np.bool_
            or evaluate_at(operand, access, False) is None
        ):
            return [statement]
        f = statement.op.val
        idxs = statement.idxs
        tns = Alias(gensym("semiring_operand"))
        self.formats[tns] = fiber_ftype(("Dense",) * len(idxs), self._fill(operand, f))
        self.changed = True
        return [
            *self._define(tns, idxs, operand, f),
            replace(statement, arg=Access(tns, idxs)),
        ]

    def _define(
        self, tns: Alias, idxs: tuple[Index, ...], operand: Expression, g: Any
    ) -> list[Node]:
        """The statements which create tns with the extents of the indices
        operand reads and define it as operand, read by g, e.g.

            #init_arg = size(visited, 0)
            unvisited = Tensor(#init_arg[])
            unvisited[j] = not visited[j]
        """
        statements: list[Node] = []
        extents = []
        accesses = expression_accesses(operand)
        for idx in idxs:
            access = next(a for a in accesses if idx in a.idxs)
            level = access.idxs.index(idx)
            extent, scalar = define_extent(access.tns, level, self.formats)
            statements.append(extent)
            extents.append(scalar)
        statements.append(FunctionCall(tns, Literal(TENSOR), tuple(extents)))
        statements.append(
            Einsum(
                Literal(ffuncs.overwrite),
                tns,
                idxs,
                operand,
                metadata=((SEMIRING_OPERAND, g),),
            )
        )
        return statements
