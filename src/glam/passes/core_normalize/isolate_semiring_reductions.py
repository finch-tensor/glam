"""Isolate the operands of semiring reductions into their own statements.

A reduction A[out] f= g(...) where f and g form a semiring keeps only reads,
literals and nested g calls under its top-level g call. Any other call is
computed into a fresh alias first:

    frontier[j] or= frontier[i] and G[j, i] and not visited[j]

becomes

    T[j] = not visited[j]
    frontier[j] or= frontier[i] and G[j, i] and T[j]
"""

from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Call,
    Einsum,
    Expression,
    Function,
    Literal,
)
from ...ir.semirings import SEMIRINGS
from ..cfg_builder import CoreCFGBuilder
from ..passes import Pass, PassContext
from ..utils import Statements, expression_idxs, reduced_idxs


def _is_semiring_reduction(statement: Einsum) -> bool:
    match statement:
        case Einsum(op, _, _, Call(g, _)) if op.val is not ffuncs.overwrite:
            return (op.val, g.val) in SEMIRINGS and bool(reduced_idxs(statement))
    return False


def _isolate(
    expression: Expression, g: Literal, isolated: list[Einsum]
) -> Expression:
    """Replace the calls of ops other than g under expression's g calls."""
    match expression:
        case Call(op, args) if op == g:
            return Call(op, tuple(_isolate(arg, g, isolated) for arg in args))
        # TODO: hack to avoid a dense mask. A negated read stays inline.
        case Call(Literal(op), (Access(),)) if op is ffuncs.logical_not:
            return expression
        case Call():
            alias = Alias(gensym("isolated"))
            idxs = expression_idxs(expression)
            isolated.append(Einsum(Literal(ffuncs.overwrite), alias, idxs, expression))
            return Access(alias, idxs)
    return expression


def isolate_semiring_reductions(bodies: Statements) -> Statements:
    """Rewrite the semiring reductions of a kernel block so their top-level
    call only combines reads, literals and calls of the same op."""
    rewritten: list[Einsum] = []
    for body in bodies:
        isolated: list[Einsum] = []
        if _is_semiring_reduction(body):
            arg = _isolate(body.arg, body.arg.op, isolated)
        if isolated:
            rewritten.extend(isolated)
            rewritten.append(Einsum(body.op, body.tns, body.idxs, arg))
        else:
            rewritten.append(body)
    return tuple(rewritten)


class IsolateSemiringReductionsPass(Pass[Function]):
    def run(self, program: Function, context: PassContext) -> Function:
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                list(isolate_semiring_reductions(tuple(block.statements)))
                if CoreCFGBuilder.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
