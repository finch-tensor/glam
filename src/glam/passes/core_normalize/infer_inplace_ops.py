"""Turn assignments that combine a tensor with itself into in-place updates.

An assignment of the form

    A[idxs] = op(A[idxs], arg)

becomes A[idxs] op= arg when arg has exactly the indices idxs, so the
update reduces over nothing. A[idxs] may only follow other arguments when op
is commutative, and op may only take more than one other argument when it is
associative:

    A[idxs] = op(B[idxs], A[idxs], C[idxs])

becomes A[idxs] op= op(B[idxs], C[idxs]). Only the ops that an op= update
accepts are inferred.
"""

from __future__ import annotations

from finch.algebra import ffuncs, is_associative, is_commutative
from finch.finch_einsum.parser import reduction_ops

from ...ir.core_nodes import (
    Access,
    Body,
    PointwiseCall,
    Einsum,
    Function,
    Literal,
)
from ..passes import Pass, GlamPassContext
from ..utils import Statements

INPLACE_OPS = frozenset(reduction_ops.values())


def infer_inplace_op(statement: Einsum) -> Einsum:
    """statement as an in-place update when it combines its alias with an
    expression over the same indices, and statement otherwise."""
    match statement:
        case Einsum(Literal(ffuncs.overwrite), tns, idxs, PointwiseCall(Literal(op), args)) if (
            not statement.is_store
        ):
            pass
        case _:
            return statement
    lhs = Access(tns, idxs)
    if op not in INPLACE_OPS or lhs not in args:
        return statement
    position = args.index(lhs)
    rest = args[:position] + args[position + 1 :]
    if not rest:
        return statement
    if position > 0 and not is_commutative(op.ftype):
        return statement
    if len(rest) > 1 and not is_associative(op.ftype):
        return statement
    arg = rest[0] if len(rest) == 1 else PointwiseCall(Literal(op), rest)
    if arg.get_idxs() != set(idxs):
        return statement
    return Einsum(Literal(op), tns, idxs, arg)


def infer_inplace_ops(bodies: Statements) -> Statements:
    return tuple(infer_inplace_op(body) for body in bodies)


class InferInplaceOps(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                list(infer_inplace_ops(tuple(block.statements)))
                if cfg.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
