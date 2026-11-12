"""Lower the GraphBLAS multiplies first, second and secondi.

A GraphBLAS multiply only applies where both of its operands are stored, so

    y[i] min= second(A[i, k], x[k])

reduces x[k] over the k stored in row i of A and in x. Each call is
rewritten to a where call over that condition, whose other branch is the
identity of the statement's op, so the entries where an operand is not stored
change nothing:

    y[i] min= where(not_same(A[i, k], fill(A)) and not_same(x[k], fill(x)),
                    x[k], identity(min))

An operand is stored where it differs from the fill of its tensor, so a stored
value equal to the fill is treated as not stored. Scalars and other
expressions are always stored. An overwrite takes the fill of the tensor it
writes for the entries where an operand is not stored. secondi(a, b) is the
first index of the access b, which lowers to index_of(b).
"""

from __future__ import annotations

from finch.algebra import ffuncs, init_value

from ...ir.core_nodes import Access, Body, PointwiseCall, Einsum, Expression, Function, Literal
from ...ir.operators import argmin, first, index_of, second, secondi
from ..passes import GlamPassContext, Pass
from ..utils import element_type

STRUCTURAL_OPS = (first, second, secondi)


class LowerStructuralOps(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: [self._statement(stmt) for stmt in block.statements]
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program

    def _statement(self, statement):
        if not isinstance(statement, Einsum) or statement.is_store:
            return statement
        arg = self._expression(statement.arg, statement)
        if arg is statement.arg:
            return statement
        return Einsum(statement.op, statement.tns, statement.idxs, arg)

    def _stored(self, ex: Expression) -> Expression | None:
        """The condition that ex is stored, or None when it always is."""
        if not isinstance(ex, Access) or not ex.idxs:
            return None
        fill = self.formats[ex.tns].fill_value.value
        return PointwiseCall(Literal(ffuncs.not_same), (ex, Literal(fill)))

    def _identity(self, payload: Expression, statement: Einsum):
        op = statement.op.val
        fmt = self.formats[statement.tns]
        if op is ffuncs.overwrite:
            return fmt.fill_value.value
        if op is argmin:
            # argmin reduces the values of its expression, not of its tensor.
            types = {alias: fmt.element_type for alias, fmt in self.formats.items()}
            return init_value(ffuncs.min.ftype, element_type(payload, types))
        return init_value(op.ftype, fmt.element_type)

    def _expression(self, ex: Expression, statement: Einsum) -> Expression:
        if not isinstance(ex, PointwiseCall):
            return ex
        args = tuple(self._expression(arg, statement) for arg in ex.args)
        op = ex.op.val
        if not any(op is structural for structural in STRUCTURAL_OPS):
            if all(new is old for new, old in zip(args, ex.args)):
                return ex
            return PointwiseCall(ex.op, args)
        a, b = args
        if op is first:
            payload = a
        elif op is second:
            payload = b
        else:
            if not isinstance(b, Access) or not b.idxs:
                raise ValueError(f"secondi needs an indexed access second, not {b}")
            payload = PointwiseCall(Literal(index_of), (b,))
        conds = [cond for cond in (self._stored(a), self._stored(b)) if cond is not None]
        if not conds:
            return payload
        cond = conds[0]
        if len(conds) == 2:
            cond = PointwiseCall(Literal(ffuncs.logical_and), tuple(conds))
        identity = Literal(self._identity(payload, statement))
        return PointwiseCall(Literal(ffuncs.where), (cond, payload, identity))
