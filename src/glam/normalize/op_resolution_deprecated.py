# TODO: remove
# Deprecated for the time being; eager-only operations are interpreted directly.

"""Resolve high-level GLAM operations into lowerable forms."""

from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ..ir.op import _ResolvableOp
from ..ir.nodes import (
    Access,
    Alias,
    Body,
    Break,
    Call,
    Continue,
    Einsum,
    Expression,
    ForLoop,
    Function,
    IfElse,
    Literal,
    Node,
    OpaqueFinchLogicPlan,
    Return,
    While,
)


class OpResolution:
    """Rewrite high-level operations to GLAM's lowerable expression forms."""

    def _resolve_expression(
        self, expression: Expression
    ) -> tuple[Expression, tuple[Einsum, ...]]:
        if not isinstance(expression, Call):
            return expression, ()

        args: list[Expression] = []
        assignments: list[Einsum] = []
        for argument in expression.args:
            resolved, new_assignments = self._resolve_expression(argument)
            args.append(resolved)
            assignments.extend(new_assignments)
        if not isinstance(expression.op.val, _ResolvableOp):
            return Call(expression.op, tuple(args)), tuple(assignments)

        def materialize_scalar(value: Expression) -> Access:
            alias = Alias(gensym("op_value"))
            assignments.append(Einsum(Literal(ffuncs.overwrite), alias, (), value))
            return Access(alias, ())

        resolved, operation_assignments = expression.op.val.resolve(
            tuple(args), materialize_scalar
        )
        return resolved, (*assignments, *operation_assignments)

    def _resolve_body(self, body: Body) -> Body:
        statements: list[Node] = []
        for statement in body.bodies:
            statements.extend(self._resolve_statement(statement))
        return Body(tuple(statements))

    def _resolve_statement(self, statement: Node) -> tuple[Node, ...]:
        match statement:
            case Einsum(op, tensor, indices, expression):
                resolved, assignments = self._resolve_expression(expression)
                return (*assignments, Einsum(op, tensor, indices, resolved))
            case IfElse(condition, if_bodies, else_bodies):
                resolved, assignments = self._resolve_expression(condition)
                return (
                    *assignments,
                    IfElse(
                        resolved,
                        self._resolve_body(Body(if_bodies)).bodies,
                        self._resolve_body(Body(else_bodies)).bodies,
                    ),
                )
            case While(condition, bodies):
                resolved, assignments = self._resolve_expression(condition)
                body = self._resolve_body(Body(bodies))
                return (*assignments, While(resolved, (*body.bodies, *assignments)))
            case ForLoop(index, iterable, bodies):
                resolved, assignments = self._resolve_expression(iterable)
                return (
                    *assignments,
                    ForLoop(index, resolved, self._resolve_body(Body(bodies)).bodies),
                )
            case Return() | Break() | Continue() | OpaqueFinchLogicPlan():
                return (statement,)
            case _:
                raise NotImplementedError(
                    f"Cannot resolve operations in {type(statement).__name__}"
                )

    def __call__(self, function: Function) -> Function:
        return Function(function.name, function.args, self._resolve_body(function.body))
