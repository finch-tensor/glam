"""Hoist nested eager tensor-construction calls into Einsum assignments."""

from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ..nodes import (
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


eager_only_ops = ["full", "arange"]


class EagerOpHoisting:
    """Materialize nested eager calls before the statement that consumes them.

    Lowering of eager-only operations to finch-logic is complicated. For example
    arange requires a numpy arange tensor to be built. To allow the interpreter to
    handle these needs we hoist eager-only ops.
    """

    @classmethod
    def _is_eager_call(cls, expression: Expression) -> bool:
        return (
            isinstance(expression, Call)
            and isinstance(expression.op.val, str)
            and expression.op.val in eager_only_ops
        )

    def _rewrite_expression(
        self,
        expression: Expression,
        indices: tuple[Expression, ...],
        *,
        nested: bool,
    ) -> tuple[Expression, tuple[Einsum, ...]]:
        if not isinstance(expression, Call):
            return expression, ()

        rewritten_args: list[Expression] = []
        hoisted: list[Einsum] = []
        for argument in expression.args:
            rewritten, assignments = self._rewrite_expression(
                argument, indices, nested=True
            )
            rewritten_args.append(rewritten)
            hoisted.extend(assignments)
        rewritten_call = Call(expression.op, tuple(rewritten_args))

        if not nested or not self._is_eager_call(rewritten_call):
            return rewritten_call, tuple(hoisted)

        alias = Alias(gensym("eager"))
        hoisted.append(
            Einsum(
                Literal(ffuncs.overwrite),
                alias,
                tuple(indices),
                rewritten_call,
            )
        )
        return Access(alias, tuple(indices)), tuple(hoisted)

    def _rewrite_body(self, body: Body) -> Body:
        statements: list[Node] = []
        for statement in body.bodies:
            statements.extend(self._rewrite_statement(statement))
        return Body(tuple(statements))

    def _rewrite_statement(self, statement: Node) -> tuple[Node, ...]:
        match statement:
            case Einsum(op, tensor, indices, expression):
                rewritten, hoisted = self._rewrite_expression(
                    expression, indices, nested=False
                )
                return (*hoisted, Einsum(op, tensor, indices, rewritten))

            case IfElse(condition, if_bodies, else_bodies):
                rewritten, hoisted = self._rewrite_expression(condition, (), nested=False)
                if_body = self._rewrite_body(Body(if_bodies))
                else_body = self._rewrite_body(Body(else_bodies))
                return (*hoisted, IfElse(rewritten, if_body.bodies, else_body.bodies))

            case While(condition, bodies):
                rewritten, hoisted = self._rewrite_expression(condition, (), nested=False)
                body = self._rewrite_body(Body(bodies))
                # Recompute condition temporaries for each loop back-edge.
                return (*hoisted, While(rewritten, (*body.bodies, *hoisted)))

            case ForLoop(index, iterable, bodies):
                rewritten, hoisted = self._rewrite_expression(iterable, (), nested=False)
                body = self._rewrite_body(Body(bodies))
                return (*hoisted, ForLoop(index, rewritten, body.bodies))

            case Return() | Break() | Continue() | OpaqueFinchLogicPlan():
                return (statement,)

            case _:
                raise NotImplementedError(
                    f"Cannot hoist eager operations from {type(statement).__name__}"
                )

    def __call__(self, function: Function) -> Function:
        return Function(function.name, function.args, self._rewrite_body(function.body))
