from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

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
from ..ir.op import _EagerOnlyOp


class EagerArgHoisting:
    """Materialize eager control-flow and eager-operation arguments."""

    @staticmethod
    def _evaluate_condition(alias: Alias, condition: Expression) -> Einsum:
        return Einsum(Literal(ffuncs.overwrite), alias, (), condition)

    def _hoist_eager_arguments(
        self, expression: Expression
    ) -> tuple[Expression, tuple[Einsum, ...]]:
        if not isinstance(expression, Call):
            return expression, ()

        args: list[Expression] = []
        assignments: list[Einsum] = []
        for argument in expression.args:
            rewritten, hoisted = self._hoist_eager_arguments(argument)
            args.append(rewritten)
            assignments.extend(hoisted)

        if not isinstance(expression.op.val, _EagerOnlyOp):
            return Call(expression.op, tuple(args)), tuple(assignments)

        eager_args: list[Expression] = []
        for argument in args:
            if isinstance(argument, Literal | Access):
                eager_args.append(argument)
                continue
            alias = Alias(gensym("eager_arg"))
            assignments.append(
                Einsum(Literal(ffuncs.overwrite), alias, (), argument)
            )
            eager_args.append(Access(alias, ()))
        return Call(expression.op, tuple(eager_args)), tuple(assignments)

    def _rewrite_body(
        self,
        body: Body,
        loop_condition: tuple[Alias, Expression, tuple[Einsum, ...]] | None = None,
    ) -> tuple[Body, bool]:
        statements: list[Node] = []
        falls_through = True
        for statement in body.bodies:
            rewritten, statement_falls_through = self._rewrite_statement(
                statement, loop_condition
            )
            statements.extend(rewritten)
            falls_through = falls_through and statement_falls_through
        return Body(tuple(statements)), falls_through

    def _rewrite_statement(
        self,
        statement: Node,
        loop_condition: tuple[Alias, Expression, tuple[Einsum, ...]] | None,
    ) -> tuple[tuple[Node, ...], bool]:
        match statement:
            case IfElse(condition, if_bodies, else_bodies):
                alias = Alias(gensym("condition"))
                condition, eager_args = self._hoist_eager_arguments(condition)
                if_body, if_falls_through = self._rewrite_body(
                    Body(if_bodies), loop_condition
                )
                else_body, else_falls_through = self._rewrite_body(
                    Body(else_bodies), loop_condition
                )
                return (
                    *eager_args,
                    self._evaluate_condition(alias, condition),
                    IfElse(Access(alias, ()), if_body.bodies, else_body.bodies),
                ), if_falls_through or else_falls_through

            case While(condition, bodies):
                alias = Alias(gensym("condition"))
                condition, eager_args = self._hoist_eager_arguments(condition)
                rewritten_body, falls_through = self._rewrite_body(
                    Body(bodies), (alias, condition, eager_args)
                )
                body_statements = list(rewritten_body.bodies)
                if falls_through:
                    body_statements.extend(eager_args)
                    body_statements.append(self._evaluate_condition(alias, condition))
                return (
                    *eager_args,
                    self._evaluate_condition(alias, condition),
                    While(Access(alias, ()), tuple(body_statements)),
                ), True

            case ForLoop(index, iterable, bodies):
                iterable, eager_args = self._hoist_eager_arguments(iterable)
                rewritten_body, _ = self._rewrite_body(Body(bodies))
                return (*eager_args, ForLoop(index, iterable, rewritten_body.bodies)), True

            case Continue():
                if loop_condition is None:
                    return (statement,), False
                alias, condition, eager_args = loop_condition
                return (
                    *eager_args,
                    self._evaluate_condition(alias, condition),
                    statement,
                ), False

            case Break() | Return():
                return (statement,), False

            case Einsum(op, tensor, indices, expression):
                expression, eager_args = self._hoist_eager_arguments(expression)
                return (*eager_args, Einsum(op, tensor, indices, expression)), True

            case OpaqueFinchLogicPlan():
                return (statement,), True

            case _:
                raise NotImplementedError(
                    f"Cannot hoist eager arguments from {type(statement).__name__}"
                )

    def __call__(self, function: Function) -> Function:
        body, _ = self._rewrite_body(function.body)
        return Function(function.name, function.args, body)
