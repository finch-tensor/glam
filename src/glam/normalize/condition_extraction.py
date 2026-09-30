from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ..nodes import (
    Access,
    Alias,
    Body,
    Break,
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


class ConditionExtraction:
    """Extract if and while predicates into scalar Einsum assignments."""

    @staticmethod
    def _evaluate_condition(alias: Alias, condition: Expression) -> Einsum:
        return Einsum(Literal(ffuncs.overwrite), alias, (), condition)

    def _rewrite_body(
        self,
        body: Body,
        loop_condition: tuple[Alias, Expression] | None = None,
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
        loop_condition: tuple[Alias, Expression] | None,
    ) -> tuple[tuple[Node, ...], bool]:
        match statement:
            case IfElse(condition, if_bodies, else_bodies):
                alias = Alias(gensym("condition"))
                if_body, if_falls_through = self._rewrite_body(
                    Body(if_bodies), loop_condition
                )
                else_body, else_falls_through = self._rewrite_body(
                    Body(else_bodies), loop_condition
                )
                return (
                    self._evaluate_condition(alias, condition),
                    IfElse(Access(alias, ()), if_body.bodies, else_body.bodies),
                ), if_falls_through or else_falls_through

            case While(condition, bodies):
                alias = Alias(gensym("condition"))
                rewritten_body, falls_through = self._rewrite_body(
                    Body(bodies), (alias, condition)
                )
                body_statements = list(rewritten_body.bodies)
                if falls_through:
                    body_statements.append(self._evaluate_condition(alias, condition))
                return (
                    self._evaluate_condition(alias, condition),
                    While(Access(alias, ()), tuple(body_statements)),
                ), True

            case ForLoop(index, iterable, bodies):
                rewritten_body, _ = self._rewrite_body(Body(bodies))
                return (ForLoop(index, iterable, rewritten_body.bodies),), True

            case Continue():
                if loop_condition is None:
                    return (statement,), False
                alias, condition = loop_condition
                return (self._evaluate_condition(alias, condition), statement), False

            case Break() | Return():
                return (statement,), False

            case Einsum() | OpaqueFinchLogicPlan():
                return (statement,), True

            case _:
                raise NotImplementedError(
                    f"Cannot extract conditions from {type(statement).__name__}"
                )

    def __call__(self, function: Function) -> Function:
        body, _ = self._rewrite_body(function.body)
        return Function(function.name, function.args, body)
