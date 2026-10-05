from __future__ import annotations

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.glam_nodes import (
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
    Return,
    While,
)
from ...ir.glam_op import EagerOnlyOp
from ..passes import Pass, PassContext

EAGER_ALIAS_PREFIX = "eager"


class EagerExprHoisting(Pass[Function]):
    """The pass extracts eager expressions and assigns them to a new alias.
       There exists two kinds of eager expressions
       
       1. Conditions for control flow nodes
       2. Eager Operation Calls
    """

    @staticmethod
    def _evaluate_condition(alias: Alias, condition: Expression) -> Einsum:
        return Einsum(Literal(ffuncs.overwrite), alias, (), condition)

    @staticmethod
    def _is_eager_call(expression: Expression) -> bool:
        return isinstance(expression, Call) and isinstance(
            expression.op.val, EagerOnlyOp
        )

    @staticmethod
    def _materialize(
        expression: Expression, indices: tuple[Expression, ...]
    ) -> tuple[Access, Einsum]:
        alias = Alias(gensym(EAGER_ALIAS_PREFIX))
        assignment = Einsum(Literal(ffuncs.overwrite), alias, indices, expression)
        return Access(alias, indices), assignment

    def _hoist_eager_calls(
        self, expression: Expression, indices: tuple[Expression, ...]
    ) -> tuple[Expression, tuple[Einsum, ...]]:
        if not isinstance(expression, Call):
            return expression, ()

        args: list[Expression] = []
        assignments: list[Einsum] = []
        for argument in expression.args:
            # Rewrite the argument first so its temporaries are defined before
            # the ones that use them.
            argument, hoisted = self._hoist_eager_calls(argument, indices)
            assignments.extend(hoisted)
            if self._is_eager_call(argument):
                # Nested eager calls get their own statement, computed with
                # the consuming statement's indices.
                argument, assignment = self._materialize(argument, indices)
                assignments.append(assignment)
            elif self._is_eager_call(expression) and isinstance(argument, Call):
                # Eager-only ops need materialized arguments.
                argument, assignment = self._materialize(argument, ())
                assignments.append(assignment)
            args.append(argument)
        return Call(expression.op, tuple(args)), tuple(assignments)

    def _rewrite(
        self,
        bodies: tuple[Node, ...],
        loop_condition: tuple[Alias, Expression, tuple[Einsum, ...]] | None = None,
    ) -> tuple[tuple[Node, ...], bool]:
        statements: list[Node] = []
        falls_through = True
        for statement in bodies:
            match statement:
                case IfElse(condition, if_bodies, else_bodies):
                    alias = Alias(gensym("condition"))
                    condition, eager_args = self._hoist_eager_calls(condition, ())
                    if_bodies, if_falls_through = self._rewrite(
                        if_bodies, loop_condition
                    )
                    else_bodies, else_falls_through = self._rewrite(
                        else_bodies, loop_condition
                    )
                    statements.extend(eager_args)
                    statements.append(self._evaluate_condition(alias, condition))
                    statements.append(
                        IfElse(Access(alias, ()), if_bodies, else_bodies)
                    )
                    falls_through = falls_through and (
                        if_falls_through or else_falls_through
                    )

                case While(condition, loop_bodies):
                    alias = Alias(gensym("condition"))
                    condition, eager_args = self._hoist_eager_calls(condition, ())
                    loop_bodies, loop_falls_through = self._rewrite(
                        loop_bodies, (alias, condition, eager_args)
                    )
                    if loop_falls_through:
                        loop_bodies = (
                            *loop_bodies,
                            *eager_args,
                            self._evaluate_condition(alias, condition),
                        )
                    statements.extend(eager_args)
                    statements.append(self._evaluate_condition(alias, condition))
                    statements.append(While(Access(alias, ()), loop_bodies))

                case ForLoop(index, iterable, loop_bodies):
                    iterable, eager_args = self._hoist_eager_calls(iterable, ())
                    statements.extend(eager_args)
                    # The iterable is evaluated through finch-logic, which
                    # cannot run an eager call inline.
                    if self._is_eager_call(iterable):
                        iterable, assignment = self._materialize(iterable, ())
                        statements.append(assignment)
                    loop_bodies, _ = self._rewrite(loop_bodies)
                    statements.append(ForLoop(index, iterable, loop_bodies))

                case Continue():
                    # The enclosing while reads a precomputed condition alias,
                    # so recompute it before jumping back to the loop header.
                    # loop_condition is None inside for loops and outside loops.
                    if loop_condition is not None:
                        alias, condition, eager_args = loop_condition
                        statements.extend(eager_args)
                        statements.append(self._evaluate_condition(alias, condition))
                    statements.append(statement)
                    falls_through = False

                case Break() | Return():
                    statements.append(statement)
                    falls_through = False

                case Einsum(op, tensor, indices, expression):
                    expression, eager_args = self._hoist_eager_calls(
                        expression, indices
                    )
                    statements.extend(eager_args)
                    statements.append(Einsum(op, tensor, indices, expression))

                case _:
                    raise NotImplementedError(
                        f"Cannot hoist eager expressions from {type(statement).__name__}"
                    )
        return tuple(statements), falls_through

    def run(self, function: Function, context: PassContext) -> Function:
        bodies, _ = self._rewrite(function.body.bodies)
        return Function(function.name, function.args, Body(bodies))
