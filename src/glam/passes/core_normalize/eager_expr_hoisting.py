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


class EagerExprHoisting(Pass[Function]):
    """Materialize eager control-flow and eager-operation arguments."""

    @staticmethod
    def _evaluate_condition(alias: Alias, condition: Expression) -> Einsum:
        return Einsum(Literal(ffuncs.overwrite), alias, (), condition)

    def _hoist_eager_arguments(
        self, expression: Expression
    ) -> tuple[Expression, tuple[Einsum, ...]]:
        # Only calls can contain eager-only ops.
        if not isinstance(expression, Call):
            return expression, ()

        # Rewrite nested calls first, collecting their hoisted assignments so
        # inner temporaries are defined before the outer ones that use them.
        args: list[Expression] = []
        assignments: list[Einsum] = []
        for argument in expression.args:
            rewritten, hoisted = self._hoist_eager_arguments(argument)
            args.append(rewritten)
            assignments.extend(hoisted)

        # Non-eager ops accept arbitrary expressions; just rebuild the call.
        if not isinstance(expression.op.val, EagerOnlyOp):
            return Call(expression.op, tuple(args)), tuple(assignments)

        # Eager-only ops need materialized arguments: bind each compound
        # argument to a fresh alias and pass an access to it instead.
        eager_args: list[Expression] = []
        for argument in args:
            # Literals and accesses are already materialized.
            if isinstance(argument, Literal | Access):
                eager_args.append(argument)
                continue
            alias = Alias(gensym("eager_arg"))
            assignments.append(
                Einsum(Literal(ffuncs.overwrite), alias, (), argument)
            )
            eager_args.append(Access(alias, ()))
        return Call(expression.op, tuple(eager_args)), tuple(assignments)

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
                    condition, eager_args = self._hoist_eager_arguments(condition)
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
                    condition, eager_args = self._hoist_eager_arguments(condition)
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
                    iterable, eager_args = self._hoist_eager_arguments(iterable)
                    loop_bodies, _ = self._rewrite(loop_bodies)
                    statements.extend(eager_args)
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
                    expression, eager_args = self._hoist_eager_arguments(expression)
                    statements.extend(eager_args)
                    statements.append(Einsum(op, tensor, indices, expression))

                case _:
                    raise NotImplementedError(
                        f"Cannot hoist eager arguments from {type(statement).__name__}"
                    )
        return tuple(statements), falls_through

    def run(self, function: Function, context: PassContext) -> Function:
        bodies, _ = self._rewrite(function.body.bodies)
        return Function(function.name, function.args, Body(bodies))
