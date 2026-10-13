from __future__ import annotations

from dataclasses import replace

import numpy as np
from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Break,
    Continue,
    Einsum,
    Expression,
    Function,
    IfElse,
    IndexAssign,
    Initialize,
    Literal,
    Node,
    Return,
    Size,
    TensorFormat,
    While,
)
from ..passes import Pass, GlamPassContext

INIT_ARG_ALIAS_PREFIX = "init_arg"


def _scalar(value: object) -> TensorFormat:
    return TensorFormat((), Literal(value))


class InitArgHoisting(Pass[Function]):
    """The pass assigns expressions the interpreter needs as scalars to new
    aliases. There exist two kinds of such expressions

       1. Conditions for control flow nodes
       2. Arguments of Initialize which are not literals, scalars or sizes
    """

    @staticmethod
    def _evaluate_condition(alias: Alias, condition: Expression) -> Einsum:
        return Einsum(Literal(ffuncs.overwrite), alias, (), condition)

    @staticmethod
    def _initialize_condition(alias: Alias) -> Initialize:
        return Initialize(alias, _scalar(np.False_), ())

    @staticmethod
    def _is_scalar(argument: Expression) -> bool:
        match argument:
            case Literal() | Size() | Access(_, ()):
                return True
            case _:
                return False

    def _hoist_init_args(self, statement: Initialize) -> list[Node]:
        statements: list[Node] = []
        args = []
        for argument in statement.args:
            if not self._is_scalar(argument):
                alias = Alias(gensym(INIT_ARG_ALIAS_PREFIX))
                statements.append(Initialize(alias, _scalar(np.int64(0)), ()))
                statements.append(Einsum(Literal(ffuncs.overwrite), alias, (), argument))
                argument = Access(alias, ())
            args.append(argument)
        statements.append(replace(statement, args=tuple(args)))
        return statements

    def _rewrite(
        self,
        bodies: tuple[Node, ...],
        loop_condition: tuple[Alias, Expression] | None = None,
    ) -> tuple[tuple[Node, ...], bool]:
        statements: list[Node] = []
        falls_through = True
        for statement in bodies:
            match statement:
                case IfElse(condition, if_bodies, else_bodies):
                    alias = Alias(gensym("condition"))
                    if_bodies, if_falls_through = self._rewrite(
                        if_bodies, loop_condition
                    )
                    else_bodies, else_falls_through = self._rewrite(
                        else_bodies, loop_condition
                    )
                    statements.append(self._initialize_condition(alias))
                    statements.append(self._evaluate_condition(alias, condition))
                    statements.append(
                        IfElse(Access(alias, ()), if_bodies, else_bodies)
                    )
                    falls_through = falls_through and (
                        if_falls_through or else_falls_through
                    )

                case While(condition, loop_bodies):
                    alias = Alias(gensym("condition"))
                    loop_bodies, loop_falls_through = self._rewrite(
                        loop_bodies, (alias, condition)
                    )
                    if loop_falls_through:
                        loop_bodies = (
                            *loop_bodies,
                            self._evaluate_condition(alias, condition),
                        )
                    statements.append(self._initialize_condition(alias))
                    statements.append(self._evaluate_condition(alias, condition))
                    statements.append(While(Access(alias, ()), loop_bodies))

                case Continue():
                    # The enclosing while reads a precomputed condition alias,
                    # so recompute it before jumping back to the loop header.
                    # loop_condition is None outside loops.
                    if loop_condition is not None:
                        statements.append(self._evaluate_condition(*loop_condition))
                    statements.append(statement)
                    falls_through = False

                case Break() | Return():
                    statements.append(statement)
                    falls_through = False

                case Initialize():
                    statements.extend(self._hoist_init_args(statement))

                case Einsum() | IndexAssign():
                    statements.append(statement)

                case _:
                    raise NotImplementedError(
                        f"Cannot hoist init args from {type(statement).__name__}"
                    )
        return tuple(statements), falls_through

    def run(self, function: Function, context: GlamPassContext) -> Function:
        bodies, _ = self._rewrite(function.body.bodies)
        function = Function(
            function.name, function.args, Body(bodies), function.arg_formats
        )
        context.rebuild_cfg(function)
        return function
