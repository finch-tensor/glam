from __future__ import annotations

from dataclasses import replace

from finch.algebra import ffuncs
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Body,
    Break,
    Call,
    CustomConstructor,
    Einsum,
    Expression,
    FixpointLoop,
    Function,
    IfElse,
    Index,
    IndexAssign,
    Allocation,
    Literal,
    Node,
    Return,
    While,
)
from ..passes import Pass, GlamPassContext
from ..utils import INIT_ARG_ALIAS_PREFIX, scalar_format


class ScalarExprHoisting(Pass[Function]):
    """The pass assigns expressions that must be scalars to new aliases.
    There exist two kinds of such expressions

       1. Conditions for control flow nodes, which the Julia driver reads
       2. Arguments of Allocation and the positions of IndexAssign, and of
          the slices it reads, which are not literals or scalars, as the
          Julia driver reads the former and Finch.jl kernels only index with
          literals or scalars
       3. Arguments of CustomConstructor which are not tensors, as custom
          kernels are called on tensors, so even a literal becomes a scalar.
          The axes of a transpose stay literals, as they are fixed when
          compiling.

    The new aliases are scalars, which their assignments define, and their
    formats are added to the formats of the context.
    """

    def _define(self, alias: Alias, expression: Expression) -> Einsum:
        self.formats[alias] = scalar_format(expression, self.formats)
        return Einsum(Literal(ffuncs.overwrite), alias, (), expression)

    @staticmethod
    def _is_scalar(argument: Expression) -> bool:
        match argument:
            case Literal() | Access(_, ()):
                return True
            case _:
                return False

    def _hoist(self, argument: Expression, statements: list[Node]) -> Expression:
        if self._is_scalar(argument):
            return argument
        alias = Alias(gensym(INIT_ARG_ALIAS_PREFIX))
        statements.append(self._define(alias, argument))
        return Access(alias, ())

    def _hoist_position(
        self, idx: Index | Expression, statements: list[Node]
    ) -> Index | Expression:
        """idx, a loop index or a position, which is hoisted."""
        if isinstance(idx, Index):
            return idx
        return self._hoist(idx, statements)

    def _hoist_positions(
        self, expression: Expression, statements: list[Node]
    ) -> Expression:
        """expression with the positions of the slices it reads hoisted."""
        match expression:
            case Access(tns, idxs):
                return Access(
                    tns, tuple(self._hoist_position(idx, statements) for idx in idxs)
                )
            case Call(op, args):
                return Call(
                    op, tuple(self._hoist_positions(arg, statements) for arg in args)
                )
            case _:
                return expression

    def _hoist_custom_kernel_arg(
        self, argument: Alias | Expression, statements: list[Node]
    ) -> Alias:
        match argument:
            case Alias():
                return argument
            case Access(alias, ()):
                return alias
        alias = Alias(gensym(INIT_ARG_ALIAS_PREFIX))
        statements.append(self._define(alias, argument))
        return alias

    def _hoist_init_args(
        self, statement: Allocation | IndexAssign | CustomConstructor
    ) -> list[Node]:
        statements: list[Node] = []
        match statement:
            case Allocation(tns, args):
                args = tuple(self._hoist(arg, statements) for arg in args)
                statements.append(Allocation(tns, args))
            case IndexAssign(tns, idxs, val):
                idxs = tuple(self._hoist_position(idx, statements) for idx in idxs)
                if val.get_idxs():
                    val = self._hoist_positions(val, statements)
                else:
                    val = self._hoist(val, statements)
                statements.append(IndexAssign(tns, idxs, val))
            case CustomConstructor(tns, Literal(name), (source, *axes)) if name in (
                "transpose",
                "stored",
            ):
                source = self._hoist_custom_kernel_arg(source, statements)
                statements.append(replace(statement, args=(source, *axes)))
            case CustomConstructor(tns, name, args):
                args = tuple(
                    self._hoist_custom_kernel_arg(arg, statements) for arg in args
                )
                statements.append(CustomConstructor(tns, name, args))
        return statements

    def _rewrite(self, bodies: tuple[Node, ...]) -> tuple[tuple[Node, ...], bool]:
        statements: list[Node] = []
        falls_through = True
        for statement in bodies:
            match statement:
                case IfElse(condition, if_bodies, else_bodies):
                    alias = Alias(gensym("condition"))
                    if_bodies, if_falls_through = self._rewrite(if_bodies)
                    else_bodies, else_falls_through = self._rewrite(else_bodies)
                    statements.append(self._define(alias, condition))
                    statements.append(
                        IfElse(Access(alias, ()), if_bodies, else_bodies)
                    )
                    falls_through = falls_through and (
                        if_falls_through or else_falls_through
                    )

                case While(condition, loop_bodies):
                    alias = Alias(gensym("condition"))
                    loop_bodies, loop_falls_through = self._rewrite(loop_bodies)
                    if loop_falls_through:
                        loop_bodies = (
                            *loop_bodies,
                            self._define(alias, condition),
                        )
                    statements.append(self._define(alias, condition))
                    statements.append(While(Access(alias, ()), loop_bodies))

                # A fixpoint loop has no condition to hoist.
                case FixpointLoop(_, loop_bodies):
                    loop_bodies, _ = self._rewrite(loop_bodies)
                    statements.append(replace(statement, bodies=loop_bodies))

                case Break() | Return():
                    statements.append(statement)
                    falls_through = False

                case Allocation() | IndexAssign() | CustomConstructor():
                    statements.extend(self._hoist_init_args(statement))

                case Einsum():
                    statements.append(statement)

                case _:
                    raise NotImplementedError(
                        f"Cannot hoist init args from {type(statement).__name__}"
                    )
        return tuple(statements), falls_through

    def run(self, function: Function, context: GlamPassContext) -> Function:
        self.formats = context.formats
        bodies, _ = self._rewrite(function.body.bodies)
        function = Function(function.name, function.args, Body(bodies))
        context.rebuild_cfg(function)
        return function
