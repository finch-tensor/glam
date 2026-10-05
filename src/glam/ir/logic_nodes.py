"""GLAM's Logic IR: Finch Logic extended with structured control flow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self, cast

from finch.finch_logic import (
    Aggregate,
    Alias,
    Field,
    Literal,
    LogicExpression,
    LogicNode,
    LogicStatement,
    LogicTree,
    MapJoin,
    Plan,
    Produces,
    Query,
    Relabel,
    Reorder,
    Table,
    Value,
)
from finch.finch_logic.nodes import LogicPrinterContext
from finch.symbolic import PostOrderDFS
from finch.symbolic.term import Term

__all__ = [
    "Aggregate",
    "Alias",
    "Break",
    "Continue",
    "ControlFlow",
    "EagerQuery",
    "Field",
    "ForLoop",
    "Function",
    "IfElse",
    "Literal",
    "LogicExpression",
    "LogicNode",
    "LogicStatement",
    "LogicTree",
    "MapJoin",
    "plan_arguments",
    "Plan",
    "Produces",
    "Query",
    "Relabel",
    "Reorder",
    "Return",
    "Table",
    "Value",
    "While",
]


def plan_arguments(plan: Plan) -> tuple[Alias, ...]:
    """Return the aliases a Finch Logic plan reads before defining them."""
    defined: set[Alias] = set()
    arguments: dict[Alias, None] = {}
    for body in plan.bodies:
        match body:
            case Query(Table(alias, _), rhs):
                for node in PostOrderDFS(rhs):
                    if isinstance(node, Table) and node.tns not in defined:
                        arguments.setdefault(node.tns)
                defined.add(alias)
            case Produces(args):
                for alias in args:
                    if alias not in defined:
                        arguments.setdefault(alias)
    return tuple(arguments)


@dataclass(eq=True, frozen=True)
class EagerQuery(LogicTree):
    """Evaluate an eager-only operation outside a plan."""

    lhs: Table
    op: Literal
    args: tuple[Literal | Table, ...]

    @property
    def children(self):
        return [self.lhs, self.op, *self.args]

    @classmethod
    def from_children(cls, lhs, op, *args):
        return cls(lhs, op, args)

    def __str__(self):
        ctx = LogicIRPrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


@dataclass(eq=True, frozen=True)
class ControlFlow(LogicTree):
    """Base class for the control-flow nodes the Logic IR adds to Finch Logic."""

    def __str__(self):
        ctx = LogicIRPrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


@dataclass(eq=True, frozen=True)
class Return(ControlFlow):
    """Return aliases from the current function."""

    args: tuple[Alias, ...]

    @property
    def children(self):
        return [*self.args]

    @classmethod
    def from_children(cls, *args):
        return cls(args)


@dataclass(eq=True, frozen=True)
class While(ControlFlow):
    cond: LogicExpression
    bodies: tuple[LogicNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 2:
            raise ValueError("While expects at least 2 children (condition + body)")
        cond = cast(LogicExpression, children[0])
        bodies = cast(tuple[LogicNode, ...], children[1:])
        return cls(cond, bodies)

    @property
    def children(self):
        return [self.cond, *self.bodies]


@dataclass(eq=True, frozen=True)
class ForLoop(ControlFlow):
    index: Field
    iterable: LogicExpression
    bodies: tuple[LogicNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 3:
            raise ValueError("ForLoop expects at least 3 children (index + iterable + body)")
        index = cast(Field, children[0])
        iterable = cast(LogicExpression, children[1])
        bodies = cast(tuple[LogicNode, ...], children[2:])
        return cls(index, iterable, bodies)

    @property
    def children(self):
        return [self.index, self.iterable, *self.bodies]


@dataclass(eq=True, frozen=True)
class IfElse(ControlFlow):
    cond: LogicExpression
    if_bodies: tuple[LogicNode, ...]
    else_bodies: tuple[LogicNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) != 3:
            raise ValueError("IfElse expects 3 children (condition + if body + else body)")
        cond = cast(LogicExpression, children[0])
        if_bodies = cast(tuple[LogicNode, ...], children[1])
        else_bodies = cast(tuple[LogicNode, ...], children[2])
        return cls(cond, if_bodies, else_bodies)

    @property
    def children(self):
        return [self.cond, self.if_bodies, self.else_bodies]


@dataclass(eq=True, frozen=True)
class Break(ControlFlow):
    @property
    def children(self):
        return []


@dataclass(eq=True, frozen=True)
class Continue(ControlFlow):
    @property
    def children(self):
        return []


@dataclass(eq=True, frozen=True)
class Function(ControlFlow):
    name: Literal
    args: tuple[Alias, ...]
    bodies: tuple[LogicNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        """Build a function from its name, arguments, and body statements."""
        name = cast(Literal, children[0])
        args = cast(tuple[Alias, ...], children[1])
        bodies = cast(tuple[LogicNode, ...], children[2:])
        return cls(name, args, bodies)

    @property
    def children(self):
        return [self.name, self.args, *self.bodies]


class LogicIRPrinterContext(LogicPrinterContext):
    """Print Finch Logic nodes together with Logic IR control flow."""

    def _bodies(self, bodies: tuple[LogicNode, ...]) -> None:
        ctx_2 = self.subblock()
        for body in bodies:
            ctx_2(body)
        self.exec(ctx_2.emit())

    def __call__(self, prgm: LogicNode):
        feed = self.feed
        match prgm:
            case EagerQuery(Table(tns, idxs), op, args):
                idxs_e = ", ".join(self(idx) for idx in idxs)
                args_e = ", ".join(self(arg) for arg in args)
                self.exec(f"{feed}{self(tns)}[{idxs_e}] = eager {self(op)}({args_e})")
                return None
            case Return(args):
                self.exec(f"{feed}return {', '.join(self(arg) for arg in args)}")
                return None
            case While(cond, bodies):
                self.exec(f"{feed}while {self(cond)}")
                self._bodies(bodies)
                self.exec(f"{feed}end")
                return None
            case ForLoop(index, iterable, bodies):
                self.exec(f"{feed}for {self(index)} in {self(iterable)}")
                self._bodies(bodies)
                self.exec(f"{feed}end")
                return None
            case IfElse(cond, if_bodies, else_bodies):
                self.exec(f"{feed}if {self(cond)}")
                self._bodies(if_bodies)
                if else_bodies:
                    self.exec(f"{feed}else")
                    self._bodies(else_bodies)
                self.exec(f"{feed}end")
                return None
            case Break():
                self.exec(f"{feed}break")
                return None
            case Continue():
                self.exec(f"{feed}continue")
                return None
            case Function(name, args, bodies):
                args_str = ", ".join(self(arg) for arg in args)
                self.exec(f"{feed}function {name.val}({args_str})")
                self._bodies(bodies)
                self.exec(f"{feed}end")
                return None
            case Plan(bodies):
                self.exec(f"{feed}plan")
                self._bodies(bodies)
                self.exec(f"{feed}end")
                return None
            case _:
                return super().__call__(prgm)
