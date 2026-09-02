from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Self

from finch.algebra import ftype, return_type
from finch.symbolic import Context, NamedTerm, Term, TermTree, literal_repr
from finch.util import qual_str

"""
Glam IR draft.

This language models simple Python functions with imperative control flow:
- Assignment
- Calls
- If / else
- While
- For
- Subscript / Slicing

Nested function declarations are intentionally not representable in this IR.
"""


@dataclass(eq=True, frozen=True)
class GlamNode(Term, ABC):
    @classmethod
    def head(cls):
        return cls

    @classmethod
    def make_term(cls, head: Any, *children: Term) -> Self:
        return head.from_children(*children)

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        return cls(*children)

    def __str__(self):
        ctx = GlamPrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


@dataclass(eq=True, frozen=True)
class GlamTree(GlamNode, TermTree, ABC):
    @property
    @abstractmethod
    def children(self) -> list[GlamNode]:  # type: ignore[override]
        ...


class GlamExpression(GlamNode, ABC):
    @property
    @abstractmethod
    def result_type(self) -> Any: ...


class GlamStatement(GlamNode, ABC):
    pass


@dataclass(eq=True, frozen=True)
class Literal(GlamExpression):
    val: Any

    @property
    def result_type(self):
        return ftype(self.val)

    def __repr__(self) -> str:
        return literal_repr(type(self).__name__, {"val": self.val})


@dataclass(eq=True, frozen=True)
class Variable(GlamExpression, NamedTerm):
    name: str
    type_: Any = None

    @property
    def result_type(self):
        return self.type_

    @property
    def symbol(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return literal_repr(
            type(self).__name__, {"name": self.name, "type_": self.type_}
        )


@dataclass(eq=True, frozen=True)
class Keyword(GlamTree, GlamNode):
    arg: str
    value: GlamExpression

    @property
    def children(self):
        return [Literal(self.arg), self.value]

    @classmethod
    def from_children(cls, arg: Any, value: GlamExpression):
        arg_str = arg.val if isinstance(arg, Literal) else str(arg)
        return cls(arg_str, value)

    @property
    def result_type(self):
        return self.value.result_type

    def __repr__(self) -> str:
        return f"Keyword(arg={self.arg!r}, value={self.value!r})"


@dataclass(eq=True, frozen=True)
class Call(GlamTree, GlamExpression):
    fn: GlamExpression
    args: tuple[GlamExpression, ...] = ()
    kwargs: tuple[Keyword, ...] = ()

    @property
    def children(self):
        return [self.fn, *self.args, *self.kwargs]

    @classmethod
    def from_children(cls, fn, *children):
        pos_args = []
        kwargs = []
        for child in children:
            if isinstance(child, Keyword):
                kwargs.append(child)
            else:
                pos_args.append(child)
        return cls(fn, tuple(pos_args), tuple(kwargs))

    @property
    def result_type(self):
        arg_types = [arg.result_type for arg in self.args]
        if isinstance(self.fn, Literal):
            return return_type(self.fn.val, *arg_types)
        return None


@dataclass(eq=True, frozen=True)
class Slice(GlamTree, GlamExpression):
    lower: GlamExpression = Literal(None)
    upper: GlamExpression = Literal(None)
    step: GlamExpression = Literal(None)

    @property
    def children(self):
        return [self.lower, self.upper, self.step]

    @classmethod
    def from_children(cls, lower, upper, step=Literal(None)):
        return cls(lower, upper, step)

    @property
    def result_type(self):
        return slice


@dataclass(eq=True, frozen=True)
class Subscript(GlamTree, GlamExpression):
    value: GlamExpression
    slice: GlamExpression

    @property
    def children(self):
        return [self.value, self.slice]

    @classmethod
    def from_children(cls, value, slice):
        return cls(value, slice)

    @property
    def result_type(self):
        return None


@dataclass(eq=True, frozen=True)
class Compare(GlamTree, GlamExpression):
    left: GlamExpression
    op: Literal
    right: GlamExpression

    @property
    def children(self):
        return [self.left, self.op, self.right]

    @classmethod
    def from_children(cls, left, op, right):
        return cls(left, op, right)

    @property
    def result_type(self):
        return bool


@dataclass(eq=True, frozen=True)
class BinaryOp(GlamTree, GlamExpression):
    left: GlamExpression
    op: Literal
    right: GlamExpression

    @property
    def children(self):
        return [self.left, self.op, self.right]

    @classmethod
    def from_children(cls, left, op, right):
        return cls(left, op, right)

    @property
    def result_type(self):
        if isinstance(self.op, Literal):
            return return_type(
                self.op.val, self.left.result_type, self.right.result_type
            )
        return None


@dataclass(eq=True, frozen=True)
class Block(GlamTree, GlamStatement):
    body: tuple[GlamStatement, ...] = ()

    @property
    def children(self):
        return [*self.body]

    @classmethod
    def from_children(cls, *children):
        return cls(tuple(children))


@dataclass(eq=True, frozen=True)
class Assign(GlamTree, GlamStatement):
    lhs: GlamExpression
    rhs: GlamExpression

    @property
    def children(self):
        return [self.lhs, self.rhs]

    @classmethod
    def from_children(cls, lhs, rhs):
        return cls(lhs, rhs)


@dataclass(eq=True, frozen=True)
class ExprStmt(GlamTree, GlamStatement):
    value: GlamExpression

    @property
    def children(self):
        return [self.value]

    @classmethod
    def from_children(cls, value):
        return cls(value)


@dataclass(eq=True, frozen=True)
class If(GlamTree, GlamStatement):
    cond: GlamExpression
    then_body: Block
    else_body: Block | None = None

    @property
    def children(self):
        return [
            self.cond,
            self.then_body,
            self.else_body if self.else_body is not None else Literal(None),
        ]

    @classmethod
    def from_children(cls, cond, then_body, else_body=Literal(None)):
        if else_body == Literal(None) or else_body is None:
            return cls(cond, then_body, None)
        return cls(cond, then_body, else_body)


@dataclass(eq=True, frozen=True)
class While(GlamTree, GlamStatement):
    cond: GlamExpression
    body: Block

    @property
    def children(self):
        return [self.cond, self.body]

    @classmethod
    def from_children(cls, cond, body):
        return cls(cond, body)


@dataclass(eq=True, frozen=True)
class For(GlamTree, GlamStatement):
    target: Variable
    iterable: GlamExpression
    body: Block

    @property
    def children(self):
        return [self.target, self.iterable, self.body]

    @classmethod
    def from_children(cls, target, iterable, body):
        return cls(target, iterable, body)


@dataclass(eq=True, frozen=True)
class NumberedStatement(GlamTree, GlamStatement):
    """
    Wrapper for GlamStatement that assigns a unique id to each statement
    for easier tracking in the CFG.

    Attributes:
        stmt: The original GlamStatement being wrapped.
        sid: A unique integer identifier for the statement.
    """

    stmt: GlamStatement
    sid: int

    def __str__(self) -> str:
        return str(self.stmt)

    @property
    def children(self):
        return (self.stmt, self.sid)


@dataclass(eq=True, frozen=True)
class Return(GlamTree, GlamStatement):
    values: tuple[GlamExpression, ...] = ()

    @property
    def children(self):
        return [*self.values]

    @classmethod
    def from_children(cls, *values):
        return cls(tuple(values))


@dataclass(eq=True, frozen=True)
class Break(GlamTree, GlamStatement):
    @property
    def children(self):
        return []

    @classmethod
    def from_children(cls):
        return cls()


@dataclass(eq=True, frozen=True)
class Function(GlamTree):
    name: Literal
    params: tuple[Variable, ...]
    body: Block
    defaults: tuple[GlamExpression, ...] = ()

    @property
    def children(self):
        return [self.name, *self.params, *self.defaults, self.body]

    @classmethod
    def from_children(cls, name, *children):
        if len(children) == 0:
            raise ValueError("Function requires at least a body")
        *rest, body = children
        params = [c for c in rest if isinstance(c, Variable)]
        defaults = [c for c in rest if not isinstance(c, Variable)]
        return cls(name, tuple(params), body, tuple(defaults))


@dataclass(eq=True, frozen=True)
class Module(GlamTree):
    functions: tuple[Function, ...]

    @property
    def children(self):
        return [*self.functions]

    @classmethod
    def from_children(cls, *functions):
        return cls(tuple(functions))


class GlamPrinterContext(Context):
    def __init__(self, tab="    ", indent=0):
        super().__init__()
        self.tab = tab
        self.indent = indent

    @property
    def feed(self) -> str:
        return self.tab * self.indent

    def emit(self):
        return "\n".join([*self.preamble, *self.epilogue])

    def block(self):
        blk = super().block()
        blk.indent = self.indent
        blk.tab = self.tab
        return blk

    def subblock(self):
        blk = self.block()
        blk.indent = self.indent + 1
        return blk

    def __call__(self, prgm: GlamNode):
        feed = self.feed
        match prgm:
            case Literal(value):
                return qual_str(value).replace("\n", "")
            case Variable(name, _):
                return name
            case Keyword(arg, value):
                return f"{arg}={self(value)}"
            case Slice(lower, upper, step):
                l_str = self(lower) if lower != Literal(None) else ""
                u_str = self(upper) if upper != Literal(None) else ""
                if step != Literal(None):
                    return f"{l_str}:{u_str}:{self(step)}"
                return f"{l_str}:{u_str}"
            case Subscript(value, slice):
                return f"{self(value)}[{self(slice)}]"
            case Call(fn, args, kwargs):
                all_args = [self(arg) for arg in args] + [self(kw) for kw in kwargs]
                if isinstance(fn, Literal) and fn.val is tuple:
                    if len(args) == 1 and len(kwargs) == 0:
                        return f"({self(args[0])},)"
                    return f"({', '.join(all_args)})"
                return f"{self(fn)}({', '.join(all_args)})"
            case Compare(left, op, right):
                return f"({self(left)} {self(op)} {self(right)})"
            case BinaryOp(left, op, right):
                return f"({self(left)} {self(op)} {self(right)})"
            case Block(body):
                for stmt in body:
                    self(stmt)
                return None
            case Assign(lhs, rhs):
                self.exec(f"{feed}{self(lhs)} = {self(rhs)}")
                return None
            case ExprStmt(value):
                self.exec(f"{feed}{self(value)}")
                return None
            case If(cond, then_body, else_body):
                self.exec(f"{feed}if {self(cond)}:")
                then_ctx = self.subblock()
                then_ctx(then_body)
                if len(then_ctx.preamble) == 0:
                    then_ctx.exec(f"{then_ctx.feed}pass")
                self.exec(then_ctx.emit())
                if else_body is not None:
                    self.exec(f"{feed}else:")
                    else_ctx = self.subblock()
                    else_ctx(else_body)
                    if len(else_ctx.preamble) == 0:
                        else_ctx.exec(f"{else_ctx.feed}pass")
                    self.exec(else_ctx.emit())
                return None
            case While(cond, body):
                self.exec(f"{feed}while {self(cond)}:")
                body_ctx = self.subblock()
                body_ctx(body)
                if len(body_ctx.preamble) == 0:
                    body_ctx.exec(f"{body_ctx.feed}pass")
                self.exec(body_ctx.emit())
                return None
            case For(target, iterable, body):
                self.exec(f"{feed}for {self(target)} in {self(iterable)}:")
                body_ctx = self.subblock()
                body_ctx(body)
                if len(body_ctx.preamble) == 0:
                    body_ctx.exec(f"{body_ctx.feed}pass")
                self.exec(body_ctx.emit())
                return None
            case Return(values):
                if len(values) == 0:
                    self.exec(f"{feed}return")
                elif len(values) == 1:
                    self.exec(f"{feed}return {self(values[0])}")
                else:
                    self.exec(f"{feed}return ({', '.join(self(v) for v in values)})")
                return None
            case NumberedStatement(stmt, _sid):
                self(stmt)
                return None
            case Break():
                self.exec(f"{feed}break")
                return None
            case Function(name, params, body, defaults):
                param_strs = []
                num_params = len(params)
                num_defaults = len(defaults)
                first_default = num_params - num_defaults
                for i, param in enumerate(params):
                    if i >= first_default:
                        default_val = defaults[i - first_default]
                        param_strs.append(f"{self(param)}={self(default_val)}")
                    else:
                        param_strs.append(self(param))
                param_str = ", ".join(param_strs)
                self.exec(f"{feed}def {name.val}({param_str}):")
                body_ctx = self.subblock()
                body_ctx(body)
                if len(body_ctx.preamble) == 0:
                    body_ctx.exec(f"{body_ctx.feed}pass")
                self.exec(body_ctx.emit())
                return None
            case Module(functions):
                for i, func in enumerate(functions):
                    if i > 0:
                        self.exec("")
                    self(func)
                return None
            case prgm:
                self.exec(f"{self.feed}{str(prgm)}")
                return None
