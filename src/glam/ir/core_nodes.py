"""GLAM's Core IR: Einsums along with structured control flow."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Self, cast
from finch.algebra import FType, ffuncs, ftype
from finch.symbolic.term import (
    CallTerm,
    ExpressionTerm,
    LiteralTerm,
    Term,
    TermTree,
)


@dataclass(frozen=True)
class Node(Term):
    metadata: tuple[tuple[str, Any], ...] = field(
        default=(), kw_only=True, compare=False
    )

    @classmethod
    def head(cls):
        return cls

    @classmethod
    def make_term(cls, head, *children: Term) -> Self:
        return head.from_children(*children)

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        return cls(*children)

    def get_metadata(self, key: str, default: Any = None) -> Any:
        return dict(self.metadata).get(key, default)

    def __str__(self):
        ctx = CorePrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


class Tree(Node, TermTree):
    @property
    @abstractmethod
    def children(self) -> list[Node]:  # type: ignore[override]
        ...


class Expression(Node, ABC):
    @abstractmethod
    def get_idxs(self) -> set["Index"]: ...


@dataclass(eq=True, frozen=True)
class Body(Tree):
    bodies: tuple[Node, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 1:
            raise ValueError("Body expects at least 1 child")
        bodies = children

        return cls(
            tuple(cast(Node, b) for b in bodies),
        )

    @property
    def children(self):
        return [*self.bodies]


@dataclass(eq=True, frozen=True)
class Literal(Expression, LiteralTerm, ExpressionTerm):
    """A scalar literal."""

    val: Any

    @property
    def result_type(self) -> FType:
        return ftype(self.val)

    def __hash__(self):
        return hash(self.val)

    def __eq__(self, other):
        return isinstance(other, Literal) and self.val == other.val

    def get_idxs(self) -> set["Index"]:
        return set()


@dataclass(eq=True, frozen=True)
class Index(Node):
    """A named tensor index."""

    name: str

    def get_idxs(self) -> set["Index"]:
        return {self}

    def __lt__(self, other):
        """Order indices by name."""
        return self.name < other.name


@dataclass(eq=True, frozen=True)
class Alias(Node):
    """A named tensor or variable."""

    name: str

    def get_idxs(self) -> set["Index"]:
        return set()


@dataclass(eq=True, frozen=True)
class Access(Expression, Tree):
    """Tensor access, such as ``a[i, j]``."""

    tns: Alias
    idxs: tuple[Expression, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # First child is tns, rest are indices
        if len(children) < 1:
            raise ValueError("Access expects at least 1 child")
        tns = cast(Alias, children[0])
        idxs = cast(tuple[Expression, ...], children[1:])
        return cls(tns, tuple(idxs))

    @property
    def children(self):
        return [self.tns, *self.idxs]

    def get_idxs(self) -> set["Index"]:
        idxs = set()
        for idx in self.idxs:
            idxs.update(idx.get_idxs())
        return idxs


@dataclass(eq=True, frozen=True)
class Call(Expression, Tree, CallTerm):
    """An operator or function application over expressions."""

    op: Literal
    args: tuple[Expression, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # First child is op, rest are args
        if len(children) < 2:
            raise ValueError("Call expects at least 2 children (op + 1 arg)")
        op = cast(Literal, children[0])
        args = cast(tuple[Expression, ...], children[1:])
        return cls(op, tuple(args))

    @property
    def children(self):
        return [self.op, *self.args]

    def get_idxs(self) -> set["Index"]:
        idxs = set()
        for arg in self.args:
            idxs.update(arg.get_idxs())
        return idxs


@dataclass(eq=True, frozen=True)
class Return(Tree):
    """Return aliases from the current function."""

    args: tuple[Alias, ...]

    @property
    def children(self):
        return [*self.args]

    @classmethod
    def from_children(cls, *args):
        return cls(args)


@dataclass(eq=True, frozen=True)
class While(Tree):
    cond: Expression
    bodies: tuple[Node, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 2:
            raise ValueError("While expects at least 2 children (condition + body)")
        cond = cast(Expression, children[0])
        bodies = cast(tuple[Node, ...], children[1:])
        return cls(cond, bodies)

    @property
    def children(self):
        return [self.cond, *self.bodies]


@dataclass(eq=True, frozen=True)
class IfElse(Tree):
    cond: Expression
    if_bodies: tuple[Node, ...]
    else_bodies: tuple[Node, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) != 3:
            raise ValueError("IfElse expects 3 children (condition + if body + else body)")
        cond = cast(Expression, children[0])
        if_bodies = cast(tuple[Node, ...], children[1])
        else_bodies = cast(tuple[Node, ...], children[2])
        return cls(cond, if_bodies, else_bodies)

    @property
    def children(self):
        return [self.cond, self.if_bodies, self.else_bodies]


@dataclass(eq=True, frozen=True)
class Break(Tree):
    @property
    def children(self):
        return []


@dataclass(eq=True, frozen=True)
class Continue(Tree):
    @property
    def children(self):
        return []


@dataclass(eq=True, frozen=True)
class Einsum(Tree):
    """Assign an aggregated expression to indexed tensor storage.

    With op overwrite, tns[idxs] = arg. Otherwise, when arg has exactly the
    indices idxs, the einsum is in place: tns[idxs] = op(tns[idxs], arg). Any
    other einsum reduces arg with op over the indices of arg that idxs lacks.
    """

    op: Literal
    tns: Alias
    idxs: tuple[Index, ...]
    arg: Expression

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) != 4:
            raise ValueError(f"Einsum expects 4 children, got {len(children)}")
        op = cast(Literal, children[0])
        tns = cast(Alias, children[1])
        idxs = cast(tuple[Index, ...], children[2])
        arg = cast(Expression, children[3])
        return cls(op, tns, idxs, arg)

    @property
    def children(self):
        return [self.op, self.tns, self.idxs, self.arg]

    @property
    def is_inplace(self) -> bool:
        """Whether this folds arg into the current values of tns."""
        return self.op.val is not ffuncs.overwrite and self.arg.get_idxs() == set(
            self.idxs
        )


@dataclass(eq=True, frozen=True)
class TensorFormat(Node):
    """A Finch tensor format: the names of its levels, outermost first and
    without the Element level, and the fill of its Element level. A scalar has
    no levels."""

    levels: tuple[str, ...]
    fill: Literal

    @property
    def ndim(self) -> int:
        return len(self.levels)


@dataclass(eq=True, frozen=True)
class Initialize(Tree):
    """Create tns in format, filled with the format's fill. args are the
    extents of its dimensions, one per level."""

    tns: Alias
    format: TensorFormat
    args: tuple[Expression, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        tns = cast(Alias, children[0])
        format = cast(TensorFormat, children[1])
        args = cast(tuple[Expression, ...], children[2:])
        return cls(tns, format, tuple(args))

    @property
    def children(self):
        return [self.tns, self.format, *self.args]


@dataclass(eq=True, frozen=True)
class Size(Expression, Tree):
    """The extent of axis of tns."""

    tns: Alias
    axis: Literal

    @property
    def children(self):
        return [self.tns, self.axis]

    def get_idxs(self) -> set["Index"]:
        return set()


@dataclass(eq=True, frozen=True)
class IndexAssign(Tree):
    """Store val at the literal position idxs of tns."""

    tns: Alias
    idxs: tuple[Literal, ...]
    val: Literal

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        tns = cast(Alias, children[0])
        idxs = cast(tuple[Literal, ...], children[1:-1])
        val = cast(Literal, children[-1])
        return cls(tns, tuple(idxs), val)

    @property
    def children(self):
        return [self.tns, *self.idxs, self.val]


@dataclass(eq=True, frozen=True)
class Function(Tree):
    """A function whose argument args[k] has the format arg_formats[k]."""

    name: Literal
    args: tuple[Alias, ...]
    body: Body
    arg_formats: tuple[TensorFormat, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        """Build a function from its name, arguments, body, and argument
        formats."""
        name = cast(Literal, children[0])
        args = cast(tuple[Alias, ...], children[1:-2])
        body = cast(Body, children[-2])
        arg_formats = cast(tuple[TensorFormat, ...], children[-1])
        return cls(name, args, body, arg_formats)

    @property
    def children(self):
        return [self.name, *self.args, self.body, self.arg_formats]


class CorePrinterContext:
    def __init__(self, tab="    ", indent=0):
        self.tab = tab
        self.indent = indent
        self.body = []

    def exec(self, thunk: Any):
        self.body.append(thunk)

    @property
    def feed(self) -> str:
        return self.tab * self.indent

    def emit(self):
        return "\n".join(self.body)

    def block(self):
        return type(self)(tab=self.tab, indent=self.indent)

    def subblock(self):
        blk = self.block()
        blk.indent = self.indent + 1
        return blk

    def format(self, fmt: TensorFormat) -> str:
        if not fmt.levels:
            return f"Scalar({self(fmt.fill)})"
        spec = f"Element({self(fmt.fill)})"
        for level in reversed(fmt.levels):
            spec = f"{level}({spec})"
        return f"Tensor({spec})"

    def __call__(self, prgm: Node):
        feed = self.feed
        match prgm:
            case Literal(value):
                return str(value).replace("\n", "")
            case TensorFormat():
                return self.format(prgm)
            case Size(tns, axis):
                return f"size({self(tns)}, {self(axis)})"
            case Alias(name):
                return str(name)
            case Index(name):
                return str(name)
            case Access(tns, idxs):
                return f"{self(tns)}[{', '.join(self(idx) for idx in idxs)}]"
            case Call(fn, args):
                args_e = tuple(self(arg) for arg in args)
                return f"{self(fn)}({', '.join(args_e)})"
            case Einsum(op, tns, idxs, arg):
                op_str = f"{op.val}="
                self.exec(
                    f"{self.feed}{self(tns)}["
                    f"{', '.join(self(idx) for idx in idxs)}] "
                    f"{op_str} {self(arg)}"
                )
                return None
            case Initialize(tns, fmt, args):
                spec = self.format(fmt)
                if args:
                    spec = f"{spec[:-1]}, {', '.join(self(arg) for arg in args)})"
                self.exec(f"{feed}{self(tns)} = {spec}")
                return None
            case IndexAssign(tns, idxs, val):
                self.exec(
                    f"{feed}{self(tns)}[{', '.join(self(idx) for idx in idxs)}]"
                    f" = {self(val)}"
                )
                return None
            case Body(bodies):
                ctx_2 = self.subblock()
                for body in bodies:
                    ctx_2(body)
                self.exec(ctx_2.emit())
                return None
            case Return(args):
                args = tuple(self(arg) for arg in args)
                self.exec(f"{feed}return {args}\n")
                return None
            case While(cond, bodies):
                self.exec(f"{feed}while {self(cond)}")
                ctx_2 = self.subblock()
                for body in bodies:
                    ctx_2(body)
                self.exec(ctx_2.emit())
                self.exec(f"{feed}end")
                return None
            case IfElse(cond, if_bodies, else_bodies):
                self.exec(f"{feed}if {self(cond)}")
                if_ctx = self.subblock()
                for body in if_bodies:
                    if_ctx(body)
                self.exec(if_ctx.emit())
                if else_bodies:
                    self.exec(f"{feed}else")
                    else_ctx = self.subblock()
                    for body in else_bodies:
                        else_ctx(body)
                    self.exec(else_ctx.emit())
                self.exec(f"{feed}end")
                return None
            case Break():
                self.exec(f"{feed}break")
                return None
            case Continue():
                self.exec(f"{feed}continue")
                return None
            case Function(name, args, body, arg_formats):
                args_str = ", ".join(
                    f"{self(arg)}: {self.format(fmt)}"
                    for arg, fmt in zip(args, arg_formats, strict=True)
                )
                self.exec(f"{feed}function {self(name)}({args_str})")
                self(body)
                self.exec(f"{feed}end")
                return None
            case _:
                raise ValueError(f"Unknown expression type: {type(prgm)}")
