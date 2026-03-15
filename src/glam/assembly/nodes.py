from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Self, cast
from ..symbolic.term import Term, TermTree

from finchlite.finch_assembly import AssemblyKernel


class GlamAssemblyNode(Term):
    @classmethod
    def head(cls):
        """Returns the head of the node."""
        return cls

    @classmethod
    def make_term(cls, head, *children: Term) -> Self:
        return head.from_children(*children)

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        return cls(*children)

    def __str__(self):
        """Returns a string representation of the node."""
        ctx = GlamAssemblyPrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


class GlamAssemblyTree(GlamAssemblyNode, TermTree):
    @property
    @abstractmethod
    def children(self) -> list[GlamAssemblyNode]:  # type: ignore[override]
        ...


class GlamAssemblyExpression(GlamAssemblyNode, ABC):
    @abstractmethod
    def get_idxs(self) -> set["Index"]: ...


@dataclass(eq=True, frozen=True)
class Body(GlamAssemblyTree):
    bodies: tuple[GlamAssemblyNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # The last child is the returnValues tuple, all others are bodies
        if len(children) < 1:
            raise ValueError("Body expects at least 1 child")
        bodies = children

        return cls(
            tuple(cast(GlamAssemblyNode, b) for b in bodies),
        )

    @property
    def children(self):
        return [*self.bodies]


@dataclass(eq=True, frozen=True)
class Literal(GlamAssemblyExpression):
    """
    Literal
    """

    val: Any

    def __hash__(self):
        return hash(self.val)

    def __eq__(self, other):
        return isinstance(other, Literal) and self.val == other.val

    def get_idxs(self) -> set["Index"]:
        return set()


@dataclass(eq=True, frozen=True)
class Index(GlamAssemblyNode):
    """
    Represents a  AST expression for an index named `name`.

    Attributes:
        name: The name of the index.
    """

    name: str

    def get_idxs(self) -> set["Index"]:
        return {self}

    def __lt__(self, other):
        """Defines the less than operator for sorting instances"""
        return self.name < other.name


@dataclass(eq=True, frozen=True)
class Alias(GlamAssemblyNode):
    """
    Represents a  AST expression for an index named `name`.

    Attributes:
        name: The name of the index.
    """

    name: str

    def get_idxs(self) -> set["Index"]:
        return set()


@dataclass(eq=True, frozen=True)
class Access(GlamAssemblyExpression, GlamAssemblyTree):
    """
    Access

    Tensor access like a[i, j].

    Attributes:
        tensor: The tensor to access.
        idxs: The indices at which to access the tensor.
    """

    tns: Alias
    idxs: tuple[GlamAssemblyExpression, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # First child is tns, rest are indices
        if len(children) < 1:
            raise ValueError("Access expects at least 1 child")
        tns = cast(GlamAssemblyExpression, children[0])
        idxs = cast(tuple[GlamAssemblyExpression, ...], children[1:])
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
class Call(GlamAssemblyExpression, GlamAssemblyTree):
    """
    Call

    Represents an operation like + or * on pointwise expressions for multiple operands.
    If operation is not commutative, pointwise node must be binary, with 2 args at most.

    Attributes:
        op: The function to apply e.g.,
            operator.add, operator.mul, operator.subtract, operator.div, etc...
            Must be a callable.
        args: The arguments to the operation.
    """

    op: Literal
    args: tuple[GlamAssemblyExpression, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # First child is op, rest are args
        if len(children) < 2:
            raise ValueError("Call expects at least 2 children (op + 1 arg)")
        op = cast(Literal, children[0])
        args = cast(tuple[GlamAssemblyExpression, ...], children[1:])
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
class Produces(GlamAssemblyTree):
    """
    Represents a logical AST statement that returns `args...` from the current plan.
    Halts execution of the program.

    Attributes:
        args: The arguments to return.
    """

    args: tuple[Alias, ...]

    @property
    def children(self):
        """Returns the children of the node."""
        return [*self.args]

    @classmethod
    def from_children(cls, *args):
        return cls(args)


class Kernel(GlamAssemblyTree):
    kernel: AssemblyKernel
    input: tuple[Alias, ...]

    @property
    def children(self):
        """Returns the children of the node."""
        return [self.kernel, *self.input]

    @classmethod
    def from_children(cls, *args):
        if len(args) < 2:
            raise ValueError(
                "Kernel expects at least 2 children (kernel + atleast 1 input)"
            )
        kernel = cast(AssemblyKernel, args[0])
        input = cast(tuple[Alias, ...], args[1:])
        return cls(kernel, input)


@dataclass(eq=True, frozen=True)
class Loop(GlamAssemblyTree):
    cond: Call
    bodies: tuple[GlamAssemblyNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 2:
            raise ValueError("Loop expects at least 2 child (cond + atleast 1 body)")
        cond = cast(Call, children[0])
        bodies = cast(tuple[GlamAssemblyNode, ...], children[1:])
        return cls(cond, bodies)

    @property
    def children(self):
        return [self.cond, *self.bodies]


@dataclass(eq=True, frozen=True)
class Function(GlamAssemblyTree):

    name: Literal
    args: tuple[Alias, ...]
    body: Body

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        """Creates a term with the given head and arguments."""
        name = cast(Literal, children[0])
        args = cast(tuple[Alias, ...], children[1:-1])
        body = cast(Body, children[-1])
        return cls(name, args, body)

    @property
    def children(self):
        """Returns the children of the node."""
        return [self.name, *self.args, self.body]


class GlamAssemblyPrinterContext:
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
        blk = super().block()
        blk.indent = self.indent
        blk.tab = self.tab
        return blk

    def subblock(self):
        blk = self.block()
        blk.indent = self.indent + 1
        return blk

    def __call__(self, prgm: GlamAssemblyNode):
        feed = self.feed
        match prgm:
            case Literal(value):
                return str(value).replace("\n", "")
            case Alias(name):
                return str(name)
            case Index(name):
                return str(name)
            case Access(tns, idxs):
                return f"{self(tns)}[{', '.join(self(idx) for idx in idxs)}]"
            case Call(fn, args):
                args_e = tuple(self(arg) for arg in args)
                if len(args) == 2:
                    return f"({args_e[0]} {fn.val} {args_e[1]})"
                if len(args) == 1:
                    return f"{fn.val}{args_e[0]}"
                return f"{self(fn)}({', '.join(args_e)})"
            case Einsum(op, is_inplace, tns, idxs, arg):
                op_str = f"{op.val}="
                if is_inplace:
                    op_str += ":"
                self.exec(
                    f"{self.feed}{self(tns)}["
                    f"{', '.join(self(idx) for idx in idxs)}] "
                    f"{op_str} {self(arg)}"
                )
                return None
            case Body(bodies):
                self.exec(f"{self.feed}plan:")
                ctx_2 = self.subblock()
                for body in bodies:
                    ctx_2(body)
                self.exec(ctx_2.emit())
                return None
            case Produces(args):
                args = tuple(self(arg) for arg in args)
                self.exec(f"{feed}return {args}\n")
                return None
            case Function(name, args, body):
                args_str = ", ".join(self(arg) for arg in args)
                self.exec(f"{feed}function {self(name)}({args_str})")
                self(body)
                self.exec(f"{feed}end")
                return None
            case _:
                raise ValueError(f"Unknown expression type: {type(prgm)}")
