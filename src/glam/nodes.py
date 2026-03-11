from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Self, cast
from .symbolic.term import Term, TermTree
from finchlite.finch_assembly import AssemblyKernel
import finchlite.finch_logic as lgc


class GlamNode(Term):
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
        ctx = GlamPrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


class GlamTree(GlamNode, TermTree):
    @property
    @abstractmethod
    def children(self) -> list[GlamNode]:  # type: ignore[override]
        ...


class GlamEinsumExpr(GlamNode, ABC):
    @abstractmethod
    def get_idxs(self) -> set["Index"]: ...


@dataclass(eq=True, frozen=True)
class GlamBody(GlamTree):
    bodies: tuple[GlamNode, ...] = ()

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # The last child is the returnValues tuple, all others are bodies
        if len(children) < 1:
            raise ValueError("GlamBody expects at least 1 child")
        bodies = children

        return cls(
            tuple(cast(GlamNode, b) for b in bodies),
        )

    @property
    def children(self):
        return [*self.bodies]


@dataclass(eq=True, frozen=True)
class Literal(GlamEinsumExpr):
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
class Index(GlamEinsumExpr):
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
class Alias(GlamEinsumExpr):
    """
    Represents a  AST expression for an index named `name`.

    Attributes:
        name: The name of the index.
    """

    name: str

    def get_idxs(self) -> set["Index"]:
        return set()


@dataclass(eq=True, frozen=True)
class Access(GlamEinsumExpr, GlamTree):
    """
    Access

    Tensor access like a[i, j].

    Attributes:
        tensor: The tensor to access.
        idxs: The indices at which to access the tensor.
    """

    tns: Alias
    idxs: tuple[GlamEinsumExpr, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # First child is tns, rest are indices
        if len(children) < 1:
            raise ValueError("Access expects at least 1 child")
        tns = cast(GlamEinsumExpr, children[0])
        idxs = cast(tuple[GlamEinsumExpr, ...], children[1:])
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
class Call(GlamEinsumExpr, GlamTree):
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
    args: tuple[GlamEinsumExpr, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # First child is op, rest are args
        if len(children) < 2:
            raise ValueError("Call expects at least 2 children (op + 1 arg)")
        op = cast(Literal, children[0])
        args = cast(tuple[GlamEinsumExpr, ...], children[1:])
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
class GlamLoop(GlamTree):
    cond: Call
    bodies: tuple[GlamNode, ...] = ()

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 2:
            raise ValueError(
                "GlamLoop expects at least 2 child (cond + atleast 1 body)"
            )
        cond = cast(Call, children[0])
        bodies = cast(tuple[GlamNode, ...], children[1:])
        return cls(cond, bodies)

    @property
    def children(self):
        return [self.cond, *self.bodies]


@dataclass(eq=True, frozen=True)
class Produces(GlamTree):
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


@dataclass(eq=True, frozen=True)
class GlamEinsum(GlamTree):
    """
    Einsum

    A einsum operation that maps pointwise expressions and aggregates them.

    Attributes:
        op: The function to apply to the pointwise expressions
                    (e.g. +=, f=, max=, etc...).

        idxs: The indices that are used in the output
                    (i.e. i, j).

        arg: The pointwise expression that
                    is mapped and aggregated.
    """

    op: Literal
    tns: Alias
    idxs: tuple[Index, ...]
    arg: GlamEinsumExpr

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # Expecting exactly 4 children
        if len(children) != 4:
            raise ValueError(f"Einsum expects 4 children, got {len(children)}")
        op = cast(Literal, children[0])
        tns = cast(Alias, children[1])
        idxs = cast(tuple[GlamEinsumExpr, ...], children[2])
        arg = cast(GlamEinsumExpr, children[3])
        return cls(op, tns, idxs, arg)

    @property
    def children(self):
        return [self.op, self.tns, self.idxs, self.arg]


@dataclass(eq=True, frozen=True)
class GlamMaskedEinsum(GlamEinsum):
    mask: GlamEinsumExpr
    double_buffer: Alias

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # Expecting exactly 4 children
        if len(children) != 6:
            raise ValueError(f"Einsum expects 6 children, got {len(children)}")
        op = cast(Literal, children[0])
        tns = cast(Alias, children[1])
        idxs = cast(tuple[GlamEinsumExpr, ...], children[2])
        arg = cast(GlamEinsumExpr, children[3])
        mask = cast(GlamEinsumExpr, children[4])
        double_buffer = cast(Alias, children[5])
        return cls(op, tns, idxs, arg, mask, double_buffer)

    @property
    def children(self):
        return [self.op, self.tns, self.idxs, self.arg, self.mask, self.double_buffer]


@dataclass(eq=True, frozen=True)
class GlamBufferReset(GlamTree):
    tns: Alias
    val: Literal

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        # Expecting exactly 4 children
        if len(children) != 2:
            raise ValueError(f"Einsum expects 2 children, got {len(children)}")
        tns = cast(Alias, children[0])
        val = cast(Literal, children[1])
        return cls(tns, val)

    @property
    def children(self):
        return [self.tns, self.val]


@dataclass(eq=True, frozen=True)
class GlamFunction(GlamTree):

    name: Alias
    args: tuple[Alias, ...]
    body: GlamBody

    @property
    def children(self):
        """Returns the children of the node."""
        return [self.name, *self.args, self.body]

    @classmethod
    def from_children(cls, name, *args, body):
        """Creates a term with the given head and arguments."""
        return cls(name, args, body)

@dataclass(eq=True, frozen=True)
class GlamKernel(GlamTree):
    lgc_ir: lgc.LogicNode
    input: tuple[Alias, ...]
    output: Alias

    @property
    def children(self):
        """Returns the children of the node."""
        return [self.lgc_ir, *self.input, self.output]

    @classmethod
    def from_children(cls, lgc_ir, *input, output):
        """Creates a term with the given head and arguments."""
        return cls(lgc_ir, input, output)

# TODO: Add GlamFunction node to GlamPrinterContext
class GlamPrinterContext:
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

    def __call__(self, prgm: GlamNode):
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
            case GlamEinsum(op, tns, idxs, arg):
                op_str = op.val
                self.exec(
                    f"{self.feed}{self(tns)}["
                    f"{', '.join(self(idx) for idx in idxs)}] "
                    f"{op_str}= {self(arg)}"
                )
                return None
            case GlamBody(bodies):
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
            case _:
                raise ValueError(f"Unknown expression type: {type(prgm)}")
