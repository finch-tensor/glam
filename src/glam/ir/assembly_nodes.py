"""Glam Assembly: control flow around compiled Finch kernels and tensor
initializations, which is lowered to a Julia module.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Self, cast

from finch.algebra import TensorFType
from finch.compile_jl.compiler import FinchJLKernel
from finch.symbolic.term import Term, TermTree

from .core_nodes import Alias, Index, Literal

Scalar = Literal | Alias


@dataclass(frozen=True)
class AssemblyNode(Term):
    @classmethod
    def head(cls):
        return cls

    @classmethod
    def make_term(cls, head, *children: Term) -> Self:
        return head.from_children(*children)

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        return cls(*children)

    def __str__(self):
        ctx = AssemblyPrinterContext()
        res = ctx(self)
        return res if res is not None else ctx.emit()


class AssemblyTree(AssemblyNode, TermTree):
    @property
    @abstractmethod
    def children(self) -> list[Term]:  # type: ignore[override]
        ...


@dataclass(frozen=True)
class OpaqueFinchKernel(AssemblyNode):
    """A kernel block compiled to a Finch Julia kernel.

    Finch kernels cannot allocate tensors so the input arguments include the
    actual inputs as well as new tensors that need to be used within the kernel.

        arguments: tensors the kernel expects as inputs
        live_args: aliases bound before the call whose tensors the kernel
            reads, the sources of pre_buffer_swap included
        produced: tensors that the kernel writes to and returns
        shape_vars: shapes of tensors
        displaced: arguments whose tensors the results of the call replace,
            released to the free pool before the call
        reallocated: arguments allocated for the call whose alias is still
            bound to a tensor nothing reads again, released to the free pool
            before the arguments are allocated
        pre_buffer_swap: pairs (A, B), where A takes the tensor of B before
            the call and, when B is an argument, B takes the storage
            allocated for A
    """

    kernel: FinchJLKernel
    arguments: dict[Alias, TensorFType]
    live_args: tuple[Alias, ...]
    produced: tuple[Alias, ...]
    shape_vars: dict[Alias, tuple[Index | None, ...]]
    displaced: tuple[Alias, ...] = ()
    pre_buffer_swap: tuple[tuple[Alias, Alias], ...] = ()
    reallocated: tuple[Alias, ...] = ()


@dataclass(frozen=True)
class Initialize(AssemblyNode):
    """Bind tns to a new tensor of ftype filled with its fill, whose
    dimensions have the extents args."""

    tns: Alias
    ftype: TensorFType
    args: tuple[Scalar, ...]


# The Julia kernels run outside of Finch kernels.
CUSTOM_KERNELS = frozenset(
    {
        "glam_transpose",
        "glam_has_transpose",
        "glam_dimension_size",
        "glam_size",
        "glam_diagonal",
        "glam_arange",
        "glam_outdegree",
        "glam_nnz",
        "glam_count_nnz",
    }
)


@dataclass(frozen=True)
class CustomConstructor(AssemblyNode):
    """Bind tns, of format ftype, to the result of the custom kernel name
    called on args, which allocates the result. A transpose also takes the
    perm of its axes, a stored count or nnz the level it counts, if any, and
    a size the axis it reads."""

    tns: Alias
    name: str
    args: tuple[Alias, ...]
    ftype: TensorFType
    perm: tuple[int, ...] = ()

    def __post_init__(self):
        if self.name not in CUSTOM_KERNELS:
            raise ValueError(f"Unknown custom kernel {self.name}")


@dataclass(frozen=True)
class Release(AssemblyNode):
    """Return the storage of tns to the free pool, as nothing reads it again,
    and unbind tns. Releasing an unbound tns does nothing, so a tensor may be
    released more than once.
    """

    tns: Alias


@dataclass(frozen=True)
class While(AssemblyTree):
    cond: Scalar
    bodies: tuple[AssemblyNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) < 1:
            raise ValueError("While expects a condition")
        cond = cast(Scalar, children[0])
        return cls(cond, tuple(cast(AssemblyNode, body) for body in children[1:]))

    @property
    def children(self):
        return [self.cond, *self.bodies]


@dataclass(frozen=True)
class IfElse(AssemblyTree):
    cond: Scalar
    if_bodies: tuple[AssemblyNode, ...]
    else_bodies: tuple[AssemblyNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        if len(children) != 3:
            raise ValueError(
                "IfElse expects 3 children (condition + if body + else body)"
            )
        cond = cast(Scalar, children[0])
        if_bodies = cast(tuple[AssemblyNode, ...], children[1])
        else_bodies = cast(tuple[AssemblyNode, ...], children[2])
        return cls(cond, if_bodies, else_bodies)

    @property
    def children(self):
        return [self.cond, self.if_bodies, self.else_bodies]


@dataclass(frozen=True)
class Break(AssemblyTree):
    @property
    def children(self):
        return []


@dataclass(frozen=True)
class Return(AssemblyTree):
    """Return aliases from the current function."""

    args: tuple[Alias, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        return cls(tuple(cast(Alias, arg) for arg in children))

    @property
    def children(self):
        return [*self.args]


@dataclass(frozen=True)
class Function(AssemblyTree):
    name: Literal
    args: tuple[Alias, ...]
    bodies: tuple[AssemblyNode, ...]

    @classmethod
    def from_children(cls, *children: Term) -> Self:
        """Build a function from its name, arguments, and statements."""
        if len(children) != 3:
            raise ValueError("Function expects 3 children (name + args + bodies)")
        name = cast(Literal, children[0])
        args = cast(tuple[Alias, ...], children[1])
        bodies = cast(tuple[AssemblyNode, ...], children[2])
        return cls(name, args, bodies)

    @property
    def children(self):
        return [self.name, self.args, self.bodies]


def kernels(node: AssemblyNode) -> Iterator[OpaqueFinchKernel]:
    """The kernels of node, in program order."""
    match node:
        case OpaqueFinchKernel():
            yield node
        case Function(_, _, bodies) | While(_, bodies):
            for body in bodies:
                yield from kernels(body)
        case IfElse(_, if_bodies, else_bodies):
            for body in (*if_bodies, *else_bodies):
                yield from kernels(body)


class AssemblyPrinterContext:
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

    def _names(self, aliases) -> str:
        return ", ".join(self(alias) for alias in aliases)

    def _bodies(self, bodies: tuple[AssemblyNode, ...]) -> None:
        ctx_2 = self.subblock()
        for body in bodies:
            ctx_2(body)
        self.exec(ctx_2.emit())

    def __call__(self, prgm: AssemblyNode | Scalar):
        feed = self.feed
        match prgm:
            case Literal(value):
                return str(value).replace("\n", "")
            case Alias(name):
                return str(name)
            case OpaqueFinchKernel(
                kernel, arguments, _, produced, _, displaced, swaps, reallocated
            ):
                for alias in reallocated:
                    self.exec(f"{feed}release({self(alias)})")
                for dst, src in swaps:
                    if src in arguments:
                        self.exec(f"{feed}{self(dst)}, {self(src)} = {self(src)}, {self(dst)}")
                    else:
                        self.exec(f"{feed}{self(dst)} = {self(src)}")
                for alias in displaced:
                    self.exec(f"{feed}release({self(alias)})")
                self.exec(
                    f"{feed}{self._names(produced)} = "
                    f"{kernel.func_name}({self._names(arguments)})"
                )
                return None
            case Initialize(tns, ftype, args):
                self.exec(f"{feed}{self(tns)} = {ftype}({self._names(args)})")
                return None
            case CustomConstructor(tns, name, args, _, perm):
                perm_str = f", {perm}" if perm else ""
                self.exec(f"{feed}{self(tns)} = {name}({self._names(args)}{perm_str})")
                return None
            case Release(tns):
                self.exec(f"{feed}release({self(tns)})")
                return None
            case While(cond, bodies):
                self.exec(f"{feed}while {self(cond)}")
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
                return None
            case Return(args):
                self.exec(f"{feed}return {self._names(args)}")
                return None
            case Function(name, args, bodies):
                self.exec(f"{feed}function {self(name)}({self._names(args)})")
                self._bodies(bodies)
                self.exec(f"{feed}end")
                return None
            case _:
                raise ValueError(f"Unknown assembly node: {type(prgm)}")
