# import operator
# from abc import ABC, abstractmethod
# from dataclasses import dataclass
# from typing import Any, Self, cast

# from finchlite.algebra import (
#     overwrite,
#     promote_max,
#     promote_min,
# )
# from finchlite.symbolic import Context, Term, TermTree
# from finchlite.util.print import qual_str

# class GlamNode(Term):
#     @classmethod
#     def head(cls):
#         """Returns the head of the node."""
#         return cls

#     @classmethod
#     def make_term(cls, head, *children: Term) -> Self:
#         return head.from_children(*children)

#     @classmethod
#     def from_children(cls, *children: Term) -> Self:
#         return cls(*children)

#     def __str__(self):
#         """Returns a string representation of the node."""
#         ctx = GlamPrinterContext()
#         res = ctx(self)
#         return res if res is not None else ctx.emit()
    
# class GlamTree(GlamNode, TermTree):
#     @property
#     @abstractmethod
#     def children(self) -> list[GlamNode]:  # type: ignore[override]
#         ...

# class GlamEinsumExpr(GlamNode, ABC):
#     @abstractmethod
#     def get_idxs(self) -> set["Index"]:
#         pass

# @dataclass(eq=True, frozen=True)
# class GlamBlock(GlamTree):
#     bodies: tuple[GlamNode, ...] = ()

#     @classmethod
#     def from_children(cls, *children: Term) -> Self:
#         # The last child is the returnValues tuple, all others are bodies
#         if len(children) < 1:
#             raise ValueError("Plan expects at least 1 child")
#         bodies = children

#         return cls(
#             tuple(cast(GlamNode, b) for b in bodies),
#         )

#     @property
#     def children(self):
#         return [*self.bodies]
    
# @dataclass(eq=True, frozen=True)
# class GlamLoop(GlamBlock):
#     expr: GlamEinsumExpr

# @dataclass(eq=True, frozen=True)
# class Literal(GlamEinsumExpr):
#     """
#     Literal
#     """

#     val: Any

#     def __hash__(self):
#         return hash(self.val)

#     def __eq__(self, other):
#         return isinstance(other, Literal) and self.val == other.val

#     def get_idxs(self) -> set["Index"]:
#         return set()


# @dataclass(eq=True, frozen=True)
# class Index(GlamEinsumExpr):
#     """
#     Represents a  AST expression for an index named `name`.

#     Attributes:
#         name: The name of the index.
#     """

#     name: str

#     def get_idxs(self) -> set["Index"]:
#         return {self}


# @dataclass(eq=True, frozen=True)
# class Alias(GlamEinsumExpr):
#     """
#     Represents a  AST expression for an index named `name`.

#     Attributes:
#         name: The name of the index.
#     """

#     name: str

#     def get_idxs(self) -> set["Index"]:
#         return set()


# @dataclass(eq=True, frozen=True)
# class Access(GlamEinsumExpr, GlamTree):
#     """
#     Access

#     Tensor access like a[i, j].

#     Attributes:
#         tensor: The tensor to access.
#         idxs: The indices at which to access the tensor.
#     """

#     tns: GlamEinsumExpr
#     idxs: tuple[GlamEinsumExpr, ...]  # (Field('i'), Field('j'))
#     # Children: None (leaf)

#     @classmethod
#     def from_children(cls, *children: Term) -> Self:
#         # First child is tns, rest are indices
#         if len(children) < 1:
#             raise ValueError("Access expects at least 1 child")
#         tns = cast(GlamEinsumExpr, children[0])
#         idxs = cast(tuple[GlamEinsumExpr, ...], children[1:])
#         return cls(tns, tuple(idxs))

#     @property
#     def children(self):
#         return [self.tns, *self.idxs]

#     def get_idxs(self) -> set["Index"]:
#         idxs = set()
#         for idx in self.idxs:
#             idxs.update(idx.get_idxs())
#         return idxs


# @dataclass(eq=True, frozen=True)
# class Call(GlamEinsumExpr, GlamTree):
#     """
#     Call

#     Represents an operation like + or * on pointwise expressions for multiple operands.
#     If operation is not commutative, pointwise node must be binary, with 2 args at most.

#     Attributes:
#         op: The function to apply e.g.,
#             operator.add, operator.mul, operator.subtract, operator.div, etc...
#             Must be a callable.
#         args: The arguments to the operation.
#     """

#     op: Literal  # the function to apply e.g., operator.add
#     args: tuple[GlamEinsumExpr, ...]  # Subtrees
#     # input_fields: tuple[tuple[Field, ...], ...]
#     # Children: The args

#     @classmethod
#     def from_children(cls, *children: Term) -> Self:
#         # First child is op, rest are args
#         if len(children) < 2:
#             raise ValueError("Call expects at least 2 children (op + 1 arg)")
#         op = cast(Literal, children[0])
#         args = cast(tuple[GlamEinsumExpr, ...], children[1:])
#         return cls(op, tuple(args))

#     @property
#     def children(self):
#         return [self.op, *self.args]

#     def get_idxs(self) -> set["Index"]:
#         idxs = set()
#         for arg in self.args:
#             idxs.update(arg.get_idxs())
#         return idxs


# @dataclass(eq=True, frozen=True)
# class Produces(GlamTree):
#     """
#     Represents a logical AST statement that returns `args...` from the current plan.
#     Halts execution of the program.

#     Attributes:
#         args: The arguments to return.
#     """

#     args: tuple[GlamNode, ...]

#     @property
#     def children(self):
#         """Returns the children of the node."""
#         return [*self.args]

#     @classmethod
#     def from_children(cls, *args):
#         return cls(args)
    
# @dataclass(eq=True, frozen=True)
# class GlamEinsum(GlamTree):
#     """
#     Einsum

#     A einsum operation that maps pointwise expressions and aggregates them.

#     Attributes:
#         op: The function to apply to the pointwise expressions
#                     (e.g. +=, f=, max=, etc...).

#         idxs: The indices that are used in the output
#                     (i.e. i, j).

#         arg: The pointwise expression that
#                     is mapped and aggregated.
#     """

#     op: Literal
#     tns: Alias
#     idxs: tuple[GlamEinsumExpr, ...]
#     arg: GlamEinsumExpr

#     @classmethod
#     def from_children(cls, *children: Term) -> Self:
#         # Expecting exactly 4 children
#         if len(children) != 4:
#             raise ValueError(f"Einsum expects 4 children, got {len(children)}")
#         op = cast(Literal, children[0])
#         tns = cast(Alias, children[1])
#         idxs = cast(tuple[GlamEinsumExpr, ...], children[2])
#         arg = cast(GlamEinsumExpr, children[3])
#         return cls(op, tns, idxs, arg)

#     @property
#     def children(self):
#         return [self.op, self.tns, self.idxs, self.arg]


# infix_strs = {
#     overwrite: "",
#     operator.add: "+",
#     operator.sub: "-",
#     operator.mul: "*",
#     operator.truediv: "/",
#     operator.mod: "%",
#     operator.pow: "**",
#     operator.and_: "&",
#     operator.or_: "|",
#     operator.xor: "^",
#     operator.floordiv: "//",
#     operator.mod: "%",
#     operator.pow: "**",
#     promote_max: "max",
#     promote_min: "min",
# }


# unary_strs = {
#     operator.add: "+",
#     operator.pos: "+",
#     operator.sub: "-",
#     operator.neg: "-",
#     operator.invert: "~",
# }


# class GlamPrinterContext(Context):
#     def __init__(self, tab="    ", indent=0):
#         super().__init__()
#         self.tab = tab
#         self.indent = indent

#     @property
#     def feed(self) -> str:
#         return self.tab * self.indent

#     def emit(self):
#         return "\n".join([*self.preamble, *self.epilogue])

#     def block(self):
#         blk = super().block()
#         blk.indent = self.indent
#         blk.tab = self.tab
#         return blk

#     def subblock(self):
#         blk = self.block()
#         blk.indent = self.indent + 1
#         return blk

#     def __call__(self, prgm: GlamNode):
#         feed = self.feed
#         match prgm:
#             case Literal(value):
#                 return qual_str(value).replace("\n", "")
#             case Alias(name):
#                 return str(name)
#             case Index(name):
#                 return str(name)
#             case Access(tns, idxs):
#                 return f"{self(tns)}[{', '.join(self(idx) for idx in idxs)}]"
#             case Call(fn, args):
#                 args_e = tuple(self(arg) for arg in args)
#                 if len(args) == 2 and fn.val in infix_strs:
#                     return f"({args_e[0]} {infix_strs[fn.val]} {args_e[1]})"
#                 if len(args) == 1 and fn.val in unary_strs:
#                     return f"{unary_strs[fn.val]}{args_e[0]}"
#                 return f"{self(fn)}({', '.join(args_e)})"
#             case GlamEinsum(op, tns, idxs, arg):
#                 op_str = infix_strs.get(op.val, op.val.__name__)
#                 self.exec(
#                     f"{self.feed}{self(tns)}["
#                     f"{', '.join(self(idx) for idx in idxs)}] "
#                     f"{op_str}= {self(arg)}"
#                 )
#                 return None
#             case GlamBlock(bodies):
#                 self.exec(f"{self.feed}plan:")
#                 ctx_2 = self.subblock()
#                 for body in bodies:
#                     ctx_2(body)
#                 self.exec(ctx_2.emit())
#                 return None
#             case Produces(args):
#                 args = tuple(self(arg) for arg in args)
#                 self.exec(f"{feed}return {args}\n")
#                 return None
#             case _:
#                 raise ValueError(f"Unknown expression type: {type(prgm)}")