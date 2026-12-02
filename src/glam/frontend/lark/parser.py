"""
Original Grammar from finch-tensor. Modified for use in GLAM.
Ref: https://github.com/finch-tensor/finch-tensor/blob/main/src/finch/finch_einsum/parser.py
"""

import math
import warnings
from collections.abc import Mapping
from typing import Any, cast

import numpy as np
from lark import Lark, Tree, Token
from ...ir import core_nodes as glm
from ...ir.formats import LEVEL_FTYPES, fiber_ftype, level_names
from ...ir.operators import argmin, first, second, secondi, splitmix64, udiv, xorshift64
from ...passes.core_analyze.liveness_analysis import (
    get_definitions_in_stmt,
    get_variables_in_expr,
    get_variables_in_stmt,
)
from ...passes.utils import SIZE_FORMAT, is_permutation, make_transpose, nested_statements
from finch.algebra import ffuncs
from finch.symbolic import gensym
from finch.finch_einsum.parser import nary_ops, reduction_ops, unary_ops
from finch.tensor import FiberTensorFType


class SemanticError(ValueError):
    """Raised when a program refers to an undefined variable."""


class SemanticWarning(UserWarning):
    """Warned of when a program is valid but likely not what was meant."""


# Operators apply to values.
call_operators = {
    "equal": ffuncs.equal,
    "where": ffuncs.where,
    "min": ffuncs.min,
    "max": ffuncs.max,
    # GraphBLAS multiplies, which only apply where both operands are stored.
    # LowerStructuralOps rewrites them into where calls.
    "first": first,
    "second": second,
    "secondi": secondi,
    # Random states as LAGraph makes them: splitmix64 seeds them as
    # LAGraph_Random_Seed, xorshift64 advances them as LAGraph_Random_Next,
    # and udiv divides them as unsigned integers.
    "splitmix64": splitmix64,
    "xorshift64": xorshift64,
    "udiv": udiv,
}

# Reductions an op= update may use. argmin= writes the reduced index at
# which its expression is least.
update_operators = {**reduction_ops, "argmin": argmin}

# Function calls bind a whole tensor built from the tensor or scalar passed
# to them, which a custom kernel computes outside of Finch kernels,
# size(X, k) the scalar extent of axis k of X. Their arguments, and those of
# Tensor, are bare names or literals, the only place a name may appear
# without being indexed. VerifyCustomConstructors checks the argument each
# one takes.
custom_constructors = frozenset(
    {"transpose", "stored", "diagonal", "outdegree", "arange", glm.SIZE}
)

lark_parser = Lark(
    """
    %import common.CNAME
    %import common.SIGNED_INT
    %import common.SIGNED_FLOAT
    %import common.NEWLINE
    %ignore " " | NEWLINE

    COMMENT: /#[^\\n]*/
    %ignore COMMENT

    start: "function" FUNC_NAME "(" func_args ")" program END format_decls

    // Mechanism Block
    func_args: (TNS ",")* TNS?
    program: statement*
    block: statement*
    statement: while | fixpoint | if_else | break | return | create | custom_constructor | einsum
    while: WHILE "(" expr ")" block END
    fixpoint: FIXPOINT "(" (TNS ("," TNS)*)? ")" block END
    if_else: IF "(" expr ")" block (ELSE block)? END
    break: BREAK
    return: RETURN TNS ("," TNS)*
    create: TNS "=" TENSOR "(" (ctor_arg ("," ctor_arg)*)? ")"
    custom_constructor: TNS "=" FUNC_NAME "(" ctor_arg ("," ctor_arg)* ")"
    // The arguments of a function call statement are bare names or literals.
    ctor_arg: TNS | literal
    einsum: increment | assign
    increment: access (OP | FUNC_NAME) "=" expr
    assign: access "=" expr

    // Policy Block
    format_decls: format_decl*
    format_decl: TNS ":" format (PIPE format)*
    format: TENSOR "(" format_spec ")" | SCALAR "(" fill ")"
    format_spec: LEVEL "(" (format_spec | fill) ")"
    fill: bool_literal | int_literal | float_literal | infinity_literal

    // Python operator precedence (lowest to highest)
    expr: or_expr
    or_expr: and_expr (OR and_expr)*
    and_expr: not_expr (AND not_expr)*
    not_expr: NOT not_expr | comparison_expr
    comparison_expr: bitwise_or_expr ((EQ | NE | LT | LE | GT | GE) bitwise_or_expr)*
    bitwise_or_expr: bitwise_xor_expr (PIPE bitwise_xor_expr)*
    bitwise_xor_expr: bitwise_and_expr (CARET bitwise_and_expr)*
    bitwise_and_expr: shift_expr (AMPERSAND shift_expr)*
    shift_expr: add_expr ((LSHIFT | RSHIFT) add_expr)*
    add_expr: mul_expr ((PLUS | MINUS) mul_expr)*
    mul_expr: unary_expr ((MUL | DIV | FLOORDIV | MOD) unary_expr)*
    unary_expr: (PLUS | MINUS | TILDE) unary_expr | power_expr
    power_expr: primary (POW unary_expr)?
    primary: call | access | literal | "(" expr ")"
    call: FUNC_NAME "(" [call_arg ("," call_arg)*] ")"
    call_arg: expr | TNS

    // Word keywords have negative priority, so when a name such as not_seen
    // could also lex as a keyword and a name, the name wins.
    OR.-1: "or"
    AND.-1: "and"
    NOT.-1: "not"
    EQ: "=="
    NE: "!="
    LT: "<"
    LE: "<="
    GT: ">"
    GE: ">="
    PIPE: "|"
    CARET: "^"
    AMPERSAND: "&"
    LSHIFT: "<<"
    RSHIFT: ">>"
    PLUS: "+"
    MINUS: "-"
    MUL: "*"
    DIV: "/"
    FLOORDIV: "//"
    MOD: "%"
    POW: "**"
    TILDE: "~"

    OP: "+" | "-" | "*" | "or" | "and" | "|" | "&" | "^" | "<<" | ">>"
          | "//" | "/" | "%" | "**" | ">" | "<" | ">=" | "<=" | "==" | "!="

    // An access is indexed by loop indices and by scalar expressions, the
    // positions of a slice.
    access: TNS "[" (access_idx ("," access_idx)*)? "]"
    ?access_idx: IDX | expr
    literal: bool_literal | complex_literal | float_literal | int_literal | infinity_literal
    bool_literal: BOOL
    int_literal: SIGNED_INT
    float_literal: SIGNED_FLOAT
    complex_literal: COMPLEX
    infinity_literal: INF | NEG_INF

    WHILE.-1: "while"
    FIXPOINT.-1: "fixpoint"
    IF.-1: "if"
    ELSE.-1: "else"
    BREAK.-1: "break"
    END.-1: "end"
    RETURN.-1: "return"
    TENSOR.2: "Tensor"
    SCALAR.2: "Scalar"

    BOOL: "true" | "false"
    COMPLEX: (SIGNED_FLOAT | SIGNED_INT) ("j" | "J")
    INF.2: "Inf"
    NEG_INF.2: "-Inf"
    IDX: CNAME
    TNS: CNAME
    FUNC_NAME: CNAME
    LEVEL: CNAME
"""
)


# Fill literals are stored with the numpy type of their elements.
FILL_TYPES = {bool: np.bool_, int: np.int64, float: np.float64}


def _reads(statement: glm.Node) -> set[glm.Alias]:
    """The aliases statement reads, with the conditions of loops and branches."""
    match statement:
        case glm.While(cond, _) | glm.IfElse(cond, _, _):
            return get_variables_in_expr(cond)
        case _:
            return get_variables_in_stmt(statement)


def _is_pipe(child: Tree | Token) -> bool:
    return isinstance(child, Token) and child.type == "PIPE"


def _is_slice(idxs: list[Token | Tree]) -> bool:
    """Whether an access indexed by idxs has a position, a scalar expression
    rather than a loop index."""
    return any(not isinstance(idx, Token) for idx in idxs)


def loop_carried(bodies: tuple[glm.Node, ...], defined_before: set[str]) -> list[str]:
    """The names of the tensors defined before a loop over bodies which the
    loop both reads and writes, sorted."""
    statements = nested_statements(bodies)
    reads = {alias.name for statement in statements for alias in _reads(statement)}
    writes = {
        alias.name
        for statement in statements
        for alias in get_definitions_in_stmt(statement)
    }
    return sorted(reads & writes & defined_before)


class GlamParser:
    def __init__(self):
        # The declared format of each variable.
        self.formats: dict[str, FiberTensorFType] = {}
        # Every format of each variable declared with several, the first of
        # which is its format in formats.
        self.alternate_formats: dict[str, tuple[FiberTensorFType, ...]] = {}
        self.arguments: set[str] = set()
        # The arguments and the variables created so far.
        self.defined: set[str] = set()
        self.loop_depth = 0
        # The statements copying the slices read by the statement being
        # parsed, which run before it.
        self.slice_copies: list[glm.Node] = []
        # Whether slices may be read, as only in the value a statement writes.
        self.slice_reads = False
        # The slices copied so far in the block being parsed, which a later
        # read of the same slice reuses: (tensor, positions) -> (temp, the
        # variables the copy reads).
        self.slice_cache: dict[tuple, tuple[str, frozenset[str]]] = {}

    def _parse_block(self, statements: list[Tree]) -> tuple[glm.Node, ...]:
        """The statements of a block. A slice copied for one statement is
        reused by the later statements of the block reading it, until a
        statement writes the tensor or a variable its positions read. Each
        block starts with no copies, and a statement holding a block, such
        as a loop, drops them all."""
        outer = self.slice_cache
        self.slice_cache = {}
        try:
            nodes: list[glm.Node] = []
            for statement in statements:
                node = self._parse_glam_body(statement.children[0])
                nodes.extend(self.slice_copies)
                self.slice_copies = []
                nodes.append(node)
                self._drop_stale_slices(node)
            return tuple(nodes)
        finally:
            self.slice_cache = outer

    def _drop_stale_slices(self, node: glm.Node) -> None:
        """Forget the slice copies node may have made stale: those of the
        tensor it writes or reading a variable it writes, or all of them when
        it is not a single write."""
        match node:
            case glm.Einsum() | glm.FunctionCall():
                written = node.tns.name
                self.slice_cache = {
                    key: entry
                    for key, entry in self.slice_cache.items()
                    if written not in entry[1]
                }
            case _:
                self.slice_cache = {}

    def _parse_value(self, tree: Tree) -> glm.Expression:
        """The value a statement writes, which may read slices."""
        self.slice_reads = True
        try:
            return self._parse_einsum_expr(tree)
        finally:
            self.slice_reads = False

    def _parse_slice_idxs(
        self,
        tns: Token,
        idxs: list[Token | Tree],
        where: str,
        position_levels: tuple[str, ...],
    ) -> tuple[glm.Index | glm.Expression, ...]:
        """The loop indices and positions of a slice of tns. Positions may
        only index position_levels, and each loop index appears once."""
        self._check_arity(tns, idxs, where)
        parsed = tuple(
            glm.Index(idx.value) if isinstance(idx, Token) else self._parse_scalar_expr(idx)
            for idx in idxs
        )
        loop = [idx for idx in parsed if isinstance(idx, glm.Index)]
        if not loop:
            raise SemanticError(
                f"A slice of {tns.value} needs at least one loop index"
            )
        if len(set(loop)) != len(loop):
            raise SemanticError(f"A slice of {tns.value} repeats a loop index")
        for fmt in self.alternate_formats.get(tns.value, (self.formats[tns.value],)):
            for name, idx in zip(level_names(fmt), parsed, strict=True):
                if not isinstance(idx, glm.Index) and name not in position_levels:
                    raise SemanticError(
                        f"{tns.value} has a position on a {name} level, but"
                        f" positions may only index {' or '.join(position_levels)}"
                        " levels"
                    )
        return parsed

    def _parse_slice_read(self, tns: Token, idxs: list[Token | Tree]) -> glm.Access:
        """A read of a slice of tns, which is copied into a temp before the
        statement reading it, so the passes only see loop indices. Positions
        may index Dense or SparseHash levels, which Finch reads at random. A
        slice already copied in the block, and unchanged since, is reused."""
        if not self.slice_reads:
            raise SemanticError(
                f"A slice of {tns.value} may only be read in the value a"
                " statement writes"
            )
        parsed = self._parse_slice_idxs(
            tns, idxs, "expression", ("Dense", "SparseHash")
        )
        loop = tuple(idx for idx in parsed if isinstance(idx, glm.Index))
        # The temp holds the slice's loop axes in order, whatever their names.
        key = (
            tns.value,
            tuple(None if isinstance(idx, glm.Index) else idx for idx in parsed),
        )
        if key in self.slice_cache:
            return glm.Access(glm.Alias(self.slice_cache[key][0]), loop)
        fmt = self.formats[tns.value]
        levels = tuple(
            name
            for name, idx in zip(level_names(fmt), parsed, strict=True)
            if isinstance(idx, glm.Index)
        )
        temp = gensym(f"{tns.value}_slice")
        self.formats[temp] = fiber_ftype(levels, fmt.fill_value.value)
        self.defined.add(temp)
        shape = tuple(
            self._slice_extent(tns.value, axis)
            for axis, idx in enumerate(parsed)
            if isinstance(idx, glm.Index)
        )
        self.slice_copies.append(
            glm.FunctionCall(glm.Alias(temp), glm.Literal(glm.TENSOR), shape)
        )
        copy = glm.Einsum(
            glm.Literal(ffuncs.overwrite),
            glm.Alias(temp),
            loop,
            glm.Access(glm.Alias(tns.value), parsed),
        )
        self.slice_copies.append(copy)
        reads = frozenset(
            alias.name
            for idx in parsed
            if not isinstance(idx, glm.Index)
            for alias in get_variables_in_expr(idx)
        )
        self.slice_cache[key] = (temp, reads | {tns.value})
        return glm.Access(glm.Alias(temp), loop)

    def _slice_extent(self, tns: str, axis: int) -> glm.Alias:
        """A fresh scalar holding the extent of axis of tns, bound before the
        statement reading the slice."""
        extent = gensym(f"{tns}_size")
        self.formats[extent] = SIZE_FORMAT
        self.defined.add(extent)
        self.slice_copies.append(
            glm.FunctionCall(
                glm.Alias(extent),
                glm.Literal(glm.SIZE),
                (glm.Alias(tns), glm.Literal(axis)),
            )
        )
        return glm.Alias(extent)

    def _parse_slice_store(
        self, tns: Token, idxs: list[Token | Tree], expr_node: Tree
    ) -> glm.Einsum:
        """tns[idxs] = expr_node, which stores into the slice of tns at the
        positions of idxs, or at a single entry when idxs are all positions.
        Positions may index Dense, SparseByteMap or SparseHash levels, and
        the levels under them may be any level."""
        if tns.value not in self.defined:
            raise SemanticError(f"Undefined variable {tns.value} in index assignment")
        if not any(isinstance(idx, Token) for idx in idxs):
            self._check_arity(tns, idxs, "index assignment")
            return glm.Einsum(
                glm.Literal(ffuncs.overwrite),
                glm.Alias(tns.value),
                tuple(self._parse_scalar_expr(idx) for idx in idxs),
                self._parse_scalar_expr(expr_node),
            )
        parsed = self._parse_slice_idxs(
            tns, idxs, "index assignment", ("Dense", "SparseByteMap", "SparseHash")
        )
        val = self._parse_value(expr_node)
        loop = {idx for idx in parsed if isinstance(idx, glm.Index)}
        missing = loop - val.get_idxs()
        if missing:
            names = ", ".join(sorted(idx.name for idx in missing))
            raise SemanticError(
                f"Indices {names} of {tns.value} do not appear on the right-hand side"
            )
        extra = val.get_idxs() - loop
        if extra:
            names = ", ".join(sorted(idx.name for idx in extra))
            raise SemanticError(
                f"Indices {names} are reduced in a slice store to {tns.value},"
                " which may not reduce"
            )
        if glm.Alias(tns.value) in get_variables_in_expr(val):
            raise SemanticError(
                f"A slice store to {tns.value} may not read {tns.value}"
            )
        return glm.Einsum(
            glm.Literal(ffuncs.overwrite), glm.Alias(tns.value), parsed, val
        )

    def _parse_loop_block(self, statements: list[Tree]) -> tuple[glm.Node, ...]:
        self.loop_depth += 1
        try:
            return self._parse_block(statements)
        finally:
            self.loop_depth -= 1

    def _make_operator(self, operators: Mapping[str, Any], token: Token) -> glm.Literal:
        try:
            return glm.Literal(operators[token.value])
        except KeyError as error:
            raise SemanticError(f"Unsupported operator: {token.value}") from error

    def _make_einsum(
        self, op: glm.Literal, tensor: Token, indices: list[Token], arg: glm.Expression
    ) -> glm.Einsum:
        einsum = glm.Einsum(
            op,
            glm.Alias(tensor.value),
            tuple(glm.Index(index.value) for index in indices),
            arg,
        )
        extra = arg.get_idxs() - set(einsum.idxs)
        if op.val is argmin and len(extra) != 1:
            raise SemanticError(
                f"argmin= to {tensor.value} must reduce over exactly one index"
            )
        missing = set(einsum.idxs) - arg.get_idxs()
        # Assigning a literal or scalar expression to a created tensor is a
        # tensor value init, which sets each of its entries to its value.
        tensor_value_init = einsum.is_tensor_value_init and tensor.value in self.defined
        if missing and not tensor_value_init:
            names = ", ".join(sorted(idx.name for idx in missing))
            raise SemanticError(
                f"Indices {names} of {tensor.value} do not appear on the right-hand side"
            )
        # Only an op= update may reduce over indices.
        if extra and op.val is ffuncs.overwrite:
            names = ", ".join(sorted(idx.name for idx in extra))
            raise SemanticError(
                f"Indices {names} are reduced in an assignment to {tensor.value};"
                " use op= to reduce"
            )
        return einsum

    def get_ndim(self, tns: Token, where: str) -> int:
        """The dimensions of a defined variable, which has a format."""
        if tns.value not in self.defined:
            raise SemanticError(f"Undefined variable {tns.value} in {where}")
        return self.formats[tns.value].ndim

    def _check_arity(self, tns: Token, idxs: list, where: str) -> None:
        ndim = self.get_ndim(tns, where)
        if len(idxs) != ndim:
            raise SemanticError(
                f"{tns.value} has {ndim} dimensions but is indexed with {len(idxs)}"
            )

    def _write(
        self, op: glm.Literal, tns: Token, idxs: list, expr_node: Tree, where: str
    ) -> glm.Einsum:
        """The Einsum writing expr_node to tns[idxs]. A tensor must be created
        first, while a scalar is defined by a write which doesn't read it."""
        fmt = self.formats.get(tns.value)
        if fmt is None:
            raise SemanticError(f"{tns.value} has no format")
        if fmt.ndim > 0:
            self._check_arity(tns, idxs, where)
        elif idxs:
            raise SemanticError(
                f"{tns.value} has 0 dimensions but is indexed with {len(idxs)}"
            )
        einsum = self._make_einsum(op, tns, idxs, self._parse_value(expr_node))
        if einsum.is_inplace and tns.value not in self.defined:
            raise SemanticError(f"Undefined variable {tns.value} in {where}")
        self.defined.add(tns.value)
        return einsum

    def _parse_format_spec(self, tree: Tree) -> tuple[tuple[str, ...], Any]:
        """The levels and fill of Level(...(Element(fill))), checking each
        level is supported and that Element holds the fill."""
        match tree:
            case Tree("format_spec", [Token("LEVEL", level), child]):
                pass
            case _:
                raise SyntaxError(f"Expected a format but got {tree}")
        if level != "Element" and level not in LEVEL_FTYPES:
            raise SemanticError(f"Unknown level {level}")
        if child.data == "fill":
            if level != "Element":
                raise SemanticError(f"The fill must be held by an Element, not {level}")
            return (), self._parse_fill(child)
        if level == "Element":
            raise SemanticError("Element must hold a fill, not another level")
        levels, fill = self._parse_format_spec(child)
        return (level, *levels), fill

    def _parse_fill(self, tree: Tree) -> Any:
        """The fill literal of tree, of the numpy type of its elements."""
        val = self._parse_einsum_expr(tree.children[0]).val
        return FILL_TYPES[type(val)](val)

    def _parse_format(self, tns: Token, tree: Tree) -> FiberTensorFType:
        """The format Tensor(spec) or Scalar(fill) gives tns."""
        match tree.children:
            case [Token("TENSOR", _), spec]:
                levels, fill = self._parse_format_spec(spec)
                if not levels:
                    raise SemanticError(
                        f"{tns.value} is a scalar, so its format is"
                        " Scalar(fill), not Tensor(Element(fill))"
                    )
            case [Token("SCALAR", _), fill_tree]:
                levels, fill = (), self._parse_fill(fill_tree)
            case _:
                raise SyntaxError(f"Expected a format but got {tree}")
        return fiber_ftype(levels, fill)

    def _parse_formats(self, decls: list[Tree]) -> None:
        """Record the format each declaration gives its tensor, the first of
        fmt1 | fmt2 | ..., and all of them when there are several."""
        for decl in decls:
            tns, *trees = (
                child for child in decl.children if not _is_pipe(child)
            )
            if tns.value in self.formats:
                raise SemanticError(f"{tns.value} has more than one format")
            fmts = tuple(self._parse_format(tns, tree) for tree in trees)
            self.formats[tns.value] = fmts[0]
            if len(fmts) == 1:
                continue
            if fmts[0].ndim == 0:
                raise SemanticError(f"{tns.value} is a scalar, so it has one format")
            if any(fmt.ndim != fmts[0].ndim for fmt in fmts):
                raise SemanticError(
                    f"The formats of {tns.value} have different dimensions"
                )
            if len(set(fmts)) != len(fmts):
                raise SemanticError(f"{tns.value} lists a format twice")
            self.alternate_formats[tns.value] = fmts

    def _parse_ctor_arg(self, arg: Tree, where: str) -> glm.Alias | glm.Literal:
        """The argument of a function call statement: a bare name, which
        must be defined, or a literal."""
        (child,) = arg.children
        if isinstance(child, Token):
            self.get_ndim(child, where)
            return glm.Alias(child.value)
        return cast(glm.Literal, self._parse_einsum_expr(child))

    def _parse_extent(self, arg: Tree, tns: Token) -> glm.Alias | glm.Literal:
        """An extent of Tensor creating tns: a scalar or an integer literal."""
        extent = self._parse_ctor_arg(arg, f"the creation of {tns.value}")
        match extent:
            case glm.Alias(name) if self.formats[name].ndim == 0:
                return extent
            case glm.Literal(val) if type(val) is int:
                return extent
        raise SemanticError(
            f"The extents of {tns.value} must be scalars or integer literals,"
            f" got {extent}"
        )

    def _parse_transpose(
        self, tns: Token, source: glm.Alias | glm.Literal, perm: tuple
    ) -> glm.FunctionCall:
        """tns = transpose(source, perm...), where axis d of tns is axis
        perm[d] of source. Without perm, the axes of source are reversed."""
        if not isinstance(source, glm.Alias):
            raise SemanticError("transpose takes a tensor")
        ndim = self.formats[source.name].ndim
        if not all(
            isinstance(axis, glm.Literal) and type(axis.val) is int for axis in perm
        ):
            raise SemanticError("The axes of transpose must be integer literals")
        perm = tuple(axis.val for axis in perm) or tuple(reversed(range(ndim)))
        if not is_permutation(perm, ndim):
            raise SemanticError(
                f"transpose of {source.name} takes a permutation of its {ndim}"
                f" axes other than the identity, got {perm}"
            )
        return make_transpose(glm.Alias(tns.value), source, perm)

    def _parse_stored(
        self, tns: Token, source: glm.Alias | glm.Literal, levels: tuple
    ) -> glm.FunctionCall:
        """tns = stored(source) or stored(source, level), the positions level
        of source stores, its innermost level by default."""
        if len(levels) > 1:
            raise SemanticError("stored takes a tensor and at most one level")
        if not all(
            isinstance(level, glm.Literal) and type(level.val) is int
            for level in levels
        ):
            raise SemanticError("The level of stored must be an integer literal")
        return glm.FunctionCall(
            glm.Alias(tns.value), glm.Literal("stored"), (source, *levels)
        )

    def _parse_size(
        self, tns: Token, source: glm.Alias | glm.Literal, axes: tuple
    ) -> glm.FunctionCall:
        """tns = size(source, axis), the extent of axis of source, which tns,
        a scalar, holds."""
        if not isinstance(source, glm.Alias):
            raise SemanticError("size takes a tensor")
        if self.formats[tns.value].ndim != 0:
            raise SemanticError(f"{tns.value} holds a size, so it must be a scalar")
        ndim = self.formats[source.name].ndim
        match axes:
            case (glm.Literal(axis),) if type(axis) is int and 0 <= axis < ndim:
                pass
            case _:
                raise SemanticError(
                    f"size takes {source.name} and one of its {ndim} axes, an"
                    " integer literal"
                )
        return glm.FunctionCall(
            glm.Alias(tns.value), glm.Literal(glm.SIZE), (source, *axes)
        )

    def _parse_scalar_expr(self, tree: Tree) -> glm.Expression:
        """An expression of literals and scalars, without indices."""
        expr = self._parse_einsum_expr(tree)
        if expr.get_idxs():
            raise SemanticError(f"Expected a scalar expression but got {expr}")
        return expr

    def _parse_einsum_expr(self, tree: Tree) -> glm.Expression:
        """
        Recursively parse a GLAM einsum expression from the Lark parse tree.
        """
        match tree:
            case Tree(
                "expr"
                | "or_expr"
                | "and_expr"
                | "not_expr"
                | "comparison_expr"
                | "bitwise_or_expr"
                | "bitwise_xor_expr"
                | "bitwise_and_expr"
                | "shift_expr"
                | "add_expr"
                | "mul_expr"
                | "unary_expr"
                | "power_expr"
                | "primary"
                | "literal",
                [child],
            ):
                return self._parse_einsum_expr(child)
            case Tree(
                "or_expr"
                | "and_expr"
                | "bitwise_or_expr"
                | "bitwise_and_expr"
                | "bitwise_xor_expr"
                | "shift_expr"
                | "add_expr"
                | "mul_expr",
                args,
            ) if (
                len(args) > 1
            ):
                expr = self._parse_einsum_expr(args[0])
                for i in range(1, len(args), 2):
                    arg = self._parse_einsum_expr(args[i + 1])
                    op = self._make_operator(nary_ops, args[i])
                    expr = glm.PointwiseCall(op, (expr, arg))
                return expr
            case Tree("comparison_expr", args) if len(args) > 1:
                # Handle Python's comparison chaining: a < b < c becomes (a < b) and (b < c)
                left = self._parse_einsum_expr(args[0])
                right = self._parse_einsum_expr(args[2])
                op = self._make_operator(nary_ops, args[1])
                expr = glm.PointwiseCall(op, (left, right))
                for i in range(2, len(args) - 2, 2):
                    left = self._parse_einsum_expr(args[i])
                    right = self._parse_einsum_expr(args[i + 2])
                    and_ = self._make_operator(nary_ops, Token("AND", "and"))
                    op = self._make_operator(nary_ops, args[i + 1])
                    expr = glm.PointwiseCall(and_, (expr, glm.PointwiseCall(op, (left, right))))
                return expr
            case Tree("power_expr", args) if len(args) > 1:
                left = self._parse_einsum_expr(args[0])
                right = self._parse_einsum_expr(args[2])
                op = self._make_operator(nary_ops, args[1])
                return glm.PointwiseCall(op, (left, right))
            case Tree("unary_expr" | "not_expr", [op, arg]):
                arg = self._parse_einsum_expr(arg)
                # A negated number is a literal, so -1 may init a tensor.
                if (
                    op.value == "-"
                    and isinstance(arg, glm.Literal)
                    and type(arg.val) in (int, float)
                ):
                    return glm.Literal(-arg.val)
                op = self._make_operator(unary_ops, op)
                return glm.PointwiseCall(op, (arg,))
            case Tree("access", [tns, *idxs]) if _is_slice(idxs):
                return self._parse_slice_read(tns, idxs)
            case Tree("access", [tns, *idxs]):
                self._check_arity(tns, idxs, "expression")

                return glm.Access(
                    glm.Alias(tns.value),
                    tuple(glm.Index(idx.value) for idx in idxs),
                )
            case Tree("call", [function, *call_args]):
                # Each call_arg holds an expression or a bare tensor, which
                # only a function call statement, such as n = size(X, 0),
                # may take.
                args = [arg.children[0] for arg in call_args]
                if function.value in custom_constructors:
                    raise SemanticError(
                        f"{function.value} binds a tensor in a statement of its"
                        f" own, such as n = {function.value}(...), so it may not"
                        " appear in an expression"
                    )
                for arg in args:
                    if isinstance(arg, Token):
                        raise SemanticError(
                            f"{arg.value} must be indexed in {function.value}"
                        )
                # Names of operators, such as not in not (a or b), which
                # lexes as a call, are their operators too.
                fallback = unary_ops if len(args) == 1 else nary_ops
                operator = call_operators.get(
                    function.value, fallback.get(function.value, function.value)
                )
                parsed_args = tuple(self._parse_einsum_expr(arg) for arg in args)
                return glm.PointwiseCall(
                    glm.Literal(operator),
                    parsed_args,
                )
            case Tree("bool_literal", (val,)):
                return glm.Literal(val.value == "true")
            case Tree("int_literal", (val,)):
                return glm.Literal(int(val.value))
            case Tree("float_literal", (val,)):
                return glm.Literal(float(val.value))
            case Tree("complex_literal", (val,)):
                return glm.Literal(complex(val.value))
            case Tree("infinity_literal", [Token("INF", _)]):
                return glm.Literal(math.inf)
            case Tree("infinity_literal", [Token("NEG_INF", _)]):
                return glm.Literal(-math.inf)
            case _:
                raise SyntaxError(f"Unknown tree structure: {tree}")

    def _parse_glam_body(self, tree: Tree) -> glm.Node:
        """
        Recursively parse a GLAM program body from the Lark parse tree.
        """
        match tree:
            case Tree(
                "start",
                [
                    Token("FUNC_NAME", func_name),
                    Tree("func_args", args),
                    func_body_tree,
                    Token("END", _),
                    Tree("format_decls", decls),
                ],
            ):
                # The formats are parsed first, so the body can be checked
                # against them.
                self._parse_formats(decls)
                for arg in args:
                    if arg.value in self.arguments:
                        raise SemanticError(f"Duplicate argument {arg.value}")
                    if arg.value not in self.formats:
                        raise SemanticError(f"{arg.value} has no format")
                    self.arguments.add(arg.value)
                self.defined = set(self.arguments)
                body = self._parse_glam_body(func_body_tree)
                uncreated = sorted(self.formats.keys() - self.defined)
                if uncreated:
                    warnings.warn(
                        f"{', '.join(uncreated)} have formats but are never"
                        " created, so their formats are ignored",
                        SemanticWarning,
                        # Warn at the caller of parse_glam.
                        stacklevel=3,
                    )
                    for name in uncreated:
                        del self.formats[name]
                        self.alternate_formats.pop(name, None)

                return glm.Function(
                    name=glm.Literal(func_name),
                    args=tuple(glm.Alias(arg.value) for arg in args),
                    body=body,
                )

            case Tree("program", statements):
                return glm.Body(self._parse_block(statements))

            case Tree(
                "while",
                [
                    Token("WHILE", _),
                    cond_tree,
                    Tree("block", loop_body),
                    Token("END", _),
                ],
            ):
                cond = self._parse_einsum_expr(cond_tree)
                return glm.While(bodies=self._parse_loop_block(loop_body), cond=cond)

            case Tree(
                "fixpoint",
                [Token("FIXPOINT", _), *tnss, Tree("block", loop_body), Token("END", _)],
            ):
                defined_before = set(self.defined)
                for tns in tnss:
                    self.get_ndim(tns, "fixpoint")
                names = [tns.value for tns in tnss]
                if len(set(names)) != len(names):
                    raise SemanticError(f"fixpoint names a tensor twice: {', '.join(names)}")
                bodies = self._parse_loop_block(loop_body)
                if not names:
                    names = loop_carried(bodies, defined_before)
                    if not names:
                        raise SemanticError(
                            "fixpoint() has no tensors defined before the loop"
                            " which the loop both reads and writes"
                        )
                return glm.FixpointLoop(
                    tuple(glm.Alias(name) for name in names), bodies
                )

            case Tree(
                "if_else",
                [Token("IF", _), cond_tree, Tree("block", if_body), Token("END", _)],
            ):
                cond = self._parse_einsum_expr(cond_tree)
                return glm.IfElse(cond, self._parse_block(if_body), ())

            case Tree(
                "if_else",
                [
                    Token("IF", _),
                    cond_tree,
                    Tree("block", if_body),
                    Token("ELSE", _),
                    Tree("block", else_body),
                    Token("END", _),
                ],
            ):
                cond = self._parse_einsum_expr(cond_tree)
                return glm.IfElse(
                    cond, self._parse_block(if_body), self._parse_block(else_body)
                )

            case Tree("break", [Token("BREAK", _)]):
                if self.loop_depth == 0:
                    raise SemanticError("break is only valid inside a loop")
                return glm.Break()

            case Tree("return", [Token("RETURN", _), *tnss]):
                for tns in tnss:
                    self.get_ndim(tns, "return statement")
                return glm.Return(tuple(glm.Alias(tns.value) for tns in tnss))

            case Tree("create", [tns, Token("TENSOR", _), *args]):
                if tns.value in self.arguments:
                    raise SemanticError(f"Cannot recreate argument {tns.value}")
                fmt = self.formats.get(tns.value)
                if fmt is None:
                    raise SemanticError(f"{tns.value} has no format to create")
                if fmt.ndim == 0:
                    raise SemanticError(
                        f"{tns.value} is a scalar, which is defined by a write"
                    )
                if len(args) != fmt.ndim:
                    raise SemanticError(
                        f"{tns.value} has {fmt.ndim} dimensions but is created"
                        f" with {len(args)}"
                    )
                shape = tuple(self._parse_extent(arg, tns) for arg in args)
                self.defined.add(tns.value)
                return glm.FunctionCall(
                    glm.Alias(tns.value), glm.Literal(glm.TENSOR), shape
                )

            case Tree("custom_constructor", [tns, function, *call_args]):
                if tns.value in self.arguments:
                    raise SemanticError(f"Cannot recreate argument {tns.value}")
                # A size is always an Int64 scalar, so it need not be declared.
                if function.value == glm.SIZE:
                    self.formats.setdefault(tns.value, SIZE_FORMAT)
                if tns.value not in self.formats:
                    raise SemanticError(f"{tns.value} has no format")
                if function.value not in custom_constructors:
                    raise SemanticError(
                        f"{function.value} is not a custom constructor"
                    )
                parsed, *axes = (
                    self._parse_ctor_arg(arg, function.value) for arg in call_args
                )
                axes = tuple(axes)
                self.defined.add(tns.value)
                if function.value == "transpose":
                    return self._parse_transpose(tns, parsed, axes)
                if function.value == "stored":
                    return self._parse_stored(tns, parsed, axes)
                if function.value == glm.SIZE:
                    return self._parse_size(tns, parsed, axes)
                if axes:
                    raise SemanticError(f"{function.value} takes one argument")
                return glm.FunctionCall(
                    glm.Alias(tns.value), glm.Literal(function.value), (parsed,)
                )

            case Tree(
                "einsum", [Tree("assign", [Tree("access", [tns, *idxs]), expr_node])]
            ) if _is_slice(idxs):
                return self._parse_slice_store(tns, idxs, expr_node)

            case Tree(
                "einsum", [Tree("assign", [Tree("access", [tns, *idxs]), expr_node])]
            ):
                overwrite = glm.Literal(ffuncs.overwrite)
                return self._write(overwrite, tns, idxs, expr_node, "assignment")

            case Tree(
                "einsum",
                [Tree("increment", [Tree("access", [tns, *idxs]), _, _])],
            ) if _is_slice(idxs):
                raise SemanticError(
                    f"A slice of {tns.value} may only be stored into with ="
                )

            case Tree(
                "einsum",
                [Tree("increment", [Tree("access", [tns, *idxs]), op_token, expr_node])],
            ):
                op = self._make_operator(update_operators, op_token)
                return self._write(op, tns, idxs, expr_node, "update")

            case _:
                raise SyntaxError(
                    f"Expected a GLAM statement but got {tree.data}"
                )

    def parse_glam(
        self, program: str
    ) -> tuple[glm.Function, dict[glm.Alias, FiberTensorFType]]:
        """The function of program, and the format of each of its arguments
        and of each tensor and scalar it defines. The formats of the variables
        declared with several are left in alternate_formats."""
        self.formats = {}
        self.alternate_formats = {}
        self.arguments = set()
        self.defined = set()
        self.loop_depth = 0
        self.slice_copies = []
        self.slice_reads = False
        self.slice_cache = {}
        tree = lark_parser.parse(program)
        function = self._parse_glam_body(tree)
        formats = {glm.Alias(name): fmt for name, fmt in self.formats.items()}
        self.alternate_formats = {
            glm.Alias(name): fmts for name, fmts in self.alternate_formats.items()
        }
        return function, formats
