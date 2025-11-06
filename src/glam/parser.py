import operator
from typing import Any

import numpy as np

from lark import Lark, Tree, Token

from finchlite.algebra import overwrite, promote_max, promote_min
from finchlite.symbolic import Namespace
from . import nodes as glm

nary_ops = {
    "+": operator.add,
    "add": operator.add,
    "-": operator.sub,
    "sub": operator.sub,
    "subtract": operator.sub,
    "*": operator.mul,
    "mul": operator.mul,
    "multiply": operator.mul,
    "/": operator.truediv,
    "div": operator.truediv,
    "divide": operator.truediv,
    "//": operator.floordiv,
    "fld": operator.floordiv,
    "floor_divide": operator.floordiv,
    "%": operator.mod,
    "mod": operator.mod,
    "remainder": operator.mod,
    "**": operator.pow,
    "pow": operator.pow,
    "power": operator.pow,
    "==": operator.eq,
    "eq": operator.eq,
    "equal": operator.eq,
    "!=": operator.ne,
    "ne": operator.ne,
    "not_equal": operator.ne,
    "<": operator.lt,
    "lt": operator.lt,
    "less": operator.lt,
    "<=": operator.le,
    "le": operator.le,
    "less_equal": operator.le,
    ">": operator.gt,
    "gt": operator.gt,
    "greater": operator.gt,
    ">=": operator.ge,
    "ge": operator.ge,
    "greater_equal": operator.ge,
    "&": operator.and_,
    "bitwise_and": operator.and_,
    "|": operator.or_,
    "bitwise_or": operator.or_,
    "^": operator.xor,
    "bitwise_xor": operator.xor,
    "<<": operator.lshift,
    "lshift": operator.lshift,
    "bitwise_left_shift": operator.lshift,
    ">>": operator.rshift,
    "rshift": operator.rshift,
    "bitwise_right_shift": operator.rshift,
    "and": np.logical_and,
    "or": np.logical_or,
    "not": np.logical_not,
    "min": promote_min,
    "max": promote_max,
    "logaddexp": np.logaddexp,
}


unary_ops = {
    "+": operator.pos,
    "pos": operator.pos,
    "positive": operator.pos,
    "-": operator.neg,
    "neg": operator.neg,
    "negative": operator.neg,
    "~": operator.invert,
    "invert": operator.invert,
    "bitwise_invert": operator.invert,
    "not": np.logical_not,
    "logical_not": np.logical_not,
    "abs": operator.abs,
    "absolute": operator.abs,
    "sqrt": np.sqrt,
    "exp": np.exp,
    "log": np.log,
    "log1p": np.log1p,
    "log10": np.log10,
    "log2": np.log2,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asin": np.arcsin,
    "arcsin": np.arcsin,
    "acos": np.arccos,
    "arccos": np.arccos,
    "atan": np.arctan,
    "arctan": np.arctan,
    "asinh": np.arcsinh,
    "arcsinh": np.arcsinh,
    "acosh": np.arccosh,
    "arccosh": np.arccosh,
    "atanh": np.arctanh,
    "arctanh": np.arctanh,
}


reduction_ops = {
    "+": operator.add,
    "add": operator.add,
    "sum": operator.add,
    "*": operator.mul,
    "mul": operator.mul,
    "prod": operator.mul,
    "and": np.logical_and,
    "all": np.logical_and,
    "or": np.logical_or,
    "any": np.logical_or,
    "min": promote_min,
    "minimum": promote_min,
    "max": promote_max,
    "maximum": promote_max,
    "&": operator.and_,
    "bitwise_and": operator.and_,
    "|": operator.or_,
    "bitwise_or": operator.or_,
    "^": operator.xor,
    "bitwise_xor": operator.xor,
}

# The grammar is stratified to support operator precedence.
# at https://www.craftinginterpreters.com/parsing-expressions.html
lark_parser = Lark("""
    %import common.CNAME
    %import common.SIGNED_INT
    %import common.SIGNED_FLOAT
    %import common.NEWLINE
    %ignore " " | NEWLINE

    start: prgm
    prgm: (loop | return | einop)*
    loop_body: (loop | einop)*
    loop: WHILE expr loop_body END
    return: RETURN TNS
    einop: increment | assign
    increment: access (OP | FUNC_NAME) "=" expr
    assign: access "=" expr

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
    primary: call_func | access | literal | "(" expr ")"

    OR: "or"
    AND: "and"
    NOT: "not"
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

    access: TNS "[" (IDX ",")* IDX? "]"
    call_func: (FUNC_NAME "(" (expr ",")* expr?  ")")
    literal: bool_literal | complex_literal | float_literal | int_literal
    bool_literal: BOOL
    int_literal: SIGNED_INT
    float_literal: SIGNED_FLOAT
    complex_literal: COMPLEX

    WHILE: "while"
    END: "end"
    RETURN: "return"
                   
    BOOL: "True" | "False"
    COMPLEX: (SIGNED_FLOAT | SIGNED_INT) ("j" | "J")
    IDX: CNAME
    TNS: CNAME
    FUNC_NAME: CNAME
""")


def _parse_einop_expr(t: Tree) -> glm.GlamEinsumExpr:
    match t:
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
            return _parse_einop_expr(child)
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
        ) if len(args) > 1:
            expr = _parse_einop_expr(args[0])
            for i in range(1, len(args), 2):
                arg = _parse_einop_expr(args[i + 1])
                op = glm.Literal(nary_ops[args[i].value])  # type: ignore[union-attr]
                expr = glm.Call(op, (expr, arg))
            return expr
        case Tree("comparison_expr", args) if len(args) > 1:
            # Handle Python's comparison chaining: a < b < c becomes (a < b) and (b < c)
            left = _parse_einop_expr(args[0])
            right = _parse_einop_expr(args[2])
            op = glm.Literal(nary_ops[args[1].value])  # type: ignore[union-attr]
            expr = glm.Call(op, (left, right))
            for i in range(2, len(args) - 2, 2):
                left = _parse_einop_expr(args[i])
                right = _parse_einop_expr(args[i + 2])
                and_ = glm.Literal(nary_ops["and"])  # type: ignore[union-attr]
                op = glm.Literal(nary_ops[args[i + 1].value])  # type: ignore[union-attr]
                expr = glm.Call(and_, (expr, glm.Call(op, (left, right))))  # type: ignore[union-attr]
            return expr
        case Tree("power_expr", args) if len(args) > 1:
            left = _parse_einop_expr(args[0])
            right = _parse_einop_expr(args[2])
            op = glm.Literal(nary_ops[args[1].value])  # type: ignore[union-attr]
            return glm.Call(op, (left, right))
        case Tree("unary_expr" | "not_expr", [op, arg]):
            op = glm.Literal(unary_ops[op.value])  # type: ignore[union-attr]
            return glm.Call(op, (_parse_einop_expr(arg),))
        case Tree("access", [tns, *idxs]):
            return glm.Access(
                glm.Alias(tns.value),  # type: ignore[union-attr]
                tuple(glm.Index(idx.value) for idx in idxs),  # type: ignore[union-attr]
            )
        case Tree("bool_literal", (val,)):
            return glm.Literal(val.value == "True")  # type: ignore[union-attr]
        case Tree("int_literal", (val,)):
            return glm.Literal(np.int64(val.value))  # type: ignore[union-attr]
        case Tree("float_literal", (val,)):
            return glm.Literal(float(val.value))  # type: ignore[union-attr]
        case Tree("complex_literal", (val,)):
            return glm.Literal(complex(val.value))  # type: ignore[union-attr]
        case Tree("call_func", [func, *args]):
            return glm.Call(func.value, (*(_parse_einop_expr(arg) for arg in args),))  # type: ignore[union-attr]
        case _:
            raise ValueError(f"Unknown tree structure: {t}")

def _parse_glam_body(t: Tree) -> glm.GlamNode:
    match t:
        case Tree("prgm", prgm_nodes):
            glm_nodes = []
            for prgm_node in prgm_nodes:
                glm_nodes.append(_parse_glam_body(prgm_node))
            return glm.GlamBody(tuple(glm_nodes))
        
        case Tree("loop", [
                Token("WHILE", _), 
                cond_tree, 
                Tree("loop_body", loop_body),
                Token("END", _), 
            ]):
            cond = _parse_einop_expr(cond_tree)
            glm_loop_body = []
            for looped_stmt in loop_body:
                glm_loop_body.append(_parse_glam_body(looped_stmt))
            return glm.GlamLoop(bodies=tuple(glm_loop_body), cond=cond)
        
        case Tree("return", [Token("RETURN", _), tns]):
            return glm.Produces(glm.Alias(tns.value))

        # EinOp Assign
        case Tree("einop", 
            [Tree("assign", [Tree("access", [tns, *idxs]), expr_node])]
        ):
            arg = _parse_einop_expr(expr_node)  # type: ignore[arg-type]
            op = glm.Literal(overwrite)
            return glm.GlamEinsum(
                op,
                glm.Alias(tns.value),  # type: ignore[union-attr]
                tuple(glm.Index(idx.value) for idx in idxs),  # type: ignore[union-attr]
                arg,
            )

        # EinOp Increment
        case Tree("einop", 
            [Tree("increment", [Tree("access", [tns, *idxs]), op_token, expr_node])],
        ):
            arg = _parse_einop_expr(expr_node)  # type: ignore[arg-type]
            idxs_exprs = tuple(glm.Index(idx.value) for idx in idxs)  # type: ignore[union-attr]
            op = glm.Literal(reduction_ops[op_token.value])  # type: ignore[union-attr]
            return glm.GlamEinsum(
                op,
                glm.Alias(tns.value),  # type: ignore[union-attr]
                idxs_exprs,
                arg,  # type: ignore[union-attr]
            )
        
        case _:
            raise ValueError(
                f"Expected top-level loop block, einop or return but got {t.data}"
            )

def parse_glam(prgm: str) -> glm.GlamNode:
    tree = lark_parser.parse(prgm)
    # Strip the start rule and forward to recursive parsing function.
    return _parse_glam_body(tree.children[0])