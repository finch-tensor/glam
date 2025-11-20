from lark import Lark, Tree, Token
from . import nodes as glm

nary_ops = {
    "+": "add",
    "add": "add",
    "-": "subtract",
    "sub": "subtract",
    "subtract": "subtract",
    "*": "multiply",
    "mul": "multiply",
    "multiply": "multiply",
    "/": "divide",
    "div": "divide",
    "divide": "divide",
    "//": "floor_divide",
    "fld": "floor_divide",
    "floor_divide": "floor_divide",
    "%": "remainder",
    "mod": "remainder",
    "remainder": "remainder",
    "**": "power",
    "pow": "power",
    "power": "power",
    "==": "equal",
    "eq": "equal",
    "equal": "equal",
    "!=": "not_equal",
    "ne": "not_equal",
    "not_equal": "not_equal",
    "<": "less",
    "lt": "less",
    "less": "less",
    "<=": "less_equal",
    "le": "less_equal",
    "less_equal": "less_equal",
    ">": "greater",
    "gt": "greater",
    "greater": "greater",
    ">=": "greater_equal",
    "ge": "greater_equal",
    "greater_equal": "greater_equal",
    "&": "bitwise_and",
    "bitwise_and": "bitwise_and",
    "|": "bitwise_or",
    "bitwise_or": "bitwise_or",
    "^": "bitwise_xor",
    "bitwise_xor": "bitwise_xor",
    "<<": "bitwise_left_shift",
    "lshift": "bitwise_left_shift",
    "bitwise_left_shift": "bitwise_left_shift",
    ">>": "bitwise_right_shift",
    "rshift": "bitwise_right_shift",
    "bitwise_right_shift": "bitwise_right_shift",
    "and": "logical_and",
    "or": "logical_or",
    "not": "logical_not",
    "min": "minimum",
    "max": "maximum",
    "logaddexp": "logaddexp",
}

unary_ops = {
    "+": "positive",
    "pos": "positive",
    "positive": "positive",
    "-": "negative",
    "neg": "negative",
    "negative": "negative",
    "~": "bitwise_invert",
    "invert": "bitwise_invert",
    "bitwise_invert": "bitwise_invert",
    "not": "logical_not",
    "logical_not": "logical_not",
    "abs": "absolute",
    "absolute": "absolute",
    "sqrt": "sqrt",
    "exp": "exp",
    "log": "log",
    "log1p": "log1p",
    "log10": "log10",
    "log2": "log2",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "asinh": "arcsinh",
    "acosh": "arccosh",
    "atanh": "arctanh",
}

reduction_ops = {
    "+": "sum",
    "add": "sum",
    "sum": "sum",
    "*": "prod",
    "mul": "prod",
    "prod": "prod",
    "and": "all",
    "or": "any",
    "min": "min",
    "max": "max",
    "argmin": "argmin",
    "argmax": "argmax",
    "mean": "mean",
    "std": "std",
    "var": "var",
    "count_nonzero": "count_nonzero",
}

# The grammar is stratified to support operator precedence.
# at https://www.craftinginterpreters.com/parsing-expressions.html
lark_parser = Lark(
    """
    %import common.CNAME
    %import common.SIGNED_INT
    %import common.SIGNED_FLOAT
    %import common.NEWLINE
    %ignore " " | NEWLINE

    start: FUNC_NAME "(" func_args ")" prgm END
    func_args: (TNS ",")* TNS?
    prgm: (loop | return | einsum)*
    loop_body: (loop | einsum)*
    loop: WHILE expr loop_body END
    return: RETURN TNS
    einsum: increment | assign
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
    primary: access | literal | "(" expr ")"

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
"""
)


def _parse_einsum_expr(t: Tree) -> glm.GlamEinsumExpr:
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
            return _parse_einsum_expr(child)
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
            expr = _parse_einsum_expr(args[0])
            for i in range(1, len(args), 2):
                arg = _parse_einsum_expr(args[i + 1])
                op = glm.Literal(nary_ops[args[i].value])  # type: ignore[union-attr]
                expr = glm.Call(op, (expr, arg))
            return expr
        case Tree("comparison_expr", args) if len(args) > 1:
            # Handle Python's comparison chaining: a < b < c becomes (a < b) and (b < c)
            left = _parse_einsum_expr(args[0])
            right = _parse_einsum_expr(args[2])
            op = glm.Literal(nary_ops[args[1].value])  # type: ignore[union-attr]
            expr = glm.Call(op, (left, right))
            for i in range(2, len(args) - 2, 2):
                left = _parse_einsum_expr(args[i])
                right = _parse_einsum_expr(args[i + 2])
                and_ = glm.Literal(nary_ops["and"])  # type: ignore[union-attr]
                op = glm.Literal(nary_ops[args[i + 1].value])  # type: ignore[union-attr]
                expr = glm.Call(and_, (expr, glm.Call(op, (left, right))))  # type: ignore[union-attr]
            return expr
        case Tree("power_expr", args) if len(args) > 1:
            left = _parse_einsum_expr(args[0])
            right = _parse_einsum_expr(args[2])
            op = glm.Literal(nary_ops[args[1].value])  # type: ignore[union-attr]
            return glm.Call(op, (left, right))
        case Tree("unary_expr" | "not_expr", [op, arg]):
            op = glm.Literal(unary_ops[op.value])  # type: ignore[union-attr]
            return glm.Call(op, (_parse_einsum_expr(arg),))
        case Tree("access", [tns, *idxs]):
            return glm.Access(
                glm.Alias(tns.value),  # type: ignore[union-attr]
                tuple(glm.Index(idx.value) for idx in idxs),  # type: ignore[union-attr]
            )
        case Tree("bool_literal", (val,)):
            return glm.Literal(val.value == "True")  # type: ignore[union-attr]
        case Tree("int_literal", (val,)):
            return glm.Literal(int(val.value))  # type: ignore[union-attr]
        case Tree("float_literal", (val,)):
            return glm.Literal(float(val.value))  # type: ignore[union-attr]
        case Tree("complex_literal", (val,)):
            return glm.Literal(complex(val.value))  # type: ignore[union-attr]
        case _:
            raise ValueError(f"Unknown tree structure: {t}")


def _parse_glam_body(t: Tree) -> glm.GlamNode:
    match t:
        case Tree(
            "start",
            [
                Token("FUNC_NAME", func_name),
                Tree("func_args", args),
                func_body_tree,
                Token("END", _),
            ],
        ):
            return glm.GlamFunction(
                name=glm.Alias(func_name),
                args=tuple([glm.Alias(arg.value) for arg in args]),
                body=_parse_glam_body(func_body_tree),
            )
        # case Tree
        case Tree("prgm", prgm_nodes):
            glm_nodes = []
            for prgm_node in prgm_nodes:
                glm_nodes.append(_parse_glam_body(prgm_node))
            return glm.GlamBody(tuple(glm_nodes))

        case Tree(
            "loop",
            [
                Token("WHILE", _),
                cond_tree,
                Tree("loop_body", loop_body),
                Token("END", _),
            ],
        ):
            cond = _parse_einsum_expr(cond_tree)
            glm_loop_body = []
            for looped_stmt in loop_body:
                glm_loop_body.append(_parse_glam_body(looped_stmt))
            return glm.GlamLoop(bodies=tuple(glm_loop_body), cond=cond)

        case Tree("return", [Token("RETURN", _), tns]):
            return glm.Produces(tuple([glm.Alias(tns.value)]))

        case Tree(
            "einsum", [Tree("assign", [Tree("access", [tns, *idxs]), expr_node])]
        ):
            arg = _parse_einsum_expr(expr_node)  # type: ignore[arg-type]
            return glm.GlamEinsum(
                glm.Literal("overwrite"),
                glm.Alias(tns.value),  # type: ignore[union-attr]
                tuple(glm.Index(idx.value) for idx in idxs),  # type: ignore[union-attr]
                arg,
            )

        case Tree(
            "einsum",
            [Tree("increment", [Tree("access", [tns, *idxs]), op_token, expr_node])],
        ):
            arg = _parse_einsum_expr(expr_node)  # type: ignore[arg-type]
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


# TODO: After GLAM parsing we need to test for semantics and output validity/errors
#   - If a variable has not been defined
#   - If a einsum statement is a loop is full of constants move it out of the loop
def parse_glam(prgm: str) -> glm.GlamFunction:
    tree = lark_parser.parse(prgm)
    # Strip the start rule and forward to recursive parsing function.
    return _parse_glam_body(tree)
