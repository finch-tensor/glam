from lark import Lark, Tree, Token
from .errors import SemanticError, SyntaxError
from . import nodes as glm
from .op import Op, assert_optype_and_create_literal
from finchlite.algebra import overwrite

"""
Original Grammar from finch-tensor-lite. Modified for use in GLAM.
Ref: https://github.com/finch-tensor/finch-tensor-lite/blob/main/src/finchlite/finch_einsum/parser.py
"""
lark_parser = Lark(
    """
    %import common.CNAME
    %import common.SIGNED_INT
    %import common.SIGNED_FLOAT
    %import common.NEWLINE
    %ignore " " | NEWLINE

    start: "function" FUNC_NAME "(" func_args ")" prgm END
    func_args: (TNS ",")* TNS?
    prgm: (loop | return | einsum)*
    loop_body: (loop | einsum)*
    loop: WHILE expr loop_body END
    return: RETURN TNS
    einsum: increment | inplace_increment | assign
    increment: access (OP | FUNC_NAME) "=" expr
    inplace_increment: access (OP | FUNC_NAME) "=:" expr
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


class GlamParser:
    def __init__(self):
        self.var_set = set()

    def _parse_einsum_expr(self, t: Tree) -> glm.GlamExpression:
        """
        Recursively parse a GLAM einsum expression from the Lark parse tree.
        """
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
                    op = assert_optype_and_create_literal(args[i].value, Op.NARY)
                    expr = glm.Call(op, (expr, arg))
                return expr
            case Tree("comparison_expr", args) if len(args) > 1:
                # Handle Python's comparison chaining: a < b < c becomes (a < b) and (b < c)
                left = self._parse_einsum_expr(args[0])
                right = self._parse_einsum_expr(args[2])
                op = assert_optype_and_create_literal(args[1].value, Op.NARY)
                expr = glm.Call(op, (left, right))
                for i in range(2, len(args) - 2, 2):
                    left = self._parse_einsum_expr(args[i])
                    right = self._parse_einsum_expr(args[i + 2])
                    and_ = glm.Literal("&&")
                    op = assert_optype_and_create_literal(args[i + 1].value, Op.NARY)
                    expr = glm.Call(and_, (expr, glm.Call(op, (left, right))))
                return expr
            case Tree("power_expr", args) if len(args) > 1:
                left = self._parse_einsum_expr(args[0])
                right = self._parse_einsum_expr(args[2])
                op = assert_optype_and_create_literal(args[1].value, Op.NARY)
                return glm.Call(op, (left, right))
            case Tree("unary_expr" | "not_expr", [op, arg]):
                op = assert_optype_and_create_literal(op.value, Op.UNARY)
                return glm.Call(op, (self._parse_einsum_expr(arg),))
            case Tree("access", [tns, *idxs]):
                if tns.value not in self.var_set:
                    raise SemanticError(f"Undefined variable {tns.value} in expression")

                return glm.Access(
                    glm.Alias(tns.value),
                    tuple(glm.Index(idx.value) for idx in idxs),
                )
            case Tree("bool_literal", (val,)):
                return glm.Literal(val.value == "True")
            case Tree("int_literal", (val,)):
                return glm.Literal(int(val.value))
            case Tree("float_literal", (val,)):
                return glm.Literal(float(val.value))
            case Tree("complex_literal", (val,)):
                return glm.Literal(complex(val.value))
            case _:
                raise SyntaxError(f"Unknown tree structure: {t}")

    def _parse_glam_body(self, t: Tree) -> glm.GlamNode:
        """
        Recursively parse a GLAM program body from the Lark parse tree.
        """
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
                for arg in args:
                    self.var_set.add(arg.value)

                return glm.Function(
                    name=glm.Literal(func_name),
                    args=tuple([glm.Alias(arg.value) for arg in args]),
                    body=self._parse_glam_body(func_body_tree),
                )

            case Tree("prgm", prgm_nodes):
                glm_nodes = []
                for prgm_node in prgm_nodes:
                    glm_nodes.append(self._parse_glam_body(prgm_node))
                return glm.Body(tuple(glm_nodes))

            case Tree(
                "loop",
                [
                    Token("WHILE", _),
                    cond_tree,
                    Tree("loop_body", loop_body),
                    Token("END", _),
                ],
            ):
                cond = self._parse_einsum_expr(cond_tree)
                glm_loop_body = []
                for looped_stmt in loop_body:
                    glm_loop_body.append(self._parse_glam_body(looped_stmt))
                return glm.Loop(bodies=tuple(glm_loop_body), cond=cond)

            case Tree("return", [Token("RETURN", _), tns]):
                return glm.Produces(tuple([glm.Alias(tns.value)]))

            case Tree(
                "einsum", [Tree("assign", [Tree("access", [tns, *idxs]), expr_node])]
            ):
                if tns.value not in self.var_set:
                    raise SemanticError(
                        f"Undefined variable {tns.value} in einsum statement"
                    )

                arg = self._parse_einsum_expr(expr_node)
                return glm.Einsum(
                    glm.Literal(overwrite),
                    False,
                    glm.Alias(tns.value),
                    tuple(glm.Index(idx.value) for idx in idxs),
                    arg,
                )

            case Tree(
                "einsum",
                [Tree(red_type, [Tree("access", [tns, *idxs]), op_token, expr_node])],
            ):
                if tns.value not in self.var_set:
                    raise SemanticError(
                        f"Undefined variable {tns.value} in einsum statement"
                    )

                arg = self._parse_einsum_expr(expr_node)
                idxs_exprs = tuple(glm.Index(idx.value) for idx in idxs)
                op = assert_optype_and_create_literal(op_token.value, Op.REDUCTION)
                is_inplace = True if red_type == "inplace_increment" else False
                return glm.Einsum(
                    op,
                    is_inplace,
                    glm.Alias(tns.value),
                    idxs_exprs,
                    arg,
                )

            case _:
                raise SyntaxError(
                    f"Expected top-level loop block, einop or return but got {t.data}"
                )

    def parse_glam(self, prgm: str) -> glm.Function:
        # Strip the start rule and forward to recursive parsing function.
        tree = lark_parser.parse(prgm)
        return self._parse_glam_body(tree)
