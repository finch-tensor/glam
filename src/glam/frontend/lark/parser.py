"""
Original Grammar from finch-tensor. Modified for use in GLAM.
Ref: https://github.com/finch-tensor/finch-tensor/blob/main/src/finch/finch_einsum/parser.py
"""

import math
from collections.abc import Mapping
from typing import Any

from lark import Lark, Tree, Token
from ...ir import core_nodes as glm
from ...ir.glam_op import arange, full, is_eager_einsum
from finch.algebra import ffuncs
from finch.finch_einsum.parser import nary_ops, reduction_ops, unary_ops


class SemanticError(ValueError):
    """Raised when a program refers to an undefined variable."""


finch_call_operators = {
    "equal": ffuncs.equal,
    "where": ffuncs.where,
    "min": ffuncs.min,
}

glam_operations = {
    "arange": arange,
    "full": full,
}


lark_parser = Lark(
    """
    %import common.CNAME
    %import common.SIGNED_INT
    %import common.SIGNED_FLOAT
    %import common.NEWLINE
    %ignore " " | NEWLINE

    start: "function" FUNC_NAME "(" func_args ")" program END
    func_args: (TNS ",")* TNS?
    program: statement*
    block: statement*
    ?statement: while | if_else | break | continue | return | einsum
    while: WHILE expr block END
    if_else: IF expr block (ELSE block)? END
    break: BREAK
    continue: CONTINUE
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
    primary: call | access | literal | "(" expr ")"
    call: FUNC_NAME "(" [expr ("," expr)*] ")"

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
    literal: bool_literal | complex_literal | float_literal | int_literal | infinity_literal
    bool_literal: BOOL
    int_literal: SIGNED_INT
    float_literal: SIGNED_FLOAT
    complex_literal: COMPLEX
    infinity_literal: INF | NEG_INF

    WHILE: "while"
    IF: "if"
    ELSE: "else"
    BREAK: "break"
    CONTINUE: "continue"
    END: "end"
    RETURN: "return"
                   
    BOOL: "True" | "False"
    COMPLEX: (SIGNED_FLOAT | SIGNED_INT) ("j" | "J")
    INF.2: "Inf"
    NEG_INF.2: "-Inf"
    IDX: CNAME
    TNS: CNAME
    FUNC_NAME: CNAME
"""
)


class GlamParser:
    def __init__(self):
        self.defined_variables: set[str] = set()
        self.loop_depth = 0

    def _parse_block(self, statements: list[Tree]) -> tuple[glm.Node, ...]:
        return tuple(self._parse_glam_body(statement) for statement in statements)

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

    @staticmethod
    def _make_einsum(
        op: glm.Literal, tensor: Token, indices: list[Token], arg: glm.Expression
    ) -> glm.Einsum:
        einsum = glm.Einsum(
            op,
            glm.Alias(tensor.value),
            tuple(glm.Index(index.value) for index in indices),
            arg,
        )
        # Eager operations construct tensors, so their shape comes from their
        # arguments rather than from indices.
        missing = set(einsum.idxs) - arg.get_idxs()
        if missing and not is_eager_einsum(einsum):
            names = ", ".join(sorted(idx.name for idx in missing))
            raise SemanticError(
                f"Indices {names} of {tensor.value} do not appear on the right-hand side"
            )
        # Only an op= update may reduce over indices.
        extra = arg.get_idxs() - set(einsum.idxs)
        if extra and op.val is ffuncs.overwrite:
            names = ", ".join(sorted(idx.name for idx in extra))
            raise SemanticError(
                f"Indices {names} are reduced in an assignment to {tensor.value};"
                " use op= to reduce"
            )
        return einsum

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
                    expr = glm.Call(op, (expr, arg))
                return expr
            case Tree("comparison_expr", args) if len(args) > 1:
                # Handle Python's comparison chaining: a < b < c becomes (a < b) and (b < c)
                left = self._parse_einsum_expr(args[0])
                right = self._parse_einsum_expr(args[2])
                op = self._make_operator(nary_ops, args[1])
                expr = glm.Call(op, (left, right))
                for i in range(2, len(args) - 2, 2):
                    left = self._parse_einsum_expr(args[i])
                    right = self._parse_einsum_expr(args[i + 2])
                    and_ = self._make_operator(nary_ops, Token("AND", "and"))
                    op = self._make_operator(nary_ops, args[i + 1])
                    expr = glm.Call(and_, (expr, glm.Call(op, (left, right))))
                return expr
            case Tree("power_expr", args) if len(args) > 1:
                left = self._parse_einsum_expr(args[0])
                right = self._parse_einsum_expr(args[2])
                op = self._make_operator(nary_ops, args[1])
                return glm.Call(op, (left, right))
            case Tree("unary_expr" | "not_expr", [op, arg]):
                arg = self._parse_einsum_expr(arg)
                if op.value == "-" and isinstance(arg, glm.Literal) and arg.val == math.inf:
                    return glm.Literal(-math.inf)
                op = self._make_operator(unary_ops, op)
                return glm.Call(op, (arg,))
            case Tree("access", [tns, *idxs]):
                if tns.value not in self.defined_variables:
                    raise SemanticError(f"Undefined variable {tns.value} in expression")

                return glm.Access(
                    glm.Alias(tns.value),
                    tuple(glm.Index(idx.value) for idx in idxs),
                )
            case Tree("call", [function, *args]):
                parsed_args = tuple(self._parse_einsum_expr(arg) for arg in args)
                operator = glam_operations.get(
                    function.value,
                    finch_call_operators.get(function.value, function.value),
                )
                return glm.Call(
                    glm.Literal(operator),
                    parsed_args,
                )
            case Tree("bool_literal", (val,)):
                return glm.Literal(val.value == "True")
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
                ],
            ):
                self.defined_variables.update(arg.value for arg in args)

                return glm.Function(
                    name=glm.Literal(func_name),
                    args=tuple([glm.Alias(arg.value) for arg in args]),
                    body=self._parse_glam_body(func_body_tree),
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

            case Tree("continue", [Token("CONTINUE", _)]):
                if self.loop_depth == 0:
                    raise SemanticError("continue is only valid inside a loop")
                return glm.Continue()

            case Tree("return", [Token("RETURN", _), tns]):
                if tns.value not in self.defined_variables:
                    raise SemanticError(f"Undefined variable {tns.value} in return statement")
                return glm.Return((glm.Alias(tns.value),))

            case Tree(
                "einsum", [Tree("assign", [Tree("access", [tns, *idxs]), expr_node])]
            ):
                arg = self._parse_einsum_expr(expr_node)
                self.defined_variables.add(tns.value)
                return self._make_einsum(glm.Literal(ffuncs.overwrite), tns, idxs, arg)

            case Tree(
                "einsum",
                [Tree("increment", [Tree("access", [tns, *idxs]), op_token, expr_node])],
            ):
                arg = self._parse_einsum_expr(expr_node)
                op = self._make_operator(reduction_ops, op_token)
                einsum = self._make_einsum(op, tns, idxs, arg)
                # An in-place update reads the tensor it updates.
                if einsum.is_inplace and tns.value not in self.defined_variables:
                    raise SemanticError(
                        f"Undefined variable {tns.value} in in-place update"
                    )
                self.defined_variables.add(tns.value)
                return einsum

            case _:
                raise SyntaxError(
                    f"Expected a GLAM statement but got {tree.data}"
                )

    def parse_glam(self, program: str) -> glm.Function:
        self.defined_variables = set()
        self.loop_depth = 0
        tree = lark_parser.parse(program)
        return self._parse_glam_body(tree)
