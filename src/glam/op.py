from . import nodes as glm
from enum import Enum


class Op(Enum):
    NARY = 1
    UNARY = 2
    REDUCTION = 3
    IDEMPOTENT = 4


op_map = {
    Op.UNARY: ["+", "-", "~"],
    Op.NARY: [
        "+",
        "-",
        "*",
        "/",
        "//",
        "%",
        "**",
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "&&",
        "||",
        "^",
        "<<",
        ">>",
    ],
    Op.REDUCTION: [
        "+",
        "*",
        "and",
        "or",
        "min",
        "max",
    ],
    Op.IDEMPOTENT: [
        "min",
        "max",
    ],
}


def test_optype(op, expected_op_type):
    return op in op_map[expected_op_type]


def assert_optype_and_create_literal(op, expected_op_type):
    assert op in op_map[expected_op_type]
    return glm.Literal(op)
