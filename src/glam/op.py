from . import nodes as glm
from enum import Enum

class Op(Enum):
    NARY = 1
    UNARY = 2
    REDUCTION = 3
    IDEMPOTENT = 4

nary_ops = [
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
]
unary_ops = ["+", "-", "~"]

reduction_ops = [
    "+",
    "*",
    "and",
    "or",
    "min",
    "max",
]

idempotent_ops = [
    "min",
    "max",
]

def _get_expected_op_list_for_type(op_type):
    if op_type == Op.NARY:
        return nary_ops
    elif op_type == Op.UNARY:
        return unary_ops
    elif op_type == Op.REDUCTION:
        return reduction_ops
    else:
        raise NotImplementedError("Unrecognized optype!")

def test_optype(op, expected_op_type):
    return op in _get_expected_op_list_for_type(expected_op_type)

def assert_optype_and_create_literal(op, expected_op_type):
    assert op in _get_expected_op_list_for_type(expected_op_type)
    return glm.Literal(op)