from .frontend import nodes as glm

from enum import Enum
import operator
import numpy as np
from finchlite.algebra import promote_max, promote_min, overwrite


class Op(Enum):
    NARY = 1
    UNARY = 2
    REDUCTION = 3
    IDEMPOTENT = 4


op_map = {
    Op.UNARY: {
        "+": operator.pos,
        "-": operator.neg,
        "~": operator.invert,
    },
    Op.NARY: {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
        "//": operator.floordiv,
        "%": operator.mod,
        "**": operator.pow,
        "==": operator.eq,
        "!=": operator.ne,
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "&&": np.logical_and,
        "||": np.logical_or,
        "^": operator.xor,
        "<<": operator.lshift,
        ">>": operator.rshift,
    },
    Op.REDUCTION: {
        "+": operator.add,
        "*": operator.mul,
        "and": np.logical_and,
        "or": np.logical_or,
        "min": promote_min,
        "max": promote_max,
    },
    Op.IDEMPOTENT: {
        "min": promote_min,
        "max": promote_max,
    },
}


def test_optype(op, expected_op_type):
    return op in op_map[expected_op_type]


def assert_optype_and_create_literal(op, expected_op_type):
    assert test_optype(op, expected_op_type)
    return glm.Literal(op_map[expected_op_type][op])
