"""Semirings recognized by GLAM passes."""

import math
from typing import Any

from finch.algebra import ffuncs

# (f, g) -> (val1, val2): identity of f / annihilator of g, identity of g.
SEMIRINGS: dict[tuple[Any, Any], tuple[Any, Any]] = {
    (ffuncs.add, ffuncs.mul): (0, 1),
    (ffuncs.min, ffuncs.add): (math.inf, 0),
    (ffuncs.max, ffuncs.add): (-math.inf, 0),
    (ffuncs.logical_or, ffuncs.logical_and): (False, True),
}

# Ops f with f(x, x) == x.
IDEMPOTENT_OPS = frozenset({ffuncs.min, ffuncs.max, ffuncs.logical_or, ffuncs.logical_and})

# Directions of monotonic set functions: f(S) only moves one way as S grows.
INCREASING = "increasing"
DECREASING = "decreasing"
OPPOSITE = {INCREASING: DECREASING, DECREASING: INCREASING}

# Conditions which every operand must meet for an op to be monotonic.
NONNEGATIVE = "nonnegative"
NONPOSITIVE = "nonpositive"

# op -> the (direction, condition) pairs under which op is monotonic, where a
# condition of None always holds.
MONOTONIC_OPS: dict[Any, tuple[tuple[str, str | None], ...]] = {
    ffuncs.min: ((DECREASING, None),),
    ffuncs.max: ((INCREASING, None),),
    ffuncs.add: ((INCREASING, NONNEGATIVE), (DECREASING, NONPOSITIVE)),
}
