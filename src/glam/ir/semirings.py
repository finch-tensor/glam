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
