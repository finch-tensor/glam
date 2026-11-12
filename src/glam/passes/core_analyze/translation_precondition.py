"""The weakest precondition on B under which a translation T_B is extensive,
x <= T_B(x) for every x, or intensive, T_B(x) <= x for every x.

T_B is a PointwiseCall over the tensor A and loop invariant operands B. Each access
stands for one element, as the ops of T_B are element wise, so A becomes the
variable x and each other access a variable of its own. Eliminating x leaves
a condition on the variables of B, such as 0 <= G[i, j] for x + G[i, j].
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import z3
from finch.algebra import ffuncs

from ...ir.core_nodes import Access, Alias, PointwiseCall, Expression, Literal

# The glam ops which to_z3 expresses.
TO_Z3_OPS = frozenset({ffuncs.add, ffuncs.sub, ffuncs.mul, ffuncs.min, ffuncs.max})

# How long eliminating x from a heavy claim may take.
QE_TIMEOUT_MS = 1000

# z3 op -> the glam op of the expression it becomes.
FROM_Z3 = {
    z3.Z3_OP_LE: ffuncs.le,
    z3.Z3_OP_GE: ffuncs.ge,
    z3.Z3_OP_LT: ffuncs.lt,
    z3.Z3_OP_GT: ffuncs.gt,
    z3.Z3_OP_EQ: ffuncs.eq,
    z3.Z3_OP_AND: ffuncs.logical_and,
    z3.Z3_OP_OR: ffuncs.logical_or,
    z3.Z3_OP_NOT: ffuncs.logical_not,
    z3.Z3_OP_ADD: ffuncs.add,
    z3.Z3_OP_SUB: ffuncs.sub,
    z3.Z3_OP_MUL: ffuncs.mul,
    z3.Z3_OP_UMINUS: ffuncs.neg,
}


def _z3_call(op: Any, terms: list[z3.ArithRef]) -> z3.ArithRef:
    """The z3 term of op, one of TO_Z3_OPS, applied to terms."""
    if op is ffuncs.add:
        return z3.Sum(*terms)
    if op is ffuncs.mul:
        return z3.Product(*terms)
    a, b = terms
    if op is ffuncs.sub:
        return a - b
    if op is ffuncs.min:
        return z3.If(a <= b, a, b)
    return z3.If(a >= b, a, b)


def to_z3(
    expression: Expression, tns: Alias, x: z3.ArithRef, variables: dict[Access, Any]
) -> z3.ArithRef | None:
    """expression as a z3 term, with accesses of tns as x and every other
    access as its variable in variables, or None if it has an op or literal
    z3 can't express."""
    match expression:
        case Access(alias, _) if alias == tns:
            return x
        case Access():
            if expression not in variables:
                variables[expression] = z3.Real(f"v{len(variables)}")
            return variables[expression]
        case Literal(val) if isinstance(val, Real) and math.isfinite(val):
            return z3.RealVal(float(val))
        case PointwiseCall(Literal(op), args) if op in TO_Z3_OPS:
            terms = [to_z3(arg, tns, x, variables) for arg in args]
            if any(term is None for term in terms):
                return None
            return _z3_call(op, terms)
        case _:
            return None


def from_z3(term: z3.ExprRef, accesses: dict[str, Access]) -> Expression | None:
    """term as a glam expression, with the variables named in accesses as
    their accesses, or None if it has a z3 op glam can't express."""
    if z3.is_rational_value(term):
        value = term.as_fraction()
        if value.denominator == 1:
            return Literal(int(value.numerator))
        return Literal(float(value))
    if z3.is_const(term) and str(term) in accesses:
        return accesses[str(term)]
    kind = term.decl().kind()
    if kind not in FROM_Z3:
        return None
    args = [from_z3(child, accesses) for child in term.children()]
    if any(arg is None for arg in args):
        return None
    return PointwiseCall(Literal(FROM_Z3[kind]), tuple(args))


def translation_precondition(
    translation: Expression, tns: Alias, extensive: bool
) -> tuple[bool, Expression | None]:
    """Whether translation, a function of tns and loop invariant operands B,
    is extensive (or intensive) under some condition on B alone, and that
    condition, which is None when it always holds."""
    x = z3.Real("x")
    variables: dict[Access, Any] = {}
    term = to_z3(translation, tns, x, variables)
    if term is None:
        return False, None
    claim = x <= term if extensive else term <= x
    condition = z3.Then("qe2", "simplify")(z3.ForAll([x], claim)).as_expr()
    if z3.is_true(condition):
        return True, None
    if z3.is_false(condition):
        return False, None
    precondition = from_z3(condition, _accesses(variables))
    return precondition is not None, precondition



def _accesses(variables: dict[Access, Any]) -> dict[str, Access]:
    """The access of each z3 variable in variables, by its name."""
    return {str(variable): access for access, variable in variables.items()}


def heavy_condition(
    translation: Expression, tns: Alias, delta: Access, extensive: bool
) -> Expression | None:
    """The condition on B and delta under which translation moves every
    entry of tns by at least delta, up if extensive and down otherwise, so
    an edge which meets it always leaves its bucket, or None if no edge can
    for a positive delta."""
    x = z3.Real("x")
    variables: dict[Access, Any] = {delta: z3.Real("delta")}
    term = to_z3(translation, tns, x, variables)
    if term is None:
        return None
    width = variables[delta]
    claim = x + width <= term if extensive else term <= x - width
    # Eliminating x from a non-linear claim with delta as a parameter may
    # not terminate.
    eliminate = z3.TryFor(z3.Then("qe2", "simplify"), QE_TIMEOUT_MS)
    try:
        condition = eliminate(z3.ForAll([x], claim)).as_expr()
    except z3.Z3Exception:
        return None
    solver = z3.Solver()
    solver.add(condition, width > 0)
    if solver.check() != z3.sat:
        return None
    if z3.is_true(condition):
        return Literal(True)
    return from_z3(condition, _accesses(variables))
