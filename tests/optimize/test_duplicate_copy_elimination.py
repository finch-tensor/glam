from dataclasses import replace

import pytest

from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Alias, Body, Einsum, While
from glam.passes.core_analyze.duplicate_copies import (
    PREVIOUS_VALUE,
    DuplicateCopiesAnalysisPass,
)
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.core_optimize.duplicate_copy_elimination import (
    DuplicateCopyElimination,
)
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import nested_statements

VECTOR = "Tensor(Dense(Element(Inf)))"

# A loop comparing X with its copy Y from the start of each iteration, after
# P is made equal to X. The placeholders put statements around the copies.
LOOP = """
function f(X, R, n)
    Y = Tensor(n[])
    P = Tensor(n[])
    E = Tensor(n[])
    t[] = 0
    while t[] < n[]
        Y[i] = X[i]
        {between}
        {update}
        {after}
        X[i] min= R[i]
        c[] or= X[i] != Y[i]
        t[] = t[] + 1
    end
    {outside}
    return X, E, c
end

X: {vector}
R: {vector}
Y: {vector}
P: {p_format}
E: {vector}
n: Scalar(0)
t: Scalar(0)
c: Scalar(false)
"""


def _program(
    between: str = "",
    update: str = "P[i] = X[i]",
    after: str = "",
    outside: str = "",
    p_format: str = VECTOR,
):
    return GlamParser().parse_glam(
        LOOP.format(
            between=between,
            update=update,
            after=after,
            outside=outside,
            vector=VECTOR,
            p_format=p_format,
        )
    )


def _tag_update(function):
    """function with the write to P tagged as holding X after it."""
    (loop,) = [body for body in function.body.bodies if isinstance(body, While)]
    bodies = tuple(
        replace(body, metadata=((PREVIOUS_VALUE, Alias("X")),))
        if isinstance(body, Einsum) and body.tns == Alias("P")
        else body
        for body in loop.bodies
    )
    tagged = tuple(
        replace(body, bodies=bodies) if body is loop else body
        for body in function.body.bodies
    )
    return replace(function, body=Body(tagged))


def _eliminated(function, formats):
    passes = (
        DuplicateCopiesAnalysisPass(),
        DuplicateCopyElimination(),
        DeadCodeEliminationPass(),
    )
    return run_pipeline(passes, function, GlamPassContext(function, formats))


def _writes(function, name):
    return [
        statement
        for statement in nested_statements(function.body.bodies)
        if getattr(statement, "tns", None) == Alias(name)
    ]


def test_a_copy_another_alias_holds_is_removed():
    eliminated = _eliminated(*_program())
    assert not _writes(eliminated, "Y")
    # The comparison reads P, which holds X as it was at the copy.
    assert "ne(X[i], P[i])" in str(eliminated)


def test_a_masked_update_tagged_with_the_previous_value_counts():
    function, formats = _program(update="P[i] = where(X[i] != P[i], X[i], P[i])")
    # Without the tag the masked update is not known to make P equal to X.
    assert _writes(_eliminated(function, dict(formats)), "Y")
    eliminated = _eliminated(_tag_update(function), formats)
    assert not _writes(eliminated, "Y")
    assert "ne(X[i], P[i])" in str(eliminated)


@pytest.mark.parametrize(
    "kwargs",
    (
        # X changes between the copies, so P holds a later X than Y.
        {"between": "X[i] min= R[i]"},
        # Y is read before P holds X.
        {"between": "E[i] = Y[i]"},
        # P changes after it holds X, before Y is read.
        {"after": "P[i] = R[i]"},
        # Y is read after the loop.
        {"outside": "E[i] = Y[i]"},
        # P is in a format other than that of Y.
        {"p_format": "Tensor(Dense(Element(0.0)))"},
    ),
)
def test_copies_another_alias_may_not_hold_are_kept(kwargs):
    eliminated = _eliminated(*_program(**kwargs))
    assert _writes(eliminated, "Y")
