import pytest
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.isolate_semiring_reductions import (
    isolate_semiring_reductions,
)

i, j = glm.Index("i"), glm.Index("j")
D, F, G, V = glm.Alias("D"), glm.Alias("F"), glm.Alias("G"), glm.Alias("V")
OVERWRITE = glm.Literal(ffuncs.overwrite)


def _block(statements: str):
    """The statements of a kernel block, which may read A, D, F, G and V."""
    function = GlamParser().parse_glam(
        f"function f(A, D, F, G, V)\n{statements}\nend"
    )
    return function.body.bodies


def test_pull_step_isolates_the_negation():
    (pull,) = _block("F[j] or= F[i] and G[j, i] and not V[j]")
    isolated, reduction = isolate_semiring_reductions((pull,))

    fresh = isolated.tns
    negation = glm.Call(glm.Literal(ffuncs.logical_not), (glm.Access(V, (j,)),))
    assert isolated == glm.Einsum(OVERWRITE, fresh, (j,), negation)
    and_ = glm.Literal(ffuncs.logical_and)
    assert reduction == glm.Einsum(
        pull.op,
        F,
        (j,),
        glm.Call(
            and_,
            (
                glm.Call(and_, (glm.Access(F, (i,)), glm.Access(G, (j, i)))),
                glm.Access(fresh, (j,)),
            ),
        ),
    )


def test_relaxation_isolates_the_where_with_its_own_indices():
    (relax,) = _block("D[j] min= where(F[i] != 0, 0.0, Inf) + D[i] + G[i, j]")
    isolated, reduction = isolate_semiring_reductions((relax,))

    assert isolated.idxs == (i,)
    assert isolated.arg.op == glm.Literal(ffuncs.where)
    (inner, edge) = reduction.arg.args
    assert inner.args == (glm.Access(isolated.tns, (i,)), glm.Access(D, (i,)))
    assert edge == glm.Access(G, (i, j))


def test_call_without_indices_becomes_a_scalar():
    (reduction,) = _block("D[j] += G[i, j] * (1 + 2)")
    isolated, rewritten = isolate_semiring_reductions((reduction,))

    assert isolated.idxs == ()
    assert rewritten.arg.args[1] == glm.Access(isolated.tns, ())


@pytest.mark.parametrize(
    "statement",
    [
        # Only g calls under g.
        "D[j] min= D[i] + G[i, j] + F[j]",
        # max and mul are not a recognized semiring.
        "D[j] max= D[i] * (G[i, j] + 1)",
        # Not a reduction.
        "D[i] = F[i] + (G[i, i] * 2)",
        # In place, so nothing is reduced.
        "D[j] min= D[j] + (F[j] * 2)",
    ],
)
def test_other_statements_are_unchanged(statement):
    (body,) = _block(statement)
    assert isolate_semiring_reductions((body,)) == (body,)
