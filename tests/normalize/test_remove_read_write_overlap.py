from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.remove_read_write_overlap import (
    RemoveReadWriteOverlapPass,
    remove_read_write_overlap,
)
from glam.passes.passes import GlamPassContext
from finch.compile import dimension

i, j = glm.Index("i"), glm.Index("j")
A, D, X = glm.Alias("A"), glm.Alias("D"), glm.Alias("X")
OVERWRITE = glm.Literal(ffuncs.overwrite)


def _block(statements: str):
    """The statements of a kernel block, which may read A, D, and G."""
    function, _ = _function(statements)
    return function.body.bodies


def _function(statements: str):
    """The function of statements, and its formats."""
    return GlamParser().parse_glam(
        f"function f(A, D, G)\n{statements}\nend\n"
        "A = Tensor(Dense(Element(0.0)))\n"
        "D = Tensor(Dense(Element(Inf)))\n"
        "G = Tensor(Dense(SparseList(Element(Inf))))"
    )


def test_einsum_reading_its_alias_writes_a_fresh_alias():
    (relax,) = _block("D[j] min= D[i] + G[i, j]")
    renamed_relax, copy_back = remove_read_write_overlap((relax,))

    fresh = renamed_relax.tns
    assert fresh != D
    assert renamed_relax == glm.Einsum(relax.op, fresh, (j,), relax.arg)
    assert copy_back == glm.Einsum(OVERWRITE, D, (j,), glm.Access(fresh, (j,)))


def test_in_place_update_reading_its_alias_updates_a_copy():
    update = glm.Einsum(
        glm.Literal(ffuncs.add), D, (i,), glm.Access(D, (i,))
    )
    copy, renamed_update, copy_back = remove_read_write_overlap((update,))

    fresh = copy.tns
    assert copy == glm.Einsum(OVERWRITE, fresh, (i,), glm.Access(D, (i,)))
    assert renamed_update == glm.Einsum(update.op, fresh, (i,), update.arg)
    assert copy_back == glm.Einsum(OVERWRITE, D, (i,), glm.Access(fresh, (i,)))


def test_statements_not_reading_their_alias_are_unchanged():
    block = (
        glm.Einsum(OVERWRITE, X, (i,), glm.Access(A, (i,))),
        glm.Einsum(glm.Literal(ffuncs.add), X, (i,), glm.Access(A, (i,))),
        glm.Einsum(OVERWRITE, D, (i,), glm.Access(X, (i,))),
    )
    assert remove_read_write_overlap(block) == block


def test_pass_creates_fresh_aliases_before_the_kernel_block():
    function, formats = _function("D[j] min= D[i] + G[i, j]\nreturn D")
    context = GlamPassContext(function, formats)
    rewritten = RemoveReadWriteOverlapPass().run(function, context)

    initialize, relax, copy_back, _ = rewritten.body.bodies
    fresh = relax.tns
    assert initialize == glm.Initialize(fresh, (glm.Call(glm.Literal(dimension), (D, glm.Literal(0))),))
    # The fresh alias has the format of the alias it replaces.
    assert context.formats[fresh] == context.formats[D]
    assert copy_back == glm.Einsum(OVERWRITE, D, (j,), glm.Access(fresh, (j,)))
