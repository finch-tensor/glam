from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.remove_read_write_overlap import (
    remove_read_write_overlap,
)

i, j = glm.Index("i"), glm.Index("j")
A, D, X = glm.Alias("A"), glm.Alias("D"), glm.Alias("X")
OVERWRITE = glm.Literal(ffuncs.overwrite)


def _block(statements: str):
    """The statements of a kernel block, which may read A, D, and G."""
    function = GlamParser().parse_glam(f"function f(A, D, G)\n{statements}\nend")
    return function.body.bodies


def test_einsum_reading_its_alias_writes_a_fresh_alias():
    (relax,) = _block("D[j] min= D[i] + G[i, j]")
    renamed_relax, copy_back = remove_read_write_overlap((relax,))

    fresh = renamed_relax.tns
    assert fresh != D
    assert renamed_relax == glm.Einsum(relax.op, fresh, (j,), relax.arg)
    assert copy_back == glm.Einsum(OVERWRITE, D, (j,), glm.Access(fresh, (j,)))


def test_in_place_update_reading_its_alias_updates_a_copy():
    update = glm.InplaceEinsum(
        glm.Literal(ffuncs.add), D, (i,), glm.Access(D, (i,))
    )
    copy, renamed_update, copy_back = remove_read_write_overlap((update,))

    fresh = copy.tns
    assert copy == glm.Einsum(OVERWRITE, fresh, (i,), glm.Access(D, (i,)))
    assert renamed_update == glm.InplaceEinsum(update.op, fresh, (i,), update.arg)
    assert copy_back == glm.Einsum(OVERWRITE, D, (i,), glm.Access(fresh, (i,)))


def test_statements_not_reading_their_alias_are_unchanged():
    block = (
        glm.Einsum(OVERWRITE, X, (i,), glm.Access(A, (i,))),
        glm.InplaceEinsum(glm.Literal(ffuncs.add), X, (i,), glm.Access(A, (i,))),
        glm.Einsum(OVERWRITE, D, (i,), glm.Access(X, (i,))),
    )
    assert remove_read_write_overlap(block) == block
