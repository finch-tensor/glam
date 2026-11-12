from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.remove_read_write_overlap import (
    RemoveReadWriteOverlapPass,
    remove_read_write_overlap,
)
from glam.passes.passes import GlamPassContext

i, j = glm.Index("i"), glm.Index("j")
A, D, X = glm.Alias("A"), glm.Alias("D"), glm.Alias("X")
OVERWRITE = glm.Literal(ffuncs.overwrite)


def _block(statements: str):
    """The statements of a kernel block, which may read A, D, G and t, and the
    formats of the function."""
    function, formats = _function(statements)
    return function.body.bodies, formats


def _function(statements: str):
    """The function of statements, and its formats."""
    return GlamParser().parse_glam(
        f"function f(A, D, G)\n{statements}\nend\n"
        "A: Tensor(Dense(Element(0.0)))\n"
        "D: Tensor(Dense(Element(Inf)))\n"
        "G: Tensor(Dense(SparseList(Element(Inf))))\n"
        "t: Scalar(0)"
    )


def test_einsum_reading_its_alias_writes_a_fresh_alias():
    (relax,), formats = _block("D[j] min= D[i] + G[i, j]")
    extent, create, renamed_relax, copy_back = remove_read_write_overlap(
        (relax,), formats
    )

    fresh = renamed_relax.tns
    assert fresh != D
    # The fresh alias is created in the format of D, with its shape, right
    # above its write.
    assert extent == glm.FunctionCall(
        extent.tns, glm.Literal(glm.SIZE), (D, glm.Literal(0))
    )
    assert create == glm.FunctionCall(
        fresh, glm.Literal(glm.TENSOR), (glm.Access(extent.tns, ()),)
    )
    assert formats[fresh] == formats[D]
    assert renamed_relax == glm.Einsum(relax.op, fresh, (j,), relax.arg)
    assert copy_back == glm.Einsum(OVERWRITE, D, (j,), glm.Access(fresh, (j,)))


def test_in_place_update_reading_its_alias_updates_a_copy():
    update = glm.Einsum(
        glm.Literal(ffuncs.add), D, (i,), glm.Access(D, (i,))
    )
    _, formats = _block("")
    _, create, copy, renamed_update, copy_back = remove_read_write_overlap(
        (update,), formats
    )

    fresh = copy.tns
    assert create.tns == fresh
    assert copy == glm.Einsum(OVERWRITE, fresh, (i,), glm.Access(D, (i,)))
    assert renamed_update == glm.Einsum(update.op, fresh, (i,), update.arg)
    assert copy_back == glm.Einsum(OVERWRITE, D, (i,), glm.Access(fresh, (i,)))


def test_statements_not_reading_their_alias_are_unchanged():
    block = (
        glm.Einsum(OVERWRITE, X, (i,), glm.Access(A, (i,))),
        glm.Einsum(glm.Literal(ffuncs.add), X, (i,), glm.Access(A, (i,))),
        glm.Einsum(OVERWRITE, D, (i,), glm.Access(X, (i,))),
    )
    _, formats = _block("")
    assert remove_read_write_overlap(block, formats) == list(block)


def test_masked_write_is_unchanged():
    """D[i] = where(A[i] != 0, X[i], D[i]) reads D only where it doesn't write."""
    changed = glm.PointwiseCall(glm.Literal(ffuncs.ne), (glm.Access(A, (i,)), glm.Literal(0.0)))
    masked = glm.Einsum(
        OVERWRITE,
        D,
        (i,),
        glm.PointwiseCall(
            glm.Literal(ffuncs.where),
            (changed, glm.Access(X, (i,)), glm.Access(D, (i,))),
        ),
    )
    _, formats = _block("")
    assert remove_read_write_overlap((masked,), formats) == [masked]


def test_write_masked_by_a_scalar_writes_a_fresh_alias():
    """D[i] = where(t[] > 0, X[i], D[i]) has no index to mask a loop with."""
    positive = glm.PointwiseCall(
        glm.Literal(ffuncs.gt), (glm.Access(glm.Alias("t"), ()), glm.Literal(0))
    )
    update = glm.Einsum(
        OVERWRITE,
        D,
        (i,),
        glm.PointwiseCall(
            glm.Literal(ffuncs.where),
            (positive, glm.Access(X, (i,)), glm.Access(D, (i,))),
        ),
    )
    _, formats = _block("")
    _, _, renamed_update, copy_back = remove_read_write_overlap((update,), formats)
    assert renamed_update.tns != D
    assert copy_back == glm.Einsum(OVERWRITE, D, (i,), glm.Access(renamed_update.tns, (i,)))


def test_pass_creates_fresh_aliases_right_above_their_writes():
    function, formats = _function("D[j] min= D[i] + G[i, j]\nreturn D")
    context = GlamPassContext(function, formats)
    rewritten = RemoveReadWriteOverlapPass().run(function, context)

    extent, initialize, relax, copy_back, _ = rewritten.body.bodies
    fresh = relax.tns
    assert initialize == glm.FunctionCall(
        fresh, glm.Literal(glm.TENSOR), (glm.Access(extent.tns, ()),)
    )
    # The fresh alias has the format of the alias it replaces.
    assert context.formats[fresh] == context.formats[D]
    assert copy_back == glm.Einsum(OVERWRITE, D, (j,), glm.Access(fresh, (j,)))


def test_pass_creates_fresh_aliases_inside_loops():
    function, formats = _function(
        "t[] = 0\nwhile t[] < 3\nD[j] min= D[i] + G[i, j]\nt[] = t[] + 1\nend\nreturn D"
    )
    context = GlamPassContext(function, formats)
    rewritten = RemoveReadWriteOverlapPass().run(function, context)

    loop = next(b for b in rewritten.body.bodies if isinstance(b, glm.While))
    _, initialize, relax, *_ = loop.bodies
    assert initialize.is_allocation and initialize.tns == relax.tns


def test_fresh_aliases_have_the_alternate_formats_of_the_aliases_they_replace():
    parser = GlamParser()
    function, formats = parser.parse_glam(
        "function f(A, D, G)\n"
        "D[j] min= D[i] + G[i, j]\nA[j] max= A[i] + G[i, j]\nreturn D\nend\n"
        "A: Tensor(Dense(Element(0.0)))\n"
        "D: Tensor(Dense(Element(Inf))) | Tensor(SparseList(Element(Inf)))\n"
        "G: Tensor(Dense(SparseList(Element(Inf))))"
    )
    context = GlamPassContext(
        function, formats, alternate_formats=parser.alternate_formats
    )
    rewritten = RemoveReadWriteOverlapPass().run(function, context)

    _, relax_d, _, _, relax_a, _, _ = rewritten.body.bodies
    assert context.alternate_formats[relax_d.tns] == context.alternate_formats[D]
    # A has one format, so its fresh alias has no alternates.
    assert relax_a.tns not in context.alternate_formats
