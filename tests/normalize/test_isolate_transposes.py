from finch.algebra import ffuncs
from finch.compile import size

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_normalize.isolate_transposes import (
    IsolateTransposes,
    isolate_transposes,
)
from glam.passes.passes import GlamPassContext

i, j = glm.Index("i"), glm.Index("j")
A, B, G, G_T = glm.Alias("A"), glm.Alias("B"), glm.Alias("G"), glm.Alias("G_T")
OVERWRITE = glm.Literal(ffuncs.overwrite)


def _function(statements: str):
    """The function of statements, over A, B, G, D, G_T and C, and its
    formats."""
    return GlamParser().parse_glam(
        f"function f(A, B, G, D, G_T, C)\n{statements}\nend\n"
        "A: Tensor(Dense(SparseList(Element(0.0))))\n"
        "B: Tensor(Dense(SparseList(Element(0.0))))\n"
        "G: Tensor(Dense(SparseList(Element(0.0))))\n"
        "D: Tensor(Dense(Dense(Element(0.0))))\n"
        "G_T: Tensor(Dense(SparseList(Element(0.0))))\n"
        "C: Tensor(Dense(SparseList(Element(0.0))))"
    )


def _block(statements: str):
    function, formats = _function(statements)
    return function.body.bodies, formats


def _assert_transposes_into(statements, k, source):
    """Statements k and k + 1 create and write the transpose of source,
    which is returned."""
    create, copy = statements[k : k + 2]
    fresh = copy.tns
    assert create == glm.Allocation(
        fresh,
        tuple(glm.Call(glm.Literal(size), (source, glm.Literal(n))) for n in (1, 0)),
    )
    assert copy == glm.Einsum(OVERWRITE, fresh, (i, j), glm.Access(source, (j, i)))
    return fresh


def test_transposed_read_is_copied_into_a_transpose():
    (scale,), formats = _block("G_T[i, j] = G[j, i] * 2.0")
    statements = isolate_transposes((scale,), formats)

    fresh = _assert_transposes_into(statements, 0, G)
    assert formats[fresh] == formats[G]
    assert statements[2] == glm.Einsum(
        scale.op,
        G_T,
        (i, j),
        glm.Call(scale.arg.op, (glm.Access(fresh, (i, j)), scale.arg.args[1])),
    )


def test_only_transposed_reads_are_copied():
    (product,), formats = _block("C[i, j] = A[i, j] * B[j, i]")
    statements = isolate_transposes((product,), formats)

    fresh = _assert_transposes_into(statements, 0, B)
    assert statements[2].arg.args == (glm.Access(A, (i, j)), glm.Access(fresh, (i, j)))


def test_transpose_is_left_alone():
    block, formats = _block("G_T[i, j] = G[j, i]")
    assert isolate_transposes(block, formats) == list(block)


def test_reads_in_storage_order_are_left_alone():
    block, formats = _block("C[i, j] = A[i, j] * B[i, j]")
    assert isolate_transposes(block, formats) == list(block)


def test_transposed_read_into_dense_is_copied_into_a_transpose():
    (scale,), formats = _block("D[i, j] = G[j, i] * 2.0")
    statements = isolate_transposes((scale,), formats)

    fresh = _assert_transposes_into(statements, 0, G)
    assert statements[2].arg.args[0] == glm.Access(fresh, (i, j))


def test_pass_creates_transposes_right_above_their_reads():
    function, formats = _function("G_T[i, j] = G[j, i] * 2.0\nreturn G_T")
    context = GlamPassContext(function, formats)
    rewritten = IsolateTransposes().run(function, context)

    *statements, ret = rewritten.body.bodies
    fresh = _assert_transposes_into(statements, 0, G)
    assert context.formats[fresh] == formats[G]
    assert ret == glm.Return((G_T,))
