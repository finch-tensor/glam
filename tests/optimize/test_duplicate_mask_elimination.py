from glam.frontend.lark.parser import GlamParser
from glam.passes.core_optimize.duplicate_mask_elimination import (
    DuplicateMaskElimination,
)
from glam.passes.passes import GlamPassContext, run_pipeline

BOOL_MATRIX = "Tensor(Dense(SparseList(Element(false))))"
BOOL_VECTOR = "Tensor(Dense(Element(false)))"
FLOAT_MATRIX = "Tensor(Dense(SparseList(Element(0.0))))"


def _function(statements: str, g: str = BOOL_MATRIX, m: str = BOOL_MATRIX):
    """A function of the matrix G, the vector a and the scalar n, whose
    statements may create the matrix M and the vector r."""
    return GlamParser().parse_glam(
        f"function f(G, a, n)\n{statements}\nend\n"
        f"G: {g}\na: {BOOL_VECTOR}\nn: Scalar(0)\nM: {m}\nr: {BOOL_VECTOR}\n"
    )


def _eliminated(statements: str, **formats: str):
    function, declared = _function(statements, **formats)
    return run_pipeline(
        (DuplicateMaskElimination(),), function, GlamPassContext(function, declared)
    )


def _parsed(statements: str, **formats: str):
    return _function(statements, **formats)[0]


MASKED = """
    M = Tensor(n[], n[])
    r = Tensor(n[])
    M[i, j] = G[i, j] != {literal}
    while true
        r[j] or= a[i] and M[i, j]
    end
    return r
"""

READS_G = """
    M = Tensor(n[], n[])
    r = Tensor(n[])
    while true
        r[j] or= a[i] and G[i, j]
    end
    return r
"""


def test_reads_a_boolean_tensor_in_place_of_its_nonfill_mask():
    assert _eliminated(MASKED.format(literal=0)) == _parsed(READS_G)


def test_reads_a_boolean_tensor_in_place_of_its_ne_false_mask():
    assert _eliminated(MASKED.format(literal="false")) == _parsed(READS_G)


def test_keeps_the_mask_of_a_non_boolean_tensor():
    statements = MASKED.format(literal=0)
    formats = dict(g=FLOAT_MATRIX)
    assert _eliminated(statements, **formats) == _parsed(statements, **formats)


def test_keeps_a_mask_compared_to_true():
    statements = MASKED.format(literal="true")
    assert _eliminated(statements) == _parsed(statements)


def test_keeps_a_mask_of_another_format():
    statements = MASKED.format(literal=0)
    formats = dict(m="Tensor(Dense(Dense(Element(false))))")
    assert _eliminated(statements, **formats) == _parsed(statements, **formats)


def test_keeps_a_mask_of_a_tensor_written_later():
    statements = """
        M = Tensor(n[], n[])
        r = Tensor(n[])
        M[i, j] = G[i, j] != 0
        G[i, j] = a[i] and G[i, j]
        r[j] or= a[i] and M[i, j]
        return r
    """
    assert _eliminated(statements) == _parsed(statements)


def test_keeps_a_mask_read_before_it_is_written():
    statements = """
        M = Tensor(n[], n[])
        r = Tensor(n[])
        while true
            r[j] or= a[i] and M[i, j]
            M[i, j] = G[i, j] != 0
        end
        return r
    """
    assert _eliminated(statements) == _parsed(statements)


def test_keeps_a_mask_read_after_the_loop_writing_it():
    statements = """
        M = Tensor(n[], n[])
        r = Tensor(n[])
        while true
            M[i, j] = G[i, j] != 0
        end
        r[j] or= a[i] and M[i, j]
        return r
    """
    assert _eliminated(statements) == _parsed(statements)
