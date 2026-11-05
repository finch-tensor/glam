import pytest

from glam.executor import NORMALIZATION_PIPELINE
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Alias, FixpointLoop, While
from glam.ir.formats import level_names
from glam.passes.core_analyze.format_swapping_analysis import (
    FormatSwappingAnalysisPass,
)
from glam.passes.core_optimize.format_swapping import FormatSwapping
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import nested_statements

# Normalization up to the analysis, so the swaps it finds are of the loops
# of the function it returns.
BEFORE_SWAPPING = tuple(
    p for p in NORMALIZATION_PIPELINE if not isinstance(p, FormatSwapping)
)

X = Alias("X")
DENSE = "Tensor(Dense(Dense(Element(0.0))))"
SPARSE_LIST = "Tensor(Dense(SparseList(Element(0.0))))"
BYTE_MAP = "Tensor(Dense(SparseByteMap(Element(0.0))))"

DECAY = """
function decay(A)
    X = Tensor(size(A, 0), size(A, 1))
    X[k, j] = A[k, j]
    count[] = 51
    %s
    return X
end

A: Tensor(Dense(Dense(Element(0.0))))
X: %s
count: Scalar(0)
"""

WHILE = """
    while count[] > 50
        X[k, j] = where(X[k, j] > 1.0, X[k, j] * 0.5, 0.0)
        count[] += X[k, j] != 0.0
    end
"""


def _analyzed(loop: str, formats: str, source: str = DECAY):
    """The normalized function of source with loop and the formats of X,
    and the swaps found in it."""
    parser = GlamParser()
    function, fmts = parser.parse_glam(source % (loop, formats))
    context = GlamPassContext(
        function, fmts, alternate_formats=parser.alternate_formats
    )
    passes = BEFORE_SWAPPING
    function = run_pipeline(passes, function, context)
    return function, context.get_result(FormatSwappingAnalysisPass)


def _swapped(swaps):
    """The tensors swapped in any loop, by name."""
    return {tns for tensors in swaps.values() for tns, _, _ in tensors}


def _loops(function):
    return [
        body
        for body in nested_statements(function.body.bodies)
        if isinstance(body, (While, FixpointLoop))
    ]


@pytest.mark.parametrize("sparse", (SPARSE_LIST, BYTE_MAP))
@pytest.mark.parametrize("dense_first", (True, False))
def test_a_tensor_written_in_a_loop_is_swapped_in_it(sparse, dense_first):
    formats = f"{DENSE} | {sparse}" if dense_first else f"{sparse} | {DENSE}"
    function, swaps = _analyzed(WHILE, formats)

    (loop,) = _loops(function)
    # X and the fresh alias written in place of X are both swapped.
    (tns, dense_format, sparse_format), (fresh, _, _) = swaps[id(loop)]
    assert tns == X and fresh.name.startswith("#X#")
    assert level_names(dense_format) == ("Dense", "Dense")
    assert level_names(sparse_format)[1] in ("SparseList", "SparseByteMap")


@pytest.mark.parametrize(
    "formats",
    (
        DENSE,
        f"{SPARSE_LIST} | {BYTE_MAP}",
        f"{DENSE} | Tensor(Dense(SparseHash(Element(0.0))))",
        f"{DENSE} | Tensor(Dense(SparseList(Element(1.0))))",
    ),
)
def test_only_dense_and_sparse_formats_of_one_fill_are_swapped(formats):
    _, swaps = _analyzed(WHILE, formats)
    assert swaps == {}


def test_the_tensors_of_a_fixpoint_loop_are_not_swapped():
    loop = """
    fixpoint(X)
        X[k, j] = where(X[k, j] > 1.0, X[k, j] * 0.5, 0.0)
    end
    """
    _, swaps = _analyzed(loop, f"{DENSE} | {SPARSE_LIST}")
    assert X not in _swapped(swaps)


def test_tensors_written_at_an_index_are_not_swapped():
    loop = """
    while count[] > 50
        X[k, j] = where(X[k, j] > 1.0, X[k, j] * 0.5, 0.0)
        X[0, 0] = 1.0
        count[] += X[k, j] != 0.0
    end
    """
    _, swaps = _analyzed(loop, f"{DENSE} | {SPARSE_LIST}")
    assert X not in _swapped(swaps)


def test_only_the_innermost_loop_writing_a_tensor_swaps_it():
    loop = """
    while count[] > 50
        X[k, j] = X[k, j] * 0.5
        t[] = 0
        while t[] < 2
            X[k, j] = where(X[k, j] > 1.0, X[k, j], 0.0)
            t[] = t[] + 1
        end
        count[] += X[k, j] != 0.0
    end
    """
    source = DECAY.replace("count: Scalar(0)", "count: Scalar(0)\nt: Scalar(0)")
    function, swaps = _analyzed(loop, f"{DENSE} | {SPARSE_LIST}", source)

    outer, inner = _loops(function)
    assert X not in [tns for tns, _, _ in swaps[id(outer)]]
    assert X in [tns for tns, _, _ in swaps[id(inner)]]


VECTOR_DECAY = """
function decay(a)
    x = Tensor(size(a, 0))
    x[j] = a[j]
    count[] = 51
    while count[] > 50
        x[j] = where(x[j] > 1.0, x[j] * 0.5, 0.0)
        count[] += x[j] != 0.0
    end
    return x
end

a: Tensor(Dense(Element(0.0)))
x: %s
count: Scalar(0)
"""


def _analyzed_vector(formats: str):
    parser = GlamParser()
    function, fmts = parser.parse_glam(VECTOR_DECAY % formats)
    context = GlamPassContext(
        function, fmts, alternate_formats=parser.alternate_formats
    )
    passes = BEFORE_SWAPPING
    function = run_pipeline(passes, function, context)
    return function, context.get_result(FormatSwappingAnalysisPass)


@pytest.mark.parametrize("sparse", ("SparseList", "SparseByteMap"))
def test_vectors_are_swapped_between_dense_and_sparse(sparse):
    formats = f"Tensor(Dense(Element(0.0))) | Tensor({sparse}(Element(0.0)))"
    function, swaps = _analyzed_vector(formats)

    (loop,) = _loops(function)
    (tns, dense_format, sparse_format), _ = swaps[id(loop)]
    assert tns == Alias("x")
    assert level_names(dense_format) == ("Dense",)
    assert level_names(sparse_format) == (sparse,)


def test_vectors_of_other_sparse_levels_are_not_swapped():
    formats = "Tensor(Dense(Element(0.0))) | Tensor(SparseHash(Element(0.0)))"
    _, swaps = _analyzed_vector(formats)
    assert swaps == {}
