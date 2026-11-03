import finch
import numpy as np
import pytest
import scipy.sparse as sp

from glam.executor import GlamExecutor

INF = np.inf
BIG = np.iinfo(np.int64).max


@pytest.fixture(params=(True, False), ids=("interpreter", "julia_module"))
def use_interpreter(request):
    return request.param


def _csr(dense, dtype):
    mat = sp.csr_matrix(np.asarray(dense, dtype=dtype))
    mat.indices = mat.indices.astype(np.int64)
    mat.indptr = mat.indptr.astype(np.int64)
    return finch.FiberTensor.from_scipy_csr(mat)


# Row 2 of G stores nothing, and x[1] holds the fill of x. A min= reduction
# writes a tensor filled with the identity of min, as every reduction does.
G = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 0]], dtype=bool)
X = np.array([5, 0, 7])


MIN_SECOND = """
function f(G, x)
    y = Tensor(size(G, 0))
    y[i] min= second(G[i, j], x[j])
    return y
end

G: Tensor(Dense(SparseList(Element(false))))
x: Tensor(Dense(Element(0)))
y: Tensor(Dense(Element(9223372036854775807)))
"""


def test_min_second_skips_entries_either_operand_does_not_store(use_interpreter):
    executor = GlamExecutor(MIN_SECOND, use_interpreter=use_interpreter)
    y = executor({"G": [_csr(G, bool)], "x": [finch.asarray(X)]})
    # x[1] is the fill, so it is not stored, and row 2 reduces nothing.
    assert finch.to_numpy(y).tolist() == [5, 7, BIG]


MAX_FIRST = """
function f(x, G)
    y = Tensor(size(G, 1))
    y[j] max= first(x[i], G[i, j])
    return y
end

G: Tensor(Dense(SparseList(Element(false))))
x: Tensor(Dense(Element(0.0)))
y: Tensor(Dense(Element(-Inf)))
"""


def test_max_first_reduces_the_rows_of_stored_entries(use_interpreter):
    executor = GlamExecutor(MAX_FIRST, use_interpreter=use_interpreter)
    x = np.array([1.0, 3.0, 9.0])
    y = executor({"x": [finch.asarray(x)], "G": [_csr(G, bool)]})
    # Column j takes the max of x over the rows storing it; row 2 is empty.
    assert finch.to_numpy(y).tolist() == [1.0, 3.0, 3.0]


MIN_SECONDI = """
function f(G, x)
    y = Tensor(size(G, 0))
    y[i] min= secondi(G[i, j], x[j])
    return y
end

G: Tensor(Dense(SparseList(Element(false))))
x: Tensor(Dense(Element(0)))
y: Tensor(Dense(Element(9223372036854775807)))
"""


def test_min_secondi_is_the_least_index_of_a_stored_pair(use_interpreter):
    executor = GlamExecutor(MIN_SECONDI, use_interpreter=use_interpreter)
    y = executor({"G": [_csr(G, bool)], "x": [finch.asarray(X)]})
    # Row 0 stores columns 0 and 1, but x[1] is not stored.
    assert finch.to_numpy(y).tolist() == [0, 2, BIG]


VXM_SECONDI = """
function f(x, G)
    y = Tensor(size(G, 1))
    y[j] min= secondi(x[i], G[i, j])
    return y
end

G: Tensor(Dense(SparseList(Element(false))))
x: Tensor(Dense(Element(false)))
y: Tensor(Dense(Element(9223372036854775807)))
"""


def test_vxm_secondi_is_the_least_row_storing_the_column(use_interpreter):
    executor = GlamExecutor(VXM_SECONDI, use_interpreter=use_interpreter)
    x = np.array([False, True, True])
    y = executor({"x": [finch.asarray(x)], "G": [_csr(G, bool)]})
    assert finch.to_numpy(y).tolist() == [BIG, 1, 1]


OVERWRITE_SECOND = """
function f(G, x)
    M = Tensor(size(G, 0), size(G, 1))
    M[i, j] = second(G[i, j], x[j])
    return M
end

G: Tensor(Dense(SparseList(Element(false))))
x: Tensor(Dense(Element(0)))
M: Tensor(Dense(Dense(Element(-1))))
"""


def test_overwrite_second_takes_the_fill_where_not_stored(use_interpreter):
    executor = GlamExecutor(OVERWRITE_SECOND, use_interpreter=use_interpreter)
    M = executor({"G": [_csr(G, bool)], "x": [finch.asarray(X)]})
    assert finch.to_numpy(M).tolist() == [[5, -1, -1], [-1, -1, 7], [-1, -1, -1]]


ELEMENTWISE_MAX = """
function f(a, b)
    c = Tensor(size(a, 0))
    c[i] = max(a[i], b[i])
    return c
end

a: Tensor(Dense(Element(0.0)))
b: Tensor(Dense(Element(0.0)))
c: Tensor(Dense(Element(0.0)))
"""


def test_elementwise_max(use_interpreter):
    executor = GlamExecutor(ELEMENTWISE_MAX, use_interpreter=use_interpreter)
    c = executor(
        {"a": [finch.asarray(np.array([1.0, 5.0]))], "b": [finch.asarray(np.array([2.0, 3.0]))]}
    )
    assert finch.to_numpy(c).tolist() == [2.0, 5.0]
