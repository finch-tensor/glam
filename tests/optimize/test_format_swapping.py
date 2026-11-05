import finch
import numpy as np
import pytest
from finch.algebra import ffuncs
from finch.compile_jl.julia import jl

from glam.executor import NORMALIZATION_PIPELINE, GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Break,
    Call,
    CustomConstructor,
    Einsum,
    IfElse,
    Literal,
    While,
)
from glam.ir.formats import level_names
from glam.passes.core_analyze.format_swapping_analysis import (
    FormatSwappingAnalysisPass,
)
from glam.passes.core_optimize.format_swapping import FormatSwapping
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import nested_statements

X = Alias("X")
DENSE = "Tensor(Dense(Dense(Element(0.0))))"

# Halves the entries of A until at most 50 are above 1, so X goes from
# dense to sparse.
DECAY = """
function decay(A)
    X = Tensor(size(A, 0), size(A, 1))
    X[k, j] = A[k, j]
    count[] = 51
    while count[] > 50
        X[k, j] = where(X[k, j] > 1.0, X[k, j] * 0.5, 0.0)
        count[] += X[k, j] != 0.0
    end
    return X
end

A: Tensor(Dense(Dense(Element(0.0))))
X: %s
count: Scalar(0)
"""


def _from_julia(tns):
    # Julia orders the dimensions of the tensor in reverse.
    return np.asarray(jl.Array(tns.raw_julia_obj)).T


def _sparse(level: str) -> str:
    return f"Tensor(Dense({level}(Element(0.0))))"


def _rewritten(formats: str):
    """The decay program with the formats of X after FormatSwapping, and its
    context."""
    parser = GlamParser()
    function, fmts = parser.parse_glam(DECAY % formats)
    context = GlamPassContext(
        function, fmts, alternate_formats=parser.alternate_formats
    )
    passes = (*NORMALIZATION_PIPELINE, FormatSwappingAnalysisPass(), FormatSwapping())
    return run_pipeline(passes, function, context), context


def _named(bodies, prefix: str):
    """The statements of bodies, and those nested in them, which define an
    alias named with prefix."""
    return [
        body
        for body in nested_statements(bodies)
        if isinstance(body, (Einsum, Allocation, CustomConstructor))
        and body.tns.name.startswith(prefix)
    ]


def test_the_loop_is_peeled_around_buffers_of_both_formats():
    function, context = _rewritten(f"{DENSE} | {_sparse('SparseList')}")
    bodies = function.body.bodies

    (alt,) = [
        body
        for body in bodies
        if isinstance(body, Allocation) and body.tns.name.startswith("#X_alt")
    ]
    assert level_names(context.formats[alt.tns]) == ("Dense", "SparseList")
    (flag,) = _named(bodies[: bodies.index(alt) + 2], "#X_in_dense")
    # X, which is dense, holds X before the loop.
    assert flag.arg == Literal(True)

    wrapper = next(body for body in bodies if isinstance(body, While))
    *peeled, loop, last = wrapper.bodies
    assert isinstance(loop, While) and last == Break()
    # The peeled iteration writes X as the program does.
    assert not _named(peeled, "#X_use_dense")
    assert _named(loop.bodies, "#X_use_dense")

    # After the loop, X is copied back from the sparse buffer if it holds X.
    in_alt, copy = bodies[bodies.index(wrapper) + 1 : bodies.index(wrapper) + 3]
    assert in_alt.arg == Call(Literal(ffuncs.logical_not), (Access(flag.tns, ()),))
    assert copy.cond == Access(in_alt.tns, ())
    (back,) = copy.if_bodies
    assert back.tns == X and back.arg.tns == alt.tns


def test_writes_write_the_holder_then_move_by_its_density():
    function, _ = _rewritten(f"{DENSE} | {_sparse('SparseList')}")
    wrapper = next(body for body in function.body.bodies if isinstance(body, While))
    loop = wrapper.bodies[-2]

    # X is written from the fresh alias written in its place, which is
    # swapped too, so the write of X is in both branches on its flag.
    (holder,) = [
        body
        for body in loop.bodies
        if isinstance(body, IfElse) and _named(body.if_bodies, "#X_nnz")
    ]
    name = holder.cond.tns.name
    assert name.startswith("##X#") and "_in_dense" in name
    (swap,) = holder.if_bodies
    assert swap.cond.tns.name.startswith("#X_in_dense")

    # Holding X densely, the write writes X, the dense buffer counts its
    # entries which are not fill, and X moves to the sparse buffer when
    # there are too few.
    write, count, use_dense, to_sparse, move = swap.if_bodies
    assert write.tns == X
    assert count.arg.args[0].tns == X
    assert move.cond == Access(to_sparse.tns, ())
    (copy,) = move.if_bodies
    alt = copy.tns
    assert alt != X and copy.arg.tns == X

    # Holding X sparsely, the write writes the sparse buffer, which counts
    # the entries it stores, and X moves to the dense buffer when there are
    # enough.
    write, stored, sparse_use_dense, move = swap.else_bodies
    assert write.tns == alt
    assert stored.name == Literal("stored") and stored.args[0] == alt
    assert sparse_use_dense.tns == use_dense.tns
    assert move.cond == Access(use_dense.tns, ())
    (copy,) = move.if_bodies
    assert copy.tns == X and copy.arg.tns == alt

    flag = loop.bodies[loop.bodies.index(holder) + 1]
    assert flag.tns == swap.cond.tns
    assert flag.arg == Access(use_dense.tns, ())


@pytest.mark.parametrize("use_interpreter", (True, False), ids=("interpreter", "julia"))
@pytest.mark.parametrize("level", ("SparseList", "SparseByteMap"))
@pytest.mark.parametrize("dense_first", (True, False), ids=("dense_first", "sparse_first"))
def test_swapped_tensors_hold_the_values_of_one_format(
    use_interpreter, level, dense_first
):
    rng = np.random.default_rng(0)
    values = 2.0 ** rng.uniform(0, 12, size=(40, 300))
    # A tail of fewer than 1% of the entries outlives the others and dies off
    # slowly, so the last iterations write X sparse.
    values[3, :100] = 2.0 ** (12 + np.arange(100) / 5)
    A = finch.asarray(values)
    formats = (
        f"{DENSE} | {_sparse(level)}" if dense_first else f"{_sparse(level)} | {DENSE}"
    )

    expected = GlamExecutor(DECAY % DENSE, use_interpreter=use_interpreter)(
        {"A": [A]}
    )
    executor = GlamExecutor(DECAY % formats, use_interpreter=use_interpreter)
    result = executor({"A": [A]})

    assert np.array_equal(_from_julia(result), finch.to_numpy(expected))
    assert np.count_nonzero(_from_julia(result)) == 49


def _thresholds(function):
    """The density thresholds of the tests the loop of function runs."""
    wrapper = next(body for body in function.body.bodies if isinstance(body, While))
    return {
        body.arg.args[1].args[0].val
        for body in _named(wrapper.bodies[-2].bodies, "#X_use_dense")
    }


@pytest.mark.parametrize(
    "metadata, expected", (({}, 0.01), ({"format_swap_density": 0.25}, 0.25))
)
def test_the_density_threshold_is_given_or_one_percent(metadata, expected):
    executor = GlamExecutor(
        DECAY % f"{DENSE} | {_sparse('SparseList')}",
        metadata=metadata,
    )
    assert _thresholds(executor.core_program) == {expected}


@pytest.mark.parametrize("density", (0, -0.5, 1.5, True, "0.1"))
def test_invalid_density_thresholds_are_rejected(density):
    with pytest.raises(ValueError, match="format_swap_density"):
        GlamExecutor(
            DECAY % f"{DENSE} | {_sparse('SparseList')}",
            metadata={"format_swap_density": density},
        )


@pytest.mark.parametrize("density", (0.001, 0.5))
def test_swapped_tensors_hold_the_same_values_at_any_threshold(density):
    rng = np.random.default_rng(0)
    values = 2.0 ** rng.uniform(0, 12, size=(40, 300))
    values[3, :100] = 2.0 ** (12 + np.arange(100) / 5)
    A = finch.asarray(values)

    expected = GlamExecutor(DECAY % DENSE)({"A": [A]})
    result = GlamExecutor(
        DECAY % f"{DENSE} | {_sparse('SparseList')}",
        metadata={"format_swap_density": density},
    )({"A": [A]})
    assert np.array_equal(_from_julia(result), finch.to_numpy(expected))
