import math

import finch
import numpy as np
import pytest
from finch.algebra import ffuncs
from scipy.sparse.csgraph import shortest_path

from glam.executor import GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    Call,
    CustomConstructor,
    Einsum,
    IfElse,
    Index,
    Allocation,
    Literal,
    While,
)
from glam.ir.formats import fiber_ftype, scalar
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_analyze.fixpoint_analysis import FixpointAnalysisPass
from glam.passes.core_analyze.reusable_copies import ReusableCopiesAnalysisPass
from glam.passes.core_normalize.scalar_expr_hoisting import ScalarExprHoisting
from glam.passes.core_optimize.active_set import THRESHOLD, ActiveSetPass
from glam.passes.core_optimize.loop_invariant_code_motion import (
    LoopInvariantCodeMotion,
)
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import masked_write
from finch.compile import size

BELLMAN_FORD = """
function bellman_ford_standard(G, max_iter)
    D = Tensor(size(G, 0))
    D[0] = 0.0
    t[] = 0
    while t[] < max_iter[]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(Dense(Element(0.0))))
D: Tensor(Dense(Element(Inf)))
max_iter: Scalar(0)
t: Scalar(0)
"""

DENSE_INF = fiber_ftype(("Dense",), np.float64(math.inf))
VECTOR_INF = "Tensor(Dense(Element(Inf)))"
SCALAR = "Scalar(0)"


def _program(body: str, **formats: str) -> str:
    """A function of the matrix G and the scalars n and iters, whose body
    defines the counter t and the aliases of formats."""
    declarations = "".join(f"{name}: {fmt}\n" for name, fmt in formats.items())
    return (
        f"function f(G, n, iters)\n{body}\nend\n"
        "G: Tensor(Dense(Dense(Element(0.0))))\n"
        f"n: {SCALAR}\niters: {SCALAR}\nt: {SCALAR}\n"
        f"{declarations}"
    )


def _active_set(source: str, hoist: bool = True):
    """The hoisted function of source, its rewrite with active sets, and the
    formats of the aliases of the rewrite. hoist moves the creations of the
    rewrite out of loops."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats)
    function = ScalarExprHoisting().run(function, context)
    passes = (
        LoopAnalysisPass(),
        LoopDependenceAnalysisPass(),
        ReusableCopiesAnalysisPass(),
        FixpointAnalysisPass(),
        ActiveSetPass(),
    )
    if hoist:
        passes = (*passes, LoopInvariantCodeMotion())
    rewritten = run_pipeline(passes, function, context)
    return function, rewritten, context.formats


def _loop(function):
    return next(body for body in function.body.bodies if isinstance(body, While))


def _is_peeled(body):
    """Return whether body is the loop that runs a peeled iteration once."""
    return isinstance(body, While) and body.bodies[-1] == Break()


def _peeled(bodies):
    """Return the peeled iteration and the loop of the first peeled loop in bodies."""
    peeled = next(body for body in bodies if _is_peeled(body))
    *iteration, loop, _ = peeled.bodies
    assert isinstance(loop, While) and peeled.cond == loop.cond
    return tuple(iteration), loop


SPARSE_INF = fiber_ftype(("SparseByteMap",), np.float64(math.inf))


def _sizes(alias, ndim):
    return tuple(Call(Literal(size), (alias, Literal(k))) for k in range(ndim))


def test_active_set_masks_bellman_ford():
    function, rewritten, formats = _active_set(BELLMAN_FORD)
    original = _loop(function)
    peeled, loop = _peeled(rewritten.body.bodies)
    D_i = Access(Alias("D"), (Index("i"),))
    D_j = Access(Alias("D"), (Index("j"),))
    G_ij = Access(Alias("G"), (Index("i"), Index("j")))
    overwrite = Literal(ffuncs.overwrite)
    inf, zero = Literal(math.inf), Literal(0)

    # The peeled iteration copies D, creates its sparse active set with a
    # scalar extent, and sets its count of changed entries to Inf right before
    # the unchanged statement. D is the only loop-dependent argument, so no
    # leaf reads a dense active set, and none is created. The other aliases
    # of the rewrite are initialized after it, as their creations are moved
    # out of the loop.
    size_D = _sizes(Alias("D"), 1)
    initialize_prev, copy_before, extent, init_sparse, init_nnz, *rest = peeled
    prev = copy_before.tns
    assert prev.name.startswith("#D_prev")
    assert initialize_prev == Allocation(prev, size_D)
    assert formats[prev] == DENSE_INF
    assert copy_before == Einsum(overwrite, prev, (Index("i"),), D_i)
    assert extent == Einsum(overwrite, extent.tns, (), size_D[0])
    sparse = init_sparse.tns
    assert init_sparse == Allocation(sparse, (Access(extent.tns, ()),))
    assert formats[sparse] == SPARSE_INF
    nnz = init_nnz.tns
    assert init_nnz == Einsum(overwrite, nnz, (), Literal(math.inf))
    *statements, init_result, init_new, init_merged = rest
    assert tuple(statements) == original.bodies

    assert not any(isinstance(body, Allocation) for body in loop.bodies)
    flag, count, reflag, write, tree, copy_back, *_ = loop.bodies
    use_dense = flag.tns
    fraction = Call(Literal(ffuncs.truediv), (Access(nnz, ()), size_D[0]))
    assert flag == Einsum(
        overwrite, use_dense, (), Call(Literal(ffuncs.gt), (fraction, Literal(THRESHOLD)))
    )
    assert reflag == flag

    # The count is recounted after a dense iteration, and taken from the
    # entries the sparse active set stores after a sparse one.
    changed = Call(Literal(ffuncs.ne), (Access(prev, (Index("i"),)), D_i))
    assert count.cond == Access(use_dense, ())
    assert count.if_bodies == (
        Einsum(overwrite, nnz, (), Literal(0.0)),
        Einsum(Literal(ffuncs.add), nnz, (), changed),
    )
    stored, take_stored = count.else_bodies
    assert stored == CustomConstructor(stored.tns, Literal("stored"), (sparse,))
    assert take_stored == Einsum(overwrite, nnz, (), Access(stored.tns, ()))

    # The dense branch only copies D, and the sparse branch copies D only
    # where its active set marks a change.
    mask = Call(Literal(ffuncs.where), (changed, zero, inf))
    is_changed = Call(Literal(ffuncs.ne), (Access(sparse, (Index("i"),)), inf))
    masked_copy = Call(
        Literal(ffuncs.where), (is_changed, D_i, Access(prev, (Index("i"),)))
    )
    assert write == IfElse(
        Access(use_dense, ()),
        (Einsum(overwrite, prev, (Index("i"),), D_i),),
        (
            Einsum(overwrite, sparse, (Index("i"),), mask),
            Einsum(overwrite, prev, (Index("i"),), masked_copy),
        ),
    )
    assert masked_write(write.else_bodies[1]) is not None

    for initialize in (init_result, init_new, init_merged):
        assert initialize == Allocation(initialize.tns, size_D)
    assert formats[init_result.tns] == SPARSE_INF
    for initialize in (init_new, init_merged):
        assert formats[initialize.tns] == DENSE_INF

    # A dense D runs the statement unmasked into the merged alias, as it
    # reads D. A sparse D is swapped for its active set, as G is loop
    # invariant, and masks the update.
    assert tree.cond == Access(use_dense, ())
    merged = init_merged.tns
    assert merged.name.startswith("#D_merged")
    (unmasked,) = tree.if_bodies
    statement = next(body for body in original.bodies if body.tns == Alias("D"))
    assert unmasked == Einsum(statement.op, merged, statement.idxs, statement.arg)
    result = init_result.tns
    active_result, masked, merge = tree.else_bodies
    assert active_result == Einsum(
        Literal(ffuncs.min),
        result,
        (Index("j"),),
        Call(Literal(ffuncs.add), (Access(sparse, (Index("i"),)), G_ij)),
    )
    is_active = Call(Literal(ffuncs.ne), (Access(result, (Index("j"),)), inf))
    assert masked == Einsum(
        Literal(ffuncs.min),
        init_new.tns,
        (Index("j"),),
        Call(
            Literal(ffuncs.add),
            (Call(Literal(ffuncs.where), (is_active, zero, inf)), D_i, G_ij),
        ),
    )
    assert merge == Einsum(
        overwrite,
        merged,
        (Index("j"),),
        Call(
            Literal(ffuncs.where),
            (is_active, Access(init_new.tns, (Index("j"),)), D_j),
        ),
    )
    assert copy_back == Einsum(
        overwrite, Alias("D"), (Index("j"),), Access(merged, (Index("j"),))
    )


def test_active_set_masks_every_loop_dependent_operand():
    function, rewritten, formats = _active_set(
        """
        function f(n, iters)
            X = Tensor(n[])
            Y = Tensor(n[])
            Z[] = 0.0
            t[] = 0
            while t[] < iters[]
                Z[] += X[i] * Y[i]
                X[i] = min(X[i], 1.0)
                Y[i] = min(Y[i], 2.0)
                t[] = t[] + 1
            end
            return Z
        end

        X: Tensor(Dense(Element(1.0)))
        Y: Tensor(Dense(Element(2.0)))
        Z: Scalar(0.0)
        n: Scalar(0)
        iters: Scalar(0)
        t: Scalar(0)
        """,
    )

    peeled, loop = _peeled(rewritten.body.bodies)
    _, _, copy_x0, copy_y0, *_ = peeled
    assert [copy.arg for copy in (copy_x0, copy_y0)] == [
        Access(Alias("X"), (Index("i"),)),
        Access(Alias("Y"), (Index("i"),)),
    ]

    flag_x, _, _, write_x, flag_y, _, _, write_y, tree, *_ = loop.bodies
    copy_x, copy_y = write_x.if_bodies[1], write_y.if_bodies[1]
    assert copy_x.tns == copy_x0.tns and copy_y.tns == copy_y0.tns
    assert copy_x.arg == copy_x0.arg and copy_y.arg == copy_y0.arg
    # val2 = 1 marks an active entry of the +/* semiring and val1 = 0 the rest.
    write_dense_x, _ = write_x.if_bodies
    assert write_dense_x.arg.args[1:] == (Literal(1), Literal(0))

    # One leaf per choice of active set for X and Y. When both are dense the
    # statement runs unmasked, and otherwise through a sparse active result.
    dense_x, sparse_x = write_x.if_bodies[0].tns, write_x.else_bodies[0].tns
    dense_y, sparse_y = write_y.if_bodies[0].tns, write_y.else_bodies[0].tns
    assert tree.cond == Access(flag_x.tns, ())
    leaves = []
    for branch in (tree.if_bodies, tree.else_bodies):
        (inner,) = branch
        assert inner.cond == Access(flag_y.tns, ())
        leaves += [inner.if_bodies, inner.else_bodies]
    (unmasked,) = leaves[0]
    assert unmasked.op == Literal(ffuncs.add)
    assert unmasked.arg == Call(
        Literal(ffuncs.mul),
        (Access(Alias("X"), (Index("i"),)), Access(Alias("Y"), (Index("i"),))),
    )
    expected = [(dense_x, sparse_y), (sparse_x, dense_y), (sparse_x, sparse_y)]
    results = []
    for (active_result, *_), (active_x, active_y) in zip(leaves[1:], expected):
        assert active_result.op == Literal(ffuncs.add)
        assert active_result.arg == Call(
            Literal(ffuncs.mul),
            (Access(active_x, (Index("i"),)), Access(active_y, (Index("i"),))),
        )
        results.append(active_result.tns)
    assert results[0] == results[1] == results[2]
    assert formats[results[0]] == fiber_ftype(("SparseByteMap",), np.int64(0))


def test_active_set_masks_matrix_operands():
    function, rewritten, formats = _active_set(
        _program(
            """
            X = Tensor(size(G, 0), size(G, 1))
            Z = Tensor(n[])
            X[i, j] = G[i, j]
            t[] = 0
            while t[] < iters[]
                Z[i] += X[i, j] * G[i, j]
                X[i, j] = min(X[i, j], 1.0)
                t[] = t[] + 1
            end
            return Z
            """,
            X="Tensor(Dense(Dense(Element(0.0))))",
            Z="Tensor(Dense(Element(0.0)))",
        ),
    )
    peeled, loop = _peeled(rewritten.body.bodies)
    initialize, copy, _, _, init_sparse = peeled[:5]
    assert copy.idxs == (Index("i"), Index("j"))
    assert copy.arg == Access(Alias("X"), (Index("i"), Index("j")))
    assert initialize == Allocation(copy.tns, _sizes(Alias("X"), 2))
    assert formats[copy.tns] == fiber_ftype(("Dense", "Dense"), np.float64(0.0))
    assert formats[init_sparse.tns] == fiber_ftype(
        ("Dense", "SparseByteMap"), np.int64(0)
    )
    flag, _, _, write = loop.bodies[:4]
    # The fraction of changed entries is over every entry of X.
    fraction, _ = flag.arg.args
    assert fraction.args[1] == Call(Literal(ffuncs.mul), _sizes(Alias("X"), 2))
    assert write.else_bodies[0].tns == init_sparse.tns
    # X is the only loop-dependent argument, so it has no dense active set.
    (copy_in_loop,) = write.if_bodies
    assert copy_in_loop.tns == copy.tns and copy_in_loop.arg == copy.arg


def test_active_set_creates_aliases_above_the_statements_writing_them():
    _, rewritten, _ = _active_set(BELLMAN_FORD, hoist=False)
    _, loop = _peeled(rewritten.body.bodies)
    created = [body.tns for body in loop.bodies if isinstance(body, Allocation)]
    assert [alias.name.split("#")[1] for alias in created] == [
        "active_result_sparse",
        "D_new",
        "D_merged",
    ]
    # The creations come right before the branches which write them.
    allocations = [body for body in loop.bodies if isinstance(body, Allocation)]
    tree = loop.bodies[loop.bodies.index(allocations[-1]) + 1]
    assert isinstance(tree, IfElse)


def test_active_set_skips_non_semirings_and_statements_outside_loops():
    source = _program(
        """
        D = Tensor(n[])
        E = Tensor(n[])
        E[j] min= D[i] + G[i, j]
        t[] = 0
        while t[] < iters[]
            D[j] max= D[i] * G[i, j]
            t[] = t[] + 1
        end
        return D
        """,
        D=VECTOR_INF,
        E=VECTOR_INF,
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_skips_in_place_updates():
    source = _program(
        """
        D = Tensor(n[])
        E = Tensor(n[])
        t[] = 0
        while t[] < iters[]
            D[i] min= D[i] + E[i]
            t[] = t[] + 1
        end
        return D
        """,
        D=VECTOR_INF,
        E="Tensor(Dense(Element(1.0)))",
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_skips_statements_under_if_else():
    source = _program(
        """
        D = Tensor(n[])
        t[] = 0
        while t[] < iters[]
            if t[] > 0
                D[j] min= D[i] + G[i, j]
            end
            t[] = t[] + 1
        end
        return D
        """,
        D=VECTOR_INF,
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_peels_the_innermost_loop():
    function, rewritten, _ = _active_set(
        _program(
            """
            D = Tensor(n[])
            s[] = 0
            while s[] < iters[]
                t[] = 0
                while t[] < iters[]
                    D[j] min= D[i] + G[i, j]
                    t[] = t[] + 1
                end
                s[] = s[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            s=SCALAR,
        ),
    )

    assert not _is_peeled(_loop(rewritten))
    peeled, _ = _peeled(_loop(rewritten).bodies)
    # The creation of D_prev is moved out of the outer loop too.
    assert peeled[0].tns.name.startswith("#D_prev")
    assert not isinstance(peeled[0], Allocation)


BELLMAN_FORD_EARLY_EXIT = """
function bellman_ford_early_exit(G, n)
    D = Tensor(size(G, 0))
    D[0] = 0.0
    D_old = Tensor(size(G, 0))
    t[] = 0
    while t[] < n[] - 1
        D_old[i] = D[i]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
        changed[] = false
        changed[] or= D[i] != D_old[i]
        if not changed[]
            break
        end
    end
    return D
end

G: Tensor(Dense(Dense(Element(0.0))))
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
n: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
"""


def test_active_set_peels_loops_with_break_into_a_loop():
    function, rewritten, _ = _active_set(BELLMAN_FORD_EARLY_EXIT)

    # The peeled iteration runs in a loop that breaks after the original loop,
    # so its break skips the original loop.
    peeled, loop = _peeled(rewritten.body.bodies)
    assert loop.cond == _loop(function).cond
    assert any(isinstance(statement, Break) for statement in _statements(peeled))


def test_active_set_skips_loops_with_continue():
    source = _program(
        """
        D = Tensor(n[])
        t[] = 0
        while t[] < iters[]
            D[j] min= D[i] + G[i, j]
            t[] = t[] + 1
            if t[] > 1
                continue
            end
        end
        return D
        """,
        D=VECTOR_INF,
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_runs_active_set_bellman_ford_with_break(use_interpreter):
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_EARLY_EXIT, optimize="all", use_interpreter=use_interpreter
    )
    result = executor({"G": [finch.asarray(weights)], "n": [scalar(n)]})
    assert "active_result" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_runs_active_set_bellman_ford(use_interpreter):
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD, optimize="all", use_interpreter=use_interpreter
    )
    G = finch.asarray(weights)
    result = executor({"G": [G], "max_iter": [scalar(n)]})
    # The rewrite ran, since the lowered program reads the active result.
    assert "active_result" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_runs_active_set_bellman_ford_on_a_chain(use_interpreter):
    # One distance changes per iteration, under THRESHOLD of the vertices, so
    # the iterations after the first write the sparse active set.
    n = 300
    weights = np.full((n, n), np.inf)
    np.fill_diagonal(weights, 0.0)
    weights[np.arange(n - 1), np.arange(1, n)] = 1.0

    executor = GlamExecutor(
        BELLMAN_FORD, optimize="all", use_interpreter=use_interpreter
    )
    result = executor({"G": [finch.asarray(weights)], "max_iter": [scalar(n)]})
    np.testing.assert_allclose(finch.to_numpy(result), np.arange(n, dtype=float))


def _statements(bodies):
    for body in bodies:
        yield body
        match body:
            case While(_, loop_bodies):
                yield from _statements(loop_bodies)
            case IfElse(_, if_bodies, else_bodies):
                yield from _statements(if_bodies)
                yield from _statements(else_bodies)


def test_active_set_peeled_statements_are_distinct():
    _, rewritten, _ = _active_set(
        _program(
            """
            D = Tensor(n[])
            E = Tensor(n[])
            s[] = 0
            t[] = 0
            while s[] < iters[]
                E[j] min= E[i] + G[i, j]
                t[] = 0
                while t[] < iters[]
                    D[j] min= D[i] + G[i, j]
                    t[] = t[] + 1
                end
                s[] = s[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            E=VECTOR_INF,
            s=SCALAR,
        )
    )
    statements = list(_statements(rewritten.body.bodies))
    # Both loops are peeled, so the inner loop appears in the outer peel too.
    assert sum(_is_peeled(statement) for statement in statements) == 3
    assert len({id(statement) for statement in statements}) == len(statements)
