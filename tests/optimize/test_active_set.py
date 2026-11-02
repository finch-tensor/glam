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
    Einsum,
    FixpointLoop,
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
from glam.passes.core_optimize.active_set import ActiveSetPass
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

    # The peeled iteration copies D and creates its active set with a scalar
    # extent right before the unchanged statement. The other aliases of the
    # rewrite are initialized after it, as their creations are moved out of
    # the loop.
    size_D = _sizes(Alias("D"), 1)
    initialize_prev, copy_before, extent, init_active, *rest = peeled
    prev = copy_before.tns
    assert prev.name.startswith("#D_prev")
    assert initialize_prev == Allocation(prev, size_D)
    assert formats[prev] == DENSE_INF
    assert copy_before == Einsum(overwrite, prev, (Index("i"),), D_i)
    assert extent == Einsum(overwrite, extent.tns, (), size_D[0])
    active = init_active.tns
    assert init_active == Allocation(active, (Access(extent.tns, ()),))
    assert formats[active] == SPARSE_INF
    *statements, init_new, init_merged, init_result = rest
    assert tuple(statements) == original.bodies

    assert not any(isinstance(body, Allocation) for body in loop.bodies)
    write, copy, active_result, masked, merge, copy_back, *_ = loop.bodies

    # The active set marks the entries of D which changed, and D is copied
    # only where it marks a change.
    changed = Call(Literal(ffuncs.ne), (Access(prev, (Index("i"),)), D_i))
    assert write == Einsum(
        overwrite, active, (Index("i"),), Call(Literal(ffuncs.where), (changed, zero, inf))
    )
    is_changed = Call(Literal(ffuncs.ne), (Access(active, (Index("i"),)), inf))
    assert copy == Einsum(
        overwrite,
        prev,
        (Index("i"),),
        Call(Literal(ffuncs.where), (is_changed, D_i, Access(prev, (Index("i"),)))),
    )
    assert masked_write(copy) is not None

    for initialize in (init_result, init_new, init_merged):
        assert initialize == Allocation(initialize.tns, size_D)
    assert formats[init_result.tns] == SPARSE_INF
    for initialize in (init_new, init_merged):
        assert formats[initialize.tns] == DENSE_INF

    # D is swapped for its active set, as G is loop invariant, and the active
    # result masks the update.
    result, new, merged = init_result.tns, init_new.tns, init_merged.tns
    assert merged.name.startswith("#D_merged")
    assert active_result == Einsum(
        Literal(ffuncs.min),
        result,
        (Index("j"),),
        Call(Literal(ffuncs.add), (Access(active, (Index("i"),)), G_ij)),
    )
    is_active = Call(Literal(ffuncs.ne), (Access(result, (Index("j"),)), inf))
    assert masked == Einsum(
        Literal(ffuncs.min),
        new,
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
        Call(Literal(ffuncs.where), (is_active, Access(new, (Index("j"),)), D_j)),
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

    write_x, copy_x, write_y, copy_y, active_result, *_ = loop.bodies
    assert copy_x.tns == copy_x0.tns and copy_y.tns == copy_y0.tns
    # val2 = 1 marks an active entry of the +/* semiring and val1 = 0 the rest.
    assert write_x.arg.args[1:] == (Literal(1), Literal(0))

    # Both X and Y are swapped for their active sets in the active result.
    assert active_result.op == Literal(ffuncs.add)
    assert active_result.arg == Call(
        Literal(ffuncs.mul),
        (Access(write_x.tns, (Index("i"),)), Access(write_y.tns, (Index("i"),))),
    )
    for write in (write_x, write_y):
        assert formats[write.tns] == fiber_ftype(("SparseByteMap",), np.int64(0))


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
    initialize, copy, _, _, init_active = peeled[:5]
    assert copy.idxs == (Index("i"), Index("j"))
    assert copy.arg == Access(Alias("X"), (Index("i"), Index("j")))
    assert initialize == Allocation(copy.tns, _sizes(Alias("X"), 2))
    assert formats[copy.tns] == fiber_ftype(("Dense", "Dense"), np.float64(0.0))
    assert formats[init_active.tns] == fiber_ftype(
        ("Dense", "SparseByteMap"), np.int64(0)
    )
    write, copy_in_loop = loop.bodies[:2]
    assert write.tns == init_active.tns
    assert write.idxs == (Index("i"), Index("j"))
    assert copy_in_loop.tns == copy.tns


def test_active_set_creates_aliases_above_the_statements_writing_them():
    _, rewritten, _ = _active_set(BELLMAN_FORD, hoist=False)
    _, loop = _peeled(rewritten.body.bodies)
    allocations = [body for body in loop.bodies if isinstance(body, Allocation)]
    assert [body.tns.name.split("#")[1] for body in allocations] == [
        "D_new",
        "D_merged",
        "active_result",
    ]
    # The creations come right before the update which writes them.
    start = loop.bodies.index(allocations[0])
    assert loop.bodies[start : start + 3] == tuple(allocations)
    update = loop.bodies[start + 3]
    assert update.tns == allocations[-1].tns


def test_active_set_relaxes_fixpoint_updates_and_reuses_copies():
    function, rewritten, formats = _active_set(
        _program(
            """
            D = Tensor(n[])
            D_old = Tensor(n[])
            D_new = Tensor(n[])
            D[0] = 0.0
            t[] = 0
            while t[] < iters[]
                D_old[i] = D[i]
                D_new[j] min= D[i] + G[i, j]
                D[i] min= D_new[i]
                t[] = t[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            D_old=VECTOR_INF,
            D_new=VECTOR_INF,
        ),
    )
    _, loop = _peeled(rewritten.body.bodies)
    D_i = Access(Alias("D"), (Index("i"),))
    G_ij = Access(Alias("G"), (Index("i"), Index("j")))
    overwrite = Literal(ffuncs.overwrite)
    inf, zero = Literal(math.inf), Literal(0)

    # D_old holds the previous value of D, so its copy is dropped and the
    # masked copy of the active set writes it.
    write, copy, new, merged, copy_back, *_ = loop.bodies
    assert copy.tns == Alias("D_old")
    assert Einsum(overwrite, Alias("D_old"), (Index("i"),), D_i) not in loop.bodies

    # D only decreases, so the update reads no active result, and folds the
    # contributions of the changed entries of D into D_new.
    is_changed = Call(Literal(ffuncs.ne), (Access(write.tns, (Index("i"),)), inf))
    assert new == Einsum(
        Literal(ffuncs.min),
        new.tns,
        (Index("j"),),
        Call(
            Literal(ffuncs.add),
            (Call(Literal(ffuncs.where), (is_changed, zero, inf)), D_i, G_ij),
        ),
    )
    assert merged == Einsum(
        overwrite,
        merged.tns,
        (Index("j"),),
        Call(
            Literal(ffuncs.min),
            (Access(Alias("D_new"), (Index("j"),)), Access(new.tns, (Index("j"),))),
        ),
    )
    assert copy_back.tns == Alias("D_new")
    assert not any(alias.name.startswith("#active_result") for alias in formats)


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


BELLMAN_FORD_FIXPOINT = """
function bellman_ford_fixpoint(G)
    D = Tensor(size(G, 0))
    D[0] = 0.0
    fixpoint(D)
        D[j] min= D[i] + G[i, j]
    end
    return D
end

G: Tensor(Dense(Dense(Element(0.0))))
D: Tensor(Dense(Element(Inf)))
"""


def test_active_set_peels_fixpoint_loops_into_a_fixpoint_loop():
    _, rewritten, _ = _active_set(BELLMAN_FORD_FIXPOINT)

    # The peeled iteration runs in a fixpoint loop over the same tensors,
    # which breaks after the original loop.
    (peeled,) = [
        body for body in rewritten.body.bodies if isinstance(body, FixpointLoop)
    ]
    *_, loop, last = peeled.bodies
    assert last == Break()
    assert isinstance(loop, FixpointLoop)
    assert peeled.tnss == loop.tnss == (Alias("D"),)


@pytest.mark.parametrize("use_interpreter", (True, False))
def test_executor_runs_active_set_bellman_ford_fixpoint(use_interpreter):
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_FIXPOINT, optimize="all", use_interpreter=use_interpreter
    )
    result = executor({"G": [finch.asarray(weights)]})
    assert "active_result" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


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
    # One distance changes per iteration, so the active sets after the first
    # iteration store a single entry.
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
