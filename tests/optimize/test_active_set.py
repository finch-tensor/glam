import math

import finch
import numpy as np
from finch.algebra import ffuncs
from scipy.sparse.csgraph import shortest_path

from glam.executor import GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.glam_nodes import Access, Alias, Call, Einsum, Index, Literal, While
from glam.ir.glam_op import full
from glam.passes.core_analyze.fill_analysis import (
    DYNAMIC,
    StaticFillAnalysisPass,
    compute_fills,
)
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_analyze.shape_analysis import ShapeAnalysisPass, compute_shapes
from glam.passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from glam.passes.core_optimize.active_set import ActiveSetPass
from glam.passes.passes import PassContext, run_pipeline

BELLMAN_FORD = """
function bellman_ford_standard(G, n, max_iter, source)
    D[i] = full(n[], Inf)
    D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
    t[] = 0
    while t[] < max_iter[]
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end
"""


def _bellman_ford_args(source=None):
    return (
        finch.asarray(np.zeros((3, 3))),
        finch.Scalar(3),
        finch.ConstantScalar(3),
        source if source is not None else finch.ConstantScalar(0),
    )


def _hoisted(source: str):
    return EagerExprHoisting().run(GlamParser().parse_glam(source), PassContext())


def _active_set(source: str, args):
    function = _hoisted(source)
    context = PassContext()
    context.set_runtime_args(args)
    return function, run_pipeline(
        (
            LoopAnalysisPass(),
            LoopDependenceAnalysisPass(),
            ShapeAnalysisPass(),
            StaticFillAnalysisPass(),
            ActiveSetPass(),
        ),
        function,
        context,
    )


def _loop(function):
    return next(body for body in function.body.bodies if isinstance(body, While))


def test_shapes_and_fills_of_bellman_ford():
    function = _hoisted(BELLMAN_FORD)
    shape_info = compute_shapes(function)
    fill_info = compute_fills(function, _bellman_ford_args())

    assert shape_info.get_shape(Alias("D")) == (Access(Alias("n"), ()),)
    assert fill_info.get_fill(Alias("D")) == math.inf
    # Arguments have runtime sizes, so their shapes stay unknown.
    assert shape_info.get_shape(Alias("G")) is None


def test_dynamic_argument_fill_leaves_bellman_ford_unchanged():
    # A Scalar's fill is its runtime value, so the fill of D is not static.
    args = _bellman_ford_args(source=finch.Scalar(0))
    function = _hoisted(BELLMAN_FORD)
    assert compute_fills(function, args).get_fill(Alias("D")) is DYNAMIC

    function, rewritten = _active_set(BELLMAN_FORD, args)
    assert rewritten is function


def test_active_set_masks_bellman_ford():
    function, rewritten = _active_set(BELLMAN_FORD, _bellman_ford_args())

    *_, prev_init, loop, _ = rewritten.body.bodies
    D_i = Access(Alias("D"), (Index("i"),))
    D_j = Access(Alias("D"), (Index("j"),))
    G_ij = Access(Alias("G"), (Index("i"), Index("j")))

    prev = prev_init.tns
    assert prev_init == Einsum(
        Literal(ffuncs.overwrite),
        prev,
        (Index("i"),),
        Call(Literal(full), (Access(Alias("n"), ()), Literal(math.inf))),
    )

    active, copy, active_result, masked, merge, *_ = loop.bodies
    inf, zero = Literal(math.inf), Literal(0)
    assert active.idxs == (Index("i"),)
    assert active.arg == Call(
        Literal(ffuncs.where),
        (Call(Literal(ffuncs.ne), (Access(prev, (Index("i"),)), D_i)), zero, inf),
    )
    assert copy.tns == prev and copy.arg == D_i

    # G is loop invariant, so only D is swapped for its active set.
    A_i = Access(active.tns, (Index("i"),))
    assert active_result.op == Literal(ffuncs.min)
    assert active_result.idxs == (Index("j"),)
    assert active_result.arg == Call(Literal(ffuncs.add), (A_i, G_ij))

    R_j = Access(active_result.tns, (Index("j"),))
    is_active = Call(Literal(ffuncs.ne), (R_j, inf))
    assert masked.op == Literal(ffuncs.min)
    assert masked.arg == Call(
        Literal(ffuncs.add),
        (Call(Literal(ffuncs.where), (is_active, zero, inf)), D_i, G_ij),
    )
    assert merge == Einsum(
        Literal(ffuncs.overwrite),
        Alias("D"),
        (Index("j"),),
        Call(
            Literal(ffuncs.where),
            (is_active, Access(masked.tns, (Index("j"),)), D_j),
        ),
    )


def test_active_set_masks_every_loop_dependent_operand():
    function, rewritten = _active_set(
        """
        function f(n, iters)
            X[i] = full(n[], 1.0)
            Y[i] = full(n[], 2.0)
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
        """,
        (finch.Scalar(3), finch.ConstantScalar(2)),
    )

    loop = _loop(rewritten)
    prev_inits = rewritten.body.bodies[-4:-2]
    assert [init.arg.args[1] for init in prev_inits] == [Literal(1.0), Literal(2.0)]

    active_x, copy_x, active_y, copy_y, active_result, _, _, *_ = loop.bodies
    assert active_result.op == Literal(ffuncs.add)
    assert active_result.arg == Call(
        Literal(ffuncs.mul),
        (
            Access(active_x.tns, (Index("i"),)),
            Access(active_y.tns, (Index("i"),)),
        ),
    )
    assert copy_x.tns == prev_inits[0].tns and copy_y.tns == prev_inits[1].tns
    # val2 = 1 marks an active entry of the +/* semiring and val1 = 0 the rest.
    assert active_x.arg.args[1:] == (Literal(1), Literal(0))


def test_active_set_skips_non_semirings_and_statements_outside_loops():
    source = """
    function f(G, n, iters)
        D[i] = full(n[], Inf)
        E[j] min= D[i] + G[i, j]
        t[] = 0
        while t[] < iters[]
            D[j] max= D[i] * G[i, j]
            t[] = t[] + 1
        end
        return D
    end
    """
    function, rewritten = _active_set(
        source,
        (finch.asarray(np.zeros((3, 3))), finch.Scalar(3), finch.ConstantScalar(2)),
    )
    assert rewritten is function


def test_active_set_initializes_copies_before_the_innermost_loop():
    function, rewritten = _active_set(
        """
        function f(G, n, iters)
            D[i] = full(n[], Inf)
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
        end
        """,
        (finch.asarray(np.zeros((3, 3))), finch.Scalar(3), finch.ConstantScalar(2)),
    )

    outer = _loop(rewritten)
    assert not any(
        isinstance(body, Einsum) and body.tns.name.startswith("#D_prev")
        for body in rewritten.body.bodies
    )
    inner_index = next(
        index for index, body in enumerate(outer.bodies) if isinstance(body, While)
    )
    prev_init = outer.bodies[inner_index - 1]
    assert prev_init.tns.name.startswith("#D_prev")
    assert prev_init.arg.op == Literal(full)


def test_executor_runs_active_set_bellman_ford():
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(BELLMAN_FORD, optimize=True)
    G = finch.asarray(weights)
    for source in (0, 5):
        result = executor(
            G, finch.Scalar(n), finch.ConstantScalar(n), finch.ConstantScalar(source)
        )
        # The rewrite ran, since the lowered program reads the active result.
        assert "active_result" in str(executor.program)
        expected = shortest_path(
            np.where(np.isinf(weights), 0.0, weights), indices=source
        )
        np.testing.assert_allclose(finch.to_numpy(result), expected)
