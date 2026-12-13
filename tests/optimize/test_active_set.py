import math

import finch
import numpy as np
import pytest
import scipy.sparse as sp
from finch.algebra import ffuncs
from scipy.sparse.csgraph import shortest_path

from glam.executor import GlamExecutor
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    PointwiseCall,
    Einsum,
    FixpointLoop,
    IfElse,
    FunctionCall,
    Index,
    Literal,
    SIZE,
    While,
)
from glam.ir.formats import fiber_ftype, scalar
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from glam.passes.core_normalize.lower_fixpoint_loops import LowerFixpointLoops
from glam.passes.core_normalize.scalar_expr_hoisting import ScalarExprHoisting
from glam.passes.core_optimize.active_set import ActiveSetPass
from glam.passes.core_optimize.loop_invariant_code_motion import (
    LoopInvariantCodeMotion,
)
from glam.passes.passes import GlamPassContext, run_pipeline
from glam.passes.utils import nested_statements

BELLMAN_FORD = """
function bellman_ford_standard(G, max_iter)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D[0] = 0.0
    t[] = 0
    while (t[] < max_iter[])
        D[j] min= D[i] + G[i, j]
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
D: Tensor(Dense(Element(Inf)))
max_iter: Scalar(0)
t: Scalar(0)
nG0: Scalar(0)
"""

# Bellman-Ford whose relaxation D_new is only folded into D, which the pass
# masks.
BELLMAN_FORD_FOLDED = """
function bellman_ford_folded(G, max_iter)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D_new = Tensor(nG0)
    D[0] = 0.0
    t[] = 0
    while (t[] < max_iter[])
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
        t[] = t[] + 1
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
max_iter: Scalar(0)
t: Scalar(0)
nG0: Scalar(0)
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
        "G: Tensor(Dense(Dense(Element(Inf))))\n"
        f"n: {SCALAR}\niters: {SCALAR}\nt: {SCALAR}\n"
        f"{declarations}"
    )


def _active_set(source: str, hoist: bool = True, metadata=None, lower: bool = False):
    """The hoisted function of source, its rewrite with active sets, and the
    formats of the aliases of the rewrite. hoist moves the creations of the
    rewrite out of loops, and lower first lowers fixpoint loops to the while
    loops the pass rewrites, as in the executor."""
    function, formats = GlamParser().parse_glam(source)
    context = GlamPassContext(function, formats, metadata=metadata or {})
    function = ScalarExprHoisting().run(function, context)
    passes = (
        LoopAnalysisPass(),
        LoopDependenceAnalysisPass(),
        ActiveSetPass(),
    )
    if lower:
        passes = (LowerFixpointLoops(), *passes)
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
SPARSE_BOOL = fiber_ftype(("SparseByteMap",), np.False_)


def _is_size(statement):
    return isinstance(statement, FunctionCall) and statement.name == Literal(SIZE)


def _sizes(bodies):
    """The tensor and axis each size of bodies, nested ones included, binds,
    by the scalar it binds."""
    return {
        statement.tns: (statement.args[0], statement.args[1].val)
        for statement in nested_statements(bodies)
        if _is_size(statement)
    }


def _without_sizes(bodies):
    return [statement for statement in bodies if not _is_size(statement)]


def _shape(create, sizes):
    """The tensor and axis whose size each extent of create reads."""
    assert create.is_allocation
    return tuple(sizes[arg] for arg in create.args)


def _like(alias, ndim):
    """The shape of a tensor created like alias, which has ndim axes."""
    return tuple((alias, k) for k in range(ndim))


def test_active_set_masks_bellman_ford():
    function, rewritten, formats = _active_set(BELLMAN_FORD_FOLDED)
    original = _loop(function)
    peeled, loop = _peeled(rewritten.body.bodies)
    D_i = Access(Alias("D"), (Index("i"),))
    G_ij = Access(Alias("G"), (Index("i"), Index("j")))
    overwrite = Literal(ffuncs.overwrite)
    inf, zero = Literal(math.inf), Literal(0)

    # The peeled iteration copies D and creates its active set with a scalar
    # extent right before the unchanged statements.
    sizes = _sizes(rewritten.body.bodies)
    shape_D = _like(Alias("D"), 1)
    initialize_prev, copy_before, init_active, *statements = _without_sizes(peeled)
    prev = copy_before.tns
    assert prev.name.startswith("#D_prev")
    assert initialize_prev.tns == prev and _shape(initialize_prev, sizes) == shape_D
    assert formats[prev] == DENSE_INF
    assert copy_before == Einsum(overwrite, prev, (Index("i"),), D_i)
    active = init_active.tns
    assert active.name.startswith("#active#")
    assert _shape(init_active, sizes) == shape_D
    assert formats[active] == SPARSE_BOOL
    assert tuple(statements) == original.bodies

    assert not any(isinstance(body, FunctionCall) for body in loop.bodies)
    write, copy, masked, *rest = loop.bodies
    assert tuple(rest) == original.bodies[1:]

    # The active set marks the entries of D which changed, after which D is
    # copied to D_prev.
    active_i = Access(active, (Index("i"),))
    assert write == Einsum(
        overwrite,
        active,
        (Index("i"),),
        PointwiseCall(Literal(ffuncs.ne), (Access(prev, (Index("i"),)), D_i)),
    )
    assert copy == Einsum(overwrite, prev, (Index("i"),), D_i)

    # D_new is only folded into D, which already holds the contributions of
    # the unchanged entries of D, so the relaxation only reads the changed
    # ones, and D_new takes byte map levels.
    assert masked == Einsum(
        Literal(ffuncs.min),
        Alias("D_new"),
        (Index("j"),),
        PointwiseCall(
            Literal(ffuncs.add),
            (PointwiseCall(Literal(ffuncs.where), (active_i, zero, inf)), D_i, G_ij),
        ),
    )
    assert formats[Alias("D_new")] == SPARSE_INF


def test_active_set_skips_operands_whose_fill_does_not_annihilate():
    # G holds 0.0 where it stores nothing, which does not annihilate +, so a
    # change of D reaches every entry of the output.
    source = BELLMAN_FORD.replace(
        "G: Tensor(Dense(Dense(Element(Inf))))", "G: Tensor(Dense(Dense(Element(0.0))))"
    )
    function, rewritten, _ = _active_set(source)
    assert rewritten is function


def test_active_set_masks_every_loop_dependent_operand():
    function, rewritten, formats = _active_set(
        """
        function f(n, iters)
            X = Tensor(n)
            Y = Tensor(n)
            Z[] = Inf
            t[] = 0
            while (t[] < iters[])
                Z_new[] min= X[i] + Y[i]
                Z[] min= Z_new[]
                X[i] = min(X[i], 1.0)
                Y[i] = min(Y[i], 2.0)
                t[] = t[] + 1
            end
            return Z
        end

        X: Tensor(Dense(Element(1.0)))
        Y: Tensor(Dense(Element(2.0)))
        Z: Scalar(Inf)
        Z_new: Scalar(Inf)
        n: Scalar(0)
        iters: Scalar(0)
        t: Scalar(0)
        """,
    )

    peeled, loop = _peeled(rewritten.body.bodies)
    _, _, copy_x0, copy_y0, *_ = _without_sizes(peeled)
    assert [copy.arg for copy in (copy_x0, copy_y0)] == [
        Access(Alias("X"), (Index("i"),)),
        Access(Alias("Y"), (Index("i"),)),
    ]

    write_x, copy_x, write_y, copy_y, masked, *_ = loop.bodies
    assert copy_x.tns == copy_x0.tns and copy_y.tns == copy_y0.tns
    for write in (write_x, write_y):
        assert formats[write.tns] == SPARSE_BOOL

    # The update reads an entry when either X or Y changed there. val2 = 0
    # marks it in the min/+ semiring, and val1 = Inf the rest.
    assert masked.arg.args[0] == PointwiseCall(
        Literal(ffuncs.where),
        (
            PointwiseCall(
                Literal(ffuncs.logical_or),
                (Access(write_x.tns, (Index("i"),)), Access(write_y.tns, (Index("i"),))),
            ),
            Literal(0),
            Literal(math.inf),
        ),
    )


def test_active_set_masks_matrix_operands():
    function, rewritten, formats = _active_set(
        _program(
            """
            nG0 = size(G, 0)
            nG1 = size(G, 1)
            X = Tensor(nG0, nG1)
            nG0 = size(G, 0)
            nG1 = size(G, 1)
            W = Tensor(nG0, nG1)
            Z = Tensor(n)
            Z_new = Tensor(n)
            X[i, j] = G[i, j]
            W[i, j] = G[i, j]
            t[] = 0
            while (t[] < iters[])
                Z_new[i] min= X[i, j] + W[i, j]
                Z[i] min= Z_new[i]
                X[i, j] = min(X[i, j], 1.0)
                t[] = t[] + 1
            end
            return Z
            """,
            X="Tensor(Dense(Dense(Element(0.0))))",
            W="Tensor(Dense(Dense(Element(0.0))))",
            Z=VECTOR_INF,
            Z_new=VECTOR_INF,
        ),
    )
    peeled, loop = _peeled(rewritten.body.bodies)
    initialize, copy, init_active = _without_sizes(peeled)[:3]
    assert copy.idxs == (Index("i"), Index("j"))
    assert copy.arg == Access(Alias("X"), (Index("i"), Index("j")))
    assert initialize.tns == copy.tns
    assert _shape(initialize, _sizes(rewritten.body.bodies)) == _like(Alias("X"), 2)
    assert formats[copy.tns] == fiber_ftype(("Dense", "Dense"), np.float64(0.0))
    assert formats[init_active.tns] == fiber_ftype(
        ("Dense", "SparseByteMap"), np.False_
    )
    write, copy_in_loop, masked = loop.bodies[:3]
    assert write.tns == init_active.tns
    assert write.idxs == (Index("i"), Index("j"))
    assert copy_in_loop.tns == copy.tns
    # W is loop invariant, so it takes no active set, and the active set of X
    # alone masks the update.
    ij = (Index("i"), Index("j"))
    assert [alias for alias in formats if alias.name.startswith("#active#")] == [
        init_active.tns
    ]
    assert masked.arg == PointwiseCall(
        Literal(ffuncs.add),
        (
            PointwiseCall(
                Literal(ffuncs.where),
                (Access(init_active.tns, ij), Literal(0), Literal(math.inf)),
            ),
            Access(Alias("X"), ij),
            Access(Alias("W"), ij),
        ),
    )


def test_active_set_of_a_cube_is_dense_but_for_its_last_level():
    _, rewritten, formats = _active_set(
        """
        function f(C, iters)
            nC0 = size(C, 0)
            nC1 = size(C, 1)
            nC2 = size(C, 2)
            X = Tensor(nC0, nC1, nC2)
            Z = Tensor(nC0)
            Z_new = Tensor(nC0)
            X[b, i, j] = C[b, i, j]
            t[] = 0
            while (t[] < iters[])
                Z_new[b] min= X[b, i, j] + C[b, i, j]
                Z[b] min= Z_new[b]
                X[b, i, j] = min(X[b, i, j], 1.0)
                t[] = t[] + 1
            end
            return Z
        end

        C: Tensor(Dense(Dense(Dense(Element(0.0)))))
        X: Tensor(Dense(Dense(Dense(Element(0.0)))))
        Z: Tensor(Dense(Element(Inf)))
        Z_new: Tensor(Dense(Element(Inf)))
        iters: Scalar(0)
        t: Scalar(0)
        nC0: Scalar(0)
        nC1: Scalar(0)
        nC2: Scalar(0)
        """
    )
    peeled, _ = _peeled(rewritten.body.bodies)
    (active,) = [
        statement.tns
        for statement in peeled
        if isinstance(statement, FunctionCall)
        and statement.is_allocation
        and statement.tns.name.startswith("#active#")
    ]
    assert formats[active] == fiber_ftype(
        ("Dense", "Dense", "SparseByteMap"), np.False_
    )


def test_active_set_creates_aliases_above_the_statements_writing_them():
    _, rewritten, _ = _active_set(BELLMAN_FORD_FOLDED, hoist=False)
    peeled, loop = _peeled(rewritten.body.bodies)
    peeled = _without_sizes(peeled)
    allocations = [
        body
        for body in peeled
        if isinstance(body, FunctionCall) and body.is_allocation
    ]
    assert [body.tns.name.split("#")[1] for body in allocations] == [
        "D_prev",
        "active",
    ]
    # The creations come right before the statements which first write them:
    # the copy of D to D_prev, and the masked update after the peeled
    # iteration for the active set, which the loop then writes first. The
    # loop creates nothing.
    start = peeled.index(allocations[0])
    assert peeled[start + 1].tns == allocations[0].tns
    assert peeled[start + 2] == allocations[1]
    assert not any(isinstance(body, FunctionCall) for body in loop.bodies)
    assert loop.bodies[0].tns == allocations[1].tns


def _fold_program(fold: str, extra: str = "", returned: str = "D") -> str:
    """A Bellman-Ford loop whose relaxation D_new is folded into D by fold,
    after which extra runs."""
    return _program(
        f"""
        D = Tensor(n)
        D_old = Tensor(n)
        D_new = Tensor(n)
        D[0] = 0.0
        changed[] = false
        t[] = 0
        while (t[] < iters[])
            D_old[i] = D[i]
            D_new[j] min= D[i] + G[i, j]
            {fold}
            {extra}
            t[] = t[] + 1
        end
        return {returned}
        """,
        D=VECTOR_INF,
        D_old=VECTOR_INF,
        D_new=VECTOR_INF,
        changed="Scalar(false)",
    )


@pytest.mark.parametrize("fold", ("D[i] min= D_new[i]", "D[i] = min(D_new[i], D[i])"))
def test_active_set_masks_the_input_of_folded_reductions(fold):
    function, rewritten, formats = _active_set(_fold_program(fold))
    original = _loop(function)
    peeled, loop = _peeled(rewritten.body.bodies)
    D_i = Access(Alias("D"), (Index("i"),))
    G_ij = Access(Alias("G"), (Index("i"), Index("j")))
    overwrite = Literal(ffuncs.overwrite)
    inf, zero = Literal(math.inf), Literal(0)

    # The copy to D_old is left as is: the pass copies D to a D_prev of its
    # own, which CopyPropagation and MaskCopies later narrow.
    copy_old, write, copy, update, folded, *rest = loop.bodies
    assert copy_old == original.bodies[0]
    prev = copy.tns
    assert prev.name.startswith("#D_prev")
    assert copy == Einsum(overwrite, prev, (Index("i"),), D_i)
    assert Einsum(overwrite, prev, (Index("i"),), D_i) in peeled

    # The active set marks the changed entries of D.
    changed = PointwiseCall(Literal(ffuncs.ne), (Access(prev, (Index("i"),)), D_i))
    assert write.arg == changed
    assert formats[write.tns] == SPARSE_BOOL

    # D_new is only folded into D, which already holds the contributions of
    # the unchanged entries of D, so D_new only reads the changed ones and
    # the fold is left as is.
    is_changed = PointwiseCall(
        Literal(ffuncs.where), (Access(write.tns, (Index("i"),)), zero, inf)
    )
    assert update == Einsum(
        Literal(ffuncs.min),
        Alias("D_new"),
        (Index("j"),),
        PointwiseCall(Literal(ffuncs.add), (is_changed, D_i, G_ij)),
    )
    assert formats[Alias("D_new")] == SPARSE_INF
    assert folded == original.bodies[2]
    assert tuple(rest) == original.bodies[3:]


@pytest.mark.parametrize("exit", ("return D", "break"))
def test_active_set_masks_the_input_despite_writes_before_an_exit(exit):
    # D is reset only right before the loop is left, so the loop never runs
    # the masked update after it.
    _, _, formats = _active_set(
        _fold_program(
            "D[i] min= D_new[i]",
            f"""if (t[] > iters[])
                D[i] = -1.0
                {exit}
            end""",
        )
    )
    assert any(alias.name.startswith("#active#") for alias in formats)


@pytest.mark.parametrize(
    "fold, extra, returned",
    (
        # D_new is read after the loop.
        ("D[i] min= D_new[i]", "", "D_new"),
        # D_new is read by a statement other than the fold.
        ("D[i] min= D_new[i]", "changed[] or= D_new[i] != D[i]", "D"),
        # D is written by a statement other than a fold.
        ("D[i] min= D_new[i]", "D[0] = 0.0", "D"),
        # D_new is not folded into D.
        ("D[i] = D_new[i]", "", "D"),
    ),
)
def test_active_set_needs_a_fold_to_mask_the_input(fold, extra, returned):
    function, rewritten, _ = _active_set(_fold_program(fold, extra, returned))
    assert rewritten is function


def test_active_set_masks_the_input_of_idempotent_folds_only():
    function, rewritten, _ = _active_set(
        _program(
            """
            X = Tensor(n)
            Z = Tensor(n)
            Z_new = Tensor(n)
            nG0 = size(G, 0)
            nG1 = size(G, 1)
            W = Tensor(nG0, nG1)
            W[i, j] = G[i, j]
            t[] = 0
            while (t[] < iters[])
                Z_new[j] += X[i] * W[i, j]
                Z[j] += Z_new[j]
                X[i] = min(X[i], 1.0)
                t[] = t[] + 1
            end
            return Z
            """,
            X="Tensor(Dense(Element(0.0)))",
            Z="Tensor(Dense(Element(0.0)))",
            Z_new="Tensor(Dense(Element(0.0)))",
            W="Tensor(Dense(Dense(Element(0.0))))",
        )
    )
    # + is not idempotent, so the contributions of unchanged entries cannot
    # be left out of Z_new.
    assert rewritten is function


def test_active_set_masks_the_input_of_folds_with_several_loop_dependent_arguments():
    _, rewritten, formats = _active_set(
        _program(
            """
            X = Tensor(n)
            Y = Tensor(n)
            Z = Tensor(n)
            Z_new = Tensor(n)
            t[] = 0
            while (t[] < iters[])
                Z_new[j] min= X[i] + Y[j]
                Z[j] min= Z_new[j]
                X[i] min= Y[i]
                Y[i] min= X[i]
                t[] = t[] + 1
            end
            return Z
            """,
            X=VECTOR_INF,
            Y=VECTOR_INF,
            Z=VECTOR_INF,
            Z_new=VECTOR_INF,
        )
    )
    # Z_new reads an entry where either X or Y changed.
    _, loop = _peeled(rewritten.body.bodies)
    write_x, _, write_y, _, masked, *_ = loop.bodies
    assert masked.tns == Alias("Z_new")
    assert masked.arg.args[0] == PointwiseCall(
        Literal(ffuncs.where),
        (
            PointwiseCall(
                Literal(ffuncs.logical_or),
                (Access(write_x.tns, (Index("i"),)), Access(write_y.tns, (Index("j"),))),
            ),
            Literal(0),
            Literal(math.inf),
        ),
    )
    for write in (write_x, write_y):
        assert formats[write.tns] == SPARSE_BOOL


def test_active_set_skips_non_semirings_and_statements_outside_loops():
    source = _program(
        """
        D = Tensor(n)
        E = Tensor(n)
        E[j] min= D[i] + G[i, j]
        t[] = 0
        while (t[] < iters[])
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
        D = Tensor(n)
        E = Tensor(n)
        t[] = 0
        while (t[] < iters[])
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
        D = Tensor(n)
        t[] = 0
        while (t[] < iters[])
            if (t[] > 0)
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
            D = Tensor(n)
            D_new = Tensor(n)
            s[] = 0
            while (s[] < iters[])
                t[] = 0
                while (t[] < iters[])
                    D_new[j] min= D[i] + G[i, j]
                    D[i] min= D_new[i]
                    t[] = t[] + 1
                end
                s[] = s[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            D_new=VECTOR_INF,
            s=SCALAR,
        ),
    )

    assert not _is_peeled(_loop(rewritten))
    peeled, _ = _peeled(_loop(rewritten).bodies)
    # The creation of D_prev is moved out of the outer loop too.
    assert peeled[0].tns.name.startswith("#D_prev")
    assert not isinstance(peeled[0], FunctionCall)


BELLMAN_FORD_EARLY_EXIT = """
function bellman_ford_early_exit(G, n)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D[0] = 0.0
    D_old = Tensor(nG0)
    D_new = Tensor(nG0)
    t[] = 0
    while (t[] < n[] - 1)
        D_old[i] = D[i]
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
        t[] = t[] + 1
        changed[] = false
        changed[] or= D[i] != D_old[i]
        if (not changed[])
            break
        end
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
D: Tensor(Dense(Element(Inf)))
D_old: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
n: Scalar(0)
t: Scalar(0)
changed: Scalar(false)
nG0: Scalar(0)
"""


def test_active_set_peels_loops_with_break_into_a_loop():
    function, rewritten, _ = _active_set(BELLMAN_FORD_EARLY_EXIT)

    # The peeled iteration runs in a loop that breaks after the original loop,
    # so its break skips the original loop.
    peeled, loop = _peeled(rewritten.body.bodies)
    assert loop.cond == _loop(function).cond
    assert any(isinstance(statement, Break) for statement in _statements(peeled))


def test_active_set_peels_lowered_fixpoint_loops():
    _, rewritten, _ = _active_set(BELLMAN_FORD_FOLD, lower=True)

    # The fixpoint loop is lowered to a while loop before the pass, which
    # peels it like any other while loop.
    assert not any(
        isinstance(statement, FixpointLoop)
        for statement in _statements(rewritten.body.bodies)
    )
    peeled, loop = _peeled(rewritten.body.bodies)
    assert any(
        isinstance(statement, Einsum) and statement.tns.name.startswith("#active#")
        for statement in loop.bodies
    )


def _dense_inf(weights):
    """A Dense(Dense(Element(Inf))) matrix of weights."""
    return fiber_ftype(("Dense", "Dense"), np.float64(math.inf)).from_numpy(weights)


def test_executor_runs_active_set_bellman_ford_fixpoint():
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_FOLD, optimize="all"
    )
    result = executor({"G": [_dense_inf(weights)]})
    assert "#active#" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


BELLMAN_FORD_FOLD = """
function bellman_ford_fold(G)
    nG0 = size(G, 0)
    D = Tensor(nG0)
    D_new = Tensor(nG0)
    D[0] = 0.0
    fixpoint(D)
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
    end
    return D
end

G: Tensor(Dense(Dense(Element(Inf))))
D: Tensor(Dense(Element(Inf)))
D_new: Tensor(Dense(Element(Inf)))
nG0: Scalar(0)
"""


def test_executor_runs_active_set_bellman_ford_fold():
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf

    executor = GlamExecutor(
        BELLMAN_FORD_FOLD, optimize="active-set"
    )
    result = executor({"G": [_dense_inf(weights)]})
    assert "active_result" not in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


@pytest.mark.parametrize("delta", (2.0, 100.0), ids=("split", "unsplit"))
def test_executor_runs_active_set_on_delta_step_buckets(delta):
    rng = np.random.default_rng(0)
    n = 30
    weights = rng.uniform(0.1, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.8] = np.inf

    executor = GlamExecutor(
        BELLMAN_FORD_FOLD,
        optimize="delta-step,active-set",
        metadata={"delta_stepping_delta": delta},
    )
    result = executor({"G": [_dense_inf(weights)]})
    # Every relaxation of a bucket takes the changed entries of the bucket,
    # with no active result.
    program = str(executor.core_program)
    assert "#D_bucket" in program
    assert "active_result" not in program and "nonfill" not in program
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


def test_executor_runs_active_set_bellman_ford_with_break():
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_EARLY_EXIT, optimize="all"
    )
    result = executor({"G": [_dense_inf(weights)], "n": [scalar(n)]})
    assert "#active#" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


def test_executor_runs_active_set_bellman_ford():
    rng = np.random.default_rng(0)
    n = 12
    weights = rng.uniform(1.0, 5.0, (n, n))
    weights[rng.random((n, n)) < 0.7] = np.inf
    np.fill_diagonal(weights, 0.0)

    executor = GlamExecutor(
        BELLMAN_FORD_FOLDED, optimize="all"
    )
    G = _dense_inf(weights)
    result = executor({"G": [G], "max_iter": [scalar(n)]})
    # The rewrite ran, since the lowered program reads an active set.
    assert "#active#" in str(executor.core_program)
    expected = shortest_path(np.where(np.isinf(weights), 0.0, weights), indices=0)
    np.testing.assert_allclose(finch.to_numpy(result), expected)


def test_executor_runs_active_set_bellman_ford_on_a_chain():
    # One distance changes per iteration, so the active sets after the first
    # iteration store a single entry.
    n = 300
    weights = np.full((n, n), np.inf)
    np.fill_diagonal(weights, 0.0)
    weights[np.arange(n - 1), np.arange(1, n)] = 1.0

    executor = GlamExecutor(
        BELLMAN_FORD, optimize="all"
    )
    result = executor({"G": [_dense_inf(weights)], "max_iter": [scalar(n)]})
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
            D = Tensor(n)
            D_new = Tensor(n)
            E = Tensor(n)
            E_new = Tensor(n)
            s[] = 0
            t[] = 0
            while (s[] < iters[])
                E_new[j] min= E[i] + G[i, j]
                E[i] min= E_new[i]
                t[] = 0
                while (t[] < iters[])
                    D_new[j] min= D[i] + G[i, j]
                    D[i] min= D_new[i]
                    t[] = t[] + 1
                end
                s[] = s[] + 1
            end
            return D
            """,
            D=VECTOR_INF,
            D_new=VECTOR_INF,
            E=VECTOR_INF,
            E_new=VECTOR_INF,
            s=SCALAR,
        )
    )
    statements = list(_statements(rewritten.body.bodies))
    # Both loops are peeled, so the inner loop appears in the outer peel too.
    assert sum(_is_peeled(statement) for statement in statements) == 3
    assert len({id(statement) for statement in statements}) == len(statements)


ONE_OF_TWO_CHANGES = """
function f(A, B, E, iters)
    nA0 = size(A, 0)
    nB0 = size(B, 0)
    X = Tensor(nA0)
    Y = Tensor(nB0)
    Z = Tensor(nB0)
    Z_new = Tensor(nB0)
    X[i] = A[i]
    Y[j] = B[j]
    t[] = 0
    while (t[] < iters[])
        Z_new[j] min= X[i] + Y[j]
        Z[j] min= Z_new[j]
        X[i] = X[i] + E[i]
        Y[j] = Y[j] + 0.0
        t[] = t[] + 1
    end
    return Z
end

A: Tensor(Dense(Element(0.0)))
B: Tensor(Dense(Element(0.0)))
E: Tensor(Dense(Element(0.0)))
X: Tensor(Dense(Element(0.0)))
Y: Tensor(Dense(Element(0.0)))
Z: Tensor(Dense(Element(Inf)))
Z_new: Tensor(Dense(Element(Inf)))
iters: Scalar(0)
t: Scalar(0)
nA0: Scalar(0)
nB0: Scalar(0)
"""


def test_executor_runs_active_set_when_one_of_two_operands_changes():
    # Y is written in the loop but never changes, so every change comes from
    # X and must reach the output on its own. X[0] decreases each iteration,
    # so each change lowers the output.
    args = {
        "A": [finch.asarray(np.array([1.0, 2.0, 3.0]))],
        "B": [finch.asarray(np.array([1.0, 10.0]))],
        "E": [finch.asarray(np.array([-1.0, 0.0, 0.0]))],
        "iters": [scalar(4)],
    }
    expected = GlamExecutor(ONE_OF_TWO_CHANGES)(args)
    executor = GlamExecutor(
        ONE_OF_TWO_CHANGES, optimize="active-set"
    )
    result = executor(args)
    assert "#active#" in str(executor.core_program)
    np.testing.assert_allclose(finch.to_numpy(result), finch.to_numpy(expected))


def _active_set_writes(bodies):
    """The values the loop-dependent active sets in bodies are written."""
    return [
        statement.arg
        for statement in _statements(bodies)
        if isinstance(statement, Einsum)
        and statement.tns.name.startswith("#active#")
    ]


