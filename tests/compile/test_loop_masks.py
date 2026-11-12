import finch
import numpy as np
from finch import finch_notation as ntn
from finch.algebra import DynamicFill, ffuncs
from finch.symbolic import PostOrderDFS

from glam.compile.notation_lowerer import NotationLowerer
from glam.executor import GlamExecutor
from glam.ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    Index,
    Literal,
    FunctionCall,
)
from glam.ir.formats import fiber_ftype
from glam.passes.core_analyze.identify_masks import identify_masks
from glam.passes.core_normalize.remove_read_write_overlap import remove_read_write_overlap
from glam.passes.core_optimize.loop_ordering import order_loops
from glam.passes.utils import reduction_init

A, S, V, X, Y = Alias("A"), Alias("S"), Alias("V"), Alias("X"), Alias("Y")
i, j = Index("i"), Index("j")
BOOL_SCALAR = finch.asarray(np.array(True)).ftype
BOOL_VECTOR = finch.asarray(np.array([True, False])).ftype
BOOL_MATRIX = finch.asarray(np.ones((2, 2), dtype=bool)).ftype
FLOAT_VECTOR = finch.asarray(np.array([1.0, 2.0])).ftype
FLOAT_MATRIX = finch.asarray(np.ones((2, 2))).ftype
SPARSE_BOOL_VECTOR = fiber_ftype(("SparseByteMap",), np.False_)


def _lower(*bodies, produces, ftypes):
    # The creations of fresh aliases are not part of the kernel block.
    ftypes = dict(ftypes)
    bodies = order_loops(
        tuple(
            body
            for body in remove_read_write_overlap(bodies, ftypes)
            if not isinstance(body, FunctionCall)
        )
    )
    inits = tuple(reduction_init(body, ftypes) for body in bodies)
    bodies = identify_masks(bodies, ftypes)
    function = NotationLowerer().lower_block(bodies, produces, ftypes, inits)
    slots = {
        stmt.rhs: stmt.lhs
        for stmt in PostOrderDFS(function)
        if isinstance(stmt, ntn.Unpack)
    }
    alias_slots = dict(zip(ftypes, (slots[a] for a in function.args)))
    return function, alias_slots


def _masks(function):
    return [node for node in PostOrderDFS(function) if isinstance(node, ntn.If)]


def _outer_mask(function):
    """The op, read slot and fill of the mask directly under the outer loop."""
    (outer,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    match outer.body:
        case ntn.If(
            ntn.Call(
                ntn.Literal(op),
                (ntn.Unwrap(ntn.Access(tns, ntn.Read(), (idx,))), ntn.Literal(fill)),
            ),
            ntn.Loop(),
        ) if idx == outer.idx:
            return op, tns, fill
    raise AssertionError(f"Expected a masked inner loop, got {outer.body}")


def _push(x):
    """Y[j] or= x and A[i, j]."""
    return Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        PointwiseCall(Literal(ffuncs.logical_and), (x, Access(A, (i, j)))),
    )


def test_mask_is_inserted_below_the_loop_the_read_depends_on():
    function, slots = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, Y: BOOL_VECTOR},
    )

    assert _outer_mask(function) == (ffuncs.not_same, slots[X], False)


def test_no_mask_inside_the_innermost_loop():
    function, _ = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, Y: BOOL_VECTOR},
    )

    assert len(_masks(function)) == 1


def test_write_to_a_sparse_output_skips_its_fill_rather_than_masks():
    """Writing a fill still stores it in a sparse output, so the write in the
    innermost loop skips the fill, and the masks stay above that loop."""
    function, slots = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, Y: SPARSE_BOOL_VECTOR},
    )

    assert _outer_mask(function) == (ffuncs.not_same, slots[X], False)
    (outer,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    match outer.body:
        case ntn.If(
            _,
            ntn.Loop(
                _,
                _,
                ntn.If(
                    ntn.Call(ntn.Literal(op), (_, ntn.Literal(fill))),
                    ntn.Increment(),
                ),
            ),
        ):
            assert op == ffuncs.not_same and fill == False
        case _:
            raise AssertionError(f"Expected a guarded write, got {outer.body}")


def test_boolean_read_masks_on_the_fill_when_its_negation_is_a_noop():
    negated = PointwiseCall(Literal(ffuncs.logical_not), (Access(X, (i,)),))
    function, slots = _lower(
        _push(negated),
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, Y: BOOL_VECTOR},
    )

    assert _outer_mask(function) == (ffuncs.same, slots[X], False)


def test_comparison_with_the_fill_masks_on_the_fill():
    """Y[j] or= where(X[i] != 0, False, A[i, j])."""
    nonzero = PointwiseCall(Literal(ffuncs.ne), (Access(X, (i,)), Literal(0.0)))
    update = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        PointwiseCall(Literal(ffuncs.where), (nonzero, Literal(False), Access(A, (i, j)))),
    )
    function, slots = _lower(
        update,
        produces=(Y,),
        ftypes={X: FLOAT_VECTOR, A: BOOL_MATRIX, Y: BOOL_VECTOR},
    )

    assert _outer_mask(function) == (ffuncs.same, slots[X], 0.0)


def test_no_mask_when_neither_the_fill_nor_its_negation_is_a_noop():
    """Y[j] += where(X[i] != 0, X[i], 1) * A[i, j]."""
    nonzero = PointwiseCall(Literal(ffuncs.ne), (Access(X, (i,)), Literal(0.0)))
    scale = PointwiseCall(Literal(ffuncs.where), (nonzero, Access(X, (i,)), Literal(1.0)))
    update = Einsum(
        Literal(ffuncs.add),
        Y,
        (j,),
        PointwiseCall(Literal(ffuncs.mul), (scale, Access(A, (i, j)))),
    )
    function, _ = _lower(
        update,
        produces=(Y,),
        ftypes={X: FLOAT_VECTOR, A: FLOAT_MATRIX, Y: FLOAT_VECTOR},
    )

    assert _masks(function) == []


def test_no_mask_on_a_read_without_loop_indices():
    update = Einsum(
        Literal(ffuncs.overwrite),
        Y,
        (i,),
        PointwiseCall(Literal(ffuncs.logical_and), (Access(S, ()), Access(X, (i,)))),
    )
    function, _ = _lower(
        update,
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, S: BOOL_SCALAR, Y: BOOL_VECTOR},
    )

    assert _masks(function) == []


def test_no_mask_on_a_dynamic_fill():
    dynamic = finch.asarray(np.array([True, False])).with_fill(DynamicFill(False))
    function, _ = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        ftypes={X: dynamic.ftype, A: BOOL_MATRIX, Y: BOOL_VECTOR},
    )

    assert _masks(function) == []


def test_short_circuit_scalar_does_not_block_a_mask():
    """Y[j] or= X[i] and A[j, i] and V[j], reduced through a scalar."""
    and_ = Literal(ffuncs.logical_and)
    pull = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        PointwiseCall(
            and_,
            (PointwiseCall(and_, (Access(X, (i,)), Access(A, (j, i)))), Access(V, (j,))),
        ),
    )
    function, slots = _lower(
        pull,
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, V: BOOL_VECTOR, Y: BOOL_VECTOR},
    )

    (outer,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    match outer.body:
        case ntn.If(
            ntn.Call(ntn.Literal(ffuncs.not_same), (ntn.Unwrap(ntn.Access(tns, _, _)), _)),
            ntn.Block((ntn.Declare(), *_)),
        ):
            assert tns == slots[V]
        case _:
            raise AssertionError(f"Expected a masked reset, got {outer.body}")


def test_masked_push_step_matches_numpy():
    executor = GlamExecutor(
        """
        function f(X, A)
            nA1 = size(A, 1)
            Y = Tensor(nA1[])
            Y[j] or= X[i] and A[i, j]
            return Y
        end

        X: Tensor(Dense(Element(false)))
        A: Tensor(Dense(Dense(Element(false))))
        Y: Tensor(Dense(Element(false)))
        nA1: Scalar(0)
        """
    )
    rng = np.random.default_rng(0)
    x = rng.random(6) < 0.3
    a = rng.random((6, 6)) < 0.4

    result = executor({"X": [finch.asarray(x)], "A": [finch.asarray(a)]})

    assert finch.to_numpy(result).tolist() == (x @ a).astype(bool).tolist()


def test_masked_pull_step_matches_numpy():
    executor = GlamExecutor(
        """
        function f(X, A, V)
            nA0 = size(A, 0)
            Y = Tensor(nA0[])
            Y[j] or= X[i] and A[j, i] and not V[j]
            return Y
        end

        X: Tensor(Dense(Element(false)))
        A: Tensor(Dense(Dense(Element(false))))
        V: Tensor(Dense(Element(false)))
        Y: Tensor(Dense(Element(false)))
        nA0: Scalar(0)
        """
    )
    rng = np.random.default_rng(0)
    x = rng.random(6) < 0.3
    a = rng.random((6, 6)) < 0.4
    v = rng.random(6) < 0.5

    result = executor(
        {"X": [finch.asarray(x)], "A": [finch.asarray(a)], "V": [finch.asarray(v)]}
    )

    expected = (a @ x).astype(bool) & ~v
    assert finch.to_numpy(result).tolist() == expected.tolist()


def test_masked_write_masks_the_innermost_loop_of_a_dense_output():
    """Y[i] = where(X[i] != 0, V[i], Y[i]) writes only the entries where X is
    not 0, keeping the others."""
    nonzero = PointwiseCall(Literal(ffuncs.ne), (Access(X, (i,)), Literal(0.0)))
    masked = Einsum(
        Literal(ffuncs.overwrite),
        Y,
        (i,),
        PointwiseCall(Literal(ffuncs.where), (nonzero, Access(V, (i,)), Access(Y, (i,)))),
    )
    function, slots = _lower(
        masked,
        produces=(Y,),
        ftypes={X: FLOAT_VECTOR, V: FLOAT_VECTOR, Y: FLOAT_VECTOR},
    )

    # Y is updated in place rather than reset to its fill.
    assert not any(isinstance(n, ntn.Declare) for n in PostOrderDFS(function))
    (loop,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    match loop.body:
        case ntn.If(
            ntn.Call(ntn.Literal(op), (ntn.Unwrap(ntn.Access(tns, _, _)), _)),
            ntn.Increment(ntn.Access(out, ntn.Update(update), _), ntn.Unwrap(value)),
        ):
            assert (op, tns, out) == (ffuncs.not_same, slots[X], slots[Y])
            assert update == ntn.Literal(ffuncs.overwrite)
            assert value.tns == slots[V]
        case _:
            raise AssertionError(f"Expected a masked write, got {loop.body}")


SPARSE_FLOAT_VECTOR = fiber_ftype(("SparseByteMap",), np.float64(0.0))


def _changed(output):
    """Y[i] = where(X[i] != V[i], 1.0, 0.0), where Y has the format output."""
    changed = PointwiseCall(Literal(ffuncs.ne), (Access(X, (i,)), Access(V, (i,))))
    update = Einsum(
        Literal(ffuncs.overwrite),
        Y,
        (i,),
        PointwiseCall(Literal(ffuncs.where), (changed, Literal(1.0), Literal(0.0))),
    )
    return _lower(
        update,
        produces=(Y,),
        ftypes={X: FLOAT_VECTOR, V: FLOAT_VECTOR, Y: output},
    )


def test_sparse_output_skips_writing_its_fill():
    """Only the entries written with a value other than the fill are stored."""
    function, slots = _changed(SPARSE_FLOAT_VECTOR)

    (loop,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    match loop.body:
        case ntn.If(
            ntn.Call(ntn.Literal(op), (value, ntn.Literal(fill))),
            ntn.Increment(ntn.Access(out, _, _), written),
        ):
            assert (op, fill, out) == (ffuncs.not_same, 0.0, slots[Y])
            assert value == written
        case _:
            raise AssertionError(f"Expected a guarded write, got {loop.body}")


def test_dense_output_writes_its_fill():
    function, _ = _changed(FLOAT_VECTOR)

    assert _masks(function) == []


def test_sparse_output_writes_a_fill_that_changes_its_entries():
    """Y[i] max= X[i], where max with the fill 0 can raise a negative entry."""
    update = Einsum(Literal(ffuncs.max), Y, (i,), Access(X, (i,)))
    function, _ = _lower(
        update,
        produces=(Y,),
        ftypes={X: FLOAT_VECTOR, Y: SPARSE_FLOAT_VECTOR},
    )

    assert _masks(function) == []
