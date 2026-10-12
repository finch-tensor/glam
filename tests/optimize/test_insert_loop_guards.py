import finch
import numpy as np
from finch import finch_notation as ntn
from finch.algebra import DynamicFill, ffuncs
from finch.symbolic import PostOrderDFS, PostWalk, Rewrite

from glam.compile.notation_lowerer import NotationLowerer
from glam.executor import GlamExecutor
from glam.ir.core_nodes import Access, Alias, Call, Einsum, Index, Literal
from glam.passes.core_analyze.ftype_analysis import block_ftypes
from glam.passes.core_analyze.reduction_init_analysis import statement_inits
from glam.passes.core_normalize.remove_read_write_overlap import remove_read_write_overlap
from glam.passes.core_optimize.loop_ordering import order_loops
from glam.passes.notation_optimize.insert_loop_guards import insert_loop_guards

A, S, V, X, Y = Alias("A"), Alias("S"), Alias("V"), Alias("X"), Alias("Y")
i, j = Index("i"), Index("j")
BOOL_SCALAR = finch.asarray(np.array(True)).ftype
BOOL_VECTOR = finch.asarray(np.array([True, False])).ftype
BOOL_MATRIX = finch.asarray(np.ones((2, 2), dtype=bool)).ftype
FLOAT_VECTOR = finch.asarray(np.array([1.0, 2.0])).ftype
FLOAT_MATRIX = finch.asarray(np.ones((2, 2))).ftype


def _lower(*bodies, produces, arguments):
    bodies = order_loops(remove_read_write_overlap(bodies))
    types = {alias: ftype.element_type for alias, ftype in arguments.items()}
    inits = statement_inits(bodies, types)
    ftypes = block_ftypes(bodies, inits, arguments)
    function = NotationLowerer().lower_block(bodies, produces, ftypes, inits)
    slots = {
        stmt.rhs: stmt.lhs
        for stmt in PostOrderDFS(function)
        if isinstance(stmt, ntn.Unpack)
    }
    alias_slots = dict(zip(ftypes, (slots[a] for a in function.args)))
    return function, alias_slots


def _guards(function):
    return [node for node in PostOrderDFS(function) if isinstance(node, ntn.If)]


def _outer_guard(function):
    """The op, read slot and fill of the guard directly under the outer loop."""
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
    raise AssertionError(f"Expected a guarded inner loop, got {outer.body}")


def _push(x):
    """Y[j] or= x and A[i, j]."""
    return Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        Call(Literal(ffuncs.logical_and), (x, Access(A, (i, j)))),
    )


def test_guard_is_inserted_below_the_loop_the_read_depends_on():
    function, slots = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        arguments={X: BOOL_VECTOR, A: BOOL_MATRIX},
    )

    assert _outer_guard(insert_loop_guards(function)) == (
        ffuncs.ne,
        slots[X],
        False,
    )


def test_boolean_read_guards_on_the_fill_when_its_negation_is_a_noop():
    negated = Call(Literal(ffuncs.logical_not), (Access(X, (i,)),))
    function, slots = _lower(
        _push(negated),
        produces=(Y,),
        arguments={X: BOOL_VECTOR, A: BOOL_MATRIX},
    )

    assert _outer_guard(insert_loop_guards(function)) == (
        ffuncs.eq,
        slots[X],
        False,
    )


def test_comparison_with_the_fill_guards_on_the_fill():
    """Y[j] or= where(X[i] != 0, False, A[i, j])."""
    nonzero = Call(Literal(ffuncs.ne), (Access(X, (i,)), Literal(0.0)))
    update = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        Call(Literal(ffuncs.where), (nonzero, Literal(False), Access(A, (i, j)))),
    )
    function, slots = _lower(
        update, produces=(Y,), arguments={X: FLOAT_VECTOR, A: BOOL_MATRIX}
    )

    assert _outer_guard(insert_loop_guards(function)) == (
        ffuncs.eq,
        slots[X],
        0.0,
    )


def test_no_guard_when_neither_the_fill_nor_its_negation_is_a_noop():
    """Y[j] += where(X[i] != 0, X[i], 1) * A[i, j]."""
    nonzero = Call(Literal(ffuncs.ne), (Access(X, (i,)), Literal(0.0)))
    scale = Call(
        Literal(ffuncs.where), (nonzero, Access(X, (i,)), Literal(1.0))
    )
    update = Einsum(
        Literal(ffuncs.add),
        Y,
        (j,),
        Call(Literal(ffuncs.mul), (scale, Access(A, (i, j)))),
    )
    function, _ = _lower(
        update, produces=(Y,), arguments={X: FLOAT_VECTOR, A: FLOAT_MATRIX}
    )

    assert _guards(insert_loop_guards(function)) == []


def test_guard_on_a_read_without_loop_indices_wraps_the_loop_nest():
    update = Einsum(
        Literal(ffuncs.overwrite),
        Y,
        (i,),
        Call(Literal(ffuncs.logical_and), (Access(S, ()), Access(X, (i,)))),
    )
    function, slots = _lower(
        update, produces=(Y,), arguments={X: BOOL_VECTOR, S: BOOL_SCALAR}
    )

    result = insert_loop_guards(function)

    (guard,) = (n for n in result.body.bodies if isinstance(n, ntn.If))
    assert guard.cond.args[0].arg.tns == slots[S]
    assert isinstance(guard.body, ntn.Loop)


def test_no_guard_when_the_read_tensor_is_written_in_the_loop():
    function, slots = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        arguments={X: BOOL_VECTOR, A: BOOL_MATRIX},
    )
    # Make the loop write the tensor it reads.
    function = Rewrite(
        PostWalk(lambda node: slots[X] if node == slots[Y] else None)
    )(function)

    assert _guards(insert_loop_guards(function)) == []


def test_no_guard_on_a_dynamic_fill():
    dynamic = finch.asarray(np.array([True, False])).with_fill(DynamicFill(False))
    function, _ = _lower(
        _push(Access(X, (i,))),
        produces=(Y,),
        arguments={X: dynamic.ftype, A: BOOL_MATRIX},
    )

    assert _guards(insert_loop_guards(function)) == []


def test_guarded_push_step_matches_numpy():
    executor = GlamExecutor(
        """
        function f(X, A)
            Y[j] or= X[i] and A[i, j]
            return Y
        end
        """
    )
    rng = np.random.default_rng(0)
    x = rng.random(6) < 0.3
    a = rng.random((6, 6)) < 0.4

    result = executor(finch.asarray(x), finch.asarray(a))

    assert finch.to_numpy(result).tolist() == (x @ a).astype(bool).tolist()


def test_guarded_pull_step_matches_numpy():
    executor = GlamExecutor(
        """
        function f(X, A, V)
            Y[j] or= X[i] and A[j, i] and not V[j]
            return Y
        end
        """
    )
    rng = np.random.default_rng(0)
    x = rng.random(6) < 0.3
    a = rng.random((6, 6)) < 0.4
    v = rng.random(6) < 0.5

    result = executor(finch.asarray(x), finch.asarray(a), finch.asarray(v))

    expected = (a @ x).astype(bool) & ~v
    assert finch.to_numpy(result).tolist() == expected.tolist()


def test_short_circuit_scalar_does_not_block_a_guard():
    """Y[j] or= X[i] and A[j, i] and V[j], reduced through a scalar."""
    and_ = Literal(ffuncs.logical_and)
    pull = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        Call(
            and_,
            (Call(and_, (Access(X, (i,)), Access(A, (j, i)))), Access(V, (j,))),
        ),
    )
    function, slots = _lower(
        pull,
        produces=(Y,),
        arguments={X: BOOL_VECTOR, A: BOOL_MATRIX, V: BOOL_VECTOR},
    )

    result = insert_loop_guards(function)

    (outer,) = (n for n in result.body.bodies if isinstance(n, ntn.Loop))
    match outer.body:
        case ntn.If(
            ntn.Call(ntn.Literal(ffuncs.ne), (ntn.Unwrap(ntn.Access(tns, _, _)), _)),
            ntn.Block((ntn.Declare(), *_)),
        ):
            assert tns == slots[V]
        case _:
            raise AssertionError(f"Expected a guarded reset, got {outer.body}")
