import finch
import numpy as np
import scipy.sparse as sp
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.symbolic import PostOrderDFS
from finch.tensor import ShortCircuitScalarFType

from glam.compile.notation_lowerer import NotationLowerer
from glam.executor import GlamExecutor
from glam.ir.core_nodes import Access, Alias, Call, Einsum, Index, Literal
from glam.passes.core_analyze.ftype_analysis import block_ftypes
from glam.passes.core_analyze.reduction_init_analysis import statement_inits
from glam.passes.core_normalize.remove_read_write_overlap import remove_read_write_overlap
from glam.passes.core_optimize.loop_ordering import order_loops

A, X, Y = Alias("A"), Alias("X"), Alias("Y")
i, j = Index("i"), Index("j")
BOOL_VECTOR = finch.asarray(np.array([True, False])).ftype
BOOL_MATRIX = finch.asarray(np.ones((2, 2), dtype=bool)).ftype


def _lower(*bodies, produces, arguments):
    bodies = order_loops(remove_read_write_overlap(bodies))
    types = {alias: ftype.element_type for alias, ftype in arguments.items()}
    inits = statement_inits(bodies, types)
    ftypes = block_ftypes(bodies, inits, arguments)
    return NotationLowerer().lower_block(bodies, produces, ftypes, inits)


def _reduce(*idxs):
    """Y[j] or= X[i] and A[idxs]."""
    return Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        Call(Literal(ffuncs.logical_and), (Access(X, (i,)), Access(A, idxs))),
    )


def _scalars(function):
    return [
        arg for arg in function.args if isinstance(arg.type_, ShortCircuitScalarFType)
    ]


def test_reduction_accumulates_in_a_scalar_reset_inside_the_output_loop():
    function = _lower(
        _reduce(j, i),
        produces=(Y,),
        arguments={X: BOOL_VECTOR, A: BOOL_MATRIX},
    )

    (scalar,) = _scalars(function)
    assert scalar.type_.fill_value.value == False
    (outer,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    assert outer.idx.name.startswith("#j")
    match outer.body:
        case ntn.Block(
            (
                ntn.Declare(slot, ntn.Literal(False), _, ()),
                ntn.Loop(inner, _, ntn.Increment(ntn.Access(reduced, _, ()), _)),
                ntn.Freeze(),
                ntn.Increment(_, ntn.Unwrap(ntn.Access(result, ntn.Read(), ()))),
            )
        ):
            assert inner.name.startswith("#i")
            assert slot == reduced == result
            assert slot.type == scalar.type_
        case _:
            raise AssertionError(f"Expected a short-circuit block, got {outer.body}")


def test_reduction_with_an_outer_reduced_loop_is_not_short_circuited():
    function = _lower(
        _reduce(i, j),
        produces=(Y,),
        arguments={X: BOOL_VECTOR, A: BOOL_MATRIX},
    )

    assert _scalars(function) == []
    loops = [n for n in function.body.bodies if isinstance(n, ntn.Loop)]
    assert not any(
        isinstance(node, ntn.Block) for loop in loops for node in PostOrderDFS(loop)
    )


def test_short_circuited_pull_step_matches_numpy():
    executor = GlamExecutor(
        """
        function f(X, A, V)
            Y[j] or= X[i] and A[j, i] and not V[j]
            return Y
        end
        """
    )
    rng = np.random.default_rng(0)
    x = rng.random(50) < 0.3
    v = rng.random(50) < 0.5
    a = sp.random(50, 50, density=0.1, random_state=0, format="csr").astype(bool)
    a.indices = a.indices.astype(np.int64)
    a.indptr = a.indptr.astype(np.int64)

    result = executor(
        finch.asarray(x), finch.FiberTensor.from_scipy_csr(a), finch.asarray(v)
    )

    expected = (a.toarray() @ x).astype(bool) & ~v
    assert finch.to_numpy(result).tolist() == expected.tolist()
