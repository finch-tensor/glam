import finch
import numpy as np
import scipy.sparse as sp
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.symbolic import PostOrderDFS
from glam.backend.short_circuit_scalar import ShortCircuitScalarFType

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
from glam.passes.core_normalize.remove_read_write_overlap import remove_read_write_overlap
from glam.passes.core_optimize.loop_ordering import order_loops
from glam.passes.utils import reduction_init

A, X, Y = Alias("A"), Alias("X"), Alias("Y")
i, j = Index("i"), Index("j")
BOOL_VECTOR = finch.asarray(np.array([True, False])).ftype
BOOL_MATRIX = finch.asarray(np.ones((2, 2), dtype=bool)).ftype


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
    return NotationLowerer().lower_block(bodies, produces, ftypes, inits)


def _reduce(*idxs):
    """Y[j] or= X[i] and A[idxs]."""
    return Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        PointwiseCall(Literal(ffuncs.logical_and), (Access(X, (i,)), Access(A, idxs))),
    )


def _scalars(function):
    return [
        arg for arg in function.args if isinstance(arg.type_, ShortCircuitScalarFType)
    ]


def test_reduction_accumulates_in_a_scalar_reset_inside_the_output_loop():
    function = _lower(
        _reduce(j, i),
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, Y: BOOL_VECTOR},
    )

    (scalar,) = _scalars(function)
    assert scalar.type_.fill_type.value == False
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


def test_reduced_value_skips_writing_the_fill_of_a_sparse_output():
    """A reduced value no operand contributed to is the fill, which or= ignores,
    but a sparse output would store."""
    function = _lower(
        _reduce(j, i),
        produces=(Y,),
        ftypes={
            X: BOOL_VECTOR,
            A: BOOL_MATRIX,
            Y: fiber_ftype(("SparseByteMap",), np.False_),
        },
    )

    (outer,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    match outer.body:
        case ntn.Block(
            (
                *_,
                ntn.If(
                    ntn.Call(ntn.Literal(op), (ntn.Unwrap(result), ntn.Literal(fill))),
                    ntn.Increment(),
                ),
            )
        ):
            assert op == ffuncs.not_same and fill == False
            assert isinstance(result.tns.type, ShortCircuitScalarFType)
        case _:
            raise AssertionError(f"Expected a guarded write, got {outer.body}")


def test_reduction_with_an_outer_reduced_loop_is_not_short_circuited():
    function = _lower(
        _reduce(i, j),
        produces=(Y,),
        ftypes={X: BOOL_VECTOR, A: BOOL_MATRIX, Y: BOOL_VECTOR},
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
            nX0 = size(X, 0)
            Y = Tensor(nX0)
            Y[j] or= X[i] and A[j, i] and not V[j]
            return Y
        end

        X: Tensor(Dense(Element(false)))
        A: Tensor(Dense(SparseList(Element(false))))
        V: Tensor(Dense(Element(false)))
        Y: Tensor(Dense(Element(false)))
        nX0: Scalar(0)
        """
    )
    rng = np.random.default_rng(0)
    x = rng.random(50) < 0.3
    v = rng.random(50) < 0.5
    a = sp.random(50, 50, density=0.1, random_state=0, format="csr").astype(bool)
    a.indices = a.indices.astype(np.int64)
    a.indptr = a.indptr.astype(np.int64)

    result = executor(
        {
            "X": [finch.asarray(x)],
            "A": [finch.FiberTensor.from_scipy_csr(a)],
            "V": [finch.asarray(v)],
        }
    )

    expected = (a.toarray() @ x).astype(bool) & ~v
    assert finch.to_numpy(result).tolist() == expected.tolist()
