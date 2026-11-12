import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Access,
    Alias,
    FunctionCall,
    SIZE,
    TENSOR,
    PointwiseCall,
    Einsum,
    Index,
    Literal,
    Return,
    While,
)
from glam.ir.formats import fiber_ftype
from glam.passes.core_normalize.lower_fixpoint_loops import LowerFixpointLoops
from glam.passes.passes import GlamPassContext

FLAG = fiber_ftype((), np.False_)


def _lower(program: str):
    function, formats = GlamParser().parse_glam(program)
    context = GlamPassContext(function, formats)
    return function, LowerFixpointLoops().run(function, context), context.formats


def test_lower_fixpoint_loops_compares_a_vector_to_its_last_value():
    function, lowered, formats = _lower(
        """
        function f(A, D)
            fixpoint(D)
                D[i] min= A[i]
            end
            return D
        end

        A: Tensor(Dense(Element(0.0)))
        D: Tensor(Dense(Element(Inf)))
        """
    )
    (body,) = function.body.bodies[0].bodies
    extent, create, init, loop, return_ = lowered.body.bodies
    D, i0 = Alias("D"), Index("i0")

    assert extent == FunctionCall(extent.tns, Literal(SIZE), (D, Literal(0)))
    prev = create.tns
    assert create == FunctionCall(prev, Literal(TENSOR), (Access(extent.tns, ()),))
    assert formats[prev] == formats[D]
    changed = init.tns
    assert init == Einsum(Literal(ffuncs.overwrite), changed, (), Literal(True))
    assert formats[changed] == FLAG

    assert isinstance(loop, While)
    assert loop.cond == Access(changed, ())
    snapshot, lowered_body, compare = loop.bodies
    assert snapshot == Einsum(
        Literal(ffuncs.overwrite), prev, (i0,), Access(D, (i0,))
    )
    assert lowered_body == body
    assert compare == Einsum(
        Literal(ffuncs.logical_or),
        changed,
        (),
        PointwiseCall(Literal(ffuncs.ne), (Access(D, (i0,)), Access(prev, (i0,)))),
    )
    assert return_ == Return((D,))


def test_lower_fixpoint_loops_ors_the_changes_of_each_tensor():
    _, lowered, formats = _lower(
        """
        function f(A, D)
            t[] = 0
            fixpoint(D, t)
                D[i] min= A[i]
                t[] = min(t[] + 1, 3)
            end
            return D
        end

        A: Tensor(Dense(Element(0.0)))
        D: Tensor(Dense(Element(Inf)))
        t: Scalar(0)
        """
    )
    _, _, _, init, loop, _ = lowered.body.bodies
    changed = init.tns
    D, t = Alias("D"), Alias("t")

    *_, compare_D, compare_t, combine = loop.bodies
    assert compare_D.op == Literal(ffuncs.logical_or)
    # A scalar is compared without a reduction, so its flag is overwritten.
    t_prev = compare_t.arg.args[1].tns
    assert formats[t_prev] == formats[t]
    assert compare_t == Einsum(
        Literal(ffuncs.overwrite),
        compare_t.tns,
        (),
        PointwiseCall(Literal(ffuncs.ne), (Access(t, ()), Access(t_prev, ()))),
    )
    assert formats[compare_D.tns] == formats[compare_t.tns] == FLAG
    assert combine == Einsum(
        Literal(ffuncs.overwrite),
        changed,
        (),
        PointwiseCall(
            Literal(ffuncs.logical_or),
            (Access(compare_D.tns, ()), Access(compare_t.tns, ())),
        ),
    )
    # Only the vector needs creating; the scalar is defined by its copy.
    assert loop.bodies[1] == Einsum(
        Literal(ffuncs.overwrite), t_prev, (), Access(t, ())
    )
