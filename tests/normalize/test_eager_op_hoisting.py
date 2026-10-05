from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser, glam_operations
from glam.ir.glam_nodes import Access, Call, Einsum, While
from glam.passes.core_normalize.eager_op_hoisting import EagerOpHoisting
from glam.passes.passes import PassContext


def test_hoists_nested_arange_using_the_consuming_einsum_indices():
    function = GlamParser().parse_glam(
        """
        function initialize(D, n, source)
            D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
            return D
        end
        """
    )

    normalized = EagerOpHoisting().run(function, PassContext())
    eager, initialize, _ = normalized.body.bodies

    assert isinstance(eager, Einsum)
    assert eager.op.val is ffuncs.overwrite
    assert tuple(index.name for index in eager.idxs) == ("i",)
    assert isinstance(eager.arg, Call)
    assert eager.arg.op.val is glam_operations["arange"]

    assert isinstance(initialize, Einsum)
    assert isinstance(initialize.arg, Call)
    equal, _, _ = initialize.arg.args
    assert isinstance(equal, Call)
    eager_access, _ = equal.args
    assert isinstance(eager_access, Access)
    assert eager_access.tns == eager.tns
    assert tuple(index.name for index in eager_access.idxs) == ("i",)


def test_hoists_nested_eager_calls_inside_loop_bodies():
    function = GlamParser().parse_glam(
        """
        function initialize(D, n, source, t)
            while t[] < n[]
                D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
                t[] = t[] + 1
            end
            return D
        end
        """
    )

    normalized = EagerOpHoisting().run(function, PassContext())
    loop, _ = normalized.body.bodies

    assert isinstance(loop, While)
    eager, initialize, increment = loop.bodies
    assert isinstance(eager, Einsum)
    assert eager.arg.op.val is glam_operations["arange"]
    assert isinstance(initialize, Einsum)
    assert isinstance(increment, Einsum)
