from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser, glam_operations
from glam.ir.glam_nodes import Access, Call, Einsum, Literal
from glam.passes.core_normalize.op_resolution import OpResolution
from glam.ir.glam_op import fill_tensor


def test_resolution_rewrites_full_to_a_broadcast_with_a_fill_tensor_witness():
    program = GlamParser().parse_glam(
        """
        function f(n)
            values[i] = full(n[], 2.0)
            return values
        end
        """
    )

    resolved = OpResolution()(program)
    fill_value, values, _ = resolved.body.bodies

    assert isinstance(fill_value, Einsum)
    assert fill_value.idxs == ()
    assert fill_value.arg == Literal(2.0)

    assert isinstance(values, Einsum)
    assert isinstance(values.arg, Call)
    assert values.arg.op.val is ffuncs.first_arg
    fill_access, shape_witness = values.arg.args
    assert isinstance(fill_access, Access)
    assert fill_access.tns == fill_value.tns
    assert isinstance(shape_witness, Call)
    assert shape_witness.op.val is fill_tensor
