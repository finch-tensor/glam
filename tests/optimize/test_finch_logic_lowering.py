from glam.nodes import OpaqueFinchLogicPlan, Return
from glam.optimize.finch_logic_lowering import FinchLogicLowering
from glam.frontend.ir.parser import GlamParser


def test_finch_logic_lowering_replaces_einsum_blocks():
    program = GlamParser().parse_glam(
        """
        function f(A, B)
            C[] = A[]
            D[] = C[] + B[]
            return D
        end
        """
    )

    lowered = FinchLogicLowering()(program)

    plan, return_ = lowered.body.bodies
    assert isinstance(plan, OpaqueFinchLogicPlan)
    assert isinstance(return_, Return)
