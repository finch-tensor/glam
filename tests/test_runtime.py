from finch.finch_logic import Plan, Produces

from glam.nodes import OpaqueFinchLogicPlan, Return
from glam.runtime import GlamExecutor


def test_executor_lowers_einsum_blocks_to_opaque_logic_plans():
    executor = GlamExecutor(
        """
        function f(A, B)
            C[] = A[]
            D[] = C[] + B[]
            return D
        end
        """
    )

    lowered_block, return_ = executor.program.body.bodies
    assert isinstance(lowered_block, OpaqueFinchLogicPlan)
    assert isinstance(lowered_block.plan, Plan)
    assert isinstance(lowered_block.plan.bodies[-1], Produces)
    assert tuple(alias.name for alias in lowered_block.plan.bodies[-1].args) == ("D",)
    assert isinstance(return_, Return)
