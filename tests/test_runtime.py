from finch.finch_logic import Plan, Produces

from glam.nodes import Access, OpaqueFinchLogicPlan, Return, While
from glam.runtime import GlamExecutor


def test_executor_lowers_bellman_ford_to_finch_logic_plans():
    executor = GlamExecutor(
        """
        function bellman_ford_standard(G, n, max_iter, source)
            D[i] = full(n[], Inf)
            D[i] = where(equal(arange(n[]), source[]), 0.0, D[i])
            t[] = 0
            while t[] < max_iter[]
                D[j] min= D[i] + G[i, j]
                t[] = t[] + 1
            end
            return D
        end
        """
    )

    initialization, loop, return_ = executor.program.body.bodies
    assert isinstance(initialization, OpaqueFinchLogicPlan)
    assert isinstance(initialization.plan, Plan)
    assert isinstance(initialization.plan.bodies[-1], Produces)
    assert isinstance(loop, While)
    assert isinstance(loop.cond, Access)
    assert isinstance(loop.bodies[0], OpaqueFinchLogicPlan)
    assert isinstance(loop.bodies[0].plan, Plan)
    assert isinstance(loop.bodies[0].plan.bodies[-1], Produces)
    assert isinstance(return_, Return)
