import finch
import numpy as np
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import logic_nodes as lgc
from glam.compile.logic_lowerer import LogicLowerer
from glam.passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from glam.passes.logic_analyze.fill_analysis import FillAnalysisPass
from glam.passes.logic_optimize.crows_nest_scheduler import CrowsNestSchedulerPass
from glam.passes.passes import PassContext, run_pipeline


def _schedule(source: str, *args):
    """Lower ``source`` and schedule its plans as the runtime pipeline does."""
    context = PassContext()
    context.set_runtime_args(args)
    function = LivenessAnalysisPass().run(GlamParser().parse_glam(source), context)
    lowered = LogicLowerer()(function, args, context.get_result(LivenessAnalysisPass))
    scheduled = run_pipeline(
        (FillAnalysisPass(), CrowsNestSchedulerPass()), lowered, context
    )
    return scheduled, context.get_result(CrowsNestSchedulerPass)


def test_schedule_pass_replaces_plans_with_optimized_plans():
    scheduled, plan_ftypes = _schedule(
        """
        function f(A, G)
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end
        """,
        finch.asarray(np.array([1], dtype=np.int32)),
        finch.asarray(np.array([[1]], dtype=np.int32)),
    )

    plan, return_ = scheduled.bodies
    assert return_ == lgc.Return((lgc.Alias("D"),))
    # The copy into C is fused into the reduction that reads it.
    reduction, produces = plan.bodies
    assert produces == lgc.Produces((lgc.Alias("D"),))
    assert isinstance(reduction.rhs, lgc.Aggregate)
    assert reduction.rhs.op.val is ffuncs.min
    assert {table.tns.name for table in reduction.rhs.arg.arg.args} == {"A", "G"}
    # The ftypes are keyed by the plan that replaced the lowered plan.
    assert set(plan_ftypes) == {id(plan)}
    assert lgc.Alias("D") in plan_ftypes[id(plan)]


def test_schedule_pass_keeps_the_names_of_outputs_found_to_be_copies():
    scheduled, plan_ftypes = _schedule(
        """
        function f(A)
            C[i] = A[i] + 1
            D[i] = C[i]
            return D
        end
        """,
        finch.asarray(np.array([1, 2], dtype=np.int64)),
    )

    plan, _ = scheduled.bodies
    assert plan.bodies[-1] == lgc.Produces((lgc.Alias("D"),))
    assert any(
        isinstance(body, lgc.Query) and body.lhs.tns == lgc.Alias("D")
        for body in plan.bodies
    )
    assert lgc.Alias("D") in plan_ftypes[id(plan)]
