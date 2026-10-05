import finch
import numpy as np
from finch.algebra import DynamicFill, ffuncs, is_dynamic

from glam.backend.scheduler import (
    COMPILE_GLAM_PLAN,
    CROWS_NEST_SCHEDULER,
    CROWS_NEST_STATS,
)
from glam.ir.logic_nodes import (
    Alias,
    Field,
    Literal,
    MapJoin,
    Plan,
    Produces,
    Query,
    Reorder,
    Table,
)


def test_plan_compiler_compiles_scheduled_plans_for_dynamic_fills():
    A, B = Alias("A"), Alias("B")
    i = Field("i")
    plan = Plan(
        (
            Query(
                Table(B, (i,)),
                Reorder(
                    MapJoin(Literal(ffuncs.add), (Table(A, (i,)), Literal(1.0))), (i,)
                ),
            ),
            Produces((B,)),
        )
    )
    argument = finch.asarray(np.array([1.0, 2.0])).with_fill(DynamicFill(0.0))
    _, ftypes, _, scheduled = CROWS_NEST_SCHEDULER(
        plan, {A: argument.ftype}, {}, CROWS_NEST_STATS
    )
    compiled = COMPILE_GLAM_PLAN(
        scheduled,
        {A: argument.ftype},
        {alias: ftype for alias, ftype in ftypes.items() if alias != A},
    )

    # A fill computed from a dynamic fill is dynamic.
    assert is_dynamic(compiled.defined[B].fill_value)
    (result,) = compiled.kernel(argument, *compiled.destinations((argument,)))
    assert finch.to_numpy(result).tolist() == [2.0, 3.0]
