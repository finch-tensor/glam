import finch
import numpy as np
from finch.algebra import DynamicFill, ffuncs, is_dynamic

from glam.compile.jl_lowerer import JLLowerer
from glam.interpreter import GlamInterpreter
from glam.ir.logic_nodes import (
    Alias,
    Field,
    Literal,
    MapJoin,
    Plan,
    Produces,
    Query,
    Table,
)


def test_plan_compiler_compiles_plans_for_dynamic_fills():
    A, B = Alias("A"), Alias("B")
    i = Field("i")
    plan = Plan(
        (
            Query(
                Table(B, (i,)),
                MapJoin(Literal(ffuncs.add), (Table(A, (i,)), Literal(1.0))),
            ),
            Produces((B,)),
        )
    )
    argument = finch.asarray(np.array([1.0, 2.0])).with_fill(DynamicFill(0.0))
    compiled, _ = JLLowerer().compile_plan(plan, {A: argument.ftype})

    # A fill computed from a dynamic fill is dynamic.
    assert is_dynamic(compiled.arguments[B].fill_value)
    bound = {A: argument}
    bound |= GlamInterpreter._materialize_unallocated_tensors(compiled, bound)
    (result,) = compiled.kernel(argument, bound[B])
    assert finch.to_numpy(result).tolist() == [2.0, 3.0]
