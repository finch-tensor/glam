import numpy as np
import finch
from finch.algebra import ffuncs
from finch.finch_logic import Alias as LogicAlias
from finch.finch_logic import Aggregate, Field, Plan, Produces, Query, Reorder
from finch.symbolic.dataflow import BasicBlock

from glam.backend.logic_compiler import FinchLogicCompiler
from glam.frontend.ir.parser import GlamParser
from glam.nodes import Alias as GlamAlias
from glam.nodes import Einsum


def test_compiler_lowers_basic_block_einsums_to_one_logic_plan():
    function = GlamParser().parse_glam(
        """
        function f(A, G)
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end
        """
    )
    block = BasicBlock("body")
    for statement in function.body.bodies:
        if isinstance(statement, Einsum):
            block.add_statement(statement)

    compiler = FinchLogicCompiler(
        {
            GlamAlias("A"): finch.asarray(np.array([1], dtype=np.int32)),
            GlamAlias("G"): finch.asarray(np.array([[1]], dtype=np.int32)),
        }
    )
    plan = compiler(block, {GlamAlias("D"): True})

    assert isinstance(plan, Plan)
    assert len(plan.bodies) == 3
    assert all(isinstance(statement, Query) for statement in plan.bodies[:-1])
    assert plan.bodies[-1] == Produces((LogicAlias("D"),))

    reduction = plan.bodies[1]
    assert reduction.lhs.tns.name == "D"
    assert isinstance(reduction.rhs, Reorder)
    assert isinstance(reduction.rhs.arg, Aggregate)
    assert reduction.rhs.arg.op.val is ffuncs.min
    assert reduction.rhs.arg.init.val == np.iinfo(np.int32).max
    assert reduction.rhs.arg.idxs == (Field("i"),)
    assert reduction.rhs.idxs == (Field("j"),)
