import numpy as np
import finch
from finch.algebra import ffuncs
from finch.finch_logic import Alias as LogicAlias
from finch.finch_logic import Aggregate, Field, Plan, Produces, Query, Reorder

from glam.analyze.cfg_builder import glam_build_cfg
from glam.backend.logic_lowerer import FinchLogicLowerer
from glam.frontend.lark.parser import GlamParser, glam_operations
from glam.ir.nodes import Einsum, OpaqueFinchLogicPlan, Return


def _lower(program, args):
    return FinchLogicLowerer()(program, glam_build_cfg(program), args)


def test_lowerer_compiles_einsum_blocks_to_one_logic_plan():
    function = GlamParser().parse_glam(
        """
        function f(A, G)
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end
        """
    )
    lowered = _lower(
        function,
        (
            finch.asarray(np.array([1], dtype=np.int32)),
            finch.asarray(np.array([[1]], dtype=np.int32)),
        ),
    )
    lowered_plan, return_ = lowered.body.bodies
    assert isinstance(lowered_plan, OpaqueFinchLogicPlan)
    assert isinstance(return_, Return)
    plan = lowered_plan.plan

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


def test_lowerer_replaces_scalar_einsum_blocks():
    program = GlamParser().parse_glam(
        """
        function f(A, B)
            C[] = A[]
            D[] = C[] + B[]
            return D
        end
        """
    )

    lowered = _lower(program, (finch.Scalar(1), finch.Scalar(2)))

    plan, return_ = lowered.body.bodies
    assert isinstance(plan, OpaqueFinchLogicPlan)
    assert isinstance(return_, Return)


def test_lowerer_leaves_eager_only_einsums_for_the_interpreter():
    program = GlamParser().parse_glam(
        """
        function f(A, n)
            values[i] = arange(n[])
            result[i] = values[i] + A[i]
            return result
        end
        """
    )

    lowered = _lower(
        program,
        (finch.asarray(np.array([1, 2], dtype=np.int64)), finch.Scalar(2)),
    )

    eager, plan, return_ = lowered.body.bodies
    assert isinstance(eager, Einsum)
    assert eager.arg.op.val is glam_operations["arange"]
    assert isinstance(plan, OpaqueFinchLogicPlan)
    assert isinstance(return_, Return)


def test_lowerer_keeps_standalone_scalar_literals_as_logic_literals():
    program = GlamParser().parse_glam(
        """
        function f(A)
            t[] = 0
            result[] = A[] + t[]
            return result
        end
        """
    )

    lowered = _lower(program, (finch.Scalar(1),))

    plan, return_ = lowered.body.bodies
    assert isinstance(plan, OpaqueFinchLogicPlan)
    first_query = plan.plan.bodies[0]
    assert isinstance(first_query, Query)
    assert isinstance(first_query.rhs, Reorder)
    assert first_query.rhs.arg.val == 0
    assert isinstance(return_, Return)

