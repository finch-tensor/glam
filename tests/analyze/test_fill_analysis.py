import finch
from finch.algebra import StaticFill, is_dynamic

from glam.analyze.cfg_builder import glam_build_cfg
from glam.analyze.fill_analysis import FillAnalysis
from glam.frontend.lark.parser import GlamParser
from glam.ir.nodes import Alias, Einsum, Literal, While
from glam.backend.logic_lowerer import FinchLogicLowerer
from glam.ir.nodes import OpaqueFinchLogicPlan


def _analyze(source: str, *args):
    function = GlamParser().parse_glam(source)
    cfg = glam_build_cfg(function)
    analysis = FillAnalysis(cfg, dict(zip(function.args, args, strict=True)))
    analysis.analyze()
    return function, analysis


def test_literal_derived_eager_and_expression_fills_are_static():
    function, analysis = _analyze(
        """
        function f(n)
            values[i] = full(n[], 2.0)
            result[i] = values[i] + 3.0
            return result
        end
        """,
        finch.Scalar(4),
    )
    values, result, _ = function.body.bodies

    assert analysis.fill_after(values) == StaticFill(2.0)
    assert analysis.fill_after(result) == StaticFill(5.0)


def test_join_preserves_only_equal_static_fills():
    function, analysis = _analyze(
        """
        function same(cond)
            if cond[]
                value[] = 2.0
            else
                value[] = 2.0
            end
            result[] = value[]
            return result
        end
        """,
        finch.Scalar(True),
    )
    result = function.body.bodies[1]
    assert isinstance(result, Einsum)
    assert analysis.fill_after(result) == StaticFill(2.0)

    function, analysis = _analyze(
        """
        function different(cond)
            if cond[]
                value[] = 2.0
            else
                value[] = 3.0
            end
            result[] = value[]
            return result
        end
        """,
        finch.Scalar(True),
    )
    result = function.body.bodies[1]
    assert isinstance(result, Einsum)
    assert is_dynamic(analysis.fill_after(result))


def test_loop_backedge_degrades_a_changing_fill_to_dynamic():
    function, analysis = _analyze(
        """
        function f(cond)
            value[] = 1
            while cond[]
                value[] = value[] + 1
            end
            return value
        end
        """,
        finch.Scalar(True),
    )
    loop = function.body.bodies[1]
    assert isinstance(loop, While)
    update = loop.bodies[0]
    assert isinstance(update, Einsum)
    assert is_dynamic(analysis.fill_after(update))


def test_dynamic_argument_degrades_the_bellman_ford_source_update():
    function, analysis = _analyze(
        """
        function f(n, source)
            distance[i] = full(n[], Inf)
            distance[i] = where(equal(arange(n[]), source[]), 0.0, distance[i])
            return distance
        end
        """,
        finch.Scalar(4),
        finch.Scalar(0),
    )
    initial, update, _ = function.body.bodies

    assert analysis.fill_after(initial) == StaticFill(float("inf"))
    assert is_dynamic(analysis.fill_after(update))


def test_metadata_is_available_on_every_ir_node():
    literal = Literal(0, metadata=(("test.key", "value"),))
    assert literal.metadata == (("test.key", "value"),)


def test_plan_argument_fills_use_the_state_where_each_plan_starts():
    function = GlamParser().parse_glam(
        """
        function f(limit)
            t[] = 0
            while t[] < limit[]
                t[] = t[] + 1
            end
            return t
        end
        """
    )
    limit = finch.ConstantScalar(2)
    lowered = FinchLogicLowerer()(function, glam_build_cfg(function), (limit,))
    analysis = FillAnalysis(glam_build_cfg(lowered), {lowered.args[0]: limit})
    analysis.analyze()
    plan_fills = analysis.plan_argument_fills()

    initialization = lowered.body.bodies[0]
    loop = lowered.body.bodies[1]
    assert isinstance(initialization, OpaqueFinchLogicPlan)
    assert isinstance(loop, While)
    update = loop.bodies[0]
    assert isinstance(update, OpaqueFinchLogicPlan)

    t = Alias("t")
    initialization_fills = plan_fills[id(initialization.plan)]
    assert t not in initialization_fills
    assert initialization_fills[lowered.args[0]] == StaticFill(2)
    # At the loop body, t joins its initial value with the back-edge update.
    assert is_dynamic(plan_fills[id(update.plan)][t])
