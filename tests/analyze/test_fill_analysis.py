import finch
from finch.algebra import StaticFill, is_dynamic

from glam.passes.cfg_builder import logic_build_cfg
from glam.passes.logic_analyze.fill_analysis import FillAnalysis
from glam.compile.logic_lowerer import LogicLowerer
from glam.frontend.lark.parser import GlamParser
from glam.ir import logic_nodes as lgc
from glam.ir.glam_nodes import Literal
from glam.passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from glam.passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from glam.passes.passes import PassContext, run_pipeline


def _analyze(source: str, *args):
    """Lower ``source`` to the Logic IR as the runtime does, then analyze it."""
    context = PassContext(args)
    function = run_pipeline(
        (EagerExprHoisting(), LivenessAnalysisPass()),
        GlamParser().parse_glam(source),
        context,
    )
    lowered = LogicLowerer()(function, args, context.get_result(LivenessAnalysisPass))
    analysis = FillAnalysis(
        logic_build_cfg(lowered), dict(zip(lowered.args, args, strict=True))
    )
    analysis.analyze()
    return lowered, analysis


def _block_output(analysis: FillAnalysis, statement: lgc.LogicNode):
    """The fill state at the end of the CFG block containing ``statement``."""
    (block,) = (
        block
        for block in analysis.cfg.blocks.values()
        if any(stmt is statement for stmt in block.statements)
    )
    return analysis.output_states[block.id]


def test_literal_derived_eager_fills_are_static():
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
    values, result, _ = function.bodies
    assert isinstance(values, lgc.EagerQuery)
    assert isinstance(result, lgc.Plan)

    plan_fills = analysis.logic_plan_arg_fill_dict[id(result)]
    assert plan_fills[lgc.Alias("values")] == StaticFill(2.0)
    # Finch Logic makes computed plan fills dynamic, so a kernel is not
    # specialized on (and recompiled for) every distinct fill value.
    result_fill = _block_output(analysis, result)[lgc.Alias("result")]
    assert is_dynamic(result_fill)
    assert result_fill.value == 5.0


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
    result = function.bodies[-2]
    assert isinstance(result, lgc.Plan)
    value = lgc.Alias("value")
    assert analysis.logic_plan_arg_fill_dict[id(result)][value] == StaticFill(2.0)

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
    result = function.bodies[-2]
    assert isinstance(result, lgc.Plan)
    assert is_dynamic(analysis.logic_plan_arg_fill_dict[id(result)][value])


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
    loop = next(body for body in function.bodies if isinstance(body, lgc.While))
    update = loop.bodies[0]
    assert isinstance(update, lgc.Plan)
    # The update reads the join of the initial fill and the back-edge fill.
    assert is_dynamic(analysis.logic_plan_arg_fill_dict[id(update)][lgc.Alias("value")])


def test_plan_arguments_use_the_join_of_fills_across_the_program():
    function, analysis = _analyze(
        """
        function f(n, source, cond)
            distance[i] = full(n[], Inf)
            distance[i] = where(equal(arange(n[]), source[]), 0.0, distance[i])
            if cond[]
                result[i] = distance[i] + 1.0
            else
                result[i] = distance[i] + 2.0
            end
            return result
        end
        """,
        finch.Scalar(4),
        finch.Scalar(0),
        finch.Scalar(True),
    )
    initial, _, update, branch, _ = function.bodies
    assert isinstance(initial, lgc.EagerQuery)
    assert isinstance(update, lgc.Plan)
    assert isinstance(branch, lgc.IfElse)
    (read,) = branch.if_bodies

    distance = lgc.Alias("distance")
    # The update reads distance as StaticFill(inf) but makes it dynamic for
    # the plan that reads it next, so both plans use the dynamic fill.
    plan_fills = analysis.logic_plan_arg_fill_dict
    assert is_dynamic(plan_fills[id(update)][distance])
    assert plan_fills[id(update)][distance] == plan_fills[id(read)][distance]


def test_metadata_is_available_on_every_ir_node():
    literal = Literal(0, metadata=(("test.key", "value"),))
    assert literal.metadata == (("test.key", "value"),)
    assert literal.get_metadata("test.key") == "value"
    assert literal.get_metadata("missing", 0) == 0


def test_logic_plan_arg_fill_dict_use_the_state_where_each_plan_starts():
    limit = finch.ConstantScalar(2)
    lowered, analysis = _analyze(
        """
        function f(limit)
            t[] = 0
            while t[] < limit[]
                t[] = t[] + 1
            end
            return t
        end
        """,
        limit,
    )
    plan_fills = analysis.logic_plan_arg_fill_dict

    initialization = lowered.bodies[0]
    loop = lowered.bodies[1]
    assert isinstance(initialization, lgc.Plan)
    assert isinstance(loop, lgc.While)
    update = loop.bodies[0]
    assert isinstance(update, lgc.Plan)

    t = lgc.Alias("t")
    initialization_fills = plan_fills[id(initialization)]
    assert t not in initialization_fills
    assert initialization_fills[lowered.args[0]] == StaticFill(2)
    # At the loop body, t joins its initial value with the back-edge update.
    assert is_dynamic(plan_fills[id(update)][t])
