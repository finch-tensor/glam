import finch
from finch.algebra import StaticFill, is_dynamic

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_analyze.reduction_init_analysis import ReductionInitAnalysis
from glam.passes.core_analyze.fill_analysis import FillAnalysis
from glam.passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from glam.passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from glam.passes.passes import GlamPassContext, run_pipeline


def _analyze(source: str, *args):
    """Find the kernel blocks of source as the runtime does, then analyze it.
    Block results are keyed by block id."""
    source_program = GlamParser().parse_glam(source)
    context = GlamPassContext(source_program, args)
    function = run_pipeline(
        (
            EagerExprHoisting(),
            LivenessAnalysisPass(),
            ReductionInitAnalysis(),
        ),
        source_program,
        context,
    )
    analysis = FillAnalysis(
        context.cfg,
        dict(zip(function.args, args, strict=True)),
        context.get_result(LivenessAnalysisPass),
        context.get_result(ReductionInitAnalysis),
    )
    analysis.analyze()
    return function, analysis


def _block_id(analysis: FillAnalysis, statement: glm.Node) -> str:
    """The id of the CFG block containing statement."""
    (block,) = (
        block
        for block in analysis.cfg.blocks.values()
        if any(stmt is statement for stmt in block.statements)
    )
    return block.id


def _block_output(analysis: FillAnalysis, statement: glm.Node):
    """The fill state at the end of the CFG block containing statement."""
    return analysis.output_states[_block_id(analysis, statement)]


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
    values, result, _ = function.body.bodies
    assert isinstance(values, glm.Einsum)
    assert isinstance(result, glm.Einsum)

    block_fills = analysis.block_arg_fill_dict[_block_id(analysis, result)]
    assert block_fills[glm.Alias("values")] == StaticFill(2.0)
    # Computed block fills are dynamic, so a kernel is not
    # specialized on (and recompiled for) every distinct fill value.
    result_fill = _block_output(analysis, result)[glm.Alias("result")]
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
    result = function.body.bodies[-2]
    assert isinstance(result, glm.Einsum)
    value = glm.Alias("value")
    result_fills = analysis.block_arg_fill_dict[_block_id(analysis, result)]
    assert result_fills[value] == StaticFill(2.0)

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
    result = function.body.bodies[-2]
    assert isinstance(result, glm.Einsum)
    assert is_dynamic(analysis.block_arg_fill_dict[_block_id(analysis, result)][value])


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
    loop = next(body for body in function.body.bodies if isinstance(body, glm.While))
    update = loop.bodies[0]
    assert isinstance(update, glm.Einsum)
    # The update reads the join of the initial fill and the back-edge fill.
    update_fills = analysis.block_arg_fill_dict[_block_id(analysis, update)]
    assert is_dynamic(update_fills[glm.Alias("value")])


def test_block_arguments_use_the_join_of_fills_across_the_program():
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
    initial, _, update, _, branch, _ = function.body.bodies
    assert isinstance(initial, glm.Einsum)
    assert isinstance(update, glm.Einsum)
    assert isinstance(branch, glm.IfElse)
    (read,) = branch.if_bodies

    distance = glm.Alias("distance")
    # The update reads distance as StaticFill(inf) but makes it dynamic for
    # the block that reads it next, so both blocks use the dynamic fill.
    block_fills = analysis.block_arg_fill_dict
    assert is_dynamic(block_fills[_block_id(analysis, update)][distance])
    read_fills = block_fills[_block_id(analysis, read)]
    assert block_fills[_block_id(analysis, update)][distance] == read_fills[distance]


def test_metadata_is_available_on_every_ir_node():
    literal = glm.Literal(0, metadata=(("test.key", "value"),))
    assert literal.metadata == (("test.key", "value"),)
    assert literal.get_metadata("test.key") == "value"
    assert literal.get_metadata("missing", 0) == 0


def test_block_arg_fill_dict_uses_the_state_where_each_block_starts():
    limit = finch.ConstantScalar(2)
    function, analysis = _analyze(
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
    block_fills = analysis.block_arg_fill_dict

    initialization, _, loop, _ = function.body.bodies
    assert isinstance(initialization, glm.Einsum)
    assert isinstance(loop, glm.While)
    update = loop.bodies[0]
    assert isinstance(update, glm.Einsum)

    t = glm.Alias("t")
    initialization_fills = block_fills[_block_id(analysis, initialization)]
    assert t not in initialization_fills
    assert initialization_fills[function.args[0]] == StaticFill(2)
    # At the loop body, t joins its initial value with the back-edge update.
    assert is_dynamic(block_fills[_block_id(analysis, update)][t])
