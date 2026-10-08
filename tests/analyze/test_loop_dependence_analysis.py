from glam.frontend.lark.parser import GlamParser
from glam.ir.glam_nodes import Alias, Einsum, While
from glam.passes.core_analyze.loop_analysis import LoopAnalysisPass
from glam.passes.core_analyze.loop_dependence_analysis import (
    LoopDependenceAnalysisPass,
)
from glam.passes.passes import PassContext, run_pipeline


def _loop_dependence(source: str):
    function = GlamParser().parse_glam(source)
    context = PassContext()
    pipeline = (LoopAnalysisPass(), LoopDependenceAnalysisPass())
    assert run_pipeline(pipeline, function, context) is function
    return function, context.get_result(LoopDependenceAnalysisPass)


def test_loop_dependent_args_of_nested_loops():
    function, info = _loop_dependence(
        """
        function f(A, B, N)
            C[] = A[]
            while C[] < N[]
                D[] = C[] + B[]
                while D[] < N[]
                    D[] = D[] + C[]
                end
                C[] = D[]
            end
            return C
        end
        """
    )
    before, outer = function.body.bodies[:2]
    assert isinstance(before, Einsum) and isinstance(outer, While)
    outer_stmt, inner, _ = outer.bodies
    assert isinstance(inner, While)
    (inner_stmt,) = inner.bodies

    assert info.get_loop_dependent_args(before) == set()
    assert info.get_loop_dependent_args(outer_stmt) == {Alias("C")}
    # C is only defined by the outer loop, so the inner loop sees it as invariant.
    assert info.get_loop_dependent_args(inner_stmt) == {Alias("D")}

    assert info.is_defined_outside_loop(outer_stmt, Alias("C"))
    assert not info.is_defined_outside_loop(outer_stmt, Alias("D"))
    assert info.is_defined_outside_loop(inner_stmt, Alias("D"))
    assert not info.is_defined_outside_loop(before, Alias("A"))
