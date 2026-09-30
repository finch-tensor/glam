from glam.frontend.ir.parser import GlamParser
from glam.nodes import Access, Break, Continue, Einsum, IfElse, While
from glam.normalize.condition_extraction import ConditionExtraction


def test_condition_extraction_materializes_if_and_while_conditions():
    function = GlamParser().parse_glam(
        """
        function f(A, N)
            while A[] < N[]
                if A[] < N[]
                    continue
                else
                    break
                end
            end
            return A
        end
        """
    )

    extracted = ConditionExtraction()(function)

    initial_condition, while_loop, _ = extracted.body.bodies
    assert isinstance(initial_condition, Einsum)
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.cond, Access)
    assert initial_condition.tns == while_loop.cond.tns

    if_condition, if_else = while_loop.bodies
    assert isinstance(if_condition, Einsum)
    assert isinstance(if_else, IfElse)
    assert isinstance(if_else.cond, Access)
    assert if_condition.tns == if_else.cond.tns

    continue_condition, continue_ = if_else.if_bodies
    assert isinstance(continue_condition, Einsum)
    assert isinstance(continue_, Continue)
    assert continue_condition.tns == while_loop.cond.tns
    assert isinstance(if_else.else_bodies[0], Break)


def test_condition_extraction_refreshes_while_condition_on_back_edges():
    function = GlamParser().parse_glam(
        """
        function f(A, N)
            while A[] < N[]
                A[] = A[] + 1
            end
            return A
        end
        """
    )

    extracted = ConditionExtraction()(function)
    initial_condition, while_loop, _ = extracted.body.bodies
    assert isinstance(initial_condition, Einsum)
    assert isinstance(while_loop, While)
    assert isinstance(while_loop.bodies[-1], Einsum)
    assert while_loop.bodies[-1].tns == initial_condition.tns
