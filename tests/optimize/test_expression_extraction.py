from glam.frontend.ir.parser import GlamParser
from glam.nodes import Access, Einsum
from glam.optimize.expression_extraction import ExpressionExtraction


def test_expression_extraction_materializes_if_and_while_conditions():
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

    cfg = ExpressionExtraction()(function)
    scalar_condition_blocks = [
        block
        for block in cfg.blocks.values()
        if len(block.statements) == 1
        and isinstance(block.statements[0], Access)
        and block.statements[0].tns.name.startswith("#condition#")
    ]

    assert len(scalar_condition_blocks) == 2
    for condition_block in scalar_condition_blocks:
        assert len(condition_block.predecessors) == 1
        predecessor = condition_block.predecessors[0]
        assert isinstance(predecessor.statements[-1], Einsum)
        assert predecessor.statements[-1].tns.name == condition_block.statements[0].tns.name
