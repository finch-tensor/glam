import finch
import numpy as np

from glam.frontend.lark.parser import GlamParser
from glam.passes.core_analyze.element_type_analysis import ElementTypeAnalysisPass
from glam.passes.passes import PassContext


def test_reductions_start_from_the_init_of_their_element_type():
    function = GlamParser().parse_glam(
        """
        function f(A, G)
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end
        """
    )
    context = PassContext(
        function,
        (
            finch.asarray(np.array([1], dtype=np.int32)),
            finch.asarray(np.array([[1]], dtype=np.int32)),
        ),
    )
    ElementTypeAnalysisPass().run(function, context)

    # Both Einsums are in the block after the entry, and only the reduction
    # has an init, which comes from the element type.
    function_entry = context.cfg.entry_block.successors[0]
    assert context.get_result(ElementTypeAnalysisPass) == {
        function_entry.id: (None, np.iinfo(np.int32).max)
    }
