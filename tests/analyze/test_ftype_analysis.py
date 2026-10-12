import finch
import numpy as np
from finch.algebra import StaticFill, ftype, is_dynamic
from finch.tensor import BufferizedNDArrayFType

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_analyze.fill_analysis import FillAnalysisPass
from glam.passes.core_analyze.ftype_analysis import FTypeAnalysisPass
from glam.passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from glam.passes.core_analyze.reduction_init_analysis import ReductionInitAnalysis
from glam.passes.core_normalize.eager_expr_hoisting import EagerExprHoisting
from glam.passes.passes import GlamPassContext, run_pipeline


def _analyze(source: str, *args):
    source_program = GlamParser().parse_glam(source)
    context = GlamPassContext(source_program, args)
    run_pipeline(
        (
            EagerExprHoisting(),
            LivenessAnalysisPass(),
            ReductionInitAnalysis(),
            FillAnalysisPass(),
            FTypeAnalysisPass(),
        ),
        source_program,
        context,
    )
    return context.get_result(FTypeAnalysisPass)


def test_defined_tensors_are_dense_with_the_element_type_of_their_args():
    block_ftypes = _analyze(
        """
        function f(A, G)
            C[i] = A[i]
            D[j] min= C[i] + G[i, j]
            return D
        end
        """,
        finch.asarray(np.array([1], dtype=np.int32)),
        finch.asarray(np.array([[1]], dtype=np.int32)),
    )

    (ftypes,) = block_ftypes.values()
    A, G, C, D = (glm.Alias(name) for name in "AGCD")
    assert list(ftypes)[:2] == [A, G]
    for alias in (C, D):
        assert isinstance(ftypes[alias], BufferizedNDArrayFType)
        assert ftypes[alias].element_type == ftype(np.int32)
        assert ftypes[alias].ndim == 1
    assert ftypes[D].fill_value == StaticFill(np.iinfo(np.int32).max)


def test_eager_results_are_typed_for_the_blocks_which_read_them():
    block_ftypes = _analyze(
        """
        function f(n)
            values[i] = full(n[], 2.0)
            result[i] = values[i] + 3.0
            return result
        end
        """,
        finch.Scalar(4),
    )

    (ftypes,) = block_ftypes.values()
    values, result = glm.Alias("values"), glm.Alias("result")
    assert isinstance(ftypes[values], BufferizedNDArrayFType)
    assert ftypes[values].element_type == ftype(np.float64)
    assert ftypes[values].fill_value == StaticFill(2.0)
    assert ftypes[result].element_type == ftype(np.float64)
    assert is_dynamic(ftypes[result].fill_value)
