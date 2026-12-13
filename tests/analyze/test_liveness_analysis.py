from glam.passes.cfg_builder import CoreCFGBuilder
from glam.passes.core_analyze.liveness_analysis import (
    LivenessAnalysis,
    LivenessAnalysisPass,
    get_definitions_in_stmt,
    get_variables_in_stmt,
)
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Alias
from glam.passes.passes import GlamPassContext

PROGRAM = """
function f(A, B)
    C[] = 0
    D[] = 0
    C[] = A[]
    D[] = C[] + B[]
    return D
end

A: Scalar(0)
B: Scalar(0)
C: Scalar(0)
D: Scalar(0)
"""


def _kernel_block(cfg):
    (block,) = [
        block for block in cfg.blocks.values() if cfg.is_kernel_block(block)
    ]
    return block


def test_liveness_tracks_einsum_uses_and_definitions():
    function, formats = GlamParser().parse_glam(PROGRAM)

    cfg = CoreCFGBuilder.build(function)
    analysis = LivenessAnalysis(cfg)
    analysis.analyze()

    # The output state of a backward analysis holds at the start of a block.
    kernel = _kernel_block(cfg)
    assert set(analysis.output_states[kernel.id]) == {Alias("A"), Alias("B")}


def test_liveness_pass_records_live_out_by_block():
    function, formats = GlamParser().parse_glam(PROGRAM)

    context = GlamPassContext(function, formats)
    assert LivenessAnalysisPass().run(function, context) is function

    # Both Einsums are in one kernel block.
    kernel = _kernel_block(context.cfg)
    live_out = context.get_result(LivenessAnalysisPass)
    assert live_out[kernel.id] == {Alias("D")}


def test_initialize_defines_its_alias_and_reads_its_shape():
    function, _ = GlamParser().parse_glam(
        """
        function f(A, n)
            nA0 = size(A, 0)
            B = Tensor(nA0, n)
            B[0, 0] = 1.0
            return B
        end

        A: Tensor(Dense(Element(0.0)))
        n: Scalar(0)
        B: Tensor(Dense(Dense(Element(0.0))))
        nA0: Scalar(0)
        """
    )

    _, initialize, index_assign, _ = function.body.bodies
    assert get_definitions_in_stmt(initialize) == {Alias("B")}
    assert get_variables_in_stmt(initialize) == {Alias("nA0"), Alias("n")}
    # An index assignment updates the rest of its alias.
    assert get_definitions_in_stmt(index_assign) == {Alias("B")}
    assert get_variables_in_stmt(index_assign) == {Alias("B")}
