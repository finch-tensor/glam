from glam.passes.cfg_builder import CoreCFGBuilder
from glam.passes.core_analyze.liveness_analysis import (
    LivenessAnalysis,
    LivenessAnalysisPass,
)
from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import Alias
from glam.passes.passes import GlamPassContext


def test_liveness_tracks_einsum_uses_and_definitions():
    function = GlamParser().parse_glam(
        """
        function f(A, B)
            C[] = A[]
            D[] = C[] + B[]
            return D
        end
        """
    )

    cfg = CoreCFGBuilder.build(function)
    analysis = LivenessAnalysis(cfg)
    analysis.analyze()

    function_entry = cfg.entry_block.successors[0]
    assert set(analysis.output_states[function_entry.id]) == {Alias("A"), Alias("B")}


def test_liveness_pass_records_live_out_by_block():
    function = GlamParser().parse_glam(
        """
        function f(A, B)
            C[] = A[]
            D[] = C[] + B[]
            return D
        end
        """
    )

    context = GlamPassContext(function)
    assert LivenessAnalysisPass().run(function, context) is function

    # Both Einsums are in the block after the entry.
    function_entry = context.cfg.entry_block.successors[0]
    live_out = context.get_result(LivenessAnalysisPass)
    assert live_out[function_entry.id] == {Alias("D")}
