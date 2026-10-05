from glam.passes.cfg_builder import glam_build_cfg
from glam.passes.core_analyze.liveness_analysis import LivenessAnalysis
from glam.frontend.lark.parser import GlamParser
from glam.ir.glam_nodes import Alias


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

    cfg = glam_build_cfg(function)
    analysis = LivenessAnalysis(cfg)
    analysis.analyze()

    function_entry = cfg.entry_block.successors[0]
    assert set(analysis.output_states[function_entry.id]) == {Alias("A"), Alias("B")}
