from .frontend.parser import parse_glam
from .frontend.nodes import Alias
from .stages.optimize import optimize
from .stages.preprocess import construct_basic_blocks, perform_liveness_analysis
from .assembly.lowerer import Glam2FinchLogicLowerer
from .assembly import nodes as assembly

from finch import FinchJLTensor
import finchlite.finch_logic.nodes as lgc
import finchlite.finch_logic.stages as fl


class GlamCompiler:
    def __init__(self, scheduler: fl.LogicEvaluator):
        self.lowerer = Glam2FinchLogicLowerer(scheduler)

    def __call__(
        self, prgm_str: str, bindings: dict[Alias, FinchJLTensor], should_optimize: bool
    ) -> assembly.Function:
        glam_ir = parse_glam(prgm_str)

        if should_optimize:
            glam_ir = optimize(glam_ir)

        # Group consecutive Einsum statements into EinsumBasicBlocks
        # and perform liveness analysis on the resulting CFG
        glam_ir = construct_basic_blocks(glam_ir)
        cfg_nodes_list = perform_liveness_analysis(glam_ir)

        lgc_bindings = {lgc.Alias(key.name): val for key, val in bindings.items()}
        glam_assembly = self.lowerer(glam_ir, lgc_bindings, cfg_nodes_list)
        return glam_assembly
