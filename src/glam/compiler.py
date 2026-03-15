from .frontend.parser import parse_glam
from .frontend.nodes import Alias
from .stages.optimize import optimize
from .stages.preprocess import construct_basic_blocks, perform_liveness_analysis
from .assembly.lowerer import Glam2FinchLogicLowerer
from .assembly.interpreter import GlamInterpreter

from finch import FinchJLTensor
import finchlite.finch_logic.nodes as lgc
import finchlite.finch_logic.stages as fl


class GlamCompiler:
    def __init__(self, scheduler: fl.LogicEvaluator):
        self.lower = Glam2FinchLogicLowerer()
        self.interpreter = GlamInterpreter(scheduler)

    def __call__(
        self, prgm_str: str, bindings: dict[Alias, FinchJLTensor], should_optimize: bool
    ):
        glam_ir = parse_glam(prgm_str)

        # Group consecutive Einsum statements into EinsumBasicBlocks.
        glam_ir = construct_basic_blocks(glam_ir)
        cfg_nodes_map = perform_liveness_analysis(glam_ir)

        if should_optimize:
            glam_ir = optimize(glam_ir)

        fl_bindings = {lgc.Alias(key.name): val for key, val in bindings.items()}
        glam_assembly = self.lower(glam_ir, fl_bindings)
        return self.interpreter(glam_assembly, fl_bindings)
