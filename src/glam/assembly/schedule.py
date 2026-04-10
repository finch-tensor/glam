from finchlite.autoschedule import (
    LogicCompiler,
    DefaultLogicOptimizer,
    LogicExecutor,
    LogicNormalizer,
    LogicStandardizer,
    NotationGenerator,
    LogicNotationLowerer,
)
from finchlite.finch_logic import LogicEvaluator, LogicLoader
from finchlite.autoschedule.executor import extract_tensors
from finchlite.finch_logic import nodes as lgc
from finchlite.symbolic import ftype
from finchlite.finch_notation.stages import NotationLoader
from finchlite.algebra.tensor import TensorFType
from finchlite.finch_assembly import AssemblyLibrary
from finchlite.finch_logic import LogicLoader, compute_shape_vars
from finchlite.finch_notation import NotationInterpreter

from finch import (
    FinchJLTensor,
    FinchJLTensorFType,
)
from finch.compiler import FinchJLCompiler
from finch.scheduler import FinchJLLogicFormatter

# TODO: we need to use this eventually
class GlamFinchLogicComplier(LogicLoader):
    def __init__(
        self,
        ctx_load: NotationLoader | None = None,
        ctx_lower: LogicNotationLowerer | None = None,
    ):
        if ctx_load is None:
            ctx_load = NotationInterpreter()
        if ctx_lower is None:
            ctx_lower = NotationGenerator()
        self.ctx_load: NotationLoader = ctx_load
        self.ctx_lower: LogicNotationLowerer = ctx_lower

    def __call__(
        self, prgm: lgc.LogicStatement, bindings: dict[lgc.Alias, TensorFType]
    ) -> tuple[
        AssemblyLibrary,
        dict[lgc.Alias, TensorFType],
        dict[lgc.Alias, tuple[lgc.Field | None, ...]],
    ]:
        mod = self.ctx_lower(prgm, bindings)
        lib = self.ctx_load(mod)
        shape_vars = compute_shape_vars(prgm, bindings)
        return prgm, lib, bindings, shape_vars

# TODO: we need to use this eventually
class GlamFinchLogicExecutor(LogicEvaluator):
    def __init__(self, ctx: LogicLoader, verbose: bool = False):
        self.ctx: LogicLoader = ctx
        self.verbose: bool = verbose

    def __call__(
        self, prgm: lgc.LogicStatement, bindings: dict[lgc.Alias, FinchJLTensor]
    ):

        prgm, bindings = extract_tensors(prgm, bindings)
        binding_ftypes: dict[lgc.Alias, FinchJLTensorFType] = {
            var: ftype(val) for var, val in bindings.items()
        }

        prgm, mod, binding_ftypes, binding_idxs = self.ctx(prgm, binding_ftypes)

        bindings = dict(zip(binding_ftypes.keys(), bindings.values(), strict=False))

        binding_shapes = dict[lgc.Field | None, int]()
        for var, tns in bindings.items():
            for idx, dim in zip(binding_idxs[var], tns.shape, strict=True):
                if idx is not None:
                    binding_shapes[idx] = dim

        for var, tns_ftype in binding_ftypes.items():
            if var not in bindings:
                shape = tuple(binding_shapes.get(idx, 1) for idx in binding_idxs[var])
                bindings[var] = tns_ftype(shape)

        return (prgm, mod, bindings)


COMPILE_GLAM = LogicNormalizer(
    LogicExecutor(
        DefaultLogicOptimizer(
            LogicStandardizer(
                FinchJLLogicFormatter(LogicCompiler(FinchJLCompiler()))
            )
        )
    )
)
