from dataclasses import replace
from numbers import Real
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import Tensor

from .backend.interpreter import GlamInterpreter
from .backend.julia_module import GlamJuliaModule
from .compile.assembly_lowerer import AssemblyLowerer
from .compile.notation_lowerer import NotationKernel, NotationLowerer
from .frontend.lark.parser import GlamParser
from .ir import assembly_nodes as asm
from .ir import core_nodes as glm
from .passes.core_analyze.delta_stepping_analysis import DeltaSteppingAnalysisPass
from .passes.core_analyze.duplicate_constructors import (
    DuplicateConstructorAnalysisPass,
)
from .passes.core_analyze.identify_masks import IdentifyMasksPass
from .passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from .passes.core_analyze.loop_analysis import LoopAnalysisPass
from .passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from .passes.core_analyze.push_pull_analysis import PushPullAnalysisPass
from .passes.core_analyze.verify_custom_constructors import VerifyCustomConstructors
from .passes.core_normalize.scalar_expr_hoisting import ScalarExprHoisting
from .passes.core_normalize.infer_inplace_ops import InferInplaceOps
from .passes.core_normalize.lower_fixpoint_loops import LowerFixpointLoops
from .passes.core_normalize.lower_structural_ops import LowerStructuralOps
from .passes.core_normalize.remove_read_write_overlap import (
    RemoveReadWriteOverlapPass,
)
from .passes.core_analyze.identify_monotonic_semiring_einsum_expr import (
    IdentifyMonotonicSemiringEinsumExpr,
)
from .passes.core_analyze.reusable_copies import ReusableCopiesAnalysisPass
from .passes.core_optimize.active_set import ActiveSetPass
from .passes.core_optimize.copy_propagation import CopyPropagation
from .passes.core_optimize.delta_stepping import (
    DELTA_STEPPING_DELTA,
    DeltaSteppingPass,
)
from .passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from .passes.core_optimize.duplicate_constructor_elimination import (
    DuplicateConstructorElimination,
)
from .passes.core_optimize.insert_push_pull_traversal import InsertPushPullTraversal
from .passes.core_optimize.loop_invariant_code_motion import LoopInvariantCodeMotion
from .passes.core_optimize.loop_ordering import LoopOrderingPass
from .passes.passes import (
    GlamPassContext,
    NotationPassContext,
    Pass,
    run_pipeline,
)


NORMALIZATION_PIPELINE: tuple[Pass[glm.Function], ...] = (
    LowerStructuralOps(),
    InferInplaceOps(),
    RemoveReadWriteOverlapPass(),
    LoopInvariantCodeMotion(),
    DuplicateConstructorAnalysisPass(),
    DuplicateConstructorElimination(),
    ScalarExprHoisting(),
)


# The passes after the optimizations, which every pipeline runs. Fixpoint
# loops are lowered last, as the passes after only annotate or analyze.
FINALIZATION_PIPELINE: tuple[Pass[glm.Function], ...] = (
    LoopInvariantCodeMotion(),
    DuplicateConstructorAnalysisPass(),
    DuplicateConstructorElimination(),
    CopyPropagation(),
    DeadCodeEliminationPass(),
    LowerFixpointLoops(),
    LoopOrderingPass(),
    IdentifyMasksPass(),
    LivenessAnalysisPass(),
    VerifyCustomConstructors(),
)


ACTIVE_SET = "active-set"
PUSH_PULL = "push-pull"
DELTA_STEP = "delta-step"
OPTIMIZATIONS = (ACTIVE_SET, PUSH_PULL, DELTA_STEP)


def parse_optimizations(optimize: str) -> frozenset[str]:
    """The optimizations a comma separated optimize string names, where all
    names every optimization and an empty string none."""
    names = {name.strip() for name in optimize.split(",") if name.strip()}
    if "all" in names:
        names = (names - {"all"}) | set(OPTIMIZATIONS)
    unknown = names - set(OPTIMIZATIONS)
    if unknown:
        raise ValueError(
            f"Unknown optimizations {sorted(unknown)}, expected all or any of "
            f"{', '.join(OPTIMIZATIONS)}"
        )
    return frozenset(names)


# The metadata keys the passes read.
METADATA_KEYS = (DELTA_STEPPING_DELTA,)


def check_metadata(metadata: dict[str, Any]) -> None:
    """Raise a ValueError unless metadata holds only known keys with valid
    values."""
    unknown = set(metadata) - set(METADATA_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown metadata {sorted(unknown)}, expected any of "
            f"{', '.join(METADATA_KEYS)}"
        )
    delta = metadata.get(DELTA_STEPPING_DELTA)
    if delta is not None and (
        isinstance(delta, bool) or not isinstance(delta, Real) or not delta > 0
    ):
        raise ValueError(
            f"{DELTA_STEPPING_DELTA} must be a positive number, got {delta!r}"
        )


def core_pipeline(optimizations: frozenset[str]) -> tuple[Pass[glm.Function], ...]:
    """The core pipeline which applies optimizations."""
    passes: list[Pass[glm.Function]] = [*NORMALIZATION_PIPELINE]
    if DELTA_STEP in optimizations:
        passes += [DeltaSteppingAnalysisPass(), DeltaSteppingPass()]
    if ACTIVE_SET in optimizations:
        passes += [
            LoopAnalysisPass(),
            LoopDependenceAnalysisPass(),
            ReusableCopiesAnalysisPass(),
            IdentifyMonotonicSemiringEinsumExpr(),
            ActiveSetPass(),
        ]
    if PUSH_PULL in optimizations:
        passes += [
            LoopAnalysisPass(),
            LoopDependenceAnalysisPass(),
            PushPullAnalysisPass(),
            InsertPushPullTraversal(),
        ]
    return (*passes, *FINALIZATION_PIPELINE)


CORE_STATIC_PIPELINE = core_pipeline(frozenset())
CORE_STATIC_WITH_OPT_PIPELINE = core_pipeline(frozenset(OPTIMIZATIONS))

# Run on the Finch Notation function of each kernel block independently.
NOTATION_PIPELINE: tuple[Pass[ntn.Function], ...] = ()


class GlamExecutor:
    """Entry point for a GLAM program, which is compiled ahead of its calls
    since every format is declared."""

    def __init__(
        self,
        program: str,
        optimize: str = "",
        use_interpreter: bool = True,
        metadata: dict[str, Any] | None = None,
    ):
        """optimize is a comma separated string of the optimizations to apply,
        active-set, push-pull and delta-step, or all of them with all.

        use_interpreter runs the compiled program with GlamInterpreter, and
        otherwise as a generated Julia module, which never returns to Python
        until the program does.

        metadata tunes the passes, with the keys
            delta_stepping_delta: the width of the buckets of delta-step,
                which otherwise is the mean weight of the graph.
        """
        metadata = metadata or {}
        check_metadata(metadata)
        core_static_pipeline = core_pipeline(parse_optimizations(optimize))
        self.source_program, self.formats = GlamParser().parse_glam(program)
        self.context = GlamPassContext(
            self.source_program, self.formats, metadata=metadata
        )
        self.core_program = run_pipeline(
            core_static_pipeline, self.source_program, self.context
        )
        self.compiled = self._compile()
        self.interpreter = GlamInterpreter() if use_interpreter else None
        self.julia_module = (
            None
            if use_interpreter
            else GlamJuliaModule(self.compiled, self.context.formats)
        )

    def _split_args(
        self, args: dict[str, list[Tensor]]
    ) -> tuple[tuple[Tensor, ...], dict[glm.Alias, Tensor]]:
        program = self.core_program
        name = program.name.val
        expected = [alias.name for alias in program.args]
        if not isinstance(args, dict) or sorted(args) != sorted(expected):
            raise TypeError(
                f"{name} expects a dict of the arguments {expected}, got {args!r}"
            )
        values = []
        transposes = {}
        for alias in program.args:
            tensors = args[alias.name]
            fmt = self.formats[alias]
            self._check_arg(alias, tensors, fmt)
            values.append(tensors[0])
            if len(tensors) == 2:
                transposes[alias] = tensors[1]
        return tuple(values), transposes

    @staticmethod
    def _check_arg(alias: glm.Alias, tensors: list, fmt) -> None:
        """Raise a TypeError unless tensors is the tensor of the argument
        alias of format fmt, followed by its transpose if it is a matrix."""
        if not isinstance(tensors, list) or not tensors:
            raise TypeError(f"{alias.name} must be a non-empty list of tensors")
        if any(not isinstance(tensor, Tensor) for tensor in tensors):
            raise TypeError(f"{alias.name} must be given Finch tensors")
        if len(tensors) > (2 if fmt.ndim == 2 else 1):
            raise TypeError(
                f"{alias.name} takes one tensor, or a matrix and its transpose,"
                f" got {len(tensors)}"
            )
        arg = tensors[0]
        if len(arg.shape) != fmt.ndim:
            raise TypeError(
                f"{alias.name} must have {fmt.ndim} dimensions, got {arg.ftype}"
            )
        if fmt.ndim == 0 and arg.ftype != fmt:
            raise TypeError(f"{alias.name} must have format {fmt}, got {arg.ftype}")
        if len(tensors) == 2 and tuple(tensors[1].shape) != tuple(arg.shape)[::-1]:
            raise TypeError(
                f"The transpose of {alias.name} must have shape"
                f" {tuple(arg.shape)[::-1]}, got {tuple(tensors[1].shape)}"
            )
        if len(tensors) == 2 and tensors[1].ftype != arg.ftype:
            raise TypeError(
                f"The transpose of {alias.name} must have format {arg.ftype},"
                f" got {tensors[1].ftype}"
            )

    def _compile(self) -> asm.Function:
        program = self.core_program
        ftypes = self.context.formats
        live_out = self.context.get_result(LivenessAnalysisPass)
        kernels = NotationLowerer()(program, live_out, ftypes)
        kernels = {
            block_id: self._run_notation_pipeline(kernel)
            for block_id, kernel in kernels.items()
        }
        return AssemblyLowerer()(program, kernels, ftypes, live_out)

    def _run_notation_pipeline(self, kernel: NotationKernel) -> NotationKernel:
        # Each kernel gets its own context, so no pass sees the results of
        # another kernel.
        context = NotationPassContext()
        function = run_pipeline(NOTATION_PIPELINE, kernel.function, context)
        return replace(kernel, function=function)

    def __call__(self, args: dict[str, list[Tensor]]):
        values, transposes = self._split_args(args)
        if self.julia_module is not None:
            return self.julia_module(*values, transposes=transposes)
        return self.interpreter(self.compiled, *values, transposes=transposes)
