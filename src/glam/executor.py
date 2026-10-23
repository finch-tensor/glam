from dataclasses import replace

from finch import finch_notation as ntn
from finch.algebra import Tensor

from .backend.interpreter import GlamInterpreter
from .backend.julia_module import GlamJuliaModule
from .compile.assembly_lowerer import AssemblyLowerer
from .compile.notation_lowerer import NotationKernel, NotationLowerer
from .frontend.lark.parser import GlamParser
from .ir import assembly_nodes as asm
from .ir import core_nodes as glm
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
from .passes.core_normalize.remove_read_write_overlap import (
    RemoveReadWriteOverlapPass,
)
from .passes.core_optimize.active_set import ActiveSetPass
from .passes.core_optimize.copy_propagation import CopyPropagation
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
    InferInplaceOps(),
    RemoveReadWriteOverlapPass(),
    LoopInvariantCodeMotion(),
    DuplicateConstructorAnalysisPass(),
    DuplicateConstructorElimination(),
    ScalarExprHoisting(),
)


CORE_STATIC_PIPELINE: tuple[Pass[glm.Function], ...] = (
    *NORMALIZATION_PIPELINE,
    CopyPropagation(),
    DeadCodeEliminationPass(),
    LoopOrderingPass(),
    IdentifyMasksPass(),
    LivenessAnalysisPass(),
    VerifyCustomConstructors(),
)


CORE_STATIC_WITH_OPT_PIPELINE: tuple[Pass[glm.Function], ...] = (
    *NORMALIZATION_PIPELINE,
    LoopAnalysisPass(),
    LoopDependenceAnalysisPass(),
    ActiveSetPass(),
    LoopAnalysisPass(),
    LoopDependenceAnalysisPass(),
    PushPullAnalysisPass(),
    InsertPushPullTraversal(),
    LoopInvariantCodeMotion(),
    DuplicateConstructorAnalysisPass(),
    DuplicateConstructorElimination(),
    CopyPropagation(),
    DeadCodeEliminationPass(),
    LoopOrderingPass(),
    IdentifyMasksPass(),
    LivenessAnalysisPass(),
    VerifyCustomConstructors(),
)

# Run on the Finch Notation function of each kernel block independently.
NOTATION_PIPELINE: tuple[Pass[ntn.Function], ...] = ()


class GlamExecutor:
    """Entry point for a GLAM program, which is compiled ahead of its calls
    since every format is declared."""

    def __init__(
        self, program: str, optimize: bool = False, use_interpreter: bool = True
    ):
        """optimize selects CORE_STATIC_WITH_OPT_PIPELINE over CORE_STATIC_PIPELINE.

        use_interpreter runs the compiled program with GlamInterpreter, and
        otherwise as a generated Julia module, which never returns to Python
        until the program does.
        """
        core_static_pipeline = (
            CORE_STATIC_WITH_OPT_PIPELINE if optimize else CORE_STATIC_PIPELINE
        )
        self.source_program, self.formats = GlamParser().parse_glam(program)
        self.context = GlamPassContext(self.source_program, self.formats)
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
