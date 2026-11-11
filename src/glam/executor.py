from dataclasses import replace
from numbers import Real
from pathlib import Path
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import Tensor

from .backend.interpreter import GlamInterpreter
from .backend.julia_module import GlamJuliaModule
from .compile.assembly_lowerer import AssemblyLowerer
from .compile.julia_lowerer import JuliaLowerer
from .compile.notation_lowerer import NotationKernel, NotationLowerer
from .frontend.lark.parser import GlamParser
from .ir import assembly_nodes as asm
from .ir import core_nodes as glm
from .passes.core_analyze.delta_stepping_analysis import DeltaSteppingAnalysisPass
from .passes.core_analyze.duplicate_copies import DuplicateCopiesAnalysisPass
from .passes.core_analyze.duplicate_constructors import (
    DuplicateConstructorAnalysisPass,
)
from .passes.core_analyze.fixpoint_inputs import FixpointInputsAnalysisPass
from .passes.core_analyze.format_swapping_analysis import (
    FormatSwappingAnalysisPass,
)
from .passes.core_analyze.identify_full_overwrites import IdentifyFullOverwritesPass
from .passes.core_analyze.identify_masks import IdentifyMasksPass
from .passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from .passes.core_analyze.loop_analysis import LoopAnalysisPass
from .passes.core_analyze.loop_dependence_analysis import LoopDependenceAnalysisPass
from .passes.core_analyze.push_pull_analysis import (
    PUSH_PULL_TRANSPOSES,
    PushPullAnalysisPass,
)
from .passes.core_analyze.verify_custom_constructors import VerifyCustomConstructors
from .passes.core_normalize.scalar_expr_hoisting import ScalarExprHoisting
from .passes.core_normalize.infer_inplace_ops import InferInplaceOps
from .passes.core_normalize.lower_fixpoint_loops import LowerFixpointLoops
from .passes.core_normalize.lower_structural_ops import LowerStructuralOps
from .passes.core_normalize.lower_transposes import LowerTransposes
from .passes.core_normalize.normalize_semiring_einsums import (
    NormalizeSemiringEinsums,
)
from .passes.core_normalize.remove_read_write_overlap import (
    RemoveReadWriteOverlapPass,
)
from .passes.core_analyze.identify_monotonic_semiring_einsum_expr import (
    IdentifyMonotonicSemiringEinsumExpr,
)
from .passes.core_analyze.reusable_copies import ReusableCopiesAnalysisPass
from .passes.core_optimize.active_set import (
    ACTIVE_SET_EQUALITY_MODE,
    ACTIVE_SET_EQUALITY_MODES,
    ACTIVE_SET_EQUALITY_THRESHOLD,
    STRICT,
    ActiveSetPass,
)
from .passes.core_optimize.branch_sinking import BranchSinking
from .passes.core_optimize.copy_propagation import CopyPropagation
from .passes.core_optimize.delta_stepping import (
    DELTA_STEPPING_DELTA,
    DeltaSteppingPass,
)
from .passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from .passes.core_optimize.duplicate_copy_elimination import DuplicateCopyElimination
from .passes.core_optimize.duplicate_mask_elimination import DuplicateMaskElimination
from .passes.core_optimize.duplicate_constructor_elimination import (
    DuplicateConstructorElimination,
)
from .passes.core_optimize.format_swapping import (
    FORMAT_SWAP_DENSITY,
    FormatSwapping,
)
from .passes.core_optimize.inline_semiring_boolean_operands import (
    InlineSemiringBooleanOperands,
)
from .passes.core_optimize.insert_push_pull_traversal import InsertPushPullTraversal
from .passes.core_optimize.loop_invariant_code_motion import LoopInvariantCodeMotion
from .passes.core_optimize.loop_ordering import LoopOrderingPass
from .passes.core_optimize.specialize_count_einsums import SpecializeCountEinsums
from .passes.core_optimize.use_dense_nnz_counts import UseDenseNnzCounts
from .passes.notation_optimize.scalarization import Scalarization
from .passes.utils import is_permutation, nested_statements, transpose_perm
from .passes.assembly_optimize.insert_releases import InsertReleases
from .passes.passes import (
    GlamPassContext,
    NotationPassContext,
    Pass,
    PassContext,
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
    LoopAnalysisPass(),
    LoopDependenceAnalysisPass(),
    NormalizeSemiringEinsums(),
)


# The passes after the optimizations, which every pipeline runs. Format
# swapping estimates each write from its loop order, so the loops are ordered
# first, and runs before the cleanup, which drops the creations of the
# tensors it reads the extents of. The operands of booleans are inlined once
# format swapping has costed them. Transposes and fixpoint loops are lowered
# last, as the passes after only annotate or analyze, but for the cleanup of
# the copies the lowering duplicates, and the loops of the statements the
# passes since add are ordered. Reductions which only ask whether a tensor
# holds an entry read the positions it stores once its writes are final, so
# before sinking, and the counts of the dense tensors whose kernels count
# their entries read those counts once every count is final. Statements sink
# into branches once the branches are final, so the copies sinking makes are
# ordered too.
FINALIZATION_PIPELINE: tuple[Pass[glm.Function], ...] = (
    LoopInvariantCodeMotion(),
    DuplicateConstructorAnalysisPass(),
    DuplicateConstructorElimination(),
    LoopOrderingPass(),
    FormatSwappingAnalysisPass(),
    FormatSwapping(),
    # The buffers format swapping creates before each loop it swaps in move
    # out of the loops around it.
    LoopInvariantCodeMotion(),
    InlineSemiringBooleanOperands(),
    CopyPropagation(),
    DeadCodeEliminationPass(),
    LowerTransposes(),
    FixpointInputsAnalysisPass(),
    LowerFixpointLoops(),
    DuplicateCopiesAnalysisPass(),
    DuplicateCopyElimination(),
    DeadCodeEliminationPass(),
    SpecializeCountEinsums(),
    UseDenseNnzCounts(),
    BranchSinking(),
    LoopOrderingPass(),
    IdentifyMasksPass(),
    IdentifyFullOverwritesPass(),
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
METADATA_KEYS = (
    DELTA_STEPPING_DELTA,
    FORMAT_SWAP_DENSITY,
    ACTIVE_SET_EQUALITY_MODE,
    ACTIVE_SET_EQUALITY_THRESHOLD,
    PUSH_PULL_TRANSPOSES,
)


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
    density = metadata.get(FORMAT_SWAP_DENSITY)
    if density is not None and (
        isinstance(density, bool)
        or not isinstance(density, Real)
        or not 0 < density <= 1
    ):
        raise ValueError(
            f"{FORMAT_SWAP_DENSITY} must be a number in (0, 1], got {density!r}"
        )
    mode = metadata.get(ACTIVE_SET_EQUALITY_MODE, STRICT)
    if mode not in ACTIVE_SET_EQUALITY_MODES:
        raise ValueError(
            f"{ACTIVE_SET_EQUALITY_MODE} must be one of"
            f" {', '.join(ACTIVE_SET_EQUALITY_MODES)}, got {mode!r}"
        )
    threshold = metadata.get(ACTIVE_SET_EQUALITY_THRESHOLD)
    if mode == STRICT and threshold is not None:
        raise ValueError(
            f"{ACTIVE_SET_EQUALITY_THRESHOLD} is only taken by the threshold"
            f" modes, got {threshold!r} with {STRICT}"
        )
    if mode != STRICT and (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not threshold >= 0
    ):
        raise ValueError(
            f"{ACTIVE_SET_EQUALITY_THRESHOLD} must be a non-negative number"
            f" with {mode}, got {threshold!r}"
        )
    names = metadata.get(PUSH_PULL_TRANSPOSES)
    if names is not None and (
        not isinstance(names, (list, tuple))
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError(
            f"{PUSH_PULL_TRANSPOSES} must be a list of argument names,"
            f" got {names!r}"
        )


def check_transpose_candidates(
    program: glm.Function, formats: dict[glm.Alias, Any], names: list[str]
) -> None:
    """Raise a ValueError unless each of names is an argument of program
    of several dimensions."""
    matrices = {alias.name for alias in program.args if formats[alias].ndim > 1}
    unknown = [name for name in names if name not in matrices]
    if unknown:
        raise ValueError(
            f"{PUSH_PULL_TRANSPOSES} names {unknown}, expected arguments of"
            f" several dimensions among {sorted(matrices)}"
        )


def required_transposes(
    program: glm.Function, names: list[str]
) -> list[tuple[glm.Alias, tuple[int, ...]]]:
    """The (argument, perm) of each transpose of program of an argument
    names gives, which the caller must provide."""
    return list(
        dict.fromkeys(
            (statement.args[0], transpose_perm(statement))
            for statement in nested_statements(program.body.bodies)
            if isinstance(statement, glm.CustomConstructor)
            and statement.name == glm.Literal("transpose")
            and statement.args[0].name in names
        )
    )


def core_pipeline(optimizations: frozenset[str]) -> tuple[Pass[glm.Function], ...]:
    """The core pipeline which applies optimizations."""
    passes: list[Pass[glm.Function]] = list(NORMALIZATION_PIPELINE)
    if DELTA_STEP in optimizations:
        passes += [DeltaSteppingAnalysisPass(), DeltaSteppingPass()]
    if ACTIVE_SET in optimizations:
        passes += [
            LoopAnalysisPass(),
            LoopDependenceAnalysisPass(),
            ReusableCopiesAnalysisPass(),
            IdentifyMonotonicSemiringEinsumExpr(),
            ActiveSetPass(),
            # The masks of the entries a boolean argument stores are the
            # argument itself; reading it lets push-pull pull their marks
            # through its transpose.
            DuplicateMaskElimination(),
        ]
    if PUSH_PULL in optimizations:
        passes += [
            LoopAnalysisPass(),
            LoopDependenceAnalysisPass(),
            # Each candidate reads its operands as tensors, so their costs are
            # those of tensors, including those of the einsums ActiveSetPass
            # adds.
            NormalizeSemiringEinsums(),
            LoopAnalysisPass(),
            LoopDependenceAnalysisPass(),
            PushPullAnalysisPass(),
            InsertPushPullTraversal(),
        ]
    return (*passes, *FINALIZATION_PIPELINE)


CORE_STATIC_PIPELINE = core_pipeline(frozenset())
CORE_STATIC_WITH_OPT_PIPELINE = core_pipeline(frozenset(OPTIMIZATIONS))

# Run on the Finch Notation function of each kernel block independently.
NOTATION_PIPELINE: tuple[Pass[ntn.Function], ...] = (Scalarization(),)


def _check_transpose(name: str, arg: Tensor, pair: Any) -> None:
    """Raise a TypeError unless pair is (tensor, perm), the tensor being arg
    with its axes permuted by perm."""
    if not (
        isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], Tensor)
    ):
        raise TypeError(
            f"{name} takes its tensor followed by (tensor, perm) pairs,"
            f" got {pair!r}"
        )
    tensor, perm = pair
    perm = tuple(perm)
    if not is_permutation(perm, len(arg.shape)):
        raise TypeError(
            f"{perm} is not a permutation of the {len(arg.shape)} axes of"
            f" {name} other than the identity"
        )
    shape = tuple(arg.shape[axis] for axis in perm)
    if tuple(tensor.shape) != shape:
        raise TypeError(
            f"The transpose {perm} of {name} must have shape {shape},"
            f" got {tuple(tensor.shape)}"
        )
    if tensor.ftype != arg.ftype:
        raise TypeError(
            f"The transpose {perm} of {name} must have format {arg.ftype},"
            f" got {tensor.ftype}"
        )


def check_provided(name: str, tensors: Any) -> None:
    """Raise a TypeError unless tensors is a list of the tensor of the
    argument name followed by (tensor, perm) pairs, each the tensor with its
    axes permuted by perm, no perm given twice."""
    if not isinstance(tensors, list) or not tensors:
        raise TypeError(f"{name} must be a non-empty list of tensors")
    arg, *provided = tensors
    if not isinstance(arg, Tensor):
        raise TypeError(f"{name} must be given a Finch tensor")
    perms = set()
    for pair in provided:
        _check_transpose(name, arg, pair)
        perm = tuple(pair[1])
        if perm in perms:
            raise TypeError(f"{name} is given the transpose {perm} twice")
        perms.add(perm)


def transpose_table(
    arg: Tensor, provided: list[tuple[Tensor, tuple[int, ...]]]
) -> list[tuple[Tensor, tuple[int, ...], Tensor]]:
    """The (source, perm, target) triples of the transposes of arg provided,
    where target is source with its axes permuted by perm. Each of arg and the
    tensors provided is a transpose of each other one."""
    identity = tuple(range(len(arg.shape)))
    tensors = [(arg, identity), *((tensor, tuple(perm)) for tensor, perm in provided)]
    table = []
    for k, (source, source_perm) in enumerate(tensors):
        inverse = {axis: d for d, axis in enumerate(source_perm)}
        # A tensor may be provided as its own transpose, as a symmetric graph
        # is, so only an entry is skipped, not the tensors of others.
        for target, target_perm in tensors[:k] + tensors[k + 1 :]:
            perm = tuple(inverse[axis] for axis in target_perm)
            table.append((source, perm, target))
    return table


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
        active-set, push-pull and delta-step, or all of them with all. A
        tensor declared with the formats fmt1 | fmt2 is always kept in
        whichever suits its density in the loops writing it, and otherwise
        has its first format.

        use_interpreter runs the compiled program with GlamInterpreter, and
        otherwise as a generated Julia module, which never returns to Python
        until the program does.

        metadata tunes the passes, with the keys
            delta_stepping_delta: the width of the buckets of delta-step,
                which otherwise is the mean weight of the graph.
            format_swap_density: the fraction of the entries of a tensor
                which are not fill above which format swapping keeps it dense,
                0.01 by default.
            active_set_equality_mode: when active-set treats an entry as
                changed. strict, the default, counts any change,
                l1_norm_threshold a move by more than the threshold, and
                relative_threshold a move by more than the threshold times
                the absolute previous value.
            active_set_equality_threshold: the threshold of the threshold
                modes, a non-negative number they require.
            push_pull_transposes: the arguments whose transposes the caller
                provides, which push-pull then only reads through a
                transpose. Their transposes are never computed, so each call
                must provide them. Otherwise push-pull may read any loop
                invariant tensor through a transpose, computed when not
                provided.
        """
        metadata = metadata or {}
        check_metadata(metadata)
        core_static_pipeline = core_pipeline(parse_optimizations(optimize))
        parser = GlamParser()
        self.source_program, self.formats = parser.parse_glam(program)
        names = metadata.get(PUSH_PULL_TRANSPOSES, [])
        check_transpose_candidates(self.source_program, self.formats, names)
        self.context = GlamPassContext(
            self.source_program,
            self.formats,
            metadata=metadata,
            alternate_formats=parser.alternate_formats,
        )
        self.core_program = run_pipeline(
            core_static_pipeline, self.source_program, self.context
        )
        self.required_transposes = required_transposes(self.core_program, names)
        self.compiled = self._compile()
        self.interpreter = GlamInterpreter() if use_interpreter else None
        self.julia_module = (
            None
            if use_interpreter
            else GlamJuliaModule.from_function(self.compiled, self.context.formats)
        )

    def _split_args(
        self, args: dict[str, list]
    ) -> tuple[tuple[Tensor, ...], list[tuple[Tensor, tuple[int, ...], Tensor]]]:
        """The tensor of each argument, and the transposes the caller provided,
        as (source, perm, target) triples."""
        program = self.core_program
        name = program.name.val
        expected = [alias.name for alias in program.args]
        if not isinstance(args, dict) or sorted(args) != sorted(expected):
            raise TypeError(
                f"{name} expects a dict of the arguments {expected}, got {args!r}"
            )
        values = []
        transposes = []
        for alias in program.args:
            self._check_arg(alias, args[alias.name], self.formats[alias])
            arg, *provided = args[alias.name]
            values.append(arg)
            transposes.extend(transpose_table(arg, provided))
        self._check_required(values, transposes)
        return tuple(values), transposes

    def _check_required(
        self,
        values: list[Tensor],
        transposes: list[tuple[Tensor, tuple[int, ...], Tensor]],
    ) -> None:
        """Raise a TypeError unless transposes holds each transpose the
        program requires."""
        given = {(id(source), perm) for source, perm, _ in transposes}
        positions = {alias: k for k, alias in enumerate(self.core_program.args)}
        for alias, perm in self.required_transposes:
            if (id(values[positions[alias]]), perm) not in given:
                raise TypeError(
                    f"{alias.name} must be given its transpose {perm}, which"
                    f" {PUSH_PULL_TRANSPOSES} declares provided"
                )

    @staticmethod
    def _check_arg(alias: glm.Alias, tensors: list, fmt) -> None:
        """Raise a TypeError unless tensors is the tensor of the argument
        alias of format fmt, followed by (tensor, perm) pairs, each the tensor
        with its axes permuted by perm."""
        check_provided(alias.name, tensors)
        arg = tensors[0]
        if len(arg.shape) != fmt.ndim:
            raise TypeError(
                f"{alias.name} must have {fmt.ndim} dimensions, got {arg.ftype}"
            )
        if fmt.ndim == 0 and arg.ftype != fmt:
            raise TypeError(f"{alias.name} must have format {fmt}, got {arg.ftype}")

    def _compile(self) -> asm.Function:
        program = self.core_program
        ftypes = self.context.formats
        live_out = self.context.get_result(LivenessAnalysisPass)
        registry = self.context.dense_nnz
        kernels = NotationLowerer(registry)(program, live_out, ftypes)
        kernels = {
            block_id: self._run_notation_pipeline(kernel)
            for block_id, kernel in kernels.items()
        }
        return AssemblyLowerer(registry)(program, kernels, ftypes, live_out)

    def _run_notation_pipeline(self, kernel: NotationKernel) -> NotationKernel:
        # Each kernel gets its own context, so no pass sees the results of
        # another kernel.
        context = NotationPassContext()
        function = run_pipeline(NOTATION_PIPELINE, kernel.function, context)
        return replace(kernel, function=function)

    def dump_kernels(self, path: str | Path) -> Path:
        """Write the Julia module of the program, its kernels and the driver
        which runs them, to path, which GlamJuliaExecutor can run without
        compiling the program again. Returns path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        released = InsertReleases().run(self.compiled, PassContext())
        module_name = f"Glam_{self.compiled.name.val}"
        path.write_text(JuliaLowerer()(released, module_name))
        return path

    def __call__(self, args: dict[str, list]):
        """Run the program on args, which maps each argument to a list of its
        tensor followed by any (tensor, perm) pairs, each the tensor with its
        axes permuted by perm as transpose(arg, perm...) would. A transpose in
        the program returns a provided one instead of computing it."""
        values, transposes = self._split_args(args)
        if self.julia_module is not None:
            return self.julia_module(*values, transposes=transposes)
        return self.interpreter(self.compiled, *values, transposes=transposes)


class GlamJuliaExecutor:
    """Runs a Julia module glam.utils.dump_kernels wrote, so its program is
    not compiled again, as when benchmarking it or an edited copy of it.

    It takes its arguments as GlamExecutor does. Their formats are not
    checked, as no program is compiled to check them against, and neither
    are the transposes push_pull_transposes declares provided: each call
    must give those the module was dumped with.
    """

    def __init__(self, julia_file: str | Path):
        self.julia_module = GlamJuliaModule.from_file(julia_file)

    def __call__(self, args: dict[str, list]):
        """Run the module on args, which maps each argument to a list of its
        tensor followed by any (tensor, perm) pairs, as GlamExecutor takes."""
        expected = self.julia_module.arg_names
        if not isinstance(args, dict) or sorted(args) != sorted(expected):
            raise TypeError(
                f"The module expects a dict of the arguments {list(expected)},"
                f" got {args!r}"
            )
        values = []
        transposes = []
        for name in expected:
            check_provided(name, args[name])
            arg, *provided = args[name]
            values.append(arg)
            transposes.extend(transpose_table(arg, provided))
        return self.julia_module(*values, transposes=transposes)
