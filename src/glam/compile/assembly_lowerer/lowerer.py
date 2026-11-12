"""Lower a Glam IR program to Glam Assembly, given the Finch Notation kernel
of each of its kernel blocks, which is compiled to a Finch Julia kernel.

The program is lowered through its CFG: the lowerer walks the loops and
branches recorded in the CFG, lowering each basic block to Glam Assembly as it
reaches it, and builds the structured Glam Assembly program.
"""

from __future__ import annotations

from finch import finch_notation as ntn
from finch.algebra import TensorFType
from finch.symbolic.dataflow import BasicBlock

from ...backend.runtime import JL_RUNTIME
from ...ir import assembly_nodes as asm
from ...ir import core_nodes as glm
from ...ir.core_nodes import Access, Expression, Literal
from ...passes.dense_nnz import NNZ_COUNT_FORMAT, DenseNnzRegistry
from ...passes.cfg_builder import (
    BranchRegion,
    CoreCFGBuilder,
    LoopRegion,
    StructuredCFG,
)
from ..notation_lowerer import NotationKernel
from .finchjl_compiler import ExtendedFinchJLCompiler


# The Julia kernel of each custom constructor.
JULIA_CUSTOM_KERNELS = {
    "transpose": "glam_transpose",
    "has_transpose": "glam_has_transpose",
    "stored": "glam_dimension_size",
    glm.SIZE: "glam_size",
    "diagonal": "glam_diagonal",
    "arange": "glam_arange",
    "outdegree": "glam_outdegree",
    "nnz": "glam_nnz",
}

# The Julia kernel which counts the entries of a tensor which are not fill.
COUNT_NNZ_KERNEL = "glam_count_nnz"


class AssemblyLowerer:
    """Lower a Glam IR function to Glam Assembly. Each kernel block is
    replaced by its compiled kernel. The counts of the tensors of registry
    are set wherever those tensors are bound outside of kernels."""

    def __init__(self, registry: DenseNnzRegistry | None = None):
        self.registry = DenseNnzRegistry() if registry is None else registry
        self.compiler = ExtendedFinchJLCompiler(JL_RUNTIME)
        self.kernels: dict[str, asm.OpaqueFinchKernel] = {}
        self.ftypes: dict[glm.Alias, TensorFType] = {}
        self.live_out: dict[str, frozenset[glm.Alias]] = {}

    def _compile_kernel(self, kernel: NotationKernel) -> asm.OpaqueFinchKernel:
        lib = self.compiler(ntn.Module((kernel.function,)))
        return asm.OpaqueFinchKernel(
            getattr(lib, kernel.function.name.name),
            kernel.arguments,
            kernel.live_args,
            kernel.produced,
            kernel.shape_vars,
            pre_buffer_swap=kernel.pre_buffer_swap,
        )

    @staticmethod
    def _lower_scalar(expression: Expression) -> asm.Scalar:
        match expression:
            case Literal():
                return expression
            case Access(alias, ()):
                return alias
            case _:
                raise ValueError(
                    f"Expected a literal or scalar access, got {expression}"
                )

    def _lower_statement(
        self, block: BasicBlock, statement: glm.Node
    ) -> tuple[asm.AssemblyNode, ...]:
        match statement:
            case glm.FunctionCall(alias, _, _) if (
                statement.is_allocation and alias not in self.live_out[block.id]
            ):
                # Nothing reads the initial value, so the kernel which writes
                # the alias allocates its storage.
                return ()
            case glm.FunctionCall(alias, _, args) if statement.is_allocation:
                initialize = asm.Initialize(
                    alias,
                    self.ftypes[alias],
                    tuple(self._lower_scalar(arg) for arg in args),
                )
                count = self.registry.count(alias)
                if count is None:
                    return (initialize,)
                # A new tensor holds only its fill.
                return (initialize, asm.Initialize(count, NNZ_COUNT_FORMAT, ()))
            case glm.FunctionCall(alias, Literal("nnz"), (source, level)):
                return (
                    asm.CustomConstructor(
                        alias,
                        JULIA_CUSTOM_KERNELS["nnz"],
                        (source, self.registry.count(source)),
                        self.ftypes[alias],
                        (level.val,),
                    ),
                )
            case glm.FunctionCall(alias, Literal(name), (source, *axes)) if (
                name in ("transpose", "has_transpose", "stored", glm.SIZE)
            ):
                return (
                    asm.CustomConstructor(
                        alias,
                        JULIA_CUSTOM_KERNELS[name],
                        (source,),
                        self.ftypes[alias],
                        tuple(axis.val for axis in axes),
                    ),
                )
            case glm.FunctionCall(alias, Literal(name), args):
                return (
                    asm.CustomConstructor(
                        alias, JULIA_CUSTOM_KERNELS[name], args, self.ftypes[alias]
                    ),
                )
            case glm.Break():
                return (asm.Break(),)
            case glm.Return(args):
                return (asm.Return(args),)
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(statement).__name__} to Glam Assembly"
                )

    def _rebuild_bodies(
        self, cfg: StructuredCFG, start: BasicBlock, stop: BasicBlock
    ) -> tuple[asm.AssemblyNode, ...]:
        """Lower the blocks from start up to stop, following the loops and
        branches each condition block heads."""
        bodies: list[asm.AssemblyNode] = []
        block = start
        while block is not stop:
            match cfg.regions.get(block.id):
                case LoopRegion(body, exit):
                    (cond,) = block.statements
                    if isinstance(cond, glm.FixpointLoop):
                        raise ValueError(
                            "Fixpoint loops must be lowered by LowerFixpointLoops"
                            " before assembly lowering"
                        )
                    loop_bodies = self._rebuild_bodies(cfg, cfg.blocks[body], block)
                    bodies.append(asm.While(self._lower_scalar(cond), loop_bodies))
                    block = cfg.blocks[exit]
                case BranchRegion(if_entry, else_entry, join):
                    (cond,) = block.statements
                    join_block = cfg.blocks[join]
                    if_bodies = self._rebuild_bodies(
                        cfg, cfg.blocks[if_entry], join_block
                    )
                    else_bodies = self._rebuild_bodies(
                        cfg, cfg.blocks[else_entry], join_block
                    )
                    bodies.append(
                        asm.IfElse(self._lower_scalar(cond), if_bodies, else_bodies)
                    )
                    block = join_block
                case None:
                    if cfg.is_kernel_block(block):
                        bodies.append(self.kernels[block.id])
                    else:
                        bodies.extend(
                            node
                            for statement in block.statements
                            for node in self._lower_statement(block, statement)
                        )
                    if block.id in cfg.jumps or not block.successors:
                        break
                    (block,) = block.successors
        return tuple(bodies)

    def __call__(
        self,
        program: glm.Function,
        kernels: dict[str, NotationKernel],
        ftypes: dict[glm.Alias, TensorFType],
        live_out: dict[str, frozenset[glm.Alias]],
    ) -> asm.Function:
        """Lower program to Glam Assembly

        program: program to lower
        kernels: result of NotationLowerer after NOTATION_PIPELINE, mapping
                 each kernel block to its Finch Notation kernel
        ftypes: the ftype of each alias, which initializations create
        live_out: result of LivenessAnalysisPass, the aliases live at the
                  end of each block
        """
        self.kernels = {
            block_id: self._compile_kernel(kernel)
            for block_id, kernel in kernels.items()
        }
        self.ftypes = ftypes
        self.live_out = live_out
        cfg = CoreCFGBuilder.build(program)
        bodies = self._rebuild_bodies(cfg, cfg.entry_block, cfg.exit_block)
        return asm.Function(
            program.name, program.args, (*self._argument_counts(program), *bodies)
        )

    def _argument_counts(self, program: glm.Function) -> tuple[asm.AssemblyNode, ...]:
        """The counts of the registered arguments of program, which are
        counted once on entry."""
        return tuple(
            asm.CustomConstructor(
                self.registry.count(arg), COUNT_NNZ_KERNEL, (arg,), NNZ_COUNT_FORMAT
            )
            for arg in program.args
            if arg in self.registry
        )
