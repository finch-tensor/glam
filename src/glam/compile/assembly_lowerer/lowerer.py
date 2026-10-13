"""Lower a Glam IR program to Glam Assembly, given the Finch Notation kernel
of each of its kernel blocks, which is compiled to a Finch Julia kernel.

The program is lowered through its CFG: the lowerer walks the loops and
branches recorded in the CFG, lowering each basic block to Glam Assembly as it
reaches it, and builds the structured Glam Assembly program.
"""

from __future__ import annotations

from finch import finch_notation as ntn
from finch.algebra import AbstractFill
from finch.symbolic.dataflow import BasicBlock

from ...backend.runtime import JL_RUNTIME
from ...ir import assembly_nodes as asm
from ...ir import core_nodes as glm
from ...ir.core_nodes import Access, Call, Einsum, Expression, Literal
from ...ir.glam_op import is_eager_einsum
from ...passes.cfg_builder import (
    BranchRegion,
    CoreCFGBuilder,
    LoopRegion,
    StructuredCFG,
)
from ..notation_lowerer import NotationKernel
from .finchjl_compiler import ExtendedFinchJLCompiler


class AssemblyLowerer:
    """Lower a Glam IR function to Glam Assembly. Each kernel block is
    replaced by its compiled kernel, and each eager Einsum by an
    EagerStatement."""

    def __init__(self):
        self.compiler = ExtendedFinchJLCompiler(JL_RUNTIME)
        self.kernels: dict[str, asm.OpaqueFinchKernel] = {}
        self.eager_fills: dict[str, AbstractFill] = {}

    def _compile_kernel(self, kernel: NotationKernel) -> asm.OpaqueFinchKernel:
        lib = self.compiler(ntn.Module((kernel.function,)))
        return asm.OpaqueFinchKernel(
            getattr(lib, kernel.function.name.name),
            kernel.arguments,
            kernel.live_args,
            kernel.produced,
            kernel.shape_vars,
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
    ) -> asm.AssemblyNode:
        match statement:
            case Einsum(_, alias, _, Call(Literal(op), args)) if is_eager_einsum(
                statement
            ):
                # An eager Einsum is the only statement of its block.
                return asm.EagerStatement(
                    alias,
                    op,
                    tuple(self._lower_scalar(arg) for arg in args),
                    self.eager_fills[block.id],
                )
            case glm.Break():
                return asm.Break()
            case glm.Continue():
                return asm.Continue()
            case glm.Return(args):
                return asm.Return(args)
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
                    if CoreCFGBuilder.is_kernel_block(block):
                        bodies.append(self.kernels[block.id])
                    else:
                        bodies.extend(
                            self._lower_statement(block, statement)
                            for statement in block.statements
                        )
                    if block.id in cfg.jumps or not block.successors:
                        break
                    (block,) = block.successors
        return tuple(bodies)

    def __call__(
        self,
        program: glm.Function,
        kernels: dict[str, NotationKernel],
        eager_fills: dict[str, AbstractFill],
    ) -> asm.Function:
        """Lower program to Glam Assembly

        program: program to lower
        kernels: result of NotationLowerer after NOTATION_PIPELINE, mapping
                 each kernel block to its Finch Notation kernel
        eager_fills: result of FillAnalysisPass, mapping the block of each
                     eager Einsum to the fill of its result
        """
        self.kernels = {
            block_id: self._compile_kernel(kernel)
            for block_id, kernel in kernels.items()
        }
        self.eager_fills = eager_fills
        cfg = CoreCFGBuilder.build(program)
        bodies = self._rebuild_bodies(cfg, cfg.entry_block, cfg.exit_block)
        return asm.Function(program.name, program.args, bodies)
