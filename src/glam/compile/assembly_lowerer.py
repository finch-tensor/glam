"""Lower a Glam IR program to Glam Assembly, given the kernel of each of its
kernel blocks.

The program is lowered through its CFG: each basic block is lowered to Glam
Assembly, and the structured Glam Assembly program is rebuilt from the loops
and branches recorded in the CFG.
"""

from __future__ import annotations

from finch.algebra import AbstractFill
from finch.symbolic.dataflow import BasicBlock

from ..ir import assembly_nodes as asm
from ..ir import core_nodes as glm
from ..ir.core_nodes import Access, Call, Einsum, Expression, Literal
from ..ir.glam_op import is_eager_einsum
from ..passes.cfg_builder import CoreCFGBuilder


class AssemblyLowerer:
    """Lower a Glam IR function to Glam Assembly. Each kernel block is
    replaced by its kernel, and each eager Einsum by an EagerStatement."""

    def __init__(self):
        self.kernels: dict[str, asm.OpaqueFinchKernel] = {}
        self.eager_fills: dict[str, AbstractFill] = {}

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

    def _lower_block(self, block: BasicBlock) -> list[asm.AssemblyNode]:
        if CoreCFGBuilder.is_kernel_block(block):
            return [self.kernels[block.id]]
        return [
            self._lower_statement(block, statement) for statement in block.statements
        ]

    def __call__(
        self,
        program: glm.Function,
        kernels: dict[str, asm.OpaqueFinchKernel],
        eager_fills: dict[str, AbstractFill],
    ) -> asm.Function:
        """Lower program to Glam Assembly

        program: program to lower
        kernels: result of NotationLowerer, mapping each kernel block to its
                 kernel
        eager_fills: result of FillAnalysisPass, mapping the block of each
                     eager Einsum to the fill of its result
        """
        self.kernels = kernels
        self.eager_fills = eager_fills
        cfg = CoreCFGBuilder.build(program)
        # Condition blocks are left as they are, and their condition lowered
        # when the loop or branch is rebuilt.
        lowered = cfg.map_blocks(
            lambda block: block.statements
            if block.id in cfg.regions
            else self._lower_block(block)
        )
        bodies = lowered.rebuild(
            lambda cond, bodies: asm.While(self._lower_scalar(cond), bodies),
            lambda cond, if_bodies, else_bodies: asm.IfElse(
                self._lower_scalar(cond), if_bodies, else_bodies
            ),
        )
        return asm.Function(program.name, program.args, bodies)
