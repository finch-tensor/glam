from finch.algebra import StaticFill

from glam.compile.assembly_lowerer import AssemblyLowerer
from glam.compile.notation_lowerer import NotationKernel
from glam.frontend.lark.parser import GlamParser
from glam.ir import assembly_nodes as asm
from glam.ir.core_nodes import Alias
from glam.passes.cfg_builder import CoreCFGBuilder


class StubAssemblyLowerer(AssemblyLowerer):
    """Skips compilation, standing each Finch Notation kernel in for its
    compiled kernel."""

    def _compile_kernel(self, kernel: NotationKernel) -> asm.OpaqueFinchKernel:
        return asm.OpaqueFinchKernel(kernel, {}, (), kernel.produced, {})


def test_lowering_rebuilds_nested_control_flow_from_the_cfg():
    program = GlamParser().parse_glam(
        """
        function f(flag, n)
            x[] = 0
            while flag[]
                if flag[]
                    x[] = x[] + 1
                    y[] = x[]
                    continue
                else
                    if flag[]
                        return x
                    end
                    break
                end
            end
            v[i] = arange(n[])
            return v
        end
        """
    )
    init, loop, eager, _ = program.body.bodies
    (branch,) = loop.bodies
    increment = branch.if_bodies[0]
    cfg = CoreCFGBuilder.build(program)
    # The id of the block holding each statement.
    block_ids = {
        id(statement): block.id
        for block in cfg.blocks.values()
        for statement in block.statements
    }
    # A stand-in kernel for each kernel block, which produces the alias its
    # first statement defines.
    kernels = {
        block.id: NotationKernel(None, {}, (), (block.statements[0].tns,), {})
        for block in cfg.blocks.values()
        if CoreCFGBuilder.is_kernel_block(block)
    }

    function = StubAssemblyLowerer()(
        program, kernels, {block_ids[id(eager)]: StaticFill(0)}
    )

    flag, x, v = Alias("flag"), Alias("x"), Alias("v")
    first, while_, eager_statement, return_ = function.bodies
    assert first.kernel is kernels[block_ids[id(init)]]
    assert while_.cond == flag
    (if_else,) = while_.bodies
    assert if_else.cond == flag
    # The two Einsums of the branch are one kernel block.
    kernel, continue_ = if_else.if_bodies
    assert kernel.kernel is kernels[block_ids[id(increment)]]
    assert continue_ == asm.Continue()
    assert if_else.else_bodies == (
        asm.IfElse(flag, (asm.Return((x,)),), ()),
        asm.Break(),
    )
    assert eager_statement.tns == v
    assert eager_statement.expected_fill == StaticFill(0)
    assert return_ == asm.Return((v,))
