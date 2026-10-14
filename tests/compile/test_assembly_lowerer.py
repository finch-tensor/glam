import numpy as np

from glam.compile.assembly_lowerer import AssemblyLowerer
from glam.compile.notation_lowerer import NotationKernel
from glam.frontend.lark.parser import GlamParser
from glam.ir import assembly_nodes as asm
from glam.ir.core_nodes import Alias, Literal
from glam.passes.cfg_builder import CoreCFGBuilder
from glam.passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from glam.passes.passes import GlamPassContext


class StubAssemblyLowerer(AssemblyLowerer):
    """Skips compilation, standing each Finch Notation kernel in for its
    compiled kernel."""

    def _compile_kernel(self, kernel: NotationKernel) -> asm.OpaqueFinchKernel:
        return asm.OpaqueFinchKernel(kernel, {}, (), kernel.produced, {})


def _lower(program, formats):
    cfg = CoreCFGBuilder.build(program)
    # A stand-in kernel for each kernel block, which produces the alias its
    # first statement defines.
    kernels = {
        block.id: NotationKernel(None, {}, (), (block.statements[0].tns,), {})
        for block in cfg.blocks.values()
        if CoreCFGBuilder.is_kernel_block(block)
    }
    ftypes = {
        alias: fmt for alias, fmt in formats.items() if alias not in program.args
    }
    # The id of the block holding each statement.
    block_ids = {
        id(statement): block.id
        for block in cfg.blocks.values()
        for statement in block.statements
    }
    context = GlamPassContext(program, formats)
    LivenessAnalysisPass().run(program, context)
    live_out = context.get_result(LivenessAnalysisPass)
    function = StubAssemblyLowerer()(program, kernels, ftypes, live_out)
    return function, kernels, block_ids, ftypes


def test_lowering_rebuilds_nested_control_flow_from_the_cfg():
    program, formats = GlamParser().parse_glam(
        """
        function f(flag, n)
            x[] = 0
            y[] = 0
            x[] = 1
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
            v = Tensor(n[])
            return v
        end

        flag = Tensor(Element(false))
        n = Tensor(Element(0))
        x = Tensor(Element(0))
        y = Tensor(Element(0))
        v = Tensor(Dense(Element(0)))
        """
    )
    _, _, assign, loop, _, _ = program.body.bodies
    (branch,) = loop.bodies
    increment = branch.if_bodies[0]

    function, kernels, block_ids, ftypes = _lower(program, formats)

    flag, n, x, v = (Alias(name) for name in ("flag", "n", "x", "v"))
    # The kernels which write x and y allocate them, as nothing reads their
    # initial values.
    first, while_, init_v, return_ = function.bodies
    assert first.kernel is kernels[block_ids[id(assign)]]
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
    # A scalar shape argument is read from its alias.
    assert init_v == asm.Initialize(v, ftypes[v], (n,))
    assert return_ == asm.Return((v,))


def test_lowering_keeps_initializations_whose_values_are_read():
    program, formats = GlamParser().parse_glam(
        """
        function f(A, n)
            D = Tensor(n[])
            D[i] min= A[i]
            return D
        end

        A = Tensor(Dense(Element(0.0)))
        n = Tensor(Element(0))
        D = Tensor(Dense(Element(Inf)))
        """
    )

    function, _, _, ftypes = _lower(program, formats)

    n, D = Alias("n"), Alias("D")
    init, update, _ = function.bodies
    assert init == asm.Initialize(D, ftypes[D], (n,))
    assert isinstance(update, asm.OpaqueFinchKernel)


def test_lowering_compiles_index_assignments_into_kernels():
    program, formats = GlamParser().parse_glam(
        """
        function f(G, n)
            D = Tensor(n[])
            D[2] = 0.0
            return D
        end

        G = Tensor(Dense(Dense(Element(0.0))))
        n = Tensor(Element(0))
        D = Tensor(Dense(Element(Inf)))
        """
    )

    function, _, _, ftypes = _lower(program, formats)

    n, D = Alias("n"), Alias("D")
    init, assign, _ = function.bodies
    assert init == asm.Initialize(D, ftypes[D], (n,))
    assert isinstance(assign, asm.OpaqueFinchKernel)
