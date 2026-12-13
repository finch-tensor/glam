import finch
import numpy as np
import pytest
from finch.algebra import DynamicFill, ffuncs

from glam.compile.assembly_lowerer import AssemblyLowerer
from glam.compile.notation_lowerer import NotationLowerer
from glam.backend.julia_module import GlamJuliaModule
from glam.ir.core_nodes import (
    Access,
    Alias,
    Body,
    PointwiseCall,
    Einsum,
    Function,
    Index,
    Literal,
    Return,
)
from glam.ir.formats import fiber_ftype
from glam.passes.cfg_builder import CoreCFGBuilder
from glam.passes.core_optimize.loop_ordering import order_loops


def test_block_compiler_compiles_blocks_for_dynamic_fills():
    A, B = Alias("A"), Alias("B")
    i = Index("i")
    block = order_loops(
        (
            Einsum(
                Literal(ffuncs.overwrite),
                B,
                (i,),
                PointwiseCall(Literal(ffuncs.add), (Access(A, (i,)), Literal(1.0))),
            ),
        )
    )
    argument = finch.asarray(np.array([1.0, 2.0])).with_fill(DynamicFill(0.0))
    program = Function(Literal("f"), (A,), Body((*block, Return((B,)))))
    ftypes = {A: argument.ftype, B: fiber_ftype(("Dense",), np.float64(0.0))}
    cfg = CoreCFGBuilder.build(program)
    (block_id,) = (
        cfg_block.id
        for cfg_block in cfg.blocks.values()
        if cfg.is_kernel_block(cfg_block)
    )
    live_out = {block_id: frozenset({B})}
    kernels = NotationLowerer()(program, live_out, ftypes)
    function = AssemblyLowerer()(program, kernels, ftypes, live_out)
    compiled, _ = function.bodies

    # The argument's fill is bound when the kernel is called.
    assert tuple(compiled.arguments) == (A, B)
    assert 0 in compiled.kernel.dynamic_args
    (result,) = compiled.kernel(argument, ftypes[B].from_numpy(np.zeros(2)))
    assert finch.to_numpy(result).tolist() == [2.0, 3.0]
    # Julia modules do not bind dynamic fills, so they reject the kernel.
    with pytest.raises(NotImplementedError, match="dynamic fills"):
        GlamJuliaModule.from_function(function, ftypes)
