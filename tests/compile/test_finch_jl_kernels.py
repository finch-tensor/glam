import finch
import numpy as np
from finch.algebra import DynamicFill, ffuncs

from glam.compile.assembly_lowerer import AssemblyLowerer
from glam.compile.notation_lowerer import NotationLowerer
from glam.interpreter import GlamInterpreter
from glam.ir.core_nodes import (
    Access,
    Alias,
    Body,
    Call,
    Einsum,
    Function,
    Index,
    Literal,
    Return,
    TensorFormat,
)
from glam.ir.formats import format_ftype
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
                Call(Literal(ffuncs.add), (Access(A, (i,)), Literal(1.0))),
            ),
        )
    )
    vector = TensorFormat(("Dense",), Literal(np.float64(0.0)))
    argument = finch.asarray(np.array([1.0, 2.0])).with_fill(DynamicFill(0.0))
    program = Function(
        Literal("f"), (A,), Body((*block, Return((B,)))), ((A, vector), (B, vector))
    )
    (block_id,) = (
        cfg_block.id
        for cfg_block in CoreCFGBuilder.build(program).blocks.values()
        if CoreCFGBuilder.is_kernel_block(cfg_block)
    )
    ftypes = {A: argument.ftype, B: format_ftype(vector)}
    live_out = {block_id: frozenset({B})}
    kernels = NotationLowerer()(program, live_out, ftypes)
    compiled, _ = AssemblyLowerer()(program, kernels, ftypes, live_out).bodies

    # The argument's fill is bound when the kernel is called.
    assert tuple(compiled.arguments) == (A, B)
    assert 0 in compiled.kernel.dynamic_args
    bound = {A: argument}
    bound |= GlamInterpreter._materialize_unallocated_tensors(compiled, bound)
    (result,) = compiled.kernel(argument, bound[B])
    assert finch.to_numpy(result).tolist() == [2.0, 3.0]
