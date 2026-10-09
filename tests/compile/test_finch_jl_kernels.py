import finch
import numpy as np
from finch.algebra import DynamicFill, ffuncs, is_dynamic

from glam.compile.notation_lowerer import NotationLowerer
from glam.interpreter import GlamInterpreter
from glam.ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Index,
    Literal,
)
from glam.passes.core_analyze.ftype_analysis import block_ftypes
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
    argument = finch.asarray(np.array([1.0, 2.0])).with_fill(DynamicFill(0.0))
    compiled, _ = NotationLowerer().compile_block(
        block, (B,), block_ftypes(block, (None,), {A: argument.ftype}), (None,)
    )

    # A fill computed from a dynamic fill is dynamic.
    assert is_dynamic(compiled.arguments[B].fill_value)
    bound = {A: argument}
    bound |= GlamInterpreter._materialize_unallocated_tensors(compiled, bound)
    (result,) = compiled.kernel(argument, bound[B])
    assert finch.to_numpy(result).tolist() == [2.0, 3.0]
