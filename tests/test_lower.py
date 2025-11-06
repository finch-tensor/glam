import pytest
import numpy as np
import operator
from finchlite.algebra import overwrite, promote_min
from glam import (
    GlamCompiler, 
    GlamBody, 
    GlamEinsum, 
    Literal, 
    Alias, 
    GlamLoop, 
    Call, 
    Access, 
    Index, 
    Produces
)
from finchlite import ftype
from finchlite.compile import ExtentFType, dimension, BufferizedNDArray
from finchlite.codegen import NumpyBuffer
from finchlite.symbolic import Reflector
import finchlite.finch_notation as ntn
import finchlite.finch_assembly as asm

# Dummy data to obtain the bufferized ND array type
a = np.zeros(dtype=np.float64, shape=(3, 3))
a_format = ftype(BufferizedNDArray(a))
a_np_format = ftype(NumpyBuffer(a))

@pytest.mark.parametrize(
    "glam_ast, expected_ntn",
    [
        (
            GlamEinsum(
                op=Literal(promote_min), 
                tns=Alias('A'), 
                idxs=(Index('i'), Index('j')), 
                arg=Call(
                    op=Literal(operator.add), 
                    args=(
                        Access(tns=Alias('A'), idxs=(Index('i'), Index('k'))), 
                        Access(tns=Alias('A'), idxs=(Index('k'), Index('j')))
                    )
                )
            ),
            ntn.Module(
                (
                    ntn.Function(
                        ntn.Variable("einsum_kernel", a_format),
                        (ntn.Variable("A", a_format),),
                        ntn.Block(
                            (
                                ntn.Assign(
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)), 
                                    ntn.Call(ntn.Literal(dimension), (ntn.Variable("A", a_format), ntn.Literal(0)))
                                ),
                                ntn.Unpack(ntn.Slot("A_prime", a_format), ntn.Variable("A", a_format)),
                                ntn.Loop(
                                    ntn.Variable("i", np.int64),
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                    ntn.Loop(
                                        ntn.Variable("k", np.int64),
                                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                        ntn.Loop(
                                            ntn.Variable("j", np.int64),
                                            ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                            ntn.Block(
                                                (
                                                    ntn.Increment(
                                                        ntn.Access(
                                                            ntn.Slot("A_prime", a_format),
                                                            ntn.Update(
                                                                ntn.Literal(promote_min)
                                                            ),
                                                            (ntn.Variable("i", np.int64), ntn.Variable("j", np.int64)),
                                                        ),
                                                        ntn.Call(
                                                            ntn.Literal(operator.add),
                                                            (
                                                                ntn.Unwrap(
                                                                    ntn.Access(ntn.Slot("A_prime", a_format), ntn.Read(), (ntn.Variable("i", np.int64), ntn.Variable("k", np.int64)))
                                                                ),
                                                                ntn.Unwrap(
                                                                    ntn.Access(ntn.Slot("A_prime", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                                                ),
                                                            ),
                                                        ),
                                                    ),
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                                ntn.Freeze(ntn.Slot("A_prime", a_format), ntn.Literal(promote_min)),
                                ntn.Repack(ntn.Slot("A_prime", a_format), ntn.Variable("A", a_format)),
                                ntn.Return(ntn.Variable("A", a_format)),
                            )
                        ),
                    ),
                )
            )
        ),
        (
            GlamEinsum(
                op=Literal(promote_min), 
                tns=Alias('A'), 
                idxs=(Index('i'), Index('j')), 
                arg=Call(
                    op=Literal(operator.add), 
                    args=(
                        Access(tns=Alias('A'), idxs=(Index('i'), Index('k'))),
                        Call(
                            op=Literal(operator.mul), 
                            args=(
                                Access(tns=Alias('A'), idxs=(Index('k'), Index('j'))),
                                Access(tns=Alias('B'), idxs=(Index('k'), Index('j')))
                            )
                        )
                    )
                )
            ),
            ntn.Module(
                (
                    ntn.Function(
                        ntn.Variable("einsum_kernel", a_format),
                        (ntn.Variable("A", a_format),),
                        ntn.Block(
                            (
                                ntn.Assign(
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)), 
                                    ntn.Call(ntn.Literal(dimension), (ntn.Variable("A", a_format), ntn.Literal(0)))
                                ),
                                ntn.Unpack(ntn.Slot("A_prime", a_format), ntn.Variable("A", a_format)),
                                ntn.Unpack(ntn.Slot("B_prime", a_format), ntn.Variable("B", a_format)),
                                ntn.Loop(
                                    ntn.Variable("i", np.int64),
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                    ntn.Loop(
                                        ntn.Variable("k", np.int64),
                                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                        ntn.Loop(
                                            ntn.Variable("j", np.int64),
                                            ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                            ntn.Block(
                                                (
                                                    ntn.Increment(
                                                        ntn.Access(
                                                            ntn.Slot("A_prime", a_format),
                                                            ntn.Update(
                                                                ntn.Literal(promote_min)
                                                            ),
                                                            (ntn.Variable("i", np.int64), ntn.Variable("j", np.int64)),
                                                        ),
                                                        ntn.Call(
                                                            ntn.Literal(operator.add),
                                                            (
                                                                ntn.Unwrap(
                                                                    ntn.Access(ntn.Slot("A_prime", a_format), ntn.Read(), (ntn.Variable("i", np.int64), ntn.Variable("k", np.int64)))
                                                                ),
                                                                ntn.Call(
                                                                    ntn.Literal(operator.mul),
                                                                    (
                                                                        ntn.Unwrap(
                                                                            ntn.Access(ntn.Slot("A_prime", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                                                        ),
                                                                        ntn.Unwrap(
                                                                            ntn.Access(ntn.Slot("B_prime", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                                                        ),
                                                                    )
                                                                )
                                                            ),
                                                        ),
                                                    ),
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                                ntn.Freeze(ntn.Slot("A_prime", a_format), ntn.Literal(promote_min)),
                                ntn.Repack(ntn.Slot("A_prime", a_format), ntn.Variable("A", a_format)),
                                ntn.Repack(ntn.Slot("B_prime", a_format), ntn.Variable("B", a_format)),
                                ntn.Return(ntn.Variable("A", a_format)),
                            )
                        ),
                    ),
                )
            )
        ),
    ]
)
def test_einsum_lower_to_finch_ntn(glam_ast, expected_ntn):
    compiler = GlamCompiler()
    compiler._set_var_type_dict({"A": a_format, "B": a_format})
    einsum_ntn = compiler._einsum_lower(glam_ast)
    assert einsum_ntn == expected_ntn


@pytest.mark.parametrize(
    "glam_ast, expected_ntn_prgm",
    [
        (
            GlamLoop(
                cond=Call(
                        op=Literal(operator.lt), 
                        args=(Access(tns=Alias('t'), idxs=()), Access(tns=Alias('N'), idxs=())),
                ),
                delta_update=(
                    (
                        Access(tns=Alias('active'), idxs=(Index('i'), Index('j'))),
                        Access(tns=Alias('G'), idxs=(Index('i'), Index('j')))
                    ),
                ),
                bodies=(
                    GlamEinsum(
                        op=Literal(promote_min), 
                        tns=Alias('G'), 
                        idxs=(Index('i'), Index('j')), 
                        arg=Call(
                            op=Literal(operator.mul),
                            args=(
                                Call(
                                    op=Literal(operator.add), 
                                    args=(
                                        Access(tns=Alias('G'), idxs=(Index('i'), Index('k'))), 
                                        Access(tns=Alias('G'), idxs=(Index('k'), Index('j')))
                                    )
                                ),
                            )
                        )
                    ),
                )
            ),
        ),
        (
            ntn.Assign(
                ntn.Variable("n", ExtentFType(np.int64, np.int64)), 
                ntn.Call(ntn.Literal(dimension), (ntn.Variable("G", a_format), ntn.Literal(0)))
            ),
            ntn.Unpack(ntn.Slot("G_prime", a_format), ntn.Variable("G", a_format)),
            ntn.Loop(
                ntn.Variable("i", np.int64),
                ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                ntn.Loop(
                    ntn.Variable("k", np.int64),
                    ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                    ntn.Loop(
                        ntn.Variable("j", np.int64),
                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                        ntn.Block(
                            (
                                # TODO: Assign the variable here
                                ntn.Increment(
                                    ntn.Access(
                                        ntn.Slot("G_prime", a_format),
                                        ntn.Update(
                                            ntn.Literal(promote_min)
                                        ),
                                        (ntn.Variable("i", np.int64), ntn.Variable("j", np.int64)),
                                    ),
                                    ntn.Call(
                                        ntn.Literal(operator.add),
                                        (
                                            ntn.Unwrap(
                                                ntn.Access(ntn.Slot("G_prime", a_format), ntn.Read(), (ntn.Variable("i", np.int64), ntn.Variable("k", np.int64)))
                                            ),
                                            ntn.Unwrap(
                                                ntn.Access(ntn.Slot("G_prime", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                            ),
                                        ),
                                    ),
                                ),
                                # TODO: Assign to active set here
                            )
                        ),
                    ),
                ),
            ),
            ntn.Freeze(ntn.Slot("G_prime", a_format), ntn.Literal(promote_min)),
            ntn.Repack(ntn.Slot("G_prime", a_format), ntn.Variable("G", a_format)),
        )
    ]
)
def test_loop_delta_lower_to_finch_ntn(glam_ast, expected_ntn_prgm):
    pass

@pytest.mark.parametrize(
    "glam_ast, input, expected_output",
    [
        (
            GlamBody(
                bodies=(
                    GlamEinsum(op=Literal(overwrite), tns=Alias('t'), idxs=(), arg=Literal(np.int64(0))), 
                    GlamLoop(
                        cond=Call(op=Literal(operator.lt), args=(Access(tns=Alias('t'), idxs=()), Access(tns=Alias('N'), idxs=()))), 
                        delta_update=(),
                        bodies=(
                            GlamEinsum(
                                op=Literal(promote_min), 
                                tns=Alias('G'), 
                                idxs=(Index('i'), Index('j')), 
                                arg=Call(
                                    op=Literal(operator.add), 
                                    args=(
                                        Access(tns=Alias('G'), idxs=(Index('i'), Index('k'))), 
                                        Access(tns=Alias('G'), idxs=(Index('k'), Index('j')))
                                    )
                                )
                            ), 
                            GlamEinsum(op=Literal(operator.add), tns=Alias('t'), idxs=(), arg=Literal(np.int64(1))),
                        )
                    ),
                    Produces(Alias('G'))
                )
            ),
            [[0, 1, 100000], [100000, 0, 1], [100000, 100000, 0]],
            [[0, 1, 2], [100000, 0, 1], [100000, 100000, 0]]
        )
    ]
)
def test_compile_with_asm_interpreter(glam_ast, input, expected_output):
    a_buf = BufferizedNDArray(np.array(input, dtype=np.float64))

    output_asm = GlamCompiler()(glam_ast, {"G": ftype(a_buf), "N": np.int64, "t": np.int64})
    asm_mod = asm.AssemblyInterpreter()(output_asm)

    asm_mod.glam_kernel(a_buf, np.int64(len(input)), np.int64(0))
    result = np.reshape(a_buf.buf.arr, (len(input), len(input[0])))
    np.testing.assert_equal(result, expected_output)

# Below is a reference of what the asm code [i,j,k] (which is likely wrong) looks like after compilation
# Note: that we don't have an explicit test to comparse asm outputs since the memory
# locations of variable types are not constant
# asm.Module(
#     (
#         asm.Function(
#             asm.Variable('glam_kernel', a_format), 
#             (
#                 asm.Variable('G', a_format), 
#                 asm.Variable('N', np.int64), 
#                 asm.Variable('t', np.int64)
#             ),
#             asm.Block(
#                 (
#                     asm.Assign(
#                         asm.Variable('t', np.int64), 
#                         asm.Call(
#                             asm.Literal(overwrite), 
#                             [asm.Variable('t', np.int64), asm.Literal(np.int64(0))]
#                         )
#                     ), 
#                     asm.WhileLoop(
#                         asm.Call(
#                             asm.Literal(val=operator.lt), 
#                             (asm.Variable('t', np.int64), asm.Variable('N', np.int64))
#                         ), 
#                         asm.Block(
#                             (
#                                 asm.Assign(
#                                     asm.Variable('n', ExtentFType(np.int64, np.int64)), 
#                                     asm.Call(
#                                         asm.Literal(dimension),
#                                         [asm.Variable('G', a_format), asm.Literal(val=0)]
#                                     )
#                                 ), 
#                                 asm.Assign(
#                                     asm.Variable('G_prime', a_np_format), 
#                                     asm.Variable('G', a_format)
#                                 ), 
#                                 asm.Assign(
#                                     asm.Variable('G_prime_stride_0', np.int64), 
#                                     asm.GetAttr(
#                                         asm.GetAttr(
#                                             asm.Variable('G_prime', a_np_format), 
#                                             asm.Literal(val='strides')
#                                         ),
#                                         asm.Literal(val='element_0')
#                                     )
#                                 ), 
#                                 asm.Assign(
#                                     asm.Variable('G_prime_stride_1', np.int64), 
#                                     asm.GetAttr(
#                                         asm.GetAttr(
#                                             asm.Variable('G_prime', a_np_format), 
#                                             asm.Literal(val='strides')
#                                         ),
#                                         asm.Literal(val='element_1')
#                                     )
#                                 ), 
#                                 asm.Assign(
#                                     asm.Variable('G_prime_buf', a_np_format), 
#                                     asm.GetAttr(
#                                         asm.Variable('G_prime', a_np_format), 
#                                         asm.Literal(val='buf')
#                                     )
#                                 ), 
#                                 asm.Unpack(
#                                     asm.Slot('G_prime_buf_slot', a_np_format), 
#                                     asm.Variable('G_prime_buf', a_np_format)
#                                 ), 
#                                 asm.ForLoop(
#                                     asm.Variable('i', np.int64), 
#                                     asm.GetAttr(
#                                         asm.Variable('n', ExtentFType(np.int64, np.int64)), 
#                                         asm.Literal('start')
#                                     ), 
#                                     asm.GetAttr(
#                                         asm.Variable('n', ExtentFType(np.int64, np.int64)), 
#                                         asm.Literal('end')
#                                     ), 
#                                     asm.Block(
#                                         [
#                                             asm.Assign(
#                                                 asm.Variable('i__pos', np.int64), 
#                                                 asm.Call(
#                                                     asm.Literal(operator.add), 
#                                                     [
#                                                         asm.Literal(np.int64(0)), 
#                                                         asm.Call(
#                                                             asm.Literal(operator.mul), 
#                                                             [
#                                                                 asm.Variable('G_prime_stride_0', np.int64), 
#                                                                 asm.Variable('i', np.int64)
#                                                             ]
#                                                         )
#                                                     ]
#                                                 )
#                                             ), 
#                                             asm.Assign(
#                                                 asm.Variable('i__pos_2', np.int64), 
#                                                 asm.Call(
#                                                     asm.Literal(operator.add), 
#                                                     [
#                                                         asm.Literal(np.int64(0)), 
#                                                         asm.Call(
#                                                             asm.Literal(operator.mul), 
#                                                             [
#                                                                 asm.Variable('G_prime_stride_0', np.int64), 
#                                                                 asm.Variable('i', np.int64)
#                                                             ]
#                                                         )
#                                                     ]
#                                                 )
#                                             ), 
#                                             asm.ForLoop(
#                                                 asm.Variable('j', np.int64), 
#                                                 asm.GetAttr(
#                                                     asm.Variable('n', ExtentFType(np.int64, np.int64)),
#                                                     asm.Literal('start')
#                                                 ), 
#                                                 asm.GetAttr(
#                                                     asm.Variable('n', ExtentFType(np.int64, np.int64)), 
#                                                     asm.Literal(val='end')
#                                                 ), 
#                                                 asm.Block(
#                                                     [
#                                                         asm.Assign(
#                                                             asm.Variable('j__pos', np.int64), 
#                                                             asm.Call(
#                                                                 asm.Literal(operator.add), 
#                                                                 [
#                                                                     asm.Variable('i__pos', np.int64), 
#                                                                     asm.Call(
#                                                                         Literal(val=operator.mul), 
#                                                                         [
#                                                                             asm.Variable('G_prime_stride_1', np.int64), 
#                                                                             asm.Variable('j', np.int64)
#                                                                         ]
#                                                                     )
#                                                                 ]
#                                                             )
#                                                         ), 
#                                                         asm.ForLoop(
#                                                             asm.Variable('k', np.int64), 
#                                                             asm.GetAttr(
#                                                                 asm.Variable('n', ExtentFType(np.int64, np.int64)), 
#                                                                 asm.Literal(val='start')
#                                                             ), 
#                                                             asm.GetAttr(
#                                                                 asm.Variable('n', ExtentFType(np.int64, np.int64)), 
#                                                                 asm.Literal(val='end')
#                                                             ), 
#                                                             asm.Block(
#                                                                 [
#                                                                     asm.Assign(
#                                                                         asm.Variable('k__pos', np.int64), 
#                                                                         asm.Call(
#                                                                             asm.Literal(val=operator.add), 
#                                                                             [
#                                                                                 asm.Variable('i__pos_2', np.int64), 
#                                                                                 asm.Call(
#                                                                                     asm.Literal(operator.mul), 
#                                                                                     [
#                                                                                         asm.Variable('G_prime_stride_1', np.int64), 
#                                                                                         asm.Variable('k', np.int64)
#                                                                                     ]
#                                                                                 )
#                                                                             ]
#                                                                         )
#                                                                     ), 
#                                                                     asm.Assign(
#                                                                         asm.Variable('k__pos_2', np.int64), 
#                                                                         asm.Call(
#                                                                             asm.Literal(operator.add), 
#                                                                             [
#                                                                                 asm.Literal(np.int64(0)), 
#                                                                                 asm.Call(
#                                                                                     asm.Literal(operator.mul), 
#                                                                                     [
#                                                                                         asm.Variable('G_prime_stride_0', np.int64), 
#                                                                                         asm.Variable('k', np.int64)
#                                                                                     ]
#                                                                                 )
#                                                                             ]
#                                                                         )
#                                                                     ), 
#                                                                     asm.Store(
#                                                                         asm.Slot('G_prime_buf_slot', a_np_format), 
#                                                                         asm.Variable('j__pos', np.int64), 
#                                                                         asm.Call(Literal(promote_min), 
#                                                                             [
#                                                                                 asm.Load(asm.Slot('G_prime_buf_slot', a_np_format), asm.Variable('j__pos', np.int64)), 
#                                                                                 asm.Call(
#                                                                                     asm.Literal(operator.add), 
#                                                                                     [
#                                                                                         asm.Load(
#                                                                                             asm.Slot('G_prime_buf_slot', a_np_format), 
#                                                                                             asm.Variable('k__pos', np.int64)
#                                                                                         ), 
#                                                                                         asm.Load(
#                                                                                             asm.Slot('G_prime_buf_slot', a_np_format), 
#                                                                                             asm.Variable('k__pos_2', np.int64)
#                                                                                         )
#                                                                                     ]
#                                                                                 )
#                                                                             ]
#                                                                         )
#                                                                     )
#                                                                 ]
#                                                             )
#                                                         )
#                                                     ]
#                                                 )
#                                             )
#                                         ]
#                                     )
#                                 ), 
#                                 asm.Repack(asm.Slot('G_prime_buf_slot', a_np_format)), 
#                                 asm.Assign(
#                                     asm.Variable('t', np.int64), 
#                                     asm.Call(
#                                         asm.Literal(operator.add), 
#                                         [
#                                             asm.Variable('t', np.int64), 
#                                             asm.Literal(val=np.int64(1))
#                                         ]
#                                     )
#                                 )            
#                             )
#                         )
#                     ), 
#                     asm.Return(asm.Variable('G', a_format))
#                 )
#             )
#         ),
#     )
# )