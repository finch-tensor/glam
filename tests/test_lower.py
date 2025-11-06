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
from finchlite.compile import ExtentFType, NotationCompiler, dimension, BufferizedNDArray
from finchlite.symbolic import Reflector
import finchlite.finch_notation as ntn
import finchlite.finch_assembly as asm

# Dummy data to obtain the bufferized ND array type
a = np.zeros(dtype=np.float64, shape=(3, 3))
a_format = ftype(BufferizedNDArray(a))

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
                                        ntn.Variable("j", np.int64),
                                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                        ntn.Loop(
                                            ntn.Variable("k", np.int64),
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
                                        ntn.Variable("j", np.int64),
                                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                        ntn.Loop(
                                            ntn.Variable("k", np.int64),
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
        )
    ]
)
def test_einsum_lower_to_finch_ntn(glam_ast, expected_ntn):
    compiler = GlamCompiler()
    compiler._set_var_type_dict({"A": a_format, "B": a_format})
    einsum_ntn = compiler._einsum_lower(glam_ast)
    assert einsum_ntn == expected_ntn

@pytest.mark.parametrize(
    "glam_ast, input, expected_output",
    [
        (
            GlamBody(
                bodies=(
                    GlamEinsum(op=Literal(overwrite), tns=Alias('t'), idxs=(), arg=Literal(np.int64(0))), 
                    GlamLoop(
                        cond=Call(op=Literal(operator.lt), args=(Access(tns=Alias('t'), idxs=()), Access(tns=Alias('N'), idxs=()))), 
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
def test_lower_to_finch_asm(glam_ast, input, expected_output):
    output_asm = GlamCompiler()(glam_ast, {"G": a_format, "N": np.int64, "t": np.int64})
    asm_mod = asm.AssemblyInterpreter()(output_asm)

    a = np.array(input, dtype=np.float64)
    a_buf = BufferizedNDArray(a)
    asm_mod.glam_kernel(a_buf, np.int64(3), np.int64(0))
    result = np.reshape(a_buf.buf.arr, (len(input), len(input[0])))
    np.testing.assert_equal(result, expected_output)