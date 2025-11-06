import numpy as np
import ctypes
import operator
import pytest
import finchlite
import finchlite.finch_notation as ntn
from finchlite import ftype
from finchlite.compile import ExtentFType, NotationCompiler, dimension
from finchlite.symbolic import Reflector
import finchlite.finch_assembly as asm
from finchlite.algebra import promote_min
from finchlite.codegen import CCompiler

@pytest.mark.parametrize(
        "input, expected_out",
        [
            (
                [[0, 1, 100000], [100000, 0, 1], [100000, 100000, 0]],
                [[0, 1, 2], [100000, 0, 1], [100000, 100000, 0]],
            ),
            (
                [[0, 1, 100000, 10000], [100000, 0, 1, 10000], [100000, 100000, 0, 1], [100000, 100000, 100000, 0]],
                [[0, 1, 2, 3], [100000, 0, 1, 2], [100000, 100000, 0, 1], [100000, 100000, 100000, 0]],
            )
        ]
)
def test_compile_finch_ntn_to_asm(input, expected_out):
    a = np.array(input, dtype=np.float64)

    i = ntn.Variable("i", np.int64)
    j = ntn.Variable("j", np.int64)
    k = ntn.Variable("k", np.int64)

    a_buf = finchlite.compile.BufferizedNDArray(a)

    a_format = ftype(a_buf)

    A = ntn.Variable("A", a_format)
    A_ = ntn.Slot("A_", a_format)

    a_ik = ntn.Variable("a_ik", np.float64)
    a_kj = ntn.Variable("a_kj", np.float64)
    a_ij = ntn.Variable("a_ij", np.float64)

    n = ntn.Variable("m", ExtentFType(np.int64, np.int64))
    einsum_stmt = ntn.Module(
        (
            ntn.Function(
                ntn.Variable("fw_update_kernel", a_format),
                (A,),
                ntn.Block(
                    (
                        ntn.Assign(
                            n, ntn.Call(ntn.Literal(dimension), (A, ntn.Literal(0)))
                        ),
                        ntn.Unpack(A_, A),
                        ntn.Loop(
                            i,
                            n,
                            ntn.Loop(
                                k,
                                n,
                                ntn.Loop(
                                    j,
                                    n,
                                    ntn.Block(
                                        (
                                            ntn.Assign(
                                                a_ik,
                                                ntn.Unwrap(
                                                    ntn.Access(A_, ntn.Read(), (i, k))
                                                ),
                                            ),
                                            ntn.Assign(
                                                a_kj,
                                                ntn.Unwrap(
                                                    ntn.Access(A_, ntn.Read(), (k, j))
                                                ),
                                            ),
                                            ntn.Assign(
                                                a_ij,
                                                ntn.Call(
                                                    ntn.Literal(operator.add),
                                                    (a_ik, a_kj),
                                                ),
                                            ),
                                            ntn.Increment(
                                                ntn.Access(
                                                    A_,
                                                    ntn.Update(
                                                        ntn.Literal(promote_min)
                                                    ),
                                                    (i, j),
                                                ),
                                                a_ij,
                                            ),
                                        )
                                    ),
                                ),
                            ),
                        ),
                        ntn.Freeze(A_, ntn.Literal(promote_min)),
                        ntn.Repack(A_, A),
                        ntn.Return(A),
                    )
                ),
            ),
        )
    )

    einsum_stmt_asm = NotationCompiler(Reflector())(einsum_stmt)

    t = asm.Variable("t", np.int64)
    n = asm.Variable("n", np.int64)
    A = asm.Variable("A", a_format)
    asm_prgm = asm.Module(
        # tuple(einsum_stmt_asm.children) +
        (
            asm.Function(
                asm.Variable("floyd_warshall", a_format),
                (A, n),
                asm.Block(
                    (
                        asm.Assign(t, asm.Literal(np.int64(0))),
                        asm.WhileLoop(
                            asm.Call(asm.Literal(operator.lt), (t, n)),
                            asm.Block(
                                tuple(einsum_stmt_asm.children[0].children[2].children[:-2]) +
                                (
                                    asm.Assign(
                                        t,
                                        asm.Call(asm.Literal(operator.add), (t, asm.Literal(ctypes.c_int64(1))))
                                    ),
                                )
                            )
                        ),
                        asm.Return(A)
                    )
                )
            ),
        )
    )

    asm_mod = asm.AssemblyInterpreter()(asm_prgm)
    asm_mod.floyd_warshall(a_buf, np.int64(3))
    result = np.reshape(a_buf.buf.arr, (len(input), len(input[0])))
    np.testing.assert_equal(result, expected_out)