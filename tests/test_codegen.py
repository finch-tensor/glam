import numpy as np
import operator
import pytest
import finchlite
import finchlite.finch_notation as ntn
from finchlite import ftype
from finchlite.compile import ExtentFType, NotationCompiler, dimension
from finchlite.symbolic import Reflector
import finchlite.finch_assembly as asm
from finchlite.algebra import promote_min

@pytest.mark.parametrize(
        "input, expected_out",
        [
            (
                [[0, 1, 100000], [100000, 0, 1], [100000, 100000, 0]],
                [[0, 1, 2], [100000, 0, 1], [100000, 100000, 0]],
            )
        ]
)
def test_compile_finch_ntn(input, expected_out):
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
    prgm = ntn.Module(
        (
            ntn.Function(
                ntn.Variable("floyd_warshall", a_format),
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

    asm_program = NotationCompiler(Reflector())(prgm)
    asm_mod = asm.AssemblyInterpreter()(asm_program)
    asm_mod.floyd_warshall(a_buf)
    result = np.reshape(a_buf.buf.arr, (len(input), len(input[0])))
    np.testing.assert_equal(result, expected_out)