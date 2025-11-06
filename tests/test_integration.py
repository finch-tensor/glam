import pytest
import numpy as np
from glam import parse_glam, GlamCompiler
from finchlite.compile import BufferizedNDArray
import finchlite.finch_assembly as asm
from finchlite import ftype

@pytest.mark.parametrize(
    "prgm, input, expected_output",
    [
        (
            """
                t[] = 0
                while t[] < N[]
                    G[i,j] min= G[i,k] + G[k,j]
                    t[] += 1
                end
                return G
            """,
            [[0, 1, 100000], [100000, 0, 1], [100000, 100000, 0]],
            [[0, 1, 2], [100000, 0, 1], [100000, 100000, 0]]
        ),
        (
            """
                t[] = 0
                while t[] < N[]
                    G[i,j] min= G[i,k] + G[k,j]
                    t[] += 1
                end
                return G
            """,
            [[0, 1, 100000, 10000], [100000, 0, 1, 10000], [100000, 100000, 0, 1], [100000, 100000, 100000, 0]],
            [[0, 1, 2, 3], [100000, 0, 1, 2], [100000, 100000, 0, 1], [100000, 100000, 100000, 0]],
        ),
    ]
)
def test_floyd_warshall(prgm, input, expected_output):
    # Dummy data to obtain the bufferized ND array type
    a = np.zeros(dtype=np.float64, shape=(3, 3))
    a_format = ftype(BufferizedNDArray(a))

    glam_prgm = parse_glam(prgm)
    output_asm = GlamCompiler()(glam_prgm, {"G": a_format, "N": np.int64, "t": np.int64})
    asm_mod = asm.AssemblyInterpreter()(output_asm)

    a = np.array(input, dtype=np.float64)
    a_buf = BufferizedNDArray(a)
    asm_mod.glam_kernel(a_buf, np.int64(3), np.int64(0))
    result = np.reshape(a_buf.buf.arr, (len(input), len(input[0])))
    np.testing.assert_equal(result, expected_output)