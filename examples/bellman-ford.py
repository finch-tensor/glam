import numpy as np
np.set_printoptions(suppress=True)

from glam import parse_glam, GlamCompiler
from finchlite.compile import BufferizedNDArray
import finchlite.finch_assembly as asm
from finchlite import ftype

###################################################
#             Bellman Ford (in GLAM)              #
###################################################
bf_glam_prgm = """
                t[] = 0
                while t[] < N[]
                    G[j] min= G[i] + A[i,j]
                    t[] += 1
                end
                return G
            """
###################################################
#                  END                            #
###################################################

if __name__ == "__main__":
    # Inputs
    A = [[0,        1,      100000,     10000], 
        [100000,    0,      1,          10000], 
        [100000,    100000, 0,          1    ], 
        [100000,    100000, 100000,     0.   ]]
    G = [0, 100000, 100000, 100000]

    A_buf = BufferizedNDArray(np.array(A, dtype=np.float64))
    G_buf = BufferizedNDArray(np.array(G, dtype=np.float64))

    # Compile Glam
    glam_prgm = parse_glam(bf_glam_prgm)
    output_asm = GlamCompiler()(glam_prgm, {"G": ftype(G_buf), "A": ftype(A_buf), "N": np.int64, "t": np.int64})
    asm_mod = asm.AssemblyInterpreter()(output_asm)

    # Run kernel and print result
    asm_mod.glam_kernel(G_buf, A_buf, np.int64(len(A)), np.int64(0))
    print(G_buf.buf.arr)