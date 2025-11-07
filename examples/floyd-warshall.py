import numpy as np
np.set_printoptions(suppress=True)

from glam import parse_glam, GlamCompiler
from finchlite.compile import BufferizedNDArray
import finchlite.finch_assembly as asm
from finchlite import ftype

###################################################
#             Floyd Warshall (in GLAM)            #
###################################################
fw_glam_prgm = """
                t[] = 0
                while t[] < N[]
                    G[i,j] min= G[i,k] + G[k,j]
                    t[] += 1
                end
                return G
            """
###################################################
#                  END                            #
###################################################

if __name__ == "__main__":
    # Input graph
    G = [[0,        1,      100000,     10000], 
        [100000,    0,      1,          10000], 
        [100000,    100000, 0,          1    ], 
        [100000,    100000, 100000,     0.   ]]
    G_buf = BufferizedNDArray(np.array(G, dtype=np.float64))

    # Compile Glam
    glam_prgm = parse_glam(fw_glam_prgm)
    output_asm = GlamCompiler()(glam_prgm, {"G": ftype(G_buf), "N": np.int64, "t": np.int64})
    asm_mod = asm.AssemblyInterpreter()(output_asm)

    # Run kernel and print result
    asm_mod.glam_kernel(G_buf, np.int64(len(G)), np.int64(0))
    result = np.reshape(G_buf.buf.arr, (len(G), len(G[0])))
    print(result)