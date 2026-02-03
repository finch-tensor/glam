from glam.compiler import GlamCompiler
from glam.backend.codegen import JuliaCodegen

import juliacall as jc  # noqa: F401
from juliacall import Main as jl  # noqa: E402, F401
from scipy.io import mmread
import time
import numpy as np

prgm = """
    floyd_warshall(G,n,t)
        t[] = 0
        while t[] < n[]
            G[i,j] min= G[i,k] + G[k,j]
            t[] = t[] + 1
        end
        return G
    end
"""

if __name__ == "__main__":
    # Load the matrix, slice it and convert it to column order.
    # When slicing we subtract lower bound by 1 since julia indexing starts from 1
    m = mmread("luxembourg_osm.mtx", spmatrix=False)
    mtx = m.toarray()[14999:17000, 14999:17000].copy(order="F")
    mtx = np.where(mtx == 0, float("inf"), mtx)

    print("Compiling kernel...\n")
    compiler = GlamCompiler(JuliaCodegen())
    julia_func = compiler(prgm, should_optimize=False)

    print(julia_func)
    print("\n\nExecuting kernel...\n")

    jl.seval("using Finch")
    jl.seval(julia_func)
    jl.G = jl.Tensor(jl.Dense(jl.SparseByteMap(jl.Element(float("inf")))), mtx)
    jl.n = jl.Scalar(20) #jl.Scalar(2001)
    jl.t = jl.Scalar(0)

    start_time = time.perf_counter()
    jl.seval("floyd_warshall(G,n,t)")
    end_time = time.perf_counter()
    print(f"Execution time: {(end_time-start_time):.4f} seconds")
