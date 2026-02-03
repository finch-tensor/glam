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

compiled_prgm = """
function floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)
    t_2 = copyto!(similar(t),t)
    @finch begin
        t[] = 0
    end
    @finch begin
        active_sum[] = 1
    end
    @finch begin
        for i_1 = _
            for i_0 = _
                G_active_2[i_0,i_1] = true
            end
        end
    end
    while t[] < n[] && active_sum[] > 0
        @finch begin
            for i_1 = _
                for i_0 = _
                    if G_active_2[i_0,i_1]
                        G_prev_2[i_0,i_1] = G[i_0,i_1]
                    end
                end
            end
        end
        @finch begin
            for j = _
                for k = _
                    for i = _
                        if G_active_2[i,k] || G_active_2[k,j]
                            G_prev_2[i,j] <<min>>= G[i,k] + G[k,j]
                        end
                    end
                end
            end
        end
        G, G_prev_2 = G_prev_2, G
        @finch G_active_2 .= false
        @finch begin
            for i_1 = _
                for i_0 = _
                    G_active_2[i_0,i_1] = G[i_0,i_1] != G_prev_2[i_0,i_1]
                end
            end
        end
        @finch begin
            t_2[] = t[] + 1
        end
        t, t_2 = t_2, t
        @finch active_sum .= 0
        @finch begin
            for i_1 = _
                for i_0 = _
                    active_sum[] += G_active_2[i_0,i_1]
                end
            end
        end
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
    # compiler = GlamCompiler(JuliaCodegen())
    # julia_func = compiler(prgm, should_optimize=True)
    julia_func = compiled_prgm

    print(julia_func)
    print("\n\nExecuting kernel...\n")

    n = 2001
    jl.seval("using Finch")
    jl.seval(julia_func)
    jl.G = jl.Tensor(jl.Dense(jl.Dense(jl.Element(float("inf")))), mtx)
    jl.n = jl.Scalar(n)
    jl.t = jl.Scalar(0)
    jl.active_sum = jl.Scalar(0)
    jl.G_prev_2 = jl.Tensor(jl.Dense(jl.Dense(jl.Element(float("inf")))),n,n)
    jl.G_active_2 = jl.Tensor(jl.Dense(jl.SparseByteMap(jl.Pattern())),n,n)

    start_time = time.perf_counter()
    jl.seval("floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)")
    end_time = time.perf_counter()
    print(f"[Run 1] Execution time: {(end_time-start_time):.4f} seconds")

    jl.G = jl.Tensor(jl.Dense(jl.Dense(jl.Element(float("inf")))), mtx)
    jl.n = jl.Scalar(n)
    jl.t = jl.Scalar(0)
    jl.active_sum = jl.Scalar(0)
    jl.G_prev_2 = jl.Tensor(jl.Dense(jl.Dense(jl.Element(float("inf")))),n,n)
    jl.G_active_2 = jl.Tensor(jl.Dense(jl.SparseByteMap(jl.Pattern())),n,n)

    start_time = time.perf_counter()
    jl.seval("floyd_warshall(G,n,t,active_sum,G_prev_2,G_active_2)")
    end_time = time.perf_counter()
    print(f"[Run 2] Execution time: {(end_time-start_time):.4f} seconds")
