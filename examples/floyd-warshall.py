import finch
import numpy as np
from glam.compiler import GlamCompiler
from glam.backend.codegen import PythonCodegen

prgm = """
    floyd_warshall(G,n)
        t[] = 0
        while t[] < n[]
            G[i,j] min= G[i,k] + G[k,j]
            t[] = t[] + 1
        end
        return G
    end
"""


if __name__ == "__main__":
    input = np.array(
        [
            [0, 1, np.inf, np.inf],
            [np.inf, 0, 1, np.inf],
            [np.inf, np.inf, 0, 1],
            [np.inf, np.inf, np.inf, 0],
        ]
    )

    input_tns = finch.Tensor(input).to_storage(
        finch.Storage(
            finch.Dense(finch.SparseByteMap(finch.Element(finch.float64(np.inf))))
        )
    )

    compiler = GlamCompiler(PythonCodegen())
    py_prgm = compiler(prgm, should_optimize=False)

    compiler_py_prgm = compile(py_prgm, "", "exec")
    exec(compiler_py_prgm)
    result = floyd_warshall(finch, input_tns, input.shape[0])

    print(result.todense())
