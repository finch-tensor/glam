import finch
import numpy as np
from glam.compiler import GlamCompiler
from glam.backend.codegen import PythonCodegen
from types import ModuleType

prgm = """
    bellman_ford(G,D,n)
        t[] = 0
        while t[] < n[]
            D[j] min= D[i] + G[i,j]
            t[] = t[] + 1
        end
        return D
    end
"""


if __name__ == "__main__":
    graph_np = np.array(
        [
            [0, 1, np.inf, np.inf],
            [np.inf, 0, 1, np.inf],
            [np.inf, np.inf, 0, 1],
            [np.inf, np.inf, np.inf, 0],
        ]
    )

    graph_tns = finch.Tensor(graph_np).to_storage(
        finch.Storage(
            finch.Dense(finch.SparseByteMap(finch.Element(finch.float64(np.inf))))
        )
    )

    distance_np = np.array([0, np.inf, np.inf, np.inf])
    distance_tns = finch.Tensor(distance_np).to_storage(
        finch.Storage(finch.Dense(finch.Element(finch.float64(np.inf))))
    )

    compiler = GlamCompiler(PythonCodegen())
    py_prgm = compiler(prgm, should_optimize=False)

    compiler_py_prgm = compile(py_prgm, "", "exec")
    glam_module = ModuleType("GlamModule")
    exec(compiler_py_prgm, glam_module.__dict__)
    result = glam_module.bellman_ford(finch, graph_tns, distance_tns, graph_np.shape[0])

    print(result.todense())
