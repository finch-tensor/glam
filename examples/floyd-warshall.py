import finch
from glam.compiler import GlamCompiler
from glam.backend.codegen import PythonCodegen
from types import ModuleType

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
    input = [
        [0, 1, float("inf"), float("inf")],
        [float("inf"), 0, 1, float("inf")],
        [float("inf"), float("inf"), 0, 1],
        [float("inf"), float("inf"), float("inf"), 0],
    ]

    input_tns = finch.Tensor(input).to_storage(
        finch.Storage(
            finch.Dense(finch.SparseByteMap(finch.Element(finch.float64(float("inf")))))
        )
    )

    compiler = GlamCompiler(PythonCodegen())
    py_prgm = compiler(prgm, should_optimize=False)

    compiler_py_prgm = compile(py_prgm, "", "exec")
    glam_module = ModuleType("GlamModule")
    exec(compiler_py_prgm, glam_module.__dict__)
    result = glam_module.floyd_warshall(finch, input_tns, len(input))

    print(result.todense())
