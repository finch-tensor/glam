import pytest
from glam.compiler import GlamCompiler
from glam.backend.codegen import PythonCodegen
import finch as xp
from types import ModuleType


@pytest.mark.parametrize(
    "glam_prgm, input_args, expected_out",
    [
        (
            """
                glam_kernel(G,n)
                    t[] = 0
                    while t[] < n[]
                        G[i,j] min= G[i,k] + G[k,j]
                        t[] = t[] + 1
                    end
                    return G
                end
            """,
            {
                "G": xp.Tensor(
                    [
                        [0, 1, float("inf"), float("inf")],
                        [float("inf"), 0, 1, float("inf")],
                        [float("inf"), float("inf"), 0, 1],
                        [float("inf"), float("inf"), float("inf"), 0],
                    ]
                ).to_storage(
                    xp.Storage(
                        xp.Dense(xp.SparseByteMap(xp.Element(xp.float64(float("inf")))))
                    )
                ),
                "n": 4,
            },
            [
                [0, 1, 2, 3],
                [float("inf"), 0, 1, 2],
                [float("inf"), float("inf"), 0, 1],
                [float("inf"), float("inf"), float("inf"), 0],
            ],
        ),
        (
            """
                glam_kernel(G,D,n)
                    t[] = 0
                    while t[] < n[]
                        D[j] min= D[i] + G[i,j]
                        t[] = t[] + 1
                    end
                    return D
                end
            """,
            {
                "G": xp.Tensor(
                    [
                        [0, 1, float("inf"), float("inf")],
                        [float("inf"), 0, 1, float("inf")],
                        [float("inf"), float("inf"), 0, 1],
                        [float("inf"), float("inf"), float("inf"), 0],
                    ]
                ).to_storage(
                    xp.Storage(
                        xp.Dense(xp.SparseByteMap(xp.Element(xp.float64(float("inf")))))
                    )
                ),
                "D": xp.Tensor(
                    [0, float("inf"), float("inf"), float("inf")]
                ).to_storage(
                    xp.Storage(xp.Dense(xp.Element(xp.float64(float("inf")))))
                ),
                "n": 4,
            },
            [0, 1, 2, 3],
        ),
    ],
)
def test_compiler(glam_prgm, input_args, expected_out):

    compiler = GlamCompiler(PythonCodegen())
    py_prgm = compiler(glam_prgm, should_optimize=False)

    compiler_py_prgm = compile(py_prgm, "", "exec")
    glam_module = ModuleType("GlamModule")
    exec(compiler_py_prgm, glam_module.__dict__)
    result = glam_module.glam_kernel(xp, *input_args.values())

    assert (result.todense() == expected_out).all()
