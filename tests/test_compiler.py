import pytest
import numpy as np
from .julia import jl
from finch import FinchJLTensor, COMPILE_JULIA

from glam.nodes import Alias
from glam.compiler import GlamCompiler


@pytest.mark.parametrize(
    "glam_prgm, in_bindings, exp_output",
    [
        (
            """
                glam_kernel(A, B, C, n)
                    t[] = 0
                    while t[] < n[]
                        C[i,j] += A[i,k] + B[k,j]
                        t[] = t[] + 1
                    end
                    return C
                end
            """,
            {
                Alias("A"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(0))),
                        np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                    )
                ),
                Alias("B"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(0))),
                        np.array([[10, 11, 12], [13, 14, 15], [16, 17, 18]]),
                    )
                ),
                Alias("C"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(0))),
                        np.array([[0, 0, 12], [13, 14, 15], [16, 17, 18]]),
                    )
                ),
                Alias("n"): FinchJLTensor(jl.Scalar(3)),
            },
            FinchJLTensor(
                jl.Tensor(
                    jl.Dense(jl.Dense(jl.Element(0))),
                    np.array([[252, 270, 288], [603, 648, 693], [954, 1026, 1098]]),
                )
            ),
        ),
    ],
)
def test_compiler(glam_prgm, in_bindings, exp_output):
    compiler = GlamCompiler(COMPILE_JULIA)
    output = compiler(glam_prgm, in_bindings, False)
    assert output == exp_output
