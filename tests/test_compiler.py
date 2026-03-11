import pytest
import numpy as np
from finch.julia import jl
from finch import FinchJLTensor, COMPILE_JULIA

from glam.nodes import Alias
from glam.compiler import GlamCompiler


@pytest.mark.parametrize(
    "glam_prgm, in_bindings, exp_output",
    [
         (
            """
                glam_kernel(A, B, C, n)
                    while n[] > 0
                        C[i,j] += A[i,k] * B[k,j]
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
                        np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
                    )
                ),
                Alias("n"): FinchJLTensor(jl.Scalar(3)),
            },
            FinchJLTensor(
                jl.Tensor(
                    jl.Dense(jl.Dense(jl.Element(0))),
                    np.array([[ 84,  90,  96],[201, 216, 231],[318, 342, 366]]),
                )
            ),
        ),
        (
            """
                glam_kernel(A, B, n)
                    while n[] > 0
                        A[i,j] += A[i,k] * B[k,j]
                    end
                    return A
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
                Alias("A_buf"): FinchJLTensor(
                    jl.Tensor(
                        jl.Dense(jl.Dense(jl.Element(0))),
                        np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]]),
                    )
                ),
                Alias("n"): FinchJLTensor(jl.Scalar(3)),
            },
            FinchJLTensor(
                jl.Tensor(
                    jl.Dense(jl.Dense(jl.Element(0))),
                    np.array([[150444, 161892, 173340], [361206, 388692, 416178], [571968, 615492, 659016]]),
                )
            ),
        ),
    ],
)
def test_compiler(glam_prgm, in_bindings, exp_output):
    compiler = GlamCompiler(COMPILE_JULIA)
    output = compiler(glam_prgm, in_bindings, False)
    assert output[0] == exp_output
