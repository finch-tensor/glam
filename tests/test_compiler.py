import pytest
from glam.compiler import GlamCompiler
from types import ModuleType

# TODO: implement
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
            None,
            None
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
            None,
            None
        ),
    ],
)
def test_compiler(glam_prgm, input_args, expected_out):
    pass
