import pytest
from glam.nodes import (
    GlamBody,
    GlamEinsum,
    Literal,
    Alias,
    GlamLoop,
    Call,
    Access,
    Index,
    Produces,
)
from glam.backend.finch import FinchBackend
import finch
import numpy as np


@pytest.mark.parametrize(
    "glam_ast, input, expected_output",
    [
        (
            GlamBody(
                bodies=(
                    GlamEinsum(
                        op=Literal("overwrite"),
                        tns=Alias("t"),
                        idxs=(),
                        arg=Literal(0),
                    ),
                    GlamLoop(
                        cond=Call(
                            op=Literal("less"),
                            args=(
                                Access(tns=Alias("t"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamEinsum(
                                op=Literal("min"),
                                tns=Alias("G"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    op=Literal("add"),
                                    args=(
                                        Access(
                                            tns=Alias("G"),
                                            idxs=(Index("i"), Index("k")),
                                        ),
                                        Access(
                                            tns=Alias("G"),
                                            idxs=(Index("k"), Index("j")),
                                        ),
                                    ),
                                ),
                            ),
                            GlamEinsum(
                                op=Literal("overwrite"),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("add"),
                                    args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                    Produces((Alias("G"),)),
                )
            ),
            np.array([[0, 1, 100000], [100000, 0, 1], [100000, 100000, 0]]),
            np.array([[0, 1, 2], [100000, 0, 1], [100000, 100000, 0]]),
        )
    ],
)
def test_compile_to_finch(glam_ast, input, expected_output):
    backend = FinchBackend()

    G = finch.Tensor(input).to_storage(
        finch.Storage(finch.Dense(finch.SparseList(finch.Element(finch.int64(100000)))))
    )
    t = finch.asarray(np.asarray(0))
    N = finch.asarray(np.asarray(3))
    res = backend(glam_ast, G=G, t=t, N=N)
    np.testing.assert_equal(res.todense(), expected_output)
