import pytest
import numpy as np
import operator

from finchlite.algebra import overwrite, promote_min

from glam.optimize import apply_active_set_opt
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


@pytest.mark.parametrize(
    "input_ast, expected_opt_ast",
    [
        (
            GlamBody(
                bodies=(
                    GlamEinsum(
                        op=Literal(overwrite),
                        tns=Alias("t"),
                        idxs=(),
                        arg=Literal(np.int64(0)),
                    ),
                    GlamLoop(
                        cond=Call(
                            op=Literal(operator.lt),
                            args=(
                                Access(tns=Alias("t"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamEinsum(
                                op=Literal(promote_min),
                                tns=Alias("G"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    op=Literal(operator.add),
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
                                op=Literal(operator.add),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Literal(np.int64(1)),
                            ),
                        ),
                    ),
                    Produces((Alias("G"),)),
                )
            ),
            GlamBody(
                bodies=(
                    GlamEinsum(
                        op=Literal(overwrite),
                        tns=Alias("t"),
                        idxs=(),
                        arg=Literal(np.int64(0)),
                    ),
                    GlamEinsum(
                        op=Literal(overwrite),
                        tns=Alias("active_sum"),
                        idxs=(),
                        arg=Access(tns=Alias("N"), idxs=()),
                    ),
                    GlamLoop(
                        cond=Call(
                            op=Literal(operator.and_),
                            args=(
                                Call(
                                    op=Literal(operator.lt),
                                    args=(
                                        Access(tns=Alias("t"), idxs=()),
                                        Access(tns=Alias("N"), idxs=()),
                                    ),
                                ),
                                Call(
                                    op=Literal(operator.gt),
                                    args=(
                                        Access(tns=Alias("active_sum"), idxs=()),
                                        Literal(np.int64(0)),
                                    ),
                                ),
                            ),
                        ),
                        bodies=(
                            GlamEinsum(
                                op=Literal(overwrite),
                                tns=Alias("G_prev"),
                                idxs=(Index("i"), Index("j")),
                                arg=Access(
                                    tns=Alias("G"), idxs=(Index("i"), Index("j"))
                                ),
                            ),
                            GlamEinsum(
                                op=Literal(promote_min),
                                tns=Alias("G"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    op=Literal(operator.mul),
                                    args=(
                                        Call(
                                            op=Literal(operator.or_),
                                            args=(
                                                Access(
                                                    tns=Alias("active"),
                                                    idxs=(Index("i"), Index("k")),
                                                ),
                                                Access(
                                                    tns=Alias("active"),
                                                    idxs=(Index("k"), Index("j")),
                                                ),
                                            ),
                                        ),
                                        Call(
                                            op=Literal(operator.add),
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
                                ),
                            ),
                            GlamEinsum(
                                op=Literal(overwrite),
                                tns=Alias("active"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    Literal(operator.ne),
                                    (
                                        Access(
                                            tns=Alias("G"),
                                            idxs=(Index("i"), Index("j")),
                                        ),
                                        Access(
                                            tns=Alias("G_prev"),
                                            idxs=(Index("i"), Index("j")),
                                        ),
                                    ),
                                ),
                            ),
                            GlamEinsum(
                                op=Literal(operator.add),
                                tns=Alias("active_sum"),
                                idxs=(),
                                arg=Access(
                                    tns=Alias("active"), idxs=(Index("i"), Index("j"))
                                ),
                            ),
                            GlamEinsum(
                                op=Literal(operator.add),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Literal(np.int64(1)),
                            ),
                        ),
                    ),
                    Produces((Alias("G"),)),
                )
            ),
        )
    ],
)
def test_apply_active_set_opt(input_ast, expected_opt_ast):
    opt_ast = apply_active_set_opt(input_ast)
    assert opt_ast == expected_opt_ast
