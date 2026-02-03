import pytest
import numpy as np

from glam.symbolic.environment import Namespace
from glam.rewrite.early_exit import apply_early_exit
from glam.rewrite.active_set import (
    GlamActiveSetConsumer,
    GlamActiveSetProducer,
)
from glam.nodes import (
    GlamBufferReset,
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
        # Test Case 1: Early Exit Applicable
        (
            GlamBody(
                bodies=(
                    GlamLoop(
                        cond=Call(
                            op=Literal("<"),
                            args=(
                                Access(tns=Alias("t"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamActiveSetProducer(
                                producer_var=(
                                    (Alias("G_prev"), Alias("G_active"), Literal(2)),
                                ),
                                body=GlamActiveSetConsumer(
                                    active_predicate=(
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("i"), Index("k")),
                                        ),
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("k"), Index("j")),
                                        ),
                                    ),
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("+"),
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
                            GlamEinsum(
                                op=Literal("overwrite"),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("+"),
                                    args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                )
            ),
            GlamBody(
                bodies=(
                    GlamEinsum(
                        op=Literal("overwrite"),
                        tns=Alias("active_sum"),
                        idxs=(),
                        arg=Literal(1),
                    ),
                    GlamLoop(
                        cond=Call(
                            op=Literal("&&"),
                            args=(
                                Call(
                                    op=Literal("<"),
                                    args=(
                                        Access(tns=Alias("t"), idxs=()),
                                        Access(tns=Alias("N"), idxs=()),
                                    ),
                                ),
                                Call(
                                    op=Literal(">"),
                                    args=(
                                        Access(tns=Alias("active_sum"), idxs=()),
                                        Literal(0),
                                    ),
                                ),
                            ),
                        ),
                        bodies=(
                            GlamActiveSetProducer(
                                producer_var=(
                                    (Alias("G_prev"), Alias("G_active"), Literal(2)),
                                ),
                                body=GlamActiveSetConsumer(
                                    active_predicate=(
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("i"), Index("k")),
                                        ),
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("k"), Index("j")),
                                        ),
                                    ),
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("+"),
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
                            GlamEinsum(
                                op=Literal("overwrite"),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("+"),
                                    args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
                                ),
                            ),
                            GlamBufferReset(
                                tns=Alias("active_sum"),
                                val=Literal(0),
                            ),
                            GlamEinsum(
                                op=Literal("+"),
                                tns=Alias("active_sum"),
                                idxs=(),
                                arg=Access(
                                    tns=Alias("G_active"),
                                    idxs=(Index("i_0"), Index("i_1")),
                                ),
                            ),
                        ),
                    ),
                )
            ),
        ),
        # Test Case 2: Early Exit Not Applicable
        (
            GlamBody(
                bodies=(
                    GlamLoop(
                        cond=Call(
                            op=Literal("<"),
                            args=(
                                Access(tns=Alias("t"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamActiveSetProducer(
                                producer_var=(
                                    (Alias("G_prev"), Alias("G_active"), Literal(2)),
                                ),
                                body=GlamActiveSetConsumer(
                                    active_predicate=(
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("i"), Index("k")),
                                        ),
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("k"), Index("j")),
                                        ),
                                    ),
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("+"),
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
                            GlamEinsum(
                                op=Literal("overwrite"),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("+"),
                                    args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                    Produces((Alias("t"),)),
                )
            ),
            GlamBody(
                bodies=(
                    GlamLoop(
                        cond=Call(
                            op=Literal("<"),
                            args=(
                                Access(tns=Alias("t"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamActiveSetProducer(
                                producer_var=(
                                    (Alias("G_prev"), Alias("G_active"), Literal(2)),
                                ),
                                body=GlamActiveSetConsumer(
                                    active_predicate=(
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("i"), Index("k")),
                                        ),
                                        Access(
                                            tns=Alias("G_active"),
                                            idxs=(Index("k"), Index("j")),
                                        ),
                                    ),
                                    op=Literal("min"),
                                    tns=Alias("G"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("+"),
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
                            GlamEinsum(
                                op=Literal("overwrite"),
                                tns=Alias("t"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("+"),
                                    args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                    Produces((Alias("t"),)),
                )
            ),
        ),
    ],
)
def test_early_exit(input_ast, expected_opt_ast):
    namespace = Namespace()
    opt_ast = apply_early_exit(input_ast, namespace)
    assert opt_ast == expected_opt_ast
