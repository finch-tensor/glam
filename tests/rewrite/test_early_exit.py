import pytest
import numpy as np

from glam.symbolic.environment import Namespace
from glam.rewrite.active_set import (
    apply_active_set_annotation,
    GlamActiveSetConsumer,
    GlamActiveSetProducer,
)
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
        GlamLoop(
            cond=Call(
                op=Literal("less"),
                args=(
                    Access(tns=Alias("t"), idxs=()),
                    Access(tns=Alias("N"), idxs=()),
                ),
            ),
            bodies=(
                GlamActiveSetProducer(
                    prev=Alias("G_prev"),
                    active_set=Alias("G_active"),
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
                        body=GlamEinsum(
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
        GlamLoop(
            cond=Call(
                op=Literal("logical_and"),
                args=(
                    Call(
                        op=Literal("less"),
                        args=(
                            Access(tns=Alias("t"), idxs=()),
                            Access(tns=Alias("N"), idxs=()),
                        ),
                    ),
                    Call(
                        op=Literal("greater"),
                        args=(
                            Access(tns=Alias("active_sum"), idxs=()),
                            Literal(np.int64(0)),
                        ),
                    ),
                ),
            ),
            bodies=(
                GlamActiveSetProducer(
                    prev=Alias("G_prev"),
                    active_set=Alias("G_active"),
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
                        body=GlamEinsum(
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
                GlamEinsum(
                    op=Literal("sum"),
                    tns=Alias("active_sum"),
                    idxs=(),
                    arg=Access(
                        tns=Alias("active"), idxs=(Index("i"), Index("j"))
                    ),
                ),
            ),
        ),
    ]
)
def test_early_exit(input_ast, expected_opt_ast):
    namespace = Namespace()
    opt_ast = apply_active_set(input_ast, namespace)
    assert opt_ast == expected_opt_ast
