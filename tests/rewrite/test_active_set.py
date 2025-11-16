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
    "input_args, input_ast, expected_opt_ast",
    [
        # Test Case 1: Floyd Warshall
        (
            ["G", "t", "N"],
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
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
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
        ),
        # Test Case 2: Bellman Ford
        (
            ["G", "A", "t", "N"],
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
                        idxs=(Index("j"),),
                        arg=Call(
                            op=Literal("add"),
                            args=(
                                Access(
                                    tns=Alias("G"),
                                    idxs=(Index("i"),),
                                ),
                                Access(
                                    tns=Alias("A"),
                                    idxs=(Index("i"), Index("j")),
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
                    op=Literal("less"),
                    args=(
                        Access(tns=Alias("t"), idxs=()),
                        Access(tns=Alias("N"), idxs=()),
                    ),
                ),
                bodies=(
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamActiveSetConsumer(
                            active_predicate=(
                                Access(
                                    tns=Alias("G_active"),
                                    idxs=(Index("i"),),
                                ),
                            ),
                            op=Literal("min"),
                            tns=Alias("G"),
                            idxs=(Index("j"),),
                            arg=Call(
                                op=Literal("add"),
                                args=(
                                    Access(
                                        tns=Alias("G"),
                                        idxs=(Index("i"),),
                                    ),
                                    Access(
                                        tns=Alias("A"),
                                        idxs=(Index("i"), Index("j")),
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
        ),
        # Test Case 3: Fictitious Algorithm - Producers before consumer
        (
            ["G", "A", "t", "N"],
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
                        op=Literal("sum"),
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
                        op=Literal("sum"),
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
                        op=Literal("min"),
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                        op=Literal("sum"),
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
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
        ),
        # Test Case 4: Fictitious Algorithm - Producers after consumer
        (
            ["G", "A", "t", "N"],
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                    GlamEinsum(
                        op=Literal("sum"),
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
                        op=Literal("sum"),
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
            GlamLoop(
                cond=Call(
                    op=Literal("less"),
                    args=(
                        Access(tns=Alias("t"), idxs=()),
                        Access(tns=Alias("N"), idxs=()),
                    ),
                ),
                bodies=(
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                    GlamEinsum(
                        op=Literal("sum"),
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
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
            ),
        ),
        # Test Case 5: Fictitious Algorithm - Interleaved Producer before Consumer combination
        (
            ["G", "A", "t", "N"],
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
                        op=Literal("sum"),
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
                        op=Literal("min"),
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                        op=Literal("sum"),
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
                        op=Literal("min"),
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
        ),
        # Test Case 6: Fictitious Algorithm - Interleaved Producer after Consumer combination
        (
            ["G", "A", "t", "N"],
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                        op=Literal("sum"),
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
                        op=Literal("min"),
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                        op=Literal("sum"),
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
            GlamLoop(
                cond=Call(
                    op=Literal("less"),
                    args=(
                        Access(tns=Alias("t"), idxs=()),
                        Access(tns=Alias("N"), idxs=()),
                    ),
                ),
                bodies=(
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
        ),
        # Test Case 7: Fictitious Algorithm - Distinct Producers/Consumers in Nested Loops
        (
            ["G", "A", "t", "p", "N"],
            GlamLoop(
                cond=Call(
                    op=Literal("less"),
                    args=(
                        Access(tns=Alias("t"), idxs=()),
                        Access(tns=Alias("N"), idxs=()),
                    ),
                ),
                bodies=(
                    GlamLoop(
                        cond=Call(
                            op=Literal("less"),
                            args=(
                                Access(tns=Alias("p"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamEinsum(
                                op=Literal("sum"),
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
                                op=Literal("min"),
                                tns=Alias("A"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    op=Literal("mul"),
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
                                tns=Alias("p"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("add"),
                                    args=(Access(tns=Alias("p"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                    GlamEinsum(
                        op=Literal("sum"),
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
                        op=Literal("min"),
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
            GlamLoop(
                cond=Call(
                    op=Literal("less"),
                    args=(
                        Access(tns=Alias("t"), idxs=()),
                        Access(tns=Alias("N"), idxs=()),
                    ),
                ),
                bodies=(
                    GlamLoop(
                        cond=Call(
                            op=Literal("less"),
                            args=(
                                Access(tns=Alias("p"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamActiveSetProducer(
                                producer_var=((Alias("G_prev"), Alias("G_active")),),
                                body=GlamEinsum(
                                    op=Literal("sum"),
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
                            GlamActiveSetConsumer(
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
                                tns=Alias("A"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    op=Literal("mul"),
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
                                tns=Alias("p"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("add"),
                                    args=(Access(tns=Alias("p"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                    GlamActiveSetProducer(
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamEinsum(
                            op=Literal("sum"),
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
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
        ),
        # Test Case 8: Fictitious Algorithm - Shared Producers/Consumers across Nested Loops
        (
            ["G", "A", "t", "p", "N"],
            GlamLoop(
                cond=Call(
                    op=Literal("less"),
                    args=(
                        Access(tns=Alias("t"), idxs=()),
                        Access(tns=Alias("N"), idxs=()),
                    ),
                ),
                bodies=(
                    GlamLoop(
                        cond=Call(
                            op=Literal("less"),
                            args=(
                                Access(tns=Alias("p"), idxs=()),
                                Access(tns=Alias("N"), idxs=()),
                            ),
                        ),
                        bodies=(
                            GlamEinsum(
                                op=Literal("sum"),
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
                                op=Literal("min"),
                                tns=Alias("A"),
                                idxs=(Index("i"), Index("j")),
                                arg=Call(
                                    op=Literal("mul"),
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
                                tns=Alias("p"),
                                idxs=(),
                                arg=Call(
                                    op=Literal("add"),
                                    args=(Access(tns=Alias("p"), idxs=()), Literal(1)),
                                ),
                            ),
                        ),
                    ),
                    GlamEinsum(
                        op=Literal("min"),
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
                        producer_var=((Alias("G_prev"), Alias("G_active")),),
                        body=GlamLoop(
                            cond=Call(
                                op=Literal("less"),
                                args=(
                                    Access(tns=Alias("p"), idxs=()),
                                    Access(tns=Alias("N"), idxs=()),
                                ),
                            ),
                            bodies=(
                                GlamActiveSetProducer(
                                    producer_var=((Alias("G_prev"), Alias("G_active")),),
                                    body=GlamEinsum(
                                        op=Literal("sum"),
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
                                GlamActiveSetConsumer(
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
                                    tns=Alias("A"),
                                    idxs=(Index("i"), Index("j")),
                                    arg=Call(
                                        op=Literal("mul"),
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
                                    tns=Alias("p"),
                                    idxs=(),
                                    arg=Call(
                                        op=Literal("add"),
                                        args=(Access(tns=Alias("p"), idxs=()), Literal(1)),
                                    ),
                                ),
                            ),
                        ),
                    ),
                    GlamActiveSetConsumer(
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
                        tns=Alias("A"),
                        idxs=(Index("i"), Index("j")),
                        arg=Call(
                            op=Literal("mul"),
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
        ),
    ],
)
def test_apply_active_set_annotation(input_args, input_ast, expected_opt_ast):
    namespace = Namespace(input_ast, input_args)
    opt_ast = apply_active_set_annotation(input_ast, namespace)
    assert opt_ast == expected_opt_ast


# @pytest.mark.parametrize(
#     "input_ast, expected_opt_ast",
#     [
#         (
#             GlamLoop(
#                 cond=Call(
#                     op=Literal("less"),
#                     args=(
#                         Access(tns=Alias("t"), idxs=()),
#                         Access(tns=Alias("N"), idxs=()),
#                     ),
#                 ),
#                 bodies=(
#                     GlamActiveSetProducer(
#                         prev=Alias("G_prev"),
#                         active_set=Alias("G_active"),
#                         body=GlamActiveSetConsumer(
#                             active_predicate=(
#                                 Access(
#                                     tns=Alias("G_active"),
#                                     idxs=(Index("i"), Index("k")),
#                                 ),
#                                 Access(
#                                     tns=Alias("G_active"),
#                                     idxs=(Index("k"), Index("j")),
#                                 ),
#                             ),
#                             body=GlamEinsum(
#                                 op=Literal("min"),
#                                 tns=Alias("G"),
#                                 idxs=(Index("i"), Index("j")),
#                                 arg=Call(
#                                     op=Literal("add"),
#                                     args=(
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("i"), Index("k")),
#                                         ),
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("k"), Index("j")),
#                                         ),
#                                     ),
#                                 ),
#                             ),
#                         ),
#                     ),
#                     GlamEinsum(
#                         op=Literal("overwrite"),
#                         tns=Alias("t"),
#                         idxs=(),
#                         arg=Call(
#                             op=Literal("add"),
#                             args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
#                         ),
#                     ),
#                 ),
#             ),
#             GlamLoop(
#                 cond=Call(
#                     op=Literal("less"),
#                     args=(
#                         Access(tns=Alias("t"), idxs=()),
#                         Access(tns=Alias("N"), idxs=()),
#                     ),
#                 ),
#                 bodies=(
#                     GlamEinsum(
#                         op=Literal("overwrite"),
#                         tns=Alias("G_prev"),
#                         idxs=(Index("i_0"), Index("i_1")),
#                         arg=Access(
#                             tns=Alias("G"), idxs=(Index("i_0"), Index("i_1"))
#                         ),
#                     ),
#                     GlamEinsum(
#                         op=Literal("min"),
#                         tns=Alias("G"),
#                         idxs=(Index("i"), Index("j")),
#                         arg=Call(
#                             op=Literal("multiply"),
#                             args=(
#                                 Call(
#                                     op=Literal("logical_or"),
#                                     args=(
#                                         Access(
#                                             tns=Alias("G_active"),
#                                             idxs=(Index("i"), Index("k")),
#                                         ),
#                                         Access(
#                                             tns=Alias("G_active"),
#                                             idxs=(Index("k"), Index("j")),
#                                         ),
#                                     ),
#                                 ),
#                                 Call(
#                                     op=Literal("add"),
#                                     args=(
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("i"), Index("k")),
#                                         ),
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("k"), Index("j")),
#                                         ),
#                                     ),
#                                 ),
#                             ),
#                         ),
#                     ),
#                     GlamEinsum(
#                         op=Literal("overwrite"),
#                         tns=Alias("G_active"),
#                         idxs=(Index("i_0"), Index("i_1")),
#                         arg=Call(
#                             Literal("not_equal"),
#                             (
#                                 Access(
#                                     tns=Alias("G"),
#                                     idxs=(Index("i_0"), Index("i_1")),
#                                 ),
#                                 Access(
#                                     tns=Alias("G_prev"),
#                                     idxs=(Index("i_0"), Index("i_1")),
#                                 ),
#                             ),
#                         ),
#                     ),
#                     GlamEinsum(
#                         op=Literal("overwrite"),
#                         tns=Alias("t"),
#                         idxs=(),
#                         arg=Call(
#                             op=Literal("add"),
#                             args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
#                         ),
#                     ),
#                 ),
#             ),
#         )
#     ],
# )
# def test_active_set_rewrite(input_ast, expected_opt_ast):
#     rw_ast = rewrite_as_nodes(input_ast)
#     assert rw_ast == expected_opt_ast

# @pytest.mark.parametrize(
#     "input_ast, expected_opt_ast",
#     [
#         GlamLoop(
#             cond=Call(
#                 op=Literal("less"),
#                 args=(
#                     Access(tns=Alias("t"), idxs=()),
#                     Access(tns=Alias("N"), idxs=()),
#                 ),
#             ),
#             bodies=(
#                 GlamActiveSetProducer(
#                     prev=Alias("G_prev"),
#                     active_set=Alias("G_active"),
#                     body=GlamActiveSetConsumer(
#                         active_predicate=(
#                             Access(
#                                 tns=Alias("G_active"),
#                                 idxs=(Index("i"), Index("k")),
#                             ),
#                             Access(
#                                 tns=Alias("G_active"),
#                                 idxs=(Index("k"), Index("j")),
#                             ),
#                         ),
#                         body=GlamEinsum(
#                             op=Literal("min"),
#                             tns=Alias("G"),
#                             idxs=(Index("i"), Index("j")),
#                             arg=Call(
#                                 op=Literal("add"),
#                                 args=(
#                                     Access(
#                                         tns=Alias("G"),
#                                         idxs=(Index("i"), Index("k")),
#                                     ),
#                                     Access(
#                                         tns=Alias("G"),
#                                         idxs=(Index("k"), Index("j")),
#                                     ),
#                                 ),
#                             ),
#                         ),
#                     ),
#                 ),
#                 GlamEinsum(
#                     op=Literal("overwrite"),
#                     tns=Alias("t"),
#                     idxs=(),
#                     arg=Call(
#                         op=Literal("add"),
#                         args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
#                     ),
#                 ),
#             ),
#         ),
#         GlamLoop(
#             cond=Call(
#                 op=Literal("logical_and"),
#                 args=(
#                     Call(
#                         op=Literal("less"),
#                         args=(
#                             Access(tns=Alias("t"), idxs=()),
#                             Access(tns=Alias("N"), idxs=()),
#                         ),
#                     ),
#                     Call(
#                         op=Literal("greater"),
#                         args=(
#                             Access(tns=Alias("active_sum"), idxs=()),
#                             Literal(np.int64(0)),
#                         ),
#                     ),
#                 ),
#             ),
#             bodies=(
#                 GlamActiveSetProducer(
#                     prev=Alias("G_prev"),
#                     active_set=Alias("G_active"),
#                     body=GlamActiveSetConsumer(
#                         active_predicate=(
#                             Access(
#                                 tns=Alias("G_active"),
#                                 idxs=(Index("i"), Index("k")),
#                             ),
#                             Access(
#                                 tns=Alias("G_active"),
#                                 idxs=(Index("k"), Index("j")),
#                             ),
#                         ),
#                         body=GlamEinsum(
#                             op=Literal("min"),
#                             tns=Alias("G"),
#                             idxs=(Index("i"), Index("j")),
#                             arg=Call(
#                                 op=Literal("add"),
#                                 args=(
#                                     Access(
#                                         tns=Alias("G"),
#                                         idxs=(Index("i"), Index("k")),
#                                     ),
#                                     Access(
#                                         tns=Alias("G"),
#                                         idxs=(Index("k"), Index("j")),
#                                     ),
#                                 ),
#                             ),
#                         ),
#                     ),
#                 ),
#                 GlamEinsum(
#                     op=Literal("overwrite"),
#                     tns=Alias("t"),
#                     idxs=(),
#                     arg=Call(
#                         op=Literal("add"),
#                         args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
#                     ),
#                 ),
#                 GlamEinsum(
#                     op=Literal("sum"),
#                     tns=Alias("active_sum"),
#                     idxs=(),
#                     arg=Access(
#                         tns=Alias("active"), idxs=(Index("i"), Index("j"))
#                     ),
#                 ),
#             ),
#         ),
#     ]
# )
# def test_early_stop(input_ast, expected_opt_ast):
#     namespace = Namespace()
#     opt_ast = apply_active_set(input_ast, namespace)
#     assert opt_ast == expected_opt_ast


# @pytest.mark.parametrize(
#     "input_ast, expected_opt_ast",
#     [
#         (
#             GlamBody(
#                 bodies=(
#                     GlamEinsum(
#                         op=Literal("overwrite"), tns=Alias("t"), idxs=(), arg=Literal(0)
#                     ),
#                     GlamLoop(
#                         cond=Call(
#                             op=Literal("less"),
#                             args=(
#                                 Access(tns=Alias("t"), idxs=()),
#                                 Access(tns=Alias("n"), idxs=()),
#                             ),
#                         ),
#                         bodies=(
#                             GlamEinsum(
#                                 op=Literal("min"),
#                                 tns=Alias("G"),
#                                 idxs=(Index("i"), Index("j")),
#                                 arg=Call(
#                                     op=Literal("add"),
#                                     args=(
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("i"), Index("k")),
#                                         ),
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("k"), Index("j")),
#                                         ),
#                                     ),
#                                 ),
#                             ),
#                             GlamEinsum(
#                                 op=Literal("overwrite"),
#                                 tns=Alias("t"),
#                                 idxs=(),
#                                 arg=Call(
#                                     op=Literal("add"),
#                                     args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
#                                 ),
#                             ),
#                         ),
#                     ),
#                     Produces((Alias("G"),)),
#                 )
#             ),
#             GlamBody(
#                 bodies=(
#                     GlamEinsum(
#                         op=Literal("overwrite"), tns=Alias("t"), idxs=(), arg=Literal(0)
#                     ),
#                     GlamEinsum(
#                         op=Literal("overwrite"),
#                         tns=Alias("active_sum"),
#                         idxs=(),
#                         arg=Access(tns=Alias("N"), idxs=()),
#                     ),
#                     GlamLoop(
#                         cond=Call(
#                             op=Literal("logical_and"),
#                             args=(
#                                 Call(
#                                     op=Literal("less"),
#                                     args=(
#                                         Access(tns=Alias("t"), idxs=()),
#                                         Access(tns=Alias("N"), idxs=()),
#                                     ),
#                                 ),
#                                 Call(
#                                     op=Literal("greater"),
#                                     args=(
#                                         Access(tns=Alias("active_sum"), idxs=()),
#                                         Literal(np.int64(0)),
#                                     ),
#                                 ),
#                             ),
#                         ),
#                         bodies=(
#                             GlamEinsum(
#                                 op=Literal("overwrite"),
#                                 tns=Alias("G_prev"),
#                                 idxs=(Index("i"), Index("j")),
#                                 arg=Access(
#                                     tns=Alias("G"), idxs=(Index("i"), Index("j"))
#                                 ),
#                             ),
#                             GlamEinsum(
#                                 op=Literal("min"),
#                                 tns=Alias("G"),
#                                 idxs=(Index("i"), Index("j")),
#                                 arg=Call(
#                                     op=Literal("multiply"),
#                                     args=(
#                                         Call(
#                                             op=Literal("logical_or"),
#                                             args=(
#                                                 Access(
#                                                     tns=Alias("active"),
#                                                     idxs=(Index("i"), Index("k")),
#                                                 ),
#                                                 Access(
#                                                     tns=Alias("active"),
#                                                     idxs=(Index("k"), Index("j")),
#                                                 ),
#                                             ),
#                                         ),
#                                         Call(
#                                             op=Literal("add"),
#                                             args=(
#                                                 Access(
#                                                     tns=Alias("G"),
#                                                     idxs=(Index("i"), Index("k")),
#                                                 ),
#                                                 Access(
#                                                     tns=Alias("G"),
#                                                     idxs=(Index("k"), Index("j")),
#                                                 ),
#                                             ),
#                                         ),
#                                     ),
#                                 ),
#                             ),
#                             GlamEinsum(
#                                 op=Literal("overwrite"),
#                                 tns=Alias("active"),
#                                 idxs=(Index("i"), Index("j")),
#                                 arg=Call(
#                                     Literal("not_equal"),
#                                     (
#                                         Access(
#                                             tns=Alias("G"),
#                                             idxs=(Index("i"), Index("j")),
#                                         ),
#                                         Access(
#                                             tns=Alias("G_prev"),
#                                             idxs=(Index("i"), Index("j")),
#                                         ),
#                                     ),
#                                 ),
#                             ),
#                             GlamEinsum(
#                                 op=Literal("sum"),
#                                 tns=Alias("active_sum"),
#                                 idxs=(),
#                                 arg=Access(
#                                     tns=Alias("active"), idxs=(Index("i"), Index("j"))
#                                 ),
#                             ),
#                             GlamEinsum(
#                                 op=Literal("overwrite"),
#                                 tns=Alias("t"),
#                                 idxs=(),
#                                 arg=Call(
#                                     op=Literal("add"),
#                                     args=(Access(tns=Alias("t"), idxs=()), Literal(1)),
#                                 ),
#                             ),
#                         ),
#                     ),
#                     Produces((Alias("G"),)),
#                 )
#             ),
#         )
#     ],
# )
# def test_optimize(input_ast, expected_opt_ast):
#     opt_ast = optimize(input_ast)
#     assert opt_ast == expected_opt_ast
