import finch
import numpy as np
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.symbolic import PostOrderDFS

from glam.compile.notation_lowerer import NotationLowerer
from glam.executor import GlamExecutor
from glam.ir.logic_nodes import (
    Aggregate,
    Alias,
    Field,
    Literal,
    MapJoin,
    Plan,
    Produces,
    Query,
    QueryInto,
    Table,
)

A, D, G, X = Alias("A"), Alias("D"), Alias("G"), Alias("X")
i, j = Field("i"), Field("j")
VECTOR = finch.asarray(np.array([1.0, 2.0])).ftype
MATRIX = finch.asarray(np.ones((2, 2))).ftype


def _lower(*bodies, arguments):
    lowered = NotationLowerer()(Plan(bodies), arguments)
    (function,) = lowered.module.funcs
    slots = {
        stmt.rhs: stmt.lhs
        for stmt in PostOrderDFS(function)
        if isinstance(stmt, ntn.Unpack)
    }
    # The slot of each alias, in the order of the kernel arguments.
    alias_slots = dict(zip(lowered.arguments, (slots[a] for a in function.args)))
    return lowered, function, alias_slots


def _written(function):
    return [
        node.lhs.tns
        for node in PostOrderDFS(function)
        if isinstance(node, ntn.Increment)
    ]


def _returned(function, alias_slots):
    (ret,) = (n for n in PostOrderDFS(function) if isinstance(n, ntn.Return))
    names = {arg.name: alias for alias, arg in zip(alias_slots, function.args)}
    return tuple(names[arg.name] for arg in ret.val.args)


def test_query_reading_its_alias_writes_a_fresh_tensor():
    relax = Query(
        Table(D, (j,)),
        Aggregate(
            Literal(ffuncs.min),
            Literal(np.inf),
            MapJoin(Literal(ffuncs.add), (Table(D, (i,)), Table(G, (i, j)))),
            (i,),
        ),
    )
    lowered, function, alias_slots = _lower(
        relax, Produces((D,)), arguments={D: VECTOR, G: MATRIX}
    )

    (renamed,) = lowered.arguments.keys() - {D, G}
    assert lowered.produced == (D,)
    assert lowered.produced_ftypes == {D: lowered.arguments[renamed]}
    assert _written(function) == [alias_slots[renamed]]
    assert _returned(function, alias_slots) == (renamed,)
    # Loops visit G in storage order.
    (outer,) = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    assert outer.idx.name.startswith("#i")
    assert outer.body.idx.name.startswith("#j")


def test_in_place_update_of_an_argument_starts_from_a_copy():
    update = QueryInto(Table(D, (i,)), Literal(ffuncs.add), Table(A, (i,)))
    lowered, function, alias_slots = _lower(
        update, Produces((D,)), arguments={A: VECTOR, D: VECTOR}
    )

    (copy,) = lowered.arguments.keys() - {A, D}
    assert _written(function) == [alias_slots[copy], alias_slots[copy]]
    assert _returned(function, alias_slots) == (copy,)


def test_in_place_update_of_a_defined_tensor_is_not_copied():
    lowered, function, alias_slots = _lower(
        Query(Table(X, (i,)), Table(A, (i,))),
        QueryInto(Table(X, (i,)), Literal(ffuncs.add), Table(A, (i,))),
        Produces((X,)),
        arguments={A: VECTOR},
    )

    assert lowered.arguments.keys() == {A, X}
    assert _written(function) == [alias_slots[X], alias_slots[X]]
    assert any(isinstance(n, ntn.Thaw) for n in function.body.bodies)


def test_nested_aggregates_are_lowered_to_their_own_loop_nests():
    row_sums = Aggregate(
        Literal(ffuncs.add), Literal(0.0), Table(G, (i, j)), (j,)
    )
    lowered, function, alias_slots = _lower(
        Query(Table(X, (i,)), MapJoin(Literal(ffuncs.mul), (row_sums, Literal(2.0)))),
        Produces((X,)),
        arguments={G: MATRIX},
    )

    (row_sum,) = lowered.arguments.keys() - {G, X}
    assert _written(function) == [alias_slots[row_sum], alias_slots[X]]


def test_executor_does_not_modify_its_arguments():
    executor = GlamExecutor(
        """
        function f(A, G)
            A[i] = A[i] + 1
            A[j] += A[i] * G[i, j]
            return A
        end
        """
    )
    A_arg = finch.asarray(np.array([1.0, 2.0]))
    G_arg = finch.asarray(np.array([[1.0, 2.0], [3.0, 4.0]]))

    result = executor(A_arg, G_arg)

    assert finch.to_numpy(A_arg).tolist() == [1.0, 2.0]
    assert finch.to_numpy(result).tolist() == [2.0 * 1 + 3 * 3, 2.0 * 2 + 3 * 4]


def test_executor_transposes_against_the_storage_order():
    executor = GlamExecutor(
        """
        function f(G)
            B[j, i] = G[i, j]
            return B
        end
        """
    )
    G_arg = finch.asarray(np.array([[1.0, 2.0], [3.0, 4.0]]))

    assert finch.to_numpy(executor(G_arg)).tolist() == [[1.0, 3.0], [2.0, 4.0]]
