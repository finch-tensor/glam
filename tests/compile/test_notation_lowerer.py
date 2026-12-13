import finch
import numpy as np
from finch import finch_notation as ntn
from finch.algebra import ffuncs
from finch.symbolic import PostOrderDFS

from glam.compile.notation_lowerer import NotationLowerer
from glam.executor import GlamExecutor
from glam.ir.core_nodes import (
    SIZE,
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    Index,
    Literal,
    FunctionCall,
)
from glam.passes.core_normalize.remove_read_write_overlap import (
    remove_read_write_overlap,
)
from glam.passes.core_optimize.loop_ordering import order_loops
from glam.passes.utils import reduction_init

A, D, G, X = Alias("A"), Alias("D"), Alias("G"), Alias("X")
i, j = Index("i"), Index("j")
VECTOR = finch.asarray(np.array([1.0, 2.0])).ftype
MATRIX = finch.asarray(np.ones((2, 2))).ftype


def _lower(*bodies, produces, ftypes):
    # A fresh alias has the ftype of the alias it replaces, and its creation,
    # with the extents it is created with, is not part of the kernel block.
    ftypes = dict(ftypes)
    rewritten = remove_read_write_overlap(bodies, ftypes)
    for body in rewritten:
        if isinstance(body, FunctionCall) and body.name == Literal(SIZE):
            del ftypes[body.tns]
    bodies = order_loops(
        tuple(body for body in rewritten if not isinstance(body, FunctionCall))
    )
    inits = tuple(reduction_init(body, ftypes) for body in bodies)
    function = NotationLowerer().lower_block(bodies, produces, ftypes, inits)
    slots = {
        stmt.rhs: stmt.lhs
        for stmt in PostOrderDFS(function)
        if isinstance(stmt, ntn.Unpack)
    }
    # The slot of each alias, in the order of the kernel arguments.
    alias_slots = dict(zip(ftypes, (slots[a] for a in function.args)))
    return ftypes, function, alias_slots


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


def test_einsum_reading_its_alias_writes_a_fresh_tensor():
    relax = Einsum(
        Literal(ffuncs.min),
        D,
        (j,),
        PointwiseCall(Literal(ffuncs.add), (Access(D, (i,)), Access(G, (i, j)))),
    )
    ftypes, function, alias_slots = _lower(
        relax, produces=(D,), ftypes={D: VECTOR, G: MATRIX}
    )

    (renamed,) = ftypes.keys() - {D, G}
    assert _written(function) == [alias_slots[renamed], alias_slots[D]]
    assert _returned(function, alias_slots) == (D,)
    # The reduction starts from the identity of min.
    declare, _ = (n for n in function.body.bodies if isinstance(n, ntn.Declare))
    assert declare.init.val == np.inf
    # Loops visit G in storage order.
    outer, _ = (n for n in function.body.bodies if isinstance(n, ntn.Loop))
    assert outer.idx.name.startswith("#i")
    assert outer.body.idx.name.startswith("#j")


def test_in_place_update_reading_its_alias_updates_a_copy():
    update = Einsum(
        Literal(ffuncs.add),
        D,
        (j,),
        PointwiseCall(Literal(ffuncs.mul), (Access(D, (j,)), Access(A, (j,)))),
    )
    ftypes, function, alias_slots = _lower(
        update, produces=(D,), ftypes={D: VECTOR, A: VECTOR}
    )

    (copy,) = ftypes.keys() - {D, A}
    assert _written(function) == [
        alias_slots[copy],
        alias_slots[copy],
        alias_slots[D],
    ]
    assert _returned(function, alias_slots) == (D,)


def test_in_place_update_of_a_defined_tensor_is_not_copied():
    ftypes, function, alias_slots = _lower(
        Einsum(Literal(ffuncs.overwrite), X, (i,), Access(A, (i,))),
        Einsum(Literal(ffuncs.add), X, (i,), Access(A, (i,))),
        produces=(X,),
        ftypes={A: VECTOR, X: VECTOR},
    )

    assert ftypes.keys() == {A, X}
    assert _written(function) == [alias_slots[X], alias_slots[X]]
    assert any(isinstance(n, ntn.Thaw) for n in function.body.bodies)


def test_executor_does_not_modify_its_arguments():
    executor = GlamExecutor(
        """
        function f(A, G)
            A[i] = A[i] + 1
            A[j] += A[i] * G[i, j]
            return A
        end

        A: Tensor(Dense(Element(0.0)))
        G: Tensor(Dense(Dense(Element(0.0))))
        """
    )
    A_arg = finch.asarray(np.array([1.0, 2.0]))
    G_arg = finch.asarray(np.array([[1.0, 2.0], [3.0, 4.0]]))

    result = executor({"A": [A_arg], "G": [G_arg]})

    assert finch.to_numpy(A_arg).tolist() == [1.0, 2.0]
    assert finch.to_numpy(result).tolist() == [2.0 * 1 + 3 * 3, 2.0 * 2 + 3 * 4]


def test_executor_transposes_against_the_storage_order():
    executor = GlamExecutor(
        """
        function f(G)
            nG1 = size(G, 1)
            nG0 = size(G, 0)
            B = Tensor(nG1, nG0)
            B[j, i] = G[i, j]
            return B
        end

        G: Tensor(Dense(Dense(Element(0.0))))
        B: Tensor(Dense(Dense(Element(0.0))))
        nG1: Scalar(0)
        nG0: Scalar(0)
        """
    )
    G_arg = finch.asarray(np.array([[1.0, 2.0], [3.0, 4.0]]))

    assert finch.to_numpy(executor({"G": [G_arg]})).tolist() == [[1.0, 3.0], [2.0, 4.0]]


def test_tensor_value_init_of_the_fill_only_declares():
    _, function, _ = _lower(
        Einsum(Literal(ffuncs.overwrite), X, (i,), Literal(0.0)),
        produces=(X,),
        ftypes={X: VECTOR},
    )

    (declare,) = (n for n in function.body.bodies if isinstance(n, ntn.Declare))
    assert declare.init.val == 0.0
    assert not any(isinstance(n, ntn.Loop) for n in PostOrderDFS(function))


def test_tensor_value_init_of_another_value_loops():
    _, function, alias_slots = _lower(
        Einsum(Literal(ffuncs.overwrite), X, (i,), Literal(1.0)),
        produces=(X,),
        ftypes={X: VECTOR},
    )

    assert any(isinstance(n, ntn.Loop) for n in PostOrderDFS(function))
    assert _written(function) == [alias_slots[X]]


def test_equality_is_lowered_to_isequal_comparisons():
    _, function, _ = _lower(
        Einsum(
            Literal(ffuncs.overwrite),
            X,
            (i,),
            PointwiseCall(
                Literal(ffuncs.logical_and),
                (
                    PointwiseCall(Literal(ffuncs.ne), (Access(A, (i,)), Literal(np.inf))),
                    PointwiseCall(Literal(ffuncs.eq), (Access(A, (i,)), Literal(1.0))),
                ),
            ),
        ),
        produces=(X,),
        ftypes={X: VECTOR, A: VECTOR},
    )

    ops = {
        node.op.val for node in PostOrderDFS(function) if isinstance(node, ntn.Call)
    }
    assert {ffuncs.same, ffuncs.not_same} <= ops
    assert not ops & {ffuncs.eq, ffuncs.ne}


def test_executor_compares_against_inf_under_fastmath():
    executor = GlamExecutor(
        """
        function f(A)
            nA0 = size(A, 0)
            D = Tensor(nA0)
            D[i] = Inf
            D[0] = 1.0
            D[2] = 2.0
            finite[] += D[i] != Inf
            infinite[] += D[i] == Inf
            return finite, infinite
        end

        A: Tensor(Dense(Element(0.0)))
        D: Tensor(Dense(Element(Inf)))
        finite: Scalar(0)
        infinite: Scalar(0)
        nA0: Scalar(0)
        """
    )
    finite, infinite = executor({"A": [finch.asarray(np.zeros(4))]})
    assert (finite.item(), infinite.item()) == (2, 2)
