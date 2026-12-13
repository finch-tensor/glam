import numpy as np
import pytest
from lark.exceptions import UnexpectedInput

from finch.algebra import ffuncs
from glam.frontend.lark.parser import GlamParser, SemanticError, SemanticWarning
from glam.ir.operators import argmin
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    PointwiseCall,
    FunctionCall,
    Einsum,
    FixpointLoop,
    Function,
    IfElse,
    Literal,
    Return,
    SIZE,
    TENSOR,
    While,
)
from glam.ir.formats import fiber_ftype, level_names

VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(Dense(Element(0.0))))"
INT = "Scalar(0)"
FLOAT = "Scalar(0.0)"


def _parse(function: str, formats: dict[str, str]):
    """Parse function followed by the declarations of formats, giving the
    function and the format of each alias."""
    declarations = "\n".join(f"{name}: {fmt}" for name, fmt in formats.items())
    return GlamParser().parse_glam(f"{function}\n{declarations}")


def test_parser_builds_control_flow_nodes():
    program, _ = _parse(
        """
        function relax(A, B, M, N)
            while (M[] < N[])
                if (B[i] < A[i])
                    B[i] = A[i]
                else
                    break
                end
            end
            return B
        end
        """,
        {"A": VECTOR, "B": VECTOR, "M": INT, "N": INT},
    )

    assert isinstance(program, Function)
    while_loop, return_ = program.body.bodies
    assert isinstance(while_loop, While)
    assert isinstance(return_, Return)

    if_else = while_loop.bodies[0]
    assert isinstance(if_else, IfElse)
    (einsum,) = if_else.if_bodies
    assert isinstance(einsum, Einsum)
    assert einsum.op.val is ffuncs.overwrite
    assert isinstance(if_else.else_bodies[0], Break)


FIXPOINT_RELAX = """
function relax(G, D)
    nG0 = size(G, 0)
    D_new = Tensor(nG0)
    t[] = 0
    fixpoint(%s)
        D_new[j] min= D[i] + G[i, j]
        D[i] min= D_new[i]
        t[] = t[] + 1
        if (t[] > 10)
            break
        end
    end
    return D
end
"""

FIXPOINT_FORMATS = {"G": MATRIX, "D": VECTOR, "D_new": VECTOR, "t": INT}


def test_parser_builds_fixpoint_loops():
    program, _ = _parse(FIXPOINT_RELAX % "D, t", FIXPOINT_FORMATS)

    _, _, _, loop, _ = program.body.bodies
    assert isinstance(loop, FixpointLoop)
    assert loop.tnss == (Alias("D"), Alias("t"))
    assert isinstance(loop.bodies[-1], IfElse)
    assert loop.bodies[-1].if_bodies == (Break(),)


def test_parser_infers_the_loop_carried_tensors_of_fixpoint():
    program, _ = _parse(FIXPOINT_RELAX % "", FIXPOINT_FORMATS)

    # D, D_new and t are created before the loop and both read and written in
    # it, while G is only read.
    _, _, _, loop, _ = program.body.bodies
    assert loop.tnss == (Alias("D"), Alias("D_new"), Alias("t"))


@pytest.mark.parametrize(
    ("tnss", "message"),
    (("D, D", "twice"), ("E", "Undefined variable E")),
)
def test_parser_rejects_invalid_fixpoint_tensors(tnss, message):
    with pytest.raises(SemanticError, match=message):
        _parse(FIXPOINT_RELAX % tnss, FIXPOINT_FORMATS)


def test_parser_rejects_fixpoint_tensors_created_in_the_loop():
    with pytest.raises(SemanticError, match="Undefined variable E"):
        _parse(
            """
            function f(D)
                nD0 = size(D, 0)
                fixpoint(E)
                    E = Tensor(nD0)
                    E[i] = D[i]
                end
                return D
            end
            """,
            {"D": VECTOR, "E": VECTOR},
        )


def test_parser_rejects_fixpoint_without_loop_carried_tensors():
    with pytest.raises(SemanticError, match="no tensors"):
        _parse(
            """
            function f(D)
                nD0 = size(D, 0)
                E = Tensor(nD0)
                fixpoint()
                    E[i] = D[i]
                end
                return E
            end
            """,
            {"D": VECTOR, "E": VECTOR},
        )


def test_parser_rejects_continue():
    with pytest.raises(UnexpectedInput):
        _parse(
            """
            function f(N)
                while (N[] > 0)
                    continue
                end
                return N
            end
            """,
            {"N": INT},
        )


def test_parser_builds_bellman_ford_ir():
    program, formats = GlamParser().parse_glam(
        """
        function bellman_ford(G, source, max_iter)
            nG0 = size(G, 0)
            D = Tensor(nG0)
            D[source[]] = 0.0
            t[] = 0
            while (t[] < max_iter[])
                D[j] min= D[i] + G[i, j]
                t[] = t[] + 1
            end
            return D
        end

        G: Tensor(Dense(SparseList(Element(Inf))))
        source: Scalar(0)
        max_iter: Scalar(0)
        D: Tensor(Dense(Element(Inf)))
        t: Scalar(0)
        nG0: Scalar(0)
        """
    )

    G, D, t, source = (Alias(name) for name in ("G", "D", "t", "source"))
    inf = np.float64(np.inf)
    zero = fiber_ftype((), np.int64(0))
    assert formats == {
        G: fiber_ftype(("Dense", "SparseList"), inf),
        source: zero,
        Alias("max_iter"): zero,
        D: fiber_ftype(("Dense",), inf),
        t: zero,
        Alias("nG0"): zero,
    }
    size_g, create_d, seed_d, define_t, while_loop, return_ = program.body.bodies
    assert size_g == FunctionCall(Alias("nG0"), Literal(SIZE), (G, Literal(0)))
    assert create_d == FunctionCall(D, Literal(TENSOR), (Alias("nG0"),))
    assert seed_d == Einsum(
        Literal(ffuncs.overwrite), D, (Access(source, ()),), Literal(0.0)
    )
    assert define_t == Einsum(Literal(ffuncs.overwrite), t, (), Literal(0))
    assert isinstance(while_loop, While)
    assert isinstance(return_, Return)

    relax, increment_t = while_loop.bodies
    assert isinstance(relax, Einsum)
    assert relax.tns == D
    assert tuple(index.name for index in relax.idxs) == ("j",)
    assert relax.op.val is ffuncs.min
    assert isinstance(increment_t, Einsum)
    assert increment_t.tns == t


def test_formats_are_declared_apart_from_the_program():
    program = """
    function f(A)
        nA0 = size(A, 0)
        B = Tensor(nA0)
        B[i] = A[i]
        return B
    end
    """
    dense, dense_formats = _parse(program, {"A": VECTOR, "B": VECTOR})
    sparse, sparse_formats = _parse(
        program, {"A": VECTOR, "B": "Tensor(SparseByteMap(Element(0.0)))"}
    )

    assert dense.body == sparse.body
    assert level_names(dense_formats[Alias("B")]) == ("Dense",)
    assert level_names(sparse_formats[Alias("B")]) == ("SparseByteMap",)


def test_parser_types_fills_by_their_literals():
    program, formats = _parse(
        """
        function f(n)
            a = Tensor(n)
            b = Tensor(n)
            c = Tensor(n)
            return a
        end
        """,
        {
            "n": INT,
            "a": "Tensor(Dense(Element(false)))",
            "b": "Tensor(SparseList(Element(1)))",
            "c": "Tensor(Dense(Element(-Inf)))",
        },
    )

    fills = [formats[Alias(name)].fill_type.value for name in ("a", "b", "c")]
    assert [type(fill) for fill in fills] == [np.bool_, np.int64, np.float64]
    assert fills == [False, 1, -np.inf]


def test_parser_reads_scalars_and_literals_as_extents():
    program, _ = _parse(
        """
        function f(n)
            D = Tensor(n, 3)
            return D
        end
        """,
        {"n": INT, "D": MATRIX},
    )

    create, _ = program.body.bodies
    assert create.args == (Alias("n"), Literal(3))


def test_parser_uses_finch_operators_for_equal_and_where_calls():
    program, _ = _parse(
        """
        function select(A, B)
            nA0 = size(A, 0)
            C = Tensor(nA0)
            C[i] = where(equal(A[i], B[i]), A[i], B[i])
            return C
        end
        """,
        {"A": VECTOR, "B": VECTOR, "C": VECTOR},
    )

    _, _, select, _ = program.body.bodies
    assert isinstance(select, Einsum)
    assert isinstance(select.arg, PointwiseCall)
    assert select.arg.op.val is ffuncs.where
    equal, _, _ = select.arg.args
    assert isinstance(equal, PointwiseCall)
    assert equal.op.val is ffuncs.equal


def test_parser_reads_true_and_false():
    program, _ = _parse(
        """
        function f(A)
            nA0 = size(A, 0)
            C = Tensor(nA0)
            C[i] = where(A[i] > 0.0, true, false)
            return C
        end
        """,
        {"A": VECTOR, "C": "Tensor(Dense(Element(false)))"},
    )

    _, _, select, _ = program.body.bodies
    _, if_true, if_false = select.arg.args
    assert (if_true, if_false) == (Literal(True), Literal(False))



def test_parser_ignores_comments():
    program, _ = _parse(
        """
        # Copies A.
        function f(A)
            nA0 = size(A, 0)
            # Allocate the copy.
            C = Tensor(nA0)
            C[i] = A[i]
            return C
        end
        """,
        {"A": VECTOR, "C": VECTOR},
    )

    assert len(program.body.bodies) == 4


def test_parser_reads_names_that_start_with_keywords():
    program, _ = _parse(
        """
        function f(not_seen, order, android, end_idx)
            nnot_seen0 = size(not_seen, 0)
            C = Tensor(nnot_seen0)
            C[i] = not_seen[i] or order[i] and android[i] and not end_idx[i]
            return C
        end
        """,
        {
            "not_seen": "Tensor(Dense(Element(false)))",
            "order": "Tensor(Dense(Element(false)))",
            "android": "Tensor(Dense(Element(false)))",
            "end_idx": "Tensor(Dense(Element(false)))",
            "C": "Tensor(Dense(Element(false)))",
        },
    )

    assert [arg.name for arg in program.args] == [
        "not_seen",
        "order",
        "android",
        "end_idx",
    ]

def test_parser_builds_in_place_updates_over_the_same_indices():
    program, _ = _parse(
        """
        function f(D, E, G)
            D[i, j] min= E[j, i]
            D[i, j] min= D[i, k] + G[k, j]
            return D
        end
        """,
        {"D": MATRIX, "E": MATRIX, "G": MATRIX},
    )

    in_place, reduction, _ = program.body.bodies
    assert in_place.is_inplace
    assert in_place.op.val is ffuncs.min
    assert not reduction.is_inplace


@pytest.mark.parametrize(
    "statement",
    [
        "D[i, j] = E[i, i]",
        "D[i, j] min= E[i, i]",
        "D[i, j] min= 0.0",
        "D[i, j] += E[k, k]",
        # Only op= may reduce.
        "D[i, j] = E[i, k] + E[k, j]",
        "D[i, j] = D[i, j] + E[i, k]",
    ],
)
def test_parser_rejects_mismatched_indices(statement):
    with pytest.raises(SemanticError):
        _parse(
            f"""
            function f(D, E)
                {statement}
                return D
            end
            """,
            {"D": MATRIX, "E": MATRIX},
        )


def test_parser_reads_returns_of_several_tensors():
    program, _ = _parse(
        """
        function f(D, E)
            return D, E
        end
        """,
        {"D": VECTOR, "E": MATRIX},
    )

    (ret,) = program.body.bodies
    assert ret == Return((Alias("D"), Alias("E")))


def test_parser_reads_argmin_as_a_reduction():
    program, _ = _parse(
        """
        function f(P, E)
            P[i] argmin= E[i, j]
            return P
        end
        """,
        {"P": VECTOR, "E": MATRIX},
    )

    (update, _) = program.body.bodies
    assert update.op.val is argmin


@pytest.mark.parametrize(
    "statement", ["Q[i, j] argmin= E[i, j]", "P[i] argmin= E[i, j] + E[k, i]"]
)
def test_parser_rejects_argmin_not_reducing_one_index(statement):
    with pytest.raises(SemanticError, match="exactly one index"):
        _parse(
            f"""
            function f(P, Q, E)
                {statement}
                return P
            end
            """,
            {"P": VECTOR, "Q": MATRIX, "E": MATRIX},
        )


@pytest.mark.parametrize("statement", ["D[i, j] = 0.0", "D[i, j] = -1"])
def test_parser_reads_tensor_value_inits_of_created_tensors(statement):
    program, _ = _parse(
        f"""
        function f(D, E)
            {statement}
            return D
        end
        """,
        {"D": MATRIX, "E": MATRIX},
    )

    init, _ = program.body.bodies
    assert init.is_tensor_value_init
    assert not init.is_inplace


def test_parser_rejects_tensor_value_inits_of_uncreated_tensors():
    with pytest.raises(SemanticError, match="Undefined variable D"):
        _parse(
            """
            function f(E)
                D[i, j] = 0.0
                return D
            end
            """,
            {"D": MATRIX, "E": MATRIX},
        )


def test_parser_does_not_treat_assignments_as_in_place():
    program, _ = _parse(
        """
        function f(D, E)
            D[i] = min(D[i], E[i])
            return D
        end
        """,
        {"D": VECTOR, "E": VECTOR},
    )

    assert not program.body.bodies[0].is_inplace


def test_parser_allows_creating_a_variable_again():
    program, _ = _parse(
        """
        function f(E)
            nE0 = size(E, 0)
            D = Tensor(nE0)
            D = Tensor(nE0)
            return D
        end
        """,
        {"E": VECTOR, "D": VECTOR},
    )

    assert program.body.bodies[1] == program.body.bodies[2]


def test_parser_warns_of_and_drops_formats_of_uncreated_tensors():
    with pytest.warns(SemanticWarning, match="D have formats but are never created"):
        _, formats = _parse(
            """
            function f(E)
                return E
            end
            """,
            {"E": VECTOR, "D": VECTOR},
        )

    assert Alias("D") not in formats


def test_parser_binds_sizes_in_statements_of_their_own():
    program, _ = _parse(
        """
        function f(E)
            nE0 = size(E, 0)
            D = Tensor(nE0)
            s = size(E, 0)
            return D
        end
        """,
        {"E": VECTOR, "D": VECTOR, "s": INT},
    )

    E = Alias("E")
    size_e, create_d, define_s, _ = program.body.bodies
    assert size_e == FunctionCall(Alias("nE0"), Literal(SIZE), (E, Literal(0)))
    assert create_d == FunctionCall(Alias("D"), Literal(TENSOR), (Alias("nE0"),))
    assert define_s == FunctionCall(Alias("s"), Literal(SIZE), (E, Literal(0)))


@pytest.mark.parametrize(
    "statements, formats",
    [
        # Reads and writes need a created variable.
        ("D[i] = E[i]", {"D": VECTOR}),
        ("D[i] min= E[i]", {"D": VECTOR}),
        ("D[0] = 1.0", {"D": VECTOR}),
        ("n = size(F, 0)\nD = Tensor(n)", {"D": VECTOR}),
        # Arguments are not created.
        ("n = size(E, 0)\nE = Tensor(n)", {}),
        # Every created variable has a format.
        ("n = size(E, 0)\nD = Tensor(n)", {}),
        # One extent per level.
        ("D = Tensor()", {"D": VECTOR}),
        ("n = size(E, 0)\nD = Tensor(n, n)", {"D": VECTOR}),
        # Extents are scalars or integer literals, not expressions.
        ("n = size(E, 0)\nD = Tensor(n[] + 1)", {"D": VECTOR}),
        ("n = size(E, 0)\nD = Tensor(n[])", {"D": VECTOR}),
        ("D = Tensor(E)", {"D": VECTOR}),
        ("D = Tensor(1.5)", {"D": VECTOR}),
        ("n = size(E, 0)\nI = diagonal(n[])", {"I": MATRIX}),
        # One index per dimension.
        ("n = size(E, 0)\nD = Tensor(n)\nD[0, 1] = 1.0", {"D": VECTOR}),
        ("s[] = E[]", {"s": FLOAT}),
        ("s[] += E[i, j]", {"s": FLOAT}),
        ("s[] = 0.0\ns[0] = 1.0", {"s": FLOAT}),
        # Index assignments take scalar positions and values.
        ("n = size(E, 0)\nD = Tensor(n)\nD[0] = E[i]", {"D": VECTOR}),
        ("m = size(E, 0)\nD = Tensor(m)\nD[n[]] = 1.0", {"D": VECTOR}),
        # Every written variable has a format.
        ("s[] = 1.0", {}),
        ("s[i] = E[i]", {}),
        # Scalars are not created.
        ("s = Tensor()", {"s": FLOAT}),
        # An update reads its scalar.
        ("s[] += 1.0", {"s": FLOAT}),
        ("s[] = s[] + 1.0", {"s": FLOAT}),
        # size binds a scalar in a statement of its own, not in an
        # expression.
        ("D = Tensor(size(E, 0))", {"D": VECTOR}),
        ("s[] = size(E, 0) + 1", {"s": INT}),
        # size takes a tensor, then an integer literal axis of it.
        ("n = size(E[i], 0)", {}),
        ("n = size(E, 1)", {}),
        # Only function calls take an unindexed tensor.
        ("s[] = min(E, 0)", {"s": FLOAT}),
        ("s[] = where(true, E, 0)", {"s": FLOAT}),
        ("n = size(E, E)", {}),
    ],
)
def test_parser_rejects_invalid_creations(statements, formats):
    with pytest.raises((SemanticError, UnexpectedInput)):
        _parse(
            f"""
            function f(E)
                {statements}
                return E
            end
            """,
            {"E": VECTOR, **formats},
        )


@pytest.mark.parametrize(
    "declarations",
    [
        # Scalars are declared as a Scalar, not a Tensor of an Element.
        "E: Tensor(Element(0.0))",
        "E: Scalar(Element(0.0))",
        # A variable has one format.
        f"E: {VECTOR}\nE: {VECTOR}",
        # Formats are supported levels around an Element holding the fill.
        "E: Tensor(Compressed(Element(0.0)))",
        "E: Tensor(SparseCOO(Element(0.0)))",
        "E: Tensor(Dense(0.0))",
        "E: Tensor(Element(Dense(Element(0.0))))",
        "E: Tensor(Sparse(Pattern(false)))",
    ],
)
def test_parser_rejects_invalid_declarations(declarations):
    with pytest.raises((SemanticError, UnexpectedInput)):
        GlamParser().parse_glam(
            f"""
            function f(E)
                return E
            end
            {declarations}
            """
        )


def test_declarations_take_no_extents():
    with pytest.raises(UnexpectedInput):
        GlamParser().parse_glam(
            """
            function f(E)
                return E
            end
            E: Tensor(Dense(Element(0.0)), 3)
            """
        )


def test_scalars_are_defined_by_writes_which_do_not_read_them():
    program, formats = _parse(
        """
        function f(A, n)
            s[] += A[i]
            t[] = n[] + 1
            t[] += s[]
            return t
        end
        """,
        {"A": VECTOR, "n": INT, "s": FLOAT, "t": FLOAT},
    )

    reduce, assign, update, _ = program.body.bodies
    assert not reduce.is_inplace
    assert not assign.is_inplace
    assert update.is_inplace


def test_index_assignments_take_scalar_expressions():
    program, _ = _parse(
        """
        function f(A, n, v)
            nA0 = size(A, 0)
            D = Tensor(nA0)
            D[n[] - 1] = v[] * 2.0
            return D
        end
        """,
        {"A": VECTOR, "n": INT, "v": FLOAT, "D": VECTOR},
    )

    _, _, assign, _ = program.body.bodies
    assert isinstance(assign, Einsum) and assign.is_store
    (position,) = assign.idxs
    assert isinstance(position, PointwiseCall)
    assert position.args == (Access(Alias("n"), ()), Literal(1))
    assert isinstance(assign.arg, PointwiseCall)


def test_scalars_are_declared_like_tensors():
    _, formats = _parse(
        """
        function f(n)
            s[] = n[] + 1
            return s
        end
        """,
        {"n": INT, "s": FLOAT},
    )

    assert formats[Alias("n")] == fiber_ftype((), np.int64(0))
    assert formats[Alias("s")] == fiber_ftype((), np.float64(0.0))


def test_written_scalars_need_a_format():
    with pytest.raises(SemanticError, match="s has no format"):
        _parse(
            """
            function f(E)
                s[] = 1.0
                return E
            end
            """,
            {"E": VECTOR},
        )


def test_scalar_arguments_need_a_format():
    with pytest.raises(SemanticError, match="n has no format"):
        _parse(
            """
            function f(E, n)
                return E
            end
            """,
            {"E": VECTOR},
        )


def test_scalars_are_defined_by_writes_not_created():
    with pytest.raises(SemanticError, match="defined by a write"):
        _parse(
            """
            function f(E)
                s = Tensor()
                return E
            end
            """,
            {"E": VECTOR, "s": FLOAT},
        )


def test_writes_to_scalars_take_no_indices():
    with pytest.raises(SemanticError, match="0 dimensions"):
        _parse(
            """
            function f(E)
                s[i] = E[i]
                return E
            end
            """,
            {"E": VECTOR, "s": FLOAT},
        )


SPARSE = "Tensor(Dense(SparseList(Element(0.0))))"


def test_parser_reads_custom_constructors():
    function, _ = GlamParser().parse_glam(
        f"""
        function f(G)
            G_T = transpose(G)
            c = stored(G_T)
            r = stored(G_T, 0)
            return c, r
        end

        G: {SPARSE}
        G_T: {SPARSE}
        c: Scalar(0.0)
        r: Scalar(0.0)
        """
    )

    transpose, stored, rows, _ = function.body.bodies
    assert transpose == FunctionCall(
        Alias("G_T"), Literal("transpose"), (Alias("G"), Literal(1), Literal(0))
    )
    assert stored == FunctionCall(Alias("c"), Literal("stored"), (Alias("G_T"),))
    assert rows == FunctionCall(
        Alias("r"), Literal("stored"), (Alias("G_T"), Literal(0))
    )


def test_parser_reads_transposes_of_tensors_by_their_axes():
    function, _ = GlamParser().parse_glam(
        """
        function f(X)
            P = transpose(X, 2, 0, 1)
            Q = transpose(X)
            return P
        end

        X: Tensor(Dense(Dense(SparseList(Element(0.0)))))
        P: Tensor(Dense(Dense(SparseList(Element(0.0)))))
        Q: Tensor(Dense(Dense(SparseList(Element(0.0)))))
        """
    )

    P, Q, _ = function.body.bodies
    axes = (Literal(2), Literal(0), Literal(1))
    assert P == FunctionCall(Alias("P"), Literal("transpose"), (Alias("X"), *axes))
    reversed_axes = (Literal(2), Literal(1), Literal(0))
    assert Q == FunctionCall(
        Alias("Q"), Literal("transpose"), (Alias("X"), *reversed_axes)
    )


def test_parser_reads_diagonal_of_a_scalar_expression():
    function, _ = GlamParser().parse_glam(
        f"""
        function f(G)
            nG0 = size(G, 0)
            I = diagonal(nG0)
            return I
        end

        G: {SPARSE}
        I: Tensor(Dense(SparseList(Element(false))))
        nG0: Scalar(0)
        """
    )

    _, diagonal, _ = function.body.bodies
    assert diagonal == FunctionCall(Alias("I"), Literal("diagonal"), (Alias("nG0"),))


@pytest.mark.parametrize(
    "call, match",
    [
        ("G_T = reverse(G)", "not a custom constructor"),
        ("G_T = transpose(H)", "Undefined variable H"),
        ("T = transpose(G)", "T has no format"),
        ("G = transpose(G_T)", "Cannot recreate argument G"),
        ("G_T = transpose(G, 0, 1)", "permutation"),
        ("G_T = transpose(G, 1, 1)", "permutation"),
        ("G_T = transpose(G, 1, 0, 2)", "permutation"),
        ("G_T = transpose(G, 1, 0.0)", "integer literals"),
        ("G_T = diagonal(G, 1)", "takes one argument"),
        ("G_T = stored(G, 0, 1)", "at most one level"),
        ("G_T = stored(G, 0.0)", "integer literal"),
    ],
)
def test_parser_rejects_invalid_custom_constructors(call, match):
    with pytest.raises(SemanticError, match=match):
        GlamParser().parse_glam(
            f"""
            function f(G)
                {call}
                return G
            end

            G: {SPARSE}
            G_T: {SPARSE}
            """
        )


SWAPPED = """
function copy(A)
    nA0 = size(A, 0)
    nA1 = size(A, 1)
    X = Tensor(nA0, nA1)
    X[i, j] = A[i, j]
    return X
end
"""

DENSE_DENSE = "Tensor(Dense(Dense(Element(0.0))))"
DENSE_SPARSE_LIST = "Tensor(Dense(SparseList(Element(0.0))))"


def test_parser_keeps_every_format_of_a_tensor_declared_with_several():
    parser = GlamParser()
    declarations = f"A: {DENSE_DENSE}\nX: {DENSE_SPARSE_LIST} | {DENSE_DENSE}"
    _, formats = parser.parse_glam(f"{SWAPPED}\n{declarations}")

    # The first format is the format of X, and all of them are alternates.
    assert level_names(formats[Alias("X")]) == ("Dense", "SparseList")
    (fmts,) = parser.alternate_formats.values()
    assert [level_names(fmt) for fmt in fmts] == [
        ("Dense", "SparseList"),
        ("Dense", "Dense"),
    ]
    assert list(parser.alternate_formats) == [Alias("X")]


def test_parser_has_no_alternates_for_tensors_of_one_format():
    parser = GlamParser()
    parser.parse_glam(f"{SWAPPED}\nA: {DENSE_DENSE}\nX: {DENSE_DENSE}")
    assert parser.alternate_formats == {}


@pytest.mark.parametrize(
    ("declaration", "message"),
    (
        (f"{DENSE_DENSE} | {DENSE_DENSE}", "lists a format twice"),
        (f"{DENSE_DENSE} | {VECTOR}", "different dimensions"),
    ),
)
def test_parser_rejects_invalid_alternate_formats(declaration, message):
    with pytest.raises(SemanticError, match=message):
        GlamParser().parse_glam(f"{SWAPPED}\nA: {DENSE_DENSE}\nX: {declaration}")


def test_parser_rejects_alternate_formats_of_scalars():
    program = """
    function f(a)
        b[] = a[]
        return b
    end
    a: Scalar(0)
    b: Scalar(0) | Scalar(0.0)
    """
    with pytest.raises(SemanticError, match="scalar, so it has one format"):
        GlamParser().parse_glam(program)
