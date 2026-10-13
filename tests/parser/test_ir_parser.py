import numpy as np
import pytest
from lark.exceptions import UnexpectedInput

from finch.algebra import ffuncs
from glam.frontend.lark.parser import GlamParser, SemanticError, SemanticWarning
from glam.ir.core_nodes import (
    Access,
    Alias,
    Break,
    Call,
    Continue,
    Einsum,
    Function,
    IfElse,
    IndexAssign,
    Initialize,
    Literal,
    Return,
    TensorFormat,
    While,
)
from finch.compile import dimension

VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(Dense(Element(0.0))))"


def _parse(function: str, formats: dict[str, str]):
    """Parse function followed by the declarations of formats."""
    declarations = "\n".join(f"{name} = {fmt}" for name, fmt in formats.items())
    return GlamParser().parse_glam(f"{function}\n{declarations}")


def test_parser_builds_control_flow_nodes():
    program = _parse(
        """
        function relax(A, B, M, N)
            while M[] < N[]
                if B[i] < A[i]
                    B[i] = A[i]
                    continue
                else
                    break
                end
            end
            return B
        end
        """,
        {"A": VECTOR, "B": VECTOR},
    )

    assert isinstance(program, Function)
    while_loop, return_ = program.body.bodies
    assert isinstance(while_loop, While)
    assert isinstance(return_, Return)

    if_else = while_loop.bodies[0]
    assert isinstance(if_else, IfElse)
    einsum, continue_ = if_else.if_bodies
    assert isinstance(einsum, Einsum)
    assert einsum.op.val is ffuncs.overwrite
    assert isinstance(continue_, Continue)
    assert isinstance(if_else.else_bodies[0], Break)


def test_parser_builds_bellman_ford_ir():
    program = GlamParser().parse_glam(
        """
        function bellman_ford(G, source, max_iter)
            D = create(size(G, 0))
            D[source[]] = 0.0
            t[] = 0
            while t[] < max_iter[]
                D[j] min= D[i] + G[i, j]
                t[] = t[] + 1
            end
            return D
        end

        G = Tensor(Dense(SparseList(Element(Inf))))
        D = Tensor(Dense(Element(Inf)))
        """
    )

    G, D, t, source = (Alias(name) for name in ("G", "D", "t", "source"))
    inf = Literal(np.float64(np.inf))
    # The scalars source, max_iter and t take no format.
    assert program.formats == (
        (G, TensorFormat(("Dense", "SparseList"), inf)),
        (D, TensorFormat(("Dense",), inf)),
    )
    create_d, seed_d, define_t, while_loop, return_ = program.body.bodies
    assert create_d == Initialize(D, (Call(Literal(dimension), (G, Literal(0))),))
    assert seed_d == IndexAssign(D, (Access(source, ()),), Literal(0.0))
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
        B = create(size(A, 0))
        B[i] = A[i]
        return B
    end
    """
    dense = _parse(program, {"A": VECTOR, "B": VECTOR})
    sparse = _parse(program, {"A": VECTOR, "B": "Tensor(SparseByteMap(Element(0.0)))"})

    assert dense.body == sparse.body
    assert dict(dense.formats)[Alias("B")].levels == ("Dense",)
    assert dict(sparse.formats)[Alias("B")].levels == ("SparseByteMap",)


def test_parser_types_fills_by_their_literals():
    program = _parse(
        """
        function f(n)
            a = create(n[])
            b = create(n[])
            c = create(n[] + 1)
            return a
        end
        """,
        {
            "a": "Tensor(Dense(Element(false)))",
            "b": "Tensor(SparseList(Element(1)))",
            "c": "Tensor(Dense(Element(-Inf)))",
        },
    )

    formats = dict(program.formats)
    fills = [formats[Alias(name)].fill.val for name in ("a", "b", "c")]
    assert [type(fill) for fill in fills] == [np.bool_, np.int64, np.float64]
    assert fills == [False, 1, -np.inf]
    (shape,) = program.body.bodies[2].args
    assert isinstance(shape, Call)


def test_parser_reads_scalar_accesses_and_literals_as_extents():
    program = _parse(
        """
        function f(n)
            D = create(n[], 3)
            return D
        end
        """,
        {"D": MATRIX},
    )

    create, _ = program.body.bodies
    assert create.args == (Access(Alias("n"), ()), Literal(3))


def test_parser_uses_finch_operators_for_equal_and_where_calls():
    program = _parse(
        """
        function select(A, B)
            C = create(size(A, 0))
            C[i] = where(equal(A[i], B[i]), A[i], B[i])
            return C
        end
        """,
        {"A": VECTOR, "B": VECTOR, "C": VECTOR},
    )

    _, select, _ = program.body.bodies
    assert isinstance(select, Einsum)
    assert isinstance(select.arg, Call)
    assert select.arg.op.val is ffuncs.where
    equal, _, _ = select.arg.args
    assert isinstance(equal, Call)
    assert equal.op.val is ffuncs.equal


def test_parser_reads_true_and_false():
    program = _parse(
        """
        function f(A)
            C = create(size(A, 0))
            C[i] = where(A[i] > 0.0, true, false)
            return C
        end
        """,
        {"A": VECTOR, "C": "Tensor(Dense(Element(false)))"},
    )

    _, select, _ = program.body.bodies
    _, if_true, if_false = select.arg.args
    assert (if_true, if_false) == (Literal(True), Literal(False))


def test_parser_builds_in_place_updates_over_the_same_indices():
    program = _parse(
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
        "D[i, j] = 0.0",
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


def test_parser_does_not_treat_assignments_as_in_place():
    program = _parse(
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
    program = _parse(
        """
        function f(E)
            D = create(size(E, 0))
            D = create(size(E, 0))
            return D
        end
        """,
        {"E": VECTOR, "D": VECTOR},
    )

    assert program.body.bodies[0] == program.body.bodies[1]


def test_parser_warns_of_and_drops_formats_of_uncreated_tensors():
    with pytest.warns(SemanticWarning, match="D have formats but are never created"):
        program = _parse(
            """
            function f(E)
                return E
            end
            """,
            {"E": VECTOR, "D": VECTOR},
        )

    assert Alias("D") not in dict(program.formats)


def test_parser_applies_size_like_any_other_op():
    program = _parse(
        """
        function f(E)
            D = create(size(E, 0) + 1)
            s[] = size(E, 0)
            return D
        end
        """,
        {"E": VECTOR, "D": VECTOR},
    )

    E = Alias("E")
    size_e = Call(Literal(dimension), (E, Literal(0)))
    create_d, define_s, _ = program.body.bodies
    assert create_d == Initialize(
        Alias("D"), (Call(Literal(ffuncs.add), (size_e, Literal(1))),)
    )
    assert define_s.arg == size_e


@pytest.mark.parametrize(
    "statements, formats",
    [
        # Reads and writes need a created variable.
        ("D[i] = E[i]", {"D": VECTOR}),
        ("D[i] min= E[i]", {"D": VECTOR}),
        ("D[0] = 1.0", {"D": VECTOR}),
        ("D = create(size(F, 0))", {"D": VECTOR}),
        # Arguments are not created.
        ("E = create(size(E, 0))", {}),
        # Every created variable has a format.
        ("D = create(size(E, 0))", {}),
        # One extent per level.
        ("D = create()", {"D": VECTOR}),
        ("D = create(size(E, 0), size(E, 0))", {"D": VECTOR}),
        # One index per dimension.
        ("D = create(size(E, 0))\nD[0, 1] = 1.0", {"D": VECTOR}),
        ("s[] = E[]", {}),
        ("s[] += E[i, j]", {}),
        ("s[] = 0.0\ns[0] = 1.0", {}),
        # Index assignments take scalar positions and values.
        ("D = create(size(E, 0))\nD[i] = 1.0", {"D": VECTOR}),
        ("D = create(size(E, 0))\nD[0] = E[i]", {"D": VECTOR}),
        ("D = create(size(E, 0))\nD[n[]] = 1.0", {"D": VECTOR}),
        # Variables indexed without a format are not scalars.
        ("s[i] = E[i]", {}),
        # Scalars are not created.
        ("s = create()", {}),
        # An update reads its scalar.
        ("s[] += 1.0", {}),
        ("s[] = s[] + 1.0", {}),
        # E has no second axis.
        ("D = create(size(E, 1))", {"D": VECTOR}),
        # size takes a tensor and an integer axis.
        ("D = create(size(E[i], 0))", {"D": VECTOR}),
        ("D = create(size(E, 0.0))", {"D": VECTOR}),
        ("D = create(size(E))", {"D": VECTOR}),
        ("D = create(size(E, 0, 1))", {"D": VECTOR}),
        # Only attribute getters take an unindexed tensor, as their first
        # argument.
        ("s[] = min(E, 0)", {}),
        ("s[] = where(true, E, 0)", {}),
        ("D = create(size(E, E))", {"D": VECTOR}),
    ],
)
def test_parser_rejects_invalid_creations(statements, formats):
    with pytest.raises(SemanticError):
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
        # Scalars take no format.
        "E = Tensor(Element(0.0))",
        "E = Scalar(0.0)",
        # A variable has one format.
        f"E = {VECTOR}\nE = {VECTOR}",
        # Formats are Finch levels around an Element holding the fill.
        "E = Tensor(Compressed(Element(0.0)))",
        "E = Tensor(Dense(0.0))",
        "E = Tensor(Element(Dense(Element(0.0))))",
        "E = Tensor(Sparse(Pattern(false)))",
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
            E = Tensor(Dense(Element(0.0)), 3)
            """
        )


def test_scalars_are_defined_by_writes_which_do_not_read_them():
    program = _parse(
        """
        function f(A, n)
            s[] += A[i]
            t[] = n[] + 1
            t[] += s[]
            return t
        end
        """,
        {"A": VECTOR},
    )

    # The scalar argument n and the scalars s and t take no format.
    assert [alias for alias, _ in program.formats] == [Alias("A")]
    reduce, assign, update, _ = program.body.bodies
    assert not reduce.is_inplace
    assert not assign.is_inplace
    assert update.is_inplace


def test_index_assignments_take_scalar_expressions():
    program = _parse(
        """
        function f(A, n, v)
            D = create(size(A, 0))
            D[n[] - 1] = v[] * 2.0
            return D
        end
        """,
        {"A": VECTOR, "D": VECTOR},
    )

    _, assign, _ = program.body.bodies
    assert isinstance(assign, IndexAssign)
    (position,) = assign.idxs
    assert isinstance(position, Call)
    assert position.args == (Access(Alias("n"), ()), Literal(1))
    assert isinstance(assign.val, Call)
