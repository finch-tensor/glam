import re
from dataclasses import replace

from glam.frontend.lark.parser import GlamParser
from glam.ir.core_nodes import (
    Body,
    IfElse,
    While,
    FunctionCall,
    Literal,
)
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.passes import GlamPassContext

# Creations of the vectors X, Y, and E of length n.
X_ = "X = Tensor(n)"
Y_ = "Y = Tensor(n)"
E_ = "E = Tensor(n)"


def _parse(statements: str):
    """A function of A, D, and the scalar n with the given statements, and
    its formats. Each variable statements creates is a dense vector."""
    created = re.findall(r"(\w+) = Tensor", statements)
    formats = "".join(f"{name}: Tensor(Dense(Element(0.0)))\n" for name in created)
    return GlamParser().parse_glam(
        f"function f(A, D, n)\n{statements}\nend\n"
        "A: Tensor(Dense(Element(0.0)))\n"
        "D: Tensor(Dense(Element(0.0)))\n"
        "n: Scalar(0)\n"
        f"{formats}"
    )


def _strip(bodies, keep):
    """bodies without the creations of the aliases not in keep."""
    stripped = []
    for body in bodies:
        match body:
            case FunctionCall(tns, Literal("Tensor"), _) if tns.name not in keep:
                continue
            case While(_, loop_bodies):
                body = replace(body, bodies=_strip(loop_bodies, keep))
            case IfElse(_, if_bodies, else_bodies):
                body = replace(
                    body,
                    if_bodies=_strip(if_bodies, keep),
                    else_bodies=_strip(else_bodies, keep),
                )
        stripped.append(body)
    return tuple(stripped)


def _without_creations(statements: str, keep: tuple[str, ...] = ()):
    """The function of statements, without the creations of the aliases not
    in keep, which are dead."""
    function, _ = _parse(statements)
    return replace(function, body=Body(_strip(function.body.bodies, keep)))


def _eliminated(statements: str):
    function, formats = _parse(statements)
    return DeadCodeEliminationPass().run(function, GlamPassContext(function, formats))


def test_removes_a_statement_never_read():
    assert _eliminated(
        f"""
        {X_}
        {E_}
        X[j] = D[j] + 1.0
        E[j] = D[j] * 2.0
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        E[j] = D[j] * 2.0
        return E
        """
    )


def test_removes_a_chain_of_dead_statements_in_a_block():
    assert _eliminated(
        f"""
        {X_}
        {Y_}
        {E_}
        X[j] = D[j] + 1.0
        Y[j] = X[j] * 2.0
        E[j] = D[j]
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        E[j] = D[j]
        return E
        """
    )


def test_removes_a_definition_overwritten_before_it_is_read():
    assert _eliminated(
        f"""
        {E_}
        E[j] = D[j] + 1.0
        E[j] = D[j] * 2.0
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        E[j] = D[j] * 2.0
        return E
        """
    )


def test_removes_a_chain_of_dead_statements_across_blocks():
    assert _eliminated(
        f"""
        {X_}
        {Y_}
        {E_}
        X[j] = D[j] + 1.0
        if (n[] > 0)
            Y[j] = X[j] * 2.0
        end
        E[j] = D[j]
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        if (n[] > 0)
        end
        E[j] = D[j]
        return E
        """
    )


def test_keeps_statements_read_by_a_later_block():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j] + 1.0
        if (n[] > 0)
            E[j] = X[j]
        else
            E[j] = D[j]
        end
        return E
        """
    assert _eliminated(statements) == _without_creations(statements)


def test_keeps_statements_read_around_a_loop():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j]
        while (n[] > 0)
            E[j] = X[j] + 1.0
            X[j] = E[j] * 2.0
        end
        return E
        """
    # The loop may not run, so the creation of E is returned.
    assert _eliminated(statements) == _without_creations(statements, keep=("E",))


def test_keeps_a_creation_read_by_an_update():
    statements = f"""
        {E_}
        E[j] += D[j]
        return E
        """
    assert _eliminated(statements) == _parse(statements)[0]


def test_keeps_a_creation_read_by_an_index_assignment():
    statements = f"""
        {E_}
        E[0] = 1.0
        return E
        """
    assert _eliminated(statements) == _parse(statements)[0]


def test_prunes_the_formats_of_removed_aliases():
    function, formats = _parse(
        f"""
        {X_}
        {E_}
        X[j] = D[j] + 1.0
        E[j] = D[j]
        return E
        """
    )
    context = GlamPassContext(function, formats)
    DeadCodeEliminationPass().run(function, context)

    # A is unused, but arguments keep their formats.
    assert [alias.name for alias in context.formats] == ["A", "D", "n", "E"]
