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
from glam.passes.core_optimize.copy_propagation import CopyPropagation
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.passes import GlamPassContext, run_pipeline


# Creations of the vectors X, Y, and E of length n.
X_ = "X = Tensor(n[])"
Y_ = "Y = Tensor(n[])"
E_ = "E = Tensor(n[])"
VECTOR = "Tensor(Dense(Element(0.0)))"
MATRIX = "Tensor(Dense(Dense(Element(0.0))))"


def _function(statements: str, formats: dict[str, str] = {}):
    """A function of A, D, and the scalar n with the given statements, and its
    formats. Each variable statements creates is a dense vector, unless
    formats gives its format."""
    created = re.findall(r"(\w+) = Tensor", statements)
    declarations = "".join(
        f"{name}: {formats.get(name, VECTOR)}\n" for name in created
    )
    return GlamParser().parse_glam(
        f"function f(A, D, n)\n{statements}\nend\n"
        f"A: {MATRIX}\nD: {VECTOR}\nn: Scalar(0)\n{declarations}"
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


def _without_creations(
    statements: str, formats: dict[str, str] = {}, keep: tuple[str, ...] = ()
):
    """The function of statements, without the creations of the aliases not
    in keep, which DCE removes as they are overwritten before they are read."""
    function, _ = _function(statements, formats)
    return replace(function, body=Body(_strip(function.body.bodies, keep)))


def _propagated(statements: str, formats: dict[str, str] = {}):
    """Propagate copies, then remove the copies left dead."""
    function, declared = _function(statements, formats)
    return run_pipeline(
        (CopyPropagation(), DeadCodeEliminationPass()),
        function,
        GlamPassContext(function, declared),
    )


def test_propagates_a_copy_and_removes_it():
    assert _propagated(
        f"""
        {X_}
        {E_}
        X[j] = D[j]
        E[j] = min(X[j], 1.0)
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        E[j] = min(D[j], 1.0)
        return E
        """
    )


def test_propagates_a_chain_of_copies():
    assert _propagated(
        f"""
        {X_}
        {Y_}
        {E_}
        X[j] = D[j]
        Y[j] = X[j]
        E[j] = Y[j] + 1.0
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        E[j] = D[j] + 1.0
        return E
        """
    )


def test_keeps_a_returned_copy():
    statements = f"""
        {X_}
        X[j] = D[j]
        return X
        """
    assert _propagated(statements) == _without_creations(statements)


def test_does_not_propagate_past_a_redefined_source():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j]
        D[j] = A[j, j] + 1.0
        E[j] = X[j] + D[j]
        return E
        """
    assert _propagated(statements) == _without_creations(statements)


def test_does_not_propagate_a_transpose():
    statements = """
        X = Tensor(n[], n[])
        E = Tensor(n[], n[])
        X[i, j] = A[j, i]
        E[i, j] = X[i, j]
        return E
        """
    formats = {"X": MATRIX, "E": MATRIX}
    assert _propagated(statements, formats) == _without_creations(statements, formats)


def test_propagates_into_branches():
    assert _propagated(
        f"""
        {X_}
        {E_}
        X[j] = D[j]
        if n[] > 0
            E[j] = X[j] + 1.0
        else
            E[j] = X[j]
        end
        return E
        """
    ) == _without_creations(
        f"""
        {E_}
        if n[] > 0
            E[j] = D[j] + 1.0
        else
            E[j] = D[j]
        end
        return E
        """
    )


def test_does_not_propagate_a_copy_killed_on_one_path():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j]
        if n[] > 0
            D[j] = A[j, j] + 1.0
        end
        E[j] = X[j] + D[j]
        return E
        """
    assert _propagated(statements) == _without_creations(statements)


def test_does_not_propagate_a_copy_redefined_in_a_loop():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j]
        while n[] > 0
            E[j] = X[j] + D[j]
            D[j] = E[j] * 2.0
        end
        return E
        """
    # The loop may not run, so the creation of E is returned.
    assert _propagated(statements) == _without_creations(statements, keep=("E",))


def test_does_not_make_a_statement_read_its_alias():
    statements = f"""
        {X_}
        X[j] = D[j]
        D[j] = X[j] + 1.0
        return D
        """
    assert _propagated(statements) == _without_creations(statements)


def test_does_not_propagate_a_copy_between_formats():
    statements = """
        S = Tensor(n[])
        E = Tensor(n[])
        S[j] = D[j]
        E[j] = S[j] + 1.0
        return E
        """
    formats = {"S": "Tensor(SparseList(Element(0.0)))"}
    assert _propagated(statements, formats) == _without_creations(statements, formats)
