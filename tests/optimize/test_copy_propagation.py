from glam.frontend.lark.parser import GlamParser
from glam.passes.core_optimize.copy_propagation import CopyPropagation
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.passes import GlamPassContext, run_pipeline


# Declarations of the vectors X, Y, and E of length n.
X_ = "X = Tensor(Dense(Element(0.0)), n[])"
Y_ = "Y = Tensor(Dense(Element(0.0)), n[])"
E_ = "E = Tensor(Dense(Element(0.0)), n[])"


def _function(statements: str):
    """A function of A, D, and n with the given statements."""
    return GlamParser().parse_glam(
        "function f(A: Tensor(Dense(Dense(Element(0.0)))),"
        " D: Tensor(Dense(Element(0.0))), n: Scalar(0))\n"
        f"{statements}\nend"
    )


def _propagated(statements: str):
    """Propagate copies, then remove the copies left dead."""
    function = _function(statements)
    return run_pipeline(
        (CopyPropagation(), DeadCodeEliminationPass()),
        function,
        GlamPassContext(function),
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
    ) == _function(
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
    ) == _function(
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
    assert _propagated(statements) == _function(statements)


def test_does_not_propagate_past_a_redefined_source():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j]
        D[j] = A[j, j] + 1.0
        E[j] = X[j] + D[j]
        return E
        """
    assert _propagated(statements) == _function(statements)


def test_does_not_propagate_a_transpose():
    statements = """
        X = Tensor(Dense(Dense(Element(0.0))), n[], n[])
        E = Tensor(Dense(Dense(Element(0.0))), n[], n[])
        X[i, j] = A[j, i]
        E[i, j] = X[i, j]
        return E
        """
    assert _propagated(statements) == _function(statements)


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
    ) == _function(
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
    assert _propagated(statements) == _function(statements)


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
    assert _propagated(statements) == _function(statements)


def test_does_not_make_a_statement_read_its_alias():
    statements = f"""
        {X_}
        X[j] = D[j]
        D[j] = X[j] + 1.0
        return D
        """
    assert _propagated(statements) == _function(statements)


def test_does_not_propagate_a_copy_between_formats():
    statements = """
        S = Tensor(SparseList(Element(0.0)), n[])
        E = Tensor(Dense(Element(0.0)), n[])
        S[j] = D[j]
        E[j] = S[j] + 1.0
        return E
        """
    assert _propagated(statements) == _function(statements)
