from glam.frontend.lark.parser import GlamParser
from glam.passes.core_optimize.copy_propagation import CopyPropagation
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.passes import GlamPassContext, run_pipeline


def _function(statements: str):
    """A function of A, D, and n with the given statements."""
    return GlamParser().parse_glam(f"function f(A, D, n)\n{statements}\nend")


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
        """
        X[j] = D[j]
        E[j] = min(X[j], 1.0)
        return E
        """
    ) == _function(
        """
        E[j] = min(D[j], 1.0)
        return E
        """
    )


def test_propagates_a_chain_of_copies():
    assert _propagated(
        """
        X[j] = D[j]
        Y[j] = X[j]
        E[j] = Y[j] + 1.0
        return E
        """
    ) == _function(
        """
        E[j] = D[j] + 1.0
        return E
        """
    )


def test_keeps_a_returned_copy():
    statements = """
        X[j] = D[j]
        return X
        """
    assert _propagated(statements) == _function(statements)


def test_does_not_propagate_past_a_redefined_source():
    statements = """
        X[j] = D[j]
        D[j] = A[j] + 1.0
        E[j] = X[j] + D[j]
        return E
        """
    assert _propagated(statements) == _function(statements)


def test_does_not_propagate_a_transpose():
    statements = """
        X[i, j] = A[j, i]
        E[i, j] = X[i, j]
        return E
        """
    assert _propagated(statements) == _function(
        """
        X[i, j] = A[j, i]
        E[i, j] = X[i, j]
        return E
        """
    )


def test_propagates_into_branches():
    assert _propagated(
        """
        X[j] = D[j]
        if n[] > 0
            E[j] = X[j] + 1.0
        else
            E[j] = X[j]
        end
        return E
        """
    ) == _function(
        """
        if n[] > 0
            E[j] = D[j] + 1.0
        else
            E[j] = D[j]
        end
        return E
        """
    )


def test_does_not_propagate_a_copy_killed_on_one_path():
    statements = """
        X[j] = D[j]
        if n[] > 0
            D[j] = A[j] + 1.0
        end
        E[j] = X[j] + D[j]
        return E
        """
    assert _propagated(statements) == _function(statements)


def test_does_not_propagate_a_copy_redefined_in_a_loop():
    statements = """
        X[j] = D[j]
        while n[] > 0
            E[j] = X[j] + D[j]
            D[j] = E[j] * 2.0
        end
        return E
        """
    assert _propagated(statements) == _function(statements)


def test_does_not_make_a_statement_read_its_alias():
    statements = """
        X[j] = D[j]
        D[j] = X[j] + 1.0
        return D
        """
    assert _propagated(statements) == _function(statements)
