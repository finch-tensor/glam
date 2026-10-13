from glam.frontend.lark.parser import GlamParser
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.passes import GlamPassContext


def _function(statements: str):
    """A function of A, D, and n with the given statements."""
    return GlamParser().parse_glam(f"function f(A, D, n)\n{statements}\nend")


def _eliminated(statements: str):
    function = _function(statements)
    return DeadCodeEliminationPass().run(function, GlamPassContext(function))


def test_removes_a_statement_never_read():
    assert _eliminated(
        """
        X[j] = D[j] + 1.0
        E[j] = D[j] * 2.0
        return E
        """
    ) == _function(
        """
        E[j] = D[j] * 2.0
        return E
        """
    )


def test_removes_a_chain_of_dead_statements_in_a_block():
    assert _eliminated(
        """
        X[j] = D[j] + 1.0
        Y[j] = X[j] * 2.0
        E[j] = D[j]
        return E
        """
    ) == _function(
        """
        E[j] = D[j]
        return E
        """
    )


def test_removes_a_definition_overwritten_before_it_is_read():
    assert _eliminated(
        """
        E[j] = D[j] + 1.0
        E[j] = D[j] * 2.0
        return E
        """
    ) == _function(
        """
        E[j] = D[j] * 2.0
        return E
        """
    )


def test_removes_a_chain_of_dead_statements_across_blocks():
    assert _eliminated(
        """
        X[j] = D[j] + 1.0
        if n[] > 0
            Y[j] = X[j] * 2.0
        end
        E[j] = D[j]
        return E
        """
    ) == _function(
        """
        if n[] > 0
        end
        E[j] = D[j]
        return E
        """
    )


def test_keeps_statements_read_by_a_later_block():
    statements = """
        X[j] = D[j] + 1.0
        if n[] > 0
            E[j] = X[j]
        else
            E[j] = D[j]
        end
        return E
        """
    assert _eliminated(statements) == _function(statements)


def test_keeps_statements_read_around_a_loop():
    statements = """
        X[j] = D[j]
        while n[] > 0
            E[j] = X[j] + 1.0
            X[j] = E[j] * 2.0
        end
        return E
        """
    assert _eliminated(statements) == _function(statements)
