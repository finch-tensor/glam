from glam.frontend.lark.parser import GlamParser
from glam.passes.core_optimize.dead_code_elimination import DeadCodeEliminationPass
from glam.passes.passes import GlamPassContext

# Declarations of the vectors X, Y, and E of length n.
X_ = "X = Tensor(Dense(Element(0.0)), n[])"
Y_ = "Y = Tensor(Dense(Element(0.0)), n[])"
E_ = "E = Tensor(Dense(Element(0.0)), n[])"


def _function(statements: str):
    """A function of A, D, and n with the given statements."""
    return GlamParser().parse_glam(
        "function f(A: Tensor(Dense(Element(0.0))), D: Tensor(Dense(Element(0.0))),"
        f" n: Scalar(0))\n{statements}\nend"
    )


def _eliminated(statements: str):
    function = _function(statements)
    return DeadCodeEliminationPass().run(function, GlamPassContext(function))


def test_removes_a_statement_never_read():
    assert _eliminated(
        f"""
        {X_}
        {E_}
        X[j] = D[j] + 1.0
        E[j] = D[j] * 2.0
        return E
        """
    ) == _function(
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
    ) == _function(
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
    ) == _function(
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
        if n[] > 0
            Y[j] = X[j] * 2.0
        end
        E[j] = D[j]
        return E
        """
    ) == _function(
        f"""
        {E_}
        if n[] > 0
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
        if n[] > 0
            E[j] = X[j]
        else
            E[j] = D[j]
        end
        return E
        """
    assert _eliminated(statements) == _function(statements)


def test_keeps_statements_read_around_a_loop():
    statements = f"""
        {X_}
        {E_}
        X[j] = D[j]
        while n[] > 0
            E[j] = X[j] + 1.0
            X[j] = E[j] * 2.0
        end
        return E
        """
    assert _eliminated(statements) == _function(statements)


def test_keeps_an_overwritten_initialize_of_a_used_alias():
    # The Initialize declares the format of E, so it stays although the
    # assignment after it overwrites E.
    statements = f"""
        {E_}
        E[j] = D[j] * 2.0
        return E
        """
    assert _eliminated(statements) == _function(statements)


def test_removes_the_initialize_of_an_unused_alias():
    assert _eliminated(
        f"""
        {X_}
        {E_}
        X[j] = D[j] + 1.0
        E[j] = D[j]
        return E
        """
    ) == _function(
        f"""
        {E_}
        E[j] = D[j]
        return E
        """
    )
