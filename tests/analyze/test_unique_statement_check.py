import pytest
from finch.algebra import ffuncs

from glam.frontend.lark.parser import GlamParser
from glam.ir import core_nodes as glm
from glam.passes.core_analyze.unique_statement_check import UniqueStatementCheck
from glam.passes.passes import PassContext


def test_accepts_a_parsed_program():
    program = GlamParser().parse_glam(
        """
        function f(A, flag)
            t[] = 0
            while flag[]
                t[] = t[] + A[]
            end
            return t
        end
        """
    )

    assert UniqueStatementCheck().run(program, PassContext()) is program


def test_rejects_a_statement_reused_inside_control_flow():
    t = glm.Alias("t")
    increment = glm.Einsum(
        glm.Literal(ffuncs.overwrite),
        t,
        (),
        glm.Call(glm.Literal(ffuncs.add), (glm.Access(t, ()), glm.Literal(1))),
    )
    program = glm.Function(
        glm.Literal("f"),
        (t,),
        glm.Body(
            (
                increment,
                glm.While(glm.Access(t, ()), (increment,)),
                glm.Return((t,)),
            )
        ),
    )

    with pytest.raises(ValueError, match="more than once"):
        UniqueStatementCheck().run(program, PassContext())


def test_accepts_equal_but_distinct_statements():
    t = glm.Alias("t")

    def increment():
        return glm.Einsum(glm.Literal(ffuncs.overwrite), t, (), glm.Literal(1))

    program = glm.Function(
        glm.Literal("f"), (t,), glm.Body((increment(), increment(), glm.Return((t,))))
    )

    assert UniqueStatementCheck().run(program, PassContext()) is program
