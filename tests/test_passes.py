import pytest

from glam.passes.passes import Pass, PassContext, run_pipeline


class Append(Pass[tuple]):
    def __init__(self, item):
        self.item = item

    def run(self, program: tuple, context: PassContext) -> tuple:
        return (*program, self.item)


class Length(Pass[tuple]):
    def run(self, program: tuple, context: PassContext) -> tuple:
        context.set_result(self, len(program))
        return program


def test_pipeline_feeds_each_pass_the_previous_output():
    context = PassContext()
    program = run_pipeline((Append("a"), Append("b"), Length()), (), context)

    assert program == ("a", "b")
    assert context.get_result(Length) == 2


def test_analysis_result_is_unavailable_before_it_runs():
    with pytest.raises(LookupError, match="has not run"):
        PassContext().get_result(Length)


def test_runtime_args_keep_earlier_results():
    context = PassContext()
    Length().run((), context)
    context.set_runtime_args((1, 2))

    assert context.args == (1, 2)
    assert context.get_result(Length) == 0
