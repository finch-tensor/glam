from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

P = TypeVar("P")


@dataclass
class PassContext:
    args: tuple[Any, ...] | None = None
    _results: dict[type, Any] = field(default_factory=dict)

    def set_result(self, pass_: Pass, result: Any) -> None:
        self._results[type(pass_)] = result

    def get_result(self, pass_: type[Pass]) -> Any:
        if pass_ not in self._results:
            raise LookupError(f"{pass_.__name__} has not run")
        return self._results[pass_]

    def set_runtime_args(self, args: tuple[Any, ...]) -> None:
        self.args = args


class Pass(ABC, Generic[P]):
    @abstractmethod
    def run(self, program: P, context: PassContext) -> P: ...


def run_pipeline(pipeline: Sequence[Pass[P]], program: P, context: PassContext) -> P:
    for pass_ in pipeline:
        program = pass_.run(program, context)
    return program
