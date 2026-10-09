from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

from ..ir.core_nodes import Function
from .cfg_builder import CoreCFGBuilder, StructuredCFG

P = TypeVar("P")


class PassContext:
    def __init__(self, program: Function, args: tuple[Any, ...] | None = None):
        self.args = args
        self._results: dict[type, Any] = {}
        self._cfg = CoreCFGBuilder.build(program)

    @property
    def cfg(self) -> StructuredCFG:
        return self._cfg

    def rebuild_cfg(self, program: Function) -> None:
        self._cfg = CoreCFGBuilder.build(program)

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
