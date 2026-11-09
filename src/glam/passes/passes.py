from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Generic, TypeVar

from finch.tensor import FiberTensorFType

from ..ir.core_nodes import Alias, Function
from .cfg_builder import CoreCFGBuilder, StructuredCFG
from .dense_nnz import DenseNnzRegistry

P = TypeVar("P")


class PassContext:
    """The state shared by the passes of a pipeline: the runtime arguments
    and the results of the passes that have run."""

    def __init__(self, args: tuple[Any, ...] | None = None):
        self.args = args
        self._results: dict[type, Any] = {}

    def set_result(self, pass_: Pass, result: Any) -> None:
        self._results[type(pass_)] = result

    def get_result(self, pass_: type[Pass]) -> Any:
        if pass_ not in self._results:
            raise LookupError(f"{pass_.__name__} has not run")
        return self._results[pass_]

    def set_runtime_args(self, args: tuple[Any, ...]) -> None:
        self.args = args


class GlamPassContext(PassContext):
    """The context of a pipeline over a Glam IR program, which also holds
    the program's CFG and the format of each tensor argument and created
    tensor. Passes which add tensors record their formats, and passes which
    the user can tune read their settings from metadata. alternate_formats
    holds every format of each tensor declared with several. recomputed holds
    the aliases every iteration of their loop writes from its other values
    before reading them, such as active sets, which fixpoint loops need not
    compare. dense_nnz holds the dense tensors whose kernels count their
    entries which are not fill. swap_buffers holds the buffers FormatSwapping
    creates, which are only read once a write in their loop moves their
    tensor into them, so LoopInvariantCodeMotion may reuse one across the
    iterations of the loops around it."""

    def __init__(
        self,
        program: Function,
        formats: Mapping[Alias, FiberTensorFType],
        args: tuple[Any, ...] | None = None,
        metadata: Mapping[str, Any] | None = None,
        alternate_formats: Mapping[Alias, tuple[FiberTensorFType, ...]] | None = None,
    ):
        super().__init__(args)
        self.formats = dict(formats)
        self.metadata = dict(metadata or {})
        self.alternate_formats = dict(alternate_formats or {})
        self.recomputed: set[Alias] = set()
        self.dense_nnz = DenseNnzRegistry()
        self.swap_buffers: set[Alias] = set()
        self._cfg = CoreCFGBuilder.build(program)

    @property
    def cfg(self) -> StructuredCFG:
        return self._cfg

    def rebuild_cfg(self, program: Function) -> None:
        self._cfg = CoreCFGBuilder.build(program)


class NotationPassContext(PassContext):
    """The context of a pipeline over a Finch Notation kernel."""


class Pass(ABC, Generic[P]):
    @abstractmethod
    def run(self, program: P, context: PassContext) -> P: ...


def run_pipeline(pipeline: Sequence[Pass[P]], program: P, context: PassContext) -> P:
    for pass_ in pipeline:
        program = pass_.run(program, context)
    return program
