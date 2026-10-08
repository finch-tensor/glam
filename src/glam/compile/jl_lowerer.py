"""Compile the Finch Logic plans of a Logic IR program to Finch Julia kernels."""

from __future__ import annotations

import warnings

import numpy as np
from finch.algebra import (
    AbstractFill,
    StaticFill,
    Tensor,
    TensorFType,
    TupleFType,
    ftype,
)
from finch.codegen import NumpyBufferFType
from finch.compile_jl import FinchJLCompiler
from finch.tensor import BufferizedNDArrayFType

from ..backend.runtime import JL_RUNTIME
from ..ir.logic_nodes import (
    Alias,
    EagerQuery,
    Function,
    IfElse,
    Literal,
    LogicNode,
    Plan,
    Table,
    While,
    plan_arguments,
)
from .kernels import CompiledPlan, PlanKernels
from .notation_lowerer import NotationLowerer


class JLLowerer:
    """Lower each plan of a Logic IR function to Finch Notation and compile it
    to a Finch Julia kernel."""

    def __init__(self):
        self.compiler = FinchJLCompiler(JL_RUNTIME)
        # The ftype of each alias defined so far. Statements are visited in
        # program order, so an alias is defined before the plans that read it.
        self.tensor_ftypes: dict[Alias, TensorFType] = {}
        self.plan_arg_fills: dict[int, dict[Alias, AbstractFill]] = {}
        self.kernels: PlanKernels = {}

    def compile_plan(
        self, plan: Plan, arguments: dict[Alias, TensorFType]
    ) -> tuple[CompiledPlan, dict[Alias, TensorFType]]:
        """Compile plan for the ftypes of the aliases it reads before defining.

        Returns the compiled plan and the ftypes of the aliases it produces.
        """
        lowered = NotationLowerer()(plan, arguments)
        lib = self.compiler(lowered.module)
        compiled = CompiledPlan(
            lib.main, lowered.arguments, lowered.produced, lowered.shape_vars
        )
        return compiled, lowered.produced_ftypes

    def _plan_arguments(self, plan: Plan) -> dict[Alias, TensorFType]:
        arguments = {alias: self.tensor_ftypes[alias] for alias in plan_arguments(plan)}
        for alias, fill in self.plan_arg_fills.get(id(plan), {}).items():
            known_fill = arguments[alias].fill_value
            if isinstance(fill, StaticFill) and known_fill != fill:
                warnings.warn(
                    f"{alias.name} has fill {known_fill!r}, but fill analysis "
                    f"expects {fill!r}; compiling with the expected fill",
                    stacklevel=2,
                )
            arguments[alias] = arguments[alias].with_fill(fill)
        return arguments

    def _visit(self, node: LogicNode) -> None:
        match node:
            case Plan():
                compiled, produced_ftypes = self.compile_plan(
                    node, self._plan_arguments(node)
                )
                self.kernels[id(node)] = compiled
                # TODO: we really should be doing dataflow analysis for ftypes,
                # what we are doing with our current approach assumes that
                # ftypes from multiple branches for the same alias are the same
                # which may not be true.
                self.tensor_ftypes.update(produced_ftypes)
            case EagerQuery(Table(Alias() as alias, idxs), Literal(op), args):
                self.tensor_ftypes[alias] = self._eager_ftype(op, args, len(idxs))
            case Function(_, _, bodies) | While(_, bodies):
                for body in bodies:
                    self._visit(body)
            case IfElse(_, if_bodies, else_bodies):
                for body in (*if_bodies, *else_bodies):
                    self._visit(body)

    def _eager_ftype(
        self, op, args: tuple[Literal | Table, ...], ndim: int
    ) -> TensorFType:
        """The ftype of an eager-only result; eager Finch operations return
        dense BufferizedNDArray tensors."""
        types, fills = [], []
        for arg in args:
            match arg:
                case Literal(value):
                    types.append(ftype(value))
                    fills.append(StaticFill(value))
                case Table(Alias() as alias, _):
                    types.append(self.tensor_ftypes[alias].element_type)
                    fills.append(self.tensor_ftypes[alias].fill_value)
        return BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(op.element_type(tuple(types))),
            ndim=ndim,
            dimension_type=TupleFType.from_tuple((ftype(np.intp),) * ndim),
            fill_value=op.infer_fill_value_from_args(tuple(fills)),
        )

    def __call__(
        self,
        program: Function,
        args: tuple[Tensor, ...],
        plan_arg_fills: dict[int, dict[Alias, AbstractFill]],
    ) -> PlanKernels:
        """Compile the plans to FinchJlKernels

        program: program whose plans to compile
        args: runtime input tensors
        plan_arg_fills: result of FillAnalysisPass, mapping the id of each plan
                        to the fills of its arguments

        Returns a CompiledPlan for each plan, keyed by id(plan).
        """
        self.tensor_ftypes = {
            alias: arg.ftype for alias, arg in zip(program.args, args, strict=True)
        }
        self.plan_arg_fills = plan_arg_fills
        self.kernels = {}
        self._visit(program)
        return self.kernels
