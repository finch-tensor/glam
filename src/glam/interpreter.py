"""Interpreter for Logic IR programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch.algebra import AbstractFill, DynamicFill, Tensor, is_dynamic
from finch.autoschedule import set_default_scheduler
from finch.compile_jl.interop import jl_tensor_to_python
from finch.compile_jl.runtime import JuliaOwnedTensor

from .backend.scheduler import COMPILE_EAGER
from .compile.jl_lowerer import PlanKernels
from .ir.logic_nodes import (
    Alias,
    Break,
    Continue,
    EagerQuery,
    ForLoop,
    Function,
    IfElse,
    Literal,
    LogicNode,
    Plan,
    Return,
    Table,
    While,
)
from .ir.glam_op import EagerGlamOp


@dataclass
class _Return:
    values: tuple[Tensor, ...]


class _Break:
    pass


class _Continue:
    pass


class GlamInterpreter:
    """Evaluate Logic IR control flow, eager queries, and Finch Logic plans."""

    def __init__(self):
        # Eager operations need a scheduler when they call finch.compute
        set_default_scheduler(COMPILE_EAGER)

        # Plans evaluated in the current run, keyed by ``id(plan)``.
        self.evaluated_plans: set[int] = set()

    @staticmethod
    def _scalar(expression: Table, bindings: dict[Alias, Tensor]) -> Any:
        if not isinstance(expression, Table) or expression.idxs:
            raise NotImplementedError("Control-flow conditions must be scalar tables")
        try:
            value = bindings[expression.tns]
        except KeyError as error:
            raise NameError(f"Unbound scalar {expression.tns.name}") from error
        if value.shape != ():
            raise ValueError(f"{expression.tns.name} is not a scalar")
        return value.item()

    @staticmethod
    def _with_fill(tensor: Tensor, fill: AbstractFill) -> Tensor:
        """Give ``tensor`` the fill a kernel was compiled for.

        A dynamic fill keeps the tensor's fill value. Eager operations return
        dense tensors, whose fill does not affect their values, so their fill
        may differ from the one fill analysis expects.
        """
        current = tensor.ftype.fill_value
        if is_dynamic(fill):
            if is_dynamic(current):
                return tensor
            fill = DynamicFill(current.value, current.ftype)
        elif current == fill:
            return tensor
        if isinstance(tensor, JuliaOwnedTensor):
            if tensor.shape:
                # Non-scalar translations alias pooled Julia storage that is
                # released with the handle, so they cannot be rewrapped here.
                raise NotImplementedError(
                    "Cannot change the fill of a non-scalar Julia-owned tensor"
                )
            tensor = jl_tensor_to_python(tensor.raw_julia_obj)
        return tensor.with_fill(fill)

    def _evaluate_plan(
        self,
        plan: Plan,
        bindings: dict[Alias, Tensor],
        plan_kernels: PlanKernels,
    ) -> None:
        plan_id = id(plan)
        try:
            compiled = plan_kernels[plan_id]
        except KeyError as error:
            raise ValueError("Plan was not compiled to a kernel") from error
        for alias, ftype in compiled.arguments.items():
            try:
                tensor = bindings[alias]
            except KeyError as error:
                raise NameError(f"Unbound plan argument {alias.name}") from error
            bindings[alias] = self._with_fill(tensor, ftype.fill_value)
        arguments = tuple(bindings[alias] for alias in compiled.arguments)
        if plan_id in self.evaluated_plans:
            # The Julia runtime leases the defined tensors' storage, with the
            # shapes of the destinations the kernel was first called with.
            destinations: tuple[Tensor | None, ...] = (None,) * len(compiled.defined)
        else:
            destinations = compiled.destinations(arguments)
            self.evaluated_plans.add(plan_id)
        results = compiled.kernel(*arguments, *destinations)
        bindings.update(zip(compiled.produced, results, strict=True))

    def _eager_argument(self, expression, bindings: dict[Alias, Tensor]) -> Any:
        match expression:
            case Literal(value):
                return value
            case Table(Alias(), ()):
                return self._scalar(expression, bindings)
            case Table(Alias() as tensor, _):
                return bindings[tensor]
            case _:
                raise ValueError(
                    "Eager-operation arguments must be literals or tables"
                )

    def _evaluate_eager_query(
        self, query: EagerQuery, bindings: dict[Alias, Tensor]
    ) -> None:
        match query:
            case EagerQuery(
                Table(Alias() as alias, idxs), Literal(EagerGlamOp() as op), args
            ):
                pass
            case _:
                raise ValueError("Expected an eager-only query outside a plan")

        arguments = tuple(self._eager_argument(argument, bindings) for argument in args)
        result = op.evaluate(arguments)

        if result.ndim != len(idxs):
            raise ValueError(
                f"{op} produces {result.ndim} dimensions, "
                f"but {alias.name} has {len(idxs)} indices"
            )
        bindings[alias] = result

    def _evaluate(
        self,
        node: LogicNode,
        bindings: dict[Alias, Tensor],
        plan_kernels: PlanKernels,
    ) -> _Return | _Break | _Continue | None:
        """Evaluate the program, there are three signals returned during the
        evaluation: Return, Break and Continue.

        A signal stops evaluation of the statements after it, and is passed up
        through the ast until a node acts on it. Control flows act on break and
        continue while all nodes react to Return by returning the result back.
        """
        match node:
            case Function(_, _, bodies):
                for statement in bodies:
                    result = self._evaluate(statement, bindings, plan_kernels)
                    if result is not None:
                        return result
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._scalar(condition, bindings) else else_bodies
                for statement in branch:
                    result = self._evaluate(statement, bindings, plan_kernels)
                    if result is not None:
                        return result
            case While(condition, bodies):
                while self._scalar(condition, bindings):
                    result = None
                    for statement in bodies:
                        result = self._evaluate(statement, bindings, plan_kernels)
                        if result is not None:
                            break
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case ForLoop(_, iterable, bodies):
                for _ in range(int(self._scalar(iterable, bindings))):
                    result = None
                    for statement in bodies:
                        result = self._evaluate(statement, bindings, plan_kernels)
                        if result is not None:
                            break
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case EagerQuery():
                self._evaluate_eager_query(node, bindings)
            case Plan():
                self._evaluate_plan(node, bindings, plan_kernels)
            case Return(args):
                for alias in args:
                    if alias not in bindings:
                        raise NameError(f"Unbound return value {alias.name}")
                return _Return(tuple(bindings[alias] for alias in args))
            case Break():
                return _Break()
            case Continue():
                return _Continue()
            case _:
                raise NotImplementedError(
                    f"GlamInterpreter cannot evaluate {type(node).__name__}"
                )
        return None

    @staticmethod
    def validate_inputs(
        function: Function,
        *args: Any,
        plan_kernels: PlanKernels,
    ) -> None:
        if plan_kernels is None:
            raise ValueError("GlamInterpreter requires plan_kernels")
        if len(args) != len(function.args):
            raise TypeError(
                f"{function.name.val} expects {len(function.args)} arguments, "
                f"got {len(args)}"
            )
        if any(not isinstance(value, Tensor) for value in args):
            raise TypeError("GlamInterpreter arguments must be Finch tensors")

    def __call__(
        self,
        function: Function,
        *args: Any,
        plan_kernels: PlanKernels,
    ):
        self.evaluated_plans = set()
        bindings = dict(zip(function.args, args, strict=True))
        result = self._evaluate(function, bindings, plan_kernels)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values
