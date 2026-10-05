"""Interpreter for Logic IR programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch.algebra import AbstractFill, DynamicFill, Tensor, is_dynamic
from finch.autoschedule import with_default_scheduler
from finch.compile_jl.interop import jl_tensor_to_python
from finch.compile_jl.runtime import JuliaOwnedTensor

from .backend.scheduler import COMPILE_GLAM, PlanKernels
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
    MapJoin,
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
        self.scheduler = COMPILE_GLAM
        # Plans evaluated in the current run, keyed by ``id(plan)``.
        self.evaluated_plans: set[int] = set()

    def _bind_arguments(
        self, function: Function, args: tuple[Any, ...]
    ) -> dict[Alias, Tensor]:
        if len(args) != len(function.args):
            raise TypeError(
                f"{function.name.val} expects {len(function.args)} arguments, "
                f"got {len(args)}"
            )
        if any(not isinstance(value, Tensor) for value in args):
            raise TypeError("GlamInterpreter arguments must be Finch tensors")
        return dict(zip(function.args, args, strict=True))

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
                Table(Alias() as alias, idxs),
                MapJoin(Literal(EagerGlamOp() as op), args),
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

    def _evaluate_bodies(
        self,
        bodies: tuple[LogicNode, ...],
        bindings: dict[Alias, Tensor],
        plan_kernels: PlanKernels,
    ) -> _Return | _Break | _Continue | None:
        for statement in bodies:
            result = self._evaluate_statement(
                statement, bindings, plan_kernels
            )
            if result is not None:
                return result
        return None

    def _evaluate_statement(
        self,
        statement: LogicNode,
        bindings: dict[Alias, Tensor],
        plan_kernels: PlanKernels,
    ) -> _Return | _Break | _Continue | None:

        match statement:
            case EagerQuery():
                self._evaluate_eager_query(statement, bindings)
            case Plan():
                self._evaluate_plan(statement, bindings, plan_kernels)
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._scalar(condition, bindings) else else_bodies
                return self._evaluate_bodies(branch, bindings, plan_kernels)
            case While(condition, bodies):
                while self._scalar(condition, bindings):
                    result = self._evaluate_bodies(bodies, bindings, plan_kernels)
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case ForLoop(_, iterable, bodies):
                for _ in range(int(self._scalar(iterable, bindings))):
                    result = self._evaluate_bodies(bodies, bindings, plan_kernels)
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case Return(args):
                try:
                    return _Return(tuple(bindings[alias] for alias in args))
                except KeyError as error:
                    raise NameError(f"Unbound return value {error.args[0].name}") from error
            case Break():
                return _Break()
            case Continue():
                return _Continue()
            case _:
                raise NotImplementedError(
                    f"GlamInterpreter cannot evaluate {type(statement).__name__}"
                )
        return None

    def run(
        self,
        function: Function,
        *args: Any,
        plan_kernels: PlanKernels | None = None,
    ):
        """Run ``function`` with ``args`` bound to its parameters.

        ``plan_kernels`` gives the kernel each plan is compiled to; a plan's
        arguments are given the fills its kernel was compiled for.
        """
        if plan_kernels is None:
            plan_kernels = {}
        self.evaluated_plans = set()
        bindings = self._bind_arguments(function, args)

        # Eager Finch operations such as ``full`` and ``arange`` call
        # ``finch.compute`` without an explicit scheduler.  Make the
        # GLAM scheduler the thread-local Finch default for the whole
        # evaluation so those paths use the same Julia runtime as plans.
        def eager_scheduler(plan):
            return self.scheduler(plan, {})

        with with_default_scheduler(eager_scheduler):
            result = self._evaluate_bodies(
                function.bodies,
                bindings,
                plan_kernels,
            )
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values

    def __call__(
        self,
        function: Function,
        *args: Any,
        plan_kernels: PlanKernels | None = None,
    ):
        return self.run(
            function,
            *args,
            plan_kernels=plan_kernels,
        )
