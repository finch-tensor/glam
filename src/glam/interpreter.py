"""Interpreter for lowered GLAM programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import finch
from finch.algebra import AbstractFill, DynamicFill, Tensor, is_dynamic
from finch.autoschedule import with_default_scheduler
from finch.compile_jl.compiler import FinchJLKernel
from finch.compile_jl.interop import jl_tensor_to_python
from finch.compile_jl.runtime import JuliaOwnedTensor
from finch.finch_logic import Alias as LogicAlias
from finch.finch_logic import Produces

from .ir.nodes import (
    Access,
    Alias,
    Body,
    Break,
    Continue,
    Call,
    Einsum,
    ForLoop,
    Function,
    IfElse,
    Literal,
    Node,
    OpaqueFinchLogicPlan,
    Return,
    While,
)
from .backend.scheduler import COMPILE_GLAM
from .ir.metadata import FILL, get_metadata
from .ir.op import EagerOnlyOp


@dataclass
class _Return:
    values: tuple[Tensor, ...]


class _Break:
    pass


class _Continue:
    pass


# Fills expected for each plan's arguments, keyed by ``id(opaque_plan.plan)``.
PlanArgumentFills = dict[int, dict[Alias, AbstractFill]]


@dataclass
class _CachedFinchJLKernel:
    """A compiled plan and the aliases of its inputs and outputs."""

    kernel: FinchJLKernel
    arg_aliases: tuple[Alias, ...]
    produced_aliases: tuple[Alias, ...]
    # Arguments the scheduler adds for its own temporaries. The Julia runtime
    # leases their storage, so they are passed as None.
    scratch_count: int


class GlamInterpreter:
    """Evaluate lowered GLAM control flow and opaque Finch Logic plans."""

    def __init__(self):
        self.scheduler = COMPILE_GLAM
        self.finch_jl_kernel_cache: dict[int, _CachedFinchJLKernel] = {}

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
    def _scalar(expression: Access, bindings: dict[Alias, Tensor]) -> Any:
        if not isinstance(expression, Access) or expression.idxs:
            raise NotImplementedError("Control-flow conditions must be scalar accesses")
        try:
            value = bindings[expression.tns]
        except KeyError as error:
            raise NameError(f"Unbound scalar {expression.tns.name}") from error
        if value.shape != ():
            raise ValueError(f"{expression.tns.name} is not a scalar")
        return value.item()

    @staticmethod
    def _produces(plan) -> tuple[LogicAlias, ...]:
        produces = [statement for statement in plan.bodies if isinstance(statement, Produces)]
        if len(produces) != 1:
            raise ValueError("Opaque Finch Logic plans must contain exactly one Produces")
        return produces[0].args

    @staticmethod
    def _output_destinations(
        opaque_plan: OpaqueFinchLogicPlan,
        produced: tuple[Alias, ...],
        bindings: dict[Alias, Tensor],
    ) -> dict[Alias, Tensor]:
        """Allocate destination tensors for plan outputs that are not yet bound."""
        output_fills = dict(get_metadata(opaque_plan, FILL, ()))
        unbound = [
            alias
            for alias in produced
            if alias not in bindings and alias.name in output_fills
        ]
        if not unbound:
            return {}
        shapes = opaque_plan.plan.infer_shape(
            {LogicAlias(alias.name): value.shape for alias, value in bindings.items()}
        )
        # Give Finch Logic a destination tensor for each newly defined
        # output. This makes the analyzed fill an input to scheduling,
        # rather than repairing the scheduler's result afterwards.
        return {
            alias: finch.full(
                shapes.get(LogicAlias(alias.name), ()), output_fills[alias.name].value
            ).with_fill(output_fills[alias.name])
            for alias in unbound
        }

    @staticmethod
    def _with_expected_fill(tensor: Tensor, fill: AbstractFill) -> Tensor:
        """Make ``tensor``'s fill dynamic when the analysis expects it to be."""
        current = tensor.ftype.fill_value
        if not is_dynamic(fill) or is_dynamic(current):
            return tensor
        if isinstance(tensor, JuliaOwnedTensor):
            if tensor.shape:
                # Non-scalar translations alias pooled Julia storage that is
                # released with the handle, so they cannot be rewrapped here.
                raise NotImplementedError(
                    "Cannot make the fill of a non-scalar Julia-owned tensor dynamic"
                )
            tensor = jl_tensor_to_python(tensor.raw_julia_obj)
        return tensor.with_fill(DynamicFill(current.value, current.ftype))

    def _evaluate_plan(
        self,
        opaque_plan: OpaqueFinchLogicPlan,
        bindings: dict[Alias, Tensor],
        plan_argument_fills: PlanArgumentFills,
    ) -> None:
        plan_id = id(opaque_plan.plan)
        for alias, fill in plan_argument_fills.get(plan_id, {}).items():
            bindings[alias] = self._with_expected_fill(bindings[alias], fill)
        cached = self.finch_jl_kernel_cache.get(plan_id)
        if cached is not None:
            arguments = bindings
            if any(alias not in bindings for alias in cached.arg_aliases):
                # The first evaluation of a plan in a call has not yet bound
                # the outputs it defines.
                arguments = bindings | self._output_destinations(
                    opaque_plan, cached.produced_aliases, bindings
                )
            results = cached.kernel(
                *(arguments[alias] for alias in cached.arg_aliases),
                *(None,) * cached.scratch_count,
            )
            bindings.update(zip(cached.produced_aliases, results, strict=True))
            return

        produced = tuple(
            Alias(alias.name) for alias in self._produces(opaque_plan.plan)
        )
        arguments = bindings | self._output_destinations(
            opaque_plan, produced, bindings
        )
        results, kernel, kernel_arguments, _ = self.scheduler.run_with_kernel(
            opaque_plan.plan,
            {LogicAlias(alias.name): value for alias, value in arguments.items()},
        )
        self.finch_jl_kernel_cache[plan_id] = _CachedFinchJLKernel(
            kernel,
            tuple(arguments),
            produced,
            len(kernel_arguments) - len(arguments),
        )
        bindings.update(zip(produced, results, strict=True))

    def _eager_argument(self, expression, bindings: dict[Alias, Tensor]) -> Any:
        match expression:
            case Literal(value):
                return value
            case Access(tensor, ()):
                return self._scalar(Access(tensor, ()), bindings)
            case Access(tensor, _):
                return bindings[tensor]
            case _:
                raise ValueError(
                    "Eager-operation arguments must be literals or tensor accesses"
                )

    def _evaluate_eager_einsum(
        self, einsum: Einsum, bindings: dict[Alias, Tensor]
    ) -> None:
        if einsum.op.val is not finch.ffuncs.overwrite or not (
            isinstance(einsum.arg, Call) and isinstance(einsum.arg.op.val, EagerOnlyOp)
        ):
            raise ValueError("Expected an eager-only overwrite assignment")

        arguments = tuple(
            self._eager_argument(argument, bindings) for argument in einsum.arg.args
        )
        result = einsum.arg.op.val.evaluate(arguments)

        if result.ndim != len(einsum.idxs):
            raise ValueError(
                f"{einsum.arg.op.val} produces {result.ndim} dimensions, "
                f"but {einsum.tns.name} has {len(einsum.idxs)} indices"
            )
        bindings[einsum.tns] = result

    def _evaluate_body(
        self,
        body: Body,
        bindings: dict[Alias, Tensor],
        plan_argument_fills: PlanArgumentFills,
    ) -> _Return | _Break | _Continue | None:
        for statement in body.bodies:
            result = self._evaluate_statement(statement, bindings, plan_argument_fills)
            if result is not None:
                return result
        return None

    def _evaluate_statement(
        self,
        statement: Node,
        bindings: dict[Alias, Tensor],
        plan_argument_fills: PlanArgumentFills,
    ) -> _Return | _Break | _Continue | None:
        match statement:
            case Body():
                return self._evaluate_body(statement, bindings, plan_argument_fills)
            case Einsum():
                self._evaluate_eager_einsum(statement, bindings)
            case OpaqueFinchLogicPlan():
                self._evaluate_plan(statement, bindings, plan_argument_fills)
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._scalar(condition, bindings) else else_bodies
                return self._evaluate_body(Body(branch), bindings, plan_argument_fills)
            case While(condition, bodies):
                while self._scalar(condition, bindings):
                    result = self._evaluate_body(
                        Body(bodies), bindings, plan_argument_fills
                    )
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case ForLoop(_, iterable, bodies):
                for _ in range(int(self._scalar(iterable, bindings))):
                    result = self._evaluate_body(
                        Body(bodies), bindings, plan_argument_fills
                    )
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
        plan_argument_fills: PlanArgumentFills | None = None,
    ):
        """Run ``function`` with ``args`` bound to its parameters.

        ``plan_argument_fills`` gives the fills the fill analysis expects for
        each plan's arguments; tensors are given those fills before the plan runs.
        """
        if plan_argument_fills is None:
            plan_argument_fills = {}
        bindings = self._bind_arguments(function, args)

        # Eager Finch operations such as ``full`` and ``arange`` call
        # ``finch.compute`` without an explicit scheduler.  Make the
        # GLAM scheduler the thread-local Finch default for the whole
        # evaluation so those paths use the same backend as opaque logic plans.
        def eager_scheduler(plan):
            return self.scheduler(plan, {})

        with with_default_scheduler(eager_scheduler):
            result = self._evaluate_body(function.body, bindings, plan_argument_fills)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values

    def __call__(
        self,
        function: Function,
        *args: Any,
        plan_argument_fills: PlanArgumentFills | None = None,
    ):
        return self.run(function, *args, plan_argument_fills=plan_argument_fills)
