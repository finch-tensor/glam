"""Interpreter for lowered GLAM programs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import finch
from finch.algebra import Tensor
from finch.autoschedule import with_default_scheduler
from finch.compile_jl.compiler import FinchJLKernel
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
from .backend.scheduler import COMPILE_GLAM, GlamScheduler
from .ir.metadata import FILL, get_metadata
from .ir.op import EagerOnlyOp


@dataclass
class _Return:
    values: tuple[Tensor, ...]


class _Break:
    pass


class _Continue:
    pass


@dataclass
class _CachedFinchJLInvocation:
    """Binding layout needed to invoke a cached Finch Julia kernel."""

    arguments: list[Tensor]
    public_aliases: tuple[Alias, ...]
    produced: tuple[Alias, ...]


class GlamInterpreter:
    """Evaluate lowered GLAM control flow and opaque Finch Logic plans."""

    def __init__(
        self,
        scheduler: Callable[..., tuple[Tensor, ...]] = COMPILE_GLAM,
    ):
        self.scheduler = scheduler
        self.finch_jl_kernel_cache: dict[int, FinchJLKernel] = {}
        self._finch_jl_invocation_cache: dict[int, _CachedFinchJLInvocation] = {}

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
        # A FinchJLKernel is specialized to the ftypes used when it was
        # scheduled. Rebinding may replace them with incompatible tensors.
        self.finch_jl_kernel_cache.clear()
        self._finch_jl_invocation_cache.clear()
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

    def _evaluate_plan(
        self, opaque_plan: OpaqueFinchLogicPlan, bindings: dict[Alias, Tensor]
    ) -> None:
        plan_id = id(opaque_plan.plan)
        kernel = self.finch_jl_kernel_cache.get(plan_id)
        invocation = self._finch_jl_invocation_cache.get(plan_id)
        if kernel is not None and invocation is not None:
            # A plan can be reached from different control-flow paths. Recompile
            # if that changes the bindings that determined its kernel signature.
            if tuple(bindings) == invocation.public_aliases:
                invocation.arguments[: len(invocation.public_aliases)] = (
                    bindings[alias] for alias in invocation.public_aliases
                )
                results = kernel(*invocation.arguments)
                bindings.update(
                    zip(invocation.produced, results, strict=True)
                )
                return
            self.finch_jl_kernel_cache.pop(plan_id)
            self._finch_jl_invocation_cache.pop(plan_id)

        logic_bindings = {
            LogicAlias(alias.name): value for alias, value in bindings.items()
        }
        produced = self._produces(opaque_plan.plan)
        output_fills = dict(get_metadata(opaque_plan, FILL, ()))
        shapes = opaque_plan.plan.infer_shape(
            {alias: value.shape for alias, value in logic_bindings.items()}
        )
        for alias in produced:
            if alias in logic_bindings or alias.name not in output_fills:
                continue
            # Give Finch Logic a destination tensor for each newly defined
            # output. This makes the analyzed fill an input to scheduling,
            # rather than repairing the scheduler's result afterwards.
            fill = output_fills[alias.name]
            logic_bindings[alias] = finch.full(
                shapes.get(alias, ()), fill.value
            ).with_fill(fill)

        if isinstance(self.scheduler, GlamScheduler):
            (
                results,
                kernel,
                kernel_arguments,
                public_argument_count,
            ) = self.scheduler.run_with_kernel(opaque_plan.plan, logic_bindings)
            self.finch_jl_kernel_cache[plan_id] = kernel
            public_aliases = tuple(Alias(alias.name) for alias in logic_bindings)
            self._finch_jl_invocation_cache[plan_id] = _CachedFinchJLInvocation(
                list(kernel_arguments),
                public_aliases[:public_argument_count],
                tuple(Alias(alias.name) for alias in produced),
            )
        else:
            results = self.scheduler(opaque_plan.plan, logic_bindings)
        bindings.update(
            (Alias(alias.name), value) for alias, value in zip(produced, results, strict=True)
        )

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
        self, body: Body, bindings: dict[Alias, Tensor]
    ) -> _Return | _Break | _Continue | None:
        for statement in body.bodies:
            result = self._evaluate_statement(statement, bindings)
            if result is not None:
                return result
        return None

    def _evaluate_statement(
        self, statement: Node, bindings: dict[Alias, Tensor]
    ) -> _Return | _Break | _Continue | None:
        match statement:
            case Body():
                return self._evaluate_body(statement, bindings)
            case Einsum():
                self._evaluate_eager_einsum(statement, bindings)
            case OpaqueFinchLogicPlan():
                self._evaluate_plan(statement, bindings)
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._scalar(condition, bindings) else else_bodies
                return self._evaluate_body(Body(branch), bindings)
            case While(condition, bodies):
                while self._scalar(condition, bindings):
                    result = self._evaluate_body(Body(bodies), bindings)
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case ForLoop(_, iterable, bodies):
                for _ in range(int(self._scalar(iterable, bindings))):
                    result = self._evaluate_body(Body(bodies), bindings)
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

    def run(self, function: Function, *args: Any):
        """Run ``function`` with ``args`` bound to its parameters."""
        bindings = self._bind_arguments(function, args)

        # Eager Finch operations such as ``full`` and ``arange`` call
        # ``finch.compute`` without an explicit scheduler.  Make the
        # interpreter's scheduler the thread-local Finch default for the whole
        # evaluation so those paths use the same backend as opaque logic plans.
        def eager_scheduler(plan):
            return self.scheduler(plan, {})

        with with_default_scheduler(eager_scheduler):
            result = self._evaluate_body(function.body, bindings)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values

    def __call__(self, function: Function, *args: Any):
        return self.run(function, *args)
