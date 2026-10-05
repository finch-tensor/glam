"""Interpreter for Logic IR programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import finch
from finch.algebra import AbstractFill, DynamicFill, Tensor, is_dynamic
from finch.autoschedule import with_default_scheduler
from finch.compile_jl.compiler import FinchJLKernel
from finch.compile_jl.interop import jl_tensor_to_python
from finch.compile_jl.runtime import JuliaOwnedTensor

from .backend.scheduler import COMPILE_GLAM
from .ir.logic_nodes import (
    Alias,
    Break,
    Continue,
    ForLoop,
    Function,
    IfElse,
    Literal,
    LogicNode,
    MapJoin,
    Plan,
    Produces,
    Query,
    Return,
    Table,
    While,
)
from .ir.glam_op import EagerOnlyOp


@dataclass
class _Return:
    values: tuple[Tensor, ...]


class _Break:
    pass


class _Continue:
    pass


# Fills expected for each plan's arguments, keyed by ``id(plan)``.
PlanArgumentFills = dict[int, dict[Alias, AbstractFill]]
# Fills to give the outputs a plan defines, keyed by ``id(plan)``.
PlanOutputFills = dict[int, dict[Alias, AbstractFill]]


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
    """Evaluate Logic IR control flow, eager queries, and Finch Logic plans."""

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
    def _produces(plan: Plan) -> tuple[Alias, ...]:
        produces = [statement for statement in plan.bodies if isinstance(statement, Produces)]
        if len(produces) != 1:
            raise ValueError("Finch Logic plans must contain exactly one Produces")
        return produces[0].args

    @staticmethod
    def _output_destinations(
        plan: Plan,
        produced: tuple[Alias, ...],
        bindings: dict[Alias, Tensor],
        output_fills: dict[Alias, AbstractFill],
    ) -> dict[Alias, Tensor]:
        """Allocate destination tensors for plan outputs that are not yet bound."""
        unbound = [
            alias
            for alias in produced
            if alias not in bindings and alias in output_fills
        ]
        if not unbound:
            return {}
        shapes = plan.infer_shape(
            {alias: value.shape for alias, value in bindings.items()}
        )
        # Give Finch Logic a destination tensor for each newly defined
        # output. This makes the analyzed fill an input to scheduling,
        # rather than repairing the scheduler's result afterwards.
        return {
            alias: finch.full(
                shapes.get(alias, ()), output_fills[alias].value
            ).with_fill(output_fills[alias])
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
        plan: Plan,
        bindings: dict[Alias, Tensor],
        plan_argument_fills: PlanArgumentFills,
        plan_output_fills: PlanOutputFills,
    ) -> None:
        plan_id = id(plan)
        for alias, fill in plan_argument_fills.get(plan_id, {}).items():
            bindings[alias] = self._with_expected_fill(bindings[alias], fill)
        output_fills = plan_output_fills.get(plan_id, {})
        cached = self.finch_jl_kernel_cache.get(plan_id)
        if cached is not None:
            arguments = bindings
            if any(alias not in bindings for alias in cached.arg_aliases):
                # The first evaluation of a plan in a call has not yet bound
                # the outputs it defines.
                arguments = bindings | self._output_destinations(
                    plan, cached.produced_aliases, bindings, output_fills
                )
            results = cached.kernel(
                *(arguments[alias] for alias in cached.arg_aliases),
                *(None,) * cached.scratch_count,
            )
            bindings.update(zip(cached.produced_aliases, results, strict=True))
            return

        produced = self._produces(plan)
        arguments = bindings | self._output_destinations(
            plan, produced, bindings, output_fills
        )
        results, kernel, kernel_arguments, _ = self.scheduler.run_with_kernel(
            plan, dict(arguments)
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
            case Table(Alias(), ()):
                return self._scalar(expression, bindings)
            case Table(Alias() as tensor, _):
                return bindings[tensor]
            case _:
                raise ValueError(
                    "Eager-operation arguments must be literals or tables"
                )

    def _evaluate_eager_query(
        self, query: Query, bindings: dict[Alias, Tensor]
    ) -> None:
        match query:
            case Query(
                Table(Alias() as alias, idxs),
                MapJoin(Literal(EagerOnlyOp() as op), args),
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
        plan_argument_fills: PlanArgumentFills,
        plan_output_fills: PlanOutputFills,
    ) -> _Return | _Break | _Continue | None:
        for statement in bodies:
            result = self._evaluate_statement(
                statement, bindings, plan_argument_fills, plan_output_fills
            )
            if result is not None:
                return result
        return None

    def _evaluate_statement(
        self,
        statement: LogicNode,
        bindings: dict[Alias, Tensor],
        plan_argument_fills: PlanArgumentFills,
        plan_output_fills: PlanOutputFills,
    ) -> _Return | _Break | _Continue | None:
        fills = (plan_argument_fills, plan_output_fills)
        match statement:
            case Query():
                self._evaluate_eager_query(statement, bindings)
            case Plan():
                self._evaluate_plan(statement, bindings, *fills)
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._scalar(condition, bindings) else else_bodies
                return self._evaluate_bodies(branch, bindings, *fills)
            case While(condition, bodies):
                while self._scalar(condition, bindings):
                    result = self._evaluate_bodies(bodies, bindings, *fills)
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case ForLoop(_, iterable, bodies):
                for _ in range(int(self._scalar(iterable, bindings))):
                    result = self._evaluate_bodies(bodies, bindings, *fills)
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
        plan_output_fills: PlanOutputFills | None = None,
    ):
        """Run ``function`` with ``args`` bound to its parameters.

        ``plan_argument_fills`` gives the fills the fill analysis expects for
        each plan's arguments; tensors are given those fills before the plan runs.
        ``plan_output_fills`` gives the fills of outputs a plan defines; those
        outputs are allocated with that fill before the plan is scheduled.
        """
        if plan_argument_fills is None:
            plan_argument_fills = {}
        if plan_output_fills is None:
            plan_output_fills = {}
        bindings = self._bind_arguments(function, args)

        # Eager Finch operations such as ``full`` and ``arange`` call
        # ``finch.compute`` without an explicit scheduler.  Make the
        # GLAM scheduler the thread-local Finch default for the whole
        # evaluation so those paths use the same backend as Finch Logic plans.
        def eager_scheduler(plan):
            return self.scheduler(plan, {})

        with with_default_scheduler(eager_scheduler):
            result = self._evaluate_bodies(
                function.bodies, bindings, plan_argument_fills, plan_output_fills
            )
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values

    def __call__(
        self,
        function: Function,
        *args: Any,
        plan_argument_fills: PlanArgumentFills | None = None,
        plan_output_fills: PlanOutputFills | None = None,
    ):
        return self.run(
            function,
            *args,
            plan_argument_fills=plan_argument_fills,
            plan_output_fills=plan_output_fills,
        )
