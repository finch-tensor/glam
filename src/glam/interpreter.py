"""Interpreter for lowered GLAM programs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import finch
from finch.algebra import DynamicFill, StaticFill, Tensor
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


class GlamInterpreter:
    """Evaluate lowered GLAM control flow and opaque Finch Logic plans."""

    def __init__(
        self,
        function: Function,
        *args: Any,
        scheduler: Callable[..., tuple[Tensor, ...]] = COMPILE_GLAM,
    ):
        self.function = function
        self.scheduler = scheduler
        self.bindings: dict[Alias, Tensor] = {}
        if args:
            self._bind_arguments(args)

    def _bind_arguments(self, args: tuple[Any, ...]) -> None:
        if len(args) != len(self.function.args):
            raise TypeError(
                f"{self.function.name.val} expects {len(self.function.args)} arguments, "
                f"got {len(args)}"
            )
        if any(not isinstance(value, Tensor) for value in args):
            raise TypeError("GlamInterpreter arguments must be Finch tensors")
        self.bindings = dict(zip(self.function.args, args, strict=True))

    def _scalar(self, expression: Access) -> Any:
        if not isinstance(expression, Access) or expression.idxs:
            raise NotImplementedError("Control-flow conditions must be scalar accesses")
        try:
            value = self.bindings[expression.tns]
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

    def _evaluate_plan(self, opaque_plan: OpaqueFinchLogicPlan) -> None:
        logic_bindings = {
            LogicAlias(alias.name): value for alias, value in self.bindings.items()
        }
        results = self.scheduler(opaque_plan.plan, logic_bindings)
        produced = self._produces(opaque_plan.plan)
        output_fills = dict(get_metadata(opaque_plan, FILL, ()))
        results = tuple(
            self._apply_output_fill(value, output_fills.get(alias.name))
            for alias, value in zip(produced, results, strict=True)
        )
        self.bindings.update(
            (Alias(alias.name), value) for alias, value in zip(produced, results, strict=True)
        )

    @staticmethod
    def _apply_output_fill(value: Tensor, output_fill):
        if output_fill is None or value.ftype.fill_value == output_fill:
            return value
        if isinstance(output_fill, StaticFill):
            return value.with_fill(output_fill)
        if isinstance(output_fill, DynamicFill) and value.shape == ():
            # TODO: Generalize this handoff to preserve the storage format of
            # non-scalar JuliaOwnedTensor outputs while changing their fill.
            return finch.Scalar(value.item())
        return value

    def _eager_argument(self, expression) -> Any:
        match expression:
            case Literal(value):
                return value
            case Access(tensor, ()):
                return self._scalar(Access(tensor, ()))
            case Access(tensor, _):
                return self.bindings[tensor]
            case _:
                raise ValueError(
                    "Eager-operation arguments must be literals or tensor accesses"
                )

    def _evaluate_eager_einsum(self, einsum: Einsum) -> None:
        if einsum.op.val is not finch.ffuncs.overwrite or not (
            isinstance(einsum.arg, Call) and isinstance(einsum.arg.op.val, EagerOnlyOp)
        ):
            raise ValueError("Expected an eager-only overwrite assignment")

        arguments = tuple(self._eager_argument(argument) for argument in einsum.arg.args)
        result = einsum.arg.op.val.evaluate(arguments)

        static_fill = get_metadata(einsum, FILL)
        if static_fill is not None:
            result = result.with_fill(static_fill)

        if result.ndim != len(einsum.idxs):
            raise ValueError(
                f"{einsum.arg.op.val} produces {result.ndim} dimensions, "
                f"but {einsum.tns.name} has {len(einsum.idxs)} indices"
            )
        self.bindings[einsum.tns] = result

    def _evaluate_body(self, body: Body) -> _Return | _Break | _Continue | None:
        for statement in body.bodies:
            result = self._evaluate_statement(statement)
            if result is not None:
                return result
        return None

    def _evaluate_statement(self, statement: Node) -> _Return | _Break | _Continue | None:
        match statement:
            case Body():
                return self._evaluate_body(statement)
            case Einsum():
                self._evaluate_eager_einsum(statement)
            case OpaqueFinchLogicPlan():
                self._evaluate_plan(statement)
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._scalar(condition) else else_bodies
                return self._evaluate_body(Body(branch))
            case While(condition, bodies):
                while self._scalar(condition):
                    result = self._evaluate_body(Body(bodies))
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case ForLoop(_, iterable, bodies):
                for _ in range(int(self._scalar(iterable))):
                    result = self._evaluate_body(Body(bodies))
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case Return(args):
                try:
                    return _Return(tuple(self.bindings[alias] for alias in args))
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

    def run(self, *args: Any):
        """Run the function, optionally replacing the constructor arguments."""
        if args:
            self._bind_arguments(args)
        elif self.function.args and not self.bindings:
            raise TypeError(f"{self.function.name.val} requires arguments")

        result = self._evaluate_body(self.function.body)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{self.function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values

    def __call__(self, *args: Any):
        return self.run(*args)
