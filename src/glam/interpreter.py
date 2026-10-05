"""Interpreter for Logic IR programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch.algebra import AbstractFill, DynamicFill, Tensor, is_dynamic
from finch.autoschedule import set_default_scheduler
from finch.compile_jl.interop import jl_tensor_to_python
from finch.compile_jl.runtime import JuliaOwnedTensor

from .backend.scheduler import COMPILE_EAGER
from .compile.jl_lowerer import CompiledPlan, PlanKernels
from .ir.logic_nodes import (
    Alias,
    Break,
    Continue,
    EagerQuery,
    Field,
    Function,
    IfElse,
    Literal,
    LogicNode,
    Plan,
    Return,
    Table,
    While,
)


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

    @staticmethod
    def _value(expression: Table | Literal, bindings: dict[Alias, Tensor]) -> Any:
        """Value of a literal or a scalar table."""
        match expression:
            case Literal(value):
                return value
            case Table(Alias() as alias, idxs):
                if idxs or alias not in bindings:
                    raise ValueError(f"{alias.name} must be a bound scalar table")
                return bindings[alias].item()
            case _:
                raise ValueError(
                    f"Expected a literal or table, got {type(expression).__name__}"
                )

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

    @staticmethod
    def _materialize_unallocated_tensors(
        compiled: CompiledPlan, bound: dict[Alias, Tensor]
    ) -> dict[Alias, JuliaOwnedTensor]:
        """Lease Julia storage for the kernel arguments missing from ``bound``.

        These are aliases the plan defines before reading them, so the kernel
        overwrites their storage. Their shapes come from the ``bound`` tensors.
        """
        shapes: dict[Field | None, int] = {}
        for alias, tensor in bound.items():
            for idx, dim in zip(compiled.shape_vars[alias], tensor.shape, strict=True):
                if idx is not None:
                    shapes[idx] = int(dim)
        runtime = compiled.kernel.runtime
        tensors = {}
        for position, (alias, ftype) in enumerate(compiled.arguments.items()):
            if alias in bound:
                continue
            shape = tuple(shapes.get(idx, 1) for idx in compiled.shape_vars[alias])
            pin_fill = position in compiled.kernel.dynamic_args
            lease = runtime.free_pool.acquire(ftype, shape, pin_fill)
            tensors[alias] = JuliaOwnedTensor(
                ftype, lease.key.shape, runtime.release, lease.raw, pin_fill, lease
            )
        return tensors

    def _evaluate_plan(
        self,
        plan: Plan,
        bindings: dict[Alias, Tensor],
        plan_kernels: PlanKernels,
    ) -> None:
        compiled = plan_kernels[id(plan)]

        # TODO: fill analysis currently does not reconcile
        # mismatches in fill as the program progresses so we have to do this
        # here. But we should eventually try to get rid of having to do this.
        bound = {
            alias: self._with_fill(bindings[alias], ftype.fill_value)
            for alias, ftype in compiled.arguments.items()
            if alias in bindings
        }
        bindings.update(bound)
        bound |= self._materialize_unallocated_tensors(compiled, bound)
        results = compiled.kernel(*(bound[alias] for alias in compiled.arguments))
        bindings.update(zip(compiled.produced, results, strict=True))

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
                branch = if_bodies if self._value(condition, bindings) else else_bodies
                for statement in branch:
                    result = self._evaluate(statement, bindings, plan_kernels)
                    if result is not None:
                        return result
            case While(condition, bodies):
                while self._value(condition, bindings):
                    result = None
                    for statement in bodies:
                        result = self._evaluate(statement, bindings, plan_kernels)
                        if result is not None:
                            break
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case EagerQuery(Table(alias, _), Literal(op), args):
                arguments = tuple(self._value(argument, bindings) for argument in args)
                bindings[alias] = op.evaluate(arguments)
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
        bindings = dict(zip(function.args, args, strict=True))
        result = self._evaluate(function, bindings, plan_kernels)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values
