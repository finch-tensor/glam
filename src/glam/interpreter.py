"""Interpreter for Logic IR programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch.algebra import Tensor
from finch.compile_jl.runtime import DefaultFinchJLRuntime, JuliaOwnedTensor

from .backend.runtime import JL_RUNTIME
from .compile.kernels import CompiledPlan, CompiledProgram, PlanKernels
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
    plan_arguments,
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

    def __init__(self, runtime: DefaultFinchJLRuntime = JL_RUNTIME):
        # The runtime eager results are released to.
        self.runtime = runtime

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

        # Aliases the plan defines before reading keep no value from earlier
        # bindings, so they are leased fresh storage instead.
        reads = set(plan_arguments(plan))
        bound = {
            alias: bindings[alias]
            for alias in compiled.arguments
            if alias in reads and alias in bindings
        }
        bound |= self._materialize_unallocated_tensors(compiled, bound)
        results = compiled.kernel(*(bound[alias] for alias in compiled.arguments))
        bindings.update(zip(compiled.produced, results, strict=True))

    def _evaluate(
        self,
        node: LogicNode,
        bindings: dict[Alias, Tensor],
        compiled_program: CompiledProgram,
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
                    result = self._evaluate(statement, bindings, compiled_program)
                    if result is not None:
                        return result
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._value(condition, bindings) else else_bodies
                for statement in branch:
                    result = self._evaluate(statement, bindings, compiled_program)
                    if result is not None:
                        return result
            case While(condition, bodies):
                while self._value(condition, bindings):
                    result = None
                    for statement in bodies:
                        result = self._evaluate(statement, bindings, compiled_program)
                        if result is not None:
                            break
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case EagerQuery(Table(alias, _), Literal(op), args):
                arguments = tuple(self._value(argument, bindings) for argument in args)
                eager_plan = compiled_program.eager_kernels[id(node)]
                bindings[alias] = op.evaluate(
                    arguments, eager_plan.expected_fill, self.runtime
                )
            case Plan():
                self._evaluate_plan(node, bindings, compiled_program.plan_kernels)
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

    def __call__(self, compiled: CompiledProgram, *args: Any):
        function = compiled.program
        bindings = dict(zip(function.args, args, strict=True))
        result = self._evaluate(function, bindings, compiled)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values
