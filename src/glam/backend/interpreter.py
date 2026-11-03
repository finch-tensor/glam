"""Interpreter for Glam Assembly programs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from finch.algebra import Tensor
from finch.compile_jl.interop import tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import DefaultFinchJLRuntime, JuliaOwnedTensor

from .runtime import JL_RUNTIME, call_custom_kernel
from ..ir.assembly_nodes import (
    AssemblyNode,
    Break,
    CustomConstructor,
    Function,
    IfElse,
    Initialize,
    OpaqueFinchKernel,
    Return,
    Scalar,
    While,
)
from ..ir.core_nodes import Alias, Index, Literal
from ..ir.formats import scalar


@dataclass
class _Return:
    values: tuple[Tensor, ...]


class _Break:
    pass


class GlamInterpreter:
    """Evaluate Glam Assembly: control flow, initializations, and compiled
    kernels."""

    def __init__(self, runtime: DefaultFinchJLRuntime = JL_RUNTIME):
        # The runtime initialized tensors are released to.
        self.runtime = runtime
        # The transposes provided for the current call, keyed by the id of
        # the tensor they transpose and the perm of its axes, and the tensors
        # they hold, which keep their ids from being reused.
        self.transposes: dict[tuple[int, tuple[int, ...]], Tensor] = {}
        self.provided: dict[int, Tensor] = {}

    @staticmethod
    def _value(scalar: Scalar, bindings: dict[Alias, Tensor]) -> Any:
        """Value of a literal or a scalar alias."""
        match scalar:
            case Literal(value):
                return value
            case Alias(name):
                if scalar not in bindings:
                    raise ValueError(f"{name} must be a bound scalar")
                return bindings[scalar].item()

    def _initialize(self, node: Initialize, bindings: dict[Alias, Tensor]) -> None:
        shape = tuple(int(self._value(arg, bindings)) for arg in node.args)
        raw = tensor_to_jl(node.ftype.construct(shape))
        bindings[node.tns] = JuliaOwnedTensor(
            node.ftype, shape, self.runtime.release, raw, False
        )

    def _custom_constructor(
        self, node: CustomConstructor, bindings: dict[Alias, Tensor]
    ) -> None:
        if node.name == "glam_has_transpose":
            (source,) = node.args
            found = (id(bindings[source]), node.perm) in self.transposes
            bindings[node.tns] = scalar(found, False)
            return
        if node.name == "glam_transpose":
            (source,) = node.args
            # The caller owns it, so it is bound as is and never released.
            bindings[node.tns] = self.transposes[id(bindings[source]), node.perm]
            return
        args = [tensor_to_jl(bindings[arg]) for arg in node.args]
        raw = call_custom_kernel(node.name, *args, *node.perm)
        # Python modes count from the last Julia axis.
        shape = tuple(int(dim) for dim in reversed(jl.size(raw)))
        bindings[node.tns] = JuliaOwnedTensor(
            node.ftype, shape, self.runtime.release, raw, False
        )

    @staticmethod
    def _materialize_unallocated_tensors(
        compiled: OpaqueFinchKernel, bound: dict[Alias, Tensor]
    ) -> dict[Alias, JuliaOwnedTensor]:
        """Lease Julia storage for the kernel arguments missing from ``bound``.

        These are aliases the block defines before reading them, so the kernel
        overwrites their storage. Their shapes come from the ``bound`` tensors.
        """
        shapes: dict[Index | None, int] = {}
        for alias, tensor in bound.items():
            for idx, dim in zip(compiled.shape_vars[alias], tensor.shape, strict=True):
                if idx is not None:
                    shapes[idx] = int(dim)
        swaps = dict(compiled.pre_buffer_swap)
        runtime = compiled.kernel.runtime
        tensors = {}
        for position, (alias, ftype) in enumerate(compiled.arguments.items()):
            if alias in bound:
                continue
            if alias in swaps:
                # The storage swapped with that of the source takes its shape.
                shape = tuple(int(dim) for dim in bound[swaps[alias]].shape)
            else:
                shape = tuple(
                    shapes.get(idx, 1) for idx in compiled.shape_vars[alias]
                )
            pin_fill = position in compiled.kernel.dynamic_args
            lease = runtime.free_pool.acquire(ftype, shape, pin_fill)
            tensors[alias] = JuliaOwnedTensor(
                ftype, lease.key.shape, runtime.release, lease.raw, pin_fill, lease
            )
        return tensors

    def _evaluate_kernel(
        self, compiled: OpaqueFinchKernel, bindings: dict[Alias, Tensor]
    ) -> None:
        # Aliases the block defines before reading keep no value from earlier
        # bindings, so they are leased fresh storage instead.
        bound = {
            alias: bindings[alias] for alias in compiled.live_args if alias in bindings
        }
        for dst, src in compiled.pre_buffer_swap:
            if src not in compiled.arguments:
                # The kernel no longer takes src, so dst takes its tensor.
                bound[dst] = bound.pop(src)
        bound |= self._materialize_unallocated_tensors(compiled, bound)
        for dst, src in compiled.pre_buffer_swap:
            if src in compiled.arguments:
                bound[dst], bound[src] = bound[src], bound[dst]
                bindings[src] = bound[src]
        results = compiled.kernel(*(bound[alias] for alias in compiled.arguments))
        for alias, result in zip(compiled.produced, results, strict=True):
            if id(bindings.get(alias)) in self.provided:
                self._follow(bindings[alias], result)
        bindings.update(zip(compiled.produced, results, strict=True))

    def _follow(self, old: Tensor, new: Tensor) -> None:
        """Make the transposes provided for or by old, which a kernel returned
        as new, those of new. A Julia kernel returns the tensors it is passed,
        which keep their identity, but here each result is a new wrapper."""
        self.transposes = {
            (id(new) if source == id(old) else source, perm): (
                new if target is old else target
            )
            for (source, perm), target in self.transposes.items()
        }
        self.provided[id(new)] = new

    def _evaluate(
        self, node: AssemblyNode, bindings: dict[Alias, Tensor]
    ) -> _Return | _Break | None:
        """Evaluate the program, there are two signals returned during the
        evaluation: Return and Break.

        A signal stops evaluation of the statements after it, and is passed up
        through the ast until a node acts on it. Loops act on break while all
        nodes react to Return by returning the result back.
        """
        match node:
            case Function(_, _, bodies):
                for body in bodies:
                    result = self._evaluate(body, bindings)
                    if result is not None:
                        return result
            case IfElse(condition, if_bodies, else_bodies):
                branch = if_bodies if self._value(condition, bindings) else else_bodies
                for body in branch:
                    result = self._evaluate(body, bindings)
                    if result is not None:
                        return result
            case While(condition, bodies):
                while self._value(condition, bindings):
                    result = None
                    for body in bodies:
                        result = self._evaluate(body, bindings)
                        if result is not None:
                            break
                    if isinstance(result, _Return):
                        return result
                    if isinstance(result, _Break):
                        break
            case OpaqueFinchKernel():
                self._evaluate_kernel(node, bindings)
            case Initialize():
                self._initialize(node, bindings)
            case CustomConstructor():
                self._custom_constructor(node, bindings)
            case Return(args):
                for alias in args:
                    if alias not in bindings:
                        raise NameError(f"Unbound return value {alias.name}")
                return _Return(tuple(bindings[alias] for alias in args))
            case Break():
                return _Break()
            case _:
                raise NotImplementedError(
                    f"GlamInterpreter cannot evaluate {type(node).__name__}"
                )
        return None

    @staticmethod
    def validate_inputs(function: Function, *args: Any) -> None:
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
        transposes: Sequence[tuple[Tensor, tuple[int, ...], Tensor]] = (),
    ):
        """Run function on args. transposes holds the (source, perm, target)
        triples of the transposes provided, which a transpose of source by
        perm returns."""
        bindings = dict(zip(function.args, args, strict=True))
        self.transposes = {
            (id(source), tuple(perm)): target for source, perm, target in transposes
        }
        self.provided = {
            id(tensor): tensor
            for source, _, target in transposes
            for tensor in (source, target)
        }
        result = self._evaluate(function, bindings)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values
