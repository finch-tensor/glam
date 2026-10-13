"""Interpreter for Glam Assembly programs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch.algebra import Tensor
from finch.compile_jl.interop import _as_julia_scalar, tensor_to_jl
from finch.compile_jl.julia import jl
from finch.compile_jl.runtime import DefaultFinchJLRuntime, JuliaOwnedTensor

from .backend.runtime import JL_RUNTIME
from .ir.assembly_nodes import (
    AssemblyNode,
    Break,
    Continue,
    Function,
    IfElse,
    IndexAssign,
    Initialize,
    OpaqueFinchKernel,
    Return,
    Scalar,
    While,
)
from .ir.core_nodes import Alias, Index, Literal, Size

# Set every stored value of a Finch tensor to v.
jl.seval(
    """
    function glam_fill_values!(tns, v)
        lvl = tns.lvl
        while !(lvl isa Finch.ElementLevel)
            lvl = lvl.lvl
        end
        fill!(lvl.val, v)
        return tns
    end
    """
)


@dataclass
class _Return:
    values: tuple[Tensor, ...]


class _Break:
    pass


class _Continue:
    pass


class GlamInterpreter:
    """Evaluate Glam Assembly: control flow, initializations, index
    assignments, and compiled kernels."""

    def __init__(self, runtime: DefaultFinchJLRuntime = JL_RUNTIME):
        # The runtime initialized tensors are released to.
        self.runtime = runtime

    @staticmethod
    def _value(scalar: Scalar, bindings: dict[Alias, Tensor]) -> Any:
        """Value of a literal, a size, or a scalar alias."""
        match scalar:
            case Literal(value):
                return value
            case Size(tns, Literal(axis)):
                if tns not in bindings:
                    raise ValueError(f"{tns.name} must be bound to take its size")
                return bindings[tns].shape[axis]
            case Alias(name):
                if scalar not in bindings:
                    raise ValueError(f"{name} must be a bound scalar")
                return bindings[scalar].item()

    def _initialize(self, node: Initialize, bindings: dict[Alias, Tensor]) -> None:
        shape = tuple(int(self._value(arg, bindings)) for arg in node.args)
        raw = tensor_to_jl(node.ftype.construct(shape))
        jl.glam_fill_values_b(raw, _as_julia_scalar(node.ftype.fill_value.value))
        bindings[node.tns] = JuliaOwnedTensor(
            node.ftype, shape, self.runtime.release, raw, False
        )

    def _index_assign(self, node: IndexAssign, bindings: dict[Alias, Tensor]) -> None:
        idxs = tuple(int(self._value(idx, bindings)) for idx in node.idxs)
        val = self._value(node.val, bindings)
        tensor = bindings[node.tns]
        if not isinstance(tensor, JuliaOwnedTensor):
            # Update a copy, as the runtime caches the translations of tensors.
            tensor = JuliaOwnedTensor(
                tensor.ftype, tuple(tensor.shape), lambda _: None,
                tensor_to_jl(tensor), False,
            )
            bindings[node.tns] = tensor
        # Julia indices start at 1.
        jl.setindex_b(
            tensor.raw_julia_obj,
            _as_julia_scalar(val),
            *(idx + 1 for idx in idxs),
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

    def _evaluate_kernel(
        self, compiled: OpaqueFinchKernel, bindings: dict[Alias, Tensor]
    ) -> None:
        # Aliases the block defines before reading keep no value from earlier
        # bindings, so they are leased fresh storage instead.
        bound = {
            alias: bindings[alias] for alias in compiled.live_args if alias in bindings
        }
        bound |= self._materialize_unallocated_tensors(compiled, bound)
        results = compiled.kernel(*(bound[alias] for alias in compiled.arguments))
        bindings.update(zip(compiled.produced, results, strict=True))

    def _evaluate(
        self, node: AssemblyNode, bindings: dict[Alias, Tensor]
    ) -> _Return | _Break | _Continue | None:
        """Evaluate the program, there are three signals returned during the
        evaluation: Return, Break and Continue.

        A signal stops evaluation of the statements after it, and is passed up
        through the ast until a node acts on it. Control flows act on break and
        continue while all nodes react to Return by returning the result back.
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
            case IndexAssign():
                self._index_assign(node, bindings)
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
    def validate_inputs(function: Function, *args: Any) -> None:
        if len(args) != len(function.args):
            raise TypeError(
                f"{function.name.val} expects {len(function.args)} arguments, "
                f"got {len(args)}"
            )
        if any(not isinstance(value, Tensor) for value in args):
            raise TypeError("GlamInterpreter arguments must be Finch tensors")

    def __call__(self, function: Function, *args: Any):
        bindings = dict(zip(function.args, args, strict=True))
        result = self._evaluate(function, bindings)
        if not isinstance(result, _Return):
            raise RuntimeError(f"{function.name.val} completed without returning")
        return result.values[0] if len(result.values) == 1 else result.values
