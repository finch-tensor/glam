"""What a Logic IR program is compiled to, for the interpreter to run."""

from __future__ import annotations

from dataclasses import dataclass

from finch.algebra import AbstractFill
from finch.algebra.tensor import TensorFType
from finch.compile_jl.compiler import FinchJLKernel
from finch.finch_logic import Alias, Field

from ..ir import logic_nodes as lgc


# The kernel each plan is compiled to, keyed by ``id(plan)``.
PlanKernels = dict[int, "CompiledPlan"]

# The metadata each eager query is evaluated with, keyed by ``id(eager_query)``.
EagerKernels = dict[int, "EagerPlan"]


@dataclass
class CompiledPlan:
    """A plan compiled to a Finch Julia kernel.

    The kernel takes one tensor for each alias in ``arguments``, in order, and
    returns the tensors of ``produced``. The kernel overwrites the aliases the
    plan defines before reading them, so those may be passed any storage of
    the right shape.
    """

    kernel: FinchJLKernel
    arguments: dict[Alias, TensorFType]
    produced: tuple[Alias, ...]
    shape_vars: dict[Alias, tuple[Field | None, ...]]


@dataclass
class EagerPlan:
    """What the interpreter needs to evaluate an eager query."""

    # The fill that fill analysis expects the result to have.
    expected_fill: AbstractFill


@dataclass
class CompiledProgram:
    program: lgc.Function
    plan_kernels: PlanKernels
    eager_kernels: EagerKernels
