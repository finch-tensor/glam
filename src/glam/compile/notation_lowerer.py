"""Lower the kernel blocks of a Glam IR program to Finch Notation and compile
them to Finch Julia kernels.

Each Einsum of a block becomes one loop nest. The blocks are expected to have
been rewritten by RemoveReadWriteOverlapPass, so no statement reads the tensor
it writes. The tensors a block defines are given dense formats, and each
Einsum is lowered to a loop nest whose loop order keeps reads concordant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import TensorFType, ffuncs, is_dynamic
from finch.autoschedule.loop_orderer import CycleInFields, toposort
from finch.compile.lower import make_extent
from finch.compile_jl import FinchJLCompiler
from finch.finch_assembly import AssemblyKernelFType
from finch.symbolic import gensym

from ..backend.runtime import JL_RUNTIME
from ..ir.assembly_nodes import OpaqueFinchKernel
from ..ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Function,
    Index,
    InplaceEinsum,
    Literal,
)
from ..ir.einsum_properties import (
    block_arguments,
    expression_idxs,
    expression_reads,
    shape_vars,
)
from ..passes.cfg_builder import CoreCFGBuilder


@dataclass
class LoweredBlock:
    """A kernel block lowered to a Finch Notation module with a single main
    function.

    The function takes one tensor for each alias in arguments, in order, and
    returns the tensors of produced, which have the formats of
    produced_ftypes. Aliases that are not arguments of the original block are
    written before they are read.
    """

    module: ntn.Module
    arguments: dict[Alias, TensorFType]
    produced: tuple[Alias, ...]
    produced_ftypes: dict[Alias, TensorFType]
    shape_vars: dict[Alias, tuple[Index | None, ...]]


def _accesses(expression: Expression) -> list[Access]:
    match expression:
        case Access():
            return [expression]
        case Call(_, args):
            return [access for arg in args for access in _accesses(arg)]
        case _:
            return []


def _loop_order(statement: Einsum | InplaceEinsum) -> tuple[Index, ...]:
    """Order the loops so every read, and if possible the write, visits its
    indices in storage order."""
    idxs = (
        *statement.idxs,
        *(idx for idx in expression_idxs(statement.arg) if idx not in statement.idxs),
    )
    reads = [list(access.idxs) for access in _accesses(statement.arg)]
    singletons = [[idx] for idx in idxs]
    # Dense outputs may be written in any order, but reads which conflict are
    # left for Finch to handle.
    for chains in ([*reads, list(statement.idxs)], reads):
        try:
            return toposort([*chains, *singletons])
        except CycleInFields:
            continue
    return idxs


class BlockNotationLowerer:
    """Lower a kernel block to a Finch Notation module."""

    def __init__(self):
        self.ftypes: dict[Alias, TensorFType] = {}
        self.slots: dict[Alias, ntn.Slot] = {}
        self.shapes: dict[Alias, tuple[ntn.Variable, ...]] = {}
        # The mode each tensor is in: frozen tensors are read, and thawed
        # tensors are updated with an op.
        self.modes: dict[Alias, ntn.AccessMode] = {}

    def _freeze(self, alias: Alias) -> tuple[ntn.NotationStatement, ...]:
        match self.modes[alias]:
            case ntn.Update(op):
                self.modes[alias] = ntn.Read()
                return (ntn.Freeze(self.slots[alias], op),)
        return ()

    def _thaw(self, alias: Alias, op: ntn.Literal) -> tuple[ntn.NotationStatement, ...]:
        if self.modes[alias] == ntn.Update(op):
            return ()
        stmts = self._freeze(alias)
        self.modes[alias] = ntn.Update(op)
        return (*stmts, ntn.Thaw(self.slots[alias], op))

    def _declare(
        self, alias: Alias, init: ntn.Literal, op: ntn.Literal
    ) -> tuple[ntn.NotationStatement, ...]:
        stmts = self._freeze(alias)
        self.modes[alias] = ntn.Update(op)
        return (*stmts, ntn.Declare(self.slots[alias], init, op, ()))

    def _pointwise(
        self, ex: Expression, loops: dict[Index, ntn.Variable]
    ) -> ntn.NotationExpression:
        match ex:
            case Call(Literal(op), args):
                return ntn.Call(
                    ntn.Literal(op), tuple(self._pointwise(arg, loops) for arg in args)
                )
            case Access(alias, idxs):
                return ntn.Unwrap(
                    ntn.Access(
                        self.slots[alias], ntn.Read(), tuple(loops[idx] for idx in idxs)
                    )
                )
            case Literal(val):
                return ntn.Literal(val)
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(ex).__name__} to a pointwise expression"
                )

    def _loop_nest(
        self, statement: Einsum | InplaceEinsum, op: ntn.Literal
    ) -> ntn.NotationStatement:
        """Loops over the indices of statement that fold its arg into the
        tensor it writes with op."""
        # The extent of each index is measured from the first tensor accessed
        # with it, preferring the tensors read.
        dims: dict[Index, ntn.Variable] = {}
        lhs = Access(statement.tns, statement.idxs)
        for access in (*_accesses(statement.arg), lhs):
            for idx, dim in zip(access.idxs, self.shapes[access.tns], strict=True):
                dims.setdefault(idx, dim)
        order = _loop_order(statement)
        loops = {
            idx: ntn.Variable(gensym(idx.name), dims[idx].result_type) for idx in order
        }
        body: ntn.NotationStatement = ntn.Increment(
            ntn.Access(
                self.slots[statement.tns],
                ntn.Update(op),
                tuple(loops[idx] for idx in statement.idxs),
            ),
            self._pointwise(statement.arg, loops),
        )
        for idx in reversed(order):
            stop = dims[idx]
            extent = ntn.Call(
                ntn.Literal(make_extent), (ntn.Literal(stop.result_type(0)), stop)
            )
            body = ntn.Loop(loops[idx], extent, body)
        return body

    def _fill_literal(self, alias: Alias) -> ntn.Literal:
        fill = self.ftypes[alias].fill_value
        return ntn.Literal(fill if is_dynamic(fill) else fill.value)

    def _lower_statement(
        self, statement: Einsum | InplaceEinsum, init: Any
    ) -> tuple[ntn.NotationStatement, ...]:
        match statement:
            case Einsum(Literal(op), alias, _, _) if init is not None:
                op = ntn.Literal(op)
                prepare = self._declare(alias, ntn.Literal(init), op)
            case Einsum(_, alias, _, _):
                fill = self._fill_literal(alias)
                op = ntn.Literal(
                    ffuncs.overwrite
                    if is_dynamic(fill.val)
                    else ffuncs.init_write(fill.val)
                )
                prepare = self._declare(alias, fill, op)
            case InplaceEinsum(Literal(op), alias, _, _):
                op = ntn.Literal(op)
                prepare = self._thaw(alias, op)
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(statement).__name__} to Finch Notation"
                )
        freezes = tuple(
            stmt
            for read in expression_reads(statement.arg)
            for stmt in self._freeze(read)
        )
        return (*freezes, *prepare, self._loop_nest(statement, op))

    def __call__(
        self,
        block: tuple[Einsum | InplaceEinsum, ...],
        produces: tuple[Alias, ...],
        ftypes: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
    ) -> LoweredBlock:
        """Lower block.

        block: statements of the block to lower
        produces: aliases the kernel returns
        ftypes: format of each alias the block reads before defining it,
                followed by those of the aliases it defines, as computed by
                block_ftypes
        inits: init of each Einsum of the block that reduces, and None for
               the others, as computed by statement_inits
        """
        statements = tuple(zip(block, inits, strict=True))
        self.ftypes = dict(ftypes)
        arguments = {alias: ftypes[alias] for alias in block_arguments(block, produces)}

        args: dict[Alias, ntn.Variable] = {}
        prologue: list[ntn.NotationStatement] = []
        for alias, tns_ftype in self.ftypes.items():
            args[alias] = ntn.Variable(gensym(alias.name), tns_ftype)
            self.slots[alias] = ntn.Slot(gensym(f"_{alias.name}"), tns_ftype)
            self.modes[alias] = ntn.Read()
            prologue.append(ntn.Unpack(self.slots[alias], args[alias]))
            shape = []
            for axis, dim_type in enumerate(tns_ftype.shape_type):
                dim = ntn.Variable(gensym(f"{alias.name}_dim_{axis}"), dim_type)
                prologue.append(
                    ntn.Assign(dim, ntn.Dimension(self.slots[alias], ntn.Literal(axis)))
                )
                shape.append(dim)
            self.shapes[alias] = tuple(shape)

        stmts = [
            stmt
            for statement, init in statements
            for stmt in self._lower_statement(statement, init)
        ]
        stmts.extend(stmt for alias in self.ftypes for stmt in self._freeze(alias))
        stmts.extend(
            ntn.Repack(self.slots[alias], args[alias]) for alias in self.ftypes
        )
        returned = ntn.Call(
            ntn.Literal(ffuncs.make_tuple),
            tuple(args[alias] for alias in produces),
        )
        stmts.append(ntn.Return(returned))

        kernel_ftype = AssemblyKernelFType(
            "main",
            tuple(arg.result_type for arg in args.values()),
            returned.result_type,
        )
        function = ntn.Function(
            ntn.Variable("main", kernel_ftype),
            tuple(args.values()),
            ntn.Block((*prologue, *stmts)),
        )
        return LoweredBlock(
            ntn.Module((function,)),
            self.ftypes,
            produces,
            {alias: self.ftypes[alias] for alias in produces},
            shape_vars((statement for statement, _ in statements), arguments),
        )


class NotationLowerer:
    """Lower each kernel block of a Glam IR function to Finch Notation and
    compile it to a Finch Julia kernel."""

    def __init__(self):
        self.compiler = FinchJLCompiler(JL_RUNTIME)

    def compile_block(
        self,
        block: tuple[Einsum | InplaceEinsum, ...],
        produces: tuple[Alias, ...],
        ftypes: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
    ) -> tuple[OpaqueFinchKernel, dict[Alias, TensorFType]]:
        """Compile the statements of block, which returns the aliases in
        produces, for the ftypes of the aliases it reads and defines, and the
        inits of its Einsums.

        Returns the kernel and the ftypes of the aliases it produces.
        """
        lowered = BlockNotationLowerer()(block, produces, ftypes, inits)
        lib = self.compiler(lowered.module)
        compiled = OpaqueFinchKernel(
            lib.main,
            lowered.arguments,
            block_arguments(block, produces),
            lowered.produced,
            lowered.shape_vars,
        )
        return compiled, lowered.produced_ftypes

    def __call__(
        self,
        program: Function,
        live_out: dict[str, frozenset[Alias]],
        block_ftypes: dict[str, dict[Alias, TensorFType]],
        block_inits: dict[str, tuple[Any, ...]],
    ) -> dict[str, OpaqueFinchKernel]:
        """Compile the kernel blocks of program

        program: program whose blocks to compile
        live_out: result of LivenessAnalysisPass
        block_ftypes: result of FTypeAnalysisPass, mapping each block to the
                      ftypes of the aliases it reads and defines
        block_inits: result of ReductionInitAnalysis, mapping each block to
                     the inits of its Einsums

        Returns the kernel of each kernel block, keyed by the block's id.
        """
        kernels: dict[str, OpaqueFinchKernel] = {}
        for block in CoreCFGBuilder.build(program).blocks.values():
            if CoreCFGBuilder.is_kernel_block(block):
                produces = tuple(
                    sorted(live_out[block.id], key=lambda alias: alias.name)
                )
                kernels[block.id], _ = self.compile_block(
                    tuple(block.statements),
                    produces,
                    block_ftypes[block.id],
                    block_inits[block.id],
                )
        return kernels
