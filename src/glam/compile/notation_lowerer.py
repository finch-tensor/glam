"""Lower the kernel blocks of a Glam IR program to Finch Notation and compile
them to Finch Julia kernels.

Each Einsum of a block becomes one loop nest. A block is lowered in two steps:

1. The block is renamed so that no Einsum overwrites a tensor that is bound
   before the block or that the Einsum reads. Such an Einsum writes a fresh
   tensor instead, which is returned in place of the original alias, so the
   kernel never modifies the tensors it is passed.
2. The tensors the block defines are given dense formats, and each Einsum is
   lowered to a loop nest whose loop order keeps reads concordant.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from finch import finch_notation as ntn
from finch.algebra import (
    AbstractFill,
    FType,
    StaticFill,
    Tensor,
    TensorFType,
    TupleFType,
    ffuncs,
    ftype,
    is_dynamic,
)
from finch.autoschedule.loop_orderer import CycleInFields, toposort
from finch.codegen import NumpyBufferFType
from finch.compile.lower import make_extent
from finch.compile_jl import FinchJLCompiler
from finch.finch_assembly import AssemblyKernelFType
from finch.symbolic import gensym
from finch.tensor import BufferizedNDArrayFType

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
    merge_dim_type,
    shape_vars,
    statement_dims,
    statement_fill,
)
from ..ir.glam_op import is_eager_einsum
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


# A statement of a block together with its reduction init, or None if it
# doesn't reduce.
_Statement = tuple[Einsum | InplaceEinsum, Any]


def _rename_reads(expression: Expression, current: dict[Alias, Alias]) -> Expression:
    match expression:
        case Access(alias, idxs):
            return Access(current.get(alias, alias), idxs)
        case Call(op, args):
            return Call(op, tuple(_rename_reads(arg, current) for arg in args))
        case Literal():
            return expression
        case _:
            raise NotImplementedError(
                f"Cannot lower {type(expression).__name__} to Finch Notation"
            )


def _rename_writes(
    statements: tuple[_Statement, ...], arguments: tuple[Alias, ...]
) -> tuple[tuple[_Statement, ...], dict[Alias, Alias]]:
    """Rename the writes of statements so that each tensor is written by one
    Einsum, after which only in-place updates that don't read it may update
    it. Arguments of the block are never written.

    Returns the renamed statements and the alias holding the final value of
    each alias the statements write.
    """
    current: dict[Alias, Alias] = {}
    defined: set[Alias] = set()

    def fresh(alias: Alias) -> Alias:
        if alias in arguments or alias in defined:
            alias = Alias(gensym(alias.name))
        defined.add(alias)
        return alias

    renamed: list[_Statement] = []
    for statement, init in statements:
        match statement:
            case Einsum(op, alias, idxs, arg):
                arg = _rename_reads(arg, current)
                current[alias] = fresh(alias)
                renamed.append((Einsum(op, current[alias], idxs, arg), init))
            case InplaceEinsum(op, alias, idxs, arg):
                previous = current.get(alias, alias)
                arg = _rename_reads(arg, current)
                if previous not in defined or previous in expression_reads(arg):
                    # The update starts from a copy of the previous value.
                    current[alias] = fresh(alias)
                    copy = Einsum(
                        Literal(ffuncs.overwrite),
                        current[alias],
                        idxs,
                        Access(previous, idxs),
                    )
                    renamed.append((copy, None))
                renamed.append((InplaceEinsum(op, current[alias], idxs, arg), init))
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(statement).__name__} to Finch Notation"
                )
    return tuple(renamed), current


def _dense_ftype(
    fill: AbstractFill, shape_type: tuple[FType | None, ...]
) -> TensorFType:
    """The format of a tensor a block defines."""
    fill_ftype = ftype(fill.dtype if isinstance(fill, np.ndarray) else fill)
    dims = tuple(ftype(np.intp) if dim is None else dim for dim in shape_type)
    return BufferizedNDArrayFType(
        buffer_type=NumpyBufferFType(fill_ftype),
        ndim=len(dims),
        dimension_type=TupleFType.from_tuple(dims),
        fill_value=fill,
    )


def _defined_ftypes(
    statements: tuple[_Statement, ...], arguments: dict[Alias, TensorFType]
) -> dict[Alias, TensorFType]:
    """The formats of the arguments and of the tensors statements define. A
    tensor takes the fill of the last Einsum that writes it."""
    fills = {alias: ftype.fill_value for alias, ftype in arguments.items()}
    shape_types = {alias: ftype.shape_type for alias, ftype in arguments.items()}
    for statement, init in statements:
        fills[statement.tns] = statement_fill(statement, init, fills)
        if isinstance(statement, Einsum):
            shape_types[statement.tns] = statement_dims(
                statement, merge_dim_type, shape_types
            )
    ftypes = dict(arguments)
    for alias in shape_types.keys() - arguments.keys():
        ftypes[alias] = _dense_ftype(fills[alias], shape_types[alias])
    return ftypes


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
        arguments: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
    ) -> LoweredBlock:
        """Lower block.

        block: statements of the block to lower
        produces: aliases the kernel returns
        arguments: format of each alias the block reads before defining it
        inits: init of each Einsum of the block that reduces, and None for
               the others, as computed by statement_inits
        """
        statements, current = _rename_writes(
            tuple(zip(block, inits, strict=True)), block_arguments(block, produces)
        )
        self.ftypes = _defined_ftypes(statements, arguments)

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
            tuple(args[current.get(alias, alias)] for alias in produces),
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
            {
                alias: self.ftypes[current.get(alias, alias)]
                for alias in produces
            },
            shape_vars((statement for statement, _ in statements), arguments),
        )


class NotationLowerer:
    """Lower each kernel block of a Glam IR function to Finch Notation and
    compile it to a Finch Julia kernel."""

    def __init__(self):
        self.compiler = FinchJLCompiler(JL_RUNTIME)
        # The ftype of each alias defined so far. Statements are visited in
        # reverse postorder, so an alias is defined before the blocks that read it.
        self.tensor_ftypes: dict[Alias, TensorFType] = {}
        self.block_arg_fills: dict[str, dict[Alias, AbstractFill]] = {}

    def compile_block(
        self,
        block: tuple[Einsum | InplaceEinsum, ...],
        produces: tuple[Alias, ...],
        arguments: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
    ) -> tuple[OpaqueFinchKernel, dict[Alias, TensorFType]]:
        """Compile the statements of block, which returns the aliases in
        produces, for the ftypes of the aliases it reads before defining, and
        the inits of its Einsums.

        Returns the kernel and the ftypes of the aliases it produces.
        """
        lowered = BlockNotationLowerer()(block, produces, arguments, inits)
        lib = self.compiler(lowered.module)
        compiled = OpaqueFinchKernel(
            lib.main,
            lowered.arguments,
            tuple(arguments),
            lowered.produced,
            lowered.shape_vars,
        )
        return compiled, lowered.produced_ftypes

    def _block_arguments(
        self,
        block_id: str,
        block: tuple[Einsum | InplaceEinsum, ...],
        produces: tuple[Alias, ...],
    ) -> dict[Alias, TensorFType]:
        arguments = {
            alias: self.tensor_ftypes[alias]
            for alias in block_arguments(block, produces)
        }
        for alias, fill in self.block_arg_fills.get(block_id, {}).items():
            known_fill = arguments[alias].fill_value
            if isinstance(fill, StaticFill) and known_fill != fill:
                warnings.warn(
                    f"{alias.name} has fill {known_fill!r}, but fill analysis "
                    f"expects {fill!r}; compiling with the expected fill",
                    stacklevel=2,
                )
            arguments[alias] = arguments[alias].with_fill(fill)
        return arguments

    def _eager_ftype(self, op, args: tuple[Expression, ...], ndim: int) -> TensorFType:
        """The ftype of an eager-only result; eager Finch operations return
        dense BufferizedNDArray tensors."""
        types, fills = [], []
        for arg in args:
            match arg:
                case Literal(value):
                    types.append(ftype(value))
                    fills.append(StaticFill(value))
                case Access(alias, _):
                    types.append(self.tensor_ftypes[alias].element_type)
                    fills.append(self.tensor_ftypes[alias].fill_value)
        return BufferizedNDArrayFType(
            buffer_type=NumpyBufferFType(op.element_type(tuple(types))),
            ndim=ndim,
            dimension_type=TupleFType.from_tuple((ftype(np.intp),) * ndim),
            fill_value=op.infer_fill_value_from_args(tuple(fills)),
        )

    def __call__(
        self,
        program: Function,
        args: tuple[Tensor, ...],
        live_out: dict[str, frozenset[Alias]],
        block_arg_fills: dict[str, dict[Alias, AbstractFill]],
        block_inits: dict[str, tuple[Any, ...]],
    ) -> dict[str, OpaqueFinchKernel]:
        """Compile the kernel blocks of program

        program: program whose blocks to compile
        args: runtime input tensors
        live_out: result of LivenessAnalysisPass
        block_arg_fills: result of FillAnalysisPass, mapping each block to
                         the fills of its arguments
        block_inits: result of ElementTypeAnalysisPass, mapping each block to
                     the inits of its Einsums

        Returns the kernel of each kernel block, keyed by the block's id.
        """
        self.tensor_ftypes = {
            alias: arg.ftype for alias, arg in zip(program.args, args, strict=True)
        }
        self.block_arg_fills = block_arg_fills
        kernels: dict[str, OpaqueFinchKernel] = {}
        # Blocks are compiled in reverse postorder, so an alias is defined before
        # the blocks that read it.
        for block in CoreCFGBuilder.build(program).reverse_postorder():
            if CoreCFGBuilder.is_kernel_block(block):
                statements = tuple(block.statements)
                produces = tuple(
                    sorted(live_out[block.id], key=lambda alias: alias.name)
                )
                kernels[block.id], produced_ftypes = self.compile_block(
                    statements,
                    produces,
                    self._block_arguments(block.id, statements, produces),
                    block_inits[block.id],
                )
                # TODO: we really should be doing dataflow analysis for ftypes,
                # what we are doing with our current approach assumes that
                # ftypes from multiple branches for the same alias are the same
                # which may not be true.
                self.tensor_ftypes.update(produced_ftypes)
            for statement in block.statements:
                match statement:
                    case Einsum(_, alias, idxs, Call(Literal(op), args)) if (
                        is_eager_einsum(statement)
                    ):
                        self.tensor_ftypes[alias] = self._eager_ftype(
                            op, args, len(idxs)
                        )
        return kernels
