"""Lower the kernel blocks of a Glam IR program to Finch Notation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import TensorFType, ffuncs, is_dynamic
from finch.compile.lower import make_extent
from finch.finch_assembly import AssemblyKernelFType
from finch.symbolic import gensym

from ..ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Function,
    Index,
    Literal,
)
from ..passes.cfg_builder import CoreCFGBuilder
from ..passes.core_analyze.identify_masks import MASKS
from ..passes.core_optimize.loop_ordering import LOOP_ORDER
from ..passes.utils import (
    block_arguments,
    expression_accesses,
    expression_reads,
    get_op_from_einsum,
    shape_vars,
)
from .short_circuit import (
    reduce_through_scalar,
    short_circuit_ftype,
    split_loop_order,
)

# The name of the function each kernel block is lowered to.
KERNEL_FUNCTION = "main"


@dataclass(frozen=True)
class NotationKernel:
    """A kernel block lowered to a Finch Notation function, which takes one
    tensor for each alias in arguments, in order, and returns the tensors of
    produced. live_args and shape_vars are as in OpaqueFinchKernel."""

    function: ntn.Function
    arguments: dict[Alias, TensorFType]
    live_args: tuple[Alias, ...]
    produced: tuple[Alias, ...]
    shape_vars: dict[Alias, tuple[Index | None, ...]]


def aliases(statement: Einsum) -> set[Alias]:
    """The aliases statement writes or reads."""
    return {statement.tns, *expression_reads(statement.arg)}


def remove_redundant_trailing_copies(
    statements: tuple[Einsum, ...],
    inits: tuple[Any, ...],
    produces: tuple[Alias, ...],
    ftypes: dict[Alias, TensorFType],
) -> tuple[
    tuple[Einsum, ...], tuple[Any, ...], tuple[Alias, ...], dict[Alias, TensorFType]
]:
    """Drop the copies X[i...] = Y[i...] into produced aliases X after which
    neither X nor Y is touched, and return Y in place of X. This specifically
    happens as a result of the RemoveReadWriteOverlapPass. We choose to perform
    this transformation here because its easier to identify copies in GLAM IR
    and because the notation lowerer is the first place where we materialize
    produce and thus can make this change without affecting program validity."""
    live = set(block_arguments(statements, produces))
    returns = {alias: alias for alias in produces}
    dropped = set()
    written: set[Alias] = set()
    read: set[Alias] = set()
    for k in reversed(range(len(statements))):
        statement = statements[k]
        match statement:
            case Einsum(Literal(op), dst, idxs, Access(src, src_idxs)) if (
                op is ffuncs.overwrite
                and src_idxs == idxs
                and returns.get(dst) == dst
                and dst not in written | read
                and src not in written
                and src not in returns.values()
                and src not in live
                and ftypes[dst] == ftypes[src]
            ):
                returns[dst] = src
                dropped.add(k)
                continue
        written.add(statement.tns)
        read.update(aliases(statement) - {statement.tns})
        if statement.is_inplace:
            read.add(statement.tns)
    kept = [k for k in range(len(statements)) if k not in dropped]
    statements = tuple(statements[k] for k in kept)
    # A forwarded copy's destination the block no longer uses is not an
    # argument of the kernel.
    unused = {dst for dst, src in returns.items() if dst != src}
    unused -= {alias for statement in statements for alias in aliases(statement)}
    return (
        statements,
        tuple(inits[k] for k in kept),
        tuple(returns[alias] for alias in produces),
        {alias: ftype for alias, ftype in ftypes.items() if alias not in unused},
    )


class NotationLowerer:
    """Lower each kernel block of a Glam IR function to a Finch Notation
    function."""

    def __init__(self):
        self.ftypes: dict[Alias, TensorFType] = {}
        self.slots: dict[Alias, ntn.Slot] = {}
        self.shapes: dict[Alias, tuple[ntn.Variable, ...]] = {}
        # The mode each tensor is in: frozen tensors are read, and thawed
        # tensors are updated with an op.
        self.modes: dict[Alias, ntn.AccessMode] = {}
        # The short-circuit scalar each statement reduces through, by id.
        self.scalars: dict[int, Alias] = {}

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

    def _get_masks(
        self,
        statement: Einsum,
        order: tuple[Index, ...],
        loops: dict[Index, ntn.Variable],
    ) -> dict[Index, list[ntn.NotationExpression]]:
        """The conditions of the masks of statement, keyed by the innermost
        loop binding the mask's indices. Masks bound by the innermost loop, or
        by no loop, are not inserted."""
        masks: dict[Index, list[ntn.NotationExpression]] = {}
        for mask in statement.get_metadata(MASKS, ()):
            bound = [idx for idx in order if idx in mask.access.idxs]
            # We ignore the case when the mask is in the innermost loop
            if not bound or bound[-1] == order[-1]:
                continue
            op = ffuncs.eq if mask.when_fill else ffuncs.ne
            cond = ntn.Call(
                ntn.Literal(op),
                (self._pointwise(mask.access, loops), ntn.Literal(mask.fill)),
            )

            # We key the mask based on the loop-level at which it can be placed.
            masks.setdefault(bound[-1], []).append(cond)
        return masks

    @staticmethod
    def _insert_masks(
        conds: list[ntn.NotationExpression], body: ntn.NotationStatement
    ) -> ntn.NotationStatement:
        for cond in reversed(conds):
            body = ntn.If(cond, body)
        return body

    @staticmethod
    def _loops(
        order: tuple[Index, ...],
        loops: dict[Index, ntn.Variable],
        dims: dict[Index, ntn.Variable],
        body: ntn.NotationStatement,
        masks: dict[Index, list[ntn.NotationExpression]],
    ) -> ntn.NotationStatement:
        for idx in reversed(order):
            body = NotationLowerer._insert_masks(masks.get(idx, []), body)
            stop = dims[idx]
            extent = ntn.Call(
                ntn.Literal(make_extent), (ntn.Literal(stop.result_type(0)), stop)
            )
            body = ntn.Loop(loops[idx], extent, body)
        return body

    def _loop_nest(
        self, statement: Einsum, op: ntn.Literal, init: Any
    ) -> ntn.NotationStatement:
        """Loops over the indices of statement that fold its arg into the
        tensor it writes with op."""
        # The extent of each index is measured from the first tensor accessed
        # with it, preferring the tensors read.
        dims: dict[Index, ntn.Variable] = {}
        lhs = Access(statement.tns, statement.idxs)
        for access in (*expression_accesses(statement.arg), lhs):
            for idx, dim in zip(access.idxs, self.shapes[access.tns], strict=True):
                dims.setdefault(idx, dim)
        order = statement.get_metadata(LOOP_ORDER)
        if order is None:
            raise ValueError(
                f"{statement} has no loop order; run LoopOrderingPass first"
            )
        loops = {
            idx: ntn.Variable(gensym(idx.name), dims[idx].result_type) for idx in order
        }
        out = ntn.Access(
            self.slots[statement.tns],
            ntn.Update(op),
            tuple(loops[idx] for idx in statement.idxs),
        )
        arg = self._pointwise(statement.arg, loops)
        masks = self._get_masks(statement, order, loops)
        scalar = self.scalars.get(id(statement))
        if scalar is None:
            return self._loops(order, loops, dims, ntn.Increment(out, arg), masks)
        outer, reduced = split_loop_order(statement)
        (declare,) = self._declare(scalar, ntn.Literal(init), op)
        (freeze,) = self._freeze(scalar)
        body = reduce_through_scalar(
            declare,
            lambda reduce: self._loops(reduced, loops, dims, reduce, masks),
            self.slots[scalar],
            freeze,
            out,
            op,
            arg,
        )
        return self._loops(outer, loops, dims, body, masks)

    def _lower_statement(
        self, statement: Einsum, init: Any
    ) -> tuple[ntn.NotationStatement, ...]:
        alias = statement.tns
        op = ntn.Literal(get_op_from_einsum(statement, init, self.ftypes))
        if statement.is_inplace:
            prepare = self._thaw(alias, op)
        elif init is not None:
            prepare = self._declare(alias, ntn.Literal(init), op)
        else:
            fill = self.ftypes[alias].fill_value
            if not is_dynamic(fill):
                fill = fill.value
            prepare = self._declare(alias, ntn.Literal(fill), op)
        freezes = tuple(
            stmt
            for read in expression_reads(statement.arg)
            for stmt in self._freeze(read)
        )
        return (*freezes, *prepare, self._loop_nest(statement, op, init))

    def lower_block(
        self,
        block: tuple[Einsum, ...],
        produces: tuple[Alias, ...],
        ftypes: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
    ) -> ntn.Function:
        statements = tuple(zip(block, inits, strict=True))
        self.ftypes = dict(ftypes)
        self.slots = {}
        self.shapes = {}
        self.modes = {}
        self.scalars = {}
        for statement, init in statements:
            scalar_ftype = short_circuit_ftype(
                statement, init, self.ftypes[statement.tns].element_type
            )
            if scalar_ftype is not None:
                scalar = Alias(gensym("short_circuit"))
                self.ftypes[scalar] = scalar_ftype
                self.scalars[id(statement)] = scalar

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
            KERNEL_FUNCTION,
            tuple(arg.result_type for arg in args.values()),
            returned.result_type,
        )
        return ntn.Function(
            ntn.Variable(KERNEL_FUNCTION, kernel_ftype),
            tuple(args.values()),
            ntn.Block((*prologue, *stmts)),
        )

    def __call__(
        self,
        program: Function,
        live_out: dict[str, frozenset[Alias]],
        block_ftypes: dict[str, dict[Alias, TensorFType]],
        block_inits: dict[str, tuple[Any, ...]],
    ) -> dict[str, NotationKernel]:
        kernels: dict[str, NotationKernel] = {}
        for block in CoreCFGBuilder.build(program).blocks.values():
            if not CoreCFGBuilder.is_kernel_block(block):
                continue
            produces = tuple(sorted(live_out[block.id], key=lambda alias: alias.name))
            ftypes = block_ftypes[block.id]
            statements, inits, returns, ftypes = remove_redundant_trailing_copies(
                tuple(block.statements), block_inits[block.id], produces, ftypes
            )
            live_args = block_arguments(statements, returns)
            function = self.lower_block(statements, returns, ftypes, inits)
            dims = shape_vars(
                statements, {alias: ftypes[alias] for alias in live_args}
            )
            # Short-circuit scalars are kernel arguments the block never reads.
            dims |= {alias: () for alias in self.ftypes.keys() - ftypes.keys()}
            kernels[block.id] = NotationKernel(
                function, dict(self.ftypes), live_args, produces, dims
            )
        return kernels
