"""Lower the kernel blocks of a Glam IR program to Finch Notation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import TensorFType, ffuncs, is_dynamic
from finch.compile.lower import make_extent
from finch.finch_assembly import AssemblyKernelFType
from finch.symbolic import gensym
from finch.tensor import DenseLevelFType, ElementLevelFType, FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    Call,
    Einsum,
    Expression,
    Function,
    Index,
    IndexAssign,
    Literal,
)
from ...passes.cfg_builder import CoreCFGBuilder
from ...passes.core_analyze.identify_masks import MASKS
from ...passes.core_optimize.loop_ordering import LOOP_ORDER
from ...passes.utils import (
    Statements,
    block_arguments,
    expression_accesses,
    expression_reads,
    get_op_from_einsum,
    reduction_init,
    shape_vars,
    statement_reads,
)
from .short_circuit import (
    is_short_circuit_eligible,
    short_circuit_ftype,
    split_loop_order,
)
from .remove_trailing_copies import remove_trailing_copies

# The name of the function each kernel block is lowered to.
KERNEL_FUNCTION = "main"


def _is_sparse(tns_type: TensorFType) -> bool:
    """Whether the format tns_type stores only the entries written to it."""
    if not isinstance(tns_type, FiberTensorFType):
        return False
    lvl = tns_type.lvl_t
    while isinstance(lvl, DenseLevelFType):
        lvl = lvl.lvl_t
    return not isinstance(lvl, ElementLevelFType)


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
            case Alias():
                # A tensor passed whole to a call, such as size.
                return self.slots[ex]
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
        loop binding the mask's indices. Masks are not inserted for the 
        innermost loop unless the statement writes a sparse tensor."""
        # Finch marks an entry of a sparse output stored whenever it is
        # written, even when the value written is the fill, unless it can
        # prove the value is the fill at compile time. Masking the write in
        # the innermost loop keeps those fills out of the output, which later
        # loops would otherwise walk. Dense outputs store every entry anyway,
        # so there the mask is only an extra branch so we avoid materializing
        # it for dense
        mask_innermost = self.scalars.get(id(statement)) is None and _is_sparse(
            self.ftypes[statement.tns]
        )
        masks: dict[Index, list[ntn.NotationExpression]] = {}
        for mask in statement.get_metadata(MASKS, ()):
            bound = [idx for idx in order if idx in mask.access.idxs]
            if not bound or (bound[-1] == order[-1] and not mask_innermost):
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

        # Build the body based on if shortcircuiting is eligiblee
        if scalar is None:
            body = ntn.Increment(out, arg)
        else:
            order, reduced = split_loop_order(statement, order)
            slot = self.slots[scalar]
            reduce = ntn.Increment(ntn.Access(slot, ntn.Update(op), ()), arg)
            result = ntn.Unwrap(ntn.Access(slot, ntn.Read(), ()))
            body = ntn.Block(
                (
                    *self._declare(scalar, ntn.Literal(init), op),
                    self._loops(reduced, loops, dims, reduce, masks),
                    *self._freeze(scalar),
                    ntn.Increment(out, result),
                )
            )
        return self._loops(order, loops, dims, body, masks)

    def _lower_index_assign(
        self, statement: IndexAssign
    ) -> tuple[ntn.NotationStatement, ...]:
        """Overwrite the tensor at the position of statement, outside of any
        loop."""
        alias = statement.tns
        op = ntn.Literal(ffuncs.overwrite)
        freezes = tuple(
            stmt
            for read in statement_reads(statement)
            if read != alias
            for stmt in self._freeze(read)
        )
        out = ntn.Access(
            self.slots[alias],
            ntn.Update(op),
            tuple(self._pointwise(idx, {}) for idx in statement.idxs),
        )
        val = self._pointwise(statement.val, {})
        return (*freezes, *self._thaw(alias, op), ntn.Increment(out, val))

    def _lower_statement(
        self, statement: Einsum | IndexAssign, init: Any
    ) -> tuple[ntn.NotationStatement, ...]:
        if isinstance(statement, IndexAssign):
            return self._lower_index_assign(statement)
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
        block: Statements,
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
            order = statement.get_metadata(LOOP_ORDER)
            if order is not None and is_short_circuit_eligible(statement, init, order):
                scalar = Alias(gensym("short_circuit"))
                self.ftypes[scalar] = short_circuit_ftype(
                    init, self.ftypes[statement.tns].element_type
                )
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
        ftypes: dict[Alias, TensorFType],
    ) -> dict[str, NotationKernel]:
        """Lower each kernel block, given the aliases live at its end and the
        ftype of each alias."""
        kernels: dict[str, NotationKernel] = {}
        cfg = CoreCFGBuilder.build(program, ftypes)
        for block in cfg.blocks.values():
            if not cfg.is_kernel_block(block):
                continue
            produces = tuple(sorted(live_out[block.id], key=lambda alias: alias.name))
            statements = tuple(block.statements)
            # The block's arguments come first, then the aliases it defines.
            aliases = dict.fromkeys(
                (*block_arguments(statements, produces), *(s.tns for s in statements))
            )
            statements, inits, returns, block_ftypes = remove_trailing_copies(
                statements,
                tuple(reduction_init(s, ftypes) for s in statements),
                produces,
                {alias: ftypes[alias] for alias in aliases},
            )
            live_args = block_arguments(statements, returns)
            function = self.lower_block(statements, returns, block_ftypes, inits)
            dims = shape_vars(
                statements, {alias: block_ftypes[alias] for alias in live_args}
            )
            # Short-circuit scalars are kernel arguments the block never reads.
            dims |= {alias: () for alias in self.ftypes.keys() - block_ftypes.keys()}
            kernels[block.id] = NotationKernel(
                function, dict(self.ftypes), live_args, produces, dims
            )
        return kernels
