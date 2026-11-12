"""Lower the kernel blocks of a Glam IR program to Finch Notation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from finch import finch_notation as ntn
from finch.algebra import (
    TensorFType,
    ffuncs,
    ftype,
    init_value,
    is_dynamic,
    is_identity,
)
from finch.compile.lower import make_extent
from finch.finch_assembly import AssemblyKernelFType
from finch.symbolic import gensym
from finch.tensor import DenseLevelFType, ElementLevelFType, FiberTensorFType

from ...ir.core_nodes import (
    Access,
    Alias,
    PointwiseCall,
    Einsum,
    Expression,
    Function,
    Index,
    Literal,
)
from ...ir.formats import byte_map_levels, fiber_ftype, level_names, with_fill
from ...ir.operators import argmin, index_of
from ...passes.cfg_builder import CoreCFGBuilder
from ...passes.core_analyze.identify_full_overwrites import FULL_OVERWRITE, is_dense
from ...passes.core_analyze.identify_masks import MASKS
from ...passes.core_optimize.loop_ordering import LOOP_ORDER
from ...passes.dense_nnz import DenseNnzRegistry
from ...passes.utils import (
    Statements,
    block_arguments,
    element_type,
    expression_accesses,
    expression_idxs,
    expression_reads,
    get_op_from_einsum,
    masked_write,
    reduced_idxs,
    reduction_init,
    shape_vars,
    statement_reads,
)
from .count_dense_nnz import COUNT_INIT, count_dense_nnz
from .fuse_loops import fuse_loops
from .short_circuit import (
    is_short_circuit_eligible,
    short_circuit_ftype,
    split_loop_order,
)
from .local_scalars import accessed_in_loop, local_scalar_ftype, localize
from .remove_redundant_copies import remove_redundant_copies

# The name of the function each kernel block is lowered to.
KERNEL_FUNCTION = "main"

# Kernels run under @fastmath, where == and != treat every value as unequal
# to Inf, so equality is lowered to same and not_same, which compare with
# isequal.
_FASTMATH_SAFE_OPS = {
    ffuncs.eq: ffuncs.same,
    ffuncs.equal: ffuncs.same,
    ffuncs.ne: ffuncs.not_same,
    ffuncs.not_equal: ffuncs.not_same,
}


def _is_sparse(tns_type: TensorFType) -> bool:
    """Whether the format tns_type stores only the entries written to it."""
    if not isinstance(tns_type, FiberTensorFType):
        return False
    lvl = tns_type.lvl_t
    while isinstance(lvl, DenseLevelFType):
        lvl = lvl.lvl_t
    return not isinstance(lvl, ElementLevelFType)


def _needs_staging(statement: Einsum, tns_type: TensorFType) -> bool:
    """Whether statement declares its tensor, of format tns_type, and writes
    it against its storage order, which a SparseList level cannot take."""
    order = statement.get_metadata(LOOP_ORDER)
    if (
        order is None
        or statement.is_inplace
        or statement.is_tensor_value_init
        or masked_write(statement) is not None
        or not isinstance(tns_type, FiberTensorFType)
        or "SparseList" not in level_names(tns_type)
    ):
        return False
    positions = [order.index(idx) for idx in statement.idxs]
    return positions != sorted(positions)


def _sets_fill(statement: Einsum, tns_type: TensorFType) -> bool:
    """Whether statement sets every entry of its tensor, of format tns_type,
    to the static fill of that format."""
    fill = tns_type.fill_value
    return (
        statement.is_tensor_value_init
        and isinstance(statement.arg, Literal)
        and not is_dynamic(fill)
        and statement.arg.val == fill.value
    )


def swapped_live_args(
    live_args: tuple[Alias, ...], swaps: tuple[tuple[Alias, Alias], ...]
) -> tuple[Alias, ...]:
    """The aliases bound before the call of a kernel which reads live_args,
    with the source B of each swap (A, B) in place of A, as A takes the
    tensor of B before the call."""
    renames = dict(swaps)
    return tuple(dict.fromkeys(renames.get(alias, alias) for alias in live_args))


@dataclass(frozen=True)
class NotationKernel:
    """A kernel block lowered to a Finch Notation function, which takes one
    tensor for each alias in arguments, in order, and returns the tensors of
    produced. live_args, shape_vars and pre_buffer_swap are as in
    OpaqueFinchKernel."""

    function: ntn.Function
    arguments: dict[Alias, TensorFType]
    live_args: tuple[Alias, ...]
    produced: tuple[Alias, ...]
    shape_vars: dict[Alias, tuple[Index | None, ...]]
    pre_buffer_swap: tuple[tuple[Alias, Alias], ...] = ()


class NotationLowerer:
    """Lower each kernel block of a Glam IR function to a Finch Notation
    function. Each kernel writing a tensor of registry returns its count of
    the entries of the tensor which are not fill."""

    def __init__(self, registry: DenseNnzRegistry | None = None):
        self.registry = DenseNnzRegistry() if registry is None else registry
        # The count each statement adds the entries it writes which are not
        # fill to, by id.
        self.counted: dict[int, Alias] = {}
        self.ftypes: dict[Alias, TensorFType] = {}
        self.slots: dict[Alias, ntn.Slot] = {}
        self.shapes: dict[Alias, tuple[ntn.Variable, ...]] = {}
        # The mode each tensor is in: frozen tensors are read, and thawed
        # tensors are updated with an op.
        self.modes: dict[Alias, ntn.AccessMode] = {}
        # The short-circuit scalar each statement reduces through, by id.
        self.scalars: dict[int, Alias] = {}
        # The temp each argmin statement reduces into, by id.
        self.argmin_temps: dict[int, Alias] = {}
        # The temp each statement writing against the storage order of its
        # tensor writes instead, by id.
        self.staged_temps: dict[int, Alias] = {}
        # The tensor each argmin or staged temp is copied into.
        self.temp_outputs: dict[Alias, Alias] = {}
        # The dimension each dimension is measured by, shared by the
        # dimensions which must be equal, so their loops can fuse.
        self.extents: dict[ntn.Variable, ntn.Variable] = {}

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
            case PointwiseCall(Literal(op), (Access(_, (idx, *_)),)) if op is index_of:
                # The first index of the access, as a value.
                return loops[idx]
            case PointwiseCall(Literal(op), args):
                return ntn.Call(
                    ntn.Literal(_FASTMATH_SAFE_OPS.get(op, op)),
                    tuple(self._pointwise(arg, loops) for arg in args),
                )
            case Access(alias, idxs):
                return ntn.Unwrap(
                    ntn.Access(
                        self.slots[alias],
                        ntn.Read(),
                        tuple(self._pointwise(idx, loops) for idx in idxs),
                    )
                )
            case Index():
                # A loop index, or a position of a slice.
                return loops[ex]
            case Literal(val):
                return ntn.Literal(val)
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(ex).__name__} to a pointwise expression"
                )

    def _get_masks(
        self,
        statement: Einsum,
        written: tuple[Expression, Expression] | None,
        order: tuple[Index, ...],
        loops: dict[Index, ntn.Variable],
    ) -> dict[Index, list[ntn.NotationExpression]]:
        """The conditions of the masks of statement, keyed by the innermost
        loop binding the mask's indices. A mask skips a loop nested in that
        loop, so a mask of the innermost loop would only be an extra branch,
        and is not inserted. A masked write's condition decides which entries
        are written, so it is inserted even in the innermost loop. written is
        the condition and value of statement if it is a masked write."""
        conds = [(mask.cond, False) for mask in statement.get_metadata(MASKS, ())]
        if written is not None:
            conds.append((written[0], True))
        masks: dict[Index, list[ntn.NotationExpression]] = {}
        for cond, required in conds:
            bound = [idx for idx in order if idx in expression_idxs(cond)]
            if not bound or (bound[-1] == order[-1] and not required):
                continue

            # We key the mask based on the loop-level at which it can be placed.
            masks.setdefault(bound[-1], []).append(self._pointwise(cond, loops))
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
        self,
        statement: Einsum,
        written: tuple[Expression, Expression] | None,
        op: ntn.Literal,
        init: Any,
        tns: Alias | None = None,
        index: Index | None = None,
    ) -> ntn.NotationStatement:
        """Loops over the indices of statement that fold its arg into the
        tensor it writes with op. A masked write, whose condition and value
        are written, writes its value under its condition. Given tns, the
        loops write tns instead, and given index, they write (arg, index)
        tuples."""
        tns = statement.tns if tns is None else tns
        dims = self._index_dims(statement.arg, Access(tns, statement.idxs))
        order = statement.get_metadata(LOOP_ORDER)
        if order is None:
            raise ValueError(
                f"{statement} has no loop order; run LoopOrderingPass first"
            )
        loops = {
            idx: ntn.Variable(gensym(idx.name), dims[idx].result_type) for idx in order
        }
        out = ntn.Access(
            self.slots[tns],
            ntn.Update(op),
            tuple(loops[idx] for idx in statement.idxs),
        )
        masks = self._get_masks(statement, written, order, loops)
        arg = self._pointwise(
            statement.arg if written is None else written[1], loops
        )
        if index is not None:
            arg = ntn.Call(ntn.Literal(ffuncs.make_tuple), (arg, loops[index]))
        scalar = self.scalars.get(id(statement))

        count = self.counted.get(id(statement))
        # Build the body based on if shortcircuiting is eligiblee
        if scalar is None:
            body = self._write(tns, op, out, arg)
            if count is not None:
                body = ntn.Block((body, self._count(count, tns, arg)))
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
                    self._write(tns, op, out, result),
                    *(() if count is None else (self._count(count, tns, result),)),
                )
            )
        return self._loops(order, loops, dims, body, masks)

    def _index_dims(
        self, arg: Expression, lhs: Access
    ) -> dict[Index, ntn.Variable]:
        """The extent of each loop index of a write of arg to lhs, measured
        from the first tensor accessed with it, preferring the tensors read."""
        dims: dict[Index, ntn.Variable] = {}
        for access in (*expression_accesses(arg), lhs):
            for idx, dim in zip(access.idxs, self.shapes[access.tns], strict=True):
                if isinstance(idx, Index):
                    dims.setdefault(idx, self.extents.get(dim, dim))
        return dims

    def _count(
        self, count: Alias, tns: Alias, value: ntn.NotationExpression
    ) -> ntn.NotationStatement:
        """count[] += value != fill, for value written into tns. The value
        is pointwise, so it is computed again rather than bound to a
        variable inside the loop."""
        fill = ntn.Literal(self.ftypes[tns].fill_value.value)
        out = ntn.Access(self.slots[count], ntn.Update(ntn.Literal(ffuncs.add)), ())
        return ntn.Increment(
            out, ntn.Call(ntn.Literal(ffuncs.not_same), (value, fill))
        )

    def _write(
        self,
        tns: Alias,
        op: ntn.Literal,
        out: ntn.Access,
        value: ntn.NotationExpression,
    ) -> ntn.NotationStatement:
        """The write of value into out with op. Finch stores every entry of a
        sparse output written, even with its fill, so when writing the fill
        with op changes nothing, the write is skipped for the fill. The check
        uses not_same, since kernels run under @fastmath, where != finds every
        value unequal to an Inf fill."""
        fmt = self.ftypes[tns]
        fill = fmt.fill_value
        write = ntn.Increment(out, value)
        if (
            not _is_sparse(fmt)
            or is_dynamic(fill)
            or not is_identity(ftype(op.val), fill.value)
        ):
            return write
        changed = ntn.Call(
            ntn.Literal(ffuncs.not_same), (value, ntn.Literal(fill.value))
        )
        return ntn.If(changed, write)

    def _lower_store(self, statement: Einsum) -> tuple[ntn.NotationStatement, ...]:
        """Store into the tensor at the positions of statement, looping over
        its loop indices. The other entries are kept, so the tensor is thawed,
        unless statement has no positions and so writes every entry.

        A slice store assumes the slice holds only the fill before it is
        written, so it writes with init_write(fill): Finch then skips the
        regions where the value is the fill, and _write skips the entries
        whose value is the fill, so a sparse tensor stores only the slice's
        other entries. Storing into a slice which already holds other values
        keeps those of them where the new value is the fill."""
        alias = statement.tns
        freezes = tuple(
            stmt
            for read in statement_reads(statement)
            if read != alias
            for stmt in self._freeze(read)
        )
        order = tuple(idx for idx in statement.idxs if isinstance(idx, Index))
        fill = self.ftypes[alias].fill_value
        if len(order) == len(statement.idxs) and not is_dynamic(fill):
            op = ntn.Literal(ffuncs.init_write(fill.value))
            prepare = self._declare(alias, ntn.Literal(fill.value), op)
        elif not is_dynamic(fill):
            op = ntn.Literal(ffuncs.init_write(fill.value))
            prepare = self._thaw(alias, op)
        else:
            op = ntn.Literal(ffuncs.overwrite)
            prepare = self._thaw(alias, op)
        dims = self._index_dims(statement.arg, Access(alias, statement.idxs))
        loops = {
            idx: ntn.Variable(gensym(idx.name), dims[idx].result_type) for idx in order
        }
        out = ntn.Access(
            self.slots[alias],
            ntn.Update(op),
            tuple(self._pointwise(idx, loops) for idx in statement.idxs),
        )
        write = self._write(alias, op, out, self._pointwise(statement.arg, loops))
        return (*freezes, *prepare, self._loops(order, loops, dims, write, {}))

    def _argmin_ftype(self, statement: Einsum) -> FiberTensorFType:
        """The format of the temp an argmin statement reduces into: the levels
        of the tensor it writes, filled with the identity of min for its
        values and the fill of that tensor for its indices."""
        types = {alias: fmt.element_type for alias, fmt in self.ftypes.items()}
        key = init_value(ffuncs.min.ftype, element_type(statement.arg, types))
        fmt = self.ftypes[statement.tns]
        return with_fill(fmt, (key, fmt.fill_value.value))

    def _lower_argmin(self, statement: Einsum) -> tuple[ntn.NotationStatement, ...]:
        """Reduce the (value, index) tuples of statement into its temp with
        minby, then write the index of each tuple into its tensor."""
        temp = self.argmin_temps[id(statement)]
        op = ntn.Literal(ffuncs.minby)
        (idx,) = reduced_idxs(statement)
        freezes = tuple(
            stmt
            for read in expression_reads(statement.arg)
            for stmt in self._freeze(read)
        )
        fill = ntn.Literal(self.ftypes[temp].fill_value.value)
        reduce = self._loop_nest(statement, None, op, None, temp, idx)
        order = tuple(
            loop
            for loop in statement.get_metadata(LOOP_ORDER)
            if loop in statement.idxs
        )
        copy = Einsum(
            Literal(ffuncs.overwrite),
            statement.tns,
            statement.idxs,
            PointwiseCall(Literal(ffuncs.last), (Access(temp, statement.idxs),)),
            metadata=((LOOP_ORDER, order),),
        )
        return (
            *freezes,
            *self._declare(temp, fill, op),
            reduce,
            *self._lower_statement(copy, None),
        )

    def _lower_statement(
        self, statement: Einsum, init: Any
    ) -> tuple[ntn.NotationStatement, ...]:
        if statement.is_store:
            return self._lower_store(statement)
        if statement.op.val is argmin:
            return self._lower_argmin(statement)
        alias = statement.tns
        op = ntn.Literal(get_op_from_einsum(statement, init, self.ftypes))
        reads = expression_reads(statement.arg)
        written = masked_write(statement)
        if written is not None:
            # A masked write reads its alias only at the entries it skips,
            # which keep their values, so the alias is not read.
            reads = tuple(read for read in reads if read != alias)
        # A statement writing against the storage order of its tensor writes
        # a temp, which takes writes in any order, and the temp is copied
        # into its tensor in storage order.
        temp = self.staged_temps.get(id(statement))
        if statement.is_inplace or written is not None:
            prepare = self._thaw(alias, op)
        elif (
            statement.get_metadata(FULL_OVERWRITE, False)
            and temp is None
            and is_dense(self.ftypes[alias])
            and not _sets_fill(statement, self.ftypes[alias])
        ):
            # The loops write every entry of the dense tensor, so setting
            # it to its fill first would only be an extra pass over it. They
            # overwrite rather than init_write, since Finch skips an
            # init_write of the fill, which leaves the stale value of an
            # undeclared tensor in place.
            op = ntn.Literal(ffuncs.overwrite)
            prepare = self._thaw(alias, op)
        elif init is not None:
            prepare = self._declare(
                alias if temp is None else temp, ntn.Literal(init), op
            )
        else:
            fill = self.ftypes[alias].fill_value
            if not is_dynamic(fill):
                fill = fill.value
            prepare = self._declare(
                alias if temp is None else temp, ntn.Literal(fill), op
            )
        freezes = tuple(stmt for read in reads for stmt in self._freeze(read))
        count = self.counted.get(id(statement))
        if count is not None:
            # The count starts from 0, as the tensor is declared with its fill.
            prepare = (
                *prepare,
                *self._declare(
                    count, ntn.Literal(COUNT_INIT), ntn.Literal(ffuncs.add)
                ),
            )
        if _sets_fill(statement, self.ftypes[alias]):
            # Declaring the tensor already sets every entry to its fill.
            return (*freezes, *prepare)
        if temp is None:
            return (*freezes, *prepare, self._loop_nest(statement, written, op, init))
        copy = Einsum(
            Literal(ffuncs.overwrite),
            alias,
            statement.idxs,
            Access(temp, statement.idxs),
            metadata=((LOOP_ORDER, statement.idxs),),
        )
        return (
            *freezes,
            *prepare,
            self._loop_nest(statement, None, op, init, temp),
            *self._lower_statement(copy, None),
        )

    def _share_extents(
        self,
        block: Statements,
        produces: tuple[Alias, ...],
        ftypes: dict[Alias, TensorFType],
    ) -> None:
        """Measure the dimensions of block which must be equal by the first
        of them."""
        arguments = {
            alias: ftypes[alias] for alias in block_arguments(block, produces)
        }
        representatives: dict[Index, ntn.Variable] = {}
        for alias, names in shape_vars(block, arguments).items():
            for name, dim in zip(names, self.shapes[alias], strict=True):
                if name is not None:
                    self.extents[dim] = representatives.setdefault(name, dim)

    def _localize_scalars(
        self,
        stmts: tuple[ntn.NotationStatement, ...],
        args: dict[Alias, ntn.Variable],
        prologue: list[ntn.NotationStatement],
        produces: tuple[Alias, ...],
    ) -> list[ntn.NotationStatement]:
        """stmts with each 0-d tensor they access inside a loop kept in a
        local scalar, a new argument of the kernel which args, prologue and
        self.ftypes take. See local_scalars."""
        copies_in: list[ntn.NotationStatement] = []
        copies_out: list[ntn.NotationStatement] = []
        for alias, tns_ftype in list(self.ftypes.items()):
            local_ftype = local_scalar_ftype(tns_ftype)
            outer = self.slots[alias]
            if local_ftype is None or not accessed_in_loop(outer, stmts):
                continue
            local = Alias(gensym(f"{alias.name}_local"))
            self.ftypes[local] = local_ftype
            args[local] = ntn.Variable(gensym(local.name), local_ftype)
            self.slots[local] = ntn.Slot(gensym(f"_{local.name}"), local_ftype)
            prologue.append(ntn.Unpack(self.slots[local], args[local]))
            localized = localize(outer, self.slots[local], stmts, alias in produces)
            stmts = localized.stmts
            copies_in.extend(localized.prologue)
            copies_out.extend(localized.epilogue)
        return [*copies_in, *stmts, *copies_out]

    def lower_block(
        self,
        block: Statements,
        produces: tuple[Alias, ...],
        ftypes: dict[Alias, TensorFType],
        inits: tuple[Any, ...],
        counted: dict[int, Alias] | None = None,
    ) -> ntn.Function:
        """Lower block, given the count each statement of counted adds the
        entries it writes which are not fill to, by id."""
        statements = tuple(zip(block, inits, strict=True))
        self.counted = counted or {}
        self.ftypes = dict(ftypes)
        self.slots = {}
        self.shapes = {}
        self.extents = {}
        self.modes = {}
        self.scalars = {}
        self.argmin_temps = {}
        self.staged_temps = {}
        self.temp_outputs = {}
        for statement, init in statements:
            if isinstance(statement, Einsum) and statement.op.val is argmin:
                temp = Alias(gensym(f"{statement.tns.name}_argmin"))
                self.ftypes[temp] = self._argmin_ftype(statement)
                self.argmin_temps[id(statement)] = temp
                self.temp_outputs[temp] = statement.tns
                continue
            if isinstance(statement, Einsum) and _needs_staging(
                statement, self.ftypes[statement.tns]
            ):
                fmt = self.ftypes[statement.tns]
                temp = Alias(gensym(f"{statement.tns.name}_staged"))
                self.ftypes[temp] = fiber_ftype(
                    byte_map_levels(fmt.ndim), fmt.fill_value.value
                )
                self.staged_temps[id(statement)] = temp
                self.temp_outputs[temp] = statement.tns
                continue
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
        self._share_extents(block, produces, ftypes)

        stmts = list(
            fuse_loops(
                tuple(
                    stmt
                    for statement, init in statements
                    for stmt in self._lower_statement(statement, init)
                )
            )
        )
        stmts.extend(stmt for alias in self.ftypes for stmt in self._freeze(alias))
        stmts = self._localize_scalars(tuple(stmts), args, prologue, produces)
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
        cfg = CoreCFGBuilder.build(program)
        for block in cfg.blocks.values():
            if not cfg.is_kernel_block(block):
                continue
            produces = tuple(sorted(live_out[block.id], key=lambda alias: alias.name))
            statements = tuple(block.statements)
            # The block's arguments come first, then the aliases it defines.
            aliases = dict.fromkeys(
                (*block_arguments(statements, produces), *(s.tns for s in statements))
            )
            written = frozenset(s.tns for s in statements)
            statements, inits, returns, block_ftypes, swaps = remove_redundant_copies(
                statements,
                tuple(reduction_init(s, ftypes) for s in statements),
                produces,
                {alias: ftypes[alias] for alias in aliases},
            )
            statements, inits, produced, returns, block_ftypes, counted, inline = (
                count_dense_nnz(
                    statements,
                    inits,
                    produces,
                    returns,
                    block_ftypes,
                    swaps,
                    written,
                    self.registry,
                )
            )
            # The counts set inline are defined by the statements counting
            # them, which block_arguments does not see.
            live_args = tuple(
                alias
                for alias in block_arguments(statements, returns)
                if alias not in inline
            )
            function = self.lower_block(
                statements, returns, block_ftypes, inits, counted
            )
            dims = shape_vars(
                statements, {alias: block_ftypes[alias] for alias in live_args}
            )
            for alias in inline:
                dims.setdefault(alias, ())
            # Short-circuit and local scalars and argmin and staged temps are
            # kernel arguments the block never reads. The temps are shaped like
            # their tensor.
            for alias in self.ftypes.keys() - block_ftypes.keys():
                output = self.temp_outputs.get(alias)
                dims[alias] = () if output is None else dims[output]
            kernels[block.id] = NotationKernel(
                function,
                dict(self.ftypes),
                swapped_live_args(live_args, swaps),
                produced,
                dims,
                swaps,
            )
        return kernels
