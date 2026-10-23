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
    Call,
    Einsum,
    Expression,
    Function,
    Index,
    IndexAssign,
    Literal,
)
from ...ir.formats import with_fill
from ...ir.operators import argmin
from ...passes.cfg_builder import CoreCFGBuilder
from ...passes.core_analyze.identify_masks import MASKS
from ...passes.core_optimize.loop_ordering import LOOP_ORDER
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


def _drop_identity_wheres(
    expression: Expression, key: Any
) -> tuple[Expression, tuple[Expression, ...]]:
    """expression with each where(cond, key, val) or where(cond, val, key) it
    adds replaced by val, and the conditions under which val is taken. Where
    a condition fails, the sum is key, the identity of min, through +."""
    match expression:
        case Call(Literal(op), (cond, Literal(fallback), val)) if (
            op is ffuncs.where and fallback == key
        ):
            return val, (Call(Literal(ffuncs.logical_not), (cond,)),)
        case Call(Literal(op), (cond, val, Literal(fallback))) if (
            op is ffuncs.where and fallback == key
        ):
            return val, (cond,)
        case Call(Literal(op), args) if op is ffuncs.add:
            dropped = [_drop_identity_wheres(arg, key) for arg in args]
            return (
                Call(Literal(op), tuple(arg for arg, _ in dropped)),
                tuple(cond for _, conds in dropped for cond in conds),
            )
    return expression, ()


def _conjunction(conds: tuple[Expression, ...]) -> Expression | None:
    """The logical and of conds, or None if there are none."""
    if not conds:
        return None
    conjunction = conds[0]
    for cond in conds[1:]:
        conjunction = Call(Literal(ffuncs.logical_and), (conjunction, cond))
    return conjunction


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
        # The temp each argmin statement reduces into, by id, and the tensor
        # each temp is written into.
        self.argmin_temps: dict[int, Alias] = {}
        self.argmin_outputs: dict[Alias, Alias] = {}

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
        loops write tns instead, and given index, they write its loop index
        instead of arg."""
        tns = statement.tns if tns is None else tns
        # The extent of each index is measured from the first tensor accessed
        # with it, preferring the tensors read.
        dims: dict[Index, ntn.Variable] = {}
        lhs = Access(tns, statement.idxs)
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
            self.slots[tns],
            ntn.Update(op),
            tuple(loops[idx] for idx in statement.idxs),
        )
        masks = self._get_masks(statement, written, order, loops)
        arg = self._pointwise(
            statement.arg if written is None else written[1], loops
        )
        if index is not None:
            arg = loops[index]
        scalar = self.scalars.get(id(statement))

        # Build the body based on if shortcircuiting is eligiblee
        if scalar is None:
            body = self._write(tns, op, out, arg)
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
                )
            )
        return self._loops(order, loops, dims, body, masks)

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

    def _argmin_ftype(self, statement: Einsum) -> FiberTensorFType:
        """The format of the temp holding the minimum an argmin statement
        finds: the levels of the tensor it writes, filled with the identity
        of min for its values."""
        types = {alias: fmt.element_type for alias, fmt in self.ftypes.items()}
        key = init_value(ffuncs.min.ftype, element_type(statement.arg, types))
        return with_fill(self.ftypes[statement.tns], key)

    def _lower_argmin(self, statement: Einsum) -> tuple[ntn.NotationStatement, ...]:
        """Reduce the arg of statement into its temp with min, then overwrite
        its tensor with each index at which the arg equals that minimum, so
        the last of tied indices is kept. Entries whose minimum is the
        identity of min keep the fill. The comparisons use isequal, since
        kernels run under @fastmath, where comparisons with Inf fail. Terms of
        the arg which are the identity of min under a condition are skipped
        under it instead, as they are never least."""
        temp = self.argmin_temps[id(statement)]
        key = self.ftypes[temp].fill_value.value
        (idx,) = reduced_idxs(statement)
        arg, conds = _drop_identity_wheres(statement.arg, key)
        reduce = Einsum(
            Literal(ffuncs.min), temp, statement.idxs, arg, metadata=statement.metadata
        )
        minimum = Access(temp, statement.idxs)
        reached = _conjunction(
            (
                *conds,
                Call(Literal(ffuncs.same), (arg, minimum)),
                Call(Literal(ffuncs.not_same), (minimum, Literal(key))),
            )
        )
        reads = tuple(
            dict.fromkeys(
                read for expr in (arg, *conds) for read in expression_reads(expr)
            )
        )
        min_op = ntn.Literal(ffuncs.min)
        mask = _conjunction(conds)
        op = ntn.Literal(ffuncs.overwrite)
        fill = ntn.Literal(self.ftypes[statement.tns].fill_value.value)
        return (
            *(stmt for read in reads for stmt in self._freeze(read)),
            *self._declare(temp, ntn.Literal(key), min_op),
            self._loop_nest(reduce, None if mask is None else (mask, arg), min_op, key),
            *self._freeze(temp),
            *self._declare(statement.tns, fill, op),
            self._loop_nest(reduce, (reached, arg), op, None, statement.tns, idx),
        )

    def _lower_statement(
        self, statement: Einsum | IndexAssign, init: Any
    ) -> tuple[ntn.NotationStatement, ...]:
        if isinstance(statement, IndexAssign):
            return self._lower_index_assign(statement)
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
        if statement.is_inplace or written is not None:
            prepare = self._thaw(alias, op)
        elif init is not None:
            prepare = self._declare(alias, ntn.Literal(init), op)
        else:
            fill = self.ftypes[alias].fill_value
            if not is_dynamic(fill):
                fill = fill.value
            prepare = self._declare(alias, ntn.Literal(fill), op)
        freezes = tuple(stmt for read in reads for stmt in self._freeze(read))
        return (*freezes, *prepare, self._loop_nest(statement, written, op, init))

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
        self.argmin_temps = {}
        self.argmin_outputs = {}
        for statement, init in statements:
            if isinstance(statement, Einsum) and statement.op.val is argmin:
                temp = Alias(gensym(f"{statement.tns.name}_argmin"))
                self.ftypes[temp] = self._argmin_ftype(statement)
                self.argmin_temps[id(statement)] = temp
                self.argmin_outputs[temp] = statement.tns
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
            # Short-circuit scalars and argmin temps are kernel arguments the
            # block never reads. Argmin temps are shaped like their tensor.
            for alias in self.ftypes.keys() - block_ftypes.keys():
                output = self.argmin_outputs.get(alias)
                dims[alias] = () if output is None else dims[output]
            kernels[block.id] = NotationKernel(
                function, dict(self.ftypes), live_args, produces, dims
            )
        return kernels
