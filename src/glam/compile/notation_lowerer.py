"""Lower a Finch Logic plan of the Logic IR to a Finch Notation kernel.

Each query of a plan becomes one loop nest. A plan is lowered in three steps:

1. Aggregates nested inside a query are isolated into their own queries.
2. The plan is renamed so that no query overwrites a tensor that is bound
   before the plan or that the query reads. Such a query writes a fresh
   tensor instead, which is returned in place of the original alias, so the
   kernel never modifies the tensors it is passed.
3. The tensors the plan defines are given dense formats, and each query is
   lowered to a loop nest whose loop order keeps reads concordant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from finch import finch_notation as ntn
from finch.algebra import (
    AbstractFill,
    FType,
    TensorFType,
    TupleFType,
    as_fill,
    ffuncs,
    ftype,
    is_dynamic,
)
from finch.autoschedule.factorizer.optimize import isolate_aggregates
from finch.autoschedule.loop_orderer import CycleInFields, toposort
from finch.autoschedule.util import flatten_plans
from finch.codegen import NumpyBufferFType
from finch.compile.lower import make_extent
from finch.finch_assembly import AssemblyKernelFType
from finch.finch_logic import compute_shape_vars
from finch.symbolic import PostOrderDFS, gensym
from finch.tensor import BufferizedNDArrayFType

from ..ir.logic_nodes import (
    Aggregate,
    Alias,
    Field,
    Literal,
    LogicExpression,
    LogicStatement,
    MapJoin,
    Plan,
    Produces,
    Query,
    QueryInto,
    Reorder,
    Table,
    plan_arguments,
)


@dataclass
class LoweredPlan:
    """A plan lowered to a Finch Notation module with a single main function.

    The function takes one tensor for each alias in arguments, in order, and
    returns the tensors of produced, which have the formats of
    produced_ftypes. Aliases that are not arguments of the original plan are
    written before they are read.
    """

    module: ntn.Module
    arguments: dict[Alias, TensorFType]
    produced: tuple[Alias, ...]
    produced_ftypes: dict[Alias, TensorFType]
    shape_vars: dict[Alias, tuple[Field | None, ...]]


def _reads(node: LogicExpression) -> tuple[Alias, ...]:
    return tuple(
        dict.fromkeys(n.tns for n in PostOrderDFS(node) if isinstance(n, Table))
    )


def _rename_reads(node: LogicExpression, current: dict[Alias, Alias]):
    match node:
        case Table(Alias() as alias, idxs):
            return Table(current.get(alias, alias), idxs)
        case MapJoin(op, args):
            return MapJoin(op, tuple(_rename_reads(arg, current) for arg in args))
        case Aggregate(op, init, arg, idxs):
            return Aggregate(op, init, _rename_reads(arg, current), idxs)
        case Literal():
            return node
        case _:
            raise NotImplementedError(
                f"Cannot lower {type(node).__name__} to Finch Notation"
            )


def _rename_writes(
    bodies: tuple[LogicStatement, ...], arguments: tuple[Alias, ...]
) -> tuple[tuple[LogicStatement, ...], dict[Alias, Alias]]:
    """Rename the writes of bodies so that each tensor is written by one query,
    after which only in-place updates that don't read it may update it.
    Arguments of the plan are never written.

    Returns the renamed bodies and the alias holding the final value of each
    alias the bodies write.
    """
    current: dict[Alias, Alias] = {}
    defined: set[Alias] = set()

    def fresh(alias: Alias) -> Alias:
        if alias in arguments or alias in defined:
            alias = Alias(gensym(alias.name))
        defined.add(alias)
        return alias

    renamed_bodies: list[LogicStatement] = []
    for body in bodies:
        match body:
            case Query(Table(Alias() as alias, idxs), rhs):
                rhs = _rename_reads(rhs, current)
                current[alias] = fresh(alias)
                renamed_bodies.append(Query(Table(current[alias], idxs), rhs))
            case QueryInto(Table(Alias() as alias, idxs), op, rhs):
                previous = current.get(alias, alias)
                rhs = _rename_reads(rhs, current)
                if previous not in defined or previous in _reads(rhs):
                    # The update starts from a copy of the previous value.
                    current[alias] = fresh(alias)
                    renamed_bodies.append(
                        Query(Table(current[alias], idxs), Table(previous, idxs))
                    )
                renamed_bodies.append(QueryInto(Table(current[alias], idxs), op, rhs))
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(body).__name__} to Finch Notation"
                )
    return tuple(renamed_bodies), current


def _dense_ftype(
    fill: AbstractFill, shape_type: tuple[FType | None, ...]
) -> TensorFType:
    """The format of a tensor a plan defines."""
    fill_ftype = ftype(fill.dtype if isinstance(fill, np.ndarray) else fill)
    dims = tuple(ftype(np.intp) if dim is None else dim for dim in shape_type)
    return BufferizedNDArrayFType(
        buffer_type=NumpyBufferFType(fill_ftype),
        ndim=len(dims),
        dimension_type=TupleFType.from_tuple(dims),
        fill_value=fill,
    )


def _defined_ftypes(
    bodies: tuple[LogicStatement, ...], arguments: dict[Alias, TensorFType]
) -> dict[Alias, TensorFType]:
    """The formats of the arguments and of the tensors bodies define. A tensor
    takes the fill of the last query that writes it."""
    fills = {alias: ftype.fill_value for alias, ftype in arguments.items()}
    shape_types = {alias: ftype.shape_type for alias, ftype in arguments.items()}
    for body in bodies:
        match body:
            case Query(Table(alias, idxs), rhs):
                fills[alias] = as_fill(rhs.fill_value(fills))
                shape_types[alias] = Reorder(rhs, idxs).shape_type(shape_types)
            case QueryInto():
                query = body.as_query()
                fills[query.lhs.tns] = as_fill(query.rhs.fill_value(fills))
    ftypes = dict(arguments)
    for alias in shape_types.keys() - arguments.keys():
        ftypes[alias] = _dense_ftype(fills[alias], shape_types[alias])
    return ftypes


def _loop_order(lhs: Table, rhs: LogicExpression) -> tuple[Field, ...]:
    """Order the loops so every read, and if possible the write, visits its
    fields in storage order."""
    fields = (*lhs.idxs, *(idx for idx in rhs.fields() if idx not in lhs.idxs))
    reads = [
        [idx for idx in node.idxs if idx in fields]
        for node in PostOrderDFS(rhs)
        if isinstance(node, Table)
    ]
    singletons = [[idx] for idx in fields]
    # Dense outputs may be written in any order, but reads which conflict are
    # left for Finch to handle.
    for chains in ([*reads, list(lhs.idxs)], reads):
        try:
            return toposort([*chains, *singletons])
        except CycleInFields:
            continue
    return fields


class NotationLowerer:
    """Lower a Logic IR plan to a Finch Notation module."""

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
        self, ex: LogicExpression, loops: dict[Field, ntn.Variable]
    ) -> ntn.NotationExpression:
        match ex:
            case MapJoin(Literal(op), args):
                return ntn.Call(
                    ntn.Literal(op), tuple(self._pointwise(arg, loops) for arg in args)
                )
            case Table(Alias() as alias, idxs):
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
        self, lhs: Table, op: ntn.Literal, rhs: LogicExpression
    ) -> ntn.NotationStatement:
        """Loops over the fields of lhs and rhs that fold rhs into lhs with op."""
        # The extent of each field is measured from the first tensor accessed
        # with it, preferring the tensors read.
        dims: dict[Field, ntn.Variable] = {}
        for node in (*PostOrderDFS(rhs), lhs):
            if isinstance(node, Table):
                for idx, dim in zip(node.idxs, self.shapes[node.tns], strict=True):
                    dims.setdefault(idx, dim)
        order = _loop_order(lhs, rhs)
        loops = {
            idx: ntn.Variable(gensym(idx.name), dims[idx].result_type) for idx in order
        }
        body: ntn.NotationStatement = ntn.Increment(
            ntn.Access(
                self.slots[lhs.tns],
                ntn.Update(op),
                tuple(loops[idx] for idx in lhs.idxs),
            ),
            self._pointwise(rhs, loops),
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

    def _lower_body(self, body: LogicStatement) -> tuple[ntn.NotationStatement, ...]:
        match body:
            case Query(lhs, Aggregate(Literal(op), Literal(init), rhs, _)):
                init, op = ntn.Literal(init), ntn.Literal(op)
                prepare = self._declare(lhs.tns, init, op)
            case Query(lhs, rhs):
                if any(idx not in lhs.idxs for idx in rhs.fields()):
                    raise ValueError(f"{lhs.tns.name} reduces without an aggregate")
                init = self._fill_literal(lhs.tns)
                op = ntn.Literal(
                    ffuncs.overwrite
                    if is_dynamic(init.val)
                    else ffuncs.init_write(init.val)
                )
                prepare = self._declare(lhs.tns, init, op)
            case QueryInto(lhs, Literal() as op, rhs):
                prepare = self._thaw(lhs.tns, op)
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(body).__name__} to Finch Notation"
                )
        freezes = tuple(stmt for read in _reads(rhs) for stmt in self._freeze(read))
        return (*freezes, *prepare, self._loop_nest(lhs, op, rhs))

    def __call__(self, plan: Plan, arguments: dict[Alias, TensorFType]) -> LoweredPlan:
        """Lower plan.

        plan: plan to lower
        arguments: format of each alias the plan reads before defining it
        """
        bodies = flatten_plans(isolate_aggregates(plan)).bodies
        *bodies, produces = bodies
        if not isinstance(produces, Produces):
            raise ValueError("The last body of a plan must be a Produces node")
        bodies, current = _rename_writes(tuple(bodies), plan_arguments(plan))
        self.ftypes = _defined_ftypes(bodies, arguments)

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

        stmts = [stmt for body in bodies for stmt in self._lower_body(body)]
        stmts.extend(stmt for alias in self.ftypes for stmt in self._freeze(alias))
        stmts.extend(
            ntn.Repack(self.slots[alias], args[alias]) for alias in self.ftypes
        )
        returned = ntn.Call(
            ntn.Literal(ffuncs.make_tuple),
            tuple(args[current.get(alias, alias)] for alias in produces.args),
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
        return LoweredPlan(
            ntn.Module((function,)),
            self.ftypes,
            tuple(produces.args),
            {
                alias: self.ftypes[current.get(alias, alias)]
                for alias in produces.args
            },
            compute_shape_vars(Plan((*bodies, produces)), arguments),
        )
