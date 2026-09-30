from __future__ import annotations

from typing import Any

from finch.algebra import (
    FType,
    StaticFill,
    Tensor,
    ffuncs,
    ftype,
    fixpoint_type,
    init_value,
    return_type,
)
from finch.finch_logic import (
    Aggregate,
    Alias,
    Field,
    Literal,
    MapJoin,
    Plan,
    Produces,
    Query,
    Reorder,
    Table,
)
from finch.finch_logic.nodes import LogicExpression
from ..analyze.cfg_builder import glam_build_cfg
from ..analyze.fill_analysis import FillAnalysis
from ..analyze.liveness_analysis import LivenessAnalysis
from ..ir.metadata import STATIC_FILL
from ..ir.op import _EagerOnlyOp, _GlamOp
from ..ir.nodes import (
    Access,
    Alias as GlamAlias,
    Body,
    Break,
    Call,
    Continue,
    Einsum,
    Expression,
    ForLoop,
    Function,
    IfElse,
    Literal as GlamLiteral,
    Node,
    OpaqueFinchLogicPlan,
    Return,
    While,
)


class FinchLogicLowerer:
    """Lower a GLAM function's Einsum blocks to Finch Logic plans."""

    def __init__(self):
        self.element_types: dict[Alias, FType] = {}

    @staticmethod
    def _is_eager_only_statement(statement: Einsum) -> bool:
        return (
            isinstance(statement.arg, Call)
            and isinstance(statement.arg.op.val, _EagerOnlyOp)
        )

    def _compile_expression(self, expression: Expression) -> LogicExpression:
        match expression:
            case GlamLiteral(value):
                return Literal(value)
            case Access(tns, idxs):
                return Table(Alias(tns.name), tuple(Field(index.name) for index in idxs))
            case Call(op, args):
                return MapJoin(
                    Literal(op.val),
                    tuple(self._compile_expression(arg) for arg in args),
                )
            case _:
                raise NotImplementedError(
                    f"Cannot lower {type(expression).__name__} to Finch Logic"
                )

    @staticmethod
    def _initial_value(op, element_type) -> object:
        if op is ffuncs.overwrite:
            raise ValueError("overwrite Einsums cannot reduce over indices")
        return init_value(op.ftype, element_type)

    # TODO: We should support all array API operators here, right now
    # we support just those needed for active sets
    def _expression_type(self, expression: Expression) -> FType:
        match expression:
            case GlamLiteral(value):
                return ftype(value)
            case Access(tns, _):
                return self.element_types[Alias(tns.name)]
            case Call(GlamLiteral(op), args):
                arg_types = tuple(self._expression_type(arg) for arg in args)
                if isinstance(op, _GlamOp):
                    return op.element_type(arg_types)
                return return_type(op.ftype, *arg_types)
            case _:
                raise NotImplementedError(
                    f"Cannot infer the type of {type(expression).__name__}"
                )

    def _compile_einsum(self, einsum: Einsum) -> Query:
        arg = self._compile_expression(einsum.arg)
        element_type = self._expression_type(einsum.arg)
        output_fields = tuple(Field(index.name) for index in einsum.idxs)
        reduction_fields = tuple(
            field for field in arg.fields() if field not in output_fields
        )

        if reduction_fields:
            init = self._initial_value(einsum.op.val, element_type)
            rhs: LogicExpression = Aggregate(
                Literal(einsum.op.val),
                Literal(init),
                arg,
                reduction_fields,
            )

            # After a reduction the element type can differ from the arg
            # element type, so we calculate the result element type.
            element_type = fixpoint_type(einsum.op.val.ftype, init, element_type)
        else:
            rhs = arg

        self.element_types[Alias(einsum.tns.name)] = element_type
        return Query(
            Table(Alias(einsum.tns.name), output_fields),
            Reorder(rhs, output_fields),
        )

    def _compile_statements(
        self, statements: tuple[Einsum, ...], live_out: set[GlamAlias]
    ) -> Plan:
        """Compile adjacent ordinary Einsums and produce their live aliases."""
        queries = []
        for statement in statements:
            queries.append(self._compile_einsum(statement))
        outputs = tuple(
            Alias(alias.name)
            for alias in sorted(live_out, key=lambda alias: alias.name)
        )
        queries.append(Produces(outputs))
        return Plan(tuple(queries))

    def __call__(self, program: Function, args: tuple[Any, ...] = ()) -> Function:
        if len(args) != len(program.args):
            raise TypeError(
                f"{program.name.val} expects {len(program.args)} arguments, got {len(args)}"
            )
        if any(not isinstance(arg, Tensor) for arg in args):
            raise TypeError("FinchLogicLowerer arguments must be Finch tensors")

        bindings = dict(zip(program.args, args, strict=True))
        self.element_types = {
            Alias(alias.name): tensor.element_type for alias, tensor in bindings.items()
        }
        cfg = glam_build_cfg(program)
        liveness = LivenessAnalysis(cfg)
        liveness.analyze()
        fills = FillAnalysis(cfg, bindings)
        fills.analyze()
        plans_by_first_statement: dict[int, OpaqueFinchLogicPlan] = {}
        lowered_statements: set[int] = set()

        for block in cfg.blocks.values():
            if not block.statements or not all(
                isinstance(statement, Einsum) for statement in block.statements
            ):
                continue
            statements = tuple(block.statements)
            eager_statements = tuple(
                statement
                for statement in statements
                if self._is_eager_only_statement(statement)
            )
            if eager_statements:
                for statement in eager_statements:
                    self.element_types[Alias(statement.tns.name)] = self._expression_type(
                        statement.arg
                    )
                continue

            plan = self._compile_statements(
                statements, set(liveness.input_states[block.id])
            )
            block_fills = fills.fills_after_block(block)
            static_fills = tuple(
                (alias.name, block_fills[GlamAlias(alias.name)])
                for alias in plan.bodies[-1].args
                if isinstance(block_fills.get(GlamAlias(alias.name)), StaticFill)
            )
            metadata = ((STATIC_FILL, static_fills),) if static_fills else ()
            plans_by_first_statement[id(statements[0])] = OpaqueFinchLogicPlan(
                plan, metadata=metadata
            )
            lowered_statements.update(id(statement) for statement in statements)

        def lower_body(body: Body) -> Body:
            lowered_body: list[Node] = []
            for statement in body.bodies:
                replacement = plans_by_first_statement.get(id(statement))
                if replacement is not None:
                    lowered_body.append(replacement)
                elif id(statement) not in lowered_statements:
                    lowered_body.append(lower_node(statement))
            return Body(tuple(lowered_body))

        def lower_node(node: Node) -> Node:
            match node:
                case Body():
                    return lower_body(node)
                case While(cond, bodies):
                    return While(cond, lower_body(Body(bodies)).bodies)
                case ForLoop(index, iterable, bodies):
                    return ForLoop(index, iterable, lower_body(Body(bodies)).bodies)
                case IfElse(cond, if_bodies, else_bodies):
                    return IfElse(
                        cond,
                        lower_body(Body(if_bodies)).bodies,
                        lower_body(Body(else_bodies)).bodies,
                    )
                case Return() | Break() | Continue() | OpaqueFinchLogicPlan():
                    return node
                case Einsum():
                    if self._is_eager_only_statement(node):
                        fill = fills.fill_after(node)
                        static_fill = fill if isinstance(fill, StaticFill) else None
                        metadata = ((STATIC_FILL, static_fill),) if static_fill else ()
                        return Einsum(
                            node.op, node.tns, node.idxs, node.arg, metadata=metadata
                        )
                    raise RuntimeError("Einsum was not assigned to a CFG basic block")
                case _:
                    raise NotImplementedError(
                        f"Cannot lower {type(node).__name__} to Finch Logic"
                    )

        return Function(program.name, program.args, lower_body(program.body))
