from __future__ import annotations

from finch.algebra import (
    FType,
    Tensor,
    ffuncs,
    ftype,
    fixpoint_type,
    init_value,
    promote_type,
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
from finch.symbolic.dataflow import BasicBlock

from ..nodes import (
    Access,
    Alias as GlamAlias,
    Call,
    Einsum,
    Expression,
    Literal as GlamLiteral,
)


class FinchLogicCompiler:
    """Lower the Einsums in a GLAM basic block to one Finch Logic plan."""

    def __init__(self, bindings: dict[GlamAlias, Tensor] | None = None):
        self.element_types = {
            Alias(alias.name): tensor.element_type
            for alias, tensor in (bindings or {}).items()
        }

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
                if op == "full":
                    return arg_types[1]
                if op == "arange":
                    return arg_types[0]
                if op == "equal":
                    return ftype(False)
                if op == "where":
                    return promote_type(arg_types[1], arg_types[2])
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

    def compile(self, block: BasicBlock, live_out: dict[GlamAlias, bool]) -> Plan:
        """Compile an Einsum block and produce the aliases live at its exit."""
        statements = []
        for statement in block.statements:
            if not isinstance(statement, Einsum):
                raise ValueError("FinchLogicCompiler only accepts basic blocks of Einsums")
            statements.append(self._compile_einsum(statement))
        outputs = tuple(
            Alias(alias.name)
            for alias, is_live in sorted(live_out.items(), key=lambda item: item[0].name)
            if is_live
        )
        statements.append(Produces(outputs))
        return Plan(tuple(statements))

    def __call__(self, block: BasicBlock, live_out: dict[GlamAlias, bool]) -> Plan:
        return self.compile(block, live_out)
