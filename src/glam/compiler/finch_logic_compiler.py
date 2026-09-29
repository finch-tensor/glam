from __future__ import annotations

from finch.algebra import ffuncs, ftype, init_value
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

    # TODO: this is not the way to handle init values for reductions
    @staticmethod
    def _initial_value(op) -> object:
        if op is ffuncs.overwrite:
            raise ValueError("overwrite Einsums cannot reduce over indices")
        try:
            return init_value(op, ftype(0.0))
        except (AttributeError, NotImplementedError) as error:
            raise ValueError(f"Cannot infer an initial value for {op}") from error

    def _compile_einsum(self, einsum: Einsum) -> Query:
        arg = self._compile_expression(einsum.arg)
        output_fields = tuple(Field(index.name) for index in einsum.idxs)
        reduction_fields = tuple(
            field for field in arg.fields() if field not in output_fields
        )

        if reduction_fields:
            rhs: LogicExpression = Aggregate(
                Literal(einsum.op.val),
                Literal(self._initial_value(einsum.op.val)),
                arg,
                reduction_fields,
            )
        else:
            rhs = arg

        return Query(Alias(einsum.tns.name), Reorder(rhs, output_fields))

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
