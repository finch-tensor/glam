from __future__ import annotations

from finch.algebra import (
    FType,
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
from finch.finch_logic.nodes import LogicExpression, LogicStatement

from ..passes.cfg_builder import glam_build_cfg
from ..passes.core_analyze.liveness_analysis import LivenessAnalysisPass
from ..passes.passes import PassContext
from ..ir.glam_op import EagerGlamOp
from ..ir import logic_nodes as lgc
from ..ir.glam_nodes import (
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
    Return,
    While,
)


class FinchLogicLowerer:
    """Lower a Glam IR function to the Logic IR.

    Each basic block of ordinary Einsums becomes one Finch Logic ``Plan``.
    Eager-only Einsums become ``EagerQuery`` statements, and Glam control
    flow becomes the equivalent Logic IR control flow.
    """

    def __init__(self):
        self.element_types: dict[Alias, FType] = {}

    @staticmethod
    def _is_eager_only_statement(statement: Einsum) -> bool:
        return (
            isinstance(statement.arg, Call)
            and isinstance(statement.arg.op.val, EagerGlamOp)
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
                if isinstance(op, EagerGlamOp):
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

    def _compile_eager_einsum(self, einsum: Einsum) -> lgc.EagerQuery:
        """Lower an eager-only Einsum to an EagerQuery for the interpreter."""
        if einsum.op.val is not ffuncs.overwrite:
            raise ValueError("Eager-only operations must be overwrite assignments")
        self.element_types[Alias(einsum.tns.name)] = self._expression_type(einsum.arg)
        call = self._compile_expression(einsum.arg)
        if not isinstance(call, MapJoin):
            raise ValueError("Eager-only operations must call an eager operation")
        return lgc.EagerQuery(
            Table(Alias(einsum.tns.name), tuple(Field(idx.name) for idx in einsum.idxs)),
            call.op,
            call.args,
        )

    def __call__(self, program: Function, context: PassContext) -> lgc.Function:
        """Lower ``program`` using the runtime arguments in ``context``.

        ``LivenessAnalysisPass`` must already have run on ``program``.
        """
        args = context.args or ()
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
        live_out: dict[int, frozenset[GlamAlias]] = context.get_result(
            LivenessAnalysisPass
        )
        lowered_by_first_statement: dict[int, LogicStatement] = {}
        lowered_statements: set[int] = set()

        # Blocks are visited in CFG order so element types are known before
        # the blocks that read them are compiled.
        for block in cfg.blocks.values():
            if not block.statements or not all(
                isinstance(statement, Einsum) for statement in block.statements
            ):
                continue
            statements = tuple(block.statements)
            if any(self._is_eager_only_statement(statement) for statement in statements):
                # The CFG builder gives each eager-only Einsum its own block.
                (statement,) = statements
                lowered: LogicStatement = self._compile_eager_einsum(statement)
            else:
                lowered = self._compile_statements(
                    statements, set(live_out[id(statements[0])])
                )
            lowered_by_first_statement[id(statements[0])] = lowered
            lowered_statements.update(id(statement) for statement in statements)

        def lower_bodies(bodies: tuple[Node, ...]) -> tuple[lgc.LogicNode, ...]:
            lowered_body: list[lgc.LogicNode] = []
            for statement in bodies:
                replacement = lowered_by_first_statement.get(id(statement))
                if replacement is not None:
                    lowered_body.append(replacement)
                elif id(statement) not in lowered_statements:
                    lowered_body.extend(lower_node(statement))
            return tuple(lowered_body)

        def lower_node(node: Node) -> tuple[lgc.LogicNode, ...]:
            match node:
                case Body(bodies):
                    return lower_bodies(bodies)
                case While(cond, bodies):
                    return (
                        lgc.While(self._compile_expression(cond), lower_bodies(bodies)),
                    )
                case ForLoop(index, iterable, bodies):
                    return (
                        lgc.ForLoop(
                            Field(index.name),
                            self._compile_expression(iterable),
                            lower_bodies(bodies),
                        ),
                    )
                case IfElse(cond, if_bodies, else_bodies):
                    return (
                        lgc.IfElse(
                            self._compile_expression(cond),
                            lower_bodies(if_bodies),
                            lower_bodies(else_bodies),
                        ),
                    )
                case Return(args):
                    return (lgc.Return(tuple(Alias(arg.name) for arg in args)),)
                case Break():
                    return (lgc.Break(),)
                case Continue():
                    return (lgc.Continue(),)
                case Einsum():
                    raise RuntimeError("Einsum was not assigned to a CFG basic block")
                case _:
                    raise NotImplementedError(
                        f"Cannot lower {type(node).__name__} to Finch Logic"
                    )

        return lgc.Function(
            Literal(program.name.val),
            tuple(Alias(arg.name) for arg in program.args),
            lower_bodies(program.body.bodies),
        )
