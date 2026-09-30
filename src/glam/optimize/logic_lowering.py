from __future__ import annotations

from typing import Any

from finch.algebra import Tensor

from ..analyze.cfg_builder import glam_build_cfg
from ..analyze.liveness_analysis import LivenessAnalysis
from ..backend.logic_compiler import FinchLogicCompiler
from ..nodes import (
    Body,
    Break,
    Continue,
    Einsum,
    ForLoop,
    Function,
    IfElse,
    Node,
    OpaqueFinchLogicPlan,
    Return,
    While,
)


class FinchLogicLowering:
    """Replace CFG Einsum blocks with opaque Finch Logic plans."""

    def __call__(self, program: Function, args: tuple[Any, ...] = ()) -> Function:
        if len(args) != len(program.args):
            raise TypeError(
                f"{program.name.val} expects {len(program.args)} arguments, got {len(args)}"
            )
        if any(not isinstance(arg, Tensor) for arg in args):
            raise TypeError("FinchLogicLowering arguments must be Finch tensors")
        bindings = dict(zip(program.args, args, strict=True))
        cfg = glam_build_cfg(program)
        liveness = LivenessAnalysis(cfg)
        liveness.analyze()
        lowerer = FinchLogicCompiler(bindings)
        plans_by_first_statement: dict[int, OpaqueFinchLogicPlan] = {}
        lowered_statements: set[int] = set()

        for block in cfg.blocks.values():
            if not block.statements or not all(
                isinstance(statement, Einsum) for statement in block.statements
            ):
                continue
            plan = lowerer(block, liveness.input_states[block.id])
            plans_by_first_statement[id(block.statements[0])] = OpaqueFinchLogicPlan(
                plan
            )
            lowered_statements.update(id(statement) for statement in block.statements)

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
                    raise RuntimeError("Einsum was not assigned to a CFG basic block")
                case _:
                    raise NotImplementedError(
                        f"Cannot lower {type(node).__name__} to Finch Logic"
                    )

        return Function(program.name, program.args, lower_body(program.body))
