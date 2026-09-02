from __future__ import annotations

from finch.symbolic.dataflow import BasicBlock, ControlFlowGraph

from ..nodes import (
    Assign,
    NumberedStatement,
    Subscript,
    Variable,
)
from .liveness_analysis import get_variables_in_stmt
from .loop_info import LoopInfo
from .reaching_definitions import ReachingDefinitionsAnalysis


class LoopInvariantAnalysis:
    """
    Iterative loop invariant analysis pass using Reaching Definitions and LoopInfo.

    Loops through basic blocks in the CFG. For each basic block inside a loop,
    if a statement's RHS operands are literals or reaching definitions from outside
    the loop (or already marked invariant statements in the loop), marks that
    statement as loop invariant. Repeats until no further invariants are found.
    """

    def __init__(self, cfg: ControlFlowGraph) -> None:
        self.cfg = cfg
        self.reaching_defs = ReachingDefinitionsAnalysis(cfg)
        self.reaching_defs.analyze()
        self.loop_info = LoopInfo(cfg)

        self.invariant_stmts: set[int] = set()
        self.invariant_vars: dict[str, set[Variable]] = {
            b.id: set() for b in cfg.blocks.values()
        }
        self.variant_vars: dict[str, set[Variable]] = {
            b.id: set() for b in cfg.blocks.values()
        }
        self._analyze()

    def _analyze(self) -> None:
        # Repeat until no new statements are identified as invariant
        changed = True
        while changed:
            changed = False
            for block in self.cfg.blocks.values():
                loop = self.loop_info.get_loop_for(block)
                if loop is None:
                    continue

                for stmt in block.statements:
                    match stmt:
                        case NumberedStatement(Assign(lhs, rhs), sid):
                            if sid in self.invariant_stmts:
                                continue

                            rhs_vars = get_variables_in_stmt(rhs)
                            if isinstance(lhs, Subscript):
                                rhs_vars = rhs_vars | get_variables_in_stmt(
                                    lhs.slice
                                )

                            all_operands_invar = True
                            for v in rhs_vars:
                                defs = self.reaching_defs.input_states[
                                    block.id
                                ].get(v, set())
                                if not defs:
                                    continue
                                for d in defs:
                                    # Definition from outside the loop or already marked invariant
                                    d_outside = not loop.contains(d.block_id)
                                    d_invar = d.sid in self.invariant_stmts
                                    if not (d_outside or d_invar):
                                        all_operands_invar = False
                                        break
                                if not all_operands_invar:
                                    break

                            if all_operands_invar:
                                self.invariant_stmts.add(sid)
                                changed = True
                        case _:
                            pass

        # Populate per-block invariant and variant variable mappings
        for block in self.cfg.blocks.values():
            loop = self.loop_info.get_loop_for(block)
            invar_set: set[Variable] = set()
            variant_set: set[Variable] = set()

            for v, defs in self.reaching_defs.input_states[block.id].items():
                if loop is None:
                    invar_set.add(v)
                else:
                    is_inv = True
                    for d in defs:
                        d_outside = not loop.contains(d.block_id)
                        d_invar = d.sid in self.invariant_stmts
                        if not (d_outside or d_invar):
                            is_inv = False
                            break
                    if is_inv:
                        invar_set.add(v)
                    else:
                        variant_set.add(v)

            self.invariant_vars[block.id] = invar_set
            self.variant_vars[block.id] = variant_set

    def is_statement_invariant(self, sid: int) -> bool:
        """Check if a statement ID was determined to be loop invariant."""
        return sid in self.invariant_stmts

    def is_variable_invariant(
        self, var: Variable, block: BasicBlock | str
    ) -> bool:
        """Check if a variable is invariant at the input to the specified block."""
        bid = block.id if isinstance(block, BasicBlock) else block
        return var in self.invariant_vars.get(bid, set())
