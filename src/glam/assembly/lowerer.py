from ..frontend import nodes as frontend
from . import nodes as assembly
from ..stages.errors import Glam2FinchLogicLowererError
import finchlite.finch_einsum.nodes as fl
import finchlite.finch_logic as lgc
from ..stages.preprocess import CfgNode

from finch.tensor import FinchJLTensor


class GlamAssemblyLowerer:
    """Lowerer for converting Glam AST to assembly."""

    def __init__(self, scheduler: lgc.LogicEvaluator):
        self.scheduler = scheduler

    def _lower_einsum_to_finch_logic(self, expr) -> lgc.LogicNode:
        """Helper function to translate a Glam expression to a Finch logic expression."""
        match expr:
            case frontend.Literal(val):
                return lgc.Literal(val)
            case frontend.Index(name):
                return lgc.Field(name)
            case frontend.Alias(name):
                return lgc.Alias(name)
            case frontend.Access(tns, idxs):
                return lgc.Table(
                    self._lower_einsum_to_finch_logic(tns),
                    tuple([self._lower_einsum_to_finch_logic(idx) for idx in idxs]),
                )
            case frontend.Call(op, args):
                return lgc.MapJoin(
                    self._lower_einsum_to_finch_logic(op),
                    tuple([self._lower_einsum_to_finch_logic(arg) for arg in args]),
                )
            case frontend.Einsum(op, is_inplace, tns, idxs, arg):
                idx_to_reduce = [idx for idx in arg.get_idxs() if idx not in idxs]

                # TODO: handle case when init is not 0
                # TODO: handle inplace case
                # TODO: handle overwrite case
                init = 0
                return lgc.Query(
                    self._lower_einsum_to_finch_logic(tns),
                    lgc.Aggregate(
                        self._lower_einsum_to_finch_logic(op),
                        lgc.Literal(init),
                        self._lower_einsum_to_finch_logic(arg),
                        tuple(
                            [
                                self._lower_einsum_to_finch_logic(idx)
                                for idx in idx_to_reduce
                            ]
                        ),
                    ),
                )
            case _:
                raise Glam2FinchLogicLowererError(
                    f"_lower_einsum_to_finch_logic encounted an unrecognized node: {type(expr)}"
                )

    def _lower_to_glam_assembly(
        self,
        root: frontend.GlamNode,
        bindings: dict[fl.Alias, FinchJLTensor],
        cfg_nodes_map: dict[frontend.EinsumBasicBlock, CfgNode],
    ) -> assembly.GlamAssemblyNode:
        """Helper function to recursively lower a Glam AST from frontend to assembly nodes."""
        match root:
            case frontend.Function(func_name, args, body):
                return assembly.Function(
                    func_name,
                    args,
                    self._lower_to_glam_assembly(body, bindings, cfg_nodes_map),
                )
            case frontend.Body(bodies):
                return assembly.Body(
                    tuple(
                        [
                            self._lower_to_glam_assembly(body, bindings, cfg_nodes_map)
                            for body in bodies
                        ]
                    )
                )
            case frontend.Loop(cond, bodies):
                return assembly.Loop(
                    self._lower_to_glam_assembly(cond, bindings, cfg_nodes_map),
                    tuple(
                        [
                            self._lower_to_glam_assembly(body, bindings, cfg_nodes_map)
                            for body in bodies
                        ]
                    ),
                )
            case frontend.Produces(args):
                return assembly.Produces(args)
            case frontend.Literal(val):
                return assembly.Literal(val)
            case frontend.Alias(name):
                return assembly.Alias(name)
            case frontend.Index(name):
                return assembly.Index(name)
            case frontend.Access(tns, idxs):
                return assembly.Access(
                    self._lower_to_glam_assembly(tns, bindings, cfg_nodes_map),
                    tuple(
                        [
                            self._lower_to_glam_assembly(idx, bindings, cfg_nodes_map)
                            for idx in idxs
                        ]
                    ),
                )
            case frontend.Call(op, args):
                return assembly.Call(
                    self._lower_to_glam_assembly(op, bindings, cfg_nodes_map),
                    tuple(
                        [
                            self._lower_to_glam_assembly(arg, bindings, cfg_nodes_map)
                            for arg in args
                        ]
                    ),
                )
            case frontend.EinsumBasicBlock(bodies):
                lgc_stmt = []
                for body in bodies:
                    lgc_stmt.append(self._lower_einsum_to_finch_logic(body))

                # Identify all tensors defined in this block that are live outside the block.
                live_tns_defn_list = [
                    assembly.Alias(tns_name)
                    for tns_name in set.intersection(
                        cfg_nodes_map[root].live_out, cfg_nodes_map[root].defn
                    )
                ]

                # Add the produces section and compile the logic program
                lgc_stmt.append(lgc.Produces(tuple(live_tns_defn_list)))
                kernel = self.scheduler(lgc.Plan(tuple(lgc_stmt)))

                return assembly.Kernel(
                    kernel,
                    tuple(
                        [
                            assembly.Alias(tns_name)
                            for tns_name in cfg_nodes_map[root].use
                        ]
                    ),
                )
            case _:
                raise Glam2FinchLogicLowererError(
                    f"_lower_to_glam_assembly encounted an unrecognized node: {type(root)}"
                )

    def __call__(
        self,
        root: frontend.Function,
        bindings: dict[fl.Alias, FinchJLTensor],
        cfg_nodes_list: list[CfgNode],
    ) -> assembly.Function:
        cfg_nodes_map = {cfg_node.basic_block: cfg_node for cfg_node in cfg_nodes_list}
        return self._lower_to_glam_assembly(root, bindings, cfg_nodes_map)
