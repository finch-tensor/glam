from ..frontend.nodes import (
    Body,
    Loop,
    Einsum,
    EinsumBasicBlock,
    Function,
    GlamNode,
    Produces,
    Alias,
    Access,
)
from ..symbolic.rewriters import Rewrite, PostWalk
from .utils import get_tns_in_expr
from .errors import PreprocessError
from ..symbolic.environment import Namespace
from ..frontend.op import overwrite


class CfgNode:
    """A node in the control flow graph, which corresponds to a basic block in the Glam IR."""

    def __init__(self, basic_block: EinsumBasicBlock):
        self.basic_block = basic_block
        self.children: list[CfgNode] = []
        self.parents: list[CfgNode] = []

        # Metadata for liveness analysis
        self.use: set[str] = set()
        self.defn: set[str] = set()
        self.live_in: set[str] = set()
        self.live_out: set[str] = set()

        # Computing use and defn sets
        # defn: all tensors that are initialized in the block
        # use: all upward exposed tensors that are used in the block
        for stmt in basic_block.bodies:
            output_tns_set = {tns.name for tns in get_tns_in_expr(stmt.arg)}

            # If the statement occurs inplace add the tensor being written into as well
            # since its being read from.
            if stmt.is_inplace:
                output_tns_set.add(stmt.tns.name)

            self.use = set.union(self.use, output_tns_set.difference(self.defn))
            self.defn.add(stmt.tns.name)


def _construct_cfg(root: GlamNode, namespace: Namespace) -> list[CfgNode]:
    """
    Constructs a control flow graph from the Glam IR.
    Returns a list of CFG nodes in topological order.
    """
    match root:

        case Function(_, _, Body(bodies)):
            cfg_nodes: list[CfgNode] = []

            for body in bodies:
                successor_cfg_nodes = _construct_cfg(body, namespace)

                # Add a forward edge to successor
                if len(cfg_nodes) > 0:
                    cfg_nodes[-1].children.append(successor_cfg_nodes[0])
                    successor_cfg_nodes[0].parents.append(cfg_nodes[-1])

                cfg_nodes.extend(successor_cfg_nodes)

            return cfg_nodes

        case Loop(cond, bodies):
            cfg_nodes: list[CfgNode] = []

            for body in bodies:
                successor_cfg_nodes = _construct_cfg(body, namespace)

                # Add a forward edge to successor
                if len(cfg_nodes) > 0:
                    cfg_nodes[-1].children.append(successor_cfg_nodes[0])
                    successor_cfg_nodes[0].parents.append(cfg_nodes[-1])

                cfg_nodes.extend(successor_cfg_nodes)

            # Add a fake block to represent the loop condition check at the
            # start of the cfg_nodes list.
            cond_bb = CfgNode(
                EinsumBasicBlock(
                    (
                        Einsum(
                            overwrite,
                            False,
                            Alias(namespace.freshen("loop_condition")),
                            (),
                            cond,
                        ),
                    )
                )
            )
            cond_bb.children.append(cfg_nodes[0])
            cfg_nodes[0].parents.append(cond_bb)
            cfg_nodes.insert(0, cond_bb)

            # Add a back edge
            cfg_nodes[0].parents.append(cfg_nodes[-1])
            cfg_nodes[-1].children.append(cfg_nodes[0])
            return cfg_nodes

        case EinsumBasicBlock(_):
            return [CfgNode(root)]

        case Produces(args):
            return_bb = []
            for arg in args:
                return_bb.append(
                    Einsum(
                        overwrite,
                        False,
                        Alias(namespace.freshen("return")),
                        (),
                        Access(arg, ()),
                    )
                )
            return [CfgNode(EinsumBasicBlock(tuple(return_bb)))]

        case _:
            raise PreprocessError(
                f"_construct_cfg encounted an unrecognized node: {type(root)}"
            )


def perform_liveness_analysis(root):
    """
    Performs liveness analysis on the CFG
    Returns: a list of CFG nodes.
    """

    cfg_nodes_list = _construct_cfg(root, Namespace())

    in_set_change_flag = True
    while in_set_change_flag:
        in_set_change_flag = False

        for bb in cfg_nodes_list:
            if len(bb.children) > 0:
                bb.live_out = set.union(*[child.live_in for child in bb.children])
            new_live_in = set.union(bb.use, bb.live_out.difference(bb.defn))

            if new_live_in != bb.live_in:
                in_set_change_flag = True
                bb.live_in = new_live_in

    return cfg_nodes_list


def construct_basic_blocks(root):
    """
    A rewriter which groups consecutive Einsum statements into EinsumBasicBlocks.
    """

    def rule_0(node):
        match node:
            case Body(bodies):
                rw_bodies = []
                basic_block = []
                for stmt in bodies:
                    if isinstance(stmt, Einsum):
                        basic_block.append(stmt)
                    else:
                        if len(basic_block) > 0:
                            rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))
                            basic_block = []
                        rw_bodies.append(stmt)

                if len(basic_block) > 0:
                    rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))

                return Body(tuple(rw_bodies))

            case Loop(cond, bodies):
                rw_bodies = []
                basic_block = []
                for stmt in bodies:
                    if isinstance(stmt, Einsum):
                        basic_block.append(stmt)
                    else:
                        if len(basic_block) > 0:
                            rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))
                            basic_block = []
                        rw_bodies.append(stmt)

                if len(basic_block) > 0:
                    rw_bodies.append(EinsumBasicBlock(tuple(basic_block)))

                return Loop(cond, tuple(rw_bodies))

    result = Rewrite(PostWalk(rule_0))(root)
    return result
