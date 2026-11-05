"""Release each tensor a Glam Assembly function allocates once nothing reads it
again, so a later allocation of its format can reuse its storage.

The pass builds the CFG of the function, in which each kernel, initialization
and custom constructor is a block of its own, and runs two analyses on it:
liveness, and the availability of the aliases bound to a tensor the function
owns. We calculate releasable at the end of a basic block, and run a third,
forward analysis of the aliases already released, to a fixed point:

    releasable[b] = available[b] - live[b]
    initialize released_out[b] = releasable[b]
    released_in[b] = ∩ released_out[pred]
    released_out[b] = releasable[b] ∪ (released_in[b] - defs[b])
    to_release[b] = releasable[b] - (released_in[b] - defs[b])

to_release is the tensors to be released in that block while released_out
is the set of dead tensors that have been released so far. A release unbinds
its alias, so releasing it again, on a path where it was released already,
does nothing.
"""

from __future__ import annotations

from collections.abc import Container, Iterable
from dataclasses import replace
from functools import partial
from operator import attrgetter

from finch.compile_jl.analyze import returned_argument_positions
from finch.symbolic.dataflow import BasicBlock, DataFlowAnalysis

from ...ir.assembly_nodes import (
    AssemblyNode,
    CustomConstructor,
    Function,
    IfElse,
    Initialize,
    OpaqueFinchKernel,
    Release,
    Return,
    While,
)
from ...ir.core_nodes import Alias
from ..cfg_builder import AssemblyCFGBuilder, StructuredCFG
from ..passes import Pass, PassContext


def kernel_sources(block: OpaqueFinchKernel) -> dict[Alias, Alias]:
    """The argument each produced alias of block is bound to."""
    positions = returned_argument_positions(block.kernel.finch_program)
    args = tuple(block.arguments)
    return {
        alias: args[pos] for alias, pos in zip(block.produced, positions, strict=True)
    }


def fresh_args(block: OpaqueFinchKernel) -> frozenset[Alias]:
    """The arguments of block which are allocated for the call."""
    return frozenset(block.arguments) - frozenset(block.live_args)


def swapped(block: OpaqueFinchKernel, available: Container[Alias]) -> frozenset[Alias]:
    """The aliases bound to a tensor the function owns and nothing else holds
    once the arguments of block are allocated and its buffers swapped, given
    the aliases available before. A takes the tensor of B for each swap
    (A, B), and B takes the storage allocated for A when it is an argument."""
    fresh = fresh_args(block)
    sources = [src for _, src in block.pre_buffer_swap]
    before = frozenset(
        alias
        for alias in (*block.arguments, *sources)
        if alias in fresh or alias in available
    )
    after = set(before)
    for dst, src in block.pre_buffer_swap:
        after -= {dst, src}
        if src in before:
            after.add(dst)
        if src in block.arguments:
            after.add(src)
    return frozenset(after)


def owned(block: OpaqueFinchKernel, available: Container[Alias]) -> frozenset[Alias]:
    """The arguments of block bound to a tensor the function owns and nothing
    else holds when it is called, given the aliases available before."""
    return frozenset(block.arguments) & swapped(block, available)


def displaced(
    block: OpaqueFinchKernel, available: Container[Alias]
) -> frozenset[Alias]:
    """The owned arguments of block which a produced alias of the same name
    replaces with another argument, so the call drops their tensors."""
    sources = frozenset(kernel_sources(block).values())
    return frozenset(
        alias
        for alias in owned(block, available)
        if alias in block.produced and alias not in sources
    )


def reallocated(
    block: OpaqueFinchKernel, available: Container[Alias]
) -> frozenset[Alias]:
    """The arguments allocated for block whose alias is still bound to a
    tensor the function owns and nothing else holds, given the aliases
    available before. The call does not read that tensor, so it is released
    before the allocation, which can reuse it.

    A tensor dead before block is not always released at the end of a block
    before it: liveness joins every path, so a tensor dead on each path the
    program takes may still be live on one it never takes, such as a path
    through two branches on the same condition. Each time a loop reallocates
    the alias, its old storage would otherwise be dropped instead of pooled."""
    swaps = frozenset(alias for pair in block.pre_buffer_swap for alias in pair)
    return frozenset(
        alias for alias in fresh_args(block) - swaps if alias in available
    )


def uses(node: AssemblyNode | Alias) -> frozenset[Alias]:
    """The aliases a CFG statement reads, conditions included."""
    match node:
        case Alias():
            return frozenset((node,))
        case OpaqueFinchKernel():
            return frozenset(node.live_args)
        case Initialize(_, _, args):
            return frozenset(arg for arg in args if isinstance(arg, Alias))
        case CustomConstructor(_, _, args, _):
            return frozenset(args)
        case Return(args):
            return frozenset(args)
    return frozenset()


def definitions(node: AssemblyNode) -> frozenset[Alias]:
    match node:
        case OpaqueFinchKernel():
            sources = frozenset(src for _, src in node.pre_buffer_swap)
            return frozenset(node.produced) | fresh_args(node) | sources
        case Initialize(tns, _, _) | CustomConstructor(tns, _, _, _):
            return frozenset((tns,))
    return frozenset()


def block_definitions(block: BasicBlock) -> frozenset[Alias]:
    return frozenset().union(*map(definitions, block.statements))


def cfg_aliases(cfg: StructuredCFG) -> frozenset[Alias]:
    """The aliases the function of cfg binds or reads."""
    return frozenset(cfg.args).union(
        *(
            definitions(statement) | uses(statement)
            for block in cfg.blocks.values()
            for statement in block.statements
        )
    )


class AssemblyLiveness(DataFlowAnalysis):
    """Backward dataflow analysis of the aliases live in a Glam Assembly CFG."""

    def stmt_str(self, stmt: AssemblyNode, state: dict[Alias, bool]) -> str:
        return f"Live vars: {{{', '.join(map(str, state))}}} | Stmt: {stmt}"

    def transfer(
        self, stmts: list[AssemblyNode], state: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        live = state.copy()
        for statement in reversed(stmts):
            for alias in definitions(statement):
                live.pop(alias, None)
            live.update(dict.fromkeys(uses(statement), True))
        return live

    def join(
        self, state_1: dict[Alias, bool], state_2: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        return state_1 | state_2

    def direction(self) -> str:
        return "backward"


class AssemblyAvailability(DataFlowAnalysis):
    """Forward dataflow analysis of the aliases bound to a tensor the function
    owns on every path.

    Nothing is available where the function starts. Every other block starts
    out with every alias available, so the blocks a back edge leaves are not
    taken to make nothing available before they are walked. live_after holds
    the aliases live after each kernel, keyed by its id, as an argument a
    kernel moves to a produced alias still holds the tensor too.
    """

    def __init__(
        self,
        cfg: StructuredCFG,
        aliases: frozenset[Alias],
        live_after: dict[int, frozenset[Alias]],
    ):
        super().__init__(cfg)
        self.live_after = live_after
        self.output_states = {
            block.id: dict.fromkeys(aliases, True) for block in cfg.blocks.values()
        }

    def stmt_str(self, stmt: AssemblyNode, state: dict[Alias, bool]) -> str:
        return f"Available vars: {{{', '.join(map(str, state))}}} | Stmt: {stmt}"

    def kernel(self, block: OpaqueFinchKernel, available: dict[Alias, bool]) -> None:
        sources = kernel_sources(block)
        live = self.live_after[id(block)]
        owns = owned(block, available)
        status: dict[Alias, bool] = {}
        for arg in block.arguments:
            bound = [alias for alias, source in sources.items() if source == arg]
            kept = arg not in block.produced
            if kept:
                status[arg] = arg in owns and not bound
            holders = len(bound) + (kept and arg in live)
            status.update(dict.fromkeys(bound, arg in owns and holders <= 1))
        for alias, is_available in status.items():
            if is_available:
                available[alias] = True
            else:
                available.pop(alias, None)

    def transfer(
        self, stmts: list[AssemblyNode], state: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        available = state.copy()
        for statement in stmts:
            match statement:
                case Initialize(tns, _, _) | CustomConstructor(tns, _, _, _):
                    available[tns] = True
                case OpaqueFinchKernel():
                    self.kernel(statement, available)
        return available

    def join(
        self, state_1: dict[Alias, bool], state_2: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        return {alias: True for alias in state_1 if alias in state_2}

    def direction(self) -> str:
        return "forward"


class AssemblyReleased(DataFlowAnalysis):
    """Forward dataflow analysis of the aliases released on every path, and
    not bound again since.

    Each block releases the aliases in releasable, keyed by its id, which is
    also where the released aliases at its end start out, so they only grow
    to a fixed point.
    """

    def __init__(
        self, cfg: StructuredCFG, releasable: dict[str, frozenset[Alias]]
    ):
        super().__init__(cfg)
        self.releasable = releasable
        # The id of each block, keyed by the id of its statements, as a
        # transfer is only given the statements.
        self.block_ids = {
            id(block.statements): block.id for block in cfg.blocks.values()
        }
        self.output_states = {
            block.id: dict.fromkeys(releasable[block.id], True)
            for block in cfg.blocks.values()
        }

    def stmt_str(self, stmt: AssemblyNode, state: dict[Alias, bool]) -> str:
        return f"Released vars: {{{', '.join(map(str, state))}}} | Stmt: {stmt}"

    def transfer(
        self, stmts: list[AssemblyNode], state: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        released = state.copy()
        for statement in stmts:
            for alias in definitions(statement):
                released.pop(alias, None)
        released.update(dict.fromkeys(self.releasable[self.block_ids[id(stmts)]], True))
        return released

    def join(
        self, state_1: dict[Alias, bool], state_2: dict[Alias, bool]
    ) -> dict[Alias, bool]:
        return {alias: True for alias in state_1 if alias in state_2}

    def direction(self) -> str:
        return "forward"


def liveness(cfg: StructuredCFG) -> dict[str, frozenset[Alias]]:
    """The aliases live at the end of each block, keyed by its id."""
    analysis = AssemblyLiveness(cfg)
    analysis.analyze()
    # In a backward analysis the input state holds at the end of the block.
    return {
        block_id: frozenset(state) for block_id, state in analysis.input_states.items()
    }


def availability(
    cfg: StructuredCFG, live_out: dict[str, frozenset[Alias]]
) -> dict[str, frozenset[Alias]]:
    """The aliases bound to a tensor the function owns at the end of each
    block, on every path, keyed by its id."""
    live_after = {
        id(statement): live_out[block.id]
        for block in cfg.blocks.values()
        for statement in block.statements
        if isinstance(statement, OpaqueFinchKernel)
    }
    aliases = cfg_aliases(cfg)
    analysis = AssemblyAvailability(cfg, aliases, live_after)
    analysis.analyze()
    return {
        block_id: frozenset(state) for block_id, state in analysis.output_states.items()
    }


def compute_to_release(
    cfg: StructuredCFG,
    live_out: dict[str, frozenset[Alias]],
    avail_out: dict[str, frozenset[Alias]],
) -> tuple[dict[str, frozenset[Alias]], dict[str, frozenset[Alias]]]:
    """The aliases released at the end of each block, and the aliases
    released on every path into it and not bound again since, keyed by its
    id."""
    releasable = {
        block.id: frozenset()
        if block.id in cfg.jumps
        else avail_out[block.id] - live_out[block.id]
        for block in cfg.blocks.values()
    }
    analysis = AssemblyReleased(cfg, releasable)
    analysis.analyze()
    released_in = {
        block.id: frozenset(analysis.input_states[block.id])
        for block in cfg.blocks.values()
    }
    to_release = {
        block.id: releasable[block.id]
        - (released_in[block.id] - block_definitions(block))
        for block in cfg.blocks.values()
    }
    return to_release, released_in


def releases(aliases: Iterable[Alias]) -> list[Release]:
    return [Release(alias) for alias in sorted(aliases, key=attrgetter("name"))]


def available_in(
    block: BasicBlock, avail_out: dict[str, frozenset[Alias]]
) -> frozenset[Alias]:
    """The aliases available on every path into block."""
    if not block.predecessors:
        return frozenset()
    return frozenset.intersection(
        *(avail_out.get(pred.id, frozenset()) for pred in block.predecessors)
    )


def with_displaced(
    statement: AssemblyNode, available: frozenset[Alias]
) -> AssemblyNode:
    """statement, with the tensors it displaces and reallocates when it is a
    kernel."""
    if not isinstance(statement, OpaqueFinchKernel):
        return statement
    dropped = sorted(displaced(statement, available), key=attrgetter("name"))
    rebound = sorted(reallocated(statement, available), key=attrgetter("name"))
    return replace(statement, displaced=tuple(dropped), reallocated=tuple(rebound))


def entry_releases(
    cfg: StructuredCFG,
    block: BasicBlock,
    to_release: dict[str, frozenset[Alias]],
    avail_out: dict[str, frozenset[Alias]],
) -> frozenset[Alias]:
    """The releases of the condition blocks block follows, made at its start,
    of the aliases available on every path into block."""
    conditions = [pred for pred in block.predecessors if pred.id in cfg.regions]
    if not conditions:
        return frozenset()
    return available_in(block, avail_out) & frozenset().union(
        *(to_release.get(pred.id, frozenset()) for pred in conditions)
    )


def block_with_releases(
    cfg: StructuredCFG,
    to_release: dict[str, frozenset[Alias]],
    released_in: dict[str, frozenset[Alias]],
    avail_out: dict[str, frozenset[Alias]],
    block: BasicBlock,
) -> list[AssemblyNode]:
    if block.id in cfg.regions:
        return list(block.statements)
    entry = entry_releases(cfg, block, to_release, avail_out)
    # A kernel takes the aliases released on every path into block, or at
    # its start, as unbound, so it does not release them again.
    available = available_in(block, avail_out) - released_in[block.id] - entry
    return [
        *releases(entry),
        *(with_displaced(statement, available) for statement in block.statements),
        *releases(to_release.get(block.id, frozenset())),
    ]


class InsertReleases(Pass[Function]):
    """Insert the releases of the tensors a function allocates."""

    def run(self, program: Function, context: PassContext) -> Function:
        cfg = AssemblyCFGBuilder.build(program)
        live_out = liveness(cfg)
        avail_out = availability(cfg, live_out)
        to_release, released_in = compute_to_release(cfg, live_out, avail_out)
        released = cfg.map_blocks(
            partial(block_with_releases, cfg, to_release, released_in, avail_out)
        )
        return Function(
            program.name, program.args, released.rebuild(While, IfElse)
        )
