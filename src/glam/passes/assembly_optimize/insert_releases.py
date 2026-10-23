"""Release each tensor a Glam Assembly function allocates once nothing reads it
again, so a later allocation of its format can reuse its storage.

A tensor is held by the aliases bound to it. A kernel binds each produced alias
to the argument it returns in its place, so a tensor may move to another alias.
A tensor is released where no alias holding it is live, which is after the
statement of its last read, or on entry to a branch or loop body which never
reads it, or on exit from a loop. A break has already released what is not
live after its loop, so a loop which breaks releases on exit only when its
condition fails:

    while true
        if cond else <releases on exit>; break end
        ...
    end

Function arguments are borrowed from the caller, so they are never released.
So are the transposes the caller provides, which a transpose may return. An
alias which may hold an argument or an allocated tensor is released unless
it holds one of the arguments the function was called with or a provided
transpose. A tensor live in two aliases at once is never released,
nor any alias it moves to.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from operator import attrgetter

from finch.compile_jl.analyze import returned_argument_positions

from ...ir.assembly_nodes import (
    AssemblyNode,
    Break,
    Continue,
    CustomConstructor,
    Function,
    IfElse,
    Initialize,
    OpaqueFinchKernel,
    Release,
    Return,
    Scalar,
    While,
    kernels,
)
from ...ir.core_nodes import Alias, Literal
from ..passes import Pass, PassContext


@dataclass(frozen=True)
class LoopTargets:
    """The aliases live where a break and a continue of a loop jump to."""

    break_live: frozenset[Alias]
    continue_live: frozenset[Alias]


def breaks_loop(bodies: tuple[AssemblyNode, ...]) -> bool:
    """Whether the bodies of a loop break out of it, and not only out of a
    loop nested in it."""
    return any(breaks(body) for body in bodies)


def breaks(node: AssemblyNode) -> bool:
    match node:
        case Break():
            return True
        case IfElse(_, if_bodies, else_bodies):
            return breaks_loop(if_bodies) or breaks_loop(else_bodies)
    return False


def scalar_aliases(scalar: Scalar) -> frozenset[Alias]:
    return frozenset((scalar,)) if isinstance(scalar, Alias) else frozenset()


def statements(node: AssemblyNode) -> Iterator[AssemblyNode]:
    """The statements of node, in program order."""
    match node:
        case Function(_, _, bodies) | While(_, bodies):
            for body in bodies:
                yield from statements(body)
        case IfElse(_, if_bodies, else_bodies):
            for body in (*if_bodies, *else_bodies):
                yield from statements(body)
        case _:
            yield node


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


def uses(node: AssemblyNode) -> frozenset[Alias]:
    match node:
        case OpaqueFinchKernel():
            return frozenset(node.live_args)
        case Initialize(_, _, args):
            return frozenset(arg for arg in args if isinstance(arg, Alias))
        case CustomConstructor(_, _, args, _):
            return frozenset(args)
    return frozenset()


def definitions(node: AssemblyNode) -> frozenset[Alias]:
    match node:
        case OpaqueFinchKernel():
            return frozenset(node.produced) | fresh_args(node)
        case Initialize(tns, _, _) | CustomConstructor(tns, _, _, _):
            return frozenset((tns,))
    return frozenset()


def live_in(
    node: AssemblyNode, live_out: frozenset[Alias], targets: LoopTargets | None
) -> frozenset[Alias]:
    """The aliases live before node, given those live after it."""
    match node:
        case While():
            return loop_head(node, live_out)
        case IfElse(cond, if_bodies, else_bodies):
            return (
                scalar_aliases(cond)
                | bodies_live_in(if_bodies, live_out, targets)
                | bodies_live_in(else_bodies, live_out, targets)
            )
        case Break():
            return targets.break_live
        case Continue():
            return targets.continue_live
        case Return(args):
            return frozenset(args)
    return (live_out - definitions(node)) | uses(node)


def bodies_live_in(
    bodies: tuple[AssemblyNode, ...],
    live_out: frozenset[Alias],
    targets: LoopTargets | None,
) -> frozenset[Alias]:
    live = live_out
    for body in reversed(bodies):
        live = live_in(body, live, targets)
    return live


def loop_head(loop: While, live_out: frozenset[Alias]) -> frozenset[Alias]:
    """The aliases live where loop tests its condition."""
    head = scalar_aliases(loop.cond) | live_out
    while True:
        body_live = bodies_live_in(loop.bodies, head, LoopTargets(live_out, head))
        new_head = head | body_live
        if new_head == head:
            return head
        head = new_head


def moves(function: Function) -> list[tuple[Alias, Alias]]:
    """The (source, destination) of each move of a tensor between aliases."""
    return [
        (source, alias)
        for block in kernels(function)
        for alias, source in kernel_sources(block).items()
        if source != alias
    ]


def moved_closure(
    aliases: Iterable[Alias], edges: list[tuple[Alias, Alias]]
) -> frozenset[Alias]:
    """aliases with every alias their tensors may move to."""
    closure = set(aliases)
    changed = True
    while changed:
        changed = False
        for source, alias in edges:
            if source in closure and alias not in closure:
                closure.add(alias)
                changed = True
    return frozenset(closure)


def allocated_aliases(function: Function) -> frozenset[Alias]:
    """The aliases bound to a tensor the function allocates."""
    allocated: set[Alias] = set()
    for node in statements(function):
        match node:
            case Initialize(tns, _, _) | CustomConstructor(tns, _, _, _):
                allocated.add(tns)
            case OpaqueFinchKernel():
                allocated |= fresh_args(node)
    return frozenset(allocated)


def transposes(function: Function) -> tuple[Alias, ...]:
    """The aliases bound to a transpose, which may be one the caller
    provided."""
    return tuple(
        node.tns
        for node in statements(function)
        if isinstance(node, CustomConstructor) and node.name == "glam_transpose"
    )


def sorted_aliases(aliases: Iterable[Alias]) -> list[Alias]:
    return sorted(aliases, key=attrgetter("name"))


class ReleaseInserter:
    """Insert the releases into a function, given the aliases never released."""

    def __init__(self, function: Function, unmanaged: frozenset[Alias]):
        self.function = function
        edges = moves(function)
        borrowed = (*function.args, *transposes(function))
        self.borrowed = moved_closure(borrowed, edges)
        self.owned = moved_closure(allocated_aliases(function), edges)
        self.unmanaged = unmanaged
        # Aliases found holding one tensor at once, which must not be released.
        self.shared: set[Alias] = set()

    def releases(
        self, aliases: Iterable[Alias], maybe_unbound: bool = False
    ) -> list[Release]:
        """The releases of the tensors aliases hold, which nothing reads again."""
        return [
            Release(alias, alias in self.borrowed, maybe_unbound)
            for alias in sorted_aliases(aliases)
            if alias in self.owned and alias not in self.unmanaged
        ]

    def kernel(
        self, block: OpaqueFinchKernel, live_out: frozenset[Alias]
    ) -> list[AssemblyNode]:
        # The aliases bound after the call to the tensor each argument holds.
        holders = {
            alias: set() if alias in block.produced else {alias}
            for alias in block.arguments
        }
        for alias, source in kernel_sources(block).items():
            holders[source].add(alias)
        fresh = fresh_args(block)
        dead: list[Alias] = []
        allocated: list[Release] = []
        for alias in block.arguments:
            live_holders = holders[alias] & live_out
            if len(live_holders) > 1:
                self.shared |= live_holders
            elif not live_holders and alias in fresh:
                # Storage allocated for the call is held by no other alias.
                allocated.append(Release(alias))
            elif not live_holders:
                dead.append(alias)
        releases = sorted(
            (*allocated, *self.releases(dead)), key=attrgetter("tns.name")
        )
        return [replace(block, releases=tuple(releases))]

    def statement(
        self,
        node: AssemblyNode,
        live_out: frozenset[Alias],
        targets: LoopTargets | None,
    ) -> list[AssemblyNode]:
        match node:
            case OpaqueFinchKernel():
                return self.kernel(node, live_out)
            case Initialize(tns, _, _) | CustomConstructor(tns, _, _, _):
                dead = (uses(node) - {tns} - live_out) | ({tns} - live_out)
                return [node, *self.releases(dead)]
            case While(cond, bodies):
                head = loop_head(node, live_out)
                body_targets = LoopTargets(live_out, head)
                body_live = bodies_live_in(bodies, head, body_targets)
                # An alias live after the loop may first be bound in its body.
                entry = self.releases(head - body_live - scalar_aliases(cond), True)
                entry += self.releases((head - body_live) & scalar_aliases(cond))
                loop_bodies = (*entry, *self.bodies(bodies, head, body_targets))
                exit = self.releases(head - live_out)
                if not exit or not breaks_loop(bodies):
                    return [While(cond, loop_bodies), *exit]
                check = IfElse(cond, (), (*exit, Break()))
                return [While(Literal(True), (check, *loop_bodies))]
            case IfElse(cond, if_bodies, else_bodies):
                if_live = bodies_live_in(if_bodies, live_out, targets)
                else_live = bodies_live_in(else_bodies, live_out, targets)
                entry = scalar_aliases(cond) | if_live | else_live
                return [
                    IfElse(
                        cond,
                        (
                            *self.releases(entry - if_live),
                            *self.bodies(if_bodies, live_out, targets),
                        ),
                        (
                            *self.releases(entry - else_live),
                            *self.bodies(else_bodies, live_out, targets),
                        ),
                    )
                ]
        return [node]

    def bodies(
        self,
        bodies: tuple[AssemblyNode, ...],
        live_out: frozenset[Alias],
        targets: LoopTargets | None,
    ) -> tuple[AssemblyNode, ...]:
        outs = []
        live = live_out
        for body in reversed(bodies):
            outs.append(live)
            live = live_in(body, live, targets)
        return tuple(
            statement
            for body, out in zip(bodies, reversed(outs), strict=True)
            for statement in self.statement(body, out, targets)
        )

    def __call__(self) -> Function:
        bodies = self.bodies(self.function.bodies, frozenset(), None)
        return replace(self.function, bodies=bodies)


class InsertReleases(Pass[Function]):
    """Insert the releases of the tensors a function allocates. Its result is
    the aliases which only ever hold tensors the function allocates and are
    released by this pass, so a caller may release those it returns."""

    def run(self, program: Function, context: PassContext) -> Function:
        unmanaged: frozenset[Alias] = frozenset()
        while True:
            inserter = ReleaseInserter(program, unmanaged)
            result = inserter()
            if inserter.shared <= unmanaged:
                break
            unmanaged = moved_closure(unmanaged | inserter.shared, moves(program))
        context.set_result(
            self, inserter.owned - inserter.borrowed - inserter.unmanaged
        )
        return result
