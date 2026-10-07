from glam.frontend.lark.parser import GlamParser
from glam.ir.glam_nodes import Einsum, Function, IfElse, Node, While
from glam.passes.core_analyze.loop_info import LoopAnalysisPass
from glam.passes.core_analyze.loop_invariance import (
    LOOP_INVARIANT,
    LoopInvarianceAnalysisPass,
)
from glam.passes.passes import PassContext, run_pipeline


def _label(source: str) -> Function:
    return run_pipeline(
        (LoopAnalysisPass(), LoopInvarianceAnalysisPass()),
        GlamParser().parse_glam(source),
        PassContext(),
    )


def _einsums(node: Node) -> dict[str, Einsum]:
    """Map each defined alias name to its Einsum, walking nested bodies."""
    match node:
        case Einsum():
            return {node.tns.name: node}
        case While(_, bodies):
            children = bodies
        case IfElse(_, if_bodies, else_bodies):
            children = (*if_bodies, *else_bodies)
        case Function(body=body):
            children = body.bodies
        case _:
            return {}
    return {name: e for child in children for name, e in _einsums(child).items()}


def test_loop_invariance_labels_einsums():
    function = _label(
        """
        function f(A, B, N)
            C[] = A[]
            while A[] < N[]
                D[i] = B[i] + C[]
                E[i] = D[i] * 2
                A[] = A[] + 1
                F[i] = B[i] + A[]
            end
            return F
        end
        """
    )

    einsums = _einsums(function)
    assert einsums["C"].get_metadata(LOOP_INVARIANT) is None
    assert einsums["D"].get_metadata(LOOP_INVARIANT) is True
    assert einsums["E"].get_metadata(LOOP_INVARIANT) is True
    assert einsums["A"].get_metadata(LOOP_INVARIANT) is False
    assert einsums["F"].get_metadata(LOOP_INVARIANT) is False


def test_loop_invariance_requires_dominating_single_definition():
    function = _label(
        """
        function f(A, B, N)
            E[i] = A[]
            H[i] = A[]
            while A[] < N[]
                D[i] = E[i] + 1
                E[i] = B[i]
                G[i] = B[i]
                G[i] = G[i] + 1
                if A[] < N[]
                    H[i] = B[i]
                end
                K[i] = H[i]
                A[] = A[] + 1
            end
            return D
        end
        """
    )

    einsums = _einsums(function)
    # The loop's Einsums replace the earlier E and H in this lookup.
    # E is invariant, but D reads E from the previous iteration.
    assert einsums["E"].get_metadata(LOOP_INVARIANT) is True
    assert einsums["D"].get_metadata(LOOP_INVARIANT) is False
    # G is defined twice in the loop.
    assert einsums["G"].get_metadata(LOOP_INVARIANT) is False
    # H only executes on some iterations, so K may read a stale value.
    assert einsums["H"].get_metadata(LOOP_INVARIANT) is True
    assert einsums["K"].get_metadata(LOOP_INVARIANT) is False


def test_loop_invariance_uses_the_innermost_loop():
    function = _label(
        """
        function f(A, B, N, M)
            while A[] < N[]
                C[i] = B[i] + A[]
                while M[] < N[]
                    D[i] = C[i]
                    M[] = M[] + 1
                end
                A[] = A[] + 1
            end
            return C
        end
        """
    )

    einsums = _einsums(function)
    assert einsums["C"].get_metadata(LOOP_INVARIANT) is False
    # D is labeled in the inner loop, where C never changes.
    assert einsums["D"].get_metadata(LOOP_INVARIANT) is True
    assert einsums["M"].get_metadata(LOOP_INVARIANT) is False
