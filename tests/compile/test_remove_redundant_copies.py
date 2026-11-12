import numpy as np
from finch.algebra import ffuncs

from glam.compile.notation_lowerer.remove_redundant_copies import remove_redundant_copies
from glam.ir.core_nodes import Access, Alias, PointwiseCall, Einsum, Index, Literal
from glam.ir.formats import fiber_ftype
from glam.passes.core_analyze.einsum_interpreter import Mask
from glam.passes.core_analyze.identify_masks import MASKS

D, D_old, T, X, Y, c = (Alias(name) for name in ("D", "D_old", "T", "X", "Y", "c"))
i, j = Index("i"), Index("j")
VECTOR = fiber_ftype(("Dense",), np.float64(0.0))
SPARSE = fiber_ftype(("SparseList",), np.float64(0.0))
FTYPES = {alias: VECTOR for alias in (D, D_old, T, X, Y)} | {c: fiber_ftype((), False)}


def overwrite(tns, idxs, arg):
    return Einsum(Literal(ffuncs.overwrite), tns, idxs, arg)


def copy(dst, src):
    return overwrite(dst, (i,), Access(src, (i,)))


def plus_one(src):
    return PointwiseCall(Literal(ffuncs.add), (Access(src, (i,)), Literal(1.0)))


def run(*statements, produces=(D, D_old), ftypes=FTYPES):
    inits = tuple(None for _ in statements)
    return remove_redundant_copies(statements, inits, produces, ftypes)


def test_copy_before_a_redefinition_becomes_a_swap_and_trailing_copy_forwards():
    snapshot = copy(D_old, D)
    relax = Einsum(Literal(ffuncs.min), T, (j,), Access(D, (i,)))
    write = overwrite(D, (j,), Access(T, (j,)))
    check = Einsum(
        Literal(ffuncs.logical_or),
        c,
        (),
        PointwiseCall(Literal(ffuncs.ne), (Access(D, (i,)), Access(D_old, (i,)))),
    )

    statements, inits, returns, ftypes, swaps = run(snapshot, relax, write, check)

    assert statements == (
        Einsum(Literal(ffuncs.min), T, (j,), Access(D_old, (i,))),
        Einsum(
            Literal(ffuncs.logical_or),
            c,
            (),
            PointwiseCall(Literal(ffuncs.ne), (Access(T, (i,)), Access(D_old, (i,)))),
        ),
    )
    assert inits == (None, None)
    assert returns == (T, D_old)
    assert D not in ftypes
    assert swaps == ((D_old, D),)


def test_reads_before_the_copy_are_renamed():
    read = overwrite(X, (i,), plus_one(D))

    statements, _, _, _, swaps = run(
        read, copy(D_old, D), overwrite(D, (i,), Access(X, (i,))), produces=(D, D_old, X)
    )

    assert statements[0] == overwrite(X, (i,), plus_one(D_old))
    assert swaps == ((D_old, D),)


def test_masks_of_renamed_reads_are_renamed():
    mask = Mask(Access(D, (i,)), 0.0, False)
    relax = Einsum(
        Literal(ffuncs.min), T, (j,), Access(D, (i,)), metadata=((MASKS, (mask,)),)
    )

    statements, *_ = run(copy(D_old, D), relax, overwrite(D, (j,), Access(T, (j,))))

    assert statements[0].get_metadata(MASKS) == (Mask(Access(D_old, (i,)), 0.0, False),)


def test_copies_between_formats_stay():
    statements = (copy(D_old, D), overwrite(D, (i,), Literal(1.0)))

    assert run(*statements, ftypes=FTYPES | {D_old: SPARSE})[4] == ()


def test_copy_into_an_alias_used_before_it_stays():
    statements = (
        overwrite(X, (i,), plus_one(D_old)),
        copy(D_old, D),
        overwrite(D, (i,), Access(X, (i,))),
    )

    assert run(*statements)[4] == ()


def test_copy_of_an_alias_written_before_it_stays():
    statements = (
        overwrite(D, (i,), Access(X, (i,))),
        copy(D_old, D),
        overwrite(D, (i,), Access(Y, (i,))),
    )

    assert run(*statements)[4] == ()


def test_copy_of_an_alias_never_written_stays():
    assert run(copy(D_old, D))[4] == ()


def test_copy_of_an_alias_updated_in_place_stays():
    update = Einsum(Literal(ffuncs.add), D, (i,), Access(X, (i,)))

    assert run(copy(D_old, D), update)[4] == ()


def test_copy_of_an_alias_written_through_a_mask_stays():
    masked = overwrite(
        D,
        (i,),
        PointwiseCall(Literal(ffuncs.where), (Access(X, (i,)), Literal(1.0), Access(D, (i,)))),
    )

    assert run(copy(D_old, D), masked)[4] == ()


def test_copy_of_an_alias_written_by_index_stays():
    assign = Einsum(Literal(ffuncs.overwrite), D, (Literal(0),), Literal(1.0))

    assert run(copy(D_old, D), assign)[4] == ()


def test_copy_whose_destination_is_written_before_the_redefinition_stays():
    statements = (
        copy(D_old, D),
        overwrite(D_old, (i,), Access(X, (i,))),
        overwrite(D, (i,), Access(Y, (i,))),
    )

    assert run(*statements)[4] == ()


def test_dead_copy_is_dropped():
    write = overwrite(D, (i,), Access(X, (i,)))

    statements, _, _, ftypes, swaps = run(copy(D_old, D), write, produces=(D,))

    assert statements == (write,)
    assert D_old not in ftypes
    assert swaps == ()


def test_independent_copies_become_independent_swaps():
    statements = (
        copy(D_old, D),
        copy(Y, X),
        overwrite(D, (i,), Access(D_old, (i,))),
        overwrite(X, (i,), Access(Y, (i,))),
    )

    remaining, _, _, _, swaps = run(*statements, produces=(D, D_old, X, Y))

    assert remaining == statements[2:]
    assert swaps == ((D_old, D), (Y, X))


def test_copies_sharing_an_alias_swap_once():
    statements = (
        copy(D_old, D),
        copy(X, D_old),
        overwrite(D, (i,), Access(Y, (i,))),
        overwrite(D_old, (i,), Access(Y, (i,))),
    )

    remaining, _, _, _, swaps = run(*statements, produces=(D, D_old, X))

    assert swaps == ((D_old, D),)
    assert remaining[0] == copy(X, D_old)


def test_trailing_copy_into_a_produced_alias_returns_its_source():
    compute = overwrite(T, (i,), plus_one(X))

    statements, _, returns, ftypes, _ = run(compute, copy(D, T), produces=(D,))

    assert statements == (compute,)
    assert returns == (T,)
    assert D not in ftypes


def test_trailing_copy_of_an_argument_stays():
    statements = (copy(D, X),)

    assert run(*statements, produces=(D,))[:3] == (statements, (None,), (D,))


def test_intermediate_copy_is_eliminated():
    compute = overwrite(T, (i,), plus_one(X))

    statements, _, returns, ftypes, _ = run(
        compute, copy(Y, T), overwrite(D, (i,), plus_one(Y)), produces=(D,)
    )

    assert statements == (compute, overwrite(D, (i,), plus_one(T)))
    assert returns == (D,)
    assert Y not in ftypes


def test_intermediate_copy_of_an_alias_redefined_later_becomes_a_swap():
    statements = (
        copy(Y, T),
        overwrite(D, (i,), plus_one(Y)),
        overwrite(T, (i,), plus_one(X)),
    )

    remaining, _, _, _, swaps = run(*statements, produces=(D, T))

    assert remaining == statements[1:]
    assert swaps == ((Y, T),)


def test_two_produced_copies_of_one_alias_forward_once():
    compute = overwrite(T, (i,), plus_one(X))

    statements, _, returns, _, _ = run(
        compute, copy(D, T), copy(D_old, T), produces=(D, D_old)
    )

    assert statements == (compute, copy(D_old, T))
    assert returns == (T, D_old)


def test_copy_between_produced_aliases_stays():
    statements = (overwrite(Y, (i,), plus_one(X)), copy(D, Y))

    assert run(*statements, produces=(D, Y))[:3] == (statements, (None, None), (D, Y))


def test_copy_of_a_produced_argument_stays():
    statements = (copy(D, Y),)

    assert run(*statements, produces=(D, Y))[:3] == (statements, (None,), (D, Y))


def test_copy_of_a_produced_alias_forwarded_from_a_temp_stays():
    compute = overwrite(T, (i,), plus_one(X))

    statements, _, returns, _, _ = run(
        compute, copy(Y, T), copy(D, Y), produces=(D, Y)
    )

    assert statements == (compute, copy(D, T))
    assert returns == (D, T)
