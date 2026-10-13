import finch
import numpy as np
from finch.algebra import DynamicFill, ffuncs

from glam.ir.core_nodes import Access, Alias, Call, Einsum, Index, Literal
from glam.passes.core_analyze.einsum_interpreter import (
    Mask,
    assume_fill,
    assume_not_fill,
    einsum_masks,
)
from glam.passes.core_analyze.ftype_analysis import block_ftypes
from glam.passes.core_analyze.identify_masks import MASKS, identify_masks
from glam.passes.core_analyze.reduction_init_analysis import statement_inits
from glam.passes.utils import get_op_from_einsum

A, X, Y, Z = Alias("A"), Alias("X"), Alias("Y"), Alias("Z")
i, j = Index("i"), Index("j")
BOOL_VECTOR = finch.asarray(np.array([True, False])).ftype
BOOL_MATRIX = finch.asarray(np.ones((2, 2), dtype=bool)).ftype
FLOAT_VECTOR = finch.asarray(np.array([1.0, 2.0])).ftype
FLOAT_MATRIX = finch.asarray(np.ones((2, 2))).ftype


def _call(op, *args):
    return Call(Literal(op), args)


def _masks(statement, arguments):
    types = {alias: ftype.element_type for alias, ftype in arguments.items()}
    (init,) = statement_inits((statement,), types)
    ftypes = block_ftypes((statement,), (init,), arguments)
    op = get_op_from_einsum(statement, init, ftypes)
    return einsum_masks(statement, op, ftypes)


def test_assume_fill_folds_an_annihilator():
    expr = _call(ffuncs.logical_and, Access(X, (i,)), Access(A, (i, j)))
    assert assume_fill(expr, Access(X, (i,)), False) == Literal(False)


def test_assume_not_fill_negates_a_boolean():
    expr = _call(ffuncs.logical_not, Access(X, (i,)))
    assert assume_not_fill(expr, Access(X, (i,)), False) == Literal(False)


def test_assume_not_fill_leaves_other_values_unknown():
    expr = _call(ffuncs.mul, Access(X, (i,)), Literal(2.0))
    assert not isinstance(assume_not_fill(expr, Access(X, (i,)), 0.0), Literal)


def test_both_operands_of_a_boolean_product_are_masks():
    push = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        _call(ffuncs.logical_and, Access(X, (i,)), Access(A, (i, j))),
    )

    assert _masks(push, {X: BOOL_VECTOR, A: BOOL_MATRIX}) == (
        Mask(Access(X, (i,)), False, when_fill=False),
        Mask(Access(A, (i, j)), False, when_fill=False),
    )


def test_a_negated_read_is_a_mask_on_its_fill():
    push = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        _call(
            ffuncs.logical_and,
            _call(ffuncs.logical_not, Access(X, (i,))),
            Access(A, (i, j)),
        ),
    )

    (mask, _) = _masks(push, {X: BOOL_VECTOR, A: BOOL_MATRIX})
    assert mask == Mask(Access(X, (i,)), False, when_fill=True)


def test_a_comparison_with_the_fill_is_a_mask_on_its_fill():
    nonzero = _call(ffuncs.ne, Access(X, (i,)), Literal(0.0))
    update = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        _call(ffuncs.where, nonzero, Literal(False), Access(A, (i, j))),
    )

    (mask, _) = _masks(update, {X: FLOAT_VECTOR, A: BOOL_MATRIX})
    assert mask == Mask(Access(X, (i,)), 0.0, when_fill=True)


def test_a_known_value_that_is_not_a_noop_is_not_a_mask():
    update = Einsum(
        Literal(ffuncs.add),
        Y,
        (j,),
        _call(
            ffuncs.mul,
            _call(ffuncs.add, Access(X, (i,)), Literal(1.0)),
            Access(A, (i, j)),
        ),
    )

    masks = _masks(update, {X: FLOAT_VECTOR, A: FLOAT_MATRIX})
    assert [mask.access for mask in masks] == [Access(A, (i, j))]


def test_a_store_of_the_fill_is_a_noop():
    scale = Einsum(
        Literal(ffuncs.overwrite),
        Y,
        (i,),
        _call(ffuncs.mul, Access(X, (i,)), Literal(2.0)),
    )

    assert _masks(scale, {X: FLOAT_VECTOR}) == (
        Mask(Access(X, (i,)), 0.0, when_fill=False),
    )


def test_a_dynamic_fill_is_not_a_mask():
    dynamic = finch.asarray(np.array([True, False])).with_fill(DynamicFill(False))
    push = Einsum(
        Literal(ffuncs.logical_or),
        Y,
        (j,),
        _call(ffuncs.logical_and, Access(X, (i,)), Access(A, (i, j))),
    )

    masks = _masks(push, {X: dynamic.ftype, A: BOOL_MATRIX})
    assert [mask.access for mask in masks] == [Access(A, (i, j))]


def test_identify_masks_annotates_each_statement():
    first = Einsum(
        Literal(ffuncs.overwrite),
        Y,
        (i,),
        _call(ffuncs.mul, Access(X, (i,)), Access(Z, (i,))),
    )
    second = Einsum(
        Literal(ffuncs.overwrite),
        Z,
        (i,),
        _call(ffuncs.add, Access(Y, (i,)), Literal(1.0)),
    )
    arguments = {X: FLOAT_VECTOR, Z: FLOAT_VECTOR}
    types = {alias: ftype.element_type for alias, ftype in arguments.items()}
    inits = statement_inits((first, second), types)
    ftypes = block_ftypes((first, second), inits, arguments)

    first, second = identify_masks((first, second), inits, ftypes)

    assert [mask.access for mask in first.get_metadata(MASKS)] == [
        Access(X, (i,)),
        Access(Z, (i,)),
    ]
    assert second.get_metadata(MASKS) == ()
