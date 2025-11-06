import pytest
import numpy as np
import operator
from finchlite.algebra import overwrite, promote_min
from glam import (
    GlamCompiler, 
    GlamBody, 
    GlamEinsum, 
    Literal, 
    Alias, 
    GlamLoop, 
    Call, 
    Access, 
    Index, 
    Produces
)
from finchlite import ftype
from finchlite.compile import ExtentFType, NotationCompiler, dimension, BufferizedNDArray
from finchlite.symbolic import Reflector
import finchlite.finch_notation as ntn

# Dummy data to obtain the bufferized ND array type
a = np.zeros(dtype=np.float64, shape=(3, 3))
a_format = ftype(BufferizedNDArray(a))

@pytest.mark.parametrize(
    "glam_ast, expected_ntn",
    [
        (
            GlamEinsum(
                op=Literal(promote_min), 
                tns=Alias('A'), 
                idxs=(Index('i'), Index('j')), 
                arg=Call(
                    op=Literal(operator.add), 
                    args=(
                        Access(tns=Alias('A'), idxs=(Index('i'), Index('k'))), 
                        Access(tns=Alias('A'), idxs=(Index('k'), Index('j')))
                    )
                )
            ),
            ntn.Module(
                (
                    ntn.Function(
                        ntn.Variable("einsum_kernel", a_format),
                        (ntn.Variable("A", a_format),),
                        ntn.Block(
                            (
                                ntn.Assign(
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)), 
                                    ntn.Call(ntn.Literal(dimension), (ntn.Variable("A", a_format), ntn.Literal(0)))
                                ),
                                ntn.Unpack(ntn.Slot("A_", a_format), ntn.Variable("A", a_format)),
                                ntn.Loop(
                                    ntn.Variable("i", np.int64),
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                    ntn.Loop(
                                        ntn.Variable("k", np.int64),
                                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                        ntn.Loop(
                                            ntn.Variable("j", np.int64),
                                            ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                            ntn.Block(
                                                (
                                                    ntn.Increment(
                                                        ntn.Access(
                                                            ntn.Slot("A_", a_format),
                                                            ntn.Update(
                                                                ntn.Literal(promote_min)
                                                            ),
                                                            (ntn.Variable("i", np.int64), ntn.Variable("j", np.int64)),
                                                        ),
                                                        ntn.Call(
                                                            ntn.Literal(operator.add),
                                                            (
                                                                ntn.Unwrap(
                                                                    ntn.Access(ntn.Slot("A_", a_format), ntn.Read(), (ntn.Variable("i", np.int64), ntn.Variable("k", np.int64)))
                                                                ),
                                                                ntn.Unwrap(
                                                                    ntn.Access(ntn.Slot("A_", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                                                ),
                                                            ),
                                                        ),
                                                    ),
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                                ntn.Freeze(ntn.Slot("A_", a_format), ntn.Literal(promote_min)),
                                ntn.Repack(ntn.Slot("A_", a_format), ntn.Variable("A", a_format)),
                                ntn.Return(ntn.Variable("A", a_format)),
                            )
                        ),
                    ),
                )
            )
        ),
        (
            GlamEinsum(
                op=Literal(promote_min), 
                tns=Alias('A'), 
                idxs=(Index('i'), Index('j')), 
                arg=Call(
                    op=Literal(operator.add), 
                    args=(
                        Access(tns=Alias('A'), idxs=(Index('i'), Index('k'))),
                        Call(
                            op=Literal(operator.mul), 
                            args=(
                                Access(tns=Alias('A'), idxs=(Index('k'), Index('j'))),
                                Access(tns=Alias('B'), idxs=(Index('k'), Index('j')))
                            )
                        )
                    )
                )
            ),
            ntn.Module(
                (
                    ntn.Function(
                        ntn.Variable("einsum_kernel", a_format),
                        (ntn.Variable("A", a_format),),
                        ntn.Block(
                            (
                                ntn.Assign(
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)), 
                                    ntn.Call(ntn.Literal(dimension), (ntn.Variable("A", a_format), ntn.Literal(0)))
                                ),
                                ntn.Unpack(ntn.Slot("A_", a_format), ntn.Variable("A", a_format)),
                                ntn.Unpack(ntn.Slot("B_", a_format), ntn.Variable("B", a_format)),
                                ntn.Loop(
                                    ntn.Variable("i", np.int64),
                                    ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                    ntn.Loop(
                                        ntn.Variable("k", np.int64),
                                        ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                        ntn.Loop(
                                            ntn.Variable("j", np.int64),
                                            ntn.Variable("n", ExtentFType(np.int64, np.int64)),
                                            ntn.Block(
                                                (
                                                    ntn.Assign(
                                                        ntn.Variable("a_ik", np.float64),
                                                        ntn.Unwrap(
                                                            ntn.Access(ntn.Slot("A_", a_format), ntn.Read(), (ntn.Variable("i", np.int64), ntn.Variable("k", np.int64)))
                                                        ),
                                                    ),
                                                    ntn.Assign(
                                                        ntn.Variable("a_kj", np.float64),
                                                        ntn.Unwrap(
                                                            ntn.Access(ntn.Slot("A_", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                                        ),
                                                    ),
                                                    ntn.Assign(
                                                        ntn.Variable("b_kj", np.float64),
                                                        ntn.Unwrap(
                                                            ntn.Access(ntn.Slot("B_", a_format), ntn.Read(), (ntn.Variable("k", np.int64), ntn.Variable("j", np.int64)))
                                                        ),
                                                    ),
                                                    ntn.Assign(
                                                        ntn.Variable("a_ij", np.float64),
                                                        ntn.Call(
                                                            ntn.Literal(operator.add),
                                                            (
                                                                ntn.Variable("a_ik", np.float64),
                                                                ntn.Call(
                                                                    ntn.Literal(operator.mul),
                                                                    (
                                                                        ntn.Variable("a_kj", np.float64),
                                                                        ntn.Variable("b_kj", np.float64)
                                                                    )
                                                                )
                                                            ),
                                                        ),
                                                    ),
                                                    ntn.Increment(
                                                        ntn.Access(
                                                            ntn.Slot("A_", a_format),
                                                            ntn.Update(
                                                                ntn.Literal(promote_min)
                                                            ),
                                                            (ntn.Variable("i", np.int64), ntn.Variable("j", np.int64)),
                                                        ),
                                                        ntn.Variable("a_ij", np.float64),
                                                    ),
                                                )
                                            ),
                                        ),
                                    ),
                                ),
                                ntn.Freeze(ntn.Slot("A_", a_format), ntn.Literal(promote_min)),
                                ntn.Repack(ntn.Slot("A_", a_format), ntn.Variable("A", a_format)),
                                ntn.Repack(ntn.Slot("B_", a_format), ntn.Variable("B", a_format)),
                                ntn.Return(ntn.Variable("A", a_format)),
                            )
                        ),
                    ),
                )
            )
        )
    ]
)
def test_einsum_lower_to_finch_ntn(glam_ast, expected_ntn):
    einsum_ntn = GlamCompiler(a_format)(glam_ast)
    assert einsum_ntn == expected_ntn

    