import pytest
from glam.backend.lower import GlamLower
from glam.backend.codegen import JuliaCodegen
from glam.symbolic.environment import Namespace
from glam.nodes import Index


@pytest.mark.parametrize(
    "res_idxs, arg_idxs, expected_loops",
    [
        (["i", "j"], [("i", "j")], ["j", "i"]),
        (["i", "j"], [("i", "k"), ("k", "j")], ["j", "k", "i"]),
    ],
)
def test_reorder_loops(res_idxs, arg_idxs, expected_loops):
    backend = GlamLower(JuliaCodegen(), Namespace())
    result = backend._reorder_loops(
        [Index(val) for val in res_idxs],
        [tuple([Index(val) for val in tup]) for tup in arg_idxs],
    )
    assert expected_loops == [val.name for val in result]
