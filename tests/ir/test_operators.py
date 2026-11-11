import numpy as np
import pytest

from glam.ir.operators import splitmix64, udiv, xorshift64

# Marsaglia's default xorshift64 state and the state after it.
MARSAGLIA_SEED = 88172645463325252
MARSAGLIA_NEXT = 8748534153485358512
# The first splitmix64 output from state 0 (0xE220A8397B1DCDAF).
SPLITMIX64_OF_0 = 16294208416658607535


def test_xorshift64_steps_marsaglias_state():
    assert xorshift64(np.uint64(MARSAGLIA_SEED)) == np.uint64(MARSAGLIA_NEXT)
    assert xorshift64(np.int64(MARSAGLIA_SEED)) == np.int64(MARSAGLIA_NEXT)


@pytest.mark.parametrize("op", (xorshift64, splitmix64))
def test_random_ops_treat_int64_states_as_unsigned(op):
    x = np.array([-5, -(2**63), 1, 0, 42], dtype=np.int64)
    got = op(x)
    assert got.dtype == np.int64
    assert np.array_equal(got.view(np.uint64), op(x.view(np.uint64)))


def test_xorshift64_keeps_0_and_only_0():
    got = xorshift64(np.array([-5, -(2**63), 1, 0], dtype=np.int64))
    assert got[-1] == 0 and np.all(got[:-1] != 0)


def test_splitmix64_seeds_as_lagraph():
    assert splitmix64(np.uint64(0)) == np.uint64(SPLITMIX64_OF_0)
    assert splitmix64(np.int64(0)) == np.uint64(SPLITMIX64_OF_0).view(np.int64)


def test_udiv_divides_the_unsigned_value():
    # -1 is all ones, 2^64 - 1 unsigned, which rounds to 2^64 in Float64.
    assert udiv(np.int64(-1), 2.0) == 2.0**63
    assert udiv(np.int64(6), 4.0) == 1.5
    assert udiv(np.array([-(2**63)], dtype=np.int64), 1.0)[0] == 2.0**63


@pytest.mark.parametrize("op", (xorshift64, splitmix64))
def test_random_ops_reject_other_types(op):
    with pytest.raises(TypeError):
        op(np.float64(1.0))
