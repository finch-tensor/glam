import pytest

import numpy as np

import glam


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def test_basic_addition_with_transpose(rng):
    """Test basic addition with transpose"""
    A = rng.random((5, 5))
    B = rng.random((5, 5))

    stmt = glam.parse_einop("C[i,j] = A[i,j] + B[j,i]")
    prgm = glam.Plan((stmt, glam.Produces((stmt.tns,))))
    print("hello")