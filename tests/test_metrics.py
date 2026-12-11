import pytest

from vrl.metrics import pass_at_k


def test_pass_at_1_is_fraction_correct():
    assert pass_at_k(5, 2, 1) == pytest.approx(0.4)


def test_edges():
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 5) == 1.0
    assert pass_at_k(5, 1, 5) == 1.0


def test_unbiased_estimator():
    # 1 - C(3,2)/C(5,2) = 1 - 3/10
    assert pass_at_k(5, 2, 2) == pytest.approx(0.7)
