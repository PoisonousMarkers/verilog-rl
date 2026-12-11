"""Within-group rank term of the optimization reward (pure Python, no simulator needed)."""
from vrl.reward import rank_bonus


def r(status, size):
    return {"status": status, "size": size}


def test_rank_bonus_smallest_and_largest_passing():
    res = [r("pass", 10), r("pass", 8), r("fail", None), r("pass", 10)]
    assert rank_bonus([[0, 1, 2, 3]], res) == [-0.2, 0.2, 0.0, -0.2]


def test_rank_bonus_needs_a_size_difference():
    res = [r("pass", 5), r("pass", 5), r("compile_error", None)]
    assert rank_bonus([[0, 1, 2]], res) == [0.0, 0.0, 0.0]


def test_rank_bonus_is_per_group():
    res = [r("pass", 3), r("pass", 4), r("pass", 9), r("pass", 9)]
    assert rank_bonus([[0, 1], [2, 3]], res) == [0.2, -0.2, 0.0, 0.0]
