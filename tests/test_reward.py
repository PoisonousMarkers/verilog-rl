import pytest

from vrl.reward import make_reward_fn, score_one

from .conftest import fenced, needs_iverilog, needs_yosys

pytestmark = needs_iverilog


def test_reward_levels(problem):
    t, r = problem["test"], problem["ref"]
    assert score_one(fenced(problem["good"]), t, r)["reward"] == 1.0
    assert score_one(fenced(problem["wrong"]), t, r)["reward"] == 0.1
    assert score_one(fenced(problem["syntax_error"]), t, r)["reward"] == 0.0
    assert score_one("no code here", t, r)["reward"] == 0.0


@needs_yosys
def test_area_bonus_only_for_passing_designs(problem):
    t, r = problem["test"], problem["ref"]
    big_ref = score_one(fenced(problem["good"]), t, r, ref_size=100, area_weight=0.2)
    assert big_ref["size"] is not None
    assert big_ref["reward"] == pytest.approx(1.0 + 0.2 * (100 - big_ref["size"]) / 100)
    # Bigger than the reference: penalty, clipped at -area_weight.
    tiny_ref = score_one(fenced(problem["good"]), t, r, ref_size=1, area_weight=0.2)
    assert 0.8 <= tiny_ref["reward"] <= 1.0
    # Failing designs get no area term.
    assert score_one(fenced(problem["wrong"]), t, r, ref_size=100, area_weight=0.2)["reward"] == 0.1


def test_trl_reward_fn_accepts_text_and_chat_completions(problem):
    fn = make_reward_fn(workers=2)
    completions = [
        fenced(problem["good"]),
        [{"role": "assistant", "content": fenced(problem["wrong"])}],
        [],
    ]
    n = len(completions)
    rewards = fn(prompts=[None] * n, completions=completions,
                 test=[problem["test"]] * n, ref=[problem["ref"]] * n)
    assert rewards == [1.0, 0.1, 0.0]
    assert fn.__name__ == "verilog_reward"
