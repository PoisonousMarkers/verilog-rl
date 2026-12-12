"""Dense reward (vrl.reward.score_dense): near-misses earn something, constant designs do not."""
import json

import pytest

from dataset.gen_fsm import Ports, detector_machine, emit
from dataset.tbgen import make_testbench, read_interface
from vrl.reward import constant_baseline, make_dense_reward_fn, score_dense

from .conftest import fenced, needs_iverilog, needs_yosys

pytestmark = [needs_iverilog, needs_yosys]


def design(pattern, overlap=True):
    p = Ports("clk", "reset", False, False, [("x", 1)], [("z", 1)])
    return emit(detector_machine(pattern, overlap, moore=True), p)


@pytest.fixture(scope="module")
def prob():
    good = design("101")
    ref = good.replace("fsm_core", "RefModule")
    return {"good": good.replace("fsm_core", "TopModule"), "ref": ref,
            "near": design("101", overlap=False).replace("fsm_core", "TopModule"),
            "test": make_testbench(read_interface(ref), seed=5)}


def const(v):
    return f"module TopModule(input clk, input reset, input x, output z);\n  assign z = 1'b{v};\nendmodule"


def test_constant_designs_score_exactly_the_compile_reward(prob):
    for v in "01":
        r = score_dense(fenced(const(v)), prob["test"], prob["ref"])
        assert r["status"] == "fail" and r["reward"] == pytest.approx(0.1)


def test_levels(prob):
    t, ref = prob["test"], prob["ref"]
    assert score_dense(fenced(prob["good"]), t, ref)["reward"] == 1.0
    assert score_dense(fenced("module TopModule(input clk; endmodule"), t, ref)["reward"] == 0.0
    assert score_dense("no code", t, ref)["reward"] == 0.0
    near = score_dense(fenced(prob["near"]), t, ref)
    assert near["status"] == "fail" and 0.1 < near["reward"] < 0.6
    assert near["reward"] == pytest.approx(0.1 + 0.5 * (near["match"] - near["baseline"]) / (1 - near["baseline"]), abs=1e-3)


def test_baseline_tries_every_constant_for_narrow_outputs():
    # Output is 2'b01 except when x=3, so the best constant is neither all zeros nor all ones.
    ref = "module RefModule(input [1:0] x, output [1:0] z);\n  assign z = (x == 2'd3) ? 2'b10 : 2'b01;\nendmodule\n"
    test = make_testbench(read_interface(ref), seed=1)
    assert constant_baseline(test, ref) == pytest.approx(0.75)
    top = "module TopModule(input [1:0] x, output [1:0] z);\n  assign z = 2'b01;\nendmodule"
    assert score_dense(fenced(top), test, ref)["reward"] == pytest.approx(0.1)


def test_baseline_falls_back_when_it_cannot_be_measured():
    assert constant_baseline("not verilog", "not verilog either") == 0.5


def test_reward_fn_logs_batches(prob, tmp_path):
    log = tmp_path / "log.jsonl"
    fn = make_dense_reward_fn(2, str(log))
    got = fn(prompts=[None] * 2, completions=[fenced(prob["good"]), [{"role": "assistant", "content": fenced(const(0))}]],
             test=[prob["test"]] * 2, ref=[prob["ref"]] * 2, id=["a", "a"])
    assert got == [1.0, pytest.approx(0.1)]
    assert [x[:2] for x in json.loads(log.read_text())] == [["a", "pass"], ["a", "fail"]]
