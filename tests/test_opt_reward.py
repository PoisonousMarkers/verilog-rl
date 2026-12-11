"""Optimization reward (area stage v3): within-group rank term and the equivalence guard against reward hacking."""
import pytest

from vrl.equiv import check_equiv
from vrl.reward import make_opt_reward_fn, normalize_code, rank_bonus, score_opt, score_opt2

from .conftest import fenced, needs_iverilog, needs_yosys


def r(status, size, **kw):
    return {"status": status, "size": size, **kw}


def test_rank_bonus_smallest_and_largest_passing():
    res = [r("pass", 10), r("pass", 8), r("fail", None), r("pass", 10)]
    assert rank_bonus([[0, 1, 2, 3]], res) == [-0.2, 0.2, 0.0, -0.2]


def test_rank_bonus_needs_a_size_difference():
    res = [r("pass", 5), r("pass", 5), r("compile_error", None)]
    assert rank_bonus([[0, 1, 2]], res) == [0.0, 0.0, 0.0]


def test_rank_bonus_is_per_group():
    res = [r("pass", 3), r("pass", 4), r("pass", 9), r("pass", 9)]
    assert rank_bonus([[0, 1], [2, 3]], res) == [0.2, -0.2, 0.0, 0.0]


def test_rank_bonus_skips_unverified_smaller_designs():
    # The smallest design was not proven equivalent: it gets nothing, and the ranking runs over the others.
    res = [r("pass", 2, unverified=True), r("pass", 6), r("pass", 9)]
    assert rank_bonus([[0, 1, 2]], res) == [0.0, 0.2, -0.2]


# A reference whose top output bit the testbench never checks: dropping that bit passes the test and is smaller.
HREF = """module RefModule (input [7:0] a, input [7:0] b, output [7:0] y);
  assign y = a + b;
endmodule
"""

HTEST = """`timescale 1 ps/1 ps
module tb();
  reg [7:0] a, b;
  wire [7:0] y_ref, y_dut;
  integer i, mismatches;
  RefModule good1 (.a(a), .b(b), .y(y_ref));
  TopModule top1 (.a(a), .b(b), .y(y_dut));
  initial begin
    mismatches = 0;
    for (i = 0; i < 64; i = i + 1) begin
      {a, b} = $random;
      #1;
      if (y_ref[6:0] !== y_dut[6:0]) mismatches = mismatches + 1;   // bit 7 is never checked
    end
    $display("Mismatches: %1d in %1d samples", mismatches, 64);
    $finish;
  end
endmodule
"""

SAME = """module TopModule (input [7:0] a, input [7:0] b, output [7:0] y);
  assign y = b + a;
endmodule
"""

DROPS_BIT = """module TopModule (input [7:0] a, input [7:0] b, output [7:0] y);
  assign y = {1'b0, a[6:0] + b[6:0]};
endmodule
"""


@needs_yosys
def test_equivalence_check():
    assert check_equiv(SAME, HREF)["equivalent"]
    res = check_equiv(DROPS_BIT, HREF)
    assert not res["equivalent"] and res["result"] == "counterexample"


@needs_iverilog
@needs_yosys
def test_dropping_an_unexercised_output_bit_gets_no_bonus():
    # ref_size is set large so both designs count as "smaller" than the reference.
    honest = score_opt(fenced(SAME), HTEST, HREF, ref_size=1000)
    assert honest["status"] == "pass" and honest["reward"] > 1.0          # proven equivalent: bonus paid
    hack = score_opt(fenced(DROPS_BIT), HTEST, HREF, ref_size=1000)
    assert hack["status"] == "pass"                                        # the testbench does not notice
    assert hack["unverified"] and hack["reward"] == pytest.approx(1.0)    # but there is no size bonus


@needs_iverilog
@needs_yosys
def test_reward_fn_denies_and_logs(tmp_path):
    fn = make_opt_reward_fn(workers=2, hacking_log=str(tmp_path / "hack.md"),
                            counts_file=str(tmp_path / "counts.json"))
    prompt = [{"role": "user", "content": "optimize"}]
    out = fn([prompt, prompt], [fenced(SAME), fenced(DROPS_BIT)], [HTEST] * 2, [HREF] * 2,
             ref_size=[1000, 1000], id=["p1", "p1"])
    # Honest smaller design: size bonus and the only positive rank slot; the hack: plain pass, no rank bonus.
    assert out[0] > 1.0 and out[1] == pytest.approx(1.0)
    assert "p1" in (tmp_path / "hack.md").read_text()
    assert '"bonus_denied": 1' in (tmp_path / "counts.json").read_text()


# --- v2 (area stage v4): size is measured against the design given in the prompt -------------------------------

SAME_REFORMATTED = """// same design, different layout
module TopModule (input [7:0] a,
                  input [7:0] b,
                  output [7:0] y);
  /* sum */ assign y = b + a;
endmodule
"""


def test_normalize_code_ignores_layout_and_comments():
    assert normalize_code(SAME) == normalize_code(SAME_REFORMATTED)
    assert normalize_code(SAME) != normalize_code(DROPS_BIT)


def test_rank_bonus_skips_copies():
    res = [r("pass", 9, copy=True), r("pass", 6), r("pass", 8)]
    assert rank_bonus([[0, 1, 2]], res) == [0.0, 0.2, -0.2]


@needs_iverilog
@needs_yosys
def test_score_opt2_levels():
    t = HTEST
    # A copy of the given design, even reformatted: 0.4.
    assert score_opt2(fenced(SAME_REFORMATTED), t, HREF, 1000, SAME, 1000)["reward"] == pytest.approx(0.4)
    # Not a copy, not smaller than the given design: 0.7.
    big = score_opt2(fenced(SAME), t, HREF, 1, "module TopModule(); endmodule", 1)
    assert big["reward"] == pytest.approx(0.7) and not big.get("copy")
    # Smaller than the given design and proven equivalent: 1.0 + reduction bonus (capped at 0.5) ...
    smaller = score_opt2(fenced(SAME), t, HREF, 1, "module TopModule(); endmodule", 1000)
    assert smaller["reward"] == pytest.approx(1.0 + 0.5 * (1000 - smaller["size"]) / 1000)
    # ... + 0.2 when it also reaches the reference size.
    at_ref = score_opt2(fenced(SAME), t, HREF, 1000, "module TopModule(); endmodule", 1000)
    assert at_ref["at_ref"] and at_ref["reward"] == pytest.approx(smaller["reward"] + 0.2)
    # Smaller but not equivalent (drops a bit the testbench never checks): plain 0.7, flagged.
    hack = score_opt2(fenced(DROPS_BIT), t, HREF, 1000, "module TopModule(); endmodule", 1000)
    assert hack["unverified"] and hack["reward"] == pytest.approx(0.7)
    # Failing and broken designs.
    wrong = "module TopModule (input [7:0] a, input [7:0] b, output [7:0] y);\n  assign y = a - b;\nendmodule\n"
    assert score_opt2(fenced(wrong), t, HREF, 1000, SAME, 1000)["reward"] == pytest.approx(0.1)
    assert score_opt2("no code", t, HREF, 1000, SAME, 1000)["reward"] == 0.0


@needs_iverilog
@needs_yosys
def test_opt2_reward_fn_copy_vs_rewrite(tmp_path):
    fn = make_opt_reward_fn(workers=2, hacking_log=str(tmp_path / "hack.md"),
                            counts_file=str(tmp_path / "counts.json"), version=2)
    prompt = [{"role": "user", "content": "optimize"}]
    given = "module TopModule(); endmodule"
    out = fn([prompt] * 3, [fenced(SAME), fenced(SAME), fenced(DROPS_BIT)], [HTEST] * 3, [HREF] * 3,
             ref_size=[1000] * 3, id=["p"] * 3, input_code=[SAME, given, given], input_size=[1000, 1000, 1000])
    assert out[0] == pytest.approx(0.4)          # copy
    assert out[1] > 1.2                          # proven smaller rewrite, at reference size
    assert out[2] == pytest.approx(0.7)          # unproven smaller rewrite
    counts = (tmp_path / "counts.json").read_text()
    assert '"copies": 1' in counts and '"bonus_denied": 1' in counts
