"""Optimization reward (area stage v3): within-group rank term and the equivalence guard against reward hacking."""
import pytest

from vrl.equiv import check_equiv
from vrl.reward import make_opt_reward_fn, rank_bonus, score_opt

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
