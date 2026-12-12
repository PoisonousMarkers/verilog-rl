"""vrl.equiv: a bounded check on a design with registers must not be reported as a proof."""
from tests.conftest import needs_yosys
from vrl.equiv import check_equiv

REF = """module RefModule(input clk, input reset, output reg [7:0] q, output hit);
  always @(posedge clk) if (reset) q <= 0; else q <= q + 1;
  assign hit = (q == 8'd{at});
endmodule
"""
SAME = """module TopModule(input clk, input reset, output [7:0] q, output hit);
  reg [7:0] c;
  always @(posedge clk) c <= reset ? 8'd0 : c + 8'd1;
  assign q = c;
  assign hit = (c == 8'd{at});
endmodule
"""
NO_HIT = """module TopModule(input clk, input reset, output reg [7:0] q, output hit);
  always @(posedge clk) if (reset) q <= 0; else q <= q + 1;
  assign hit = 1'b0;
endmodule
"""


@needs_yosys
def test_combinational_is_a_full_proof(problem):
    r = check_equiv(problem["good"], problem["ref"])
    assert r == {"equivalent": True, "result": "proven", "sequential": False, "proof": "full"}
    assert check_equiv(problem["wrong"], problem["ref"])["result"] == "counterexample"


@needs_yosys
def test_sequential_rewrite_is_proven_by_induction():
    r = check_equiv(SAME.format(at=40), REF.format(at=40))
    assert r["result"] == "proven" and r["proof"] == "full" and r["sequential"]
    assert check_equiv(SAME.format(at=40), REF.format(at=40), strict=True)["equivalent"]


@needs_yosys
def test_difference_inside_the_bound_is_a_counterexample():
    r = check_equiv(NO_HIT, REF.format(at=10))
    assert not r["equivalent"] and r["result"] == "counterexample" and r["proof"] is None


@needs_yosys
def test_difference_past_the_bound_is_bounded_not_proven():
    # The designs first differ at cycle 40, beyond the 20-cycle bound: this must never be called a proof.
    r = check_equiv(NO_HIT, REF.format(at=40))
    assert r["result"] == "bounded" and r["proof"] == "bounded"
    assert r["equivalent"]                                                  # default: as earlier results were made
    assert not check_equiv(NO_HIT, REF.format(at=40), strict=True)["equivalent"]
    assert check_equiv(NO_HIT, REF.format(at=40), seq_depth=60)["result"] == "counterexample"
