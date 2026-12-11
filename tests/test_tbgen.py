"""Generated testbenches: the reference passes its own testbench, wrong designs and constant stubs fail."""
from dataset.problem import build
from dataset.tbgen import Reject, read_interface, rename_modules
from tests.conftest import needs_iverilog, needs_yosys

COUNTER = """module cnt4 (input clk, input rst_n, input en, output reg [3:0] q, output wrap);
  always @(posedge clk or negedge rst_n)
    if (!rst_n) q <= 4'd0;
    else if (en) q <= q + 4'd1;
  assign wrap = en & (q == 4'hf);
endmodule
"""

COUNTER_WRONG = """module TopModule (input clk, input rst_n, input en, output reg [3:0] q, output wrap);
  always @(posedge clk or negedge rst_n)
    if (!rst_n) q <= 4'd0;
    else q <= q + 4'd1;
  assign wrap = (q == 4'hf);
endmodule
"""

ADDER_WITH_SUB = """module fa (input a, input b, input ci, output s, output co);
  assign {co, s} = a + b + ci;
endmodule
module add2 (input [1:0] x, input [1:0] y, output [2:0] z);
  wire c;
  fa f0 (.a(x[0]), .b(y[0]), .ci(1'b0), .s(z[0]), .co(c));
  fa f1 (.a(x[1]), .b(y[1]), .ci(c), .s(z[1]), .co(z[2]));
endmodule
"""


@needs_yosys
def test_interface_finds_clock_and_async_reset():
    itf = read_interface(rename_modules(COUNTER, "cnt4", "RefModule", "_ref"))
    assert itf.clock == "clk"
    assert itf.resets == {"rst_n": 0} and "rst_n" in itf.async_resets
    assert [p.name for p in itf.outputs] == ["q", "wrap"]


@needs_iverilog
@needs_yosys
def test_sequential_problem_builds_and_rejects_wrong_design():
    from vrl.sim import simulate
    row = build({"id": "t1", "source": "test", "desc": "A 4-bit counter cnt4 with enable.", "code": COUNTER})
    assert "module RefModule" in row["ref"] and "module TopModule" in row["code"]
    assert "TopModule" in row["spec"] and " - input  en" in row["spec"]
    assert row["kind"] == "seq" and row["ref_size"] > 0
    assert simulate(row["code"], row["test"], row["ref"]).passed
    assert not simulate(COUNTER_WRONG, row["test"], row["ref"]).passed


@needs_iverilog
@needs_yosys
def test_submodules_are_renamed_so_candidates_can_reuse_names():
    from vrl.sim import simulate
    row = build({"id": "t2", "source": "test", "desc": "2-bit adder add2.", "code": ADDER_WITH_SUB}, do_synth=False)
    assert "module fa_ref" in row["ref"] and "module fa " in row["code"]
    assert row["kind"] == "comb" and row["samples"] == 16  # exhaustive over 4 input bits
    assert simulate(row["code"], row["test"], row["ref"]).passed


@needs_iverilog
@needs_yosys
def test_degenerate_reference_is_rejected():
    const = "module k (input a, output y); assign y = 1'b0; endmodule\n"
    try:
        build({"id": "t3", "source": "test", "desc": "x", "code": const}, do_synth=False)
    except Reject as e:
        assert "stub" in str(e)
    else:
        raise AssertionError("constant design should be rejected")
