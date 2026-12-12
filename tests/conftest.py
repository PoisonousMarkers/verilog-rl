"""Shared fixtures: a tiny VerilogEval-style problem (spec, reference, testbench) written for these tests.

The testbench follows the VerilogEval v2 convention: top module `tb` instantiates RefModule and TopModule,
drives random stimulus and prints `Mismatches: N in M samples`.
"""
import os
import shutil

import pytest

# On CI a missing simulator or synthesizer must fail the run, not quietly skip most of the suite.
if os.environ.get("CI"):
    _missing = [t for t in ("iverilog", "vvp", "yosys") if shutil.which(t) is None]
    if _missing:
        raise RuntimeError(f"CI run without {', '.join(_missing)}: the reward-pipeline tests would all be skipped")

needs_iverilog = pytest.mark.skipif(shutil.which("iverilog") is None, reason="Icarus Verilog not installed")
needs_yosys = pytest.mark.skipif(shutil.which("yosys") is None, reason="Yosys not installed")

REF = """module RefModule (input [3:0] a, input [3:0] b, output [3:0] y);
  assign y = a & b;
endmodule
"""

GOOD = """module TopModule (input [3:0] a, input [3:0] b, output [3:0] y);
  assign y = b & a;
endmodule
"""

WRONG = """module TopModule (input [3:0] a, input [3:0] b, output [3:0] y);
  assign y = a | b;
endmodule
"""

SYNTAX_ERROR = """module TopModule (input [3:0] a, input [3:0] b, output [3:0] y)
  assign y = a & ;
endmodule
"""

TEST = """`timescale 1 ps/1 ps
module tb();
  reg [3:0] a, b;
  wire [3:0] y_ref, y_dut;
  integer i, mismatches;
  RefModule good1 (.a(a), .b(b), .y(y_ref));
  TopModule top1 (.a(a), .b(b), .y(y_dut));
  initial begin
    mismatches = 0;
    for (i = 0; i < 64; i = i + 1) begin
      {a, b} = $random;
      #1;
      if (y_ref !== y_dut) mismatches = mismatches + 1;
    end
    $display("Mismatches: %1d in %1d samples", mismatches, 64);
    $finish;
  end
endmodule
"""

COUNTER = """module TopModule (input clk, input reset, output reg [7:0] q);
  always @(posedge clk) begin
    if (reset) q <= 8'd0;
    else q <= q + 8'd1;
  end
endmodule
"""


def fenced(code: str, lang: str = "verilog") -> str:
    return f"Here is the design.\n\n```{lang}\n{code}```\n"


@pytest.fixture
def problem():
    return {"ref": REF, "test": TEST, "good": GOOD, "wrong": WRONG, "syntax_error": SYNTAX_ERROR}
