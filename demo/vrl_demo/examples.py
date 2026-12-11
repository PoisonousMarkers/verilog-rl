"""Gallery problems for the demo, written for it (not taken from VerilogEval, so nothing leaks into or
out of the benchmark). Each has a VerilogEval-style spec and a reference design (module RefModule);
the self-checking testbench is generated from the reference's ports (see hdl.testbench).

`base_mock` is only used by the mock backend: a plausible answer of the kind small base models give,
sometimes wrong, so the UI can be exercised without a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from . import hdl

HEADER = ("I would like you to implement a module named TopModule with the following interface. "
          "All input and output ports are one bit unless otherwise specified.\n\n")


@dataclass
class Example:
    id: str
    title: str
    tag: str           # short category shown on the card
    ports: str
    desc: str
    ref: str = ""
    base_mock: str = ""

    @property
    def spec(self) -> str:
        return HEADER + self.ports.strip("\n") + "\n\n" + self.desc.strip()

    @property
    def has_ref(self) -> bool:
        return bool(self.ref)

    @cached_property
    def interface(self) -> hdl.Interface:
        itf, log = hdl.interface(self.ref, prefer="RefModule")
        if itf is None:
            raise RuntimeError(f"reference for {self.id} does not elaborate: {log}")
        return hdl.Interface("TopModule", itf.ports)

    @cached_property
    def testbench(self) -> str:
        return hdl.testbench(self.interface, with_ref=True)


def _fence(code: str, before: str = "", after: str = "") -> str:
    return f"{before}```verilog\n{code.strip()}\n```\n{after}"


EXAMPLES: list[Example] = [
    Example(
        "popcount8", "Population count", "combinational",
        " - input  in (8 bits)\n - output out (4 bits)",
        "The module should output the number of '1' bits in the 8-bit input vector.",
        ref="""module RefModule (input [7:0] in, output [3:0] out);
  assign out = in[0] + in[1] + in[2] + in[3] + in[4] + in[5] + in[6] + in[7];
endmodule""",
        base_mock=_fence("""module TopModule (
  input [7:0] in,
  output reg [3:0] out
);
  integer i;
  always @(*) begin
    out = 0;
    for (i = 0; i < 8; i = i + 1) begin
      if (in[i] == 1'b1)
        out = out + 1;
    end
  end
endmodule""", "Here is the Verilog code for the population count module:\n\n"),
    ),
    Example(
        "prio8", "Priority encoder", "combinational",
        " - input  req (8 bits)\n - output idx (3 bits)\n - output valid",
        "Implement an 8-input priority encoder. idx is the index of the highest-numbered bit of req "
        "that is 1 (so req[7] has the highest priority). valid is 1 if any bit of req is 1. If no bit "
        "is set, idx must be 0.",
        ref="""module RefModule (input [7:0] req, output reg [2:0] idx, output valid);
  integer i;
  always @(*) begin
    idx = 3'd0;
    for (i = 0; i < 8; i = i + 1)
      if (req[i]) idx = i[2:0];
  end
  assign valid = |req;
endmodule""",
        base_mock=_fence("""module TopModule (
  input [7:0] req,
  output reg [2:0] idx,
  output reg valid
);
  always @(*) begin
    valid = 1'b1;
    casez (req)
      8'b???????1: idx = 3'd0;
      8'b??????10: idx = 3'd1;
      8'b?????100: idx = 3'd2;
      8'b????1000: idx = 3'd3;
      8'b???10000: idx = 3'd4;
      8'b??100000: idx = 3'd5;
      8'b?1000000: idx = 3'd6;
      8'b10000000: idx = 3'd7;
      default: begin idx = 3'd0; valid = 1'b0; end
    endcase
  end
endmodule""", "Sure! Here's a priority encoder using a casez statement:\n\n"),
    ),
    Example(
        "satadd8", "Saturating adder", "arithmetic",
        " - input  a (8 bits)\n - input  b (8 bits)\n - output sum (8 bits)\n - output sat",
        "Add the two unsigned 8-bit inputs. If the true sum does not fit in 8 bits, sum must be 255 "
        "(saturate) and sat must be 1; otherwise sum is the true sum and sat is 0.",
        ref="""module RefModule (input [7:0] a, input [7:0] b, output [7:0] sum, output sat);
  wire [8:0] s = a + b;
  assign sat = s[8];
  assign sum = s[8] ? 8'hFF : s[7:0];
endmodule""",
        base_mock=_fence("""module TopModule (
  input [7:0] a,
  input [7:0] b,
  output [7:0] sum,
  output sat
);
  wire [7:0] s;
  assign s = a + b;
  assign sat = (s < a) ? 1'b1 : 1'b0;
  assign sum = s;
endmodule""", "Here is the implementation of the saturating adder:\n\n"),
    ),
    Example(
        "absdiff8", "Absolute difference", "arithmetic",
        " - input  a (8 bits)\n - input  b (8 bits)\n - output d (8 bits)",
        "Output the absolute difference |a - b| of the two unsigned 8-bit inputs.",
        ref="""module RefModule (input [7:0] a, input [7:0] b, output [7:0] d);
  assign d = (a > b) ? a - b : b - a;
endmodule""",
        base_mock=_fence("""module TopModule (
  input [7:0] a,
  input [7:0] b,
  output reg [7:0] d
);
  reg [8:0] diff;
  always @(*) begin
    diff = a - b;
    if (diff[8])
      d = ~diff[7:0] + 1;
    else
      d = diff[7:0];
  end
endmodule""", "Below is a module that computes the absolute difference:\n\n"),
    ),
    Example(
        "counter4", "Counter with enable", "sequential",
        " - input  clk\n - input  reset\n - input  en\n - output q (4 bits)",
        "Build a 4-bit up counter. All flip-flops are clocked on the positive edge of clk. reset is "
        "active-high and synchronous and sets q to 0. When en is 1 the counter increments, wrapping "
        "from 15 to 0; when en is 0 it holds its value. reset has priority over en.",
        ref="""module RefModule (input clk, input reset, input en, output reg [3:0] q);
  always @(posedge clk)
    if (reset) q <= 4'd0;
    else if (en) q <= q + 4'd1;
endmodule""",
        base_mock=_fence("""module TopModule (
  input clk,
  input reset,
  input en,
  output reg [3:0] q
);
  always @(posedge clk or posedge reset) begin
    if (reset)
      q <= 4'b0000;
    else if (en) begin
      if (q == 4'b1111)
        q <= 4'b0000;
      else
        q <= q + 1;
    end
  end
endmodule""", "Here's a 4-bit counter with enable:\n\n"),
    ),
    Example(
        "edge_rise", "Rising-edge detector", "sequential",
        " - input  clk\n - input  reset\n - input  sig\n - output pulse",
        "pulse must be 1 for exactly one clock cycle after sig changes from 0 to 1. More precisely: "
        "on each positive edge of clk, pulse becomes 1 if sig is 1 now and sig was 0 at the previous "
        "positive edge, otherwise 0. reset is active-high and synchronous; it clears pulse and makes the "
        "previous value of sig count as 0.",
        ref="""module RefModule (input clk, input reset, input sig, output reg pulse);
  reg prev;
  always @(posedge clk)
    if (reset) begin prev <= 1'b0; pulse <= 1'b0; end
    else begin prev <= sig; pulse <= sig & ~prev; end
endmodule""",
        base_mock=_fence("""module TopModule (
  input clk,
  input reset,
  input sig,
  output pulse
);
  reg sig_d;
  always @(posedge clk) begin
    if (reset)
      sig_d <= 1'b0;
    else
      sig_d <= sig;
  end
  assign pulse = sig & ~sig_d;
endmodule""", "This edge detector registers sig and compares it with the current value:\n\n"),
    ),
    Example(
        "seq1011", "Sequence detector (1011)", "FSM",
        " - input  clk\n - input  reset\n - input  x\n - output z",
        "Detect the bit pattern 1011 on the serial input x, which is sampled on each positive edge of "
        "clk, oldest bit first. z is 1 whenever the last four sampled bits were 1, 0, 1, 1 (in that "
        "order), and 0 otherwise. Overlapping patterns count (1011011 contains two). reset is "
        "active-high and synchronous and forgets all previously sampled bits.",
        ref="""module RefModule (input clk, input reset, input x, output z);
  reg [3:0] sr;
  reg [2:0] n;
  always @(posedge clk)
    if (reset) begin sr <= 4'd0; n <= 3'd0; end
    else begin sr <= {sr[2:0], x}; if (n != 3'd4) n <= n + 3'd1; end
  assign z = (n == 3'd4) && (sr == 4'b1011);
endmodule""",
        base_mock=_fence("""module TopModule (
  input clk,
  input reset,
  input x,
  output z
);
  parameter S0 = 3'd0, S1 = 3'd1, S2 = 3'd2, S3 = 3'd3, S4 = 3'd4;
  reg [2:0] state, next_state;

  always @(posedge clk) begin
    if (reset) state <= S0;
    else state <= next_state;
  end

  always @(*) begin
    case (state)
      S0: next_state = x ? S1 : S0;
      S1: next_state = x ? S1 : S2;
      S2: next_state = x ? S3 : S0;
      S3: next_state = x ? S4 : S2;
      S4: next_state = x ? S1 : S0;
      default: next_state = S0;
    endcase
  end

  assign z = (state == S4);
endmodule""", "I'll implement this as a Moore FSM:\n\n"),
    ),
    Example(
        "lfsr8", "8-bit LFSR", "sequential",
        " - input  clk\n - input  reset\n - output q (8 bits)",
        "Implement an 8-bit Fibonacci LFSR clocked on the positive edge of clk. On each clock, q shifts "
        "left by one and the new q[0] is q[7] ^ q[5] ^ q[4] ^ q[3] (computed from the old value). reset "
        "is active-high and synchronous and loads q with 8'h01.",
        ref="""module RefModule (input clk, input reset, output reg [7:0] q);
  always @(posedge clk)
    if (reset) q <= 8'h01;
    else q <= {q[6:0], q[7] ^ q[5] ^ q[4] ^ q[3]};
endmodule""",
        base_mock=_fence("""module TopModule (
  input clk,
  input reset,
  output reg [7:0] q
);
  wire feedback;
  assign feedback = q[7] ^ q[5] ^ q[4] ^ q[3];
  always @(posedge clk) begin
    if (reset)
      q <= 8'h01;
    else
      q <= {q[6:0], feedback};
  end
endmodule""", "Here is the LFSR:\n\n"),
    ),
    Example(
        "pwm8", "PWM generator (no reference)", "free-form",
        " - input  clk\n - input  reset\n - input  duty (8 bits)\n - output pwm",
        "Generate a PWM signal. An internal 8-bit counter counts up on every clock and wraps. pwm is 1 "
        "while the counter is less than duty. reset is active-high and synchronous.",
    ),
]

BY_ID = {e.id: e for e in EXAMPLES}
BY_SPEC = {e.spec.strip(): e for e in EXAMPLES}


def match(spec: str) -> Example | None:
    return BY_SPEC.get((spec or "").strip())


def mock_answers() -> dict[str, dict[str, str]]:
    out = {}
    for e in EXAMPLES:
        if e.ref:
            out[e.id] = {"rl": _fence(e.ref.replace("module RefModule", "module TopModule", 1),
                                      "A compact implementation:\n\n"),
                         "base": e.base_mock}
    return out
