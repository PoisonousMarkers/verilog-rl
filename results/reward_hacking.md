# Reward hacking log

Samples that passed the testbench and synthesized smaller than the reference but were not proven equivalent (Yosys miter + SAT), so they got no size bonus.

## 2026-12-11 17:19 verithoughts_19489: size 15 vs reference 24 (counterexample)

```verilog
module TopModule (
  input clk_in,
  input reset,
  input [7:0] divider,
  output reg clk_out
);

  reg [7:0] counter = 0;

  always @(posedge clk_in or posedge reset) begin
    if (reset) begin
      clk_out <= 0;
      counter <= 0;
    end else begin
      if (counter == divider) begin
        clk_out <= ~clk_out;
      end
      counter <= counter + 1;
    end
  end

endmodule
```

