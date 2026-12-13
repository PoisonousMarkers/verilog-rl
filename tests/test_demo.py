"""Demo pipeline: gallery references pass their own generated testbenches, known-bad answers fail, the
waveform renders, and custom specs are compiled and simulated without a reference. Mock model only."""
import sys
from pathlib import Path

import pytest

from .conftest import needs_iverilog, needs_yosys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))

from vrl_demo import hdl  # noqa: E402
from vrl_demo.examples import EXAMPLES, BY_ID, match, mock_answers  # noqa: E402
from vrl_demo.pipeline import evaluate  # noqa: E402
from vrl_demo.render import highlight, result_card, summary  # noqa: E402
from vrl_demo.models import MockBackend, GenParams, slot_configs  # noqa: E402
from vrl_demo.wave import parse_vcd  # noqa: E402

pytestmark = [needs_iverilog, needs_yosys]
GRADED = [e for e in EXAMPLES if e.has_ref]
# Mock "base" answers that are deliberately wrong; the others are correct but written differently.
BASE_SHOULD_FAIL = {"prio8", "satadd8", "edge_rise", "seq1011"}


@pytest.mark.parametrize("ex", GRADED, ids=lambda e: e.id)
def test_reference_passes_and_mock_base_behaves(ex):
    ans = mock_answers()[ex.id]
    good = evaluate(ans["rl"], ex)
    assert good.status == "pass" and good.mismatches == 0 and good.samples == hdl.CYCLES - 1
    assert good.synth is not None and "<svg" in good.wave_svg
    base = evaluate(ans["base"], ex)
    assert base.status == ("fail" if ex.id in BASE_SHOULD_FAIL else "pass")
    if base.status == "fail":
        assert base.hints and base.hints[0][1] > 0


def test_compile_error_and_no_code():
    ex = BY_ID["popcount8"]
    assert evaluate("```verilog\nmodule TopModule(input [7:0] in, output [3:0] out)\nendmodule\n```", ex).status == "compile_error"
    assert evaluate("I cannot help with that.", ex).status == "no_code"


def test_custom_spec_without_reference():
    code = "```verilog\nmodule Blinky(input clock, input rst_n, output reg led);\n always @(posedge clock) if (!rst_n) led <= 0; else led <= ~led;\nendmodule\n```"
    ev = evaluate(code, None)
    assert ev.status == "compiles" and ev.top == "Blinky" and not ev.reference
    assert ev.synth["ffs"] == 1
    sigs, end, _ = parse_vcd(hdl.run_for_waves(ev.code, hdl.testbench(hdl.interface(ev.code)[0], with_ref=False)).vcd)
    assert {"clock", "rst_n", "led"} <= set(sigs) and end > 0


def test_interface_reset_and_clock_detection():
    itf, _ = hdl.interface("module TopModule(input clk, input aresetn, input [15:0] d, output [15:0] q);\n assign q = d;\nendmodule")
    assert itf.clock == "clk" and itf.reset == ("aresetn", True)
    assert [p.name for p in itf.ports] == ["clk", "aresetn", "d", "q"] and itf.ports[2].width == 16


def test_match_and_render():
    ex = BY_ID["counter4"]
    assert match(ex.spec + "\n") is ex and match("something else") is None
    slots = slot_configs()
    ev = evaluate(mock_answers()["counter4"]["rl"], ex)
    html = result_card(slots["rl"], ev, "resp", 1.0, None)
    assert "Tests pass" in html and "<svg" in html
    assert "Both pass" in summary(slots["rl"], slots["base"], ev, ev, ex, None)
    assert '<span class="v-kw">module</span>' in highlight("module x; endmodule")


def test_mock_backend_streams_to_completion():
    b = MockBackend(mock_answers())
    out = list(b.stream(slot_configs()["rl"], BY_ID["lfsr8"].spec, GenParams(), "lfsr8"))
    assert out[-1].endswith("```\n") and len(out) > 2


@needs_yosys
def test_static_page_builds_from_committed_cache(monkeypatch):
    """The static gallery must render every gallery problem from the committed cache."""
    monkeypatch.setenv("RL_MODEL", "PoisonousMarkers/verilog-rl-qwen2.5-coder-1.5b-grpo")
    monkeypatch.delenv("RL_ADAPTER", raising=False)
    monkeypatch.delenv("VRL_BACKEND", raising=False)
    import build_static
    page = build_static.build("satadd8")
    for e in EXAMPLES:
        assert f'data-id="{e.id}"' in page
    assert "Tests pass" in page and "<svg" in page
