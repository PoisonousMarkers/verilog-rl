from vrl.sim import simulate

from .conftest import needs_iverilog

pytestmark = needs_iverilog


def test_correct_design_passes(problem):
    r = simulate(problem["good"], problem["test"], problem["ref"])
    assert r.status == "pass", r.log
    assert r.passed and r.mismatches == 0 and r.samples == 64


def test_wrong_design_fails(problem):
    r = simulate(problem["wrong"], problem["test"], problem["ref"])
    assert r.status == "fail"
    assert r.mismatches > 0


def test_syntax_error(problem):
    assert simulate(problem["syntax_error"], problem["test"], problem["ref"]).status == "compile_error"


def test_no_code(problem):
    assert simulate(None, problem["test"], problem["ref"]).status == "no_code"
    assert simulate("", problem["test"], problem["ref"]).status == "no_code"


def test_infinite_simulation_times_out(problem):
    hang = """module TopModule (input [3:0] a, input [3:0] b, output reg [3:0] y);
  initial forever #1 y = a & b;
endmodule
"""
    test = problem["test"].replace("$finish;", "")
    assert simulate(hang, test, problem["ref"], timeout=2).status == "timeout"
