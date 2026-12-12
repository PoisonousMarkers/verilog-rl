"""scripts.bootstrap_ci (error bars over problems) and scripts.val_twins (held-out problems with a training twin)."""
import json

from scripts.bootstrap_ci import counts_from_samples, paired_diff, pass1_ci
from scripts.val_twins import find_twins, iface_key, report
from tests.conftest import needs_yosys


def test_counts_from_samples(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text("\n".join(json.dumps({"name": n, "status": s}) for n, s in
                           [("a", "pass"), ("a", "fail"), ("b", "compile_error"), ("b", "pass"), ("b", "pass")]))
    assert counts_from_samples(f) == {"a": [1, 2], "b": [2, 3]}


def test_pass1_ci_brackets_the_mean_and_respects_subset():
    counts = {f"p{i}": [i % 5, 4] for i in range(60)}
    r = pass1_ci(counts, reps=2000)
    assert r["problems"] == 60 and r["lo"] < r["pass@1"] < r["hi"] and r["pass@1"] == 0.5
    assert pass1_ci(counts, names={"p4", "p9"}, reps=200)["pass@1"] == 1.0


def test_paired_diff_sees_a_consistent_gain_and_not_noise():
    a = {f"p{i}": [2, 10] for i in range(80)}
    gain = paired_diff(a, {k: [3 + (i % 2), 10] for i, k in enumerate(a)}, reps=2000)
    assert gain["diff"] > 0.1 and gain["lo"] > 0 and gain["p"] < 0.01 and gain["better"] == 80
    noise = paired_diff(a, {k: [2 + (1 if i % 2 else -1), 10] for i, k in enumerate(a)}, reps=2000)
    assert abs(noise["diff"]) < 1e-9 and noise["lo"] < 0 < noise["hi"] and noise["p"] > 0.5
    assert paired_diff(a, a, names={"p1", "p2"}, reps=100)["problems"] == 2


SPEC = ("I would like you to implement a module named TopModule.\n\n - input  a (4 bits)\n - input  b (4 bits)\n"
        " - output y (4 bits)\n\n{text}\n")


def _row(i, text, expr, ports="input [3:0] a, input [3:0] b, output [3:0] y"):
    return {"id": i, "spec": SPEC.format(text=text), "ref": f"module RefModule ({ports});\n  assign y = {expr};\nendmodule\n"}


def test_iface_key_ignores_port_order():
    other = SPEC.format(text="x").replace(" - input  a (4 bits)\n - input  b (4 bits)\n",
                                          " - input  b (4 bits)\n - input  a (4 bits)\n")
    assert iface_key(SPEC.format(text="x")) == iface_key(other)
    assert iface_key(SPEC.format(text="x")) != iface_key(other.replace("y (4 bits)", "y (5 bits)"))


@needs_yosys
def test_find_twins_matches_same_function_reworded():
    held = [_row("v1", "AND the inputs.", "a & b"), _row("v2", "XOR the inputs.", "a ^ b")]
    pool = [_row("t1", "Bitwise conjunction, written differently.", "~(~a | ~b)"), _row("t2", "OR them.", "a | b")]
    twins = find_twins(held, pool, {"t1": "sft", "t2": "rl"})
    assert twins == {"v1": [["t1", "sft", "proven"]]}
    rep = report(held, ["row0", "row1"], twins)
    assert rep["with_twin"] == 1 and rep["twin_in_sft"] == 1 and rep["twin_in_rl"] == 0
    assert rep["clean_names"] == ["row1"] and rep["twins"]["row0"]["id"] == "v1"
