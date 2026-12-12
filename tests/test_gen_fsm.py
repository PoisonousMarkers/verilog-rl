"""The synthetic FSM generator: machines behave as their descriptions say, references pass, splits stay disjoint."""
import random

import pytest

from dataset.gen_fsm import (FAMILIES, Machine, canonical, check_machine, detector_machine, filter_machine, job, lit_expr,
                             mod_machine, position_machine, split_rows)


def run(m: Machine, xs):
    """[(output while x is applied, Moore output right after the clock edge)]"""
    s, out = m.reset, []
    for x in xs:
        now = m.out[s][x]
        s = m.nxt[s][x]
        out.append((now, m.out[s][0]))
    return out


@pytest.mark.parametrize("pat", ["101", "111", "0110", "1010", "11011", "000"])
@pytest.mark.parametrize("overlap", [True, False])
def test_detector_matches_naive_search(pat, overlap):
    rng = random.Random(pat)
    bits = [rng.randrange(2) for _ in range(400)]
    want, start = [], 0
    for i in range(len(bits)):
        lo = i + 1 - len(pat)
        hit = lo >= start and "".join(map(str, bits[lo: i + 1])) == pat
        want.append(int(hit))
        if hit and not overlap:
            start = i + 1
    assert sum(want) > 3
    assert [a for a, _ in run(detector_machine(pat, overlap, moore=False), bits)] == want
    assert [b for _, b in run(detector_machine(pat, overlap, moore=True), bits)] == want


def test_filter_mod_position_match_naive_models():
    rng = random.Random(0)
    bits = [int(rng.random() < 0.6) for _ in range(500)]
    for up, down in ((1, 3), (3, 2), (4, 4), (2, 1)):
        level, runlen, want = 0, 0, []
        for b in bits:
            runlen = runlen + 1 if b != level else 0
            if runlen == (up if level == 0 else down):
                level, runlen = 1 - level, 0
            want.append(level)
        assert [b for _, b in run(filter_machine(up, down), bits)] == want
    ones = 0
    for (_, got), b in zip(run(mod_machine(5, 2), bits), bits):
        ones += b
        assert got == (ones % 5 == 2)
    xs, pos = [rng.randrange(4) for _ in range(500)], 2
    for (_, got), x in zip(run(position_machine(5, 2, "hold"), xs), xs):
        pos = min(4, max(0, pos + (x == 1) - (x == 2)))
        assert got == (pos == 0) * 2 + (pos == 4)


def test_lit_expr_all_two_input_functions():
    for f in range(16):
        truth = [f >> x & 1 for x in range(4)]
        e = lit_expr(truth, ["a", "b"]).replace("1'b", "")
        for x in range(4):
            assert eval(e, {"a": x >> 1, "b": x & 1}) & 1 == truth[x], (truth, e)


def machine(nxt, out):
    return Machine([f"S{i}" for i in range(len(nxt))], 0, nxt, out, 1, 1, True)


def test_degenerate_machines_are_rejected():
    assert check_machine(machine([[0, 1], [1, 0], [0, 1]], [[0, 0], [1, 1], [0, 0]])) == "unreachable state"
    assert check_machine(machine([[0, 1], [1, 0]], [[1, 1], [1, 1]])) == "equivalent states"
    assert check_machine(machine([[1, 1], [0, 0]], [[0, 0], [1, 1]])) == "unused input"
    assert check_machine(machine([[0, 1], [1, 0]], [[0, 0], [1, 1]])) is None


def test_canonical_ignores_names_and_state_order():
    a = Machine(["A", "B"], 0, [[0, 1], [1, 0]], [[0, 0], [1, 1]], 1, 1, True)
    b = Machine(["RUN", "IDLE"], 1, [[0, 1], [1, 0]], [[1, 1], [0, 0]], 1, 1, True)
    assert canonical(a) == canonical(b)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_each_family_builds(family, tmp_path):
    """build() simulates the reference against its testbench and rejects constant outputs."""
    ok = [r["row"] for r in (job((i, family, 99, str(tmp_path))) for i in range(6)) if "row" in r]
    assert len(ok) >= 2
    for r in ok:
        assert "module TopModule" in r["code"] and "module RefModule" in r["ref"]
        assert r["kind"] == ("comb" if family == "next_state" else "seq")


def test_split_keeps_machines_together():
    s = split_rows([{"sig": str(i // 3), "id": i} for i in range(300)], 30, 120)
    assert len(s["val"]) == 30 and len(s["rl"]) == 120 and len(s["sft"]) == 150
    v, r, f = ({x["sig"] for x in s[k]} for k in ("val", "rl", "sft"))
    assert not (v & r or v & f or r & f)
