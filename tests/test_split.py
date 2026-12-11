import json

from scripts.split_data import assign, main


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_split_is_disjoint_and_keeps_hard_for_rl(tmp_path, monkeypatch):
    rl = [{"id": f"r{i}", "spec": f"spec {i}", "test": "t", "ref": "r",
           "difficulty": ["easy", "medium", "hard"][i % 3]} for i in range(300)]
    sft = [{"id": f"r{i}", "spec": f"spec {i}", "code": "c"} for i in range(300)]
    _write(tmp_path / "rl.jsonl", rl); _write(tmp_path / "sft.jsonl", sft)
    monkeypatch.setattr("sys.argv", ["x", "--rl", str(tmp_path / "rl.jsonl"), "--sft", str(tmp_path / "sft.jsonl"),
                                     "--rl-out", str(tmp_path / "rl_out.jsonl"), "--sft-out", str(tmp_path / "sft_out.jsonl")])
    main()
    rl_out = [json.loads(l) for l in open(tmp_path / "rl_out.jsonl")]
    sft_out = [json.loads(l) for l in open(tmp_path / "sft_out.jsonl")]
    assert not {r["spec"] for r in rl_out} & {r["spec"] for r in sft_out}
    assert len(rl_out) + len(sft_out) == 300
    assert {r["difficulty"] for r in rl if r["difficulty"] != "easy"} <= {r["difficulty"] for r in rl_out}
    assert 0 < sum(r["difficulty"] == "easy" for r in rl_out) < 100


def test_assign_is_deterministic():
    row = {"id": "abc", "spec": "s", "difficulty": "easy"}
    assert assign(row, 0.2) == assign(dict(row), 0.2)
