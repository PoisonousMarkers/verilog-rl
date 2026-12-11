import pytest

from vrl.dataset import load_verilogeval, ref_as_top
from vrl.prompting import chat_messages

from .conftest import REF, TEST


def test_load_verilogeval_layout(tmp_path):
    d = tmp_path / "dataset_spec-to-rtl"
    d.mkdir()
    for name in ("Prob002_b", "Prob001_a"):
        (d / f"{name}_prompt.txt").write_text(f"spec for {name}")
        (d / f"{name}_ref.sv").write_text(REF)
        (d / f"{name}_test.sv").write_text(TEST)
    probs = load_verilogeval(tmp_path)
    assert [p.name for p in probs] == ["Prob001_a", "Prob002_b"]
    assert probs[0].prompt == "spec for Prob001_a"
    assert "module TopModule" in ref_as_top(probs[0])
    assert "RefModule" not in ref_as_top(probs[0])


def test_missing_benchmark_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="verilog-eval"):
        load_verilogeval(tmp_path)


def test_chat_messages():
    m = chat_messages("  Build an AND gate.  ")
    assert [x["role"] for x in m] == ["system", "user"]
    assert m[1]["content"].startswith("Build an AND gate.")
    assert "TopModule" in m[1]["content"]
