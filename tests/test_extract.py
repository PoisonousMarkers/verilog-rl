from vrl.extract import extract_verilog

from .conftest import GOOD, WRONG, fenced


def test_fenced_block():
    assert extract_verilog(fenced(GOOD)) == GOOD.strip()


def test_language_tags():
    for lang in ("verilog", "systemverilog", "sv", "v", ""):
        assert extract_verilog(fenced(GOOD, lang)) == GOOD.strip()


def test_prefers_last_block_defining_topmodule():
    helper = "module helper(input a, output y); assign y = a; endmodule\n"
    text = fenced(WRONG) + "Actually, fixed:\n" + fenced(GOOD) + "And a helper:\n" + fenced(helper)
    assert extract_verilog(text) == GOOD.strip()


def test_unfenced_module():
    assert extract_verilog("Sure:\n" + GOOD + "\nDone.") == GOOD.strip()


def test_no_code():
    assert extract_verilog("I cannot help with that.") is None
    assert extract_verilog("```python\nprint('hi')\n```") is None
