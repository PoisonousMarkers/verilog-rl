from vrl.synth import synthesize

from .conftest import COUNTER, GOOD, SYNTAX_ERROR, needs_yosys

pytestmark = needs_yosys


def test_combinational_design():
    s = synthesize(GOOD)
    assert s is not None
    assert s.ffs == 0
    assert 1 <= s.luts <= 4  # four 2-input ANDs
    assert s.dsp == 0 and s.bram == 0


def test_sequential_design_has_flip_flops():
    s = synthesize(COUNTER)
    assert s is not None
    assert s.ffs == 8
    assert s.carry > 0  # the incrementer maps onto CARRY4 chains, reset onto the FDRE R pin


def test_unsynthesizable_returns_none():
    assert synthesize(SYNTAX_ERROR) is None


def test_to_dict_round_trip():
    d = synthesize(GOOD).to_dict()
    assert set(d) == {"luts", "ffs", "carry", "dsp", "bram", "cells", "depth"}
