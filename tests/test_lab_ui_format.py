"""A0b - display arithmetic of fmcwsim/lab_ui.py: engineering prefixes, round-trip cleaning, chips. Oracles: explicit tables and a prefix-parsing inverse written here."""
import math
import re

import numpy as np
import pytest

from test_lab_ui_common import U

PREFIX_EXP = {"y": -24, "z": -21, "a": -18, "f": -15, "p": -12, "n": -9, "µ": -6, "m": -3, "": 0, "k": 3, "M": 6, "G": 9, "T": 12, "P": 15}


@pytest.mark.parametrize("value,unit,sig,expected", [
    (2.1475e9, "Hz", 5, "2.1475 GHz"), (1.5e-3, "s", 4, "1.5 ms"), (0.0, "V", 4, "0 V"), (-3.2e-3, "V", 4, "-3.2 mV"), (1e-6, "s", 4, "1 µs"),
    (999.96e-3, "V", 4, "1 V"), (505e6, "Hz", 4, "505 MHz"), (-23.456, "dB", 4, "-23.46 dB"), (1500.0, "m^2", 4, "1500 m^2"), (0.2, "Hz", 4, "200 mHz"),
    (3.0, "1", 4, "3"), (1.0e12, "Hz", 4, "1 THz"), (7.0, "rad", 4, "7 rad"), (2.5e-9, "s", 4, "2.5 ns")])
def test_eng_format_table(value, unit, sig, expected):
    assert U.eng_format(value, unit, sig) == expected


@pytest.mark.parametrize("value,unit,expected", [
    (0.0123, "1/s", "0.0123 1/s"), (5.0e3, "1/s", "5000 1/s"), (1.836e3, "1/s", "1836 1/s"),            # a prefix on a numerator of 1 is malformed ('k1/s')
    (0.0123, "dBc/Hz", "0.0123 dBc/Hz"), (-101.5, "dBc/Hz", "-101.5 dBc/Hz"), (0.0123, "dBFS", "0.0123 dBFS"), (0.0123, "LSB", "0.0123 LSB"),
    (0.0123, "counts/s", "0.0123 counts/s"), (2.0e6, "counts/s", "2e+06 counts/s"), (1.2e6, "1/V", "1.2e+06 1/V"), (3.0e-3, "bit", "0.003 bit"),
    (0.0123, "mdB", "0.0123 mdB"),
    (0.0123, "V/Hz", "12.3 mV/Hz"), (4.0e3, "rad/s", "4 krad/s"), (2.5e6, "V/m", "2.5 MV/m")])    # compound units whose FIRST token is an SI unit keep the prefix
def test_eng_format_compound_and_non_prefixable_units(value, unit, expected):
    """ui-sci-A0b-03: 'k1/s', 'mdBc/Hz', 'mLSB' were printed (the numbers were right, the unit strings malformed; the scope-7 impulse response carries '1/s')."""
    assert U.eng_format(value, unit, 4) == expected


@pytest.mark.parametrize("unit", ["1/s", "1/V", "dBc/Hz", "dBFS", "LSB", "counts/s", "counts", "bit", "bits", "sample", "samples", "bins", "m^2", "1", "", "dB", "rad", "mdB", "dBm/Hz"])
def test_scaled_unit_never_glues_a_prefix_to_these_units(unit):
    for ref in (1e-9, 1e-3, 1.0, 1e3, 1e9):
        f, u = U.scaled_unit(unit, ref)
        assert f == 1.0 and u == ("" if unit == "1" else unit), (unit, ref, f, u)
    assert not U.unit_takes_prefix(unit)


def test_scaled_unit_keeps_the_prefix_for_si_first_compound_units():
    for unit in ("Hz", "V", "Hz/V", "V/m", "rad/s", "W/Hz", "s"):
        f, u = U.scaled_unit(unit, 2.5e6)
        assert f == pytest.approx(1e-6) and u == "M" + unit, unit


def test_eng_format_special_values():
    assert U.eng_format(float("nan"), "V") == "NaN"
    assert U.eng_format(float("inf"), "Hz") == "inf Hz"
    assert U.eng_format(float("-inf"), "Hz") == "-inf Hz"
    assert U.eng_format(1 + 2j, "V") == "1 V + j2 V"
    assert U.eng_format(1 - 2j, "V") == "1 V - j2 V"


def test_eng_format_parses_back_within_the_significant_digits():
    """Oracle: the printed mantissa times 10^(prefix exponent) equals the value to 4 significant digits (relative 5e-4), for random magnitudes 1e-15 ... 1e14."""
    rng = np.random.default_rng(20261128)
    for v in np.concatenate([10.0 ** rng.uniform(-15, 14, 400) * rng.choice([-1, 1], 400), [0.999999, 999.9996, 1e3, 1e-3]]):
        s = U.eng_format(float(v), "Hz", 4)
        m = re.fullmatch(r"(-?[0-9.e+-]+) (.?)Hz", s)
        assert m, s
        mant, pre = float(m.group(1)), m.group(2)
        assert abs(mant) < 1000.0 + 1e-9, s
        back = mant * 10.0 ** PREFIX_EXP[pre]
        assert abs(back - v) <= 5.0e-4 * abs(v), (v, s)


def test_prefix_for_and_scaled_unit():
    assert U.prefix_for(2.1475e9) == (pytest.approx(1e-9), "G")
    assert U.prefix_for(0.02) == (pytest.approx(1e3), "m")
    assert U.prefix_for(0.0) == (1.0, "")
    assert U.prefix_for(float("nan")) == (1.0, "")
    f, u = U.scaled_unit("Hz/V", 101e6)
    assert (f, u) == (pytest.approx(1e-6), "MHz/V")
    assert U.scaled_unit("dB", 123.0) == (1.0, "dB")
    assert U.scaled_unit("1", 1e6) == (1.0, "")
    assert U.scaled_unit("m^2", 1e6) == (1.0, "m^2")             # a prefix of a squared unit would be wrong: none
    assert U.unit_takes_prefix("Hz") and not U.unit_takes_prefix("rad") and not U.unit_takes_prefix("m^2")


def test_clean_float_removes_the_scaling_round_trip_error():
    """x / 1e9 * 1e9 is not always x in binary floating point; clean_float restores the 15-digit value, so an unchanged control never moves a hash."""
    rng = np.random.default_rng(7)
    bad = 0
    for _ in range(2000):
        mant = float(round(rng.uniform(1, 999), int(rng.integers(0, 5))))
        scale = float(rng.choice([1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9, 1.0]))
        x = mant * scale if scale >= 1 else mant / (1.0 / scale)
        x = float(f"{x:.12g}")
        w = U.clean_float(x / scale)
        if w * scale != x:
            bad += 1
        assert U.clean_float(w * scale) == U.clean_float(x)
    assert bad > 0, "the oracle would be vacuous if raw scaling always round-tripped"


def test_clean_float_known_cases():
    assert U.clean_float(2147500000.0000002) == 2147500000.0
    assert U.clean_float(0.1 + 0.2) == 0.3


@pytest.mark.parametrize("text,expected", [("2.5.4", (2, 5, 4)), ("8.1.0rc1", (8, 1, 0)), ("7.7.1", (7, 7, 1)), ("1.26", (1, 26)), ("x", ()), ("3.rc", (3,))])
def test_version_tuple(text, expected):
    assert U.version_tuple(text) == expected


def test_chip_html_escapes_text_and_names_the_status():
    h = U.chip_html("REFUSED", "<b>x</b> & y")
    assert "lab-chip-REFUSED" in h and "&lt;b&gt;x&lt;/b&gt; &amp; y" in h and "<b>x</b>" not in h
    assert "REFUSED" in h
    for st in ("NOT_EVALUATED", "MODEL", "DERIVED_CONDITIONAL", "SUPPORTED", "STALE", "CURRENT", "NOT_COMPUTED", "RUNNING", "ERROR"):
        assert U.chip_html(st).count(st.replace("_", " ")) >= 1
        assert st in U.STATUS_MEANING
    assert set(U.STATUS_MEANING) >= {"REFUSED", "NOT_EVALUATED", "MODEL", "DERIVED_CONDITIONAL", "SUPPORTED"}


def test_status_vocabulary_is_the_project_vocabulary():
    from fmcwsim import lab_core as L
    assert set(L.STATUSES) <= set(U.STATUS_STYLE)
    assert set(U.STATUS_ORDER) == set(L.STATUSES)
    assert U.STATUS_ORDER[0] == "REFUSED" and U.STATUS_ORDER[-1] == "SUPPORTED"
