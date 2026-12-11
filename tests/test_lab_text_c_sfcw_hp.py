"""A1c round 2 (ped-A1c-R1-SFCW): an AC-coupling high-pass is NOT a DC-phasor filter for an SFCW record.

The reviewer found that S7-C7 / S9-C11 read |H_HP(f_m)| for SFCW as for CW and printed VIOLATED ('motion lines suppressed'), while the engine estimate hardly changes. ORACLE: the engine itself
(lab_chain -> ext_chain with the route sfcw_displacement, block B9, explicit run) on the scaled SFCW preset (f_m = 2 Hz, x_r = 30 mm, T_step 4 ms, 8 steps), with and without a 10 Hz first-order
high-pass; the truth is the preset value and is never fed to the estimator.

TOLERANCES (EMPIRICAL, preset-specific, from build_lab/A1c_text/scripts/sfcw_hp_sweep.py): without the high-pass the engine amplitude is within 1 % of 30 mm (measured 0.25 %) and f within 1e-3 Hz;
with the 10 Hz corner the amplitude is within 3 % of the one without (measured 1.4 %). The CW rule would predict -14.1 dB (a line ratio of 0.197): the assertions (ratio > 0.9) separate the two
readings by a factor of more than four, so the margin is not a tuned one."""
import math

import pytest

from fmcwsim import lab_chain as C, lab_core as L
from test_lab_text_c_common import T

PRESET = "ref_sfcw_iq_single_scaled_if"


def _cond(cid, st, scope="S7"):
    return {c.cid: c for c in T.evaluate_conditions(scope, st)}[cid]


def _hp(st, fc):
    return L.set_fields(st, [("if_chain.hpf_enabled", True), ("if_chain.hpf_fc_hz", fc), ("if_chain.output_tolerance_v", 20.0)])


def _estimate(st):
    b = C.ChainRunner().run(st, "B9", explicit=True).blocks["B9"]
    assert b.status == "EVALUATED"
    val = lambda k: float(getattr(b.derived[k], "value", b.derived[k]))
    return val("disp.oscillation.fit.amplitude_m"), val("disp.oscillation.fit.f_hz")


def test_the_sfcw_ac_coupling_condition_is_not_evaluated_and_names_the_sweep_rate():
    st = _hp(L.preset_state(PRESET), 10.0)
    g = st.generator
    f_sw = 1.0 / (g.sfcw_n_steps * g.sfcw_t_step_s)
    assert f_sw == pytest.approx(31.25, rel=1e-12)
    for scope, cid in (("S7", "S7-C7"), ("S9", "S9-C11")):
        r = _cond(cid, st, scope)
        assert r.status == "NOT_EVALUATED", (cid, r.status)
        assert "stepped waveform" in r.message and "31.25 Hz" in r.message and "DC phasor" in r.message
        assert r.value is None                                                                      # no |H_HP(f_m)| is reported for SFCW: that number would be the CW one
    # the CW and sawtooth readings of the same two conditions are unchanged (scipy-oracled in test_lab_text_c_conditions.py)
    cw = L.set_fields(st, [("generator.kind", "cw"), ("dsp.route", "cw_sidebands")])
    assert _cond("S7-C7", cw).status == "VIOLATED"


def test_the_engine_estimate_of_the_sfcw_oscillation_survives_a_ten_hertz_high_pass_where_the_cw_rule_predicted_suppression():
    st0 = L.preset_state(PRESET)
    tgt = [t for t in st0.targets.enabled if t.motion == "oscillating"][0]
    x_r, f_m = tgt.osc_amplitude_m, tgt.osc_frequency_hz
    assert (x_r, f_m) == (30e-3, 2.0)                                                               # the preset the sweep script and the review used
    a0, f0 = _estimate(st0)
    assert a0 == pytest.approx(x_r, rel=1e-2) and f0 == pytest.approx(f_m, abs=1e-3)
    st1 = _hp(st0, 10.0)
    a1, f1 = _estimate(st1)
    assert f1 == pytest.approx(f_m, abs=1e-3)
    assert a1 / a0 == pytest.approx(1.0, abs=3e-2) and a1 / a0 > 0.9
    cw_line_ratio = 10 ** (-14.1497 / 20.0)                                                         # what |H_HP(f_m)| (the CW reading) would have said: 0.197
    assert a1 / a0 > 4.0 * cw_line_ratio
    assert math.isfinite(a1)


def test_no_text_of_scopes_7_to_9_puts_sfcw_under_the_dc_phasor_reading_of_the_high_pass():
    """The CW reading (baseband DC phasor, |H_HP(f_m)|) was worded as 'CW / SFCW' in the conditions, the S7 interpretation and the S9 bullet. Scan every string and every condition formula /
    explanation: a mention of CW together with SFCW within 120 characters of 'DC phasor' / 'baseband phasor' / '|H_HP(f_m)|' is a regression."""
    import re
    from test_lab_text_c_common import all_strings
    pat = re.compile(r"CW\s*(?:or|/|and)\s*SFCW[^.]{0,120}(?:DC phasor|baseband phasor|\|H_HP\(f_m\)\|)|(?:DC phasor|baseband phasor|\|H_HP\(f_m\)\|)[^.]{0,120}CW\s*(?:or|/|and)\s*SFCW")
    strings = []
    for scope in ("S7", "S8", "S9"):
        strings += list(all_strings(T.SCOPE_TEXTS[scope]))
        strings += [c.formula for c in T.conditions(scope)] + [c.explanation for c in T.conditions(scope)]
    for plot_id in T.S7_PLOTS + T.S8_PLOTS + T.S9_PLOTS:
        strings += list(all_strings(T.plot_text(plot_id)))
    bad = [s[:160] for s in strings if pat.search(s)]
    assert not bad, bad
    assert "NOT_EVALUATED" in {c.cid: c for c in T.conditions("S7")}["S7-C7"].formula
