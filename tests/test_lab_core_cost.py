"""A0a -- the cost model of fmcwsim/lab_core.py: the cost class ('auto' / 'run') of EVERY recomputation is declared (all presets x all blocks), its structure (monotone in the record,
IF / ADC / DSP / targets / noise add cost) and its thresholds, and a MEASURED calibration against ext_chain.run on this machine (EMPIRICAL: wall-clock, factor-3 band, one process).
SYNTHETIC."""
import dataclasses
import time
import warnings

import pytest

import test_lab_core_common as T
from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as er
from fmcwsim import lab_core as L

SCALED = L.default_state("scaled_educational")
LAB = L.default_state("lab_class_example")


def rec(state, **kw):
    return dataclasses.replace(state, record=dataclasses.replace(state.record, **kw))


@pytest.mark.parametrize("name", L.preset_names())
def test_every_block_of_every_preset_has_a_declared_cost_class(name):
    tab = L.cost_table(L.preset_state(name))
    assert tuple(tab) == T.BLK
    for b, row in tab.items():
        assert row["class"] in L.COST_CLASSES and row["estimate_s"] > 0.0 and row["estimate_s"] < 1.0e4
        assert L.cost_class(b, L.preset_state(name)) == row["class"]
        assert (row["class"] == "auto") == (row["estimate_s"] <= L.AUTO_BUDGET_S)


def test_cost_estimate_structure():
    base = SCALED
    n = [2000, 5000, 10000, 20090, 40180]
    for blk in ("B3", "B6", "B9"):
        est = [L.cost_estimate_s(blk, rec(base, n_samples=k)) for k in n]
        assert est == sorted(est) and est[0] < est[-1], (blk, est)
    with_if = L.set_field(base, "if_chain.enabled", True)
    assert L.cost_estimate_s("B7", with_if) > L.cost_estimate_s("B7", base)
    assert L.cost_estimate_s("B6", with_if) == L.cost_estimate_s("B6", base)               # the chain cost is not in the mixer block
    assert L.cost_estimate_s("B9", with_if) > L.cost_estimate_s("B8", with_if) > L.cost_estimate_s("B7", with_if)
    two = L.add_target(base, L.TargetSpec(id="t2", motion="static", range_m=0.5))
    assert L.cost_estimate_s("B6", two) > L.cost_estimate_s("B6", base)
    noisy = L.set_field(L.set_field(base, "mixer.noise_mode", "envelope"), "mixer.noise_additive_band_hz", 100.0)
    assert L.cost_estimate_s("B6", noisy) > L.cost_estimate_s("B6", base) and L.cost_estimate_s("B5", noisy) == L.cost_estimate_s("B5", base)
    none = L.set_field(base, "dsp.route", "none")
    assert L.cost_estimate_s("B9", base) > L.cost_estimate_s("B9", none)
    # B1 / B2 depend on the generator window only
    big = L.set_field(base, "generator.spectrum_n_samples", 1 << 22)
    assert L.cost_estimate_s("B1", big) > L.cost_estimate_s("B1", base) and L.cost_estimate_s("B2", big) > L.cost_estimate_s("B2", base)          # B2 reads the generator window
    assert L.cost_estimate_s("B2", rec(base, n_samples=80000)) == L.cost_estimate_s("B2", base) and L.cost_estimate_s("B1", rec(base, n_samples=80000)) == L.cost_estimate_s("B1", base)
    assert L.cost_class("B1", base) == "auto" and L.cost_class("B1", big) == "run"
    assert L.cost_class("B3", rec(base, n_samples=100)) == "auto"


def test_thresholds_measured_on_this_machine_are_applied():
    """The documented classification of the reference scenes (EMPIRICAL, build_lab/A0a/cost_measurements.json): the scaled sawtooth mixer up to ~20 000 samples is 'auto', the chain
    at 20 000 samples is 'run', a short record through the chain is 'auto'; the lab-class 50 000-sample record needs Run."""
    assert L.cost_class("B6", SCALED) == "auto"
    s_if = L.set_field(SCALED, "if_chain.enabled", True)
    assert L.cost_class("B7", s_if) == "run" and L.cost_class("B9", s_if) == "run"
    assert L.cost_class("B7", rec(s_if, n_samples=2000)) == "auto" and L.cost_class("B6", rec(s_if, n_samples=2000)) == "auto"
    assert L.cost_class("B6", rec(SCALED, n_samples=80000)) == "run" and L.cost_class("B6", rec(SCALED, n_samples=40180)) == "auto"
    assert L.cost_class("B9", LAB) == "run"
    cw = L.preset_state("ref_cw_iq_single_lab_noif")
    assert all(L.cost_class(b, cw) == "auto" for b in T.BLK)
    noisy = L.set_field(L.set_field(cw, "mixer.noise_mode", "rf"), "mixer.noise_additive_band_hz", 10.0)
    assert L.cost_class("B6", noisy) == "run" and L.cost_class("B5", noisy) == "auto"          # RF-rate realization: declared 'run'
    with pytest.raises(L.LabRefusal):
        L.cost_class("B0", cw)
    with pytest.raises(L.LabRefusal):
        L.cost_estimate_s("B10", cw)


def test_isolated_cost_uses_the_canonical_upstream_and_the_shared_record():
    iso = dataclasses.replace(L.set_field(SCALED, "if_chain.enabled", True), mode="isolated")
    assert L.cost_estimate_s("B7", iso) == L.cost_estimate_s("B7", dataclasses.replace(iso, mode="integrated"))        # the defaults ARE the canonical blocks
    big = rec(iso, n_samples=40180)
    assert L.cost_estimate_s("B7", big) > L.cost_estimate_s("B7", iso)


def _best(fn, rep=2):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t)


def test_estimates_agree_with_wall_clock_within_a_factor_three():
    """EMPIRICAL calibration: the estimate of the cumulative chain through the stage is within a factor 3 of the measured ext_chain.run on this machine (the table was measured
    here; the band is a guard against a gross drift, not an accuracy claim; the classes are only used on the 'auto' / 'run' side of 0.75 s)."""
    sc = er.reference_scenario("sawtooth", scale="scaled", with_if=True).scenario
    st = L.set_field(L.default_state("scaled_educational"), "record.n_samples", 5000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mixer_only = dataclasses.replace(sc, n_samples=5000, if_spec=None, adc=None, dsp=())
        t_mix = _best(lambda: ec.run(mixer_only, with_truth=False))
        st_if = L.set_field(st, "if_chain.enabled", True)
        chain = dataclasses.replace(sc, n_samples=5000, adc=None, dsp=())
        t_if = _best(lambda: ec.run(chain, with_truth=False))
        cw = er.reference_scenario("cw", with_if=False).scenario
        t_cw = _best(lambda: ec.run(dataclasses.replace(cw, dsp=()), with_truth=False))
    cwst = L.preset_state("ref_cw_iq_single_lab_noif")
    for est, meas, tag in ((L.cost_estimate_s("B6", st), t_mix, "mixer 5000"), (L.cost_estimate_s("B7", st_if), t_if, "chain 5000"), (L.cost_estimate_s("B6", cwst), t_cw, "cw 1000")):
        assert meas / 3.0 <= est <= meas * 3.0, f"{tag}: estimate {est:.3f} s, measured {meas:.3f} s"
    # the 'auto' classes are cheap in wall clock (10 x the budget: a very generous EMPIRICAL guard)
    assert L.cost_class("B6", st) == "auto" and t_mix < 10.0 * L.AUTO_BUDGET_S
    assert L.cost_class("B6", cwst) == "auto" and t_cw < 10.0 * L.AUTO_BUDGET_S


def test_the_if_chain_increment_matches_a_fresh_measurement_of_that_increment():
    """The factor-3 test above is dominated by the mixer at 5 000 samples; this one isolates the IF-chain term at the measured node n = 20 090 (scaled sawtooth, PB1 chain): the estimated
    increment B7 - B6 is within a factor 2 of the measured wall-clock increment (EMPIRICAL: the table is interpolated exactly at this node, so the band is the timing scatter of a
    shared laptop, about +-30 %; a term 0.3 x too small is 3.3 x off and fails)."""
    ref = er.reference_scenario("sawtooth", scale="scaled", with_if=True)
    sc = ref.scenario
    st = L.preset_state(ref.name)
    assert st.record.n_samples == sc.n_samples == 20090 and st.if_chain.enabled
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t_mix = _best(lambda: ec.run(dataclasses.replace(sc, if_spec=None, adc=None, dsp=()), with_truth=False))
        t_if = _best(lambda: ec.run(dataclasses.replace(sc, adc=None, dsp=()), with_truth=False))
    meas = t_if - t_mix
    est = L.cost_estimate_s("B7", st) - L.cost_estimate_s("B6", st)
    assert meas > 0.3 and meas / 2.0 <= est <= 2.0 * meas, f"IF increment: estimate {est:.3f} s, measured {meas:.3f} s"
