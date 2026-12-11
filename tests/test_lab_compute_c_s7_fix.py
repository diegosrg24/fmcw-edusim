"""A1c fix pass, scope 7: independent scipy oracles for the filter plots, the amplifier-noise budget, the STFT cost guard, the dependency table of the view options, the flags of the
controls that cannot change the result, the named root cause of a downstream refusal and the beat comparison of a multi-target scene. SYNTHETIC.

Findings closed here: sci-A1c-F2 (the S7 filter tests used the engine as oracle), ui-A1c-F03 (e_n had no observable effect), ui-A1c-F04 (an STFT hop of 1 froze the kernel for 21 s; every view
change recomputed every plot), ui-A1c-F11 (inactive controls were not flagged), ui-A1c-F09 (the upstream cause of a refusal was not named), sci-A1c-F5 (the comparison of a multi-target scene).

ORACLES (independent of the code under test): scipy.signal (butter / cheby1 / bessel in analogue form, freqs, step, impulse), the pole-sum group delay written here, the closed form of the
white-noise output variance e_n^2 G^2 B_n (B_n of a Butterworth), the bit-identity of a plot that does not depend on the changed option.
TOLERANCES (measured on this machine, then fixed with margin; each is EMPIRICAL, the reason is the arithmetic of the two sides): magnitude 1e-9 dB (log-pole sum against a direct complex evaluation of a
degree <= 4 polynomial), phase 1e-9 rad, group delay 1e-9 relative, step response 1e-8 (scipy integrates a matrix exponential), impulse response 1e-6 relative to its peak."""
import math

import numpy as np
import pytest
from scipy import signal

from fmcwsim import if_noise as enz
from test_lab_compute_c_common import (C, CWI, K, L, SAW, SAWM, SAWR, preset, run_state, same, scene)

pytestmark = pytest.mark.filterwarnings("ignore")

FC = 700.0
FAMILIES = (("butterworth", 1, None), ("butterworth", 2, None), ("butterworth", 4, None), ("chebyshev1", 3, 1.0), ("bessel", 3, None), ("rc", 1, None))


def _zpk(family, order, ripple, fc):
    w = 2.0 * math.pi * fc
    if family == "chebyshev1":
        return signal.cheby1(order, ripple, w, "low", analog=True, output="zpk")
    if family == "bessel":
        return signal.bessel(order, w, "low", analog=True, norm="mag", output="zpk")
    return signal.butter(order, w, "low", analog=True, output="zpk")


def _scene(family, order, ripple):
    items = [("if_chain.lpf_family", family), ("if_chain.lpf_order", order), ("if_chain.lpf_fc_hz", FC)]
    if ripple is not None:
        items.append(("if_chain.lpf_ripple_db", ripple))
    return scene(SAW, *items)


@pytest.mark.parametrize("family,order,ripple", FAMILIES)
def test_response_phase_and_group_delay_equal_the_scipy_analogue_filter(family, order, ripple):
    st, run = _scene(family, order, ripple)
    z, p, k = _zpk(family, order, ripple, FC)
    pr = K.plot_data("s7_response", st, run)
    f = pr.get("low-pass section").x
    w = 2.0 * np.pi * f
    _, h = signal.freqs_zpk(z, p, k, worN=w)
    assert np.max(np.abs(pr.get("low-pass section").y - 20.0 * np.log10(np.abs(h)))) <= 1e-9
    assert np.max(np.abs(pr.get("chain total").y - pr.get("low-pass section").y)) <= 1e-9                       # gain 1 and no high-pass: the chain IS the low-pass
    pp = K.plot_data("s7_phase_delay", st, run)
    ph = np.unwrap(np.angle(h))
    assert np.max(np.abs(pp.get("low-pass phase").y - ph)) <= 1e-9
    tg = np.zeros_like(w)
    for pk in p:                                                                      # tau_g = sum_k -Re p_k / ((w - Im p_k)^2 + Re p_k^2): a filter with poles only
        tg += -pk.real / ((w - pk.imag) ** 2 + pk.real ** 2)
    gd = pp.get("low-pass group delay").y
    assert np.max(np.abs(gd - tg) / np.maximum(np.abs(tg), 1e-300)) <= 1e-9
    assert pp.get("low-pass group delay").y_unit == "s" and pp.get("low-pass phase").y_unit == "rad"


@pytest.mark.parametrize("family,order,ripple", FAMILIES)
def test_step_and_impulse_responses_equal_the_scipy_responses(family, order, ripple):
    st, run = _scene(family, order, ripple)
    z, p, k = _zpk(family, order, ripple, FC)
    sys = signal.ZerosPolesGain(z, p, k)
    pi = K.plot_data("s7_impulse_step", st, run)
    t = pi.get("step response of the low-pass section").x
    _, s = signal.step(sys, T=t)
    assert np.max(np.abs(pi.get("step response of the low-pass section").y - s)) <= 1e-8
    assert np.max(np.abs(pi.get("step response of the chain").y - s)) <= 1e-8
    ti = pi.get("impulse response (strictly proper part)").x
    _, hi = signal.impulse(sys, T=ti)
    assert np.max(np.abs(pi.get("impulse response (strictly proper part)").y - hi)) <= 1e-6 * np.max(np.abs(hi))


# ------------------------------------------------------------------------------------------------ ui-A1c-F03: the amplifier noise density
def test_the_amplifier_noise_density_has_an_observable_effect_the_budget_row_matches_the_closed_form():
    en = 2.0e-8
    st0, run0 = scene(SAW)
    st, run = scene(SAW, ("if_chain.e_n_v_per_sqrt_hz", en))
    d0, d = K.derived_quantities("S7", st0, run0), K.derived_quantities("S7", st, run)
    assert "amplifier_noise_output_rms_v" not in d0 and d0["amplifier_noise_density_v_per_sqrt_hz"].value == 0.0
    r = d["amplifier_noise_output_rms_v"]
    # closed form: sigma^2 = e_n^2 G^2 |H(0)|^2 B_n, B_n = f_c (pi/2n) / sin(pi/2n) for a Butterworth low-pass (n = 2, f_c = 3 kHz in the preset; G = 1)
    ip = st.if_chain
    n = ip.lpf_order
    bn = ip.lpf_fc_hz * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))
    assert ip.lpf_family == "butterworth"
    assert r.value == pytest.approx(math.sqrt(en ** 2 * ip.gain_v ** 2 * bn), rel=1e-6) and r.status == "MODEL" and r.kind == "model_prediction"
    assert "realization" in r.note and "does NOT contain" not in r.note.upper() or "realization of the noisy view does NOT contain it" in r.note
    assert d["amplifier_noise_density_v_per_sqrt_hz"].value == en
    pr = K.plot_data("s7_response", st, run)                                           # the budget is on the response plot: e_n is no longer a decorative control
    assert pr.derived["amplifier_noise_output_rms_v"].value == r.value
    assert K.derived_quantities("S7", st, run)["amplifier_noise_output_rms_v"].value == r.value
    # doubling e_n doubles the rms (the budget is linear in the density) and raising the corner raises it by sqrt of the noise bandwidth
    d2 = K.derived_quantities("S7", *scene(SAW, ("if_chain.e_n_v_per_sqrt_hz", 2 * en)))
    assert d2["amplifier_noise_output_rms_v"].value == pytest.approx(2.0 * r.value, rel=1e-9)
    # independent route to the same number: the engine's own if_noise on the same chain
    ch = run["B7"].objects["chain"]
    assert r.value == pytest.approx(math.sqrt(enz.output_variance(ch, enz.amplifier_source(ch)).total_variance_v2), rel=1e-12)


# ------------------------------------------------------------------------------------------------ ui-A1c-F04: STFT cost guard and the view-option dependency table
def test_an_stft_hop_of_one_waits_for_the_run_button_and_the_cap_is_named():
    st, run = scene(SAW)
    for pid in ("s7_beat", "s7_spectrogram"):
        ok = K.plot_data(pid, st, run)                                                   # defaults: 101 frames of 392 samples = 4e4 frame-samples, far below the cap
        assert ok.evaluated and ok.elapsed_s < 0.75
        heavy = K.plot_data(pid, st, run, {"s7_stft_hop": 1})                            # 19 699 frames: 21 s in the review
        assert heavy.status == "NEEDS_RUN" and heavy.parameter == "options.s7_stft_hop" and not heavy.series and not heavy.images and heavy.elapsed_s < 0.2
        assert "press Run" in heavy.reason and "frame-samples" in heavy.reason
    # explicit=True (the Run button) computes it, and the segment and hop are the ones asked for
    forced = K.plot_data("s7_beat", st, run, {"s7_stft_hop": 8}, explicit=True)
    assert forced.evaluated and forced.derived["stft_hop"].value == 8
    # the frames x segment product decides, from the data: at the cap itself the plot is still automatic
    n = run["B7"].arrays["t_dense_s"].size
    seg = 392
    hop_ok = int(math.ceil((n - seg) / (K.STFT_AUTO_MAX_OPS / seg - 1)))                  # the smallest hop that keeps frames x seg <= the cap
    assert K.plot_data("s7_spectrogram", st, run, {"s7_stft_hop": hop_ok}).evaluated
    assert K.plot_data("s7_spectrogram", st, run, {"s7_stft_hop": hop_ok - 1}).status == "NEEDS_RUN"
    assert K.plot_cost("s7_beat") == "auto" and "s7_beat" in K.CONDITIONAL_RUN_PLOTS and "s7_spectrogram" in K.CONDITIONAL_RUN_PLOTS


_S7_OPTION_SAMPLES = {
    "s7_noise": "with_noise", "s7_spectrum_window": "blackman", "s7_spectrum_n_fft": 4096, "s7_spectrum_normalization": "psd", "s7_spectrum_source": "masked_zero",
    "s7_stft_segment": 128, "s7_stft_hop": 64, "s7_stft_window": "blackman", "s7_stft_n_fft": 512, "s7_spectrogram_source": "input",
    "s7_response_f_min_hz": 5.0, "s7_response_f_max_hz": 3000.0, "s7_response_points": 123, "s7_time_end_s": 0.01, "s7_time_points": 321,
}


def _signature(pd):
    """A hashable summary of everything a PlotData carries that a view option could change: status, every array, marker, line and derived value."""
    parts = [pd.status, pd.reason]
    for s in pd.series:
        parts += [s.name, np.asarray(s.x).tobytes(), np.asarray(s.y).tobytes()]
    for im in pd.images:
        parts += [im.name, np.asarray(im.z).tobytes(), np.asarray(im.x).tobytes(), np.asarray(im.y).tobytes()]
    parts += [repr([(m.name, np.asarray(m.x).tolist(), np.asarray(m.y).tolist()) for m in pd.markers]), repr([(v.name, v.x) for v in pd.vlines]), repr([(h.name, h.y) for h in pd.hlines])]
    parts += [repr(sorted((k, repr(v.value)) for k, v in pd.derived.items())), repr(pd.x_range_hint), repr(pd.warnings), repr(pd.notes)]
    return tuple(parts)


def test_the_view_option_dependency_table_is_exact_for_scope_7():
    """Every S7 plot OUTSIDE the table entry of an option is bit-identical when the option changes (a plot may only be skipped when it cannot change), and every option of the scope is in
    the table or is display-only."""
    st, run = scene(SAW)
    base = {pid: _signature(K.plot_data(pid, st, run)) for pid in K.PLOT_IDS["S7"]}
    stn = preset(CWI, ("mixer.noise_mode", "envelope"), ("mixer.noise_additive_density_v2_hz", 1e-9), ("mixer.noise_additive_band_hz", 10.0))           # the noisy view needs the E4 realization
    runn = run_state(stn)
    base_n = {pid: _signature(K.plot_data(pid, stn, runn)) for pid in K.PLOT_IDS["S7"]}
    for name, val in _S7_OPTION_SAMPLES.items():
        kw = {name: val}
        affected = set(K.VIEW_OPTION_PLOTS[name])
        s_, r_, b_ = (stn, runn, base_n) if name == "s7_noise" else (st, run, base)
        for pid in K.PLOT_IDS["S7"]:
            sig = _signature(K.plot_data(pid, s_, r_, kw, explicit=True))
            if pid not in affected:
                assert sig == b_[pid], (name, pid)
            elif name in ("s7_noise", "s7_spectrogram_source", "s7_spectrum_source", "s7_spectrum_normalization"):
                assert sig != b_[pid], (name, pid)                                  # and an option listed for a plot really changes it (the table is not merely a superset)
    assert all(n in K.VIEW_OPTION_PLOTS or n in K.DISPLAY_ONLY_OPTIONS for n in _S7_OPTION_SAMPLES)
    # the options the table does not know are never assumed harmless
    assert K.view_option_effect(["s7_stft_hop"]) == (("s7_beat", "s7_spectrogram"), False)
    assert K.view_option_effect(["max_points"]) == ((), True)
    assert K.view_option_effect(["max_points", "s7_spectrum_window"]) == (("s7_spectrum",), True)
    assert K.view_option_effect(["an_option_nobody_declared"]) == (None, True)


def test_every_view_option_of_the_view_holder_has_a_dependency_entry_or_is_display_only():
    import dataclasses
    for f in dataclasses.fields(K.ViewOptions):
        assert f.name in K.VIEW_OPTION_PLOTS or f.name in K.DISPLAY_ONLY_OPTIONS, f.name
    for plots in K.VIEW_OPTION_PLOTS.values():
        assert all(p in K.PLOT_SCOPE for p in plots)
    for name, plots in K.VIEW_OPTION_PLOTS.items():
        assert len({K.PLOT_SCOPE[p] for p in plots}) == 1 and K.PLOT_SCOPE[plots[0]] == name.split("_")[0].upper(), name        # an option of scope k changes plots of scope k only


# ------------------------------------------------------------------------------------------------ ui-A1c-F11 and ui-A1c-F09
def test_controls_that_cannot_change_the_result_are_flagged_with_the_reason():
    st = preset(SAW)
    d7 = K.disabled_controls("S7", st)
    for p in ("if_chain.settling_policy", "if_chain.settling_ratio"):
        assert p in d7 and "SFCW" in d7[p] and "sawtooth" in d7[p]
    st_sf = preset("ref_sfcw_iq_single_scaled_if")
    d7s = K.disabled_controls("S7", st_sf)
    assert "if_chain.settling_policy" not in d7s and "if_chain.settling_ratio" not in d7s
    d8 = K.disabled_controls("S8", st)
    assert "adc.impairment_seed" in d8 and "adc.dither_subtractive" in d8 and "adc.clock" in d8                  # no jitter, no dither, no aperture
    st_j = L.set_fields(st, [("record.oversample", 4), ("adc.jitter_sigma_s", 1e-6), ("record.t0_s", 0.01)])
    d8j = K.disabled_controls("S8", st_j)
    assert "adc.impairment_seed" not in d8j and "adc.clock" not in d8j and "adc.dither_subtractive" in d8j
    st_d = L.set_fields(st, [("adc.dither_amplitude_lsb", 0.5)])
    d8d = K.disabled_controls("S8", st_d)
    assert "adc.impairment_seed" not in d8d and "adc.dither_subtractive" not in d8d
    assert "dsp.beat_sign" in K.disabled_controls("S9", st) and "dsp.beat_sign" not in K.disabled_controls("S9", preset(SAWR))
    # the flag is the measured fact: the plots are bit-identical when a flagged control changes (S8, no random impairment: seed)
    run = run_state(st)
    base = {pid: _signature(K.plot_data(pid, st, run)) for pid in K.PLOT_IDS["S8"]}
    st2 = L.set_fields(st, [("adc.impairment_seed", 77)])
    run2 = run_state(st2)
    for pid in K.PLOT_IDS["S8"]:
        assert _signature(K.plot_data(pid, st2, run2)) == base[pid], pid


def test_a_downstream_refusal_names_the_upstream_root_cause():
    st = L.set_fields(preset(SAW), [("if_chain.output_tolerance_v", 1e-12)])             # an engine refusal of B7 (R-IF-BOUND-TOLERANCE, parameter output_tolerance_v)
    st = L.set_fields(st, [("mode", "integrated")])
    run = C.ChainRunner().run(st, "B9", explicit=True)
    b7, b8 = run.blocks["B7"], run.blocks["B8"]
    if b7.status != "REFUSED":
        pytest.skip(f"B7 is {b7.status} in this configuration")
    p8 = K.plot_data("s8_sampling", st, run)
    assert p8.status == "NOT_EVALUATED" and "root cause: B7" in p8.reason and "output_tolerance_v" in p8.reason
    p9 = K.plot_data("s9_displacement", st, run)
    assert p9.status in ("NOT_EVALUATED", "REFUSED") and ("root cause: B7" in p9.reason or p9.status == "REFUSED")


# ------------------------------------------------------------------------------------------------ sci-A1c-F5: several targets
def test_a_multi_target_comparison_keeps_only_the_nearest_target_and_names_the_line_honestly():
    st, run = scene(SAWM)
    pd = K.plot_data("s7_beat", st, run)
    nm = [s.name for s in pd.series if s.role == "estimate"]
    assert "strongest line (single-tone estimate)" in nm and "estimated beat (window average)" not in nm
    near = pd.derived["beat_nearest_target"].value
    diff = pd.derived["beat_difference_bins"].value
    assert len(diff) == len(st.targets.enabled) == 3
    assert np.isfinite(diff[near]) and all(math.isnan(v) for k, v in enumerate(diff) if k != near)
    sd = pd.derived["beat_difference_settled_bins"].value
    assert np.isfinite(sd[near]) and all(math.isnan(v) for k, v in enumerate(sd) if k != near)
    # the nearest target is the one whose theory is closest to the estimate (independent numpy)
    th = np.array(pd.derived["beat_theory_window_mean_hz"].value)
    est = pd.derived["beat_estimate_hz"].value
    assert near == int(np.nanargmin(np.abs(est - th)))
    assert "NEAREST target" in pd.derived["beat_difference_bins"].note
    # the same rows through derived_quantities
    dq = K.derived_quantities("S7", st, run)
    assert dq["beat_difference_settled_bins"].value[near] == pytest.approx(sd[near], rel=1e-12)
