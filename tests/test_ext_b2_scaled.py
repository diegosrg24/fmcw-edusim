"""PB2 -- SCALED scenes (c = 1000 m/s, kHz carriers): the complete mixer output (difference + sum + feedthrough) of oscillating and heterogeneous
scenes on swept / stepped LOs against the independent 60-digit oracle, the retarded-time discrimination, the sum-term guard and the E4 noise
conversion on a swept LO. SYNTHETIC; every number is an EXAMPLE.

Why scaled: the complete output of a lab-class sweep needs RF-rate sampling (2 (f_max + f_hi) ~ 10 GHz); a scene with c = 1000 m/s and
kHz carriers has the SAME mathematics (retarded time, phase of the swept LO, delays in units of the ramp) at 65.5 kHz sampling, and the oscillation can be
made fast enough (beta = v/c = 0.025 and 0.2) for the retarded-time effect to be 0.7 rad / many rad instead of 2e-9 rad. Binary-exact sweep
parameters (T_c = 2^-7 s, T_idle = 2^-9 s, T_step = 2^-8 s) and fs = 2^16 Hz keep every segment boundary unambiguous.

Oracle: `test_ext_b2_common.Oracle` (independent: see that module). The `quasi-static` control replaces the retarded reflection instant by the reception instant
(tau = 2 R(t) / c): the comparison must reject it by > 100 x the derived tolerance (beta = 0.025) and by > 10 % of the amplitude (beta = 0.2).
Tolerances DERIVED (see `Oracle.tol_*`); statistics through exact Student / normal quantiles at level 1e-6.
"""
import cmath
import math

import numpy as np
import pytest
import scipy.signal
from scipy import stats

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml

EPS = C.EPS
FS = 65536.0
ALPHA = 1.0e-6
DEL_SC = md.DelayConfig(1.0e-4, 4.0e-5)
LEAK_SC = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-4),
                                  ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-5)),
                           feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2), ml.FeedthroughPath("rf", 0.02, 0.4)))
LEAK_SC_Q = ml.LeakageConfig(paths=(ml.LeakagePath("tx_rx_coupling", 1.0e-3, 0.3, 1.0e-4),
                                    ml.LeakagePath("lo_self_mixing", 2.0e-3, 0.5, 2.0e-5, lo_port="q")),
                             feedthrough=(ml.FeedthroughPath("lo", 0.05, 0.2), ml.FeedthroughPath("rf", 0.02, 0.4)))
IQ_OFF = C.iqm.IQConfig(0.1, 0.3, 1.0e-4, -2.0e-4)
STATIC_ROWS = [C.MS(C.STATIC(4.1), 0.4 * cmath.exp(-2j), 0.5), C.MS(C.CV(3.5, 2.0, 0.0), 1.0, 1.0)]
# moderate: x_r = 0.2 m, f_m = 20 Hz: v_peak = 25 m/s (beta = 0.025); extreme: f_m = 160 Hz: v_peak = 201 m/s (beta = 0.2)
SPECS_MOD = [C.MS(C.OSC(3.0, 0.2, 20.0, 0.7, 0.01), 0.7 * cmath.exp(1j), 2.0)] + STATIC_ROWS
SPECS_EXT = [C.MS(C.OSC(3.0, 0.2, 160.0, 0.7, 0.0), 0.7 * cmath.exp(1j), 2.0)] + STATIC_ROWS[:1]
N_MOD, N_EXT = 4096, 2048


def grid(n, t0=0.0123):
    return t0 + np.arange(n) / FS


def scaled_cfg(w, model, specs, *, iq=None, mixer=C.MIX_MULT, delays=DEL_SC, leak=LEAK_SC, output="total", **kw):
    if mixer.model != "multiplier":
        leak = ml.LeakageConfig(paths=leak.paths, feedthrough=tuple(f for f in leak.feedthrough if f.source == "rf"))
    if iq is None and any(p.lo_port == "q" for p in leak.paths):
        leak = ml.LeakageConfig(paths=tuple(p for p in leak.paths if p.lo_port == "i"), feedthrough=leak.feedthrough)
    return K.lab_cfg(w, model, specs, mixer=mixer, iq=iq, delays=delays, leakage=leak, c=K.C_SC, f_ref=3000.0, output=output, **kw)


CASES = [
    ("saw-vco-mod-real", K.SAW_SC, "vco", SPECS_MOD, None, C.MIX_MULT, N_MOD),
    ("saw-vco-mod-iq", K.SAW_SC, "vco", SPECS_MOD, C.IQ_BAD, C.MIX_MULT, N_MOD),
    ("saw-reset-ext-iq", K.SAW_SC, "reset", SPECS_EXT, C.IQ_BAD, C.MIX_CG_TH, N_EXT),
    ("tri-vco-ext-real", K.TRI_SC, "vco", SPECS_EXT, None, C.MIX_MULT, N_EXT),
    ("tri-reset-mod-iq-off", K.TRI_SC, "reset", SPECS_MOD, IQ_OFF, C.MIX_MULT, N_MOD),
    ("sfcw-coherent-mod-iq", K.SFCW_SC, "coherent", SPECS_MOD, C.IQ_BAD, C.MIX_MULT, N_MOD),
    ("sfcw-continuous-ext-real", K.SFCW_SC, "continuous", SPECS_EXT, None, C.MIX_CG_TH, N_EXT),
    ("sfcw-reset-mod-real", K.SFCW_SC, "reset", SPECS_MOD, None, C.MIX_MULT, N_MOD),
    ("cw-ext-iq", K.CW_SC, None, SPECS_EXT, C.IQ_BAD, C.MIX_MULT, N_EXT),
]
IDS = [c[0] for c in CASES]


@pytest.fixture(scope="module", params=CASES, ids=IDS)
def run(request):
    name, w, model, specs, iq, mixer, n = request.param
    cfg = scaled_cfg(w, model, specs, iq=iq, mixer=mixer, leak=LEAK_SC_Q if iq is not None else LEAK_SC)
    t = grid(n)
    r = em.simulate(cfg, t)
    return name, cfg, t, r, K.Oracle(cfg, r, t), specs is SPECS_EXT


def test_complete_output_equals_the_independent_oracle_and_rejects_the_quasi_static_control(run):
    name, cfg, t, r, o, extreme = run
    assert r.output == "total" and r.total_output_evaluated and np.all(np.isfinite(t)) and not np.any(r.uncertain)
    got = {"i": r.if_v if cfg.iq is None else r.i_v, "q": r.q_v}
    qs = K.Oracle(cfg, r, t, quasi_static=True)
    for br in (("i",) if cfg.iq is None else ("i", "q")):
        ref, tol = o.total(br), o.tol_total(br)
        err = np.abs(got[br] - ref)
        amp = float(np.max(np.abs(ref)))
        assert np.all(np.isfinite(got[br])) and np.all(err <= tol), (br, float(np.max(err / tol)))
        assert np.max(tol) < 1.0e-6 * amp                                                # non-vacuous (rad-level effects are 1e5 times larger)
        # DISCRIMINATION: the quasi-static (reception-instant) oscillation is rejected
        dq = np.abs(got[br] - qs.total(br))
        assert np.max(dq) > (0.05 * amp if extreme else 100.0 * np.max(tol)), (br, float(np.max(dq)), float(np.max(tol)))


def test_difference_band_channel_alone_equals_the_oracle_difference(run):
    name, cfg, t, r, o, extreme = run
    import dataclasses
    cfg_d = dataclasses.replace(cfg, output="difference")
    rd = em.simulate(cfg_d, t)
    od = K.Oracle(cfg_d, rd, t)
    for br in (("i",) if cfg.iq is None else ("i", "q")):
        got = rd.if_v if cfg.iq is None else (rd.i_v if br == "i" else rd.q_v)
        assert np.all(np.abs(got - od.difference(br)) <= od.tol_difference(br))
    # the complete output is the difference band + the sum band + the feedthrough, bit for bit of the accepted pieces (pairwise sums: a few eps)
    sig, tot = rd.signal, r.signal
    if cfg.iq is None:
        diff_plus = np.asarray(sig.difference_v) + np.asarray(tot.sum_v) + np.asarray(tot.feedthrough_total_v)
        assert np.max(np.abs(diff_plus - np.asarray(tot.total_v))) <= 8.0 * EPS * np.max(np.abs(tot.total_v)) * 4


def test_beat_frequency_and_doppler_of_the_scaled_scene_equal_the_exact_derivative(run):
    name, cfg, t, r, o, extreme = run
    tol_f = 64.0 * EPS * o.orc.wave.f_max + 1.0e-9
    assert np.max(np.abs(r.beat_frequency_hz - o.ph["beat"])) <= tol_f
    osc = list(r.oscillating_indices)
    assert np.max(np.abs(r.doppler_frequency_hz - o.ph["doppler"])) <= 1.0e-9 * np.max(np.abs(o.ph["doppler"])) + tol_f
    assert np.max(np.abs(o.ph["doppler"][osc])) > 10.0                                   # Hz: beta = 0.025 -> ~50 Hz, 0.2 -> ~2 kHz


# ------------------------------------------------------------------------------------------------ the sum-term guard
def test_sum_term_is_refused_on_the_lab_class_record_and_nan_in_the_accepted_output():
    """25 ms sampling of a 2.1 GHz sweep does not resolve the sum term (f_max + f_hi ~ 5.3 GHz): the default complete output is REFUSED with a
    named parameter; the accepted fields are NaN (total_output_strict) and total_output_evaluated is False; the difference channel is unaffected."""
    cfg = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, iq=C.IQ_BAD, output="total")
    t = 0.1013 + np.arange(64) * 0.025                                                    # (off the 20 ms repetition boundaries)
    with pytest.raises(em.ExtMixerRefusal) as ei:
        em.simulate(cfg, t)
    assert ei.value.parameter == "output"
    cfg_d = K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, iq=C.IQ_BAD)
    r = em.simulate(cfg_d, t)
    assert r.total_output_evaluated is False and np.all(np.isnan(r.signal.i_sum_v)) and np.all(np.isfinite(r.z_v))
    # UNGUARDED is explicit, labelled, and does not alter the difference channel
    ru = em.simulate(K.lab_cfg(K.SAW_LAB, "vco", K.LAB_HET, iq=C.IQ_BAD, output="total"), t, total_output_strict=False)
    assert ru.total_output_evaluated and "UNGUARDED" in ru.channel_note
    assert np.array_equal(ru.signal.complex_difference_v, r.signal.complex_difference_v)


def test_guard_accounts_for_the_doppler_extension_of_the_oscillating_target():
    """f_hi of the guard is f_max (c + v)/(c - v) with v the peak speed of the oscillation: fs = 22 kHz resolves f_max + f_max = 10 kHz
    (static sum term) but not f_max + f_hi = 12.5 kHz for beta = 0.2 (derived: gap must be < 1 / (2 (f_max + f_hi)))."""
    fs = 22.0e3
    t = 0.0123 + np.arange(512) / fs
    ok = scaled_cfg(K.SAW_SC, "vco", [C.MS(C.STATIC(3.0), 1.0, 1.0)], iq=None)
    em.simulate(ok, t)                                                                    # resolved: accepted
    bad = scaled_cfg(K.SAW_SC, "vco", SPECS_EXT, iq=None)
    with pytest.raises(em.ExtMixerRefusal) as ei:
        em.simulate(bad, t)
    assert ei.value.parameter == "output"
    slow = scaled_cfg(K.SAW_SC, "vco", [C.MS(C.OSC(3.0, 0.2, 1.0, 0.7, 0.0), 1.0, 1.0)], iq=None)    # beta = 0.0013: f_hi = 5.013 kHz < 6 kHz
    em.simulate(slow, t)


# ------------------------------------------------------------------------------------------------ noise on a swept LO, inserted ONCE
def noise_cfg(w, model, specs, seed, *, iq=None, mixer=C.MIX_MULT, output="difference", **nkw):
    nz = em.NoiseInsertion("rf", seed, stage4_budget=True, **nkw)
    return scaled_cfg(w, model, specs, iq=iq, mixer=mixer, output=output, delays=md.DelayConfig(1.0e-4, 4.0e-5),
                      leak=ml.LeakageConfig(), stage4_noise=C.noise_cfg(400.0, fc=3000.0), noise=nz)


NOISE_WAVES = [("saw-vco", K.SAW_SC, "vco"), ("tri-reset", K.TRI_SC, "reset"), ("sfcw-coherent", K.SFCW_SC, "coherent"),
               ("sfcw-continuous", K.SFCW_SC, "continuous")]


@pytest.mark.parametrize("name,w,model", NOISE_WAVES, ids=[x[0] for x in NOISE_WAVES])
@pytest.mark.parametrize("iq", [None, C.IQ_BAD], ids=["real", "iq"])
@pytest.mark.parametrize("output", ["difference", "total"])
def test_swept_lo_noise_is_the_independent_conversion_of_the_e4_realization_and_is_added_once(name, w, model, iq, output):
    """channel = noise-free signal + noise, the noise being the E4 RF-rate realization n(t) of the Stage 4 budget mixed by the
    SAME LO law as the signal: diff = k g Re{n_a e^{-j psi}}, sum = k rho g Re{n_a e^{+j psi}}, n_a = hilbert(n), psi = phi_TX(t - tau_lo)
    + theta_k from the INDEPENDENT oracle (reduced mod 2 pi: only cos / sin of it enter). Tolerance DERIVED: the analytic signal reproduces
    n to 4 eps log2(N) |n|max; the products carry 8 eps (|psi| + 2) g |n_a|max."""
    cfg = noise_cfg(w, model, SPECS_MOD, 5, iq=iq, output=output)
    t = grid(N_MOD)
    r = em.simulate(cfg, t)
    assert len(r.noise_contributions) == 1 and r.noise_mode == "rf"
    x = r.noise_contributions[0]
    n = x.realization.samples_v
    na = scipy.signal.hilbert(n)
    o = K.Oracle(cfg, r, t)
    tolf = 16.0 * EPS * (math.pi + 8.0 + math.log2(N_MOD)) * o.g * np.max(np.abs(na)) * 4.0
    for br, dif, sm in (("i", x.difference_i_v, x.sum_i_v), ("q", x.difference_q_v, x.sum_q_v)):
        if br == "q" and iq is None:
            continue
        th, k = o.branches[br]
        psi = o.ph["LO"] + th
        ref_d = k * o.g * np.real(na * np.exp(-1j * psi))
        ref_s = k * o.rho * o.g * np.real(na * np.exp(1j * psi))
        assert np.max(np.abs(dif - ref_d)) <= tolf * k and np.max(np.abs(sm - ref_s)) <= tolf * k, br
        # the selected channel is signal + noise and the noise is in it exactly once (bitwise sum of the stored parts)
        noise_ch = (r.if_noise_v if iq is None else (r.i_noise_v if br == "i" else r.q_noise_v))
        want = dif + sm if output == "total" else dif
        assert np.array_equal(noise_ch, want)
        sig_ch = r.if_signal_v if iq is None else (r.i_signal_v if br == "i" else r.q_signal_v)
        chan = r.if_v if iq is None else (r.i_v if br == "i" else r.q_v)
        assert np.array_equal(chan, sig_ch + noise_ch)
        # a doubled noise would be rejected by this comparison
        assert np.max(np.abs(chan - sig_ch - 2.0 * want)) > 0.1 * np.max(np.abs(want))
    if iq is not None:
        assert np.array_equal(r.z_noise_v, r.i_noise_v + 1j * r.q_noise_v) and np.array_equal(r.z_v, r.z_signal_v + r.z_noise_v)
    # the signal part is the oracle channel (difference or total) independently of the noise
    sg = o.difference("i") if output == "difference" else o.total("i")
    sg_got = r.if_signal_v if iq is None else r.i_signal_v
    assert np.all(np.abs(sg_got - sg) <= (o.tol_difference("i") if output == "difference" else o.tol_total("i")))
    assert r.noise_sum_evaluated is True and "difference and sum" in r.noise_status
    assert r.noise_converted_evaluated is False and "NOT_EVALUATED by Stage 5.5" in r.noise_expected_status        # swept LO: 5.5 refuses, reported


def test_noise_realization_does_not_depend_on_the_targets_or_the_oscillation_and_is_reproducible():
    t = grid(2048)
    w = K.SAW_SC
    a = em.simulate(noise_cfg(w, "vco", SPECS_MOD, 11), t)
    b = em.simulate(noise_cfg(w, "vco", [C.MS(C.STATIC(4.1), 1.0, 1.0)], 11), t)        # a different scene, same seed
    c = em.simulate(noise_cfg(w, "vco", SPECS_MOD, 12), t)
    d = em.simulate(noise_cfg(w, "vco", SPECS_MOD, 11), t)
    xa, xb, xc, xd = (z.noise_contributions[0] for z in (a, b, c, d))
    assert np.array_equal(xa.difference_i_v, xb.difference_i_v) and np.array_equal(xa.realization.samples_v, xb.realization.samples_v)
    assert not np.array_equal(a.if_signal_v, b.if_signal_v)                              # the signal part does differ
    assert not np.array_equal(xa.difference_i_v, xc.difference_i_v)                      # another seed: another realization
    assert np.array_equal(xa.difference_i_v, xd.difference_i_v) and np.array_equal(a.if_v, d.if_v)


def test_swept_lo_converted_noise_variance_is_g2_sigma2_exactly_and_the_product_variance_is_4_g2_sigma2_cos2_psi():
    """Stage 5.5 does not evaluate a swept LO (reported NaN); the exact statistics follow from n_a = n + j H(n) (equal variance, uncorrelated at one instant):
    E[diff_k^2] = g^2 sigma^2 and E[(diff + sum)_k^2 | psi] = 4 g^2 sigma^2 cos^2 psi_k at EVERY instant, sigma^2 = R_M N_out (accepted Stage 4). Mean
    over K independent seeds inside the Student interval (level 1e-6), the oscillating scene being present."""
    w = K.TRI_SC
    t = grid(4096)
    seeds = list(range(300, 324))
    runs = [em.simulate(noise_cfg(w, "vco", SPECS_MOD, s, output="total"), t) for s in seeds]
    r0 = runs[0]
    g, R_M = r0.voltage_conversion, r0.stage4.output_impedance_ohm
    sig2 = r0.stage4.output_noise_power_w * R_M
    o = K.Oracle(noise_cfg(w, "vco", SPECS_MOD, 300, output="total"), r0, t)
    psi = o.ph["LO"] + o.branches["i"][0]
    assert abs(np.mean(np.cos(2.0 * psi))) < 0.5                                         # the LO is a sweep, not a tone
    for field, pred in (("difference_i_v", g * g * sig2 * np.ones(t.size)), ("sum_i_v", g * g * sig2 * np.ones(t.size))):
        s = np.array([np.mean(getattr(z.noise_contributions[0], field) ** 2) for z in runs])
        h = stats.t.ppf(1.0 - ALPHA / 2.0, s.size - 1) * s.std(ddof=1) / math.sqrt(s.size)
        assert abs(s.mean() - pred.mean()) <= h, (field, s.mean(), pred.mean(), h)
    tot = np.array([np.mean((z.noise_contributions[0].difference_i_v + z.noise_contributions[0].sum_i_v) ** 2) for z in runs])
    pred = 4.0 * g * g * sig2 * np.mean(np.cos(psi) ** 2)
    h = stats.t.ppf(1.0 - ALPHA / 2.0, tot.size - 1) * tot.std(ddof=1) / math.sqrt(tot.size)
    assert abs(tot.mean() - pred) <= h, (tot.mean(), pred, h)
    assert np.all(np.isnan(r0.noise_expected_difference_variance_v2))                     # 5.5: NOT_EVALUATED for a swept LO (no zero reported)


def test_envelope_rate_noise_on_a_swept_lo_stays_refused_and_unresolved_sum_is_not_evaluated():
    with pytest.raises(em.ExtMixerRefusal) as ei:
        scaled_cfg(K.SAW_SC, "vco", SPECS_MOD, output="difference", stage4_noise=C.noise_cfg(400.0, fc=3000.0),
                   noise=em.NoiseInsertion("envelope", 1, stage4_budget=True))
    assert ei.value.parameter == "waveform"
    # fs = 16 kHz resolves the noise band (3.2 kHz, E4: fs > 2 f_hi) but not the noise sum band f_max + 3.2 kHz = 8.2 kHz (gap 62.5 us >= 1 / (2 x 8.2 kHz) = 61 us):
    # the difference component is realized, the sum is NOT evaluated (reported, never zero-filled)
    t = 0.0123 + np.arange(2048) / 16.0e3
    r = em.simulate(noise_cfg(K.SAW_SC, "vco", SPECS_EXT, 3), t)
    assert r.noise_sum_evaluated is False and r.noise_contributions[0].sum_i_v is None and "NOT evaluated" in r.noise_contributions[0].status

def test_cw_rf_rate_noise_with_an_oscillating_target_matches_the_accepted_stage55_statistics():
    """Where Stage 5.5 is defined (CW LO) the RF-rate path is compared with it with the oscillating scene present: the variances of the difference and
    sum regions of the realized channel noise (mean over K = 24 seeds, Student interval at 1e-6) equal the accepted mixer_noise_real band variances
    computed from the accepted Stage 4 bridge, and the ext_mixer prediction fields equal them (1e-12). Band 800-1200 Hz about the 1 kHz carrier."""
    from fmcwsim import mixer_noise as mn
    t = grid(4096)
    cfg = lambda s: scaled_cfg(K.CW_SC, None, SPECS_MOD, output="difference", delays=md.DelayConfig(), leak=ml.LeakageConfig(),
                               stage4_noise=C.noise_cfg(400.0, fc=1000.0), noise=em.NoiseInsertion("rf", s, stage4_budget=True))
    runs = [em.simulate(cfg(s), t) for s in range(700, 724)]
    r0 = runs[0]
    spec = mn.rf_noise_from_stage4(r0.stage4)
    R_M = r0.stage4.output_impedance_ohm
    ncfg = mn.MixerNoiseConfig(rf_noise=spec)
    f0 = float(K.CW_SC.f0)
    rd = mn.mixer_noise_real(C.MIX_MULT, K.CW_SC, R_M, ncfg, (), ((0.0, f0),))
    rs = mn.mixer_noise_real(C.MIX_MULT, K.CW_SC, R_M, ncfg, (), ((f0, f0 + spec.f_high_hz),))
    assert rd.converted_evaluated and rs.converted_evaluated and r0.noise_converted_evaluated is True
    assert r0.noise_expected_difference_variance_v2[0] == pytest.approx(rd.band_variance_v2[0], rel=1e-12)
    assert r0.noise_expected_sum_variance_v2[0] == pytest.approx(rs.band_variance_v2[0], rel=1e-12)
    for field, pred in (("difference_i_v", rd.band_variance_v2[0]), ("sum_i_v", rs.band_variance_v2[0])):
        s = np.array([np.mean(getattr(z.noise_contributions[0], field) ** 2) for z in runs])
        h = stats.t.ppf(1.0 - ALPHA / 2.0, s.size - 1) * s.std(ddof=1) / math.sqrt(s.size)
        assert abs(s.mean() - pred) <= h, (field, s.mean(), pred, h)
    assert r0.oscillating_indices == (0,)                                                 # the oscillating scene is really there


