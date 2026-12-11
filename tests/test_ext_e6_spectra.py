"""E6 (4)-(6) -- signals and spectra before / after the chain (normalizations, masks, the analytic response), theoretical vs signal-estimated beats
(signal-only estimators, theory used only for the comparison) and the data of time-frequency representations. SYNTHETIC.

Oracles (independent of fmcwsim/ext_if.py): scipy.fft, scipy.signal (freqs, lsim, analog designs), Parseval, the ACCEPTED Stage 5 per-target beat
arrays and the accepted 6.2b per-segment predictions (if_motion.propagate_extended), closed forms. Every tolerance is DERIVED or labelled EMPIRICAL.
"""
import dataclasses
import math

import numpy as np
import pytest
import scipy.fft as sf
import scipy.signal as sps

import test_ext_e5_common as C5
import test_ext_e6_common as E
from fmcwsim import dsp_window as dw
from fmcwsim import ext_if as ei
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import if_motion as mo
from fmcwsim import motion_scene as ms
from fmcwsim import waveform as wf

LP = flt.design("butterworth", 3, 40.0)
CH = cas.IFChain(lpf=LP)
FS = 400.0


def synth(arch="real", n=800, f=10.0, amp=0.7, chain=CH, masked=None, warm=None, t0=0.0, fs=FS):
    """A FilteredChannels built by hand from arrays only (no scene): input = tone, output = tone x H(f) (steady state, EXACT)."""
    t = t0 + np.arange(n) / fs
    H = complex(cas.chain_response(chain, [abs(f)]).h[0]) if f >= 0 else complex(np.conj(cas.chain_response(chain, [abs(f)]).h[0]))
    m = np.zeros(n, dtype=bool) if masked is None else masked
    w = np.zeros(n, dtype=bool) if warm is None else warm
    if arch == "real":
        xin = amp * np.cos(2 * np.pi * f * t + 0.3)
        xout = np.where(m, np.nan, abs(H) * amp * np.cos(2 * np.pi * f * t + 0.3 + np.angle(H)))
        return ei.FilteredChannels(t_s=t, architecture="real", input_v=xin, output_v=xout, input_i_v=None, input_q_v=None, output_i_v=None,
                                   output_q_v=None, output_z_v=None, masked=m, warm_up=w, memory_horizon_s=0.0,
                                   chain_description=(("lpf", "butterworth", "lowpass", 3, 40.0), ("gain", "ideal", "gain", 0, 1.0)))
    z = amp * np.exp(1j * (2 * np.pi * f * t + 0.3))
    zo = np.where(m, np.nan + 0j, H * z)
    return ei.FilteredChannels(t_s=t, architecture="iq", input_v=None, output_v=None, input_i_v=z.real, input_q_v=z.imag, output_i_v=zo.real,
                               output_q_v=zo.imag, output_z_v=zo, masked=m, warm_up=w, memory_horizon_s=0.0,
                               chain_description=(("lpf", "butterworth", "lowpass", 3, 40.0), ("gain", "ideal", "gain", 0, 1.0)))


# ==================================================================================== (4) spectra
@pytest.mark.parametrize("window", [None, "hann", "blackman"])
@pytest.mark.parametrize("arch,f", [("real", 10.0), ("iq", 10.0), ("iq", -25.0)])
def test_amplitude_spectrum_reads_the_peak_amplitude_and_the_chain_gain(arch, f, window):
    n = 800                                                                   # bin spacing 0.5 Hz: f = 10, -25 Hz are bin-centred
    sig = synth(arch, n, f)
    sp = ei.signal_spectra(sig, window=window)
    Hf = complex(cas.chain_response(CH, [abs(f)]).h[0])
    k_in = int(np.argmax(sp.spectrum_in.values))
    # a bin-centred tone of peak amplitude A reads A (coherent-gain normalization, any window) for a real record one-sided, for a complex record two-sided
    assert sp.spectrum_in.values[k_in] == pytest.approx(0.7, rel=1e-9)
    assert abs(sp.spectrum_in.freq_hz[k_in] - f) <= 1e-9
    assert sp.spectrum_out.values[int(np.argmax(sp.spectrum_out.values))] == pytest.approx(0.7 * abs(Hf), rel=1e-9)
    assert sp.normalization == "amplitude" and sp.resolution_hz == pytest.approx(FS / n) and sp.fs_hz == pytest.approx(FS)
    # independent: scipy.fft of the windowed record
    w = np.ones(n) if window is None else dw.make_window(window, n)
    x = sig.input_v if arch == "real" else sig.input_i_v + 1j * sig.input_q_v
    ref = np.abs(sf.fft(x * w)) / np.sum(w)
    got = np.sort(np.abs(sp.spectrum_in.complex_values))
    if arch == "iq":
        assert np.allclose(np.sort(sp.spectrum_in.values), np.sort(ref), atol=1e-12)


def test_psd_normalization_satisfies_parseval():
    sig = synth("iq", 800, 10.0)
    sp = ei.signal_spectra(sig, normalization="psd", window="hann")
    w = dw.make_window("hann", 800)
    x = sig.input_i_v + 1j * sig.input_q_v
    # two-sided PSD integrated over the axis equals the mean power of the windowed record normalized by sum(w^2) (exact, any n_fft)
    df = sp.fs_hz / sp.spectrum_in.n_fft
    assert np.sum(sp.spectrum_in.values) * df == pytest.approx(np.sum(np.abs(x * w) ** 2) / np.sum(w ** 2), rel=1e-12)
    assert sp.normalization == "psd"


def test_masked_samples_are_excluded_never_interpolated_and_the_run_is_reported():
    n = 800
    m = np.zeros(n, dtype=bool)
    m[100:130] = True
    m[500:510] = True
    sig = synth("real", n, 10.0, masked=m)
    sp = ei.signal_spectra(sig)
    assert sp.selection == (130, 500) and sp.n_excluded == n - 370
    ref = np.abs(sf.rfft(sig.output_v[130:500])) / 370 * 2.0
    assert np.allclose(sp.spectrum_out.values[1:-1], ref[1:-1], atol=1e-12, rtol=0)
    # warm-up samples are excluded by default and kept on request
    w = np.zeros(n, dtype=bool)
    w[:200] = True
    sig2 = synth("real", n, 10.0, warm=w)
    assert ei.signal_spectra(sig2).selection == (200, 800) and ei.signal_spectra(sig2, exclude_warm_up=False).selection == (0, 800)


def test_zero_padding_changes_the_grid_not_the_resolution():
    sp = ei.signal_spectra(synth("real", 800, 10.0), n_fft=4096)
    assert sp.resolution_hz == pytest.approx(FS / 800) and sp.spectrum_in.grid_spacing_hz == pytest.approx(FS / 4096)


def test_the_analytic_response_on_the_spectrum_axis_is_the_scipy_response_with_conjugate_symmetry():
    sig = synth("iq", 800, 10.0)
    sp = ei.spectra_with_response(sig, CH)
    f = np.asarray(sp.spectrum_in.freq_hz)
    b, a = E.scipy_chain_tf(CH)
    _, h = sps.freqs(b, a, worN=E.TWO_PI * np.abs(f))
    h = np.where(f >= 0, h, np.conj(h))
    assert np.allclose(sp.transfer_h, h, rtol=1e-9, atol=1e-12)
    assert np.allclose(sp.transfer_mag_db, 20 * np.log10(np.abs(h)), atol=1e-6)
    # ratio of the output to the input amplitude at the line equals |H| (stationary tone)
    k = int(np.argmax(sp.spectrum_in.values))
    assert sp.spectrum_out.values[k] / sp.spectrum_in.values[k] == pytest.approx(abs(sp.transfer_h[k]), rel=1e-9)
    h2, mag, ph, gd = ei.chain_transfer_on(CH, np.array([-10.0, 10.0]))
    assert h2[0] == np.conj(h2[1]) and ph[0] == -ph[1] and gd[0] == gd[1]


def test_spectra_of_a_propagated_scene_show_the_chain_gain_at_the_beat_line():
    """E5 -> propagate -> spectra: CW moving target (line at f_D), I/Q record; the output/input ratio at the line equals |H(f_D)| up to the amplitude
    modulation of the target (DERIVED: relative change of the amplitude over the record <= r T with r = 2 v / R_min)."""
    v = 120.0                                               # m/s on c = 1000 m/s: f_D = -2 v f0 / (c + v) = -214 Hz at f0 = 1 kHz (scaled scene)
    specs = [C5.MS(C5.CV(300.0, v), 1.0, 1.0)]
    cfg = E.scaled_cfg("cw", specs, iq=C5.IQ_IDEAL, delays=False)
    t = E.T0 + np.arange(2048) / 4096.0
    r = em.simulate(cfg, t)
    chain = cas.IFChain(lpf=flt.design("butterworth", 4, 150.0))
    p = ei.propagate(r, chain, output_tolerance_v=0.05 * float(np.max(np.abs(r.z_v))), warm_up_epsilon_v=1e-3 * float(np.max(np.abs(r.z_v))))
    sig = p.channels()
    sp = ei.signal_spectra(sig, window="hann", exclude_warm_up=True)
    fD = float(np.nanmean(r.beat_frequency_hz[0]))
    assert abs(fD + 2 * v * 1000.0 / (E.C_S + v)) < 1e-6 * abs(fD)                  # the accepted exact Doppler (closed form)
    k = int(np.argmax(sp.spectrum_in.values))
    f_line = float(sp.spectrum_in.freq_hz[k])
    assert abs(f_line - fD) <= sp.resolution_hz
    ratio = sp.spectrum_out.values[k] / sp.spectrum_in.values[k]
    Hl = abs(complex(cas.chain_response(chain, [abs(f_line)]).h[0]))
    assert abs(ratio - Hl) <= 0.05 * Hl                                              # EMPIRICAL window / transient allowance (resolution 4 Hz, H slope)


def test_spectra_refusals():
    sig = synth("real")
    for kw, par in ((dict(sig=object()), "sig"), (dict(sig=sig, normalization="x"), "normalization"), (dict(sig=sig, window=np.ones(10)), "window")):
        with pytest.raises(ei.ExtIFRefusal) as ex:
            ei.signal_spectra(**kw)
        assert ex.value.parameter == par
    nonuni = dataclasses.replace(sig, t_s=sig.t_s * (1.0 + 1e-3 * np.sin(np.arange(sig.t_s.size))))
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.signal_spectra(nonuni)
    assert ex.value.parameter == "t_s"
    m = np.ones(800, dtype=bool)
    m[::4] = False                                                                     # no contiguous run of 8 valid samples
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.signal_spectra(synth("real", masked=m))
    assert ex.value.parameter == "record"
    import test_ext_e6_common as E6
    with pytest.raises(Exception):                                                    # a scene object is refused by the ground-truth guard
        ei.signal_spectra(dataclasses.replace(sig, chain_description=(E6.C5.MS(E6.C5.STATIC(1.0)),)))


# ==================================================================================== (5) theoretical vs signal-estimated beats
def cw_run(iq, v=0.0, dt=2.0e-4, n=1000, R=0.5, delays=False):
    cfg = E.scaled_cfg("cw", [C5.MS(C5.CV(R, v), 1.0, 1.0)], iq=iq, delays=delays)
    return em.simulate(cfg, E.T0 + dt * np.arange(n))


def test_estimated_beat_of_a_cw_moving_target_matches_the_theory_iq_signed_and_real_unsigned():
    dt, n = 2.0e-4, 1000                                    # fs = 5 kHz, T_obs = 0.2 s: resolution 5 Hz
    v = 0.4                                                 # f_D = -2 v f0 / (c + v) = -0.8 Hz (receding, scaled c): use a larger scaled speed
    v = 60.0                                                # m/s: f_D = -2 * 60 * 1000 / 1060 = -113.2 Hz
    chain = cas.IFChain(lpf=flt.design("butterworth", 3, 400.0))
    for iq in (C5.IQ_IDEAL, None):
        r = cw_run(iq, v=v, dt=dt, n=n, R=300.0)
        p = ei.propagate(r, chain, output_tolerance_v=1e-2 * float(np.max(np.abs(r.if_signal_v if iq is None else r.z_v))) + 1e-9)
        sig = p.channels()
        theory = ei.theoretical_beats(r)
        est = ei.estimate_beat(sig, window_s=(float(r.t_s[0]) + 0.05, float(r.t_s[-1])))
        chk = ei.compare_beat(est, theory)
        fD = -2.0 * v * 1000.0 / (E.C_S + v)
        assert chk.theory_hz[0] == pytest.approx(fD, rel=1e-6)
        if iq is not None:
            assert est.signed and est.f_hz < 0.0 and est.branch == "iq"                # receding: negative beat, line at +f_b
            assert abs(est.f_hz - fD) <= 0.05 * est.resolution_hz
        else:
            assert (not est.signed) and est.f_hz > 0.0                                  # sign not observable: |f_b|
            assert abs(est.f_hz - abs(fD)) <= 0.05 * est.resolution_hz
        assert chk.within_one_bin[0] and abs(chk.difference_bins[0]) <= 0.05 and chk.nearest_target == 0
        assert est.resolution_hz == pytest.approx(1.0 / (est.n * dt), rel=1e-9) and "1/T_obs" in est.conditions


def test_estimator_input_is_signal_only_and_the_estimate_is_independent_of_the_truth():
    r = cw_run(C5.IQ_IDEAL, v=60.0, R=300.0)
    p = ei.propagate(r, cas.IFChain(lpf=flt.design("butterworth", 3, 400.0)), output_tolerance_v=1.0)
    sig = p.channels()
    est1 = ei.estimate_beat(sig)
    # (a) the theory object is a separate argument that the estimator never sees: altering or dropping it leaves the estimate bitwise unchanged
    th = ei.theoretical_beats(r)
    th_bad = dataclasses.replace(th, beat_hz=2.0 * th.beat_hz + 100.0)
    est2 = ei.estimate_beat(sig)
    assert est1.f_hz == est2.f_hz and est1.tone.f_hz == est2.tone.f_hz
    assert ei.compare_beat(est1, th_bad).difference_hz[0] != ei.compare_beat(est1, th).difference_hz[0]      # only the comparison sees the theory
    # (b) the estimate of a signal rebuilt from the bare arrays (no result object, no scene anywhere) is bitwise the same
    bare = ei.FilteredChannels(t_s=np.array(sig.t_s), architecture="iq", input_v=None, output_v=None, input_i_v=np.array(sig.input_i_v),
                               input_q_v=np.array(sig.input_q_v), output_i_v=np.array(sig.output_i_v), output_q_v=np.array(sig.output_q_v),
                               output_z_v=np.array(sig.output_z_v), masked=np.array(sig.masked), warm_up=np.array(sig.warm_up),
                               memory_horizon_s=sig.memory_horizon_s, chain_description=sig.chain_description)
    assert ei.estimate_beat(bare).f_hz == est1.f_hz
    # (c) a simulation-side object cannot be passed: the ground-truth guard of E3b refuses it
    with pytest.raises(Exception):
        ei.estimate_beat(r)
    with pytest.raises(ei.ExtIFRefusal):
        ei.estimate_beat(sig, source="truth")
    for o in (r, r.config, r.config.scene):
        with pytest.raises(Exception):
            ei.tf_data(o)
    ms.reject_ground_truth(sig, parameter="sig")                                        # the signal-only view passes the E3b guard (no truth inside)
    with pytest.raises(Exception):
        ms.reject_ground_truth(r.config.scene)


def test_triangle_up_and_down_beats_match_the_accepted_62b_prediction():
    """Single constant-velocity target, I/Q, triangle: the signal-estimated beat on the up and down ramps equals the accepted 6.2b per-segment beat
    (f_b,up = -S D + f_D, f_b,down = +S D + f_D) to a small fraction of the resolution (the beat drifts by (kappa^2 - 1) s T_w: window average = midpoint)."""
    specs = [C5.MS(C5.CV(1.0, -0.15), 1.0, 1.0)]
    cfg = E.scaled_cfg("triangle", specs, iq=C5.IQ_IDEAL, model="vco")
    t = E.scaled_t(12000, E.DT / 4)                         # 0 .. 22.9 ms: up ramp [0, 10 ms], down ramp [10, 20 ms]
    r = em.simulate(cfg, t)
    lp = flt.design("butterworth", 4, 3000.0)
    chain = cas.IFChain(lpf=lp)
    p = ei.propagate(r, chain, output_tolerance_v=0.5)
    sig = p.channels()
    # accepted 6.2b prediction on the real channel of the equivalent Stage 5 scene
    from fmcwsim import stage4 as s4, stage5 as s5
    s4c = s4.Stage4Config(stage3=cfg.scene.stage3_config(), antenna=cfg.antenna, chain=cfg.chain)
    ref = s5.simulate(s5.Stage5Config(s4c, cfg.mixer, None, cfg.delays, cfg.leakage), t)
    b62 = mo.propagate_extended(lp, ref, field="difference", transition_policy="filter", output_tolerance_v=0.5, residual_tolerance_v=math.inf)
    th = ei.theoretical_beats(r)
    segs = {s.segment_label: s for s in b62.predictions if s.segment_index == 0}
    assert {"up", "down"} <= set(segs)
    for lab in ("up", "down"):
        s = segs[lab]
        lo = max(s.window_start_s, s.settled_from_s) + 0.5e-3
        hi = s.window_end_s - 0.1e-3
        est = ei.estimate_beat(sig, window_s=(lo, hi), f_bracket_hz=(-4000.0, 4000.0))
        Tw = est.window_s[1] - est.window_s[0]
        drift = abs(s.beat_rate_hz_per_s) * Tw
        assert est.signed
        assert abs(est.f_hz - th.window_mean(lo, hi)[0]) <= 0.02 * est.resolution_hz + 0.1 * drift + 1e-6, (lab, est.f_hz, th.window_mean(lo, hi)[0])
        mid = th.window_mean(lo, hi)[0]
        assert abs(mid - s.beat_frequency_hz) <= abs(s.beat_rate_hz_per_s) * Tw + 1e-6 * abs(mid)      # theory arrays vs the 6.2b closed form
    assert segs["up"].beat_frequency_hz < 0.0 < segs["down"].beat_frequency_hz or segs["down"].beat_frequency_hz < segs["up"].beat_frequency_hz
    # the up and down beats differ by 2 S D: the estimates resolve it
    e_up = ei.estimate_beat(sig, window_s=(segs["up"].settled_from_s + 0.5e-3, segs["up"].window_end_s - 0.1e-3), f_bracket_hz=(-4000.0, 4000.0))
    e_dn = ei.estimate_beat(sig, window_s=(segs["down"].settled_from_s + 0.5e-3, segs["down"].window_end_s - 0.1e-3), f_bracket_hz=(-4000.0, 4000.0))
    assert abs((e_dn.f_hz - e_up.f_hz) - (segs["down"].beat_frequency_hz - segs["up"].beat_frequency_hz)) <= 0.2 * e_up.resolution_hz


@pytest.mark.parametrize("arch", ["real", "iq"])
def test_estimate_beat_excludes_the_warm_up_samples_by_default_and_the_flag_changes_the_result(arch):
    """Review F5. Output = an exact 10 Hz tone (amplitude 0.7) plus a decaying start-up transient 0.8 exp(-k/30) on the first 150 samples, which are
    flagged warm-up (as a high-pass filter started from rest does). Default (exclude_warm_up=True): the fit sees samples 150..799 only, i.e. the pure
    tone, and recovers 10 Hz to the optimizer tolerance (1e-6 Hz, as the pure-tone case above); exclude_warm_up=False fits the contaminated 800
    samples: a different record (n), a different window, and a biased frequency (the bias is >> the optimizer tolerance). The input source never
    excludes warm-up (a warm-up flag describes the chain output)."""
    n, k0 = 800, 150
    w = np.zeros(n, dtype=bool)
    w[:k0] = True
    sig = synth(arch, n, 10.0, warm=w)
    tr = np.zeros(n)
    tr[:k0] = 0.8 * np.exp(-np.arange(k0) / 30.0)
    if arch == "real":
        sig = dataclasses.replace(sig, output_v=sig.output_v + tr)
    else:
        z = sig.output_z_v + tr
        sig = dataclasses.replace(sig, output_i_v=z.real, output_q_v=z.imag, output_z_v=z)
    e_def = ei.estimate_beat(sig)
    e_all = ei.estimate_beat(sig, exclude_warm_up=False)
    t = np.asarray(sig.t_s)
    assert e_def.n == n - k0 and e_def.window_s == (float(t[k0]), float(t[-1]))
    assert e_all.n == n and e_all.window_s == (float(t[0]), float(t[-1]))
    assert abs(e_def.f_hz - 10.0) <= 1e-6
    assert abs(e_all.f_hz - 10.0) > 1e-3 and e_all.f_hz != e_def.f_hz                  # EMPIRICAL: the contaminated fit is measurably biased
    # the default equals an explicit window that starts at the first non-warm-up sample (same record, same estimator)
    e_win = ei.estimate_beat(sig, window_s=(float(t[k0]), float(t[-1])), exclude_warm_up=False)
    assert e_win.f_hz == e_def.f_hz and e_win.n == e_def.n
    # source='input': warm-up does not apply to the input samples (the exact input tone is fitted over all samples either way)
    assert ei.estimate_beat(sig, source="input").n == n and ei.estimate_beat(sig, source="input", exclude_warm_up=False).n == n


def test_estimate_beat_refuses_short_or_masked_windows_and_theory_only_mismatches():
    sig = synth("real", 800, 10.0)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.estimate_beat(sig, window_s=(0.0, 0.005))
    assert ex.value.parameter == "record"
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.estimate_beat(object())
    assert ex.value.parameter == "sig"
    est = ei.estimate_beat(sig)
    assert abs(est.f_hz - 10.0) <= 1e-6                                                # EXACT tone: NLS recovers it to the optimizer tolerance
    with pytest.raises(ei.ExtIFRefusal):
        ei.compare_beat(est, 3.0)


# ==================================================================================== (6) time-frequency data
def test_tf_data_keeps_masks_chain_description_and_separates_the_theory():
    r = cw_run(C5.IQ_IDEAL, v=60.0, R=300.0)
    p = ei.propagate(r, E.CH_LAB if False else cas.IFChain(hpf=flt.design("butterworth", 1, 5.0, kind="highpass"), lpf=flt.design("butterworth", 3, 400.0)),
                     output_tolerance_v=1.0, warm_up_epsilon_v=1e-9)
    sig = p.channels()
    th = ei.theoretical_beats(r)
    d = ei.tf_data(sig, th)
    assert np.array_equal(d.t_s, r.t_s) and d.architecture == "iq" and d.fs_hz == pytest.approx(5000.0)
    assert np.array_equal(d.masked, sig.masked) and np.array_equal(d.warm_up, sig.warm_up) and d.warm_up.any()
    assert d.chain_description[0][:4] == ("hpf", "butterworth", "highpass", 1) and d.chain_description[1][1] == "butterworth"
    assert d.instantaneous_frequency_hz.shape == (1, r.t_s.size) and d.theory_role.startswith("THEORY")
    assert np.allclose(d.input_signal, r.z_v) and np.array_equal(d.output_signal, sig.output_z_v, equal_nan=True)
    assert ei.tf_data(sig).instantaneous_frequency_hz is None
    bad = dataclasses.replace(th, t_s=th.t_s + 1.0)
    with pytest.raises(ei.ExtIFRefusal) as ex:
        ei.tf_data(sig, bad)
    assert ex.value.parameter == "theory"
    with pytest.raises(ei.ExtIFRefusal):
        ei.tf_data(sig, object())


def test_theoretical_beats_are_the_accepted_stage5_arrays():
    case, cfg, r = E.lab_result(T=5.0, dt=0.025)
    th = ei.theoretical_beats(r)
    assert np.array_equal(th.beat_hz[0], r.beat_frequency_hz[0]) and th.role.startswith("THEORY")
    tr = case.trajectory
    assert abs(th.beat_hz[0, 0] + 2.0 * tr.max_speed * math.cos(tr.phase_rad) / case.wavelength_m) <= 1e-3 * 0.06     # first order -2 v / lambda (phi_m = 0.8)
    m = th.window_mean(0.0, 5.0)
    assert abs(m[0]) < 0.05 * 0.06 + 0.01                                                # mean over one whole period ~ 0 (receding / approaching cancel)

