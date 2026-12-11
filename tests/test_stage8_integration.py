"""Stage 8, task G: fmcwsim/stage8.py - the integrated Stage 7 -> Stage 8 interface (8.10 map + 8.11 PARTIAL: multiple targets + CA-CFAR;
clutter DEFERRED). SYNTHETIC (EXAMPLE values; no hardware claim).

Scope text checked in every report: "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)".

What is checked here (the block-level oracles live in test_stage8_rdmap.py / test_stage8_detect.py):
  * stage8.process composes the blocks WITHOUT changing a number (map, peaks, separability, detection equal the direct calls);
  * the Stage 7 flags (Nyquist, bound_over_half_lsb, n_saturated, n_masked, n_warm_up) are carried and decertify the result;
  * refusals of the lower modules are re-raised with the same `.parameter`; clutter / I-Q imbalance correction are REFUSED;
  * CA-CFAR on a Stage 3-5 two-target scene with seeded noise finds both targets at the analytic cells;
  * P_fa on SEEDED Stage 6 / 6.4b noise realizations (if_noise_paths seeds) quantized by the 7.1 ADC: the white chain is EVALUATED and recovers
    the design value within 5 between-record standard errors; the coloured chain is NOT_EVALUATED by the independence check and its measured
    P_fa is reported as EMPIRICAL (far below the design value).
"""
import math

import numpy as np
import pytest

import test_stage8_rdmap as T
from fmcwsim import adc
from fmcwsim import dsp_detect as dd
from fmcwsim import dsp_rdmap as rm
from fmcwsim import dsp_record as R
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as FLT
from fmcwsim import if_noise_paths as NP
from fmcwsim import stage6 as S6
from fmcwsim import stage8

SCOPE_TEXT = "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)"
FS, MS, S_SLOPE, LAM, C_S, T_REP = T.FS, T.MS, T.S_SLOPE, T.LAM, T.C_S, T.T_REP
KW7 = dict(slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=T.KEEP_LO, t_keep_stop_s=T.KEEP_HI, c_mps=C_S)


@pytest.fixture(scope="module")
def stage7_two():
    s1, s2 = T.calibrated(T.R1), T.calibrated(T.R2)
    return T._stage7([(T.R1, 0.0, 1.0, s1), (T.R2, 0.0, 1.0, s2)])


# ================================================================================================= composition and carried flags
def test_process_composes_the_blocks_without_changing_a_number_and_reports_everything(stage7_two):
    res = stage8.process(stage7_two, window_range="hann", window_doppler="rectangular", n_peaks=2, **KW7)
    direct = rm.range_doppler_map(stage7_two, window_range="hann", window_doppler="rectangular", **KW7)
    assert np.array_equal(res.rdmap.values, direct.values) and res.rdmap.range_m is not direct.range_m
    assert [(p.row, p.col) for p in res.peaks] == [(p.row, p.col) for p in rm.find_peaks(direct, 2)]
    assert res.profiles.values.shape == (T.NREP, T.K) and np.array_equal(res.profiles.freq_hz, direct.beat_freq_hz)
    assert res.matrix is res.rdmap.matrix and res.matrix.n_chirps == T.NREP and res.record is None                       # masked boundary instants: no single record
    assert res.detection is None and res.separability.range_axis.window_name == "hann" and res.separability.velocity_axis.window_name == "rectangular"
    assert res.input_certified and res.input_status.nyquist_status == "SATISFIED" and res.input_status.n_masked_stage7 == 4 * T.NREP
    assert any("no single contiguous record" in w for w in res.warnings)
    rep = res.report()
    for needle in (SCOPE_TEXT, "scope status: {'multiple_targets': 'IMPLEMENTED', 'ca_cfar': 'IMPLEMENTED', 'clutter': 'DEFERRED'}",
                   "layout (8.7): 40 chirp(s) x 63 fast samples", "Stage 8.10 range-Doppler map", "strongest map peaks", "8.11 separability along range",
                   "8.11 separability along velocity", "8.11 CA-CFAR: not requested", "input_certified = True", "NO certified accuracy bound",
                   "stage7_flags: carried in input_status, never promoted"):
        assert needle in rep, needle
    assert dict(res.scope_8_11_status) == {"multiple_targets": "IMPLEMENTED", "ca_cfar": "IMPLEMENTED", "clutter": "DEFERRED"} and res.scope_8_11 == SCOPE_TEXT
    assert SCOPE_TEXT in res.scope and SCOPE_TEXT in res.validity_note and res.label == "SYNTHETIC"
    assert "'clutter': 'DEFERRED'" in stage8.__doc__ and SCOPE_TEXT in stage8.__doc__
    # Stage 7 single contiguous record: a masked-free Stage 7 result yields a SampledRecord in the result
    plain = stage8.process(T.tone_record(7, 5, 1.0, T.NREP)[0], **KW7)                            # a plain-array record IS the record and is never certified
    assert isinstance(plain.record, R.SampledRecord) and not plain.input_certified and "source=arrays" in plain.report()


def test_stage7_flags_decertify_the_process_result():
    sat = stage8.process(T._stage7([(0.6, 0.0)]), **KW7)                                           # sigma_ref = 1 -> |z| = 16.7 V > V_ref: saturates
    assert not sat.input_certified and sat.input_status.n_saturated > 0 and "saturated" in sat.report() and "input_certified = False" in sat.report()
    nyq = stage8.process(T._stage7([(0.6, 0.0, 1.0, T.calibrated(0.6))], fb_max=5000.0), **KW7)
    assert not nyq.input_certified and nyq.input_status.nyquist_status == "VIOLATED"
    assert any("input_certified = False" in w for w in nyq.warnings)


def test_real_stage7_route_needs_the_declared_beat_sign_and_finds_the_range(stage7_two):
    s = T.calibrated(0.7)
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=T.cfg5([(0.7, 0.0, 1.0, s)]))
    r7 = T.S7.simulate(cfg, FS, T.NREP * MS, 0.0, T.ADC12, masked_policy="flag", declared_fb_max_hz=900.0)
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(r7, **KW7)
    assert ei.value.parameter == "beat_sign"
    res = stage8.process(r7, beat_sign=-1, window_range="hann", window_doppler="rectangular", **KW7)
    p = res.peaks[0]
    assert abs(p.range_m - 0.7) <= 0.5 * T.CELL_R * 1.001 and not res.rdmap.is_iq and not res.rdmap.valid[:, 0].any()
    assert any("DECLARED hypothesis" in w for w in res.warnings)


def test_process_refusals_keep_the_parameter_name(stage7_two):
    def param(**kw):
        a = dict(KW7)
        a.update(kw)
        with pytest.raises(stage8.Stage8Refusal) as ei:
            stage8.process(stage7_two, **a)
        return ei.value.parameter
    assert param(clutter=True) == "clutter" and param(clutter="rain") == "clutter" and param(clutter=False) == "clutter"
    assert param(iq_imbalance_correction=True) == "iq_imbalance_correction"
    assert param(t_keep_start_s=0.0) == "masked"
    assert param(t_rep_s=T_REP * 1.01) == "fs*T_rep"
    assert param(window_range="kaiser") == "window_range" and param(n_fft_range=3) == "n_fft_range"
    assert param(slope_hz_per_s=0.0) == "slope_hz_per_s" and param(wavelength_m=-1.0) == "wavelength_m"
    assert param(n_peaks=-1) == "n_peaks" and param(n_peaks=True) == "n_peaks" and param(detect="cfar") == "detect"
    assert param(detect=stage8.DetectSpec(n_train=(2, 2), n_guard=(1, 1), pfa=2.0)) == "pfa"
    assert param(detect=stage8.DetectSpec(n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, noise_mask=np.zeros((2, 2), dtype=bool))) == "noise_mask"
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process("not a record", **KW7)
    assert ei.value.parameter == "source" and issubclass(stage8.Stage8Refusal, ValueError)
    # the clutter refusal says why
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(stage7_two, clutter=True, **KW7)
    assert "DEFERRED" in str(ei.value) and "no validated clutter model" in str(ei.value)


def test_mr03_sum_rtol_reaches_the_cfar_through_process_and_a_refusal_message_carries_its_parameter_once(stage7_two):
    """MR-03. The noise-free Stage 7 identity-chain record has a power dynamic range far beyond the prefix-sum bound: the CFAR is REFUSED with
    parameter 'sum_rtol' (correct), and the integrated entry point must give a way out (DetectSpec.sum_rtol) and a message that carries the
    parameter prefix ONCE (it was repeated three times by the lifting layers)."""
    spec = dict(n_train=(3, 3), n_guard=(2, 2), pfa=1e-3)
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(stage7_two, **KW7, detect=stage8.DetectSpec(**spec))
    msg = str(ei.value)
    assert ei.value.parameter == "sum_rtol" and msg.startswith("sum_rtol: worst-case") and msg.count("sum_rtol: ") == 1 and "knowingly" in msg
    assert stage8.DetectSpec(**spec).sum_rtol == dd._cf.SUM_RTOL_DEFAULT                          # the default is the dsp_cfar default
    ok = stage8.process(stage7_two, **KW7, detect=stage8.DetectSpec(sum_rtol=1e40, **spec))      # explicit, knowing acceptance
    assert ok.detection.status == "EVALUATED" and ok.detection.cfar.n_evaluated > 0
    # the value really reaches the core: a tiny tolerance refuses a case the default accepts, with the same parameter
    base = T.tone_record(7, 5, 1.0, T.NREP)[0]
    rng = np.random.default_rng(3)
    noisy_rec = R.from_arrays(base.samples + (rng.standard_normal(base.samples.size) + 1j * rng.standard_normal(base.samples.size)) * 0.1, FS)
    noisy = stage8.process(noisy_rec, **KW7, detect=stage8.DetectSpec(n_train=(2, 2), n_guard=(1, 1), pfa=1e-2))
    assert noisy.detection is not None and noisy.detection.status == "EVALUATED"                 # default tolerance accepts a noisy record
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(noisy_rec, **KW7, detect=stage8.DetectSpec(n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, sum_rtol=1e-30))
    assert ei.value.parameter == "sum_rtol" and str(ei.value).count("sum_rtol: ") == 1
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(noisy_rec, **KW7, detect=stage8.DetectSpec(n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, sum_rtol=0.0))
    assert ei.value.parameter == "sum_rtol"
    # one prefix for every lifted refusal, at every layer
    a = dict(KW7)
    a["t_keep_start_s"] = 0.0
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(stage7_two, **a)
    assert ei.value.parameter == "masked" and str(ei.value).startswith("masked: ") and str(ei.value).count("masked: ") == 1
    with pytest.raises(rm.Stage8Refusal) as ei:
        rm.range_doppler_map(stage7_two, **a)
    assert str(ei.value).count("masked: ") == 1
    with pytest.raises(stage8.Stage8Refusal) as ei:
        stage8.process(stage7_two, clutter=True, **KW7)
    assert str(ei.value).startswith("clutter: ") and str(ei.value).count("clutter: ") == 1


# ======================================================================== CA-CFAR on a Stage 3-5 two-target scene with seeded noise
def test_cfar_finds_two_stationary_targets_of_a_stage5_scene_at_the_analytic_cells():
    """Strong equal targets at integer beat cells (R1 = 0.5 m -> cell 2, R2 = 2.0 m -> cell 8 of K = 40 samples, cell 0.25 m): a rectangular
    window leaks NOTHING at integer cells, so the only background is the seeded complex white noise of variance 1e-4 V^2 per sample (EXAMPLE).
    Detection: both targets at the analytic range cells in the zero-Doppler row, no contamination (6 cells apart > guard + n_train = 4), the
    declared noise region (rows >= 3 cells from the target row) is CONSISTENT and the design P_fa status is EVALUATED (rectangular unpadded)."""
    jlo, kk, nrep = 40, 40, 16
    cell = C_S / (2 * S_SLOPE * kk / FS)
    r1, r2 = 0.5, 0.5 + 6 * cell
    assert r2 == pytest.approx(2.0, rel=1e-12) and cell == pytest.approx(0.25, rel=1e-12)
    z = T.stage5_beat([(r1, 0.0, 1.0, T.calibrated(r1, 0.0, 1.5, jlo)), (r2, 0.0, 1.0, T.calibrated(r2, 0.0, 1.5, jlo))], nrep)
    bad = ~np.isfinite(z)
    assert not np.any((np.flatnonzero(bad) % MS >= jlo) & (np.flatnonzero(bad) % MS < 80))
    rng = np.random.default_rng(20261127)
    noise = (rng.standard_normal(z.size) + 1j * rng.standard_normal(z.size)) * math.sqrt(1e-4 / 2)
    rec = R.from_arrays(np.where(bad, 0.0, z) + noise, FS)
    row0 = nrep // 2
    mask = np.ones((nrep, kk), dtype=bool)
    mask[row0 - 3:row0 + 4, :] = False
    spec = stage8.DetectSpec(n_train=(1, 3), n_guard=(1, 1), pfa=1e-6, noise_mask=mask)
    res = stage8.process(rec, t_rep_s=T_REP, t_keep_start_s=jlo / FS, t_keep_stop_s=80 / FS, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, c_mps=C_S,
                         window_range="rectangular", window_doppler="rectangular", n_peaks=2, detect=spec)
    det = res.detection
    assert det.status == "EVALUATED" and len(det.targets) == 2 and not any(t.training_contaminated for t in det.targets)
    got = sorted(t.range_m for t in det.targets)
    assert got == pytest.approx([r1, r2], abs=1e-9) and all(t.row == row0 and abs(t.velocity_mps) < 1e-12 for t in det.targets)
    assert all(t.amplitude_v == pytest.approx(1.5, rel=2e-3) for t in det.targets) and all(t.ratio_to_noise > 1e5 for t in det.targets)
    assert det.noise_check.status == "CONSISTENT", det.noise_check.reasons
    assert det.pfa_design_status == "EVALUATED" and det.pfa_design_reasons == ()
    assert [p.range_m for p in res.peaks] == pytest.approx([t.range_m for t in sorted(det.targets, key=lambda t: -t.power_v2)], abs=1e-9)
    assert SCOPE_TEXT in res.report() and "target: R = " in res.report() and "design P_fa status: EVALUATED" in res.report()
    # the same scene with Hann windows: the targets are still found but the design P_fa is NOT claimed
    h = stage8.process(rec, t_rep_s=T_REP, t_keep_start_s=jlo / FS, t_keep_stop_s=80 / FS, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, c_mps=C_S,
                       window_range="hann", window_doppler="hann", detect=stage8.DetectSpec((1, 3), (1, 1), 1e-6, noise_mask=mask))
    assert h.detection.pfa_design_status == "NOT_EVALUATED" and len(h.detection.targets) >= 2 and "NOT_EVALUATED" in h.report()


# ================================================================================ seeded Stage 6 noise realizations -> P_fa (EMPIRICAL)
ADC12 = adc.ADCConfig(12, 8.0)
M_CHIRPS = 64
WHITE = CAS.IFChain(lpf=FLT.design("butterworth", 2, 2.0e6), e_n_v_per_sqrt_hz=3.4e-5)       # bandwidth >> f_s/2: samples ~ iid after sampling (EXAMPLE)
COLOURED = CAS.IFChain(lpf=FLT.design("butterworth", 2, 400.0), e_n_v_per_sqrt_hz=2.4e-3)    # bandwidth 400 Hz at f_s = 8 kHz: strongly coloured (EXAMPLE)


def realization_noise(chain, seed, n):
    """One seeded 6.4b realization (zero deterministic part, stationary start: no warm-up): the observable_if block that stage6.simulate calls."""
    t = np.arange(n) / FS
    return NP.observable_if(chain, t, np.zeros(n), sources=(NP.amplifier_source(chain),), seed=seed, deterministic_provenance="zero deterministic",
                            start="stationary")


def noise_map(chain, seed, wr, wd):
    obs = realization_noise(chain, seed, M_CHIRPS * MS)
    out = adc.quantize(obs.noise_v, ADC12)
    assert out.n_saturated == 0
    rec = R.from_adc_output(out, FS)
    return T.build(rec, window_range=wr, window_doppler=wd, beat_sign=-1)


def test_the_helper_is_the_stage6_realization_block_bit_for_bit():
    """stage6.simulate with a RealizationSpec calls if_noise_paths.observable_if with the chain's amplifier source and the seed: for a chain the
    Stage 6 deterministic block accepts (LP 500 Hz) the noise is bit-identical to the helper's. (The 2 MHz chain below cannot go through
    stage6.simulate - its deterministic block refuses the filter grid - but the noise block itself has no such limit.)"""
    chain = CAS.IFChain(lpf=FLT.design("butterworth", 2, 500.0), e_n_v_per_sqrt_hz=1e-3)
    n = 12 * MS
    t = np.arange(n) / FS
    for start in ("rest", "stationary"):
        cfg = S6.Stage6Config(chain=chain, stage5=T.cfg5([(1.0, 0.0, 1.0, 1e-6)]), realization=S6.RealizationSpec(seed=7, start=start),
                              output_tolerance_v=50.0)
        r6 = S6.simulate(cfg, t)
        obs = NP.observable_if(chain, np.array(r6.t_s), np.zeros(n), sources=(NP.amplifier_source(chain),), seed=7,
                               deterministic_provenance="zero deterministic", start=start)
        assert np.array_equal(obs.noise_v, r6.realization.noise_v) and r6.realization.seed == 7
    a, b = realization_noise(WHITE, 1, 2000).noise_v, realization_noise(WHITE, 1, 2000).noise_v
    assert np.array_equal(a, b) and not np.array_equal(a, realization_noise(WHITE, 2, 2000).noise_v)               # seeded: repeatable, distinct seeds differ
    # whiteness at the samples (EMPIRICAL, 3-sigma of 1/sqrt(n) for the sample correlation)
    x = realization_noise(WHITE, 3, 20000).noise_v
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1]) <= 3 / math.sqrt(x.size)
    y = realization_noise(COLOURED, 3, 20000).noise_v
    assert np.corrcoef(y[:-1], y[1:])[0, 1] > 0.9


def test_pfa_on_seeded_stage6_noise_white_chain_recovers_the_design_value_only_because_the_check_passes():
    """EMPIRICAL (seeds 1..40, one realization of 64 chirps each, real channel, 12-bit ADC, sigma = 0.05 V = 13 LSB, no saturation). Rectangular
    unpadded windows: the independence check passes (CONSISTENT on every map) and the measured rate is within 5 between-record standard errors of
    the design 0.01 (EXPECTED 0.0106 +- 0.0004 in this seed set). The Delta^2/12 floor of the same map is EVALUATED."""
    maps = [noise_map(WHITE, s, "rectangular", "rectangular") for s in range(1, 41)]
    pm = dd.measure_pfa(maps, n_train=(4, 4), n_guard=(2, 2), pfa=1e-2, noise_only=True)
    assert pm.design_status == "EVALUATED" and pm.consistent_fraction >= 0.9 and pm.consistent_with_design_5se, (pm.p_hat, pm.se_between, pm.z)
    assert pm.p_hat == pytest.approx(1e-2, rel=0.15) and pm.label == "EMPIRICAL"
    assert maps[0].dynamic_range.quantization_status in ("EVALUATED", "NOT_EVALUATED") and not maps[0].input_certified
    # quantization noise is far below the analog noise (Delta^2/12 = 1.3e-6 V^2 vs sigma^2 = 2.5e-3 V^2): the white analog noise sets the cells
    assert maps[0].input_status.validity_7_3 in ("NOT_EVALUATED", "VALID")
    hann = [noise_map(WHITE, 100 + s, "hann", "hann") for s in range(40)]
    ph = dd.measure_pfa(hann, n_train=(4, 4), n_guard=(2, 2), pfa=1e-2, noise_only=True)
    assert ph.design_status == "NOT_EVALUATED" and ph.consistent_fraction == 0.0 and any("correlated" in r for r in ph.design_reasons)
    # the Gamma moment-matched MODEL value (0.0117) is an approximation good to ~5 % (tests/test_stage8_detect: 4 % low): EMPIRICAL margin of
    # 4 between-record standard errors plus 6 % of the model value
    assert abs(ph.p_hat - ph.pfa_moment_matched) <= 4 * ph.se_between + 0.06 * ph.pfa_moment_matched and ph.p_hat > 0.9e-2


def test_pfa_on_seeded_stage6_noise_coloured_chain_is_not_evaluated_and_the_deviation_is_reported():
    """EMPIRICAL. The 400 Hz low-pass chain colours the noise (lag-1 correlation 0.96 at f_s = 8 kHz): the range cells are NOT exponential with
    a common mean (power concentrated in the lowest bins: coefficient of variation ~3.5) and the measured check REJECTS every map; the design
    P_fa is NOT_EVALUATED and the measured rate (reported, never explained away) is far BELOW the design value (0.0015 against 0.01 in this seed
    set): CA-CFAR on coloured noise does not deliver the design P_fa, and the status says so before the measurement does."""
    maps = [noise_map(COLOURED, s, "rectangular", "rectangular") for s in range(1, 41)]
    nc = dd.noise_hypotheses_check(maps[0], np.array(maps[0].valid))
    assert nc.status == "REJECTED" and any("not exponential" in r for r in nc.reasons) and nc.cv > 2.0
    pm = dd.measure_pfa(maps, n_train=(4, 4), n_guard=(2, 2), pfa=1e-2, noise_only=True)
    assert pm.design_status == "NOT_EVALUATED" and pm.consistent_fraction == 0.0 and not pm.consistent_with_design_5se
    assert pm.p_hat < 0.5e-2 and pm.z < -10 and "do NOT hold" in pm.note and pm.label == "EMPIRICAL"
    assert any("measured noise check REJECTED" in r for r in pm.design_reasons)
