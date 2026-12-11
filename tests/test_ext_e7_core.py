"""E7 - core contract of fmcwsim/adc_nonideal.py: reduction to the ideal ADC, impairment order, result objects, I/Q pair, refusals. SYNTHETIC.

References: adc.quantize (the ideal 7.1 quantizer) for the bit-for-bit reduction; exact-binary arithmetic (dyadic values, V_ref = 1) for the impairment
order; the project result-object pattern (frozen dataclass, read-only arrays, units / kinds / conventions, label, scope, validity note).
"""
import dataclasses
import inspect
import math

import numpy as np
import pytest

from fmcwsim import adc
from fmcwsim import adc_nonideal as nz
from fmcwsim import dsp_record as dr

EPS = float(np.finfo(float).eps)
FS = 1000.0
CFG = adc.ADCConfig(8, 1.0)
D = CFG.step_v


def sig(tt):
    tt = np.asarray(tt, float)
    return 0.7 * np.cos(2 * math.pi * 11.3 * tt + 0.2) + 0.2 * np.sin(2 * math.pi * 3.1 * tt)


# ============================================================================================ reduction to the ideal ADC
@pytest.mark.parametrize("n_bits", [1, 2, 3, 8, 12, 16, 24, 30])
@pytest.mark.parametrize("rng_kind,vref", [("bipolar", 1.0), ("unipolar", 1.0), ("bipolar", 1.3), ("unipolar", 0.7)])
def test_every_impairment_off_is_adc_quantize_bit_for_bit(n_bits, rng_kind, vref):
    cfg = adc.ADCConfig(n_bits, vref, rng_kind)
    rng = np.random.default_rng(n_bits)
    t = np.arange(4000) / FS
    x = rng.uniform(-1.6 * vref, 1.6 * vref, t.size)                       # includes over / under range samples
    for source in (x, lambda tt: x):                                       # array and callable analog sources
        ref = adc.quantize(x, cfg, t_s=t)
        for imp in (None, nz.Impairments(), nz.Impairments(jitter=nz.JitterSpec(), aperture=nz.ApertureSpec(0.0),
                                                           gain_offset=nz.GainOffsetSpec(0.0, 0.0), dither=nz.DitherSpec())):
            out = nz.convert(source, t, cfg, imp)
            assert out.active == ()
            assert np.array_equal(out.codes, ref.codes) and np.array_equal(out.level_v, ref.level_v)
            assert np.array_equal(out.error_v, ref.error_v) and np.array_equal(out.saturated, ref.saturated)
            assert np.array_equal(out.x_v, ref.x_v) and np.array_equal(out.t_s, ref.t_s)
            assert out.codes.dtype == ref.codes.dtype and out.level_v.dtype == ref.level_v.dtype
            assert out.n_saturated == ref.n_saturated
            assert np.array_equal(out.v_input_v, x) and out.delta_s is None and out.dither_v is None


def test_adc_output_is_a_real_adc_adcoutput_with_the_ideal_fields():
    t = np.arange(256) / FS
    out = nz.convert(sig, t, CFG, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.1, 0.01)))
    ao = out.adc_output
    assert isinstance(ao, adc.ADCOutput) and ao.config == CFG
    for name in ("codes", "level_v", "error_v", "saturated", "x_v", "t_s"):
        assert np.array_equal(getattr(ao, name), getattr(out, name))
    assert ao.codes.dtype == np.int64 and ao.saturated.dtype == bool
    assert np.array_equal(ao.t_s, t)
    # reference sample is the IDEAL analog value at the nominal instant, error = level - reference
    assert np.array_equal(ao.x_v, sig(t)) and np.array_equal(ao.error_v, ao.level_v - ao.x_v)
    assert adc.measured_sqnr_db(ao) == pytest.approx(10 * math.log10(np.mean(ao.x_v ** 2) / np.mean(ao.error_v ** 2)), rel=1e-12)


def test_error_decomposition_identity():
    """total = (v_sampler - x) + (v_input - v_sampler) + (level - v_input) (exact algebra; float tolerance 8 eps max|v|)."""
    t = np.arange(2000) / FS
    imp = nz.Impairments(jitter=nz.JitterSpec("gaussian", 2e-4, seed=1), aperture=nz.ApertureSpec(3e-4, n_nodes=8),
                         gain_offset=nz.GainOffsetSpec(0.02, -0.01), dither=nz.DitherSpec("rpdf", 0.5, seed=2),
                         transfer=nz.transfer_random_dnl(CFG, 0.1, seed=3))
    out = nz.convert(sig, t, CFG, imp)
    total = out.sampling_error_v + (out.v_input_v - out.v_sampler_v) + out.quantizer_error_v
    assert np.max(np.abs(total - out.error_v)) <= 8 * EPS * 2.0
    assert out.active == ("jitter", "aperture", "gain_offset", "dither", "transfer")


# ================================================================================================================ order
def test_impairment_order_dither_is_added_after_the_gain_and_offset():
    """v'' = (1 + eps) v + o + d (the dither is NOT scaled by the gain): with dyadic eps, o and a dyadic stimulus (exact binary arithmetic) the
    quantizer input minus the dither equals (1 + eps) v + o exactly, and differs from (1 + eps)(v + d)."""
    t = np.arange(512) / FS
    x = np.arange(-256, 256) / 512.0
    imp = nz.Impairments(gain_offset=nz.GainOffsetSpec(0.5, 0.25), dither=nz.DitherSpec("rpdf", 0.5, seed=1))
    out = nz.convert(x, t, CFG, imp)
    assert np.allclose(out.v_input_v - out.dither_v, 1.5 * x + 0.25, rtol=0, atol=4 * EPS)       # float: (a + d) - d
    assert not np.allclose(out.v_input_v, 1.5 * (x + out.dither_v) + 0.25, atol=1e-6)


def test_impairment_order_saturation_is_decided_on_the_quantizer_input_after_gain_and_dither():
    """A sample inside the range at the analog input saturates after +50 % gain; a sample at the edge leaves the range through the dither alone."""
    t = np.arange(4) / FS
    x = np.array([0.0, 0.9, -0.9, 0.6])
    out = nz.convert(x, t, CFG, nz.Impairments(gain_offset=nz.GainOffsetSpec(0.5, 0.0)))
    assert list(out.saturated) == [False, True, True, False]                 # 1.35 > V_ref, -1.35 < -V_ref, 0.9 in range
    assert list(out.codes) == [0, CFG.code_max, CFG.code_min, 115]            # floor(0.9 / 2^-7 + 1/2) = 115
    edge = np.full(2000, (CFG.code_max + 0.5) * D - 2 * D)                      # 2 LSB below the top edge
    d = nz.convert(edge, np.arange(2000) / FS, CFG, nz.Impairments(dither=nz.DitherSpec("rpdf", 4.0, seed=1)))
    assert 0 < d.n_saturated < 2000                                             # +-4 LSB dither crosses the nominal edge about 1/4 of the time
    assert np.array_equal(d.saturated, d.v_input_v >= CFG.no_overload_range_v[1])


# ============================================================================================================ I/Q pair
def test_iq_channels_are_independent_adcs_with_their_own_config_and_impairments():
    t = np.arange(1500) / FS
    ci, cq = adc.ADCConfig(8, 1.0), adc.ADCConfig(10, 1.0, "bipolar")
    xi = lambda tt: 0.8 * np.cos(2 * math.pi * 40.0 * tt)
    xq = lambda tt: 0.8 * np.sin(2 * math.pi * 40.0 * tt)
    ii = nz.Impairments(gain_offset=nz.GainOffsetSpec(0.02, 0.01), dither=nz.DitherSpec("tpdf", 1.0, seed=1))
    iq = nz.Impairments(gain_offset=nz.GainOffsetSpec(-0.03, 0.0), transfer=nz.transfer_random_dnl(cq, 0.05, seed=2))
    pair = nz.convert_iq(xi, xq, t, ci, cq, ii, iq)
    solo_i = nz.convert(xi, t, ci, ii)
    solo_q = nz.convert(xq, t, cq, iq)
    for name in ("codes", "level_v", "error_v", "saturated", "v_input_v"):
        assert np.array_equal(getattr(pair.i, name), getattr(solo_i, name))
        assert np.array_equal(getattr(pair.q, name), getattr(solo_q, name))
    assert pair.i.config == ci and pair.q.config == cq and pair.clock == "common"
    assert pair.i.active == ("gain_offset", "dither") and pair.q.active == ("gain_offset", "transfer")
    assert np.array_equal(pair.z_level_v, solo_i.level_v + 1j * solo_q.level_v)
    assert all(isinstance(o, adc.ADCOutput) for o in pair.adc_pair)
    rec = dr.from_adc_output(pair.adc_pair, FS, 0.0)
    assert np.array_equal(rec.samples, pair.z_level_v)


def test_iq_common_clock_shares_the_jitter_realization_independent_does_not():
    t = np.arange(1000) / FS
    xi = lambda tt: 0.8 * np.cos(2 * math.pi * 40.0 * tt)
    xq = lambda tt: 0.8 * np.sin(2 * math.pi * 40.0 * tt)
    jit = nz.JitterSpec("gaussian", 1e-4, seed=7)
    com = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit))
    assert np.array_equal(com.i.delta_s, com.q.delta_s) and com.i.active == ("jitter",) and com.q.active == ("jitter",)
    assert np.array_equal(com.i.v_sampler_v, xi(t + com.i.delta_s)) and np.array_equal(com.q.v_sampler_v, xq(t + com.i.delta_s))
    ind = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit),
                        nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-4, seed=8)), clock="independent")
    assert not np.array_equal(ind.i.delta_s, ind.q.delta_s) and ind.clock == "independent"
    # common clock: a Q set with its own, different jitter is refused (never silently ignored); the SAME spec is accepted
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit), nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-4, seed=8)))
    assert e.value.parameter == "impairments_q.jitter"
    ok = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit), nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-4, seed=7)))
    assert np.array_equal(ok.q.delta_s, ok.i.delta_s)
    # an I set WITHOUT jitter and a Q set WITH jitter under 'common': the Q jitter is refused (the common clock is the I clock)
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(), nz.Impairments(jitter=jit))
    assert e.value.parameter == "impairments_q.jitter"
    # ... but is fine with an independent clock
    sep = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(), nz.Impairments(jitter=jit), clock="independent")
    assert sep.i.delta_s is None and sep.q.delta_s is not None


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


@pytest.mark.parametrize("clock", ["common", "independent"])
@pytest.mark.parametrize("kind", ["rpdf", "tpdf", "gaussian"])
def test_iq_default_q_dither_is_independent_of_the_i_dither(kind, clock):
    """E7-R1. impairments_q=None must NOT give Q the I seed (identical dither on z = I + jQ is improper). Oracle: the sample correlation
    of two independent white sequences of n samples has standard deviation 1 / sqrt(n); |corr| < 5 / sqrt(n) (K = 5) and, for contrast, the SAME
    seed gives corr = 1 (so the test cannot pass vacuously). The Q seed is the documented derive_q_seed(I seed)."""
    n = 4000
    t = np.arange(n) / FS
    xi = lambda tt: 0.8 * np.cos(2 * math.pi * 40.0 * tt)
    xq = lambda tt: 0.8 * np.sin(2 * math.pi * 40.0 * tt)
    dith = nz.DitherSpec(kind, 1.0, seed=5)
    pair = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(dither=dith), clock=clock)
    assert abs(_corr(pair.i.dither_v, pair.q.dither_v)) < 5.0 / math.sqrt(n)
    assert pair.i.records["dither"]["seed"] == 5 and pair.q.records["dither"]["seed"] == nz.derive_q_seed(5) != 5
    assert not any("dither share" in w for w in pair.i.warnings + pair.q.warnings)
    # Q alone with the derived seed reproduces the Q channel (the derivation is the documented one, nothing else changes)
    solo = nz.convert(xq, t, CFG, nz.Impairments(dither=nz.DitherSpec(kind, 1.0, seed=nz.derive_q_seed(5))))
    assert np.array_equal(pair.q.dither_v, solo.dither_v) and np.array_equal(pair.q.codes, solo.codes)
    # contrast: the same seed on both channels is perfectly correlated AND reported in the warnings of both channels
    same = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(dither=dith), nz.Impairments(dither=dith), clock=clock)
    assert _corr(same.i.dither_v, same.q.dither_v) == pytest.approx(1.0, abs=1e-12)
    assert any("dither share the seed 5" in w for w in same.i.warnings) and any("dither share the seed 5" in w for w in same.q.warnings)


def test_iq_default_q_jitter_independent_clock_is_independent_common_clock_is_shared():
    """E7-R1. impairments_q=None with clock='independent' derives the Q jitter seed (|corr| < 5 / sqrt(n)); with clock='common' the jitter is the shared
    I clock (identical, by design). Explicit equal seeds under 'independent' are reported in warnings (they were only a string in records before)."""
    n = 4000
    t = np.arange(n) / FS
    xi = lambda tt: 0.8 * np.cos(2 * math.pi * 40.0 * tt)
    xq = lambda tt: 0.8 * np.sin(2 * math.pi * 40.0 * tt)
    jit = nz.JitterSpec("gaussian", 1e-4, seed=7)
    ind = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit), clock="independent")
    assert abs(_corr(ind.i.delta_s, ind.q.delta_s)) < 5.0 / math.sqrt(n)
    assert ind.q.records["jitter"]["seed"] == nz.derive_q_seed(7) and not any("identical / perfectly" in w for w in ind.i.warnings + ind.q.warnings)
    com = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit), clock="common")
    assert np.array_equal(com.i.delta_s, com.q.delta_s)
    same = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=jit), nz.Impairments(jitter=jit), clock="independent")
    assert _corr(same.i.delta_s, same.q.delta_s) == pytest.approx(1.0, abs=1e-12)
    assert any("identical / perfectly correlated" in w for w in same.i.warnings) and any("identical / perfectly correlated" in w for w in same.q.warnings)
    # a deterministic jitter is a parameter: copied to Q, and under 'independent' the coincidence is reported
    det = nz.JitterSpec("deterministic", delta_s=np.linspace(-1e-4, 1e-4, n))
    dd = nz.convert_iq(xi, xq, t, CFG, None, nz.Impairments(jitter=det), clock="independent")
    assert np.array_equal(dd.i.delta_s, dd.q.delta_s) and any("identical / perfectly correlated" in w for w in dd.q.warnings)


def test_dither_seed_must_differ_from_jitter_seed_or_it_is_reported():
    """E7-R2. gaussian jitter and a dither with the SAME seed are identical / correlated streams (default_rng(seed)): reported in warnings. Oracle: for
    gaussian jitter and gaussian dither of the same seed the standardized sequences are identical (corr = 1); distinct seeds: no warning."""
    n = 2000
    t = np.arange(n) / FS
    x = lambda tt: 0.5 * np.cos(2 * math.pi * 40.0 * tt)
    jit = nz.JitterSpec("gaussian", 1e-4, seed=7)
    bad = nz.convert(x, t, CFG, nz.Impairments(jitter=jit, dither=nz.DitherSpec("gaussian", 1.0, seed=7)))
    assert _corr(bad.delta_s, bad.dither_v) == pytest.approx(1.0, abs=1e-12)
    assert any("jitter and the dither of this channel share the seed 7" in w for w in bad.warnings)
    ok = nz.convert(x, t, CFG, nz.Impairments(jitter=jit, dither=nz.DitherSpec("gaussian", 1.0, seed=8)))
    assert abs(_corr(ok.delta_s, ok.dither_v)) < 5.0 / math.sqrt(n) and not any("share the seed" in w for w in ok.warnings)
    for k in ("jitter", "dither"):
        assert "DISTINCT seeds" in nz.HYPOTHESES[k] or "distinct seeds" in nz.HYPOTHESES[k]


def test_subtractive_dither_warns_that_level_is_not_codes_times_delta():
    """E7-R5. Subtractive dither: level_v = codes Delta - d (a different set of values than the Stage 7 invariant level_v = codes Delta): warning;
    non-subtractive dither keeps the invariant exactly (no warning)."""
    n = 1024
    t = np.arange(n) / FS
    x = lambda tt: 0.5 * np.cos(2 * math.pi * 40.0 * tt)
    sub = nz.convert(x, t, CFG, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, subtractive=True, seed=1)))
    assert not np.array_equal(sub.level_v, sub.codes * D) and np.unique(sub.level_v).size > np.unique(sub.codes).size
    assert any("subtractive dither" in w and "level_v" in w for w in sub.warnings)
    non = nz.convert(x, t, CFG, nz.Impairments(dither=nz.DitherSpec("tpdf", 1.0, seed=1)))
    assert np.array_equal(non.level_v, non.codes * D) and not any("subtractive" in w for w in non.warnings)


def test_iq_complex_input_is_refused_by_name():
    t = np.arange(64) / FS
    z = np.exp(2j * math.pi * 40.0 * t) * 0.5
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(z, t, CFG)
    assert e.value.parameter == "analog"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(lambda tt: 0.5 * np.exp(2j * math.pi * 40.0 * tt), t, CFG)
    assert e.value.parameter == "analog"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert_iq(sig, sig, t, CFG, None, None, None, clock="shared")
    assert e.value.parameter == "clock"


# ============================================================================================= result-object pattern
def walk_arrays(out):
    for name in ("t_nominal_s", "t_actual_s", "v_sampler_v", "v_input_v"):
        yield name, getattr(out, name)
    for name in ("delta_s", "dither_v"):
        if getattr(out, name) is not None:
            yield name, getattr(out, name)
    for name in ("codes", "level_v", "error_v", "saturated", "x_v", "t_s"):
        yield name, getattr(out, name)


def test_result_objects_follow_the_project_pattern():
    t = np.arange(300) / FS
    imp = nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-4, seed=1), dither=nz.DitherSpec("gaussian", 1.0, seed=2),
                         gain_offset=nz.GainOffsetSpec(0.01, 0.0), transfer=nz.transfer_random_dnl(CFG, 0.05, seed=3))
    out = nz.convert(sig, t, CFG, imp)
    for name, a in walk_arrays(out):
        assert isinstance(a, np.ndarray) and not a.flags.writeable, name
        with pytest.raises(ValueError):
            a[0] = a[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.label = "REAL"
    assert out.label == "SYNTHETIC" and "laboratory ADC UNKNOWN" in out.scope and "UNKNOWN" in out.validity_note
    assert "never a hardware property" in out.validity_note
    assert out.order == nz.ORDER and len(nz.ORDER) == 6
    for key in ("t_nominal_s", "t_actual_s", "delta_s", "level_v", "error_v", "codes", "dither_v", "gain_error", "offset_v", "dnl_lsb", "inl_lsb",
                "enob", "sinad_db", "transitions_v"):
        assert key in nz.UNITS, key
    for key in ("codes", "level_v", "error_v", "saturated", "enob", "sinad_db", "dnl_lsb", "inl_lsb", "gain_offset_fit", "sine_fit"):
        assert key in nz.KINDS, key
    assert nz.KINDS["jitter_snr_db_first_order"] == "model_prediction"
    for key in ("order", "jitter", "aperture", "gain_offset", "dither", "transitions", "dnl_inl", "saturation", "enob", "sine_fit"):
        assert key in nz.CONVENTIONS, key
    for key in ("jitter", "aperture", "gain_offset", "transfer", "dither", "enob"):
        assert key in nz.HYPOTHESES, key
    assert "after the gain" in nz.CONVENTIONS["gain_offset"] and "offset first" in nz.CONVENTIONS["gain_offset"]
    assert out.records["jitter"]["seed"] == 1 and out.records["dither"]["kind"] == "gaussian"
    assert out.records["transfer"]["notes"]["seed"] == 3 and out.analog_source == "callable"
    lin = nz.static_linearity(imp.transfer)
    for a in (lin.dnl_absolute_lsb, lin.inl_endpoint_lsb, lin.inl_bestfit_lsb, lin.transitions_v, lin.missing_codes):
        assert not a.flags.writeable
    assert lin.label == "SYNTHETIC"
    for obj in (nz.Impairments(), nz.JitterSpec(), nz.ApertureSpec(), nz.GainOffsetSpec(), nz.DitherSpec()):
        with pytest.raises(dataclasses.FrozenInstanceError):
            obj.x = 1


def test_spec_arrays_are_read_only_copies():
    delta = np.zeros(8)
    j = nz.JitterSpec("deterministic", delta_s=delta)
    delta[0] = 1.0                                          # the spec must not see later edits of the caller's array
    assert j.delta_s[0] == 0.0 and not j.delta_s.flags.writeable
    realized = j.realize(8)
    realized[1] = 5.0
    assert j.delta_s[1] == 0.0


# ================================================================================================ estimator discipline
def test_sine_fit_consumes_only_digitized_levels_and_nominal_instants():
    """The estimator signature has no slot for the jitter realization, the reference samples or the dither: the estimate is a function of
    (levels, nominal instants, frequency) only, and equals the estimate of the bare arrays."""
    params = set(inspect.signature(nz.fit_sine).parameters)
    assert params == {"levels_v", "t_s", "frequency_hz", "n_parameters"}
    f, _ = nz.coherent_frequency(FS, 2048, 97.0)
    t = np.arange(2048) / FS
    imp = nz.Impairments(jitter=nz.JitterSpec("gaussian", 1e-4, seed=1))
    out = nz.convert(lambda tt: 0.8 * np.cos(2 * math.pi * f * tt), t, CFG, imp)
    a = nz.fit_sine(out.level_v, out.t_s, frequency_hz=f)
    altered = nz.convert(lambda tt: 0.8 * np.cos(2 * math.pi * f * tt), t, CFG, imp)      # same digitized record, ground truth objects dropped
    b = nz.fit_sine(np.array(altered.level_v), np.array(altered.t_s), frequency_hz=f)
    assert a.sinad_db == b.sinad_db and a.amplitude_v == b.amplitude_v and a.phase_rad == b.phase_rad
    assert nz.fit_sine(out.level_v, t, frequency_hz=f).sinad_db == a.sinad_db            # nominal t_s, not t_actual_s


# ================================================================================================================ refusals
@pytest.mark.parametrize("t_bad,param", [
    (np.zeros((2, 3)), "t_s"), (np.array([]), "t_s"), (np.array([0.0, np.nan]), "t_s"), (np.array([True, False]), "t_s"),
    (np.array([0.0, 1j]), "t_s"), ("abc", "t_s")])
def test_invalid_instants_are_refused(t_bad, param):
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(sig, t_bad, CFG)
    assert e.value.parameter == param


def test_other_refusals_name_the_parameter():
    t = np.arange(16) / FS
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(sig, t, "adc")
    assert e.value.parameter == "config"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(sig, t, CFG, "none")
    assert e.value.parameter == "impairments"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(np.zeros(15), t, CFG)                                      # array of the wrong length
    assert e.value.parameter == "analog"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(lambda tt: np.zeros(3), t, CFG)                            # callable returning the wrong shape
    assert e.value.parameter == "analog"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(np.full(16, np.inf), t, CFG)
    assert e.value.parameter == "analog"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.Impairments(jitter="none")
    assert e.value.parameter == "impairments.jitter"
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.Impairments(aperture=None)
    assert e.value.parameter == "impairments.aperture"
    # overflow of the quantizer input through the gain: refused, not clipped silently into NaN codes
    with pytest.raises(nz.ADCNonidealRefusal) as e:
        nz.convert(np.full(16, 1e308), t, CFG, nz.Impairments(gain_offset=nz.GainOffsetSpec(10.0, 0.0)))
    assert e.value.parameter == "analog"
    assert issubclass(nz.ADCNonidealRefusal, ValueError)


def test_warnings_for_saturation_and_nothing_else_when_clean():
    t = np.arange(400) / FS
    clean = nz.convert(sig, t, CFG)
    assert clean.warnings == ()
    hot = nz.convert(lambda tt: 3.0 * sig(tt), t, CFG)
    assert hot.n_saturated > 0 and any("saturated" in w for w in hot.warnings)

