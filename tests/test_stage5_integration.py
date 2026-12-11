"""Increment 5.6: Stage 5 integration, stage5.simulate (record docs/reviews/5.6_stage5_integration_validation.md).

PRE-REGISTERED (committed before fmcwsim/stage5.py exists). S1-S28 map one to one to the predictions P1-P28 of the
record, section 5. Oracles: the ACCEPTED blocks called separately with the same arguments (mixer_leakage,
mixer_delay, mixer, iq, mixer_noise, stage4) and, for S19, the closed form (3.6) of record 5.5 with the Stage 4 noise
power. stage5.py contains no science, so every check is a composition identity, a pass-through, a refusal or a label.
Every parameter is an EXAMPLE / ASSUMED educational value; every number is SYNTHETIC.
"""
import dataclasses
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

import test_nb_b3_receive_antenna as R41
import test_nb_b3_rx_noise as T43
import test_stage4_integration as T44
import test_stage5_leakage as TL
import test_stage5_mixer as T51
import test_stage5_noise as TN
from fmcwsim import iq
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import mixer_noise as mn
from fmcwsim import rx_chain as rc
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "762dfd2"                                   # 5.5 resolution commit (record 5.6 section 0)
TS, MULT, CONV, IMB, IDEAL = TL.TS, TL.MULT, TL.CONV, TL.IMB, TL.IDEAL
CONVR = dataclasses.replace(CONV, sum_to_difference_ratio=0.37)
DC, LP, FP, LC = md.DelayConfig, ml.LeakagePath, ml.FeedthroughPath, ml.LeakageConfig
SAW_S, TRI_S, CW_S, SFCW_S = TL.SAW_S, TL.TRI_S, TL.CW_S, TL.SFCW_S
R_M = TN.R_RF                                           # 200 ohm: EX_CHAIN output impedance (mixer RF port)
LEAK = LC((LP("tx_rx_coupling", 0.02, 0.4, 0.4e-3, "c1"), LP("lo_self_mixing", 0.01, -1.1, 0.0, "self")))
LEAK_FT = LC(LEAK.paths, (FP("rf", 0.01, 0.3, "ft_rf"),))
DELAYS = DC(0.25e-3, 0.1e-3)
SCENES = [(SAW_S, "vco", [TS(0.8), TS(1.3, 0.2, -0.6)]), (TRI_S, "vco", [TS(0.9, 0.3)]), (CW_S, None, [TS(1.0)]),
          (SFCW_S, "coherent", [TS(0.8), TS(1.2, 0.0, -0.5)])]
BANDS = [(0.0, 100.0), (150.0, 450.0), (1500.0, 2500.0)]
FREQS = [-2000.0, -150.0, 0.0, 120.0, 1990.0]
# AMENDED after the first run (record 5.6 section 10.1): the real-mixer PSD of 5.5 is one-sided and refuses f < 0
# (accepted behaviour), so the pre-registered fixture FREQS was invalid input for the real channel. S3 and S9 now use
# the non-negative points for the real mixer; S3b checks that the refusal propagates through stage5. No check removed,
# no tolerance changed.
FREQS_REAL = [f for f in FREQS if f >= 0.0]


def _freqs(iqc):
    return FREQS if iqc is not None else FREQS_REAL


# ============================================================================ helpers (independent of stage5.py)
def _grid(w, n=41):
    T = w.T_rep if math.isfinite(w.T_rep) else 0.0125
    return np.linspace(2 * T + 1e-5, 3 * T - 1e-5, n)


def _scfg(w, specs, pm=None, chain=None):
    cfg = TL._cfg(w, specs, pm=pm)
    return cfg if chain is None else dataclasses.replace(cfg, chain=chain)


def _spec(N0=1e-18, fa=800.0, fb=1200.0, r=R_M):
    return mn.RFNoiseSpectrum(density_w_hz=N0, f_low_hz=fa, f_high_hz=fb, impedance_ohm=r)


def _nz(sp=None, e2=0.0, fadd=None, **kw):
    return mn.MixerNoiseConfig(rf_noise=sp, additive_density_v2_hz=e2, additive_band_hz=fadd, **kw)


NOISE = _nz(_spec(), 2e-17, 3000.0)


def _same(a, b, path="", skip=("provenance",)):
    """Recursive NaN-aware equality of two block results (dataclasses, arrays, mappings, scalars)."""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a) is type(b), path
        for f in dataclasses.fields(a):
            if f.name not in skip:
                _same(getattr(a, f.name), getattr(b, f.name), f"{path}.{f.name}", skip)
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype, path
        if a.dtype.kind in "fc":
            assert np.array_equal(a, b, equal_nan=True), path
        else:
            assert np.array_equal(a, b), path
    elif isinstance(a, float) and math.isnan(a):
        assert isinstance(b, float) and math.isnan(b), path
    elif isinstance(a, complex) and (math.isnan(a.real) or math.isnan(a.imag)):
        assert isinstance(b, complex) and np.array_equal(np.array([a]), np.array([b]), equal_nan=True), path
    elif hasattr(a, "keys") and hasattr(a, "items"):
        assert dict(a).keys() == dict(b).keys(), path
        for k in a:
            _same(a[k], b[k], f"{path}[{k}]", skip)
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", skip)
    else:
        assert a == b, path


def _run(cfg, t, **kw):
    return s5.simulate(cfg, np.asarray(t, dtype=float), **kw)


def _blocks(c5, t, exclude_uncertain=True, total_output_strict=True):
    """Separately composed accepted blocks (the record section 2 recipe, written here)."""
    kw = dict(exclude_uncertain=exclude_uncertain, total_output_strict=total_output_strict)
    if c5.iq is None:
        sig = ml.mix_real_leakage(c5.stage4, t, c5.mixer, c5.delays, c5.leakage, **kw)
    else:
        sig = ml.mix_iq_leakage(c5.stage4, t, c5.mixer, c5.iq, c5.delays, c5.leakage, **kw)
    return sig


def _noise_block(c5, r4, noise_cfg):
    w = c5.stage4.stage3.waveform
    if c5.iq is None:
        return mn.mixer_noise_real(c5.mixer, w, r4.output_impedance_ohm, noise_cfg, c5.noise_frequencies_hz,
                                   c5.noise_bands_hz)
    return mn.mixer_noise_iq(c5.mixer, c5.iq, w, r4.output_impedance_ohm, noise_cfg, c5.noise_frequencies_hz,
                             c5.noise_bands_hz)


def _c5(stage4, mixer=MULT, **kw):
    return s5.Stage5Config(stage4, mixer, **kw)


# ============================================================================ S1 real composition (P1)
@pytest.mark.parametrize("w,pm,specs", SCENES)
def test_s1_real_composition_is_bitwise(w, pm, specs):
    t = _grid(w)
    c5 = _c5(_scfg(w, specs, pm), delays=DELAYS, leakage=LEAK)
    r = _run(c5, t)
    _same(r.signal, _blocks(c5, t))
    assert r.architecture == "real"


# ============================================================================ S2 I/Q composition (P2)
@pytest.mark.parametrize("w,pm,specs", SCENES)
@pytest.mark.parametrize("iqc", [IDEAL, IMB])
def test_s2_iq_composition_is_bitwise(w, pm, specs, iqc):
    t = _grid(w)
    pq = LP("lo_self_mixing", 0.01, 0.6, 0.0, "selfq", lo_port="q")
    c5 = _c5(_scfg(w, specs, pm), iq=iqc, delays=DELAYS, leakage=LC(LEAK.paths + (pq,)))
    r = _run(c5, t)
    _same(r.signal, _blocks(c5, t))
    assert r.architecture == "iq"


# ============================================================================ S3 noise composition (P3)
@pytest.mark.parametrize("iqc", [None, IMB])
@pytest.mark.parametrize("mixer", [MULT, CONVR])
def test_s3_noise_composition_is_bitwise(iqc, mixer):
    t = _grid(CW_S, 11)
    c5 = _c5(_scfg(CW_S, [TS(1.0)]), mixer, iq=iqc, noise=NOISE, noise_frequencies_hz=_freqs(iqc),
             noise_bands_hz=BANDS)
    r = _run(c5, t)
    assert r.rf_noise is NOISE.rf_noise
    _same(r.noise, _noise_block(c5, r.stage4, NOISE))


def test_s3b_real_mixer_refuses_negative_psd_points_through_stage5():
    """Added with the section 10.1 amendment: the 5.5 refusal propagates unchanged."""
    c5 = _c5(_scfg(CW_S, [TS(1.0)]), noise=NOISE, noise_frequencies_hz=FREQS)
    with pytest.raises(ValueError, match="f >= 0"):
        _run(c5, _grid(CW_S, 3))


# ============================================================================ S4 bridge composition (P4)
def test_s4_bridge_is_the_accepted_bridge_and_time_independent():
    cfg = T44._cfg4()
    t = np.array([0.0031, 0.0123])
    c5 = _c5(cfg, noise_from_stage4=True, noise_bands_hz=[(0.0, 1e6)])
    r = _run(c5, t)
    for tt in (t, np.array([1.7]), np.asarray(r.rf_instant_s)):
        sp = mn.rf_noise_from_stage4(s4.simulate(cfg, tt))
        _same(r.rf_noise, sp)
    assert r.rf_noise.source == mn.BRIDGE_SOURCE
    _same(r.noise, _noise_block(c5, r.stage4, mn.MixerNoiseConfig(rf_noise=r.rf_noise)))


# ============================================================================ S5 top-level fields are block fields (P5)
def test_s5_top_level_fields_are_the_block_objects():
    t = _grid(SAW_S)
    r = _run(_c5(_scfg(SAW_S, [TS(0.8)], "vco"), delays=DELAYS, leakage=LEAK, noise=NOISE), t)
    s = r.signal
    for f in ("total_v", "total_error_bound_v", "difference_v", "difference_error_bound_v", "uncertain",
              "domain_defined_all", "out_of_domain_any", "t_s"):
        assert getattr(r, f) is getattr(s, f), f
    assert r.total_output_evaluated == s.total_output_evaluated and r.total_output_note == s.total_output_note
    assert r.rf_instant_s is s.targets.rf_instant_s
    assert r.noise_converted_evaluated == r.noise.converted_evaluated
    assert r.noise_converted_reason == r.noise.converted_reason
    assert r.if_impedance_ohm == s.targets.if_impedance_ohm and r.rf_impedance_ohm == s.targets.rf_impedance_ohm
    q = _run(_c5(_scfg(SAW_S, [TS(0.8)], "vco"), iq=IMB, delays=DELAYS), t)
    for f in ("i_total_v", "q_total_v", "i_total_error_bound_v", "q_total_error_bound_v", "complex_difference_v"):
        assert getattr(q, f) is getattr(q.signal, f), f


# ============================================================================ S6 limiting case 5.1 (P6)
@pytest.mark.parametrize("w,pm,specs", SCENES)
def test_s6_defaults_reduce_to_the_ideal_real_mixer(w, pm, specs):
    t = np.array([0.0031, 0.0123, 1.2345, 0.0])
    cfg = _scfg(w, specs, pm)
    r = _run(_c5(cfg), t)
    r51 = mx.mix_real(s4.simulate(cfg, t), MULT)
    for f in TL.T53.FIELDS_51:
        assert np.array_equal(getattr(r.signal.targets, f), getattr(r51, f), equal_nan=True), f
    assert np.array_equal(r.total_v, r51.total_v, equal_nan=True)
    assert np.array_equal(r.difference_v, r51.difference_v, equal_nan=True)
    e, e51 = r.difference_error_bound_v, r51.difference_error_bound_v
    ok = np.isfinite(e51)
    assert np.array_equal(np.isnan(e), np.isnan(e51)) and np.all(e[ok] >= e51[ok])
    assert r.noise is None and r.signal.leakage_difference_v.shape == (0, len(t))


# ============================================================================ S7 limiting case 5.2 (P7)
@pytest.mark.parametrize("w,pm,specs", SCENES)
@pytest.mark.parametrize("iqc", [IDEAL, IMB])
def test_s7_defaults_reduce_to_the_quadrature_mixer(w, pm, specs, iqc):
    t = np.array([0.0031, 0.0123, 1.2345, 0.0])
    cfg = _scfg(w, specs, pm)
    q = _run(_c5(cfg, iq=iqc), t)
    q52 = iq.mix_iq(s4.simulate(cfg, t), MULT, iqc)
    for f in TL.T53.FIELDS_52:
        assert np.array_equal(getattr(q.signal.targets, f), getattr(q52, f), equal_nan=True), f
    for f in ("i_total_v", "q_total_v", "complex_difference_v"):
        assert np.array_equal(getattr(q, f), getattr(q52, f), equal_nan=True), f


# ============================================================================ S8 Stage 4 at the antenna-port instants (P8)
def test_s8_stage4_is_the_one_the_mixer_used():
    t = _grid(SAW_S)
    cfg = _scfg(SAW_S, [TS(0.8, 0.3)], "vco")
    r = _run(_c5(cfg, delays=DELAYS), t)
    assert r.stage4 is r.signal.targets.stage4
    assert np.array_equal(r.stage4.t_s, r.rf_instant_s)
    assert np.array_equal(r.rf_instant_s, md.mix_real_delayed(cfg, t, MULT, DELAYS).rf_instant_s)
    assert not np.array_equal(r.stage4.t_s, s4.simulate(cfg, t).t_s)              # tau_rx > 0: u != t
    assert np.all(np.abs(r.rf_instant_s - (t - DELAYS.rx_delay_s)) <= 4 * np.spacing(np.abs(t)))


# ============================================================================ S9 all families, everything on (P9)
@pytest.mark.parametrize("w,pm,specs", SCENES)
@pytest.mark.parametrize("iqc", [None, IMB])
def test_s9_every_waveform_with_every_block(w, pm, specs, iqc):
    t = _grid(w, 31)
    c5 = _c5(_scfg(w, specs, pm), CONVR, iq=iqc, delays=DELAYS, leakage=LEAK_FT,
             noise=dataclasses.replace(NOISE, rf_feedthrough_present=True), noise_frequencies_hz=_freqs(iqc),
             noise_bands_hz=BANDS)
    r = _run(c5, t)
    _same(r.signal, _blocks(c5, t))
    _same(r.noise, _noise_block(c5, r.stage4, c5.noise))
    assert r.label == "SYNTHETIC"


# ============================================================================ S10 flags passed through (P10)
def test_s10_flags_are_passed_through():
    # total_output_strict: multiplier on a SAW scene, the strict total is not evaluated (premise checked)
    t = np.array([SAW_S.T_rep + 2e-3, 0.0031] + list(np.linspace(0, 3 * SAW_S.T_rep, 7)))
    cfg = _scfg(SAW_S, [TS(1.0, 0.3)], "vco")
    c5 = _c5(cfg, delays=DC(0.0, 0.1e-3))
    a, b = _run(c5, t), _run(c5, t, total_output_strict=False)
    assert a.total_output_evaluated is False and b.total_output_evaluated is True          # premise
    _same(a.signal, _blocks(c5, t))
    _same(b.signal, _blocks(c5, t, total_output_strict=False))
    # exclude_uncertain: Stage 3 echo-snap instants (accepted 4.1 helper); Stage 4 phasors differ, premise checked
    spec = TS(10.0)
    tu = R41._uncertain_instants(T51.SAW, spec, 20)
    c6 = _c5(T51._cfg(T51.SAW, [spec]))
    d, k = _run(c6, tu), _run(c6, tu, exclude_uncertain=False)
    pd = np.asarray(d.stage4.chain_result.output_voltage_phasor_v)
    pk = np.asarray(k.stage4.chain_result.output_voltage_phasor_v)
    u = np.asarray(k.stage4.uncertain)
    assert np.any(u) and np.all(np.isnan(pd[u])) and np.any(np.isfinite(pk[u]))             # premise
    _same(d.signal, _blocks(c6, tu))
    _same(k.signal, _blocks(c6, tu, exclude_uncertain=False))


# ============================================================================ S11 masks pass through (P11)
def test_s11_masked_instants_stay_masked():
    spec = TS(10.0)
    tu = np.concatenate([R41._uncertain_instants(T51.SAW, spec, 20), [0.0031, 0.0123]])
    r = _run(_c5(T51._cfg(T51.SAW, [spec]), iq=None), tu)
    u = np.asarray(r.uncertain)
    assert np.any(u) and np.any(~u)
    assert np.all(np.isnan(r.difference_v[u])) and np.all(np.isfinite(r.difference_v[~u]))
    assert not np.any(r.domain_defined_all[u])
    assert np.array_equal(u, np.asarray(r.signal.uncertain))


# ============================================================================ S12 architecture (P12)
def test_s12_architecture_and_not_applicable_fields():
    t = _grid(CW_S, 5)
    r = _run(_c5(_scfg(CW_S, [TS(1.0)])), t)
    q = _run(_c5(_scfg(CW_S, [TS(1.0)]), iq=IDEAL), t)
    assert r.architecture == "real" and q.architecture == "iq"
    assert isinstance(r.signal, ml.LeakageMixerResult) and isinstance(q.signal, ml.LeakageIQResult)
    for f in ("i_total_v", "q_total_v", "i_total_error_bound_v", "q_total_error_bound_v", "complex_difference_v"):
        assert getattr(r, f) is None, f
    for f in ("total_v", "total_error_bound_v", "difference_v", "difference_error_bound_v"):
        assert getattr(q, f) is None, f


# ============================================================================ S13 5.4 refusal propagates (P13)
def test_s13_q_port_leakage_needs_the_quadrature_mixer():
    pq = LP("lo_self_mixing", 0.01, 0.6, 0.0, "selfq", lo_port="q")
    with pytest.raises(ValueError, match="mix_iq_leakage|q"):
        _run(_c5(_scfg(CW_S, [TS(1.0)]), leakage=LC((pq,))), _grid(CW_S, 5))


# ============================================================================ S14 rule C2 (P14)
@pytest.mark.parametrize("iqc", [None, IMB])
def test_s14_rf_feedthrough_needs_the_noise_flag(iqc):
    t = _grid(CW_S, 5)
    cfg = _scfg(CW_S, [TS(1.0)])
    with pytest.raises(ValueError, match="feedthrough"):
        _run(_c5(cfg, iq=iqc, leakage=LEAK_FT, noise=NOISE), t)
    nf = dataclasses.replace(NOISE, rf_feedthrough_present=True)
    bands = [(0.0, 100.0), (700.0, 900.0)]                  # the second overlaps the RF noise band [800, 1200] Hz
    r = _run(_c5(cfg, iq=iqc, leakage=LEAK_FT, noise=nf, noise_bands_hz=bands), t)
    assert list(r.noise.band_defined) == [True, False]
    # without rf feedthrough, or without a noise block, nothing is refused
    _run(_c5(cfg, iq=iqc, leakage=LEAK, noise=NOISE), t)
    _run(_c5(cfg, iq=iqc, leakage=LEAK_FT), t)
    # an LO-only feedthrough path does not need the flag (multiplier: A_LO defined)
    _run(_c5(cfg, iq=iqc, leakage=LC((), (FP("lo", 0.01, 0.2, "ft_lo"),)), noise=NOISE), t)


# ============================================================================ S15 rules C1, C3-C6 (P15)
def test_s15_refusals():
    t = np.array([0.0031])
    cfg = T44._cfg4()
    with pytest.raises(ValueError, match="rf_noise|two|spectr"):                       # C1
        _run(_c5(cfg, noise=_nz(_spec(r=R_M)), noise_from_stage4=True), t)
    with pytest.raises(ValueError, match="noise_passband_center_hz|centre|center"):     # C6
        _run(_c5(cfg, noise=NOISE, noise_passband_center_hz=2.4e9), t)
    with pytest.raises(ValueError, match="noise"):                                      # C3: no Stage 4 noise
        _run(_c5(T44._cfg4(noise=None), noise_from_stage4=True), t)
    with pytest.raises(ValueError, match="match"):                                      # C3: q_m != 1
        _run(_c5(T44._cfg4(ant=T44._ant(10.0, mismatch=0.5)), noise_from_stage4=True), t)
    with pytest.raises(ValueError):                                                     # C3: B_n = 0
        _run(_c5(T44._cfg4(noise=T43._noise(B=0.0, fc=None)), noise_from_stage4=True,
                 noise_passband_center_hz=2.4e9), t)
    with pytest.raises(ValueError):                                                     # C3: other centre
        _run(_c5(cfg, noise_from_stage4=True, noise_passband_center_hz=2.3e9), t)
    nc = T44._cfg4(noise=dataclasses.replace(cfg.noise, passband_center_hz=None))
    r = _run(_c5(nc, noise_from_stage4=True, noise_passband_center_hz=2.4e9), t)       # centre passed to the bridge
    _same(r.rf_noise, mn.rf_noise_from_stage4(s4.simulate(nc, t), passband_center_hz=2.4e9))
    with pytest.raises(ValueError, match="double"):                                     # C4
        _run(_c5(cfg, noise=_nz(stage4_includes_mixer_noise=True), noise_from_stage4=True), t)
    with pytest.raises(ValueError, match="impedance"):                                  # C5
        _run(_c5(_scfg(CW_S, [TS(1.0)]), noise=_nz(_spec(r=50.0))), _grid(CW_S, 3))


# ============================================================================ S16 bridge with and without a noise config (P16)
def test_s16_bridge_keeps_declared_additive_noise():
    t = np.array([0.0031])
    cfg = T44._cfg4()
    sp = mn.rf_noise_from_stage4(s4.simulate(cfg, t))
    r0 = _run(_c5(cfg, noise_from_stage4=True, noise_bands_hz=[(0.0, 1e6)]), t)
    _same(r0.noise, _noise_block(r0.config, r0.stage4, mn.MixerNoiseConfig(rf_noise=sp)))
    add = _nz(None, 3e-17, 2e6, additive_iq_correlation=0.0)
    r1 = _run(_c5(cfg, noise=add, noise_from_stage4=True, noise_bands_hz=[(0.0, 1e6)]), t)
    _same(r1.noise, _noise_block(r1.config, r1.stage4, dataclasses.replace(add, rf_noise=sp)))
    assert r1.noise.band_additive_variance_v2[0] > 0.0
    assert r1.noise.band_variance_v2[0] > r0.noise.band_variance_v2[0]


# ============================================================================ S17 impedance (P17)
def test_s17_rf_impedance_is_the_stage4_output_impedance():
    t = _grid(CW_S, 5)
    r = _run(_c5(_scfg(CW_S, [TS(1.0)]), noise=NOISE), t)
    assert r.noise.rf_impedance_ohm == r.stage4.output_impedance_ohm == R_M == r.rf_impedance_ohm
    assert r.stage4.reference_impedance_ohm != r.stage4.output_impedance_ohm               # premise: R_ref != R_M
    # a chain whose output impedance differs: the declared spectrum must follow R_M
    cfg50 = _scfg(CW_S, [TS(1.0)], chain=rc.ReceiverChainConfig())
    with pytest.raises(ValueError, match="impedance"):
        _run(_c5(cfg50, noise=NOISE), t)
    r50 = _run(_c5(cfg50, noise=_nz(_spec(r=cfg50.chain.reference_impedance_ohm))), t)
    assert r50.noise.rf_impedance_ohm == r50.stage4.output_impedance_ohm


# ============================================================================ S18 swept LO (P18)
@pytest.mark.parametrize("w,pm,specs", [s for s in SCENES if s[0] is not CW_S])
def test_s18_swept_lo_converted_noise_not_evaluated(w, pm, specs):
    r = _run(_c5(_scfg(w, specs, pm), noise=NOISE, noise_bands_hz=[(0.0, 2000.0)]), _grid(w, 5))
    assert r.noise_converted_evaluated is False and "NOT EVALUATED" in r.noise_converted_reason
    assert np.all(np.isnan(r.noise.band_converted_variance_v2))
    assert np.all(np.isfinite(r.noise.band_additive_variance_v2))
    assert r.domain_evaluated["converted_noise"] is False


# ============================================================================ S19 cross-increment power identity (P19)
@pytest.mark.parametrize("mixer", [MULT, CONVR])
def test_s19_converted_noise_power_equals_conversion_gain_times_stage4_noise(mixer):
    t = np.array([0.0031])
    cfg = T44._cfg4()
    f0 = cfg.stage3.waveform.f0
    B, fc = cfg.noise.noise_bandwidth_hz, cfg.noise.passband_center_hz
    r = _run(_c5(cfg, mixer, noise_from_stage4=True, noise_bands_hz=[(0.0, f0 + fc + B)]), t)
    R_RF, R_IF = r.stage4.output_impedance_ohm, mixer.if_impedance_ohm
    if mixer.model == "multiplier":
        g = mixer.k_m_per_v * mixer.lo_amplitude_v / 2.0
        Gc, rho = g * g * R_RF / R_IF, 1.0
    else:
        Gc, rho = 10.0 ** (mixer.conversion_gain_db / 10.0), mixer.sum_to_difference_ratio
    N_out = r.stage4.output_noise_power_w
    expected = (1.0 + rho * rho) * Gc * N_out
    assert math.isclose(r.noise.band_power_w[0], expected, rel_tol=1e-12)
    assert math.isclose(r.noise.band_variance_v2[0] / R_IF, expected, rel_tol=1e-12)


# ============================================================================ S20 one mixer for signal and noise (P20)
def test_s20_signal_and_noise_use_the_same_mixer():
    t = _grid(CW_S, 5)
    r = _run(_c5(_scfg(CW_S, [TS(1.0)]), CONVR, noise=NOISE), t)
    assert r.noise.voltage_conversion == r.signal.targets.voltage_conversion
    assert r.noise.sum_to_difference_ratio == r.signal.targets.sum_to_difference_ratio
    q = _run(_c5(_scfg(CW_S, [TS(1.0)]), CONVR, iq=IMB, noise=NOISE), t)
    assert q.noise.a == q.signal.targets.coefficient_a and q.noise.b == q.signal.targets.coefficient_b
    assert q.noise.voltage_conversion == q.signal.targets.voltage_conversion
    assert isinstance(q.noise, mn.IQNoiseResult) and isinstance(r.noise, mn.RealNoiseResult)


# ============================================================================ S21 no noise block (P21)
def test_s21_without_noise():
    r = _run(_c5(_scfg(CW_S, [TS(1.0)]), leakage=LEAK), _grid(CW_S, 5))
    assert r.noise is None and r.rf_noise is None
    assert r.noise_converted_evaluated is None and r.noise_converted_reason is None
    assert r.domain_evaluated["converted_noise"] is False
    for k, v in r.signal.domain_evaluated.items():
        assert r.domain_evaluated[k] == v, k


# ============================================================================ S22 no SNR, no combination (P22)
def test_s22_no_snr_and_no_signal_noise_combination():
    r = _run(_c5(_scfg(CW_S, [TS(1.0)]), noise=NOISE), _grid(CW_S, 5))
    names = [f.name for f in dataclasses.fields(r)]
    assert not any("snr" in n.lower() for n in names)
    assert "NOT combined" in r.scope and "no IF SNR" in r.scope
    assert "NOT combined" in r.reference_planes["IF_PORT"]


# ============================================================================ S23 metadata (P23)
def test_s23_labels_units_planes_read_only():
    r = _run(_c5(_scfg(SAW_S, [TS(0.8)], "vco"), iq=IMB, delays=DELAYS, leakage=LEAK, noise=NOISE), _grid(SAW_S, 5))
    assert r.label == "SYNTHETIC"
    for f in dataclasses.fields(r):
        if isinstance(getattr(r, f.name), np.ndarray):
            assert f.name in r.units, f.name
    for k in ("total_v", "i_total_v", "q_total_v", "complex_difference_v", "t_s", "rf_instant_s"):
        assert k in r.units, k
    assert "R_IF" in r.reference_planes["IF_PORT"]
    for k in ml.REFERENCE_PLANES:
        assert r.reference_planes[k] == ml.REFERENCE_PLANES[k], k
    for k in mn.REFERENCE_PLANES:
        assert r.reference_planes["noise_" + k] == mn.REFERENCE_PLANES[k], k
    for m in (r.units, r.kinds, r.conventions, r.reference_planes, r.provenance, r.domain_evaluated):
        with pytest.raises(TypeError):
            m["x"] = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.label = "MEASURED"


# ============================================================================ S24 determinism (P24)
def test_s24_two_calls_are_bitwise_equal():
    c5 = _c5(_scfg(SFCW_S, [TS(0.8), TS(1.2, 0.0, -0.5)], "coherent"), CONVR, iq=IMB, delays=DELAYS, leakage=LEAK,
             noise=NOISE, noise_frequencies_hz=FREQS, noise_bands_hz=BANDS)
    t = _grid(SFCW_S)
    _same(_run(c5, t), _run(c5, t))


# ============================================================================ S25 frozen code (P25)
def test_s25_accepted_modules_unchanged():
    files = [f"fmcwsim/{m}.py" for m in (
        "__init__", "waveform", "transmitter", "antenna", "tx_chain", "target", "radar_equation", "moving_target",
        "multi_target", "moving_scene", "stage3", "receiver", "rx_chain", "rx_noise", "stage4", "provenance",
        "mixer", "iq", "mixer_delay", "mixer_leakage", "mixer_noise")]
    p = subprocess.run(["git", "diff", "--quiet", BASELINE, "--"] + files, cwd=ROOT, capture_output=True)
    assert p.returncode == 0, p.stderr


# ============================================================================ S26 type checks (P26)
def test_s26_type_checks():
    cfg = _scfg(CW_S, [TS(1.0)])
    for kw in (dict(iq=MULT), dict(delays=LEAK), dict(leakage=DELAYS), dict(noise=_spec()), dict(noise_from_stage4=1)):
        with pytest.raises(TypeError):
            s5.Stage5Config(cfg, MULT, **kw)
    with pytest.raises(TypeError):
        s5.Stage5Config(cfg.stage3, MULT)
    with pytest.raises(TypeError):
        s5.Stage5Config(cfg, IDEAL)
    with pytest.raises(TypeError):
        s5.simulate(cfg, _grid(CW_S, 3))
    c5 = s5.Stage5Config(cfg, MULT)
    assert c5.delays == DC() and c5.leakage == LC()            # None -> the accepted defaults


# ============================================================================ S27 zero targets (P27)
@pytest.mark.parametrize("iqc", [None, IMB])
def test_s27_zero_targets(iqc):
    t = _grid(SAW_S)
    cfg = _scfg(SAW_S, [], "vco")
    r = _run(_c5(cfg, iq=iqc, delays=DELAYS, leakage=LEAK), t)
    _same(r.signal, _blocks(r.config, t))
    r0 = _run(_c5(cfg, iq=iqc), t)
    d = r0.difference_v if iqc is None else r0.complex_difference_v
    ok = ~np.asarray(r0.uncertain)
    if iqc is None:
        assert np.all(d[ok] == 0.0)
    else:
        assert np.all(d[ok] == r0.signal.dc_component_v)


# ============================================================================ S28 I/Q decomposition (P28)
def test_s28_iq_decomposition_is_the_block_one():
    t = _grid(SAW_S)
    q = _run(_c5(_scfg(SAW_S, [TS(0.8), TS(1.3, 0.2, -0.6)], "vco"), iq=IMB, delays=DELAYS, leakage=LEAK), t)
    s = q.signal
    assert q.complex_difference_v is s.complex_difference_v
    ok = np.isfinite(s.complex_difference_v)
    lhs = s.complex_difference_v[ok]
    rhs = (s.desired_component_v + s.image_component_v + s.dc_component_v)[ok]
    assert np.allclose(lhs, rhs, rtol=0.0, atol=64 * np.finfo(float).eps * np.max(np.abs(lhs)))
