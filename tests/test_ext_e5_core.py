"""E5 -- construction, every refusal path (named parameter), the seam, the genuine Stage 4 result, the Doppler descriptor
repair, the ground-truth separation and the signal-only view. SYNTHETIC.

Oracles: the accepted stage4.simulate / motion_scene.receive (composition identity, bitwise), the accepted mixer.mix_real /
iq.mix_iq (limiting cases), the E3b ground truth (Doppler of the oscillating rows), and the library `threading` for the lock.
No tolerance is used in this file except where stated (bitwise equality of identical arithmetic).
"""
import dataclasses
import math
import threading

import numpy as np
import pytest

import test_ext_e5_common as C
from fmcwsim import ext_mixer as em
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import mixer_noise as mn
from fmcwsim import motion_scene as ms
from fmcwsim import motion_target as mt
from fmcwsim import receiver as rx
from fmcwsim import rx_noise_time as rtn
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import waveform as wf


def refuses(parameter, fn, exc=em.ExtMixerRefusal):
    with pytest.raises(exc) as e:
        fn()
    assert e.value.parameter == parameter, (e.value.parameter, str(e.value))
    return e.value


T_OSC = np.array([0.0031, 0.0123, 0.0231, 0.5])


# --------------------------------------------------------------------------------------------- refusals: config
def test_types_are_checked():
    cfg = C.cfgx(C.CW, C.OSC_SPECS)
    for bad in (dict(scene="x"), dict(antenna="x"), dict(mixer="x")):
        kw = dict(scene=cfg.scene, antenna=cfg.antenna, mixer=cfg.mixer)
        kw.update(bad)
        with pytest.raises(TypeError):
            em.ExtendedMixerConfig(**kw)
    for k, v in (("chain", "x"), ("stage4_noise", "x"), ("iq", "x"), ("delays", "x"), ("leakage", "x"), ("noise", "x")):
        with pytest.raises(TypeError):
            em.ExtendedMixerConfig(cfg.scene, cfg.antenna, cfg.mixer, **{k: v})
    with pytest.raises(TypeError):
        em.simulate("cfg", T_OSC)
    with pytest.raises(TypeError):
        em.build_stage4("scene", T_OSC, C.rx_ant())
    with pytest.raises(TypeError):
        em.mix_stage4("r4", C.MIX_CG)
    r4 = em.build_stage4(cfg.scene, T_OSC, C.rx_ant())
    with pytest.raises(TypeError):
        em.mix_stage4(r4, "mixer")
    with pytest.raises(TypeError):
        em.mix_stage4(r4, C.MIX_CG, "iq")
    with pytest.raises(TypeError):
        em.NoiseInsertion("rf", 1, stage4_budget="yes")


def test_output_and_leakage_refusals():
    refuses("output", lambda: C.cfgx(C.CW, C.OSC_SPECS, output="both"))
    lo_feed = ml.LeakageConfig(feedthrough=(ml.FeedthroughPath("lo", 0.1),))
    refuses("leakage", lambda: C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_CG, leakage=lo_feed))        # conversion-gain: no A_LO
    c = C.cfgx(C.CW, C.OSC_SPECS, mixer=C.MIX_MULT, leakage=lo_feed)                              # multiplier: accepted
    assert c.leakage is lo_feed
    q_port = ml.LeakageConfig((ml.LeakagePath("lo_self_mixing", 1e-3, 0.1, 1e-9, lo_port="q"),))
    refuses("leakage", lambda: C.cfgx(C.CW, C.OSC_SPECS, leakage=q_port))                          # real mixer has no Q port
    assert C.cfgx(C.CW, C.OSC_SPECS, leakage=q_port, iq=C.IQ_IDEAL).leakage is q_port


def test_noise_insertion_refusals():
    ni = em.NoiseInsertion
    refuses("mode", lambda: ni("baseband", 1, stage4_budget=True))
    for bad in (True, -1, 2 ** 128, 1.5, "7"):
        refuses("seed", lambda: ni("rf", bad, stage4_budget=True))
    refuses("stage4_passband_center_hz", lambda: ni("rf", 1, additive_density_v2_hz=1e-14, additive_band_hz=100.0,
                                                    stage4_passband_center_hz=2.4e9))
    refuses("f_ref_hz", lambda: ni("rf", 1, stage4_budget=True, f_ref_hz=2.4e9))
    refuses("f_ref_hz", lambda: ni("envelope", 1, stage4_budget=True, f_ref_hz=-1.0))
    refuses("f_ref_hz", lambda: ni("envelope", 1, stage4_budget=True, f_ref_hz=float("nan")))
    refuses("additive", lambda: ni("rf", 1, additive_density_v2_hz=1e-14))                          # density needs a band (5.5)
    refuses("additive", lambda: ni("rf", 1, additive_density_v2_hz=-1.0, additive_band_hz=10.0))
    refuses("additive", lambda: ni("rf", 1, additive_density_v2_hz=1e-14, additive_band_hz=10.0, additive_iq_correlation=2.0))
    refuses("additive", lambda: ni("rf", 1, additive_density_v2_hz=1e-14, additive_band_hz=10.0,
                                   stage4_includes_mixer_noise=True))
    refuses("stage4_includes_mixer_noise", lambda: ni("rf", 1, stage4_budget=True, stage4_includes_mixer_noise=True))
    refuses("noise", lambda: ni("rf", 1))                                                           # no source at all
    refuses("declared", lambda: ni("rf", 1, declared=("x",)))
    spec = mn.RFNoiseSpectrum(1e-20, 2.3e9, 2.5e9, 50.0)
    refuses("spectrum", lambda: em.DeclaredRFNoise("a", "interferer", "spec"))
    refuses("physical_source", lambda: em.DeclaredRFNoise("a", em.ADDITIVE_I, spec))


def test_combination_refusals_of_the_config():
    noise_env = em.NoiseInsertion("envelope", 3, stage4_budget=True)
    n4 = C.noise_cfg()
    base = dict(stage4_noise=n4, noise=noise_env)
    refuses("waveform", lambda: C.cfgx(C.SAW, C.OSC_SPECS[:0] or [C.MS(C.STATIC(10.0))], "vco", **base))   # envelope needs CW
    refuses("output", lambda: C.cfgx(C.CW, C.OSC_SPECS, output="total", **base))
    rf_feed = ml.LeakageConfig(feedthrough=(ml.FeedthroughPath("rf", 0.1),))
    refuses("leakage", lambda: C.cfgx(C.CW, C.OSC_SPECS, leakage=rf_feed, **base))                  # RF noise would feed through
    # additive noise alone with an RF feedthrough path is fine (the additive noise is IF-referred)
    add_only = em.NoiseInsertion("envelope", 3, additive_density_v2_hz=1e-14, additive_band_hz=100.0)
    assert C.cfgx(C.CW, C.OSC_SPECS, leakage=rf_feed, noise=add_only).noise is add_only
    refuses("stage4_noise", lambda: C.cfgx(C.CW, C.OSC_SPECS, noise=noise_env))                     # budget requested, none exists
    refuses("allow_unrealized_stage4_noise",                                                        # rule N3 / C8
            lambda: C.cfgx(C.CW, C.OSC_SPECS, stage4_noise=n4, noise=add_only))
    ok = em.NoiseInsertion("envelope", 3, additive_density_v2_hz=1e-14, additive_band_hz=100.0, allow_unrealized_stage4_noise=True)
    assert C.cfgx(C.CW, C.OSC_SPECS, stage4_noise=n4, noise=ok).noise is ok
    refuses("allow_unrealized_stage4_noise",                                                        # flag without effect (C6)
            lambda: C.cfgx(C.CW, C.OSC_SPECS, noise=ok))
    refuses("allow_unrealized_stage4_noise",
            lambda: C.cfgx(C.CW, C.OSC_SPECS, stage4_noise=n4,
                           noise=em.NoiseInsertion("envelope", 3, stage4_budget=True, allow_unrealized_stage4_noise=True)))
    # real mixer: one branch
    refuses("additive_density_q_v2_hz", lambda: C.cfgx(C.CW, C.OSC_SPECS, noise=em.NoiseInsertion(
        "envelope", 3, additive_density_v2_hz=1e-14, additive_density_q_v2_hz=2e-14, additive_band_hz=100.0)))
    refuses("additive_iq_correlation", lambda: C.cfgx(C.CW, C.OSC_SPECS, noise=em.NoiseInsertion(
        "envelope", 3, additive_density_v2_hz=1e-14, additive_band_hz=100.0, additive_iq_correlation=0.5)))
    assert C.cfgx(C.CW, C.OSC_SPECS, iq=C.IQ_BAD, noise=em.NoiseInsertion(
        "envelope", 3, additive_density_v2_hz=1e-14, additive_density_q_v2_hz=2e-14, additive_band_hz=100.0,
        additive_iq_correlation=0.5)).architecture == "iq"


# --------------------------------------------------------------------------------------------- refusals: at simulate
FS, NN = 4000.0, 1024


def env_cfg(**kw):
    return C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=C.noise_cfg(1000.0), noise=em.NoiseInsertion("envelope", 5, stage4_budget=True),
                  **kw)


def test_noise_needs_a_uniform_even_grid_and_a_fitting_rate():
    c = env_cfg()
    t = C.uniform_t(NN, FS)
    assert np.all(np.isfinite(em.simulate(c, t).i_v if c.iq else em.simulate(c, t).if_v))
    refuses("t_s", lambda: em.simulate(c, t[:-1]))                                  # odd length
    refuses("t_s", lambda: em.simulate(c, t[:8]))                                   # shorter than 16
    refuses("t_s", lambda: em.simulate(c, t.reshape(2, -1)))                        # not 1-D
    tj = t.copy()
    tj[100] += 0.3 / FS                                                             # jitter of 30 % of a sample
    refuses("t_s", lambda: em.simulate(c, tj))
    refuses("t_s", lambda: em.simulate(c, t[::-1]))                                 # decreasing
    tn = t.copy()
    tn[5] = np.nan
    with pytest.raises(Exception):                                                  # NaN instant: refused (E3b or this module)
        em.simulate(c, tn)
    # fs too small for the 1 kHz band of the envelope: E4's own named refusal propagates
    refuses("fs_hz", lambda: em.simulate(c, C.uniform_t(NN, 600.0)), exc=rtn.NoiseTimeRefusal)
    # default f_ref = the CW carrier: the band (f0 + 700 .. f0 + 1700 Hz) does not fit in +-fs/2 -> E4's own refusal
    c2 = C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=C.noise_cfg(1000.0, fc=F0_PLUS),
                noise=em.NoiseInsertion("envelope", 5, stage4_budget=True))
    refuses("fs_hz", lambda: em.simulate(c2, C.uniform_t(NN, 2200.0)), exc=rtn.NoiseTimeRefusal)
    # f_ref = the band centre fits for E4 (band +-500 Hz about f_ref) but the DIFFERENCE band about the LO (+700 .. +1700 Hz)
    # does not fit in +-fs/2 = +-1100 Hz: the IF noise would alias -> this module's named refusal
    c3 = C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=C.noise_cfg(1000.0, fc=F0_PLUS),
                noise=em.NoiseInsertion("envelope", 5, stage4_budget=True, f_ref_hz=F0_PLUS))
    refuses("fs_hz", lambda: em.simulate(c3, C.uniform_t(NN, 2200.0)))
    assert np.all(np.isfinite(em.simulate(c3, C.uniform_t(NN, 4000.0)).if_v))      # fits at 4 kHz (|700..1700| < 2000)


F0_PLUS = C.F0 + 1200.0


def test_total_output_is_refused_unless_every_sum_term_is_resolved():
    c = C.cfgx(C.CW, C.OSC_SPECS[:1], output="total")
    refuses("output", lambda: em.simulate(c, C.lab_t(1.0, 0.025)))                  # 40 Hz grid: the 4.8 GHz sum is not resolved
    t = np.arange(64) * 5.0e-11                                                     # 20 GHz: resolves f_max + f_hi = 4.8 GHz
    r = em.simulate(c, t)
    assert r.total_output_evaluated and np.all(np.isfinite(r.if_v)) and r.output == "total"
    # strict=False: unguarded (the accepted switch), labelled
    r2 = em.simulate(c, C.lab_t(1.0, 0.025), total_output_strict=False)
    assert np.all(np.isfinite(r2.if_v)) and "UNGUARDED" in r2.channel_note


def test_total_output_with_noise_needs_the_sum_component():
    n4 = C.noise_cfg(1000.0)
    ni_env = em.NoiseInsertion("envelope", 5, stage4_budget=True)
    refuses("output", lambda: C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=n4, noise=ni_env, output="total"))
    # rf mode at a window the instants of which do NOT resolve the noise sum region: difference only -> refused for 'total'
    c = C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=C.noise_cfg(1.0e8), output="total",
               noise=em.NoiseInsertion("rf", 5, stage4_budget=True), mixer=C.MIX_MULT)
    fs = 2.0 * 2.4e9 * 1.05                                                         # > 2 f_hi (E4) but < 2 (f_hi + f_max)
    refuses("output", lambda: em.simulate(c, C.uniform_t(64, fs)))


def test_accepted_value_errors_become_named_mixing_refusals():
    # lo_self_mixing leakage delay fl(tau_lo + d) = 1.3 s exceeds the accepted DELAY_MAX_S = 1 s: the accepted code raises a bare
    # ValueError, this module names it
    leak = ml.LeakageConfig((ml.LeakagePath("lo_self_mixing", 1e-3, 0.1, 0.5),))
    c = C.cfgx(C.CW, C.OSC_SPECS, delays=md.DelayConfig(0.0, 0.8), leakage=leak)
    e = refuses("mixing", lambda: em.simulate(c, T_OSC))
    assert "DELAY_MAX_S" in str(e) and e.__cause__ is not None
    # a scene whose range reaches zero: E3b's own named refusal passes through unchanged
    neg = C.cfgx(C.CW, [C.MS(C.CV(1.0, -1.0))])
    with pytest.raises(mt.MotionRefusal) as x:                                       # E3b / E3a refusal (a ValueError with .parameter)
        em.simulate(neg, np.array([0.0, 2.0]))
    assert x.value.parameter == "t_s"
    with pytest.raises(mt.MotionRefusal):
        em.build_stage4(neg.scene, np.array([0.0, 2.0]), C.rx_ant())


def test_envelope_path_refuses_a_cw_generator_that_is_not_linear_in_time(monkeypatch):
    from fmcwsim import transmitter as txm
    real = txm.Transmitter.phase

    def bent(self, t, **kw):
        t = np.asarray(t, dtype=float)
        # a perturbed generator (test double); the guard tolerance is 16 eps |2 pi f0 t| ~ 5e-5 rad at t = 1 s
        return real(self, t, **kw) + 1.0e-3 * t * t

    c = env_cfg_core()
    assert np.all(np.isfinite(em.simulate(c, C.uniform_t(NN, FS)).if_v))
    monkeypatch.setattr(txm.Transmitter, "phase", bent)
    refuses("waveform", lambda: em.simulate(c, C.uniform_t(NN, FS)))


def env_cfg_core():
    return C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=C.noise_cfg(1000.0), noise=em.NoiseInsertion("envelope", 5, stage4_budget=True))


def test_tx_aperture_declaration_reaches_the_accepted_far_field_indicator():
    t = np.array([0.0031, 0.0123])
    a = em.simulate(C.cfgx(C.CW, C.CV_SPECS, tx_aperture_size_m=0.6, tx_aperture_size_source="MEASURED"), t)
    b = em.simulate(C.cfgx(C.CW, C.CV_SPECS), t)
    assert a.stage4.port.far_field_tx is not None and a.stage4.port.domain_evaluated["far_field_tx"]
    assert b.stage4.port.far_field_tx is None and not b.stage4.port.domain_evaluated["far_field_tx"]
    ref = s4.simulate(s4.Stage4Config(stage3=a.config.scene.stage3_config(), antenna=C.rx_ant(), chain=C.EX_CHAIN,
                                      tx_aperture_size_m=0.6, tx_aperture_size_source="MEASURED"), t)
    assert C.eq(ref.port.far_field_tx, a.stage4.port.far_field_tx)
    assert C.eq(ref.port.far_field_threshold_tx_m, a.stage4.port.far_field_threshold_tx_m)


def test_receiver_output_impedance_is_one_source_of_truth():
    spec75 = mn.RFNoiseSpectrum(1e-21, 2.39e9, 2.41e9, 75.0)
    c = C.cfgx(C.CW, C.OSC_SPECS[:1], noise=em.NoiseInsertion(
        "envelope", 5, declared=(em.DeclaredRFNoise("x", "interferer", spec75),)))
    refuses("spectrum", lambda: em.simulate(c, C.uniform_t(NN, FS)))


def test_double_counting_is_refused_by_the_e4_registry():
    n4 = C.noise_cfg(1000.0)
    bridged = mn.RFNoiseSpectrum(1e-21, 2.3999e9, 2.4001e9, 50.0)
    # the Stage 4 thermal physical source declared again under another name: rule N1 (E4), at simulate
    c = C.cfgx(C.CW, C.OSC_SPECS[:1], stage4_noise=n4, noise=em.NoiseInsertion(
        "envelope", 5, stage4_budget=True,
        declared=(em.DeclaredRFNoise("again", rtn.PHYSICAL_STAGE4_THERMAL, bridged),)))
    refuses("physical_source", lambda: em.simulate(c, C.uniform_t(NN, FS)), exc=rtn.NoiseTimeRefusal)
    # two declared sources of the same physical source: N1
    spec = mn.RFNoiseSpectrum(1e-21, 2.3999e9, 2.4001e9, 50.0)
    c2 = C.cfgx(C.CW, C.OSC_SPECS[:1], noise=em.NoiseInsertion("envelope", 5, declared=(
        em.DeclaredRFNoise("a", "interferer", spec), em.DeclaredRFNoise("b", "interferer", spec))))
    refuses("physical_source", lambda: em.simulate(c2, C.uniform_t(NN, FS)), exc=rtn.NoiseTimeRefusal)


# --------------------------------------------------------------------------------------------- seam
def test_seam_is_scoped_restored_and_never_silent():
    orig, orig_port = s3.simulate, rx.port_quantities
    cfg = C.cfgx(C.CW, C.OSC_SPECS)
    em.simulate(cfg, T_OSC)
    assert s3.simulate is orig and rx.port_quantities is orig_port                  # restored after a normal call
    neg = C.cfgx(C.CW, [C.MS(C.CV(1.0, -1.0))])                                     # target reaches the radar at t = 1 s
    with pytest.raises(Exception):
        em.simulate(neg, np.array([0.0, 2.0]))
    assert s3.simulate is orig and rx.port_quantities is orig_port                  # restored after a refusal inside the seam
    assert em._STATE["depth"] == 0 and em._STATE["owner"] is None and em._STATE["orig"] is None
    assert em._STATE["scenes"] == {}
    # outside the seam the bridge config REFUSES to simulate an oscillating row (E3b behaviour, no silent constant range)
    bridge = em._bridge_stage3(cfg.scene)
    refuses("trajectory", lambda: s3.simulate(bridge, T_OSC), exc=ms.MotionSceneRefusal)
    r4 = em.build_stage4(cfg.scene, T_OSC, C.rx_ant(), C.EX_CHAIN)
    refuses("trajectory", lambda: mx.mix_real(r4, C.MIX_CG), exc=ms.MotionSceneRefusal)           # the bare mixer refuses
    refuses("trajectory", lambda: iqm.mix_iq(r4, C.MIX_CG, C.IQ_IDEAL), exc=ms.MotionSceneRefusal)
    # the stand-in exists only on the thread that owns the seam: another thread outside the seam still refuses
    spec = next(s for s in bridge.targets if isinstance(s, em._BridgeSpec))
    with em._scene_seam():
        assert spec.point_target().velocity_mps == 0.0                              # inside: the static stand-in
        box = {}
        th = threading.Thread(target=lambda: box.setdefault("exc", _try(spec.point_target)))
        th.start()
        th.join()
        # (the lock is re-entrant for THIS thread only; the other thread did not take it and is refused as a non-owner)
        assert isinstance(box["exc"], ms.MotionSceneRefusal)
    refuses("trajectory", lambda: spec.point_target(), exc=ms.MotionSceneRefusal)
    assert s3.simulate is orig and rx.port_quantities is orig_port


def _try(fn):
    try:
        fn()
    except Exception as exc:                                                        # noqa: BLE001 (test helper)
        return exc
    return None


def test_seam_is_thread_safe_and_results_do_not_depend_on_the_other_thread():
    cfg_a = C.cfgx(C.CW, C.OSC_SPECS)
    cfg_b = C.cfgx(C.CW, C.CV_SPECS, iq=C.IQ_BAD)
    ref_a = em.simulate(cfg_a, T_OSC).if_v
    ref_b = em.simulate(cfg_b, T_OSC).z_v
    out = {}

    def run(key, cfg):
        for _ in range(4):
            r = em.simulate(cfg, T_OSC)
            out[key] = r.if_v if r.if_v is not None else r.z_v

    ths = [threading.Thread(target=run, args=("a", cfg_a)), threading.Thread(target=run, args=("b", cfg_b))]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    assert C.eq(out["a"], ref_a) and C.eq(out["b"], ref_b)
    assert s3.simulate.__module__ == "fmcwsim.stage3"


# --------------------------------------------------------------------------------------------- genuine Stage 4 result
@pytest.mark.parametrize("w,model", [(C.CW, None), (C.SAW, "vco")])
def test_build_stage4_is_the_accepted_stage4_for_a_cv_scene_bitwise(w, model):
    sc = C.scene(w, C.CV_SPECS, model)
    t = np.array([0.0031, 0.0123, 0.0231])
    ref = s4.simulate(s4.Stage4Config(stage3=sc.stage3_config(), antenna=C.rx_ant(), chain=C.EX_CHAIN, noise=C.noise_cfg(6e8),
                                      tx_aperture_size_m=0.6), t)
    got = em.build_stage4(sc, t, C.rx_ant(), C.EX_CHAIN, C.noise_cfg(6e8), tx_aperture_size_m=0.6)
    assert isinstance(got, s4.Stage4Result)
    C.same(ref, got)
    assert C.eq(ref.stage3.phasor, got.stage3.phasor)


def test_build_stage4_of_an_oscillating_scene_equals_the_e3b_blocks():
    sc = C.scene(C.CW, C.OSC_SPECS)
    t = np.array([0.0031, 0.0123, 0.0231])
    got = em.build_stage4(sc, t, C.rx_ant(), C.EX_CHAIN, C.noise_cfg(6e8), tx_aperture_size_m=0.6)
    ref = ms.receive(ms.simulate(sc, t), C.rx_ant(), C.EX_CHAIN, C.noise_cfg(6e8), tx_aperture_size_m=0.6)
    C.same(ref.port, got.port)
    C.same(ref.chain_result, got.chain_result)
    C.same(ref.noise_result, got.noise_result)
    assert isinstance(got, s4.Stage4Result) and got.stage3.config.targets[0].scene_index == 0
    assert np.all(np.isnan(got.output_voltage_error_bound_v))                      # E3b: no bound for an oscillating scene
    assert np.all(np.isfinite(got.output_voltage_phasor_v))


# --------------------------------------------------------------------------------------------- limiting cases of the mixers
@pytest.mark.parametrize("iq", [None, C.IQ_BAD])
def test_mix_stage4_equals_the_leakage_entry_with_empty_leakage_and_zero_delays_on_an_oscillating_scene(iq):
    sc = C.scene(C.CW, C.OSC_SPECS)
    t = np.array([0.0031, 0.0123, 0.0231, 0.5])
    r4 = em.build_stage4(sc, t, C.rx_ant(), C.EX_CHAIN)
    direct = em.mix_stage4(r4, C.MIX_CG_TH, iq, total_output_strict=False)
    cfg = em.ExtendedMixerConfig(sc, C.rx_ant(), C.MIX_CG_TH, chain=C.EX_CHAIN, iq=iq)
    full = em.simulate(cfg, t, total_output_strict=False)
    if iq is None:
        assert isinstance(direct, mx.MixerResult)
        for f in ("difference_v", "sum_v", "total_v", "difference_envelope_v"):
            assert C.eq(getattr(direct, f), getattr(full.signal, f)), f
        assert C.eq(direct.doppler_frequency_hz, full.doppler_frequency_hz)
        assert C.eq(direct.target_difference_v, full.target_difference_v)
    else:
        assert isinstance(direct, iqm.IQResult)
        for f in ("i_total_v", "q_total_v", "i_difference_v", "q_difference_v", "complex_difference_v"):
            assert C.eq(getattr(direct, f), getattr(full.signal, f)), f
        assert C.eq(direct.i_branch.doppler_frequency_hz, full.doppler_frequency_hz)


def test_zero_delay_branch_of_the_delayed_result_is_the_repaired_5_1_result():
    sc = C.scene(C.CW, C.OSC_SPECS)
    t = np.array([0.0031, 0.0123, 0.0231])
    r = em.simulate(em.ExtendedMixerConfig(sc, C.rx_ant(), C.MIX_CG, chain=C.EX_CHAIN, delays=md.DelayConfig(2e-9, 1e-9)), t)
    ref0 = r.targets.zero_delay_reference
    assert C.eq(ref0.doppler_frequency_hz, r.targets.doppler_frequency_hz)
    truth = ms.ground_truth(sc, r.rf_instant_s).doppler_hz
    for j in sc.oscillating_indices:
        assert C.eq(r.doppler_frequency_hz[j], truth[j])
        assert C.eq(ref0.doppler_frequency_hz[j], truth[j])


def test_every_nested_accepted_result_carries_the_repaired_doppler_real_and_iq_with_leakage():
    sc = C.scene(C.CW, C.OSC_SPECS)
    t = np.array([0.0031, 0.0123, 0.0231])
    leak = ml.LeakageConfig((ml.LeakagePath("tx_rx_coupling", 1e-3, 0.3, 1e-9),))
    for iq in (None, C.IQ_BAD):
        r = em.simulate(em.ExtendedMixerConfig(sc, C.rx_ant(), C.MIX_CG, chain=C.EX_CHAIN, iq=iq, delays=md.DelayConfig(2e-9, 1e-9),
                                               leakage=leak), t)
        truth = ms.ground_truth(sc, r.rf_instant_s).doppler_hz
        cv = em.simulate(em.ExtendedMixerConfig(C.scene(C.CW, [C.OSC_SPECS[2]]), C.rx_ant(), C.MIX_CG, chain=C.EX_CHAIN,
                                                delays=md.DelayConfig(2e-9, 1e-9)), t).doppler_frequency_hz[0]
        branches = [r.targets] if iq is None else [r.targets.i_branch, r.targets.q_branch_reference]
        for br in branches:
            for obj in (br, br.zero_delay_reference):
                for j in (0, 3):
                    assert C.eq(obj.doppler_frequency_hz[j], truth[j]) and np.max(np.abs(truth[j])) > 0.0
                assert C.eq(obj.doppler_frequency_hz[2], cv)                          # accepted value of the cv row, untouched
                assert np.all(np.isfinite(obj.doppler_frequency_hz))


def test_doppler_descriptor_oscillating_rows_are_the_scene_echo_cv_rows_the_accepted_value():
    sc = C.scene(C.CW, C.OSC_SPECS)
    t = np.linspace(0.0, 4.9, 50)
    r = em.simulate(em.ExtendedMixerConfig(sc, C.rx_ant(), C.MIX_CG, chain=C.EX_CHAIN), t)
    truth = ms.ground_truth(sc, t).doppler_hz
    d = r.doppler_frequency_hz
    for j in (0, 3):
        assert C.eq(d[j], truth[j]) and np.max(np.abs(d[j])) > 0.0                   # NOT the stand-in's zero
    # sign convention of the project: receding (v > 0) -> negative Doppler; first order -2 v / lambda
    v = ms.ground_truth(sc, t).radial_velocity_mps[0]
    lam = C.C0 / C.F0
    assert np.all(np.sign(d[0][np.abs(v) > 1e-4]) == -np.sign(v[np.abs(v) > 1e-4]))
    np.testing.assert_allclose(d[0], -2.0 * v / lam, rtol=1e-6, atol=1e-9)           # first order vs exact: O(v / c) relative
    # constant-velocity row: accepted mix_real value (Stage 3.3 MovingEcho) = the cv scene alone
    cv_only = em.simulate(em.ExtendedMixerConfig(C.scene(C.CW, [C.OSC_SPECS[2]]), C.rx_ant(), C.MIX_CG, chain=C.EX_CHAIN), t)
    assert C.eq(d[2], cv_only.doppler_frequency_hz[0])
    assert np.allclose(d[2], -2.0 * 0.5 / lam, rtol=1e-6)


# --------------------------------------------------------------------------------------------- truth separation and channels view
def test_channels_view_has_no_scene_and_the_guard_separates_truth():
    t = C.lab_t(3.0, 0.025)
    cfg = C.cfgx(C.CW, C.OSC_SPECS, iq=C.IQ_BAD)
    r = em.simulate(cfg, t)
    ch = r.channels()
    ms.reject_ground_truth(ch)                                                      # signal-only: passes
    for obj in (r, cfg, cfg.scene, ms.ground_truth(cfg.scene, t)):
        refuses("inputs", lambda o=obj: ms.reject_ground_truth(o), exc=ms.MotionSceneRefusal)
    names = {f.name for f in dataclasses.fields(ch)}
    assert not names & {"config", "scene", "signal", "targets", "stage4", "noise_contributions", "doppler_frequency_hz"}
    assert ch.role.startswith("SIGNAL") and r.role.startswith("SIMULATION") and em.ExtendedMixerConfig.role.startswith("SIMULATION")
    assert ch.z_v is r.z_v and ch.phase_rad is r.phase_rad and ch.noise_included is False
    # an estimator-like function on the channels is unchanged when the ground truth is present, altered or absent
    def estimate(c):
        ms.reject_ground_truth(c)
        return np.unwrap(c.phase_rad)

    e0 = estimate(r.channels())
    gt = ms.ground_truth(cfg.scene, t)
    gt2 = dataclasses.replace(gt, position_m=gt.position_m * 2.0, displacement_m=gt.displacement_m + 1.0)
    e1 = estimate(r.channels())                                                      # truth objects exist, altered, never an input
    assert C.eq(e0, e1) and not C.eq(gt.position_m, gt2.position_m)
    # control: the estimate DOES change when the signal changes (a different amplitude of the oscillation)
    cfg_b = C.cfgx(C.CW, [C.MS(C.OSC(10.0, 0.03, 0.2, 0.4), 0.7)], iq=C.IQ_BAD)
    cfg_a = C.cfgx(C.CW, [C.MS(C.OSC(10.0, 0.02, 0.2, 0.4), 0.7)], iq=C.IQ_BAD)
    ea = estimate(em.simulate(cfg_a, t).channels())
    eb = estimate(em.simulate(cfg_b, t).channels())
    assert not np.allclose(ea, eb, atol=1e-3)
    # the real architecture view
    r0 = em.simulate(C.cfgx(C.CW, C.OSC_SPECS), t).channels()
    assert r0.if_v is not None and r0.i_v is None and r0.z_v is None and r0.phase_rad is None


def test_result_metadata_and_immutability():
    t = np.array([0.0031, 0.0123, 0.0231])
    r = em.simulate(C.cfgx(C.CW, C.OSC_SPECS, iq=C.IQ_BAD, stage4_noise=C.noise_cfg(), noise=None), t)
    assert r.label == "SYNTHETIC" and "no hardware claim" in r.scope and r.validity_note and r.provenance["fingerprint"]
    for name in ("i_v", "q_v", "z_v", "magnitude_v", "phase_rad", "target_complex_difference_v", "doppler_frequency_hz",
                 "t_s", "rf_instant_s", "echo_frequency_hz"):
        a = getattr(r, name)
        assert not a.flags.writeable, name
        with pytest.raises(ValueError):
            a.flat[0] = 0.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.output = "total"
    allowed = {"deterministic_value", "bound", "estimate", "indicator", "parameter", "coordinate", "representation",
               "realization", "model_prediction"}
    assert set(r.kinds.values()) <= allowed and set(r.kinds) <= set(r.units)
    fields = {f.name for f in dataclasses.fields(r)}
    assert set(r.units) <= fields and set(r.kinds) <= fields                         # the maps describe fields that exist
    with pytest.raises(TypeError):
        r.units["t_s"] = "x"                                                         # read-only mapping
    assert "no accepted file edited" in r.conventions["seam"]
    # bound status is honest: NaN bounds for the oscillating scene, finite for a cv scene
    assert r.bound_status.startswith("numerical bounds NaN") and r.oscillating_indices == (0, 3)
    assert np.all(np.isnan(r.signal.targets.i_difference_error_bound_v))
    assert r.echo_frequency_error_status.startswith("NOT_EVALUATED")
    ef = r.stage4.port.echo_frequency_error_hz                                       # E3b rule, inherited through the port step
    assert np.all(np.isnan(ef[[0, 3]])) and np.all(np.isfinite(ef[[1, 2]]))
    rc_ = em.simulate(C.cfgx(C.CW, C.CV_SPECS), t)
    assert rc_.echo_frequency_error_status.startswith("DERIVED") and np.all(np.isfinite(rc_.stage4.port.echo_frequency_error_hz))
    assert rc_.bound_status.startswith("numerical bounds are the accepted") and rc_.oscillating_indices == ()
    assert np.all(np.isfinite(rc_.signal.difference_error_bound_v))
    assert r.seam_calls >= 1 and rc_.seam_calls >= 1


def test_laboratory_helper_defaults_and_overrides():
    c = em.laboratory_extended_config(iq=C.IQ_IDEAL, delays=md.DelayConfig(1e-9, 0.0))
    assert c.architecture == "iq" and c.scene.oscillating_indices == (0,) and c.scene.waveform.f0 == 2.4e9
    assert c.antenna.f_ref_hz == 2.4e9 and c.mixer.model == "conversion_gain" and c.delays.rx_delay_s == 1e-9
    assert c.scene.targets[0].trajectory.frequency_hz == 0.2                          # the researcher's 0.2 Hz
    c2 = em.laboratory_extended_config(extra_targets=(C.MS(C.STATIC(4.0)),), mixer=C.MIX_MULT)
    assert len(c2.scene.targets) == 2 and c2.mixer is C.MIX_MULT
    with pytest.raises(TypeError):
        em.laboratory_extended_config("case")
    r = em.simulate(c, C.lab_t(5.0, 0.025))
    assert r.z_v.shape == (200,) and np.all(np.isfinite(r.z_v))
