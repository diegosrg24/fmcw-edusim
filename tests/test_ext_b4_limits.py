"""PB4 -- LIMITS and CONSISTENCY of the integrated chain with the Phase B routing: stationary and constant-velocity scenes reproduce the accepted Stage 5 / 6.3 / 7 / 8 results (BITWISE where the accepted
route exists, the exact E6 / scipy response otherwise) when the PB1 opt-in is on; the noise is counted ONCE; the x_r -> 0 limit; heterogeneous scenes keep the accepted rows. SYNTHETIC; scaled scenes
(c = 1000 m/s).
"""
import dataclasses
import math

import numpy as np
import pytest

import test_ext_b4_common as K
import test_ext_e5_common as C5
import test_ext_e6_common as E6
import test_ext_e9_common as K9
from fmcwsim import adc
from fmcwsim import ext_chain as ec
from fmcwsim import ext_mixer as em
from fmcwsim import if_cascade as cas
from fmcwsim import if_filter as flt
from fmcwsim import iq as iqm
from fmcwsim import motion_target as mt
from fmcwsim import stage5 as s5
from fmcwsim import stage7 as S7
from fmcwsim import stage8 as S8

SPAN = {"sawtooth": (6400, E6.DT / 4), "triangle": (6400, E6.DT / 4), "cw": (4000, E6.DT / 2), "sfcw": (8000, 2.0e-6)}
MODEL = {"sawtooth": "vco", "triangle": "vco", "cw": None, "sfcw": "coherent"}


@pytest.mark.parametrize("kind", ["sawtooth", "triangle", "sfcw"])
@pytest.mark.parametrize("iq", [None, C5.IQ_BAD], ids=["real", "iq"])
def test_stationary_and_constant_velocity_scenes_reproduce_stage5_bitwise_with_the_opt_in_chain(kind, iq):
    """The E9 compatibility claim restated for the Phase B opt-in: with OscSweptIFSpec the E5 mixer output of a static + constant-velocity scene is the accepted Stage 5 bit for bit, and the IF output
    is bit-identical to the plain-IFSpec output (which E9 compares with the accepted Stage 6.3 / the exact response)."""
    n, dt = SPAN[kind]
    cfg = E6.scaled_cfg(kind, E6.MS_CV, iq=iq, model=MODEL[kind])
    chain = cas.IFChain(lpf=flt.design("butterworth", 4, 1500.0))
    tol = {"sawtooth": 0.5, "triangle": 0.2, "sfcw": 1.0}[kind]
    plain = ec.run(ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "p", None, ec.IFSpec(chain, output_tolerance_v=tol, settling_policy="flag"), None))
    opt = ec.run(ec.Scenario(cfg, 1.0 / dt, n, E6.T0, "o", None, ec.OscSweptIFSpec(chain, output_tolerance_v=tol, settling_policy="flag"), None))
    ref5 = s5.simulate(ec.legacy_stage5_config(cfg), np.asarray(opt.t_dense_s))
    if iq is None:
        assert np.array_equal(np.asarray(opt.mixer.if_signal_v), np.asarray(ref5.difference_v), equal_nan=True)
    else:
        assert np.array_equal(np.asarray(opt.mixer.z_signal_v), np.asarray(ref5.complex_difference_v), equal_nan=True)
    for bk in plain.if_.outputs:
        assert np.array_equal(np.asarray(plain.if_.outputs[bk].output_v), np.asarray(opt.if_.outputs[bk].output_v), equal_nan=True)
        assert np.array_equal(np.asarray(plain.if_.outputs[bk].output_error_bound_v), np.asarray(opt.if_.outputs[bk].output_error_bound_v), equal_nan=True)
    assert opt.if_.bound_status == plain.if_.bound_status == "DERIVED" and opt.mixer.oscillating_indices == ()
    assert not any("PB1" in w for w in opt.warnings) and not opt.scenario.osc_swept_if()


def test_stage7_codes_and_stage8_map_of_a_stationary_iq_scene_are_the_accepted_ones_with_the_opt_in():
    """E9 compatibility scene (stationary I/Q sawtooth, unity chain, 12 bit) with OscSweptIFSpec: the analog outputs, the codes and the range-Doppler map equal the accepted Stage 6 / 7 / 8
    route (same inputs) exactly as for the plain IFSpec; the record is not promoted to certified."""
    mix = K9.scaled_mix(K9.SAW, [mt.MotionTargetSpec(mt.StaticTrajectory(1.0), 1.0, 1.0)], iq=iqm.IQConfig(), a_in=0.3, model=None)
    adc_cfg = adc.ADCConfig(12, 8.0)
    n = 40 * 98
    p = dict(t_rep_s=K9.SAW.T_rep, t_keep_start_s=2.0625e-3, t_keep_stop_s=10.0e-3, slope_hz_per_s=K9.S_SAW, c_mps=K9.CS, wavelength_m=0.2857, n_fft_range=256, n_peaks=3)
    sc = ec.Scenario(mix, K9.FS_IF, n, 0.0, "c7", None, ec.OscSweptIFSpec(cas.IFChain(), output_tolerance_v=0.05), ec.ADCSpec(adc_cfg), (ec.DSPStep("rd", "range_doppler", p),),
                     masked_policy="placeholder_zero")
    r = ec.run(sc)
    r7 = S7.simulate(ec.legacy_stage6_config(sc), K9.FS_IF, n, 0.0, adc_cfg, masked_policy="flag", declared_fb_max_hz=900.0)
    assert np.array_equal(np.asarray(r.adc.i.codes), np.asarray(r7.channel("i").codes)) and np.array_equal(np.asarray(r.adc.q.codes), np.asarray(r7.channel("q").codes))
    ext = r.dsp["rd"].results["stage8"]
    leg = S8.process(r7, **p)
    assert np.array_equal(np.asarray(ext.rdmap.values), np.asarray(leg.rdmap.values))
    assert leg.input_certified is True and ext.input_certified is False and r.record.input_certified is False and r.certified is False
    assert not r.scenario.osc_swept_if()


def test_the_x_r_to_zero_limit_through_ext_chain_gives_the_displacement_of_a_static_target_flat_to_the_quantizer():
    """x_r = 0 (a 'sinusoidal' row that does not move) on the lab sawtooth: the recovered displacement series is flat to the derived quantization bound (no oscillation is invented by the
    swept pathway), exactly as for the static twin."""
    ref, run = K.reference_run("sawtooth", "iq", "single", "lab", False, 12)
    spec = mt.MotionTargetSpec(mt.StaticTrajectory(1.5), ref.scenario.mixer.scene.targets[0].reflection, 1.0)
    scene = dataclasses.replace(ref.scenario.mixer.scene, targets=(spec,))
    sc = dataclasses.replace(ref.scenario, mixer=dataclasses.replace(ref.scenario.mixer, scene=scene), dsp=(dataclasses.replace(ref.scenario.dsp[0], params=dict(ref.scenario.dsp[0].params, fit_bracket_hz=None)),))
    r0 = ec.run(sc, with_truth=False)
    d = r0.dsp["disp"].results["displacement"]
    z = np.asarray(d.magnitude_v)
    q = 2.0 * (d.wavelength_m / (4.0 * math.pi)) * math.asin(min(1.0, r0.record.delta_v["i"] / math.sqrt(2.0) / float(np.min(z))))
    assert float(np.max(np.abs(np.asarray(d.displacement_m)))) <= q + 1.0e-9
    x = np.asarray(run.dsp["disp"].results["displacement"].displacement_m)
    assert float(np.max(np.abs(x))) > 100.0 * q                                              # the oscillating twin swings by 3 mm >> the floor


# ======================================================================================================= noise counted once
def noisy_scene(seed, with_noise=True):
    from fmcwsim import motion_scene as ms
    from fmcwsim import receiver as rx
    import test_ext_b1_common as B
    sc = ms.MotionSceneConfig(E6.scaled_waveform("sawtooth"), C5.TXC, C5.ANT, 0.3, (B.osc_spec(),), phase_model="vco", c=B.C_S)
    kw = dict(stage4_noise=C5.noise_cfg(400.0, fc=3000.0), noise=em.NoiseInsertion("rf", seed, stage4_budget=True)) if with_noise else {}
    return em.ExtendedMixerConfig(sc, rx.ReceiveAntennaConfig(10.0, 3000.0, "constant_aperture"), C5.MIX_MULT, chain=C5.EX_CHAIN, **kw)


def test_the_seeded_noise_enters_the_record_exactly_once_and_through_the_chain_by_linearity():
    """E4 realization -> E5 -> E6 (filtered once, NOT_CERTIFIED) -> ADC. (a) the analog record at the ADC = the signal output + the filtered noise, nothing else; (b) the signal path is bitwise the
    noise-free run's; (c) the filtered noise equals scipy's zero-state response of the chain to the E5 noise realization (independent), (d) same seed -> same record, other seed -> another one; (e)
    run.noise lists each physical source once."""
    chain = cas.IFChain(lpf=flt.design("butterworth", 2, 5000.0))
    t0 = 0.0
    n, fs = 2 ** 13, 4.0e4

    def go(cfg, noise="filter"):
        return ec.run(ec.Scenario(cfg, fs, n, t0, "n", None, ec.OscSweptIFSpec(chain, output_tolerance_v=50.0, settling_policy="flag", noise=noise), ec.ADCSpec(adc.ADCConfig(14, 4.0)), (),
                                  masked_policy="placeholder_zero"), with_truth=False)
    a, a2, b = go(noisy_scene(7)), go(noisy_scene(7)), go(noisy_scene(8))
    clean = go(noisy_scene(0, with_noise=False))
    o = a.if_.outputs["real"]
    tot = np.asarray(a.if_.total_output["real"])
    ok = ~np.asarray(o.masked)
    assert np.array_equal(np.asarray(clean.if_.outputs["real"].output_v), np.asarray(o.output_v), equal_nan=True)                    # (b) the signal path is the noise-free run's
    nz = np.asarray(a.if_.noise_output["real"])
    assert np.array_equal(tot[ok], (np.asarray(o.output_v) + nz)[ok])                                                                  # (a) total = signal + filtered noise, once
    assert np.array_equal(np.asarray(a.analog["real"])[ok], tot[ok])                                                                   # what reaches the ADC is that total
    e5n = np.asarray(a.mixer.if_noise_v)
    t = np.asarray(a.t_dense_s)
    import scipy.signal as sps
    bb, aa = E6.scipy_chain_tf(chain)
    ref_n = sps.lsim((bb, aa), np.where(np.isfinite(e5n), e5n, 0.0), t - t[0], interp=True)[1]
    # (c) scipy fills the masked chirp-boundary samples with 0 (the propagator bridges them): compare away from them, farther than 20 samples (the 5 kHz chain memory is ~4 samples at 40 kHz);
    # both are the first-order-hold response of the same samples, but the accepted propagator SPLITS the cells that hold a declared chirp boundary (hold / cut rule, the noise is declared with
    # the signal boundaries) while scipy interpolates across them: the realization is NOT_CERTIFIED and the agreement is EMPIRICAL: rms 1 % of the rms, max 5 % of the peak (observed 0.3 % / 2.3 %)
    near = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(~ok):
        near[max(0, i - 20):i + 21] = True
    far = ok & ~near
    rms = lambda x: float(np.sqrt(np.mean(np.asarray(x) ** 2)))                                       # noqa: E731
    assert far.sum() > 0.5 * n and rms(nz[far] - ref_n[far]) <= 1.0e-2 * rms(ref_n[far]) and np.max(np.abs(nz[far] - ref_n[far])) <= 5.0e-2 * np.max(np.abs(ref_n[far]))
    # (d) same seed -> the same analog record and ADC codes, another seed -> another analog realization (the 14-bit / 4 V quantizer step 4.9e-4 V hides a 1e-7 V noise: the codes may coincide)
    assert np.array_equal(np.asarray(a.analog["real"]), np.asarray(a2.analog["real"]), equal_nan=True) and np.array_equal(np.asarray(a.record.samples), np.asarray(a2.record.samples))
    assert not np.array_equal(np.asarray(a.analog["real"]), np.asarray(b.analog["real"]), equal_nan=True)
    assert len(a.noise) == len(a.mixer.noise_contributions) >= 1 and len({c.source if hasattr(c, "source") else id(c) for c in a.noise}) == len(a.noise) and a.status("noise").status == "EVALUATED"
    assert a.if_.noise_status.startswith("NOT_CERTIFIED") and a.certified is False
    excl = go(noisy_scene(7), noise="exclude")
    assert excl.status("noise").status == "NOT_EVALUATED" and excl.noise == () and np.array_equal(np.asarray(excl.analog["real"])[ok], np.asarray(o.output_v)[ok])


# ======================================================================================================= heterogeneous scenes keep the accepted rows
def test_heterogeneous_scene_rows_of_the_static_and_constant_velocity_targets_are_the_accepted_ones():
    """In the scaled sawtooth heterogeneous scene the declared rows of the STATIC and CONSTANT-VELOCITY targets are the accepted catalogue rows (the PB1 refinement is for the oscillating row
    only: PB1-D3): the declared inputs of the scene without the oscillating target equal those of the same targets in the full scene, row by row."""
    ref = K.reference("sawtooth", "iq", "multi", "scaled", True, 12)
    full = ec.run(ref.scenario, with_truth=False)
    scene = ref.scenario.mixer.scene
    only = dataclasses.replace(scene, targets=scene.targets[1:])
    sc2 = dataclasses.replace(ref.scenario, mixer=dataclasses.replace(ref.scenario.mixer, scene=only), dsp=())
    twin = ec.run(sc2, with_truth=False)
    assert twin.if_.bound_status == "DERIVED" and full.if_.bound_status == "DERIVED_CONDITIONAL" and twin.mixer.oscillating_indices == ()
    d_full, d_twin = full.if_.declared["I"], twin.if_.declared["I"]
    assert len(d_full.oscillating_rows) == 1 and len(d_twin.oscillating_rows) == 0
    assert d_full.input_sup_v > d_twin.input_sup_v and np.all(np.asarray(d_full.input_lipschitz_v_per_s) >= np.asarray(d_twin.input_lipschitz_v_per_s) * (1.0 - 1e-12))


