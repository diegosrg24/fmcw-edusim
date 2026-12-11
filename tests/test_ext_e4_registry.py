"""E4 - noise sources, insertion points, registry and double-counting refusals (fmcwsim.rx_noise_time). SYNTHETIC.

Oracles INDEPENDENT of the module: a Decimal (50 digits) re-derivation of the Stage 4 noise budget of the EX chain (Friis /
passive-loss cascade written here from the definitions), the Stage 4 chain phasors themselves (output / port phasor ratio =
the receive-chain voltage law), scipy.stats Student quantiles for Monte Carlo means, and the exact Parseval relations of the
synthesis (see tests/test_ext_e4_realization.py D1-D4).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from decimal import Decimal as D, getcontext

import numpy as np
import pytest

import test_ext_e4_realization as RZ
import test_nb_b3_rx_noise as T43
import test_stage4_integration as T44
from fmcwsim import mixer as mx
from fmcwsim import mixer_noise as mn
from fmcwsim import rx_chain as rc
from fmcwsim import rx_noise_time as nt
from fmcwsim import stage5 as s5

getcontext().prec = 50
KB = D("1.380649e-23")
R_REF, R_M = 50.0, 200.0
FS_RF, N_RF = 6.0e9, 1 << 13                  # RF-rate record: 2.1 - 2.7 GHz band (f_hi = 2.7 GHz < fs/2 = 3 GHz)
FS_ENV, N_ENV = 1.0e9, 1 << 13                # complex envelope about f_ref = 2.4 GHz, B_n = 600 MHz < fs
F_REF = 2.4e9
THETA = math.pi / 3                           # insertion phase of the EX chain


def p10(x):
    return D(10) ** (D(x) / D(10))


def budget_oracle():
    """T_sys, G_total and N_out of the EX chain from the definitions (LNA 2 dB NF, +20 dB; cable -3 dB at 290 K; two unity
    stages at 290 K), Decimal, independent of rx_noise."""
    T0, Ta, B = D(290), D(290), D(600_000_000)
    G_lna, G_cab = p10(20), p10(-3)
    te_lna = T0 * (p10(2) - 1)
    te_cab = (1 / G_cab - 1) * D(290)
    Tsys = Ta + te_lna + te_cab / G_lna            # the two unity passive stages have T_e = 0
    Gtot = G_lna * G_cab
    return Tsys, Gtot, KB * Tsys * B, KB * Tsys * B * Gtot


@pytest.fixture(scope="module")
def r4():
    return T44._run(T44._cfg4())


@pytest.fixture(scope="module")
def r4_zero_phase():
    chain = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                          rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                          rc.RxStage("phase stage", 1.0)))
    return T44._run(T44._cfg4(chain=chain))


def _declared(source_id="declared_example", physical="declared_example_noise", point="receiver_output", chain=None,
              density=2.0e-19, r=R_M):
    sp = mn.RFNoiseSpectrum(density_w_hz=density, f_low_hz=2.1e9, f_high_hz=2.7e9, impedance_ohm=r)
    return nt.source_from_rf_spectrum(sp, source_id=source_id, physical_source=physical, insertion_point=point, chain=chain)


# ------------------------------------------------------------------------------------------------------- R01
def test_r01_sources_reuse_budget_numbers_and_match_independent_oracle(r4):
    Tsys, Gtot, Nin, Nout = budget_oracle()
    so = nt.source_from_stage4(r4, "receiver_output")
    sa = nt.source_from_stage4(r4, "antenna_port")
    b = r4.matched_source_noise_budget
    assert so.physical_source == sa.physical_source == nt.PHYSICAL_STAGE4_THERMAL
    # REUSE: the densities are the budget fields (times the plane impedance), not recomputed
    assert so.psd.density_v2_hz == b.output_noise_psd_w_hz * r4.output_impedance_ohm
    assert sa.psd.density_v2_hz == b.input_noise_psd_w_hz * r4.reference_impedance_ohm
    # independent oracle of the budget
    assert math.isclose(sa.psd.available_power_w, float(Nin), rel_tol=1e-12)
    assert math.isclose(so.psd.available_power_w, float(Nout), rel_tol=1e-12)
    assert math.isclose(so.psd.variance_v2, float(Nout) * R_M, rel_tol=1e-12)
    assert math.isclose(sa.psd.variance_v2, float(Nin) * R_REF, rel_tol=1e-12)
    # project 'peak complex envelope' factor: E|n_v|^2 = 2 R_M N_out, quadrature variance R_M N_out
    assert math.isclose(2.0 * so.psd.variance_v2, r4.output_noise_envelope_mean_square_v2, rel_tol=1e-13)
    assert math.isclose(so.psd.variance_v2, r4.output_noise_quadrature_variance_v2, rel_tol=1e-13)
    assert math.isclose(so.psd.available_power_w, r4.output_noise_power_w, rel_tol=1e-13)
    assert math.isclose(sa.psd.available_power_w, r4.input_noise_power_w, rel_tol=1e-13)
    # band = the Stage 4 equivalent rectangle [f_c -+ B_n/2]
    assert (so.psd.f_low_hz, so.psd.f_high_hz) == (sa.psd.f_low_hz, sa.psd.f_high_hz) == (2.1e9, 2.7e9)
    # the two representations of ONE physical source agree through the chain law
    psd_p, gv, lag = sa.propagation("receiver_output")
    assert math.isclose(psd_p.density_v2_hz, so.psd.density_v2_hz, rel_tol=1e-13)
    assert psd_p.impedance_ohm == R_M and math.isclose(lag, THETA, rel_tol=1e-15)
    assert math.isclose(gv * gv, float(Gtot) * R_M / R_REF, rel_tol=1e-12)


def test_r02_chain_law_equals_stage4_phasor_ratio(r4):
    """The propagation factor and phase lag of the module equal the actual Stage 4 chain computation: output / port phasor."""
    ratio = complex(r4.output_voltage_phasor_v[0] / r4.port_voltage_phasor_v[0])
    sa = nt.source_from_stage4(r4, "antenna_port")
    _, gv, lag = sa.propagation("receiver_output")
    assert math.isclose(gv, abs(ratio), rel_tol=1e-12)
    assert math.isclose(-lag, math.atan2(ratio.imag, ratio.real), rel_tol=1e-12)         # arg out = arg in - theta
    reg = nt.NoiseRegistry(stage4=r4).add(sa)
    (z_ap,) = reg.realize_envelope(FS_ENV, N_ENV, 21, f_ref_hz=F_REF, plane="antenna_port")
    (z_out,) = reg.realize_envelope(FS_ENV, N_ENV, 21, f_ref_hz=F_REF, plane="receiver_output")
    assert np.allclose(z_out.samples_envelope_v, ratio * z_ap.samples_envelope_v, rtol=1e-11,
                       atol=1e-11 * np.abs(z_out.samples_envelope_v).max())
    # complex correlation of the envelopes at the two planes = e^{j theta} / |.| : |rho| = 1 (same physical noise)
    a, b = z_ap.samples_envelope_v, z_out.samples_envelope_v
    rho = np.vdot(a, b) / math.sqrt(np.vdot(a, a).real * np.vdot(b, b).real)
    assert math.isclose(abs(rho), 1.0, rel_tol=1e-12)
    assert math.isclose(np.angle(rho), -THETA, rel_tol=1e-9)


def test_r03_rf_waveform_same_source_correlation_cos_theta(r4):
    """Real waveforms at the two planes of ONE source: sample correlation = cos(theta) exactly (Parseval, derived: the
    output is the input bin by bin times gv e^{-j theta}); rms ratio = gv."""
    sa = nt.source_from_stage4(r4, "antenna_port")
    reg = nt.NoiseRegistry(stage4=r4).add(sa)
    (xa,) = reg.realize_rf(FS_RF, N_RF, 5, plane="antenna_port")
    (xo,) = reg.realize_rf(FS_RF, N_RF, 5, plane="receiver_output")
    a, b = xa.samples_v, xo.samples_v
    rho = np.dot(a, b) / math.sqrt(np.dot(a, a) * np.dot(b, b))
    assert math.isclose(rho, math.cos(THETA), abs_tol=1e-9)
    ratio = abs(complex(r4.output_voltage_phasor_v[0] / r4.port_voltage_phasor_v[0]))
    assert math.isclose(math.sqrt(np.dot(b, b) / np.dot(a, a)), ratio, rel_tol=1e-10)
    assert xo.phase_lag_rad == pytest.approx(THETA) and xa.phase_lag_rad == 0.0 and xo.plane == "receiver_output"
    # SIGN of the lag (cos theta alone is even in theta): a constant phase LAG theta of every component is
    # x_out = gv [cos(theta) x + sin(theta) H{x}], H{cos} = sin (scipy.signal.hilbert imaginary part, exact for this
    # periodic band-limited record) = Re{(x + j H{x}) e^{-j theta}} gv, i.e. the real counterpart of z -> z e^{-j theta}
    import scipy.signal as ssig
    Hx = ssig.hilbert(a).imag
    assert np.allclose(b, ratio * (math.cos(THETA) * a + math.sin(THETA) * Hx), rtol=1e-8, atol=1e-8 * np.abs(b).max())


def test_r04_insertion_point_is_a_representation_choice(r4, r4_zero_phase):
    """The same physical budget noise inserted at the antenna port or at the receiver output gives the same waveform at
    the receiver output: bit-for-rounding for a chain without insertion phase, and a pure rotation e^{-j theta} otherwise."""
    reg_a = nt.NoiseRegistry(stage4=r4_zero_phase).add(nt.source_from_stage4(r4_zero_phase, "antenna_port"))
    reg_o = nt.NoiseRegistry(stage4=r4_zero_phase).add(nt.source_from_stage4(r4_zero_phase, "receiver_output"))
    (xa,) = reg_a.realize_rf(FS_RF, N_RF, 8)
    (xo,) = reg_o.realize_rf(FS_RF, N_RF, 8)
    assert np.allclose(xa.samples_v, xo.samples_v, rtol=1e-9, atol=1e-9 * np.abs(xo.samples_v).max())
    # with the pi/3 insertion phase: z_out(from antenna port) = z_out(inserted at output) e^{-j theta}
    reg_a = nt.NoiseRegistry(stage4=r4).add(nt.source_from_stage4(r4, "antenna_port"))
    reg_o = nt.NoiseRegistry(stage4=r4).add(nt.source_from_stage4(r4, "receiver_output"))
    (za,) = reg_a.realize_envelope(FS_ENV, N_ENV, 8, f_ref_hz=F_REF)
    (zo,) = reg_o.realize_envelope(FS_ENV, N_ENV, 8, f_ref_hz=F_REF)
    assert np.allclose(za.samples_envelope_v, zo.samples_envelope_v * np.exp(-1j * THETA), rtol=1e-9,
                       atol=1e-9 * np.abs(zo.samples_envelope_v).max())
    # backward (input-referred equivalent of a receiver-output source) is the exact inverse map
    (zi,) = reg_o.realize_envelope(FS_ENV, N_ENV, 8, f_ref_hz=F_REF, plane="antenna_port")
    assert math.isclose(zi.psd.variance_v2, r4.input_noise_power_w * R_REF, rel_tol=1e-12)
    ratio = complex(r4.output_voltage_phasor_v[0] / r4.port_voltage_phasor_v[0])
    assert np.allclose(zo.samples_envelope_v, ratio * zi.samples_envelope_v, rtol=1e-9,
                       atol=1e-9 * np.abs(zo.samples_envelope_v).max())


def test_r05_distinct_physical_sources_are_independent_and_draws_do_not_depend_on_the_registry(r4):
    so = nt.source_from_stage4(r4, "receiver_output")
    dec = _declared()
    both = nt.NoiseRegistry().add(so).add(dec)
    alone = nt.NoiseRegistry().add(so)
    xs = both.realize_rf(FS_RF, N_RF, 31)
    (x_alone,) = alone.realize_rf(FS_RF, N_RF, 31)
    assert xs[0].samples_v.tobytes() == x_alone.samples_v.tobytes()            # stream is keyed by the physical source
    a, b = xs[0].samples_v, xs[1].samples_v
    # the same SEED, different physical source: independent (corr SE ~ 1 / sqrt(2 M_eff); the two bands are identical)
    rho = np.dot(a, b) / math.sqrt(np.dot(a, a) * np.dot(b, b))
    assert abs(rho) <= 5.0 / math.sqrt(2.0 * xs[0].n_effective_bins)
    assert xs[0].stream == nt.stream_key(nt.PHYSICAL_STAGE4_THERMAL) != xs[1].stream
    d = hashlib.sha256(b"declared_example_noise").digest()
    assert xs[1].stream == tuple(int.from_bytes(d[4 * i:4 * i + 4], "little") for i in range(4))
    # a standalone realize with the same integer seed would be IDENTICAL for two sources: the registry avoids that
    s1 = nt.realize_rf_noise(so.psd, FS_RF, N_RF, 31)
    s2 = nt.realize_rf_noise(_declared().psd, FS_RF, N_RF, 31)
    g1, g2 = s1.samples_v / s1.expected_rms_v, s2.samples_v / s2.expected_rms_v
    assert np.allclose(g1, g2, rtol=1e-9, atol=1e-9)                           # documented: same seed, same unit draw
    # envelope likewise
    zs = both.realize_envelope(FS_ENV, N_ENV, 31, f_ref_hz=F_REF)
    rho = np.vdot(zs[0].samples_envelope_v, zs[1].samples_envelope_v)
    rho /= math.sqrt(np.vdot(zs[0].samples_envelope_v, zs[0].samples_envelope_v).real
                     * np.vdot(zs[1].samples_envelope_v, zs[1].samples_envelope_v).real)
    assert abs(rho) <= 5.0 / math.sqrt(zs[0].n_effective_bins)


# ------------------------------------------------------------------------------------------------------- R06
def test_r06_budget_equals_realization_over_many_seeds_both_planes_both_representations(r4):
    """Budget-implied vs realized output power: mean over 200 seeds within the Student interval (D2); the seed-to-seed spread
    equals the DERIVED 1 / sqrt(M_eff) (rational M_eff oracle)."""
    S = 200
    so = nt.source_from_stage4(r4, "receiver_output")
    reg = nt.NoiseRegistry(stage4=r4).add(so)
    rel_spread = []
    ov, _ = RZ.bins_exact(so.psd, FS_RF, N_RF)
    me = RZ.m_eff_exact(ov)
    p_out, p_in = [], []
    for s in range(100, 100 + S):
        (x,) = reg.realize_rf(FS_RF, N_RF, s)
        p_out.append(nt.sample_noise_power_w(x))
        (xi,) = reg.realize_rf(FS_RF, N_RF, s, plane="antenna_port")
        p_in.append(np.mean(xi.samples_v ** 2) / R_REF)
    ok, mean, se, tc = RZ.mc_check(p_out, r4.output_noise_power_w)
    assert ok, (mean, se, tc, r4.output_noise_power_w)
    ok, mean, se, tc = RZ.mc_check(p_in, r4.input_noise_power_w)
    assert ok, (mean, se, tc)
    rel = np.std(p_out, ddof=1) / np.mean(p_out)
    assert abs(rel * math.sqrt(me) - 1.0) <= 5.0 / math.sqrt(2.0 * (S - 1))
    # envelope: E|z|^2 = 2 R_M N_out (budget), Var I = Var Q = R_M N_out (budget)
    tot, vi, vq, pw = [], [], [], []
    for s in range(100, 100 + S):
        (e,) = reg.realize_envelope(FS_ENV, N_ENV, s, f_ref_hz=F_REF)
        z = e.samples_envelope_v
        tot.append(np.mean(np.abs(z) ** 2))
        vi.append(np.mean(z.real ** 2))
        vq.append(np.mean(z.imag ** 2))
        pw.append(nt.sample_noise_power_w(e))
    for vals, ref in ((tot, r4.output_noise_envelope_mean_square_v2), (vi, r4.output_noise_quadrature_variance_v2),
                      (vq, r4.output_noise_quadrature_variance_v2), (pw, r4.output_noise_power_w)):
        ok, mean, se, tc = RZ.mc_check(vals, ref)
        assert ok, (mean, se, tc, ref)
    assert e.expected_mean_square_v2 == pytest.approx(r4.output_noise_envelope_mean_square_v2, rel=1e-13)
    assert e.expected_quadrature_variance_v2 == pytest.approx(r4.output_noise_quadrature_variance_v2, rel=1e-13)


def test_r07_sum_of_independent_sources(r4):
    so = nt.source_from_stage4(r4, "receiver_output")
    dec = _declared()
    reg = nt.NoiseRegistry(stage4=r4).add(so).add(dec)
    parts = reg.realize_rf(FS_RF, N_RF, 77)
    tot = nt.sum_realizations(parts)
    assert np.array_equal(tot.samples_v, parts[0].samples_v + parts[1].samples_v)
    assert tot.source_ids == ("stage4_thermal@receiver_output", "declared_example")
    assert math.isclose(tot.expected_variance_v2, parts[0].expected_variance_v2 + parts[1].expected_variance_v2, rel_tol=1e-14)
    vals = []
    for s in range(300, 400):
        t_ = nt.sum_realizations(reg.realize_rf(FS_RF, N_RF, s))
        vals.append(np.mean(t_.samples_v ** 2))
    ok, mean, se, tc = RZ.mc_check(vals, tot.expected_variance_v2)
    assert ok, (mean, se, tc)
    # refusals: the same physical source twice, different band, different plane, mixed kinds
    with pytest.raises(nt.NoiseDoubleCountingRefusal) as ei:
        nt.sum_realizations([parts[0], parts[0]])
    assert ei.value.parameter == "physical_source"
    other = nt.NoiseRegistry().add(_declared()).realize_rf(FS_RF, N_RF, 1, plane="receiver_output")[0]
    ap = nt.NoiseRegistry().add(_declared(chain=r4.config.chain)).realize_rf(FS_RF, N_RF, 1, plane="antenna_port")[0]
    with pytest.raises(nt.NoiseTimeRefusal):
        nt.sum_realizations([parts[0], ap])
    sp2 = mn.RFNoiseSpectrum(density_w_hz=1e-19, f_low_hz=2.2e9, f_high_hz=2.6e9, impedance_ohm=R_M)
    d2 = nt.source_from_rf_spectrum(sp2, source_id="d2", physical_source="d2_noise")
    x2 = nt.NoiseRegistry().add(d2).realize_rf(FS_RF, N_RF, 1)[0]
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.sum_realizations([parts[0], x2])
    assert ei.value.parameter == "psd"
    env = reg.realize_envelope(FS_ENV, N_ENV, 1, f_ref_hz=F_REF)
    with pytest.raises(nt.NoiseTimeRefusal):
        nt.sum_realizations([parts[0], env[1]])
    with pytest.raises(nt.NoiseTimeRefusal):
        nt.sum_realizations([])
    del other


# ------------------------------------------------------------------------------------------------------- R08
def test_r08_double_counting_rule_n1_antenna_port_and_receiver_output(r4):
    sa = nt.source_from_stage4(r4, "antenna_port")
    so = nt.source_from_stage4(r4, "receiver_output")
    reg = nt.NoiseRegistry(stage4=r4).add(sa)
    with pytest.raises(nt.NoiseDoubleCountingRefusal) as ei:
        reg.add(so)
    assert ei.value.parameter == "physical_source" and "N1" in str(ei.value)
    assert len(reg.sources) == 1                                  # the refused source was NOT inserted
    # the same source id twice (different physical) is a plain refusal naming source_id
    reg.add(_declared(source_id="x", physical="p1"))
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        reg.add(_declared(source_id="x", physical="p2"))
    assert ei.value.parameter == "source_id" and not isinstance(ei.value, nt.NoiseDoubleCountingRefusal)
    # a different physical source at the same insertion point is allowed (independent)
    reg.add(_declared(source_id="y", physical="p3"))
    assert len(reg.sources) == 3
    # a declared spectrum may not impersonate or duplicate the Stage 4 contribution
    sp = mn.RFNoiseSpectrum(density_w_hz=1e-19, f_low_hz=2.1e9, f_high_hz=2.7e9, impedance_ohm=R_M)
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.source_from_rf_spectrum(sp, source_id="s", physical_source=nt.PHYSICAL_STAGE4_THERMAL)
    assert ei.value.parameter == "physical_source"
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.source_from_rf_spectrum(mn.rf_noise_from_stage4(r4), source_id="s", physical_source="q")
    assert ei.value.parameter == "spectrum"
    with pytest.raises(TypeError):
        nt.source_from_rf_spectrum(sp, source_id="s")                     # physical_source is a REQUIRED keyword


def test_r09_rule_n2_stage5_bridge_overlap(r4):
    mixer = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
    cfg5 = s5.Stage5Config(T44._cfg4(), mixer, noise_from_stage4=True)
    sa = nt.source_from_stage4(r4, "antenna_port")
    with pytest.raises(nt.NoiseDoubleCountingRefusal) as ei:
        nt.NoiseRegistry(stage4=r4, stage5=cfg5).add(sa)
    assert ei.value.parameter == "allow_stage5_bridge_overlap" and "N2" in str(ei.value)
    reg = nt.NoiseRegistry(stage4=r4, stage5=cfg5, allow_stage5_bridge_overlap=True).add(sa)      # explicit flag
    assert len(reg.sources) == 1
    reg.realize_rf(FS_RF, N_RF, 1)
    # the flag without a bridge, or without a Stage 4 thermal source, changes nothing and is refused (rule C6 analogue)
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.NoiseRegistry(allow_stage5_bridge_overlap=True)
    assert ei.value.parameter == "allow_stage5_bridge_overlap"
    cfg5_unbridged = s5.Stage5Config(T44._cfg4(), mixer, noise=mn.MixerNoiseConfig(additive_density_v2_hz=1e-18,
                                                                                  additive_band_hz=1e6),
                                     allow_unbridged_stage4_noise=True)
    with pytest.raises(nt.NoiseTimeRefusal):
        nt.NoiseRegistry(stage5=cfg5_unbridged, allow_stage5_bridge_overlap=True)
    nt.NoiseRegistry(stage4=r4, stage5=cfg5_unbridged).add(sa)                                    # no bridge: allowed
    reg2 = nt.NoiseRegistry(stage4=r4, stage5=cfg5, allow_stage5_bridge_overlap=True, allow_unrealized_stage4_noise=False)
    reg2.add(_declared())
    with pytest.raises(nt.NoiseDoubleCountingRefusal):               # N3: Stage 4 budget realized by nobody
        reg2.realize_rf(FS_RF, N_RF, 1)
    # type checks
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.NoiseRegistry(stage5=T44._cfg4())
    assert ei.value.parameter == "stage5"


def test_r10_rule_n3_stage4_budget_never_dropped_silently(r4):
    reg = nt.NoiseRegistry(stage4=r4).add(_declared())
    with pytest.raises(nt.NoiseDoubleCountingRefusal) as ei:
        reg.realize_rf(FS_RF, N_RF, 1)
    assert ei.value.parameter == "allow_unrealized_stage4_noise" and "N3" in str(ei.value)
    with pytest.raises(nt.NoiseDoubleCountingRefusal):
        reg.realize_envelope(FS_ENV, N_ENV, 1, f_ref_hz=F_REF)
    ok = nt.NoiseRegistry(stage4=r4, allow_unrealized_stage4_noise=True).add(_declared())
    assert len(ok.realize_rf(FS_RF, N_RF, 1)) == 1                   # explicit set-aside
    # the flag with nothing to set aside is refused
    r_nonoise = T44._run(T44._cfg4(noise=None))
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.NoiseRegistry(stage4=r_nonoise, allow_unrealized_stage4_noise=True).add(_declared()).realize_rf(FS_RF, N_RF, 1)
    assert ei.value.parameter == "allow_unrealized_stage4_noise"
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.NoiseRegistry(stage4=r4, allow_unrealized_stage4_noise=True).add(nt.source_from_stage4(r4, "antenna_port")) \
            .realize_rf(FS_RF, N_RF, 1)
    assert ei.value.parameter == "allow_unrealized_stage4_noise"
    # a registry without Stage 4 context accepts a declared source alone
    assert len(nt.NoiseRegistry().add(_declared()).realize_rf(FS_RF, N_RF, 1)) == 1
    with pytest.raises(nt.NoiseTimeRefusal) as ei:
        nt.NoiseRegistry().realize_rf(FS_RF, N_RF, 1)
    assert ei.value.parameter == "sources"


def test_r11_source_construction_refusals(r4):
    R = nt.NoiseTimeRefusal
    # matched-source predicate inherited from the Stage 4 bridge (q_m != 1), no noise block, B_n = 0, no centre
    r_mm = T44._run(T44._cfg4(ant=T44._ant(10.0, mismatch=0.5)))
    for bad in (r_mm, T44._run(T44._cfg4(noise=None)), T44._run(T44._cfg4(noise=T43._noise(B=0.0, fc=None)))):
        for point in nt.PLANES:
            with pytest.raises(R) as ei:
                nt.source_from_stage4(bad, point)
            assert ei.value.parameter == "stage4_result"
    r_nc = T44._run(T44._cfg4(noise=dataclasses.replace(r4.config.noise, passband_center_hz=None)))
    with pytest.raises(R) as ei:
        nt.source_from_stage4(r_nc, "receiver_output")
    assert "centre" in str(ei.value) or "center" in str(ei.value)
    s_ok = nt.source_from_stage4(r_nc, "antenna_port", passband_center_hz=2.4e9)
    assert (s_ok.psd.f_low_hz, s_ok.psd.f_high_hz) == (2.1e9, 2.7e9)
    with pytest.raises(R) as ei:
        nt.source_from_stage4("r4", "antenna_port")
    assert ei.value.parameter == "stage4_result"
    with pytest.raises(R) as ei:
        nt.source_from_stage4(r4, "mixer_input")
    assert ei.value.parameter == "insertion_point"
    # a source built from ANOTHER Stage 4 budget is refused by the registry
    r_other = T44._run(T44._cfg4(noise=T43._noise(B=400e6)))
    with pytest.raises(R) as ei:
        nt.NoiseRegistry(stage4=r4).add(nt.source_from_stage4(r_other, "receiver_output"))
    assert ei.value.parameter == "stage4_result"
    # propagation without a chain link is refused, never guessed
    reg = nt.NoiseRegistry().add(_declared())
    with pytest.raises(R) as ei:
        reg.realize_rf(FS_RF, N_RF, 1, plane="antenna_port")
    assert ei.value.parameter == "plane"
    linked = nt.NoiseRegistry().add(_declared(chain=r4.config.chain))
    (x,) = linked.realize_rf(FS_RF, N_RF, 1, plane="antenna_port")
    assert x.psd.impedance_ohm == R_REF
    assert math.isclose(x.psd.variance_v2, _declared().psd.variance_v2 / (float(budget_oracle()[1]) * R_M / R_REF),
                        rel_tol=1e-12)
    for kw in ({"source_id": ""}, {"physical_source": ""}, {"insertion_point": "elsewhere"}, {"origin": "x"}, {"link": 3}):
        base = dict(source_id="a", physical_source="b", insertion_point="receiver_output",
                    psd=nt.FlatBandNoisePSD(1.0, 1.0, 2.0, 1.0))
        base.update(kw)
        with pytest.raises(R):
            nt.NoiseSource(**base)
    with pytest.raises(R):
        nt.NoiseRegistry().add("source")
    with pytest.raises(R):
        nt.NoiseRegistry(stage4="x")
    with pytest.raises(R):
        nt.NoiseRegistry(allow_unrealized_stage4_noise=1)
    with pytest.raises(R):
        nt.ChainLink.from_chain("chain")
    with pytest.raises(R):
        nt.FlatBandNoisePSD.from_rf_spectrum("psd")
    with pytest.raises(R):
        nt.sample_noise_power_w("x")


def test_r12_mixing_and_other_noise_are_not_provided():
    """Scope guard: E4 provides no mixing, filtering, phase noise, 1/f noise or clutter (names absent from the module)."""
    names = " ".join(dir(nt)).lower()
    for forbidden in ("mix(", "phase_noise", "flicker", "clutter", "if_filter"):
        assert forbidden not in names
    assert "NOT mixing" in nt.SCOPE and "clutter" in nt.SCOPE


# ------------------------------------------------------------------------------------------------------- R13
def _tagged(real, tag):
    """The same realization relabelled as another physical source, so that ONLY the field under test can trigger a refusal
    (rule N1 would otherwise fire first for two draws of the standalone 'rf' / 'env' source)."""
    return dataclasses.replace(real, physical_sources=(tag,), source_ids=(tag,))


def test_r13_sum_realizations_refuses_each_inconsistent_grid_field_separately():
    """E4-R01: every guard of sum_realizations is exercised ALONE (same band, same impedance, distinct physical ids), so a
    regression of one comparison (f_ref, t0, fs, n, plane) cannot be masked by another check (e.g. the PSD / impedance one).
    Positive control first: the unmodified pair is summed and its samples add exactly."""
    psd = nt.FlatBandNoisePSD(2.0e-19 * R_M, 2.1e9, 2.7e9, R_M)
    base = dict(t0_s=0.0, plane="receiver_output")
    a = _tagged(nt.realize_rf_noise(psd, FS_RF, N_RF, 1, **base), "a")
    b = _tagged(nt.realize_rf_noise(psd, FS_RF, N_RF, 2, **base), "b")
    assert np.array_equal(nt.sum_realizations([a, b]).samples_v, a.samples_v + b.samples_v)
    cases = {
        "t0": dict(t0_s=1.0e-6),
        "fs": dict(fs=6.5e9),
        "n": dict(n=N_RF * 2),
        "plane": dict(plane="antenna_port"),
    }
    for field, kw in cases.items():
        args = dict(fs=FS_RF, n=N_RF, **base)
        args.update(kw)
        c = _tagged(nt.realize_rf_noise(psd, args["fs"], args["n"], 3, t0_s=args["t0_s"], plane=args["plane"]), "c")
        assert c.psd == a.psd                      # same band, density and impedance: ONLY `field` differs
        with pytest.raises(nt.NoiseTimeRefusal) as ei:
            nt.sum_realizations([a, c])
        assert ei.value.parameter == "realizations", field
        assert not isinstance(ei.value, nt.NoiseDoubleCountingRefusal)
    # envelope: same fields plus the common reference carrier
    e1 = _tagged(nt.realize_envelope_noise(psd, FS_ENV, N_ENV, 1, f_ref_hz=F_REF), "e1")
    e2 = _tagged(nt.realize_envelope_noise(psd, FS_ENV, N_ENV, 2, f_ref_hz=F_REF), "e2")
    assert np.array_equal(nt.sum_realizations([e1, e2]).samples_envelope_v, e1.samples_envelope_v + e2.samples_envelope_v)
    ecases = {
        "f_ref_hz": (dict(f_ref_hz=F_REF + 1.0e6), "f_ref_hz"),
        "t0": (dict(t0_s=1.0e-6), "realizations"),
        "fs": (dict(fs_hz=1.1e9), "realizations"),
        "n": (dict(n=N_ENV * 2), "realizations"),
        "plane": (dict(plane="antenna_port"), "realizations"),
    }
    for field, (kw, param) in ecases.items():
        args = dict(fs_hz=FS_ENV, n=N_ENV, f_ref_hz=F_REF, t0_s=0.0, plane="receiver_output")
        args.update(kw)
        c = _tagged(nt.realize_envelope_noise(psd, args["fs_hz"], args["n"], 3, f_ref_hz=args["f_ref_hz"],
                                              t0_s=args["t0_s"], plane=args["plane"]), "c")
        assert c.psd == e1.psd
        with pytest.raises(nt.NoiseTimeRefusal) as ei:
            nt.sum_realizations([e1, c])
        assert ei.value.parameter == param, field


def test_r14_stage5_overlap_flag_without_a_stage4_thermal_source_is_refused_at_realize_time(r4):
    """E4-R01 (validate() branch): a registry that carries the Stage 5.5 bridge and the flag allow_stage5_bridge_overlap=True
    is constructible, but with NO Stage 4 thermal source (declared-only, no stage4) the flag changes nothing and every
    realize_* refuses it, naming the flag (analogue of rule C6). With the Stage 4 thermal source present it is accepted."""
    mixer = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
    cfg5 = s5.Stage5Config(T44._cfg4(), mixer, noise_from_stage4=True)
    reg = nt.NoiseRegistry(stage5=cfg5, allow_stage5_bridge_overlap=True).add(_declared())
    for call in (lambda: reg.realize_rf(FS_RF, N_RF, 1), lambda: reg.realize_envelope(FS_ENV, N_ENV, 1, f_ref_hz=F_REF)):
        with pytest.raises(nt.NoiseTimeRefusal) as ei:
            call()
        assert ei.value.parameter == "allow_stage5_bridge_overlap"
        assert not isinstance(ei.value, nt.NoiseDoubleCountingRefusal)
    ok = nt.NoiseRegistry(stage4=r4, stage5=cfg5, allow_stage5_bridge_overlap=True)
    ok.add(nt.source_from_stage4(r4, "receiver_output"))
    assert len(ok.realize_rf(FS_RF, N_RF, 1)) == 1
