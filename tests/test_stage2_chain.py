"""Stage 2, increment 2.4 — integration: Generator -> TX amplifier -> complex envelope -> antenna. SYNTHETIC.

Predictions C1-C12 (written and committed before the first run): docs/reviews/2.4_chain_validation.md.
These are the Stage 2 integration tests (gate criterion F: integration with the preceding block, Stage 1).
Oracles independent of fmcwsim.tx_chain: the Stage 1 generator itself for frequency and phase, formulas written in
this file from the definitions for the signal and the powers, and the separately validated blocks for the
composition check (C8). Nothing here involves range, propagation, a target or a receiver.
"""
import math
import warnings

import numpy as np
import pytest

from fmcwsim import antenna as an
from fmcwsim import transmitter as tx
from fmcwsim import tx_chain as ch
from fmcwsim import waveform as wf

EPS = np.finfo(float).eps
TWO_PI = 2.0 * math.pi
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)     # EXAMPLE values
ANT = an.AntennaConfig(directivity_dbi=20.0, efficiency=0.8)    # EXAMPLE values
A_IN = 0.3
FS = 40e3
T_GRID = np.arange(-int(0.05 * FS), int(0.05 * FS)) / FS


def _gens():
    return [("sawtooth", wf.make_waveform(wf.example_scaled("sawtooth")), ("vco", "reset")),
            ("triangle", wf.make_waveform(wf.example_scaled("triangle")), ("vco", "reset")),
            ("cw", wf.example_cw_scaled(), ("vco",)),
            ("sfcw", wf.example_sfcw_scaled(), ("continuous", "coherent", "reset"))]


def _cases():
    for name, g, models in _gens():
        for m in models:
            yield name, g, m


def test_c1_c2_frequency_identical_and_phase_offset_is_the_insertion_phase():
    """C1: f_chain = f_gen bit for bit. C2: phi_chain - phi_gen = theta to eps (|phi| + |theta|); the antenna adds
    no phase (a chain with and without a directive lossy antenna has bit-identical phase)."""
    for name, g, m in _cases():
        c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
        assert np.array_equal(c.inst_frequency(T_GRID), g.inst_frequency(T_GRID)), (name, m)
        for phi0 in (0.0, -1.3):
            pg = g.phase(T_GRID, model=m, phi0=phi0)
            pc = c.phase(T_GRID, model=m, phi0=phi0)
            assert np.all(np.abs(pc - pg - TXC.phase_rad) <= EPS * (np.abs(pg) + abs(TXC.phase_rad))), (name, m)
            iso = ch.TransmitChain(g, TXC, None, A_in=A_IN)
            assert np.array_equal(pc, iso.phase(T_GRID, model=m, phi0=phi0)), (name, m)


def test_c3_rf_signal_equals_formula_from_the_generator_phase():
    """C3: s_chain = g A_in (cos phi_gen cos theta - sin phi_gen sin theta), budget of increment 2.1:
    g A [eps (|phi| + |theta|) + 8 eps]."""
    gA = 10 ** (TXC.gain_db / 20) * A_IN
    th = TXC.phase_rad
    for name, g, m in _cases():
        c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
        ph = g.phase(T_GRID, model=m, phi0=0.4)
        ref = gA * (np.cos(ph) * math.cos(th) - np.sin(ph) * math.sin(th))
        s = c.signal(T_GRID, fs=FS, model=m, phi0=0.4)
        assert np.all(np.abs(s - ref) <= gA * (EPS * (np.abs(ph) + abs(th)) + 8 * EPS)), (name, m)


def test_c4_c9_rf_and_envelope_representations_agree_in_signal_and_power():
    """C4: Re{s_hat exp(j 2 pi f_c t)} = s_chain, |s_hat| = A_out (budget of 2.2).
    C9: p(t) = s^2 / R = |s_hat|^2 / (2R) + Re{s_hat^2 exp(j 4 pi f_c t)} / (2R); the first term is P_t at every
    instant, the second is the double-frequency ripple. Tolerance of the first term, 8 eps relative (review 2.4
    G-9: | |s_hat| / A_out - 1 | <= ~1.5 eps from cos^2 + sin^2 and the square root, squared <= 3 eps, plus the
    division and the comparison with P_t = A_out^2/(2R) computed separately: <= 5 eps; measured 3.5 eps).
    Pointwise tolerance of the identity: P_t [16 eps (|phi| + 2 pi f_c |t|) + 32 eps] (phase rounding of twice the
    C4 budget; |dp/dphi| <= 2 P_t)."""
    for name, g, m in _cases():
        c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
        b = c.budget()
        s = c.signal(T_GRID, fs=FS, model=m, phi0=-0.6)
        ph = np.abs(c.phase(T_GRID, model=m, phi0=-0.6))
        for fc in (tx.reference_frequency(g, "start"), tx.reference_frequency(g, "centre")):
            env = c.complex_envelope(T_GRID, fc, strict=False, model=m, phi0=-0.6)
            car = TWO_PI * fc * np.abs(T_GRID)
            rec = (env * np.exp(1j * TWO_PI * (fc * T_GRID))).real              # written here, not real_from_envelope
            assert np.all(np.abs(rec - s) <= b.A_out * (4 * EPS * (ph + car) + 8 * EPS)), (name, m, fc)
            assert np.all(np.abs(np.abs(env) - b.A_out) <= 2 * EPS * b.A_out), (name, m, fc)
            p_env = np.abs(env) ** 2 / (2 * b.R_load)
            assert np.all(np.abs(p_env - b.P_t) <= 8 * EPS * b.P_t), (name, m, fc)
            ripple = (env * env * np.exp(1j * 2 * TWO_PI * (fc * T_GRID))).real / (2 * b.R_load)
            p_rf = s * s / b.R_load
            assert np.all(np.abs(p_rf - (p_env + ripple)) <= b.P_t * (16 * EPS * (ph + car) + 32 * EPS)), (name, m, fc)
            assert np.array_equal(c.envelope_frequency(T_GRID, fc), g.inst_frequency(T_GRID) - fc)


def test_c5_power_budget_against_the_definitions():
    """C5: P_in = A^2/(2R); P_t = G_PA P_in; P_rad = eta P_t; P_loss = (1 - eta) P_t; EIRP = eta D P_t;
    EIRP[dBm] = P_in[dBm] + G_PA[dB] + D[dBi] + 10 log10(eta). Oracle: arithmetic written here. Tolerances: rel
    16 eps (at most six rounded factors), 1e-11 dB. The 16 eps holds on this grid; the relative error of 10**(x/10)
    grows with |x| (the verifier measured up to 17 eps for P_t and 21 eps for the EIRP at +-200 dB; finding Y7). Anchor by hand: 0.3 V, 50 ohm, 13 dB, 20 dBi, 0.8 ->
    P_t = 17.957 mW, P_rad = 14.366 mW, P_loss = 3.591 mW, EIRP = 1.4366 W = 31.573 dBm."""
    g = wf.example_cw_scaled()
    for gpa in (-20.0, 0.0, 13.0, 40.0):
        for d_dbi, eta in ((0.0, 1.0), (20.0, 0.8), (44.15, 0.05)):
            for R, A in ((50.0, 0.3), (75.0, 2.0), (1e3, 1e-3)):
                b = ch.TransmitChain(g, tx.TxConfig(gain_db=gpa, phase_rad=-0.2, R_load=R),
                                     an.AntennaConfig(d_dbi, eta), A_in=A).budget()
                p_in = A * A / (2 * R)
                p_t = p_in * 10 ** (gpa / 10)
                D = 10 ** (d_dbi / 10)
                key = (gpa, d_dbi, eta, R)
                assert b.R_load == R and b.A_in == A and b.gain_pa_db == gpa and b.efficiency == eta, key
                assert b.directivity_dbi == d_dbi
                assert math.isclose(b.A_out, A * 10 ** (gpa / 20), rel_tol=4 * EPS), key
                assert math.isclose(b.P_in, p_in, rel_tol=4 * EPS), key
                assert math.isclose(b.P_t, p_t, rel_tol=16 * EPS), key
                assert math.isclose(b.P_rad, eta * p_t, rel_tol=16 * EPS), key
                assert math.isclose(b.P_rad + b.P_loss, b.P_t, rel_tol=4 * EPS) and b.P_rad <= b.P_t, key
                assert math.isclose(b.eirp, eta * D * p_t, rel_tol=16 * EPS), key
                assert abs(b.gain_t_dbi - (d_dbi + 10 * math.log10(eta))) <= 1e-12, key
                dbm_in = 10 * math.log10(p_in / 1e-3)
                assert abs(b.dbm("P_in") - dbm_in) <= 1e-11, key
                assert abs(b.dbm("P_t") - (dbm_in + gpa)) <= 1e-11, key
                assert abs(b.dbm("P_rad") - (dbm_in + gpa + 10 * math.log10(eta))) <= 1e-11, key
                assert abs(b.dbm("eirp") - (dbm_in + gpa + d_dbi + 10 * math.log10(eta))) <= 1e-11, key
    b = ch.TransmitChain(g, TXC, ANT, A_in=A_IN).budget()
    assert abs(b.P_t * 1e3 - 17.957) <= 5e-4 and abs(b.P_rad * 1e3 - 14.366) <= 5e-4
    assert abs(b.P_loss * 1e3 - 3.591) <= 5e-4 and abs(b.eirp - 1.4366) <= 5e-5 and abs(b.dbm("eirp") - 31.573) <= 5e-4
    with pytest.raises(ValueError):
        b.dbm("A_out")
    # review 2.4 G-1: dbm('P_loss') against arithmetic; the default input amplitude is 1 V (peak)
    assert abs(b.dbm("P_loss") - (10 * math.log10(0.9) + 13.0 + 10 * math.log10(1 - 0.8))) <= 1e-11
    d = ch.TransmitChain(g).budget()
    assert d.A_in == 1.0 and d.P_in == 1.0 / 100.0 and d.gain_pa_db == 0.0 and d.directivity_dbi == 0.0
    # review 2.4 G-5: a power of 0 W has no dBm value: explicit ValueError (not "math domain error")
    with pytest.raises(ValueError, match="no dBm value"):
        d.dbm("P_loss")
    with pytest.raises(ValueError, match="no dBm value"):
        ch.TransmitChain(g, TXC, ANT, A_in=0.0).budget().dbm("eirp")


def test_c6_c7_power_is_waveform_independent_and_waveform_is_power_independent():
    """C6: same A_in and configurations -> identical budget (==) for the four waveforms (constant envelope).
    C7: changing G_PA, D, eta, R_load, A_in leaves f and phase bit-identical and scales the signal by the amplitude
    ratio (2 eps relative)."""
    budgets = [ch.TransmitChain(g, TXC, ANT, A_in=A_IN).budget() for _, g, _ in _gens()]
    assert all(b == budgets[0] for b in budgets)
    for name, g, m in _cases():
        a = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
        b = ch.TransmitChain(g, tx.TxConfig(gain_db=-4.0, phase_rad=0.7, R_load=75.0), an.AntennaConfig(3.0, 0.2), A_in=1.7)
        assert np.array_equal(a.inst_frequency(T_GRID), b.inst_frequency(T_GRID)), (name, m)
        assert np.array_equal(a.phase(T_GRID, model=m), b.phase(T_GRID, model=m)), (name, m)
        sa, sb = a.signal(T_GRID, fs=FS, model=m), b.signal(T_GRID, fs=FS, model=m)
        k = b.budget().A_out / a.budget().A_out
        assert np.all(np.abs(sb - k * sa) <= 4 * EPS * np.abs(k * sa) + 1e-300), (name, m)


def test_c8_chain_equals_the_blocks_composed_by_hand():
    """C8: the chain adds no arithmetic: every quantity is bit-identical to the separately validated blocks
    (regression of the 2.1, 2.2 and 2.3 behaviour through the chain)."""
    for name, g, m in _cases():
        c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
        T = tx.Transmitter(g, TXC, A_in=A_IN)
        a = an.TransmitAntenna(T, ANT)
        fc = tx.reference_frequency(g, "centre")
        assert np.array_equal(c.signal(T_GRID, fs=FS, model=m, phi0=0.3), T.signal(T_GRID, fs=FS, model=m, phi0=0.3))
        assert np.array_equal(c.phase(T_GRID, model=m), T.phase(T_GRID, model=m))
        assert np.array_equal(c.complex_envelope(T_GRID, fc, strict=False, model=m),
                              T.complex_envelope(T_GRID, fc, strict=False, model=m))
        b = c.budget()
        assert (b.P_in, b.P_t, b.P_rad, b.P_loss, b.eirp, b.A_out) == (T.P_in, T.P_t, a.P_rad, a.P_loss, a.eirp, T.A_out)
        assert b.gain_t_dbi == ANT.gain_dbi and c.t_lim == g.t_lim and c.waveform is g
        # review 2.4 G-2: all twelve fields (this is a WIRING check, true by construction: the chain is built from
        # these blocks; the independent oracles are C1-C5, C9, C10)
        assert (b.R_load, b.A_in, b.gain_pa_db, b.efficiency, b.directivity_dbi) == \
            (TXC.R_load, A_IN, TXC.gain_db, ANT.efficiency, ANT.directivity_dbi)


def test_c10_limiting_cases():
    """C10: unity chain = generator (bit-identical signal; EIRP = P_rad = P_t = P_in). A_in = 0: zero powers and
    signal, frequency and phase unchanged. eta = 1: no loss. D = 0 dBi: EIRP = P_rad."""
    for name, g, m in _cases():
        u = ch.TransmitChain(g, None, None, A_in=0.25)
        assert np.array_equal(u.signal(T_GRID, fs=FS, model=m), g.signal(T_GRID, A=0.25, fs=FS, model=m)), (name, m)
        b = u.budget()
        assert b.eirp == b.P_rad == b.P_t == b.P_in == 0.25 ** 2 / 100.0 and b.P_loss == 0.0 and b.gain_t_dbi == 0.0
        z = ch.TransmitChain(g, TXC, ANT, A_in=0.0)
        bz = z.budget()
        assert (bz.P_in, bz.P_t, bz.P_rad, bz.P_loss, bz.eirp) == (0.0, 0.0, 0.0, 0.0, 0.0)
        assert np.all(z.signal(T_GRID, fs=FS, model=m) == 0.0)
        assert np.array_equal(z.inst_frequency(T_GRID), g.inst_frequency(T_GRID))
        assert np.array_equal(z.phase(T_GRID, model=m), g.phase(T_GRID, model=m) + TXC.phase_rad)
    g = wf.example_cw_scaled()
    assert ch.TransmitChain(g, TXC, an.AntennaConfig(20.0, 1.0), A_in=A_IN).budget().P_loss == 0.0
    b = ch.TransmitChain(g, TXC, an.AntennaConfig(0.0, 0.6), A_in=A_IN).budget()
    assert b.eirp == b.P_rad


def test_c11_powers_scale_inversely_with_the_reference_impedance():
    """C11: fixed A_in: every power scales as 1 / R_load (50 -> 75 ohm: x 2/3, rel 8 eps); gains and waveform
    unchanged."""
    g = wf.make_waveform(wf.example_scaled("triangle"))
    b50 = ch.TransmitChain(g, tx.TxConfig(13.0, 0.7, 50.0), ANT, A_in=A_IN).budget()
    b75 = ch.TransmitChain(g, tx.TxConfig(13.0, 0.7, 75.0), ANT, A_in=A_IN).budget()
    for nm in ("P_in", "P_t", "P_rad", "P_loss", "eirp"):
        assert math.isclose(getattr(b75, nm), getattr(b50, nm) * 50.0 / 75.0, rel_tol=8 * EPS), nm
    assert b75.A_out == b50.A_out and b75.gain_t_dbi == b50.gain_t_dbi and b75.gain_pa_db == b50.gain_pa_db


def test_c12_refusals_of_the_blocks_are_inherited():
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
    coarse = np.arange(0, 50) / (1.5 * g.f_max)
    with pytest.raises(ValueError):
        c.signal(coarse)
    with pytest.raises(ValueError):
        c.signal(T_GRID, fs=1.9 * g.f_max)
    with pytest.raises(ValueError):
        c.complex_envelope(np.arange(400) / (0.99 * (g.f_max - g.f_min)), tx.reference_frequency(g, "centre"))
    with pytest.raises(ValueError):
        c.phase(np.array([g.t_lim]))
    with pytest.raises(TypeError):
        c.signal(np.array([0.0, 1j]), strict=False)
    with pytest.raises(ValueError):
        c.complex_envelope(T_GRID, -1.0)
    t = np.array([0.0, np.nan, 1e-4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = c.signal(t, strict=False)
    assert np.isnan(s[1]) and np.all(np.isfinite(s[[0, 2]]))
    for bad_tx in (an.AntennaConfig(), 13.0, {"gain_db": 13.0}):
        with pytest.raises(TypeError):
            ch.TransmitChain(g, bad_tx, ANT)
    for bad_ant in (tx.TxConfig(), 20.0):
        with pytest.raises(TypeError):
            ch.TransmitChain(g, TXC, bad_ant)
    with pytest.raises(TypeError):
        ch.TransmitChain(wf.example_scaled("sawtooth"), TXC, ANT)        # a ChirpConfig is not a Waveform
    with pytest.raises(ValueError):
        ch.TransmitChain(g, TXC, ANT, A_in=-1.0)
    # review 2.4 G-1: a passed fs is forwarded to the envelope guard (fine grid, too-low declared fs)
    with pytest.raises(ValueError):
        c.complex_envelope(T_GRID, tx.reference_frequency(g, "centre"), fs=0.99 * (g.f_max - g.f_min))
    c.complex_envelope(T_GRID, tx.reference_frequency(g, "centre"), fs=FS)
    lab = ch.TransmitChain(wf.make_waveform(wf.example_lab_like()), TXC, ANT, A_in=A_IN)
    with pytest.raises(ValueError):
        lab.signal(np.arange(2000) / 600e6)                               # GHz carrier not sampled
    env = lab.complex_envelope(np.arange(2000) / 600e6, tx.reference_frequency(lab.waveform, "centre"), fs=600e6)
    assert np.all(np.abs(np.abs(env) - lab.budget().A_out) <= 2 * EPS * lab.budget().A_out)


# ---- added in the resolution of review 2.4 (docs/reviews/2.4_skeptic_review.md, G-3, G-4, G-10) ------------------
def test_g3_g4_chain_blocks_are_read_only_and_extreme_gains_are_refused():
    """G-3: the chain's transmitter and antenna cannot be replaced (a replaced transmitter would leave the antenna
    bound to the old one). G-4: gains that are finite in dB but overflow or underflow float64 powers are refused at
    construction with ValueError (before: OverflowError at use, NaN P_loss, or P_t = 0 silently)."""
    g = wf.example_cw_scaled()
    c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
    with pytest.raises(AttributeError):
        c.transmitter = tx.Transmitter(g, tx.TxConfig(gain_db=0.0), A_in=A_IN)
    with pytest.raises(AttributeError):
        c.antenna = an.TransmitAntenna(c.transmitter, an.AntennaConfig())
    assert c.antenna.transmitter is c.transmitter
    for gdb in (6200.0, 3100.0, -3300.0, -6200.0):
        with pytest.raises(ValueError):
            ch.TransmitChain(g, tx.TxConfig(gain_db=gdb), ANT, A_in=A_IN)
        with pytest.raises(ValueError):
            ch.TransmitChain(g, tx.TxConfig(gain_db=gdb), None, A_in=A_IN)
    with pytest.raises(ValueError):
        ch.TransmitChain(g, tx.TxConfig(gain_db=100.0), an.AntennaConfig(3050.0, 0.5), A_in=A_IN)   # EIRP overflows
    b = ch.TransmitChain(g, tx.TxConfig(gain_db=300.0), an.AntennaConfig(100.0, 1e-6), A_in=A_IN).budget()
    assert math.isfinite(b.eirp) and b.eirp > 0                                    # large but representable: accepted


def test_g10_cascaded_amplifier_stages_through_the_chain():
    """G-10: a cascade of TX stages (tx.cascade) used as the chain's amplifier: dB gains and insertion phases add,
    each stage counted once in P_t and in the EIRP; the phase offset is the summed theta."""
    st = tx.cascade(tx.TxConfig(gain_db=20.0, phase_rad=0.4), tx.TxConfig(gain_db=-6.5, phase_rad=-1.1),
                    tx.TxConfig(gain_db=3.0, phase_rad=5.0))
    for name, g, m in _cases():
        c = ch.TransmitChain(g, st, ANT, A_in=A_IN)
        b = c.budget()
        p_in = A_IN * A_IN / 100.0
        assert math.isclose(b.P_t, p_in * 10 ** 1.65, rel_tol=16 * EPS), (name, m)
        assert math.isclose(b.eirp, p_in * 10 ** 1.65 * 0.8 * 100.0, rel_tol=16 * EPS), (name, m)
        assert abs(b.dbm("eirp") - (10 * math.log10(p_in / 1e-3) + 16.5 + 20.0 + 10 * math.log10(0.8))) <= 1e-11
        pg = g.phase(T_GRID, model=m)
        th = 0.4 - 1.1 + 5.0
        assert np.all(np.abs(c.phase(T_GRID, model=m) - pg - th) <= EPS * (np.abs(pg) + abs(th)) + 4 * EPS), (name, m)
        assert np.array_equal(c.inst_frequency(T_GRID), g.inst_frequency(T_GRID))


# ---- added after the final independent verification (docs/reviews/2.4_resolution_reverification.md, Y1-Y8) ---
def test_y1_rebinding_the_antenna_transmitter_is_detected():
    """Y1: `chain.antenna.transmitter = other` is possible (the antenna block does not freeze it) and would give
    P_t that is not G_PA P_in. Every chain method detects it and raises RuntimeError."""
    g = wf.make_waveform(wf.example_scaled("sawtooth"))
    c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
    c.antenna.transmitter = tx.Transmitter(g, tx.TxConfig(gain_db=0.0), A_in=A_IN)
    fc = tx.reference_frequency(g, "centre")
    for call in (c.budget, lambda: c.phase(T_GRID), lambda: c.inst_frequency(T_GRID), lambda: c.signal(T_GRID, fs=FS),
                 lambda: c.complex_envelope(T_GRID, fc, strict=False), lambda: c.envelope_frequency(T_GRID, fc)):
        with pytest.raises(RuntimeError, match="no longer bound"):
            call()


def test_y2_y3_y4_extreme_but_accepted_chains_give_finite_accurate_values():
    """Y2: dbm() of a huge accepted power is finite (1 V, 50 ohm, 3073 dB: P_t = 2e305 W = 3083 dBm; the old
    formula log10(P / 1e-3) overflowed to inf). Y3: a chain whose powers would be subnormal is refused; just
    inside the normal range the budget is accurate (rel 16 eps). Y4: gains must be representable whatever A_in is
    (cfg.power_gain overflow, A_in = 0), and block-level p_inst_max and U_max are finite and nonzero."""
    g = wf.example_cw_scaled()
    c = ch.TransmitChain(g, tx.TxConfig(gain_db=3073.0), None, A_in=1.0)
    b = c.budget()
    assert math.isfinite(b.P_t) and abs(b.dbm("P_t") - 3083.0) <= 1e-9 and abs(b.dbm("eirp") - 3083.0) <= 1e-9
    assert math.isfinite(c.transmitter.p_inst_max) and math.isfinite(c.transmitter.cfg.power_gain)
    low = ch.TransmitChain(g, tx.TxConfig(gain_db=-2900.0), ANT, A_in=A_IN).budget()
    p_t = 0.9e-3 * 10 ** (-290.0)
    assert math.isclose(low.P_t, p_t, rel_tol=16 * EPS) and math.isclose(low.P_loss, 0.2 * p_t, rel_tol=16 * EPS)
    assert abs(low.dbm("P_t") - (10 * math.log10(0.9) - 2900.0)) <= 1e-9
    for gdb in (-3040.0, -3100.0, -3200.0):               # P_t, P_loss or the gain itself would be subnormal
        with pytest.raises(ValueError):
            ch.TransmitChain(g, tx.TxConfig(gain_db=gdb), ANT, A_in=A_IN)
    with pytest.raises(ValueError):
        ch.TransmitChain(g, tx.TxConfig(gain_db=4000.0), None, A_in=1e-100)      # ordinary powers, power_gain overflows
    for gdb in (3100.0, -7000.0):
        with pytest.raises(ValueError):
            ch.TransmitChain(g, tx.TxConfig(gain_db=gdb), ANT, A_in=0.0)          # gains checked even for A_in = 0
    z = ch.TransmitChain(g, TXC, ANT, A_in=0.0).budget()
    assert z.eirp == 0.0 and z.P_loss == 0.0
    # Y8 (N1, N2): each clause of the underflow check is needed
    with pytest.raises(ValueError):
        ch.TransmitChain(g, tx.TxConfig(gain_db=3000.0), None, A_in=1e-170)       # P_in underflows, P_t would not
    with pytest.raises(ValueError):
        # only P_in is subnormal (1 V into 5e307 ohm: 1e-308 W); A_in^2, A_out^2, P_t (1e-298 W) and the rest are
        # normal. Needed since Z3: the case above is now also refused by the A_in^2 clause.
        ch.TransmitChain(g, tx.TxConfig(gain_db=100.0, R_load=5e307), None, A_in=1.0)
    with pytest.raises(ValueError):
        ch.TransmitChain(g, tx.TxConfig(), an.AntennaConfig(100.0, 1e-10), A_in=1e-149)   # only P_rad underflows


def test_z3_subnormal_squared_amplitude_is_refused():
    """Re-verification Z3: with R_load far below 1 ohm, A_in^2 can be subnormal while A_in^2 / (2 R_load) is a
    normal number: the power would be accepted but inaccurate (error 1e-5 at 1e-160 V and 1e-300 ohm). The chain
    refuses a subnormal A_in^2 or A_out^2. An ordinary small-load case is still accepted and accurate."""
    g = wf.example_cw_scaled()
    with pytest.raises(ValueError):
        ch.TransmitChain(g, tx.TxConfig(R_load=1e-300), None, A_in=1e-160)
    with pytest.raises(ValueError):
        ch.TransmitChain(g, tx.TxConfig(gain_db=-3000.0, R_load=1e-300), None, A_in=1e-8)    # A_out^2 subnormal
    b = ch.TransmitChain(g, tx.TxConfig(gain_db=20.0, R_load=1e-3), None, A_in=1e-6).budget()
    assert math.isclose(b.P_t, 1e-12 / 2e-3 * 100.0, rel_tol=16 * EPS)


def test_y6_y8_budget_is_a_frozen_snapshot_and_the_chain_reads_its_blocks_live():
    """Y6: a PowerBudget is an immutable snapshot of one state (Y8 N19: frozen). The objects inside the chain are
    not frozen: after `chain.transmitter.A_in = 2 A_in` an earlier budget is unchanged (stale by design) and a new
    one is internally consistent with the new state (documented in the module docstring).
    Y8 N13: a negative reference frequency is refused through the chain's envelope_frequency as well."""
    import dataclasses
    g = wf.make_waveform(wf.example_scaled("triangle"))
    c = ch.TransmitChain(g, TXC, ANT, A_in=A_IN)
    b1 = c.budget()
    with pytest.raises(dataclasses.FrozenInstanceError):
        b1.P_t = 1.0
    assert c.budget() == b1                                # deterministic
    c.transmitter.A_in = 2 * A_IN
    b2 = c.budget()
    assert b1.A_in == A_IN and b1.P_t == ch.TransmitChain(g, TXC, ANT, A_in=A_IN).budget().P_t      # the old snapshot
    assert b2 == ch.TransmitChain(g, TXC, ANT, A_in=2 * A_IN).budget()                              # the new state
    assert math.isclose(b2.P_t, 4 * b1.P_t, rel_tol=8 * EPS) and math.isclose(b2.P_rad + b2.P_loss, b2.P_t, rel_tol=4 * EPS)
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            c.envelope_frequency(T_GRID, bad)
