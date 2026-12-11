"""C2b (campaign C, 2026-11-30) - scope 6: the C1 mixer-leakage controls, the leakage terms in the mixer-output / I-Q plots and derived rows, and the consistency of the scope-6 plots with
DIRECT ext_mixer runs. SYNTHETIC.

ORACLES (independent of lab_compute_b and of lab_chain's mixer builder): ext_mixer.ExtendedMixerConfig built here from the raw lab fields (tests/test_lab_chain_common.d_mixer_config) with a
mixer_leakage.LeakageConfig written here, run with ext_mixer.simulate on the block's time grid; closed forms: z_L = g V_L exp(-j(psi_d - psi_lo + theta_LO - alpha)) of the accepted 5.4 record
(psi_D = phi_TX(t) - phi_TX(t - D)), the widely-linear form z = a z0 + b conj(z0) + c with a, b written here, g = k_m A_LO / 2 and g = sqrt(G_c R_IF / R_RF).
"""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_lab_chain_common as T  # noqa: E402
import test_lab_compute_b_common as K  # noqa: E402
from fmcwsim import ext_chain as ec  # noqa: E402
from fmcwsim import ext_mixer as em  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import mixer_leakage as ML  # noqa: E402

EPS = float(np.finfo(float).eps)
LEAK_FIELDS = ("mixer.leakage_enabled", "mixer.leak_mechanism", "mixer.leak_amplitude_v", "mixer.leak_phase_rad", "mixer.leak_delay_s", "mixer.leak_lo_port",
               "mixer.feedthrough_enabled", "mixer.feed_source", "mixer.feed_voltage_ratio", "mixer.feed_phase_rad")
V_L, ALPHA, THETA = 1.0e-3, 0.3, 0.7                     # ASSUMED example leak (1 mV peak, 0.3 rad) and an LO phase


def _tot_base():
    """The scaled real-channel scene on which the 'total' output is resolved (the grid of test_lab_compute_b_s6.tot_state: 100 kHz, 2450 samples, a static target)."""
    return T.setp(T.preset(K.SCALED_SAW_REAL), [("record.fs_hz", 100000.0), ("record.n_samples", 2450), ("record.t0_s", 5.0e-4)] + K.static(0.9, 0.7, 0.9))


def _state(arch="iq", imbalance=False, delay=0.0, base=None, **extra):
    kw = {"mixer.architecture": arch, "mixer.lo_phase_rad": THETA, "mixer.leakage_enabled": True, "mixer.leak_amplitude_v": V_L, "mixer.leak_phase_rad": ALPHA, "mixer.leak_delay_s": delay}
    if imbalance and arch == "iq":
        kw.update({"mixer.iq_gain_error": 0.05, "mixer.iq_phase_error_rad": 0.1, "mixer.iq_dc_offset_i_v": 0.002, "mixer.iq_dc_offset_q_v": -0.001})
    kw.update(extra)
    return L.set_fields(K.scaled_saw() if base is None else base, kw)


def _direct(st, run, feed=None):
    """ext_mixer.simulate of an ExtendedMixerConfig built HERE (T.d_mixer_config + a LeakageConfig written from the raw fields) on the B6 block's time grid."""
    m = st.mixer
    path = ML.LeakagePath(m.leak_mechanism, m.leak_amplitude_v, m.leak_phase_rad, m.leak_delay_s, name="leak", lo_port=m.leak_lo_port)
    leak = ML.LeakageConfig(paths=(path,), feedthrough=() if feed is None else (feed,))
    cfg = dataclasses.replace(T.d_mixer_config(st), leakage=leak)
    t = run.blocks["B6"].array("t_dense_s")
    assert T.same(t, T.d_grid(st)[0])
    return cfg, em.simulate(cfg, t, exclude_uncertain=True), t


def _tr(pd):
    return {tr.name: tr for p in pd.panels for tr in p.traces}


def _nb(z):
    z = np.asarray(z)
    return np.where(np.isnan(z.real) | np.isnan(z.imag), complex(np.nan, np.nan), z)


# ====================================================================================================== controls
def test_the_leakage_controls_are_real_fields_plain_numbers_and_inactive_while_leakage_is_off():
    st = L.default_state("scaled_educational")
    specs = {s.path: s for s in B.controls("B6", st)}
    reg = L.field_registry(st)
    for p in LEAK_FIELDS:
        s = specs[p]
        assert p in reg and s.block == "B6" and s.tooltip and s.fmcw, p
        assert not s.slider, p                                                           # FloatText / dropdown / checkbox: no rail suggests a typical leak value
        assert U._is_active(st, p)[0] is (p == "mixer.leakage_enabled"), p                # leakage off by default: only the switch is active
    on = L.set_field(st, "mixer.leakage_enabled", True)
    assert all(U._is_active(on, p)[0] for p in ("mixer.leak_mechanism", "mixer.leak_amplitude_v", "mixer.leak_phase_rad", "mixer.leak_delay_s", "mixer.feedthrough_enabled"))
    assert not U._is_active(on, "mixer.leak_lo_port")[0] and not U._is_active(on, "mixer.feed_source")[0]
    assert B.controls_s6(st)[-len(LEAK_FIELDS):] == tuple(specs[p] for p in LEAK_FIELDS)


def test_without_leakage_no_leakage_trace_or_row_is_drawn_and_the_physical_table_says_off():
    st = K.scaled_saw()
    run = K.run6(st)
    for pid in B.PLOT_IDS["B6"]:
        pd = B.plot_data(pid, st, run)
        assert pd.status == "EVALUATED" and not any("leak" in n for n in _tr(pd)), pid
        assert not any(k.startswith(("leakage", "feedthrough")) for k in pd.derived), pid
    pv = B.physical_vs_equivalent(st, run)["leakage_feedthrough"]
    assert pv.status == "NOT_EVALUATED" and "mixer.leakage_enabled False" in pv.value
    assert not any(k.startswith(("leakage.", "leakage_paths", "leakage_composition")) for k in B.derived_quantities("B6", st, run))


# ====================================================================================================== leakage terms against the engine and the closed forms
@pytest.mark.parametrize("imbalance", [False, True])
def test_the_iq_leakage_traces_are_the_engine_terms_and_the_closed_form(imbalance):
    st = _state("iq", imbalance)
    run = C.ChainRunner().run(st, "B6", explicit=True)
    cfg, r, t = _direct(st, run)
    lz = _nb(r.leakage_complex_difference_v[0])
    mo, it, pl = (B.plot_data(p, st, run) for p in ("s6.mixer_out", "s6.iq_traces", "s6.iq_plane"))
    a = _tr(mo)
    assert T.same(a["I leakage leak"].y, np.real(lz)) and T.same(a["Q leakage leak"].y, np.imag(lz))             # exact: the engine arrays
    tz = _nb(r.targets_difference_v)
    assert T.same(a["I targets only (no leakage)"].y, np.real(tz)) and T.same(a["Q targets only (no leakage)"].y, np.imag(tz))
    assert T.same(a["I"].y, np.where(np.isnan(r.q_v), np.nan, r.i_v)) and T.same(a["Q"].y, np.where(np.isnan(r.i_v), np.nan, r.q_v))
    b = _tr(it)
    assert T.same(b["I leakage (all paths)"].y, np.real(lz)) and T.same(b["Q leakage (all paths)"].y, np.imag(lz))
    assert T.same(_tr(pl)["leakage term (all paths)"].y, lz) and T.same(_tr(pl)["z = I + jQ"].y, _nb(r.z_v))
    # closed form (record 5.4): zero delays -> z_L = g V_L exp(-j(theta_LO - alpha)), through the widely-linear form a z_L + b conj(z_L) (a, b written here)
    g = float(r.voltage_conversion)
    assert g == pytest.approx(st.mixer.k_m_per_v * st.mixer.lo_amplitude_v / 2.0, rel=2 * EPS)
    zl = g * V_L * np.exp(-1j * (THETA - ALPHA))
    eps_, ph = st.mixer.iq_gain_error, st.mixer.iq_phase_error_rad
    ca, cb = 0.5 * (1 + (1 + eps_) * np.exp(-1j * ph)), 0.5 * (1 - (1 + eps_) * np.exp(1j * ph))
    want = ca * zl + cb * np.conj(zl)
    fin = np.isfinite(lz)
    assert fin.sum() > 0.9 * fin.size
    # DERIVED: a product of <= 6 correctly rounded factors and one complex exponential: <= 16 u of g V_L (8 eps)
    assert np.max(np.abs(lz[fin] - want)) <= 8 * EPS * g * V_L
    d = {**mo.derived}
    assert d["leakage_paths"].value == ("leak",) and d["leakage_paths"].status == "MODEL" and "ASSUMED" in d["leakage_paths"].note and "UNKNOWN" in d["leakage_paths"].note
    assert d["leakage.leak.peak_v"].value == float(np.max(np.abs(lz[fin])))
    mu = complex(np.mean(lz[fin]))
    assert d["leakage.leak.mean_iq_v"].value == (mu.real, mu.imag)
    # composition: the noise-free channel IS targets (with the offsets) + leakage; DERIVED: <= 3 terms added by the engine and 2 display subtractions, <= 5 u of the largest |term| (4 eps)
    zs = np.asarray(r.z_signal_v)
    res = zs - np.asarray(r.targets_difference_v) - np.asarray(r.leakage_complex_difference_v[0])
    f2 = np.isfinite(res)
    assert np.max(np.abs(res[f2])) <= 4 * EPS * np.max(np.abs(zs[f2]))
    assert d["leakage_composition_residual_v"].value == pytest.approx(float(np.max(np.abs(res[f2]))), abs=4 * EPS * float(np.max(np.abs(zs[f2]))))
    dq = B.derived_quantities("B6", st, run)
    assert dq["leakage.leak.peak_v"].value == d["leakage.leak.peak_v"].value and dq["leakage_feedthrough"].status == "MODEL"
    assert any("LEAKAGE is ON" in n for n in B.plot_data("s6.spectra", st, run).notes)                     # the 0 Hz line of a zero-delay leak is stated next to the spectrum


def test_the_real_channel_leakage_is_the_real_part_of_the_ideal_term():
    st = _state("real")
    run = C.ChainRunner().run(st, "B6", explicit=True)
    cfg, r, t = _direct(st, run)
    ld = np.asarray(r.leakage_difference_v[0])
    a = _tr(B.plot_data("s6.mixer_out", st, run))
    assert T.same(a["leakage leak"].y, ld) and T.same(a["targets only (no leakage)"].y, np.asarray(r.targets_difference_v)) and T.same(a["IF output"].y, np.asarray(r.if_v))
    assert T.same(_tr(B.plot_data("s6.iq_traces", st, run))["leakage (all paths)"].y, ld)
    g = float(r.voltage_conversion)
    fin = np.isfinite(ld)
    assert np.max(np.abs(ld[fin] - g * V_L * math.cos(THETA - ALPHA))) <= 8 * EPS * g * V_L          # DERIVED as in the I/Q case


def test_a_delayed_coupling_on_a_ramp_is_the_closed_form_psi_d_beat():
    """tx_rx_coupling with a total delay d on the scaled sawtooth (ideal I/Q, zero LO delay): z_L(t) = g V_L exp(-j(psi_d(t) + theta_LO - alpha)), psi_d = phi_TX(t) - phi_TX(t - d), the
    phase of the transmitter evaluated here (Transmitter.phase of the scene built by the oracle). Inside one ramp its beat is exactly -S d."""
    d = 1.0e-4
    st = _state("iq", delay=d)
    run = C.ChainRunner().run(st, "B6", explicit=True)
    cfg, r, t = _direct(st, run)
    lz = _nb(r.leakage_complex_difference_v[0])
    assert T.same(_tr(B.plot_data("s6.mixer_out", st, run))["I leakage leak"].y, np.real(lz))
    scene = cfg.scene
    tx = scene.build_chain().transmitter
    kw = ec._tx_phase_kwargs(scene)
    phi_t, phi_d = np.asarray(tx.phase(t, **kw)), np.asarray(tx.phase(t - d, **kw))
    g = float(r.voltage_conversion)
    want = g * V_L * np.exp(-1j * ((phi_t - phi_d) + THETA - ALPHA))
    fin = np.isfinite(lz)
    # DERIVED: the closed form subtracts two phases of size |phi| (each rounded to <= u |phi|), so its phase error is <= 2 u max|phi| (+ a few u): an absolute error <= g V_L (2 u max|phi| + 8 eps)
    tol = g * V_L * (EPS * float(np.max(np.abs(phi_t))) + 8 * EPS)
    assert np.max(np.abs(lz[fin] - want[fin])) <= tol, (float(np.max(np.abs(lz[fin] - want[fin]))), tol)
    g0 = st.generator
    S = g0.bandwidth_hz / g0.chirp_s
    t_rep = g0.chirp_s + g0.idle_s
    k = np.floor((t - t[0]) / t_rep)
    inner = fin & (k == k[np.argmax(fin)]) & ((t - t[0]) - k * t_rep > 2 * d) & ((t - t[0]) - k * t_rep < g0.chirp_s - 2 * d)     # interior of the first ramp with valid samples
    ph = np.unwrap(np.angle(lz[inner]))
    fb = float(np.polyfit(t[inner], ph, 1)[0]) / (2 * math.pi)
    # DERIVED: inside one linear ramp psi_d = 2 pi (f0 d + S t d - S d^2 / 2) EXACTLY, so the beat is -S d; the least-squares slope of ~80 phases rounded to ~1e-12 rad over ~9 ms is
    # exact to far better than 1e-9 relative (measured 6e-15)
    assert inner.sum() > 20 and fb == pytest.approx(-S * d, rel=1e-9)


def test_the_feedthrough_is_drawn_only_where_it_is_part_of_the_channel():
    """LO feedthrough (multiplier model) on the scaled REAL total output (the configuration the engine supports, C1): drawn and equal to the engine's feedthrough_v; with the difference output
    it is excluded from the channel (L-LEAKAGE-FEED-DIFFERENCE) and not drawn, and the derived row says so."""
    feed_kw = {"mixer.feedthrough_enabled": True, "mixer.feed_source": "lo", "mixer.feed_voltage_ratio": 1.0e-3, "mixer.feed_phase_rad": 0.2}
    tot = _state("real", base=_tot_base(), **{"mixer.output": "total", **feed_kw})
    run = C.ChainRunner().run(tot, "B6", explicit=True)
    assert run.blocks["B6"].status == "EVALUATED", [r.text for r in run.blocks["B6"].reasons]
    cfg, r, t = _direct(tot, run, ML.FeedthroughPath("lo", 1.0e-3, 0.2, name="feed"))
    mo = B.plot_data("s6.mixer_out", tot, run)
    a = _tr(mo)
    assert T.same(a["feedthrough feed"].y, np.asarray(r.feedthrough_v[0])) and T.same(a["leakage leak"].y, np.asarray(r.leakage_difference_v[0]))
    assert mo.derived["feedthrough_in_channel"].value is True and mo.derived["feedthrough_paths"].value == ("feed",)
    dif = _state("real", base=_tot_base(), **feed_kw)
    run2 = C.ChainRunner().run(dif, "B6", explicit=True)
    mo2 = B.plot_data("s6.mixer_out", dif, run2)
    assert "feedthrough feed" not in _tr(mo2) and mo2.derived["feedthrough_in_channel"].value is False
    assert any("L-LEAKAGE-FEED-DIFFERENCE" in n for n in mo2.notes)


def test_the_targets_only_and_leakage_notes_state_the_composition_only_where_it_holds():
    """C2b-RV-01. 'channel = targets + leakage' (and 'targets only = the channel minus the leakage terms') is the composition of the DIFFERENCE channel. On the 'total' output the drawn
    channel also contains the sum components of the targets and of the leak and the feedthrough, so the residual channel - targets_difference - leakage_difference is NOT a rounding residual
    (oracle: a direct ext_mixer run); the notes must then call the trace the DIFFERENCE component of the targets and must not claim the difference-channel composition."""
    feed_kw = {"mixer.feedthrough_enabled": True, "mixer.feed_source": "rf", "mixer.feed_voltage_ratio": 1.0e-2, "mixer.feed_phase_rad": 0.5}
    tot = _state("real", base=_tot_base(), **{"mixer.output": "total", **feed_kw})
    run = C.ChainRunner().run(tot, "B6", explicit=True)
    assert run.blocks["B6"].status == "EVALUATED", [r.text for r in run.blocks["B6"].reasons]
    cfg, r, t = _direct(tot, run, ML.FeedthroughPath("rf", 1.0e-2, 0.5, name="feed"))
    ch = np.asarray(r.if_signal_v)
    rest = ch - np.asarray(r.targets_difference_v) - np.asarray(r.leakage_difference_v[0])
    f = np.isfinite(rest)
    # the composition bound of the difference channel (4 eps of the largest |term|, DERIVED in the I/Q test above) is violated by orders of magnitude: the difference-channel claim is false here.
    # The factor 1e6 is an EMPIRICAL margin on that bound (measured: residual 0.177 V against a bound of ~3e-16 V, a ratio ~6e14), only to show the residual is no rounding residual
    assert np.max(np.abs(rest[f])) > 1.0e6 * 4 * EPS * float(np.max(np.abs(ch[f])))
    mo = B.plot_data("s6.mixer_out", tot, run)
    a = _tr(mo)
    assert T.same(a["targets only (no leakage)"].y, np.asarray(r.targets_difference_v))                  # the drawn values are unchanged: the engine array
    note = a["targets only (no leakage)"].note
    assert "DIFFERENCE component of the targets alone" in note and "sum components" in note and "feedthrough" in note
    assert "NOT the channel minus the leakage terms" in note and "the channel minus the leakage terms" not in note.replace("NOT the channel minus the leakage terms", "")
    leak_notes = [n for n in mo.notes if n.startswith("LEAKAGE:")]
    assert len(leak_notes) == 1 and "channel = targets + leakage)" not in leak_notes[0] and "the difference channel = targets + leakage" in leak_notes[0]
    assert "channel - targets - leakage is NOT zero" in leak_notes[0]
    assert "leakage_composition_residual_v" not in mo.derived                                             # the residual row stays restricted to the difference output
    # difference output (real and I/Q): the composition holds (proved above) and the notes keep stating it
    for arch in ("real", "iq"):
        dif = _state(arch)
        run2 = C.ChainRunner().run(dif, "B6", explicit=True)
        mo2 = B.plot_data("s6.mixer_out", dif, run2)
        a2 = _tr(mo2)
        names = ("targets only (no leakage)",) if arch == "real" else ("I targets only (no leakage)", "Q targets only (no leakage)")
        for nm in names:
            assert "minus the leakage terms" in a2[nm].note and "DIFFERENCE component" not in a2[nm].note, nm
        ln = [n for n in mo2.notes if n.startswith("LEAKAGE:")]
        assert len(ln) == 1 and ("channel = targets + leakage" + (" + offsets" if arch == "iq" else "") + ")") in ln[0] and "NOT zero" not in ln[0]
        assert "leakage_composition_residual_v" in mo2.derived


# ====================================================================================================== the other scope-6 quantities against direct ext_mixer runs
@pytest.mark.parametrize("arch", ["iq", "real"])
def test_lo_conversion_offsets_imbalance_and_the_iq_trajectory_agree_with_a_direct_run(arch):
    """No leakage: the plotted I, Q / real channel are the arrays of a direct ext_mixer run (exact); the LO trace is A_LO; g = k_m A_LO / 2; the I/Q trajectory is the widely-linear form
    a z0 + b conj(z0) + c of z0 = g v e^{-j theta_LO} (v the coherent RF phasor of the engine, zero delays), and the real channel is Re z0."""
    kw = {"mixer.architecture": arch, "mixer.lo_phase_rad": THETA}
    if arch == "iq":
        kw.update({"mixer.iq_gain_error": 0.05, "mixer.iq_phase_error_rad": 0.1, "mixer.iq_dc_offset_i_v": 0.002, "mixer.iq_dc_offset_q_v": -0.001})
    st = L.set_fields(K.scaled_saw(), kw)
    run = C.ChainRunner().run(st, "B6", explicit=True)
    cfg = T.d_mixer_config(st)
    t = run.blocks["B6"].array("t_dense_s")
    r = em.simulate(cfg, t, exclude_uncertain=True)
    m = st.mixer
    g = float(r.voltage_conversion)
    assert g == pytest.approx(m.k_m_per_v * m.lo_amplitude_v / 2.0, rel=2 * EPS)
    lo = _tr(B.plot_data("s6.rf_lo", st, run))["LO amplitude A_LO"].y
    assert np.all(lo == m.lo_amplitude_v)
    z0 = g * np.asarray(r.coherent_rf_phasor_v) * np.exp(-1j * m.lo_phase_rad)
    if arch == "iq":
        a = _tr(B.plot_data("s6.iq_traces", st, run))
        assert T.same(a["I"].y, np.where(np.isnan(r.q_v), np.nan, r.i_v)) and T.same(a["Q"].y, np.where(np.isnan(r.i_v), np.nan, r.q_v))
        zp = _tr(B.plot_data("s6.iq_plane", st, run))["z = I + jQ"].y
        assert T.same(zp, _nb(r.z_v))
        ca, cb = 0.5 * (1 + (1 + m.iq_gain_error) * np.exp(-1j * m.iq_phase_error_rad)), 0.5 * (1 - (1 + m.iq_gain_error) * np.exp(1j * m.iq_phase_error_rad))
        want = ca * z0 + cb * np.conj(z0) + complex(m.iq_dc_offset_i_v, m.iq_dc_offset_q_v)
        f = np.isfinite(zp)
        # DERIVED: the engine forms z from two real branch products and the offsets; the closed form here from z0 (a few roundings each): <= 16 eps of the largest |term|
        assert np.max(np.abs(zp[f] - want[f])) <= 16 * EPS * float(np.max(np.abs(z0[f]) * 2 + abs(complex(m.iq_dc_offset_i_v, m.iq_dc_offset_q_v))))
        pd = B.plot_data("s6.iq_plane", st, run)
        off = _tr(pd)["configured offset (gamma, kappa)"].y
        assert abs(np.nanmean(off) - complex(m.iq_dc_offset_i_v, m.iq_dc_offset_q_v)) < 1e-12         # the cross is centred on the configured offset (a display polygon, NaN-separated strokes)
        it = B.plot_data("s6.iq_traces", st, run).derived
        assert it["iq_gain_error"].value == m.iq_gain_error and it["iq_phase_error_rad"].value == m.iq_phase_error_rad and it["dc_offset_i_v"].value == m.iq_dc_offset_i_v
    else:
        y = _tr(B.plot_data("s6.mixer_out", st, run))["IF output"].y
        assert T.same(y, np.asarray(r.if_v))
        f = np.isfinite(y)
        assert np.max(np.abs(y[f] - np.real(z0[f]))) <= 8 * EPS * float(np.max(np.abs(z0[f])))                  # DERIVED: a few roundings of g |v|


def test_the_conversion_gain_model_constant_is_the_closed_form():
    st = L.set_fields(K.scaled_saw(), {"mixer.model": "conversion_gain", "mixer.conversion_gain_db": -6.0, "mixer.if_impedance_ohm": 1000.0})
    run = C.ChainRunner().run(st, "B6", explicit=True)
    g = B.plot_data("s6.mixer_out", st, run).derived["voltage_conversion_g"].value
    r_rf = float(run.blocks["B5"].value("output_impedance_ohm"))
    assert g == pytest.approx(math.sqrt(10 ** (-6.0 / 10) * 1000.0 / r_rf), rel=4 * EPS)            # DERIVED: a power of ten, a product, a ratio and a sqrt
    assert "lo_amplitude_v" in B.plot_data("s6.rf_lo", st, run).derived and B.plot_data("s6.rf_lo", st, run).derived["lo_amplitude_v"].status == "NOT_EVALUATED"
