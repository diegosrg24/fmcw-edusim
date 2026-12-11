"""PB3 fix pass -- FMCW (sawtooth / triangle) motion: the applicability entries state the demonstrated default scale defect and the taper_correction option (PB3-R3), and the
taper-corrected time axis / off-bin loss indicator are pinned against independent numpy re-derivations (PB3-R4). SYNTHETIC; scene = the lab-like E5 -> 16-bit ADC chain of
test_ext_b3_fmcw (EXAMPLE numbers; only the 0.2 Hz is the researcher's).
"""
import math

import numpy as np
import pytest

import test_ext_b3_common as K
import test_ext_b3_fmcw as F
from fmcwsim import dsp_motion as M


def offbin_np(g, xi, n_fft):
    """1 - sigma_eff^2 / sigma_g^2 at half a padded bin (alpha = pi / n_fft rad per sample), weights g about their centroid xi: independent numpy re-derivation (E8TM-03)."""
    u = np.arange(g.size) - xi
    cw = np.cos(math.pi * u / n_fft)
    return float(1.0 - (np.sum(g * cw * u * u) / np.sum(g * cw)) / (np.sum(g * u * u) / np.sum(g)))


# ======================================================================================== PB3-R3: the applicability entries
@pytest.mark.parametrize("route,kind,ramp", [("fmcw_sawtooth", "saw", "sawtooth"), ("fmcw_triangle", "tri", "triangle_up"), ("fmcw_triangle", "tri", "triangle_down")])
def test_applicability_states_the_default_scale_defect_and_it_is_what_the_chain_reports(route, kind, ramp):
    """The applicability reason names taper_correction=True and the ~1e-3 default scale error; the numbers it quotes are the indicator taper_carrier_shift_rel of the default
    (taper_correction=False) result on this chain (-1.0e-3 .. -1.3e-3: the amplitude of the beat falls as 1 / f_TX over the kept window, DERIVED in test_ext_b3_fmcw), and the
    corrected result removes it (|amplitude error| < 0.05 of the default one, the same criterion as test_ext_b3_fmcw)."""
    a = M.applicability(route)
    assert a.displacement == "SUPPORTED" and "taper_correction=True" in a.reason and "AMPLITUDE TAPER" in a.reason and "1e-3" in a.reason and "I/Q only" in a.reason
    run, specs, spb = F.fmcw_run(kind, "single", 16)
    d0 = M.displacement_from_fmcw(run.record, **F.fmcw_kw(kind, ramp, taper_correction=False))
    d1 = M.displacement_from_fmcw(run.record, **F.fmcw_kw(kind, ramp, taper_correction=True))
    assert -1.3e-3 < d0.indicators.taper_carrier_shift_rel < -1.0e-3 and d0.indicators.taper_applied is False and d1.indicators.taper_applied is True
    assert any("AMPLITUDE TAPER" in w for w in d0.warnings)
    f0 = M.fit_oscillation(d0, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    f1 = M.fit_oscillation(d1, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert (f0.amplitude_m - F.X_R) / F.X_R == pytest.approx(d0.indicators.taper_carrier_shift_rel, rel=0.05)           # the default defect IS the reported indicator
    assert abs(f1.amplitude_m - F.X_R) < 0.05 * abs(f0.amplitude_m - F.X_R) and abs(f1.amplitude_m - F.X_R) / F.X_R < 3.0e-5
    # the other routes keep their statements
    assert M.applicability("cw_iq").displacement == "SUPPORTED" and "taper" not in M.applicability("cw_iq").reason


# ======================================================================================== PB3-R4: V12 / V13 of the reviewer mutants
def test_taper_corrected_time_axis_uses_the_variance_about_the_centroid_of_g():
    """time_correction_s = S sigma_g^2 / f_eff + shift (the variance of g = w a about ITS centroid, plus the centroid shift): independent numpy from the E5 per-target amplitudes.
    The variance about the window centre instead would add S shift^2 / f_eff = 1.4e-7 s (the two terms nearly cancel for a ~ 1 / f_TX, so the residual is tiny: 1e-10 s observed);
    the tolerance 5e-8 s is EMPIRICAL (observed difference to the oracle: the digitalized 16-bit |beat| vs the analog one), 3x below the 1.4e-7 s the mutant changes."""
    run, specs, spb = F.fmcw_run("saw", "single", 16)
    d = M.displacement_from_fmcw(run.record, **F.fmcw_kw("saw", "sawtooth", taper_correction=True))
    a = np.mean(np.abs(F.kept_samples(run, spb, 0)), axis=0)
    sg2, shift = F.sigma_g2_s2(a)
    f_eff = K.C0 / d.wavelength_m
    want = F.S * sg2 / f_eff + shift
    n = np.arange(F.J1 - F.J0)
    w = K.np_window("hann", n.size)
    xi_c = np.sum(w * n) / np.sum(w)
    sg2_wrong = float(np.sum(w * a * (n - xi_c) ** 2) / np.sum(w * a)) / F.FS ** 2                  # variance of g about the WINDOW centre (the mutant)
    assert abs(F.S * (sg2_wrong - sg2) / f_eff) > 1.0e-7                                           # the oracle discriminates the mutant (1.4e-7 s)
    assert abs(d.indicators.time_correction_s - want) < 5.0e-8
    assert abs(d.indicators.time_correction_s - (F.S * sg2_wrong / f_eff + shift)) > 1.0e-7


@pytest.mark.parametrize("n_fft", (64, 128))
def test_taper_corrected_offbin_loss_indicator_uses_the_g_weights(n_fft):
    """With taper_correction=True the indicator is the loss of the g = w a weights about their centroid, not of w about the window centre: independent numpy from the E5 per-target
    amplitudes. The two weight sets give losses that differ by only 4.5e-4 relative (the taper of -17 % is mild), so the comparison tolerance is rel 5e-6 (EMPIRICAL: the digitalized 16-bit\n    |beat| vs the analog one agree to 2e-7 observed), 90x below the difference it must resolve (asserted)."""
    run, specs, spb = F.fmcw_run("saw", "single", 16)
    d = M.displacement_from_fmcw(run.record, **F.fmcw_kw("saw", "sawtooth", taper_correction=True, n_fft=n_fft))
    a = np.mean(np.abs(F.kept_samples(run, spb, 0)), axis=0)
    n = np.arange(F.J1 - F.J0)
    w = K.np_window("hann", n.size)
    g = w * a
    want_g = offbin_np(g, np.sum(g * n) / np.sum(g), n_fft)
    want_w = offbin_np(w, np.sum(w * n) / np.sum(w), n_fft)
    assert abs(want_g - want_w) > 4.0e-4 * want_w
    assert d.indicators.time_correction_offbin_loss_max == pytest.approx(want_g, rel=5e-6)
    d0 = M.displacement_from_fmcw(run.record, **F.fmcw_kw("saw", "sawtooth", taper_correction=False, n_fft=n_fft))
    assert d0.indicators.time_correction_offbin_loss_max == pytest.approx(want_w, rel=1e-9)             # untapered: the w weights about the window centre, exactly
