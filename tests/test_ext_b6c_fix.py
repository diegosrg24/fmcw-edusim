"""PB6c fix pass -- tests ADDED for the review findings F1 and F2 (the existing PB6c tests are untouched). SYNTHETIC; every number is an EXAMPLE (lab-like SFCW band; only 0.2 Hz is the researcher's case).

F1 (MAJOR): a target OUTSIDE the declared band but inside plan.max_range_m was accepted silently when it lay 2.5 .. 4.3 cells beyond the band-edge bin: the straddle indicator took the nearest refined
maximum (a window SIDELOBE of the line) as the line, said WITHIN_MAINLOBE, and the DERIVED mirror bound (assumed target within half a cell of the bin) was falsified 5 .. 12 times. Fix: the line that
dominates the bin is located (sidelobes of stronger lines discarded), the real route REFUSES a dominant line more than half a cell outside the band and evaluates the bounds at the located line.
F2 (MINOR): guards and warnings of the real route that no test pinned (lower band edge of a declared bin, declared range just outside the band, the noise mapping end to end, the straddle warning).

ORACLES (independent of fmcwsim.dsp_sfcw_motion): the exact retarded-time record of test_ext_b6c_real_sfcw (no fmcwsim physics), the scipy-Hann kernel K(u), the true target range, numpy / scipy
statistics. Truth enters ONLY after the estimate.
"""
import math

import numpy as np
import pytest
import scipy.signal.windows as sw

import test_ext_b3_common as K
import test_ext_b6c_real_sfcw as B
from fmcwsim import dsp_record as R
from fmcwsim import dsp_sfcw_motion as SM

PLAN = B.PLAN_LAB
CELL = PLAN.resolution_cell_m
M_FFT = 256
SPACING = PLAN.c_mps / (2.0 * M_FFT * PLAN.df_hz)
BAND = (1.2, 1.8)
N_SW = 40                                       # sweeps: enough for the unwrap / DC policy (>= 8 required); the refusal / indicators need no fit


def exact_record(r0, x_r=B.X_R, f=K.FM, n_sweeps=N_SW, extra=None):
    """(real record, I/Q record, z) of the exact oscillating target at r0 (+ optional static lines (range, amplitude, theta) added to z)."""
    z, fs, t0 = B.exact_z(PLAN, n_sweeps, B.osc_fn(r0, x_r, f, B.PHI))
    if extra:
        k = np.arange(z.size) % PLAN.n_steps
        fk = PLAN.f0_hz + k * PLAN.df_hz
        for rng_m, amp, th in extra:
            z = z + amp * np.exp(-4j * math.pi * fk * rng_m / PLAN.c_mps + 1j * th)
    return R.from_arrays(z.real.copy(), fs, t0), R.from_arrays(z, fs, t0), z


def rho_true_max(res, r0, x_r):
    """max over the true positions r0 +- x_r of |K(x + m) / K(x - m)| with the scipy-Hann kernel (independent oracle of the mirror ratio the bounds must cover)."""
    kf, _, _ = B.kernel(PLAN, res.n_fft)
    rr = np.linspace(r0 - x_r, r0 + x_r, 41)
    x = 2.0 * res.n_fft * PLAN.df_hz * rr / PLAN.c_mps
    return float(max(abs(kf(xx + res.bin_index) / kf(xx - res.bin_index)) for xx in x))


# ======================================================================================================================== F1: target outside the band
@pytest.mark.parametrize("r0", [2.2, 2.5, 2.8, 3.0, 3.3, 4.0])
def test_a_target_outside_the_declared_band_is_refused_not_accepted_with_a_falsified_bound(r0):
    """The review's scan: lab plan, band (1.2, 1.8), n_fft 256, bin chosen from the data (the band-edge bin 1.739 m), a target at r0 (1.3 .. 7.5 cells beyond the band edge; the lowest case 2.2 m is
    0.4 m = 1.33 cells outside, the review's failing 2.5 .. 3.0 m cases are 2.4 .. 4.1 cells outside). The dominant line is located at r0 (within a cell) and the route REFUSES 'range_band_m' saying
    OUTSIDE (before the fix: accepted with WITHIN_MAINLOBE and bound ratios 5 .. 12; the loose policy limit 0.5 is given so that the refusal can only come from the band check)."""
    re, _, _ = exact_record(r0)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", max_mirror_ratio=0.5)
    assert e.value.parameter == "range_band_m" and "OUTSIDE the declared band" in str(e.value) and "dominates the selected bin" in str(e.value)
    located = float(str(e.value).split("lies at ")[1].split(" m")[0])
    assert abs(located - r0) <= B.X_R + 5.0e-3 * CELL                                           # the located range (in the text) is the true mean range of the target


def test_the_located_line_is_the_true_range_and_the_text_gives_the_distance_outside_the_band():
    """Independent check of WHAT is located: for a target at 3.0 m the refusal text carries the located range, equal to the true mean range within the refinement (the reference-sweep position differs
    from the mean range by at most x_r = 3 mm: DERIVED; the tolerance is x_r + 5e-3 cell, a generous EMPIRICAL margin for the golden-section refinement and the intra-sweep shift f_w v T_step / df,
    which is 0.4 um for |v| <= 3.8 mm/s)."""
    re, _, _ = exact_record(3.0)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", max_mirror_ratio=0.5)
    txt = str(e.value)
    located = float(txt.split("lies at ")[1].split(" m")[0])
    assert abs(located - 3.0) <= B.X_R + 5.0e-3 * CELL
    cells = float(txt.split(" = ")[1].split(" cells OUTSIDE")[0])
    assert cells == pytest.approx((located - BAND[1]) / CELL, rel=5.0e-3)                       # (3 significant digits printed) the text states the distance outside the band in cells (about 4)


@pytest.mark.parametrize("r0", [1.1, 1.9, 1.93])
def test_a_target_within_half_a_cell_outside_the_band_runs_and_the_bounds_cover_the_true_mirror_ratio(r0):
    """Tolerance of the band check = half a cell (the scope of the bound). Targets 0.1 m (0.34 cell) beyond either edge are accepted; the located line and its margin are reported (ESTIMATES, within a
    few mm of the true range), the bound `mirror_ratio_band_max` is at least the TRUE worst mirror ratio of the oscillation (scipy kernel oracle, tolerance 1e-9 relative: the grid maximum of 41
    points of a smooth function), and the real-minus-I/Q difference obeys the displacement bound (compared at the SAME bin). Before the fix the ratio was taken at the half-cell neighbourhood of the
    bin only (band-clipped), not at the line."""
    re, iq, _ = exact_record(r0)
    b = SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", max_mirror_ratio=0.5)
    a = SM.displacement_from_sfcw(iq, PLAN, window="hann", n_fft=M_FFT, bin_index=b.bin_index, dc="none")
    assert abs(b.dominant_line_range_m - r0) <= B.X_R + 5.0e-3 * CELL
    inside = min(r0 - BAND[0], BAND[1] - r0)
    assert b.dominant_line_band_margin_m == pytest.approx(inside, abs=B.X_R + 5.0e-3 * CELL)
    assert b.mirror_ratio_band_max * (1.0 + 1.0e-9) >= rho_true_max(b, r0, B.X_R)
    assert float(np.max(np.abs(np.asarray(b.displacement_m) - np.asarray(a.displacement_m)))) <= b.mirror_displacement_bound_m
    assert b.straddle_cells == pytest.approx((r0 - b.bin_range_m) / CELL, abs=(B.X_R + 5.0e-3 * CELL) / CELL + 1.0e-3)       # the straddle is the TRUE separation, not a sidelobe offset


def test_the_bounds_cover_the_whole_excursion_of_a_large_oscillation_next_to_the_band_edge():
    """A large oscillation (x_r = 8 cm = 0.27 cell, 0.5 Hz, one period in 40 sweeps; 1.26 rad of phase per sweep < pi) about 1.9 m (0.1 m outside the band top 1.8 m): the line visits 1.82 .. 1.98 m,
    where K(x - m) of the bin 1.739 m falls and the mirror ratio grows with the distance. The route accepts (the MEAN position is 0.34 cell outside, below half a cell) and its bound covers the
    TRUE worst ratio over the positions actually visited (scipy-kernel oracle at R(t_n) = r0 + x_r sin(2 pi f t_n + phi_m), the delay of R / c = 7 ns is negligible: 4e-9 of the 0.1 m excursion), which
    the ratio at the located line alone does not (the fix evaluates the located line +- (the recovered excursion + the E8b range-Doppler coupling bias at the estimated peak speed): here the
    located line is displaced to 1.80 m by the coupling, 0.1 m below the mean range, so a grid of +- the excursion alone left the true worst ratio 6 % above the bound: found by this test)."""
    r0, x_r, f = 1.9, 0.08, 0.5
    re, _, _ = exact_record(r0, x_r=x_r, f=f)
    b = SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", max_mirror_ratio=0.5)
    t = np.asarray(b.t_s)
    r_pos = r0 + x_r * np.sin(2.0 * math.pi * f * t + B.PHI)
    kf, _, _ = B.kernel(PLAN, b.n_fft)
    x = 2.0 * b.n_fft * PLAN.df_hz * r_pos / PLAN.c_mps
    rho_vis = np.array([abs(kf(xx + b.bin_index) / kf(xx - b.bin_index)) for xx in x])
    rho_at_line = abs(kf(2.0 * b.n_fft * PLAN.df_hz * b.dominant_line_range_m / PLAN.c_mps + b.bin_index) / kf(2.0 * b.n_fft * PLAN.df_hz * b.dominant_line_range_m / PLAN.c_mps - b.bin_index))
    assert float(np.max(rho_vis)) > 1.2 * rho_at_line                                           # the excursion matters: the ratio at the located line alone would understate the worst case
    assert b.mirror_ratio_band_max * (1.0 + 1.0e-9) >= float(np.max(rho_vis))


def test_in_band_result_reports_the_located_line_and_the_pinned_bounds_are_unchanged_by_the_fix():
    """For the lab target at 1.5 m (inside the band, within half a cell of the bin): dominant_line_range_m is the target (within x_r + 5e-3 cell), the margin is positive, `mirror_ratio_band_max`
    equals the independent half-cell kernel-ratio maximum (the fix adds positions only outside that neighbourhood), and the new fields carry units and kinds."""
    re, _, _ = exact_record(1.5)
    b = SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", range_m=1.5, max_mirror_ratio=0.2)
    assert abs(b.dominant_line_range_m - 1.5) <= B.X_R + 5.0e-3 * CELL and b.dominant_line_band_margin_m > 0.0
    assert b.mirror_ratio_band_max == pytest.approx(B.independent_ratio_max(PLAN, b, *BAND), rel=1e-9)
    for name in ("dominant_line_range_m", "dominant_line_band_margin_m"):
        assert name in b.units and b.kinds[name] == "estimate"
    assert b.straddle_status == "WITHIN_MAINLOBE" and not any("dominant line" in w and "from the selected bin" in w for w in b.warnings)


def test_a_strong_static_line_three_cells_outside_the_band_does_not_hide_or_replace_the_target():
    """Discrimination between a line and a SIDELOBE: a static line 3x stronger at 2.4 m (0.6 m = 2 cells beyond the band edge, 3.03 cells from the oscillating target) must neither be taken for the
    dominant line of the bin (its contribution A |K(3 cells)| = 3 x 0.0045 = 0.014 against the target's ~1) nor make the route refuse. Hann kernel at 3.03 cells: |K| < 0.01 (scipy oracle below)."""
    re, _, _ = exact_record(1.5, extra=[(2.4, 3.0, 0.3)])
    kf, _, _ = B.kernel(PLAN, M_FFT)
    sep = (2.4 - 1.5) / CELL * M_FFT / PLAN.n_steps
    assert 3.0 * abs(kf(sep)) < 0.05
    b = SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", range_m=1.5, max_mirror_ratio=0.2)
    assert abs(b.dominant_line_range_m - 1.5) <= 0.5 * CELL and b.dominant_line_band_margin_m > 0.0 and b.straddle_status == "WITHIN_MAINLOBE"


def test_the_straddle_indicator_is_the_true_separation_when_the_bin_is_a_sidelobe_of_the_line_iq_and_real_routes():
    """Sidelobe case of the review in a DECLARED-bin form that both routes share: the exact record of a target at 3.0 m (reference-sweep position within x_r), the bin declared at the grid bin nearest
    1.74 m, 4.1 cells from the line (the first Hann sidelobe peaks are at about 2.5 cells and 3.5 cells from it: the NEAREST maximum to the bin is a sidelobe maximum, not the line). The straddle is
    the true separation within the refinement and the status is OUTSIDE_MAINLOBE, for the I/Q route; the real route (band widened to contain the bin and the line) reports the same offset and warns
    that the straddle is not WITHIN_MAINLOBE."""
    re, iq, _ = exact_record(3.0)
    m = int(round(1.74 / SPACING))
    a = SM.displacement_from_sfcw(iq, PLAN, window="hann", n_fft=M_FFT, bin_index=m, dc="none")
    sep = (3.0 - a.bin_range_m) / CELL
    tol = (B.X_R + 5.0e-3 * CELL) / CELL
    assert a.straddle_cells == pytest.approx(sep, abs=tol) and a.straddle_status == "OUTSIDE_MAINLOBE" and abs(sep) > 4.0
    assert any("outside the main lobe edge" in w for w in a.warnings)
    b = SM.displacement_from_sfcw_real(re, PLAN, range_band_m=(1.0, 3.2), window="hann", n_fft=M_FFT, bin_index=m, dc="none", max_mirror_ratio=0.5)
    assert b.straddle_cells == pytest.approx(sep, abs=tol) and b.straddle_status == "OUTSIDE_MAINLOBE"
    assert any("not WITHIN_MAINLOBE" in w for w in b.warnings)                                    # F2: the straddle warning of the real route is pinned
    assert b.dominant_line_band_margin_m > 0.0 and abs(b.dominant_line_range_m - 3.0) <= B.X_R + 5.0e-3 * CELL


# ======================================================================================================================== F2: guards and the noise mapping
def test_a_declared_bin_below_the_band_and_a_declared_range_outside_it_are_refused_with_their_own_parameter():
    """V3: bin_index at 1.04 m (< R_lo = 1.2 m) is refused 'bin_index' (the lower edge of the band is checked for a DECLARED bin). V10: a declared range_m = 1.79 m just outside the band (1.2, 1.78)
    snaps to the in-band grid bin 15 (1.737 m) but is refused 'range_m' (the declaration is checked itself, not only the bin it snaps to). Control: range_m = 1.75 m runs."""
    re, _, _ = exact_record(1.5)
    m_low = int(round(1.04 / SPACING))
    assert m_low * SPACING < BAND[0]
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(re, PLAN, range_band_m=BAND, window="hann", n_fft=M_FFT, bin_index=m_low, dc="none")
    assert e.value.parameter == "bin_index" and "outside the declared positive range band" in str(e.value)
    band2 = (1.2, 1.78)
    assert round(1.79 / SPACING) * SPACING < band2[1] and not 1.79 <= band2[1]                    # the declared range is outside the band, its nearest bin inside
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(re, PLAN, range_band_m=band2, window="hann", n_fft=M_FFT, range_m=1.79, dc="none")
    assert e.value.parameter == "range_m" and "outside the declared band" in str(e.value)
    ok = SM.displacement_from_sfcw_real(re, PLAN, range_band_m=band2, window="hann", n_fft=M_FFT, range_m=1.5, dc="none", max_mirror_ratio=0.2)
    assert ok.bin_range_m == pytest.approx(round(1.5 / SPACING) * SPACING)


def test_degenerate_band_and_the_premise_boundary_are_refused():
    """F2 (V4, V8): a degenerate band R_lo = R_hi is refused 'range_band_m' (need R_lo < R_hi strictly); a plan whose max_range_m EQUALS c/(4 df) is refused 'plan' (the line and its conjugate image
    coincide at c/(4 df): the premise is strict, max_range_m < c/(4 df))."""
    re, _, _ = exact_record(1.5)
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(re, PLAN, range_band_m=(1.5, 1.5), window="hann", n_fft=M_FFT, dc="none")
    assert e.value.parameter == "range_band_m" and "R_lo < R_hi" in str(e.value)
    import dataclasses
    plan_eq = dataclasses.replace(PLAN, max_range_m=0.5 * PLAN.unambiguous_range_m)
    assert plan_eq.max_range_m == 0.5 * plan_eq.unambiguous_range_m
    with pytest.raises(SM.SfcwMotionRefusal) as e:
        SM.displacement_from_sfcw_real(re, plan_eq, range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none")
    assert e.value.parameter == "plan" and "c/(4 df)" in str(e.value)


def test_the_noise_variance_of_a_real_record_is_mapped_end_to_end_to_the_displacement_noise_std():
    """Monte Carlo of the WHOLE route (F2 / V5): the exact lab record (target 1.5 m, 3 mm at 1 Hz, A = 1, one sample per dwell) + white Gaussian noise of per-sample variance v = 0.05^2 on the REAL
    channel, `noise_variance_v2 = v`. Prediction (independent derivation): bin noise = v sum(w^2) / sum(w)^2 (total, real), the quadrature part carries the phase ON AVERAGE half of it, |bin| = A / 2
    (the direct term of Re z), so sigma_x = lambda_eff / (4 pi) sqrt(v sum(w^2) / (2 sum(w)^2)) / (A / 2), times sqrt(1 - 1 / n) (the reference is the series mean). The std of x_noisy - x_clean over
    80 runs x 40 sweeps (3200 independent values: relative standard error 1.25 %, 4 sigma 5 %) must lie within 5 % (4 sigma) + the departure of the quadrature share from one half (the `asym`
    of the existing noise test, < 5 %, DERIVED there, evaluated for the bin here) of the prediction, AND the module's own MODEL value `displacement_noise_std_m` must agree with the prediction
    to 1e-9 (the formula it states). Doubling the variance of the mapping would give sqrt(2) = 41 %: far outside."""
    rng = np.random.default_rng(20261128)
    v = 0.05 ** 2
    z, fs, t0 = B.exact_z(PLAN, N_SW, B.osc_fn(1.5, 3.0e-3, 1.0, B.PHI))
    kw = dict(range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", range_m=1.5, max_mirror_ratio=0.2)
    clean = SM.displacement_from_sfcw_real(R.from_arrays(z.real.copy(), fs, t0), PLAN, noise_variance_v2=v, **kw)
    assert clean.displacement.noise_status == "EVALUATED"
    x0 = np.asarray(clean.displacement_m)
    w = sw.get_window("hann", PLAN.n_steps, fftbins=True)
    nv_bin = v * float(np.sum(w ** 2)) / float(np.sum(w)) ** 2
    kf, _, _ = B.kernel(PLAN, M_FFT)
    x_pos = 2.0 * M_FFT * PLAN.df_hz * 1.5 / PLAN.c_mps
    amp_bin = 0.5 * abs(kf(x_pos - clean.bin_index))                                            # |bin| = (A / 2) |K(x - m)|: the line is not exactly on the bin
    pred = clean.wavelength_m / (4.0 * math.pi) * math.sqrt(nv_bin / 2.0) / amp_bin
    # the module takes |bin| from the data, which also holds the mirror term: |1 + mu| within 1 +- rho_band_max (DERIVED), so its model value agrees to that relative amount
    assert clean.displacement.displacement_noise_std_m == pytest.approx(pred, rel=clean.mirror_ratio_band_max * 1.05 + 1.0e-9)
    errs = []
    for _ in range(80):
        y = z.real + rng.normal(0.0, math.sqrt(v), z.size)
        r = SM.displacement_from_sfcw_real(R.from_arrays(y, fs, t0), PLAN, noise_variance_v2=v, **kw)
        errs.append(np.asarray(r.displacement_m) - x0)
    mc = float(np.std(np.array(errs)))
    k = np.arange(PLAN.n_steps)
    beta_k = 2.0 * math.pi * k * clean.bin_index / M_FFT
    asym = abs(np.sum(w ** 2 * np.exp(2j * beta_k))) / np.sum(w ** 2)
    target = pred * math.sqrt(1.0 - 1.0 / N_SW)
    assert asym < 0.05
    assert abs(mc / target - 1.0) <= 0.05 + asym, (mc, target, asym)    # without a declared variance (and no Stage 7.3 information in a bare array record) the noise model is NOT_EVALUATED, never invented
    bare = SM.displacement_from_sfcw_real(R.from_arrays(z.real.copy(), fs, t0), PLAN, **kw)
    assert bare.displacement.noise_status == "NOT_EVALUATED" and any("noise variance unknown" in w_ for w_ in bare.warnings)


def test_estimate_and_located_line_do_not_depend_on_ground_truth_objects_or_the_adc_reference():
    """The new dominant-line logic reads the digitalized reference sweep only: the located line, the straddle and the bounds are bit-identical for a record rebuilt from the bare array (no x_ref_v, no
    ground truth)."""
    re, _, z = exact_record(1.5)
    t = np.asarray(re.t_s)
    bare = R.from_arrays(np.asarray(re.samples).copy(), float(re.fs), t0=float(t[0]))
    kw = dict(range_band_m=BAND, window="hann", n_fft=M_FFT, dc="none", range_m=1.5, max_mirror_ratio=0.2)
    a = SM.displacement_from_sfcw_real(re, PLAN, **kw)
    b = SM.displacement_from_sfcw_real(bare, PLAN, **kw)
    assert a.dominant_line_range_m == b.dominant_line_range_m and a.straddle_cells == b.straddle_cells and a.mirror_ratio_band_max == b.mirror_ratio_band_max
    assert np.array_equal(np.asarray(a.displacement_m), np.asarray(b.displacement_m))
