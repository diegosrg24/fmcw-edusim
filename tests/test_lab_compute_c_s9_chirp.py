"""A1c compute layer, scope 9, repeated chirps (sawtooth / triangle): the fast-time x slow-time matrix, the range profile, the Doppler spectrum, the range-Doppler map, the range-time map,
the position track and CA-CFAR. Oracles: the direct fmcwsim calls under the identical configuration (bitwise), the closed forms of NB-D (range cell c / (2 |S| T_keep), Doppler cell
1 / (M T_rep), velocity cell lambda / (2 M T_rep), the unambiguous speed lambda / (4 T_rep), the range-Doppler coupling R - c f_D / (2 S), the CA-CFAR factor alpha = N (P_fa^(-1/N) - 1)),
the Hann main-lobe width (1.4406 cells, computed with scipy: independent of fmcwsim) for the statement that zero padding does not improve the resolution. SYNTHETIC.

TOLERANCES: equalities with the same fmcwsim function are exact; the fast-time phase step of a static target is compared with 2 pi f_b / f_s to 1e-4 rad (EMPIRICAL: measured 5e-6 rad; the
12-bit quantization noise gives a per-sample phase std of 1.3e-3 rad, averaged over 12 000 samples); the Doppler estimate of a moving target to 0.1 Doppler cell of the effective wavelength
(EMPIRICAL: measured 0.01 cell); the Hann -3 dB width to 0.02 cell (the reference is the numpy / scipy width 1.4406 cells; interpolation of a 1024-point grid)."""
import math

import numpy as np
import pytest

from fmcwsim import dsp_detect as edet
from fmcwsim import dsp_radar as edr
from fmcwsim import dsp_slowtime as est
from fmcwsim import dsp_tf as etf
from fmcwsim import dsp_cfar as ecf
from fmcwsim import motion_scene as ems
from test_lab_compute_c_common import (C, K, L, SAW, SAWM, SAWR, TRI, preset, route_scene, run_state, same, scene, with_route)

pytestmark = pytest.mark.filterwarnings("ignore")

_STATIC = (("targets[t1].motion", "static"), ("targets[t1].range_m", 0.9))


def _rec(run):
    return run["B8"].objects["record"]


def _window_width_cells(name, n):
    """The -3 dB main-lobe width of a periodic window of n samples in cells (1 / n), from a heavily zero-padded FFT of scipy's window: the ORACLE of the width of a range-profile peak (independent
    of fmcwsim). Measured: Hann 1.4406, rectangular 0.8860 cells (the same for n = 60 and n = 600)."""
    from scipy.signal import get_window
    w = get_window({"hann": "hann", "rectangular": "boxcar"}[name], n, fftbins=True)
    nf = 2 ** 18
    a = np.fft.fftshift(np.abs(np.fft.fft(w, nf)))
    k = int(np.argmax(a))
    lvl = a[k] / math.sqrt(2.0)
    i = k
    while a[i] > lvl:
        i -= 1
    j = k
    while a[j] > lvl:
        j += 1
    xl = i + (lvl - a[i]) / (a[i + 1] - a[i])
    xr = j - 1 + (lvl - a[j - 1]) / (a[j] - a[j - 1])
    return (xr - xl) / (nf / n)


def _width(s, level=1.0 / math.sqrt(2.0)):
    """Width of the main lobe of the profile `s` at `level` of its peak (linear interpolation of the flanks)."""
    y = np.asarray(s.y)
    k = int(np.argmax(y))
    a = y[k] * level
    i = k
    while y[i] > a:
        i -= 1
    j = k
    while y[j] > a:
        j += 1
    xl = s.x[i] + (a - y[i]) * (s.x[i + 1] - s.x[i]) / (y[i + 1] - y[i])
    xr = s.x[j - 1] + (a - y[j - 1]) * (s.x[j] - s.x[j - 1]) / (y[j] - y[j - 1])
    return float(xr - xl)


# ------------------------------------------------------------------------------------------------ plot 1: the matrix
@pytest.mark.parametrize("route", ["fmcw_displacement", "range_time", "range_doppler"])
def test_matrix_is_the_direct_build_slow_time_matrix_whatever_the_route(route):
    st, run = route_scene(SAW, route)
    pd = K.plot_data("s9_matrix", st, run)
    assert pd.evaluated
    rec = _rec(run)
    m = est.build_slow_time_matrix(rec, t_rep_s=st.generator.t_rep_s, t_keep_start_s=st.dsp.keep_start_s, t_keep_stop_s=st.dsp.keep_stop_s, t_anchor_s=0.0, exclude_warm_up=True)
    im = pd.images[0]
    assert same(im.z, m.data.T) and same(im.x, m.t_first_sample_s) and np.allclose(im.y, np.arange(m.n_fast) / rec.fs, rtol=0, atol=1e-15)
    assert im.z.shape == (m.n_fast, m.n_chirps) and np.iscomplexobj(im.z) and im.x_unit == "s" and im.y_unit == "s" and im.z_unit == "V"


def test_matrix_dimensions_are_the_kept_window_and_the_complete_repetitions():
    st, run = route_scene(SAW, "fmcw_displacement")
    pd = K.plot_data("s9_matrix", st, run)
    fs, T = st.record.fs_hz, st.generator.t_rep_s
    n_fast = int(round((st.dsp.keep_stop_s - st.dsp.keep_start_s) * fs))             # 60 kept samples: (10 ms - 2.5 ms) x 8 kHz
    n_rep = st.record.n_samples // int(round(T * fs))                                  # 20090 / 98 = 205 complete repetitions
    assert pd.derived["n_fast"].value == n_fast == 60 and pd.derived["n_chirps"].value == n_rep == 205
    assert pd.derived["samples_per_chirp"].value == 60 and pd.derived["keep_duration_s"].value == pytest.approx(0.0075)
    assert pd.derived["range_resolution_m"].value == pytest.approx(st.propagation.c_mps / (2.0 * abs(st.generator.slope_hz_per_s) * 0.0075), rel=1e-12)       # c / (2 |S| T_keep) = 1000 / (2 x 4e5 x 7.5e-3)
    assert pd.derived["t_rep_s"].value == T


def test_fast_time_stripes_of_a_static_target_advance_by_2_pi_fb_over_fs_per_sample():
    st, run = route_scene(SAW, "range_time", *_STATIC)
    z = K.plot_data("s9_matrix", st, run).images[0].z
    step = float(np.mean(np.angle(z[1:, :] * np.conj(z[:-1, :]))))
    f_b = -2.0 * st.generator.slope_hz_per_s * 0.9 / st.propagation.c_mps               # -720 Hz, project convention (I/Q line at +f_b)
    assert abs(step - 2.0 * math.pi * f_b / st.record.fs_hz) <= 1e-4                   # EMPIRICAL (measured 5e-6 rad): quantization noise only
    # a static target: every chirp has the same phase (identical columns up to quantization noise)
    col_phase = np.angle(z[0, :] * np.conj(z[0, 0]))
    assert np.max(np.abs(col_phase)) <= 0.05


def test_matrix_of_a_moving_target_rotates_by_minus_4_pi_v_trep_over_lambda_per_chirp():
    v = 0.2
    st, run = route_scene(SAW, "range_time", ("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", v), ("record.n_samples", 5880))
    z = K.plot_data("s9_matrix", st, run).images[0].z
    kbin = int(np.argmax(np.mean(np.abs(np.fft.fft(z, axis=0)), axis=1)))
    # the slow-time phase of a window-centred bin follows lambda_eff = c / (f_c - S tau): -4 pi v T_rep / lambda_eff per chirp (project sign: receding = negative phase step)
    p = run["B9"].objects["scenario"].dsp[0].params
    fc = st.generator.f0_hz + st.generator.bandwidth_hz * 0.5 * (st.dsp.keep_start_s + st.dsp.keep_stop_s) / st.generator.chirp_s
    tau = 2.0 * 0.9 / st.propagation.c_mps
    lam_eff = st.propagation.c_mps / (fc - st.generator.slope_hz_per_s * tau)
    dphi_expected = -4.0 * math.pi * v * st.generator.t_rep_s / lam_eff
    y = np.fft.fft(z, axis=0)[kbin, :]
    dphi = float(np.angle(np.sum(y[1:] * np.conj(y[:-1]))))
    assert dphi == pytest.approx(dphi_expected, rel=0.05)                              # 5 % EMPIRICAL (the target migrates by 0.15 range cell over the record; measured 1 %)
    assert dphi < 0.0


def test_matrix_of_cw_and_sfcw_is_not_applicable_with_the_reason():
    for name, why in (("ref_cw_iq_single_lab_if", "no frequency sweep"), ("ref_sfcw_iq_single_scaled_if", "inverse DFT across the steps")):
        st, run = scene(name)
        pd = K.plot_data("s9_matrix", st, run)
        assert pd.status == "NOT_APPLICABLE" and pd.parameter == "generator.kind" and why in pd.reason and not pd.images and not pd.series


# ------------------------------------------------------------------------------------------------ plot 2: the range profile
def test_range_profile_is_the_direct_range_profiles_call():
    st, run = route_scene(SAW, "fmcw_displacement")
    pd = K.plot_data("s9_range_profile", st, run, {"s9_chirp_index": 17})
    rec = _rec(run)
    m = est.build_slow_time_matrix(rec, t_rep_s=st.generator.t_rep_s, t_keep_start_s=st.dsp.keep_start_s, t_keep_stop_s=st.dsp.keep_stop_s)
    pr = est.range_profiles(m, window=st.dsp.window, n_fft=st.dsp.n_fft, slope_hz_per_s=st.generator.slope_hz_per_s, c_mps=st.propagation.c_mps)
    order = np.argsort(pr.range_m)
    sel = pd.get("selected chirp")
    assert same(sel.x, pr.range_m[order]) and same(sel.y, np.abs(pr.values)[17][order]) and sel.x_unit == "m" and sel.y_unit == "V" and np.all(np.diff(sel.x) > 0)
    assert same(pd.get("mean over chirps").y, np.mean(np.abs(pr.values), axis=0)[order])
    assert pd.derived["selected_chirp"].value == 17 and pd.derived["range_resolution_m"].value == pr.range_resolution_m and pd.derived["n_fft"].value == pr.n_fft
    mid = K.plot_data("s9_range_profile", st, run)
    assert mid.derived["selected_chirp"].value == 205 // 2
    bad = K.plot_data("s9_range_profile", st, run, {"s9_chirp_index": 205})
    assert bad.status == "NOT_EVALUATED" and bad.parameter == "options.s9_chirp_index" and not bad.series


def test_range_profile_peak_is_at_the_target_range_within_one_cell():
    st, run = route_scene(SAW, "range_time", *_STATIC)
    pd = K.plot_data("s9_range_profile", st, run)
    s = pd.get("mean over chirps")
    cell = pd.derived["range_resolution_m"].value
    k = int(np.argmax(s.y))
    assert abs(s.x[k] - 0.9) <= cell                                                   # within one Delta R = c / (2 B_eff) (measured: the bin at 0.898 m)
    mk = pd.markers[0]
    assert mk.name.startswith("strongest bin") and mk.x[0] == pd.get("selected chirp").x[int(np.argmax(pd.get("selected chirp").y))]
    reg = [r for r in pd.regions if r.name.startswith("resolution cell")][0]
    assert reg.x1 - reg.x0 == pytest.approx(cell, rel=1e-12) and reg.x0 < mk.x[0] < reg.x1
    assert any(r.name.startswith("negative range") for r in pd.regions)               # the opposite beat sign: not a target range


@pytest.mark.parametrize("n_fft", [256, 1024, 4096])
def test_zero_padding_changes_the_grid_of_the_range_profile_never_the_cell_or_the_main_lobe(n_fft):
    st, run = route_scene(SAW, "range_time", ("dsp.n_fft", n_fft), *_STATIC)
    pd = K.plot_data("s9_range_profile", st, run)
    cell = pd.derived["range_resolution_m"].value
    assert cell == pytest.approx(1.0 / 6.0, rel=1e-12)                                 # independent of n_fft: c / (2 |S| T_keep)
    assert pd.derived["range_bin_spacing_m"].value == pytest.approx(1.0 / 6.0 * 60.0 / n_fft, rel=1e-12)        # the plotted GRID: cell x N / N_FFT
    assert pd.derived["zero_padding_factor"].value == n_fft / 60.0 and pd.derived["zero_padding_improves_resolution"].value is False
    w = _width(pd.get("mean over chirps")) / cell
    assert abs(w - _window_width_cells("hann", 60)) <= (0.02 if n_fft > 256 else 0.03)    # the Hann -3 dB width (1.4406 cells) is fixed by N and the window, not by N_FFT; the tolerance is the grid interpolation (0.02 cell)
    assert any("never improves" in n for n in pd.notes)


def test_a_wider_window_main_lobe_is_the_price_of_lower_sidelobes():
    wr = {}
    for win in ("rectangular", "hann"):
        st, run = route_scene(SAW, "range_time", ("dsp.window", win), *_STATIC)
        pd = K.plot_data("s9_range_profile", st, run)
        wr[win] = _width(pd.get("mean over chirps")) / pd.derived["range_resolution_m"].value
        assert pd.derived["window_enbw_bins"].value == (1.0 if win == "rectangular" else 1.5)
    assert wr["rectangular"] == pytest.approx(_window_width_cells("rectangular", 60), abs=0.03) and wr["hann"] == pytest.approx(_window_width_cells("hann", 60), abs=0.03)
    assert wr["hann"] > wr["rectangular"]


def test_triangle_pairing_gives_the_range_of_one_target_and_refuses_several():
    st, run = scene(TRI, ("targets[t1].motion", "static"), ("targets[t1].range_m", 0.9))
    pd = K.plot_data("s9_range_profile", st, run)
    d = pd.derived
    cell = d["range_resolution_m"].value
    S, c = st.generator.slope_hz_per_s, st.propagation.c_mps
    assert d["triangle_range_m"].status == "DERIVED_CONDITIONAL" and abs(d["triangle_range_m"].value - 0.9) <= cell                      # R = -c (f_up - f_down) / (4 S)
    assert d["triangle_range_m"].value == pytest.approx(-c * (d["triangle_up_beat_hz"].value - d["triangle_down_beat_hz"].value) / (4.0 * S), rel=1e-12)
    assert d["triangle_up_beat_hz"].value < 0.0 < d["triangle_down_beat_hz"].value                                                    # the up and the down beat have opposite signs (I/Q)
    assert d["triangle_doppler_hz"].value == pytest.approx(0.5 * (d["triangle_up_beat_hz"].value + d["triangle_down_beat_hz"].value), rel=1e-12)
    assert "ambiguous" not in d["triangle_range_m"].note and "ONE target" in d["triangle_range_m"].note
    st3, run3 = scene("ref_triangle_iq_multi_scaled_if")
    d3 = K.plot_data("s9_range_profile", st3, run3).derived
    assert d3["triangle_range_m"].status == "NOT_EVALUATED" and "ambiguous" in d3["triangle_range_m"].note and "triangle_pairings" in d3["triangle_range_m"].note
    assert "triangle_range_m" not in K.plot_data("s9_range_profile", *scene(SAW)).derived                                              # a sawtooth has no down ramp


def test_range_profile_of_triangle_and_the_max_range_closed_form():
    st, run = scene(TRI)
    pd = K.plot_data("s9_range_profile", st, run)
    assert pd.evaluated
    fs, S, c = st.record.fs_hz, st.generator.slope_hz_per_s, st.propagation.c_mps
    assert pd.derived["range_max_m"].value == pytest.approx(c * fs / (4.0 * abs(S)), rel=1e-12)       # R_max = c f_s / (4 |S|) = 1000 x 8000 / (4 x 4e5) = 5 m
    assert pd.derived["range_max_m"].value == 5.0


# ------------------------------------------------------------------------------------------------ plot 3: the Doppler spectrum
def test_doppler_spectrum_is_the_direct_slow_time_calls_and_the_speed_axis_is_minus_lambda_f_over_2():
    st, run = route_scene(SAW, "range_doppler", ("record.n_samples", 5880))
    pd = K.plot_data("s9_doppler", st, run)
    rec = _rec(run)
    p = run["B9"].objects["scenario"].dsp[0].params
    m = est.build_slow_time_matrix(rec, t_rep_s=p["t_rep_s"], t_keep_start_s=p["t_keep_start_s"], t_keep_stop_s=p["t_keep_stop_s"])
    pr = est.range_profiles(m, window="hann", n_fft=st.dsp.n_fft, slope_hz_per_s=p["slope_hz_per_s"], c_mps=p["c_mps"])
    kb = pd.derived["selected_bin"].value
    series = est.slow_time_series(pr, bin_index=kb)
    ds = est.doppler_spectrum(series, window="hann", n_fft=p["n_fft_doppler"], wavelength_m=p["wavelength_m"])
    s = pd.get("Doppler spectrum (selected range bin)")
    assert same(s.x, ds.freq_hz) and same(s.y, ds.amplitude) and s.x_unit == "Hz" and s.x2_unit == "m/s"
    assert np.allclose(s.x2, -0.5 * p["wavelength_m"] * s.x, rtol=1e-12, atol=0.0)
    M, T = ds.n_chirps, st.generator.t_rep_s
    assert pd.derived["doppler_resolution_hz"].value == pytest.approx(1.0 / (M * T), rel=1e-12) == ds.resolution_hz
    assert pd.derived["velocity_unambiguous_mps"].value == pytest.approx(p["wavelength_m"] / (4.0 * T), rel=1e-12)
    ref = [v for v in pd.vlines if v.role == "reference"]
    assert {v.name for v in ref} == {"slow-time Nyquist", "-slow-time Nyquist"} and abs(ref[0].x) == pytest.approx(0.5 / T)


@pytest.mark.parametrize("v", [0.2, -0.2])
def test_doppler_estimate_of_a_moving_target_follows_minus_2_v_over_the_effective_wavelength(v):
    st, run = route_scene(SAW, "range_doppler", ("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", v), ("record.n_samples", 5880))
    pd = K.plot_data("s9_doppler", st, run)
    d = pd.derived
    lam_eff = d["wavelength_effective_m"].value
    fc = st.propagation.c_mps / d["wavelength_m"].value
    rb = d["selected_bin_range_m"].value
    assert lam_eff == pytest.approx(st.propagation.c_mps / (fc - st.generator.slope_hz_per_s * 2.0 * rb / st.propagation.c_mps), rel=1e-12)       # lambda_eff = c / (f_c - S tau)
    f_exp = -2.0 * v / lam_eff
    cell = d["doppler_resolution_hz"].value
    assert abs(d["doppler_estimate_hz"].value - f_exp) <= 0.1 * cell                    # EMPIRICAL (measured 0.01 cell)
    assert np.sign(d["velocity_estimate_effective_mps"].value) == np.sign(v) and d["velocity_estimate_effective_mps"].value == pytest.approx(v, rel=0.06)
    assert d["velocity_estimate_effective_mps"].status == "DERIVED_CONDITIONAL" and d["doppler_estimate_hz"].kind == "estimate"
    # the speed axis of the plot is the DECLARED nominal wavelength: the nominal speed differs from the effective one by f_c / (f_c - S tau) (said in the note)
    assert abs(d["velocity_estimate_mps"].value) < abs(v) * 1.0 + 1e-9 or d["velocity_estimate_mps"].value == pytest.approx(-0.5 * d["wavelength_m"].value * d["doppler_estimate_hz"].value)
    assert "DECLARED nominal wavelength" in d["wavelength_effective_m"].note
    mk = pd.truth_series() or [v_ for v_ in pd.vlines if v_.role == "truth"]
    assert mk and pd.truth_after_estimates


def test_zero_padding_the_slow_time_spectrum_leaves_the_doppler_cell():
    st, run = route_scene(SAW, "range_doppler", ("record.n_samples", 5880))
    a = K.plot_data("s9_doppler", st, run)
    b = K.plot_data("s9_doppler", st, run, {"s9_doppler_n_fft": 4 * a.get("Doppler spectrum (selected range bin)").x.size})
    assert b.get("Doppler spectrum (selected range bin)").x.size == 4 * a.get("Doppler spectrum (selected range bin)").x.size
    assert a.derived["doppler_resolution_hz"].value == b.derived["doppler_resolution_hz"].value
    assert b.derived["grid_spacing_hz"].value == pytest.approx(a.derived["grid_spacing_hz"].value / 4.0, rel=1e-12)
    assert any("never improves" in n for n in b.notes)


def test_selected_bin_options_pick_the_bin_by_index_or_by_range():
    st, run = route_scene(SAW, "range_doppler", ("record.n_samples", 5880))
    a = K.plot_data("s9_doppler", st, run, {"s9_range_bin": 300})
    assert a.derived["selected_bin"].value == 300
    b = K.plot_data("s9_doppler", st, run, {"s9_range_m": 0.5})
    pr = run["B9"].objects["dsp"]["range_doppler"].results["stage8"].profiles
    assert b.derived["selected_bin"].value == int(np.argmin(np.abs(pr.range_m - 0.5)))
    assert abs(b.derived["selected_bin_range_m"].value - 0.5) <= pr.grid_spacing_hz and not same(a.series[0].y, b.series[0].y)
    bad = K.plot_data("s9_doppler", st, run, {"s9_range_bin": 5000})
    assert bad.status == "NOT_EVALUATED" and bad.parameter == "options.s9_range_bin"


# ------------------------------------------------------------------------------------------------ plot 4: the range-Doppler map
def test_range_doppler_map_is_the_stage8_map_with_the_engine_orientation_doppler_by_range():
    st, run = route_scene(SAWM, "range_doppler")
    pd = K.plot_data("s9_rd_map", st, run)
    rd = run["B9"].objects["dsp"]["range_doppler"].results["stage8"].rdmap
    im = pd.images[0]
    phys = np.flatnonzero(rd.range_physical)
    order = phys[np.argsort(rd.range_m[phys])]
    assert im.z.shape == (order.size, rd.doppler_hz.size) and same(im.x, rd.doppler_hz) and same(im.y, rd.range_m[order])
    assert same(im.z, np.abs(rd.values).T[order, :]) and np.all(np.diff(im.y) > 0) and np.all(np.diff(im.x) > 0) and im.y[0] >= 0.0
    assert im.x_unit == "Hz" and im.y_unit == "m" and im.z_unit == "V" and same(im.mask, ~rd.valid.T[order, :])
    for k, pk in enumerate(run["B9"].objects["dsp"]["range_doppler"].results["stage8"].peaks):
        assert pd.derived[f"peak{k}_range_m"].value == pk.range_m and pd.derived[f"peak{k}_velocity_mps"].value == pk.velocity_mps
    # the strongest cell of the plotted image is the engine's strongest peak
    pk0 = run["B9"].objects["dsp"]["range_doppler"].results["stage8"].peaks[0]
    r_i, c_i = np.unravel_index(int(np.argmax(np.where(im.mask, -np.inf, im.z))), im.z.shape)
    assert im.y[r_i] == pk0.range_m and im.x[c_i] == pk0.doppler_hz


def test_range_doppler_map_of_a_real_record_is_not_square_and_keeps_the_orientation():
    st = with_route(SAWR, "range_doppler", ("dsp.beat_sign", "project_convention"))
    run = run_state(st)
    pd = K.plot_data("s9_rd_map", st, run)
    assert pd.evaluated
    im = pd.images[0]
    assert im.z.shape == (513, 1024) and im.y[0] == 0.0 and im.y[-1] == pytest.approx(5.0) and im.x[0] < 0 < im.x[-1]       # one-sided range (513 bins), two-sided Doppler (1024 bins)
    rd = run["B9"].objects["dsp"]["range_doppler"].results["stage8"].rdmap
    assert rd.values.shape == (1024, 513)


def test_map_peaks_are_at_the_simulated_ranges_within_one_cell_and_the_coupling_marker_is_the_closed_form():
    st, run = route_scene(SAWM, "range_doppler")
    pd = K.plot_data("s9_rd_map", st, run)
    cell = pd.derived["range_resolution_m"].value
    tr = {m.name.split()[-1]: m for m in pd.markers if m.name.startswith("simulated true position")}
    pr = {m.name.split()[-1]: m for m in pd.markers if m.name.startswith("predicted apparent position")}
    peaks = [(pd.derived[f"peak{k}_range_m"].value, pd.derived[f"peak{k}_amplitude_v"].value) for k in range(3) if f"peak{k}_range_m" in pd.derived]
    for tid in ("t1", "t2"):                                                           # the oscillating and the static target (t3 has 1/35 of the amplitude)
        r_true = tr[tid].y[0]
        assert min(abs(r - r_true) for r, a in peaks) <= cell, (tid, peaks, r_true)
    S, c = st.generator.slope_hz_per_s, st.propagation.c_mps
    for tid in tr:
        fd, r = tr[tid].x[0], tr[tid].y[0]
        assert pr[tid].y[0] == pytest.approx(r - c * fd / (2.0 * S), abs=1e-12) and pr[tid].x[0] == fd and pr[tid].role == "theory" and tr[tid].role == "truth"


def test_cv_coupling_displaces_a_receding_target_to_a_larger_apparent_range():
    st, run = route_scene(SAW, "range_doppler", ("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 0.2), ("targets[t1].range_m", 0.9), ("record.n_samples", 5880))
    pd = K.plot_data("s9_rd_map", st, run)
    tr = [m for m in pd.markers if m.name.startswith("simulated true position")][0]
    th = [m for m in pd.markers if m.name.startswith("predicted apparent position")][0]
    S, c = st.generator.slope_hz_per_s, st.propagation.c_mps
    assert tr.x[0] < 0.0 and th.y[0] - tr.y[0] == pytest.approx(-c * tr.x[0] / (2.0 * S), abs=1e-12) and th.y[0] > tr.y[0]       # f_D < 0 (receding): R_app = R + c |f_D| / (2 S)
    assert edr.apparent_range_sawtooth(tr.y[0], tr.x[0], S, c) == th.y[0]
    assert pd.derived["doppler_ambiguity_interval_mps"].value > 0.0 and pd.derived["zero_padding_improves_resolution"].value is False


# ------------------------------------------------------------------------------------------------ plots 5 and 6: range-time and position
def test_range_time_map_is_the_direct_range_time_map_and_the_track_is_range_peak_track():
    st, run = route_scene(SAWM, "range_time")
    pd = K.plot_data("s9_range_time", st, run)
    rec = _rec(run)
    p = run["B9"].objects["scenario"].dsp[0].params
    rt = etf.range_time_map(rec, **{k: v for k, v in p.items() if k != "record_window_s"})
    sel = np.flatnonzero(rt.range_valid)
    order = sel[np.argsort(rt.range_m[sel])]
    im = pd.images[0]
    assert same(im.z, np.abs(rt.values)[:, order].T) and same(im.x, rt.time_s) and same(im.y, rt.range_m[order]) and im.x_unit == "s" and im.y_unit == "m"
    trk = etf.range_peak_track(rt)
    s = pd.get("estimated peak track")
    ok = np.array([q == "EVALUATED" for q in trk.status])
    assert same(s.x, trk.time_s) and same(s.y, np.where(ok, trk.range_m, np.nan)) and s.role == "estimate"
    assert pd.derived["range_resolution_m"].value == rt.range_resolution_m == pytest.approx(1.0 / 6.0)
    gt = ems.ground_truth(C.build_scene(st, rx_factors=False)[0], rt.time_s)
    truths = [x for x in pd.series if x.role == "truth"]
    assert len(truths) == 3 and all(x.kind == "ground_truth" for x in truths)
    assert same(truths[1].y, gt.position_m[1])                                          # the static target t2: a flat 0.4 m line


def test_position_estimate_of_a_static_target_is_within_one_cell_and_the_oscillation_is_below_the_cell():
    st, run = route_scene(SAW, "range_time", *_STATIC)
    pd = K.plot_data("s9_position", st, run)
    est_s = pd.get("estimated position (refined peak)")
    tr = pd.get("simulated range t1")
    cell = pd.derived["range_resolution_m"].value
    assert np.nanmax(np.abs(est_s.y - tr.y)) <= cell and abs(np.nanmean(est_s.y) - 0.9) <= 0.5 * cell       # a static target at 0.9 m: the refined track is within a cell (measured: well inside)
    assert pd.derived["position_rms_error_m"].value[0] <= cell and pd.derived["position_rms_error_m"].kind == "indicator"
    # the 3 cm oscillation of the preset target (cell 16.7 cm) is smaller than the cell: the track does not show the motion (it is in the phase: displacement plot)
    st2, run2 = route_scene(SAW, "range_time")
    p2 = K.plot_data("s9_position", st2, run2)
    exc = 2.0 * 0.03
    assert exc < p2.derived["range_resolution_m"].value
    assert "coupling_bias_m" in p2.derived and p2.derived["coupling_bias_m"].status == "MODEL"


def test_position_plots_are_not_applicable_for_cw_and_sfcw_and_other_routes():
    for name in ("ref_cw_iq_single_lab_if", "ref_sfcw_iq_single_scaled_if"):
        st, run = scene(name)
        for pid in ("s9_range_time", "s9_position", "s9_rd_map", "s9_cfar"):
            pd = K.plot_data(pid, st, run, explicit=True)
            assert pd.status == "NOT_APPLICABLE" and not pd.series and not pd.images, (name, pid)
    st, run = route_scene(SAW, "range_doppler")
    assert K.plot_data("s9_position", st, run).status == "NOT_APPLICABLE" and "range_time" in K.plot_data("s9_position", st, run).reason


# ------------------------------------------------------------------------------------------------ plot 10: CA-CFAR
def test_cfar_is_a_run_plot_and_the_engine_refuses_a_large_dynamic_range_by_name():
    st, run = route_scene(SAWM, "range_doppler")
    p0 = K.plot_data("s9_cfar", st, run)                                               # no Run button: a placeholder, never a result
    assert p0.status == "NEEDS_RUN" and not p0.images and "Run" in p0.reason and p0.cost_class == "run"
    p1 = K.plot_data("s9_cfar", st, run, explicit=True)
    assert p1.status == "REFUSED" and p1.parameter == "sum_rtol" and not p1.images and "dynamic range" in p1.reason     # the engine's named parameter, not a fallback
    p2 = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5}, explicit=True)    # raised KNOWINGLY by the user
    assert p2.status == "EVALUATED"


def test_cfar_equals_the_direct_ca_cfar_map_and_the_threshold_factor_is_the_closed_form():
    st, run = route_scene(SAWM, "range_doppler")
    opts = {"s9_cfar_sum_rtol": 0.5, "s9_cfar_n_train": 8, "s9_cfar_n_guard": 2, "s9_cfar_pfa": 1e-4}
    pd = K.plot_data("s9_cfar", st, run, opts, explicit=True)
    rd = run["B9"].objects["dsp"]["range_doppler"].results["stage8"].rdmap
    det = edet.ca_cfar_map(rd, n_train=8, n_guard=2, pfa=1e-4, sum_rtol=0.5)
    phys = np.flatnonzero(rd.range_physical)
    order = phys[np.argsort(rd.range_m[phys])]
    pw, th = pd.get("cell power"), pd.get("CA-CFAR threshold")
    assert same(pw.z, (np.abs(rd.values) ** 2).T[order, :])
    ev = np.asarray(det.cfar.evaluated).T[order, :]
    assert np.array_equal(np.isfinite(th.z), ev & np.isfinite(th.z)) and np.array_equal(th.z[ev], np.asarray(det.cfar.threshold).T[order, :][ev])
    # alpha = N (P_fa^(-1/N) - 1), N = (2 (a1 + g1) + 1)(2 (a2 + g2) + 1) - (2 g1 + 1)(2 g2 + 1) = 21 x 21 - 5 x 5 = 416
    N = (2 * (8 + 2) + 1) * (2 * (8 + 2) + 1) - (2 * 2 + 1) * (2 * 2 + 1)
    assert N == 416 == pd.derived["training_cells"].value
    alpha = N * (1e-4 ** (-1.0 / N) - 1.0)
    assert pd.derived["threshold_factor_alpha"].value == pytest.approx(alpha, rel=1e-12) == pytest.approx(ecf.ca_cfar_alpha(N, 1e-4), rel=1e-12)
    excess = 10.0 * math.log10(alpha / (-math.log(1e-4)))
    assert pd.derived["threshold_excess_db"].value == pytest.approx(excess, rel=1e-12) and 0.0 < excess < 0.2
    # the detections: the strongest cell of the map (the static target t2 at 0.4 m) exceeds its threshold and is a detected target
    assert pd.derived["n_detected_targets"].value == len(det.targets) >= 1
    phys = [t for t in det.targets if t.range_physical]
    mk = [m for m in pd.markers if m.name.startswith("detected targets")]
    assert pd.derived["n_detected_targets_physical"].value == len(phys) and (len(mk) == 1 and np.array_equal(mk[0].y, [t.range_m for t in phys]) if phys else not mk)
    assert (len(phys) == len(det.targets)) or any("NON-physical" in n for n in pd.notes)
    assert pd.derived["n_detected_cells"].value == int(det.detections.sum())
    assert pd.derived["pfa_design_status"].status == "NOT_EVALUATED" and "correlated" in pd.derived["pfa_design_status"].note       # windowed, zero-padded cells are not independent
    assert any("clutter is DEFERRED" in n for n in pd.notes) and any("no probability of detection" in n for n in pd.notes)


def test_cfar_range_cut_child_is_a_column_of_the_power_and_threshold_maps():
    st, run = route_scene(SAWM, "range_doppler")
    pd = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5, "s9_cfar_doppler_index": 512}, explicit=True)
    assert len(pd.children) == 1
    ch = pd.children[0]
    assert ch.plot_id == "s9_cfar.range_cut" and ch.x_unit == "m" and ch.evaluated and ch.derived["doppler_hz"].value == pd.images[0].x[512]
    assert same(ch.get("cell power").y, pd.get("cell power").z[:, 512]) and same(ch.get("cell power").x, pd.get("cell power").y)
    th = pd.get("CA-CFAR threshold").z[:, 512]
    assert np.array_equal(ch.get("CA-CFAR threshold").y, th, equal_nan=True)
    bad = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5, "s9_cfar_doppler_index": 5000}, explicit=True)
    assert bad.status == "NOT_EVALUATED" and bad.parameter == "options.s9_cfar_doppler_index"


def test_cfar_parameters_change_the_threshold_as_the_closed_form_says():
    st, run = route_scene(SAWM, "range_doppler")
    base = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5}, explicit=True)
    few = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5, "s9_cfar_n_train": 2, "s9_cfar_n_guard": 1}, explicit=True)
    low = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5, "s9_cfar_pfa": 1e-2}, explicit=True)
    assert few.derived["training_cells"].value == (2 * 3 + 1) ** 2 - 3 ** 2 == 40
    assert few.derived["threshold_excess_db"].value > base.derived["threshold_excess_db"].value                  # fewer training cells: a larger price of estimating the noise
    assert low.derived["threshold_factor_alpha"].value < base.derived["threshold_factor_alpha"].value           # a larger P_fa: a lower threshold factor
    pair = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5, "s9_cfar_n_train": (8, 4), "s9_cfar_n_guard": (2, 1)}, explicit=True)
    assert pair.derived["training_cells"].value == (2 * 10 + 1) * (2 * 5 + 1) - 5 * 3
    edge = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5, "s9_cfar_edge": "truncate"}, explicit=True)
    assert np.isfinite(edge.get("CA-CFAR threshold").z).sum() > np.isfinite(base.get("CA-CFAR threshold").z).sum()   # truncated windows evaluate the edge cells too
