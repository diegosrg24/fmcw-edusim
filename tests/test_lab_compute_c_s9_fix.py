"""A1c fix pass, scopes 8 and 9: the Doppler basis of the range-Doppler truth marker, the CA-CFAR guard against the zero-padded main lobe, and the exactness of the view-option dependency
table for scopes 8 and 9. SYNTHETIC.

Findings closed here: sci-A1c-F4 (the 'simulated true position' marker used the exact Doppler at the sweep start while the map axis, the peak velocities and the cells use the carrier of the
kept-window centre), sci-A1c-F6 (the default guard of 2 cells is narrower than the zero-padded main lobe: the plot looked like a failed detector and did not say why), ui-A1c-F04 (a view
change recomputed every plot).

ORACLES (independent of the code under test): -2 v / lambda for the Doppler of a constant velocity; the first null of a Hann window at +-2 unpadded bins (closed form of its DTFT, checked
numerically below with numpy); the bit-identity of a plot that does not depend on the changed option.
TOLERANCES: the marker and the closed form agree to 1e-12 (the same float expression); the main-lobe half-width is the first local minimum of the window on a 64-times padded grid (EMPIRICAL
in the engine), so it is the exact 2 bins to within 1/64 bin = 0.8 % of 2: 2 % is asserted."""
import math

import numpy as np
import pytest

from fmcwsim import dsp_window as edw
from test_lab_compute_c_common import C, CWI, K, L, SAW, SAWM, preset, route_scene, run_state, same, scene
from test_lab_compute_c_s7_fix import _signature

pytestmark = pytest.mark.filterwarnings("ignore")


def test_the_range_doppler_truth_marker_is_on_the_basis_of_the_map_axis_not_of_the_sweep_start():
    st, run = route_scene(SAW, "range_doppler", ("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 0.2), ("targets[t1].range_m", 0.9), ("record.n_samples", 5880))
    pd = K.plot_data("s9_rd_map", st, run)
    tr = [m for m in pd.markers if m.name.startswith("simulated true position")][0]
    lam = K.derived_quantities("S9", st, run)["wavelength_m"].value                  # the wavelength the route declares: the carrier of the kept-window centre
    f0 = st.generator.f0_hz
    lam_f0 = st.propagation.c_mps / f0
    assert lam != pytest.approx(lam_f0, rel=1e-3)                                    # the window-centre carrier differs from f0 in this sweep (scaled scene: f_c / f_0 = 3.5)
    assert tr.x[0] == pytest.approx(-2.0 * 0.2 / lam, rel=1e-12)                    # closed form of the marker: f_D = -2 v / lambda of the SAME wavelength as the axis
    assert -lam * tr.x[0] / 2.0 == pytest.approx(0.2, rel=1e-12)                    # the velocity of the marker through the map's own conversion v = -lambda f_D / 2 is the simulated v
    assert "kept-window centre" in tr.note and "basis of the map axis" in tr.note
    old = -2.0 * 0.2 / lam_f0                                                        # what the marker was (exact Doppler at f_0, first order): a different number
    assert abs(tr.x[0] - old) > 0.5 * abs(old)
    th = [m for m in pd.markers if m.name.startswith("predicted apparent position")][0]
    S, c = st.generator.slope_hz_per_s, st.propagation.c_mps
    assert th.y[0] - tr.y[0] == pytest.approx(-c * tr.x[0] / (2.0 * S), abs=1e-12)  # the coupling offset -c f_D / (2 S) uses the same f_D


def _hann_first_null_bins(n=256, pad=64):
    w = np.hanning(n + 1)[:-1]                                                       # the periodic Hann window
    spec = np.abs(np.fft.fft(w, n * pad))[: n * pad // 2]
    i = int(np.argmax(np.diff(spec) > 0))                                            # first sample where the magnitude starts to rise again = the first null
    return i / pad


def test_the_cfar_guard_note_compares_the_guard_with_the_zero_padded_main_lobe():
    st, run = route_scene(SAWM, "range_doppler")
    assert _hann_first_null_bins() == pytest.approx(2.0, abs=1.0 / 64.0)             # closed form: Hann nulls at +-2 bins (independent numpy check)
    rd = K.plot_data("s9_rd_map", st, run)
    zr = rd.derived["n_fft_range"].value / rd.derived["n_fast"].value
    zd = rd.derived["n_fft_doppler"].value / rd.derived["n_chirps"].value
    assert st.dsp.window == "hann"
    cf = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 1.0}, explicit=True)
    assert cf.evaluated
    assert cf.derived["main_lobe_half_width_range_cells"].value == pytest.approx(2.0 * zr, rel=2e-2)
    assert cf.derived["main_lobe_half_width_doppler_cells"].value == pytest.approx(2.0 * zd, rel=2e-2)
    assert any("narrower than the zero-padded main lobe" in w for w in cf.warnings) and any("self-masking" in w for w in cf.warnings)       # the default guard of 2 is narrower
    wide = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 1.0, "s9_cfar_n_guard": int(math.ceil(2.0 * max(zr, zd))) + 1, "s9_cfar_n_train": 24}, explicit=True)
    assert wide.evaluated and not any("narrower than the zero-padded main lobe" in w for w in wide.warnings)


# ------------------------------------------------------------------------------------------------ the dependency table for scopes 8 and 9
_S8_SAMPLES = {"s8_view_samples": 10, "s8_spectrum_window": "blackman", "s8_spectrum_n_fft": 4096, "s8_amplitude_v": 0.3, "s8_transfer_points": 301, "s8_transfer_scatter": 20,
               "s8_channel": "Q"}          # C2c: the I / Q channel inspection option (build_lab/C2c/IMPLEMENTATION_NOTES.md, test changes)


def test_the_view_option_dependency_table_is_exact_for_scope_8():
    st, run = scene(SAW)
    base = {pid: _signature(K.plot_data(pid, st, run)) for pid in K.PLOT_IDS["S8"]}
    for name, val in _S8_SAMPLES.items():
        affected = set(K.VIEW_OPTION_PLOTS[name])
        for pid in K.PLOT_IDS["S8"]:
            sig = _signature(K.plot_data(pid, st, run, {name: val}))
            if pid not in affected:
                assert sig == base[pid], (name, pid)
            else:
                assert sig != base[pid], (name, pid)                                  # a listed plot really changes
    assert set(_S8_SAMPLES) == {f.name for f in __import__("dataclasses").fields(K.ViewOptions) if f.name.startswith("s8_")}


_S9_SAMPLES = {"s9_chirp_index": 3, "s9_range_bin": 12, "s9_range_m": 1.5, "s9_doppler_n_fft": 256, "s9_cfar_n_train": 6, "s9_cfar_n_guard": 3, "s9_cfar_pfa": 1e-3, "s9_cfar_edge": "truncate",
               "s9_cfar_sum_rtol": 1.0, "s9_cfar_doppler_index": 5, "s9_map_dynamic_range_db": 40.0, "s9_stft_dynamic_range_db": 30.0, "max_points": 500}


def test_the_view_option_dependency_table_is_exact_for_scope_9():
    st, run = route_scene(SAWM, "range_doppler")
    base_opts = {"s9_cfar_sum_rtol": 1.0}
    base = {pid: _signature(K.plot_data(pid, st, run, base_opts, explicit=True)) for pid in K.PLOT_IDS["S9"]}
    for name, val in _S9_SAMPLES.items():
        opts = dict(base_opts)
        opts[name] = val
        if name in K.DISPLAY_ONLY_OPTIONS:
            affected = set()
        else:
            affected = set(K.VIEW_OPTION_PLOTS[name])
        for pid in K.PLOT_IDS["S9"]:
            sig = _signature(K.plot_data(pid, st, run, opts, explicit=True))
            if pid not in affected:
                assert sig == base[pid], (name, pid)
    # the display-only options leave EVERY plot bit-identical; the one that moves a derived row of the map is in the table
    assert K.view_option_effect(["s9_stft_dynamic_range_db"]) == ((), True)
    assert K.view_option_effect(["s9_map_dynamic_range_db"]) == (("s9_rd_map",), True)
