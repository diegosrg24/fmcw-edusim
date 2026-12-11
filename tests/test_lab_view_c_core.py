"""A1c_view - the PURE parts of fmcwsim/lab_view_c.py and the PlotView widget, tested in-process (real ipywidgets objects, no kernel): value formatting, derived tables, validity
tables, the extras of the validity predicates, the renderer (matplotlib Agg: every evaluated plot of the three scopes is drawn, deterministic bytes, watermark / visibility /
window change the picture, image display transforms against numpy, block-maximum decimation keeps a peak, equal I/Q axes, the second axis, the legends that label the simulated
truth), nearest-sample readouts against a brute-force search, the view options holder and rows, the architecture rules (no numerical module is imported, no `ground_truth`
call, only ipywidgets 7.7 classes). Oracles: numpy / closed forms / the compute layer called directly with the same configuration; SYNTHETIC."""
import ast
import html as _html
import inspect
import math
import re
from pathlib import Path

import numpy as np
import pytest

import test_lab_view_c_common as H
from test_lab_view_c_common import C, K, L, T, U, V

SRC = Path(V.__file__).read_text(encoding="utf-8")
TREE = ast.parse(SRC)


# ============================================================================================================ scenes (computed once)
@pytest.fixture(scope="module")
def saw():
    st = H.short_saw()
    return st, H.oracle_run(st, "B9")


@pytest.fixture(scope="module")
def saw_full():
    st = H.preset(H.SAW)
    return st, H.oracle_run(st, "B9")


@pytest.fixture(scope="module")
def rd_scene():
    st = H.with_route(H.SAW, "range_doppler")
    return st, H.oracle_run(st, "B9")


def all_evaluated_plots(scenes):
    out = []
    for st, run in scenes:
        for sc in K.SCOPES:
            for pid in K.plot_ids(sc):
                pl = K.plot_data(pid, st, run, {"s9_cfar_sum_rtol": 0.1}, explicit=True)
                if pl.evaluated:
                    out.append(pl)
    return out


# ============================================================================================================ format_value / tables
def test_format_value_cases():
    assert V.format_value(True, "1") == "yes" and V.format_value(np.bool_(False)) == "no"
    assert V.format_value(12, "1") == "12" and V.format_value(np.int64(4096), "") == "4096" and V.format_value(3, "Hz") == "3 Hz"
    assert V.format_value(0.0009765625, "V") == U.eng_format(0.0009765625, "V") == "976.6 µV"
    assert V.format_value(2.1476e9, "Hz") == "2.148 GHz" and V.format_value(-74.008, "dB") == "-74.01 dB"
    assert V.format_value((-2.0, 1.99951171875), "V") == "(-2 V, 2 V)" and V.format_value((1.5e-3, 3), "A") == "(1.5 mA, 3 A)"
    assert V.format_value("hann", "1") == "hann" and V.format_value(float("nan"), "Hz") == "NaN"
    assert V.format_value(1.5, "1") == "1.5"


def test_derived_rows_are_the_compute_layers_values(saw):
    st, run = saw
    d = K.derived_quantities("S8", st, run)
    rows = V.derived_rows(d)
    assert [r["name"] for r in rows] == list(d)
    for r in rows:
        dv = d[r["name"]]
        assert r["value"] is dv.value or r["value"] == dv.value
        assert (r["unit"], r["status"], r["kind"], r["note"]) == (dv.unit, dv.status, dv.kind, dv.note)
        assert r["text"] == V.format_value(dv.value, dv.unit)
    sel = V.derived_rows(d, ("lsb_v", "absent_name", "nyquist_hz"))
    assert [r["name"] for r in sel] == ["lsb_v", "nyquist_hz"]                # selection and order, absent names skipped
    # closed forms: 12 bits, Vref 2 V bipolar -> FS 4 V, LSB = FS / 2^12, Nyquist = fs / 2, codes 4096
    by = {r["name"]: r["value"] for r in rows}
    assert by["lsb_v"] == pytest.approx(4.0 / 4096, rel=1e-15) and by["code_count"] == 4096 and by["nyquist_hz"] == pytest.approx(0.5 * st.record.fs_hz, rel=1e-15)


def test_key_derived_names_exist_in_the_compute_layer(saw, saw_full):
    st, run = saw
    for sc in K.SCOPES:
        d = K.derived_quantities(sc, st if sc != "S9" else saw_full[0], run if sc != "S9" else saw_full[1])
        missing = [n for n in V.KEY_DERIVED[sc] if n not in d]
        assert missing == [], (sc, missing)


def test_derived_table_html_has_every_row_status_kind_and_the_stale_banner(saw):
    st, run = saw
    d = K.derived_quantities("S9", st, run)
    rows = V.derived_rows(d)
    h = V.derived_table_html(rows, caption="cap")
    for r in rows:
        assert f'data-name="{r["name"]}"' in h and f'data-status="{r["status"]}"' in h
    assert "SIMULATED TRUTH" in h and "STALE" not in h and "<b>cap</b>" in h
    hs = V.derived_table_html(rows, stale=True)
    assert "STALE" in hs and "PREVIOUS configuration" in hs and "opacity:0.55" in hs
    assert "no quantity to show" in V.derived_table_html([])
    assert "<th align=left>note</th>" not in V.derived_table_html(rows, compact=True)
    # an HTML-hostile note is escaped
    bad = [dict(rows[0], note="<script>x</script>", text="a&b")]
    hb = V.derived_table_html(bad)
    assert "<script>" not in hb and "&lt;script&gt;" in hb and "a&amp;b" in hb


def test_validity_summary_levels_and_the_conditions_table(saw):
    st, run = saw
    res = T.evaluate_conditions("S8", st, V.scope_extras("S8", st, run, None))
    tbl = V.conditions_table_html(res)
    for r in res:
        assert f'data-cid="{r.cid}"' in tbl and f'data-status="{r.status}"' in tbl
    assert V.validity_summary(res)[0] in ("SUPPORTED", "DERIVED_CONDITIONAL", "REFUSED")
    mk = lambda **kw: T.ConditionResult(**{**dict(cid="X", scope_id="S8", name="n", formula="f", reads=(), severity="hard", basis="EXACT", status="SATISFIED", value=None, limit=None, unit="", message="m"), **kw})
    assert V.validity_summary([mk()])[0] == "SUPPORTED"
    assert V.validity_summary([mk(status="VIOLATED", severity="advisory", cid="A")])[0] == "DERIVED_CONDITIONAL"
    s, txt = V.validity_summary([mk(status="VIOLATED", severity="hard", cid="H1"), mk(status="VIOLATED", severity="advisory", cid="A2")])
    assert s == "REFUSED" and "H1" in txt and "A2" in txt
    assert "not evaluated" in V.validity_summary([mk(status="NOT_EVALUATED")])[1]


# ============================================================================================================ the extras of the validity predicates
def test_scope_extras_s8_range_amplitude_offset_from_the_compute_layers_derived(saw):
    st, run = saw
    d = K.derived_quantities("S8", st, run)
    lo = min(d["i_analog_min_v"].value, d["q_analog_min_v"].value)
    hi = max(d["i_analog_max_v"].value, d["q_analog_max_v"].value)
    ex = V.scope_extras("S8", st, run, None)
    assert ex["range_v"] == (lo, hi) and ex["amplitude_v"] == 0.5 * (hi - lo) and ex["offset_v"] == 0.5 * (hi + lo)
    ex2 = V.scope_extras("S8", st, run, {"s8_amplitude_v": 0.125})
    assert ex2["amplitude_v"] == 0.125 and ex2["range_v"] == ex["range_v"]
    assert V.scope_extras("S8", st, None, None) == {}                                          # no result: nothing is guessed
    stale = L.set_fields(st, [("adc.n_bits", 11)])                                             # results of another configuration: not used
    assert V.scope_extras("S8", stale, run, None) == {}


def test_scope_extras_s7_segment_and_s9_cfar(saw):
    st, run = saw
    assert V.scope_extras("S7", st, run, {"s7_stft_segment": 300})["segment_length"] == 300
    pd = K.plot_data("s7_spectrogram", st, run)
    seg = V.scope_extras("S7", st, run, None)["segment_length"]
    assert seg == int(round(pd.derived["stft_segment_s"].value * st.record.fs_hz))
    assert "segment_length" not in V.scope_extras("S7", st, None, None)
    ex = V.scope_extras("S9", st, run, {"s9_cfar_n_train": (6, 4), "s9_cfar_n_guard": 1, "s9_cfar_pfa": 1e-3})
    assert ex == {"n_train": (6, 4), "n_guard": 1, "pfa": 1e-3}
    # every predicate of the three scopes evaluates with these extras for the reference scene (no exception)
    for sc in K.SCOPES:
        res = T.evaluate_conditions(sc, st, V.scope_extras(sc, st, run, None))
        assert [r.cid for r in res] == [c.cid for c in T.conditions(sc)]


# ============================================================================================================ labels / extents
def test_plot_labels_and_extent_cover_everything_drawn(saw_full):
    st, run = saw_full
    pl = K.plot_data("s9_range_profile", st, run)
    names = V.plot_labels(pl)
    for coll in (pl.series, pl.images, pl.markers, pl.vlines, pl.hlines, pl.regions):
        for it in coll:
            assert it.name in names
    assert len(names) == len(set(names))
    lo, hi = V.plot_extent(pl)
    assert lo == min(float(s.x.min()) for s in pl.series) and hi == max(float(s.x.max()) for s in pl.series)
    rd = K.plot_data("s9_matrix", st, run)                              # image only
    assert V.plot_extent(rd) == (float(rd.images[0].x.min()), float(rd.images[0].x.max()))
    resp = K.plot_data("s7_response", st, run)                          # logarithmic x: positive values only
    assert resp.x_log and V.plot_extent(resp)[0] > 0
    bad = K.plot_data("s9_rd_map", st, run)                             # NOT_APPLICABLE: nothing to measure
    with pytest.raises(L.LabRefusal):
        V.plot_extent(bad)


def test_a_logarithmic_axis_extent_ignores_non_positive_x_and_a_linear_one_does_not(saw):
    import dataclasses
    st, run = saw
    resp = K.plot_data("s7_response", st, run)
    assert resp.x_log
    s = K.Series("synthetic", np.array([-1.0, 0.0, 1.0, 10.0]), np.zeros(4), "Hz", "dB")
    fake = dataclasses.replace(resp, series=(s,), images=(), markers=(), vlines=(), hlines=(), regions=())
    assert V.plot_extent(fake) == (1.0, 10.0)                                  # only the positive values can be drawn on a log axis
    assert V.plot_extent(dataclasses.replace(fake, x_log=False)) == (-1.0, 10.0)


def test_initial_window_prefers_the_compute_hint_then_the_dense_view_table(saw):
    st, run = saw
    s8 = K.plot_data("s8_sampling", st, run)
    assert V.initial_window(s8) == tuple(s8.x_range_hint)
    wf = K.plot_data("s7_waveform", st, run)
    w = V.initial_window(wf)
    assert w[0] == float(wf.series[0].x[0]) and w[1] == float(wf.series[0].x[V.INITIAL_WINDOW_SAMPLES["s7_waveform"]])
    assert V.initial_window(K.plot_data("s7_spectrum", st, run)) is None


# ============================================================================================================ the renderer
PNG = b"\x89PNG\r\n\x1a\n"


def png_array(png: bytes) -> np.ndarray:
    import matplotlib.image as mi
    import io
    return mi.imread(io.BytesIO(png))


def test_every_evaluated_plot_of_the_three_scopes_is_drawn(saw, saw_full, rd_scene):
    plots = all_evaluated_plots([saw, saw_full, rd_scene])
    ids = {p.plot_id for p in plots}
    assert ids >= {"s7_response", "s7_waveform", "s7_spectrum", "s7_beat", "s7_spectrogram", "s7_iq", "s7_phase_delay", "s7_impulse_step", "s8_sampling", "s8_quantized", "s8_spectra", "s8_error",
                   "s8_transfer", "s9_matrix", "s9_range_profile", "s9_doppler", "s9_rd_map", "s9_displacement", "s9_motion_spectrum", "s9_cfar"}
    for pl in plots:
        png = V.render_plot_png(pl)
        assert png[:8] == PNG and len(png) > 8000, pl.plot_id
        a = png_array(png)
        assert a.shape[1] == 900 and float(a[..., :3].std()) > 0.02, pl.plot_id          # not a blank figure
        assert V.render_plot_png(pl) == png, pl.plot_id                                  # deterministic


def test_the_renderer_refuses_a_plot_without_data_and_a_bad_window(saw):
    st, run = saw
    na = K.plot_data("s9_rd_map", st, run)
    with pytest.raises(L.LabRefusal):
        V.render_plot_png(na)
    pl = K.plot_data("s7_spectrum", st, run)
    with pytest.raises(L.LabRefusal):
        V.build_plot_figure(pl, xlim=(5.0, 1.0))


def test_overlay_hidden_window_and_cursor_change_the_picture(saw):
    st, run = saw
    pl = K.plot_data("s7_spectrum", st, run)
    base = V.render_plot_png(pl)
    lo, hi = V.plot_extent(pl)
    assert V.render_plot_png(pl, overlay="STALE") != base
    assert V.render_plot_png(pl, hidden=frozenset({"output"})) != base
    assert V.render_plot_png(pl, xlim=(lo, lo + 0.25 * (hi - lo))) != base
    assert V.render_plot_png(pl, cursor=lo + 0.3 * (hi - lo)) != base
    assert V.render_plot_png(pl, size_px=(700, 400))[:8] == PNG and png_array(V.render_plot_png(pl, size_px=(700, 400))).shape[:2] == (400, 700)
    fig = V.build_plot_figure(pl, overlay="STALE")
    assert any("STALE" in t.get_text() for t in fig.texts) and "[STALE]" in fig._suptitle.get_text()


def test_the_figure_labels_the_simulated_truth_and_the_theory(saw_full):
    st, run = saw_full
    pl = K.plot_data("s9_displacement", st, run)
    fig = V.build_plot_figure(pl)
    labels = [t.get_text() for lg in fig.legends for t in lg.get_texts()]
    truth = [s.name for s in pl.series if s.role == "truth"]
    assert truth and all(any(n + " [simulated truth]" == lab for lab in labels) for n in truth)
    assert "estimated displacement" in labels                                         # the estimate carries no tag
    sp = K.plot_data("s7_spectrum", st, run)
    labels_sp = [t.get_text() for lg in V.build_plot_figure(sp).legends for t in lg.get_texts()]
    assert any(lab.endswith("[theory]") for lab in labels_sp) and any(lab.endswith("(single-tone fit)") for lab in labels_sp if "estimated" in lab)
    ax_truth = [ln for ax in fig.axes for ln in ax.get_lines() if ln.get_label().endswith("[simulated truth]")]
    assert ax_truth and all(ln.get_linestyle() == "--" for ln in ax_truth)          # the truth is dashed: never confused with the estimate


def test_iq_plane_has_equal_scales_and_the_second_axis_of_the_doppler_plot(saw_full):
    st, run = saw_full
    iq = K.plot_data("s7_iq", st, run)
    fig = V.build_plot_figure(iq, xlim=V.initial_window(iq))
    ax = fig.axes[0]
    assert ax.get_aspect() == 1.0 or ax.get_aspect() == "equal"
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    assert (x1 - x0) == pytest.approx(y1 - y0, rel=1e-12)
    assert ax.get_xlabel().startswith("I [") and ax.get_ylabel().startswith("Q [")
    dp = K.plot_data("s9_doppler", st, run)
    fig = V.build_plot_figure(dp)
    secondary = [c for a in fig.axes for c in a.child_axes if c.get_xlabel().startswith("speed v")]
    assert len(secondary) == 1 and "[m/s]" in secondary[0].get_xlabel()
    # the second axis is the exact linear map of the first (v = -lambda f_D / 2): its tick labels are the speeds of the primary ticks
    s = dp.series[0]
    assert s.x2 is not None and np.allclose(s.x2, np.polyval(np.polyfit(s.x, s.x2, 1), s.x), rtol=1e-9, atol=1e-12)


def test_axis_labels_carry_the_engineering_prefix_of_the_window(saw):
    st, run = saw
    wf = K.plot_data("s7_waveform", st, run)
    fig = V.build_plot_figure(wf, xlim=(0.0, 0.012))
    assert fig.axes[-1].get_xlabel() == "time [ms]"
    assert fig.axes[0].get_ylabel() in ("V [mV]", "V [V]")
    fig2 = V.build_plot_figure(wf, xlim=(0.0, 0.5))
    assert fig2.axes[-1].get_xlabel() == "time [ms]" or fig2.axes[-1].get_xlabel() == "time [s]"
    resp = K.plot_data("s7_response", st, run)
    f3 = V.build_plot_figure(resp)
    assert f3.axes[0].get_xscale() == "log" and f3.axes[0].get_xlabel() == "frequency [Hz]" and f3.axes[0].get_ylabel() == "|H| [dB]"


def test_decimation_keeps_the_extremes_in_the_drawn_line(saw):
    st, run = saw
    wf = K.plot_data("s7_waveform", st, run)
    fig = V.build_plot_figure(wf, max_points=400)
    ln = next(l for l in fig.axes[0].get_lines() if l.get_label() == "output I")
    y = np.asarray(ln.get_ydata())
    assert y.size <= 450
    s = wf.get("output I")
    assert np.nanmax(y) * 1e-3 == pytest.approx(np.nanmax(s.y) * 1e-3, rel=1e-12) or np.nanmax(y) == pytest.approx(np.nanmax(s.y) * 1e3, rel=1e-9)


# ============================================================================================================ images
def test_image_display_dB_linear_real_imag_phase_against_numpy(rd_scene):
    st, run = rd_scene
    pl = K.plot_data("s9_matrix", st, run)
    im = pl.images[0]                                                        # complex
    z = np.asarray(im.z)
    vals, vmin, vmax, cmap, label = V.image_display(im, "dB", 60.0)
    ref = np.max(np.abs(z))
    exp = np.maximum(20 * np.log10(np.abs(z) / ref), -60.0)
    assert np.allclose(vals, exp, rtol=0, atol=1e-12) and (vmin, vmax) == (-60.0, 0.0) and "dB" in label and "floor -60 dB" in label
    v, a, b, c, _ = V.image_display(im, "linear", 40.0)
    assert np.allclose(v, np.abs(z)) and (a, b) == (0.0, ref)
    v, a, b, c, _ = V.image_display(im, "real", 40.0)
    m = np.max(np.abs(z.real))
    assert np.allclose(v, z.real) and (a, b) == (-m, m) and c == "RdBu_r"
    v, a, b, c, _ = V.image_display(im, "imag", 40.0)
    assert np.allclose(v, z.imag)
    v, a, b, c, _ = V.image_display(im, "phase", 40.0)
    assert np.allclose(v, np.angle(z)) and (a, b) == (-math.pi, math.pi)
    with pytest.raises(L.LabRefusal):
        V.image_display(im, "bogus", 10.0)
    assert V.default_image_mode(im) == "real"
    rd = K.plot_data("s9_rd_map", st, run).images[0]
    assert V.default_image_mode(rd) == "dB"
    vals, *_ = V.image_display(rd, "dB", 60.0)
    assert np.isnan(vals[rd.mask]).all() and np.isfinite(vals[~rd.mask]).all()          # masked cells are NaN (drawn as 'bad'), never filled


def test_block_maximum_decimation_keeps_a_one_cell_peak():
    rng = np.random.default_rng(3)
    z = rng.random((513, 1024)) * 0.1
    z[200, 700] = 5.0
    out, fy, fx = V._block_max(z, 100, 200)
    assert out.shape[0] <= 100 and out.shape[1] <= 200 and fy > 1 and fx > 1
    assert out.max() == 5.0 and np.argwhere(out == 5.0).shape[0] == 1
    same_, a, b = V._block_max(z[:50, :60], 100, 200)
    assert (a, b) == (1, 1) and same_.shape == (50, 60)
    zn = z.copy()
    zn[0:8, :] = np.nan
    out_n, _, _ = V._block_max(zn, 100, 200)
    assert np.isnan(out_n[0]).all() and not np.isnan(out_n[2]).any()


def test_image_plots_draw_a_colour_bar_and_the_transform_changes_the_picture(rd_scene):
    st, run = rd_scene
    pl = K.plot_data("s9_rd_map", st, run)
    fig = V.build_plot_figure(pl)
    assert len(fig.axes) == 2 and fig.axes[1].get_ylabel().strip().startswith("amplitude")           # image axes + colour bar
    modes = {m: V.render_plot_png(pl, image_mode=m) for m in ("dB", "linear")}
    assert modes["dB"] != modes["linear"]
    assert V.render_plot_png(pl, dyn_db=30.0) != modes["dB"]
    y0, y1 = V.plot_extent(pl)[0], pl.images[0].y
    assert V.render_plot_png(pl, ylim=(float(pl.images[0].y.min()), float(pl.images[0].y.max()) / 2)) != modes["dB"]
    assert V.render_plot_png(pl, cursor_y=1.0) != V.render_plot_png(pl, cursor_y=2.0)
    cf = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.1}, explicit=True)
    assert len(cf.images) == 2
    assert V.render_plot_png(cf, image_index=0) != V.render_plot_png(cf, image_index=1)


# ============================================================================================================ readouts
def test_plot_readout_is_the_nearest_sample_of_the_full_resolution_data(saw):
    st, run = saw
    pl = K.plot_data("s7_spectrum", st, run)
    lo, hi = V.plot_extent(pl)
    for frac in (0.0, 0.123, 0.5, 0.77, 1.0):
        cx = lo + frac * (hi - lo)
        rows = V.plot_readout_rows(pl, cx)
        assert [r.label for r in rows] == [s.name for s in pl.series]
        for r in rows:
            s = pl.get(r.label)
            j = int(np.argmin(np.abs(s.x - cx)))                                # brute force oracle
            assert r.index == j and r.x == float(s.x[j]) and r.value == float(s.y[j])
            assert r.text.startswith(U.eng_format(float(s.y[j]), s.y_unit))
    rows_h = V.plot_readout_rows(pl, lo, hidden={"input"})
    assert "input" not in [r.label for r in rows_h]


def test_readout_of_theory_truth_roles_second_axis_and_plane(saw_full):
    st, run = saw_full
    dd = K.plot_data("s9_displacement", st, run)
    rows = V.plot_readout_rows(dd, float(dd.series[0].x[10]))
    tr = [r for r in rows if r.label.startswith("simulated displacement")][0]
    assert tr.text.endswith("[simulated truth]")
    dp = K.plot_data("s9_doppler", st, run)
    r0 = V.plot_readout_rows(dp, 0.0)[0]
    s = dp.series[0]
    assert U.eng_format(float(s.x2[r0.index]), "m/s") in r0.text
    iq = K.plot_data("s7_iq", st, run)
    ri = V.plot_readout_rows(iq, float(iq.series[0].x[100]))[0]
    z = iq.series[0].y[100]
    assert ri.text == f"I = {U.eng_format(z.real, 'V')}, Q = {U.eng_format(z.imag, 'V')}"
    nan_plot = K.plot_data("s7_waveform", st, run)
    masked = nan_plot.get("output I")
    j = int(np.flatnonzero(np.isnan(masked.y))[0])
    rr = [r for r in V.plot_readout_rows(nan_plot, float(masked.x[j])) if r.label == "output I"][0]
    assert rr.text == "NaN (masked / undefined)"


def test_image_readout_and_marker_text(rd_scene):
    st, run = rd_scene
    pl = K.plot_data("s9_rd_map", st, run)
    im = pl.images[0]
    peak = np.unravel_index(np.nanargmax(np.where(im.mask, np.nan, im.z)), im.z.shape)
    x0, y0 = float(im.x[peak[1]]), float(im.y[peak[0]])
    txt = V.image_readout_text(im, x0, y0, "dB")
    assert f"row {peak[0]}, column {peak[1]}" in txt and "0.0 dB re max" in txt
    assert U.eng_format(float(im.z[peak]), im.z_unit) in txt
    zz = np.arange(12.0).reshape(3, 4) + 1.0                                  # a hand-made map with a masked cell (the maps of this scene carry no mask)
    mk = np.zeros((3, 4), dtype=bool)
    mk[1, 2] = True
    synth = K.Image2D("synthetic", zz, np.array([0.0, 1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]), "s", "Hz", "V", "level", mask=mk)
    assert "masked (no physical meaning)" in V.image_readout_text(synth, 2.0, 20.0, "dB")
    assert "row 1, column 1" in V.image_readout_text(synth, 1.0, 20.0, "linear") and U.eng_format(6.0, "V") in V.image_readout_text(synth, 1.0, 20.0, "linear")
    vals, *_ = V.image_display(synth, "dB", 60.0)
    assert np.isnan(vals[1, 2]) and np.isfinite(np.delete(vals.ravel(), 6)).all()
    assert V.image_readout_text(synth, 3.0, 30.0, "dB").startswith("synthetic: cell (row 2, column 3)") and "0.0 dB re max" in V.image_readout_text(synth, 3.0, 30.0, "dB")
    mt = V.markers_text(pl)
    assert any(t.startswith("map peaks") and "3 point(s)" in t for t in mt) and any("[simulated truth]" in t for t in mt) and any("[theory]" in t for t in mt)
    assert V.markers_text(pl, hidden={"map peaks"}) != mt
    cm = K.plot_data("s9_matrix", st, run).images[0]
    assert V.image_readout_text(cm, float(cm.x[3]), float(cm.y[2]), "real").startswith("slow-time matrix: cell (row 2, column 3)")


def test_status_message_html_names_the_reason_and_the_engine_parameter(saw):
    st, run = saw
    na = K.plot_data("s9_rd_map", st, run)
    h = V.status_message_html(na)
    assert "NOT APPLICABLE" in h and "does not produce this plot" in h and "dsp.route" in h
    rf = K.plot_data("s9_cfar", H.with_route(H.SAW, "range_doppler"), H.oracle_run(H.with_route(H.SAW, "range_doppler")), None, explicit=True)
    assert rf.status == "REFUSED" and rf.parameter == "sum_rtol"
    hr = V.status_message_html(rf, extra=" EXTRA")
    assert "REFUSED" in hr and "sum_rtol" in hr and "EXTRA" in hr and "lab-chip-REFUSED" in hr


# ============================================================================================================ view options holder and rows
def test_view_holder_validates_and_notifies():
    h = V.ViewHolder()
    seen = []
    h.subscribe(lambda name, o: seen.append((name, o.s7_spectrum_window)))
    assert h.set("s7_spectrum_window", "rectangular") is True and h.options.s7_spectrum_window == "rectangular" and seen == [("s7_spectrum_window", "rectangular")]
    assert h.set("s7_spectrum_window", "rectangular") is False and len(seen) == 1                 # no change, no notification
    with pytest.raises(L.LabRefusal) as e:
        h.set("s7_spectrum_window", "kaiser")
    assert e.value.parameter == "options.s7_spectrum_window" and h.options.s7_spectrum_window == "rectangular"
    with pytest.raises(L.LabRefusal) as e:
        h.set("no_such_option", 1)
    assert e.value.parameter == "options.no_such_option"
    with pytest.raises(L.LabRefusal):
        h.get("no_such_option")
    h.reset()
    assert h.options == K.ViewOptions() and seen[-1][0] == "*"
    assert V.ViewHolder({"s9_cfar_pfa": 1e-3}).options.s9_cfar_pfa == 1e-3
    with pytest.raises(L.LabRefusal):
        V.ViewHolder({"bogus": 1})


@pytest.mark.parametrize("scope", ["S7", "S8", "S9"])
def test_every_view_control_is_a_row_bound_to_its_option_and_refuses_a_bad_value(scope):
    holder = V.ViewHolder()
    rows = {}
    for spec in K.view_controls(scope):
        rows[spec.path] = V.ViewControlRow(spec, holder)
    assert {r.name for r in rows.values()} == {s.path.split(".", 1)[1] for s in K.view_controls(scope)} and len(rows) >= 7
    for path, row in rows.items():
        spec = row.spec
        assert spec.display_only and spec.local and spec.invalidates_integrated == () and spec.invalidates_isolated == ()
        assert row.widget._lab_tag == f"view:{row.name}"
        cur = holder.get(row.name)
        assert (cur if not isinstance(cur, tuple) else cur[0]) == (row.to_state(row.widget.value) if cur is not None else None) or cur is None
    # a legal change of each kind reaches the holder; the option class validates
    r = rows["view.max_points"]
    r.widget.value = 3000
    assert holder.options.max_points == 3000 and r.error.value == ""
    r.widget.value = 2                                                       # below the minimum of 4: refused, not applied, flagged
    assert holder.options.max_points == 3000 and "options.max_points" in r.error.value and r.widget.layout.border
    r.widget.value = 4000
    assert holder.options.max_points == 4000 and r.error.value == "" and not r.widget.layout.border
    # an optional field: the 'auto (None)' checkbox
    opt = next(r for r in rows.values() if r.auto is not None)
    name = opt.name
    opt.auto.value = False
    assert holder.get(name) is not None and opt.widget.disabled is False
    opt.auto.value = True
    assert holder.get(name) is None and opt.widget.disabled is True
    # a change made through the holder is shown by the widget
    holder.set("max_points", 5000)
    assert rows["view.max_points"].widget.value == 5000
    holder.reset()
    assert rows["view.max_points"].widget.value == 6000


def test_the_sum_rtol_option_is_a_float_control():
    holder = V.ViewHolder()
    spec = next(s for s in K.view_controls("S9") if s.path == "view.s9_cfar_sum_rtol")
    assert spec.kind == "int"                                                # the compute layer types it as an integer (reported as an open issue) ...
    row = V.ViewControlRow(spec, holder)
    assert row.spec.kind == "float"                                          # ... the view corrects it: a tolerance is a float
    row.auto.value = False
    row.widget.value = 0.05
    assert holder.options.s9_cfar_sum_rtol == 0.05


# ============================================================================================================ PlotView (the FigureView that draws a PlotData)
def test_plotview_window_zoom_cursor_visibility_and_registry(saw):
    st, run = saw
    reg = U.TraceRegistry()
    pl = K.plot_data("s7_spectrum", st, run)
    v = V.PlotView(name="t_spec", block="B7", registry=reg)
    assert v.png == b""
    v.set_plot(pl, overlay=None)
    p0 = v.png
    assert p0[:8] == PNG and v.renders == 1 and v.spec.x_extent() == V.plot_extent(pl)
    assert {e.label for e in reg.entries()} == {s.name for s in pl.series} and all(not e.stale for e in reg.entries())
    lo, hi = v.full_extent()
    v.zoom(2.0)
    assert v.png != p0 and v.xlim()[1] - v.xlim()[0] == pytest.approx(0.5 * (hi - lo), rel=1e-12)
    v.reset()
    assert v.png == p0 and v.xlim() == (lo, hi)
    v.set_cursor(0.25)
    cx = lo + 0.25 * (hi - lo)
    rows = v.readout_rows()
    assert v.cursor_x == pytest.approx(cx) and all(r.index == int(np.argmin(np.abs(pl.get(r.label).x - cx))) for r in rows)
    assert "cursor at x" in v.readout_html.value
    v.set_visible("output", False)
    assert [r.label for r in v.readout_rows()] == ["input", "analytic |H(f)|"] and 'Image' not in v.readout_html.value
    v.set_overlay("STALE")
    assert v.stale and all(e.stale for e in reg.entries()) and "STALE" in v.flag.value and "STALE" in v.readout_html.value
    v.set_overlay(None)
    assert not v.stale and all(not e.stale for e in reg.entries())
    v.withdraw()
    assert reg.entries() == ()
    with pytest.raises(L.LabRefusal):
        v.set_plot(K.plot_data("s9_rd_map", st, run))                          # a plot without data has no figure
    with pytest.raises(L.LabRefusal):
        v.set_xrange(hi, hi + 1.0)                                             # outside the extent: refused, never clamped


def test_plotview_deferred_drawing_and_the_hint_window(saw):
    st, run = saw
    v = V.PlotView(name="t_lazy", block="B8", registry=U.TraceRegistry())
    v.active = False
    pl = K.plot_data("s8_sampling", st, run)
    v.set_plot(pl, overlay=None)
    assert v.png == b"" and v.renders == 0 and v._dirty                          # a hidden tab is not drawn
    v.activate(True)
    assert v.png[:8] == PNG and v.renders == 1 and not v._dirty
    x0, x1 = v.xlim()
    assert (x0, x1) == pytest.approx(tuple(pl.x_range_hint), rel=1e-12)           # the compute layer's suggested window
    v.zoom(2.0)
    zoomed = v.xlim()
    v.set_plot(pl)                                                              # same extent and hint: the user's window is kept
    assert v.xlim() == zoomed
    v.reset()
    assert v.xlim() == v.full_extent()


def test_plotview_image_plots_have_y_window_cursor_mode_and_map_selection(rd_scene):
    st, run = rd_scene
    reg = U.TraceRegistry()
    v = V.PlotView(name="t_rd", block="B9", registry=reg)
    pl = K.plot_data("s9_rd_map", st, run)
    v.set_plot(pl, overlay=None)
    assert v.img_box.layout.display == "" and v.mode_dd.value == "dB" and v.image_dd.layout.display == "none"
    assert {e.label for e in reg.entries()} == set()                             # an image-only plot publishes no trace
    p0 = v.png
    v.set_image_mode("linear")
    assert v.png != p0 and v.image_mode == "linear"
    y_lo, y_hi = v.y_extent()
    v.set_yrange(y_lo, 0.5 * (y_lo + y_hi))
    assert v.ylim() == pytest.approx((y_lo, 0.5 * (y_lo + y_hi)))
    with pytest.raises(L.LabRefusal):
        v.set_yrange(y_lo - 1.0, y_hi)
    v.set_cursor_y(0.0)
    assert v.cursor_y_value == pytest.approx(y_lo)
    assert "row 0" in v.extra_html.value and "range-Doppler map" in v.extra_html.value
    with pytest.raises(L.LabRefusal):
        v.set_cursor_y(1.5)
    v.reset()
    assert v.ylim() == (y_lo, y_hi)
    cf = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.1}, explicit=True)
    v.set_plot(cf, overlay=None)
    assert v.image_dd.layout.display == "" and [o[0] for o in v.image_dd.options] == [i.name for i in cf.images]
    a = v.png
    v.set_image("CA-CFAR threshold")
    assert v.png != a and v.image_index == 1
    with pytest.raises(L.LabRefusal):
        v.set_image("no such map")
    plain = V.PlotView(name="t_plain", block="B7", registry=reg)
    sst, srun = H.short_saw(), H.oracle_run(H.short_saw())
    plain.set_plot(K.plot_data("s7_spectrum", sst, srun), overlay=None)
    with pytest.raises(L.LabRefusal):
        plain.set_yrange(0.0, 1.0)
    with pytest.raises(L.LabRefusal):
        plain.set_image_mode("dB")
    assert plain.img_box.layout.display == "none"


def test_plotview_publishes_series_to_the_oscilloscope_registry_with_the_plot_id(saw):
    st, run = saw
    reg = U.TraceRegistry()
    v = V.PlotView(name="reg_wave", block="B7", registry=reg)
    pl = K.plot_data("s7_waveform", st, run)
    v.set_plot(pl, overlay=None)
    ents = {e.label: e for e in reg.entries()}
    assert set(ents) == {s.name for s in pl.series}
    e = ents["output I"]
    assert e.plot_id == "s7_waveform" and e.block == "B7" and e.source == "reg_wave"
    s = pl.get("output I")
    assert np.array_equal(e.trace.x, s.x) and np.array_equal(e.trace.y, s.y, equal_nan=True)
    iq = K.plot_data("s7_iq", st, run)
    v2 = V.PlotView(name="reg_iq", block="B7", registry=reg)
    v2.set_plot(iq, overlay=None)
    assert any(e.plane for e in reg.entries() if e.source == "reg_iq")


# ============================================================================================================ architecture rules
ALLOWED_IMPORTS = {"__future__", "dataclasses", "html", "io", "math", "re", "textwrap", "warnings", "types", "numpy", "matplotlib"}
ALLOWED_RELATIVE = {"lab_chain", "lab_compute_c", "lab_core", "lab_text_c", "lab_ui"}


def test_the_view_imports_no_numerical_module_of_the_engine():
    mods = set()
    rel = set()
    for node in ast.walk(TREE):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                rel |= {a.name for a in node.names} if node.module is None else {node.module}
            else:
                mods.add((node.module or "").split(".")[0])
    assert mods <= ALLOWED_IMPORTS, mods - ALLOWED_IMPORTS
    assert rel <= ALLOWED_RELATIVE, rel - ALLOWED_RELATIVE


def test_no_signal_processing_calls_and_no_ground_truth_in_the_view():
    banned = ("np.fft", "scipy", "np.convolve", "lfilter", "ground_truth(", "np.polyfit", "stft(", "periodogram", "quantize(", "np.correlate", "np.linalg")
    code = "\n".join(l for l in SRC.splitlines() if not l.lstrip().startswith("#"))
    for b in banned:
        assert b not in code, b
    # the module-level docstring names the estimator rule; the only numerical functions used are display arithmetic: log10 in the dB axis helpers is delegated to Image2D.db
    assert "Image2D.db" in SRC or ".db(" in SRC
    # every callback of the module is a thin wrapper: no function body that calls an fmcwsim engine module (only lab_* modules are reachable by import)
    calls = {n.func.attr for n in ast.walk(TREE) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id in ("K", "C", "T", "L")}
    assert {"plot_data", "derived_quantities", "control_states", "offered_plots", "plot_availability", "plot_cost", "controls", "view_controls", "evaluate_conditions", "equation_values"} <= calls


WIDGET_77 = {"Accordion", "Button", "Checkbox", "Dropdown", "FloatLogSlider", "FloatSlider", "FloatText", "HBox", "HTML", "HTMLMath", "Image", "IntRangeSlider", "IntSlider", "IntText", "Label", "Layout",
             "Tab", "Text", "ToggleButtons", "VBox"}            # written independently: every class exists in ipywidgets 7.7 and 8.x


def test_only_ipywidgets_classes_of_the_7_7_api_are_used():
    used = set(re.findall(r"\bW\.([A-Z][A-Za-z0-9]+)\b", SRC))
    assert used and used <= WIDGET_77, used - WIDGET_77
    # the 8-only `tooltip` trait is set only through lab_ui's guarded `_tip` (Button.tooltip exists in 7.x too)
    for node in ast.walk(TREE):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "W":
            kws = {k.arg for k in node.keywords}
            if "tooltip" in kws:
                assert node.func.attr == "Button", node.func.attr


def test_public_api_is_exported_and_documented():
    for name in V.__all__:
        assert hasattr(V, name), name
    for cls in (V.ScopePanel, V.PlotView, V.PlotSlot, V.ViewHolder, V.ViewControlRow, V.MirrorRow, V.ScopeLab):
        assert inspect.getdoc(cls), cls
    assert V.make_panel.__doc__ and V.build_scope_lab.__name__ == "build_scope_lab"
    assert set(V.TAB_TITLES) == {p for sc in K.SCOPES for p in K.PLOT_IDS[sc]}                     # a tab title for every plot of the compute layer
    paths = {p for sc in K.SCOPES for p in K._CONTROL_PATHS[sc]}
    grouped = {p for sc in K.SCOPES for _, ps in V.CONTROL_GROUPS[sc] for p in ps}
    assert grouped == paths                                                                          # the layout groups cover every control of the compute layer, no stranger
