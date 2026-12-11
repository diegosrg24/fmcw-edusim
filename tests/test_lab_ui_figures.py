"""A0b - figures of fmcwsim/lab_ui.py: spec validation, the cursor readout (nearest sample, brute-force oracle), Agg rendering (axes, units, equal I/Q scales, watermark), decimation, the
FigureView zoom / pan / cursor state machine and the trace registry. In-process; the kernel and browser tests check the same behaviour through real widgets."""
import hashlib
import math
import struct

import numpy as np
import pytest

from test_lab_ui_common import L, U, make_trace, nearest_bruteforce, simple_spec


def _png_size(b):
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", b[16:24])


def _ax(spec, **kw):
    fig = U.build_figure(spec, **kw)
    return fig, fig.axes


# ---------------------------------------------------------------------------------------------------------------- spec validation
def test_spec_validation_names_the_problem():
    tr = make_trace()
    with pytest.raises(L.LabRefusal):
        U.LineSpec("not a trace")
    with pytest.raises(L.LabRefusal):
        U.LineSpec(tr, transform="cube")
    with pytest.raises(L.LabRefusal):
        U.LineSpec(tr, plane=True)                                       # a plane line needs complex data
    with pytest.raises(L.LabRefusal):
        U.PanelSpec(())
    with pytest.raises(L.LabRefusal):
        U.PanelSpec((U.LineSpec(tr),), equal_axis=True)                  # equal axes are defined for plane (I/Q) lines
    iq = make_trace("iq", complex_=True)
    with pytest.raises(L.LabRefusal):
        U.PanelSpec((U.LineSpec(tr), U.LineSpec(iq, plane=True)))        # plane and ordinary lines do not mix
    fx = L.Trace("f", [1.0, 2.0], [0.0, 1.0], "Hz", "V")
    with pytest.raises(L.LabRefusal) as e:
        U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(tr),)), U.PanelSpec((U.LineSpec(fx),))))
    assert e.value.parameter == "figure.x_unit"
    plane = U.PanelSpec((U.LineSpec(iq, plane=True),), equal_axis=True)
    with pytest.raises(L.LabRefusal):
        U.FigureSpec("p", "t", (plane, U.PanelSpec((U.LineSpec(tr),))))   # a plane panel stands alone
    with pytest.raises(L.LabRefusal):
        U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(tr),)),), block="B99")
    with pytest.raises(L.LabRefusal):
        U.FigureSpec("p", "t", ())


def test_label_defaults_colors_and_styles_are_stable():
    tr = make_trace("alpha")
    l1, l2 = U.LineSpec(tr), U.LineSpec(tr, label="other")
    assert l1.label == "alpha" and l2.label == "other"
    assert U.color_for("alpha") == U.color_for("alpha") and U.color_for("alpha") != U.color_for("other")
    gt = U.LineSpec(L.Trace("truth", [0, 1], [0, 1], "s", "m", kind="ground_truth")).style()
    est = U.LineSpec(L.Trace("est", [0, 1], [0, 1], "s", "m", kind="estimate")).style()
    assert gt["linestyle"] == "--" and est["marker"] == "o" and gt["color"] != est["color"]
    assert U.LineSpec(tr, linestyle=":", marker="x", linewidth=3.0, color="#123456").style() == dict(linestyle=":", linewidth=3.0, marker="x", color="#123456")


def test_transforms_are_the_definitions():
    y = np.array([3 + 4j, -2j, 0.5])
    tr = L.Trace("c", [0.0, 1.0, 2.0], y, "s", "V")
    assert np.allclose(U.LineSpec(tr, transform="real").values(), [3, 0, 0.5])
    assert np.allclose(U.LineSpec(tr, transform="imag").values(), [4, -2, 0])
    assert np.allclose(U.LineSpec(tr, transform="abs").values(), [5, 2, 0.5])
    assert np.allclose(U.LineSpec(tr, transform="db20").values(), 20 * np.log10([5, 2, 0.5]))
    assert np.allclose(U.LineSpec(tr, transform="db10").values(), 10 * np.log10([5, 2, 0.5]))
    assert np.allclose(U.LineSpec(tr, transform="phase_rad").values(), [math.atan2(4, 3), -math.pi / 2, 0.0])
    assert np.allclose(U.LineSpec(tr, transform="phase_deg").values(), [math.degrees(math.atan2(4, 3)), -90.0, 0.0])
    assert [U.LineSpec(tr, transform=t).y_unit() for t in ("real", "db20", "phase_rad", "phase_deg")] == ["V", "dB", "rad", "deg"]


# ---------------------------------------------------------------------------------------------------------------- readout = nearest sample
def test_readout_is_the_nearest_sample_for_random_cursors_sorted_and_unsorted():
    rng = np.random.default_rng(1128)
    x_sorted = np.sort(rng.uniform(0, 1, 300))
    x_unsorted = rng.permutation(x_sorted)
    for name, x in (("sorted", x_sorted), ("unsorted", x_unsorted)):
        y = rng.normal(size=x.size)
        tr = L.Trace(name, x, y, "s", "V")
        spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(tr),)),))
        for c in list(rng.uniform(-0.2, 1.2, 60)) + [float(x[0]), float(x[-1]), float(0.5 * (x[10] + x[11]))]:
            r = U.readout(spec, float(c))[0]
            j = nearest_bruteforce(x, c)
            assert abs(x[r.index] - c) == abs(x[j] - c), (name, c)          # nearest (ties may pick either neighbour)
            assert r.x == float(x[r.index]) and r.value == float(y[r.index]) and r.raw == y[r.index]
            assert r.x_unit == "s" and r.y_unit == "V" and eng_ok(r.text, y[r.index])


def eng_ok(text, value):
    return text.split()[0].replace("-", "").replace(".", "").replace("e", "").replace("+", "")[:1].isdigit() and U.eng_format(float(value), "V") in text


def test_readout_of_complex_transformed_and_plane_lines_hidden_lines_and_masked_samples():
    tr = make_trace("z", n=500, complex_=True)
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(tr, label="re"), U.LineSpec(tr, label="mag", transform="abs"), U.LineSpec(tr, label="ph", transform="phase_deg"))),))
    rows = {r.label: r for r in U.readout(spec, 0.0123)}
    j = nearest_bruteforce(tr.x, 0.0123)
    assert rows["re"].value == pytest.approx(tr.y[j].real) and rows["mag"].value == pytest.approx(1.0) and rows["ph"].value == pytest.approx(math.degrees(np.angle(tr.y[j])))
    assert "re of" in rows["re"].text and rows["ph"].y_unit == "deg"
    assert [r.label for r in U.readout(spec, 0.0123, hidden={"mag"})] == ["re", "ph"]
    plane = U.FigureSpec("q", "t", (U.PanelSpec((U.LineSpec(tr, plane=True, label="iq"),), equal_axis=True),))
    r = U.readout(plane, 0.0123)[0]
    assert r.raw == tr.y[j] and f"I = {U.eng_format(tr.y[j].real, 'V')}" in r.text and "Q = " in r.text
    y = np.array([1.0, np.nan, 3.0])
    masked = U.FigureSpec("m", "t", (U.PanelSpec((U.LineSpec(L.Trace("m", [0.0, 1.0, 2.0], y, "s", "V")),)),))
    assert "NaN" in U.readout(masked, 1.0)[0].text


def test_readout_html_lists_every_visible_trace_with_units_and_flags_obsolete_data():
    spec = simple_spec()
    rows = U.readout(spec, 0.005)
    h = U.readout_html(rows, 0.005, "s")
    assert "cursor at x = 5 ms" in h and "sample" in h and rows[0].text in h and "STALE" not in h
    h2 = U.readout_html(rows, 0.005, "s", overlay="STALE")
    assert "STALE" in h2 and "obsolete" in h2


# ---------------------------------------------------------------------------------------------------------------- decimation
def test_decimation_keeps_the_extremes_and_the_order_and_is_identity_below_the_limit():
    rng = np.random.default_rng(3)
    n = 200_000
    x = np.linspace(0, 1, n)
    y = rng.normal(size=n)
    y[12345], y[170000] = 50.0, -60.0                                    # narrow spikes must survive
    xs, ys = U._decimate(x, y)
    assert xs.size <= U.MAX_POINTS + 2 and ys.max() == 50.0 and ys.min() == -60.0 and np.all(np.diff(xs) > 0)
    assert np.all(np.isin(xs, x)) and np.array_equal(ys, y[np.searchsorted(x, xs)])      # decimation selects samples, never invents values
    xs2, ys2 = U._decimate(x[:1000], y[:1000])
    assert xs2.size == 1000 and np.array_equal(ys2, y[:1000])
    z = np.full(50_000, np.nan)
    xs3, ys3 = U._decimate(np.arange(50_000.0), z)                        # all-NaN buckets do not crash
    assert xs3.size > 0


# ---------------------------------------------------------------------------------------------------------------- rendering
def test_render_is_deterministic_png_of_the_requested_size_and_every_input_changes_it():
    spec = simple_spec()
    a = U.render_png(spec, xlim=(0.004, 0.012), cursor_x=0.008, size_px=(800, 420))
    b = U.render_png(spec, xlim=(0.004, 0.012), cursor_x=0.008, size_px=(800, 420))
    assert a == b and _png_size(a) == (800, 420)
    base = hashlib.sha256(a).hexdigest()
    variants = {"xlim": dict(xlim=(0.005, 0.012), cursor_x=0.008), "cursor": dict(xlim=(0.004, 0.012), cursor_x=0.009), "overlay": dict(xlim=(0.004, 0.012), cursor_x=0.008, overlay="STALE"),
                "hidden": dict(xlim=(0.004, 0.012), cursor_x=0.008, hidden={"y"}), "nocursor": dict(xlim=(0.004, 0.012))}
    for name, kw in variants.items():
        assert hashlib.sha256(U.render_png(spec, size_px=(800, 420), **kw)).hexdigest() != base, name
    with pytest.raises(L.LabRefusal):
        U.render_png(spec, xlim=(1.0, 0.5))


def test_axes_use_engineering_prefixes_the_window_and_follow_the_data_in_the_window():
    tr = make_trace("amp", n=4000, f=5.0, t1=0.02)
    tr = L.Trace("amp", tr.x, 2.5e-3 * np.sin(2 * np.pi * 5.0 * tr.x / 0.02), "s", "V")
    spec = U.FigureSpec("p", "title", (U.PanelSpec((U.LineSpec(tr),), ylabel="v"),), xlabel="time")
    fig, axes = _ax(spec, xlim=(0.004, 0.012))
    ax = axes[0]
    assert ax.get_xlim() == pytest.approx((4.0, 12.0))                       # seconds shown in ms
    assert ax.get_xlabel() == "time [ms]" and ax.get_ylabel() == "v [mV]"
    m = (tr.x >= 0.004) & (tr.x <= 0.012)
    lo, hi = tr.y[m].min() * 1e3, tr.y[m].max() * 1e3
    pad = 0.06 * (hi - lo)
    assert ax.get_ylim() == pytest.approx((lo - pad, hi + pad), rel=1e-9)
    assert ax.get_title() == "title"
    names = [l.get_label() for l in ax.lines]
    assert "amp" in names
    assert not [l for l in ax.lines if l.get_linestyle() == ":"]           # no cursor requested: no cursor line
    fig2, ax2 = _ax(spec, xlim=(0.004, 0.012), cursor_x=0.008)
    cursors = [l for l in ax2[0].lines if l.get_linestyle() == ":"]
    assert len(cursors) == 1 and cursors[0].get_xdata()[0] == pytest.approx(8.0)


def test_dB_transform_axis_and_log_axes():
    f = np.logspace(2, 6, 400)
    tr = L.Trace("H", f, 1.0 / (1.0 + 1j * f / 1e4), "Hz", "1")
    spec = U.FigureSpec("bode", "Bode", (U.PanelSpec((U.LineSpec(tr, transform="db20"),), ylabel="|H|"), U.PanelSpec((U.LineSpec(tr, transform="phase_deg"),), ylabel="arg H")),
                        xlabel="frequency", x_log=True)
    fig, ax = _ax(spec)
    assert ax[0].get_xscale() == "log" and ax[1].get_xscale() == "log"
    line = [l for l in ax[0].lines if l.get_label() == "H"][0]
    assert np.allclose(line.get_ydata(), 20 * np.log10(np.abs(1.0 / (1.0 + 1j * f / 1e4))))
    assert ax[0].get_ylabel() == "|H| [dB]" and ax[1].get_ylabel() == "arg H [deg]" and ax[1].get_xlabel() == "frequency [Hz]"
    pl = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(L.Trace("v", [1.0, 10.0, 100.0], [1.0, 100.0, 1e4], "Hz", "V")),), ylabel="v", y_log=True),), x_log=True)
    f2, a2 = _ax(pl)
    assert a2[0].get_yscale() == "log"
    with pytest.raises(L.LabRefusal):
        U.FigureSpec("n", "t", (U.PanelSpec((U.LineSpec(L.Trace("z", [-2.0, -1.0], [0.0, 1.0], "Hz", "V")),)),), x_log=True).x_extent()


def test_iq_plane_has_equal_scales_and_marks_the_cursor_sample():
    t = np.linspace(0, 1, 800)
    iq = L.Trace("iq", t, 0.8 * np.exp(2j * np.pi * 3 * t) + 0.05, "s", "V")
    elong = L.Trace("ell", t, 1.0 * np.cos(2 * np.pi * 2 * t) + 0.2j * np.sin(2 * np.pi * 2 * t), "s", "V")
    for tr in (iq, elong):
        spec = U.FigureSpec("q", "iq", (U.PanelSpec((U.LineSpec(tr, plane=True),), equal_axis=True),))
        fig, (ax,) = _ax(spec, cursor_x=0.3)
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        assert (x1 - x0) == pytest.approx(y1 - y0, rel=1e-12)             # equal scales: the limits have the same span and the aspect is 'equal'
        assert ax.get_aspect() in ("equal", 1.0)
        j = nearest_bruteforce(t, 0.3)
        marks = [l for l in ax.lines if l.get_marker() == "o"]
        assert len(marks) == 1 and marks[0].get_xdata()[0] == pytest.approx(tr.y[j].real) and marks[0].get_ydata()[0] == pytest.approx(tr.y[j].imag)
        assert ax.get_xlabel().startswith("I") and ax.get_ylabel().startswith("Q")
    # the visible window selects the plotted samples
    spec = U.FigureSpec("q", "iq", (U.PanelSpec((U.LineSpec(iq, plane=True),), equal_axis=True),))
    fig, (ax,) = _ax(spec, xlim=(0.0, 0.1))
    line = [l for l in ax.lines if l.get_label() == "iq"][0]
    m = (t >= 0) & (t <= 0.1)
    assert np.allclose(line.get_xdata(), iq.y[m].real) and np.allclose(line.get_ydata(), iq.y[m].imag)


def test_overlay_watermark_fades_the_curves_and_marks_the_title_and_hidden_lines_are_not_drawn():
    spec = simple_spec()
    fig, ax = _ax(spec, overlay="STALE")
    assert any(tx.get_text() == "STALE" for tx in fig.texts) and "STALE" in ax[0].get_title()
    assert [l for l in ax[0].lines if l.get_label() == "y"][0].get_alpha() < 1.0
    fig2, ax2 = _ax(spec)
    assert not fig2.texts and [l for l in ax2[0].lines if l.get_label() == "y"][0].get_alpha() == 1.0
    fig3, ax3 = _ax(spec, hidden={"y"})
    assert not [l for l in ax3[0].lines if l.get_label() == "y"]


# ---------------------------------------------------------------------------------------------------------------- FigureView state machine
def test_view_zoom_pan_reset_and_slider_sync():
    v = U.FigureView(simple_spec(), name="z1")
    lo, hi = v.full_extent()
    assert (lo, hi) == (0.0, 0.02) and v.xlim() == (0.0, 0.02) and v.xrange.value == (0, 1000)
    v.zoom(2.0)
    assert v.xlim() == pytest.approx((0.005, 0.015)) and v.xrange.value == (250, 750)
    v.zoom(2.0)
    assert v.xlim() == pytest.approx((0.0075, 0.0125))
    v.pan(0.5)                                                             # half a window to the right
    assert v.xlim() == pytest.approx((0.0100, 0.0150))
    v.pan(100.0)                                                           # pan is clamped to the extent, never beyond; the window width is kept
    assert v.xlim() == pytest.approx((0.0150, 0.0200))
    v.pan(-1000.0)
    assert v.xlim()[0] == pytest.approx(0.0)
    v.zoom(0.5)
    assert v.xlim()[1] - v.xlim()[0] == pytest.approx(0.01)
    v.reset()
    assert v.xlim() == (0.0, 0.02) and v.xrange.value == (0, 1000)
    v.zoom(0.5)                                                            # zoom out beyond the extent stays at the full extent
    assert v.xlim() == (0.0, 0.02)
    with pytest.raises(L.LabRefusal):
        v.zoom(0.0)


def test_view_slider_drives_the_window_and_set_xrange_refuses_outside_values():
    v = U.FigureView(simple_spec(), name="z2")
    v.xrange.value = (100, 600)
    assert v.xlim() == pytest.approx((0.002, 0.012))
    v.set_xrange(0.004, 0.010)
    assert v.xlim() == pytest.approx((0.004, 0.010)) and v.xrange.value == (200, 500)
    for bad in ((-0.1, 0.01), (0.01, 0.03), (0.01, 0.01), (0.012, 0.011)):
        with pytest.raises(L.LabRefusal):
            v.set_xrange(*bad)
    assert v.xlim() == pytest.approx((0.004, 0.010))                       # unchanged after a refusal


def test_view_images_change_with_the_window_and_return_after_reset_and_the_renders_are_counted():
    v = U.FigureView(simple_spec(), name="z3")
    sha0, n0 = v.png_sha256, v.renders
    assert _png_size(v.png)[0] == 900 and v.image.value == v.png and v.image.format == "png"
    v.zoom(4.0)
    sha1 = v.png_sha256
    assert sha1 != sha0 and v.renders == n0 + 1 and v.image.value == v.png
    v.reset()
    assert v.png_sha256 == sha0                                            # deterministic: the same window gives the same bytes
    v.b_zoom_in.click()
    assert v.xlim() == pytest.approx((0.005, 0.015))
    for b, want in ((v.b_pan_r, "right"), (v.b_pan_l, "left")):
        before = v.xlim()
        b.click()
        assert (v.xlim()[0] > before[0]) if want == "right" else (v.xlim()[0] < before[0])
    v.b_reset.click()
    assert v.xlim() == (0.0, 0.02)
    v.b_zoom_in.click()
    v.b_zoom_out.click()
    assert v.xlim() == pytest.approx((0.0, 0.02))


def test_view_cursor_readout_equals_the_data_at_the_nearest_sample():
    tr = make_trace("sig", n=3001, f=11.0)
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(tr),)),), xlabel="time")
    v = U.FigureView(spec, name="z4")
    v.zoom(4.0)
    x0, x1 = v.xlim()
    for frac in (0.0, 0.123, 0.5, 0.999, 1.0):
        v.set_cursor(frac)
        cx = x0 + frac * (x1 - x0)
        assert v.cursor_x == pytest.approx(cx)
        r = v.readout_rows()[0]
        j = nearest_bruteforce(tr.x, cx)
        assert r.index == j and r.value == float(tr.y[j]) and r.x == float(tr.x[j])
        assert U.eng_format(float(tr.y[j]), "V") in v.readout_html.value and f"sample {j}" in v.readout_html.value
    v.cursor.value = 250                                                   # the slider widget moves the cursor too
    assert v.cursor_x == pytest.approx(x0 + 0.25 * (x1 - x0))
    with pytest.raises(L.LabRefusal):
        v.set_cursor(1.5)


def test_view_trace_visibility_excludes_traces_from_image_and_readout():
    a, b = make_trace("a", f=3.0), make_trace("b", f=9.0)
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(a), U.LineSpec(b)), ylabel="v"),), xlabel="time")
    v = U.FigureView(spec, name="z5")
    assert [r.label for r in v.readout_rows()] == ["a", "b"] and len(v.checks_box.children) == 2
    both = v.png_sha256
    v.set_visible("b", False)
    assert [r.label for r in v.readout_rows()] == ["a"] and v.png_sha256 != both and v.hidden == {"b"}
    assert ">b<" not in v.readout_html.value.replace(" ", "") and "&#9632;</span>a" in v.readout_html.value.replace(" ", "")
    v.set_visible("b", True)
    assert v.png_sha256 == both and v.hidden == set()
    with pytest.raises(L.LabRefusal):
        v.set_visible("nope", False)
    v.checks_box.children[0].value = False                                 # the checkbox widget itself
    assert v.hidden == {"a"}


def test_view_keeps_the_window_for_the_same_extent_and_resets_it_for_a_new_extent():
    v = U.FigureView(simple_spec(), name="z6")
    v.zoom(4.0)
    w = v.xlim()
    v.set_spec(simple_spec(f=9.0))                                         # same time extent, new data
    assert v.xlim() == pytest.approx(w)
    v.set_spec(simple_spec(t1=0.05))                                       # a different extent
    assert v.xlim() == (0.0, 0.05) and v.xrange.value == (0, 1000)
    with pytest.raises(L.LabRefusal):
        v.set_spec("nope")


def test_view_overlay_states_and_flag_chip():
    v = U.FigureView(simple_spec(), name="z7", publish=False)
    assert v.overlay == "NOT COMPUTED" and not v.stale
    sha_plain = None
    v.set_overlay(None)
    sha_plain = v.png_sha256
    assert v.flag.value == ""
    v.set_stale(True)
    assert v.stale and "STALE" in v.flag.value and v.png_sha256 != sha_plain and "STALE" in v.readout_html.value
    v.set_stale(False)
    assert not v.stale and v.png_sha256 == sha_plain and v.flag.value == ""
    v.set_overlay("REFUSED")
    assert v.overlay == "REFUSED" and "lab-chip-REFUSED" in v.flag.value and "lab-chip-NOT_EVALUATED" not in v.flag.value
    v.set_overlay("NOT EVALUATED")
    assert "lab-chip-NOT_EVALUATED" in v.flag.value
    v.set_overlay(None, render=False)                                      # recorded without drawing (the caller draws new data next)
    n = v.renders
    assert v.overlay is None and v.flag.value == "" and v.renders == n


def test_overlay_chip_names_every_watermark_with_its_status_and_meaning():
    for ov, st in (("STALE", "STALE"), ("NOT COMPUTED", "NOT_COMPUTED"), ("RUNNING", "RUNNING"), ("REFUSED", "REFUSED"), ("NOT EVALUATED", "NOT_EVALUATED"), ("ERROR", "ERROR")):
        h = U.overlay_chip(ov)
        assert f"lab-chip-{st}" in h and U.OVERLAY_NOTE[ov] in h
        assert h.count(ov.replace(" ", " ")) >= 1
    assert U.overlay_chip(None) == "" and "lab-chip-INFO" in U.overlay_chip("custom")


# ---------------------------------------------------------------------------------------------------------------- trace registry
def test_trace_registry_feeds_the_oscilloscope():
    reg = U.TraceRegistry()
    seen = []
    reg.subscribe(lambda r: seen.append(r.version))
    a, b = make_trace("a", block="B1"), make_trace("b", block="B2")
    spec = U.FigureSpec("fig.a", "A", (U.PanelSpec((U.LineSpec(a), U.LineSpec(b, label="bb")), title="panel"),), block="B2")
    v1 = U.FigureView(spec, name="s1", registry=reg)
    es = reg.entries()
    assert [e.key for e in es] == ["s1/a", "s1/bb"] and es[0].trace is a and es[1].block == "B2" and es[0].panel_title == "panel" and es[0].plot_id == "fig.a"
    assert reg.find("s1/bb").label == "bb" and reg.find("a") is es[0] and reg.find("zz") is None and reg.sources() == ("s1",)
    assert not any(e.stale for e in es)
    v1.set_stale(True)
    assert all(e.stale for e in reg.entries())
    v1.set_stale(False)
    assert not any(e.stale for e in reg.entries())
    v2 = U.FigureView(simple_spec(), name="s2", registry=reg)
    assert reg.sources() == ("s1", "s2") and len(reg.entries()) == 3
    v1.set_spec(U.FigureSpec("fig.a", "A", (U.PanelSpec((U.LineSpec(a),)),)))
    assert [e.key for e in reg.entries()] == ["s1/a", "s2/y"]
    reg.withdraw("s1")
    assert reg.sources() == ("s2",)
    assert seen == sorted(seen) and len(set(seen)) == len(seen) >= 4
    reg.clear()
    assert reg.entries() == ()
    assert U.TRACE_REGISTRY is not reg and isinstance(U.TRACE_REGISTRY, U.TraceRegistry)



# ---------------------------------------------------------------------------------------------------------------- A0b fix pass: empty data, silent blank, window edge, repaint cost
def test_a_figure_of_empty_traces_is_a_named_refusal_not_a_bare_valueerror():
    """ui-A0b-F01 / sci-A0b-05: x_extent of an all-empty figure raised ValueError('min() iterable argument is empty'), so an unplottable result reached the user as an opaque error."""
    empty = L.Trace("e", [], [], "s", "V")
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(empty),)),))
    with pytest.raises(L.LabRefusal) as e:
        spec.x_extent()
    assert e.value.parameter == "figure.x" and "no samples" in str(e.value)
    with pytest.raises(L.LabRefusal):
        U.FigureView(spec, name="e1", publish=False)
    one = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(empty), U.LineSpec(make_trace("ok", t1=0.5)))),))
    assert one.x_extent() == (0.0, 0.5)                                    # an empty trace next to a populated one does not matter


def test_a_view_without_data_is_never_a_silent_blank():
    """ui-A0b-F05: a figure that had no data showed a broken-image glyph and an empty flag; now: a placeholder PNG and a chip that names the state."""
    v = U.FigureView(name="blank1", publish=False)
    assert v.png == b"" and v.spec is None
    assert v.image.value[:8] == b"\x89PNG\r\n\x1a\n" and v.image.value == U.placeholder_png(v.size_px) and _png_size(v.image.value) == (900, 300)
    assert "NOT COMPUTED" in v.flag.value and "lab-chip-NOT_COMPUTED" in v.flag.value
    v.set_overlay(None)                                                    # e.g. the block is CURRENT but this view was attached afterwards
    assert v.spec is None and "no data drawn" in v.flag.value and v.flag.value != ""
    v.set_overlay("STALE")
    assert "lab-chip-STALE" in v.flag.value
    sized = U.FigureView(name="blank2", publish=False, size_px=(640, 200))
    assert _png_size(sized.image.value) == (640, 200)
    assert U.placeholder_png((640, 200)) is U.placeholder_png((640, 200)) and U.placeholder_png((640, 200), "x") != U.placeholder_png((640, 200))
    st = U.FigureView(simple_spec(), name="blank3", publish=False)         # a stand-alone figure with data starts as 'NOT COMPUTED': the chip agrees with the watermark
    assert st.overlay == "NOT COMPUTED" and "lab-chip-NOT_COMPUTED" in st.flag.value
    st.set_overlay(None)
    assert st.flag.value == ""


def test_x_range_slider_at_the_far_end_stays_inside_the_data_extent():
    """ui-A0b-F07: (1000, 1000) made the window [1.0, 1.001] of the extent (blank plot, window label beyond the data)."""
    v = U.FigureView(simple_spec(), name="z8", publish=False)
    lo, hi = v.full_extent()
    v.xrange.value = (1000, 1000)
    x0, x1 = v.xlim()
    assert x1 == pytest.approx(hi) and x0 == pytest.approx(lo + 0.999 * (hi - lo)) and v.xrange.value == (999, 1000)
    assert lo <= x0 < x1 <= hi
    v.xrange.value = (0, 0)
    assert v.xlim() == pytest.approx((lo, lo + 0.001 * (hi - lo))) and v.xrange.value == (0, 1)
    v.xrange.value = (500, 500)
    assert v.xlim() == pytest.approx((lo + 0.5 * (hi - lo), lo + 0.501 * (hi - lo)))
    for a, b in ((0, 1000), (123, 124), (998, 1000), (400, 401)):
        v.xrange.value = (a, b)
        x0, x1 = v.xlim()
        assert lo <= x0 < x1 <= hi and v.xrange.value == (a, b)


def test_running_never_repaints_the_png_but_stale_does_and_both_flag_the_figure():
    """ui-A0b-F02: every state change repainted every attached figure three times (STALE, RUNNING, final). RUNNING carries no new picture (the figure already shows the STALE /
    NOT COMPUTED watermark or current data): only the chip and the readout header change."""
    v = U.FigureView(simple_spec(), name="z9", publish=False)
    v.set_overlay(None)
    n, sha = v.renders, v.png_sha256
    v.set_overlay("RUNNING")
    assert v.renders == n and v.png_sha256 == sha and v.overlay == "RUNNING"
    assert "lab-chip-RUNNING" in v.flag.value and "RUNNING" in v.readout_html.value
    v.set_overlay("STALE")
    assert v.renders == n + 1 and v.png_sha256 != sha and "STALE" in v.readout_html.value
    sha_stale = v.png_sha256
    v.set_overlay("RUNNING")                                               # STALE -> RUNNING: the picture keeps its STALE watermark
    assert v.renders == n + 1 and v.png_sha256 == sha_stale and "RUNNING" in v.flag.value
    v.set_overlay(None, render=False)                                      # the final data arrive through set_spec, which draws once
    v.set_spec(simple_spec(f=9.0))
    assert v.renders == n + 2 and v.overlay is None and v.flag.value == ""


def test_an_inactive_figure_is_not_repainted_and_says_so_until_it_is_activated():
    """The cost of an edit must scale with the figures on screen: a hidden tab marks 'render pending' (flagged, never a silent obsolete picture) and is drawn on activation."""
    spec = simple_spec()
    v = U.FigureView(spec, name="z10", publish=False)
    v.set_overlay(None)
    n, sha = v.renders, v.png_sha256
    v.activate(False)
    v.set_overlay("STALE")
    assert v.renders == n and v.png_sha256 == sha and v._dirty
    assert "lab-chip-STALE" in v.flag.value and "render pending" in v.flag.value
    v.zoom(2.0)                                                            # window changes are applied to the model and drawn later
    assert v.renders == n and v.xlim() == pytest.approx((0.005, 0.015))
    v.activate(True)
    assert v.renders == n + 1 and not v._dirty and "render pending" not in v.flag.value and "STALE" in v.flag.value
    want = U.render_png(spec, xlim=v.xlim(), cursor_x=v.cursor_x, overlay="STALE", hidden=v.hidden, size_px=v.size_px)
    assert v.png == want                                                   # exactly the picture an always-active figure would show
    v.activate(True)
    assert v.renders == n + 1                                              # nothing pending: no extra draw
    v.activate(False)
    v.activate(True)
    assert v.renders == n + 1


def test_axis_labels_and_readouts_never_carry_a_malformed_prefixed_unit():
    """ui-sci-A0b-03: the scope-7 impulse response carries the unit '1/s' and was labelled 'h (1/s) [k1/s]'."""
    t = np.linspace(0.0, 5e-3, 500)
    tr = L.Trace("h", t, 5e3 * np.exp(-t / 1e-3), "s", "1/s")
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(tr),), ylabel="h"),), xlabel="time")
    fig = U.build_figure(spec, cursor_x=1e-3)
    lab = fig.axes[0].get_ylabel()
    assert "[1/s]" in lab and "k1/s" not in lab, lab
    row = U.readout(spec, 1e-3)[0]
    assert row.text.endswith(" 1/s") and "k1/s" not in row.text and float(row.text.split()[0]) == pytest.approx(5e3 * math.exp(-1.0), rel=2e-3)
