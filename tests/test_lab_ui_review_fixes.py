"""A0b fix pass (review ui-A0b-R-01 .. R-07, sci-A0b-R-01 .. R-04): footer after a cache hit, zoom floor and the empty window, the cursor keeps its x, resolving digits of the x
readouts, degenerate / thinned I/Q planes, the teaching-text guard, presentation of the controls, exact unbind and the orphan (async stderr) record of the kernel harness.

Oracles are independent of the code under test: explicit numpy windows / brute-force nearest samples, closed forms (spacing / extent), the controller's own cache keyed by
`lab_core.block_hash`, matplotlib's drawn axes, and a real kernel for the harness."""
import math
import re
import time
import warnings

import numpy as np
import pytest

from test_lab_ui_common import L, U, Counting, make_ctrl, make_trace, nearest_bruteforce, simple_spec

COSTS = {"B1": ("auto", 0.05), "B2": ("run", 1.5), "B4": ("auto", 0.05)}


def _plain(h):
    return re.sub(r"<[^>]+>", "", h)


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-01
def test_footer_after_a_cache_hit_says_current_and_names_the_hash_of_the_entry_shown():
    """A -> B -> A: the cache holds A's entry (a hit) although the LAST entry stored is B's. Badge, figure and footer must agree: CURRENT, hash of A."""
    c = make_ctrl(costs=COSTS)
    c.register_block("B1", Counting("B1"))
    c.block_bar("B1")
    f0 = c.make_control("generator.f0_hz")
    c.start()
    a = L.block_hash(c.state, "B1")
    assert "(current)" in c.footer_text("B1") and a[:12] in c.footer_text("B1")
    f0.widget.value = f0.widget.value + 0.1
    c.debouncer.flush()
    b = L.block_hash(c.state, "B1")
    assert b != a and c.cache.latest("B1").hash == b and "(current)" in c.footer_text("B1") and b[:12] in c.footer_text("B1")
    f0.widget.value = f0.widget.value - 0.1                               # back to A: nothing is recomputed, the entry of A is current
    c.debouncer.flush()
    assert L.block_hash(c.state, "B1") == a and c.cache.latest("B1").hash == b           # the LAST stored entry is still B's ...
    assert c.block_status("B1") == "CURRENT"
    txt = c.footer_text("B1")
    assert "(current)" in txt and "OBSOLETE" not in txt and a[:12] in txt and b[:12] not in txt
    assert "OBSOLETE" not in c.bars["B1"].footer.value and a[:12] in c.bars["B1"].footer.value
    # a configuration with no entry at all is still reported obsolete, with the hash of the entry that IS on screen
    f0.widget.value = f0.widget.value + 0.3
    assert c.block_status("B1") == "STALE"
    t2 = c.footer_text("B1")
    assert "OBSOLETE" in t2 and L.block_hash(c.state, "B1")[:12] in t2


# ---------------------------------------------------------------------------------------------------------------- sci-A0b-R-01
def test_remaking_a_control_keeps_the_rows_whose_names_start_with_its_path():
    c = make_ctrl()
    c.make_control("tx.pattern")
    w = c.make_control("tx.pattern_width_m")
    c.make_control("tx.pattern_diameter_m")
    assert {"tx.pattern", "tx.pattern_width_m", "tx.pattern_diameter_m"} <= set(c.rows)
    c.make_control("tx.pattern")                                          # re-made: ONLY its own row is replaced
    assert {"tx.pattern", "tx.pattern_width_m", "tx.pattern_diameter_m"} <= set(c.rows)
    assert c.rows["tx.pattern_width_m"] is w and c._tags["ctl:tx.pattern_width_m"] is w.widget
    c.unbind("tx.pattern", exact=True)
    assert set(c.rows) == {"tx.pattern_width_m", "tx.pattern_diameter_m"}
    c.make_control("tx.pattern")
    c.unbind("tx.pattern")                                               # the prefix form (target rows) is unchanged
    assert not c.rows


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-02
def _dense_view(n=4000, name="r02"):
    return U.FigureView(simple_spec(n=n, t1=1.0), name=name, publish=False)


def test_zoom_in_stops_at_one_sample_spacing_and_the_window_always_holds_a_sample():
    n = 4000
    v = _dense_view(n)
    spacing_frac = U.ZOOM_FLOOR_MARGIN / (n - 1)                           # closed form: one spacing of linspace(0, 1, n) over an extent of 1, plus the documented margin
    assert v.min_window_fraction() == pytest.approx(spacing_frac, rel=1e-9)
    for _ in range(30):
        v.zoom(2.0)
    x0, x1 = v.xlim()
    assert (x1 - x0) == pytest.approx(spacing_frac, rel=1e-9)             # the floor, not 2**-30
    x = v.spec.lines()[0].trace.x
    inside = np.flatnonzero((x >= x0) & (x <= x1))                         # independent window count
    assert inside.size >= 1 and not v.empty_window() and "no sample" not in v.window_label.value
    assert "lab-chip-INFO" not in v.flag.value
    v.zoom(0.5)                                                           # zoom out widens again
    assert (v.xlim()[1] - v.xlim()[0]) == pytest.approx(2 * spacing_frac, rel=1e-9)
    assert U.ZOOM_FLOOR_MARGIN == pytest.approx(1.0, abs=2e-3) and U.ZOOM_FLOOR_MARGIN > 1.0


def test_floor_is_the_finest_trace_and_a_log_axis_uses_log_spacing():
    t = np.linspace(0.0, 1.0, 101)
    fine = L.Trace("fine", np.linspace(0.0, 1.0, 1001), np.zeros(1001), "s", "V")
    coarse = L.Trace("coarse", t, np.zeros(101), "s", "V")
    v = U.FigureView(U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(coarse), U.LineSpec(fine))),), xlabel="time"), name="r02b", publish=False)
    assert v.min_window_fraction() == pytest.approx(U.ZOOM_FLOOR_MARGIN / 1000, rel=1e-9)
    f = np.logspace(0.0, 3.0, 61)                                          # 20 points per decade: one spacing = 0.05 decade of a 3-decade extent
    vl = U.FigureView(U.FigureSpec("q", "t", (U.PanelSpec((U.LineSpec(L.Trace("m", f, np.zeros(61), "Hz", "V")),)),), xlabel="f", x_log=True), name="r02c", publish=False)
    assert vl.min_window_fraction() == pytest.approx(U.ZOOM_FLOOR_MARGIN * 0.05 / 3.0, rel=1e-9)
    for _ in range(20):
        vl.zoom(2.0)
    x0, x1 = vl.xlim()
    assert math.log10(x1 / x0) == pytest.approx(0.05 * U.ZOOM_FLOOR_MARGIN, rel=1e-6) and np.any((f >= x0) & (f <= x1))


def test_a_window_between_samples_says_so_in_label_flag_readout_and_the_figure():
    v = _dense_view(4000, "r02d")
    v.set_xrange(0.5000100, 0.5000200)                                     # strictly between samples 1999 and 2000 (spacing 2.5e-4)
    x = v.spec.lines()[0].trace.x
    assert not np.any((x >= 0.50001) & (x <= 0.50002)) and v.empty_window()
    assert "no sample in this window" in _plain(v.window_label.value) and "no sample in this window" in _plain(v.flag.value)
    row = v.readout_rows()[0]
    assert row.index == nearest_bruteforce(x, v.cursor_x) and not (0.50001 <= row.x <= 0.50002)
    assert "outside the window" in _plain(v.readout_html.value)
    fig = U.build_figure(v.spec, xlim=v.xlim(), cursor_x=v.cursor_x)
    assert any("no sample in this window" in t.get_text() for t in fig.axes[0].texts)
    v.reset()
    assert not v.empty_window() and "no sample" not in _plain(v.flag.value) and "outside the window" not in _plain(v.readout_html.value)


def test_the_slider_note_appears_when_the_window_is_finer_than_a_slider_step():
    v = _dense_view(4000, "r02e")
    for _ in range(9):
        v.zoom(2.0)                                                       # 2**-9 of the extent: about 5 slider steps
    assert "narrower than the x-range slider" in _plain(v.window_label.value)
    v.reset()
    assert "narrower than the x-range slider" not in _plain(v.window_label.value)


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-03
def test_zoom_pan_reset_and_the_slider_keep_the_cursor_at_its_x():
    v = _dense_view(1001, "r03")                                          # x = 0, 0.001, ..., 1
    v.set_cursor(0.6)
    assert v.cursor_x == pytest.approx(0.6)
    v.zoom(2.0)                                                           # window (0.25, 0.75)
    assert v.cursor_x == pytest.approx(0.6) and v.readout_rows()[0].index == 600
    assert v.cursor.value == int(round(1000 * (0.6 - 0.25) / 0.5))        # the slider shows the cursor inside the new window
    v.pan(0.25)                                                           # window (0.375, 0.875)
    assert v.xlim() == pytest.approx((0.375, 0.875)) and v.cursor_x == pytest.approx(0.6)
    v.zoom(4.0)                                                           # about the centre 0.625: (0.5625, 0.6875)
    assert v.cursor_x == pytest.approx(0.6) and v.readout_rows()[0].index == 600
    v.reset()
    assert v.cursor_x == pytest.approx(0.6) and v.cursor.value == 600
    v.xrange.value = (300, 700)                                           # the slider is a window change too
    assert v.cursor_x == pytest.approx(0.6)
    v.set_xrange(0.2, 0.9)
    assert v.cursor_x == pytest.approx(0.6)


def test_a_cursor_the_window_no_longer_holds_moves_to_the_nearest_edge():
    v = _dense_view(1001, "r03b")
    v.set_cursor(0.05)
    v.zoom(4.0)                                                           # (0.375, 0.625): x = 0.05 is outside, on the left
    assert v.xlim() == pytest.approx((0.375, 0.625)) and v.cursor_x == pytest.approx(0.375) and v.cursor.value == 0
    v.reset()
    assert v.cursor_x == pytest.approx(0.375)                             # the cursor was moved to the edge: that x is kept from here on
    v.set_cursor(0.95)
    v.pan(-10.0)
    v.zoom(4.0)
    assert v.cursor_x == pytest.approx(v.xlim()[1])


def test_log_axis_cursor_keeps_its_x():
    f = np.logspace(0.0, 3.0, 301)
    spec = U.FigureSpec("q", "t", (U.PanelSpec((U.LineSpec(L.Trace("m", f, np.zeros(301), "Hz", "V")),)),), xlabel="f", x_log=True)
    v = U.FigureView(spec, name="r03c", publish=False)
    v.set_cursor(0.5)
    assert v.cursor_x == pytest.approx(10 ** 1.5)
    v.zoom(2.0)
    assert v.cursor_x == pytest.approx(10 ** 1.5, rel=1e-9)
    v.pan(0.25)
    assert v.cursor_x == pytest.approx(10 ** 1.5, rel=1e-9)


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-04
def test_x_digits_resolve_the_window_and_stay_four_for_an_ordinary_one():
    assert U.x_digits(1.0e-2, 1.0e-2) == 4 and U.x_digits(0.0, 1.0) == 4 and U.x_digits(1.0, 0.0) == 4 and U.x_digits(float("nan"), 1.0) == 4
    assert U.x_digits(1.0625e-3, 1.0e-6) == 7                              # log10(1062.5) = 3.03 -> ceil 4, +3
    assert U.x_digits(1.0, 1e-30) == 15                                    # capped
    assert U.window_digits(None) == 4 and U.window_digits((0.0, 1.0)) == 4


def test_a_one_microsecond_window_at_one_millisecond_names_distinct_ends_and_distinct_samples():
    t = np.linspace(0.0, 2.0e-3, 4001)                                    # spacing 0.5 us
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(L.Trace("s", t, np.sin(t * 3e3), "s", "V")),)),), xlabel="time")
    v = U.FigureView(spec, name="r04", publish=False)
    v.set_xrange(1.0618e-3, 1.0632e-3)                                   # holds the samples 1.0620, 1.0625 and 1.0630 ms
    lab = _plain(v.window_label.value)
    ends = re.findall(r"([0-9.]+) ms", lab)
    assert ends == ["1.0618", "1.0632"], lab                              # 4 digits would print '1.062 ms ... 1.063 ms', and could not tell the ends from the samples
    v.set_cursor(0.0)
    xs = []
    for frac in (0.0, 0.5, 1.0):
        v.set_cursor(frac)
        row = v.readout_rows()[0]
        assert row.index == nearest_bruteforce(t, v.cursor_x)
        m = re.search(r"x = ([0-9.]+) ms \(sample (\d+)\)", _plain(v.readout_html.value))
        assert m and int(m.group(2)) == row.index and float(m.group(1)) == pytest.approx(row.x * 1e3, rel=1e-6)
        xs.append(m.group(1))
    assert xs == ["1.062", "1.0625", "1.063"], xs                          # neighbouring samples 0.5 us apart are told apart (4 digits print 1.0625 as 1.062)
    fig = U.build_figure(spec, xlim=(1.0618e-3, 1.0632e-3))
    ax = fig.axes[0]
    fig.canvas.draw()
    assert ax.xaxis.get_offset_text().get_text() == ""                     # no '+1.062' offset: the ticks carry the digits
    vals = [float(tk.get_text().replace("\u2212", "-")) for tk in ax.get_xticklabels() if tk.get_text() and 1.0618 - 1e-9 <= tk.get_position()[0] <= 1.0632 + 1e-9]
    assert len(vals) >= 2 and len(set(vals)) == len(vals) and all(1.0618 - 1e-9 <= x <= 1.0632 + 1e-9 for x in vals), vals


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-06 / sci-A0b-R-04 / sci-A0b-R-02
def _plane_spec(z, t=None):
    t = np.arange(z.size, dtype=float) if t is None else t
    return U.FigureSpec("iq", "iq", (U.PanelSpec((U.LineSpec(L.Trace("z", t, z, "s", "V"), plane=True),), equal_axis=True),), block="")


@pytest.mark.parametrize("name,z", [("constant phasor", np.full(100, 0.5 + 0.25j)), ("single sample", np.array([0.3 + 0.4j])), ("all zero", np.zeros(50, dtype=complex)),
                                    ("float noise only", 0.5 + 0.25j + 1e-17 * np.arange(10))])
def test_a_degenerate_plane_renders_with_explicit_symmetric_limits_and_no_warning(name, z):
    with warnings.catch_warnings():
        warnings.simplefilter("error")                                     # the 'identical xlims' UserWarning must not occur
        fig = U.build_figure(_plane_spec(z))
        fig.canvas.draw()
    ax = fig.axes[0]
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    cx, cy = z.real.mean(), z.imag.mean()
    assert xb > xa and yb > ya and (xb - xa) == pytest.approx(yb - ya, rel=1e-12)           # equal scales, a real extent
    assert xa < cx + 1e-12 and xb > cx - 1e-12 and ya < cy + 1e-12 and yb > cy - 1e-12
    scale = max(abs(cx), abs(cy))
    half = 0.5 * (xb - xa)
    assert half == pytest.approx(0.05 * scale if scale > 0 else 1.0, rel=1e-12)


def test_an_ordinary_plane_keeps_equal_axes_and_the_55_percent_margin():
    z = np.exp(2j * np.pi * np.linspace(0, 1, 400))
    ax = U.build_figure(_plane_spec(z)).axes[0]
    assert ax.get_xlim() == pytest.approx((-1.1, 1.1), abs=2e-3) and ax.get_ylim() == pytest.approx((-1.1, 1.1), abs=2e-3)


def test_a_plane_thinned_for_drawing_still_draws_and_bounds_its_extremes():
    n = 100000
    z = np.exp(2j * np.pi * np.arange(n) / 1000.0)
    z[12346] = 100.0 + 0.0j                                                # not on the stride (5)
    assert 12346 % 5 != 0
    fig = U.build_figure(_plane_spec(z))
    ax = fig.axes[0]
    line = [l for l in ax.lines if l.get_label() == "z"][0]
    assert 100.0 in np.asarray(line.get_xdata())                           # drawn: the extreme samples are always kept
    assert ax.get_xlim()[0] <= -1.0 and ax.get_xlim()[1] >= 100.0           # inside the axes: the limits use every sample (equal scales: the y span is the x span)
    assert (ax.get_ylim()[1] - ax.get_ylim()[0]) == pytest.approx(ax.get_xlim()[1] - ax.get_xlim()[0], rel=1e-9)
    assert len(line.get_xdata()) <= U.PLANE_MAX_POINTS + 4
    assert any("one in 5 drawn" in t.get_text() for t in ax.texts)
    fig2 = U.build_figure(_plane_spec(np.exp(2j * np.pi * np.arange(500) / 100.0)))
    assert not fig2.axes[0].texts                                          # no note when nothing is thinned


def test_a_plane_window_without_samples_says_so():
    z = np.exp(2j * np.pi * np.arange(200) / 50.0)
    fig = U.build_figure(_plane_spec(z), xlim=(10.2, 10.8))
    assert any("no sample in this window" in t.get_text() for t in fig.axes[0].texts)


# ---------------------------------------------------------------------------------------------------------------- sci-A0b-R-03
def _good_plot(**kw):
    d = dict(plot_id="p", title="t", question="What does f(t) look like?", axes_units="x time [s]; y frequency [Hz]", amplitude_color="one trace, blue",
             method="analytic law of the waveform", patterns="linear ramps", artifacts="sampling of the flyback", conclusions="valid: slope; unsupported: phase noise")
    d.update(kw)
    return U.PlotText(**d)


def _good_scope(**kw):
    d = dict(scope_id="s", block="B1", title="S", objective="Understand the ramp.", question="How does B change the slope?",
             equations=(U.Equation("Slope", r"S = B/T_c", "note"),), derivations=(), units=(U.UnitRow("B", "bandwidth", "Hz"),), assumptions=("ideal VCO",), validity=("one ramp",),
             correspondence=(U.Correspondence("NB-A", "chirp", ("waveform.inst_frequency",)),), interpretation=("larger B, steeper ramp",), limitations=("demo",),
             references=(U.Reference("A", "T", "S", "10-12", "own words"),), plots=(_good_plot(),))
    d.update(kw)
    return U.ScopeText(**d)


@pytest.mark.parametrize("field", ["references", "units", "interpretation"])
def test_scope_text_requires_references_units_and_interpretation(field):
    assert U.check_scope_text(_good_scope()) == []                         # derivations are optional
    probs = U.check_scope_text(_good_scope(**{field: ()}))
    assert len(probs) == 1 and probs[0] == f"{field} is empty"
    with pytest.raises(L.LabRefusal):
        U.validate_scope_text(_good_scope(**{field: ()}))


def test_the_required_fields_are_exactly_the_documented_ones():
    assert set(U.SCOPE_REQUIRED_FIELDS) == {"equations", "units", "assumptions", "validity", "correspondence", "interpretation", "limitations", "references", "plots"}
    assert "derivations" not in U.SCOPE_REQUIRED_FIELDS


@pytest.mark.parametrize("bad", ["none", "n/a", "x", "1234567", ("fine enough text", "none")])
def test_a_one_word_placeholder_in_a_plot_item_is_flagged(bad):
    probs = U.check_plot_text(_good_plot(artifacts=bad))
    assert len(probs) == 1 and "Numerical or physical artifacts" in probs[0] and "shorter than" in probs[0]
    assert probs[0].startswith("p: ")


def test_a_short_but_real_item_and_the_boundary_pass():
    assert len("x: time [s].") >= U.MIN_PLOT_ITEM_CHARS
    assert U.check_plot_text(_good_plot(axes_units="x: time [s].")) == []
    assert U.check_plot_text(_good_plot(artifacts="x" * U.MIN_PLOT_ITEM_CHARS)) == []
    assert U.check_plot_text(_good_plot(artifacts="x" * (U.MIN_PLOT_ITEM_CHARS - 1)))


def test_every_shipped_scope_text_passes_the_stricter_guard():
    from fmcwsim import lab_text_a, lab_text_b, lab_text_c
    scopes = [getattr(m, n) for m, ns in ((lab_text_a, ("SCOPE_1", "SCOPE_2", "SCOPE_3")), (lab_text_b, ("SCOPE_4", "SCOPE_5", "SCOPE_6")), (lab_text_c, ("SCOPE_7", "SCOPE_8", "SCOPE_9")))
              for n in ns]
    assert len(scopes) == 9
    for s in scopes:
        assert U.check_scope_text(s) == [], s.scope_id


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-07
def test_the_widget_description_does_not_repeat_the_unit_the_unit_label_shows():
    c = make_ctrl()
    r = c.make_control("generator.f0_hz")
    assert r.spec.display_unit == "GHz" and "[GHz]" in r.spec.label                      # the compute layer's label is unchanged
    assert r.widget.description == r.spec.label.replace(" [GHz]", "") and "[" not in r.widget.description
    assert _plain(r.unit_html.value) == "GHz"
    for path in ("generator.chirp_s", "generator.bandwidth_hz"):
        rr = c.make_control(path)
        assert "[" not in rr.widget.description and rr.spec.display_unit and _plain(rr.unit_html.value) == rr.spec.display_unit
    assert U._widget_label(U.control_spec("generator.kind")) == U.control_spec("generator.kind").label       # a choice keeps its label


def test_a_refused_number_is_quoted_in_the_unit_the_user_typed_it():
    c = make_ctrl()
    r = c.make_control("generator.f0_hz")
    r.widget.value = -5.0
    msg = r.error
    assert msg == "generator.f0_hz: must be > 0 GHz, got -5 GHz", msg
    assert "5000000000" not in c.message.value and "-5 GHz" in _plain(c.message.value)
    assert "-5 GHz" in _plain(r.chip.value)
    # the helper leaves every other message alone
    spec = r.spec
    assert U.display_refusal_text(spec, 2.4e9, "other message") == "other message"
    assert U.display_refusal_text(spec, float("nan"), "m") == "m" and U.display_refusal_text(spec, "x", "m") == "m"
    sp1 = U.control_spec("generator.f0_hz", display_unit="Hz", scale=1.0)
    assert U.display_refusal_text(sp1, -1.0, "unchanged") == "unchanged"
    up = U.display_refusal_text(spec, 9e15, "m")
    assert up == "m" or "<=" in up or "<" in up


def test_a_dropdown_is_wide_enough_for_its_longest_tagged_option():
    c = make_ctrl()
    r = c.make_control("dsp.route")
    longest = max(len(str(x)) for x in r.spec.choices)
    px = int(r.widget.layout.width[:-2])
    assert px >= r.spec.label_px + 8 * (longest + len("  [NOT_EVALUATED]")) or px == U.DROPDOWN_MAX_PX
    assert px >= r.spec.width_px
    r2 = c.make_control("generator.kind")
    assert int(r2.widget.layout.width[:-2]) >= r2.spec.width_px


def test_the_angle_note_is_a_short_chip_with_the_full_note_in_the_tooltip():
    c = make_ctrl()
    az = c.make_control("targets[t1].azimuth_deg")
    el = c.make_control("targets[t1].elevation_deg")
    for r in (az, el):
        txt = _plain(r.chip.value)
        assert U.ANGLE_NOTE_SHORT in txt and len(txt) < 90, txt
        assert "enter the engine only through the antenna factor" not in txt
        assert "enter the engine only through the antenna factor" in (r.widget.tooltip if "tooltip" in r.widget.trait_names() else r.widget.description_tooltip)
        assert U.ANGLE_NOTE.split(":")[0] in r.chip.value                  # the chip's title holds the full note
    c.store.set("tx.pattern", "rectangular" if "rectangular" in L.field_registry(c.state)["tx.pattern"].choices else L.field_registry(c.state)["tx.pattern"].choices[1])
    assert U.ANGLE_NOTE_SHORT not in _plain(az.chip.value)                 # once a pattern is in use the angles act: no note


# ---------------------------------------------------------------------------------------------------------------- ui-A0b-R-05 (real kernel)
def _kernel_cls():
    from lab_kernel_harness import KernelSession
    return KernelSession


SCHEDULE_ZERO_DIVISION = "import asyncio\nasyncio.get_running_loop().call_later(0.1, lambda: 1/0)\nprint('scheduled')"
IDLE_CTRL = "class _C:\n    def idle(self):\n        return True\nCTRL = _C()"


def test_the_harness_sees_an_exception_of_an_asynchronous_callback():
    KernelSession = _kernel_cls()
    with KernelSession() as ks:
        ks.run(IDLE_CTRL)
        ks.wait_idle()                                                    # a clean kernel: nothing recorded, nothing raised
        assert ks.orphans == [] and ks.take_orphans() == []
        r = ks.run(SCHEDULE_ZERO_DIVISION)
        assert r.stderr == ""                                              # the callback runs AFTER this execution: not its stderr
        time.sleep(0.7)
        with pytest.raises(AssertionError) as e:
            ks.wait_idle()                                                # the failure is reported where the tests wait
        assert "ZeroDivisionError" in str(e.value)
        got = ks.take_orphans()
        assert got and any("ZeroDivisionError" in (o.get("text") or o.get("traceback") or "") for o in got)
        assert ks.orphans == []
        ks.wait_idle()                                                    # recorded and taken: the kernel is clean again
        assert ks.run("1+1").stderr == "" and ks.run("print(2)").stdout.strip() == "2"
        ks.run(SCHEDULE_ZERO_DIVISION)
        time.sleep(0.7)
        ks.wait_idle(check_orphans=False)                                 # opt-out for a test that provokes the failure on purpose
        assert any("ZeroDivisionError" in (o.get("text") or o.get("traceback") or "") for o in ks.take_orphans())


def test_leaving_the_session_with_an_unreported_async_failure_fails_the_test():
    KernelSession = _kernel_cls()
    with pytest.raises(AssertionError) as e:
        with KernelSession() as ks:
            ks.run(SCHEDULE_ZERO_DIVISION)
            time.sleep(0.7)
    assert "ZeroDivisionError" in str(e.value)
    with KernelSession() as ks2:                                          # a quiet session leaves cleanly
        ks2.run("print(1)")
