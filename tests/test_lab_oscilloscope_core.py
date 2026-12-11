"""A2a - the comparative oscilloscope MODEL (fmcwsim/lab_oscilloscope.py: Oscilloscope, RegistryWatch, build_overlay_spec) against a synthetic registry of hand-made traces:
the domain / unit rules with their named parameters, the closed forms of the normalisations and view transforms, stale / missing / not-current handling, the pull protocol, the
nearest-sample readout, and the rule that a display action never changes the laboratory. No widget, no engine. SYNTHETIC. Tolerances: closed forms of float64 elementwise
operations (<= 1e-12 relative); equality of arrays is exact."""
import numpy as np
import pytest

from test_lab_app_common import SynthWorld, fake_spec, tr
from fmcwsim import lab_core as L
from fmcwsim import lab_oscilloscope as O
from fmcwsim import lab_ui as U

K = lambda w, s, l: w.key(s, l)


@pytest.fixture()
def w():
    return SynthWorld()


def refusal(fn, *a, **k):
    with pytest.raises(L.LabRefusal) as e:
        fn(*a, **k)
    return e.value


# ---------------------------------------------------------------------------------------------------------------- domains and units
def test_available_lists_every_registered_trace_with_domain_units_and_status(w):
    av = {c.key: c for c in w.osc.available()}
    assert len(av) == 7 and all(c.status == "CURRENT" for c in av.values())
    c = av["fig.fr/fr"]
    assert (c.x_unit, c.y_unit, c.domain, c.block, c.plot_id, c.n) == ("s", "Hz", "time", "B1", "fig.fr", 501)
    assert av["fig.sp/sp"].domain == "frequency" and av["fig.pos/pos"].domain == "plane" and av["fig.sp/sp"].x_unit == "Hz"
    assert (c.x_min, c.x_max) == (0.0, 1.0e-2)
    assert [x.key for x in w.osc.available("B8")] == ["fig.sp/sp", "fig.v2/v2"]


def test_time_with_time_is_accepted_and_time_with_frequency_is_refused_naming_x_unit(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    e = refusal(o.add, "fig.sp/sp")
    assert e.parameter == "x_unit" and "[Hz]" in str(e) and "[s]" in str(e) and "same domain" in str(e)
    assert o.selection == ("fig.v1/v1", "fig.v2/v2")                    # a refused action never changes the selection


def test_frequency_with_frequency_and_the_plane_rules(w):
    o = w.osc
    o.add("fig.sp/sp")
    assert o.compatibility("fig.v1/v1")[:2] == (False, "x_unit")
    o.clear()
    o.add("fig.plane/iq plane")
    e = refusal(o.add, "fig.v1/v1")
    assert e.parameter == "plane" and "cannot share a figure with ordinary traces" in str(e)
    o.clear()
    o.add("fig.v1/v1")
    assert refusal(o.add, "fig.plane/iq plane").parameter == "plane"


def test_overlay_needs_one_y_unit_and_stack_or_normalisation_lift_it(w):
    o = w.osc
    o.add("fig.v1/v1")
    e = refusal(o.add, "fig.fr/fr")
    assert e.parameter == "y_unit" and "'Hz'" in str(e) and "'V'" in str(e)
    o.set_mode("stack")
    o.add("fig.fr/fr")
    assert o.mode == "stack"
    e = refusal(o.set_mode, "overlay")                                   # going back is refused while the units differ; the mode is kept
    assert e.parameter == "y_unit" and o.mode == "stack"
    o.set_normalization("peak")
    o.set_mode("overlay")
    assert (o.mode, o.normalization) == ("overlay", "peak")
    e = refusal(o.set_normalization, "none")
    assert e.parameter == "y_unit" and o.normalization == "peak"


def test_a_view_transform_can_make_units_agree(w):
    """abs of a complex V trace is V, real of V is V: the I/Q trace overlays with a V trace; db20 gives dB and does not."""
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.iq/iq", "abs")
    assert [c.y_unit for c in o.channels()] == ["V", "V"]
    e = refusal(o.add, "fig.v2/v2", "db20")
    assert e.parameter == "y_unit" and "dB" in str(e)


def test_transform_checks_name_the_parameter(w):
    o = w.osc
    assert refusal(o.add, "fig.v1/v1", "imag").parameter == "transform"          # the imaginary part of a real trace is not defined
    assert refusal(o.add, "fig.v1/v1", "phase_rad").parameter == "transform"
    assert refusal(o.add, "fig.v1/v1", "nonsense").parameter == "transform"
    assert refusal(o.add, "fig.plane/iq plane", "db20").parameter == "transform"
    o.add("fig.iq/iq", "imag")
    assert o.channels()[0].transform == "imag" and o.channels()[0].y_unit == "V"
    assert o.compatibility("nope")[:2] == (False, "key")
    assert refusal(o.add, "nope").parameter == "key"
    assert refusal(o.remove, "fig.v1/v1").parameter == "key"


def test_duplicates_the_channel_limit_and_unknown_modes(w):
    o = w.osc
    o.add("fig.v1/v1")
    assert refusal(o.add, "fig.v1/v1").parameter == "key" and "already selected" in str(refusal(o.add, "fig.v1/v1"))
    assert refusal(o.set_mode, "waterfall").parameter == "mode"
    assert refusal(o.set_normalization, "zscore").parameter == "normalization"
    small = O.Oscilloscope(w.registry, lambda: w.state, lambda b: "CURRENT", max_channels=2)
    small.add("fig.v1/v1")
    small.add("fig.v2/v2")
    e = refusal(small.add, "fig.iq/iq", "real")
    assert e.parameter == "channels" and "at most 2" in str(e)
    assert refusal(O.Oscilloscope, w.registry, lambda: w.state, max_channels=0).parameter == "max_channels"


def test_planes_do_not_stack_and_need_one_unit_and_one_x_unit(w):
    w.reg.publish("fig.plane2", fake_spec("fig.plane2", "B6", [tr("amp plane", w.t, 2.0 * w.iq.y, "s", "A", "B6")], planes=True))
    w.reg.publish("fig.plane3", fake_spec("fig.plane3", "B6", [tr("v plane", w.t, 0.1 * w.iq.y, "s", "V", "B6")], planes=True))
    o = w.osc
    o.add("fig.plane/iq plane")
    o.set_mode("stack")                                                   # ONE plane may stack trivially
    o.set_mode("overlay")
    assert refusal(o.add, "fig.pos/pos").parameter == "x_unit"            # a position plane (x = index) with an I/Q plane (x = time)
    e = refusal(o.add, "fig.plane2/amp plane")
    assert e.parameter == "y_unit" and "'A'" in str(e)
    o.add("fig.plane3/v plane")                                           # same unit: two planes share one equal-scale plane
    assert len(o.figure_spec()[0].panels) == 1
    assert refusal(o.set_mode, "stack").parameter == "mode"

# ---------------------------------------------------------------------------------------------------------------- what is drawn
def test_overlay_is_one_panel_and_stack_is_one_panel_per_trace_with_the_registered_arrays(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    spec, notes = o.figure_spec()
    assert len(spec.panels) == 1 and [l.label for l in spec.lines()] == ["v1", "v2"] and spec.x_unit == "s"
    assert np.array_equal(spec.lines()[0].trace.x, w.v1.x) and np.array_equal(spec.lines()[1].trace.y, w.v2.y)      # no resampling, no copy of other values
    assert any("nothing is resampled" in n for n in notes) and any("different origins" in n for n in notes)
    o.set_mode("stack")
    spec, _ = o.figure_spec()
    assert len(spec.panels) == 2 and [p.lines[0].label for p in spec.panels] == ["v1", "v2"]
    assert spec.x_extent() == (0.0, 1.0e-2)


def test_colours_are_stable_per_trace_name_across_blocks_and_figures(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    spec, _ = o.figure_spec()
    cols = {l.label: l.style()["color"] for l in spec.lines()}
    assert cols == {"v1": U.color_for("v1"), "v2": U.color_for("v2")}
    spec2 = fake_spec("other", "B1", [w.v1])                              # the same name in another figure: the same colour
    assert spec2.lines()[0].style()["color"] == cols["v1"]
    o.clear()
    o.add("fig.v2/v2")
    assert o.figure_spec()[0].lines()[0].style()["color"] == cols["v2"]


def test_equal_labels_of_different_plots_are_made_unique(w):
    w.reg.publish("fig.v1b", fake_spec("fig.v1b", "B7", [tr("v1", w.t, 3 * np.ones_like(w.t), "s", "V", "B7")]))
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v1b/v1")
    labels = [l.label for l in o.figure_spec()[0].lines()]
    assert labels == ["v1 [fig.v1]", "v1 [fig.v1b]"]


def test_peak_normalisation_is_y_over_max_abs_and_the_unit_becomes_one(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    o.set_normalization("peak")
    spec, _ = o.figure_spec()
    for ln, src in zip(spec.lines(), (w.v1, w.v2)):
        assert ln.y_unit() == "1"
        assert np.allclose(ln.values(), src.y / np.max(np.abs(src.y)), rtol=1e-12, atol=0)
        assert abs(np.max(np.abs(ln.values())) - 1.0) < 1e-12
        assert ln.trace.x_unit == "s" and np.array_equal(ln.trace.x, src.x)
    assert all(c.y_unit == "1" and c.status == "CURRENT" for c in o.channels())


def test_range_normalisation_maps_min_to_zero_and_max_to_one_and_keeps_nan(w):
    y = w.v1.y.copy()
    y[10] = np.nan
    w.reg.publish("fig.nan", fake_spec("fig.nan", "B6", [tr("withnan", w.t, y, "s", "V", "B6")]))
    o = w.osc
    o.add("fig.nan/withnan")
    o.set_normalization("range")
    v = o.figure_spec()[0].lines()[0].values()
    fin = np.isfinite(y)
    assert np.isnan(v[10]) and np.allclose(v[fin], (y[fin] - y[fin].min()) / (y[fin].max() - y[fin].min()), rtol=1e-12)
    assert v[fin].min() == 0.0 and abs(v[fin].max() - 1.0) < 1e-15


def test_normalisation_acts_on_the_displayed_transform_and_zero_traces_are_noted(w):
    w.reg.publish("fig.zero", fake_spec("fig.zero", "B6", [tr("zero", w.t, np.zeros_like(w.t), "s", "V", "B6")]))
    o = w.osc
    o.add("fig.iq/iq", "abs")
    o.set_normalization("peak")
    v = o.figure_spec()[0].lines()[0].values()
    assert np.allclose(v, 1.0, rtol=1e-12)                                # |0.3 exp(j...)| is constant: normalised to 1
    o.clear()
    o.add("fig.zero/zero")
    spec, notes = o.figure_spec()
    assert any("all samples are zero" in n for n in notes) and np.all(spec.lines()[0].values() == 0.0)


def test_view_transforms_are_the_closed_forms(w):
    o = w.osc
    for tf, fn in (("real", np.real), ("imag", np.imag), ("abs", np.abs), ("phase_rad", np.angle)):
        o.clear()
        o.add("fig.iq/iq", tf)
        v = o.figure_spec()[0].lines()[0].values()
        assert np.allclose(v, fn(w.iq.y), rtol=1e-12, atol=1e-15), tf
    o.clear()
    o.add("fig.v1/v1", "db20")
    ln = o.figure_spec()[0].lines()[0]
    with np.errstate(divide="ignore"):
        want = 20 * np.log10(np.abs(w.v1.y))
    keep = np.isfinite(want)
    assert ln.y_unit() == "dB" and np.allclose(ln.values()[keep], want[keep], rtol=1e-12) and keep.sum() > 400


def test_x_range_overlap_is_checked_and_reported(w):
    late = tr("late", w.t + 1.0, w.v1.y, "s", "V", "B7")
    w.reg.publish("fig.late", fake_spec("fig.late", "B7", [late]))
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.late/late")
    _, notes = o.figure_spec()
    assert any("NO common x range" in n for n in notes)


def test_the_plane_figure_keeps_equal_axes_and_the_complex_samples(w):
    o = w.osc
    o.add("fig.plane/iq plane")
    spec, _ = o.figure_spec()
    assert spec.is_plane and spec.panels[0].equal_axis and np.array_equal(spec.lines()[0].trace.y, w.iq.y)
    fig = U.build_figure(spec)
    assert fig.axes[0].get_aspect() in ("equal", 1.0)


def test_every_figure_the_model_builds_renders_to_png(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    for mode in ("overlay", "stack"):
        o.set_mode(mode)
        png = U.render_png(o.figure_spec()[0])
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 2000


def test_build_overlay_spec_refuses_directly_with_the_same_parameters(w):
    a, b = (w.v1.name, w.v1, "real", False), ("f", w.sp, "real", False)
    assert refusal(O.build_overlay_spec, [a, b]).parameter == "x_unit"
    assert refusal(O.build_overlay_spec, []).parameter == "channels"
    assert refusal(O.build_overlay_spec, [a], mode="x").parameter == "mode"
    assert refusal(O.build_overlay_spec, [a], normalization="x").parameter == "normalization"
    assert refusal(O.build_overlay_spec, [a, ("p", w.iq, "real", True)]).parameter == "plane"
    assert refusal(O.build_overlay_spec, [a, ("fr", w.fr, "real", False)]).parameter == "y_unit"


# ---------------------------------------------------------------------------------------------------------------- freshness
def test_a_stale_figure_makes_its_channel_stale_and_the_figure_carries_the_watermark(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    assert o.overlay() is None
    w.reg.set_stale("fig.v1", True)
    ch = {c.label: c for c in o.channels()}
    assert ch["v1"].status == "STALE" and "STALE" in ch["v1"].reason and ch["v2"].status == "CURRENT"
    assert o.overlay() == "STALE"
    w.reg.set_stale("fig.v1", False)
    assert o.overlay() is None


def test_a_block_that_is_not_current_makes_its_traces_stale(w):
    o = w.osc
    o.add("fig.v1/v1")
    for st in ("STALE", "RUNNING", "REFUSED", "NOT_COMPUTED"):
        w.block_status["B6"] = st
        c = o.channels()[0]
        assert c.status == "STALE" and st.replace("_", " ") in c.reason, st
    w.block_status["B6"] = "CURRENT"
    assert o.channels()[0].status == "CURRENT"


def test_a_withdrawn_figure_is_a_missing_channel_that_is_not_drawn(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    w.reg.withdraw("fig.v1")
    ch = {c.label: c for c in o.channels()}
    assert ch["v1"].status == "MISSING" and "no longer exists" in ch["v1"].reason
    spec, _ = o.figure_spec()
    assert [l.label for l in spec.lines()] == ["v2"]
    w.reg.withdraw("fig.v2")
    assert o.figure_spec() == (None, ())
    w.reg.publish("fig.v1", fake_spec("fig.v1", "B6", [w.v1]))            # it comes back when its figure is drawn again
    assert o.channels()[0].status == "CURRENT"


def test_watch_status_of_an_entry_and_the_publication_hash(w):
    watch = w.osc.watch
    e = w.reg.find("fig.v1/v1")
    assert watch.entry_status(e) == ("CURRENT", "")
    assert watch.published_for("fig.v1") == {"B6": L.block_hash(w.state, "B6")}
    w.reg.publish("fig.v1", fake_spec("fig.v1", "B6", [w.v1]), stale=True)
    assert watch.entry_status(w.reg.find("fig.v1/v1"))[0] == "STALE"


def test_the_pull_protocol_asks_only_for_stale_traces_of_current_blocks(w):
    calls = []
    o = O.Oscilloscope(w.registry, lambda: w.state, lambda b: w.block_status[b], puller=lambda b, p: calls.append((b, p)) or True)
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    assert o.pull() == () and calls == []                                 # everything current: nothing to pull
    w.reg.set_stale("fig.v1", True)
    assert o.pull() == (("B6", "fig.v1"),) and calls == [("B6", "fig.v1")]
    calls.clear()
    w.block_status["B6"] = "STALE"                                        # the block itself is obsolete: there is nothing newer to pull
    assert o.pull() == () and calls == []
    w.block_status["B6"] = "CURRENT"
    res = o.refresh()
    assert res["pulled"] == (("B6", "fig.v1"),) and res["overlay"] == "STALE"          # the (fake) puller did not republish: still flagged, never shown as current


def test_a_failing_puller_is_recorded_and_the_trace_stays_stale(w):
    def bad(b, p):
        raise RuntimeError("redraw failed")
    o = O.Oscilloscope(w.registry, lambda: w.state, lambda b: "CURRENT", puller=bad)
    o.add("fig.v1/v1")
    w.reg.set_stale("fig.v1", True)
    assert o.pull() == () and "redraw failed" in o.pull_log[-1][2]
    assert o.channels()[0].status == "STALE"


def test_refresh_reports_a_selection_that_can_no_longer_be_drawn_without_raising(w):
    o = w.osc
    o.add("fig.iq/iq", "imag")
    w.reg.publish("fig.iq", fake_spec("fig.iq", "B6", [tr("iq", w.t, np.real(w.iq.y), "s", "V", "B6")]))       # the trace became real: its imaginary part is not defined
    res = o.refresh()
    assert res["spec"] is None and res["error"].startswith("transform")


# ---------------------------------------------------------------------------------------------------------------- display only
def test_selecting_never_changes_the_state_or_the_hashes(w):
    st0, h0 = w.state, L.block_hashes(w.state)
    o = w.osc
    o.add("fig.v1/v1")
    o.add("fig.v2/v2")
    o.set_mode("stack")
    o.set_normalization("range")
    o.clear()
    assert w.state is st0 and L.block_hashes(w.state) == h0


def test_the_traces_of_the_selection_for_a_snapshot_are_renamed_copies(w):
    o = w.osc
    o.add("fig.v1/v1")
    t = o.selected_traces()[0]
    assert isinstance(t, L.Trace) and t.name == "B6.fig.v1.v1" and np.array_equal(t.y, w.v1.y) and t.block == "B6" and t.y_unit == "V"


def test_subscribers_hear_every_change_once(w):
    seen = []
    w.osc.subscribe(lambda o: seen.append(o.version))
    w.osc.add("fig.v1/v1")
    w.osc.set_mode("stack")
    w.osc.remove("fig.v1/v1")
    assert seen == [1, 2, 3]


