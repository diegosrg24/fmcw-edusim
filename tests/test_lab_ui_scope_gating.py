"""A0b round 4 (ui-A0b-F02-residual-r3): the shell's declarations that make the cost of an edit follow the visible scope in the REAL panels.
Causes found: (1) the controller's lazy tie covered the render callback only, while the panels also paint from their own store / debounce callbacks and re-activate their open tab
at every status update (`_sync_display`), which undid the controller's `activate(False)`; (2) `FigureView.set_overlay` returned early when the recorded watermark equalled the new
one, although the PNG still carried another one (a repaint drawn while the overlay was 'RUNNING' left a RUNNING / STALE watermark on a CURRENT figure).
Oracles are independent: `render_png` called directly, counts of repaints (deterministic), an always-active world built without any declaration. SYNTHETIC."""
import time

import pytest

from test_lab_ui_common import L, U, Counting, make_ctrl, simple_spec

COSTS = {"B1": ("auto", 0.05), "B2": ("run", 1.0), "B4": ("auto", 0.05)}


def _data_spec(res, block="B1"):
    return U.FigureSpec(f"p.{block}", block, (U.PanelSpec((U.LineSpec(res["trace"]),)),), xlabel="time", block=block)


def _expected_png(v, overlay):
    return U.render_png(v.spec, xlim=v.xlim(), cursor_x=v.cursor_x, overlay=overlay, hidden=v.hidden, size_px=v.size_px)


# ---------------------------------------------------------------------------------------------------------------- the painted watermark
def test_a_repaint_drawn_under_running_is_redone_when_the_watermark_is_cleared_without_a_render():
    """The defect: set_overlay(None, render=False) recorded None but the PNG kept 'RUNNING'; the next set_overlay(None) returned early and the CURRENT figure kept the watermark."""
    v = U.FigureView(simple_spec(), name="pw", publish=False)
    v.set_overlay("RUNNING", render=False)
    v.set_spec(simple_spec())                                    # a repaint while the overlay is RUNNING draws that watermark
    assert v.painted_overlay == "RUNNING" and v.png == _expected_png(v, "RUNNING")
    v.set_overlay(None, render=False)                            # the recorded watermark moves on, the picture does not
    assert v.overlay is None and v.painted_overlay == "RUNNING"
    n = v.renders
    v.set_overlay(None)                                          # same recorded value: must still repaint (the PNG disagrees with it)
    assert v.renders == n + 1 and v.painted_overlay is None
    assert v.png == _expected_png(v, None) and v.png != _expected_png(v, "RUNNING")
    v.set_overlay(None)                                          # now consistent: no repaint at all
    assert v.renders == n + 1


def test_running_never_repaints_and_an_unchanged_watermark_costs_nothing():
    v = U.FigureView(simple_spec(), name="pw2", publish=False)
    v.set_overlay(None)
    n = v.renders
    v.set_overlay("STALE")
    assert v.renders == n + 1 and v.painted_overlay == "STALE"
    v.set_overlay("RUNNING")
    assert v.renders == n + 1 and v.overlay == "RUNNING" and v.painted_overlay == "STALE"        # RUNNING: chip and readout only
    assert "RUNNING" in v.readout_html.value
    v.set_overlay("STALE")                                       # back to what the PNG already carries: recorded, no repaint needed, the readout header follows
    assert v.renders == n + 1 and "RUNNING" not in v.readout_html.value and "STALE" in v.readout_html.value
    v.set_overlay("STALE")
    assert v.renders == n + 1


def test_a_subclass_with_its_own_render_is_tracked_through_the_renders_counter():
    class Own(U.FigureView):
        def _render(self):
            if self.spec is None or not self.active:
                self._dirty = self.spec is not None
                return
            self._dirty = False
            self.renders += 1                                    # the contract of every subclass (lab_view_b / lab_view_c do exactly this)

    v = Own(simple_spec(), name="own", publish=False)
    v.set_overlay("STALE")
    assert v.painted_overlay == "STALE"
    v.set_overlay(None, render=False)
    n = v.renders
    v.set_overlay(None)
    assert v.renders == n + 1 and v.painted_overlay is None


# ---------------------------------------------------------------------------------------------------------------- tab flag and scope flag are independent
def test_the_shells_hiding_of_a_scope_cannot_be_undone_by_the_panels_own_tab_activation():
    v = U.FigureView(simple_spec(), name="sus", publish=False)
    assert v.active
    v.suspend(True)
    assert not v.active
    v.activate(True)                                             # the panel re-activates its open tab at every refresh (lab_view_b._sync_display)
    assert not v.active and v._tab_on
    n = v.renders
    v.set_spec(simple_spec(f=9.0))
    v.set_overlay("STALE")
    assert v.renders == n and v._dirty and "render pending" in v.flag.value                       # nothing painted while the scope is hidden
    v.suspend(False)
    assert v.renders == n + 1 and not v._dirty and v.png == _expected_png(v, "STALE")           # ONE paint with the newest spec and watermark
    v.suspend(True)
    v.activate(False)                                            # a closed tab stays closed after the scope is shown again
    v.set_spec(simple_spec(f=11.0))
    v.suspend(False)
    assert v.renders == n + 1 and v._dirty
    v.activate(True)
    assert v.renders == n + 2 and not v._dirty
    v.active = False                                             # assigning `active` keeps working as the tab flag
    assert not v.active and not v._tab_on


def test_a_panel_that_reactivates_its_figures_at_every_status_update_stays_unpainted_while_its_scope_is_hidden():
    c = make_ctrl(costs=COSTS)
    views, cm = {}, {b: Counting(b) for b in ("B1", "B4")}

    class PanelHook:
        """What lab_view_b's status probe does: at every status update it activates the open tab's figures."""

        def __init__(self, view):
            self.view = view

        def set_overlay(self, text, render=True):
            self.view.activate(True)

    for b in cm:
        views[b] = U.FigureView(name=f"hk_{b}", block=b, controller=c, publish=False)
        c.attach_view(b, PanelHook(views[b]))
        c.register_block(b, cm[b], lambda res, st, b=b: views[b].set_spec(_data_spec(res, b)))
        c.block_bar(b)
    c.start()
    c.set_active_blocks({"B1"})
    r0 = {b: v.renders for b, v in views.items()}
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    assert views["B4"].renders == r0["B4"] and views["B4"]._tab_on and not views["B4"].active           # the panel's call did not paint
    assert views["B1"].renders > r0["B1"]
    c.set_active_blocks({"B4"})
    assert views["B4"].renders == r0["B4"] + 1 and views["B4"].spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9)
    assert views["B4"].png == _expected_png(views["B4"], views["B4"].overlay)


# ---------------------------------------------------------------------------------------------------------------- declare_lazy / scope_tabs(lazy_paint)
class _Paint:
    def __init__(self):
        self.paints = 0

    def __call__(self, res, state):
        self.paints += 1


def _plain_wired():
    c = make_ctrl(costs=COSTS)
    ps = {b: _Paint() for b in ("B1", "B2", "B4")}
    for b in ps:
        c.register_block(b, Counting(b), ps[b])              # registered WITHOUT lazy=True: a panel the shell did not write
        c.block_bar(b)
    c.start()
    return c, ps


def test_declare_lazy_gives_a_plain_registration_the_deferral_of_lazy_true():
    c, ps = _plain_wired()
    c.set_active_blocks({"B1"})
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    assert c.render_stats()["B4"]["deferred"] == 0 and ps["B4"].paints == 2                      # without the declaration the hidden block paints (the default is unchanged)
    assert c.declare_lazy(["B4"]) == ("B4",)
    p4 = ps["B4"].paints
    c.make_control("generator.f0_hz").widget.value = 2.3
    c.debouncer.flush()
    assert ps["B4"].paints == p4 and c.render_stats()["B4"]["deferred"] == 1 and c.render_stats()["B4"]["pending"]
    c.set_active_blocks({"B4"})
    assert ps["B4"].paints == p4 + 1 and not c.render_stats()["B4"]["pending"]
    c.set_active_blocks({"B1"})
    c.make_control("generator.f0_hz").widget.value = 2.4
    c.debouncer.flush()
    assert c.render_stats()["B4"]["pending"]
    assert c.declare_lazy(["B4"], lazy=False) == ("B4",)                                          # withdrawn: the postponed draw runs now, nothing waits on it
    assert not c.render_stats()["B4"]["pending"] and ps["B4"].paints == p4 + 2


def test_declare_lazy_refuses_what_it_cannot_declare_and_none_means_every_registered_callback():
    c, ps = _plain_wired()
    for bad, name in ((["B99"], "block"), (["B3"], "block")):                                    # B3 has no render callback: never a silent no-op
        with pytest.raises(L.LabRefusal) as ei:
            c.declare_lazy(bad)
        assert ei.value.parameter == name
    assert set(c.declare_lazy()) == {"B1", "B2", "B4"}
    assert all(all(flags) for flags in c._lazy_flags.values())


def test_scope_tabs_lazy_paint_and_panels_tie_a_plain_panel_set_to_the_visible_scope():
    import ipywidgets as W

    class Panel:
        def __init__(self, view):
            self.plots = {"p": type("PP", (), {"view": view})()}

    c = make_ctrl(costs=COSTS)
    views, ps = {}, {b: _Paint() for b in ("B1", "B4")}
    for b in ps:
        views[b] = U.FigureView(simple_spec(), name=f"st_{b}", publish=False)
        c.register_block(b, Counting(b), ps[b])
        c.block_bar(b)
    c.start()
    tabs = c.scope_tabs([("S1", W.HTML("1"), ("B1",)), ("S2", W.HTML("2"), ("B4", "B9")[:1])], lazy_paint=True, panels={b: Panel(views[b]) for b in views})
    assert [c.is_block_active(b) for b in ("B1", "B4")] == [True, False] and not views["B4"].active and views["B1"].active
    p4, r4 = ps["B4"].paints, views["B4"].renders
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    assert ps["B4"].paints == p4 and c.render_stats()["B4"]["pending"]
    views["B4"].set_overlay("STALE")                                     # the panel paints from its own callbacks: nothing is drawn while hidden
    views["B4"].set_spec(simple_spec(f=8.0))
    assert views["B4"].renders == r4
    tabs.selected_index = 1
    assert ps["B4"].paints == p4 + 1 and views["B4"].renders == r4 + 1 and views["B4"].png == _expected_png(views["B4"], "STALE")
    with pytest.raises(L.LabRefusal) as ei:
        c.scope_tabs([("S1", W.HTML("1"), ("B1",))], panels={"B4": Panel(views["B4"])})
    assert ei.value.parameter == "panels"
    with pytest.raises(L.LabRefusal):
        c.scope_tabs([("S1", W.HTML("1"), ("B99",))], lazy_paint=True)


def test_adopt_views_follows_figures_built_later_and_validates_its_arguments():
    c, ps = _plain_wired()
    box = []
    assert c.adopt_views("B4", lambda: list(box)) == 0
    c.set_active_blocks({"B1"})
    late = U.FigureView(simple_spec(), name="late", publish=False)
    box.append(late)                                                     # the panel builds a figure after the declaration
    assert late.active
    c.make_control("generator.f0_hz").widget.value = 2.2                 # the next status update of B4 brings it under the shell's control
    assert not late.active
    c.set_active_blocks(None)
    assert late.active
    for args, name in ((("B99", lambda: []), "block"), (("B4", None), "source")):
        with pytest.raises(L.LabRefusal) as ei:
            c.adopt_views(*args)
        assert ei.value.parameter == name
    with pytest.raises(L.LabRefusal) as ei:
        c.adopt_panel("B4", object())
    assert ei.value.parameter == "panel"


def test_panel_figure_views_reads_the_three_panel_shapes():
    v1, v2, v3, v4 = (U.FigureView(simple_spec(), name=f"s{i}", publish=False) for i in range(4))
    one = lambda **kw: type("PP", (), kw)()                              # noqa: E731
    a = type("A", (), {"plots": {"x": one(view=v1), "y": one(view=None)}})()                  # lab_view_a: .view (None until built)
    b = type("B", (), {"plots": {"x": one(views=[v2, v3])}})()                                  # lab_view_b: .views list
    c = type("C", (), {"slots": {"x": one(view=v4)}})()                                         # lab_view_c: .slots with .view
    assert U.panel_figure_views(a) == [v1] and U.panel_figure_views(b) == [v2, v3] and U.panel_figure_views(c) == [v4]
    with pytest.raises(L.LabRefusal):
        U.panel_figure_views(object())


# ---------------------------------------------------------------------------------------------------------------- the REAL panels (the finding's own evidence)
def _real_world(declared: bool):
    import ipywidgets as W
    from fmcwsim import lab_view_a as VA, lab_view_b as VB
    store = L.LabStore(L.default_state("scaled_educational"))
    ctrl = U.LabController(store, debounce_s=0.0, backend="manual", registry=U.TraceRegistry())
    pa = VA.make_panels(ctrl, lazy=True)
    pb = VB.make_panels(ctrl, lazy=True, include_mode=False)
    panels = {**pa, **pb}
    ctrl.start()
    ctrl.debouncer.flush()
    tabs = None
    if declared:
        scopes = [(f"Scope {i + 1}", p.widget, (b,)) for i, (b, p) in enumerate(panels.items())]
        tabs = ctrl.scope_tabs(scopes, lazy_paint=True, panels=panels)
        ctrl.debouncer.flush()
    return store, ctrl, panels, tabs


def _plot_views(panel):
    return {pid: list(vs) for pid, vs in ((pid, [v for v in (pp.views if hasattr(pp, "views") else [pp.view]) if v is not None]) for pid, pp in panel.plots.items())}


def _repaints(panels):
    return {b: sum(v.renders for vs in _plot_views(p).values() for v in vs) for b, p in panels.items()}


def _pngs(panels):
    return {pid: tuple(v.png_sha256 if v.spec is not None else "" for v in vs) for p in panels.values() for pid, vs in _plot_views(p).items()}


def test_real_panels_of_scopes_1_to_6_cost_nothing_while_hidden_and_equal_an_always_active_world_afterwards():
    """The finding's evidence made a test. Bound (DERIVED, deterministic): with scope 1 shown, an edit of generator.f0_hz repaints the figures of B1 at most twice each (STALE
    watermark, data) and the figures of B2..B6 never; on showing a scope each of its figures paints at most once; the PNGs of every plot then equal those of a world built with
    no declaration (same edit). Wall clock (EMPIRICAL, one machine): measured 1.5 s against 4 s; asserted only as a strict improvement."""
    edit = ("generator.f0_hz", 2.3e9)
    ref_store, ref_ctrl, ref_panels, _ = _real_world(False)
    t0 = time.perf_counter()
    ref_store.set(*edit)
    ref_ctrl.debouncer.flush()
    t_ref = time.perf_counter() - t0

    store, ctrl, panels, tabs = _real_world(True)
    assert [ctrl.is_block_active(b) for b in panels] == [True] + [False] * 5
    r0 = _repaints(panels)
    t0 = time.perf_counter()
    store.set(*edit)
    ctrl.debouncer.flush()
    t_lazy = time.perf_counter() - t0
    r1 = _repaints(panels)
    n_b1 = sum(len(vs) for vs in _plot_views(panels["B1"]).values())
    assert 1 <= r1["B1"] - r0["B1"] <= 2 * n_b1
    assert {b: r1[b] - r0[b] for b in ("B2", "B3", "B4", "B5", "B6")} == {b: 0 for b in ("B2", "B3", "B4", "B5", "B6")}
    stats = ctrl.render_stats()
    assert all(stats[b]["deferred"] >= 1 and stats[b]["pending"] for b in ("B2", "B3", "B4", "B5", "B6"))
    assert t_lazy < t_ref, (t_lazy, t_ref)                                       # EMPIRICAL: strictly cheaper than painting every scope
    for i, b in enumerate(panels):                                               # the user visits every scope: each figure paints at most once, and the status is never CURRENT on an old picture
        before = _repaints(panels)
        tabs.selected_index = i
        ctrl.debouncer.flush()
        after = _repaints(panels)
        n_fig = sum(len(vs) for vs in _plot_views(panels[b]).values())
        assert after[b] - before[b] <= n_fig
        assert {k: after[k] - before[k] for k in panels if k != b} == {k: 0 for k in panels if k != b}
    ctrl.set_active_blocks(None)
    ctrl.debouncer.flush()
    assert _pngs(panels) == _pngs(ref_panels)
