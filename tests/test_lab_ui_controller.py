"""A0b - LabController in-process: debounce, cost classes (auto / explicit Run), the STALE / CURRENT logic, footers, run-time refusals and errors, optional (auto / None) fields,
and the target-table editor. The same chains are driven again in a REAL kernel (test_lab_ui_kernel.py) and a REAL frontend (test_lab_browser_ui_demo.py)."""
import asyncio
import re
import time

import numpy as np
import pytest

from test_lab_core_common import two_target_state
from test_lab_ui_common import L, U, Counting, make_ctrl

COSTS = {"B1": ("auto", 0.05), "B2": ("run", 1.5), "B4": ("auto", 0.05)}


def _wired(state=None, **kw):
    c = make_ctrl(state, costs=COSTS, **kw)
    cm = {b: Counting(b) for b in ("B1", "B2", "B4")}
    for b, f in cm.items():
        c.register_block(b, f)
    for b in cm:
        c.block_bar(b)
    return c, cm


def _badge(c, b):
    return re.sub(r"<[^>]+>", "", c.bars[b].badge.value)


# ---------------------------------------------------------------------------------------------------------------- debouncer
def test_debouncer_manual_coalesces_per_key_and_flush_runs_once():
    d, hits = U.Debouncer(0.1, backend="manual"), []
    for i in range(5):
        d.call("k", lambda i=i: hits.append(i))
    d.call("other", lambda: hits.append("o"))
    assert set(d.pending()) == {"k", "other"} and not d.idle
    d.flush()
    assert sorted(map(str, hits)) == ["4", "o"] and d.idle and d.fired == 2


def test_debouncer_asyncio_waits_for_quiet_and_fires_once():
    async def go():
        d, hits = U.Debouncer(0.12, backend="asyncio"), []
        t0 = time.perf_counter()
        for i in range(4):
            d.call("k", lambda i=i: hits.append((i, time.perf_counter() - t0)))
            await asyncio.sleep(0.03)
        assert hits == []                                         # still inside the quiet window of the last call
        await asyncio.sleep(0.25)
        return hits, d
    hits, d = asyncio.run(go())
    assert len(hits) == 1 and hits[0][0] == 3 and hits[0][1] >= 0.09 + 0.12 - 0.02, hits   # the delay counts from the LAST call (3 x 30 ms + 120 ms)
    assert d.idle


def test_debouncer_thread_backend_and_auto_backend_outside_a_loop():
    d, hits = U.Debouncer(0.05, backend="auto"), []
    d.call("k", lambda: hits.append(1))
    d.call("k", lambda: hits.append(2))
    time.sleep(0.4)
    assert hits == [2] and d.idle
    d.call("c", lambda: hits.append(3))
    d.cancel("c")
    time.sleep(0.2)
    assert hits == [2] and d.idle


def test_debouncer_ignores_an_older_timer_that_fires_after_a_newer_call():
    """The token check is the second line of defence behind cancelling the old timer (a timer already queued cannot be cancelled): an OLD token never runs the NEW function."""
    d, hits = U.Debouncer(0.0, backend="manual"), []
    d.call("k", lambda: hits.append("old"))
    old = d._pending["k"][1]
    d.call("k", lambda: hits.append("new"))
    d._fire("k", old)
    assert hits == [] and d.pending() == ("k",)
    d._fire("k", d._pending["k"][1])
    assert hits == ["new"] and d.idle
    d._fire("k", old)                                                  # nothing pending any more: harmless
    assert hits == ["new"]


def test_debouncer_records_exceptions_and_validates_arguments():
    d = U.Debouncer(0.0, backend="manual")
    d.call("k", lambda: 1 / 0)
    d.flush()
    assert len(d.errors) == 1 and isinstance(d.errors[0], ZeroDivisionError)
    for bad in (dict(backend="x"), dict(delay_s=-1.0)):
        with pytest.raises(L.LabRefusal):
            U.Debouncer(**bad)


# ---------------------------------------------------------------------------------------------------------------- stale / current
def test_start_computes_the_auto_blocks_only_and_run_blocks_wait():
    c, cm = _wired()
    c.start()
    assert (cm["B1"].calls, cm["B2"].calls, cm["B4"].calls) == (1, 0, 1)
    assert [c.block_status(b) for b in ("B1", "B2", "B4")] == ["CURRENT", "NOT_COMPUTED", "CURRENT"]
    assert "NOT COMPUTED" in _badge(c, "B2") and "CURRENT" in _badge(c, "B1")


def test_a_change_marks_the_downstream_blocks_stale_at_once_and_auto_blocks_recompute_after_the_debounce():
    c, cm = _wired()
    c.start()
    c.run("B2")
    assert [c.block_status(b) for b in ("B1", "B2", "B4")] == ["CURRENT"] * 3
    f0 = c.make_control("generator.f0_hz")
    for v in (2.2, 2.3, 2.4, 2.5, 2.6):                           # five edits inside one quiet window
        f0.widget.value = v
    assert [c.block_status(b) for b in ("B1", "B2", "B4")] == ["STALE"] * 3        # integrated: the whole chain downstream is obsolete immediately
    assert "STALE" in _badge(c, "B1") and c.debouncer.pending() == ("auto",)
    assert cm["B1"].calls == 1                                    # nothing recomputed yet
    c.debouncer.flush()
    assert (cm["B1"].calls, cm["B4"].calls, cm["B2"].calls) == (2, 2, 1)           # ONE recomputation per auto block; the 'run' block B2 is NOT recomputed
    assert [c.block_status(b) for b in ("B1", "B2", "B4")] == ["CURRENT", "STALE", "CURRENT"]
    assert cm["B1"].states[-1].generator.f0_hz == 2.6e9           # the compute saw the LAST value
    c.run("B2")
    assert c.block_status("B2") == "CURRENT" and cm["B2"].calls == 2
    assert c.idle()


def test_returning_to_a_computed_configuration_redraws_the_cached_result_instead_of_a_current_badge_on_the_wrong_plot():
    """Reset / undo makes the old configuration CURRENT through a cache HIT; the figures must be redrawn from the cached result (found by the browser test: after Reset the badge said
    CURRENT while the plot still showed the 30 ms configuration)."""
    c, cm = _wired()
    shown = []
    c.register_block("B1", cm["B1"], lambda res, st: shown.append(res["bw"]))
    c.start()
    assert shown == [505e6]
    bw = c.make_control("generator.bandwidth_hz")
    bw.widget.value = 300.0
    c.debouncer.flush()
    assert shown == [505e6, 300e6]
    c.reset()                                                          # the default configuration is in the cache: no recomputation, but the figure must follow
    assert cm["B1"].calls == 2 and c.block_status("B1") == "CURRENT"
    assert shown == [505e6, 300e6, 505e6] and c.count("rerender", "B1") == 1
    bw.widget.value = 300.0                                            # and forth again (cache hit again)
    assert shown[-1] == 300e6 and cm["B1"].calls == 2 and c.block_status("B1") == "CURRENT"


def test_stale_results_are_never_returned_as_current_and_views_carry_the_watermark():
    c, cm = _wired()
    spec = U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(L.Trace("a", [0, 1, 2], [0, 1, 0], "s", "V")),)),), block="B2")
    v = U.FigureView(spec, name="v2", block="B2", controller=c)
    assert v.overlay == "NOT COMPUTED"
    c.start()
    c.run("B2")
    assert c.result("B2") is not None and v.overlay is None
    c.make_control("generator.f0_hz").widget.value = 2.2
    assert c.block_status("B2") == "STALE" and c.result("B2") is None and v.overlay == "STALE" and v.stale
    assert c.cache.latest("B2") is not None                        # the old result exists but is only reachable as stale
    c.run("B2")
    assert v.overlay is None and c.result("B2") is not None


def test_isolated_mode_invalidates_only_the_block_and_the_shared_scene_reaches_b4():
    c, cm = _wired(two_target_state(mode="isolated"))
    c.start()
    c.run("B2")
    c.make_control("generator.bandwidth_hz").widget.value = 400.0
    # isolated: B1 changes its own hash only; B2 and B4 are studied on the CANONICAL upstream, so they stay current
    assert [c.block_status(b) for b in ("B1", "B2", "B4")] == ["STALE", "CURRENT", "CURRENT"]
    c.make_control("targets[t1].range_m").widget.value = 2.0       # the shared scene reaches B3 ... B9 in both modes
    assert c.block_status("B4") == "STALE" and c.block_status("B2") == "CURRENT"
    c.debouncer.flush()
    assert cm["B4"].states[-1].targets.by_id("t1").range_m == 2.0
    # isolated compute of B4 received the CANONICAL upstream (reference generator), not the user's 400 MHz bandwidth
    assert cm["B4"].states[-1].generator == L.default_state().generator


def test_computes_receive_the_canonical_state_of_the_block():
    c, cm = _wired(two_target_state(mode="integrated"))
    c.make_control("generator.bandwidth_hz").widget.value = 400.0
    c.start()
    assert cm["B4"].states[-1].generator.bandwidth_hz == 400e6
    assert c.state.with_mode("integrated") is not None


def test_run_computes_the_stale_upstream_blocks_in_order_and_footers_carry_the_hash():
    c, cm = _wired()
    order = []
    for b in ("B1", "B2", "B4"):
        inner = cm[b]
        c.register_block(b, lambda s, inner=inner, b=b: (order.append(b), inner(s))[1])
    c.run("B4")
    assert order == ["B1", "B2", "B4"]                             # B2 (run class) is upstream of B4 and stale: it is computed because B4 needs it
    for b in ("B1", "B2", "B4"):
        h = L.block_hash(c.state, b)
        assert f"hash {h[:12]}" in c.footer_text(b) and "(current)" in c.footer_text(b)
        assert h[:12] in c.bars[b].footer.value
    c.make_control("generator.f0_hz").widget.value = 2.2
    h_new = L.block_hash(c.state, "B2")
    assert "OBSOLETE" in c.footer_text("B2") and h_new[:12] in c.footer_text("B2")
    c2 = make_ctrl(costs=COSTS)
    assert "not computed yet" in c2.footer_text("B1")
    assert c.run() and all(c.block_status(b) == "CURRENT" for b in ("B1", "B2", "B4"))


def test_declared_cost_class_is_lab_cores_and_decides_auto_versus_run():
    c = make_ctrl(L.default_state())                                  # the REAL cost model
    for b in L.BLOCKS:
        assert c.block_cost(b) == (L.cost_class(b, c.state), L.cost_estimate_s(b, c.state))
    st = L.default_state()
    cls = {b: L.cost_class(b, st) for b in L.BLOCKS}
    assert "auto" in cls.values() and "run" in cls.values()           # both classes exist in the default scene
    c, cm = _wired()
    c.make_control("generator.f0_hz").widget.value = 2.2
    assert c.debouncer.pending() == ("auto",) and c._pending_blocks == {"B1", "B4"}       # only the 'auto' blocks are scheduled; B2 ('run') is not
    run_only = make_ctrl(costs={b: ("run", 3.0) for b in L.BLOCKS})
    run_only.register_block("B1", Counting("B1"))
    run_only.make_control("generator.f0_hz").widget.value = 2.2
    assert run_only.debouncer.idle                                     # nothing automatic when every block is 'run'


def test_run_button_state_label_and_cost_text():
    c, cm = _wired()
    b2 = c.bars["B2"]
    assert b2.run_button.description == "Run" and not b2.run_button.disabled and "cost class: <b>run</b>" in b2.cost.value
    assert c.bars["B1"].run_button.description == "Update" and "auto" in c.bars["B1"].cost.value
    b2.run_button.click()
    assert cm["B2"].calls == 1 and c.block_status("B2") == "CURRENT"
    unregistered = c.block_bar("B3")
    assert unregistered.run_button.disabled                           # no compute registered for B3


# ---------------------------------------------------------------------------------------------------------------- refusals and errors at run time
def test_a_refused_block_is_not_run_and_blocks_the_blocks_after_it_in_integrated_mode():
    c, cm = _wired()
    c.block_bar("B3")
    c.start()
    clutter = c.make_control("propagation.clutter")
    clutter.widget.value = "requested"
    rep = L.validate(c.state)
    assert rep.status_of("B3") == "REFUSED"
    assert c.block_status("B4") == "NOT_EVALUATED" and "upstream B3" in c.bars["B4"].badge.value
    run = c.bars["B4"].run_button
    assert run.disabled and "blocked" in (run.tooltip if "tooltip" in run.trait_names() else run.description_tooltip)
    n = cm["B4"].calls
    c.debouncer.flush()
    assert cm["B4"].calls == n                                         # not run
    assert c.run("B4") == [] or c.block_status("B4") == "NOT_EVALUATED"
    assert "clutter" in c.bars["B3"].note.value and "REFUSED" in c.bars["B3"].note.value
    clutter.widget.value = "none"
    c.debouncer.flush()
    assert c.block_status("B4") in ("STALE", "CURRENT")


def test_run_time_refusal_is_shown_as_refused_with_its_parameter_and_clears_when_the_cause_is_removed():
    c = make_ctrl(costs=COSTS)
    refuse = Counting("B1", fail=L.LabRefusal("generator.kind", "demo block draws chirps only"))
    c.register_block("B1", refuse)
    bar = c.block_bar("B1")
    c.start()
    assert c.block_status("B1") == "REFUSED" and "generator.kind" in bar.badge.value and c.cache.latest("B1") is None
    assert "REFUSED" in c.message.value and any(e[0] == "refused" for e in c.events)
    refuse.fail = None
    c.make_control("generator.f0_hz").widget.value = 2.2             # a different configuration: the refusal of the old one no longer applies
    c.debouncer.flush()
    assert c.block_status("B1") == "CURRENT"


def test_unexpected_exceptions_are_errors_never_silent_and_never_current():
    c = make_ctrl(costs=COSTS)
    c.register_block("B1", Counting("B1", fail=RuntimeError("boom")))
    bar = c.block_bar("B1")
    c.start()
    assert c.block_status("B1") == "ERROR" and "boom" in bar.badge.value and "ERROR" in c.message.value
    assert c.cache.latest("B1") is None and c.result("B1") is None and not c.debouncer.errors


# ---------------------------------------------------------------------------------------------------------------- optional fields
def test_optional_numeric_fields_have_an_explicit_auto_box_and_zero_stays_legal():
    c = make_ctrl(L.default_state())
    row = c.make_control("generator.spectrum_f_c_hz")                 # optional, None by default
    assert row.spec.optional and row.auto is not None and row.auto.value and row.widget.disabled
    row.widget.value = 5.0                                              # typing while 'auto' is checked changes nothing
    assert c.state.generator.spectrum_f_c_hz is None
    row.auto.value = False                                             # un-checking uses the number shown
    assert c.state.generator.spectrum_f_c_hz == 5.0 * row.spec.scale and not row.widget.disabled
    row.auto.value = True
    assert c.state.generator.spectrum_f_c_hz is None and row.widget.disabled
    z = make_ctrl(L.default_state())
    assert L.default_state().dsp.record_start_s is None and z.state.dsp.is_active("record_start_s")
    r3 = z.make_control("dsp.record_start_s")                            # lower bound 0 is INCLUSIVE: an explicit 0 s is legal and different from None
    assert r3.spec.lo == 0.0 and not r3.spec.lo_open and r3.widget.value == 0.0 and r3.auto.value
    r3.auto.value = False
    assert z.state.dsp.record_start_s == 0.0 and z.state.dsp.record_start_s is not None
    assert L.block_hash(z.state, "B9") != L.block_hash(L.default_state(), "B9")       # 0 s and None are different configurations


def test_optional_field_with_an_illegal_start_is_refused_and_stays_auto():
    c = make_ctrl(L.default_state())
    row = c.make_control("generator.spectrum_f_c_hz")
    row.widget.value = 0.0
    row.auto.value = False                                             # 0 Hz is outside (0, 1e12]: refused, the field stays None, the box returns to auto
    assert c.state.generator.spectrum_f_c_hz is None and row.auto.value and "spectrum_f_c_hz" in row.error


# ---------------------------------------------------------------------------------------------------------------- target table
def test_target_table_add_remove_enable_motion_and_reference():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    assert tt._ids == ("t1",) and tt.row("t1")["remove"].disabled
    tt.add_button.click()
    assert tt._ids == ("t1", "t2") and c.state.targets.by_id("t2").motion == "static" and c.state.targets.by_id("t2").range_m == 1.5 + 0.5
    assert not tt.row("t1")["remove"].disabled
    # the motion kind switches the visible fields
    t1 = tt.row("t1")
    assert t1["fields"]["osc_amplitude_m"].box.layout.display == "" and t1["fields"]["velocity_mps"].box.layout.display == "none"
    t1["motion"].widget.value = "constant_velocity"
    assert t1["fields"]["velocity_mps"].box.layout.display == "" and t1["fields"]["osc_frequency_hz"].box.layout.display == "none"
    t1["fields"]["velocity_mps"].widget.value = 0.5
    assert c.state.targets.by_id("t1").velocity_mps == 0.5
    t1["motion"].widget.value = "static"
    assert all(t1["fields"][f].box.layout.display == "none" for f in ("velocity_mps", "osc_amplitude_m", "osc_frequency_hz", "osc_phase_rad"))
    # edit through a row, remove through its button
    tt.row("t2")["fields"]["range_m"].widget.value = 4.0
    assert c.state.targets.by_id("t2").range_m == 4.0
    tt.row("t2")["remove"].click()
    assert tt._ids == ("t1",) and "t2" not in [p.split("]")[0][8:] for p in c.rows if p.startswith("targets[")]
    # the 0.2 Hz reference button restores the reference scene of the scale
    tt.ref_button.click()
    assert c.state.targets == L.default_state().targets and c.state.targets.by_id("t1").osc_frequency_hz == 0.2
    assert "reference" in tt.message.value


def test_target_table_limits_and_the_no_target_refusal():
    c = make_ctrl(L.default_state())
    tt = U.TargetTable(c)
    for _ in range(L.MAX_TARGETS - 1):
        tt.add_button.click()
    assert len(c.state.targets.targets) == L.MAX_TARGETS
    tt.add_button.click()                                              # one more than allowed: refused with the reason, nothing added
    assert len(c.state.targets.targets) == L.MAX_TARGETS and "REFUSED" in tt.message.value
    ids = tt._ids
    assert ids == tuple(f"t{i}" for i in range(1, L.MAX_TARGETS + 1))
    for tid in ids[1:]:
        tt.remove(tid)
    assert tt._ids == ("t1",)
    tt.remove("t1")                                                    # the last target cannot be removed
    assert tt._ids == ("t1",) and "REFUSED" in tt.message.value
    en = tt.row("t1")["enabled"]
    en.widget.value = False                                            # disabling it leaves the scene empty: the block is REFUSED (L-NO-TARGET)
    rep = L.validate(c.state)
    assert rep.status_of("B4") == "REFUSED" and "L-NO-TARGET" in rep.ids() and c.block_status("B4") == "REFUSED"


def test_target_table_scaled_scene_reference_and_row_controls_are_tagged():
    c = make_ctrl(L.default_state("scaled_educational"))
    tt = U.TargetTable(c)
    tt.add_button.click()
    tt.ref_button.click()
    assert c.state.targets == L.default_state("scaled_educational").targets
    assert c.widget_by_tag("ctl:targets[t1].range_m") is tt.row("t1")["fields"]["range_m"].widget
    assert c.widget_by_tag("targets-add") is tt.add_button and c.widget_by_tag("target-remove:t1") is tt.row("t1")["remove"]
    assert c.widget_by_tag("ctl:targets[t2].range_m") is None or "t2" not in tt._ids


# ---------------------------------------------------------------------------------------------------------------- A0b fix pass
def _data_spec(res, block="B1"):
    return U.FigureSpec(f"p.{block}", block, (U.PanelSpec((U.LineSpec(res["trace"]),)),), xlabel="time", block=block)


def _plain(html):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def test_a_render_callback_that_raises_is_an_error_never_a_running_badge_or_a_current_figure():
    """ui-A0b-F01 / sci-A0b-02: an exception of a render callback left the badge on RUNNING, the old data on screen with NO watermark, the block CURRENT in the cache and the
    error only in debouncer.errors (never shown)."""
    c = make_ctrl(costs=COSTS)
    v = U.FigureView(name="r1", block="B1", controller=c, publish=False)
    mode = {"fail": None}

    def render(res, st):
        if mode["fail"] is not None:
            raise mode["fail"]
        v.set_spec(_data_spec(res))
    c.register_block("B1", Counting("B1"), render)
    bar = c.block_bar("B1")
    c.start()
    assert c.block_status("B1") == "CURRENT" and v.overlay is None and v.spec is not None
    shown_png = v.png
    f0 = c.make_control("generator.f0_hz")
    mode["fail"] = RuntimeError("boom in render B1")
    f0.widget.value = 2.2
    c.debouncer.flush()
    assert c.running == set() and c.debouncer.errors == []                         # the failure is classified by the controller, not left to the debouncer
    assert c.block_status("B1") == "ERROR"
    badge = _plain(bar.badge.value)
    assert badge.startswith("ERROR") and "boom in render B1" in badge and "RUNNING" not in badge
    assert v.overlay == "ERROR" and "lab-chip-ERROR" in v.flag.value and "ERROR" in _plain(v.readout_html.value)
    assert v.png != shown_png                                                      # the OLD picture now carries the ERROR watermark: never shown as current
    assert "ERROR" in _plain(c.message.value) and "boom in render B1" in _plain(c.message.value) and "render" in _plain(c.message.value)
    assert c.errors["B1"] == "RuntimeError: boom in render B1" and any(e[0] == "error" and e[1] == "B1" for e in c.events)
    assert c._shown.get("B1") is None
    n = c.count("rerender", "B1") + c.bars["B1"].run_button.disabled                # not retried at every refresh of the same configuration
    for _ in range(3):
        c._refresh_block("B1")
    assert c.block_status("B1") == "ERROR" and c.count("rerender", "B1") + c.bars["B1"].run_button.disabled == n
    mode["fail"] = None                                                            # the cause is removed: another configuration draws normally
    f0.widget.value = 2.3
    c.debouncer.flush()
    assert c.block_status("B1") == "CURRENT" and v.overlay is None and v.flag.value == "" and "ERROR" not in _plain(bar.badge.value)
    assert v.spec.plot_id == "p.B1" and v.png != shown_png


def test_a_render_that_refuses_with_a_named_parameter_makes_the_block_refused_and_an_unplottable_result_is_named():
    c = make_ctrl(costs=COSTS)
    v = U.FigureView(name="r2", block="B1", controller=c, publish=False)
    empty = L.Trace("e", [], [], "s", "V")

    def render(res, st):
        v.set_spec(_data_spec(res) if st.generator.f0_hz < 2.5e9 else U.FigureSpec("p", "t", (U.PanelSpec((U.LineSpec(empty),)),)))
    c.register_block("B1", Counting("B1"), render)
    c.block_bar("B1")
    c.start()
    assert c.block_status("B1") == "CURRENT"
    c.make_control("generator.f0_hz").widget.value = 2.6                           # an all-empty result: FigureSpec.x_extent refuses with figure.x
    c.debouncer.flush()
    assert c.block_status("B1") == "REFUSED" and "figure.x" in _plain(c.bars["B1"].badge.value) and v.overlay == "REFUSED"
    assert "REFUSED at render (figure.x)" in _plain(c.message.value) and c.errors == {} and c.refused_runtime["B1"].startswith("figure.x")
    assert c.debouncer.errors == [] and v.spec is not None and v.spec.plot_id == "p.B1"            # the refused spec was NOT installed: the previous figure stays, watermarked REFUSED
    assert v.png and "lab-chip-REFUSED" in v.flag.value


def test_a_failing_cache_hit_redraw_is_flagged_and_not_repeated():
    c = make_ctrl(costs=COSTS)
    v = U.FigureView(name="r3", block="B1", controller=c, publish=False)
    calls = {"n": 0, "fail": False}

    def render(res, st):
        calls["n"] += 1
        if calls["fail"]:
            raise ValueError("no luck")
        v.set_spec(_data_spec(res))
    c.register_block("B1", Counting("B1"), render)
    c.start()
    f0 = c.make_control("generator.f0_hz")
    f0.widget.value = 2.2
    c.debouncer.flush()                                                            # 2.2 computed and drawn
    calls["fail"] = True
    c.reset()                                                                      # default configuration: a cache HIT, redrawn from the cache, and the redraw fails
    n = calls["n"]
    assert c.block_status("B1") == "ERROR" and v.overlay == "ERROR" and "no luck" in c.errors["B1"]
    c._refresh_block("B1")
    c._refresh_block("B1")
    assert calls["n"] == n                                                         # the failed draw of this configuration is not retried at every refresh


def _bad_value_world(exc_for):
    """B1 with a render callback that raises `exc_for(f0_Hz)` (or nothing) for the chosen f0; returns (controller, view, bar, f0 control, calls)."""
    c = make_ctrl(costs=COSTS)
    v = U.FigureView(name="r4", block="B1", controller=c, publish=False)
    calls = []

    def render(res, st):
        calls.append(st.generator.f0_hz)
        exc = exc_for(st.generator.f0_hz)
        if exc is not None:
            raise exc
        v.set_spec(_data_spec(res))
    c.register_block("B1", Counting("B1"), render)
    bar = c.block_bar("B1")
    c.start()
    return c, v, bar, c.make_control("generator.f0_hz"), calls


def _set_f0(c, ctl, ghz):
    ctl.widget.value = ghz
    c.debouncer.flush()


def test_returning_to_a_configuration_whose_render_failed_is_never_current_with_the_figure_of_another_configuration():
    """ui-A0b-R1-F01b: failure for A (2.2 GHz), a good B (2.3 GHz), then BACK to A: the cache holds A's result (a hit) but the picture is B's. The old boolean 'failed' flag was
    cleared by B's compute, so the badge read CURRENT with B's PNG and no watermark. The failure belongs to the configuration (hash), not to the block."""
    bad = {"on": True}
    c, v, bar, f0, calls = _bad_value_world(lambda f: RuntimeError("bad 2.2") if bad["on"] and abs(f - 2.2e9) < 1 else None)
    _set_f0(c, f0, 2.2)
    assert c.block_status("B1") == "ERROR" and v.overlay == "ERROR" and "bad 2.2" in c.errors["B1"]
    _set_f0(c, f0, 2.3)
    assert c.block_status("B1") == "CURRENT" and v.overlay is None and "B1" not in c.errors      # the error is the one of ANOTHER configuration: not shown now
    png_b = v.png
    n = len(calls)
    _set_f0(c, f0, 2.2)                                                                          # back to A: a cache hit whose drawing failed
    assert c.block_status("B1") == "ERROR" and v.overlay == "ERROR" and _plain(bar.badge.value).startswith("ERROR") and "bad 2.2" in _plain(bar.badge.value)
    assert c.errors["B1"] == "RuntimeError: bad 2.2" and v.png != png_b and "lab-chip-ERROR" in v.flag.value    # B's picture is on screen, watermarked ERROR (never as current)
    assert len(calls) == n + 1                                                                   # the revisit retried the block ONCE (a non-CURRENT status is recomputed by the debounced update)
    for _ in range(3):
        c._refresh_block("B1")
    assert c.block_status("B1") == "ERROR" and len(calls) == n + 1                               # ... and a plain refresh never retries
    _set_f0(c, f0, 2.3)                                                                          # B again: redrawn from the cache, clean
    assert c.block_status("B1") == "CURRENT" and v.overlay is None and v.png == png_b and v.flag.value == ""
    bad["on"] = False                                                                            # the cause is removed: the next visit of A recomputes it and the failure is superseded
    _set_f0(c, f0, 2.2)
    assert c.block_status("B1") == "CURRENT" and v.overlay is None and c.errors == {}
    assert v.spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9) and v.png != png_b             # the figure shows A's data, not B's


def test_a_run_block_returning_to_a_failed_configuration_is_flagged_without_any_retry():
    """The explicit-Run class never recomputes by itself: on the way back to A (cache hit, failed drawing) nothing may redraw it and nothing may call it CURRENT."""
    c = make_ctrl(costs=COSTS)
    v = U.FigureView(name="r5", block="B2", controller=c, publish=False)
    calls = []

    def render(res, st):
        calls.append(st.generator.f0_hz)
        if abs(st.generator.f0_hz - 2.2e9) < 1:
            raise RuntimeError("bad 2.2 in B2")
        if abs(st.generator.f0_hz - 2.4e9) < 1:
            raise RuntimeError("bad 2.4 in B2")
        v.set_spec(_data_spec(res, "B2"))
    c.register_block("B2", Counting("B2"), render)
    bar = c.block_bar("B2")
    c.start()
    assert c.block_status("B2") == "NOT_COMPUTED"
    f0 = c.make_control("generator.f0_hz")
    _set_f0(c, f0, 2.2)
    c.run("B2")
    assert c.block_status("B2") == "ERROR" and v.overlay == "ERROR"
    _set_f0(c, f0, 2.4)                                                                         # a SECOND failing configuration: both stay recorded
    c.run("B2")
    assert c.block_status("B2") == "ERROR" and "bad 2.4" in c.errors["B2"]
    _set_f0(c, f0, 2.3)
    c.run("B2")
    assert c.block_status("B2") == "CURRENT" and v.overlay is None
    png_b = v.png
    n = len(calls)
    _set_f0(c, f0, 2.2)
    assert c.block_status("B2") == "ERROR" and v.overlay == "ERROR" and _plain(bar.badge.value).startswith("ERROR") and v.png != png_b and len(calls) == n
    assert c.errors["B2"] == "RuntimeError: bad 2.2 in B2" and c.result("B2") is not None      # A's result is in the cache (a hit) but its drawing failed: flagged, not shown as current
    _set_f0(c, f0, 2.4)
    assert c.block_status("B2") == "ERROR" and "bad 2.4" in c.errors["B2"] and len(calls) == n    # each configuration keeps ITS failure, none is retried
    _set_f0(c, f0, 2.2)
    assert c.errors["B2"] == "RuntimeError: bad 2.2 in B2" and len(calls) == n


def test_a_render_refusal_follows_its_configuration_too_and_the_failures_of_two_configurations_coexist():
    """Same route with a LabRefusal(parameter) raised by the render (REFUSED, named parameter), plus two failing configurations remembered independently."""
    def exc_for(f):
        if abs(f - 2.6e9) < 1:
            return L.LabRefusal("generator.f0_hz", "render refuses 2.6 GHz")
        if abs(f - 2.7e9) < 1:
            return RuntimeError("bad 2.7")
        return None
    c, v, bar, f0, calls = _bad_value_world(exc_for)
    _set_f0(c, f0, 2.6)
    assert c.block_status("B1") == "REFUSED" and c.refused_runtime["B1"].startswith("generator.f0_hz") and c.errors == {}
    assert c.refused_runtime["B1"].count("generator.f0_hz") == 1 and _plain(bar.badge.value).count("generator.f0_hz") == 1      # the parameter is named once, not 'p: p: reason'
    _set_f0(c, f0, 2.7)
    assert c.block_status("B1") == "ERROR" and c.refused_runtime == {} and "bad 2.7" in c.errors["B1"]
    _set_f0(c, f0, 2.3)
    assert c.block_status("B1") == "CURRENT" and c.errors == {} and c.refused_runtime == {}
    png_ok = v.png
    _set_f0(c, f0, 2.6)
    assert c.block_status("B1") == "REFUSED" and v.overlay == "REFUSED" and "generator.f0_hz" in _plain(bar.badge.value) and v.png != png_ok
    _set_f0(c, f0, 2.7)
    assert c.block_status("B1") == "ERROR" and v.overlay == "ERROR" and "bad 2.7" in _plain(bar.badge.value)
    c.reset()                                                                                    # the default configuration is good and cached: drawn again, clean
    assert c.block_status("B1") == "CURRENT" and v.overlay is None and v.png != png_ok and c.errors == {} and c.refused_runtime == {}
    assert v.spec.lines()[0].trace.y[-1] == pytest.approx(L.default_state().generator.f0_hz)    # the default configuration's own data (the figure of 2.3 GHz is gone)


def test_a_failed_compute_of_one_configuration_survives_a_good_compute_of_another():
    """A 'run' of the compute itself (not the render) that raised for A is also ERROR when A is shown again, not a stale CURRENT of whatever was computed in between."""
    c = make_ctrl(costs=COSTS)
    cnt = Counting("B1")

    def compute(state):
        if abs(state.generator.f0_hz - 2.2e9) < 1:
            raise ZeroDivisionError("compute fails at 2.2 GHz")
        return cnt(state)
    c.register_block("B1", compute)
    c.block_bar("B1")
    c.start()
    f0 = c.make_control("generator.f0_hz")
    _set_f0(c, f0, 2.2)
    assert c.block_status("B1") == "ERROR" and "compute fails" in c.errors["B1"]
    _set_f0(c, f0, 2.3)
    assert c.block_status("B1") == "CURRENT" and c.errors == {}
    _set_f0(c, f0, 2.2)
    assert c.block_status("B1") == "ERROR" and c.result("B1") is None and "compute fails" in c.errors["B1"]


def test_debounced_exceptions_reach_the_message_line_and_stay_recorded():
    """The Debouncer docstring said 'surfaced by the controller' but nothing read debouncer.errors."""
    c = make_ctrl(costs=COSTS)
    c.debouncer.call("k", lambda: 1 / 0)
    c.debouncer.flush()
    assert isinstance(c.debouncer.errors[0], ZeroDivisionError)
    assert "ERROR" in _plain(c.message.value) and "ZeroDivisionError" in _plain(c.message.value) and "debounced" in _plain(c.message.value)
    assert any(e[0] == "error" and e[1] == "debounce" for e in c.events)
    d = U.Debouncer(0.0, backend="manual")
    seen = []
    d.on_error = lambda e: (seen.append(e), 1 / 0)                                  # a failing surface must not hide the original exception
    d.call("k", lambda: [][1])
    d.flush()
    assert isinstance(seen[0], IndexError) and [type(e) for e in d.errors] == [IndexError, ZeroDivisionError] and d.idle


def _wait_until(pred, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached in time")


def test_an_edit_during_a_running_compute_never_stores_the_old_result_under_the_new_configuration():
    """sci-A0b-01 (thread backend): compute #1 starts from f0 = 2.2 GHz and is still running when the user edits f0 to 3.2 GHz; compute #2 finishes first; compute #1 then finishes
    LAST. Its result belongs to an obsolete configuration: it must neither become the result of the new one nor be drawn."""
    import threading
    gate, entered, seen = threading.Event(), threading.Event(), []
    drawn = []

    def compute(state):
        k = len(seen)
        seen.append(state.generator.f0_hz)
        if k == 0:
            entered.set()
            assert gate.wait(30)
        return {"f0": state.generator.f0_hz, "k": k}
    c = U.LabController(L.LabStore(L.default_state()), cost_class_fn=lambda b, s: "auto", cost_estimate_fn=lambda b, s: 0.01, debounce_s=0.0, backend="thread")
    c.register_block("B1", compute, lambda res, st: drawn.append(res["f0"]))
    c.block_bar("B1")
    f0 = c.make_control("generator.f0_hz")
    try:
        f0.widget.value = 2.2
        assert entered.wait(20)
        f0.widget.value = 3.2
        _wait_until(lambda: len(seen) == 2 and c.cache.get("B1", c.state) is not None)
        assert c.result("B1") == {"f0": 3.2e9, "k": 1} and drawn == [3.2e9]
        gate.set()
        _wait_until(lambda: c.count("discard", "B1") == 1 and c.idle())
    finally:
        gate.set()
        c.debouncer.cancel()
    assert c.result("B1") == {"f0": 3.2e9, "k": 1}                                 # NOT the f0 = 2.2 GHz result of the late compute
    assert drawn == [3.2e9] and c.block_status("B1") == "CURRENT" and seen == [2.2e9, 3.2e9]
    assert c.cache.latest("B1").hash == L.block_hash(c.state, "B1") and "(current)" in c.footer_text("B1")
    assert c.errors == {} and c.debouncer.errors == []


def test_a_discarded_late_result_of_an_auto_block_is_recomputed_when_nothing_else_is():
    """The obsolete result is dropped AND the block is rescheduled: with no newer compute in flight the block ends CURRENT for the displayed configuration."""
    import threading
    gate, entered, seen = threading.Event(), threading.Event(), []

    def compute(state):
        k = len(seen)
        seen.append(state.generator.f0_hz)
        if k == 0:
            entered.set()
            assert gate.wait(30)
        return {"f0": state.generator.f0_hz}
    c = U.LabController(L.LabStore(L.default_state()), cost_class_fn=lambda b, s: "auto", cost_estimate_fn=lambda b, s: 0.01, debounce_s=0.0, backend="manual")
    c.register_block("B1", compute)
    f0 = c.make_control("generator.f0_hz")
    f0.widget.value = 2.2
    th = threading.Thread(target=c.debouncer.flush)                                # compute #1 runs on a worker thread and blocks
    th.start()
    assert entered.wait(20)
    f0.widget.value = 3.2                                                          # the edit arrives while it runs (state replaced, nothing newer running yet)
    assert c.cache.get("B1", c.state) is None
    gate.set()
    th.join(30)
    assert c.count("discard", "B1") == 1 and c.cache.get("B1", c.state) is None and c.result("B1") is None
    assert c.block_status("B1") == "NOT_COMPUTED"                                  # never CURRENT for the new configuration (no result exists at all: the late one was dropped)
    c.debouncer.flush()                                                            # the rescheduled (and the edit's own) update
    assert c.result("B1") == {"f0": 3.2e9} and c.block_status("B1") == "CURRENT" and seen == [2.2e9, 3.2e9]


def test_a_view_attached_to_a_current_block_is_flagged_and_redraw_fills_it_from_the_cache():
    """ui-A0b-F05: a figure attached after its block was computed stayed a silent blank (no spec, no chip)."""
    c = make_ctrl(costs=COSTS)
    views = []
    c.register_block("B1", Counting("B1"), lambda res, st: [v.set_spec(_data_spec(res)) for v in views])
    c.start()
    late = U.FigureView(name="late", block="B1", controller=c, publish=False)
    views.append(late)
    assert c.block_status("B1") == "CURRENT" and late.spec is None and late.overlay is None
    assert "no data drawn" in _plain(late.flag.value) and late.image.value == U.placeholder_png(late.size_px) and late.png == b""
    assert c.redraw("B2") == [] and c.redraw("B1") == ["B1"]
    assert late.spec is not None and late.overlay is None and late.flag.value == "" and late.png[:8] == b"\x89PNG\r\n\x1a\n"
    assert late.readout_rows()[0].label == "y_B1"
    with pytest.raises(L.LabRefusal):
        c.redraw("B99")
    c.make_control("generator.f0_hz").widget.value = 2.2                            # stale blocks are not redrawn from an obsolete entry
    assert c.redraw("B1") == [] and late.overlay == "STALE"


def test_reset_returns_the_number_box_of_an_optional_field_to_its_start_value():
    """ui-A0b-F06: a refused number typed earlier stayed in the box after Reset; un-checking 'auto (None)' then re-submitted it and showed a refusal the user did not just cause."""
    c = make_ctrl(L.default_state())
    row = c.make_control("generator.spectrum_f_c_hz")
    start = row.to_widget(None)
    row.auto.value = False
    assert c.state.generator.spectrum_f_c_hz == pytest.approx(start * row.spec.scale)
    row.widget.value = -3.0                                                         # refused: the state keeps the earlier number, the box shows what the user typed
    assert row.error and row.widget.value == -3.0 and c.state.generator.spectrum_f_c_hz == pytest.approx(start * row.spec.scale)
    c.reset()
    assert c.state.generator.spectrum_f_c_hz is None and row.auto.value and row.error == "" and row.widget.value == start
    row.auto.value = False
    assert row.error == "" and c.state.generator.spectrum_f_c_hz == pytest.approx(start * row.spec.scale) and "REFUSED" not in row.chip.value
    row.widget.value = 7.0
    row.auto.value = True                                                           # a plain toggle keeps the user's own number (no reset outside Reset / presets)
    assert c.state.generator.spectrum_f_c_hz is None and row.widget.value == 7.0
    row.auto.value = False
    assert c.state.generator.spectrum_f_c_hz == pytest.approx(7.0 * row.spec.scale)
    c._load_preset(L.preset_names()[0])                                             # a preset load is a state replacement too
    assert row.widget.value in (start, row.to_widget(c.state.generator.spectrum_f_c_hz))


def _views_wired(active=None):
    c, cm = _wired()
    vs = {}
    for b in ("B1", "B2", "B4"):
        vs[b] = U.FigureView(name=f"v_{b}", block=b, controller=c, publish=False)
        c.register_block(b, cm[b], lambda res, st, b=b: vs[b].set_spec(_data_spec(res, b)))
    c.start()
    c.run("B2")
    return c, vs


def test_an_edit_costs_two_png_renders_per_active_figure_not_three():
    """ui-A0b-F02: STALE, then RUNNING, then the final draw, each a full matplotlib render. RUNNING no longer repaints."""
    c, vs = _views_wired()
    assert all(v.overlay is None for v in vs.values())
    r0 = {b: v.renders for b, v in vs.items()}
    c.make_control("generator.f0_hz").widget.value = 2.2
    assert {b: v.renders - r0[b] for b, v in vs.items()} == {"B1": 1, "B2": 1, "B4": 1}      # one STALE watermark each, synchronously
    c.debouncer.flush()
    assert {b: v.renders - r0[b] for b, v in vs.items()} == {"B1": 2, "B2": 1, "B4": 2}      # the auto blocks drew their new data once; the 'run' block B2 stays STALE
    assert [v.overlay for v in vs.values()] == [None, "STALE", None]


def test_inactive_blocks_are_not_repainted_by_an_edit_and_are_drawn_when_their_tab_is_shown():
    c, vs = _views_wired()
    c.set_active_blocks({"B1"})
    assert [v.active for v in vs.values()] == [True, False, False]
    r0 = {b: v.renders for b, v in vs.items()}
    c.make_control("generator.f0_hz").widget.value = 2.2
    assert {b: v.renders - r0[b] for b, v in vs.items()} == {"B1": 1, "B2": 0, "B4": 0}      # only the visible figure paid for its STALE watermark
    assert vs["B2"]._dirty and vs["B2"].overlay == "STALE" and "render pending" in vs["B2"].flag.value and "lab-chip-STALE" in vs["B2"].flag.value
    c.debouncer.flush()
    assert {b: v.renders - r0[b] for b, v in vs.items()} == {"B1": 2, "B2": 0, "B4": 0}
    assert vs["B4"]._dirty and vs["B4"].overlay is None and vs["B4"].spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9)   # the NEW data are in the model, the picture waits
    c.set_active_blocks({"B2", "B4"})
    assert [v.active for v in vs.values()] == [False, True, True]
    assert vs["B4"].renders - r0["B4"] == 1 and not vs["B4"]._dirty and vs["B4"].flag.value == ""
    assert vs["B2"].renders - r0["B2"] == 1 and vs["B2"].overlay == "STALE" and "render pending" not in vs["B2"].flag.value
    for b in ("B2", "B4"):                                                                   # the picture equals what an always-active figure would have drawn
        v = vs[b]
        assert v.png == U.render_png(v.spec, xlim=v.xlim(), cursor_x=v.cursor_x, overlay=v.overlay, hidden=v.hidden, size_px=v.size_px)
    c.set_active_blocks(None)
    assert all(v.active for v in vs.values()) and vs["B1"].renders - r0["B1"] == 2 and vs["B1"].overlay is None     # B1 was active all along: nothing was pending, no extra draw
    with pytest.raises(L.LabRefusal):
        c.set_active_blocks({"B99"})


def test_bind_tabs_makes_only_the_selected_tabs_blocks_active_and_the_cost_of_an_edit_follows_the_tab():
    """ui-A0b-F02 residual: the shell needs a one-line tie between the visible scope and the figures that are painted (the cost of an edit must scale with the figures on screen)."""
    import ipywidgets as W
    c, vs = _views_wired()
    tabs = W.Tab(children=[W.HTML("a"), W.HTML("b")])
    obs = c.bind_tabs(tabs, [("B1",), ("B2", "B4")])
    assert tabs.selected_index == 0 and [v.active for v in vs.values()] == [True, False, False]
    assert [c.is_block_active(b) for b in ("B1", "B2", "B4")] == [True, False, False]
    r0 = {b: v.renders for b, v in vs.items()}
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    assert {b: v.renders - r0[b] for b, v in vs.items()} == {"B1": 2, "B2": 0, "B4": 0}      # the hidden scope costs no PNG at all
    tabs.selected_index = 1                                                                  # the user opens the second scope: pending figures are drawn now, with the new data
    assert [v.active for v in vs.values()] == [False, True, True]
    assert vs["B4"].renders - r0["B4"] == 1 and vs["B4"].spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9) and vs["B2"].overlay == "STALE" and not vs["B2"]._dirty
    tabs.selected_index = None                                                               # nothing selected: nothing active, nothing painted
    assert [v.active for v in vs.values()] == [False, False, False]
    tabs.unobserve(obs, names="selected_index")
    tabs.selected_index = 0
    assert [v.active for v in vs.values()] == [False, False, False]                          # unbound
    with pytest.raises(L.LabRefusal):
        c.bind_tabs(tabs, [("B99",)])
    with pytest.raises(L.LabRefusal):
        c.is_block_active("B99")
    c.set_active_blocks(None)
    assert all(c.is_block_active(b) for b in L.BLOCKS)


def test_a_view_attached_while_a_scope_is_hidden_starts_inactive():
    c, cm = _wired()
    c.set_active_blocks({"B1"})
    v = U.FigureView(name="hid", block="B4", controller=c, publish=False)
    assert v.active is False
    w = U.FigureView(name="vis", block="B1", controller=c, publish=False)
    assert w.active is True


# ---------------------------------------------------------------------------------------------------------------- lazy panels / scope_tabs (ui-A0b-F02 residual, round 3)
class _Panel:
    """A stand-in for a lab_view panel: it owns its plot and paints only from its render callback (what `register_block(..., lazy=True)` declares)."""

    def __init__(self):
        self.paints, self.f0 = 0, None

    def paint(self, res, state):
        self.paints += 1
        self.f0 = float(res["trace"].y[-1])


def _lazy_wired():
    c = make_ctrl(costs=COSTS)
    cm = {b: Counting(b) for b in ("B1", "B2", "B4")}
    ps = {b: _Panel() for b in cm}
    for b in cm:
        c.register_block(b, cm[b], ps[b].paint, lazy=True)
        c.block_bar(b)
    return c, cm, ps


def test_lazy_render_callbacks_run_at_every_compute_until_the_shell_declares_the_visible_scope():
    """Without a declaration every block is active: a lazy callback behaves exactly like an ordinary one (the default is unchanged)."""
    c, cm, ps = _lazy_wired()
    c.start()
    c.run("B2")
    assert [ps[b].paints for b in ("B1", "B2", "B4")] == [1, 1, 1]
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    assert ps["B1"].paints == 2 and ps["B4"].paints == 2 and ps["B2"].paints == 1       # B2 is a 'run' block: stale until Run
    assert all(s["deferred"] == 0 and not s["pending"] for s in c.render_stats().values())


def test_a_hidden_scope_paints_nothing_on_an_edit_and_its_one_draw_on_activation_carries_the_newest_data():
    import ipywidgets as W
    c, cm, ps = _lazy_wired()
    c.start()
    c.run("B2")
    tabs = W.Tab(children=[W.HTML("a"), W.HTML("b")])
    c.bind_tabs(tabs, [("B1",), ("B2", "B4")])
    p0 = {b: p.paints for b, p in ps.items()}
    old_f0 = ps["B4"].f0
    for f0 in (2.1, 2.2, 2.3):                                                       # three edits while the second scope is hidden
        c.make_control("generator.f0_hz").widget.value = f0
        c.debouncer.flush()
    assert ps["B1"].paints - p0["B1"] == 3                                           # the visible scope paints at every edit
    assert ps["B4"].paints == p0["B4"] and ps["B2"].paints == p0["B2"]               # the hidden scope: zero paints
    assert c.render_stats()["B4"]["deferred"] == 3 and c.render_stats()["B4"]["pending"] and not c.render_stats()["B1"]["pending"]
    assert ps["B4"].f0 == old_f0 and old_f0 != pytest.approx(2.3e9)                 # the panel still holds the OLD picture
    assert c.block_status("B4") == "CURRENT" and "B4" in c._deferred                  # data current in the model, picture not yet drawn
    tabs.selected_index = 1
    assert ps["B4"].paints - p0["B4"] == 1                                           # ONE draw, not three
    assert ps["B4"].f0 == pytest.approx(2.3e9) and not c.render_stats()["B4"]["pending"]
    assert ps["B2"].paints == p0["B2"]                                               # B2 is a 'run' block, stale after the edits: nothing current to draw, it keeps its STALE status
    assert c.block_status("B2") == "STALE"
    tabs.selected_index = 0                                                          # an edit with scope 2 hidden again defers again
    c.make_control("generator.f0_hz").widget.value = 2.4
    c.debouncer.flush()
    assert ps["B4"].paints - p0["B4"] == 1 and c.render_stats()["B4"]["pending"]


def test_the_figures_of_a_deferred_block_are_flagged_stale_not_current_and_paint_once_on_activation():
    """A hidden FigureView whose lazy draw is pending still holds the previous configuration: it must say STALE (never CURRENT) and the registry must not publish it as current."""
    import ipywidgets as W
    c = make_ctrl(costs=COSTS)
    views, cm = {}, {b: Counting(b) for b in ("B1", "B4")}
    for b in cm:
        views[b] = U.FigureView(name=f"lz_{b}", block=b, controller=c, publish=False)
        c.register_block(b, cm[b], lambda res, st, b=b: views[b].set_spec(_data_spec(res, b)), lazy=True)
        c.block_bar(b)
    c.start()
    tabs = W.Tab(children=[W.HTML("a"), W.HTML("b")])
    c.bind_tabs(tabs, [("B1",), ("B4",)])
    r0 = {b: v.renders for b, v in views.items()}
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    v4 = views["B4"]
    assert v4.overlay == "STALE" and v4.spec.lines()[0].trace.y[-1] != pytest.approx(2.2e9)      # old data, labelled obsolete
    assert v4.renders == r0["B4"]                                                                 # not a single PNG for the hidden figure
    assert views["B1"].overlay is None and views["B1"].spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9)
    tabs.selected_index = 1
    assert v4.overlay is None and v4.spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9) and not v4._dirty and v4.renders - r0["B4"] == 1
    assert v4.png == U.render_png(v4.spec, xlim=v4.xlim(), cursor_x=v4.cursor_x, overlay=None, hidden=v4.hidden, size_px=v4.size_px)


def test_a_block_with_a_non_lazy_callback_is_never_deferred_and_lazy_needs_a_callback():
    c = make_ctrl(costs=COSTS)
    seen = {"lazy": 0, "plain": 0}
    c.register_block("B1", Counting("B1"), lambda r, s: seen.__setitem__("lazy", seen["lazy"] + 1), lazy=True)
    c.register_block("B1", Counting("B1"), lambda r, s: seen.__setitem__("plain", seen["plain"] + 1))
    c.set_active_blocks({"B4"})
    c.start()
    assert seen == {"lazy": 1, "plain": 1} and c.render_stats()["B1"]["deferred"] == 0       # mixed: all callbacks run (the plain one cannot wait)
    with pytest.raises(L.LabRefusal) as ei:
        c.register_block("B2", Counting("B2"), lazy=True)
    assert ei.value.parameter == "lazy"


def test_scope_tabs_builds_the_shell_already_tied_to_the_visible_scope():
    import ipywidgets as W
    c, cm, ps = _lazy_wired()
    c.start()
    tabs = c.scope_tabs([("Scope 1", W.HTML("one"), ("B1",)), ("Scope 2", W.HTML("two"), ("B2", "B4"))])
    assert isinstance(tabs, W.Tab) and tabs.selected_index == 0 and [tabs.get_title(i) for i in (0, 1)] == ["Scope 1", "Scope 2"]
    assert [c.is_block_active(b) for b in ("B1", "B2", "B4")] == [True, False, False]
    p0 = ps["B4"].paints
    c.make_control("generator.f0_hz").widget.value = 2.2
    c.debouncer.flush()
    assert ps["B4"].paints == p0 and c.render_stats()["B4"]["pending"]
    tabs.selected_index = 1
    assert ps["B4"].paints == p0 + 1 and ps["B4"].f0 == pytest.approx(2.2e9)
    for bad in ([], [("t", W.HTML("x"))], [("", W.HTML("x"), ("B1",))], [("t", W.HTML("x"), ("B99",))]):
        with pytest.raises(L.LabRefusal):
            c.scope_tabs(bad)


def _nine_scope_app(lazy_shell: bool):
    """The assembled-laboratory shape (9 blocks, 3 scopes of 3 blocks, 3 FigureViews per block = 27 figures, 'auto' blocks) driven through scope_tabs, or with every figure active."""
    import ipywidgets as W
    c = make_ctrl(costs={b: ("auto", 0.05) for b in L.BLOCKS})
    views = {}
    for b in L.BLOCKS:
        c.block_bar(b)
        vs = [U.FigureView(name=f"n_{b}_{k}", block=b, controller=c, publish=False) for k in range(3)]
        views[b] = vs

        def paint(res, st, vs=vs, b=b):
            for k, v in enumerate(vs):
                v.set_spec(_data_spec(res, b))
        c.register_block(b, Counting(b), paint, lazy=True)
    c.start()
    groups = [("B1", "B2", "B3"), ("B4", "B5", "B6"), ("B7", "B8", "B9")]
    tabs = c.scope_tabs([(f"Scope {i + 1}", W.HTML(str(i)), g) for i, g in enumerate(groups)]) if lazy_shell else None
    return c, views, tabs, groups


def test_the_cost_of_an_edit_of_an_early_block_scales_with_the_scope_on_screen_not_with_the_laboratory():
    """Declared bound (DERIVED, deterministic): an edit that invalidates the 9 blocks costs, per ACTIVE figure, one STALE watermark paint at most and one data paint at most
    (FigureView: STALE PNG, then the final draw; RUNNING does not repaint) = 2 PNG renders; a figure of a hidden scope costs 0. 27 figures: <= 54 with every figure active,
    <= 18 with one scope (9 figures) shown. The wall-clock ratio is EMPIRICAL (same machine, same process)."""
    pngs, secs = {}, {}
    for lazy_shell in (False, True):
        c, views, tabs, groups = _nine_scope_app(lazy_shell)
        n_fig = sum(len(v) for v in views.values())
        assert n_fig == 27
        p0 = c.png_renders()
        t0 = time.perf_counter()
        c.make_control("generator.f0_hz").widget.value = 2.2
        c.debouncer.flush()
        secs[lazy_shell], pngs[lazy_shell] = time.perf_counter() - t0, c.png_renders() - p0
        for b, vs in views.items():
            shown = (not lazy_shell) or b in groups[0]
            for v in vs:
                assert (v.spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9)) == shown                 # visible figures hold the new data, hidden ones the old (labelled STALE)
                assert (v.overlay is None) == shown
        if lazy_shell:
            assert all(c.render_stats()[b]["pending"] for b in groups[1] + groups[2])
            assert all(v.renders == 1 for b in groups[1] + groups[2] for v in views[b])                   # the initial draw only: an edit cost them nothing
    assert pngs[False] <= 2 * 27 and pngs[True] <= 2 * 9
    assert pngs[False] >= 27 and pngs[True] >= 9                       # the bound is tight: every figure on screen did repaint
    assert secs[True] < 0.6 * secs[False], (secs, pngs)                # EMPIRICAL: 3x fewer PNG renders; 0.6 leaves a margin for the fixed (non-PNG) cost


def test_switching_scope_draws_each_pending_figure_once_with_the_newest_data():
    c, views, tabs, groups = _nine_scope_app(True)
    for f0 in (2.1, 2.2):
        c.make_control("generator.f0_hz").widget.value = f0
        c.debouncer.flush()
    r0 = {b: [v.renders for v in vs] for b, vs in views.items()}
    tabs.selected_index = 2
    for b in groups[2]:
        assert [v.renders - r for v, r in zip(views[b], r0[b])] == [1, 1, 1]                      # one PNG per figure, with the final data
        assert all(v.overlay is None and v.spec.lines()[0].trace.y[-1] == pytest.approx(2.2e9) for v in views[b])
    for b in groups[1]:
        assert [v.renders for v in views[b]] == r0[b]                                             # the scope that stays hidden costs nothing
