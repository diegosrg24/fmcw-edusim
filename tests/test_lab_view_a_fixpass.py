"""A1a fix pass - the view-layer findings of the UI review of scopes 1-3, each reproduced on the real panels and the real shared runner (in-process, manual debouncer):

ui-F1 (BLOCKER) / ui-F2 (MAJOR): the dependency graph of lab_core misses couplings of B1 / B2 / B3 (finding G1 of A1a_compute); the SHARED runner cache, which scopes 4-9 consume, handed back an
obsolete B3 (target azimuth under a transmit pattern) or B2 (delay model, clutter, c, enabled targets) as CURRENT. The oracle is a FRESH ChainRunner (empty cache) at the identical state.
ui-F3: a target that reaches the radar is a normal refusal, not an error of the validity table. ui-F4: the scaled scene's stepped-frequency plan. ui-F5: the measured update time. ui-F6: the
width of a choice control. ped-F5: the SNAPSHOT banner. Tolerances: bitwise equality of arrays computed by the same engine call. SYNTHETIC."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_lab_view_a_common import CA, C, L, U, V, World, plain  # noqa: E402


def same_arrays(a, b):
    """{name: why} of the arrays of two BlockOut that differ (shape, bit pattern, NaN positions); {} when identical."""
    out = {}
    for k in set(a.arrays) | set(b.arrays):
        if k not in a.arrays or k not in b.arrays:
            out[k] = "missing in one"
            continue
        x, y = np.asarray(a.arrays[k]), np.asarray(b.arrays[k])
        if x.shape != y.shape:
            out[k] = f"shape {x.shape} vs {y.shape}"
        elif not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
            out[k] = "values differ"
    return out


def agree_with_fresh(runner, state, upto="B4"):
    """The blocks B1 .. upto of a CACHED runner against a fresh runner at the same state: {block: (status pair, differing arrays)} for every block that disagrees."""
    cached = runner.run(state, upto, explicit=True, with_truth=False)
    fresh = C.ChainRunner().run(state, upto, explicit=True, with_truth=False)
    bad = {}
    for b in cached.blocks:
        d = same_arrays(cached.blocks[b], fresh.blocks[b])
        if d or cached.blocks[b].status != fresh.blocks[b].status:
            bad[b] = ((cached.blocks[b].status, fresh.blocks[b].status), d)
    return bad


# ============================================================================================================== the coupling key and the cache guard
def test_coupling_key_reads_exactly_what_lab_core_misses():
    base = L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")])
    key = CA.coupling_key
    assert key("B4", base) == "" and key("B9", base) == ""                                       # no coupling declared beyond B3
    moves = {"B1": {"propagation.c_mps": 2.0e8},
             "B2": {"propagation.c_mps": 2.0e8, "targets[t1].enabled": False},
             "B3": {"targets[t1].azimuth_deg": 30.0, "targets[t1].elevation_deg": 5.0}}
    for b, items in moves.items():
        for path, v in items.items():
            assert key(b, L.set_field(base, path, v)) != key(b, base), (b, path)
    # VAL fix sci-VAL-02: B2 does not read the delay model or the clutter request (the engine refusal of the delay model belongs to B3), so its key does not move with them; B3 and later
    # blocks never had a key for them
    for p, v in (("propagation.delay_model", "first_order"), ("propagation.clutter", "requested")):
        assert all(key(b, L.set_field(base, p, v)) == key(b, base) for b in CA.GUARDED_BLOCKS), p
    for path, v in {"tx.gain_db": 20.0, "generator.bandwidth_hz": 4.0e8, "targets[t1].range_m": 2.0, "tx.a_in_v": 0.5}.items():
        s = L.set_field(base, path, v)
        assert all(key(b, s) == key(b, base) for b in CA.GUARDED_BLOCKS), path               # unrelated to the couplings: the key does not move
    no_pat = L.default_state("lab_class_example")
    s = L.set_field(no_pat, "targets[t1].azimuth_deg", 30.0)
    assert key("B3", s) == key("B3", no_pat) == "" and key("B2", s) == key("B2", no_pat)      # the directions matter only under a pattern (the B3 amplitudes carry f_t)
    assert key("B2", L.set_field(base, "targets[t1].azimuth_deg", 30.0)) == key("B2", base)   # B2 reads them through lab_core's own hash (tx.pattern in use), not through the key


def test_guard_cache_serves_an_entry_only_under_the_key_it_was_stored_under():
    base = L.default_state("lab_class_example")
    pat = L.set_fields(base, [("tx.pattern", "rectangular_aperture")])
    a, b = L.set_field(pat, "targets[t1].azimuth_deg", 0.0), L.set_field(pat, "targets[t1].azimuth_deg", 40.0)
    # VAL2 fix sci-VAL2-01: the premise of the original finding (lab_core's hash does not tell the two apart) is GONE: B3 now hashes the target angles under a TX pattern, so the guard is
    # defense in depth (the key and the hash agree); the guard's own semantics are kept and tested below
    assert L.block_hash(a, "B3") != L.block_hash(b, "B3")
    cache = V.guard_cache(L.ResultCache())
    assert V.guard_cache(cache) is cache                                                           # idempotent: no double wrapping
    cache.put("B3", a, "result-a")
    assert cache.get("B3", a).result == "result-a" and cache.status("B3", a) == "current"
    assert cache.get("B3", b) is None and cache.status("B3", b) == "stale" and "B3" in cache.stale_blocks(b)     # another hash AND another key: a MISS, never CURRENT
    cache.put("B3", b, "result-b")
    assert cache.get("B3", b).result == "result-b" and cache.get("B3", a).result == "result-a"   # two hashes: both configurations are kept (returning to the former one is a hit)
    cache.put("B4", a, "result-4")                                                                  # a block with no coupling is untouched (B4's own hash reads the angles under a pattern: lab_core is exact there)
    assert cache.get("B4", a).result == "result-4" and L.block_hash(a, "B4") != L.block_hash(b, "B4") and cache.get("B4", b) is None
    early = L.ResultCache()
    early.put("B3", a, "stored before the guard")
    V.guard_cache(early)
    assert early.get("B3", a) is None                                                               # unknown provenance is never served as current
    assert V.guard_cache(None) is None


# ============================================================================================================== ui-F1 / ui-F2 on the real panels and the shared runner
@pytest.fixture(scope="module")
def lab_world():
    w = World(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]), lazy=True)
    yield w
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values())


def test_a_target_azimuth_under_a_pattern_no_longer_leaves_an_obsolete_b3_for_the_later_scopes(lab_world):
    """ui-F1 (BLOCKER): scope 3 computes B3 on the shared runner; the azimuth edit used to leave that entry CURRENT, so the scope-4 consumer (B4 echo amplitudes) kept the OLD angle's value."""
    w = lab_world
    w.panels["B3"].run()
    w.settle()
    w.runner.run(w.state, "B4", explicit=True, blocks=("B4",), with_truth=False)
    assert w.ctrl.block_status("B3") == "CURRENT"
    amp = {}
    for az in (30.0, -60.0, 0.0):
        w.ctrl.rows["targets[t1].azimuth_deg"].widget.value = az
        w.settle()
        b4 = w.runner.run(w.state, "B4", explicit=True, blocks=("B4",), with_truth=False).blocks["B4"]      # what scope 4 asks for
        fr = C.ChainRunner().run(w.state, "B4", explicit=True, blocks=("B4",), with_truth=False).blocks["B4"]
        amp[az] = float(np.asarray(b4.arrays["echo_amplitudes"]).ravel()[0])
        assert np.array_equal(b4.arrays["echo_amplitudes"], fr.arrays["echo_amplitudes"]), az             # bitwise the fresh value
        assert b4.state_hash == L.block_hash(w.state, "B4")
        assert agree_with_fresh(w.runner, w.state) == {}, az
        if az != 0.0:
            assert w.ctrl.block_status("B3") == "STALE"                                                 # B3 is obsolete and says so (the badge was CURRENT)
    assert amp[30.0] != amp[0.0] and amp[-60.0] != amp[0.0]                                             # the amplitude really follows the direction (pattern factor), 0.0104 / 0.0089 / 0.0418 in the example
    assert amp[0.0] > amp[30.0] > amp[-60.0] > 0.0
    w.ctrl.rows["targets[t1].azimuth_deg"].widget.value = 0.0
    w.settle()


@pytest.mark.parametrize("edits", [[("propagation.delay_model", "first_order")], [("propagation.delay_model", "stop_and_hop")], [("propagation.clutter", "requested")],
                                   [("propagation.c_mps", 2.0e8)], [("targets[t1].enabled", False)]], ids=["first_order", "stop_and_hop", "clutter", "c", "disabled"])
def test_the_shared_runner_never_serves_an_obsolete_b1_b2_b3_after_a_coupling_edit(edits):
    """ui-F2 (MAJOR): delay model, clutter, c and the enabled targets are not in lab_core's B2 hash: the runner that scopes 4-9 use returned a cached B2 EVALUATED where a fresh run is REFUSED,
    per-target arrays of a disabled target, ... Here every one of them agrees with a fresh runner after the edit (arrays, statuses), on the cache the panels guard."""
    w = World(state=L.set_fields(L.default_state("lab_class_example"), [("tx.pattern", "rectangular_aperture")]), lazy=True)
    st0 = w.state
    w.runner.run(st0, "B4", explicit=True, with_truth=False)                                       # warm the shared runner at the base state
    for path, v in edits:
        w.store.set(path, v)
    w.settle()
    assert agree_with_fresh(w.runner, w.state) == {}
    w.store.replace(st0)                                                                             # and back: the earlier entry (stored under the old key) is served again, correctly
    w.settle()
    assert agree_with_fresh(w.runner, w.state) == {}


def test_a_refused_scene_is_refused_by_name_for_the_later_scopes_too():
    w = World(state=L.default_state("lab_class_example"), lazy=True)
    w.runner.run(w.state, "B4", explicit=True, with_truth=False)
    w.store.set("propagation.delay_model", "first_order")
    w.settle()
    run = w.runner.run(w.state, "B4", explicit=True, with_truth=False)
    # VAL fix sci-VAL-02: the delay model belongs to the PROPAGATION block; the transmitter (B2) never reads it and stays EVALUATED, B3 owns the engine's refusal
    assert run.blocks["B2"].status == "EVALUATED"
    assert run.blocks["B3"].status == "REFUSED" and any(r.parameter == "delay_model" for r in run.blocks["B3"].reasons)
    assert run.blocks["B4"].status == "NOT_EVALUATED"
    assert w.ctrl.block_status("B3") == "REFUSED"                                                    # the badge is the engine's verdict, not a cached EVALUATED


# ============================================================================================================== ui-F3: a target that reaches the radar
def test_a_target_that_reaches_the_radar_is_a_named_condition_not_an_error():
    w = World("scaled_educational", lazy=True)
    p3 = w.panels["B3"]
    for path, v in (("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", -1.0)):          # 0.9 m at -1 m/s over a record of seconds: R < 0
        w.store.set(path, v)                                                                            # C2a: scope 4's controls (read-only linked rows in scope 3): set the fields themselves
    w.settle()
    cond = {c.key: c for c in p3.validity()}
    assert cond["range_positive"].status == "NOT_SATISFIED" and cond["range_positive"].value < 0.0
    assert p3.errors == [] and "ERROR" not in plain(p3.validity_widget.value) and "Stage8Refusal" not in plain(p3.validity_widget.value)
    assert "range_positive" in plain(p3.validity_widget.value) or "Positive range" in plain(p3.validity_widget.value)
    assert any(pp.status_name == "REFUSED" for pp in p3.plots.values())                              # the plots say REFUSED, with the engine's parameter
    d = p3.derived()
    assert d["tau_min"].value is None and d["tau_min"].status in ("NOT_EVALUATED", "REFUSED")        # no number is invented
    w.store.set("targets[t1].velocity_mps", 0.1)
    w.settle()
    assert p3.errors == [] and {c.key: c for c in p3.validity()}["range_positive"].status == "SATISFIED"       # valid again: nothing of the earlier configuration lingers


def test_scope_errors_describe_the_displayed_configuration_only():
    w = World("scaled_educational", lazy=True)
    p = w.panels["B1"]
    p.errors.append(("validity", "left over from an earlier configuration"))
    w.ctrl.rows["generator.bandwidth_hz"].widget.value = w.ctrl.rows["generator.bandwidth_hz"].to_widget(3000.0)
    w.settle()
    assert p.errors == []


# ============================================================================================================== ui-F4: the scaled stepped-frequency plan
def test_switching_the_scaled_scene_to_sfcw_applies_the_scaled_plan_and_says_so():
    w = World("scaled_educational", lazy=True)
    p1 = w.panels["B1"]
    plan = CA.suggest_sfcw_plan(w.state)
    assert plan == {"generator.sfcw_n_steps": 8, "generator.sfcw_step_hz": 500.0, "generator.sfcw_t_step_s": 4.0e-3}       # N = 8, df = B / N = 4000 / 8, dwell 4 ms: the verified scaled reference scenarios
    lab = L.default_state("lab_class_example").generator
    assert w.state.generator.sfcw_step_hz == lab.sfcw_step_hz == 5.05e6                              # the premise: the scaled scene starts from the laboratory-class plan
    w.ctrl.rows["generator.kind"].widget.value = "sfcw"
    w.settle()
    g = w.state.generator
    assert g.kind == "sfcw" and (g.sfcw_n_steps, g.sfcw_step_hz, g.sfcw_t_step_s) == (8, 500.0, 4.0e-3)
    assert "scaled SFCW plan applied" in plain(p1.fit_message.value) and "500" in plain(p1.fit_message.value)
    d = p1.derived()
    c = w.state.propagation.c_mps
    assert d["span"].value == pytest.approx(7 * 500.0)                                                # (N - 1) df, the engine's definition (NOT the synthetic bandwidth)
    assert d["range_resolution"].value == pytest.approx(c / (2.0 * 8 * 500.0), rel=1e-12)           # c / (2 N df) = 0.25 m for a 4 kHz synthetic bandwidth
    assert d["unambiguous_range"].value == pytest.approx(c / (2.0 * 500.0), rel=1e-12) and 0.9 < d["unambiguous_range"].value     # the 0.9 m target is inside the unambiguous range
    assert w.ctrl.block_status("B1") == "CURRENT"


def test_the_scaled_sfcw_plan_never_overrides_what_the_user_set_and_the_lab_scene_keeps_its_plan():
    w = World("scaled_educational", lazy=True)
    w.ctrl.rows["generator.kind"].widget.value = "cw"
    w.settle()
    w.ctrl.rows["generator.kind"].widget.value = "sfcw"                                              # first switch of this scene applies the plan
    w.settle()
    w.ctrl.rows["generator.kind"].widget.value = "sawtooth"
    w.ctrl.rows["generator.sfcw_step_hz"].widget.value = w.ctrl.rows["generator.sfcw_step_hz"].to_widget(321.0)
    w.settle()
    w.ctrl.rows["generator.kind"].widget.value = "sfcw"
    w.settle()
    assert w.state.generator.sfcw_step_hz == 321.0 and w.state.generator.sfcw_n_steps == 8           # a step the user changed is never touched (the plan is only for the untouched lab-class values)
    lab = World(state=L.default_state("lab_class_example"), lazy=True, start=False)
    lab.ctrl.rows["generator.kind"].widget.value = "sfcw"
    assert (lab.state.generator.sfcw_n_steps, lab.state.generator.sfcw_step_hz, lab.state.generator.sfcw_t_step_s) == (100, 5.05e6, 0.5e-3)
    assert CA.suggest_sfcw_plan(lab.state) == {}


# ============================================================================================================== ui-F5, ui-F6
def test_the_measured_update_time_is_reported_next_to_the_compute_estimate():
    w = World("scaled_educational", lazy=True)
    p = w.panels["B1"]
    assert p.last_update_s is None or p.last_update_s >= 0.0
    w.ctrl.rows["generator.bandwidth_hz"].widget.value = w.ctrl.rows["generator.bandwidth_hz"].to_widget(3000.0)
    w.settle()
    assert isinstance(p.last_update_s, float) and 0.0 < p.last_update_s < 60.0
    txt = plain(p.status_html.value)
    assert "last edit to up-to-date tables" in txt and "MEASURED" in txt and "compute only" in txt and f"{p.last_update_s:.2f} s" in txt


def test_a_choice_control_is_as_wide_as_its_longest_annotated_label():
    w = World("scaled_educational", lazy=True)
    row = w.panels["B3"].rows["propagation.delay_model"]
    longest = max(len(c) for c in row.spec.choices) + len("  [NOT_EVALUATED]")
    px = int(row.widget.layout.width.rstrip("px"))
    assert px - V.LABEL_PX >= 8 * longest and px - V.LABEL_PX >= 150                                  # the select box (the width minus the description column) holds 'first_order  [REFUSED]' (23 characters) at 8 px a character, no 'first_orde'
    for lab in ("first_order  [REFUSED]", "stop_and_hop  [REFUSED]"):
        assert len(lab) * 8 <= px - V.LABEL_PX, lab


# ============================================================================================================== ped-F5: the SNAPSHOT banner
def test_snapshot_banner_says_the_window_is_not_the_band_and_what_to_do():
    w = World("scaled_educational", lazy=True)                                                       # default view: 4096 samples at 2 GHz = 2 us of a 12.25 ms repetition
    p1 = w.panels["B1"]
    b = plain(p1.banner.value)
    assert "SNAPSHOT" in b and "NOT the band" in b and "Fit the view window to the scene" in b
    assert p1.snapshot_html() != ""
    p1.fit_view()
    w.settle()
    assert "SNAPSHOT" not in plain(p1.banner.value) and p1.snapshot_html() == ""                     # whole repetitions: nothing to warn about
    lab = World(state=L.default_state("lab_class_example"), lazy=True)
    bl = plain(lab.panels["B1"].banner.value)
    assert "SNAPSHOT" in bl and "cannot be shown" in bl and "scaled educational scene" in bl and "Press" not in bl.split("SNAPSHOT")[1]      # no whole-repetition view exists at 2 GHz: no false promise
    assert "cover" not in bl
