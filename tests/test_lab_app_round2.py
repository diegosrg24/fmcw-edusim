"""A2a FIX PASS, ROUND 2 - the findings that remained after the first correction, against the REAL nine scope panels (scaled educational scene, manual debouncer):

* sci-A2a-F03 / ui-A2a-R09 (same cause): in ISOLATED mode `lab_chain.ChainRunner` kept B2 computed on the USER's propagation under the key of the canonical B2 that B4 ... B9 read as their
  upstream (B2's compute reads propagation.delay_model, its hash does not), so the result of a block depended on the order of the requests. `lab_app.AppChainRunner` keys that cache
  by the propagation as well. Oracle: a FRESH `lab_chain.ChainRunner` per block (`.block(state, b)`: no earlier request can have touched its cache), compared bit for bit.
* ui-A2a-R04: slider rail ends that the laboratory itself refuses (the 15-digit rounding of 2 pi above the legal bound; conditional bounds). Oracle: the controller's own
  `row.to_state` + `lab_core.option_status`, and the set of rails that differ from lab_ui alone (found by build_lab/A2a/verify/r2_rails.py).
* ui-A2a-R08: a refused typed value is reported in the unit of the field. Oracle: the number typed, in the unit typed, and the bound converted by hand (SI bound / display scale).
* ui-A2a-R10: scope 7 with the IF chain disabled is CURRENT and says why it has no figure.
Equality of arrays is exact (deterministic chain). SYNTHETIC."""
import types

import numpy as np
import pytest

from test_lab_app_common import make_app, reset_app, plain
from fmcwsim import lab_app as A
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L


@pytest.fixture(scope="module")
def app():
    return make_app()


@pytest.fixture()
def a(app):
    reset_app(app)
    return app


def fresh_block(state, b):
    """The INDEPENDENT oracle: a runner nobody has used before, asked for ONE block (isolated mode: that block on the canonical standard upstream)."""
    return C.ChainRunner().block(state, b, explicit=True)


def same_arrays(x, y) -> bool:
    return x.status == y.status and set(x.arrays) == set(y.arrays) and all(np.array_equal(x.arrays[k], y.arrays[k], equal_nan=True) for k in x.arrays)


def isolated(**fields):
    return L.set_fields(L.default_state("scaled_educational").with_mode("isolated"), fields)


# ---------------------------------------------------------------------------------------------------------------- F03 / R09: the runner
PROP_CASES = {"first_order": {"propagation.delay_model": "first_order"}, "stop_and_hop": {"propagation.delay_model": "stop_and_hop"}}


@pytest.mark.parametrize("case", sorted(PROP_CASES))
def test_the_isolated_result_of_a_block_does_not_depend_on_the_order_of_the_requests(case):
    st = isolated(**PROP_CASES[case])
    oracle = {b: fresh_block(st, b) for b in L.BLOCKS}
    assert oracle["B3"].status == "REFUSED" and oracle["B2"].status == "EVALUATED" and oracle["B4"].status == "EVALUATED"      # VAL fix sci-VAL-02: the engine refuses the delay model in B3 only (B2 never reads it); B4 is studied on the canonical B3
    orders = {"B1..B9 in order": ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"), "B2 first": ("B2", "B4", "B9"), "B4 first": ("B4", "B2", "B5"),
              "reverse": ("B9", "B8", "B7", "B6", "B5", "B4", "B3", "B2", "B1")}
    for label, order in orders.items():
        r = A.AppChainRunner()
        for b in order:
            got = r.block(st, b, explicit=True)
            assert same_arrays(got, oracle[b]), (case, label, b, got.status, oracle[b].status)
    run = A.AppChainRunner().run(st, "B9", explicit=True, with_truth=False)                          # the one-call form (what a notebook cell calls)
    for b in L.BLOCKS:
        assert same_arrays(run.blocks[b], oracle[b]), (case, b)


def test_a_propagation_the_engine_accepts_gives_the_same_results_as_the_plain_runner():
    st = isolated(**{"propagation.c_mps": 2.99e8})
    for b in ("B2", "B4", "B8"):
        assert same_arrays(A.AppChainRunner().block(st, b, explicit=True), fresh_block(st, b)), b


def test_the_cache_key_reads_the_propagation_and_nothing_else_changes_for_the_canonical_one():
    st = isolated()
    odd = L.set_field(st, "propagation.delay_model", "first_order")
    c = A.PropagationKeyedCache(max_per_block=2)
    out = fresh_block(st, "B2")
    c.put("B2", st, out)
    assert c.get("B2", st).result is out and c.get("B2", odd) is None                                    # same block hash, other propagation: no hit
    assert L.block_hash(st, "B2") == L.block_hash(odd, "B2")                                            # the cause: the hash of B2 does not read the propagation
    assert c.status("B2", st) == "current" and c.status("B2", odd) == "stale" and c.stale_blocks(odd) == ("B2",)
    c.put("B2", odd, out)
    assert c.get("B2", st) is not None and c.get("B2", odd) is not None                                   # both configurations fit (2 per block)
    with pytest.raises(L.LabRefusal) as e:
        c.put("B0", st, out)
    assert e.value.parameter == "block"


def test_the_app_runs_on_the_safe_runner_and_its_isolated_results_equal_the_independent_per_block_runs(a):
    assert isinstance(a.runner, A.AppChainRunner) and isinstance(a.runner._iso, A.PropagationKeyedCache)
    a.store.set("mode", "isolated")
    a.settle()
    a.store.set("propagation.delay_model", "first_order")
    a.settle()
    a.ctrl.run()
    a.settle()
    for edit in (None, "range"):
        if edit:
            t = a.store.state.targets.targets[0]
            a.store.set(f"targets[{t.id}].range_m", t.range_m * 1.1)
            a.settle()
            a.ctrl.run()
            a.settle()
        st = a.store.state
        assert st.mode == "isolated" and st.propagation.delay_model == "first_order"
        assert [a.ctrl.block_status(b) for b in L.BLOCKS] == ["CURRENT", "CURRENT", "REFUSED"] + ["CURRENT"] * 6      # VAL fix sci-VAL-02: B3 (propagation) owns the refusal, B2 does not read the delay model
        for b in ("B1", "B2", "B4", "B5", "B6", "B7", "B8", "B9"):
            assert same_arrays(a.ctrl.result(b), fresh_block(st, b)), (edit, b)
        assert fresh_block(st, "B3").status == "REFUSED" and fresh_block(st, "B2").status == "EVALUATED"      # the engine's own answers: the block the app shows REFUSED, and the transmitter
        assert a.ctrl.result("B3") is None and a.ctrl.result("B2") is not None


# ---------------------------------------------------------------------------------------------------------------- R04: slider rails
ZERO_ECHO = ("targets[t1].reflection_mag", "targets[t1].rcs_m2", "rx.pol_factor")            # VAL fix ui-VAL-F01: an echo amplitude of exactly 0 is refused by name, so the left rail end (0) of these three sliders is repaired inward
REPAIRED = {"generator.chirp_s", "mixer.lo_phase_rad", "rx.phase_stage_rad", "targets[t1].osc_frequency_hz", "targets[t1].range_m", "targets[t1].reflection_phase_rad"} | set(ZERO_ECHO)


def rail_ends(app):
    out = {}
    for path, row in app.ctrl.rows.items():
        if row.kind_widget in ("slider", "logslider"):
            for end in ("min", "max"):
                v = getattr(row.widget, end)
                out[(path, end)] = (10.0 ** v if row.kind_widget == "logslider" else v)
    return out


def refused_ends(app):
    bad = []
    for (path, end), d in rail_ends(app).items():
        row = app.ctrl.rows[path]
        v = row.to_state(d)
        if not (A.legal_value(row.spec, v) and L.option_status(app.store.state, path, v)[0] != "REFUSED"):
            bad.append((path, end))
    return bad


def test_every_slider_rail_end_of_the_laboratory_is_a_value_it_accepts(app):
    reset_app(app)
    assert len(rail_ends(app)) >= 70                                                                     # 74 on this build: the whole laboratory, not a sample
    assert refused_ends(app) == []


def test_only_the_rails_that_lab_ui_alone_got_wrong_are_changed_and_by_the_least_that_makes_them_legal():
    orig = A.repair_rail
    A.repair_rail = lambda ctrl, row: ()
    try:
        raw = make_app(start=False)                                                                      # lab_ui alone
    finally:
        A.repair_rail = orig
    fixed = make_app(start=False)
    r0, r1 = rail_ends(raw), rail_ends(fixed)
    assert set(r0) == set(r1)
    changed = {k for k in r0 if r0[k] != r1[k]}
    assert {p for p, _ in changed} == REPAIRED                                                           # the sweep r2_rails.py found exactly these controls; no legal rail was touched
    assert {(p, e) for p, e in refused_ends(raw)} == changed                                             # every changed end was one the laboratory refused, and only those
    two_pi = 2.0 * np.pi
    for p in ("mixer.lo_phase_rad", "rx.phase_stage_rad", "targets[t1].reflection_phase_rad"):
        lo, hi = r1[(p, "min")], r1[(p, "max")]
        # derived: the 15-significant-digit grid near 2 pi has spacing 1e-14, so the nearest accepted rail end is within 2e-14 of the bound
        assert -two_pi - 2e-14 <= lo <= -two_pi + 2e-14 and two_pi - 2e-14 <= hi <= two_pi + 2e-14 and lo >= -two_pi and hi <= two_pi
    # the conditional rails: R(t) >= 0 needs range >= amplitude (0.03 m); an oscillation needs f_m > 0; the chirp must fit the kept window (T_rep >= 10 ms)
    s = fixed.store.state
    assert r1[("targets[t1].range_m", "min")] >= s.targets.by_id("t1").osc_amplitude_m and r1[("targets[t1].osc_frequency_hz", "min")] > 0.0
    assert r1[("generator.chirp_s", "min")] > r0[("generator.chirp_s", "min")] and r1[("generator.chirp_s", "max")] == r0[("generator.chirp_s", "max")]       # only the refused end moved
    for p in ZERO_ECHO:        # the refused end is the left one (0), moved to the first legal slider step (at most 1 % of the span: 0.01, 0.1, 0.01 here); the right end is untouched
        assert r0[(p, "min")] == 0.0 and 0.0 < r1[(p, "min")] <= 0.01 * r1[(p, "max")] * (1.0 + 1e-9) and r1[(p, "max")] == r0[(p, "max")], p


def test_dragging_a_repaired_slider_to_its_end_is_accepted_and_no_error_is_shown(a):
    for path in ("rx.phase_stage_rad", "mixer.lo_phase_rad", "targets[t1].range_m", "targets[t1].osc_frequency_hz", "generator.chirp_s"):
        for end in ("min", "max"):
            row = a.ctrl.rows[path]
            before = L.get_field(a.store.state, path)
            row.widget.value = getattr(row.widget, end)
            assert row.error == "", (path, end, row.error)
            now = L.get_field(a.store.state, path)
            assert abs(now - row.to_state(getattr(row.widget, end))) <= 1e-12 * max(1.0, abs(now)), (path, end)
            a.settle()
            row.widget.value = row.to_widget(before)
            a.settle()


def test_legal_value_follows_the_bounds_open_or_closed():
    def spec(**kw):
        return types.SimpleNamespace(**{"lo": 0.0, "hi": 2.0, "lo_open": False, "hi_open": False, **kw})
    s = spec()
    assert [A.legal_value(s, v) for v in (-1e-12, 0.0, 1.0, 2.0, 2.0 + 1e-12)] == [False, True, True, True, False]
    s = spec(lo_open=True)
    assert [A.legal_value(s, v) for v in (-1.0, 0.0, 1e-300, 2.0)] == [False, False, True, True]          # an OPEN end is not a legal value
    s = spec(hi_open=True)
    assert [A.legal_value(s, v) for v in (0.0, 1.999999, 2.0, 3.0)] == [True, True, False, False]
    assert A.legal_value(spec(lo=None, hi=None), -1e300) and A.legal_value(spec(lo=None), -5.0) and not A.legal_value(spec(hi=None), -5.0)


def test_repair_rail_moves_only_an_illegal_end_inward_and_leaves_everything_else(a):
    ctrl = a.ctrl
    row = ctrl.rows["rx.phase_stage_rad"]
    w = row.widget
    legal_min, legal_max = w.min, w.max
    assert A.repair_rail(ctrl, row) == ()                                                                # already legal: untouched
    assert (w.min, w.max) == (legal_min, legal_max)
    w.max = 6.283185307179586                                                                            # the exact bound: the controller's 15-digit conversion makes it 6.28318530717959
    assert row.to_state(w.max) > 6.283185307179586
    assert A.repair_rail(ctrl, row) == ("max",) and w.max < 6.283185307179586 and w.max > 6.28318530717957 and w.min == legal_min
    assert row.to_state(w.max) <= 6.283185307179586
    other = ctrl.rows["generator.f0_hz"] if "generator.f0_hz" in ctrl.rows else next(r for r in ctrl.rows.values() if r.kind_widget == "float")
    assert A.repair_rail(ctrl, other) == ()                                                              # not a slider
    assert A.repair_rail(ctrl, ctrl.rows["rx.phase_stage_rad"]) == ()


# ---------------------------------------------------------------------------------------------------------------- R08: refusals in the unit of the field
def test_a_refused_typed_value_is_reported_in_the_unit_of_the_field(a):
    row = a.ctrl.rows["generator.idle_s"]
    before = a.store.state
    assert row.spec.display_unit == "ms" and row.spec.scale == pytest.approx(1e-3)
    row.widget.value = -5.0                                                                              # typed: -5 ms
    assert row.error == "generator.idle_s: must be >= 0 ms, got -5 ms"
    assert "must be &gt;= 0 ms, got -5 ms" in row.chip.value and "-0.005" not in row.chip.value
    assert a.store.state == before                                                                       # refused: the state is untouched
    row = a.ctrl.rows["dsp.declared_range_m"]
    assert row.spec.display_unit == "mm"
    row.widget.value = -3.0
    assert row.error == "dsp.declared_range_m: must be >= 0 mm, got -3 mm"
    assert row.spec.hi == 1.0e7                                                                          # the bound is 1e7 m = 1e10 mm
    row.widget.value = 2.5e10                                                                            # typed: 2.5e10 mm
    assert row.error == "dsp.declared_range_m: must be <= 1e+10 mm, got 2.5e+10 mm"
    assert a.store.state == before


def _fake_row(**kw):
    spec = types.SimpleNamespace(kind="float", scale=1e-3, display_unit="ms", path="x.t_s", lo=0.0, hi=2.0, lo_open=False, hi_open=False)
    for k, v in kw.items():
        setattr(spec, k, v)
    return types.SimpleNamespace(spec=spec, state_value=lambda v=kw.get("value"): v)


def test_display_refusal_covers_open_bounds_other_messages_and_si_fields():
    msg = "raw engine text"
    for value, expect in ((-0.005, "x.t_s: must be > 0 ms, got -5 ms"), (0.0, "x.t_s: must be > 0 ms, got 0 ms")):
        assert A.display_refusal(_fake_row(lo_open=True, value=value), msg) == expect
    assert A.display_refusal(_fake_row(hi_open=True, value=2.0), msg) == "x.t_s: must be < 2000 ms, got 2000 ms"
    assert A.display_refusal(_fake_row(value=3.0), msg) == "x.t_s: must be <= 2000 ms, got 3000 ms"
    assert A.display_refusal(_fake_row(value=1.0), msg) == msg                                           # inside the bounds: another refusal (cross-field, engine): unchanged
    assert A.display_refusal(_fake_row(scale=1.0, display_unit="s", value=-1.0), msg) == msg            # display unit = SI unit: the message was already right
    assert A.display_refusal(_fake_row(kind="int", value=-1.0), msg) == msg
    assert A.display_refusal(_fake_row(value=float("nan")), msg) == msg
    bad = types.SimpleNamespace(spec=_fake_row(value=1.0).spec, state_value=lambda: (_ for _ in ()).throw(ValueError("not a number")))
    assert A.display_refusal(bad, msg) == msg


# ---------------------------------------------------------------------------------------------------------------- R10: scope 7 with the IF chain disabled
def test_scope_7_with_the_if_chain_disabled_says_so_instead_of_claiming_it_is_pending(a):
    p = a.panels["B7"]
    assert not a.store.state.if_chain.enabled and a.ctrl.block_status("B7") == "CURRENT"
    txt = plain(p.block_message())
    assert "IF chain is DISABLED" in txt and "applies no filter" in txt and "until it is computed" not in txt and txt.startswith("CURRENT")
    a.store.set("mixer.lo_phase_rad", 0.4)                                                                # an upstream edit, not settled yet: B7 is pending although its IF chain is still disabled
    assert not a.store.state.if_chain.enabled and a.ctrl.block_status("B7") == "STALE"
    txt = plain(p.block_message())
    assert "DISABLED" not in txt and "until it is computed for the current configuration" in txt          # a pending block is not called a pass-through
    a.settle()
    assert a.ctrl.block_status("B7") == "CURRENT" and "IF chain is DISABLED" in plain(p.block_message())
    a.store.set_many({"if_chain.enabled": True, "if_chain.output_tolerance_v": 50.0})
    a.settle()
    assert a.ctrl.block_status("B7") == "STALE"
    txt = plain(p.block_message())
    assert "DISABLED" not in txt and "until it is computed for the current configuration" in txt       # a real pending block keeps the original sentence
