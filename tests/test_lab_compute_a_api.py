"""A1a_compute -- the public API of fmcwsim/lab_compute_a.py: the registry and the options, the controls (every one a REAL LabState field that moves something), statuses (stale,
refused, not evaluated), results in every accepted form, consistency between the three scopes and with the A1a_text tables, the figure the view renders, the decimation helper, the
declared cost class, and the 'no physics outside fmcwsim' source guard. SYNTHETIC."""
import dataclasses
import io
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pytest

import test_lab_compute_a_common as K
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_a as A
from fmcwsim import lab_core as L
from fmcwsim import lab_text_a as TXT
from fmcwsim import lab_ui as U

SCOPES = A.SCOPES
ROOT = Path(__file__).resolve().parents[1]


def sets(state, items):
    return L.set_fields(state, dict(items))


def series_fp(plot):
    """A fingerprint of the SERIES of a plot only (the curves the learner sees)."""
    import hashlib
    h = hashlib.sha256(plot.status.encode())
    for s in plot.series:
        h.update(s.name.encode() + np.ascontiguousarray(s.x).tobytes() + np.ascontiguousarray(s.y).tobytes())
    return h.hexdigest()


# ============================================================================== registry and options
def test_registry_matches_the_text_tables():
    assert dict(A.PLOT_IDS) == {k: tuple(v) for k, v in TXT.PLOT_IDS.items()}
    assert A.SCOPES == TXT.SCOPE_IDS and dict(A.SCOPE_BLOCK) == dict(TXT.SCOPE_BLOCKS)
    assert tuple(A.PLOTS) == tuple(p for sid in SCOPES for p in A.PLOT_IDS[sid]) and len(A.PLOTS) == 9
    for pid, spec in A.PLOTS.items():
        assert spec.plot_id == pid and spec.cost_class == "auto" and spec.block == A.SCOPE_BLOCK[spec.scope_id] and callable(spec.builder)
        assert TXT.plot_text(pid).plot_id == pid                                                    # every plot has its seven-item explanation
    for sid in SCOPES:
        assert {d.key for d in TXT.DERIVED[sid]} <= set(A.DERIVED_KEYS[sid])


def test_unknown_plot_scope_and_results_are_refused():
    with pytest.raises(L.LabRefusal) as e:
        A.plot_data("b9.nothing", K.lab())
    assert e.value.parameter == "plot_id"
    with pytest.raises(L.LabRefusal) as e:
        A.scope_plots("scope9", K.lab())
    assert e.value.parameter == "scope_id"
    with pytest.raises(L.LabRefusal) as e:
        A.derived_quantities("scope9", K.lab())
    assert e.value.parameter == "scope_id"
    with pytest.raises(L.LabRefusal) as e:
        A.plot_data("b1.signal", K.lab(), results=42)
    assert e.value.parameter == "results"
    with pytest.raises(L.LabRefusal) as e:
        A.plot_data("b1.signal", "not a state")
    assert e.value.parameter == "state"
    with pytest.raises(L.LabRefusal):
        A.controls("scope9")


def test_options_are_validated_without_silent_clamping():
    for pid in A.PLOTS:
        opts = A.resolve_options(pid)
        assert set(opts) == {o.name for o in A.option_specs(pid)}
        for o in A.option_specs(pid):
            assert opts[o.name] == o.default and o.label and o.tooltip, (pid, o.name)
            if o.kind == "choice":
                assert o.default in o.choices
            assert o.optional or o.default is not None
    bad = [("b1.signal", {"form": "polar"}, "options.form"), ("b1.signal", {"nope": 1}, "options.nope"), ("b1.inst_frequency", {"n_points": 3}, "options.n_points"),
           ("b1.inst_frequency", {"n_points": 100.5}, "options.n_points"), ("b1.inst_frequency", {"show_voltage": 1}, "options.show_voltage"), ("b3.frequencies", {"n_points": True}, "options.n_points"),
           ("b3.frequencies", {"t_span_s": float("nan")}, "options.t_span_s"), ("b2.pattern", {"n_angles": 10}, "options.n_angles"), ("b3.signals", {"fs_hz": -5.0}, "options.fs_hz"),
           ("b3.frequencies", {"n_repetitions": 0}, "options.n_repetitions"), ("b3.frequencies", {"span": "week"}, "options.span")]
    for pid, opt, par in bad:
        with pytest.raises(L.LabRefusal) as e:
            A.plot_data(pid, K.lab(), None, opt)
        assert e.value.parameter == par, (pid, opt)
    assert A.resolve_options("b1.inst_frequency", {"n_points": None})["n_points"] is None                         # None = automatic for an optional option
    with pytest.raises(L.LabRefusal):
        A.resolve_options("b3.frequencies", {"span": None})                                                      # not optional: no silent default
    assert A.PlotData.__dataclass_params__.frozen


def test_scope_plots_returns_the_three_plots_of_a_scope_with_per_plot_options():
    d = A.scope_plots("scope1_generation", K.lab(), None, {"b1.signal": {"form": "modulus_phase"}})
    assert tuple(d) == A.PLOT_IDS["scope1_generation"] and d["b1.signal"].options["form"] == "modulus_phase" and d["b1.spectrum"].options["quantity"] == "amplitude"


# ============================================================================== controls: every one is a real LabState field
def expanded(scope, state):
    """The paths of lab_text_a.CONTROL_EFFECTS of a scope with 'targets[*]' expanded to the targets of `state`."""
    out = []
    for e in TXT.CONTROL_EFFECTS[scope]:
        # C2a (build_lab/C2a/IMPLEMENTATION_NOTES.md, test changes): scope 3 DOCUMENTS every target field that reaches the propagation, but the fields scope 4 owns are read-only linked
        # rows there (ControlEffect.linked_from), and the target angles are controls of scope 3 only while a transmit pattern makes them inputs of B3
        if e.linked_from or (scope == "scope3_propagation" and e.path.split(".", 1)[-1] in A.S3_PATTERN_MIRRORED_TARGET_FIELDS
                             and A.effective_state(state, "B3").tx.pattern == "none"):
            continue
        if "[*]" in e.path:
            out += [e.path.replace("[*]", f"[{t.id}]") for t in state.targets.targets]
        else:
            out.append(e.path)
    return out


@pytest.mark.parametrize("scope", SCOPES)
def test_controls_are_registry_fields_with_unit_bounds_tooltip_and_invalidation(scope):
    st = K.lab()
    specs = A.controls(scope, st)
    reg = L.field_registry(st)
    assert [s.path for s in specs] == list(A.control_paths(scope, st)) and len({s.path for s in specs}) == len(specs)
    for s in specs:
        info = reg[s.path]
        assert isinstance(s, U.ControlSpec) and s.fmcw == info.fmcw and s.fmcw, s.path                        # linked to an fmcwsim parameter
        assert s.unit == info.unit and s.lo == info.lo and s.hi == info.hi and s.tooltip == info.doc and s.tooltip, s.path
        assert s.invalidates_integrated == L.invalidated_blocks(s.path, "integrated") and s.invalidates_isolated == L.invalidated_blocks(s.path, "isolated"), s.path
        assert not s.display_only and not s.meta and s.block == info.block and s.label, s.path
        assert s.default == L.get_field(st, s.path)
        kind = "choice" if info.choices else "toggle" if info.kind == "bool" else info.kind if info.kind in ("float", "int") else "text"
        assert s.kind == kind, s.path


@pytest.mark.parametrize("scope", SCOPES)
def test_controls_are_exactly_the_controls_of_the_text(scope):
    st = K.preset("ref_sawtooth_iq_multi_lab_noif")                                                       # three targets: the per-target controls expand
    assert sorted(A.control_paths(scope, st)) == sorted(set(expanded(scope, st)))
    one = K.lab()
    assert sorted(A.control_paths(scope, one)) == sorted(set(expanded(scope, one)))


def test_controls_build_real_widgets_and_round_trip_their_values():
    for scope in SCOPES:
        for st in (K.lab(), K.scaled()):
            for s in A.controls(scope, st):
                w, to_state, to_widget, kind = U._make_widget(s, s.default)
                v = to_state(w.value)
                cur = s.default
                if kind in ("float", "slider", "logslider"):
                    assert v == pytest.approx(cur, rel=1e-12, abs=1e-300) if cur is not None else v is not None, (s.path, v, cur)
                elif kind == "checkbox":
                    assert v is cur
                elif s.kind in ("choice", "int", "text"):
                    assert v == cur or (cur is None), (s.path, v, cur)


def inactive_in(state, path):
    return not U._is_active(state, path)[0]


def control_cases():
    """(path, base state, new value) for EVERY control of the three scopes; the base state is one where the field is ACTIVE."""
    lab, sc, scv = K.lab(), K.scaled(), K.scaled_view()
    rect = sets(lab, {"tx.pattern": "rectangular_aperture"})
    circ = sets(lab, {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44})
    sfcw = K.preset("ref_sfcw_iq_single_lab_noif")
    cv = sets(lab, {"targets[t1].motion": "constant_velocity", "targets[t1].velocity_mps": 0.5})
    multi = K.preset("ref_sawtooth_iq_multi_lab_noif")
    c = {}
    c["generator.kind"] = (lab, "triangle")
    c["generator.f0_hz"] = (lab, 2.3e9)
    c["generator.bandwidth_hz"] = (lab, 400.0e6)
    c["generator.chirp_s"] = (lab, 30.0e-3)
    c["generator.idle_s"] = (lab, 2.0e-3)
    c["generator.k_v_hz_per_v"] = (lab, 200.0e6)
    c["generator.v0_v"] = (lab, 1.0)
    c["generator.sfcw_step_hz"] = (sfcw, 4.0e6)
    c["generator.sfcw_n_steps"] = (sfcw, 80)
    c["generator.sfcw_t_step_s"] = (sfcw, 0.4e-3)
    c["generator.phase_model"] = (scv, "reset")
    c["generator.phi0_rad"] = (lab, 0.5)
    c["tx.a_in_v"] = (lab, 0.5)
    c["generator.spectrum_representation"] = (scv, "baseband")
    c["generator.spectrum_fs_hz"] = (scv, 16000.0)
    c["generator.spectrum_n_samples"] = (scv, 392)
    c["generator.spectrum_window"] = (scv, "rectangular")
    c["generator.spectrum_f_c_hz"] = (scv, 3500.0)
    c["tx.chain_declared"] = (lab, False)
    c["tx.gain_db"] = (lab, 20.0)
    c["tx.phase_rad"] = (lab, 1.0)
    c["tx.r_load_ohm"] = (lab, 75.0)
    c["tx.antenna_directivity_dbi"] = (lab, 25.0)
    c["tx.antenna_efficiency"] = (lab, 0.5)
    c["tx.pattern"] = (lab, "circular_aperture")
    c["tx.pattern_width_m"] = (rect, 0.6)
    c["tx.pattern_height_m"] = (rect, 0.3)
    c["tx.pattern_diameter_m"] = (circ, 0.6)
    c["targets[t1].azimuth_deg"] = (circ, 8.0)
    c["targets[t1].elevation_deg"] = (rect, 4.0)
    c["propagation.c_mps"] = (lab, 2.9e8)
    c["propagation.delay_model"] = (lab, "first_order")
    c["propagation.clutter"] = (lab, "requested")
    c["targets[t1].enabled"] = (multi, False)
    c["targets[t1].motion"] = (lab, "static")
    c["targets[t1].range_m"] = (lab, 2.0)
    c["targets[t1].velocity_mps"] = (cv, 1.5)
    c["targets[t1].osc_amplitude_m"] = (lab, 5.0e-3)
    c["targets[t1].osc_frequency_hz"] = (lab, 0.3)
    c["targets[t1].osc_phase_rad"] = (lab, 1.5)
    c["targets[t1].reflection_mag"] = (lab, 0.4)
    c["targets[t1].reflection_phase_rad"] = (lab, 0.5)
    c["targets[t1].rcs_m2"] = (lab, 3.0)
    # C2a: the C1 controls of scope 2 (feed-line loss, transmit boresight, polarization model / transmit state)
    states = sets(lab, {"rx.polarization_model": "states"})
    c["tx.line_loss_db"] = (lab, 3.0)
    c["tx.boresight_azimuth_deg"] = (rect, 5.0)
    c["tx.boresight_elevation_deg"] = (rect, 4.0)
    c["rx.polarization_model"] = (lab, "states")
    c["rx.pol_tx_state"] = (states, "RHC")
    c["rx.pol_tx_angle_deg"] = (states, 30.0)
    return c


CONTROL_CASES = control_cases()
ALL_CONTROL_PATHS = sorted({p for sid in SCOPES for p in A.control_paths(sid, K.lab())})
# C2a: the target fields scope 3 no longer offers as controls (scope 4 owns them; read-only linked rows in scope 3) keep their case: they still reach the propagation plots
LINKED_PATHS = sorted(f"targets[t1].{f}" for f in A.S3_LINKED_TARGET_FIELDS)


def test_every_control_has_a_case_and_the_base_is_active():
    assert set(CONTROL_CASES) == set(ALL_CONTROL_PATHS) | set(LINKED_PATHS) and not set(LINKED_PATHS) & set(ALL_CONTROL_PATHS)
    for path, (base, value) in CONTROL_CASES.items():
        assert not inactive_in(base, path), path
        assert L.get_field(base, path) != value, path


@pytest.mark.parametrize("path", ALL_CONTROL_PATHS + LINKED_PATHS)
def test_no_decorative_control_every_widget_moves_a_plot_or_a_derived_quantity(path):
    base, value = CONTROL_CASES[path]
    new = sets(base, {path: value})
    a, b = K.fingerprint_all(base), K.fingerprint_all(new)
    changed = [p for p in K.ALL_PLOTS if a[p] != b[p]]
    assert changed, f"{path}: the control moves nothing in scopes 1-3"
    # whatever a control moves, the hash of that plot moves with it: a view that compares PlotData.state_hash with plot_hash never shows an obsolete plot as current
    for pid in changed:
        assert A.plot_hash(pid, base) != A.plot_hash(pid, new), (path, pid)


def test_inactive_controls_move_nothing():
    lab = K.lab()
    for path in ("generator.sfcw_step_hz", "generator.sfcw_n_steps", "generator.sfcw_t_step_s", "tx.pattern_width_m", "tx.pattern_diameter_m", "targets[t1].velocity_mps"):
        assert inactive_in(lab, path), path
    cases = {"generator.sfcw_step_hz": 3.0e6, "tx.pattern_width_m": 0.9, "targets[t1].velocity_mps": 3.0, "tx.pattern_diameter_m": 0.9}
    base = K.fingerprint_all(lab)
    for p, v in cases.items():
        assert K.fingerprint_all(sets(lab, {p: v})) == base, p
    assert K.fingerprint_all(sets(K.preset("ref_cw_iq_single_lab_noif"), {"generator.bandwidth_hz": 300e6})) == K.fingerprint_all(K.preset("ref_cw_iq_single_lab_noif"))


def test_controls_move_only_what_they_should_reach():
    lab = K.lab()
    fp = lambda st: {p: series_fp(K.pd(p, st)) for p in K.ALL_PLOTS}
    base = fp(lab)
    gain = fp(sets(lab, {"tx.gain_db": 20.0}))
    assert {p for p in base if base[p] != gain[p]} == {"b2.signals", "b2.spectra", "b3.power_distance"}  # the curves: the two TX plots and the Q curves (the EIRP); not the frequency law, not the pattern shape
    gain2 = {p for p in K.ALL_PLOTS if K.fingerprint(K.pd(p, lab)) != K.fingerprint(K.pd(p, sets(lab, {"tx.gain_db": 20.0})))}
    assert {"b2.signals", "b2.spectra", "b2.pattern", "b3.power_distance", "b3.signals", "b3.frequencies"} >= gain2 >= {"b2.signals", "b2.spectra", "b3.power_distance"}
    assert not any(p.startswith("b1.") for p in gain2)                                                    # the generator does not see the transmitter
    rng = fp(sets(lab, {"targets[t1].range_m": 2.0}))
    assert {p for p in base if base[p] != rng[p]} == {"b3.signals", "b3.power_distance", "b3.frequencies"}      # the range reaches propagation only (and what follows, not drawn here)
    bw = fp(sets(lab, {"generator.bandwidth_hz": 400.0e6}))
    assert {p for p in base if base[p] != bw[p]} == {"b1.inst_frequency", "b1.signal", "b1.spectrum", "b2.signals", "b2.spectra", "b3.signals", "b3.frequencies"}   # not the power / pattern: they do not depend on B
    kv = fp(sets(lab, {"generator.k_v_hz_per_v": 202.0e6}))
    assert {p for p in base if base[p] != kv[p]} == {"b1.inst_frequency"}                                 # K_v moves only the voltage trace: the stale marking downstream is conservative
    az = fp(sets(lab, {"targets[t1].azimuth_deg": 25.0}))
    full = lambda st: {p: K.fingerprint(K.pd(p, st)) for p in K.ALL_PLOTS}
    f0, f1 = full(lab), full(sets(lab, {"targets[t1].azimuth_deg": 25.0}))
    assert {p for p in f0 if f0[p] != f1[p]} == {"b2.pattern"} and az == base                                # no pattern selected: only the marker of scope 2 moves (the angle is irrelevant to propagation); the curves do not


def test_scope_3_plot_hash_includes_the_target_angles_under_a_transmit_pattern():
    base = sets(K.lab(), {"tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.44})
    moved = sets(base, {"targets[t1].azimuth_deg": 12.0})
    assert A.plot_hash("b3.power_distance", base) != A.plot_hash("b3.power_distance", moved)                # the echo amplitude carries f_t(angles)
    p = K.pd("b3.power_distance", base)
    assert p.state_hash == A.plot_hash("b3.power_distance", base)
    assert not np.array_equal(p.series_named("Q_b backscattered t1").y, K.pd("b3.power_distance", moved).series_named("Q_b backscattered t1").y)
    plain = K.lab()
    assert A.plot_hash("b3.power_distance", plain) == L.block_hash(plain, "B3") == A.plot_hash("b3.power_distance", sets(plain, {"targets[t1].azimuth_deg": 12.0}))     # no pattern: angles irrelevant
    assert A.plot_hash("b2.pattern", base) != A.plot_hash("b2.pattern", moved)


def test_plot_hash_covers_what_the_plots_read_beyond_the_block_graph():
    """The plots show quantities that depend on fields the lab_core graph does not list for their block (reported to the coordinator): c (wavelength of scope 1, pattern wavelength of
    scope 2), the enabled targets / their directions (pattern markers). plot_hash moves with each of them (the delay model is NOT among them since the VAL fix: B3 owns it)."""
    lab = K.lab()
    for plot, edit in (("b1.inst_frequency", {"propagation.c_mps": 2.9e8}), ("b1.spectrum", {"propagation.c_mps": 2.9e8}), ("b1.signal", {"tx.a_in_v": 0.5}), ("b1.signal", {"propagation.c_mps": 2.9e8}),
                       ("b2.pattern", {"propagation.c_mps": 2.9e8}), ("b2.pattern", {"targets[t1].azimuth_deg": 5.0}),
                       ("b2.pattern", {"targets[t1].enabled": False})):
        assert A.plot_hash(plot, lab) != A.plot_hash(plot, sets(lab, edit)), (plot, edit)
    # VAL fix sci-VAL-02: the transmitter plots do NOT read the delay model (B3 owns it): their hash does not move with it
    assert A.plot_hash("b2.signals", lab) == A.plot_hash("b2.signals", sets(lab, {"propagation.delay_model": "first_order"}))
    # and the plots themselves do move with c: derived wavelength of scope 1, the pattern of scope 2
    assert K.pd("b1.inst_frequency", lab).derived["wavelength"].value != K.pd("b1.inst_frequency", sets(lab, {"propagation.c_mps": 2.9e8})).derived["wavelength"].value
    rect = sets(lab, {"tx.pattern": "rectangular_aperture"})
    assert not np.array_equal(K.pd("b2.pattern", rect).arrays["azimuth_power"], K.pd("b2.pattern", sets(rect, {"propagation.c_mps": 2.0e8})).arrays["azimuth_power"])


def test_a_b2_result_computed_for_another_scene_is_flagged_stale_although_its_lab_core_hash_is_the_same():
    lab = K.lab()
    rect = sets(lab, {"tx.pattern": "rectangular_aperture"})
    run = K.run_upto(rect, "B2")
    assert A.plot_data("b2.pattern", rect, run).stale is False
    for edit in ({"propagation.c_mps": 2.5e8}, {"targets[t1].azimuth_deg": 7.0}, {"targets[t1].enabled": False}):
        other = sets(rect, edit)
        if L.block_hash(other, "B2") != L.block_hash(rect, "B2"):
            continue                                                                                          # the graph already says it (the angle under a pattern)
        p = A.plot_data("b2.pattern", other, run)
        assert p.stale and not p.is_current and any("STALE" in w for w in p.warnings), edit
    # VAL fix sci-VAL-02: a B2 result computed under the exact model is NOT stale under another delay model (B2 never reads it)
    assert A.plot_data("b2.pattern", sets(rect, {"propagation.delay_model": "first_order"}), run).stale is False
    plain = K.run_upto(lab, "B2")
    # no transmit pattern: the c of the scene stored in the B2 result is the only thing that tells the result was built for another speed of propagation (the lab_core hash of B2 does
    # not read c and the pattern wavelength is not in play); the redundant check of the pattern wavelength cannot be what flags it
    assert A.plot_data("b2.signals", sets(lab, {"propagation.c_mps": 2.5e8}), plain).stale is True
    two = K.preset("ref_sawtooth_iq_multi_lab_noif")
    pr = A.plot_data("b2.pattern", two, K.run_upto(sets(two, {"targets[t3].enabled": False}), "B2"))               # a result computed with one target fewer
    assert pr.stale
    assert A.plot_data("b2.pattern", lab, plain).stale is False


# ============================================================================== statuses: stale, refused, not evaluated
def test_a_result_of_another_configuration_is_flagged_stale_and_never_current():
    st = K.lab()
    run = K.run_upto(st, "B2")
    other = sets(st, {"generator.bandwidth_hz": 300.0e6})
    p = A.plot_data("b1.inst_frequency", other, run)
    assert p.stale and not p.is_current and p.status == "EVALUATED" and any("STALE" in w for w in p.warnings)
    assert p.state_hash == A.plot_hash("b1.inst_frequency", other) != A.plot_hash("b1.inst_frequency", st)
    cur = A.plot_data("b1.inst_frequency", st, run)
    assert not cur.stale and cur.is_current and cur.state_hash == A.plot_hash("b1.inst_frequency", st)
    assert np.array_equal(cur.series[0].y, p.series[0].y)                                                  # the stale plot IS the old data (flagged), not a silent recomputation
    d = A.derived_quantities("scope1_generation", other, run)
    assert all("[STALE" in v.note for v in d.values() if v.value is not None)
    d2 = A.derived_quantities("scope1_generation", st, run)
    assert not any("[STALE" in v.note for v in d2.values())
    # scope 3 plots evaluate the CURRENT state: never stale, a stale B3 result is ignored
    run3 = K.run_upto(K.scaled(), "B3")
    q = A.plot_data("b3.frequencies", sets(K.scaled(), {"targets[t1].range_m": 1.2}), run3)
    assert not q.stale and q.is_current


def test_results_accepted_in_every_form_give_the_same_plot():
    st = K.lab()
    run = K.run_upto(st, "B2")
    a = A.plot_data("b2.pattern", st)
    for res in (run, dict(run.blocks), run["B2"]):
        b = A.plot_data("b2.pattern", st, res)
        assert K.fingerprint(a) == K.fingerprint(b)
    with pytest.raises(L.LabRefusal):
        A.plot_data("b2.pattern", st, results=[run["B2"]])
    wrong = A.plot_data("b2.pattern", st, run["B1"])                                                          # a BlockOut of another block is ignored: the plot is computed
    assert K.fingerprint(wrong) == K.fingerprint(a)


def test_a_refused_generator_refuses_scope_1_and_stops_the_chain():
    st = sets(K.preset("ref_cw_iq_single_lab_noif"), {"generator.phase_model": "reset"})                  # CW has the one model 'vco'
    for pid in A.PLOT_IDS["scope1_generation"]:
        p = K.pd(pid, st)
        assert p.status == "REFUSED" and p.series == () and not p.is_current and any(r.parameter == "phase_model" for r in p.reasons), pid
    for pid in A.PLOT_IDS["scope2_tx"] + A.PLOT_IDS["scope3_propagation"]:
        p = K.pd(pid, st)
        assert p.status == "NOT_EVALUATED", pid
    assert all(v.status == "REFUSED" and v.value is None for v in A.derived_quantities("scope1_generation", st).values())


def test_a_run_class_block_result_is_reported_not_shown():
    st = K.lab()
    run = K.run_upto(st, "B3")
    assert run["B3"].status == "NEEDS_RUN"
    # scope 3 plots do not need it ... but a block plot asked for a block that needs a run says so
    bo = run["B3"]
    spec = A.PLOTS["b3.signals"]
    assert A.plot_data("b3.signals", st, run).status == "EVALUATED" and bo.cost_class == "run" and spec.cost_class == "auto"


# ============================================================================== consistency between the scopes (the same arrays)
def test_neighbouring_scopes_share_the_same_arrays_and_numbers():
    st = K.scaled_view()
    run = K.run_upto(st, "B3")
    b1, b2 = run["B1"], run["B2"]
    p1 = A.plot_data("b1.signal", st, run, {"n_cycles": None})                                              # the whole view window
    assert p1.series[0].x is b1.arrays["window_t_s"] and p1.series[0].y is b1.arrays["window_signal_v"]    # no copy between the block and the plot
    p1d = A.plot_data("b1.signal", st, run)                                                                 # the default draws the first 20 cycles: a PREFIX VIEW of the same arrays, still no copy
    assert 0 < p1d.series[0].x.size < p1.series[0].x.size and np.shares_memory(p1d.series[0].x, b1.arrays["window_t_s"]) and np.shares_memory(p1d.series[0].y, b1.arrays["window_signal_v"])
    assert np.array_equal(p1d.series[0].x, b1.arrays["window_t_s"][:p1d.series[0].x.size]) and np.array_equal(p1d.series[0].y, b1.arrays["window_signal_v"][:p1d.series[0].x.size])
    p2 = A.plot_data("b2.spectra", st, run)
    assert p2.series_named("after TX spectrum").x is b2.arrays["tx_spectrum_freq_hz"]
    assert np.array_equal(A.plot_data("b1.spectrum", st, run).series[0].x, p2.series[0].x)                  # one frequency axis for scopes 1 and 2
    s2 = A.plot_data("b2.signals", st, run)
    s1a = A.plot_data("b1.signal", st, run, {"scale_by_a_in": True, "n_cycles": None})
    assert np.array_equal(s1a.series[0].y, s2.series_named("before TX (amplifier input) I").y)             # A_in x the generator = what enters the amplifier
    d1, d2, d3 = (A.derived_quantities(s, st, run) for s in SCOPES)
    assert d3["eirp"].value == d2["eirp"].value and d3["lam"].value == d1["wavelength"].value
    assert d2["a_in"].value == st.tx.a_in_v and K.pd("b3.power_distance", st).derived["eirp"].value == d2["eirp"].value
    assert d1["f_min"].value == d3["lam"].value * 0 + st.generator.f0_hz
    # the frequency law of scope 1 IS the transmitted frequency of scope 3 (same engine function, same instants)
    p3 = K.pd("b3.frequencies", st, {"span": "custom", "t_start_s": 0.0, "t_span_s": 0.02, "n_points": 400})
    law = A.plot_data("b1.inst_frequency", st, run, {"t_start_s": 0.0, "t_stop_s": 0.02, "n_points": 400}).series[0]
    assert np.array_equal(p3.series_named("f_TX(t)").x, law.x) and np.array_equal(p3.series_named("f_TX(t)").y, law.y)
    # scope 3 reads the EIRP of scope 2: its Q_t at a range equals EIRP / (4 pi R^2) with the EIRP shown by scope 2
    q = K.pd("b3.power_distance", st)
    r = q.arrays["sweep_range_m"]
    assert np.max(np.abs(q.arrays["power_density_target_w_m2"][0] / (d2["eirp"].value / (4.0 * math.pi * r ** 2)) - 1.0)) < 1e-12


@pytest.mark.parametrize("name", ["ref_sawtooth_iq_single_lab_noif", "ref_sawtooth_iq_single_scaled_noif", "ref_triangle_iq_single_lab_noif", "ref_cw_iq_single_lab_noif",
                                  "ref_sfcw_iq_single_scaled_noif"])
def test_derived_values_agree_with_the_text_tables(name):
    st = K.preset(name)
    for sid in SCOPES:
        mine = A.derived_quantities(sid, st)
        theirs = TXT.derived_values(sid, st)
        assert set(theirs) <= set(mine), (sid, set(theirs) - set(mine))
        for k, v in theirs.items():
            if v is None or (isinstance(v, float) and (math.isinf(v) or math.isnan(v))):                                     # the text writes T_rep = inf for CW; here "no repetition" is None, NOT_EVALUATED
                assert mine[k].value is None and mine[k].status == "NOT_EVALUATED", (sid, k)
            else:
                assert mine[k].value == pytest.approx(v, rel=1e-9), (sid, k)


def test_validity_predicates_of_the_text_agree_with_the_statuses_of_the_plots():
    cases = [(L.set_field(K.lab(), "generator.spectrum_representation", "rf"), "scope1_generation", "view_sampling", ("b1.signal", "b1.spectrum")),
             (sets(K.lab(), {"tx.pattern": "rectangular_aperture", "tx.pattern_width_m": 0.05}), "scope2_tx", "pattern_aperture", ("b2.pattern",)),
             (sets(K.lab(), {"tx.pattern": "rectangular_aperture", "targets[t1].azimuth_deg": 120.0}), "scope2_tx", "pattern_direction", ("b2.pattern",)),
             (sets(K.lab(), {"propagation.delay_model": "first_order"}), "scope3_propagation", "delay_model_exact", ("b3.frequencies",)),
             (sets(K.lab(), {"propagation.clutter": "requested"}), "scope3_propagation", "no_clutter", ("b3.power_distance",)),
             (sets(K.preset("ref_cw_iq_single_lab_noif"), {"generator.phase_model": "reset"}), "scope1_generation", "phase_model_pair", ("b1.signal",))]
    for st, sid, key, plots in cases:
        res = {r.key: r for r in TXT.evaluate_validity(sid, st)}
        assert res[key].status == "NOT_SATISFIED" and res[key].kind == "HARD", key
        for pid in plots:
            assert K.pd(pid, st).status != "EVALUATED", (key, pid)                                          # a violated HARD condition of the text IS a non-evaluated plot here
    for st, sid in ((K.lab(), "scope1_generation"), (K.lab(), "scope2_tx"), (K.lab(), "scope3_propagation"), (K.scaled_view(), "scope1_generation")):
        hard_bad = [r.key for r in TXT.evaluate_validity(sid, st) if r.kind == "HARD" and r.status == "NOT_SATISFIED"]
        assert hard_bad == []
        assert all(K.pd(p, st).status == "EVALUATED" for p in A.PLOT_IDS[sid])


# ============================================================================== figures, readouts, decimation
def test_every_plot_renders_through_the_view_layer_with_a_cursor_readout():
    for st in (K.lab(), K.scaled_view()):
        for pid in K.ALL_PLOTS:
            p = K.pd(pid, st)
            spec = A.figure_spec(p)
            assert isinstance(spec, U.FigureSpec) and spec.plot_id == pid and spec.xlabel == p.x_label and spec.x_log == p.x_log
            lo, hi = spec.x_extent()
            x_c = lo + 0.37 * (hi - lo)
            rows = U.readout(spec, x_c)
            mine = {r[0]: r for r in p.readout(x_c)}
            for r in rows:
                if r.label in mine:
                    m = mine[r.label]
                    assert r.index == m[1] and r.x == m[2] and (r.value == m[3] or (math.isnan(r.value) and math.isnan(m[3]))), (pid, r.label)
            png = U.render_png(spec, size_px=(700, 0))
            assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_structure_invariants():
    units = {"s", "Hz", "m", "deg"}
    for st in (K.lab(), K.scaled(), K.preset("ref_sawtooth_iq_multi_scaled_noif")):
        for pid in K.ALL_PLOTS:
            p = K.pd(pid, st)
            assert p.status == "EVALUATED" and p.label == "SYNTHETIC" and "SYNTHETIC" in p.validity_note and p.conventions["signs"].startswith("R(t)")
            assert len(set(p.names())) == len(p.series) and p.x_unit in units and p.x_label and p.engine_calls and p.notes and p.formulation
            for s in p.series:
                assert 0 <= s.panel < len(p.panels) and s.x_unit == p.x_unit and np.all(np.isfinite(s.x)) and s.x.shape == s.y.shape
                assert not s.x.flags.writeable and not s.y.flags.writeable
                assert s.kind in C.KINDS and s.display_unit()
            for a in p.annotations:
                assert 0 <= a.panel < len(p.panels)
            for k, d in p.derived.items():
                assert d.status in C.DERIVED_STATUSES and d.kind in C.KINDS and isinstance(d.unit, str) and d.name == k
                if d.status in ("NOT_EVALUATED", "REFUSED"):
                    assert d.note, (pid, k)
            for a in p.arrays.values():
                assert not a.flags.writeable
            assert set(p.units) == set(p.arrays) == set(p.kinds) and all(p.kinds[k] in C.KINDS for k in p.kinds)       # the project pattern: arrays with a units map and a kinds map
            with pytest.raises(dataclasses.FrozenInstanceError):
                p.status = "REFUSED"
            with pytest.raises(ValueError):
                p.series[0].y[0] = 0.0


def test_decimation_keeps_the_extrema_and_indexes_the_original():
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 10.0, 200001)
    y = np.sin(2.0 * np.pi * 50.0 * x) + 0.2 * rng.standard_normal(x.size)
    xd, yd, idx = A.decimate_extrema(x, y, 4000)
    assert xd.size <= 4000 + 2 and np.array_equal(xd, x[idx]) and np.array_equal(yd, y[idx]) and np.all(np.diff(idx) > 0)
    assert yd.max() == y.max() and yd.min() == y.min()                                                      # the global extrema survive
    edges = np.linspace(0, x.size, 2001).astype(int)
    for a, b in zip(edges[:-1:97], edges[1::97]):                                                          # every bucket keeps its own min and max
        seg = y[a:b]
        kept = (idx >= a) & (idx < b)
        assert yd[kept].max() == seg.max() and yd[kept].min() == seg.min()
    xz, yz, iz = A.decimate_extrema(x, y, 4000, x_range=(2.0, 3.0))                                        # zoom: only the window, extrema of the window
    assert xz.min() >= 2.0 and xz.max() <= 3.0 and yz.max() == y[(x >= 2.0) & (x <= 3.0)].max()
    xs, ys, ix = A.decimate_extrema(x[:100], y[:100], 4000)                                                 # fewer points than the budget: unchanged
    assert np.array_equal(ix, np.arange(100)) and np.array_equal(ys, y[:100])
    yn = y.copy()
    yn[1000:5000] = np.nan                                                                                  # a NaN bucket keeps a sample, never raises
    A.decimate_extrema(x, yn, 4000)
    for bad in (3, 2.5, True):
        with pytest.raises(L.LabRefusal):
            A.decimate_extrema(x, y, bad)
    with pytest.raises(L.LabRefusal):
        A.decimate_extrema(x, y[:-1], 100)
    with pytest.raises(L.LabRefusal):
        A.decimate_extrema(x, y, 100, x_range=(3.0, 2.0))


def test_series_decimated_helper_uses_the_displayed_values():
    p = K.pd("b2.signals", K.scaled_rf())
    s = p.series[0]
    xd, vd, idx = s.decimated(100)
    assert xd.size <= 102 and np.array_equal(vd, s.values()[idx]) and vd.max() == s.values().max()


def test_nearest_sample_readout_has_no_interpolation():
    p = K.pd("b1.inst_frequency", K.lab())
    s = p.series[0]
    j = s.nearest(0.0123456)
    assert j == int(np.argmin(np.abs(s.x - 0.0123456))) and s.nearest(-5.0) == 0 and s.nearest(1e9) == s.x.size - 1
    rows = p.readout(0.0123456, hidden=("v(t) control voltage",))
    assert [r[0] for r in rows] == ["f(t) commanded frequency"] and rows[0][1] == j and rows[0][3] == s.values()[j] and rows[0][4] == "Hz"


# ============================================================================== cost classes, robustness, source guard
def test_every_plot_is_auto_and_fast_on_both_scales():
    for st in (K.lab(), K.scaled(), K.scaled_view()):
        run = C.ChainRunner().run(st, "B3")
        for pid in K.ALL_PLOTS:
            t0 = time.perf_counter()
            p = A.plot_data(pid, st, run)
            wall = time.perf_counter() - t0
            assert p.cost_class == "auto" == A.PLOTS[pid].cost_class
            assert p.elapsed_s <= wall + 1e-3 and wall < A.AUTO_BUDGET_S, (pid, wall)                       # EMPIRICAL budget of lab_core.AUTO_BUDGET_S (0.75 s), measured <= 0.1 s here
    t0 = time.perf_counter()
    A.plot_data("b3.frequencies", K.lab(), None, {"n_points": 20001})
    A.plot_data("b2.pattern", K.lab(), None, {"n_angles": 20001})
    assert time.perf_counter() - t0 < 2.0 * A.AUTO_BUDGET_S                                                # the largest option values stay interactive (EMPIRICAL)


def test_random_states_never_raise_and_are_always_well_formed():
    rg = random.Random(20261128)
    base = K.lab()
    n_ok = n_ref = 0
    for i in range(36):
        items = {"generator.kind": rg.choice(["cw", "sawtooth", "triangle", "sfcw"]), "generator.f0_hz": rg.choice([1.0e3, 2.1475e9, 5.8e9, 24.0e9]),
                 "generator.bandwidth_hz": 10.0 ** rg.uniform(3, 9), "generator.chirp_s": 10.0 ** rg.uniform(-4, -1), "tx.gain_db": rg.uniform(-10, 40),
                 "tx.pattern": rg.choice(["none", "rectangular_aperture", "circular_aperture"]), "propagation.c_mps": rg.choice([C.L.C0, 1000.0]),
                 "targets[t1].motion": rg.choice(["static", "constant_velocity", "oscillating"]), "targets[t1].range_m": 10.0 ** rg.uniform(-0.5, 2),
                 "targets[t1].azimuth_deg": rg.uniform(-60, 60), "generator.spectrum_representation": rg.choice(["envelope", "baseband", "rf"])}
        try:
            st = sets(base, items)
        except L.LabRefusal:
            continue                                                                                          # a value the state itself refuses (e.g. an oscillation larger than the range)
        for pid in K.ALL_PLOTS:
            p = A.plot_data(pid, st)
            assert p.status in A.PLOT_STATUSES and p.plot_id == pid
            if p.status == "EVALUATED":
                n_ok += 1
                assert p.series and all(np.all(np.isfinite(s.x)) for s in p.series)
                A.figure_spec(p)
            else:
                n_ref += 1
                assert p.series == () and p.reasons and not p.is_current, (pid, items)
        for sid in SCOPES:
            d = A.derived_quantities(sid, st)
            assert set(A.DERIVED_KEYS[sid]) <= set(d)
    assert n_ok > 100 and n_ref > 5                                                                          # both kinds of outcome occur in the sample


def test_suggested_view_is_accepted_by_the_engine_for_every_family_and_representation():
    for base in (K.scaled(), K.lab(), K.preset("ref_sfcw_iq_single_scaled_noif"), K.preset("ref_triangle_iq_single_scaled_noif"), K.preset("ref_cw_iq_single_lab_noif")):
        for rep in ("envelope", "baseband", "rf"):
            st = L.set_field(base, "generator.spectrum_representation", rep)
            if rep == "rf" and base.scale == "lab_class_example":
                continue                                                                                      # RF sampling of a GHz carrier cannot be fitted (the engine refuses: tested in scope 1)
            fit = A.suggest_view(st)
            st2 = sets(st, fit)
            for pid in ("b1.signal", "b1.spectrum", "b2.signals"):
                assert K.pd(pid, st2).status == "EVALUATED", (base.name, rep, pid, K.pd(pid, st2).reasons)


def test_the_compute_layer_has_no_physics_and_no_widgets_of_its_own():
    src = (ROOT / "fmcwsim" / "lab_compute_a.py").read_text(encoding="utf-8")
    code = "\n".join(ln.split("#")[0] for ln in src.splitlines())
    for token in ("ipywidgets", "matplotlib", "scipy", "np.fft", "np.convolve", "np.polyfit", "np.hanning", "np.interp", "np.correlate", "optimize"):
        assert token not in code, f"the compute layer must not contain {token!r} (no numerical engine outside fmcwsim)"
    assert re.search(r"^from \. import lab_chain", src, re.M) and not re.search(r"^\s*(from|import)\s.*lab_text", src, re.M)                    # built on the engine facade; the text module is only compared by the tests
    forbidden = re.findall(r"np\.(sin|cos|exp)\(", code)
    assert len(forbidden) <= 3, forbidden                                                                    # only the display arithmetic of a carrier-phase factor / phase wrapping, never a signal model
