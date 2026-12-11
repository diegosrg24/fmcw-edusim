"""A2a FIX PASS - the shell findings of the two reviews, against the REAL nine scope panels (scaled educational scene, manual debouncer):

* ui-A2a-R02: an inactive field that still holds a value (the period typed while the initial state was 'periodic') made the SAME configuration hash CURRENT in the session that computed it
  and REFUSED in a fresh one, and the saved document did not reproduce the session. Oracle: an independent ChainRunner on the raw leftover state (the engine REFUSES it) and on the
  canonical state (EVALUATED); the sweep that found the field is build_lab/A2a/scripts/sweep_inactive.py. The values of the OTHER inactive fields survive (the scaled scene keeps its 4000 Hz
  bandwidth through a trip via CW).
  H2 (2026-11-30): since B1a every block computation receives lab_core.engine_view(state), so the raw leftover no longer reaches the engine (no REFUSED any more); the oracle is
  the run of engine_view(raw), and the test asserts that the leftover has NO effect (build_lab/H2/IMPLEMENTATION_NOTES.md, line by line).
* ped-A2a-P03 / sci-A2a-F05: the 0.2 Hz reference buttons run in INTEGRATED mode and say so; load_preset keeps the mode (survivor R9 of the review's mutants).
* ped-A2a-P07 / ui-A2a-R06: the preset chooser starts on '(current configuration)', follows the configuration only when it IS a preset, and the reference note disappears with the next change;
  Reset names the scale it keeps.
* ped-A2a-P08: an edit of an INACTIVE field is not called 'display only'; ped-A2a-P09: the header says integrated / isolated.
* sci-A2a-F04 / ui-A2a-R09: the strip names the blocks that are recomputed through the coupling of scopes 1-3 (their hash does not read the parameter) next to the blocks made obsolete.
* sci-A2a-F06: the 0.2 Hz references against ext_reference + ext_chain.run called DIRECTLY.
Equality is exact (deterministic chain); the 0.2 Hz comparison with the direct engine call is exact up to 1e-12 (the same configuration, the same code path). SYNTHETIC."""
import dataclasses
import html

import numpy as np
import pytest

from test_lab_app_common import make_app, oracle_run, reset_app, cold, plain, rel
from fmcwsim import ext_chain as EC
from fmcwsim import ext_reference as ER
from fmcwsim import lab_app as A
from fmcwsim import lab_compute_a as CA
from fmcwsim import lab_core as L
from fmcwsim import lab_session as S


@pytest.fixture(scope="module")
def app():
    return make_app()


@pytest.fixture()
def a(app):
    reset_app(app)
    return app


def refusal(fn, *args, **kw):
    with pytest.raises(L.LabRefusal) as e:
        fn(*args, **kw)
    return e.value


def statuses(app, blocks=L.BLOCKS):
    return [app.ctrl.block_status(b) for b in blocks]


# ---------------------------------------------------------------------------------------------------------------- R02
def test_an_inactive_leftover_is_kept_out_of_the_state_so_the_status_is_a_function_of_the_hash_only(a, tmp_path):
    a.store.set_many({"if_chain.enabled": True, "if_chain.output_tolerance_v": 50.0})
    a.settle()
    a.ctrl.run()
    a.store.set("if_chain.initial_state", "periodic")
    a.store.set("if_chain.period_s", 1.5)
    a.settle()
    assert a.store.state.if_chain.period_s == 1.5                          # active now: the value is the learner's
    ch = a.store.set("if_chain.initial_state", "rest")                     # the learner goes back to rest: the period becomes an inactive leftover
    a.settle()
    a.ctrl.run()
    st = a.store.state
    assert st.if_chain.period_s is None and st.if_chain.initial_state == "rest"                   # returned to its default by the shell
    assert a.last_change["inactive_reset"] == ("if_chain.period_s",) and "if_chain.period_s" in plain(a.change_html.value) and "returned to their defaults" in plain(a.change_html.value)
    assert statuses(a) == ["CURRENT"] * 9
    # H2 (2026-11-30): before B1a the engine REFUSED the raw leftover (B7 REFUSED, B9 NOT_EVALUATED) while it accepted the canonical state: what the fresh session used to see.
    # B1a (verified; build_lab/B1a/IMPLEMENTATION_NOTES.md) makes EVERY block computation receive lab_core.engine_view(state), so the shipped chain no longer hands the
    # leftover to the engine. The oracle therefore reflects the verified behaviour: the engine side of the raw state is engine_view(raw), and the leftover has NO effect.
    raw = dataclasses.replace(st, if_chain=dataclasses.replace(st.if_chain, period_s=1.5))
    assert L.block_hashes(raw) == L.block_hashes(st)                                                # the hash cannot tell them apart
    assert S.inactive_leftovers(raw) == ("if_chain.period_s",) and S.canonical_inactive(raw) == st
    ev = L.engine_view(raw)                                                                          # what the shipped path computes for the raw state (B1a)
    assert "if_chain.period_s" in L.inactive_leftovers(raw) and ev.if_chain.period_s is None and ev == L.engine_view(st)     # the leftover is reset on the engine side
    active = L.set_field(raw, "if_chain.initial_state", "periodic")                                 # the same 1.5 s made ACTIVE
    assert active.if_chain.period_s == 1.5 and L.block_hashes(active)["B7"] != L.block_hashes(st)["B7"]
    # non-vacuity of the leftover ITSELF (H2-RV-01): once active, the period value alone moves the B7 hash (1.5 s vs 2.0 s, initial_state 'periodic' in both), so the 1.5 s
    # that the inactive state ignores is a real configuration value; the line above alone could not show it (switching to 'periodic' moves the hash whatever the period)
    active_other = L.set_field(active, "if_chain.period_s", 2.0)
    assert active_other.if_chain.initial_state == "periodic" and L.block_hashes(active)["B7"] != L.block_hashes(active_other)["B7"]
    ref_ev, ref_raw, ref_ok = oracle_run(ev), oracle_run(raw), oracle_run(st)
    assert all(ref_ok[b].status == "EVALUATED" for b in ("B7", "B8", "B9"))
    # the inactive leftover has NO effect: the run of the engine view and the shipped run of the RAW state both equal the canonical run, status for status, array for array
    for ref in (ref_ev, ref_raw):
        assert {b: ref[b].status for b in L.BLOCKS} == {b: ref_ok[b].status for b in L.BLOCKS}
        for b in ("B7", "B8", "B9"):
            assert sorted(ref[b].arrays) == sorted(ref_ok[b].arrays) and all(np.array_equal(ref[b].arrays[k], ref_ok[b].arrays[k], equal_nan=True) for k in ref_ok[b].arrays), b
    # Save -> a FRESH session -> the same statuses, the same hashes, the same arrays
    loaded, _ = a.session.load_config_text(a.session.config_json("r02"))
    fresh = make_app(state=loaded.state)
    fresh.ctrl.run()
    fresh.settle()
    assert statuses(fresh) == ["CURRENT"] * 9 and S.config_hash(fresh.store.state) == S.config_hash(st)
    for b in ("B7", "B8", "B9"):
        assert {k: np.array_equal(v, ref_ok[b].arrays[k], equal_nan=True) for k, v in fresh.ctrl.result(b).arrays.items()} == {k: True for k in ref_ok[b].arrays}


def test_a_document_saved_from_a_raw_state_with_a_leftover_names_it_and_loads_clean():
    base = L.default_state("scaled_educational")
    st = L.set_fields(base, {"if_chain.enabled": True, "if_chain.output_tolerance_v": 50.0})
    raw = dataclasses.replace(st, if_chain=dataclasses.replace(st.if_chain, period_s=1.5))
    d = S.config_to_dict(raw)
    assert d["inactive_reset"] == ["if_chain.period_s"] and d["state"]["blocks"]["if_chain"]["period_s"] is None and d["config_hash"] == S.config_hash(raw)
    assert S.config_to_dict(st)["inactive_reset"] == []
    import json
    old_doc = json.loads(json.dumps(d))
    old_doc["state"]["blocks"]["if_chain"]["period_s"] = 1.5                                         # a document written before the fix: the leftover is in the file
    assert S.config_from_json(json.dumps(old_doc)).state == st                                          # the hashes still verify, the state loads without the leftover


def test_only_the_fields_the_engine_refuses_are_returned_to_their_default_the_scaled_scene_keeps_its_values(a):
    assert tuple(S.ENGINE_STRICT_INACTIVE) == ("if_chain.period_s",)                                    # the result of the sweep (see the module comment)
    cw = L.preset_state("edusim_cw_stationary_target")
    assert cw.generator.kind == "cw" and cw.generator.bandwidth_hz != L.GeneratorParams().bandwidth_hz and S.canonical_inactive(cw) is cw     # inactive values of the preset stay
    bw0 = a.store.state.generator.bandwidth_hz
    assert bw0 == 4000.0                                                                                 # the scaled scene: a 4 kHz sweep (the lab-class default would be 505 MHz)
    a.store.set("generator.kind", "cw")
    a.store.set("generator.phase_model", "vco")
    a.settle()
    a.store.set("generator.kind", "sawtooth")
    assert a.store.state.generator.bandwidth_hz == bw0                                                   # NOT reset to 505 MHz by a trip through CW
    a.settle()
    assert refusal(S.inactive_leftovers, "x").parameter == "state"
    assert S.inactive_leftovers(a.store.state, fields=("generator.bandwidth_hz",)) == ()               # active again: nothing to report
    cwst = dataclasses.replace(a.store.state, generator=dataclasses.replace(a.store.state.generator, kind="cw", phase_model="vco"))
    assert S.inactive_leftovers(cwst, fields=("generator.bandwidth_hz",)) == ("generator.bandwidth_hz",)    # the general mechanism exists for other fields (explicitly requested)
    assert S.canonical_inactive(cwst, fields=("generator.bandwidth_hz",)).generator.bandwidth_hz == L.GeneratorParams().bandwidth_hz


def test_the_construction_of_an_app_with_a_leftover_state_commits_the_canonical_state():
    st = L.set_fields(L.default_state("scaled_educational"), {"if_chain.enabled": True, "if_chain.output_tolerance_v": 50.0})
    raw = dataclasses.replace(st, if_chain=dataclasses.replace(st.if_chain, period_s=1.5))
    app = make_app(state=raw, start=False)
    assert app.store.state.if_chain.period_s is None and L.block_hashes(app.store.state) == L.block_hashes(raw)


# ---------------------------------------------------------------------------------------------------------------- P03 / F05
def test_the_reference_buttons_switch_to_integrated_mode_and_say_so(a):
    a.store.set("mode", "isolated")
    a.settle()
    a.ref_run.value = True
    a.ref_buttons["cw"].click()
    a.settle()
    assert a.store.state.mode == "integrated" and a.store.state.generator.kind == "cw"
    msg = plain(a.ref_message.value)
    assert "switched from isolated to INTEGRATED" in msg and "canonical upstream is a sawtooth chirp" in msg
    assert statuses(a) == ["CURRENT"] * 9, a.status_summary()["reasons"]                                      # the CW estimator now runs on the CW generator (isolated: B9 REFUSED, sawtooth upstream)
    a.reset()
    a.settle()
    a.ref_buttons["sawtooth"].click()                                                                         # from integrated mode: no switch to announce
    a.settle()
    assert "switched" not in plain(a.ref_message.value) and a.store.state.mode == "integrated"
    assert "INTEGRATED-mode experiment" in A.REFERENCE_NOTE


def test_load_preset_keeps_the_mode_unless_one_is_given(a):
    a.store.set("mode", "isolated")
    a.load_preset("ref_triangle_iq_single_scaled_noif")
    assert a.store.state.mode == "isolated"                                                                   # the survivor R9 of the review's mutants
    a.load_preset("ref_triangle_iq_single_scaled_noif", mode="integrated")
    assert a.store.state.mode == "integrated" and a.store.state == L.preset_state("ref_triangle_iq_single_scaled_noif").with_mode("integrated")
    assert refusal(a.load_preset, "ref_triangle_iq_single_scaled_noif", mode="sideways").parameter == "mode"
    a.settle()


# ---------------------------------------------------------------------------------------------------------------- P07 / R06
def test_the_preset_chooser_shows_the_current_configuration_until_a_preset_is_loaded_and_follows_edits(a):
    dd = a.ctrl.widget_by_tag("preset-dropdown")
    labels = [o[0] if isinstance(o, tuple) else o for o in dd.options]
    assert labels[0] == A.CURRENT_CONFIGURATION and dd.value == "" and a.displayed_preset() == ""         # the default scaled scene is no preset
    name = "ref_triangle_iq_single_scaled_noif"
    dd.value = name
    a.settle()
    assert a.store.state.name != name                                                                         # picking is not loading
    a.ctrl.widget_by_tag("preset-load").click()
    a.settle()
    assert dd.value == name and a.displayed_preset() == name
    a.store.set("generator.bandwidth_hz", a.store.state.generator.bandwidth_hz * 1.1)                          # an edited preset is not the preset any more
    a.settle()
    assert dd.value == "" and a.displayed_preset() == ""
    a.ctrl.widget_by_tag("preset-load").click()                                                               # '(current configuration)' is not loadable
    assert "choose a preset" in plain(a.ctrl.message.value) and a.store.state.generator.bandwidth_hz > 4000.0
    a.reset()
    a.settle()
    assert dd.value == "" and a.store.state == A.fitted_default_state("scaled_educational").with_mode(a.store.state.mode)         # round 6: the default scene is the one with the FITTED generator window (VAL ped-VAL-02) everywhere, Reset included


def test_the_reference_note_goes_away_with_the_next_change_and_reset_names_the_scale_it_keeps(a):
    a.ref_run.value = False
    a.ref_buttons["sawtooth"].click()
    a.settle()
    st = a.store.state
    assert st.scale == "lab_class_example" and "sawtooth: preset ref_sawtooth_iq_single_lab_noif loaded" in plain(a.ref_message.value)
    a.store.set("generator.bandwidth_hz", st.generator.bandwidth_hz * 1.01)
    assert plain(a.ref_message.value) == ""                                                                   # it described the configuration that was loaded, not this one
    a.ref_buttons["cw"].click()
    assert plain(a.ref_message.value) != ""
    a.ctrl.widget_by_tag("reset-button").click()                                                              # Reset keeps the SCALE (lab class: a long record, run-class blocks)
    msg = plain(a.ctrl.message.value)
    assert "default scene of scale lab_class_example" in msg and f"{st.record.n_samples} samples" in msg and "mode integrated kept" in msg
    ch = html.unescape(plain(a.change_html.value))
    assert "configuration replaced by 'default lab_class_example'" in ch and "scale lab_class_example" in ch and "50000 samples" in ch and plain(a.ref_message.value) == ""
    a.ref_run.value = True
    a.reset()
    a.ctrl.widget_by_tag("ctl:scale").value = "scaled_educational"
    a.settle()


# ---------------------------------------------------------------------------------------------------------------- P08 / P09 / modes
def test_an_edit_of_an_inactive_field_is_not_reported_as_display_only(a):
    a.store.set("targets[t1].name", "renamed target")
    assert "display only" in plain(a.change_html.value) and "targets[t1].name" in plain(a.change_html.value)
    assert a.last_change["changed"] == () and a.last_change["why_none"] == "display only" and "none (display only)" in plain(a.change_html.value)
    assert a.store.state.mixer.noise_mode == "off"
    a.store.set("mixer.noise_seed", 7)                                                                        # the seed is hashed only when noise is on: inactive now, NOT display only
    txt = plain(a.change_html.value)
    assert "display only" not in txt and "mixer.noise_seed" in txt and "inactive: needs noise_mode in" in txt
    assert a.last_change["changed"] == ()
    a.store.set("mixer.noise_mode", "envelope")                                                               # noise on: the seed is active
    assert "B6" in a.last_change["changed"]
    a.settle()
    a.store.set("mixer.noise_seed", 11)
    assert a.last_change["changed"] and "B6" in a.last_change["changed"]                                       # ... and now its edit moves the hashes of B6 ... B9
    a.store.set("mixer.noise_mode", "off")
    a.settle()
    a.reset()


def test_the_header_and_the_mode_notes_say_what_each_mode_does():
    app = make_app(blocks=("B1", "B2"), start=False)
    txt = plain(app.header.value)
    assert "In integrated mode (the default) change a parameter in one scope and watch every later scope follow" in txt and "isolated mode freezes everything upstream" in txt
    iso = A.MODE_NOTES["isolated"]
    assert "changes ONLY that block" in iso and "what follows" not in iso and "do not move" in iso
    assert "everything downstream" in A.MODE_NOTES["integrated"]
    # the notes are the behaviour of lab_core
    assert L.invalidated_blocks("rx.lna_gain_db", "isolated") == ("B5",) and L.invalidated_blocks("rx.lna_gain_db", "integrated")[0] == "B5" and len(L.invalidated_blocks("rx.lna_gain_db")) == 5


def test_in_isolated_mode_the_displayed_results_of_the_other_blocks_do_not_move(a):
    a.store.set("mode", "isolated")
    a.settle()
    a.ctrl.run()
    a.settle()
    before = {b: a.ctrl.result(b) for b in L.BLOCKS}
    a.store.set("rx.lna_gain_db", a.store.state.rx.lna_gain_db + 3.0)
    a.settle()
    a.ctrl.run()
    a.settle()
    moved = [b for b in L.BLOCKS if a.ctrl.result(b) is not before[b]]
    assert moved == ["B5"]                                                                                    # only the block studied (the review measured B5 only; B6 ... B9 keep their canonical upstream)
    a.store.set("mode", "integrated")
    a.settle()


# ---------------------------------------------------------------------------------------------------------------- F04 / R09
def test_the_strip_names_the_blocks_recomputed_through_the_coupling_of_scopes_1_to_3(a):
    st0 = a.store.state
    a.store.set("propagation.c_mps", st0.propagation.c_mps * 1.1)
    ch = a.last_change
    # VAL2 fix sci-VAL2-02: lab_core's B2 hash now carries the propagation speed (pattern wavelength c / f0), so B2 is a CHANGED block (exact), no longer a coupled one; the 'coupled' strip
    # remains the defense in depth: B1 (its scope-1 derived rows read c: wavelength c / f0) is still recomputed through the coupling although its hash does not read c
    assert "B2" in ch["changed"] and "B2" not in ch["coupled"] and set(ch["coupled"]) == {b for b in CA.GUARDED_BLOCKS if CA.coupling_key(b, st0) != CA.coupling_key(b, a.store.state)} - set(ch["changed"]) == {"B1"}
    txt = plain(a.change_html.value)
    assert 'data-role="coupled"' in a.change_html.value and "also recomputed because their result reads the parameter although their hash does not" in txt
    a.settle()
    ref_a, ref_b = oracle_run(st0, "B2")["B2"], oracle_run(a.store.state, "B2")["B2"]                       # independent fresh runs: scope 2 numbers do depend on c
    assert any(r.value != s.value for s, r in zip(ref_a.scalars(), ref_b.scalars()) if s.name == r.name)
    a.targets.add()                                                                                          # a second enabled target: scope 2 reads WHICH targets are enabled
    # VAL fix ui-VAL-F03: lab_core's own B2 hash now carries the enabled flags, so B2 is a CHANGED block (exact), no longer a coupled one
    assert a.last_change["coupled"] == () and set(a.last_change["changed"]) == set(L.BLOCKS[1:])
    a.settle()
    a.store.set("tx.a_in_v", a.store.state.tx.a_in_v * 1.1)
    assert a.last_change["coupled"] == () and 'data-role="coupled"' not in a.change_html.value             # an ordinary edit: nothing coupled
    a.settle()


# ---------------------------------------------------------------------------------------------------------------- F06: the references against the direct engine call
@pytest.mark.parametrize("kind", ["cw", "sawtooth"])
def test_the_reference_experiment_equals_ext_reference_through_ext_chain_run_called_directly(a, kind):
    a.ref_run.value = True
    a.ref_buttons[kind].click()
    a.settle()
    assert statuses(a) == ["CURRENT"] * 9
    st = a.store.state
    b9 = a.ctrl.result("B9")
    f_key = next(k for k in b9.derived if k.endswith("fit.f_hz"))
    a_key = next(k for k in b9.derived if k.endswith("fit.amplitude_m"))
    rs = ER.reference_scenario(kind, architecture="iq", scene="single", scale="lab", with_if=False)       # the engine's own reference scenario, no lab layer
    assert rs.name == A.REFERENCE_PRESETS[kind]
    assert L.block_hashes(st) == L.block_hashes(L.preset_state(rs.name).with_mode("integrated"))              # the lab state IS that scenario
    ev = EC.evaluate(EC.run(rs.scenario))                                                                     # direct engine call (ext_chain.run -> ext_chain.evaluate)
    step = next(k for k, v in ev.steps.items() if "frequency_hz" in v.errors)
    err = ev.steps[step].errors
    truth = dict(rs.oscillation)
    assert abs((b9.derived[f_key].value - truth["f_m_hz"]) - err["frequency_hz"]) <= 1e-12 * truth["f_m_hz"] + 1e-15, (kind, b9.derived[f_key].value, err)
    assert abs((b9.derived[a_key].value - truth["x_r_m"]) - err["amplitude_m"]) <= 1e-12 * truth["x_r_m"] + 1e-18, (kind, b9.derived[a_key].value, err)
    assert truth["f_m_hz"] == 0.2 and truth["R_mean_m"] == 1.5 and truth["x_r_m"] == 0.003                    # the researcher's case
    assert b9.derived[f_key].kind == "estimate"
    a.reset()
    a.ctrl.widget_by_tag("ctl:scale").value = "scaled_educational"
    a.settle()


# ---------------------------------------------------------------------------------------------------------------- R03
def test_a_scene_without_an_enabled_target_is_refused_by_name_in_scope_3_as_in_scope_4(a):
    a.store.set("targets[t1].enabled", False)                                                                # the only target
    a.settle()
    s3, s4 = a.ctrl.block_status("B3"), a.ctrl.block_status("B4")
    t3, t4 = a.ctrl._status_text("B3", s3), a.ctrl._status_text("B4", s4)
    assert (s3, s4) == ("REFUSED", "REFUSED") and t3.startswith("targets:") and t4.startswith("targets:") and "no enabled target" in t3 and "no enabled target" in t4
    assert "ValueError" not in t3 and "zero-size" not in t3                                                  # was: 'ValueError: zero-size array to reduction operation minimum which has no identity'
    assert "targets: the scene has no enabled target" in plain(a.ctrl.bars["B3"].badge.value) and "targets" in a.status_summary()["reasons"]["B3"]
    assert a.ctrl.result("B3") is None or a.ctrl.block_status("B3") == "REFUSED"                            # nothing is shown as current
    assert all(a.ctrl.block_status(b) in ("REFUSED", "NOT_EVALUATED") for b in ("B3", "B4", "B5", "B9"))
    a.store.set("targets[t1].enabled", True)                                                                 # the refusal is not sticky
    a.settle()
    a.ctrl.run()
    assert statuses(a) == ["CURRENT"] * 9


# ---------------------------------------------------------------------------------------------------------------- P02
def test_every_scope_says_the_same_isolated_rule_only_the_block_studied_changes(a):
    a.store.set("mode", "isolated")
    a.settle()
    for blk in ("B7", "B8", "B9"):                                                                           # the mode chip of scopes 7-9 (lab_view_c) used to say 'and what follows change'
        txt = plain(a.panels[blk].mode_html.value)
        assert "ISOLATED" in txt and "only this block changes" in txt and "what follows" not in txt, (blk, txt)
    a.store.set("mode", "integrated")
    a.settle()
    for blk in ("B7", "B8", "B9"):
        assert "every upstream block is yours" in plain(a.panels[blk].mode_html.value) and "what follows" not in plain(a.panels[blk].mode_html.value)
    # one rule, three places: the shell note, the lab_core graph, and the figures that really move
    assert "changes ONLY that block" in A.MODE_NOTES["isolated"] and L.invalidated_blocks("adc.n_bits", "isolated") == ("B8",)
