"""VAL3 (review ped-recheck-F06, interface weight), in-process with the REAL ipywidgets objects (the 'manual' debouncer). What the learner sees first:
  1. an INACTIVE control is HIDDEN with its reason listed, never greyed (a control a REFUSED finding implicates stays visible and flagged);
  2. scopes 6, 8, 9 (and 7) show an 'Essential' group of at most lab_ui.ESSENTIAL_MAX controls, open, and every other control under ONE collapsed 'Advanced parameters' accordion;
  3. a plot tab exists only for a plot the configuration can PRODUCE (no empty 'not requested' tab); the others are listed with the reason, and a plot that is only refused keeps its tab.
Expected values: the registry's own `when` conditions (lab_core.specs), the TEXT layer's independent support table lab_text_c.S9_PLOT_SUPPORT, closed forms. SYNTHETIC."""
import sys
from pathlib import Path
from types import SimpleNamespace

import ipywidgets as W
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import test_lab_view_b_common as BHW  # noqa: E402
import test_lab_view_c_common as H  # noqa: E402
from fmcwsim import lab_app as APP  # noqa: E402
from fmcwsim import lab_compute_b as KB  # noqa: E402
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_c as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_b as VB  # noqa: E402
from fmcwsim import lab_view_c as V  # noqa: E402

SCALED = L.default_state("scaled_educational")
NOIF = L.set_field(SCALED, "record.n_samples", 5000)                  # the scaled default: the IF chain DISABLED (the learner ticks 'enabled'), a short record


def shown(row) -> bool:
    return not row.hidden and row.box.layout.display != "none"


# ============================================================================================================ the essential groups
def test_the_essential_groups_hold_at_most_eight_real_controls():
    assert U.ESSENTIAL_MAX == 8
    for sc in ("S7", "S8", "S9"):
        ess = V.ESSENTIAL_CONTROLS[sc]
        assert 1 <= len(ess) <= 8 and len(set(ess)) == len(ess)
        assert set(ess) <= {s.path for s in K.controls(sc, SCALED)}, sc                      # every essential control is a real field of the compute layer's registry
    ess = VB.ESSENTIAL_CONTROLS["B6"]
    assert 1 <= len(ess) <= 8 and set(ess) <= {s.path for s in KB.controls("B6", SCALED)}


def test_a_ninth_essential_control_is_refused_by_name(monkeypatch):
    nine = tuple(s.path for s in K.controls("S9", SCALED))[:9]
    monkeypatch.setattr(V, "ESSENTIAL_CONTROLS", {"S9": nine})
    with pytest.raises(L.LabRefusal) as exc:
        H.make_lab("S9", H.preset(H.SAW), start=False)
    assert exc.value.parameter == "essential" and "at most 8" in str(exc.value)


@pytest.mark.parametrize("scope", ("S7", "S8", "S9"))
def test_the_open_part_of_a_scope_is_the_essential_group_and_the_rest_is_one_collapsed_accordion(scope):
    lab = H.make_lab(scope, H.preset(H.SAW) if scope == "S9" else NOIF, start=False)
    p = lab.panel
    acc = p.advanced_acc
    assert acc is not None and acc.selected_index is None and acc.get_title(0).startswith("Advanced parameters (")
    inside = {id(w) for g in acc.children[0].children for w in U.walk(g)}
    ess = set(V.ESSENTIAL_CONTROLS[scope])
    for path, row in p.control_rows.items():
        # an essential row is NOT inside the accordion, every other row is
        assert (id(row.box) in inside) == (path not in ess), path
    open_rows = [r for pth, r in p.control_rows.items() if pth in ess and not r.hidden]
    assert len(open_rows) <= U.ESSENTIAL_MAX
    adv = [r for pth, r in p.control_rows.items() if pth not in ess]
    n_shown = sum(1 for r in adv if not r.hidden)
    assert f"({n_shown} shown" in acc.get_title(0) and (len(adv) - n_shown == 0 or f"{len(adv) - n_shown} hidden" in acc.get_title(0))


def test_scope_6_has_the_same_essential_advanced_layout():
    w = BHW.World(blocks=("B6",), start=False)
    p = w.panels["B6"]
    ess = VB.ESSENTIAL_CONTROLS["B6"]
    assert p.advanced_acc is not None and p.advanced_acc.selected_index is None
    inside = {id(x) for g in p.advanced_acc.children[0].children for x in U.walk(g)}
    for path, row in p.rows.items():
        assert (id(row.box) in inside) == (path not in ess), path
    assert len([pth for pth in ess if not p.rows[pth].hidden]) <= U.ESSENTIAL_MAX
    assert set(p.rows) == {s.path for s in KB.controls("B6", w.state)}                           # nothing lost: the accordion plus the essential group hold every control


# ============================================================================================================ hidden, not greyed
@pytest.mark.parametrize("scope", ("S7", "S8", "S9"))
def test_every_inactive_control_is_hidden_with_its_reason_and_every_other_is_shown(scope):
    lab = H.make_lab(scope, H.preset(H.SAW) if scope == "S9" else NOIF, start=False)
    p = lab.panel
    st = p.effective_state()
    inactive, flagged = K.control_states(scope, st)
    gate = set(p._apply_enabled_gate(st))
    assert set(inactive) | gate <= {pth for pth, r in p.control_rows.items() if r.hidden}
    assert {pth for pth, r in p.control_rows.items() if r.hidden} == set(inactive) | gate        # nothing else is hidden
    for pth, r in p.control_rows.items():
        assert (r.box.layout.display == "none") == (pth in set(inactive) | gate), pth
    for pth in inactive:
        assert pth in p.disabled_html.value or pth in gate                                        # the reason is listed (the gate's 18 are behind the one 'enabled' box)
    assert (p.disabled_html.layout.display == "none") == (not (set(inactive) | set(flagged)) - gate)               # the list is the last section INSIDE the collapsed Advanced accordion
    assert any(w is p.disabled_html for g in p.advanced_acc.children[0].children for w in U.walk(g))


def test_hidden_controls_return_when_the_choice_that_hid_them_changes_scope_8():
    lab = H.make_lab("S8", H.preset(H.SAW), start=False)
    p, rows = lab.panel, lab.panel.control_rows
    assert p.effective_state().adc.dither_amplitude_lsb == 0.0 and p.effective_state().adc.jitter_sigma_s == 0.0
    for pth in ("adc.dither_subtractive", "adc.impairment_seed"):                                 # registry rule: no dither / no jitter -> nothing to subtract, seed unused
        assert not shown(rows[pth]) and f"<code>{pth}</code>" in p.disabled_html.value
    lab.store.set("adc.dither_amplitude_lsb", 0.5)
    for pth in ("adc.dither_subtractive", "adc.impairment_seed"):
        assert shown(rows[pth]) and f"<code>{pth}</code>" not in p.disabled_html.value, pth
    assert "adc.dither_subtractive" in {pth for pth, r in rows.items() if not r.hidden} and "2 hidden" not in p.advanced_acc.get_title(0)
    lab.store.set("adc.dither_amplitude_lsb", 0.0)
    assert not shown(rows["adc.dither_subtractive"]) and not shown(rows["adc.impairment_seed"])


def test_hidden_controls_return_when_the_choice_that_hid_them_changes_scope_9_route():
    lab = H.make_lab("S9", H.preset(H.SAW), start=False)
    rows = lab.panel.control_rows
    assert not shown(rows["dsp.stft_hop"]) and not shown(rows["dsp.iq_imbalance_correction"])    # route fmcw_displacement: neither applies
    lab.store.set("dsp.route", "range_doppler")
    assert shown(rows["dsp.iq_imbalance_correction"]) and not shown(rows["dsp.stft_hop"])
    lab.store.set("dsp.route", "stft_ridge")
    assert shown(rows["dsp.stft_hop"]) and shown(rows["dsp.stft_segment_length"]) and not shown(rows["dsp.iq_imbalance_correction"])


def test_scope_6_hides_the_fields_of_the_mixer_model_that_is_not_selected_and_lists_them():
    w = BHW.World(blocks=("B6",), start=False)
    p, rows = w.panels["B6"], w.panels["B6"].rows
    assert w.state.mixer.model == "multiplier"
    assert shown(rows["mixer.k_m_per_v"]) and shown(rows["mixer.lo_amplitude_v"]) and not shown(rows["mixer.conversion_gain_db"])      # closed form: the registry `when` of each field
    assert "mixer.conversion_gain_db" in p.hidden_html.value and p.hidden_html.layout.display != "none"
    assert not shown(rows["mixer.if_impedance_ohm"]) and "mixer.if_impedance_ohm" in p.hidden_html.value        # active but without effect until the model is conversion_gain (lab_ui.NO_EFFECT_RULES): hidden too
    w.store.set("mixer.model", "conversion_gain")
    assert shown(rows["mixer.if_impedance_ohm"])
    assert shown(rows["mixer.conversion_gain_db"]) and not shown(rows["mixer.k_m_per_v"]) and not shown(rows["mixer.lo_amplitude_v"])
    assert "mixer.k_m_per_v" in p.hidden_html.value and "mixer.conversion_gain_db" not in p.hidden_html.value
    # a hidden control is still a REAL field: its widget holds the state value and is disabled (never a decoration)
    assert rows["mixer.k_m_per_v"].widget.disabled and rows["mixer.k_m_per_v"].widget.value == w.state.mixer.k_m_per_v


def test_the_noise_group_of_scope_6_follows_the_noise_mode():
    w = BHW.World(blocks=("B6",), start=False)
    rows = w.panels["B6"].rows
    noise_fields = ("mixer.noise_seed", "mixer.noise_additive_density_v2_hz", "mixer.noise_additive_band_hz", "mixer.noise_stage4_budget")
    assert w.state.mixer.noise_mode == "off" and all(not shown(rows[f]) for f in noise_fields)   # registry: they act only for envelope / rf
    w.store.set("mixer.noise_mode", "envelope")
    assert all(shown(rows[f]) for f in noise_fields)
    w.store.set("mixer.noise_mode", "off")
    assert all(not shown(rows[f]) for f in noise_fields)


def test_a_control_a_refusal_implicates_stays_visible_and_flagged():
    st = L.set_fields(H.preset(H.CWI), [("dsp.route", "range_doppler")])                          # CW has no range-Doppler processing: REFUSED, parameter dsp.route
    lab = H.make_lab("S9", st, start=False)
    p = lab.panel
    inactive, flagged = K.control_states("S9", p.effective_state())
    assert "dsp.route" in flagged and "dsp.route" not in inactive and set(inactive).isdisjoint(flagged)
    for pth in flagged:
        assert shown(p.control_rows[pth]), pth
        assert f"<code>{pth}</code>" in p.disabled_html.value                                      # listed as flagged, not hidden
    assert K.disabled_controls("S9", p.effective_state()) == {**inactive, **flagged}


def test_a_group_box_is_hidden_exactly_while_all_its_rows_are_hidden():
    lab = H.make_lab("S7", NOIF, start=False)
    p = lab.panel
    assert p._group_boxes
    for gb, rows in p._group_boxes:
        assert (gb.layout.display == "none") == all(r.hidden for r in rows)
    lab.store.set("if_chain.enabled", True)
    for gb, rows in p._group_boxes:
        assert (gb.layout.display == "none") == all(r.hidden for r in rows)
    assert not shown(p.control_rows["if_chain.hpf_fc_hz"]) and shown(p.control_rows["if_chain.lpf_fc_hz"]) and shown(p.control_rows["if_chain.output_tolerance_v"])      # hpf off: its fields stay hidden after 'enabled'
    lab.store.set("if_chain.hpf_enabled", True)
    assert shown(p.control_rows["if_chain.hpf_fc_hz"])


def test_set_hidden_keeps_every_reason_and_shows_the_row_only_when_none_is_left():
    lab = H.make_lab("S8", H.preset(H.SAW), start=False)
    r = lab.panel.control_rows["adc.n_bits"]
    seen = []
    r.on_visibility(lambda row: seen.append(row.hidden))
    assert shown(r) and r.set_hidden("a", "first reason") is True and r.box.layout.display == "none"
    assert r.set_hidden("b", "second reason") is False and r.hidden_by == {"a": "first reason", "b": "second reason"}
    assert r.set_hidden("a", None) is False and r.box.layout.display == "none" and r.hidden        # 'b' still hides it
    assert r.set_hidden("b", "") is True and r.box.layout.display == "" and not r.hidden
    assert seen[0] is True and seen[-1] is False


# ============================================================================================================ tabs a configuration can fill
def test_scope_7_offers_only_the_theory_tabs_until_the_if_chain_is_enabled():
    lab = H.make_lab("S7", NOIF, start=False)
    p = lab.panel
    assert not p.effective_state().if_chain.enabled
    assert p.tab_ids == K.S7_THEORY_PLOTS and [p.tabs.get_title(i) for i in range(3)] == [V.TAB_TITLES[x] for x in K.S7_THEORY_PLOTS]
    assert len(p.tabs.children) == 3 and p.tab_ids[p.tabs.selected_index] == "s7_response"
    off = [x for x in p.plot_ids if x not in K.S7_THEORY_PLOTS]
    assert len(off) == 5
    text = H.html_text(p.not_offered_html.value)
    for x in off:
        assert V.TAB_TITLES[x] in text and "no IF chain" in text
    assert p.not_offered_html.layout.display != "none" and "(5)" in text and not isinstance(p.not_offered_html, W.Accordion)        # one short note, not an extra accordion header
    with pytest.raises(L.LabRefusal) as exc:
        p.show("s7_waveform")
    assert exc.value.parameter == "plot_id" and "not offered" in str(exc.value) and "no IF chain" in str(exc.value)
    lab.store.set("if_chain.enabled", True)                                                       # every tab is offered once the chain exists; the selected plot stays selected
    assert p.tab_ids == p.plot_ids and len(p.tabs.children) == 8 and p.tab_ids[p.tabs.selected_index] == "s7_response" and p.slots["s7_response"].active
    assert p.not_offered_html.layout.display == "none" and p.not_offered_html.value == ""
    p.show("s7_waveform")
    assert p.slots["s7_waveform"].active and not p.slots["s7_response"].active
    lab.store.set("if_chain.enabled", False)                                                      # back: the selected plot is gone, the panel falls back to its opening plot
    assert p.tab_ids == K.S7_THEORY_PLOTS and p.tab_ids[p.tabs.selected_index] == "s7_response"
    assert p.slots["s7_response"].active and not p.slots["s7_waveform"].active


def expected_s9_tabs(st):
    """The tabs scope 9 must offer, from the TEXT layer's own support table (independent of the compute layer's)."""
    out = []
    for pid in T.S9_PLOT_SUPPORT:
        sup = T.S9_PLOT_SUPPORT[pid]
        if st.generator.kind in sup.waveforms and st.dsp.route in sup.routes:
            out.append(pid)
    return tuple(out)


@pytest.mark.parametrize("name, route", [(H.SAW, None), (H.TRI, None), (H.SFI, None), (H.CWI, None), (H.SAW, "range_doppler"), (H.SAW, "range_time"), (H.SAW, "stft_ridge"), (H.SAW, "none"),
                                         (H.CWI, "cw_sidebands")])
def test_scope_9_offers_exactly_the_plots_the_waveform_and_the_route_define(name, route):
    st = H.preset(name) if route is None else L.set_fields(H.preset(name), [("dsp.route", route)] + ([("dsp.stft_segment_length", 512), ("dsp.stft_hop", 256)] if route == "stft_ridge" else []))
    lab = H.make_lab("S9", st, start=False)
    p = lab.panel
    want = expected_s9_tabs(p.effective_state())
    assert p.tab_ids == (want or (p.plot_ids[0],)) and len(p.tabs.children) == len(p.tab_ids)
    assert p.tab_ids[p.tabs.selected_index] == p.initial_plot()
    for pid in p.plot_ids:
        if pid not in p.tab_ids:
            assert V.TAB_TITLES[pid] in H.html_text(p.not_offered_html.value)
            with pytest.raises(L.LabRefusal):
                p.show(pid)


def test_scope_9_gains_and_loses_tabs_with_the_route_and_keeps_the_selected_plot():
    lab = H.make_lab("S9", H.preset(H.SAW), start=False)
    p = lab.panel
    assert p.tab_ids == expected_s9_tabs(p.effective_state()) and "s9_rd_map" not in p.tab_ids and "s9_cfar" not in p.tab_ids
    p.show("s9_doppler")
    lab.store.set("dsp.route", "range_doppler")
    assert {"s9_rd_map", "s9_cfar"} <= set(p.tab_ids) and "s9_displacement" not in p.tab_ids and p.tab_ids == expected_s9_tabs(p.effective_state())
    assert p.tab_ids[p.tabs.selected_index] == "s9_doppler" and p.slots["s9_doppler"].active                  # still offered: still selected
    lab.store.set("dsp.route", "fmcw_displacement")
    assert p.tab_ids == expected_s9_tabs(p.effective_state()) and p.tab_ids[p.tabs.selected_index] == "s9_doppler"
    p.show("s9_displacement")
    lab.store.set("dsp.route", "range_doppler")                                                   # the selected plot is not offered any more: the opening plot
    assert p.tab_ids[p.tabs.selected_index] == p.initial_plot() and p.slots[p.initial_plot()].active and not p.slots["s9_displacement"].active


def test_scope_8_without_an_adc_offers_one_tab_that_says_why():
    lab = H.make_lab("S8", H.preset(H.SAW), start=False)
    p = lab.panel
    assert p.tab_ids == p.plot_ids                                                                # the ADC is on: five tabs
    lab.store.set("adc.enabled", False)
    assert p.tab_ids == (p.plot_ids[0],) and len(p.tabs.children) == 1
    assert "no ADC" in H.html_text(p.not_offered_html.value) and V.TAB_TITLES["s8_error"] in H.html_text(p.not_offered_html.value)
    lab.store.set("adc.enabled", True)
    assert p.tab_ids == p.plot_ids


# ============================================================================================================ the compute layer's declarations
def test_offered_plots_is_total_never_empty_and_refuses_an_unknown_scope():
    for name in (H.SAW, H.TRI, H.SFI, H.CWI):
        for route in ("none", "fmcw_displacement", "range_doppler", "cw_displacement"):
            st = L.set_fields(H.preset(name), [("dsp.route", route)])
            for sc in ("S7", "S8", "S9"):
                off = K.offered_plots(sc, st)
                assert tuple(off) == K.plot_ids(sc) and any(ok for ok, _ in off.values())
                assert all(isinstance(why, str) for _, why in off.values())
    with pytest.raises(L.LabRefusal) as exc:
        K.offered_plots("S10", H.preset(H.SAW))
    assert exc.value.parameter == "scope"


def test_offered_plots_of_scope_7_follows_the_if_chain_switch_and_nothing_else():
    st = H.preset(H.SAW)
    on = L.set_field(st, "if_chain.enabled", True)
    off = L.set_field(st, "if_chain.enabled", False)
    assert all(ok for ok, _ in K.offered_plots("S7", on).values())
    assert {p for p, (ok, _) in K.offered_plots("S7", off).items() if ok} == set(K.S7_THEORY_PLOTS)
    assert all("no IF chain" in why for p, (ok, why) in K.offered_plots("S7", off).items() if not ok)


def test_control_states_partition_the_disabled_controls():
    for name in (H.SAW, H.CWI, H.SFI):
        for sc in ("S7", "S8", "S9"):
            st = H.preset(name)
            inactive, flagged = K.control_states(sc, st)
            assert set(inactive).isdisjoint(flagged)
            assert K.disabled_controls(sc, st) == {**inactive, **flagged} and K.inactive_controls(sc, st) == inactive
            assert set(flagged) <= set(L.validate(st).disabled_controls())                          # flagged = exactly what the validation implicates (restricted to this scope)
            for pth in inactive:                                                                    # the reason is the registry's own, or the cross-block rule's
                assert inactive[pth].startswith("inactive")


# ============================================================================================================ the shell
def test_the_oscilloscope_pull_of_a_plot_without_a_tab_is_declined_not_raised():
    lab = H.make_lab("S7", NOIF, start=False)
    shell = SimpleNamespace(panels={"B7": lab.panel})
    assert APP.LabApp._pull(shell, "B7", "s7_waveform") is False                                   # no IF chain: nothing to pull
    assert APP.LabApp._pull(shell, "B7", "s7_response") is True and lab.panel.slots["s7_response"].active
    lab.store.set("if_chain.enabled", True)
    assert APP.LabApp._pull(shell, "B7", "s7_waveform") is True and lab.panel.slots["s7_waveform"].active


# ============================================================================================================ more of the same contract (found by the mutation run)
def test_the_hidden_list_is_itself_hidden_when_nothing_is_hidden_scope_8():
    lab = H.make_lab("S8", H.preset(H.SAW), start=False)
    p = lab.panel
    assert p.disabled_html.layout.display != "none" and "adc.clock" in p.disabled_html.value
    lab.store.set("adc.dither_amplitude_lsb", 0.5)
    lab.store.set("record.oversample", 4)                                                           # jitter needs a dense analog record (the validation refuses it below 4) ...
    lab.store.set("record.t0_s", 1e-3)                                                              # ... and 3 guard samples before t0 (t0 >= 9.4e-5 s here)
    lab.store.set("adc.jitter_sigma_s", 1e-6)
    inactive, flagged = K.control_states("S8", p.effective_state())
    assert inactive == {} and flagged == {}                                                         # dither on, jitter on, I/Q record: every field of the converter acts
    assert p.disabled_html.value == "" and p.disabled_html.layout.display == "none"
    assert all(shown(r) for r in p.control_rows.values())


def test_a_field_made_inactive_by_another_block_is_hidden_and_listed_scope_7():
    on = L.set_field(NOIF, "if_chain.enabled", True)
    lab = H.make_lab("S7", on, start=False)
    p = lab.panel
    why = K.inactive_controls("S7", p.effective_state())
    assert "if_chain.settling_policy" in why and why["if_chain.settling_policy"].startswith("inactive: the SFCW dwell")          # a sawtooth has no dwell steps (cross-block rule)
    assert not shown(p.control_rows["if_chain.settling_policy"]) and "<code>if_chain.settling_policy</code>" in p.disabled_html.value
    sf = H.make_lab("S7", L.set_field(H.preset(H.SFI), "if_chain.enabled", True), start=False).panel
    assert shown(sf.control_rows["if_chain.settling_policy"]) and "<code>if_chain.settling_policy</code>" not in sf.disabled_html.value


def test_a_route_the_waveform_does_not_define_keeps_the_tabs_of_that_waveform_with_the_named_refusal():
    st = L.set_fields(H.preset(H.CWI), [("dsp.route", "range_doppler")])                           # CW has no range-Doppler route: REFUSED, parameter dsp.route
    p = H.make_lab("S9", st, start=False).panel
    cw_plots = tuple(pid for pid, sup in T.S9_PLOT_SUPPORT.items() if "cw" in sup.waveforms)       # the text layer's own table: the plots a CW record can have
    assert p.tab_ids == cw_plots and cw_plots
    for pid in p.tab_ids:                                                                           # refused, not 'cannot be produced': the tab stays and says why
        ok, status, par, _ = K.plot_availability(pid, p.effective_state())
        assert (ok, status, par) == (False, "REFUSED", "dsp.route"), pid
    for pid in set(p.plot_ids) - set(cw_plots):
        assert pid not in p.tab_ids and V.TAB_TITLES[pid] in H.html_text(p.not_offered_html.value)


def test_a_ninth_essential_control_of_scope_6_is_refused_by_name(monkeypatch):
    nine = tuple(s.path for s in KB.controls("B6", SCALED))[:9]
    monkeypatch.setattr(VB, "ESSENTIAL_CONTROLS", {"B6": nine})
    with pytest.raises(L.LabRefusal) as exc:
        BHW.World(blocks=("B6",), start=False)
    assert exc.value.parameter == "essential" and "at most 8" in str(exc.value)


def test_scopes_1_to_3_hide_inactive_controls_in_their_own_panel_scope_5_keeps_the_shared_row_greyed_and_scopes_6_to_9_hide_the_row():
    """The presentation contract after I1 (researcher P2, ONE policy for scopes 1-3 and 6-9; build_lab/I1/IMPLEMENTATION_NOTES.md section 2, build_lab/B1c/IMPLEMENTATION_NOTES.md):
    (a) the CONTROL ROWS of scopes 1-5 (`lab_ui.ControlRow`, possibly shared: tx.a_in_v by scopes 1 / 2, the rx.pol_* fields by scopes 2 / 5, the target fields by scopes 2 / 3 / 4) never
        opt in to row-level hiding (`hide_inactive` False, `hidden` False): an inactive row stays disabled with its 'inactive' INFO chip, so scope 5 (and scope 4) keep the greyed policy;
    (b) scopes 1-3 HIDE an inactive control in THEIR OWN panel: the panel slot around the row (`lab_view_a._Slot`) is hidden (display 'none') with the registry's reason and listed in
        the panel's hidden-controls list; an active control that has no effect yet (the target angles without a pattern: lab_ui._control_note) is hidden the same way; every other
        slot is shown;
    (c) the hiding is panel-local: a row scope 2 hides (rx.pol_tx_state) is the SAME object scope 5 shows, visible and greyed;
    (d) scope 6 opted in to row-level hiding for every row it shows (scopes 7-9: the tests above).
    Oracle: the registry's own `when` conditions (`lab_ui._is_active`) and lab_ui's no-effect notes; the expected slot state is derived per path, never read from lab_view_a."""
    import html as _html
    from fmcwsim import lab_view_a as VA
    w = BHW.World(blocks=("B5", "B6"), start=False)
    panels_a = VA.make_panels(w.ctrl, lazy=True)
    st = w.state
    SHARED_WITH_6 = {"mixer.noise_seed"}                                                              # the one field scopes 5 and 6 share: ONE widget, hidden when scope 6 says so
    assert SHARED_WITH_6 == set(w.panels["B5"].rows) & set(w.panels["B6"].rows)
    # (a) the rows: never hidden at row level, inactive = disabled + INFO chip (scopes 1-3 and scope 5)
    n_inactive = {"B1": 0, "B2": 0, "B3": 0, "B5": 0}
    for blk, p in list(panels_a.items()) + [("B5", w.panels["B5"])]:
        for path, row in p.rows.items():
            if path.startswith("targets[") or path in SHARED_WITH_6:
                continue                                                                              # (the target editor of scope 4 hides the fields of the other motion models on its own)
            active, why = U._is_active(st, path)
            assert not row.hide_inactive and not row.hidden, (blk, path)
            if not active:
                n_inactive[blk] += 1
                assert row.widget.disabled and row.box.layout.display != "none" and "inactive" in row.chip.value, (blk, path)
    # (b) the panel slots of scopes 1-3
    n_hidden_slots = 0
    for blk, p in panels_a.items():
        assert set(p.slots) == set(p.rows), blk                                                       # every control of the panel has its slot (nothing shown outside the policy)
        assert not any(s.row.flag_status for s in p.slots.values()), blk                              # premise: no finding flags a control in the opening scene
        listed = p.hidden_html.value
        for path, s in p.slots.items():
            assert s.row is p.rows[path], (blk, path)
            active, why = U._is_active(st, path)
            reason = why if not active else (U._control_note(st, path) or None)
            assert s.hidden == bool(reason), (blk, path, reason, s.hidden_by)
            assert (s.box.layout.display == "none") == bool(reason), (blk, path)
            if reason:
                n_hidden_slots += 1
                assert list(s.hidden_by.values()) == [reason], (blk, path, s.hidden_by)
                assert f"<code>{_html.escape(path, quote=True)}</code>: {_html.escape(reason, quote=True)}" in listed, (blk, path)
            else:
                assert f"<code>{_html.escape(path, quote=True)}</code>" not in listed, (blk, path)
        assert (p.hidden_html.layout.display == "none") == (not any(s.hidden for s in p.slots.values())), blk
    # not vacuous: the opening scene (sawtooth, no pattern, scalar polarization) has inactive fields in scopes 1, 2 and 5, and hidden slots in scopes 1-3
    assert n_inactive["B1"] >= 1 and n_inactive["B2"] >= 1 and n_inactive["B5"] >= 1, n_inactive
    assert n_hidden_slots >= 3, n_hidden_slots
    # (c) panel-local: the SAME row object, hidden in scope 2, visible and greyed in scope 5
    path = "rx.pol_tx_state"
    assert not U._is_active(st, path)[0]
    row = panels_a["B2"].rows[path]
    assert row is w.panels["B5"].rows[path]
    assert panels_a["B2"].slots[path].hidden and not row.hidden and row.box.layout.display != "none" and row.widget.disabled
    # (d) scope 6
    p6 = w.panels["B6"]
    assert all(r.hide_inactive for r in p6.rows.values())                                              # scope 6 opted in for every row it shows

def test_a_path_that_is_both_inactive_and_implicated_by_a_refusal_is_flagged_not_hidden(monkeypatch):
    """The partition rule on a constructed overlap (no natural state has one): a refusal that implicates an INACTIVE field wins; the field is flagged (kept visible), never only hidden."""
    st = H.preset(H.SAW)
    assert "dsp.stft_hop" in K.inactive_controls("S9", st)                                          # route fmcw_displacement: the STFT hop is inactive
    fake = SimpleNamespace(disabled_controls=lambda: {"dsp.stft_hop": "REFUSED (dsp.stft_hop): invented refusal for the partition test"})
    real = L.validate
    monkeypatch.setattr(L, "validate", lambda state: fake)
    inactive, flagged = K.control_states("S9", st)
    assert "dsp.stft_hop" in flagged and "dsp.stft_hop" not in inactive and set(inactive).isdisjoint(flagged)
    assert K.disabled_controls("S9", st)["dsp.stft_hop"].startswith("REFUSED")
    monkeypatch.setattr(L, "validate", real)
    assert "dsp.stft_hop" in K.control_states("S9", st)[0]


def test_scope_6_hides_the_group_of_the_iq_only_fields_with_a_real_mixer():
    w = BHW.World(blocks=("B6",), start=False)
    p = w.panels["B6"]
    groups = p.advanced_acc.children[0].children
    by_title = {g.children[0].value: g for g in groups if hasattr(g, "children") and g.children}          # (the last child of the accordion is the list of hidden controls, an HTML widget)
    iq = next(g for t, g in by_title.items() if "I/Q impairments" in t)
    assert w.state.mixer.architecture == "iq" and iq.layout.display != "none"                       # the DC offsets act on an I/Q mixer
    w.store.set("mixer.architecture", "real")
    iq_rows = [p.rows["mixer.iq_dc_offset_i_v"], p.rows["mixer.iq_dc_offset_q_v"]]                  # registry: iq_* fields need architecture == iq
    assert all(r.hidden for r in iq_rows) and iq.layout.display == "none"
    assert all(not shown(p.rows[pth]) for pth in ("mixer.iq_gain_error", "mixer.iq_phase_error_rad"))   # the essential I/Q fields go too (their own group is the essential box)
    w.store.set("mixer.architecture", "iq")
    assert iq.layout.display != "none" and all(shown(r) for r in iq_rows)


def test_a_rebuild_of_the_controls_drops_the_listeners_of_the_old_groups():
    """A panel that rebuilds its controls (a scale change) must not leave the listeners of its OLD group boxes on the rows that survive the rebuild (scope 6 keeps its rows): they would grow
    with every rebuild and keep updating widgets nobody shows. Counts are independent of the code under test."""
    w = BHW.World(blocks=("B6",), start=False)

    def n_listeners():
        return sum(len(r._visibility_listeners) for r in w.ctrl.rows.values())
    w.panels["B6"].rebuild_controls()
    n0 = n_listeners()
    assert n0 > 0
    for _ in range(3):
        w.panels["B6"].rebuild_controls()
        assert n_listeners() == n0                                                                  # no growth with the number of rebuilds
    row = w.panels["B6"].rows["mixer.model"]
    mine, other = object(), object()
    row.on_visibility(lambda r: None, mine)
    row.on_visibility(lambda r: None, other)
    k = len(row._visibility_listeners)
    row.drop_visibility_listeners(mine)
    assert len(row._visibility_listeners) == k - 1 and all(getattr(f, "_lab_owner", None) is not mine for f in row._visibility_listeners)
    row.drop_visibility_listeners(other)

def test_a_synchronisation_runs_each_visibility_listener_once_not_once_per_toggled_row():
    """A route change toggles several rows of scope 9; each group box and each list of hidden controls watches many rows. Inside `visibility_batch` a listener runs ONCE at the end (before: once per
    toggled row, a burst of widget messages); the end state is the same. The counting listener is registered on every row by the test."""
    lab = H.make_lab("S9", H.preset(H.SAW), start=False)
    p = lab.panel
    calls = []
    token = object()
    fn = lambda row: calls.append(row.spec.path)
    for r in p.control_rows.values():
        r.on_visibility(fn, token)
    before = {pth: r.hidden for pth, r in p.control_rows.items()}
    lab.store.set("dsp.route", "stft_ridge")                                                       # the STFT fields appear, the displacement-only ones stay, the I/Q correction stays hidden
    toggled = [pth for pth, r in p.control_rows.items() if r.hidden != before[pth]]
    assert len(toggled) >= 2 and {"dsp.stft_hop", "dsp.stft_segment_length"} <= set(toggled)
    assert 1 <= len(calls) <= 2 < len(toggled) + 1                                                   # one run per batch (the controller's and the panel's), not one per toggled row
    for r in p.control_rows.values():
        r.drop_visibility_listeners(token)
    with U.visibility_batch():                                                                      # nested batches defer to the outermost
        with U.visibility_batch():
            p.control_rows["dsp.window"].set_hidden("x", "test")
        assert p.control_rows["dsp.window"].hidden and p.control_rows["dsp.window"].box.layout.display == "none"      # the state and the layout change at once
        p.control_rows["dsp.window"].set_hidden("x", None)
    assert shown(p.control_rows["dsp.window"])
