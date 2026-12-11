"""C2c FIX PASS 1 (campaign C, review findings C2c-REV-01 ... 04). SYNTHETIC.

REV-01  an f_s that is not commensurate with the chirp period (typically after a drag of the logarithmic f_s slider) makes the exact acquisition editors refuse: the compute layer
        (lab_compute_c.acquisition_commensurability) and the scope-9 panel now SAY so and name the way back (a whole N_c in 'samples per chirp' or a round f_s). Nothing is rounded.
REV-02  the 'chirps_analysed' row of the five-group table counts REPETITIONS T_rep (the slow-time length M), not chirps: its note says so (triangle: 2 chirps per repetition).
REV-03  when B9 is REFUSED for the current configuration, the five-group table names that refusal instead of 'press Run'.
REV-04  'samples per chirp' is N_c (M stays the number of chirps / repetitions of the slow-time record).

ORACLES (independent of the code under test): the closed form x = f_s T_chirp_period (T_chirp_period = T_rep / chirps per repetition: 2 for a triangle, else 1) with the exactness rule
|x - round(x)| <= 8 eps max(1, |x|) (DERIVED in lab_core._ACQ_INTEGER_RTOL: <= 4 correctly rounded operations on <= 3 decimal inputs, doubled for second-order terms; restated here as a
number, not imported); the editors' own accept / refuse behaviour; the closed form floor(n / (f_s T_rep)) of the repetitions; the engine's named refusal of B9 read from an INDEPENDENT
runner (test_lab_view_c_common.oracle_run)."""
import math

import numpy as np
import pytest

import test_lab_view_c_common as H
from fmcwsim import lab_compute_c as K
from fmcwsim import lab_core as L
from fmcwsim import lab_text_c as T
from fmcwsim import lab_ui as U

pytestmark = pytest.mark.filterwarnings("ignore")
EPS = float(np.finfo(float).eps)
RTOL_WHOLE = 8.0 * EPS                     # DERIVED (see the module docstring): the editors' exactness rule
DRAGGED_FS = 8572.15444190086              # one rail position of the logarithmic f_s slider (build_lab/C2c/verify/v_slider_editor_probe.out.txt)
CHIRPED = ["ref_sawtooth_iq_single_scaled_if", "ref_triangle_iq_single_scaled_if", "ref_sfcw_iq_single_scaled_if"]


def t_chirp_period(g):
    return g.t_rep_s / (2 if g.kind == "triangle" else 1)


def t_ramp(g):
    return g.chirp_s if g.kind in ("sawtooth", "triangle") else g.t_rep_s


def whole(x):
    return abs(x - round(x)) <= RTOL_WHOLE * max(1.0, abs(x))


def accepted(st, editor, value):
    try:
        K.apply_acquisition(st, editor, value)
        return True
    except L.LabRefusal:
        return False


# ============================================================================================================ REV-01 (compute)
@pytest.mark.parametrize("preset", CHIRPED)
@pytest.mark.parametrize("fs", [8000.0, DRAGGED_FS, 7999.5, 10 ** 3.95])
def test_commensurability_follows_the_closed_form_and_the_editors_behaviour(preset, fs):
    st = L.set_fields(L.preset_state(preset), {"record.n_samples": 5000, "record.fs_hz": fs})
    g = st.generator
    x = fs * t_chirp_period(g)
    c = K.acquisition_commensurability(st)
    assert c["commensurate"] is whole(x) and c["samples_per_chirp_period"] == pytest.approx(x, rel=4 * EPS)
    if c["commensurate"]:
        assert c["note"] == ""
        assert all(accepted(st, "n_chirps", float(k)) for k in range(50, 61))                  # every K in a range of record lengths inside the domain is met exactly
    else:
        with pytest.raises(L.LabRefusal) as e:
            K.apply_acquisition(st, "n_chirps", 1.0)
        assert e.value.parameter == "n_chirps"
        note = c["note"]
        assert "not commensurate" in note and repr(fs) in note and "samples per chirp" in note and "N_c" in note and "Nothing is rounded" in note
        assert repr(t_chirp_period(g) / t_ramp(g)) in note                                     # the ratio that decides whether a whole N_c restores commensurability


def test_a_whole_n_c_restores_a_commensurate_fs_and_the_editors_work_again():
    """Triangle and SFCW: T_chirp_period = T_ramp, every whole N_c restores. Sawtooth with idle time (T_chirp_period / T_ramp = 1.225 = 49 / 40): N_c = 86 does not, N_c = 80 does
    (f_s T_chirp_period = 98, closed form)."""
    for preset, n_c in (("ref_triangle_iq_single_scaled_if", 86), ("ref_sfcw_iq_single_scaled_if", 86), ("ref_sawtooth_iq_single_scaled_if", 80)):
        st = L.set_fields(L.preset_state(preset), {"record.n_samples": 5000, "record.fs_hz": DRAGGED_FS})
        assert K.acquisition_commensurability(st)["commensurate"] is False and not accepted(st, "n_chirps", 40.0)
        back = K.apply_acquisition(st, "samples_per_chirp", float(n_c))
        assert back.record.fs_hz == n_c / t_ramp(back.generator)                                  # the editor WRITES the authoritative field (exact)
        assert K.acquisition_commensurability(back)["commensurate"] is True and accepted(back, "n_chirps", 40.0), preset
    saw = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"record.n_samples": 5000, "record.fs_hz": DRAGGED_FS})
    assert K.acquisition_commensurability(K.apply_acquisition(saw, "samples_per_chirp", 86.0))["commensurate"] is False     # 86 x 1.225 = 105.35: still not whole (said by the note)


def test_a_cw_record_has_no_chirp_period_to_be_commensurate_with():
    st = L.set_field(L.preset_state(H.CWI), "record.fs_hz", 40.5)
    assert dict(K.acquisition_commensurability(st)) == {"commensurate": None, "samples_per_chirp_period": None, "note": ""}
    with pytest.raises(L.LabRefusal):
        K.acquisition_commensurability("not a state")


# ============================================================================================================ REV-02 (compute)
def test_the_triangle_chirps_analysed_row_counts_repetitions_and_says_so():
    st = H.preset(H.TRI, ("record.n_samples", 5000))
    g, rec = st.generator, st.record
    tab = K.acquisition_table(st, H.oracle_run(st))
    g1, g2 = tab[K.ACQUISITION_GROUPS[0]], tab[K.ACQUISITION_GROUPS[1]]
    assert g1["chirps_in_record"].value == pytest.approx(rec.n_samples / (rec.fs_hz * g.chirp_s), rel=4 * EPS) == 62.5      # chirps (2 per repetition)
    row = g2["chirps_analysed"]
    assert row.value == math.floor(rec.n_samples / (rec.fs_hz * g.t_rep_s)) == 31 and g2["t_rep_s"].value == g.t_rep_s     # complete repetitions T_rep
    assert "repetitions T_rep" in row.note and "slow-time length M" in row.note and "2 chirps" in row.note and "NOT the number of chirps" in row.note
    assert "complete chirps" not in row.note


# ============================================================================================================ REV-04 (text)
def test_samples_per_chirp_is_n_c_and_m_stays_the_slow_time_count():
    tip = K.ACQUISITION_EDITORS["samples_per_chirp"][2]
    assert tip.startswith("N_c = f_s T_ramp") and "M " not in tip and "M =" not in tip
    sc = T.scope_text("S9")
    t = " ".join(sc.interpretation)
    assert "'samples per chirp' N_c writes record.fs_hz = N_c / T_ramp" in t and "is N_c = f_s T_ramp" in t
    assert "samples per chirp' M" not in t and "M = f_s T_ramp" not in t and "M / T_ramp" not in t
    assert "1/(M T_rep)" in t and "M T_rep" in t                                                         # M keeps its slow-time meaning
    assert "not commensurate" in t and "never rounded" in t                                              # REV-01 in the scope text


# ============================================================================================================ REV-01 / REV-03 (view, real widgets, manual debouncer)
def test_the_panel_says_why_the_editors_refuse_after_a_dragged_fs_and_how_to_restore():
    lab = H.make_lab("S9")
    p, store = lab.panel, lab.store
    assert p.acq_comm_html.layout.display == "none" and p.acq_comm_html.value == ""
    store.set("record.fs_hz", DRAGGED_FS)                                                             # what one drag of the f_s slider writes (the same field)
    lab.settle()
    txt = H.html_text(p.acq_comm_html.value)
    assert p.acq_comm_html.layout.display == "" and "not commensurate" in txt and "samples per chirp" in txt
    assert txt == H.html_text(U.chip_html("INFO", K.acquisition_commensurability(p.effective_state())["note"]))     # the panel shows the compute layer's note, nothing else
    assert store.state.record.fs_hz == DRAGGED_FS                                                     # nothing was rounded
    p.acq_rows["samples_per_chirp"][0].value = 80.0                                                   # sawtooth: 80 x 1.225 = 98 (whole)
    lab.settle()
    assert store.state.record.fs_hz == 8000.0 and p.acq_comm_html.layout.display == "none" and p.acq_comm_html.value == ""
    n0 = store.state.record.n_samples
    p.acq_rows["n_chirps"][0].value = 60.0
    assert store.state.record.n_samples == 60 * 98 != n0 and "REFUSED" not in p.acq_rows["n_chirps"][1].value


def test_a_refused_b9_is_named_in_the_five_group_table_not_press_run():
    """40 chirps (n = 3920, T_obs = 0.49 s) give f T_obs < 1 period of the oscillation: the engine REFUSES B9 (a legitimate named refusal). The table rows must name it."""
    lab = H.make_lab("S9")
    p, ctrl = lab.panel, lab.ctrl
    p.acq_rows["n_chirps"][0].value = 40.0
    lab.settle()
    if p.status() in ("NOT_COMPUTED", "STALE"):
        ctrl.run(p.block)
        lab.settle()
    assert p.status() == "REFUSED" and not p.fresh()
    txt = H.html_text(p.acq_table_html.value)
    b9 = H.oracle_run(p.effective_state()).blocks["B9"]                                              # the independent runner: the engine's named refusal
    assert b9.status == "REFUSED"
    reason = b9.reasons[0].text
    assert "needs a current B9 result" not in txt and "press Run" not in txt
    assert "no B9 result for this configuration: REFUSED" in txt and H.html_text(reason) in txt and b9.reasons[0].parameter in txt
    i = txt.find("analysed_duration_s")
    assert i >= 0 and "NOT_EVALUATED" in txt[i:i + 80]                                                # no number shown for the analysed record


def test_a_stale_result_still_asks_for_a_run():
    lab = H.make_lab("S9")
    st0 = lab.store.state
    lab.store.set("dsp.window", "blackman" if st0.dsp.window != "blackman" else "hann")
    assert lab.panel.status() in ("STALE", "NOT_COMPUTED")
    assert "needs a current B9 result (press Run / Update of scope 9)" in H.html_text(lab.panel.acq_table_html.value)
