"""A2a FIX PASS - the oscilloscope findings of the two reviews, one test per finding, against closed forms and the registry of hand-made traces (no engine, no widget):

* ped-A2a-P01: the text of the oscilloscope says what the implementation does in isolated mode (only the block studied moves);
* ui-A2a-R07: a normalised trace has the dimensionless unit '1' (the readout prints no SI prefix on it: no 'mnorm');
* ped-A2a-P05: same unit is not same quantity (signal plane and frequency quantity of every trace; a note, not a refusal);
* ped-A2a-P06: the peak normalisation of a trace shown in dB is 'dB re peak' (y - max y), not the ratio of logarithmic values;
* ped-A2a-P04: a snapshot holds the DISPLAYED values (the real and the imaginary part are different arrays with different names);
* sci-A2a-F02: names derived from free text are accepted by lab_core (no double underscore, at most 80 characters, unique).

Oracles: numpy closed forms, lab_core's own name rules (an independent check: constructing a lab_core.Trace). Tolerances: float64 elementwise operations 1e-12 relative; array
equality exact. SYNTHETIC."""
import numpy as np
import pytest

from test_lab_app_common import SynthWorld, fake_spec, tr
from fmcwsim import lab_core as L
from fmcwsim import lab_oscilloscope as O
from fmcwsim import lab_ui as U


@pytest.fixture()
def w():
    return SynthWorld()


def refusal(fn, *a, **k):
    with pytest.raises(L.LabRefusal) as e:
        fn(*a, **k)
    return e.value


# ---------------------------------------------------------------------------------------------------------------- P01: the isolated-mode sentence
def test_the_oscilloscope_text_says_that_isolated_mode_moves_only_the_block_studied():
    t = " ".join(O.OSC_PLOT_TEXT.patterns)
    assert "ISOLATED mode only the block studied moves" in t and "INTEGRATED mode" in t and "and what follows move" not in t
    # the same rule as lab_core (B_k only in isolated mode, B_k ... B9 in integrated mode): the sentence and the engine agree
    assert L.invalidated_blocks("rx.lna_gain_db", "isolated") == ("B5",) and L.invalidated_blocks("rx.lna_gain_db", "integrated") == ("B5", "B6", "B7", "B8", "B9")


# ---------------------------------------------------------------------------------------------------------------- R07: the unit of a normalised trace
def test_a_normalised_trace_is_dimensionless_and_its_readout_has_no_si_prefix(w):
    o = w.osc
    o.add("fig.v1/v1")
    o.set_normalization("peak")
    spec, _ = o.figure_spec()
    ln = spec.lines()[0]
    assert ln.y_unit() == "1" and o.channels()[0].y_unit == "1"
    rows = U.readout(spec, 1.0e-3)
    want = float((w.v1.y / np.max(np.abs(w.v1.y)))[int(np.argmin(np.abs(w.v1.x - 1.0e-3)))])
    assert abs(rows[0].value - want) < 1e-12 and "norm" not in rows[0].text and rows[0].text == U.eng_format(want, "1")
    assert rows[0].text.replace("-", "").replace(".", "").replace("e", "").replace("+", "").isdigit()         # a plain number: no unit, no prefix


# ---------------------------------------------------------------------------------------------------------------- P06: dB re peak
def test_the_peak_normalisation_of_a_db_trace_is_db_re_peak_and_range_gives_zero_to_one(w):
    o = w.osc
    o.add("fig.v1/v1", "db20")
    o.add("fig.v2/v2", "db20")
    o.set_normalization("peak")
    spec, notes = o.figure_spec()
    for ln, src in zip(spec.lines(), (w.v1, w.v2)):
        with np.errstate(divide="ignore"):
            db = 20.0 * np.log10(np.abs(src.y))
        fin = np.isfinite(db)
        want = db - db[fin].max()
        assert ln.y_unit() == "dB" and np.allclose(ln.values()[fin], want[fin], rtol=0, atol=1e-12) and abs(ln.values()[fin].max()) < 1e-12      # the maximum is 0 dB
        assert ln.values()[fin].max() <= 0.0
    assert any("dB re peak" in n for n in notes) and [c.y_unit for c in o.channels()] == ["dB", "dB"]
    o.set_normalization("range")
    spec, _ = o.figure_spec()
    for ln in spec.lines():
        v = ln.values()
        v = v[np.isfinite(v)]
        assert ln.y_unit() == "1" and abs(v.min()) < 1e-12 and abs(v.max() - 1.0) < 1e-12


def test_a_db_trace_and_a_linear_trace_cannot_share_an_overlay_under_peak_normalisation_but_can_under_range(w):
    o = w.osc
    o.set_mode("stack")
    o.add("fig.v1/v1", "db20")
    o.add("fig.v2/v2")
    o.set_normalization("peak")                                        # one panel per trace: any units
    assert [l.y_unit() for l in o.figure_spec()[0].lines()] == ["dB", "1"]
    e = refusal(o.set_mode, "overlay")                                 # dB re peak next to a dimensionless trace: two units
    assert e.parameter == "y_unit" and "dB re peak" in str(e) and "range" in str(e) and o.mode == "stack"
    o.set_normalization("range")                                       # both become dimensionless
    o.set_mode("overlay")
    assert {l.y_unit() for l in o.figure_spec()[0].lines()} == {"1"}
    assert refusal(O.build_overlay_spec, [("a", w.v1, "db20", False), ("b", w.v2, "real", False)], normalization="peak").parameter == "y_unit"


def test_the_peak_normalisation_of_a_trace_with_an_offset_is_y_over_max_abs_and_range_is_the_one_for_offsets(w):
    o = w.osc
    o.add("fig.fr/fr")                                                 # 1000 ... 5000 Hz: an offset
    o.set_normalization("peak")
    v = o.figure_spec()[0].lines()[0].values()
    assert np.allclose(v, w.fr.y / np.max(np.abs(w.fr.y)), rtol=1e-12) and abs(v.max() - 1.0) < 1e-12 and v.min() > 0.1          # the offset stays: that is what peak means
    o.set_normalization("range")
    v = o.figure_spec()[0].lines()[0].values()
    assert abs(v.min()) < 1e-12 and abs(v.max() - 1.0) < 1e-12


# ---------------------------------------------------------------------------------------------------------------- P05: same unit is not same quantity
def _world_with(blocks_plots):
    """A registry with one frequency trace per (block, plot id) in Hz / V and one time trace per block in s / V."""
    w = SynthWorld()
    f = np.linspace(0.0, 1.0e3, 201)
    for blk, pid in blocks_plots:
        w.reg.publish(f"{pid}", fake_spec(pid, blk, [tr(f"sp_{blk}", f, np.abs(np.sin(f / 70.0)) + 0.2, "Hz", "V", blk)]))
    return w


def test_quantity_and_signal_plane_of_every_trace_follow_its_block_and_plot():
    w = _world_with([("B5", "s5.spectra"), ("B6", "s6.spectra"), ("B8", "s8_spectra"), ("B9", "s9_doppler"), ("B9", "s9_motion_spectrum"), ("B9", "s9_range_profile")])
    q = {c.plot_id: (c.signal_plane, c.quantity) for c in w.osc.available() if c.x_unit == "Hz"}
    assert q["s5.spectra"] == ("RF receiver", "RF / waveform frequency")
    assert q["s6.spectra"] == ("baseband (mixer)", "beat (IF) frequency") and q["s8_spectra"] == ("ADC samples", "beat (IF) frequency")
    assert q["s9_doppler"] == ("digital processing", "Doppler frequency") and q["s9_motion_spectrum"] == ("digital processing", "mechanical frequency f_m")
    assert q["s9_range_profile"][1] == "beat (IF) frequency"
    ts = {c.block: c.quantity for c in w.osc.available() if c.x_unit == "s"}
    assert set(ts.values()) == {"time"}
    assert set(O.SIGNAL_PLANES) == set(L.BLOCKS)


def test_the_mechanical_frequency_and_the_doppler_frequency_share_an_axis_but_the_figure_says_they_are_different_quantities():
    w = _world_with([("B9", "s9_doppler"), ("B9", "s9_motion_spectrum")])
    o = w.osc
    o.add("s9_doppler/sp_B9")
    o.add("s9_motion_spectrum/sp_B9")                                   # same unit [V] and [Hz]: accepted ...
    spec, notes = o.figure_spec()
    assert spec is not None and len(spec.lines()) == 2
    txt = " ".join(notes)                                               # ... with a note
    assert "different quantities" in txt and "Doppler frequency" in txt and "mechanical frequency f_m" in txt and "f_D(t) = -2 v(t) / lambda" in txt


def test_an_rf_voltage_and_a_baseband_voltage_are_drawn_together_with_a_note_not_a_refusal():
    w = SynthWorld()
    t = w.t
    w.reg.publish("fig.rf", fake_spec("fig.rf", "B5", [tr("rf", t, np.sin(2e3 * t), "s", "V", "B5")]))
    o = w.osc
    o.add("fig.rf/rf")
    o.add("fig.v1/v1")                                                  # B6 baseband voltage
    spec, notes = o.figure_spec()
    assert spec is not None and any("same unit does not mean same quantity" in n and "RF receiver" in n and "baseband (mixer)" in n for n in notes)
    o.remove("fig.rf/rf")
    assert not any("same unit does not mean same quantity" in n for n in o.figure_spec()[1])       # one plane: no note
    ch = {c.key: c for c in w.osc.available()}
    assert ch["fig.v1/v1"].signal_plane == "baseband (mixer)" and ch["fig.rf/rf"].signal_plane == "RF receiver"


# ---------------------------------------------------------------------------------------------------------------- P04: the displayed values are what a snapshot holds
def _iq_world():
    w = SynthWorld()
    z = w.iq.y
    spec = U.FigureSpec("b2.signals", "signals", (U.PanelSpec((U.LineSpec(w.iq, label="after TX I", transform="real"), U.LineSpec(w.iq, label="after TX Q", transform="imag"))),), xlabel="time", block="B2")
    w.reg.publish("fig.b2", spec)
    return w, z


def test_the_real_and_the_imaginary_part_of_one_complex_trace_are_two_different_stored_traces():
    w, z = _iq_world()
    o = w.osc
    o.add("fig.b2/after TX I")
    o.add("fig.b2/after TX Q")
    ti, tq = o.selected_traces()
    assert np.array_equal(ti.y, z.real) and np.array_equal(tq.y, z.imag) and not np.array_equal(ti.y, tq.y) and not np.iscomplexobj(ti.y)
    assert ti.name.endswith("after TX I (real)") and tq.name.endswith("after TX Q (imag)") and ti.name != tq.name
    # a view transform chosen at Add time is the stored one
    o.clear()
    o.add("fig.b2/after TX I", "abs")
    t = o.selected_traces()[0]
    assert np.array_equal(t.y, np.abs(z)) and t.name.endswith("(abs)")
    o.clear()
    o.add("fig.v1/v1", "db20")
    t = o.selected_traces()[0]
    with np.errstate(divide="ignore"):
        assert np.array_equal(t.y, 20 * np.log10(np.abs(w.v1.y))) and t.y_unit == "dB" and t.name.endswith("[dB]")
    o.set_normalization("range")                                        # normalisation is display only: the snapshot keeps the physical values
    with np.errstate(divide="ignore"):
        assert np.array_equal(o.selected_traces()[0].y, 20 * np.log10(np.abs(w.v1.y)))


def test_a_plane_stays_one_complex_trace_and_a_real_trace_keeps_its_plain_name():
    w = SynthWorld()
    o = w.osc
    o.add("fig.plane/iq plane")
    t = o.selected_traces()[0]
    assert np.array_equal(t.y, w.iq.y) and np.iscomplexobj(t.y) and t.name == "B6.fig.plane.iq plane"
    o.clear()
    o.add("fig.v1/v1")
    assert o.selected_traces()[0].name == "B6.fig.v1.v1"                   # unchanged for a real trace shown as it is


# ---------------------------------------------------------------------------------------------------------------- F02: names
@pytest.mark.parametrize("text", ["target__alpha", "a" * 300, "café éééé x", "中文名称", "__", "x___y____z", "scalar", "B4.s4.geometry.t1 (target__alpha)", "tab\tnew\nline", "  "])
def test_every_name_made_from_free_text_is_accepted_by_lab_core(text):
    n = O._safe_name(text)
    assert 1 <= len(n) <= O.MAX_NAME and "__" not in n
    L.Trace(n, [0.0, 1.0], [1.0, 2.0], "s", "V")                         # lab_core's own name rule (the oracle): no LabRefusal
    L.Scalar(n if n != "scalar" else "scalar_", 1.0, "V")


def test_names_stay_unique_and_valid_when_many_labels_collapse_to_the_same_text():
    used = set()
    base = O._safe_name("x" * 300)
    names = [O.unique_name(base, used) for _ in range(30)]
    assert len(set(names)) == 30 and all(len(n) <= O.MAX_NAME and "__" not in n for n in names)
    for n in names:
        L.Trace(n, [0.0, 1.0], [1.0, 2.0], "s", "V")
    used2 = set()
    n1, n2 = O.unique_name("abc_", used2), O.unique_name("abc_", used2)
    assert n1 == "abc_" and n2 == "abc_2" and "__" not in n2


def test_a_long_label_keeps_its_display_suffix_and_a_double_underscore_label_is_valid_in_the_registry():
    w = SynthWorld()
    lab = "label__with__underscores " + "z" * 200
    spec = U.FigureSpec("fig.long", "t", (U.PanelSpec((U.LineSpec(w.iq, label=lab, transform="imag"),)),), xlabel="time", block="B6")
    w.reg.publish("fig.long", spec)
    e = w.reg.find("fig.long/" + lab)
    n = O.trace_name(e)
    assert len(n) <= O.MAX_NAME and n.endswith(" (imag)") and "__" not in n
    w.osc.add(e.key)
    assert w.osc.selected_traces()[0].name == n
