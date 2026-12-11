"""A0a -- experiments of fmcwsim/lab_core.py: snapshot (copies), compare (aligned traces, parameter diff, explicit interpolation only), export to npz / csv / json with
metadata (SYNTHETIC label, package fingerprint through provenance, versions, seed, state, hashes, certified False), and reset to a preset. SYNTHETIC; arrays are small."""
import csv
import io
import json
import math

import numpy as np
import pytest

import test_lab_core_common as T
from fmcwsim import lab_core as L
from fmcwsim import provenance


def tr(name="beat", n=64, f=3.0, amp=1.0, x0=0.0, dt=1.0e-3, block="B6", y_unit="V", complex_=False):
    x = x0 + dt * np.arange(n)
    y = amp * np.sin(2 * np.pi * f * x)
    if complex_:
        y = amp * np.exp(2j * np.pi * f * x)
    return L.Trace(name, x, y, "s", y_unit, block)


def test_snapshot_copies_state_and_arrays_read_only():
    x = np.arange(8.0)
    y = x * 2.0
    t = L.Trace("a", x, y, "s", "V", "B6")
    x[0] = 99.0
    y[1] = 99.0
    assert t.x[0] == 0.0 and t.y[1] == 2.0
    with pytest.raises(ValueError):
        t.y[0] = 1.0
    s = T.two_target_state()
    ex = L.snapshot("exp1", s, [t, L.Scalar("snr", 31.5, "dB", "B9")], notes="first", created="2026-11-28")
    assert ex.state == s and ex.hashes == L.block_hashes(s) and ex.created == "2026-11-28" and ex.label == "SYNTHETIC"
    assert set(ex.traces) == {"a"} and ex.scalars["snr"].value == 31.5
    ex2 = L.snapshot("exp2", s, {"a": t})
    assert ex2.created is None and set(ex2.traces) == {"a"}
    with pytest.raises(L.LabRefusal):
        L.snapshot("", s, [t])
    with pytest.raises(L.LabRefusal):
        L.snapshot("e", s, [t, t])
    with pytest.raises(L.LabRefusal):
        L.snapshot("e", s, {"wrong": t})
    with pytest.raises(L.LabRefusal):
        L.snapshot("e", s, [np.zeros(3)])
    with pytest.raises(L.LabRefusal):
        L.snapshot("e", "not a state", [t])
    with pytest.raises(L.LabRefusal):
        L.Trace("bad", [0, 1], [1, 2, 3], "s", "V")
    with pytest.raises(L.LabRefusal):
        L.Trace("bad", [0, np.nan], [1, 2], "s", "V")
    with pytest.raises(L.LabRefusal):
        L.Trace("b", [0, 1], [1, 2], "s", "V", block="B12")
    assert np.isnan(L.Trace("m", [0, 1], [1, np.nan], "s", "V").y[1])                   # a masked sample is data, not an error


def test_compare_identical_grid_parameter_diff_and_changed_blocks():
    s1 = T.two_target_state()
    s2 = L.set_field(L.set_field(s1, "mixer.lo_amplitude_v", 0.6), "targets[t2].range_m", 4.0)
    a = L.snapshot("A", s1, [tr(), L.Scalar("peak", 10.0, "Hz", "B9")])
    b = L.snapshot("B", s2, [tr(amp=2.0), L.Scalar("peak", 12.5, "Hz", "B9"), L.Scalar("extra", 1.0, "V")])
    c = L.compare(a, b)
    assert {d.path: (d.a, d.b) for d in c.param_diff} == {"mixer.lo_amplitude_v": (0.5, 0.6), "targets[t2].range_m": (3.0, 4.0)}
    assert c.blocks_changed == T.BLK[2:]
    t = c.traces["beat"]
    assert t.status == "identical_grid"
    assert np.array_equal(t.diff, b.traces["beat"].y - a.traces["beat"].y) and np.allclose(t.diff, a.traces["beat"].y)               # b = 2 a  =>  diff = a
    assert c.scalar_diff["peak"] == (10.0, 12.5, 2.5, "Hz")
    assert c.only_in_b == ("extra",) and c.only_in_a == ()
    same = L.compare(a, a)
    assert same.param_diff == () and same.blocks_changed == () and not np.any(same.traces["beat"].diff)


def test_compare_never_interpolates_silently():
    s = T.two_target_state()
    a = L.snapshot("A", s, [tr(n=64, dt=1.0e-3)])
    b = L.snapshot("B", s, [tr(n=40, dt=1.7e-3, x0=0.0005)])
    c = L.compare(a, b)
    assert c.traces["beat"].status == "NOT_ALIGNED" and c.traces["beat"].diff is None and "allow_interpolation" in c.traces["beat"].note
    ci = L.compare(a, b, allow_interpolation=True)
    ti = ci.traces["beat"]
    assert ti.status == "interpolated_linear" and "interpolated" in ti.note
    ta, tb = a.traces["beat"], b.traces["beat"]
    sel = (ta.x >= tb.x[0]) & (ta.x <= tb.x[-1])
    assert np.array_equal(ti.x, ta.x[sel])
    ref = np.interp(ta.x[sel], tb.x, tb.y)
    assert np.allclose(ti.y_b, ref, atol=0, rtol=0) and np.allclose(ti.diff, ref - ta.y[sel])
    # complex traces interpolate real and imaginary parts
    ac = L.snapshot("Ac", s, [tr(n=64, complex_=True)])
    bc = L.snapshot("Bc", s, [tr(n=40, dt=1.7e-3, x0=0.0005, complex_=True)])
    tc = L.compare(ac, bc, allow_interpolation=True).traces["beat"]
    assert np.iscomplexobj(tc.y_b)
    # the SAME length with a different axis is not the same grid
    shifted = L.snapshot("sh", s, [tr(n=64, dt=1.0e-3, x0=0.0004)])
    assert L.compare(a, shifted).traces["beat"].status == "NOT_ALIGNED"
    # no overlap
    far = L.snapshot("far", s, [tr(n=10, x0=100.0)])
    assert L.compare(a, far, allow_interpolation=True).traces["beat"].status == "NOT_ALIGNED"
    # a unit mismatch is a refusal
    other = L.snapshot("u", s, [tr(y_unit="mV")])
    with pytest.raises(L.LabRefusal) as e:
        L.compare(a, other)
    assert e.value.parameter == "unit"
    with pytest.raises(L.LabRefusal):
        L.compare(L.snapshot("s1", s, [L.Scalar("p", 1.0, "Hz")]), L.snapshot("s2", s, [L.Scalar("p", 1.0, "kHz")]))


def test_export_contents_npz_csv_json(tmp_path):
    s = L.set_field(L.set_field(T.two_target_state(), "mixer.noise_mode", "rf"), "mixer.noise_additive_band_hz", 100.0)
    s = L.set_field(s, "mixer.noise_seed", 777)
    t1, t2 = tr("beat", n=32), tr("iq", n=16, complex_=True, block="B6")
    t3 = L.Trace("masked", np.arange(4.0), np.array([1.0, np.nan, 3.0, 4.0]), "s", "V", "B7")
    ex = L.snapshot("my exp/1", s, [t1, t2, t3, L.Scalar("snr_db", 31.25, "dB", "B9")], notes="unit test", created="2026-11-28T12:00:00")
    out = L.export_experiment(ex, tmp_path)
    assert set(out) == {"npz", "csv", "json"} and all(p.exists() for p in out.values()) and out["npz"].stem == "my_exp_1"
    fp = provenance.source_fingerprint()
    # ---- json
    j = json.loads(out["json"].read_text(encoding="utf-8"))
    m = j["metadata"]
    assert m["label"] == "SYNTHETIC" and m["certified"] is False and m["created"] == "2026-11-28T12:00:00" and m["notes"] == "unit test"
    assert m["package"]["fingerprint"] == fp and m["package"]["version"] == provenance.describe()["version"] and "path" not in m["package"]
    assert m["versions"]["numpy"] == np.__version__ and m["versions"]["python"].startswith("3")
    assert m["seed"]["mixer_noise_seed"] == 777 and m["seed"]["adc_impairment_seed"] is None
    assert m["block_hashes"] == L.block_hashes(s) and L.LabState.from_dict(m["state"]) == s
    assert "SYNTHETIC" in m["validity_note"] and "DEFERRED" in m["validity_note"]
    assert m["traces"]["iq"]["complex"] is True and m["traces"]["beat"]["n"] == 32 and m["scalars"]["snr_db"]["value"] == 31.25
    assert j["data"]["beat"]["x"] == list(t1.x) and j["data"]["beat"]["y"] == list(t1.y)
    assert j["data"]["masked"]["y"] == [1.0, None, 3.0, 4.0]
    assert j["data"]["iq"]["y"]["real"] == list(t2.y.real) and j["data"]["iq"]["y"]["imag"] == list(t2.y.imag)
    # ---- npz
    meta, traces, scalars = L.load_npz(out["npz"])
    assert meta == m and scalars == {"snr_db": 31.25}
    assert np.array_equal(traces["beat"][0], t1.x) and np.array_equal(traces["beat"][1], t1.y)
    assert np.array_equal(traces["iq"][1], t2.y) and np.iscomplexobj(traces["iq"][1])
    assert np.isnan(traces["masked"][1][1])
    # ---- csv
    text = out["csv"].read_text(encoding="utf-8")
    head = [ln for ln in text.splitlines() if ln.startswith("#")]
    assert head[0].startswith("# label=SYNTHETIC") and "certified=False" in head[0] and fp in head[1]
    assert json.loads(head[2][len("# state_json="):]) == s.to_dict()
    assert any(ln.startswith("# scalar snr_db=31.25 unit=dB") for ln in head) and any("trace beat x_unit=s y_unit=V block=B6" in ln for ln in head)
    rows = list(csv.reader(io.StringIO("\n".join(ln for ln in text.splitlines() if not ln.startswith("#")))))
    assert rows[0] == ["trace", "index", "x", "y_real", "y_imag"] and len(rows) == 1 + 32 + 16 + 4
    beat = [r for r in rows[1:] if r[0] == "beat"]
    assert [float(r[2]) for r in beat] == list(t1.x) and [float(r[3]) for r in beat] == list(t1.y) and all(r[4] == "" for r in beat)
    iq = [r for r in rows[1:] if r[0] == "iq"]
    assert [float(r[3]) for r in iq] == list(t2.y.real) and [float(r[4]) for r in iq] == list(t2.y.imag)
    assert math.isnan(float([r for r in rows[1:] if r[0] == "masked"][1][3]))


def test_export_is_deterministic_without_a_clock_and_validates_formats(tmp_path):
    s = T.two_target_state()
    ex = L.snapshot("det", s, [tr()])
    a = L.export_experiment(ex, tmp_path / "a", formats=("json", "csv"))
    b = L.export_experiment(ex, tmp_path / "b", formats=("json", "csv"))
    assert set(a) == {"json", "csv"}
    for k in a:
        assert a[k].read_bytes() == b[k].read_bytes()
    assert json.loads(a["json"].read_text())["metadata"]["created"] is None
    with pytest.raises(L.LabRefusal) as e:
        L.export_experiment(ex, tmp_path, formats=("pdf",))
    assert e.value.parameter == "formats"
    meta = L.experiment_metadata(L.snapshot("adc", L.set_field(s, "adc.jitter_sigma_s", 1.0e-6), [tr()]))
    assert meta["seed"]["adc_impairment_seed"] == 1 and meta["seed"]["mixer_noise_seed"] is None


def test_reset_to_a_preset_and_experiment_roundtrip_through_the_store():
    st = L.LabStore(T.two_target_state())
    st.set("tx.gain_db", 10.0)
    ex = L.snapshot("before", st.state, [tr()])
    st.reset("ref_sawtooth_iq_single_scaled_noif")
    assert st.state.scale == "scaled_educational" and st.state.tx.gain_db == 13.0
    st.replace(ex.state)
    assert st.state == ex.state and L.block_hashes(st.state) == ex.hashes


def test_wrong_input_types_are_refusals_with_a_parameter():
    s = T.two_target_state()
    with pytest.raises(L.LabRefusal):
        L.set_field(s, "targets", 5)
    with pytest.raises(L.LabRefusal):
        L.snapshot("e", s, 5)
    with pytest.raises(L.LabRefusal) as e:
        L.compare(1, 2)
    assert e.value.parameter == "experiment"
    with pytest.raises(L.LabRefusal):
        L.export_experiment("x", ".")
    with pytest.raises(L.LabRefusal):
        L.Trace("t", ["a", "b"], [1, 2], "s", "V")
