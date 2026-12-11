"""A0a fix pass -- strictness of the state layer of fmcwsim/lab_core.py: huge integers, atomic multi-field changes (`set_fields`, `LabStore.set_many`), combinations that are
constructible and reported by validate() (kind / phase model, filter design, periodic initial state), listener isolation, export edge cases (non-finite values, names, stems).
SYNTHETIC; no engine run."""
import json

import numpy as np
import pytest

import test_lab_core_common as T
from fmcwsim import lab_core as L


# ------------------------------------------------------------------------------------------------ huge integers (ui-F10)
@pytest.mark.parametrize("path", ["generator.f0_hz", "record.fs_hz", "tx.gain_db", "targets[t1].range_m", "mixer.k_m_per_v"])
@pytest.mark.parametrize("sign", [1, -1])
def test_a_huge_python_int_in_a_float_field_is_a_lab_refusal_not_an_overflow(path, sign):
    """float(10**400) raises OverflowError inside the callback unless the coercion maps it: the refusal names the field."""
    with pytest.raises(L.LabRefusal) as e:
        L.set_field(L.LabState(), path, sign * 10 ** 400)
    assert e.value.parameter == path


def test_a_huge_int_in_an_int_field_is_only_out_of_bounds():
    with pytest.raises(L.LabRefusal) as e:
        L.set_field(L.LabState(), "record.n_samples", 10 ** 400)
    assert e.value.parameter == "record.n_samples"
    assert L.set_field(L.LabState(), "record.n_samples", 1000).record.n_samples == 1000


# ------------------------------------------------------------------------------------------------ atomic changes (R08)
def test_set_fields_is_atomic_and_independent_of_the_order_of_the_items():
    """A dependent pair changes together: waveform kind + phase model in either order, a target's range and amplitude; a refused item leaves the state untouched."""
    s = L.preset_state("ref_sfcw_iq_single_scaled_noif")                          # SFCW with phase model 'coherent'
    a = L.set_fields(s, {"generator.kind": "sawtooth", "generator.phase_model": "vco"})
    b = L.set_fields(s, [("generator.phase_model", "vco"), ("generator.kind", "sawtooth")])
    assert a == b and a.generator.kind == "sawtooth" and a.generator.phase_model == "vco"
    s2 = T.two_target_state()
    c = L.set_fields(s2, {"targets[t1].range_m": 0.001, "targets[t1].osc_amplitude_m": 0.0005})
    assert (c.targets.targets[0].range_m, c.targets.targets[0].osc_amplitude_m) == (0.001, 0.0005)
    with pytest.raises(L.LabRefusal) as e:                                        # the sequential reading would have refused the first item
        L.set_field(s2, "targets[t1].range_m", 0.001)
    assert e.value.parameter == "targets[t1].osc_amplitude_m"
    before = s2.to_json()
    with pytest.raises(L.LabRefusal):
        L.set_fields(s2, {"tx.gain_db": 12.0, "mixer.lo_amplitude_v": -1.0, "targets[t2].range_m": 4.0})
    assert s2.to_json() == before
    with pytest.raises(L.LabRefusal) as e:
        L.set_fields(s2, {"targets[t9].range_m": 1.0})
    assert e.value.parameter == "targets[t9]"
    d = L.set_fields(s2, {"name": "x", "scale": "scaled_educational", "targets[t2].range_m": 4.0, "if_chain.enabled": True})
    assert d.name == "x" and d.scale == "scaled_educational" and d.targets.targets[1].range_m == 4.0 and d.if_chain.enabled
    assert L.set_field(s2, "tx.gain_db", 12.0) == L.set_fields(s2, {"tx.gain_db": 12.0})


def test_store_set_many_is_order_independent_and_all_or_nothing():
    """The failing sequence of the review: ('generator.kind' -> sawtooth, 'generator.phase_model' -> vco) from an SFCW 'coherent' preset."""
    for items in ({"generator.kind": "sawtooth", "generator.phase_model": "vco"}, {"generator.phase_model": "vco", "generator.kind": "sawtooth"}):
        st = L.LabStore(L.preset_state("ref_sfcw_iq_single_scaled_noif"))
        ch = st.set_many(items)
        assert st.state.generator.kind == "sawtooth" and st.state.generator.phase_model == "vco" and ch.changed == T.BLK
        assert set(ch.paths) == set(items)
    st = L.LabStore(T.two_target_state())
    before = st.state
    with pytest.raises(L.LabRefusal):
        st.set_many({"tx.gain_db": 1.0, "adc.n_bits": 99})
    assert st.state is before


def test_single_edits_of_dependent_fields_never_raise_and_validate_names_the_combination():
    """A single widget edit (kind alone, the filter family alone, 'periodic' before the period, one end of a bracket) is constructible; validate() reports it with the parameter."""
    s = L.preset_state("ref_sfcw_iq_single_scaled_noif")
    one = L.set_field(s, "generator.kind", "sawtooth")
    f = [x for x in L.validate(one).findings if x.id == "L-PHASE-MODEL"]
    assert f and f[0].status == "REFUSED" and f[0].parameter == "phase_model" and "generator.phase_model" in f[0].controls and f[0].block == "B1"
    assert not [x for x in L.validate(L.set_fields(s, {"generator.kind": "sawtooth", "generator.phase_model": "vco"})).findings if x.id == "L-PHASE-MODEL"]
    base = L.set_field(L.default_state(), "if_chain.enabled", True)
    rc = L.set_field(base, "if_chain.lpf_family", "rc")
    f = [x for x in L.validate(rc).findings if x.id == "L-IF-FILTER-DESIGN"]
    assert f and f[0].parameter == "order" and "if_chain.lpf_order" in f[0].controls and f[0].status == "REFUSED"
    assert not [x for x in L.validate(L.set_fields(base, {"if_chain.lpf_family": "rc", "if_chain.lpf_order": 1})).findings if x.id == "L-IF-FILTER-DESIGN"]
    per = L.set_field(base, "if_chain.initial_state", "periodic")
    f = [x for x in L.validate(per).findings if x.id == "L-IF-PERIOD"]
    assert f and f[0].parameter == "period_s" and f[0].status == "REFUSED"
    assert not [x for x in L.validate(L.set_field(per, "if_chain.period_s", 0.5)).findings if x.id == "L-IF-PERIOD"]
    with pytest.raises(L.LabRefusal) as e:                                        # the lab bound is the engine's MAX_ORDER, attributed to the FIELD
        L.set_field(base, "if_chain.lpf_order", 11)
    assert e.value.parameter == "if_chain.lpf_order"
    assert L.IFParams.specs()["lpf_order"]["hi"] == 10 == L.IFParams.specs()["hpf_order"]["hi"]


# ------------------------------------------------------------------------------------------------ listeners (ui-F16)
def test_a_raising_listener_does_not_hide_the_commit_nor_the_later_listeners():
    st = L.LabStore(T.two_target_state())
    seen = []

    def bad(ch):
        raise RuntimeError("boom")

    st.subscribe(bad)
    st.subscribe(seen.append)
    with pytest.raises(L.LabListenerError) as e:
        st.set("tx.gain_db", 9.0)
    assert st.state.tx.gain_db == 9.0                                      # committed, not rolled back
    assert len(seen) == 1 and seen[0] is e.value.change                    # the later listener was still notified
    assert len(e.value.errors) == 1 and isinstance(e.value.errors[0], RuntimeError) and "boom" in str(e.value)
    assert e.value.change.changed == T.BLK[1:] and e.value.change.paths == ("tx.gain_db",)


# ------------------------------------------------------------------------------------------------ export edge cases (R09, ui-F15)
def _tr(name="t", y=None):
    x = np.arange(4.0)
    return L.Trace(name, x, np.array([1.0, 2.0, 3.0, 4.0]) if y is None else y, "s", "V", "B6")


def test_non_finite_scalars_are_refused_with_the_parameter():
    for v in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(L.LabRefusal) as e:
            L.Scalar("peak", v, "Hz")
        assert e.value.parameter == "scalar[peak]"
    with pytest.raises(L.LabRefusal):
        L.Scalar("peak", True, "Hz")
    with pytest.raises(L.LabRefusal):
        L.Scalar("peak", 10 ** 400, "Hz")
    with pytest.raises(L.LabRefusal):
        L.Scalar("peak", 1.0, "Hz", block="B12")
    assert L.Scalar("peak", np.float64(2.5), "Hz").value == 2.5


@pytest.mark.parametrize("name", ["q__x", "a__b", "scalar", "", "a/b", "x" * 81, "tab\tname"])
def test_result_names_that_break_the_npz_keys_are_refused(name):
    with pytest.raises(L.LabRefusal):
        L.Trace(name, np.arange(3.0), np.arange(3.0), "s", "V")
    with pytest.raises(L.LabRefusal):
        L.Scalar(name, 1.0, "V")


def test_scalars_named_x_or_y_survive_the_npz_round_trip(tmp_path):
    """The key 'scalar__x' also ends in '__x': load_npz tests the scalar prefix first (a scalar named x / y used to raise KeyError)."""
    ex = L.snapshot("e", T.two_target_state(), [_tr("curve"), L.Scalar("x", 1.5, "Hz"), L.Scalar("y", -2.0, "V"), L.Scalar("q_x", 3.0, "m")])
    out = L.export_experiment(ex, tmp_path, formats=("npz",))
    meta, traces, scalars = L.load_npz(out["npz"])
    assert scalars == {"x": 1.5, "y": -2.0, "q_x": 3.0} and set(traces) == {"curve"} and np.array_equal(traces["curve"][1], [1.0, 2.0, 3.0, 4.0])


def test_infinities_are_distinct_from_masked_samples_in_json(tmp_path):
    y = np.array([1.0, np.nan, np.inf, -np.inf])
    ex = L.snapshot("inf", T.two_target_state(), [_tr("curve", y)])
    out = L.export_experiment(ex, tmp_path, formats=("json", "npz"))
    j = json.loads(out["json"].read_text(encoding="utf-8"))
    assert j["data"]["curve"]["y"] == [1.0, None, "+inf", "-inf"]
    z = L.load_npz(out["npz"])[1]["curve"][1]
    assert np.isnan(z[1]) and z[2] == np.inf and z[3] == -np.inf


@pytest.mark.parametrize("stem", ["../x", "..\\x", "a/b", "/abs", "", ".hidden", "a..b", "x y", "C:evil"])
def test_an_explicit_stem_cannot_leave_the_target_directory(tmp_path, stem):
    ex = L.snapshot("e", T.two_target_state(), [_tr()])
    d = tmp_path / "out"
    with pytest.raises(L.LabRefusal) as e:
        L.export_experiment(ex, d, stem=stem)
    assert e.value.parameter == "stem"
    assert not any(tmp_path.glob("x.*")) and not list(tmp_path.glob("*.json"))


def test_a_clean_explicit_stem_and_the_hash_version_in_the_metadata(tmp_path):
    ex = L.snapshot("name with / odd chars", T.two_target_state(), [_tr()])
    out = L.export_experiment(ex, tmp_path / "ok", stem="run-1_a.b")
    assert out["json"].name == "run-1_a.b.json"
    meta = json.loads(out["json"].read_text(encoding="utf-8"))["metadata"]
    assert meta["hash_version"] == L.HASH_VERSION and meta["lab_state_version"] == L.LAB_STATE_VERSION

def test_design_filters_returns_the_engine_designs_and_raises_what_validate_reports():
    from fmcwsim import if_filter as flt
    p = L.IFParams(enabled=True, lpf_family="chebyshev1", lpf_order=3, lpf_fc_hz=50.0, lpf_ripple_db=0.5, hpf_enabled=True, hpf_family="bessel", hpf_order=2, hpf_fc_hz=2.0)
    lp, hp = p.design_filters()
    ref_lp = flt.design("chebyshev1", 3, 50.0, kind="lowpass", ripple_db=0.5)
    ref_hp = flt.design("bessel", 2, 2.0, kind="highpass")
    assert (lp.family, lp.order, lp.fc_hz) == (ref_lp.family, ref_lp.order, ref_lp.fc_hz) and (hp.family, hp.order, hp.fc_hz) == (ref_hp.family, ref_hp.order, ref_hp.fc_hz)
    assert L.IFParams(enabled=True).design_filters()[1] is None
    with pytest.raises(ValueError):
        L.IFParams(enabled=True, lpf_family="rc", lpf_order=2).design_filters()
