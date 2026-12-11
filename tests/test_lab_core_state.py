"""A0a -- LabState of fmcwsim/lab_core.py: parameter dataclasses (bounds, strict types, units / fmcw mapping), strict JSON (de)serialization with version tag, set_field, and the
presets read from ext_reference / edusim (compared with the reference's own plain-data description and with the engine constants). SYNTHETIC; no engine run."""
import dataclasses
import json
import math

import pytest

import test_lab_core_common as T
from fmcwsim import edusim
from fmcwsim import ext_reference as er
from fmcwsim import lab_core as L


# ------------------------------------------------------------------------------------------------ dataclasses and bounds
def test_blocks_are_frozen_with_units_and_engine_mapping():
    s = L.LabState()
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.generator.f0_hz = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.mode = "isolated"
    for attr, cls in list(L.BLOCK_CLASSES.items()) + [("record", L.RecordParams)]:
        if attr == "targets":
            cls = L.TargetSpec
        for f in dataclasses.fields(cls):
            m = f.metadata
            assert m["unit"] and m["fmcw"] and m["doc"], (attr, f.name)
            assert m["kind"] in ("float", "int", "bool", "str")
            if m["kind"] == "str" and not m["display"]:
                assert m["choices"], (attr, f.name)


@pytest.mark.parametrize("path,bad", [
    ("generator.f0_hz", 0.0), ("generator.f0_hz", -1.0), ("generator.f0_hz", float("nan")), ("generator.f0_hz", float("inf")), ("generator.f0_hz", "2e9"),
    ("generator.f0_hz", True), ("generator.kind", "ofdm"), ("generator.sfcw_n_steps", 0), ("generator.sfcw_n_steps", 3.0), ("tx.antenna_efficiency", 1.5),
    ("tx.antenna_efficiency", 0.0), ("tx.r_load_ohm", -50.0), ("propagation.c_mps", 0.0), ("propagation.clutter", "yes"), ("rx.aperture_size_m", -1.0),
    ("mixer.architecture", "complex"), ("mixer.lo_amplitude_v", 0.0), ("mixer.iq_phase_error_rad", 1.6), ("mixer.noise_seed", -1), ("if_chain.lpf_order", 0),
    ("if_chain.lpf_family", "elliptic"), ("if_chain.output_tolerance_v", 0.0), ("adc.n_bits", 0), ("adc.n_bits", 31), ("adc.v_ref_v", 0.0), ("adc.input_range", "signed"),
    ("dsp.route", "wavelet"), ("dsp.n_fft", 4), ("record.fs_hz", 0.0), ("record.n_samples", 8), ("record.oversample", 0), ("mode", "both"), ("scale", "huge"),
    ("targets[t1].reflection_mag", 1.01), ("targets[t1].range_m", -0.1), ("targets[t1].azimuth_deg", 181.0), ("targets[t1].enabled", 1)])
def test_out_of_domain_values_are_refused_with_the_parameter_name(path, bad):
    with pytest.raises(L.LabRefusal) as e:
        L.set_field(L.LabState(), path, bad)
    assert e.value.parameter == path, (e.value.parameter, str(e.value))


def test_cross_field_domain_rules():
    with pytest.raises(L.LabRefusal) as e:
        L.TargetSpec(motion="oscillating", range_m=0.001, osc_amplitude_m=0.01)
    assert e.value.parameter == "targets[t1].osc_amplitude_m"
    with pytest.raises(L.LabRefusal) as e:
        L.TargetSpec(motion="oscillating", osc_amplitude_m=0.003, osc_frequency_hz=0.0)
    assert e.value.parameter == "targets[t1].osc_frequency_hz"
    L.TargetSpec(motion="oscillating", osc_amplitude_m=0.0, osc_frequency_hz=0.0)           # x_r = 0 with f_m = 0 is the engine's allowed case
    # COMBINATIONS are constructible (a single widget edit never raises) and reported by validate() with the engine's parameter: kind / phase model, 'periodic' without a period,
    # lo >= hi pairs of the DSP block (probed against the engine in test_lab_core_engine_objects.py)
    L.GeneratorParams(kind="cw", phase_model="coherent")
    L.IFParams(enabled=True, initial_state="periodic")
    L.IFParams(enabled=True, lpf_family="rc")                                # order 2 of an RC filter
    L.DSPParams(route="fmcw_displacement", keep_start_s=0.01, keep_stop_s=0.005)
    with pytest.raises(L.LabRefusal) as e:                                    # a bound of ONE field is still refused at construction
        L.IFParams(enabled=True, lpf_order=11)
    assert e.value.parameter == "if_chain.lpf_order"
    with pytest.raises(L.LabRefusal) as e:                                    # an engine domain refusal is re-raised on the lab field
        L.ADCParams(n_bits=30, v_ref_v=1.0e-160)
    assert e.value.parameter.startswith("adc")
    with pytest.raises(L.LabRefusal) as e:
        L.TargetsParams((L.TargetSpec(id="a"), L.TargetSpec(id="a")))
    assert e.value.parameter == "targets.id"
    with pytest.raises(L.LabRefusal) as e:
        L.TargetsParams(tuple(L.TargetSpec(id=f"t{i}") for i in range(L.MAX_TARGETS + 1)))
    assert e.value.parameter == "targets"
    with pytest.raises(L.LabRefusal) as e:
        L.TargetSpec(id="bad id!")
    assert e.value.parameter == "targets.id"
    assert L.TargetSpec(reflection_mag=0.5, reflection_phase_rad=math.pi / 2).reflection == pytest.approx(0.5j, abs=1e-15)


def test_negative_zero_and_ints_are_normalised():
    g = L.GeneratorParams(phi0_rad=-0.0)
    assert math.copysign(1.0, g.phi0_rad) == 1.0
    assert isinstance(L.RecordParams(fs_hz=2000).fs_hz, float)
    assert isinstance(L.RecordParams(n_samples=64).n_samples, int)


def test_derived_display_quantities_of_the_generator():
    g = L.GeneratorParams()
    assert g.f_max_hz == pytest.approx(2.1475e9 + 505e6) and g.t_rep_s == pytest.approx(0.02) and g.slope_hz_per_s == pytest.approx(505e6 / 0.02)
    tri = L.GeneratorParams(kind="triangle")
    assert tri.t_rep_s == pytest.approx(0.04)
    sf = L.GeneratorParams(kind="sfcw", sfcw_n_steps=10, sfcw_step_hz=1e6, sfcw_t_step_s=1e-3, phase_model="coherent")
    assert sf.f_max_hz == pytest.approx(2.1475e9 + 9e6) and sf.t_rep_s == pytest.approx(0.01)
    assert L.GeneratorParams(kind="cw").t_rep_s == math.inf


# ------------------------------------------------------------------------------------------------ serialization
def test_default_state_round_trip_and_json_is_plain():
    s = T.two_target_state()
    d = s.to_dict()
    assert d["version"] == L.LAB_STATE_VERSION and d["label"] == "SYNTHETIC"
    txt = s.to_json()
    json.loads(txt)
    assert "NaN" not in txt and "Infinity" not in txt
    s2 = L.LabState.from_json(txt)
    assert s2 == s and L.block_hashes(s2) == L.block_hashes(s)
    assert L.LabState.from_dict(json.loads(s.to_json(indent=2))) == s


@pytest.mark.parametrize("name", L.preset_names())
def test_every_preset_round_trips(name):
    s = L.preset_state(name)
    assert L.LabState.from_json(s.to_json()) == s
    assert s.name == name or name.startswith("edusim_")
    assert s.scale in L.SCALES and 1 <= len(s.targets.targets) <= L.MAX_TARGETS


def test_unknown_fields_are_rejected_at_every_level():
    d = T.two_target_state().to_dict()
    cases = []
    x = json.loads(json.dumps(d)); x["extra"] = 1; cases.append((x, "state.extra"))
    x = json.loads(json.dumps(d)); x["blocks"]["generator"]["f_zero"] = 1.0; cases.append((x, "generator.f_zero"))
    x = json.loads(json.dumps(d)); x["blocks"]["warp"] = {}; cases.append((x, "blocks.warp"))
    x = json.loads(json.dumps(d)); x["blocks"]["targets"][1]["colour"] = "red"; cases.append((x, "targets.colour"))
    x = json.loads(json.dumps(d)); x["record"]["fs"] = 1.0; cases.append((x, "record.fs"))
    for bad, param in cases:
        with pytest.raises(L.LabRefusal) as e:
            L.LabState.from_dict(bad)
        assert e.value.parameter == param, (e.value.parameter, param)


def test_version_label_and_type_errors_are_refused():
    d = T.two_target_state().to_dict()
    s_json = T.two_target_state().to_json()
    for k, v, param in (("version", "lab-state/0", "version"), ("version", None, "version"), ("label", "REAL", "label"), ("mode", "both", "mode"), ("scale", "x", "scale")):
        x = json.loads(json.dumps(d)); x[k] = v
        with pytest.raises(L.LabRefusal) as e:
            L.LabState.from_dict(x)
        assert e.value.parameter == param
    x = json.loads(json.dumps(d)); x["blocks"]["mixer"]["lo_amplitude_v"] = "0.5"
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_dict(x)
    assert e.value.parameter == "mixer.lo_amplitude_v"
    x = json.loads(json.dumps(d)); x["blocks"]["adc"]["n_bits"] = 12.0
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_dict(x)
    assert e.value.parameter == "adc.n_bits"
    with pytest.raises(L.LabRefusal):
        L.LabState.from_json("{not json")
    with pytest.raises(L.LabRefusal):
        L.LabState.from_dict([])
    with pytest.raises(L.LabRefusal):
        L.LabState.from_dict({"version": L.LAB_STATE_VERSION, "blocks": {"targets": {}}})
    # STRICT: a partial document is never completed silently with defaults
    for drop in ("label", "name", "mode", "scale", "blocks", "record"):
        x = json.loads(json.dumps(d)); del x[drop]
        with pytest.raises(L.LabRefusal) as e:
            L.LabState.from_dict(x)
        assert e.value.parameter == f"state.{drop}"
    x = json.loads(json.dumps(d)); del x["blocks"]["adc"]
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_dict(x)
    assert e.value.parameter == "blocks.adc"
    x = json.loads(json.dumps(d)); del x["blocks"]["mixer"]["noise_seed"]
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_dict(x)
    assert e.value.parameter == "mixer.noise_seed"
    x = json.loads(json.dumps(d)); del x["blocks"]["targets"][1]["range_m"]
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_dict(x)
    assert e.value.parameter == "targets.range_m"
    x = json.loads(json.dumps(d)); del x["record"]["fs_hz"]
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_dict(x)
    assert e.value.parameter == "record.fs_hz"
    # duplicate JSON keys are refused (last-wins would hide an edit)
    dup = s_json.replace('"mode": "integrated"', '"mode": "isolated", "mode": "integrated"', 1)
    assert dup != s_json
    with pytest.raises(L.LabRefusal) as e:
        L.LabState.from_json(dup)
    assert e.value.parameter == "json" and "duplicate" in str(e.value)


def test_set_get_field_paths():
    s = T.two_target_state()
    s2 = L.set_field(s, "targets[t2].range_m", 4.0)
    assert L.get_field(s2, "targets[t2].range_m") == 4.0 and L.get_field(s, "targets[t2].range_m") == 3.0
    assert L.get_field(L.set_field(s, "scale", "scaled_educational"), "scale") == "scaled_educational"
    for bad in ("", "generator", "generator.nope", "targets[t9].range_m", "targets[t1]range_m", "targets.order", "record.nope", "weird.x", 3):
        with pytest.raises(L.LabRefusal):
            L.set_field(s, bad, 1.0)
    with pytest.raises(L.LabRefusal):
        L.remove_target(s, "t9")
    assert len(L.remove_target(s, "t2").targets.targets) == 1
    assert L.to_flat(s)["targets[t2].range_m"] == 3.0 and L.to_flat(s)["targets.order"] == ("t1", "t2")


# ------------------------------------------------------------------------------------------------ presets
def test_preset_names_cover_the_reference_catalogue_and_edusim():
    assert set(L.reference_preset_names()) == set(er.names()) and len(er.names()) == 52
    assert L.edusim_preset_names() == tuple("edusim_" + n for n in edusim.PRESET_NAMES)
    with pytest.raises(L.LabRefusal) as e:
        L.preset_state("nope")
    assert e.value.parameter == "preset"
    with pytest.raises(L.LabRefusal):
        L.default_state("huge")


@pytest.mark.parametrize("name", er.names())
def test_reference_presets_match_the_reference_plain_description(name):
    """The preset is compared with the reference's OWN plain-data description (to_plain(), built independently of the Scenario objects the preset is read from)."""
    r = er.by_name(name)
    d = r.to_plain()
    s = L.preset_state(name)
    assert s.record.fs_hz == d["fs_hz"] and s.record.n_samples == d["n_samples"] and s.record.t_obs_s == pytest.approx(d["t_obs_s"])
    assert s.adc.enabled and s.adc.n_bits == d["adc_bits"] and s.adc.v_ref_v == d["adc_vref_v"]
    assert s.mixer.architecture == d["architecture"] and s.generator.kind == r.waveform
    assert s.scale == ("scaled_educational" if r.scale == "scaled" else "lab_class_example")
    assert s.if_chain.enabled == r.with_if
    assert s.propagation.c_mps == (er.C_LAB if r.scale == "lab" else er.C_SCALED)
    rows = d["ranges"]
    assert len(s.targets.targets) == len(rows)
    for t, row in zip(s.targets.targets, rows):
        assert t.motion == row["kind"]
        assert t.range_m == pytest.approx(row.get("R_mean_m", row.get("R_m", row.get("R0_m"))))
        if row["kind"] == "constant_velocity":
            assert t.velocity_mps == pytest.approx(row["v_mps"])
        if "reflection" in row:
            assert t.reflection == pytest.approx(complex(row["reflection"][0], row["reflection"][1]) if isinstance(row["reflection"], list) else row["reflection"], abs=1e-12)
    osc = d["oscillation_ground_truth_evaluation_only"]
    t0 = s.targets.targets[0]
    assert (t0.motion, t0.range_m, t0.osc_amplitude_m, t0.osc_frequency_hz, t0.osc_phase_rad) == ("oscillating", osc["R_mean_m"], osc["x_r_m"], osc["f_m_hz"], osc["phi_m_rad"])
    if r.waveform == "cw":
        assert s.generator.f0_hz == d["carrier_hz"]
    elif r.waveform == "sfcw":
        w = d["waveform"]
        assert (s.generator.f0_hz, s.generator.sfcw_step_hz, s.generator.sfcw_n_steps, s.generator.sfcw_t_step_s) == (w["f0_hz"], w["step_hz"], w["n_steps"], w["t_step_s"])
    else:
        w = d["waveform"]
        assert s.generator.f0_hz == w["f0_hz"] and s.generator.bandwidth_hz == w["bandwidth_hz"] and s.generator.chirp_s == w["chirp_s"]
        assert s.generator.t_rep_s == pytest.approx(w["t_rep_s"]) and s.generator.slope_hz_per_s == pytest.approx(w["slope_hz_per_s"])
    assert s.targets.targets[0].motion == "oscillating" and s.targets.targets[0].osc_frequency_hz in (0.2, 2.0)
    assert (s.targets.targets[0].osc_frequency_hz == 0.2) == (r.scale == "lab")                  # 0.2 Hz is the researcher's case; the scaled scenes use 2 Hz


def test_reference_presets_use_the_engine_example_constants():
    """Independent check against the module constants of ext_reference (not the Scenario objects): TX, mixer and receive chain of the lab and scaled classes."""
    lab = L.preset_state("ref_sawtooth_iq_single_lab_noif")
    assert (lab.tx.gain_db, lab.tx.phase_rad, lab.tx.r_load_ohm) == (er._TXC.gain_db, er._TXC.phase_rad, er._TXC.R_load)
    assert (lab.tx.antenna_directivity_dbi, lab.tx.antenna_efficiency) == (er._ANT.directivity_dbi, er._ANT.efficiency)
    assert (lab.mixer.k_m_per_v, lab.mixer.lo_amplitude_v, lab.mixer.lo_phase_rad) == (er._LAB_MIXER.k_m_per_v, er._LAB_MIXER.lo_amplitude_v, er._LAB_MIXER.lo_phase_rad)
    assert lab.rx.lna_gain_db == pytest.approx(20.0) and lab.rx.cable_loss_db == pytest.approx(3.0) and lab.rx.phase_stage_rad == pytest.approx(math.pi / 3)
    assert lab.rx.matching_r_out_ohm is None and lab.record.fs_hz == er._LAB_FS
    sc = L.preset_state("ref_sawtooth_iq_single_scaled_noif")
    assert sc.mixer.lo_phase_rad == er._SCALED_MIXER.lo_phase_rad == 0.0 and sc.rx.matching_r_out_ohm == 200.0 and sc.rx.law == "constant_aperture"
    assert sc.generator.idle_s == pytest.approx(2.25e-3) and sc.generator.f0_hz == 1000.0 and sc.record.fs_hz == er._SCALED_FS_FMCW
    r = er.by_name("ref_sawtooth_iq_single_lab_if")
    p = L.preset_state(r.name)
    assert p.if_chain.enabled and p.if_chain.lpf_fc_hz == 800.0 and p.if_chain.lpf_family == "butterworth" and p.if_chain.lpf_order == 2
    assert p.if_chain.oscillating_swept == "derived" and p.if_chain.output_tolerance_v == 0.5
    cwif = L.preset_state("ref_cw_iq_single_lab_if")
    assert cwif.if_chain.lpf_fc_hz == 1.0 and cwif.if_chain.initial_state == "periodic" and cwif.if_chain.period_s == pytest.approx(5.0) and not cwif.if_chain.hpf_enabled


def test_reference_dsp_routes_are_the_first_planned_step():
    s = L.preset_state("ref_sawtooth_real_single_lab_noif")
    assert s.dsp.route == "fmcw_displacement" and s.dsp.beat_sign == "project_convention" and s.mixer.architecture == "real"
    assert L.preset_state("ref_sfcw_iq_single_lab_noif").dsp.route == "sfcw_displacement"
    assert L.preset_state("ref_sfcw_real_single_lab_noif").dsp.route == "none"
    assert L.preset_state("ref_cw_iq_single_lab_noif").dsp.route == "cw_displacement" and L.preset_state("ref_cw_iq_multi_lab_noif").dsp.route == "cw_sidebands"
    tri = L.preset_state("ref_triangle_iq_single_lab_noif")
    assert tri.generator.kind == "triangle" and tri.dsp.route == "fmcw_displacement"
    multi = L.preset_state("ref_sawtooth_iq_multi_scaled_if")
    assert [t.motion for t in multi.targets.targets] == ["oscillating", "static", "constant_velocity"]


def test_edusim_presets_are_stationary_real_channel_records():
    for n in edusim.PRESET_NAMES:
        p = edusim.preset(n)
        s = L.preset_state("edusim_" + n)
        assert s.mixer.architecture == "real" and not s.adc.enabled and s.dsp.route == "none"
        assert all(t.motion == "static" for t in s.targets.targets)
        assert [t.range_m for t in s.targets.targets] == [r for r, _ in p.scene.targets]
        assert s.record.n_samples == p.scene.n_samples and s.record.fs_hz == pytest.approx(1.0 / p.scene.t_step_s)
        assert s.if_chain.enabled and s.if_chain.lpf_fc_hz == p.lpf.fc_hz and s.if_chain.lpf_order == p.lpf.order
        assert s.propagation.c_mps == p.scene.c_m_per_s
        assert s.mixer.rx_delay_s == p.scene.rx_delay_s and s.mixer.lo_delay_s == p.scene.lo_delay_s
    cw = L.preset_state("edusim_cw_stationary_target")
    assert cw.generator.kind == "cw" and cw.generator.f0_hz == 1000.0


def test_default_state_is_the_sawtooth_reference_and_a_fresh_state_matches_the_dataclass_defaults_for_the_lab_case():
    lab = L.LabState.default("lab_class_example")
    assert lab == dataclasses.replace(L.default_state("lab_class_example"), mode="integrated")
    assert lab.generator.kind == "sawtooth" and lab.if_chain.enabled is False and lab.mode == "integrated"
    iso = L.LabState.default("scaled_educational", mode="isolated")
    assert iso.mode == "isolated" and iso.scale == "scaled_educational" and iso.propagation.c_mps == 1000.0
    base = L.LabState()
    assert base.generator == lab.generator and dataclasses.replace(base.targets.targets[0], name="x") == dataclasses.replace(lab.targets.targets[0], name="x")

