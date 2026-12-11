"""C2c (campaign C) -- the compute layer of scopes 7-9 (fmcwsim/lab_compute_c.py): the IF topology control and the description of the post sections (scope 7), the I / Q channel inspection
of the converter (scope 8), the acquisition editors and the acquisition / resolution separation (scope 9). SYNTHETIC.

ORACLES are independent of the code under test: the engine called DIRECTLY with the identical configuration (if_filter.design + if_cascade.IFChain built here, ext_chain.run of the lab's
scenario with that chain substituted, if_iq.chain_step_response, if_noise.output_variance, adc.quantize, dsp_spectrum.amplitude_spectrum, dsp_window.mainlobe_width_3db_bins) and closed forms.
TOLERANCES (eps = 2.22e-16): EXACT equality wherever both sides call the same engine function on the same inputs; closed forms carry a DERIVED bound stated at each use."""
import dataclasses
import math

import numpy as np
import pytest

import test_lab_core_common  # noqa: F401  (sys.path to the repository)
from fmcwsim import adc as ADC
from fmcwsim import dsp_spectrum as DSP
from fmcwsim import dsp_window as DW
from fmcwsim import ext_chain as EC
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as IF
from fmcwsim import if_iq as IFIQ
from fmcwsim import if_noise as NZ
from fmcwsim import lab_chain as C
from fmcwsim import lab_compute_c as K
from fmcwsim import lab_core as L

pytestmark = pytest.mark.filterwarnings("ignore")
EPS = float(np.finfo(float).eps)
SCALED_IF = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"record.n_samples": 3000})     # Butterworth 2 / 3 kHz, gain 1, no HPF, I/Q
SAW5K = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"record.n_samples": 5000})         # 5000 samples: B9 is 'auto'
REAL5K = L.set_fields(L.preset_state("ref_sawtooth_real_single_scaled_if"), {"record.n_samples": 5000})
CWI = L.preset_state("ref_cw_iq_single_lab_if")                                                               # the researcher's 0.2 Hz case (lab-class CW, 40 Hz x 1000 samples)
_RUNS = {}


def run(st, upto="B9"):
    key = (st.to_json(), upto)
    if key not in _RUNS:
        _RUNS[key] = C.run_chain(st, upto, explicit=True)
    return _RUNS[key]


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def direct_chain(st):
    """The IF chain of `st` built HERE with the engine constructors (not lab_chain.design_if_chain): the oracle object."""
    f = st.if_chain
    rip = f.lpf_ripple_db if f.lpf_family == "chebyshev1" else None
    lp = IF.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=rip)
    hp = IF.design(f.hpf_family, f.hpf_order, f.hpf_fc_hz, kind="highpass") if f.hpf_enabled else None
    post = tuple(IF.design(f.lpf_family, f.lpf_order, f.lpf_fc_hz, kind="lowpass", ripple_db=rip) for _ in range(f.post_sections))
    kw = dict(post=post) if post else {}
    return CAS.IFChain(hpf=hp, gain_v=f.gain_v, lpf=lp, e_n_v_per_sqrt_hz=f.e_n_v_per_sqrt_hz, **kw)


# ============================================================================================================ scope 7: the C1 topology and every IF control
def test_the_post_section_control_is_a_scope_7_control_bound_to_the_c1_field():
    specs = {s.path: s for s in K.controls("S7", SCALED_IF)}
    s = specs["if_chain.post_sections"]
    info = L.field_registry(SCALED_IF)["if_chain.post_sections"]
    assert s.kind == "int" and (s.lo, s.hi) == (0, 3) == (info.lo, info.hi) and s.fmcw == info.fmcw and "IFChain.post" in s.fmcw
    assert s.invalidates("integrated") == L.invalidated_blocks("if_chain.post_sections", "integrated") and "B7" in s.invalidates("integrated")
    # inactive (hidden with the reason) while the chain is disabled, like every other IF field
    assert "if_chain.post_sections" in K.inactive_controls("S7", L.set_field(SCALED_IF, "if_chain.enabled", False))
    assert "if_chain.post_sections" not in K.inactive_controls("S7", SCALED_IF)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_the_chain_description_and_the_chain_total_note_name_every_evaluated_section(n):
    """C1 residual sci-C1-R07 (owner lab_compute_c): the text describes the EVALUATED engine chain, post sections included. Oracle: the direct designs (family / order / corner)."""
    st = L.set_field(SCALED_IF, "if_chain.post_sections", n)
    r = run(st, "B7")
    b7 = r["B7"]
    assert b7.status == "EVALUATED", b7.summary()
    d = K.derived_quantities("S7", st, r)
    desc, note = d["chain_description"].value, d["chain_description"].note
    oracle = direct_chain(st)
    assert desc.count("post low-pass") == n and d["post_sections"].value == n
    for k, p in enumerate(oracle.post):
        assert f"post low-pass {k + 1} {p.family} order {p.order} f_c = {p.fc_hz:.6g} Hz" in desc
    assert d["topology"].value == ("gain x LP" + (f" x {n} post LP" if n else ""))
    assert (f"{n} post LP" in note) == bool(n) and (f"appears {n + 1} times" in note) == bool(n)
    tot = K.plot_data("s7_response", st, r).get("chain total")
    assert (f"{n} post LP" in tot.note) == bool(n)
    if n == 0:                                                                       # no post section: the description is the pre-C2c one, character for character
        assert desc == f"low-pass butterworth order 2 f_c = 3000 Hz; gain 1"


VARIANTS = {
    "base": {},
    "rc_1": {"if_chain.lpf_family": "rc", "if_chain.lpf_order": 1},
    "chebyshev1_3_0p5dB": {"if_chain.lpf_family": "chebyshev1", "if_chain.lpf_order": 3, "if_chain.lpf_ripple_db": 0.5},
    "bessel_4": {"if_chain.lpf_family": "bessel", "if_chain.lpf_order": 4},
    "butterworth_5": {"if_chain.lpf_order": 5},
    "corner_1500": {"if_chain.lpf_fc_hz": 1500.0},
    "hpf_on": {"if_chain.hpf_enabled": True, "if_chain.hpf_family": "butterworth", "if_chain.hpf_order": 1, "if_chain.hpf_fc_hz": 50.0},
    # the engine REFUSES this chain at the default output tolerance 5 V (DERIVED bound 5.32 V, R-IF-BOUND-TOLERANCE): the advanced control output_tolerance_v is raised, as the refusal says
    "hpf_bessel_2": {"if_chain.hpf_enabled": True, "if_chain.hpf_family": "bessel", "if_chain.hpf_order": 2, "if_chain.hpf_fc_hz": 80.0, "if_chain.output_tolerance_v": 20.0},
    "gain_2p5": {"if_chain.gain_v": 2.5},
    "post_2": {"if_chain.post_sections": 2},
    "post_1_chebyshev": {"if_chain.lpf_family": "chebyshev1", "if_chain.lpf_order": 2, "if_chain.lpf_ripple_db": 1.0, "if_chain.post_sections": 1},
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_if_control_reaches_the_frequency_time_and_spectral_plots(name):
    """Frequency response, phase / group delay, impulse / step, waveform and spectrum of scope 7 for RC / Butterworth / Chebyshev I / Bessel, order, corners, HPF, gain and post sections.
    ORACLES: (a) the analytic chain response of the DIRECTLY built chain (if_cascade.chain_response): the plotted 'chain total' and the spectral |H| panel, DERIVED atol 8 eps max|H_dB| + 8 eps
    (the same 6.1 log-domain sum of at most 5 section terms, evaluated by ext_if.chain_transfer_on on the lab side); (b) the step response if_iq.chain_step_response of the direct chain on the
    plotted grid (EXACT: same function, same inputs) and the default span (N + 1) x 8 / (2 pi f_c) (closed form, the B7 window); (c) the time-domain output: ext_chain.run of the lab's scenario
    with the DIRECT chain substituted, EXACT on every unmasked sample (masked: NaN in the view, the engine's declared placeholder 0); (d) each variant changes the plots it should."""
    st = L.set_fields(SCALED_IF, VARIANTS[name]) if VARIANTS[name] else SCALED_IF
    r = run(st, "B7")
    assert r["B7"].status == "EVALUATED", r["B7"].summary()
    ch = direct_chain(st)
    # (a) frequency response and the |H| panel of the spectrum
    pr = K.plot_data("s7_response", st, r)
    tot = pr.get("chain total")
    want = np.asarray(CAS.chain_response(ch, tot.x).mag_db)
    np.testing.assert_allclose(tot.y, want, rtol=0, atol=8 * EPS * float(np.max(np.abs(want))) + 8 * EPS)
    pd = K.plot_data("s7_phase_delay", st, r)
    resp = CAS.chain_response(ch, pd.get("chain total phase").x)
    np.testing.assert_allclose(pd.get("chain total group delay").y, resp.group_delay_s, rtol=0, atol=8 * EPS * float(np.max(np.abs(resp.group_delay_s))))
    ps = K.plot_data("s7_spectrum", st, r)
    assert ps.evaluated, ps.reason
    hs = [s for s in ps.series if s.name == "analytic |H(f)|"][0]
    w2 = np.asarray(CAS.chain_response(ch, np.abs(hs.x)).mag_db)
    np.testing.assert_allclose(hs.y, w2, rtol=0, atol=8 * EPS * float(np.max(np.abs(w2[np.isfinite(w2)]))) + 8 * EPS)
    # (b) step response of the chain and the default span
    pi = K.plot_data("s7_impulse_step", st, r)
    stp = pi.get("step response of the chain")
    n_post = st.if_chain.post_sections
    t_end = 8.0 / (2.0 * math.pi * st.if_chain.lpf_fc_hz) * (n_post + 1)
    assert stp.x[-1] == pytest.approx(t_end, rel=4 * EPS)                       # (N + 1) x (8 / (2 pi f_c)): two correctly rounded operations more than the linspace end
    assert same(stp.y, IFIQ.chain_step_response(ch, stp.x))
    # (c) time domain: the lab's scope-7 output against ext_chain.run with the DIRECT chain
    sc = C.build_scenario(st, "B7")
    er = EC.run(dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, chain=ch)))
    pw = K.plot_data("s7_waveform", st, r)
    masked = np.asarray(r["B7"].arrays["masked"])
    for ser, b in (("output I", "I"), ("output Q", "Q")):
        y = np.asarray(pw.get(ser).y)
        assert same(y[~masked], np.asarray(er.analog[b])[~masked]), (name, ser)
        assert np.all(np.isnan(y[masked]))
    # (d) the variant is not decorative
    if name != "base":
        b0 = run(SCALED_IF, "B7")
        base = {p: K.plot_data(p, SCALED_IF, b0) for p in ("s7_response", "s7_impulse_step", "s7_waveform")}
        assert not same(tot.y, base["s7_response"].get("chain total").y), name
        assert not same(pw.get("output I").y, base["s7_waveform"].get("output I").y), name
        assert not same(stp.y, base["s7_impulse_step"].get("step response of the chain").y) or not same(stp.x, base["s7_impulse_step"].get("step response of the chain").x), name


def test_the_amplifier_noise_budget_row_follows_e_n_and_the_post_sections():
    """Advanced parameter e_n (the BUDGET row; if_noise.output_variance of the DIRECT chain: EXACT) and its dependence on the topology (more sections, a narrower noise bandwidth)."""
    vals = {}
    for n in (0, 2):
        st = L.set_fields(SCALED_IF, {"if_chain.e_n_v_per_sqrt_hz": 1e-8, "if_chain.post_sections": n})
        d = K.derived_quantities("S7", st, run(st, "B7"))
        ch = direct_chain(st)
        want = math.sqrt(float(NZ.output_variance(ch, NZ.amplifier_source(ch)).total_variance_v2))
        assert d["amplifier_noise_output_rms_v"].value == want and d["amplifier_noise_output_rms_v"].status == "MODEL"
        vals[n] = want
    assert vals[2] < vals[0]


def test_a_disabled_chain_draws_the_theory_preview_of_the_controls_with_the_post_sections():
    st = L.set_fields(SCALED_IF, {"if_chain.enabled": False, "if_chain.post_sections": 2})
    r = run(st, "B7")
    pr = K.plot_data("s7_response", st, r)
    assert pr.evaluated and pr.theory_preview
    tot = pr.get("chain total")
    want = np.asarray(CAS.chain_response(direct_chain(st), tot.x).mag_db)
    np.testing.assert_allclose(tot.y, want, rtol=0, atol=8 * EPS * float(np.max(np.abs(want))) + 8 * EPS)
    assert K.plot_data("s7_waveform", st, r).status in ("NOT_REQUESTED", "STALE")


# ============================================================================================================ scope 8: I / Q channel inspection
def test_the_channel_option_is_a_validated_view_option_of_every_scope_8_plot():
    assert K.S8_CHANNELS == ("both", "I", "Q") and K.ViewOptions().s8_channel == "both"
    assert set(K.VIEW_OPTION_PLOTS["s8_channel"]) == set(K.PLOT_IDS["S8"])
    with pytest.raises(L.LabRefusal) as e:
        K.ViewOptions(s8_channel="X")
    assert e.value.parameter == "options.s8_channel"
    spec = {s.path: s for s in K.view_controls("S8")}["view.s8_channel"]
    assert spec.kind == "choice" and tuple(spec.choices) == K.S8_CHANNELS and spec.default == "both" and spec.invalidates("integrated") == ()


@pytest.mark.parametrize("ch", ["I", "Q"])
def test_one_converter_channel_alone_is_the_b8_result_of_that_channel(ch):
    """ORACLES: adc.quantize of the ideal samples of that channel with the state's ADCConfig (EXACT: no impairment is active in the preset), dsp_spectrum.amplitude_spectrum of that channel's
    real levels (EXACT, same function and inputs; one-sided [0, f_s / 2]), the bound |e| <= LSB / 2 of the unclipped quantizer error (exact)."""
    st = SAW5K
    r = run(st, "B8")
    b8 = r["B8"]
    p = ch.lower() + "_"
    other = "Q" if ch == "I" else "I"
    o = {"s8_channel": ch}
    a = st.adc
    assert not a.impairments_active
    cfg = ADC.ADCConfig(a.n_bits, a.v_ref_v, a.input_range)
    ps = K.plot_data("s8_sampling", st, r, o)
    assert ps.evaluated and [s.name for s in ps.series] == [f"analog {ch}", f"ideal sample {ch}"] and ps.derived["channel_shown"].value == ch
    assert not any(k.startswith(other.lower() + "_") for k in ps.derived)                           # the other channel's rows are not on this plot
    pq = K.plot_data("s8_quantized", st, r, o)
    x = np.asarray(pq.get(f"ideal sample {ch}").y)
    assert same(x, b8.arrays[f"{p}x_v"])
    q = ADC.quantize(x, cfg)
    assert same(pq.get(f"quantized level {ch}").y, q.level_v) and same(pq.get(f"code {ch}").y, q.codes)
    assert not any(s.name.endswith(f" {other}") for s in pq.series)
    pe = K.plot_data("s8_error", st, r, o)
    e = np.asarray(pe.get(f"quantization error {ch}").y)
    sat = np.asarray(b8.arrays[f"{p}saturated"], dtype=bool)
    assert np.all(np.abs(e[~sat]) <= 0.5 * cfg.step_v)
    sp = K.plot_data("s8_spectra", st, r, o)
    lev = sp.get(f"quantized levels (after digitization) {ch}")
    oracle = DSP.amplitude_spectrum(np.asarray(b8.arrays[f"{p}level_v"]), st.record.fs_hz, DW.make_window("hann", st.record.n_samples), n_fft=None, onesided=True)
    assert same(lev.x, oracle.freq_hz) and same(lev.y, oracle.values) and float(np.min(lev.x)) >= 0.0
    tr = K.plot_data("s8_transfer", st, r, o)
    assert [m.name for m in tr.markers] == [f"record samples {ch}"]
    # 'both' is the pre-C2c view: the two channels and the complex I + jQ spectrum (two-sided)
    both = K.plot_data("s8_spectra", st, r)
    assert float(np.min(both.get("quantized levels (after digitization)").x)) < 0.0 and "channel_shown" not in both.derived


def test_a_real_receiver_refuses_the_i_q_selection_by_name_and_draws_its_channel_with_both():
    r = run(REAL5K, "B8")
    for pid in K.PLOT_IDS["S8"]:
        bad = K.plot_data(pid, REAL5K, r, {"s8_channel": "I"})
        assert bad.status == "NOT_APPLICABLE" and bad.parameter == "options.s8_channel" and not bad.series, pid
        assert K.plot_data(pid, REAL5K, r).evaluated, pid


# ============================================================================================================ scope 8: the synthetic ADC examples write the authoritative fields
@pytest.mark.parametrize("name, vref", [("10 bit, 5 V reference, unipolar", 5.0), ("10 bit, 1.1 V reference, unipolar", 1.1)])
def test_an_adc_example_writes_the_authoritative_adc_fields_and_the_derived_lsb_is_the_closed_form(name, vref):
    st = K.apply_adc_example(SAW5K, name)
    a = st.adc
    assert (a.enabled, a.n_bits, a.v_ref_v, a.input_range, a.offset_v) == (True, 10, vref, "unipolar", 0.5 * vref)
    d = K.derived_quantities("S8", st, run(st, "B8"))
    assert d["lsb_v"].value == pytest.approx(vref / 1024.0, rel=EPS) and d["code_count"].value == 1024 and d["full_scale_v"].value == vref   # unipolar FS = V_ref, LSB = FS / 2^N
    ex = {e.name: e for e in K.adc_examples()}[name]
    assert "SYNTHETIC" in ex.label and "not a laboratory measurement" in ex.note


# ============================================================================================================ scope 9: the acquisition editors
@pytest.mark.parametrize("preset", ["ref_sawtooth_iq_single_scaled_if", "ref_triangle_iq_single_scaled_if", "ref_sfcw_iq_single_scaled_if"])
def test_the_editors_show_the_values_derived_from_the_authoritative_record_fields(preset):
    """Closed forms (DERIVED rtol 4 eps: at most two correctly rounded operations): M = f_s T_ramp, K = n / (f_s T_chirp_period), D = n / f_s."""
    st = L.preset_state(preset)
    g, rec = st.generator, st.record
    v = K.acquisition_editor_values(st)
    t_ramp = g.chirp_s if g.kind in ("sawtooth", "triangle") else g.t_rep_s
    t_cp = g.t_rep_s / (2 if g.kind == "triangle" else 1)
    assert v["samples_per_chirp"][0] == pytest.approx(rec.fs_hz * t_ramp, rel=4 * EPS) and v["samples_per_chirp"][1]
    assert v["n_chirps"][0] == pytest.approx(rec.n_samples / (rec.fs_hz * t_cp), rel=4 * EPS) and v["n_chirps"][1]
    assert v["duration_s"][0] == pytest.approx(rec.n_samples / rec.fs_hz, rel=4 * EPS)


def test_the_editors_write_record_fs_and_n_exactly_and_nothing_else():
    st = SAW5K
    g = st.generator
    new = K.apply_acquisition(st, "samples_per_chirp", 40)
    assert new.record.fs_hz == 40 / g.chirp_s and new.record.n_samples == st.record.n_samples
    new = K.apply_acquisition(st, "samples_per_chirp", 40.0)                          # what a FloatText returns: an integral float is that integer
    assert new.record.fs_hz == 40 / g.chirp_s
    new = K.apply_acquisition(st, "n_chirps", 100)
    assert new.record.n_samples == round(100 * st.record.fs_hz * g.t_rep_s) == 9800 and new.record.fs_hz == st.record.fs_hz
    new = K.apply_acquisition(st, "duration_s", 1.5)
    assert new.record.n_samples == 12000 and new.record.fs_hz == st.record.fs_hz
    diff = [p for p in L.field_paths(st) if L.get_field(new, p) != L.get_field(st, p)]
    assert diff == ["record.n_samples"]                                              # an editor writes the record fields only (one authoritative value per parameter)


@pytest.mark.parametrize("editor, value, parameter", [("n_chirps", 100.5, "n_chirps"), ("samples_per_chirp", 2.5, "samples_per_chirp"), ("n_chirps", True, "n_chirps"),
                                                      ("duration_s", 1.00001, "duration_s"), ("duration_s", "1", "duration_s"), ("nope", 1, "editor"), ("n_chirps", 0, "n_chirps")])
def test_a_request_that_is_not_met_exactly_is_refused_by_name(editor, value, parameter):
    with pytest.raises(L.LabRefusal) as e:
        K.apply_acquisition(SAW5K, editor, value)
    assert e.value.parameter == parameter


def test_a_cw_record_has_no_chirp_editor():
    v = K.acquisition_editor_values(CWI)
    assert v["samples_per_chirp"][1] is False and v["n_chirps"][1] is False and "generator.kind" in v["n_chirps"][2] and v["duration_s"][1]
    with pytest.raises(L.LabRefusal) as e:
        K.apply_acquisition(CWI, "samples_per_chirp", 10)
    assert e.value.parameter == "generator.kind"
    assert K.apply_acquisition(CWI, "duration_s", 30.0).record.n_samples == 1200


# ============================================================================================================ scope 9: the five-group separation
def test_the_table_separates_acquisition_observation_grid_resolution_and_zero_padding():
    """Closed forms: Delta R = c / (2 |S| T_keep) (DERIVED rtol 8 eps), Doppler cell 1 / (M T_rep) (rtol 8 eps), sweep cell c / (2 B) (rtol 8 eps), range grid f_s / N_FFT (EXACT, one
    division); the main lobe = dsp_window.mainlobe_width_3db_bins (independent call, refine) x the cell (rtol 8 eps). Zero padding x4: group 3 / 4 exactly, group 4 bit-identical, group 5 x 4."""
    st = SAW5K
    tab = K.acquisition_table(st, run(st))
    assert tuple(tab) == K.ACQUISITION_GROUPS and len(tab) == 5
    g1, g2, g3, g4, g5 = (tab[k] for k in K.ACQUISITION_GROUPS)
    rec, g, c = st.record, st.generator, st.propagation.c_mps
    assert g1["fs_hz"].value == rec.fs_hz and g1["n_samples"].value == rec.n_samples and "AUTHORITATIVE" in g1["fs_hz"].note
    assert g1["samples_per_chirp"].value == pytest.approx(rec.fs_hz * g.chirp_s, rel=4 * EPS)
    assert g2["record_duration_s"].value == rec.n_samples / rec.fs_hz
    t_keep, m, t_rep = g2["kept_window_s"].value, g2["chirps_analysed"].value, g2["t_rep_s"].value
    assert t_keep == pytest.approx((st.dsp.keep_stop_s - st.dsp.keep_start_s), rel=1e-9)              # the declared kept window, to the sample grid (1e-9: the floor(x + 1e-9) of the geometry)
    assert g2["slow_time_span_s"].value == m * t_rep
    assert g4["range_resolution_m"].value == pytest.approx(c / (2 * abs(g.slope_hz_per_s) * t_keep), rel=8 * EPS)
    assert g4["doppler_resolution_hz"].value == pytest.approx(1.0 / (m * t_rep), rel=8 * EPS)
    assert g4["sweep_range_resolution_m"].value == pytest.approx(c / (2 * abs(g.slope_hz_per_s) * g.chirp_s), rel=8 * EPS)
    assert g4["sweep_range_resolution_m"].value < g4["range_resolution_m"].value                        # the kept window is shorter than the ramp
    mb = DW.mainlobe_width_3db_bins(DW.make_window(st.dsp.window, int(g2["kept_samples_per_chirp"].value)), refine=True)
    assert g4["range_mainlobe_3db_m"].value == pytest.approx(mb * g4["range_resolution_m"].value, rel=8 * EPS)
    assert g3["range_grid_hz"].value == rec.fs_hz / g3["n_fft_range"].value
    assert g5["zero_padding_improves_resolution"].value is False and "never" in g5["zero_padding_improves_resolution"].note
    st4 = L.set_field(st, "dsp.n_fft", 4 * int(g3["n_fft_range"].value))
    t4 = K.acquisition_table(st4, run(st4))
    assert t4[K.ACQUISITION_GROUPS[2]]["range_bin_spacing_m"].value == pytest.approx(g3["range_bin_spacing_m"].value / 4, rel=4 * EPS)
    assert t4[K.ACQUISITION_GROUPS[2]]["range_grid_hz"].value == g3["range_grid_hz"].value / 4
    for k, d in g4.items():
        assert t4[K.ACQUISITION_GROUPS[3]][k].value == d.value, k                                          # zero padding never moves a resolution row
    assert t4[K.ACQUISITION_GROUPS[4]]["zero_padding_factor_range"].value == pytest.approx(4 * g5["zero_padding_factor_range"].value, rel=4 * EPS)


def test_without_a_current_b9_result_the_analysed_rows_say_why():
    tab = K.acquisition_table(SAW5K)
    g2, g4 = tab[K.ACQUISITION_GROUPS[1]], tab[K.ACQUISITION_GROUPS[3]]
    assert g2["record_duration_s"].status == "EVALUATED" and g4["record_resolution_hz"].status == "EVALUATED"
    for row in (g2["analysed_duration_s"], g2["kept_window_s"], g4["range_resolution_m"]):
        assert row.status == "NOT_EVALUATED" and math.isnan(row.value) and "B9" in row.note
    none = L.set_field(SAW5K, "dsp.route", "none")
    t = K.acquisition_table(none, run(none))
    assert t[K.ACQUISITION_GROUPS[1]]["analysed_duration_s"].status == "NOT_EVALUATED" and "no B9 result" in t[K.ACQUISITION_GROUPS[1]]["analysed_duration_s"].note


def test_the_sfcw_table_gives_the_stepped_bandwidth_cell_not_a_record_cell():
    """SFCW: the range cell is c / (2 N Delta f) of the stepped bandwidth (closed form, DERIVED rtol 8 eps) and the profile repeats beyond c / (2 Delta f); the record length gives no range cell,
    so no record main-lobe row is shown. 40 sweeps (the editor 'number of chirps': one sweep is one chirp) keep the run short."""
    st = K.apply_acquisition(L.preset_state("ref_sfcw_iq_single_scaled_if"), "n_chirps", 40)
    tab = K.acquisition_table(st, run(st))
    g4 = tab[K.ACQUISITION_GROUPS[3]]
    g, c = st.generator, st.propagation.c_mps
    assert g4["sfcw_range_resolution_m"].value == pytest.approx(c / (2 * g.sfcw_n_steps * g.sfcw_step_hz), rel=8 * EPS)
    assert g4["sfcw_unambiguous_range_m"].value == pytest.approx(c / (2 * g.sfcw_step_hz), rel=8 * EPS)
    assert "frequency_mainlobe_3db_hz" not in g4 and "range_resolution_m" not in g4
    assert tab[K.ACQUISITION_GROUPS[2]]["grid"].status == "NOT_EVALUATED"


def test_the_cw_table_of_the_researchers_0p2_hz_case():
    """The lab-class CW preset (the researcher's 0.2 Hz oscillation, preserved): T_rec = 25 s = 5 periods of 0.2 Hz, record cell 1 / T_rec = 0.04 Hz (EXACT closed forms of the preset's
    40 Hz x 1000 samples), grid f_s / N_FFT and its zero-padding factor (EXACT), no chirp row."""
    st = CWI
    assert st.targets.enabled[0].osc_frequency_hz == 0.2
    tab = K.acquisition_table(st, run(st))
    g1, g2, g3, g4, g5 = (tab[k] for k in K.ACQUISITION_GROUPS)
    assert g1["samples_per_chirp"].status == "NOT_EVALUATED" and "generator.kind" in g1["samples_per_chirp"].note
    assert g2["record_duration_s"].value == 25.0 and g4["record_resolution_hz"].value == 0.04
    n_fft = st.dsp.n_fft if st.dsp.n_fft is not None else st.record.n_samples
    assert g3["n_fft_record"].value == n_fft and g3["record_grid_hz"].value == st.record.fs_hz / n_fft
    assert g5["zero_padding_factor_record"].value == n_fft / st.record.n_samples
    mb = DW.mainlobe_width_3db_bins(DW.make_window(st.dsp.window, st.record.n_samples), refine=True)
    assert g4["frequency_mainlobe_3db_hz"].value == pytest.approx(mb / 25.0, rel=8 * EPS)
    # zero padding x 4.096 (dsp.n_fft = 4096 > N = 1000): the grid and the factor move (EXACT quotients), the cells do not
    st2 = L.set_field(st, "dsp.n_fft", 4096)
    t2 = K.acquisition_table(st2, run(st2))
    assert t2[K.ACQUISITION_GROUPS[2]]["record_grid_hz"].value == st.record.fs_hz / 4096 and t2[K.ACQUISITION_GROUPS[4]]["zero_padding_factor_record"].value == 4096 / 1000
    assert t2[K.ACQUISITION_GROUPS[3]]["record_resolution_hz"].value == 0.04 and t2[K.ACQUISITION_GROUPS[3]]["doppler_resolution_hz"].value == g4["doppler_resolution_hz"].value
