"""A0a fix pass, round 2 -- (1) ui-F5-residual-nfft: an EXPLICIT dsp.n_fft below the length the route's FFT transforms is REFUSED by the lab with the engine's named parameter (n_fft /
n_fft_range / n_fft_doppler), on every FFT route; the oracle is the ENGINE (ext_chain.apply_dsp on the digitalized record of the reference scenario, hand-written step parameters, no lab
code) and closed-form index arithmetic; (2) ui-F9: the isolated-mode contract is stated by validate() (informational finding I-ISOLATED-UPSTREAM) and pinned. SYNTHETIC; scaled scenes."""
import dataclasses
import math
import warnings

import pytest

from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as er
from fmcwsim import lab_core as L

warnings.simplefilter("ignore")


def S(state, **paths):
    return L.set_fields(state, {k.replace("__", "."): v for k, v in paths.items()})


def refusal_of(fn):
    try:
        fn()
    except Exception as exc:                                           # noqa: BLE001 - the engine's own refusal is the oracle
        return getattr(exc, "parameter", None)
    return None


_RECORDS = {}


def record_of(name):
    if name not in _RECORDS:
        sc = er.by_name(name).scenario
        _RECORDS[name] = (ec.run(dataclasses.replace(sc, dsp=()), with_truth=False).record, sc)
    return _RECORDS[name]


def lab_params(state):
    return sorted(f.parameter for f in L.validate(state).blocks["B9"].findings if f.id.startswith("L-DSP-NFFT") and f.status == "REFUSED")


# ---- engine step parameters, written by hand from the reference scenarios (NOT from lab_chain): (preset, lab route, lab extra fields, engine route, builder(sc, n_fft) -> [params])
def _saw_keep(sc):
    p = dict(sc.dsp[0].params)
    return dict(t_rep_s=p["t_rep_s"], t_keep_start_s=p["t_keep_start_s"], t_keep_stop_s=p["t_keep_stop_s"], slope_hz_per_s=p["slope_hz_per_s"], c_mps=p["c_mps"])


def _fmcw(sc, nf):
    return [{k: v for k, v in dict(d.params, n_fft=nf).items() if k not in ("fit_bracket_hz", "t_ref_s")} for d in sc.dsp]


CASES = [
    ("cw_displacement", "ref_cw_iq_single_lab_noif", {}, "cw_displacement",
     lambda sc, nf: [{k: v for k, v in dict(sc.dsp[0].params, spectrum_n_fft=nf).items() if k not in ("fit_bracket_hz", "t_ref_s")}]),
    ("cw_displacement_if", "ref_cw_iq_single_lab_if", {}, "cw_displacement",
     lambda sc, nf: [{k: v for k, v in dict(sc.dsp[0].params, spectrum_n_fft=nf).items() if k not in ("fit_bracket_hz", "t_ref_s")}]),
    ("fmcw_displacement", "ref_sawtooth_iq_single_scaled_noif", {}, "fmcw_displacement", _fmcw),
    ("fmcw_displacement_triangle", "ref_triangle_iq_single_scaled_noif", {}, "fmcw_displacement", _fmcw),
    ("range_time", "ref_sawtooth_iq_single_scaled_noif", {}, "range_time", lambda sc, nf: [dict(_saw_keep(sc), window="hann", n_fft=nf)]),
    ("range_time_if", "ref_sawtooth_iq_single_scaled_if", {}, "range_time", lambda sc, nf: [dict(_saw_keep(sc), window="hann", n_fft=nf)]),
    ("range_doppler", "ref_sawtooth_iq_single_scaled_noif", {}, "range_doppler",
     lambda sc, nf: [dict(_saw_keep(sc), wavelength_m=0.3, n_fft_range=nf, n_fft_doppler=nf)]),
    ("range_doppler_triangle", "ref_triangle_iq_single_scaled_noif", {}, "range_doppler",
     lambda sc, nf: [dict(_saw_keep(sc), wavelength_m=0.3, n_fft_range=nf, n_fft_doppler=nf)]),
    ("stft_ridge", "ref_sawtooth_iq_single_scaled_noif", {"dsp.stft_segment_length": 2000, "dsp.stft_hop": 1000}, "stft_ridge",
     lambda sc, nf: [dict(segment_length=2000, hop=1000, n_fft=nf)]),
    ("stft_ridge_cw", "ref_cw_iq_single_lab_noif", {"dsp.stft_segment_length": 300, "dsp.stft_hop": 100}, "stft_ridge",
     lambda sc, nf: [dict(segment_length=300, hop=100, n_fft=nf)]),
    ("sfcw_profile", "ref_sfcw_iq_single_scaled_noif", {"generator.sfcw_n_steps": 12}, "sfcw_profile", None),
]


def _engine_nfft_refusal(case, nf, window=None):
    """The parameter ('n_fft', 'n_fft_range', 'n_fft_doppler') the ENGINE names for this explicit n_fft, or None (it runs, or it is refused by another name)."""
    tag, preset, extra, route, build = case
    rec, sc = record_of(preset)
    out = []
    for p in build(sc, nf):
        if window is not None:
            p = dict(p, record_window_s=window)
        par = refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", route, p)))
        if par in ("n_fft", "n_fft_range", "n_fft_doppler"):
            return par
        if par is not None:                                                # refused earlier by another name: the n_fft rule is not reached
            return None
        out.append(par)
    return None


# the SFCW case needs a plan of 12 steps: its engine record is built from a re-parameterized scenario (below); the generic builder above covers the chirp / CW / STFT routes
CASES = [c for c in CASES if c[3] != "sfcw_profile"]


def _lab_state(case, window=None):
    tag, preset, extra, route, build = case
    st = S(L.preset_state(preset), dsp__route=route)
    st = L.set_fields(st, extra) if extra else st
    if window is not None:
        st = S(st, dsp__record_start_s=window[0], dsp__record_stop_s=window[1])
    return st


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("windowed", [False, True], ids=["whole_record", "record_window"])
def test_the_n_fft_floor_is_the_engine_threshold(case, windowed):
    """Derived: the engine refuses (parameter n_fft*) iff n_fft < the length it transforms; at the floor and above it does not. The lab floor must give the same verdict at floor - 1,
    floor, floor + 1 and half the floor, for the whole record and for a declared record window (the sub-record the estimator receives)."""
    tag, preset, extra, route, build = case
    base = _lab_state(case)
    rec_p = base.record
    window = (rec_p.t0_s + 0.25 * rec_p.t_obs_s, rec_p.t0_s + 0.85 * rec_p.t_obs_s) if windowed else None
    st0 = _lab_state(case, window)
    floors = L.dsp_n_fft_floors(st0)
    assert floors, (tag, "the route must have a floor")
    top = max(f.minimum for f in floors)
    seen_refused = seen_run = False
    for nf in sorted({max(8, top // 2), max(8, min(f.minimum for f in floors) - 1), max(8, min(f.minimum for f in floors)), top - 1, top, top + 1}):
        st = S(st0, dsp__n_fft=nf)
        eng = _engine_nfft_refusal(case, nf, window)
        lab = lab_params(st)
        if eng is None:
            assert lab == [], (tag, nf, lab)
            seen_run = True
        else:
            # the engine names the FIRST violated parameter (n_fft_range before n_fft_doppler); the lab lists every violated one
            assert eng in lab and (lab == [eng] or (eng == "n_fft_range" and lab == ["n_fft_doppler", "n_fft_range"])), (tag, nf, eng, lab)
            assert L.validate(st).blocks["B9"].status == "REFUSED" and not L.validate(st).blocks["B9"].runnable
            seen_refused = True
    assert seen_refused and seen_run, (tag, windowed)
    assert lab_params(S(st0, dsp__n_fft=None)) == []                     # None = the route's default: never refused


def test_the_floors_of_the_scaled_sawtooth_reference_are_the_closed_form_lengths():
    """DERIVED by hand: f_s = 8000 Hz, T_rep = 12.25 ms -> 98 samples per repetition; kept window [2.5, 10) ms -> j_lo = 20, j_hi = 80 -> K = 60; the record of 20090 samples starts at
    t0 = 0 on the anchor: repetitions m = 0 ... floor((20090 - 80) / 98) = 204 -> M = 205."""
    st = S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="range_doppler")
    assert st.record.n_samples == 20090 and st.record.fs_hz == 8000.0 and st.record.t0_s == 0.0
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(st)] == [("n_fft_range", 60), ("n_fft_doppler", 205)]
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(S(st, dsp__route="range_time"))] == [("n_fft", 60)]
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(S(st, dsp__route="fmcw_displacement"))] == [("n_fft", 60)]
    # triangle: T_rep = 2 T_c = 20 ms -> 160 samples; up ramp [2.5, 10) ms -> K = 60; down ramp [12.5, 20) ms -> K = 60; M = floor((20000 - 80) / 160) + 1 = 125
    tri = S(L.preset_state("ref_triangle_iq_single_scaled_noif"), dsp__route="range_doppler")
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(tri)] == [("n_fft_range", 60), ("n_fft_doppler", 125)]
    # CW: the whole record; STFT: the declared segment; SFCW: the plan steps
    cw = S(L.preset_state("ref_cw_iq_single_lab_noif"), dsp__route="cw_displacement")
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(cw)] == [("n_fft", 1000)]
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(S(cw, dsp__route="stft_ridge", dsp__stft_segment_length=300, dsp__stft_hop=100))] == [("n_fft", 300)]
    sf = S(L.preset_state("ref_sfcw_iq_single_scaled_noif"), dsp__route="sfcw_profile")
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(sf)] == [("n_fft", sf.generator.sfcw_n_steps)]


def test_the_scaled_preset_n_fft_stays_active_on_stft_and_a_longer_segment_is_refused_by_name():
    """The review case: the scaled sawtooth presets carry n_fft = 1024; switching the route to stft_ridge keeps it active, so a segment of 2048 or more is refused (n_fft) until n_fft is
    raised or cleared; the engine agrees on both sides (hand-written step)."""
    st = S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="stft_ridge", dsp__stft_segment_length=2048, dsp__stft_hop=1024)
    assert st.dsp.n_fft == 1024 and st.dsp.is_active("n_fft")
    rec, _ = record_of("ref_sawtooth_iq_single_scaled_noif")
    assert refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", "stft_ridge", dict(segment_length=2048, hop=1024, n_fft=1024)))) == "n_fft"
    assert lab_params(st) == ["n_fft"] and L.validate(st).blocks["B9"].status == "REFUSED"
    assert refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", "stft_ridge", dict(segment_length=2048, hop=1024)))) is None
    assert lab_params(S(st, dsp__n_fft=None)) == [] and lab_params(S(st, dsp__n_fft=2048)) == []
    assert lab_params(S(st, dsp__stft_segment_length=1024, dsp__stft_hop=512)) == []
    status, reason = L.option_status(st, "dsp.n_fft", 1024)
    assert status == "REFUSED" and "n_fft" in reason and "2048" in reason


def test_sfcw_n_fft_floor_is_the_number_of_plan_steps_like_the_engine():
    """N = plan steps (the generator's sfcw_n_steps); the engine record of a 12-step plan (re-parameterized reference, direct fmcwsim calls) refuses n_fft < 12 by name 'n_fft'."""
    from fmcwsim import dsp_sfcw as sf
    from fmcwsim import waveform as wf
    sc0 = er.by_name("ref_sfcw_iq_single_scaled_noif").scenario
    w0 = sc0.mixer.scene.waveform
    n = 12
    w = wf.SteppedFrequencyWaveform(w0.f0, w0.df, n, w0.T_step)                                  # the same sweep with 12 steps (direct fmcwsim construction)
    sc = dataclasses.replace(sc0, mixer=dataclasses.replace(sc0.mixer, scene=dataclasses.replace(sc0.mixer.scene, waveform=w)), dsp=())
    rec = ec.run(sc, with_truth=False).record
    old = sc0.dsp[0].params["plan"]
    plan = sf.SfcwPlan.from_waveform(w, phase_convention=old.phase_convention, settle_s=old.settle_s, max_range_m=old.max_range_m, c_mps=old.c_mps, min_samples_per_dwell=1)
    assert plan.n_steps == n
    st = S(L.preset_state("ref_sfcw_iq_single_scaled_noif"), dsp__route="sfcw_profile", generator__sfcw_n_steps=n)
    for nf, par in ((8, "n_fft"), (n - 1, "n_fft"), (n, None), (n + 1, None)):
        eng = refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", "sfcw_profile", dict(plan=plan, window="hann", n_fft=nf))))
        assert eng == par, (nf, eng)
        assert lab_params(S(st, dsp__n_fft=nf)) == ([par] if par else []), nf
        eng2 = refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", "sfcw_displacement", dict(sc0.dsp[0].params, plan=plan, n_fft=nf))))
        assert (eng2 if eng2 == "n_fft" else None) == par, (nf, eng2)
        assert lab_params(S(st, dsp__route="sfcw_displacement", dsp__n_fft=nf)) == ([par] if par else []), nf


def test_grid_aligned_record_windows_count_their_samples_like_the_engine():
    """A record window [lo, hi) holds the samples t_k with lo <= t_k < hi: a bound ON the grid keeps lo and drops hi (ext_chain._window_record). CW (f_s = 40 Hz, t0 = 0): [100, 600) / f_s
    -> N = 500 -> n_fft 499 refused, 500 passes the FFT rule. Scaled sawtooth (98 samples per repetition): [40 x 98, 140 x 98) / f_s -> 9800 samples starting on the anchor grid
    -> M = 100 repetitions (m = 40 ... 139 counted from the original anchor, re-based by the window); the engine's n_fft_doppler refusal falls exactly there."""
    cw_rec, cw_sc = record_of("ref_cw_iq_single_lab_noif")
    cw = S(L.preset_state("ref_cw_iq_single_lab_noif"), dsp__route="cw_displacement", dsp__record_start_s=100 / 40.0, dsp__record_stop_s=600 / 40.0)
    win = (100 / 40.0, 600 / 40.0)
    base = {k: v for k, v in dict(cw_sc.dsp[0].params).items() if k not in ("fit_bracket_hz", "t_ref_s")}
    for nf, par in ((499, "n_fft"), (500, None)):
        eng = refusal_of(lambda: ec.apply_dsp(cw_rec, ec.DSPStep("x", "cw_displacement", dict(base, spectrum_n_fft=nf, record_window_s=win))))
        assert (eng if eng == "n_fft" else None) == par, (nf, eng)
        assert lab_params(S(cw, dsp__n_fft=nf)) == ([par] if par else []), nf
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(cw)] == [("n_fft", 500)]
    rec, sc = record_of("ref_sawtooth_iq_single_scaled_noif")
    fs = 8000.0
    win = (40 * 98 / fs, 140 * 98 / fs)
    rd = S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="range_doppler", dsp__record_start_s=win[0], dsp__record_stop_s=win[1])
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(rd)] == [("n_fft_range", 60), ("n_fft_doppler", 100)]
    for nf, par in ((99, "n_fft_doppler"), (100, None)):
        eng = refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", "range_doppler", dict(_saw_keep(sc), wavelength_m=0.3, n_fft_range=nf, n_fft_doppler=nf, record_window_s=win))))
        assert eng == par, (nf, eng)
        assert lab_params(S(rd, dsp__n_fft=nf)) == ([par] if par else []), nf
    # a record whose FIRST SAMPLE is off the repetition grid (t0 = half a sample): the engine refuses the anchor by name, whatever n_fft; the lab states the range floor it can derive
    # and no repetition floor (the geometry is refused elsewhere)
    t0 = 0.5 / fs
    rec2 = ec.run(dataclasses.replace(sc, t0_s=t0, dsp=()), with_truth=False).record
    assert refusal_of(lambda: ec.apply_dsp(rec2, ec.DSPStep("x", "range_doppler", dict(_saw_keep(sc), wavelength_m=0.3, n_fft_range=4096, n_fft_doppler=4096)))) == "t_anchor_s"
    off = S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="range_doppler", record__t0_s=t0)
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(off)] == [("n_fft_range", 60)]


def test_triangle_fmcw_displacement_floor_is_the_larger_of_the_two_ramps():
    """DERIVED + engine: with f_s = 8 kHz, T_c = 79.5 samples (T_rep = 159 samples), the kept window [20.3, 78.6) samples holds K_up = ceil(78.6) - ceil(20.3) = 79 - 21 = 58 samples on the
    up ramp and K_down = ceil(158.1) - ceil(99.8) = 159 - 100 = 59 on the down ramp (the half-sample ramp length makes the two differ). The engine runs both steps in order: n_fft = 58 passes
    the up ramp and is refused ('n_fft') by the down ramp, n_fft = 57 by the up ramp; the lab floor is 59. (The engine's geometry is independent of the physical waveform: the same
    digitalized record is used with the hand-written step parameters.) A down-ramp window that leaves the repetition does not lower the up-ramp floor."""
    rec, sc = record_of("ref_triangle_iq_single_scaled_noif")
    fs, tc, trep, ks, ke = 8000.0, 79.5 / 8000.0, 159 / 8000.0, 20.3 / 8000.0, 78.6 / 8000.0
    up, dn = dict(sc.dsp[0].params), dict(sc.dsp[1].params)

    def step(p, off, nf, k_stop=ke):
        q = {k: v for k, v in dict(p, t_rep_s=trep, t_keep_start_s=ks + off, t_keep_stop_s=k_stop + off, n_fft=nf).items() if k not in ("fit_bracket_hz", "t_ref_s")}
        return ec.DSPStep("x", "fmcw_displacement", q)

    st = S(L.preset_state("ref_triangle_iq_single_scaled_noif"), dsp__route="fmcw_displacement", generator__chirp_s=tc, dsp__keep_start_s=ks, dsp__keep_stop_s=ke)
    assert abs(st.generator.t_rep_s * fs - 159.0) < 1e-9
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(st)] == [("n_fft", 59)]
    for nf, par in ((57, "n_fft"), (58, "n_fft")):
        first = refusal_of(lambda: ec.apply_dsp(rec, step(up, 0.0, nf))) or refusal_of(lambda: ec.apply_dsp(rec, step(dn, tc, nf)))
        assert first == par, (nf, first)
        assert lab_params(S(st, dsp__n_fft=nf)) == ["n_fft"], nf
    assert refusal_of(lambda: ec.apply_dsp(rec, step(up, 0.0, 58))) is None                      # the up ramp alone would pass at 58: the lab floor must come from the larger K
    assert lab_params(S(st, dsp__n_fft=59)) == []                                              # at 59 the engine no longer names n_fft (it stops at step_margin, unrelated)
    # the down window leaves the repetition (ke + T_c > T_rep): refused by another name; the up-ramp floor still stands
    bad = S(st, dsp__keep_stop_s=80.6 / fs)
    assert refusal_of(lambda: ec.apply_dsp(rec, step(dn, tc, 4096, 80.6 / fs))) == "t_keep_stop_s"
    assert [(f.parameter, f.minimum) for f in L.dsp_n_fft_floors(bad)] == [("n_fft", 60)]       # K_up = ceil(80.6) - ceil(20.3) = 81 - 21 = 60
    assert refusal_of(lambda: ec.apply_dsp(rec, step(up, 0.0, 59, 80.6 / fs))) == "n_fft"


def test_range_doppler_names_both_parameters_and_the_engine_reports_the_first():
    st = S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="range_doppler")
    rec, sc = record_of("ref_sawtooth_iq_single_scaled_noif")
    base = dict(_saw_keep(sc), wavelength_m=0.3)
    for nf, eng_par, lab_expected in ((30, "n_fft_range", ["n_fft_doppler", "n_fft_range"]), (59, "n_fft_range", ["n_fft_doppler", "n_fft_range"]), (60, "n_fft_doppler", ["n_fft_doppler"]),
                                      (204, "n_fft_doppler", ["n_fft_doppler"]), (205, None, []), (4096, None, [])):
        assert refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", "range_doppler", dict(base, n_fft_range=nf, n_fft_doppler=nf)))) == eng_par, nf
        assert lab_params(S(st, dsp__n_fft=nf)) == lab_expected, nf
    f = [x for x in L.validate(S(st, dsp__n_fft=100)).findings if x.id == "L-DSP-NFFT-DOPPLER"][0]
    assert f.parameter == "n_fft_doppler" and f.block == "B9" and f.status == "REFUSED" and "205" in f.summary and "dsp.n_fft" in f.controls
    assert set(f.controls) <= set(L.field_registry(S(st, dsp__n_fft=100)))


def test_an_inactive_or_undeclared_n_fft_is_never_refused():
    """n_fft is inactive on cw_sidebands / iq_identifiability (the engine does not take it); with no declared keep window the missing hypothesis is the finding, not n_fft."""
    cw = S(L.preset_state("ref_cw_iq_single_lab_noif"), dsp__route="cw_sidebands")
    assert not cw.dsp.is_active("n_fft") and lab_params(cw) == []
    saw = L.preset_state("ref_sawtooth_iq_single_scaled_noif")
    assert lab_params(S(saw, dsp__route="iq_identifiability")) == []
    nokeep = S(saw, dsp__route="range_doppler", dsp__keep_start_s=None, dsp__keep_stop_s=None, dsp__n_fft=8)
    assert L.dsp_n_fft_floors(nokeep) == () and lab_params(nokeep) == []
    assert any(f.id == "L-DSP-REQUIRED-keep" for f in L.validate(nokeep).findings)
    assert lab_params(S(saw, dsp__route="none", dsp__n_fft=8)) == []


def test_every_reference_preset_keeps_its_own_n_fft_runnable():
    """The reference presets run in the engine with their own n_fft: the new rule must not refuse any of them (no false REFUSED)."""
    for name in L.reference_preset_names():
        st = L.preset_state(name)
        if st.dsp.route == "none":
            continue
        assert lab_params(st) == [], name


# ================================================================================================ ui-F9: the isolated-mode contract is stated, not silent
def test_isolated_mode_states_that_upstream_edits_are_not_seen():
    """isolated: an edit invalidates ONLY its own block (pinned), and validate() says, for every block below it, which of the user's upstream blocks it does not see
    (informational: the status of the block does not move); integrated: nothing to say."""
    base = dataclasses.replace(L.default_state("scaled_educational"), mode="isolated")
    assert L.invalidated_blocks("generator.f0_hz", "isolated") == ("B1",) and L.invalidated_blocks("tx.gain_db", "isolated") == ("B2",)
    assert L.invalidated_blocks("generator.f0_hz", "integrated") == L.BLOCKS
    assert all(L.isolated_unseen_blocks(base, b) == () for b in L.BLOCKS)                       # the canonical scene: nothing is hidden
    assert not [f for f in L.validate(base).findings if f.id == "I-ISOLATED-UPSTREAM"]
    tid = base.targets.targets[0].id
    ed = S(base, generator__f0_hz=base.generator.f0_hz * 1.5, tx__gain_db=base.tx.gain_db + 3.0)
    ed = L.set_field(ed, f"targets[{tid}].range_m", base.targets.targets[0].range_m * 0.8)         # the shared scene is the user's in every block: never 'unseen'
    assert L.isolated_unseen_blocks(ed, "B1") == () and L.isolated_unseen_blocks(ed, "B2") == ("B1",)
    assert L.isolated_unseen_blocks(ed, "B6") == ("B1", "B2") and L.isolated_unseen_blocks(ed, "B9") == ("B1", "B2")
    rep = L.validate(ed)
    for b in L.BLOCKS:
        notes = [f for f in rep.blocks[b].findings if f.id == "I-ISOLATED-UPSTREAM"]
        if b in ("B1",):
            assert not notes
        else:
            assert len(notes) == 1 and notes[0].informational and notes[0].status == "SUPPORTED" and notes[0].reason == L.ISOLATED_MODE_STATEMENT
            assert "B1" in notes[0].summary and "CANONICAL" in notes[0].summary
        assert rep.blocks[b].status == L.validate(dataclasses.replace(ed, mode="isolated")).blocks[b].status
    integ = L.validate(dataclasses.replace(ed, mode="integrated"))
    assert not [f for f in integ.findings if f.id == "I-ISOLATED-UPSTREAM"]
    assert "INTEGRATED" in L.ISOLATED_MODE_STATEMENT and "only its own block" in L.ISOLATED_MODE_STATEMENT
    with pytest.raises(L.LabRefusal):
        L.isolated_unseen_blocks(ed, "B10")


def test_the_cw_envelope_noise_study_is_refused_in_isolated_mode_and_the_note_names_the_cause():
    """The ui-F9 consequence, demonstrated and explained: with a CW generator of the user and envelope noise, ISOLATED B6 is judged on the canonical sawtooth (R-NOISE-ENV-SWEPT) and the
    report says that B1 is not seen; INTEGRATED mode runs the user's CW generator (no refusal)."""
    cw = S(L.preset_state("ref_cw_iq_single_lab_noif"), mixer__noise_mode="envelope", mixer__noise_additive_band_hz=5.0)
    iso, integ = dataclasses.replace(cw, mode="isolated"), dataclasses.replace(cw, mode="integrated")
    assert iso.generator.kind == "cw"
    fi = [f for f in L.validate(iso).blocks["B6"].findings]
    assert any(f.id == "R-NOISE-ENV-SWEPT" and f.status == "REFUSED" for f in fi)
    note = [f for f in fi if f.id == "I-ISOLATED-UPSTREAM"]
    assert note and "B1" in note[0].summary and "INTEGRATED" in note[0].reason
    assert not [f for f in L.validate(integ).blocks["B6"].findings if f.id == "R-NOISE-ENV-SWEPT" and f.status == "REFUSED"]
