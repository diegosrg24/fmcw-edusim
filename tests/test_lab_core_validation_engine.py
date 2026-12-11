"""A0a fix pass -- the validation rules of fmcwsim/lab_core.py against the ENGINE itself (direct fmcwsim calls with the identical configuration; the oracle is the engine's own
refusal / array, or a closed form): the IF output-bound table (every reference cell, refused just below / runs just above the tabulated bound), the jitter / aperture guard (t0),
the dense analog grid versus the hashes, the receive pattern / PLF dependency of the echo amplitudes, the pattern aperture / direction validity, the total-output resolution rule,
the DSP field activity (derived from ROUTE_PARAMETERS) and the declared hypotheses each DSP route requires. SYNTHETIC; scaled scenes, short records."""
import dataclasses
import math
import warnings

import numpy as np
import pytest

from fmcwsim import adc_nonideal as an
from fmcwsim import antenna_pattern as ap
from fmcwsim import ext_chain as ec
from fmcwsim import ext_mixer as em
from fmcwsim import ext_reference as er
from fmcwsim import lab_core as L
from fmcwsim import motion_scene as ms

warnings.simplefilter("ignore")
SCALED = L.default_state("scaled_educational")
LAB = L.default_state("lab_class_example")
SAW_SC = er.by_name("ref_sawtooth_iq_single_scaled_noif").scenario


def S(state, **paths):
    return L.set_fields(state, {k.replace("__", "."): v for k, v in paths.items()})


def refusal_of(fn):
    """(parameter, message) of the exception the engine raises, or None when it runs."""
    try:
        fn()
    except Exception as exc:                                           # noqa: BLE001 - the engine's own refusal is the oracle
        return getattr(exc, "parameter", None), str(exc)
    return None


def findings(state, fid):
    return [f for f in L.validate(state).findings if f.id == fid]


# ================================================================================================ the IF output-bound table (sci-A0a-R02 / ui-F2)
IF_CELLS = ["ref_sawtooth_iq_single_lab_if", "ref_sawtooth_iq_multi_lab_if", "ref_triangle_iq_single_lab_if", "ref_triangle_iq_multi_lab_if",
            "ref_sawtooth_iq_single_scaled_if", "ref_sawtooth_iq_multi_scaled_if", "ref_triangle_iq_single_scaled_if", "ref_triangle_iq_multi_scaled_if",
            "ref_sfcw_iq_single_scaled_if", "ref_sfcw_iq_multi_scaled_if"]
IF_CELLS += [n.replace("_iq_", "_real_") for n in IF_CELLS]                    # the real-architecture cells share the bound of their I/Q cell (build_lab/A0a/fix2/if_bound_max_all.json)


def _cell_key(name):
    kind = name.split("_")[1]
    return ("lab_class_example" if name.endswith("_lab_if") else "scaled_educational", kind, "_multi_" in name)


@pytest.mark.parametrize("name", IF_CELLS)
def test_the_if_bound_table_is_the_engine_refusal_threshold_of_each_reference_cell(name):
    """DERIVED: the accepted propagator refuses (parameter if_spec.output_tolerance_v) iff its output bound exceeds the tolerance. The tabulated bound is the maximum of that bound
    over the record (EMPIRICAL, 8 digits, relative error <= 5e-9): at tolerance = 1.001 x bound the run must succeed and at 0.999 x bound it must be refused; the lab predicts the
    refusal (expected_run) exactly on the refused side and never predicts it on the other side."""
    bound = L._IF_BOUND_REFERENCE_V[_cell_key(name)]
    sc = er.by_name(name).scenario
    st = L.preset_state(name)
    for factor, refused in ((0.999, True), (1.001, False)):
        tol = bound * factor
        eng = refusal_of(lambda: ec.run(dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, output_tolerance_v=tol), dsp=()), with_truth=False))
        lab = [f for f in findings(L.set_field(st, "if_chain.output_tolerance_v", tol), "R-IF-BOUND-TOLERANCE") if f.expected_run is not None]
        if refused:
            assert eng is not None and eng[0] == "if_spec.output_tolerance_v", (name, factor, eng)
            assert lab and lab[0].expected_run == eng[0]
        else:
            assert eng is None, (name, factor, eng)
            assert not lab
    # the reference tolerance of the cell itself: the lab expectation equals the reference's own expected_run
    r = er.by_name(name)
    exp = [f for f in findings(st, "R-IF-BOUND-TOLERANCE") if f.expected_run is not None]
    assert bool(exp) == (r.expected_run["status"] == "REFUSED_AT_RUN")


def _engine_bound_max_v(sc):
    """Maximum of the DERIVED output error bound [V] of the accepted propagator over the record (the quantity the engine compares with the tolerance), run with a tolerance that never refuses."""
    r = ec.run(dataclasses.replace(sc, dsp=(), if_spec=dataclasses.replace(sc.if_spec, output_tolerance_v=1.0e12)), with_truth=False)
    return max(float(np.nanmax(np.asarray(o.output_error_bound_v)[~np.asarray(o.masked)])) for o in r.if_.outputs.values() if (~np.asarray(o.masked)).any())


def _engine_refuses_tolerance(sc, tol):
    eng = refusal_of(lambda: ec.run(dataclasses.replace(sc, dsp=(), if_spec=dataclasses.replace(sc.if_spec, output_tolerance_v=tol)), with_truth=False))
    assert eng is None or eng[0] == "if_spec.output_tolerance_v", eng
    return eng is not None


def test_the_if_bound_prediction_is_made_only_on_the_reference_cell_not_on_an_edited_chain():
    """sci-A0a-R02b (DERIVED + engine oracle): the tabulated bound B_ref belongs to the reference cell; the engine's own bound moves with the IF gain (linear: x 0.5 -> x 0.5) and the
    filter order. At a tolerance strictly between the engine bound b and B_ref the engine decides opposite to the naive 'tol < B_ref' prediction (gain x 0.5: b < tol < B_ref, engine RUNS;
    order + 2: B_ref < tol < b, engine REFUSES). The lab must predict neither: expected_run None, the finding names if_chain as the difference. The reference cell itself is predicted."""
    name = "ref_sawtooth_iq_multi_scaled_if"
    sc, st = er.by_name(name).scenario, L.preset_state(name)
    b_ref = L._IF_BOUND_REFERENCE_V[_cell_key(name)]
    from fmcwsim import if_filter as flt
    chain = sc.if_spec.chain
    assert chain.lpf.family == "butterworth" and chain.hpf is None
    chain_o4 = dataclasses.replace(chain, lpf=flt.design("butterworth", chain.lpf.order + 2, chain.lpf.fc_hz))              # a fresh 6.1 design (the chain checks bit-equality)
    edits = {"gain x0.5": (dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, chain=dataclasses.replace(chain, gain_v=chain.gain_v * 0.5))),
                           S(st, if_chain__gain_v=st.if_chain.gain_v * 0.5)),
             "order +2": (dataclasses.replace(sc, if_spec=dataclasses.replace(sc.if_spec, chain=chain_o4)), S(st, if_chain__lpf_order=st.if_chain.lpf_order + 2))}
    assert abs(_engine_bound_max_v(sc) - b_ref) <= 1.0e-6 * b_ref                                   # the table value IS the engine's bound of the unedited cell
    for tag, (esc, est) in edits.items():
        b = _engine_bound_max_v(esc)
        assert abs(b - b_ref) > 0.1 * b_ref, (tag, b, b_ref)                                         # the edit really moves the engine bound by > 10 %
        tol = math.sqrt(b * b_ref)                                                                    # strictly between the two bounds (geometric mean)
        assert _engine_refuses_tolerance(esc, tol) == (b > tol), (tag, b, tol)
        assert (b_ref > tol) != (b > tol)                                                             # the naive table prediction would be WRONG here
        f = findings(L.set_field(est, "if_chain.output_tolerance_v", tol), "R-IF-BOUND-TOLERANCE")[0]
        assert f.expected_run is None and f.status == "NOT_EVALUATED" and "differs from that reference cell in if_chain" in f.summary and "EXPECTED" not in f.summary, tag
        assert L.if_bound_reference_differences(est) == ("if_chain",), tag
    # the unedited reference cell at the same kind of tolerance IS predicted, and the engine agrees
    tol = 0.5 * b_ref
    assert findings(L.set_field(st, "if_chain.output_tolerance_v", tol), "R-IF-BOUND-TOLERANCE")[0].expected_run == "if_spec.output_tolerance_v" and _engine_refuses_tolerance(sc, tol)


def test_the_if_bound_prediction_follows_the_record_length_with_the_causal_prefix_argument():
    """DERIVED: the IF propagator is causal and the records share t0 and f_s, so the bound of a LONGER record contains the reference record's maximum: b(2 n_ref) >= B_ref (the refusal at
    tol < B_ref stays certain, engine oracle). EMPIRICAL: a record of >= 10 repetitions but shorter than the reference has b >= 0.9 B_ref on the cells measured (0.9406 smallest); below
    10 repetitions no prediction. The lab predicts exactly there."""
    name = "ref_sawtooth_iq_single_scaled_if"
    sc, st = er.by_name(name).scenario, L.preset_state(name)
    b_ref = L._IF_BOUND_REFERENCE_V[_cell_key(name)]
    b_long = _engine_bound_max_v(dataclasses.replace(sc, n_samples=2 * sc.n_samples))
    assert b_long >= b_ref * (1.0 - 1.0e-9)                                                           # prefix property (the first n_ref samples reproduce the reference maximum)
    long_st = S(st, record__n_samples=2 * sc.n_samples, if_chain__output_tolerance_v=0.999 * b_ref)
    assert [f.expected_run for f in findings(long_st, "R-IF-BOUND-TOLERANCE")][0] == "if_spec.output_tolerance_v"
    assert _engine_refuses_tolerance(dataclasses.replace(sc, n_samples=2 * sc.n_samples), 0.999 * b_ref)
    # shorter records: the worst measured class (triangle, scaled, two non-oscillating rows) and the lab-class sawtooth with its huge bound
    for cell in ("ref_triangle_iq_multi_scaled_if", "ref_sawtooth_iq_multi_lab_if"):
        sc2, st2 = er.by_name(cell).scenario, L.preset_state(cell)
        spb = round(st2.generator.t_rep_s * st2.record.fs_hz)
        b2 = L._IF_BOUND_REFERENCE_V[_cell_key(cell)]
        short = dataclasses.replace(sc2, n_samples=10 * spb)
        b_short = _engine_bound_max_v(short)
        assert 0.9 * b2 <= b_short <= b2 * (1.0 + 1.0e-9), (cell, b_short, b2)                       # the empirical factor and the prefix monotonicity
        for tol, predicted in ((0.85 * b2, True), (0.95 * b2, False), (1.05 * b2, False)):
            f = findings(S(st2, record__n_samples=10 * spb, if_chain__output_tolerance_v=tol), "R-IF-BOUND-TOLERANCE")[0]
            assert (f.expected_run is not None) == predicted, (cell, tol)
            if predicted:
                assert _engine_refuses_tolerance(short, tol)                                          # and the engine does refuse
        below = findings(S(st2, record__n_samples=10 * spb - 1, if_chain__output_tolerance_v=0.5 * b2), "R-IF-BOUND-TOLERANCE")[0]
        assert below.expected_run is None and "differs from that reference cell in record" in below.summary


def test_if_bound_reference_differences_names_every_part_that_moves_the_bound():
    st = L.preset_state("ref_sawtooth_iq_multi_scaled_if")
    assert L.if_bound_reference_differences(st) == ()
    assert L.if_bound_reference_differences(S(st, if_chain__output_tolerance_v=0.123)) == ()               # the tolerance is the compared quantity, not a difference
    ids = [t.id for t in st.targets.enabled]
    assert L.if_bound_reference_differences(L.set_field(st, f"targets[{ids[0]}].name", "renamed")) == ()   # a name carries no physics
    assert L.if_bound_reference_differences(L.set_field(st, f"targets[{ids[-1]}].enabled", False)) == ("targets",)
    assert L.if_bound_reference_differences(L.add_target(st, L.TargetSpec(id="extra", motion="static", range_m=0.7))) == ("targets",)
    assert L.if_bound_reference_differences(S(st, tx__a_in_v=st.tx.a_in_v * 2)) == ("tx",)
    assert L.if_bound_reference_differences(S(st, rx__lna_gain_db=st.rx.lna_gain_db + 3.0)) == ("rx",)
    assert L.if_bound_reference_differences(S(st, mixer__lo_amplitude_v=st.mixer.lo_amplitude_v * 2)) == ("mixer",)
    assert L.if_bound_reference_differences(S(st, propagation__c_mps=st.propagation.c_mps * 1.01)) == ("propagation",)
    assert L.if_bound_reference_differences(S(st, generator__bandwidth_hz=st.generator.bandwidth_hz * 0.5)) == ("generator",)
    spb = round(st.generator.t_rep_s * st.record.fs_hz)
    assert L.if_bound_reference_differences(S(st, record__n_samples=st.record.n_samples // 2)) == ()                    # a moderately shorter / longer record keeps the cell (record factor)
    assert L.if_bound_reference_differences(S(st, record__n_samples=10 * spb)) == () and L.if_bound_reference_differences(S(st, record__n_samples=10 * spb - 1)) == ("record",)
    assert L.if_bound_reference_differences(S(st, record__fs_hz=st.record.fs_hz * 2)) == ("record",)
    assert L.if_bound_reference_differences(S(st, record__t0_s=st.record.t0_s + 0.01)) == ("record",)
    assert L.if_bound_reference_differences(S(st, if_chain__lpf_fc_hz=st.if_chain.lpf_fc_hz * 2)) == ("if_chain",)
    assert set(L.if_bound_reference_differences(S(st, if_chain__gain_v=st.if_chain.gain_v * 0.5, record__fs_hz=st.record.fs_hz * 2))) == {"if_chain", "record"}
    # a class the table has no cell for (lab-class SFCW) -> no prediction at all
    lab_sfcw = dataclasses.replace(L.preset_state("ref_sfcw_iq_single_scaled_if"), scale="lab_class_example")
    assert L.if_bound_reference_differences(lab_sfcw) == ("no reference cell",)


def test_the_if_bound_finding_is_never_a_supported_claim_and_says_the_bound_is_known_at_run():
    for scale_state in (LAB, SCALED):
        st = S(scale_state, if_chain__enabled=True)
        st = L.add_target(st, L.TargetSpec(id="t2", motion="static", range_m=2.0))
        rep = L.validate(S(st, if_chain__output_tolerance_v=1.0e9))
        f = rep.by_id("R-IF-BOUND-TOLERANCE")[0]
        assert f.status == "NOT_EVALUATED" and not f.informational and "known only at RUN" in f.summary and rep.status_of("B7") == "NOT_EVALUATED"
        assert "larger tolerance only" not in f.summary
        assert "R-IF-BOUND-TOLERANCE" in rep.ids()


# ================================================================================================ jitter / aperture guard (sci-A0a-R03)
def _jitter_scenario(sigma=0.0, t_a=0.0, oversample=4, t0=0.0, n=256, with_adc=True):
    imp = an.Impairments(jitter=an.JitterSpec("gaussian", sigma, None, 3) if sigma > 0 else an.JitterSpec(), aperture=an.ApertureSpec(t_a))
    adc = dataclasses.replace(SAW_SC.adc, oversample=oversample, impairments_i=imp, impairments_q=imp) if with_adc else None
    return dataclasses.replace(SAW_SC, n_samples=n, t0_s=t0, adc=adc, dsp=())


def _jitter_state(sigma=0.0, t_a=0.0, oversample=4, t0=0.0, n=256):
    return S(SCALED, adc__jitter_sigma_s=sigma, adc__aperture_t_a_s=t_a, record__oversample=oversample, record__t0_s=t0, record__n_samples=n)


@pytest.mark.parametrize("kw", [dict(sigma=1.0e-5), dict(sigma=2.0e-4), dict(t_a=5.0e-5), dict(sigma=1.0e-5, t_a=3.0e-4)])
def test_the_guard_samples_and_the_minimum_t0_are_the_engines(kw):
    """The engine refuses (parameter t0_s) unless t0 >= guard / (oversample f_s) with guard = ceil(max(8 sigma, t_a) / dt_dense) + 2 samples: the lab reproduces the number, refuses
    below it with the same parameter, and is silent from it on (engine runs)."""
    st0 = _jitter_state(**kw)
    run = ec.run(_jitter_scenario(t0=0.05, **kw), with_truth=False)
    assert L.dense_guard_samples(st0) == run.guard > 0
    t_min = L.min_t0_for_guard_s(st0)
    assert t_min == run.guard / (4 * SAW_SC.fs_hz)
    for t0, refused in ((0.0, True), (t_min * (1.0 - 1.0e-9), True), (t_min, False), (t_min * 1.5, False)):
        eng = refusal_of(lambda: ec.run(_jitter_scenario(t0=t0, **kw), with_truth=False))
        lab = findings(_jitter_state(t0=t0, **kw), "L-JITTER-GUARD")
        if refused:
            assert eng is not None and eng[0] == "t0_s", (kw, t0, eng)
            assert lab and lab[0].status == "REFUSED" and lab[0].parameter == "t0_s" and "record.t0_s" in lab[0].controls and lab[0].block == "B8"
            assert f"{t_min:.9g}" in lab[0].summary
        else:
            assert eng is None, (kw, t0, eng)
            assert not lab


def test_the_guard_rule_is_silent_without_sampling_impairments_and_below_oversample_4():
    assert not findings(_jitter_state(), "L-JITTER-GUARD") and L.dense_guard_samples(_jitter_state()) == 0
    low = _jitter_state(sigma=1.0e-5, oversample=2)
    assert not findings(low, "L-JITTER-GUARD") and findings(low, "R-JITTER-ARRAY")                      # the oversample rule speaks first
    assert not findings(S(_jitter_state(sigma=1.0e-5), adc__enabled=False), "L-JITTER-GUARD")


def test_the_dense_record_bound_counts_the_guard_samples():
    n = ec.MAX_DENSE // 4 - 10                                      # n x 4 fits, n x 4 + 2 guard does not
    st = S(SCALED, record__n_samples=n, record__oversample=4, record__t0_s=1.0, adc__jitter_sigma_s=2.0e-4)
    assert 4 * n <= ec.MAX_DENSE < 4 * n + 2 * L.dense_guard_samples(st)
    assert findings(st, "L-RECORD-DENSE")
    assert not findings(S(st, adc__jitter_sigma_s=0.0), "L-RECORD-DENSE")


# ================================================================================================ the dense analog grid versus the hashes (sci-A0a-R05)
def _grid_pair_state(adc_on, oversample, sigma, t0=0.05):
    return S(SCALED, record__n_samples=64, record__oversample=oversample, record__t0_s=t0, adc__enabled=adc_on, adc__jitter_sigma_s=sigma)


def _grid_t_dense(adc_on, oversample, sigma, t0=0.05):
    imp = an.Impairments(jitter=an.JitterSpec("gaussian", sigma, None, 3)) if sigma > 0 else None
    adc = dataclasses.replace(SAW_SC.adc, oversample=oversample, impairments_i=imp, impairments_q=imp) if adc_on else None
    return ec.run(dataclasses.replace(SAW_SC, n_samples=64, t0_s=t0, adc=adc, dsp=(), if_spec=None), with_truth=False).t_dense_s


def test_b3_to_b7_hashes_move_exactly_when_the_engine_dense_grid_moves():
    """The dense analog grid of the engine (t_dense) is the oracle: two configurations have the same arrays in B3 ... B7 iff their dense grids are identical, and then the lab hashes of
    B3 ... B7 are equal; whenever the grid differs (ADC absent / oversample / jitter guard) they all differ. B8 / B9 keep their own fields."""
    cfgs = [(True, 1, 0.0), (False, 1, 0.0), (False, 4, 0.0), (True, 4, 0.0), (True, 4, 1.0e-5), (True, 4, 2.0e-4), (True, 8, 0.0), (False, 8, 0.0)]
    grids = {c: _grid_t_dense(*c) for c in cfgs}
    n = 0
    for i, a in enumerate(cfgs):
        for b in cfgs[i + 1:]:
            same_grid = grids[a].shape == grids[b].shape and np.array_equal(grids[a], grids[b])
            ha, hb = L.block_hashes(_grid_pair_state(*a)), L.block_hashes(_grid_pair_state(*b))
            for blk in ("B3", "B4", "B5", "B6", "B7"):
                assert (ha[blk] == hb[blk]) == same_grid, (a, b, blk, same_grid)
            n += 1
    assert n == 28
    # the isolated view of B9 sees the canonical (enabled) ADC: only its record.oversample matters there
    iso = [S(_grid_pair_state(*c), mode="isolated") for c in ((True, 4, 0.0), (False, 4, 0.0))]
    assert L.block_hashes(iso[0])["B9"] == L.block_hashes(iso[1])["B9"] and L.block_hashes(iso[0])["B5"] != L.block_hashes(iso[1])["B5"]


# ================================================================================================ rx pattern / PLF change the echo amplitudes (sci-A0a-R04)
def _echo(rx_diam=None, tx_diam=None, plf=1.0, az_deg=15.0):
    scene = SAW_SC.mixer.scene
    lam = scene.c / scene.waveform.cfg.f0
    t0 = scene.targets[0]
    u = ap.direction_from_angles(math.radians(az_deg), 0.0)
    txp = ap.CircularAperturePattern((tx_diam or 4.0) * lam, lam)
    rxp = ap.CircularAperturePattern((rx_diam or 4.0) * lam, lam)
    specs, effs = ec.patterned_targets([(t0.trajectory, t0.reflection, t0.rcs_ref_m2, u)], txp, rxp, plf)
    sc_ = dataclasses.replace(SAW_SC.mixer, scene=dataclasses.replace(scene, targets=tuple(specs)))
    run = ec.run(dataclasses.replace(SAW_SC, mixer=sc_, antenna_factors=tuple(effs), adc=None, dsp=(), if_spec=None, n_samples=64), with_truth=False)
    return np.abs(run.echoes.stage3.amplitudes).max(), np.array(run.echoes.stage3.delays_s)


def _pat_state(mode="integrated", **kw):
    st = L.set_fields(SCALED, {"targets[t1].azimuth_deg": 15.0, "rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 4.0, "tx.pattern": "circular_aperture",
                               "tx.pattern_diameter_m": 4.0, "mode": mode})
    return L.set_fields(st, {k.replace("__", "."): v for k, v in kw.items()})


def test_rx_pattern_and_plf_change_the_engine_echo_amplitudes_and_the_b4_hash_but_not_the_delays_nor_b3():
    base = _echo()
    amp_rx, tau_rx = _echo(rx_diam=2.0)
    amp_plf, tau_plf = _echo(plf=0.5)
    amp_tx, tau_tx = _echo(tx_diam=2.0)
    assert amp_rx > 2.0 * base[0] and amp_tx > 2.0 * base[0]                                      # a broader beam (2 lambda) at 15 deg off boresight carries more (4 lambda: 3.3e-4 -> 1.6e-3)
    assert amp_plf / base[0] == pytest.approx(math.sqrt(0.5), rel=1e-12)                          # sqrt(PLF): exact up to rounding
    assert np.array_equal(base[1], tau_rx) and np.array_equal(base[1], tau_plf) and np.array_equal(base[1], tau_tx)                    # the DELAYS do not depend on the patterns
    for mode in ("integrated", "isolated"):
        a = _pat_state(mode)
        for kw, moved in ((dict(rx__pattern_diameter_m=2.0), ("B4", "B5", "B6", "B7", "B8", "B9") if mode == "integrated" else ("B4", "B5")),
                          (dict(rx__pol_factor=0.5), ("B4", "B5", "B6", "B7", "B8", "B9") if mode == "integrated" else ("B4", "B5"))):
            b = S(a, **kw)
            assert L.changed_blocks(a, b) == moved, (mode, kw, L.changed_blocks(a, b))
            assert "B3" not in L.changed_blocks(a, b) and "B2" not in L.changed_blocks(a, b)                                  # B3 (propagation) does not read the echo factor
    # the transmit pattern: every downstream block in the integrated chain; in isolated mode only B2 (the other blocks see the canonical transmitter)
    t = S(_pat_state("integrated"), tx__pattern_diameter_m=2.0)
    assert L.changed_blocks(_pat_state("integrated"), t) == tuple(f"B{k}" for k in range(2, 10))
    assert L.changed_blocks(_pat_state("isolated"), S(_pat_state("isolated"), tx__pattern_diameter_m=2.0)) == ("B2",)


def test_a_target_angle_matters_only_where_a_pattern_is_in_use():
    """Without any pattern the engine factor is 1 whatever the angle: no hash moves (no false stale); with a pattern the B4 echo amplitudes follow (engine probe)."""
    plain = L.add_target(SCALED, L.TargetSpec(id="t2", motion="static", range_m=0.5))
    for mode in ("integrated", "isolated"):
        s0 = S(plain, mode=mode)
        for f in ("azimuth_deg", "elevation_deg"):
            assert L.changed_blocks(s0, L.set_field(s0, f"targets[t2].{f}", 20.0)) == ()
    a0, a1 = _echo(rx_diam=3.0, az_deg=0.0)[0], _echo(rx_diam=3.0, az_deg=30.0)[0]
    assert a0 != a1                                                                    # engine: the angle changes the echo when a pattern is in use
    s = _pat_state()
    # VAL2 fix sci-VAL2-01: with the TX pattern in this state B3 (the scene built from TX-patterned targets) reads the angle too (checked against fresh runs in test_lab_val2_fixes)
    assert L.changed_blocks(s, L.set_field(s, "targets[t1].azimuth_deg", 30.0)) == ("B2",) + tuple(f"B{k}" for k in range(3, 10))
    only_rx =L.set_fields(SCALED, {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 3.0})
    assert L.changed_blocks(only_rx, L.set_field(only_rx, "targets[t1].azimuth_deg", 30.0)) == tuple(f"B{k}" for k in range(4, 10))     # no tx pattern: B2 does not read the angle


def test_the_generator_view_window_is_a_b2_dependency_not_a_b3_one():
    """ext_chain.GeneratorStage computes the Stage-2 TX window on the generator window: its length follows spectrum_n_samples (engine), so B2 (and B1) go stale, nothing downstream."""
    sc = dataclasses.replace(SAW_SC, adc=None, dsp=(), if_spec=None, n_samples=64)
    lens = []
    for n in (256, 512):
        g = ec.run(dataclasses.replace(sc, generator=ec.GeneratorSpec(fs_hz=8.0e4, representation="baseband", n_samples=n)), with_truth=False).generator
        lens.append(g.tx_envelope_v.size)
    assert lens[0] != lens[1]
    for mode in ("integrated", "isolated"):
        s = S(SCALED, mode=mode)
        assert L.changed_blocks(s, L.set_field(s, "generator.spectrum_n_samples", 512)) == ("B1", "B2")
    s = SCALED
    assert L.invalidated_blocks("generator.spectrum_window", "integrated") == ("B1", "B2") == L.invalidated_blocks("generator.spectrum_f_c_hz", "isolated")


# ================================================================================================ pattern aperture / direction (ui-F7)
def _pattern_state(side, kind, size, f0=None, az=0.0, el=0.0):
    f = {"rectangular_aperture": ("pattern_width_m", "pattern_height_m"), "circular_aperture": ("pattern_diameter_m",)}[kind]
    d = {f"{side}.pattern": kind, **{f"{side}.{n}": size for n in f}, "targets[t1].azimuth_deg": az, "targets[t1].elevation_deg": el}
    if f0 is not None:
        d["generator.f0_hz"] = f0
    return L.set_fields(LAB, d)


@pytest.mark.parametrize("side,block", [("tx", "B2"), ("rx", "B5")])
@pytest.mark.parametrize("kind,params", [("rectangular_aperture", ("width_m", "height_m")), ("circular_aperture", ("diameter_m",))])
def test_an_aperture_below_one_wavelength_is_refused_with_the_engine_parameter(side, block, kind, params):
    c, f0 = LAB.propagation.c_mps, 1.0e9
    lam = c / f0
    for size, refused in ((lam * (1.0 - 1.0e-9), True), (lam, False), (3.0 * lam, False)):
        pat = (lambda: ap.RectangularAperturePattern(size, size, lam)) if kind == "rectangular_aperture" else (lambda: ap.CircularAperturePattern(size, lam))
        eng = refusal_of(pat)
        f = [x for x in findings(_pattern_state(side, kind, size, f0=f0), "L-PATTERN-APERTURE") if x.block == block]
        assert (eng is not None) == refused == bool(f), (side, kind, size, eng)
        if refused:
            assert f[0].status == "REFUSED" and f[0].parameter == eng[0] == params[0] and f"{side}.pattern" in f[0].controls
    # the wavelength is c / f0 of the generator: the default 0.22 m aperture is fine at 2.1 GHz and refused at 100 MHz (lambda = 3 m)
    assert not findings(_pattern_state(side, kind, 0.22), "L-PATTERN-APERTURE")
    assert findings(_pattern_state(side, kind, 0.22, f0=1.0e8), "L-PATTERN-APERTURE")
    assert L.pattern_wavelength_m(LAB) == LAB.propagation.c_mps / LAB.generator.f0_hz


@pytest.mark.parametrize("side", ["tx", "rx"])
@pytest.mark.parametrize("az", [0.0, 60.0, 89.9, 90.0, 90.1, 120.0, 180.0, -95.0, -90.0])
@pytest.mark.parametrize("el", [0.0, 45.0, 89.0, 90.0])
def test_a_target_outside_the_pattern_validity_is_refused_exactly_when_the_engine_refuses(side, az, el):
    lam = LAB.propagation.c_mps / LAB.generator.f0_hz
    pat = ap.RectangularAperturePattern(0.22, 0.22, lam)
    u = ap.direction_from_angles(math.radians(az), math.radians(el))
    t0 = SAW_SC.mixer.scene.targets[0]
    eng = refusal_of(lambda: ec.patterned_targets([(t0.trajectory, t0.reflection, t0.rcs_ref_m2, u)], pat, pat))
    st = _pattern_state(side, "rectangular_aperture", 0.22, az=az, el=el)
    for block in ("B4", "B2" if side == "tx" else "B5"):
        f = [x for x in findings(st, "L-PATTERN-DIRECTION") if x.block == block]
        assert bool(f) == (eng is not None), (side, az, el, block, eng)
        if f:
            assert f[0].status == "REFUSED" and f[0].parameter == eng[0] == "direction" and "targets[t1].azimuth_deg" in f[0].controls


def test_the_pattern_findings_are_isolated_mode_aware():
    """In isolated mode B4 / B5 judge the user's rx pattern with the canonical transmitter: a tx pattern direction problem shows only in B2."""
    st = L.set_fields(_pattern_state("tx", "rectangular_aperture", 0.22, az=120.0), {"mode": "isolated"})
    rep = L.validate(st)
    assert [f.block for f in rep.by_id("L-PATTERN-DIRECTION")] == ["B2"] and rep.status_of("B2") == "REFUSED"
    assert rep.blocks["B4"].runnable and rep.blocks["B5"].runnable


# ================================================================================================ total output (ui-F3)
def test_the_total_output_needs_the_dense_grid_to_resolve_the_sum_term_exactly_like_the_engine():
    scene = SAW_SC.mixer.scene
    w = scene.waveform
    c = scene.c
    v = max(2.0 * math.pi * 2.0 * 3.0e-2, 0.0)                                  # the scaled reference oscillation: peak speed 2 pi f_m x_r
    f_max = w.f_max
    f_sum = f_max + max(f_max, f_max * (c + v) / (c - v))
    fs_star = 2.0 * f_sum                                                       # the largest-gap rule of waveform.sampling_guard: 1 / grid < 1 / (2 f_sum)
    for adc_on, M in ((False, 1), (True, 1), (True, 4)):
        for factor, refused in ((0.98, True), (1.02, False)):
            fs = factor * fs_star / M
            mix = dataclasses.replace(SAW_SC.mixer, output="total")
            adc = dataclasses.replace(SAW_SC.adc, oversample=M) if adc_on else None
            eng = refusal_of(lambda: ec.run(dataclasses.replace(SAW_SC, mixer=mix, fs_hz=fs, n_samples=64, adc=adc, dsp=(), if_spec=None), with_truth=False))
            st = S(SCALED, mixer__output="total", record__fs_hz=fs, record__n_samples=64, record__oversample=M, adc__enabled=adc_on)
            lab = findings(st, "L-MIXER-TOTAL-UNRESOLVED")
            assert (eng is not None) == refused == bool(lab), (adc_on, M, factor, eng)
            if refused:
                assert eng[0] == "output" and lab[0].parameter == "output" and lab[0].status == "REFUSED" and "mixer.output" in lab[0].controls and lab[0].block == "B6"
    assert not findings(S(SCALED, mixer__output="difference"), "L-MIXER-TOTAL-UNRESOLVED")
    # the lab-class default record (f_s = 2 kHz against a 2.6 GHz sweep) can never resolve it
    assert findings(S(LAB, mixer__output="total"), "L-MIXER-TOTAL-UNRESOLVED")
    assert findings(S(LAB, mixer__output="total", if_chain__enabled=True), "R-IF-TOTAL") and findings(S(LAB, mixer__output="total", if_chain__enabled=True), "L-MIXER-TOTAL-UNRESOLVED")


# ================================================================================================ DSP fields: active exactly where the engine accepts them (sci-A0a-R07 / ui-F13)
# lab DSP field -> the engine DSPStep names it may be passed as (written down HERE, independently of lab_core.DSP_FIELD_ENGINE); acceptance is decided by the engine constructor
_ALT = {"window": [("window",), ("spectrum_window",), ("window_range", "window_doppler")], "n_fft": [("n_fft",), ("spectrum_n_fft",), ("n_fft_range", "n_fft_doppler")],
        "dc": [("dc",)], "taper_correction": [("taper_correction",)], "beat_sign": [("beat_sign",)], "declared_range_m": [("range_m",)],
        "keep_start_s": [("t_keep_start_s",)], "keep_stop_s": [("t_keep_stop_s",)], "record_start_s": [("record_window_s",)], "record_stop_s": [("record_window_s",)],
        "f_bracket_lo_hz": [("fit_bracket_hz",), ("f_bracket_hz",)], "f_bracket_hi_hz": [("fit_bracket_hz",), ("f_bracket_hz",)],
        "iq_imbalance_correction": [("iq_imbalance_correction",)], "stft_segment_length": [("segment_length",)], "stft_hop": [("hop",)],
        "sfcw_settle_s": [("plan",)], "sfcw_max_range_m": [("plan",)]}


def _engine_accepts(route, names):
    return refusal_of(lambda: ec.DSPStep("x", route, {n: 1 for n in names})) is None


def test_every_dsp_field_is_listed_and_active_exactly_in_the_routes_whose_engine_parameters_contain_it():
    fields = [f for f in L.DSPParams.specs() if f != "route"]
    assert set(fields) == set(_ALT), set(fields) ^ set(_ALT)
    n_checked = 0
    for route in ec.ROUTES:
        p = L.DSPParams(route=route)
        for f in fields:
            want = any(_engine_accepts(route, alt) for alt in _ALT[f])
            assert p.is_active(f) == want, (route, f, want)
            n_checked += 1
    assert n_checked == len(ec.ROUTES) * len(fields)
    none = L.DSPParams(route="none")
    assert not any(none.is_active(f) for f in fields)                              # no route: no DSP field is active
    # the specific findings of the review
    assert not L.DSPParams(route="cw_sidebands").is_active("window") and not L.DSPParams(route="cw_sidebands").is_active("n_fft")
    assert not L.DSPParams(route="iq_identifiability").is_active("n_fft") and L.DSPParams(route="iq_identifiability").is_active("window")
    assert not L.DSPParams(route="range_time").is_active("declared_range_m") and L.DSPParams(route="range_doppler").is_active("beat_sign")
    assert L.DSPParams(route="cw_displacement").is_active("window") and L.DSPParams(route="range_doppler").is_active("n_fft")
    assert [r for r in ec.ROUTES if L.DSPParams(route=r).is_active("iq_imbalance_correction")] == ["range_doppler"]


def test_inactive_dsp_fields_do_not_move_any_hash_and_active_ones_do():
    for route in ("cw_sidebands", "range_time", "iq_identifiability"):
        s = S(LAB, dsp__route=route)
        for f, v in (("window", "blackman"), ("n_fft", 512), ("declared_range_m", 2.0), ("taper_correction", True), ("dc", "fit")):
            moved = bool(L.changed_blocks(s, L.set_field(s, f"dsp.{f}", v)))
            assert moved == L.DSPParams(route=route).is_active(f), (route, f)


# ================================================================================================ declared hypotheses each DSP route requires (ui-F5 / ui-F4)
@pytest.fixture(scope="module")
def cw_record():
    cw = er.by_name("ref_cw_iq_single_lab_noif").scenario
    return ec.run(dataclasses.replace(cw, dsp=()), with_truth=False).record, dict(cw.dsp[0].params), dict(cw.dsp[1].params)


@pytest.fixture(scope="module")
def saw_record():
    sc = dataclasses.replace(SAW_SC, n_samples=98 * 60, dsp=())
    return ec.run(sc, with_truth=False).record, dict(SAW_SC.dsp[0].params)


@pytest.fixture(scope="module")
def saw_real_record():
    sc = dataclasses.replace(er.by_name("ref_sawtooth_real_single_scaled_noif").scenario, n_samples=98 * 60, dsp=())
    return ec.run(sc, with_truth=False).record


CW = L.preset_state("ref_cw_iq_single_lab_noif")
SAW = L.preset_state("ref_sawtooth_iq_single_scaled_noif")


def _apply(rec, route, params):
    return refusal_of(lambda: ec.apply_dsp(rec, ec.DSPStep("x", route, params)))


def _dsp(base, **kw):
    return L.set_fields(base, {f"dsp.{k}": v for k, v in kw.items()})


def test_cw_bracket_rules_match_the_engine(cw_record):
    rec, p_disp, p_side = cw_record
    side = {k: v for k, v in dict(p_side).items() if k != "record_window_s"}
    cases = [("cw_sidebands", dict(side, f_bracket_hz=None), dict(f_bracket_lo_hz=None, f_bracket_hi_hz=None), "L-DSP-REQUIRED-bracket"),
             ("cw_sidebands", dict(side, f_bracket_hz=(0.25, 0.15)), dict(f_bracket_lo_hz=0.25, f_bracket_hi_hz=0.15), "L-DSP-ORDER-bracket"),
             ("cw_sidebands", dict(side, f_bracket_hz=(0.15, None)), dict(f_bracket_lo_hz=0.15, f_bracket_hi_hz=None), "L-DSP-PAIR-bracket"),
             ("cw_displacement", dict(p_disp, fit_bracket_hz=(0.25, 0.15)), dict(f_bracket_lo_hz=0.25, f_bracket_hi_hz=0.15), "L-DSP-ORDER-bracket"),
             ("cw_displacement", dict(p_disp, fit_bracket_hz=(0.15, None)), dict(f_bracket_lo_hz=0.15, f_bracket_hi_hz=None), "L-DSP-PAIR-bracket")]
    for route, params, lab_kw, fid in cases:
        params = {k: v for k, v in params.items() if v is not None}
        eng = _apply(rec, route, params)
        f = findings(_dsp(CW, route=route, **lab_kw), fid)
        assert eng is not None and f and f[0].status == "REFUSED" and f[0].parameter == eng[0] == "f_bracket_hz", (route, fid, eng)
    # a complete, ordered bracket is silent and the engine runs
    ok = _dsp(CW, route="cw_sidebands", f_bracket_lo_hz=0.15, f_bracket_hi_hz=0.25)
    assert not [f for f in L.validate(ok).findings if f.id.startswith("L-DSP-") and f.status == "REFUSED"]
    assert _apply(rec, "cw_sidebands", dict(side, f_bracket_hz=(0.15, 0.25))) is None
    # cw_displacement without a bracket is legal (no fit): no finding
    assert not [f for f in L.validate(_dsp(CW, route="cw_displacement", f_bracket_lo_hz=None, f_bracket_hi_hz=None)).findings if f.id.startswith("L-DSP-")]


def test_record_window_rules_match_the_engine(cw_record):
    rec, p_disp, _ = cw_record
    for win, fid in (((20.0, 10.0), "L-DSP-ORDER-record-window"), ((10.0, None), "L-DSP-PAIR-record-window")):
        eng = _apply(rec, "cw_displacement", dict(p_disp, record_window_s=win))
        f = findings(_dsp(CW, route="cw_displacement", record_start_s=win[0], record_stop_s=win[1]), fid)
        assert eng is not None and f and f[0].parameter == eng[0] == "record_window_s"
    assert _apply(rec, "cw_displacement", dict(p_disp, record_window_s=(5.0, 20.0))) is None
    assert not [f for f in L.validate(_dsp(CW, route="cw_displacement", record_start_s=5.0, record_stop_s=20.0)).findings if f.id.startswith("L-DSP-") and f.status == "REFUSED"]


def test_keep_window_rules_match_the_engine(saw_record):
    rec, pf = saw_record
    base = dict(t_rep_s=pf["t_rep_s"], slope_hz_per_s=pf["slope_hz_per_s"], c_mps=pf["c_mps"], carrier_hz_at_window_centre=pf["carrier_hz_at_window_centre"])
    t_rep = pf["t_rep_s"]
    # fmcw_displacement: missing / reversed / beyond T_rep
    eng = _apply(rec, "fmcw_displacement", base)
    f = findings(_dsp(SAW, route="fmcw_displacement", keep_start_s=None, keep_stop_s=None), "L-DSP-REQUIRED-keep")
    assert eng is not None and f and f[0].parameter == eng[0] == "t_keep_start_s" and f[0].status == "REFUSED"
    eng = _apply(rec, "fmcw_displacement", dict(base, t_keep_start_s=0.01, t_keep_stop_s=0.005))
    f = findings(_dsp(SAW, route="fmcw_displacement", keep_start_s=0.01, keep_stop_s=0.005), "L-DSP-ORDER-keep")
    assert eng is not None and f and f[0].parameter == eng[0] == "t_keep_stop_s"
    eng = _apply(rec, "fmcw_displacement", dict(base, t_keep_start_s=0.002, t_keep_stop_s=t_rep * 1.01))
    f = findings(_dsp(SAW, route="fmcw_displacement", keep_start_s=0.002, keep_stop_s=t_rep * 1.01), "L-DSP-KEEP-REPETITION")
    assert eng is not None and f and f[0].parameter == eng[0] == "t_keep_stop_s"
    ok = dict(base, t_keep_start_s=0.002, t_keep_stop_s=0.01)
    assert _apply(rec, "fmcw_displacement", ok) is None
    assert not [f for f in L.validate(_dsp(SAW, route="fmcw_displacement", keep_start_s=0.002, keep_stop_s=0.01)).findings if f.id.startswith("L-DSP-") and f.status == "REFUSED"]
    # range_time (TypeError of the engine names the missing arguments) and range_doppler (Stage8Refusal names them in its message)
    rt = {k: base[k] for k in ("t_rep_s", "slope_hz_per_s", "c_mps")}
    eng = _apply(rec, "range_time", rt)
    f = findings(_dsp(SAW, route="range_time", keep_start_s=None, keep_stop_s=None), "L-DSP-REQUIRED-keep")
    assert eng is not None and "t_keep_start_s" in eng[1] and f and f[0].parameter == "t_keep_start_s"
    rd = dict(slope_hz_per_s=base["slope_hz_per_s"], wavelength_m=0.3, t_rep_s=t_rep, c_mps=base["c_mps"])
    eng = _apply(rec, "range_doppler", rd)
    f = findings(_dsp(SAW, route="range_doppler", keep_start_s=None, keep_stop_s=None), "L-DSP-REQUIRED-keep")
    assert eng is not None and "t_keep_start_s" in eng[1] and f and f[0].parameter == "t_keep_start_s"
    assert _apply(rec, "range_doppler", dict(rd, t_keep_start_s=0.0025, t_keep_stop_s=0.01)) is None
    assert not [f for f in L.validate(_dsp(SAW, route="range_doppler", keep_start_s=0.0025, keep_stop_s=0.01)).findings if f.id.startswith("L-DSP-") and f.status == "REFUSED"]
    eng = _apply(rec, "range_doppler", dict(rd, t_keep_start_s=0.01, t_keep_stop_s=0.005))
    f = findings(_dsp(SAW, route="range_doppler", keep_start_s=0.01, keep_stop_s=0.005), "L-DSP-ORDER-keep")
    assert eng is not None and f and f[0].parameter == eng[0] == "t_keep_stop_s"


def test_stft_ridge_needs_segment_length_and_hop_like_the_engine(cw_record):
    rec, _, _ = cw_record
    for given, missing in ((dict(), "segment_length"), (dict(segment_length=64), "hop")):
        eng = _apply(rec, "stft_ridge", given)
        lab_kw = dict(stft_segment_length=given.get("segment_length"), stft_hop=given.get("hop"))
        f = findings(_dsp(CW, route="stft_ridge", **lab_kw), f"L-DSP-REQUIRED-{missing}")
        assert eng is not None and eng[0] == missing and f and f[0].parameter == missing and f[0].status == "REFUSED"
    assert _apply(rec, "stft_ridge", dict(segment_length=64, hop=32)) is None
    ok = _dsp(CW, route="stft_ridge", stft_segment_length=64, stft_hop=32)
    assert not [f for f in L.validate(ok).findings if f.id.startswith("L-DSP-") and f.status == "REFUSED"]
    assert L.validate(ok).status_of("B9") == "MODEL"


def test_stft_ridge_refuses_a_hop_beyond_the_segment_and_a_segment_beyond_the_record_like_the_engine(cw_record):
    """ui-F5-residual: dsp_tf._segment_grid refuses L > N ('segment_length', first) and hop > L ('hop'); L = N and hop = L are legal. N is the whole record, or (record_window_s) the
    samples of that window; the lab bounds it from above by floor((hi - lo) f_s) + 1, so it never refuses a combination the engine accepts."""
    rec, _, _ = cw_record
    n = rec.N
    cases = [(64, 128, "hop"), (64, 65, "hop"), (64, 64, None), (n, n, None), (n + 1, 10, "segment_length"), (100 * n, 10, "segment_length"), (128, 32, None)]
    for seg, hop, par in cases:
        eng = _apply(rec, "stft_ridge", dict(segment_length=seg, hop=hop))
        lab = [f for f in L.validate(_dsp(CW, route="stft_ridge", stft_segment_length=seg, stft_hop=hop)).findings if f.id in ("L-DSP-STFT-HOP", "L-DSP-STFT-SEGMENT")]
        assert (eng[0] if eng else None) == par, (seg, hop, eng)                                               # the engine's own decision (the oracle)
        if par is None:
            assert not lab, (seg, hop)
        else:
            assert [f.parameter for f in lab] == [par] and lab[0].status == "REFUSED" and lab[0].block == "B9", (seg, hop, lab)
            assert set(lab[0].controls) <= set(L.field_registry(CW)) and ("dsp.stft_hop" if par == "hop" else "dsp.stft_segment_length") in lab[0].controls
        assert L.validate(_dsp(CW, route="stft_ridge", stft_segment_length=seg, stft_hop=hop)).blocks["B9"].runnable == (par is None)
    both = [f.parameter for f in L.validate(_dsp(CW, route="stft_ridge", stft_segment_length=n + 1, stft_hop=n + 50)).findings if f.id in ("L-DSP-STFT-HOP", "L-DSP-STFT-SEGMENT")]
    assert sorted(both) == ["hop", "segment_length"]                                                          # both are true; the engine reports the first
    # a declared record window: N is the window's sample count (150 here)
    fs, t0 = CW.record.fs_hz, CW.record.t0_s
    win = dict(record_start_s=t0 + 100 / fs, record_stop_s=t0 + 250 / fs)
    for seg, par in ((200, "segment_length"), (150, None)):
        eng = _apply(rec, "stft_ridge", dict(segment_length=seg, hop=50, record_window_s=(win["record_start_s"], win["record_stop_s"])))
        lab = [f.parameter for f in L.validate(_dsp(CW, route="stft_ridge", stft_segment_length=seg, stft_hop=50, **win)).findings if f.id == "L-DSP-STFT-SEGMENT"]
        assert (eng[0] if eng else None) == par and lab == ([par] if par else []), (seg, eng, lab)
    # other routes ignore the fields: no finding
    assert not [f for f in L.validate(_dsp(CW, route="cw_displacement", stft_segment_length=10 * n, stft_hop=10 * n + 1)).findings if f.id in ("L-DSP-STFT-HOP", "L-DSP-STFT-SEGMENT")]


def test_range_doppler_on_a_real_record_needs_a_declared_beat_sign_like_the_engine(saw_real_record):
    pf = dict(SAW_SC.dsp[0].params)
    rd = dict(slope_hz_per_s=pf["slope_hz_per_s"], wavelength_m=0.3, t_rep_s=pf["t_rep_s"], c_mps=pf["c_mps"], t_keep_start_s=0.0025, t_keep_stop_s=0.01)
    base = _dsp(L.preset_state("ref_sawtooth_real_single_scaled_noif"), route="range_doppler", keep_start_s=0.0025, keep_stop_s=0.01)
    eng = _apply(saw_real_record, "range_doppler", rd)
    f = findings(_dsp(base, beat_sign="none"), "L-BEAT-SIGN-DECLARE")
    assert eng is not None and eng[0] == "beat_sign" and f and f[0].parameter == "beat_sign" and f[0].status == "REFUSED"
    for lab_v, eng_v in (("project_convention", -1), ("reversed", +1)):
        assert _apply(saw_real_record, "range_doppler", dict(rd, beat_sign=eng_v)) is None                     # the engine accepts either declaration here
        assert not findings(_dsp(base, beat_sign=lab_v), "L-BEAT-SIGN-DECLARE") and not findings(_dsp(base, beat_sign=lab_v), "L-BEAT-SIGN-WRONG")
    hyp = findings(_dsp(base, beat_sign="reversed"), "L-BEAT-SIGN-HYPOTHESIS")
    assert hyp and hyp[0].status == "NOT_EVALUATED" and hyp[0].informational
    iq = _dsp(SAW, route="range_doppler", keep_start_s=0.0025, keep_stop_s=0.01)
    assert not findings(iq, "L-BEAT-SIGN-DECLARE")                                                            # an I/Q record needs no declaration


def test_the_sfcw_plan_is_a_declared_hypothesis_checked_by_closed_forms():
    """SfcwPlan rules (dsp_sfcw docstring): R_max < c / (2 df), settle_s >= 2 R_max / c (+ delays), settle_s + tail < T_step; the lab refuses with the engine's parameter names."""
    sf = L.preset_state("ref_sfcw_iq_single_scaled_noif")
    g, c = sf.generator, sf.propagation.c_mps
    unamb = c / (2.0 * g.sfcw_step_hz)
    assert sf.dsp.sfcw_settle_s is not None and sf.dsp.sfcw_max_range_m is not None                      # the preset carries the reference plan
    assert not findings(sf, "L-SFCW-PLAN") and not findings(sf, "L-DSP-REQUIRED-plan")
    bad_range = _dsp(sf, sfcw_max_range_m=unamb * 1.01)
    f = findings(bad_range, "L-SFCW-PLAN")
    assert f and f[0].parameter == "max_range_m" and f[0].status == "REFUSED"
    short = _dsp(sf, sfcw_settle_s=0.5 * 2.0 * sf.dsp.sfcw_max_range_m / c)
    f = findings(short, "L-SFCW-PLAN")
    assert f and f[0].parameter == "settle_s" and f[0].status == "REFUSED"
    long_ = _dsp(sf, sfcw_settle_s=g.sfcw_t_step_s * 1.01)
    assert findings(long_, "L-SFCW-PLAN")
    missing = _dsp(sf, sfcw_settle_s=None)
    f = findings(missing, "L-DSP-REQUIRED-plan")
    assert f and f[0].parameter == "plan" and "dsp.sfcw_settle_s" in f[0].controls
    # the plan fields are inactive outside the SFCW routes (no false stale)
    assert not L.DSPParams(route="cw_displacement").is_active("sfcw_settle_s")
    for r in ("sfcw_profile", "sfcw_displacement"):
        assert L.DSPParams(route=r).is_active("sfcw_settle_s") and L.DSPParams(route=r).is_active("sfcw_max_range_m")


# ================================================================================================ phase model, IF design: the engine refuses the same combination
@pytest.mark.parametrize("kind", ["cw", "sawtooth", "triangle", "sfcw"])
@pytest.mark.parametrize("pm", ["vco", "reset", "continuous", "coherent"])
def test_the_phase_model_pairing_equals_the_engine_motion_scene(kind, pm):
    wave = {"cw": er.by_name("ref_cw_iq_single_lab_noif").scenario, "sawtooth": SAW_SC, "triangle": er.by_name("ref_triangle_iq_single_scaled_noif").scenario,
            "sfcw": er.by_name("ref_sfcw_iq_single_scaled_noif").scenario}[kind].mixer.scene.waveform
    eng = refusal_of(lambda: ms.MotionSceneConfig(wave, phase_model=pm))
    st = L.set_fields(L.default_state(), {"generator.kind": kind, "generator.phase_model": pm})
    f = findings(st, "L-PHASE-MODEL")
    assert (eng is not None) == bool(f)
    if f:
        assert eng[0] == f[0].parameter == "phase_model" and f[0].block == "B1" and L.validate(st).status_of("B1") == "REFUSED"


@pytest.mark.parametrize("fam,order,ripple,word", [("rc", 2, 1.0, "order"), ("butterworth", 2, 1.0, "ripple_db"), ("chebyshev1", 2, 1.0, None), ("bessel", 10, 1.0, None),
                                                   ("rc", 1, 1.0, None), ("butterworth", 10, 1.0, None)])
def test_the_if_filter_design_combination_is_refused_like_if_filter_design(fam, order, ripple, word):
    from fmcwsim import if_filter as flt
    eng = refusal_of(lambda: flt.design(fam, order, 10.0, kind="lowpass", ripple_db=ripple if fam == "chebyshev1" else None))
    st = L.set_fields(L.set_field(L.default_state(), "if_chain.enabled", True), {"if_chain.lpf_family": fam, "if_chain.lpf_order": order, "if_chain.lpf_fc_hz": 10.0,
                                                                              "if_chain.lpf_ripple_db": ripple})
    f = findings(st, "L-IF-FILTER-DESIGN")
    assert (eng is not None) == bool(f), (fam, order, eng)
    if f:
        assert f[0].status == "REFUSED" and f[0].block == "B7" and eng[1].split(": ", 1)[-1] in f[0].summary


# ================================================================================================ AC-coupled chain (ui-F8)
def test_dc_fit_behind_an_ac_coupled_chain_is_not_evaluated_not_supported():
    base = S(L.preset_state("ref_cw_iq_single_lab_if"), if_chain__hpf_enabled=True, if_chain__lpf_fc_hz=1.0, if_chain__hpf_fc_hz=0.05)
    fit = _dsp(base, route="cw_displacement", dc="fit")
    rep = L.validate(fit)
    assert rep.by_id("L-AC-DC-FIT") and rep.by_id("L-AC-DC-FIT")[0].status == "NOT_EVALUATED" and "S-CW-OSC-IQ-IF-ADC-DSP" not in rep.ids()
    f = rep.by_id("L-AC-DC-FIT")[0]
    live = next(e for e in ec.SUPPORT_MATRIX if e.id == "R-AC-DISPLACEMENT")
    assert f.reason == live.reason and "NOT validated" in f.reason and "6 % to 36 %" in f.reason
    assert "N-CHAIN-REFERENCE" in rep.ids() and rep.by_id("N-CHAIN-REFERENCE")[0].informational
    side = _dsp(base, route="cw_sidebands")
    rs = L.validate(side)
    assert "S-CW-OSC-IQ-IF-ADC-DSP" in rs.ids() and "N-CHAIN-REFERENCE" in rs.ids() and not rs.by_id("L-AC-DC-FIT")
    assert L.validate(_dsp(base, route="cw_displacement", dc="none")).by_id("R-AC-DISPLACEMENT")[0].status == "REFUSED"
    dcc = _dsp(L.preset_state("ref_cw_iq_single_lab_noif"), route="cw_displacement", dc="none")
    assert "S-CW-OSC-IQ-IF-ADC-DSP" in L.validate(dcc).ids() and "N-CHAIN-REFERENCE" not in L.validate(dcc).ids()
    lowpass_only = _dsp(L.preset_state("ref_cw_iq_single_lab_if"), route="cw_displacement", dc="fit")
    assert not L.validate(lowpass_only).by_id("L-AC-DC-FIT")


# ================================================================================================ DSP cost per route (ui-F6)
@pytest.fixture(scope="module")
def sfcw_record():
    sc = er.reference_scenario("sfcw", architecture="iq", scale="scaled", n_periods=3).scenario
    return ec.run(dataclasses.replace(sc, dsp=()), with_truth=False).record, sc


def _best(fn, rep=2):
    import time
    t = []
    for _ in range(rep):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t)


def test_dsp_cost_estimates_follow_the_measured_route_times(cw_record, saw_record, sfcw_record):
    """EMPIRICAL (this machine): the estimate of each route is within a factor 3 (+ 0.02 s of timer / dispatch granularity) of a fresh wall-clock measurement of ext_chain.apply_dsp
    on a record of the same length; the superlinear cw_sidebands at two lengths (the old linear term was 10 x too low at 8 000 samples)."""
    rec, p_disp, p_side = cw_record
    p_side = {k: v for k, v in dict(p_side).items() if k != "record_window_s"}
    # a list of params = the lab run executes several steps (lab_chain.build_dsp_steps): the I/Q cw_displacement with a declared bracket runs its cw_sidebands companion too (ui-F6-residual)
    p_disp_nobr = {k: v for k, v in dict(p_disp).items() if k != "fit_bracket_hz"}
    cases = [("cw_displacement", rec, [("cw_displacement", p_disp), ("cw_sidebands", p_side)], CW, {}),
             ("cw_displacement", rec, [("cw_displacement", p_disp_nobr)], S(CW, dsp__f_bracket_lo_hz=None, dsp__f_bracket_hi_hz=None), {}),
             ("cw_sidebands", rec, p_side, CW, {}), ("iq_identifiability", rec, {}, CW, {}),
             ("stft_ridge", rec, dict(segment_length=128, hop=32), CW, dict(stft_segment_length=128, stft_hop=32))]
    rec2, pf = saw_record
    base = dict(t_rep_s=pf["t_rep_s"], t_keep_start_s=pf["t_keep_start_s"], t_keep_stop_s=pf["t_keep_stop_s"], slope_hz_per_s=pf["slope_hz_per_s"], c_mps=pf["c_mps"])
    cases += [("fmcw_displacement", rec2, pf, SAW, {}), ("range_time", rec2, dict(base, window="hann", n_fft=1024), SAW, {}),
              ("range_doppler", rec2, dict(base, wavelength_m=0.3), SAW, {}), ("stft_ridge", rec2, dict(segment_length=256, hop=64), SAW, dict(stft_segment_length=256, stft_hop=64))]
    rec3, sc3 = sfcw_record
    cases += [("sfcw_displacement", rec3, dict(sc3.dsp[0].params), L.preset_state("ref_sfcw_iq_single_scaled_noif"), {}),
              ("sfcw_profile", rec3, dict(plan=sc3.dsp[0].params["plan"], window="hann"), L.preset_state("ref_sfcw_iq_single_scaled_noif"), {})]
    for route, record, params, base_state, extra in cases:
        steps = params if isinstance(params, list) else [(route, params)]
        meas = sum(_best(lambda r=r, p=p: ec.apply_dsp(record, ec.DSPStep("x", r, p))) for r, p in steps)
        st = L.set_fields(base_state, {"dsp.route": route, "record.n_samples": record.N, **{f"dsp.{k}": v for k, v in extra.items()}})
        est = L.dsp_cost_estimate_s(st)
        assert meas / 3.0 - 0.02 <= est <= 3.0 * meas + 0.02, f"{route} n={record.N}: estimate {est:.3f} s, measured {meas:.3f} s"
    assert L.dsp_cost_estimate_s(S(CW, dsp__route="none")) == 0.0


def test_the_superlinear_sidebands_route_is_a_run_class_for_long_cw_records():
    cw = L.preset_state("ref_cw_iq_multi_lab_noif")                 # cw_sidebands, 1 000 samples
    assert cw.dsp.route == "cw_sidebands" and L.cost_class("B9", cw) == "auto"
    ests = []
    for n in (1000, 2000, 4000, 8000, 12000, 24000):
        st = S(cw, record__n_samples=n)
        ests.append(L.cost_estimate_s("B9", st))
    assert ests == sorted(ests) and ests[-1] / ests[3] > 5.0                                    # n 8000 -> 24000: ~ n^2 (x9), not x3
    for n, cls in ((1000, "auto"), (2000, "run"), (4000, "run"), (12000, "run"), (24000, "run")):
        assert L.cost_class("B9", S(cw, record__n_samples=n)) == cls, n
    # the reviewer's cases: n = 4000 measured 2.0 s and n = 12 000 15.6 s must NOT be 'auto'
    assert L.cost_estimate_s("B9", S(cw, record__n_samples=4000)) > L.AUTO_BUDGET_S and L.cost_estimate_s("B9", S(cw, record__n_samples=12000)) > 5.0


def _lab_step_times_s(state):
    """Wall-clock [s] of EACH DSP step the lab run executes (lab_chain.build_dsp_steps, companion steps included) on a pre-built digitalized record: the oracle of the cost model."""
    from fmcwsim import lab_chain as LC
    sc = LC.build_scenario(state, "B9")
    rec = ec.run(dataclasses.replace(sc, dsp=()), with_truth=False).record
    return [(s.route, _best(lambda s=s: ec.apply_dsp(rec, s), rep=1)) for s in sc.dsp]


def test_the_cost_routes_are_the_engine_steps_the_lab_run_executes():
    """ui-F6-residual (cause): lab_chain.build_dsp_steps expands the companion steps of the reference scenarios (I/Q bracketed cw_displacement + cw_sidebands; triangle up + down ramps).
    The cost model must charge exactly those steps: dsp_cost_routes == the routes of the DSPSteps of the scenario the run builds, for every preset and some edits."""
    from fmcwsim import lab_chain as LC
    states = [L.preset_state(n) for n in L.preset_names()]
    cw = L.preset_state("ref_cw_iq_single_lab_noif")
    states += [S(cw, dsp__f_bracket_lo_hz=None, dsp__f_bracket_hi_hz=None), S(cw, dsp__route="cw_sidebands"), S(cw, dsp__route="none"), S(cw, dsp__route="iq_identifiability"),
               S(L.preset_state("ref_triangle_iq_single_scaled_noif"), dsp__route="fmcw_displacement"),
               S(L.preset_state("ref_triangle_iq_single_scaled_noif"), dsp__route="range_doppler"),
               S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="stft_ridge", dsp__stft_segment_length=128, dsp__stft_hop=32)]
    checked = 0
    for st in states:
        try:
            steps = LC.build_dsp_steps(st)
        except Exception:                                                           # noqa: BLE001 - a state the engine side cannot build has no steps to compare
            continue
        assert L.dsp_cost_routes(st) == tuple(s.route for s in steps), (st.name, st.dsp.route)
        checked += 1
    assert checked >= len(L.preset_names()) and L.dsp_cost_routes(S(cw, dsp__route="none")) == ()
    assert L.dsp_cost_routes(cw) == ("cw_displacement", "cw_sidebands")
    assert L.dsp_cost_routes(S(cw, dsp__f_bracket_lo_hz=None, dsp__f_bracket_hi_hz=None)) == ("cw_displacement",)


def test_a_bracketed_iq_cw_displacement_is_costed_with_its_superlinear_companion_step():
    """ui-F6-residual (EMPIRICAL, this machine): the full B9 estimate follows the measured wall-clock of the steps the run executes (factor 3 + 0.02 s), the class flips to 'run'
    from 2 000 samples (the reviewer measured 1.0 s at n = 2000, 2.5 s at 4000, 30 s at 16000 while the old table said 0.28 / 0.37 / 1.0 s), and without the bracket the displacement alone
    stays linear and 'auto'."""
    cw = L.preset_state("ref_cw_iq_single_lab_noif")
    nobr = S(cw, dsp__f_bracket_lo_hz=None, dsp__f_bracket_hi_hz=None)
    for n in (2000, 4000):
        st = S(cw, record__n_samples=n)
        times = _lab_step_times_s(st)
        assert [r for r, _ in times] == ["cw_displacement", "cw_sidebands"]
        meas, est = sum(t for _, t in times), L.dsp_cost_estimate_s(st)
        assert meas / 3.0 - 0.02 <= est <= 3.0 * meas + 0.02, f"n={n}: estimate {est:.3f} s, measured {meas:.3f} s"
        assert est > 4.0 * L.dsp_cost_estimate_s(S(nobr, record__n_samples=n)) or n == 2000                       # the companion step dominates
    classes = {n: (L.cost_class("B9", S(cw, record__n_samples=n)), L.cost_class("B9", S(nobr, record__n_samples=n))) for n in (1000, 2000, 4000, 16000)}
    assert classes == {1000: ("auto", "auto"), 2000: ("run", "auto"), 4000: ("run", "auto"), 16000: ("run", "run")}
    assert L.cost_estimate_s("B9", S(cw, record__n_samples=16000)) > 20.0                                       # measured 30 s
    ests = [L.dsp_cost_estimate_s(S(cw, record__n_samples=n)) for n in (2000, 4000, 8000, 16000)]
    assert ests[-1] / ests[1] > 8.0                                                                            # superlinear: n x 4 -> far more than x 4


def test_a_triangle_fmcw_displacement_is_costed_for_both_ramps():
    st = S(L.preset_state("ref_triangle_iq_single_scaled_noif"), dsp__route="fmcw_displacement")
    times = _lab_step_times_s(st)
    assert [r for r, _ in times] == ["fmcw_displacement", "fmcw_displacement"]
    meas, est = sum(t for _, t in times), L.dsp_cost_estimate_s(st)
    assert meas / 3.0 - 0.02 <= est <= 3.0 * meas + 0.02, f"estimate {est:.3f} s, measured {meas:.3f} s"
    assert L.dsp_cost_estimate_s(st) > L.dsp_cost_estimate_s(S(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), dsp__route="fmcw_displacement", record__n_samples=st.record.n_samples))


def test_every_route_estimate_is_monotone_in_the_record_length():
    for route in ec.ROUTES:
        base = S(L.default_state("scaled_educational"), dsp__route=route, dsp__stft_segment_length=128, dsp__stft_hop=32)
        ests = [L.dsp_cost_estimate_s(S(base, record__n_samples=n)) for n in (2000, 5000, 10000, 20090, 40180, 80360)]
        assert ests == sorted(ests) and ests[-1] > ests[0] > 0.0, (route, ests)

# ================================================================================================ every control a finding points at is a real registry path (the UI disables / flags it)
def test_every_control_of_every_finding_is_a_registry_path():
    import test_lab_core_validation as V
    states = [c[4] for c in V.CASES] + [c[5] for c in V.CASES] + [L.preset_state(n) for n in L.preset_names()]
    states += [_jitter_state(sigma=2.0e-4), _jitter_state(sigma=1.0e-5, oversample=2), S(SCALED, mixer__output="total"), S(LAB, mixer__output="total", if_chain__enabled=True),
               _pattern_state("tx", "rectangular_aperture", 0.22, f0=1.0e8, az=120.0), _pattern_state("rx", "circular_aperture", 0.22, f0=1.0e8, az=120.0),
               L.set_field(SCALED, "generator.kind", "cw"), L.set_field(L.set_field(LAB, "if_chain.enabled", True), "if_chain.lpf_family", "rc"),
               L.set_field(L.set_field(LAB, "if_chain.enabled", True), "if_chain.initial_state", "periodic"),
               S(CW, dsp__route="cw_sidebands", dsp__f_bracket_lo_hz=None, dsp__f_bracket_hi_hz=None), S(SAW, dsp__route="range_doppler", dsp__keep_start_s=None, dsp__keep_stop_s=None),
               S(CW, dsp__route="stft_ridge"), S(L.preset_state("ref_sfcw_iq_single_scaled_noif"), dsp__sfcw_settle_s=None),
               S(L.preset_state("ref_sawtooth_real_single_scaled_noif"), dsp__route="range_doppler", dsp__keep_start_s=0.0025, dsp__keep_stop_s=0.01, dsp__beat_sign="none"),
               S(S(L.preset_state("ref_cw_iq_single_lab_if"), if_chain__hpf_enabled=True), dsp__route="cw_displacement", dsp__dc="fit")]
    n = 0
    for st in states:
        reg = set(L.field_registry(st)) | {"targets"}
        for f in L.validate(st).findings:
            for c in f.controls:
                assert c in reg, (f.id, c)
                n += 1
    assert n > 100
