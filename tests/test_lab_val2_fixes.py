"""VAL2 fix pass: sci-VAL2-01 / 02 (B3 / B2 hash coupling), ui-VALF-04 (declared invalidation of propagation.c_mps), and the later items of that pass (each section names its finding).
Expected values: direct engine runs of the SAME state on a fresh cache (the incremental result must equal the fresh one), closed forms, exact enumerations. SYNTHETIC."""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import test_lab_core_common as T  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

SCALED = L.default_state("scaled_educational")


def _fresh(st, upto):
    return C.ChainRunner().run(st, upto=upto, explicit=True, cache=L.ResultCache())


def _same(a, b):
    """BlockOut a == BlockOut b in every scientific content (status, arrays, derived values); elapsed time excluded."""
    if a.status != b.status or set(a.arrays) != set(b.arrays) or set(a.derived) != set(b.derived):
        return False
    for k, v in a.arrays.items():
        if not np.array_equal(np.asarray(v), np.asarray(b.arrays[k]), equal_nan=True):
            return False
    for k, d in a.derived.items():
        x, y = d.value, b.derived[k].value
        if isinstance(x, float) and isinstance(y, float):
            if not (x == y or (math.isnan(x) and math.isnan(y))):
                return False
        elif x != y:
            return False
    return True


def _differs(r0, r1, blocks):
    return tuple(b for b in blocks if not _same(r0[b], r1[b]))


def _patterned(az=5.0, c=None):
    st = L.set_fields(SCALED, [("record.n_samples", 3000), ("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 2.0), ("tx.pattern_height_m", 2.0),
                               ("targets[t1].azimuth_deg", az), ("targets[t1].range_m", 45.0)])    # K1 (G-02): beyond R_ff ~ 40 m of the 2 m aperture (L-PATTERN-FARFIELD otherwise)
    return st if c is None else L.set_field(st, "propagation.c_mps", c)


# ============================================================================================================ sci-VAL2-01
def test_target_angle_with_tx_pattern_invalidates_b3_and_the_incremental_run_equals_a_fresh_one():
    """With a TX aperture pattern on, B3 (the patterned scene) reads the target angles: the hash of B3 moves, the declared invalidation lists B3, and the incremental run after the
    edit equals a FRESH run of the same state in every block (the oracle: an independent ChainRunner with an empty cache). On the scaled scene the TX factor of a 2 m aperture at
    lambda = 1 m differs between 5 and 25 deg, so a stale B3 would be visible."""
    s0 = _patterned(5.0)
    for path in ("targets[t1].azimuth_deg", "targets[t1].elevation_deg"):
        s1 = L.set_field(s0, path, 25.0 if "azimuth" in path else 12.0)
        assert "B3" in L.changed_blocks(s0, s1) and "B3" in L.invalidated_blocks(path, "integrated")
        cache = L.ResultCache()
        runner = C.ChainRunner()
        runner.run(s0, upto="B5", explicit=True, cache=cache)
        inc = runner.run(s1, upto="B5", explicit=True, cache=cache)
        assert "B3" in inc.computed and "B3" not in inc.reused and inc.reused == ("B1",)
        fresh = _fresh(s1, "B5")
        assert _differs(inc, fresh, C.BLOCKS[:5]) == ()
        # the edit is physically visible (not a vacuous comparison): the B3 amplitudes moved with respect to the previous angle
        old = _fresh(s0, "B3")
        assert not np.array_equal(np.asarray(old["B3"].arrays["amplitudes"]), np.asarray(fresh["B3"].arrays["amplitudes"]))


def test_target_angle_does_not_move_b3_without_a_tx_pattern_and_in_isolated_b3():
    """Without a TX pattern the B3 scene does not read the angles (the RX pattern is B4's): the B3 hash and result are unchanged. Isolated mode: B3 runs on the canonical TX (no pattern)."""
    st = L.set_fields(SCALED, [("record.n_samples", 3000), ("rx.pattern", "circular_aperture"), ("rx.pattern_diameter_m", 2.0)])
    s1 = L.set_field(st, "targets[t1].azimuth_deg", 25.0)
    assert "B3" not in L.changed_blocks(st, s1) and "B4" in L.changed_blocks(st, s1)
    assert _differs(_fresh(st, "B3"), _fresh(s1, "B3"), ("B3",)) == ()
    iso0 = _patterned(5.0).with_mode("isolated")
    iso1 = L.set_field(iso0, "targets[t1].azimuth_deg", 25.0)
    assert "B3" not in L.changed_blocks(iso0, iso1) and "B3" not in L.invalidated_blocks("targets[t1].azimuth_deg", "isolated")
    assert _differs(_fresh(iso0, "B3"), _fresh(iso1, "B3"), ("B3",)) == ()
    # with the TX block as the studied block, B3 does see the user's TX (and its angles)
    act = L.set_field(iso0, "active_block", "B2")
    act1 = L.set_field(act, "targets[t1].azimuth_deg", 25.0)
    assert "B3" in L.changed_blocks(act, act1) and "B3" in L.invalidated_blocks("targets[t1].azimuth_deg", "isolated", "B2")
    assert _differs(_fresh(act, "B3"), _fresh(act1, "B3"), ("B3",)) == ("B3",)


# ============================================================================================================ sci-VAL2-02 / ui-VALF-04
def test_c_mps_invalidates_b2_pattern_wavelength():
    """B2 reports the pattern wavelength c / f0: editing the propagation speed moves the B2 hash (both modes), B2 is in the declared invalidation, and the incremental run equals a fresh run."""
    s0 = _patterned(5.0)
    s1 = L.set_field(s0, "propagation.c_mps", s0.propagation.c_mps * 1.02)
    for mode in ("integrated", "isolated"):
        a, b = s0.with_mode(mode), s1.with_mode(mode)
        assert "B2" in L.changed_blocks(a, b) and "B2" in L.invalidated_blocks("propagation.c_mps", mode)
    cache = L.ResultCache()
    runner = C.ChainRunner()
    runner.run(s0, upto="B3", explicit=True, cache=cache)
    inc = runner.run(s1, upto="B3", explicit=True, cache=cache)
    assert "B2" in inc.computed
    fresh = _fresh(s1, "B3")
    assert _differs(inc, fresh, C.BLOCKS[:3]) == ()
    lam = s1.propagation.c_mps / s1.generator.f0_hz
    assert inc["B2"].derived["wavelength_pattern_m"].value == pytest.approx(lam, rel=1e-12)       # closed form c / f0
    # and the shown pattern is the one of the NEW wavelength: it differs from the previous one
    assert not np.array_equal(np.asarray(_fresh(s0, "B2")["B2"].arrays["pattern_azimuth_power"]), np.asarray(inc["B2"].arrays["pattern_azimuth_power"]))


def test_c_mps_without_pattern_still_moves_b2_because_b2_reports_the_wavelength():
    s0 = L.set_field(SCALED, "record.n_samples", 3000)
    s1 = L.set_field(s0, "propagation.c_mps", 1010.0)
    assert L.changed_blocks(s0, s1)[0] == "B2"
    assert _fresh(s1, "B2")["B2"].derived["wavelength_pattern_m"].value == pytest.approx(1010.0 / s1.generator.f0_hz, rel=1e-12)


# ============================================================================================================ brute force actual-vs-declared (sci-VAL2-01 method)
def _patterned_two_target():
    s = T.two_target_state("integrated", "scaled_educational")
    return L.set_fields(s, [("record.n_samples", 3000), ("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 2.0), ("rx.pattern", "circular_aperture"),
                            ("rx.pattern_diameter_m", 2.0)])


def test_brute_force_actual_changes_are_a_subset_of_declared_changes_blocks_b1_to_b5():
    """For every field of generator / tx / propagation / rx / targets (patterns ON in both antennas, two targets), the blocks whose OUTPUT (status, arrays, derived values) actually
    changes between a fresh run of the state and a fresh run of the edited state are a SUBSET of `changed_blocks` (no undeclared dependency: the defect class of VAL2-01 / 02), and
    the incremental runner result after the edit equals the fresh one. Blocks B1 ... B5 (the blocks the antenna / propagation / scene couplings reach first)."""
    base = _patterned_two_target()
    reg = L.field_registry(base)
    n = 0
    for path, info in reg.items():
        head = path.split(".")[0]
        if not (head in ("generator", "tx", "propagation", "rx") or path.startswith("targets[")):
            continue
        meta = (L.TargetSpec.specs()[info.name] if path.startswith("targets[") else L.BLOCK_CLASSES[head].specs()[info.name])
        if meta["display"] or path.endswith(".id"):
            continue
        s0 = T.activate(base, path, meta)
        try:
            s1 = T.change_value(s0, path, meta)
        except AssertionError:
            continue
        declared = set(L.changed_blocks(s0, s1))
        r0, r1 = _fresh(s0, "B5"), _fresh(s1, "B5")
        actual = set(_differs(r0, r1, C.BLOCKS[:5]))
        assert actual <= declared, f"{path}: outputs changed in {sorted(actual)} but the hash declares {sorted(declared)}"
        cache = L.ResultCache()
        runner = C.ChainRunner()
        runner.run(s0, upto="B5", explicit=True, cache=cache)
        inc = runner.run(s1, upto="B5", explicit=True, cache=cache)
        assert _differs(inc, r1, C.BLOCKS[:5]) == (), f"{path}: the incremental run differs from a fresh run in {_differs(inc, r1, C.BLOCKS[:5])}"
        n += 1
    assert n >= 50


# ============================================================================================================ sci-VAL2-04 / ui-VALF-01: the oscillation fit against its bracket
def test_fit_consistency_closed_forms():
    """The three record-side checks, evaluated on hand-written cases (no engine run). Bracket [0.15, 0.25] Hz, cell 1/T_obs."""
    br = (0.15, 0.25)
    assert C.fit_consistency(0.2, br, 0.2, 0.1) == ()                                                            # the researcher's 0.2 Hz case: fit on the peak, inside the bracket
    codes = lambda *a: tuple(c for c, _ in C.fit_consistency(*a))
    assert codes(0.2198, br, 0.8, 0.4) == ("peak_outside_bracket", "fit_off_peak")                                # the x25 probe: f_m = 0.8 Hz, bracket untouched, fit 0.2198 Hz
    assert codes(0.2, br, 0.3, 0.05) == ("peak_outside_bracket", "fit_off_peak")                                  # peak just outside the bracket and farther than one cell from the fit
    assert codes(0.2, br, 0.26, 0.1) == ("peak_outside_bracket",)                                                 # outside the bracket but within one cell of the fit: only the bracket says so
    assert codes(0.2, br, 0.2, 0.1) == () and codes(0.2, br, None, None) == ()                                    # no spectrum: only the edge check can speak
    width = br[1] - br[0]
    edge = C.FIT_EDGE_FRACTION * width
    assert codes(br[1] - 0.999 * edge, br, None, None) == ("fit_at_bracket_edge",) and codes(br[0] + 0.999 * edge, br, None, None) == ("fit_at_bracket_edge",)
    assert codes(br[1] - 1.01 * edge, br, None, None) == () and codes(0.2, None, 0.2, 0.1) == ()               # no bracket: nothing to compare
    wide = (0.0, 1.0)                                                                                             # a bracket that contains every peak below: only the one-cell rule acts
    assert codes(0.2, wide, 0.2 + 0.0999, 0.1) == () and codes(0.2, wide, 0.2 + 0.1001, 0.1) == ("fit_off_peak",)   # the tolerance is exactly one Fourier cell


@pytest.mark.parametrize("kind", ["cw", "sawtooth", "triangle", "sfcw"])
def test_reference_0p2_hz_case_is_consistent_and_a_missed_bracket_is_flagged(kind):
    """The 0.2 Hz reference of the four waveforms: bracket, fit and motion-spectrum peak agree (no false positive; fit rows stay EVALUATED, no bracket warning). The SAME preset with the target f_m edited
    to 0.8 Hz and the bracket untouched (ui-VALF-01) is a wrong fit: every fit row is DERIVED_CONDITIONAL, the consistency row names the codes, and a warning says why. Oracle of the fit: the
    simulated truth (f_m) of the scene, read AFTER the estimate (never an estimator input)."""
    s = L.preset_state(f"ref_{kind}_iq_single_lab_noif")
    b9 = _fresh(s, "B9")["B9"]
    keys = [k for k in b9.derived if k.endswith(".fit_consistency")]
    assert keys and all(b9.derived[k].value == "CONSISTENT" and b9.derived[k].status == "EVALUATED" for k in keys)
    for k in keys:
        pre = k[: -len("fit_consistency")]
        assert b9.derived[pre + "fit_f_hz"].status == "EVALUATED" and abs(b9.derived[pre + "fit_f_hz"].value - 0.2) < 1.0e-3
    assert not [w for w in b9.warnings if "fit bracket" in w or "Fourier cell" in w or "bracket" in w and "limited" in w]
    bad = _fresh(L.set_field(s, "targets[t1].osc_frequency_hz", 0.8), "B9")["B9"]
    keys = [k for k in bad.derived if k.endswith(".fit_consistency")]
    assert keys
    for k in keys:
        pre = k[: -len("fit_consistency")]
        assert bad.derived[k].status == "DERIVED_CONDITIONAL" and "peak_outside_bracket" in bad.derived[k].value and "fit_off_peak" in bad.derived[k].value
        assert abs(bad.derived[pre + "motion_spectrum_peak_hz"].value - 0.8) < 1.0e-2 if (pre + "motion_spectrum_peak_hz") in bad.derived else True
        assert abs(bad.derived[pre + "fit_f_hz"].value - 0.8) > 0.3                                                # the fit is wrong (the truth is 0.8)
        for q in ("fit_f_hz", "fit_amplitude_m"):
            assert bad.derived[pre + q].status == "DERIVED_CONDITIONAL" and "OUTSIDE the declared fit bracket" in bad.derived[pre + q].note
    assert any("OUTSIDE the declared fit bracket" in w for w in bad.warnings) and any("Fourier cell" in w for w in bad.warnings)


def test_a_bracket_that_follows_f_m_is_consistent_again():
    s = L.set_fields(L.preset_state("ref_cw_iq_single_lab_noif"), [("targets[t1].osc_frequency_hz", 0.8), ("dsp.f_bracket_lo_hz", 0.7), ("dsp.f_bracket_hi_hz", 0.9)])
    b9 = _fresh(s, "B9")["B9"]
    keys = [k for k in b9.derived if k.endswith(".fit_consistency")]
    assert keys and all(b9.derived[k].value == "CONSISTENT" for k in keys)
    assert abs(b9.derived["disp.fit_f_hz"].value - 0.8) < 1.0e-3 and b9.derived["disp.fit_f_hz"].status == "EVALUATED"
    assert "Lower end of the frequency bracket" in L.field_registry(s)["dsp.f_bracket_lo_hz"].doc and "move the bracket with it" in L.field_registry(s)["dsp.f_bracket_lo_hz"].doc


def test_scope9_plot_flags_the_missed_bracket_too():
    """The scope-9 motion-spectrum plot (lab_compute_c) applies the same check: the fit rows are DERIVED_CONDITIONAL and the plot warns."""
    from fmcwsim import lab_compute_c as K
    s = L.set_field(L.preset_state("ref_cw_iq_single_lab_noif"), "targets[t1].osc_frequency_hz", 0.8)
    run = _fresh(s, "B9")
    pd = K.plot_data("s9_motion_spectrum", s, run)
    assert pd.status == "EVALUATED" and pd.derived["fit_consistency"].status == "DERIVED_CONDITIONAL"
    assert pd.derived["fit_f_hz"].status == "DERIVED_CONDITIONAL" and pd.derived["fit_status"].status == "DERIVED_CONDITIONAL"
    assert any("OUTSIDE the declared fit bracket" in w for w in pd.warnings)
    ok = K.plot_data("s9_motion_spectrum", L.preset_state("ref_cw_iq_single_lab_noif"), _fresh(L.preset_state("ref_cw_iq_single_lab_noif"), "B9"))
    assert ok.derived["fit_consistency"].value == "CONSISTENT" and ok.derived["fit_f_hz"].status == "EVALUATED" and not any("OUTSIDE the declared" in w for w in ok.warnings)


# ============================================================================================================ sci-VAL2-03: the Bessel-sideband route
def test_first_order_amplitude_modulation_bias_of_the_first_harmonic_matches_the_stated_scale():
    """The text states: the 1/R(t)^2 echo amplitude modulation biases the first harmonic of a REAL channel by about (lambda / (2 pi R)) |cot psi0| (relative). Independent oracle: the first
    Fourier coefficient of x(t) = (R0 / R(t))^2 cos(psi0 - beta sin th), R = R0 + x_r sin th, computed by a dense FFT, against the phase-only 2 |sin psi0| J1(beta) (scipy). Tolerance DERIVED:
    the neglected terms are O(beta^2) and O(x_r / R0) relative to the leading bias, so 5 x (beta^2 + 2 x_r / R0) of the bias itself would be a generous bound; asserted 25 % of the bias."""
    import scipy.special as sp
    lam, R0, xr = 0.1396, 1.5, 1.5e-3
    beta = 4.0 * math.pi * xr / lam
    th = 2.0 * math.pi * np.arange(8192) / 8192
    for psi0 in (0.3, 0.6, 1.2):
        sig = (R0 / (R0 + xr * np.sin(th))) ** 2 * np.cos(psi0 - beta * np.sin(th))
        a1 = 2.0 * abs(np.fft.rfft(sig)[1]) / th.size
        a1p = 2.0 * abs(math.sin(psi0)) * sp.jv(1, beta)
        rel = abs(a1 / a1p - 1.0)
        scale = lam / (2.0 * math.pi * R0) * abs(1.0 / math.tan(psi0))
        assert rel == pytest.approx(scale, rel=0.25), (psi0, rel, scale)
    # it is unbounded near the quadrature null sin psi0 -> 0: the relative bias grows without limit there
    near = 1.0e-3
    sig = (R0 / (R0 + xr * np.sin(th))) ** 2 * np.cos(near - beta * np.sin(th))
    assert abs(2.0 * abs(np.fft.rfft(sig)[1]) / th.size / (2.0 * abs(math.sin(near)) * sp.jv(1, beta)) - 1.0) > 1.0


def test_sideband_route_states_the_constant_amplitude_hypothesis_and_the_adc_step_advisory():
    base = L.preset_state("ref_cw_real_single_lab_noif")
    for bits, n_expected in ((12, True), (16, False)):
        s = L.set_fields(base, [("adc.n_bits", bits), ("targets[t1].osc_amplitude_m", 1.5e-3), ("targets[t1].range_m", 2.7)])
        b9 = _fresh(s, "B9")["B9"]
        d = b9.derived["side.sideband_review"]
        assert d.status == "DERIVED_CONDITIONAL" and d.value.startswith("constant_amplitude")
        assert ("adc_step" in d.value) is n_expected                                                              # 74 ADC steps (12 bit) are below the advisory; 1191 (16 bit) are not
        assert any("CONSTANT echo amplitude" in w for w in b9.warnings)
        assert any("ADC steps" in w for w in b9.warnings) is n_expected
        sb = b9.objects["dsp"]["side"].results["sidebands"]
        first = float(np.max(np.asarray(sb.line_magnitude_v)[np.abs(np.asarray(sb.orders)) == 1]))
        step = 2.0 * s.adc.v_ref_v / 2 ** bits                                                                    # Delta = 2 V_ref / 2^N (independent of the engine's step_v)
        assert (first / step < C.SIDEBAND_MIN_LSB) is n_expected
    from fmcwsim import lab_compute_c as K
    pd = K.plot_data("s9_motion_spectrum", L.preset_state("ref_cw_real_single_lab_noif"), _fresh(L.preset_state("ref_cw_real_single_lab_noif"), "B9"))
    assert pd.status == "EVALUATED" and any("CONSTANT echo amplitude" in w for w in pd.warnings)
    assert "constant" in pd.derived["sideband_x_r_m"].note and "lambda / (2 pi R)" in pd.derived["sideband_x_r_m"].note


def test_scope9_text_states_the_hypotheses():
    from fmcwsim import lab_text_c as TC
    t = TC.plot_text("s9_motion_spectrum")
    for needle in ("CONSTANT echo amplitude", "1/R^2", "DERIVED_CONDITIONAL", "move the bracket", "EMPIRICAL"):
        assert needle in t.artifacts or needle in t.conclusions, needle


# ============================================================================================================ sci-VAL2-05: B8 model SQNR under saturation
def test_b8_model_sqnr_is_not_evaluated_when_samples_are_saturated():
    st = L.set_fields(SCALED, [("record.n_samples", 3000), ("adc.n_bits", 4), ("adc.v_ref_v", 0.05)])
    b8 = _fresh(st, "B8")["B8"]
    n_sat = int(np.count_nonzero(np.asarray(b8.arrays["i_saturated"])))
    assert n_sat > 0 and b8.derived["i_n_saturated"].value == n_sat
    d = b8.derived["i_sqnr_sine_model_db"]
    assert d.status == "NOT_EVALUATED" and "saturated" in str(d.value) and not isinstance(d.value, float)
    assert b8.derived["i_enob_from_measured_sqnr"].status == "NOT_EVALUATED"
    assert b8.derived["i_sqnr_measured_db"].status == "EVALUATED" and math.isfinite(float(b8.derived["i_sqnr_measured_db"].value))      # the MEASURED SQNR stays (an estimate)
    # no saturation: the model row is the closed form 10 log10((A^2 / 2) / (Delta^2 / 12)) with Delta = 2 V_ref / 2^N
    ok = _fresh(L.set_fields(SCALED, [("record.n_samples", 3000), ("adc.n_bits", 12), ("adc.v_ref_v", 5.0)]), "B8")["B8"]
    assert int(ok.derived["i_n_saturated"].value) == 0 and ok.derived["i_sqnr_sine_model_db"].status == "MODEL"
    peak, delta = float(np.max(np.abs(np.asarray(ok.arrays["i_level_v"])))), 2.0 * 5.0 / 2 ** 12
    assert ok.derived["i_sqnr_sine_model_db"].value == pytest.approx(10.0 * math.log10((peak ** 2 / 2.0) / (delta ** 2 / 12.0)), abs=1e-9)
    assert ok.derived["i_enob_from_measured_sqnr"].status == "MODEL"


# ============================================================================================================ ui-VALF-02: scope 8 with a DC-only beat
def test_scope8_cw_real_static_target_has_no_zero_swing_error():
    """CW + real mixer + a static target is a DC level (zero swing): the sine-SQNR rows are NOT_EVALUATED with the reason (no ValueError from adc.sine_sqnr_db(amplitude_v = 0)); the whole scope
    panel renders every plot. Independent oracle: the engine itself refuses a zero amplitude."""
    import test_lab_view_c_common as H
    from fmcwsim import adc as _adc
    from fmcwsim import lab_text_c as TC
    with pytest.raises(ValueError, match="amplitude_v"):
        _adc.sine_sqnr_db(0.0, _adc.ADCConfig(12, 0.0125, "bipolar"))
    st = H.preset("ref_cw_real_single_lab_noif", ("targets[t1].motion", "static"))
    rows = {q.qid: q for q in TC._quantities_s8(st, {"amplitude_v": 0.0})}
    assert rows["sqnr_sine_db"].status == "NOT_EVALUATED" and "nonzero swing" in rows["sqnr_sine_db"].note and rows["enob_sinad_form"].status == "NOT_EVALUATED"
    live = {q.qid: q for q in TC._quantities_s8(st, {"amplitude_v": 0.25})}
    cfg = TC._adc_config(st)
    assert live["sqnr_sine_db"].value == pytest.approx(10.0 * math.log10((0.25 ** 2 / 2.0) / ((2.0 * cfg.v_ref_v / 2 ** cfg.n_bits) ** 2 / 12.0)), rel=1e-9)
    lab = H.make_lab("S8", st)
    assert lab.ctrl.block_status("B8") == "CURRENT" and not lab.ctrl.errors
    assert all(s.plot.status == "EVALUATED" for s in lab.panel.slots.values())
    st0 = H.preset("ref_cw_real_single_lab_noif", ("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 0.0))
    assert H.make_lab("S8", st0).ctrl.block_status("B8") == "CURRENT"


def test_scope8_dc_only_beat_has_no_measured_sqnr_or_enob_and_a_real_signal_still_has_them():
    """ui-VAL2-N02: the quantizer input of CW + real mixer + static target is a constant (peak-to-peak 0 by the numpy oracle below), so its AC power is round-off: the measured SQNR and the
    ENOB from it are NOT_EVALUATED ('nonzero swing'), like the conditional row; they were -250 dB / -42 bit shown as EVALUATED / MODEL. A swinging beat keeps both rows, and the value of the
    swinging case equals an independent numpy ratio (AC power of the quantizer input over the power of level - input)."""
    from test_lab_compute_c_common import K, run_state
    st = L.set_fields(L.default_state("scaled_educational"), [("generator.kind", "cw"), ("mixer.architecture", "real"), ("targets[t1].motion", "static")])
    run = run_state(st)
    x = np.asarray(run["B8"].arrays["x_v"])
    assert float(np.ptp(x)) == 0.0                                                   # oracle: the input really is a DC level
    d = K.derived_quantities("S8", st, run)
    for k in ("sqnr_measured_db", "enob_from_measured_sqnr", "sqnr_conditional_db"):
        assert d[k].status == "NOT_EVALUATED" and math.isnan(d[k].value) and "nonzero swing" in d[k].note, k
    # a real, swinging beat (scaled sawtooth, one oscillating target): both rows are evaluated and equal the numpy ratio on the converter arrays
    sw = L.preset_state("ref_sawtooth_iq_single_scaled_if")
    r2 = run_state(sw)
    b8 = r2["B8"]
    d2 = K.derived_quantities("S8", sw, r2)
    vin = np.asarray(b8.arrays["i_v_input_v"])
    e = np.asarray(b8.arrays["i_level_v"]) - vin
    exp = 10.0 * math.log10(float(np.mean((vin - np.mean(vin)) ** 2)) / float(np.mean(e ** 2)))
    assert d2["i_sqnr_measured_db"].status == "EVALUATED" and d2["i_sqnr_measured_db"].value == pytest.approx(exp, abs=1e-9)
    assert d2["i_enob_from_measured_sqnr"].status == "MODEL" and math.isfinite(d2["i_enob_from_measured_sqnr"].value)
    # the policy threshold sits ten orders of magnitude under the ADC step of the scene (no real signal can be classed as flat)
    lsb = sw.adc.v_ref_v / 2 ** sw.adc.n_bits                                       # closed form (the step of a unipolar converter; the bipolar step is 2x larger)
    assert K.FLAT_SWING_ULPS * float(np.spacing(float(np.max(np.abs(vin))))) < 1e-9 * lsb


def test_the_delivered_notebook_was_built_with_the_delivered_package():
    """ui-VAL2-N01: the first cell of NB-LAB on disk embeds the fingerprint of the fmcwsim sources it was built with; it must equal the fingerprint of the package NOW, otherwise cell 0 raises
    'not the one this notebook was built with'. A cheap test (no kernel) that fails after ANY later edit of fmcwsim/*.py until the notebook is rebuilt and executed
    (build_lab/A2b/scripts/execute_nb.py under build_stage6/tools/heavy_lock.py). Independent oracle: the project's own provenance module and the raw text of the saved notebook."""
    import json
    import re
    from fmcwsim import provenance
    nb = json.loads((HERE.parent / "notebooks" / "NB-LAB_fmcw_interactive_lab.ipynb").read_text(encoding="utf-8"))
    first = "".join([c for c in nb["cells"] if c["cell_type"] == "code"][0]["source"])
    m = re.search(r"EXPECTED_FINGERPRINT = '([0-9a-f]{64})'", first)
    assert m, "no EXPECTED_FINGERPRINT in the first code cell"
    assert m.group(1) == provenance.source_fingerprint(HERE.parent / "fmcwsim"), "fmcwsim changed after the notebook was built: rebuild and execute NB-LAB"


def test_round2_text_sentences_state_the_numbers_of_their_scale():
    """ped-recheck-F05 (scope 3: the range / Doppler ratio S / (2 pi f_m f_c) and its crossover) and ped-recheck-F01 (scope 4: the ramp repetition rate of each scale), against closed forms
    from the two default states. The sentences are read from the text data of the scopes."""
    from fmcwsim import lab_text_a as TA, lab_text_b as TB
    lab, sca = L.default_state("lab_class_example"), L.default_state("scaled_educational")

    def ratio(st):
        """S / (2 pi f_m f_c) at the scene's OWN oscillation frequency (0.2 Hz laboratory class, 2 Hz scaled), f_c = band centre."""
        g, t = st.generator, st.targets.targets[0]
        return (g.bandwidth_hz / g.chirp_s) / (2.0 * math.pi * t.osc_frequency_hz * 0.5 * (g.f0_hz + g.f_max_hz))
    assert lab.targets.targets[0].osc_frequency_hz == 0.2 and sca.targets.targets[0].osc_frequency_hz == 2.0
    assert round(ratio(lab)) == 8 and round(ratio(sca)) == 11
    cross_lab, cross_sca = 0.2 * ratio(lab), 2.0 * ratio(sca)                             # the ratio is 1 where f_m x ratio(f_m) = S / (2 pi f_c)
    assert cross_lab == pytest.approx(1.7, abs=0.05) and cross_sca == pytest.approx(21.0, abs=0.5)

    def strings(obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from strings(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                yield from strings(v)
        elif hasattr(obj, "__dataclass_fields__"):
            for f in dataclasses.fields(obj):
                yield from strings(getattr(obj, f.name))
    a = [s for s in strings(TA.get_scope_text("scope3_propagation")) if "Change the oscillation" in s and "crossover" in s]
    assert a and "$f_m$ = 0.2 Hz the range term is therefore about 8 times the Doppler term (about 11 times on the scaled scene at its own $f_m$ = 2 Hz)" in a[0]
    assert r"only above the crossover $f_m=S$ / ($2\pi\,f_c$), about 1.7 Hz at laboratory class (about 21 Hz on the scaled scene)" in a[0]
    assert "ten times" not in a[0] and "above that frequency" not in a[0]
    b = [s for s in strings(TB.all_plot_texts()) if "ramp repetition rate" in s and "modulated at" in s]
    assert b and "50 Hz for the laboratory-class ramp, about 82 Hz on the scaled opening scene" in b[0]
    assert 1.0 / lab.generator.t_rep_s == pytest.approx(50.0) and round(1.0 / sca.generator.t_rep_s) == 82


# ============================================================================================================ ui-VALF-03: a hidden plot says 'render pending'
def test_hidden_plot_of_scopes_7_to_9_carries_the_render_pending_chip_until_it_is_drawn():
    import test_lab_view_c_common as H
    lab = H.make_lab("S8", H.short_saw())
    p = lab.panel
    slot = p.slots["s8_error"]
    slot.activate(False)
    assert not slot.view.active
    sha = slot.view.png_sha256
    lab.store.set("adc.n_bits", 8)
    lab.settle()
    assert slot.view._dirty and "render pending" in H.html_text(slot.view.flag.value) and slot.view.png_sha256 == sha        # the old picture is still there, and it SAYS so
    slot.activate(True)
    assert not slot.view._dirty and "render pending" not in H.html_text(slot.view.flag.value) and slot.view.png_sha256 != sha  # drawn once, chip cleared


# ============================================================================================================ ui-VALF-05: the TX aperture rails follow the scene wavelength
@pytest.mark.parametrize("scale", ["scaled_educational", "lab_class_example"])
def test_tx_aperture_rail_spans_valid_apertures_of_the_scene(scale):
    from fmcwsim import antenna_pattern as _ap
    from fmcwsim import lab_compute_a as CA
    st = L.default_state(scale)
    lam = st.propagation.c_mps / st.generator.f0_hz                                                              # closed form c / f0
    specs = {s.path: s for s in CA.controls("scope2_tx", st)}
    for path in CA.TX_APERTURE_PATHS:
        s = specs[path]
        lo, hi, step = s.slider
        assert lo * s.scale >= lam and lo * s.scale == pytest.approx(lam, rel=1e-5) and hi * s.scale == pytest.approx(12.0 * lam, rel=1e-12) and step > 0
    # the left end of the rail is a LEGAL aperture (the engine accepts >= 1 wavelength): no refusal by name
    lo_m = specs["tx.pattern_width_m"].slider[0] * specs["tx.pattern_width_m"].scale
    ok = L.set_fields(st, [("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", lo_m), ("tx.pattern_height_m", lo_m)])
    refused = [f.id for f in L.validate(ok).blocks["B2"].findings if f.status == "REFUSED"]
    assert "L-PATTERN-APERTURE" not in refused                                                                   # the aperture claim of this test
    assert refused == (["L-PATTERN-FARFIELD"] if scale == "scaled_educational" else [])                        # K1 (G-02): the scaled target (0.9 m) is in its near field
    _ap.RectangularAperturePattern(lo_m, lo_m, lam)                                                              # the engine itself builds it
    with pytest.raises(_ap.PatternRefusal):
        _ap.RectangularAperturePattern(0.9 * lam, lo_m, lam)


# ============================================================================================================ ui-VALF-06: 'no effect until ...' chips are TRUE
def test_no_effect_notes_state_what_the_engine_does():
    """Each rule of lab_ui.NO_EFFECT_RULES: when the predicate holds the arrays of the affected blocks do NOT change (the chip tells the truth); when it does not hold they DO (direct runs of
    the same states, independent of the rule table). `clock` is compared on the arrays only (its label is a derived string)."""
    base = L.set_fields(SCALED, [("record.n_samples", 3000), ("adc.enabled", True)])
    note = lambda st, p: U._control_note(st, p)
    def arrays_equal(a, b, blk):
        return set(a[blk].arrays) == set(b[blk].arrays) and all(np.array_equal(np.asarray(a[blk].arrays[k]), np.asarray(b[blk].arrays[k]), equal_nan=True) for k in a[blk].arrays)
    # mixer.if_impedance_ohm: multiplier (no effect) vs conversion_gain (acts)
    for model, acts in (("multiplier", False), ("conversion_gain", True)):
        s0 = L.set_field(base, "mixer.model", model)
        assert bool(note(s0, "mixer.if_impedance_ohm")) is (not acts)
        assert arrays_equal(_fresh(s0, "B6"), _fresh(L.set_field(s0, "mixer.if_impedance_ohm", 75.0), "B6"), "B6") is (not acts)
    # adc.dither_subtractive / impairment_seed with and without dither; adc.clock with and without jitter
    cases = [("adc.dither_subtractive", True, [], False), ("adc.dither_subtractive", True, [("adc.dither_amplitude_lsb", 1.0)], True),
             ("adc.impairment_seed", 7, [], False), ("adc.impairment_seed", 7, [("adc.dither_amplitude_lsb", 1.0)], True),
             ("adc.clock", "independent", [("adc.dither_amplitude_lsb", 1.0)], False)]
    for path, val, pre, acts in cases:
        s0 = L.set_fields(base, pre) if pre else base
        assert bool(note(s0, path)) is (not acts), (path, pre)
        assert arrays_equal(_fresh(s0, "B8"), _fresh(L.set_field(s0, path, val), "B8"), "B8") is (not acts), (path, pre)
    jit = L.set_fields(base, [("record.oversample", 8), ("adc.jitter_sigma_s", 1.0e-5)])
    jit = L.set_field(jit, "record.t0_s", 1.5 * L.min_t0_for_guard_s(jit) + 1.0e-4)
    assert not note(jit, "adc.clock") and not note(jit, "adc.impairment_seed") and note(jit, "adc.dither_subtractive")
    assert not arrays_equal(_fresh(jit, "B8"), _fresh(L.set_field(jit, "adc.clock", "independent"), "B8"), "B8")        # the Q jitter stream differs
    assert not arrays_equal(_fresh(jit, "B8"), _fresh(L.set_field(jit, "adc.impairment_seed", 7), "B8"), "B8")
    assert arrays_equal(_fresh(jit, "B8"), _fresh(L.set_field(jit, "adc.dither_subtractive", True), "B8"), "B8")      # jitter alone: subtractive dither is inert
    # dsp.beat_sign: no effect with an I/Q receiver (all values give the same B9), acts on a REAL chirp record
    iq = L.set_field(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), "record.n_samples", 5000)
    assert note(iq, "dsp.beat_sign") and arrays_equal(_fresh(L.set_field(iq, "dsp.beat_sign", "none"), "B9"), _fresh(L.set_field(iq, "dsp.beat_sign", "reversed"), "B9"), "B9")
    real = L.set_field(L.preset_state("ref_sawtooth_real_single_scaled_noif"), "record.n_samples", 5000)
    assert not note(real, "dsp.beat_sign")
    r_pc, r_rev = _fresh(L.set_field(real, "dsp.beat_sign", "project_convention"), "B9"), _fresh(L.set_field(real, "dsp.beat_sign", "reversed"), "B9")
    assert r_pc["B9"].status != r_rev["B9"].status or not arrays_equal(r_pc, r_rev, "B9")
    # the chip is raised through the controller for an ACTIVE control and absent for an acting one
    for p in ("adc.clock", "mixer.if_impedance_ohm", "adc.impairment_seed", "adc.dither_subtractive", "dsp.beat_sign"):
        assert p in U.NO_EFFECT_RULES


# ============================================================================================================ ped-F01 / F05: wording that belongs to the scene on screen
def test_plot_explanations_do_not_call_laboratory_class_numbers_the_default():
    import re
    sys.path.insert(0, str(HERE.parent / "notebooks" / "build"))
    import build_nb_lab as B
    pat = re.compile(r"[^.]*\bdefault\b[^.]*(?:\b(?:505 MHz|2\.1475|2\.4 GHz|20 ms|253|252|1\.83|1\.5 m|3 mm|50 Hz|1\.01 GHz|0\.2 Hz|25 s|2 kHz|0\.054|0\.067|0\.060|0\.0604|0\.505)\b)[^.]*\.")
    hits = []

    def walk(o, path):
        if isinstance(o, str):
            hits.extend((path, m.group(0).strip()[:120]) for m in pat.finditer(o))
        elif isinstance(o, (tuple, list)):
            for i, x in enumerate(o):
                walk(x, f"{path}[{i}]")
        elif dataclasses.is_dataclass(o):
            for f in dataclasses.fields(o):
                walk(getattr(o, f.name), path + "." + f.name)
    for k, t in B.scope_texts().items():
        walk(t, k)
    assert hits == [], hits


def test_numbers_quoted_as_laboratory_class_are_those_of_the_laboratory_class_scene():
    """Closed forms behind the reworded sentences, from the two default scenes: the constant_gain law spans 10 log10 (f_hi^2 / f_lo^2) = 1.83 dB over the lab-class sweep and the scaled scene
    OPENS on constant_aperture; the ratio of the delay term to the Doppler term of the oscillation is S / (2 pi f_m f_c) (8.4 lab class, 10.6 scaled, 1 at 1.67 Hz); beta = 4 pi x_r / lambda
    is 0.270 at the 2.1475 GHz start and 0.302 at the 2.4 GHz band centre."""
    from fmcwsim import lab_text_a as TA
    lab, sc = L.default_state("lab_class_example"), L.default_state("scaled_educational")
    assert lab.rx.law == "constant_gain" and sc.rx.law == "constant_aperture"
    f0, bw = lab.generator.f0_hz, lab.generator.bandwidth_hz
    assert 10.0 * math.log10(((f0 + bw) / f0) ** 2) == pytest.approx(1.83, abs=0.005)
    S = bw / lab.generator.chirp_s
    fc = f0 + 0.5 * bw
    t = lab.targets.targets[0]
    assert S / (2.0 * math.pi * t.osc_frequency_hz * fc) == pytest.approx(8.37, abs=0.01) and S / (2.0 * math.pi * fc) == pytest.approx(1.674, abs=0.001)
    S2, fc2, t2 = sc.generator.bandwidth_hz / sc.generator.chirp_s, sc.generator.f0_hz + 0.5 * sc.generator.bandwidth_hz, sc.targets.targets[0]
    assert S2 / (2.0 * math.pi * t2.osc_frequency_hz * fc2) == pytest.approx(10.6, abs=0.1)
    lam0, lamc = 299792458.0 / f0, 299792458.0 / fc
    assert 4.0 * math.pi * t.osc_amplitude_m / lam0 == pytest.approx(0.2701, abs=1e-4) and 4.0 * math.pi * t.osc_amplitude_m / lamc == pytest.approx(0.3018, abs=1e-4)
    ex = next(e for e in TA.CONTROL_EFFECTS["scope3_propagation"] if e.path == "targets[*].osc_frequency_hz")
    assert "1.7 Hz" in ex.here or "1.7 Hz" in ex.downstream
    import inspect
    txt = inspect.getsource(TA)
    assert "their ratio is S / (2 pi f_m f_c), about 8 at f_m = 0.2 Hz at laboratory class" in txt and "equal to 1 near f_m = S / (2 pi f_c) = 1.7 Hz" in txt     # the closed forms above
    assert "0.30 rad at the 2.4 GHz band centre" in txt


# ============================================================================================================ ped-F02: scope 4 inst. frequencies open on three repetitions
@pytest.mark.parametrize("scale", ["scaled_educational", "lab_class_example"])
def test_s4_inst_freq_opens_on_three_ramp_repetitions(scale):
    from fmcwsim import lab_compute_b as KB
    st = L.set_field(L.default_state(scale), "record.n_samples", 3000 if scale == "scaled_educational" else L.default_state(scale).record.n_samples)
    run = _fresh(st, "B4")
    pd = KB.plot_data("s4.inst_freq", st, run, None)
    assert pd.status == "EVALUATED"
    t_rep = st.generator.t_rep_s
    t = np.asarray(run["B4"].arrays["t_dense_s"])
    win = pd.default_window[0]
    assert win is not None and win[0] == pytest.approx(float(t[0])) and win[1] - win[0] == pytest.approx(3.0 * t_rep, rel=1e-12)
    absolute = KB.plot_data("s4.inst_freq", st, run, {"view": "absolute"})
    assert not absolute.default_window or absolute.default_window[0] != win                                          # the absolute view keeps the whole record


# ============================================================================================================ ped-F03 / F04: readout of masked traces and markers
def test_readout_lists_markers_without_a_level_and_hides_traces_without_any_sample():
    x = np.linspace(0.0, 1.0, 11)
    good = L.Trace("signal", x, np.sin(x), "s", "V")
    allnan = L.Trace("hardware phase", x, np.full(11, np.nan), "s", "V")
    marker = L.Trace("f_min (nominal band edge)", np.array([0.4, 0.4]), np.array([-12.0, -60.0]), "s", "V", kind="bound")
    one = L.Trace("single estimate", np.array([0.5]), np.array([0.7]), "s", "V", kind="estimate")                 # a ONE-sample trace is a value, not a marker
    spec = U.FigureSpec("p", "s", (U.PanelSpec((U.LineSpec(good), U.LineSpec(allnan), U.LineSpec(marker), U.LineSpec(one))),))
    rows = {r.label: r for r in U.readout(spec, 0.52)}
    assert set(rows) == {"signal", "f_min (nominal band edge)", "single estimate"}                               # the all-NaN trace is not listed
    assert rows["single estimate"].value == pytest.approx(0.7) and "no level" not in rows["single estimate"].text
    assert "no level" in rows["f_min (nominal band edge)"].text and "dB" not in rows["f_min (nominal band edge)"].text and "V" not in rows["f_min (nominal band edge)"].text.split("marker")[0]
    assert rows["signal"].value == pytest.approx(math.sin(0.5))                                                  # nearest sample x = 0.5
    # the opening cursor ignores both: a figure whose only NaN is a hidden-from-readout trace keeps its centre cursor
    view = U.FigureView(spec, name="t", block="", controller=None, registry=U.TraceRegistry())
    assert view.cursor_x == pytest.approx(0.5) and "NaN" not in H_text(view.readout_html.value)


def H_text(s):
    import html
    import re
    return html.unescape(re.sub(r"<[^>]+>", " ", s or ""))


def test_scope6_tabs_open_on_a_finite_cursor_in_the_ramp_gap_window():
    """The opening scene (scaled, two ramp repetitions): the cursor of the first view of every scope-6 plot sits on a finite sample for every listed value trace (the ramp-reset gap in the middle
    of the opening window used to give 'NaN (masked / undefined)' on four tabs). Marker rows carry no level by design."""
    import test_lab_view_b_common as HB
    w = HB.World("scaled_educational", lazy=False)
    p = w.panels["B6"]
    checked = 0
    for pid in ("s6.rf_lo", "s6.mixer_out", "s6.iq_traces", "s6.iq_overlay"):
        p.select_plot(pid)
        w.settle()
        for v in p.plots[pid].views:
            rows = [r for r in v.readout_rows() if "no level" not in r.text]
            assert rows and all(np.all(np.isfinite(np.asarray(r.raw))) for r in rows), (pid, [r.label for r in rows if not np.all(np.isfinite(np.asarray(r.raw)))])
            checked += 1
    assert checked >= 4



def test_scope8_enob_from_measured_sqnr_is_not_evaluated_with_clipped_samples():
    """The scope-8 derived rows (lab_compute_c): the ENOB form (SQNR - 1.76) / 6.02 is conditional on an unclipped input; with saturated samples it is NOT_EVALUATED (sci-VAL2-05), without
    them it is the closed form of the measured SQNR."""
    from fmcwsim import lab_compute_c as K
    clip = L.set_fields(SCALED, [("record.n_samples", 3000), ("adc.n_bits", 4), ("adc.v_ref_v", 0.05)])
    run = _fresh(clip, "B8")
    assert int(run["B8"].derived["i_n_saturated"].value) > 0
    d = K.derived_quantities("S8", clip, run)
    assert d["i_enob_from_measured_sqnr"].status == "NOT_EVALUATED" and "saturated" in d["i_enob_from_measured_sqnr"].note
    assert d["i_sqnr_measured_db"].status == "EVALUATED"
    ok = L.set_fields(SCALED, [("record.n_samples", 3000), ("adc.n_bits", 12), ("adc.v_ref_v", 5.0)])
    d2 = K.derived_quantities("S8", ok, _fresh(ok, "B8"))
    assert d2["i_enob_from_measured_sqnr"].status == "MODEL"
    assert d2["i_enob_from_measured_sqnr"].value == pytest.approx((d2["i_sqnr_measured_db"].value - 1.76) / 6.02, abs=2e-3)


def test_the_shell_shows_after_an_angle_or_c_edit_what_a_fresh_run_of_the_same_state_shows():
    """The reproduction of the validation round on the SHELL's own runner (lab_app.AppChainRunner + the controller cache): with a TX aperture pattern on, after an edit of a target azimuth, B3,
    B4 and B5 are CURRENT and equal a FRESH run of the same state (they used to show the previous angle's amplitudes as current); likewise B2 after an edit of the propagation speed."""
    import test_lab_app_common as AH
    app = AH.make_app()
    st = L.set_fields(app.store.state, [("record.n_samples", 3000), ("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 2.0), ("tx.pattern_height_m", 2.0), ("targets[t1].azimuth_deg", 5.0),
                                               ("targets[t1].range_m", 45.0)])    # K1 (G-02): beyond R_ff ~ 40 m
    app.store.replace(st)
    app.settle()
    app.ctrl.run()
    app.settle()
    app.store.set("targets[t1].azimuth_deg", 25.0)
    assert app.ctrl.block_status("B3") == "STALE"                                  # flagged at once (it used to stay CURRENT)
    app.settle()
    app.ctrl.run()
    app.settle()
    fresh = _fresh(app.store.state, "B5")
    for b in ("B2", "B3", "B4", "B5"):
        assert app.ctrl.block_status(b) == "CURRENT" and _same(app.ctrl.result(b), fresh[b]), b
    app.store.set("propagation.c_mps", app.store.state.propagation.c_mps * 1.02)
    assert app.ctrl.block_status("B2") == "STALE"
    app.settle()
    app.ctrl.run()
    app.settle()
    fresh = _fresh(app.store.state, "B3")
    for b in ("B2", "B3"):
        assert app.ctrl.block_status(b) == "CURRENT" and _same(app.ctrl.result(b), fresh[b]), b
