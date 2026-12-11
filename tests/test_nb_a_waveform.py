"""NB-A acceptance tests. All results are SYNTHETIC (numerical consistency, not experimental validation).

Each test states the analytical prediction it checks and why its tolerance is what it is.
"""
import numpy as np
import pytest

from fmcwsim import waveform as wf


def scaled(waveform="sawtooth"):
    return wf.example_scaled(waveform)


# --- T1: derived quantities -------------------------------------------------------------
def test_derived_quantities_lab_like():
    c = wf.example_lab_like()
    assert c.slope == pytest.approx(505e6 / 20e-3)          # S = B/Tc = 25.25 GHz/s
    assert c.V_pp == pytest.approx(5.0)                     # B/K_v = 505 MHz / 101 MHz/V
    assert c.T_rep == pytest.approx(20e-3)


def test_slope_scaling_with_B_and_Tc():
    base = wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3)
    assert wf.ChirpConfig(f0=1e3, B=8e3, Tc=10e-3).slope == pytest.approx(2 * base.slope)   # S ∝ B
    assert wf.ChirpConfig(f0=1e3, B=4e3, Tc=20e-3).slope == pytest.approx(base.slope / 2)   # S ∝ 1/Tc


# --- T2: VCO law -------------------------------------------------------------------------
@pytest.mark.parametrize("shape", ["sawtooth", "triangle"])
def test_control_voltage_range_and_vco_endpoints(shape):
    c = scaled(shape)
    t = wf.time_axis(3 * c.T_rep, 1e6)
    v = wf.control_voltage(t, c)
    assert v.min() >= c.V0 - 1e-12 and v.max() <= c.V0 + c.V_pp + 1e-12
    f = wf.inst_frequency(t, c)
    assert f.min() == pytest.approx(c.f0, abs=1e-6)
    # Since 1.3 (deterministic, right-continuous convention; review 1.3 R5): the sawtooth sample ON the
    # ramp end is idle (f0), so the maximum is the last ramp sample f0+B-S*dt; the triangle apex lies on a
    # sample and gives f0+B. ANALYTIC equality; 1e-9 Hz covers round-off of f ~ 5e3 Hz (~1e-12 Hz).
    expected = c.f0 + c.B - c.slope / 1e6 if shape == "sawtooth" else c.f0 + c.B
    assert abs(f.max() - expected) <= 1e-9


# --- T3: phase = integral of frequency (closed form vs independent numerical integral) ---
def test_phase_closed_form_matches_trapezoid_sawtooth():
    c = scaled("sawtooth")
    fs = 1e6
    dt = 1 / fs
    t = wf.time_axis(3 * c.T_rep, fs)
    phi_a = wf.phase_analytic(t, c)
    phi_n = wf.phase_numeric(t, wf.inst_frequency(t, c))
    # Trapezoid is EXACT for a linear integrand; error comes only from each frequency jump. Since 1.3 the
    # sample ON each ramp end is deterministically idle (f0), so every jump contributes exactly pi*B*dt
    # with the same sign: the prediction is an EQUALITY, err_max = 3*pi*B*dt (review 1.3 R6; before 1.3
    # it was only a bound because the on-jump classification depended on round-off).
    pred = 3 * np.pi * c.B * dt
    assert abs(np.max(np.abs(phi_a - phi_n)) - pred) <= 1e-9


def test_phase_closed_form_matches_trapezoid_triangle():
    c = scaled("triangle")
    t = wf.time_axis(3 * c.T_rep, 1e6)
    err = np.max(np.abs(wf.phase_analytic(t, c) - wf.phase_numeric(t, wf.inst_frequency(t, c))))
    # Kinks (valley/apex) lie ON samples here (fs*Tc integer), so the trapezoid is exact up to round-off
    # (measured 1.4e-12 rad). The 1e-6 rad threshold is an EMPIRICAL round-off guard (review 1.3 R6).
    assert err < 1e-6


def test_phase_precision_at_real_radar_frequencies():
    """At 2.1475 GHz the phase reaches ~3e8 rad per chirp. We never sample the carrier: the phase is
    obtained from f(t) only. float64 round-off over 4e4 steps must stay << 1 rad."""
    c = wf.example_lab_like()
    t = wf.time_axis(c.Tc, 2e6)
    err = np.max(np.abs(wf.phase_analytic(t, c) - wf.phase_numeric(t, wf.inst_frequency(t, c))))
    # EMPIRICAL regression guard (measured 4.2e-7 rad; float64 scale eps*max|phi| ~ 7e-8 rad). Review 1.2 F9 /
    # 1.3 R6, resolved in 1.7 (tests/test_nb_a_f9_bounds.py): the derived worst-case rounding bound is 1.29e-3 rad,
    # so this 1e-3 guard is tighter than the bound and stays EMPIRICAL (unchanged).
    assert err < 1e-3


@pytest.mark.parametrize("shape", ["sawtooth", "triangle"])
def test_frequency_is_derivative_of_phase(shape):
    c = scaled(shape)
    fs = 1e6
    t = wf.time_axis(3 * c.T_rep, fs)
    f_num = wf.frequency_from_phase(t, wf.phase_analytic(t, c))
    f_ana = wf.inst_frequency(t, c)
    # exclude the samples adjacent to frequency jumps (centred difference straddles them)
    jump = np.abs(np.diff(f_ana)) > 10 * c.slope / fs
    bad = np.zeros_like(f_ana, dtype=bool)
    idx = np.flatnonzero(jump)
    for k in (idx, idx + 1):
        bad[np.clip(k, 0, len(bad) - 1)] = True
    bad[[0, -1]] = True
    # Centred difference is exact for a quadratic phase; at a SLOPE kink (ramp/idle boundary,
    # triangle apex) it averages two slopes, giving the analytic error <= S*dt/2 (0.2 Hz here).
    assert np.max(np.abs(f_num[~bad] - f_ana[~bad])) <= c.slope / fs / 2 * (1 + 1e-6) + 1e-6


def _offset_grid(T, fs):
    """Sample grid shifted by dt/2 so that no sample lies exactly on a jump/kink (review 1.2 F4/F5)."""
    return (np.arange(int(round(T * fs))) + 0.5) / fs


@pytest.mark.parametrize("shape", ["sawtooth", "triangle"])
def test_phase_trapezoid_error_on_offset_grid_is_second_order(shape):
    """Review 1.2 F4. With the jump/kink at the MIDPOINT of a trapezoid step the per-event error is
    analytic: 2*pi*|dS|*dt^2/8 rad (|dS| = slope change; a frequency jump at the midpoint contributes
    only the slope part). Unsigned sum over all events in the record is an upper bound."""
    c = scaled(shape)
    fs = 1e6
    dt = 1 / fs
    t = _offset_grid(3 * c.T_rep, fs)
    phi_a = wf.phase_analytic(t, c)
    phi_n = wf.phase_numeric(t, wf.inst_frequency(t, c)) + phi_a[0]
    # sawtooth: 2 events/rep with |dS| = S (ramp end, idle->ramp); triangle: 2 events/rep with |dS| = 2S
    dS = c.slope if shape == "sawtooth" else 2 * c.slope
    bound = 3 * 2 * 2 * np.pi * dS * dt**2 / 8
    assert np.max(np.abs(phi_a - phi_n)) <= bound + 1e-9      # ~3e-7 rad observed, bound 1.9e-6 / 3.8e-6


def test_offset_grid_phase_test_detects_a_phase_per_repetition_bug(monkeypatch):
    """Sensitivity check (the test above CAN fail): a 1e-3 rad error in Phi_rep must be detected."""
    c = scaled("sawtooth")
    true_phi = wf.phase_per_repetition(c)
    monkeypatch.setattr(wf, "phase_per_repetition", lambda cfg: true_phi + 1e-3)
    fs = 1e6
    t = _offset_grid(3 * c.T_rep, fs)
    phi_a = wf.phase_analytic(t, c)
    phi_n = wf.phase_numeric(t, wf.inst_frequency(t, c)) + phi_a[0]
    bound = 3 * 2 * 2 * np.pi * c.slope / fs**2 / 8
    assert np.max(np.abs(phi_a - phi_n)) > 100 * bound


@pytest.mark.parametrize("shape", ["sawtooth", "triangle"])
def test_vco_phase_left_right_limits_at_every_boundary(shape):
    """Review 1.2 F4(a). Continuity by one-sided limits at tau = T_c and tau = T_rep, n = 0..4:
    |phi(b+e) - phi(b-e)| <= 2*pi*f_max*2e (bounded frequency => Lipschitz phase)."""
    c = scaled(shape)
    e = 1e-9 * c.T_rep
    for n in range(5):
        for b in (n * c.T_rep + c.Tc, (n + 1) * c.T_rep):
            jump = wf.phase_analytic(b + e, c) - wf.phase_analytic(b - e, c)
            assert abs(jump) <= 2 * np.pi * c.f_max * 2 * e + 1e-9
            # Review 1.3b V3: for the triangle the bound above is ATTAINED (f = f_max on both sides of the apex),
            # so it only catches errors of order 1e-9 rad or more. Sharper ANALYTIC prediction from the one-sided
            # frequencies f(b-), f(b+) and slopes S-, S+ (f piecewise linear => exact):
            #   jump = 2 pi [ (f(b-) + f(b+)) e + (S+ - S-) e^2 / 2 ]
            # Tolerance ANALYTIC: rounding of the two phases of size |phi(b)| (8 eps |phi|, x2 margin) plus the
            # time rounding of b +- e (eps |b| each, x2 margin) times 2 pi f_max.
            fm, fp, Sm, Sp = _one_sided(c, b, n)
            pred = 2 * np.pi * ((fm + fp) * e + 0.5 * (Sp - Sm) * e**2)
            phi_b = abs(wf.phase_analytic(b, c))
            tol = 8 * EPS * phi_b + 2 * np.pi * c.f_max * 4 * EPS * b
            assert abs(jump - pred) <= tol


EPS = np.finfo(float).eps


def _one_sided(c, b, n):
    """Independently written one-sided (f(b-), f(b+), S-, S+) at boundary b of repetition n."""
    S = c.slope
    at_Tc = abs(b - (n * c.T_rep + c.Tc)) < 1e-12
    if c.waveform == "triangle":
        return (c.f0 + c.B, c.f0 + c.B, S, -S) if at_Tc else (c.f0, c.f0, -S, S)
    if at_Tc:                                   # end of ramp -> idle (T_idle > 0 in the scaled set)
        return (c.f0 + c.B, c.f0, S, 0.0)
    return (c.f0, c.f0, 0.0, S)                 # end of idle -> next ramp


def test_reset_model_jump_equals_hand_computed_phase_per_repetition():
    """Review 1.2 F6: the reset-model jump at t = n*T_rep is measured from one-sided limits and compared
    with a HAND-computed cycle count f0*Tc + B*Tc/2 + f0*T_idle = 10 + 20 + 2.25 = 32.25 cycles."""
    c = scaled("sawtooth")
    cycles = 1e3 * 10e-3 + 4e3 * 10e-3 / 2 + 1e3 * 2.25e-3
    assert cycles == pytest.approx(32.25)
    e = 1e-9 * c.T_rep
    for n in (1, 2, 3):
        b = n * c.T_rep
        d_reset = wf.phase_analytic(b + e, c, "reset") - wf.phase_analytic(b - e, c, "reset")
        # ANALYTIC-ORDER tolerance (review 1.3b V5): besides the jump, the one-sided difference contains the
        # advance 2 pi f0 * 2e = 1.5e-7 rad (f = f0 on both sides); abs 1e-6 rad covers it with x6 margin.
        assert d_reset == pytest.approx(-2 * np.pi * cycles, abs=1e-6)
        # wrapped signal-level jump: 0.25 cycle = 90 deg (same ANALYTIC-ORDER tolerance, in cycles)
        assert np.mod(-d_reset / (2 * np.pi), 1.0) == pytest.approx(0.25, abs=1e-6)


def test_inst_frequency_matches_independent_piecewise_law():
    """Review 1.2 F8: compare with an independently written piecewise f(tau) (not via control_voltage)."""
    for shape in ("sawtooth", "triangle"):
        c = scaled(shape)
        t = _offset_grid(3 * c.T_rep, 1e6)
        tau = np.mod(t, c.T_rep)
        if shape == "sawtooth":
            f_ref = np.where(tau < c.Tc, c.f0 + c.slope * tau, c.f0)
        else:
            f_ref = np.where(tau < c.Tc, c.f0 + c.slope * tau, c.f0 + c.B - c.slope * (tau - c.Tc))
        # agreement to float64 round-off of f ~ 5e3 Hz with tau computed two ways
        assert np.max(np.abs(wf.inst_frequency(t, c) - f_ref)) < 1e-6


def test_config_rejects_nonpositive_f0():
    with pytest.raises(ValueError):
        wf.ChirpConfig(f0=0.0, B=4e3, Tc=10e-3)


# --- T4: phase continuity ----------------------------------------------------------------
def test_vco_phase_is_continuous_reset_phase_is_not():
    c = scaled("sawtooth")
    fs = 1e6
    t = wf.time_axis(3 * c.T_rep, fs)
    dphi_vco = np.diff(wf.phase_analytic(t, c, "vco"))
    assert np.all(dphi_vco > 0)
    assert np.max(dphi_vco) <= 2 * np.pi * c.f_max / fs * (1 + 1e-9)
    # reset model: the signal itself jumps unless the per-repetition phase is a multiple of 2pi
    frac = (wf.phase_per_repetition(c) / (2 * np.pi)) % 1.0
    assert 0.05 < frac < 0.95          # chosen config: 32.25 cycles -> 90 deg jump
    s_reset = wf.tx_signal(t, c, model="reset", fs=fs)
    s_vco = wf.tx_signal(t, c, model="vco", fs=fs)
    max_step_vco = np.max(np.abs(np.diff(s_vco)))
    max_step_reset = np.max(np.abs(np.diff(s_reset)))
    # ANALYTIC: reset step at the boundary ~ |1 - cos(pi/2 - 2 pi f0 dt)| ~ 0.994; vco step <= 2 pi f_max dt
    # = 0.0314, so the ratio is ~31.6; requiring > 5 leaves margin (review 1.3 R6).
    assert max_step_reset > 5 * max_step_vco


# --- T5: independent estimator (Hilbert) -------------------------------------------------
def _hilbert_error(c, fs, guard_s=0.5e-3):
    t = wf.time_axis(3 * c.T_rep, fs)
    f_h = wf.inst_frequency_hilbert(wf.tx_signal(t, c, fs=fs), fs)
    f_a = wf.inst_frequency(t, c)
    guard = int(round(guard_s * fs))               # exclude record edges and frequency jumps
    mask = np.ones_like(f_a, dtype=bool)
    mask[:guard] = mask[-guard:] = False
    for j in np.flatnonzero(np.abs(np.diff(f_a)) > 100):
        mask[max(0, j - guard): j + guard] = False
    return np.abs(f_h[mask] - f_a[mask])


def test_hilbert_estimate_agrees_with_analytic_frequency():
    """Configuration in which the estimator is OBSERVED to be accurate (f0 = 20 kHz, B = 4 kHz, T_c = 10 ms,
    T_idle = 2.25 ms). This is not a general validity criterion (review 1.3 R2: 'f0 >> B' was withdrawn).
    Review 1.3b V1, corrected in 1.3d (review 1.3c C1): accurate here because frac(Phi_rep) = 0 (265 cycles, so the
    ideal waveform's leakage is small) AND the 3-repetition record then holds an integer number of cycles (no
    record-wrap error). nu = 1/2 is intrinsically as small but fails the second condition in this 3-rep record
    (1.50 Hz). T_idle + 5 us (265.1 cycles) or f0 = 20.1 kHz gives median 1.4-3.2 Hz and p99 > 30 Hz
    (see test_hilbert_bias_is_controlled_by_frac_phi_rep). N4 (1.3c): with an exact derivative instead of
    np.gradient the same analytic signal gives 0.033 Hz, so the threshold certifies this estimator, not the model.
    Review 1.3b V4: thresholds tightened from (1 Hz, 30 Hz) to (0.05 Hz, 2 Hz), ~x7 margin over the observed
    values, so a half-sample-delay estimator bug (median 0.997 Hz) is now caught.
    EMPIRICAL thresholds (observed median 0.0067 Hz, p99 0.30 Hz; identical with the pre-1.3 code. The
    previously quoted 0.010 / 0.48 Hz were mis-transcribed: 0.010 Hz is the f0 = 16 kHz median of the f0 sweep)."""
    c = wf.ChirpConfig(f0=20e3, B=4e3, Tc=10e-3, T_idle=2.25e-3)
    err = _hilbert_error(c, fs=200e3)
    assert np.median(err) < 0.05
    assert np.percentile(err, 99) < 2.0


def test_hilbert_bias_does_not_shrink_with_fs():
    """DOCUMENTED LIMITATION (estimator, not model): with f0 = 1 kHz, B = 4 kHz the estimate is biased and
    the bias does not shrink with fs (not a discretization error). Thresholds are EMPIRICAL regression
    guards (observed median 12.70 Hz at fs = 200 kHz, 12.75 Hz at 2 MHz), not analytic bounds. Renamed in 1.3b:
    the old name ('biased_at_low_f0') attributed the bias to f0, which this fixed-B test cannot show."""
    c = wf.example_scaled("sawtooth")
    e1, e2 = _hilbert_error(c, 200e3), _hilbert_error(c, 2e6)
    assert np.median(e1) > 5.0
    assert np.median(e2) == pytest.approx(np.median(e1), rel=0.2)


def test_hilbert_bias_is_not_a_function_of_f0_over_B_alone():
    """Reviews 1.2 F1 / 1.3 R1. At FIXED B = 4 kHz, T_c = 10 ms, T_idle = 2.25 ms, fs = 200 kHz the median bias
    falls monotonically as f0 grows (observed 12.7, 0.11, 0.034, 0.010 Hz for f0 = 1, 4, 8, 16 kHz). f0 = B
    is accurate while f0 = 2B (f0 = 1 kHz, B = 0.5 kHz) is biased, so f0/B alone does not decide it. This
    sweep does NOT show dependence on absolute f0 (f0/B, f0*T_c, f0*T_idle all change together; see the
    scaling test below). Review 1.3b V1: it is also CONFOUNDED by frac(Phi_rep): 0.25 at f0 = 1 kHz, 0 (integer)
    at 4, 8, 16 kHz, so the monotone fall is a property of these points only (f0 = 4.2 kHz gives 5.05 Hz).
    The f0/B claim stands as a counterexample; a stronger one is f0/B = 2: 6.52 Hz (1 / 0.5 kHz) vs
    0.034 Hz (8 / 4 kHz). EMPIRICAL thresholds; mechanism UNKNOWN."""
    med = [np.median(_hilbert_error(wf.ChirpConfig(f0=f0, B=4e3, Tc=10e-3, T_idle=2.25e-3), 200e3))
           for f0 in (1e3, 4e3, 8e3, 16e3)]
    assert all(a > b for a, b in zip(med, med[1:]))
    assert med[1] < 0.5                                   # f0 = B: small bias
    low = np.median(_hilbert_error(wf.ChirpConfig(f0=1e3, B=0.5e3, Tc=10e-3, T_idle=2.25e-3), 200e3))
    assert low > 2.0                                      # f0 = 2B here biased (Phi_rep = 14.75 cycles, frac 0.75)


@pytest.mark.parametrize("a", [2, 4])
def test_hilbert_bias_over_f0_is_invariant_under_time_frequency_scaling(a):
    """Review 1.3 R1. ANALYTIC (dimensional): scaling (f0, B, fs) by a and (T_c, T_idle, guard) by 1/a leaves
    every sample x[k] = cos(phi(k/fs)) unchanged, so the Hilbert estimate in Hz scales by a and bias/f0 is
    invariant. Hence the bias cannot be a function of absolute f0 alone (at f0 = 4 kHz it is 50.8 Hz here
    vs 0.11 Hz in the f0 sweep). Tolerance rel 1e-6: only float rounding of the phase arguments differs.
    Measured: bias/f0 = 0.012700893160349324 for a = 1, 2, 4 (identical to all printed digits)."""
    ref = np.median(_hilbert_error(wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3, T_idle=2.25e-3), 200e3))
    c = wf.ChirpConfig(f0=a * 1e3, B=a * 4e3, Tc=10e-3 / a, T_idle=2.25e-3 / a)
    m = np.median(_hilbert_error(c, a * 200e3, guard_s=0.5e-3 / a))
    assert m / (a * 1e3) == pytest.approx(ref / 1e3, rel=1e-6)


def test_hilbert_bias_depends_on_B_at_fixed_f0_and_frac_phi_rep():
    """Review 1.3 R1, renamed in 1.3b (V1; was ..._grows_with_B_at_fixed_f0). At FIXED f0 = 1 kHz, T_c = 10 ms
    (sawtooth T_idle = 2.25 ms), fs = 200 kHz, B matters. Observed sawtooth 5.64 / 12.7 / 33.9 Hz (B = 1, 4, 16 kHz;
    frac(Phi_rep) = 0.25 at all three); triangle (no jumps) 0.104 / 0.638 / 4.65 / 12.8 Hz (B = 0.5, 2, 8, 16 kHz;
    Phi_rep integer at all four). The monotone growth holds AT THESE POINTS ONLY: off-grid it is not monotone
    (triangle B = 354 Hz: 1.01 Hz > 0.104 Hz at 500 Hz). EMPIRICAL thresholds (monotone; x2 for the sawtooth)."""
    saw = [np.median(_hilbert_error(wf.ChirpConfig(f0=1e3, B=B, Tc=10e-3, T_idle=2.25e-3), 200e3))
           for B in (1e3, 4e3, 16e3)]
    assert saw[0] < saw[1] < saw[2] and saw[2] > 2 * saw[0]
    tri = [np.median(_hilbert_error(wf.ChirpConfig(f0=1e3, B=B, Tc=10e-3, waveform="triangle"), 200e3))
           for B in (0.5e3, 2e3, 8e3, 16e3)]
    assert all(x < y for x, y in zip(tri, tri[1:]))


# --- T6: sampling guard ------------------------------------------------------------------
def test_hilbert_bias_is_controlled_by_frac_phi_rep():
    """Review 1.3b V1 (knife-edge test). Question: is the accurate f0 = 20 kHz configuration robust? Only T_idle
    is changed: 2.25 ms (Phi_rep = 265 cycles, integer) -> +5 us (265.1) -> +50 us (266, integer again).
    Expected: no analytic prediction (cancellation mechanism NOT derived). Measured: median 0.006677 / 3.149 /
    0.0066 Hz (ratio ~470).
    Proves: frac(Phi_rep) is a strong control variable of the ESTIMATOR bias (the model f(t) is not in question).
    Does NOT prove (review 1.3c C1, corrected in 1.3d): that the ratio is due to frac(Phi_rep) alone. In this
    3-repetition record it combines the ideal-waveform leakage (~160x between nu = 0 and nu = 0.1, infinite-record
    oracle) and a record-wrap term (~2.6x, since 3 * 0.1 is not an integer). Nor that integer Phi_rep is the only
    low-bias case (nu = 1/2 is also small with a periodic record), nor that frac(Phi_rep) is the only variable
    (f0 = 1 kHz with integer Phi_rep: 1.422 Hz). EMPIRICAL thresholds (ratio > 100; integer cases < 0.05 Hz)."""
    def med(Ti):
        return np.median(_hilbert_error(wf.ChirpConfig(f0=20e3, B=4e3, Tc=10e-3, T_idle=Ti), 200e3))
    base, off, back = med(2.25e-3), med(2.255e-3), med(2.30e-3)
    assert base < 0.05 and back < 0.05
    assert off > 100 * base


def test_tx_signal_refuses_aliased_sampling():
    c = scaled()
    t = wf.time_axis(c.T_rep, 8e3)
    with pytest.raises(ValueError):
        wf.tx_signal(t, c, fs=8e3)            # 8 kHz < 2 * 5 kHz
    wf.tx_signal(t, c, fs=8e3, strict=False)  # allowed for demonstrations
    with pytest.raises(ValueError):           # review 1.2 F11: fs = 2 f_max exactly is not enough
        wf.tx_signal(t, c, fs=2 * c.f_max)


# --- T7: spectrum occupies [f0, f0+B] ----------------------------------------------------
def test_single_chirp_energy_inside_swept_band():
    c = wf.ChirpConfig(f0=1e3, B=4e3, Tc=10e-3)    # BT = 40
    fs = 100e3
    t = wf.time_axis(c.Tc, fs)
    x = wf.tx_signal(t, c, fs=fs)
    X = np.abs(np.fft.rfft(x, 16 * len(x))) ** 2
    f = np.fft.rfftfreq(16 * len(x), 1 / fs)
    inside = (f >= c.f0) & (f <= c.f0 + c.B)
    assert X[inside].sum() / X.sum() > 0.9   # EMPIRICAL guard (measured 0.968); Fresnel ripple leaks outside for BT = 40
    # Review 1.2 F7: an under-swept chirp would also pass the line above. For large BT the energy of an
    # LFM is spread ~uniformly over [f0, f0+B], so each half band holds ~1/2 (observed 0.486 / 0.482;
    # a half-B chirp gives 0.95 / 0.03). Tolerance +-0.1 is an EMPIRICAL guard covering Fresnel ripple.
    lo = (f >= c.f0) & (f < c.f0 + c.B / 2)
    hi = (f >= c.f0 + c.B / 2) & (f <= c.f0 + c.B)
    assert X[lo].sum() / X.sum() == pytest.approx(0.5, abs=0.1)
    assert X[hi].sum() / X.sum() == pytest.approx(0.5, abs=0.1)


# --- T9: sampled implementation converges to the continuous-time integral ---------------
def test_sampled_phase_converges_to_continuous_time():
    """The closed form is the continuous-time reference. The sampled (trapezoid) phase error is set
    only by the frequency jumps and must shrink LINEARLY with dt (O(dt) per jump): halving dt halves it."""
    c = scaled("sawtooth")
    T = c.T_rep + 1e-3          # exactly one jump inside the record
    errs = []
    for fs in (1e5, 2e5, 4e5, 8e5):
        t = wf.time_axis(T, fs)
        errs.append(np.max(np.abs(wf.phase_analytic(t, c) - wf.phase_numeric(t, wf.inst_frequency(t, c)))))
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    # ANALYTIC: one jump ON a sample -> err = pi*B*dt exactly (since 1.3), so the ratio is exactly 2.000;
    # the +-10 % window is deliberately loose.
    assert np.all(ratios > 1.8) and np.all(ratios < 2.2)


# --- T10: frequency depends on dphi/dt, not on phi --------------------------------------
def test_constant_phase_offset_does_not_change_frequency():
    """A constant phase offset changes phi(t) everywhere but leaves f = (1/2pi) dphi/dt unchanged."""
    c = scaled("triangle")
    t = wf.time_axis(c.T_rep, 1e6)
    f1 = wf.frequency_from_phase(t, wf.phase_analytic(t, c, phi0=0.0))
    f2 = wf.frequency_from_phase(t, wf.phase_analytic(t, c, phi0=1.234))
    assert np.max(np.abs(f1 - f2)) < 1e-6


# --- T11: amplitude ----------------------------------------------------------------------
@pytest.mark.parametrize("A", [0.5, 1.0, 3.0])
def test_amplitude_scales_signal_not_frequency(A):
    """Constant-envelope signal: RMS = A/sqrt(2) over many cycles; A does not alter f(t)."""
    c = wf.ChirpConfig(f0=20e3, B=4e3, Tc=10e-3)
    fs = 400e3
    t = wf.time_axis(c.Tc, fs)
    x = wf.tx_signal(t, c, A=A, fs=fs)
    assert np.sqrt(np.mean(x**2)) == pytest.approx(A / np.sqrt(2), rel=2e-3)   # guard; derived bound 5.3e-4 (1.7 F9b)
    assert np.max(np.abs(x)) <= A + 1e-12
    # Review 1.2 F14: frequency estimated from the signal does not depend on A (Hilbert is linear,
    # so the estimates agree to round-off; valid regime f0 = 20 kHz >> spread).
    f_ref = wf.inst_frequency_hilbert(wf.tx_signal(t, c, A=1.0, fs=fs), fs)
    f_A = wf.inst_frequency_hilbert(x, fs)
    assert np.max(np.abs(f_A - f_ref)) < 1e-6


# --- T8: triangle structure --------------------------------------------------------------
def test_triangle_slopes_and_continuity():
    c = scaled("triangle")
    fs = 1e6
    t = wf.time_axis(c.T_rep, fs)
    f = wf.inst_frequency(t, c)
    df = np.diff(f) * fs
    up, down = t[:-1] < c.Tc - 2 / fs, t[:-1] > c.Tc + 2 / fs
    assert np.allclose(df[up], c.slope, rtol=1e-6)
    assert np.allclose(df[down], -c.slope, rtol=1e-6)
    assert np.max(np.abs(np.diff(f))) <= c.slope / fs * (1 + 1e-6)   # no frequency jump
