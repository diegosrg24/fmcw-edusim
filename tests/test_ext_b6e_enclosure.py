"""PB6e, VAL678 gap 14: FINE-GRID continuous-time enclosure of the declared (certified) output-error bound AT THE STAGE 7 INSTANTS for the
moving-target sawtooth / triangle and the stepped-frequency (SFCW, stationary and moving) records. SYNTHETIC (scaled scene of
tests/test_stage6_if_motion.py: c = 1000 m/s, audio-range carrier). No module is edited.

CLAIM UNDER TEST (module): stage7.simulate(cfg6, fs, n, t0, adc, ...) carries x_v = the Stage 6 propagated output (6.2b method P) at the instants
t_k = t0 + k / fs, and Stage 6 declares a per-sample certified bound output_error_bound_v with |x_v - y_true| <= bound at every unmasked instant,
y_true the continuous-time response of the 6.1 filter to the continuous-time Stage 5 difference signal. The ADC adds <= Delta / 2.

INDEPENDENT ORACLE (nothing from fmcwsim.stage7 / if_motion / if_chain enters the reference):
  * Stage 5 (accepted) re-simulated on the grid Delta / 8 (the coarse instants are an exact sub-grid, asserted) from the SAME Stage5Config,
  * scipy.signal.lsim (first-order hold) on scipy's own zpk2tf realization of the analog Butterworth design (scipy.signal.butter),
  * the reference error of that FOH, DERIVED here as in tests/test_stage6_if_motion.py (i):
        (1) fine cells that contain no frequency-law jump (L / E instants of the LO / echo): ||h||_1 h^2 K_t / 8 with K_t = a (w_b^2 + Omega' + 2 r w_b + r2),
            w_b the |f_b| ceiling, Omega' the beat chirp rate (swept waveforms only: 2 pi S (1 + kappa^2); 0 for SFCW, whose beat inside a dwell is the pure
            Doppler tone), r, r2 the 1/R and 1/R^2 envelope rates, a >= sup |envelope| (fine max (1 + r h) + e_in);
        (2) fine cells that meet a jump interval [min(L, E), max(L, E)]: the residue cell-kernel sum 2 a int_cell sum_j |r_j| e^(sigma_j (t - s)) ds;
        (3) the Stage 5 fine-sample error (||h||_1 + |D|) e_in;
    ||h||_1 and the kernel are from scipy.signal.residue / impulse of the design built here. The derived curvature K_t is itself CHECKED against the
    fine second differences of the Stage 5 samples on every jump-free triplet (a necessary check of the derivation, asserted).

OUTCOME RECORDED (not assumed): the ratio declared-bound / observed-deviation is printed by the test (-s) and asserted only where it is DERIVED:
the enclosure (bound + reference error) must hold at every unmasked instant, and a deliberately perturbed oracle (negative control: 1 % amplitude
error of the reference) MUST violate it, so the check is able to fail. Tolerances: DERIVED allowances above plus ROUND_REL (EMPIRICAL floating-point
allowance relative to the input scale, the same 1e-9 as the Stage 6 test).

LIMIT OF THE DERIVED-REFERENCE TEST (review finding F1, recorded): test_stage7_samples_are_stage6_output_and_enclosed_by_the_declared_bound_on_the_fine_grid
tests the PLUMBING and the reference oracle (its room is bound + DERIVED reference error + allowance); for the SFCW scenes the derived reference error alone
exceeds the declared bound at many instants, and the 1e-9 swing allowance (4e-7 V) is larger than the median bound, so that test CANNOT discriminate a wrong
bound there (it passed with the bound scaled to 0 for sfcw_stat and sfcw_mov). The claim 'the declared bound encloses the deviation' is therefore carried by
test_declared_bound_encloses_the_deviation_directly_on_a_converged_reference below: NO reference-error term and NO swing allowance, only a floating-point
rounding allowance of 64 eps max|y|, on references of Delta/16 and Delta/32 (the Delta/8 grid of the first test is not used for this claim), with bound-mutant
self-tests (bound x0.3, bound x0, gap term removed) that must fail.
"""
import math

import numpy as np
import pytest
from scipy import signal

import test_stage6_if_motion as M
from fmcwsim import adc
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as FLT
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import waveform as wf

FINE = M.FINE
# scene table: name -> (kind for the L/E helper, waveform factory, R, v, n, dt, delay model)
SCENES = {
    "tri_mov": ("triangle", lambda: wf.make_waveform(wf.example_scaled("triangle")), 0.8, 1.0, 3000, M.DT, "exact"),
    "saw_mov": ("sawtooth", lambda: wf.make_waveform(wf.example_scaled("sawtooth")), 0.8, 0.3, 3000, M.DT, "exact"),
    "tri_first_order": ("triangle", lambda: wf.make_waveform(wf.example_scaled("triangle")), 0.8, 1.0, 3000, M.DT, "first_order"),
    "sfcw_stat": ("sfcw", lambda: wf.example_sfcw_scaled(T_step=M.T_STEP), 0.3, 0.0, 1700, M.DT_SF, "exact"),
    "sfcw_mov": ("sfcw", lambda: wf.example_sfcw_scaled(T_step=M.T_STEP), 0.3, 0.5, 1700, M.DT_SF, "exact"),
}
F_SFCW_MAX = 1.0e3 + 500.0 * 7          # scaled SFCW numbers re-stated: f0 = 1 kHz, df = 500 Hz, N = 8 steps (test_stage6_if_motion.f_wave)
ROUND_REL = M.ROUND_REL
ORDER, FC = 4, 1500.0
ADC = adc.ADCConfig(16, 100.0)                 # +-100 V: the scaled scenes' unmasked output reaches ~7.4 V (swept) and ~65 V (SFCW dwell level A cos(phase), A = 65 V); no saturation, asserted below


def _cfg5(w, R, v, model, tau_lo=M.TAU_LO):
    c3 = s3.Stage3Config(w, M.TXC, M.ANT, 0.3, (s3.TargetSpec(R, v),), c=M.C_S, delay_model=model)
    c4 = s4.Stage4Config(stage3=c3, antenna=M.ANT_SA, chain=M.EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, M.MULT, None, md.DelayConfig(M.TAU_RX, tau_lo), ml.LeakageConfig())


_CACHE = {}


def run_scene(name):
    """Stage 7 simulation (coarse instants) and the fine-grid Stage 5 reference signal, cached per scene."""
    if name in _CACHE:
        return _CACHE[name]
    kind, mk, R, v, n, dt, model = SCENES[name]
    w = mk()
    c5 = _cfg5(w, R, v, model)
    chain = CAS.IFChain(lpf=FLT.design("butterworth", ORDER, FC))
    cfg6 = S6.Stage6Config(chain=chain, stage5=c5, output_tolerance_v=1.0e3)
    r7 = S7.simulate(cfg6, 1.0 / dt, n, M.T0, ADC,  masked_policy="flag", declared_fb_max_hz=900.0)
    tf = M.T0 + (dt / FINE) * np.arange(FINE * (n - 1) + 1)
    rf = s5.simulate(c5, tf)
    _CACHE[name] = (r7, rf, tf)
    return _CACHE[name]


def _tgt(R, v, model):
    return M.tgt(R, v, model)


def oracle_reference(name, ref_filter_fc=FC):
    """(y_ref at the coarse instants, reference error array (coarse instants), K_t diagnostics) from the independent derivation above."""
    kind, mk, R, v, n, dt, model = SCENES[name]
    r7, rf, tf = run_scene(name)
    t = M.T0 + dt * np.arange(n)
    assert np.array_equal(tf[::FINE], M.T0 + dt * np.arange(n))                         # exact binary sub-grid
    uf = np.asarray(rf.difference_v, dtype=float)
    assert bool(np.all(np.isfinite(uf))) and not bool(np.any(rf.uncertain)) and bool(np.all(rf.domain_defined_all))
    o = M.sp(ORDER, FC)                                                                 # scipy.signal.butter / residue / zpk2tf of the TRUE design
    envf = np.asarray(rf.signal.targets.target_difference_envelope_v)[0]
    e_in = float(np.nanmax(np.asarray(rf.difference_error_bound_v)))
    hf = dt / FINE
    kap, q = _tgt(R, v, model)
    sfcw = kind == "sfcw"
    f_max = F_SFCW_MAX if sfcw else M.F0 + M.BW
    Rdot = M.C_S * v / (M.C_S + v)
    R_min = M.C_S * (R + v * (float(t[0]) - M.TAU_RX - 0.05)) / (M.C_S + v)
    ra, raa = 2.0 * abs(Rdot) / R_min, 6.0 * Rdot ** 2 / R_min ** 2
    taus = np.array([(x - (kap * (x - M.TAU_RX) - q)) for x in (float(t[0]) - 0.05, float(t[-1]) + 0.05)])
    Dmax = float(np.max(np.abs(taus - M.TAU_LO)))
    if sfcw:
        wb = 2.0 * math.pi * abs(1.0 - kap) * f_max                                   # Doppler tone only inside a dwell
        omega_dot = 0.0
    else:
        wb = 2.0 * math.pi * (M.S_CH * Dmax + abs(1.0 - kap) * f_max)
        omega_dot = 2.0 * math.pi * M.S_CH * (1.0 + kap * kap)
    a_sup = float(np.max(np.abs(envf))) * (1.0 + ra * hf) + e_in
    K_t = a_sup * (wb * wb + omega_dot + 2.0 * ra * wb + raa)
    L1 = M.l1_sp(o)
    Lf, Ef = M.L_E_instants(kind, R, v, tf, model)
    if kind in ("sawtooth", "sfcw"):
        Jf = M.cells_meeting(tf, [(min(a, z), max(a, z)) for a, z in zip(Lf, Ef)])
        intervals = [(min(a, z), max(a, z)) for a, z in zip(Lf, Ef)]
    else:
        Jf = M.cells_meeting(tf, [(x, x) for x in np.concatenate([Lf, Ef])])
        intervals = None
    Bf = M.cell_kernel_bound(o, tf, Jf, np.full(tf.shape[0] - 1, a_sup))[::FINE]
    ref_err = L1 * hf * hf / 8.0 * K_t + Bf + (L1 + abs(o.D)) * e_in
    # the reference filter may be deliberately mis-designed (negative control only)
    b, a = signal.butter(ORDER, 2.0 * math.pi * ref_filter_fc, analog=True)
    _, y, _ = signal.lsim((b, a), U=uf, T=tf - tf[0], interp=True)
    yref = np.asarray(y, dtype=float)[::FINE]
    return dict(yref=yref, ref_err=ref_err, a_sup=a_sup, K_t=K_t, e_in=e_in, hf=hf, tf=tf, uf=uf, Lf=Lf, Ef=Ef, Jf=Jf, intervals=intervals, L1=L1)


@pytest.mark.parametrize("name", list(SCENES))
def test_stage7_samples_are_stage6_output_and_enclosed_by_the_declared_bound_on_the_fine_grid(name, capsys):
    kind, mk, R, v, n, dt, model = SCENES[name]
    r7, rf, tf = run_scene(name)
    d = oracle_reference(name)
    r6 = r7.stage6
    ch = r7.channel("real")
    y = np.asarray(r6.output_v, dtype=float)
    ob = np.asarray(r6.deterministic.filtered.output_error_bound_v, dtype=float)
    masked = np.asarray(r6.deterministic.masked, dtype=bool)
    ok = np.isfinite(y)
    assert np.array_equal(ok, ~masked) and ok.sum() > 0.5 * n
    # Stage 7 plumbing at the instants: samples bit for bit, validity, ADC levels within the exact half-step of the samples
    assert np.array_equal(ch.x_v, y, equal_nan=True) and np.array_equal(ch.valid, ok)
    assert ch.n_saturated == 0
    half_lsb = ch.adc_config.step_v / 2 * (1 + 1e-12)
    assert np.max(np.abs(ch.level_v[ok] - y[ok])) <= half_lsb
    allow = ROUND_REL * d["a_sup"] * (1.0 + d["L1"])
    # (1) DERIVED enclosure of x_v by (certified bound + reference error)
    err = np.abs(y - d["yref"])[ok]
    room = (ob + d["ref_err"])[ok] + allow
    assert np.all(err <= room), float(np.max(err - room))
    # (2) the same at the ADC LEVELS (Stage 7 output): + Delta / 2
    errl = np.abs(ch.level_v - d["yref"])[ok]
    assert np.all(errl <= room + half_lsb)
    # (3) K_t is a valid second-derivative ceiling on every jump-free fine triplet (necessary check of the DERIVED curvature)
    tfv, uf, hf = d["tf"], d["uf"], d["hf"]
    m = np.arange(1, tfv.shape[0] - 1)
    inst = np.sort(np.concatenate([d["Lf"], d["Ef"]]))
    free = np.searchsorted(inst, tfv[m + 1], side="right") == np.searchsorted(inst, tfv[m - 1], side="left")
    if d["intervals"] is not None:
        inside = np.zeros(m.shape[0], dtype=bool)
        for a, z in d["intervals"]:
            inside |= (tfv[m - 1] <= z) & (tfv[m + 1] >= a)
        free &= ~inside                                                                 # outside every transition interval: the smooth-input regime
    sel = free
    assert sel.sum() > 1000
    d2 = np.abs(uf[m + 1] - 2.0 * uf[m] + uf[m - 1]) / hf ** 2
    assert np.all(d2[sel] <= d["K_t"] + 4.0 * d["e_in"] / hf ** 2), float(np.max(d2[sel]) / max(d["K_t"], 1e-300))
    # (4) NEGATIVE CONTROLS: the check can fail. (a) reference 1 % too large, (b) the filter cut-off of the reference 5 % too high
    for yp in (d["yref"] * 1.01, oracle_reference(name, ref_filter_fc=FC * 1.05)["yref"]):
        errp = np.abs(y - yp)[ok]
        assert not np.all(errp <= room), "perturbed oracle still passes: the enclosure test is vacuous"
    # (5) recorded numbers (printed with -s; used in GAP_STATUS.md)
    dev = err
    ratio = (ob[ok]) / np.maximum(dev, 1e-300)
    util = dev / room
    inside_fraction = float(np.mean(d["ref_err"][ok] <= 0.25 * ob[ok]))
    settled = ob[ok] < 1.0e-2                                  # instants whose declared bound is below 10 mV: the claim is tested where it is small
    assert settled.sum() > 0.3 * ok.sum()                       # (scene property: at least 30 % of the unmasked instants; observed >= 59 %)
    assert np.all(err[settled] <= room[settled])
    # non-vacuity of the enclosure THERE: the oracle's own error budget (reference error + allowance) is below the declared bound on at least a
    # fifth of the settled instants for the swept scenes, and the observed deviation is a visible fraction of the bound somewhere
    # (the check could not pass with a bound inflated beyond the observed deviation by a large factor everywhere: see the ratios printed below)
    if kind != "sfcw":
        assert float(np.mean((d["ref_err"][ok][settled] + allow) <= 0.25 * ob[ok][settled])) >= 0.2
    with capsys.disabled():
        print(f"\n[PB6e gap14] {name}: unmasked {ok.sum()}/{n}; max|x - y_ref| = {dev.max():.3e} V; bound max = {ob[ok].max():.3e} V, median = {np.median(ob[ok]):.3e} V; "
              f"median bound/dev = {np.median(ratio):.3g}; min bound/dev = {ratio.min():.3g}; max dev/(bound+ref) = {util.max():.3g}; "
              f"ref_err <= bound/4 on {100 * inside_fraction:.1f} % of instants; Delta/2 = {half_lsb:.3e} V; settled (bound < 10 mV): n = {int(settled.sum())}, "
              f"max dev = {dev[settled].max():.3e} V, max bound = {ob[ok][settled].max():.3e} V, max dev/bound = {(dev[settled] / ob[ok][settled]).max():.3g}")


# ====================================================================== DIRECT enclosure on converged references (review finding F1)
EPS = float(np.finfo(float).eps)
ROUNDING_EPS_FACTOR = 64.0            # EMPIRICAL floating-point rounding allowance of the reference: 64 eps max|y_ref| (about 1e-13 V ... 1e-12 V here)
CONV_REL = 1.0e-4                     # EMPIRICAL convergence budget |y_ref(Delta/16) - y_ref(Delta/32)| <= 1e-4 max|y_ref| (observed <= 2.8e-5: SFCW; <= 6e-7: swept)
_FINE_CACHE = {}


def converged_reference(name, fine):
    """y_ref at the coarse instants from Stage 5 re-simulated on the grid Delta / fine (exact binary sub-grid) and scipy's exact first-order-hold lsim of the
    analog Butterworth-4 design in STATE-SPACE form (zpk -> ss, better conditioned than tf). No reference-error term is attached: the reference is judged by its
    convergence (Delta/16 vs Delta/32)."""
    key = (name, fine)
    if key in _FINE_CACHE:
        return _FINE_CACHE[key]
    kind, mk, R, v, n, dt, model = SCENES[name]
    tt = M.T0 + (dt / fine) * np.arange(fine * (n - 1) + 1)
    assert np.array_equal(tt[::fine], M.T0 + dt * np.arange(n))                            # exact binary sub-grid
    rr = s5.simulate(_cfg5(mk(), R, v, model), tt)
    u = np.asarray(rr.difference_v, dtype=float)
    assert bool(np.all(np.isfinite(u))) and not bool(np.any(rr.uncertain)) and bool(np.all(rr.domain_defined_all))
    z, p, k = signal.butter(ORDER, 2.0 * math.pi * FC, analog=True, output="zpk")
    _, yy, _ = signal.lsim(signal.ZerosPolesGain(z, p, k).to_ss(), U=u, T=tt - tt[0], interp=True)
    _FINE_CACHE[key] = np.asarray(yy, dtype=float)[::fine]
    return _FINE_CACHE[key]


@pytest.mark.parametrize("name", list(SCENES))
def test_declared_bound_encloses_the_deviation_directly_on_a_converged_reference(name, capsys):
    """CLAIM (module): |x_v - y_true| <= output_error_bound_v at every unmasked Stage 7 instant. ORACLE: y_ref on Delta/16 and Delta/32 (independent of
    fmcwsim.stage6/7/if_chain; Stage 5 accepted + scipy lsim of scipy's design). ASSERTED WITHOUT any reference-error term or swing allowance:
    dev <= bound + 64 eps max|y_ref|, at every unmasked instant, on BOTH grids. The Delta/16 and Delta/32 references agree to <= 1e-4 max|y| (EMPIRICAL
    convergence statement; the observed margin of the enclosure, dev/bound <= 0.72, is far above it). Self-tests: bound x0.3, bound x0, and the bound
    without its frequency-law-jump gap term MUST be violated, so the test is able to fail on exactly the terms the review found unprotected."""
    r7, rf, tf = run_scene(name)
    f = r7.stage6.deterministic.filtered
    y = np.asarray(r7.stage6.output_v, dtype=float)
    ob = np.asarray(f.output_error_bound_v, dtype=float)
    gap = np.asarray(f.gap_error_bound_v, dtype=float)
    ok = np.isfinite(y)
    assert np.array_equal(ok, ~np.asarray(r7.stage6.deterministic.masked, dtype=bool)) and ok.sum() > 1000
    assert bool(np.all(np.isfinite(ob[ok]))) and bool(np.all(ob[ok] > 0.0)) and bool(np.all(gap[ok] >= 0.0))
    y16, y32 = converged_reference(name, 16), converged_reference(name, 32)
    swing = float(np.max(np.abs(y32[ok])))
    assert float(np.max(np.abs((y16 - y32)[ok]))) <= CONV_REL * swing                       # the reference is converged at this level (EMPIRICAL)
    allow = ROUNDING_EPS_FACTOR * EPS * swing
    ratios = {}
    for fine, yr in ((16, y16), (32, y32)):
        dev = np.abs(y - yr)[ok]
        b, g = ob[ok], gap[ok]
        assert np.all(dev <= b + allow), (fine, float(np.max(dev - b)))                     # (1) THE claim, directly
        ratio = float(np.max(dev / b))
        ratios[fine] = ratio
        assert allow < 1.0e-6 * float(np.max(dev))                                          # (2) the allowance is irrelevant: ~1e-12 V against deviations of mV to tens of V
        # (3) SELF-TESTS: the assertion is able to fail
        assert not np.all(dev <= 0.3 * b + allow), "bound x0.3 would pass: test too weak"
        assert not np.all(dev <= 0.0 * b + allow), "bound x0 would pass: test vacuous"
        assert ratio > 0.4, ratio                                                           # bound is within a factor 2.5 of tight somewhere (observed 0.446 to 0.720)
        # (4) every bound term that is present is NECESSARY somewhere: without the gap term the deviation exceeds the remaining bound at some instants
        assert np.any(dev > b - g + allow), "the gap term is not protected by the test (a bound without it would still pass)"
    n_gap = int(np.sum(np.abs(y - y32)[ok] > ob[ok] - gap[ok] + allow))
    with capsys.disabled():
        print(f"\n[PB6e gap14 direct] {name}: max dev/bound = {ratios[16]:.3f} (Delta/16), {ratios[32]:.3f} (Delta/32); 16-vs-32 ref diff = "
              f"{float(np.max(np.abs(y16 - y32)[ok])):.2e} V (swing {swing:.3g} V); instants where the gap term is needed: {n_gap}/{int(ok.sum())}")

