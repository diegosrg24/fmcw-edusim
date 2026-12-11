"""Stage 8.2 - frequency estimation of a single tone in the TIME DOMAIN (fmcwsim/dsp_tone.py). Independent tests. SYNTHETIC.

Estimators: (a) zero crossings with linear interpolation, (b) non-linear least squares (3-parameter LS at a given f + 1-D search
over f, no FFT). Statistical reference: the single-tone frequency Cramer-Rao bound with the VERIFIED definitions

    T = 1/f_s, samples n = 0 ... N-1 at t = n T, T_obs = N T (s); w white Gaussian with KNOWN variance; A, phi, f unknown;
    real:    x[n] = A cos(2 pi f n T + phi) + w[n],   w real, variance sigma^2:         CRB_f ~ 24 sigma^2   / ((2 pi)^2 A^2 T^2 N (N^2 - 1))
    complex: z[n] = A exp(j(2 pi f n T + phi)) + w[n], w circular, E|w|^2 = sigma_c^2:   CRB_f = 6 sigma_c^2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1))  (exact)

ORACLES (independent of the code under test): the exact numerical Fisher information matrix of (A, phi, omega) with omega in rad per
SAMPLE (the module parametrizes f in Hz), inverted with np.linalg.solve (the module uses np.linalg.inv) and converted by
var(f) = var(omega) (f_s / 2 pi)^2; an exact RATIONAL (fractions.Fraction) inverse for the complex information matrix; the exact
secant formula of a sine for the interpolation error; the Stage 5 analytic beat; an independent phase-unwrap fit for the sign.

Monte Carlo tolerances: for M independent (nearly Gaussian) estimates the sample variance s^2 has standard error
s^2 sqrt(2 / (M - 1)) (DERIVED, Gaussian), so the ratio s^2 / CRB is tested within 4 standard errors of 1; the bias within 4 standard
errors std / sqrt(M). SNR is chosen far above the NLS threshold (N * SNR_line = 400, 26 dB) so that the second-order excess of the
variance over the CRB (~ 1 / (N SNR)) is below 1 % (EMPIRICAL, see the SNR scan in NOTES). Seeds are fixed (deterministic tests).
"""
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy import optimize

from fmcwsim import adc
from fmcwsim import adc_noise as AN
from fmcwsim import antenna as an
from fmcwsim import dsp_record as R
from fmcwsim import dsp_tone as T
from fmcwsim import if_cascade as CAS
from fmcwsim import if_filter as F
from fmcwsim import if_noise_paths as NP
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import receiver as rx
from fmcwsim import rx_chain as rc
from fmcwsim import stage3 as s3
from fmcwsim import stage4 as s4
from fmcwsim import stage5 as s5
from fmcwsim import stage6 as S6
from fmcwsim import stage7 as S7
from fmcwsim import transmitter as tx
from fmcwsim import waveform as wf

EPS = float(np.finfo(float).eps)
SQRT_EPS = math.sqrt(EPS)


def rec_real(x, fs=1000.0, t0=0.0):
    return R.from_arrays(np.asarray(x, dtype=float), fs, t0)


def rec_cplx(z, fs=1000.0, t0=0.0):
    return R.from_arrays(np.asarray(z, dtype=complex), fs, t0)


def decl(v):
    return T.effective_noise_variance(R.from_arrays(np.ones(4), 1.0), declared_total_variance_v2=v)


# ============================================================================================== independent CRB oracles
def crb_numeric(kind, f, fs, n, a, var, phi, dc=False):
    """Exact Fisher inverse, parametrized in omega (rad per sample). Real: I = sum g g^T / sigma^2 with g = (cos psi, -A sin psi,
    -A n sin psi[, 1]); complex: Re sum d^H d / (sigma_c^2 / 2) with d = (e^{j psi}, j A e^{j psi}, j A n e^{j psi}).
    Returns var(f_hat) in Hz^2 = var(omega) (fs / 2 pi)^2 solving I x = e_omega."""
    k = np.arange(n, dtype=float)
    psi = 2.0 * math.pi * f / fs * k + phi
    if kind == "real":
        g = [np.cos(psi), -a * np.sin(psi), -a * k * np.sin(psi)] + ([np.ones(n)] if dc else [])
        info = np.array(g) @ np.array(g).T / var
    else:
        e = np.exp(1j * psi)
        d = np.array([e, 1j * a * e, 1j * a * k * e])
        info = np.real(d @ d.conj().T) / (var / 2.0)
    rhs = np.zeros(info.shape[0])
    rhs[2] = 1.0
    v_omega = np.linalg.solve(info, rhs)[2]
    return float(v_omega * (fs / (2.0 * math.pi)) ** 2)


def crb_noncircular(f, fs, n, a, v_i, v_q, phi=0.0):
    """Fisher inverse of the complex tone with INDEPENDENT real / imaginary noise of variances v_i, v_q (each component carries
    its own information g g^T / v). Independent of the code under test (finding C3 oracle). Hz^2."""
    k = np.arange(n, dtype=float)
    psi = 2.0 * math.pi * f / fs * k + phi
    e = np.exp(1j * psi)
    d = np.array([e, 1j * a * e, 1j * a * k * e])
    info = np.real(d) @ np.real(d).T / v_i + np.imag(d) @ np.imag(d).T / v_q
    rhs = np.zeros(3)
    rhs[2] = 1.0
    return float(np.linalg.solve(info, rhs)[2] * (fs / (2.0 * math.pi)) ** 2)


def test_circularity_tolerance_is_justified_by_the_noncircular_fisher_bound():
    """Finding C3. Circular value (v_i = v_q): crb_numeric. The true non-circular bound is ~ (1 - a^2) of it, a = (vI - vQ)/(vI + vQ):
    inside CIRCULARITY_TOL the circular value is within 1 % of the true bound (here 0.5 % allowed by DERIVED a^2 = 0.0025 plus
    the second-order remainder), at (1:4) it is NOT (>1.5 x), which is why NOT_EVALUATED is returned."""
    n, fs, a, f = 128, 1000.0, 1.0, 0.2713 * 1000.0
    for v_i, v_q in ((1.0, 1.0), (1.1, 1.0), (1.0, 4.0), (1.0, 9.0), (4.0, 1.0)):
        tot = v_i + v_q
        circ = crb_numeric("complex", f, fs, n, a, tot, 0.0)
        true = crb_noncircular(f, fs, n, a, v_i, v_q)
        asym = abs(v_i - v_q) / tot
        assert circ >= true * (1.0 - 1e-12)                                       # the circular value never under-reads the true bound
        if asym <= T.CIRCULARITY_TOL + 1e-12 or v_i == v_q:
            assert abs(1.0 - true / circ) <= 0.005
        elif asym >= 0.5:
            assert circ / true > 1.5
    assert crb_noncircular(f, fs, n, a, 1.0, 1.0) == pytest.approx(crb_numeric("complex", f, fs, n, a, 2.0, 0.0), rel=1e-9)


def crb_complex_rational(n, a2, sc2, fs):
    """EXACT rational oracle: complex information matrix of (A, phi, omega) (Fractions; A^2 = a2, sigma_c^2 = sc2), var(omega)
    from the exact inverse of the (phi, omega) block (A decouples), then var(f) = var(omega) fs^2 / (4 pi^2); returned as
    (rational factor of var(omega)) so that the caller multiplies by (fs / 2 pi)^2."""
    s0, s1, s2 = Fraction(n), Fraction(n * (n - 1), 2), Fraction((n - 1) * n * (2 * n - 1), 6)
    c = Fraction(2) / sc2
    m = [[c * a2 * s0, c * a2 * s1], [c * a2 * s1, c * a2 * s2]]          # (phi, omega) block of the information
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return m[0][0] / det                                                    # [I^-1]_{omega omega}


# ================================================================================================= CRB: closed forms
@pytest.mark.parametrize("n", [3, 8, 64, 1000])
def test_complex_crb_is_exact_against_rational_inverse(n):
    a, sc2, fs = 2.0, 0.25, 800.0
    ref_omega = crb_complex_rational(n, Fraction(a) ** 2, Fraction(sc2), fs)
    ref = float(ref_omega) * (fs / (2.0 * math.pi)) ** 2
    got = T.crb_frequency_complex(a, sc2, fs, n)
    assert got == pytest.approx(ref, rel=8 * EPS, abs=0.0)       # a few float operations: 8 eps
    # the closed form quoted in the module docstring: 6 sc2 / ((2 pi)^2 A^2 T^2 N (N^2 - 1))
    T_s = 1.0 / fs
    assert got == pytest.approx(6.0 * sc2 / ((2.0 * math.pi) ** 2 * a * a * T_s * T_s * n * (n * n - 1.0)), rel=8 * EPS)
    # exact numeric Fisher inverse of the module and of the oracle agree with the closed form (any f, phi)
    for f, phi in [(0.0, 0.0), (123.4, 1.1), (-300.0, 2.5)]:
        assert crb_numeric("complex", f, fs, n, a, sc2, phi) == pytest.approx(ref, rel=1e-9)
        assert T.crb_frequency_exact("complex", a, sc2, fs, n, f, phi) == pytest.approx(ref, rel=1e-9)


def test_real_crb_is_four_times_the_complex_one_asymptotically_and_exact_matches_oracle():
    """real closed form = 4 x complex closed form with sigma_c^2 -> sigma^2 (24 vs 6); against the exact Fisher inverse:
    the module's exact value equals the oracle (different parametrization / solver) to 1e-9."""
    a, s2, fs = 1.5, 0.04, 1000.0
    for n in (16, 64, 256):
        assert T.crb_frequency_real_closed(a, s2, fs, n) == 4.0 * T.crb_frequency_complex(a, s2, fs, n)
        for fb in (3.0, 5.5, 12.25):                                 # f T_obs in bins
            if fb >= n / 4.0:
                continue
            f = fb * fs / n
            for phi in (0.0, 0.7, 2.0):
                assert T.crb_frequency_exact("real", a, s2, fs, n, f, phi) == pytest.approx(crb_numeric("real", f, fs, n, a, s2, phi), rel=1e-9)
                assert T.crb_frequency_exact("real", a, s2, fs, n, fs / 2 - f, phi) == pytest.approx(crb_numeric("real", fs / 2 - f, fs, n, a, s2, phi), rel=1e-9)
    # the DC-fitted real model has a LARGER bound (a fourth unknown cannot reduce it)
    f, n = 0.2137 * fs, 64
    assert crb_numeric("real", f, fs, n, a, s2, 0.4, dc=True) >= crb_numeric("real", f, fs, n, a, s2, 0.4) * (1 - 1e-12)
    assert T.crb_frequency_exact("real", a, s2, fs, n, f, 0.4, fit_dc=True) == pytest.approx(crb_numeric("real", f, fs, n, a, s2, 0.4, dc=True), rel=1e-9)


@pytest.mark.parametrize("n", [16, 32, 64, 256, 1024])
def test_real_closed_form_validity_range_against_the_exact_fisher_inverse(n):
    """The asymptotic real formula is accurate far from the edges and not near them. Relative deviation dev(m) with m = f T_obs bins
    from the nearest edge, maximum over four phases of the oracle: dev ~ 0.24 / m^2 (EMPIRICAL fit, N = 16 ... 1024). Asserted
    (with 50 % margin, EMPIRICAL): dev <= 0.36 / m^2 for m >= 2 and the quoted limits: 29 % at 1 bin, < 1 % for N >= 256 and
    f / f_s in [0.1, 0.4]; MIRROR symmetry about f_s / 2."""
    fs, a, s2 = 1.0, 1.0, 1.0
    closed = T.crb_frequency_real_closed(a, s2, fs, n)
    for m in (1.0, 2.0, 3.0, 5.0, 8.0, 12.0):
        f = m / n
        if m > n / 8.0:                       # keep the OTHER edge at least 3 m bins away so that m is the only relevant distance
            continue
        devs = [abs(crb_numeric("real", f, fs, n, a, s2, p) / closed - 1.0) for p in (0.0, 0.3, 1.0, 2.0)]
        devs_hi = [abs(crb_numeric("real", 0.5 - f, fs, n, a, s2, p) / closed - 1.0) for p in (0.0, 0.3, 1.0, 2.0)]
        if m >= 2.0:
            assert max(devs) <= 0.36 / m ** 2 and max(devs_hi) <= 0.36 / m ** 2
        else:
            assert 0.2 <= max(devs) <= 0.4 and 0.2 <= max(devs_hi) <= 0.4          # about 29 % at one bin
    # interior f / f_s in [0.1, 0.4]: deviation <= 5 / N for every phase (EMPIRICAL: 4.8 / N observed worst case, N = 64 ... 1024) and
    # < 1 % for N >= 512 (the task statement "< 1 % for N >= 256" holds only at a favourable phase: 1.6 % worst case at N = 256)
    if n >= 64:
        for fr in (0.1, 0.2, 0.3, 0.4):
            for p in (0.0, 0.5, 1.5, 2.5, 4.0):
                dev = abs(crb_numeric("real", fr, fs, n, a, s2, p) / closed - 1.0)
                assert dev <= 5.0 / n
                if n >= 512:
                    assert dev < 0.01


# =================================================================================== CRB: noise variance & NOT_EVALUATED
def test_effective_noise_variance_declared_and_refused():
    r = rec_real(np.cos(np.arange(16.0)))
    nv = T.effective_noise_variance(r, declared_total_variance_v2=0.01)
    assert nv.status == "EVALUATED" and nv.variance_v2 == 0.01 and "declared" in nv.source
    nv0 = T.effective_noise_variance(r)
    assert nv0.status == "NOT_EVALUATED" and "7.3" in nv0.reason and math.isnan(nv0.variance_v2)
    for bad in (0.0, -1.0, math.nan, math.inf, True):
        with pytest.raises(R.Stage8Refusal) as e:
            T.effective_noise_variance(r, declared_total_variance_v2=bad)
        assert e.value.parameter == "declared_total_variance_v2"


def _adc_record(alpha, kind="real", sigma_pair=None):
    cfg = adc.ADCConfig(8, 8.0)
    d = cfg.step_v
    x = 5.0 * np.cos(2 * math.pi * 7.31 * np.arange(64) / 64 + 0.3)
    if kind == "real":
        return R.from_adc_output(adc.quantize(x, cfg), 1000.0, analog_noise_sigma_v=d / alpha), d
    y = 5.0 * np.sin(2 * math.pi * 7.31 * np.arange(64) / 64 + 0.3)
    return R.from_adc_output((adc.quantize(x, cfg), adc.quantize(y, cfg)), 1000.0, analog_noise_sigma_v=sigma_pair), d


def test_effective_noise_variance_only_when_7_3_valid():
    """sigma^2 + Delta^2/12 per channel ONLY under VALID; I/Q: sum over the two channels. OUT_OF_VALIDITY / NOT_EVALUATED -> NOT_EVALUATED."""
    rec, d = _adc_record(2.0)
    nv = T.effective_noise_variance(rec)
    s = d / 2.0
    assert nv.status == "EVALUATED" and nv.variance_v2 == s * s + d * d / 12.0                  # exact closed form
    assert nv.variance_v2 != s * s                                                                # discriminating: quantization term present
    rec, d = _adc_record(10.0)                                                                    # sigma = Delta/10 << Delta
    nv = T.effective_noise_variance(rec)
    assert rec.input_status.validity_7_3 == "OUT_OF_VALIDITY" and nv.status == "NOT_EVALUATED" and "OUT_OF_VALIDITY" in nv.reason
    recq, d = _adc_record(None, "iq", sigma_pair=(d, d))                                          # (Delta, Delta): VALID, circular
    assert recq.input_status.validity_7_3 == "VALID"
    nv = T.effective_noise_variance(recq)
    assert nv.status == "EVALUATED" and nv.variance_v2 == pytest.approx(2 * (d * d + d * d / 12), rel=4 * EPS)
    # finding C3: unequal channel variances violate the CIRCULAR-noise hypothesis of the CRB -> NOT_EVALUATED (was EVALUATED
    # for (Delta, 2 Delta), where the circular value is 1.58 x the true non-circular bound)
    recu, _ = _adc_record(None, "iq", sigma_pair=(d, 2 * d))
    assert recu.input_status.validity_7_3 == "VALID"
    nvu = T.effective_noise_variance(recu)
    assert nvu.status == "NOT_EVALUATED" and "non-circular" in nvu.reason and math.isnan(nvu.variance_v2)
    recq2, _ = _adc_record(None, "iq", sigma_pair=(d, d / 10))
    assert T.effective_noise_variance(recq2).status == "NOT_EVALUATED"
    # the tolerance edge: asymmetry a = (vI - vQ)/(vI + vQ) with vc = sigma_c^2 + Delta^2/12; vI / vQ = 1.10 -> a = 0.0476 (inside),
    # 1.12 -> a = 0.0566 (outside CIRCULARITY_TOL = 0.05)
    vq = d * d * (1.0 + 1.0 / 12.0)
    for ratio, status in ((1.10, "EVALUATED"), (1.12, "NOT_EVALUATED")):
        s_i = math.sqrt(ratio * vq - d * d / 12.0)
        rr, _ = _adc_record(None, "iq", sigma_pair=(s_i, d))
        assert T.effective_noise_variance(rr).status == status, ratio
        rr2, _ = _adc_record(None, "iq", sigma_pair=(d, s_i))                                       # symmetric in I <-> Q
        assert T.effective_noise_variance(rr2).status == status, ratio
    rec_na = R.from_adc_output(adc.quantize(np.ones(8) * 0.1, adc.ADCConfig(8, 8.0)), 1000.0)    # sigma unknown
    assert T.effective_noise_variance(rec_na).status == "NOT_EVALUATED"


def test_tone_crb_values_status_and_reasons():
    n, fs, a = 128, 1000.0, 1.0
    rec = rec_real(np.cos(np.arange(n)), fs)
    var = 1e-3
    nv = decl(var)
    f = 0.2137 * fs
    res = T.tone_crb(rec, f, a, nv, phi_rad=0.3)
    assert res.status == "EVALUATED" and res.comparison_status == "EVALUATED"
    assert res.crb_hz2 == pytest.approx(crb_numeric("real", f, fs, n, a, var, 0.3), rel=1e-9)
    assert res.crb_closed_hz2 == T.crb_frequency_real_closed(a, var, fs, n) and res.closed_form_valid
    assert abs(res.closed_form_deviation) < 0.01 and res.crb_std_hz == math.sqrt(res.crb_hz2)
    assert res.snr_line == a * a / (4 * var) and res.n_snr == n * res.snr_line and res.f_bins == pytest.approx(f * n / fs, rel=4 * EPS)
    assert not res.input_certified and res.noise_variance_v2 == var
    # complex record: exact closed form, no edge guard (a complex tone at +-f_s/2 is fine)
    recz = rec_cplx(np.exp(1j * np.arange(n)), fs)
    for fz in (0.0, 0.2137 * fs, -0.4 * fs, 0.5 * fs):
        rz = T.tone_crb(recz, fz, a, nv)
        assert rz.status == "EVALUATED" and rz.crb_hz2 == T.crb_frequency_complex(a, var, fs, n) and rz.closed_form_deviation == 0.0
    # NOT_EVALUATED with named reasons, never an exception
    for fe in (1.5 * fs / n, 2.9 * fs / n, fs / 2 - 1.5 * fs / n, fs / 2 - 2.9 * fs / n):
        r = T.tone_crb(rec, fe, a, nv)
        assert r.status == "NOT_EVALUATED" and "bins" in r.reason and math.isnan(r.crb_hz2) and r.comparison_status == "NOT_EVALUATED"
    assert T.tone_crb(rec, 3.01 * fs / n, a, nv).status == "EVALUATED"                        # just above GUARD_BINS = 3 bins
    assert T.tone_crb(rec, fs / 2 - 3.01 * fs / n, a, nv).status == "EVALUATED"
    assert T.tone_crb(rec, 0.0, a, nv).status == "NOT_EVALUATED" and T.tone_crb(rec, fs / 2, a, nv).status == "NOT_EVALUATED"
    r = T.tone_crb(rec, f, a, T.NoiseVariance("NOT_EVALUATED", math.nan, "7.3", "OUT_OF_VALIDITY"))
    assert r.status == "NOT_EVALUATED" and "OUT_OF_VALIDITY" in r.reason
    # below the NLS threshold the CRB itself is a valid bound but the COMPARISON is NOT_EVALUATED
    low = T.tone_crb(rec, f, a, decl(a * a * n / (4 * (T.NLS_THRESHOLD_NSNR * 0.5))))
    assert low.status == "EVALUATED" and low.comparison_status == "NOT_EVALUATED" and "threshold" in low.comparison_reason
    assert low.n_snr == pytest.approx(T.NLS_THRESHOLD_NSNR * 0.5, rel=1e-12)
    edge = T.tone_crb(rec, f, a, decl(a * a * n / (4 * T.NLS_THRESHOLD_NSNR)))
    assert edge.comparison_status == "EVALUATED" and edge.n_snr == pytest.approx(T.NLS_THRESHOLD_NSNR, rel=1e-12)


@pytest.mark.parametrize("amplitude, noise, rel_tol, parameter", [
    (0.0, "ok", 0.05, "amplitude_v"), (-1.0, "ok", 0.05, "amplitude_v"), (math.nan, "ok", 0.05, "amplitude_v"),
    (1.0, "ok", 0.0, "rel_tol"), (1.0, "ok", 1.0, "rel_tol"), (1.0, "ok", True, "rel_tol"), (1.0, 0.1, 0.05, "noise")])
def test_tone_crb_refusals(amplitude, noise, rel_tol, parameter):
    rec = rec_real(np.cos(np.arange(64)))
    with pytest.raises(R.Stage8Refusal) as e:
        T.tone_crb(rec, 100.0, amplitude, decl(0.01) if noise == "ok" else noise, rel_tol=rel_tol)
    assert e.value.parameter == parameter
    with pytest.raises(R.Stage8Refusal) as e:
        T.tone_crb("not a record", 100.0, 1.0, decl(0.01))
    assert e.value.parameter == "record"


@pytest.mark.parametrize("fn, args, parameter", [
    (T.crb_frequency_complex, (0.0, 1.0, 1000.0, 64), "amplitude_v"), (T.crb_frequency_complex, (1.0, 0.0, 1000.0, 64), "noise_variance_v2"),
    (T.crb_frequency_complex, (1.0, 1.0, -1.0, 64), "fs_hz"), (T.crb_frequency_complex, (1.0, 1.0, 1000.0, 2), "n"),
    (T.crb_frequency_complex, (1.0, 1.0, 1000.0, 64.0), "n"), (T.crb_frequency_real_closed, (1.0, 1.0, 1000.0, True), "n"),
    (T.crb_frequency_exact, ("x", 1.0, 1.0, 1000.0, 64, 100.0), "kind"), (T.crb_frequency_exact, ("real", 1.0, 1.0, 1000.0, 64, 0.0), "f_hz"),
    (T.crb_frequency_exact, ("real", 1.0, 1.0, 1000.0, 64, 500.0), "f_hz"), (T.crb_frequency_exact, ("real", 1.0, 1.0, 1000.0, 64, math.nan), "f_hz")])
def test_crb_function_refusals(fn, args, parameter):
    with pytest.raises(R.Stage8Refusal) as e:
        fn(*args)
    assert e.value.parameter == parameter


def test_crb_scaling_laws():
    """CRB ~ sigma^2, ~ 1/A^2, ~ 1/(fs^-2) i.e. fs^2 at fixed N, and ~ N^-3 for large N (24 / (N (N^2 - 1)) exact ratios)."""
    base = T.crb_frequency_complex(1.0, 1.0, 1000.0, 100)
    assert T.crb_frequency_complex(1.0, 4.0, 1000.0, 100) == pytest.approx(4.0 * base, rel=8 * EPS)
    assert T.crb_frequency_complex(2.0, 1.0, 1000.0, 100) == pytest.approx(base / 4.0, rel=8 * EPS)
    assert T.crb_frequency_complex(1.0, 1.0, 2000.0, 100) == pytest.approx(4.0 * base, rel=8 * EPS)      # T^-2 = fs^2
    ratio = T.crb_frequency_complex(1.0, 1.0, 1000.0, 200) / base
    assert ratio == pytest.approx((100 * (100 ** 2 - 1)) / (200 * (200 ** 2 - 1)), rel=8 * EPS)           # exact N (N^2 - 1) law
    assert ratio == pytest.approx(1.0 / 8.0, rel=1e-3)                                                       # ~ N^-3


# ======================================================================================== (a) zero-crossing estimator
def sine_secant_sup(theta):
    """Independent oracle: sup over the crossing position a in (0, 1) of the secant-crossing error |u_c| / omega-free (rad) of A sin(u),
    u1 = -a theta, u2 = (1 - a) theta, u_c = (u1 sin u2 - u2 sin u1) / (sin u2 - sin u1); scipy bounded minimization from three starts."""
    def neg(a):
        u1, u2 = -a * theta, (1.0 - a) * theta
        return -abs((u1 * math.sin(u2) - u2 * math.sin(u1)) / (math.sin(u2) - math.sin(u1)))
    best = max(-optimize.minimize_scalar(neg, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}).fun
               for lo, hi in ((1e-9, 0.35), (0.35, 0.65), (0.65, 1 - 1e-9)))
    return best


def test_interpolation_bound_matches_independent_secant_and_leading_order():
    for f_over_fs in (0.01, 0.05, 0.1, 0.2):
        theta = 2.0 * math.pi * f_over_fs
        b = T.interpolation_bias_bound_s(f_over_fs * 1000.0, 1000.0)
        ref = sine_secant_sup(theta) / (2.0 * math.pi * f_over_fs * 1000.0)
        assert b == pytest.approx(ref, rel=1e-6)                                    # linspace grid vs bounded minimization
        # leading order u_c = a (1 - a) (1 - 2 a) theta^3 / 6, max over a of a (1 - a) (1 - 2 a) = 1 / (6 sqrt 3): sup |u_c| = theta^3 / (36 sqrt 3)
        lead = theta ** 3 / (36.0 * math.sqrt(3.0)) / (2.0 * math.pi * f_over_fs * 1000.0)
        assert b == pytest.approx(lead, rel=theta ** 2)                              # leading order: relative correction O(theta^2)
    for bad in (0.0, -1.0, 500.0, 600.0, math.nan):
        with pytest.raises(R.Stage8Refusal) as e:
            T.interpolation_bias_bound_s(bad, 1000.0)
        assert e.value.parameter == "f_hz"


def test_zero_crossing_exact_sample_aligned_sequence():
    """0, 1, 0, -1 repeated: every zero is a sample (exact rational crossing times): f = f_s / 4 EXACTLY (period = 4 samples)."""
    seq = np.tile([0.0, 1.0, 0.0, -1.0], 12)
    for fs in (1000.0, 800.0, 12345.0):
        est = T.zero_crossing_frequency(rec_real(seq, fs))
        assert est.f_hz == pytest.approx(fs / 4.0, rel=8 * EPS) and est.method == "zero_crossing"
        assert est.details["n_periods"] >= 10 and est.details["period_s"] == pytest.approx(4.0 / fs, rel=8 * EPS)
    # with a DC offset: the level must be declared; same-type crossings keep the period (reference = the offset exactly)
    est = T.zero_crossing_frequency(rec_real(seq + 0.25, 1000.0), reference=0.25)
    assert est.f_hz == pytest.approx(250.0, rel=8 * EPS) and est.details["reference_level_v"] == 0.25
    # reference 'zero' with an offset 0.25 < A: same-type crossings are still one whole period apart: exact for a period of
    # a whole number of samples (identical alignment of every same-type crossing); period 4 samples here
    est0 = T.zero_crossing_frequency(rec_real(np.tile([0.25, 1.25, 0.25, -0.75], 12), 1000.0))     # falling crossings at 2.25 + 4 j samples
    assert est0.f_hz == pytest.approx(250.0, rel=8 * EPS)


@pytest.mark.parametrize("f_over_fs", [0.0137, 0.0311, 0.0733, 0.1181])
@pytest.mark.parametrize("phi", [0.0, 0.9, 2.2, -2.9])
def test_zero_crossing_noise_free_sine_error_within_the_derived_bound(f_over_fs, phi):
    """Noise-free x = A sin(2 pi f t + phi): the first / last crossing are the true ones shifted by the secant error, |shift| <=
    sup |u_c| / omega (independent secant formula). With m' crossings (odd) spanning P periods the frequency error is <= 2 sup / (omega
    span) * f, plus float rounding of the time arithmetic: 8 eps f (the instants, the interpolation fraction and the division)."""
    fs = 1000.0
    f = f_over_fs * fs
    n = 700
    k = np.arange(n)
    x = 2.0 * np.sin(2.0 * math.pi * f * k / fs + phi)
    est = T.zero_crossing_frequency(rec_real(x, fs))
    theta, w = 2.0 * math.pi * f_over_fs, 2.0 * math.pi * f
    # independent crossing count: crossings of the continuous sine inside (t_0, t_{n-1}) are at (j pi - phi) / w (a crossing exactly AT
    # the first sample, phi = 0, has no earlier sample to straddle and is not detectable: strict inequality)
    t_end = (n - 1) / fs
    js = [j for j in range(-3, 4000) if 0.0 < (j * math.pi - phi) / w < t_end]
    c = len(js)
    m_used = c if c % 2 == 1 else c - 1
    span = (m_used - 1) * math.pi / w
    bound = 2.0 * (sine_secant_sup(theta) / w) / span * f + 8.0 * EPS * f
    assert est.details["n_crossings_used"] == m_used
    err = abs(est.f_hz - f)
    assert err <= bound
    assert est.details["frequency_error_bound_hz_noise_free"] >= err                   # the module's own stated bound also holds
    assert est.status == "EVALUATED" and est.alias_ambiguity is True and est.alias_period_hz == fs and est.domain.startswith("real")
    assert est.fs_hz == fs and not est.input_certified and est.input_status.source == "arrays"
    assert err < 0.02 * f                                                              # sanity (the bound itself is far tighter)


def test_zero_crossing_error_scales_as_theta_cubed():
    """Interpolation bias ~ theta^3: at fixed record span in periods, doubling f/f_s multiplies the BOUND by 8 (leading order) and the
    measured error stays below each bound. Discriminates a wrong (e.g. nearest-sample) crossing estimator, whose error is O(theta)."""
    bs = [T.interpolation_bias_bound_s(f_over_fs * 1000.0, 1000.0) * f_over_fs * 1000.0 for f_over_fs in (0.02, 0.04)]
    assert bs[1] / bs[0] == pytest.approx(8.0, rel=0.1)
    # nearest-sample crossing would err by up to half a sample per crossing, i.e. ~ 0.5/fs / span * f: orders larger than the bound
    f_over_fs = 0.04
    assert 0.5 / 1000.0 > 100 * T.interpolation_bias_bound_s(f_over_fs * 1000.0, 1000.0)


def test_zero_crossing_on_a_stage7_record_with_a_derived_quantization_bound():
    """Stage 7 unity real record: 860 Hz, f_s = 8600 (period = 10 samples: every same-type crossing has the same alignment, so the
    interpolation error cancels exactly and only the QUANTIZATION of the two samples around each end crossing remains). With
    levels y = x + e, |e| <= Delta/2: frac = y1 / (y1 - y2) has |d frac| <= (Delta/2) / |y2 - y1| (first order, signs opposite) and
    |y2 - y1| = 2 A |cos(.)| sin(theta/2) >= A sin(theta) for a straddling pair, theta = 2 pi f / f_s. End crossings: delta_t <=
    T_s Delta / (2 A sin(theta)) each; f error <= 2 delta_t / span * f; x 1.1 for the second-order terms."""
    fs, n, t0 = 8600.0, 60, 2.5e-3
    rs = _stage7_real(fs, n, t0)
    rec = R.from_stage7(rs)
    est = T.zero_crossing_frequency(rec)
    f_b, d = 860.0, rec.delta_v["real"]
    a = _amp_real()
    theta = 2.0 * math.pi * f_b / fs
    dt = (1.0 / fs) * d / (2.0 * a * math.sin(theta))
    span = est.details["n_periods"] / est.f_hz
    bound = 1.1 * 2.0 * dt / span * f_b
    assert abs(est.f_hz - f_b) <= bound and bound < 0.01 * f_b
    assert abs(est.f_hz - f_b) < 0.01 * f_b and est.details["n_crossings"] >= 11
    assert est.input_status.source == "stage7" and not est.input_certified                    # real route without aaf: Nyquist NOT_EVALUATED
    assert est.warnings and "input_certified = False" in est.warnings[-1]


def test_zero_crossing_suspect_when_noise_makes_spurious_crossings():
    rng = np.random.default_rng(81)
    k = np.arange(2000)
    clean = np.sin(2.0 * math.pi * 0.05 * k)
    est_c = T.zero_crossing_frequency(rec_real(clean))
    assert est_c.status == "EVALUATED" and est_c.details["interval_spread"] <= T.CONSISTENCY_TOL
    noisy = clean + rng.normal(0.0, 0.6, k.size)
    est_n = T.zero_crossing_frequency(rec_real(noisy))
    assert est_n.status == "SUSPECT" and est_n.details["interval_spread"] > T.CONSISTENCY_TOL
    assert any("spurious" in w for w in est_n.warnings)
    assert est_n.details["n_crossings"] > 2 * est_c.details["n_crossings"]                     # the noise multiplied the crossings


def test_zero_crossing_reference_levels_and_refusals():
    k = np.arange(400)
    x = 3.0 + np.sin(2.0 * math.pi * 0.02 * k)                                                 # DC 3 > A: no zero crossings
    with pytest.raises(R.Stage8Refusal) as e:
        T.zero_crossing_frequency(rec_real(x))
    assert e.value.parameter == "record"
    est = T.zero_crossing_frequency(rec_real(x), reference="mean")                              # explicit choice, reported
    assert est.details["reference_level_v"] == pytest.approx(float(np.mean(x)), rel=0, abs=0) and abs(est.f_hz - 20.0) < 0.3
    est = T.zero_crossing_frequency(rec_real(x), reference=3.0)
    assert abs(est.f_hz - 20.0) < 0.3
    for bad in ("median", None, True, math.nan, [1.0]):
        with pytest.raises(R.Stage8Refusal) as e:
            T.zero_crossing_frequency(rec_real(np.sin(0.1 * k)), reference=bad)
        assert e.value.parameter == "reference"
    with pytest.raises(R.Stage8Refusal) as e:
        T.zero_crossing_frequency(rec_cplx(np.exp(0.1j * k)))
    assert e.value.parameter == "record"
    with pytest.raises(R.Stage8Refusal) as e:
        T.zero_crossing_frequency(rec_real(np.sin(0.1 * k)), n_tones=2)
    assert e.value.parameter == "n_tones"
    with pytest.raises(R.Stage8Refusal) as e:
        T.zero_crossing_frequency(np.sin(0.1 * k))
    assert e.value.parameter == "record"
    with pytest.raises(R.Stage8Refusal) as e:                                                   # less than one whole period
        T.zero_crossing_frequency(rec_real(np.sin(2 * math.pi * 0.01 * np.arange(60) + 0.3)))
    assert e.value.parameter == "record"
    # even number of crossings: the last (unpaired) crossing is dropped so that first / last are of one type
    est = T.zero_crossing_frequency(rec_real(np.sin(2 * math.pi * 0.05 * np.arange(130) + 0.3)))
    assert est.details["n_crossings_used"] % 2 == 1 and est.details["n_crossings_used"] <= est.details["n_crossings"]


def test_zero_crossing_near_nyquist_warns_and_alias_is_reported():
    fs = 1000.0
    k = np.arange(400)
    est = T.zero_crossing_frequency(rec_real(np.sin(2 * math.pi * 0.31 * k + 0.1), fs))       # 3.2 samples per period
    assert any("f_s/4" in w for w in est.warnings)
    # a tone at f_s - 100 Hz is indistinguishable from 100 Hz (bit-for-bit the same samples): the estimate is the alias
    xa = np.sin(2 * math.pi * (fs - 100.0) * k / fs + 0.4)
    xb = np.sin(2 * math.pi * 100.0 * k / fs - 0.4)                                            # sin(-x) = -sin(x): sign flip, same crossings
    ea, eb = T.zero_crossing_frequency(rec_real(xa, fs)), T.zero_crossing_frequency(rec_real(-xb, fs))
    assert ea.f_hz == pytest.approx(100.0, abs=0.2) and eb.f_hz == pytest.approx(100.0, abs=0.2)
    assert ea.alias_ambiguity and ea.alias_period_hz == fs


# =================================================================================================== (b) NLS estimator
def cplx_tone(f, fs, n, a=1.3, phi=0.8):
    return a * np.exp(1j * (2.0 * math.pi * f * np.arange(n) / fs + phi))


def real_tone(f, fs, n, a=1.3, phi=0.8, dc=0.0):
    return dc + a * np.cos(2.0 * math.pi * f * np.arange(n) / fs + phi)


NLS_F_TOL_BINS = 100.0 * SQRT_EPS
# NLS_F_TOL_BINS DERIVATION: the bounded Brent refinement (variable u = (f - f0)/h, xatol = 1e-13) terminates at |du| ~ sqrt(eps) |u|
# + xatol/3 and the profile cost (a smooth quadratic near its maximum) is evaluated to a few eps, so the location is determined to
# ~ sqrt(eps) h (h = bin / 4); 100 sqrt(eps) bins = 1.5e-6 bins is a x100 margin on that scale.


@pytest.mark.parametrize("f_bins", [7.31, 20.5, 33.77, 100.123])
def test_nls_noise_free_real_tone_recovers_f_amplitude_phase(f_bins):
    n, fs, a, phi = 256, 1000.0, 1.3, 0.8
    f = f_bins * fs / n
    est = T.fit_tone(rec_real(real_tone(f, fs, n, a, phi), fs))
    assert abs(est.f_hz - f) <= NLS_F_TOL_BINS * est.bin_spacing_hz
    # amplitude error is second order in the frequency error; phase (at n = 0) error = pi * df * T_obs (DERIVED: half the span lever)
    df = abs(est.f_hz - f)
    assert est.amplitude_v == pytest.approx(a, rel=1e-9 + (math.pi * df * est.t_obs_s) ** 2)
    assert abs(est.phase_rad - phi) <= 4.0 * math.pi * df * est.t_obs_s + 1e-9
    assert est.residual_rms_v < 1e-6 * a and est.method == "nls" and est.status == "EVALUATED" and est.dc_v is None
    assert est.details["global_search"] and est.details["n_grid"] > 100 and est.details["explained_fraction"] > 1 - 1e-12
    assert est.alias_ambiguity and est.domain == "real: [0, f_s/2]" and est.fs_hz == fs and est.n == n and est.is_iq is False


@pytest.mark.parametrize("f_bins", [-61.37, -3.2, 0.0, 0.4, 17.123, 63.9, 127.5])
def test_nls_noise_free_complex_tone_signed(f_bins):
    n, fs, a, phi = 256, 1000.0, 0.7, -1.9
    f = f_bins * fs / n
    est = T.fit_tone(rec_cplx(cplx_tone(f, fs, n, a, phi), fs))
    assert abs(est.f_hz - f) <= NLS_F_TOL_BINS * est.bin_spacing_hz
    df = abs(est.f_hz - f)
    assert est.amplitude_v == pytest.approx(a, rel=1e-9) and abs(est.phase_rad - phi) <= 4.0 * math.pi * df * est.t_obs_s + 1e-9
    assert est.domain == "iq: (-f_s/2, f_s/2]" and est.is_iq and est.alias_ambiguity
    # SIGN NEGATIVE CONTROL: the conjugate record has the opposite frequency
    estc = T.fit_tone(rec_cplx(np.conj(cplx_tone(f, fs, n, a, phi)), fs))
    assert abs(estc.f_hz + f) <= NLS_F_TOL_BINS * est.bin_spacing_hz


def test_nls_with_dc_fit_recovers_the_offset_and_without_it_is_biased():
    n, fs = 200, 1000.0
    f = 17.3 * fs / n
    x = real_tone(f, fs, n, 1.0, 0.4, dc=0.8)
    rec = rec_real(x, fs)
    est = T.fit_tone(rec, fit_dc=True)
    assert abs(est.f_hz - f) <= NLS_F_TOL_BINS * est.bin_spacing_hz and est.dc_v == pytest.approx(0.8, abs=1e-9)
    assert est.amplitude_v == pytest.approx(1.0, rel=1e-9)
    biased = T.fit_tone(rec, fit_dc=False)
    assert abs(biased.f_hz - f) > 1e-4 * rec.bin_spacing and abs(biased.amplitude_v - 1.0) > 1e-4        # DC leaks without the 3rd column


def test_nls_alias_domain_and_sign():
    fs, n = 1000.0, 300
    k = np.arange(n)
    # real: a tone above f_s/2 appears at f_s - f
    est = T.fit_tone(rec_real(np.cos(2 * math.pi * 870.0 * k / fs + 0.3), fs))
    assert est.f_hz == pytest.approx(130.0, abs=NLS_F_TOL_BINS * fs / n) and est.alias_ambiguity and est.alias_period_hz == fs
    # complex: principal value in (-f_s/2, f_s/2]: 870 Hz -> -130 Hz, f_s/2 + 70 -> -430 Hz, and +f_s/2 stays +f_s/2
    for f, expect in [(870.0, -130.0), (570.0, -430.0), (1130.0, 130.0), (-870.0, 130.0)]:
        e = T.fit_tone(rec_cplx(np.exp(1j * (2 * math.pi * f * k / fs + 0.2)), fs))
        assert e.f_hz == pytest.approx(expect, abs=NLS_F_TOL_BINS * fs / n) and -fs / 2 < e.f_hz <= fs / 2
    e = T.fit_tone(rec_cplx(np.exp(1j * (2 * math.pi * 500.0 * k / fs)), fs))
    assert e.f_hz == pytest.approx(500.0, abs=1e-3)
    # a real cosine is invariant to the sign of its frequency: the REAL estimate is non-negative, the I/Q one keeps the sign
    assert T.fit_tone(rec_real(np.cos(2 * math.pi * -130.0 * k / fs + 0.3), fs)).f_hz == pytest.approx(130.0, abs=1e-3)


def test_nls_edge_flag_and_bracket():
    n, fs = 200, 1000.0
    for fb in (1.0, 2.5):                                        # within 3 bins of 0
        e = T.fit_tone(rec_real(real_tone(fb * fs / n, fs, n), fs))
        assert e.details["edge"] and any("mirror" in w for w in e.warnings)
    e = T.fit_tone(rec_real(real_tone(fs / 2 - 2.0 * fs / n, fs, n), fs))                   # within 3 bins of f_s/2
    assert e.details["edge"]
    e = T.fit_tone(rec_real(real_tone(0.2 * fs, fs, n), fs))
    assert not e.details["edge"]
    # bracket gives the same estimate and is local (n_grid small)
    rec = rec_real(real_tone(0.2137 * fs, fs, n), fs)
    full, loc = T.fit_tone(rec), T.fit_tone(rec, f_bracket_hz=(190.0, 240.0))
    assert abs(full.f_hz - loc.f_hz) <= 2 * NLS_F_TOL_BINS * rec.bin_spacing and not loc.details["global_search"] and loc.details["n_grid"] < full.details["n_grid"] / 3
    # a bracket that does not contain the tone cannot find it (no silent global fallback): the estimate sits inside the bracket
    wrong = T.fit_tone(rec, f_bracket_hz=(300.0, 340.0))
    assert 300.0 <= wrong.f_hz <= 340.0 and abs(wrong.f_hz - 213.7) > 50.0
    recz = rec_cplx(cplx_tone(-0.31 * fs, fs, n), fs)
    assert abs(T.fit_tone(recz, f_bracket_hz=(-350.0, -280.0)).f_hz + 310.0) <= 1e-3


def test_nls_refusals():
    rr, rz = rec_real(real_tone(100.0, 1000.0, 128), 1000.0), rec_cplx(cplx_tone(100.0, 1000.0, 128), 1000.0)
    cases = [(dict(n_tones=2), "n_tones", rr), (dict(n_tones=True), "n_tones", rr), (dict(n_tones=0), "n_tones", rr),
             (dict(fit_dc=True), "fit_dc", rz), (dict(fit_dc=1), "fit_dc", rr), (dict(grid_oversampling=0.5), "grid_oversampling", rr),
             (dict(grid_oversampling=math.nan), "grid_oversampling", rr), (dict(grid_oversampling=True), "grid_oversampling", rr),
             (dict(f_bracket_hz=(300.0, 100.0)), "f_bracket_hz", rr), (dict(f_bracket_hz=(-10.0, 100.0)), "f_bracket_hz", rr),
             (dict(f_bracket_hz=(100.0, 600.0)), "f_bracket_hz", rr), (dict(f_bracket_hz=(-600.0, 100.0)), "f_bracket_hz", rz),
             (dict(f_bracket_hz="x"), "f_bracket_hz", rr), (dict(f_bracket_hz=(math.nan, 100.0)), "f_bracket_hz", rr),
             (dict(f_bracket_hz=(499.999, 500.0)), "f_bracket_hz", rr)]
    for kw, parameter, rec in cases:
        with pytest.raises(R.Stage8Refusal) as e:
            T.fit_tone(rec, **kw)
        assert e.value.parameter == parameter, kw
    with pytest.raises(R.Stage8Refusal) as e:
        T.fit_tone([1.0, 2.0])
    assert e.value.parameter == "record"
    for n in (2, 3):                                               # 3 unknowns need N >= 4
        with pytest.raises(R.Stage8Refusal) as e:
            T.fit_tone(rec_real(np.array([1.0, 0.5, 0.2][:n] if n == 3 else [1.0, 0.5]), 100.0))
        assert e.value.parameter == "record"
    with pytest.raises(R.Stage8Refusal) as e:
        T.fit_tone(rec_real(np.cos(0.3 * np.arange(4)), 100.0), fit_dc=True)                   # 4 unknowns need N >= 5
    assert e.value.parameter == "record"
    big = rec_real(np.cos(0.1 * np.arange(1 << 15)), 1000.0)                                    # global grid 2^15 x 2^16 terms > MAX_GLOBAL_OPS
    with pytest.raises(R.Stage8Refusal) as e:
        T.fit_tone(big)
    assert e.value.parameter == "f_bracket_hz"


def test_nls_does_not_modify_the_record_and_is_deterministic():
    rec = rec_real(real_tone(123.4, 1000.0, 128), 1000.0)
    before = rec.samples.copy()
    a, b = T.fit_tone(rec), T.fit_tone(rec)
    assert a.f_hz == b.f_hz and a.amplitude_v == b.amplitude_v and np.array_equal(rec.samples, before)


# ========================================================================================= Stage 5 I/Q signed frequency
def _stage7_real(fs, n, t0):
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=_cfg5())
    return S7.simulate(cfg, fs, n, t0, adc.ADCConfig(8, 8.0))


def _cfg5(iq=None):
    c = 1000.0
    w = wf.make_waveform(wf.example_scaled("sawtooth"))
    txc = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
    chain = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                          rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                          rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, txc, an.AntennaConfig(20.0, 0.8), 0.3, (s3.TargetSpec(1.0, 0.0),), c=c, delay_model="exact"),
                         antenna=rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture"), chain=chain, noise=None)
    return s5.Stage5Config(c4, mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5), iq, md.DelayConfig(0.25e-3, 0.1e-3), ml.LeakageConfig())


def _amp_real():
    f = 860.0
    w = 2.0 * math.pi * f
    ta, tb, tc = 4.0e-3, 4.0e-3 + 0.25 / f, 5.0e-3
    d = s5.simulate(_cfg5(), np.array([ta, tb, tc])).difference_v
    m = np.array([[math.cos(w * ta), math.sin(w * ta)], [math.cos(w * tb), math.sin(w * tb)]])
    a, b = np.linalg.solve(m, d[:2])
    return float(math.hypot(a, b))


def test_stage5_iq_record_sign_is_determined_by_an_independent_phase_fit():
    """The sign of the I/Q peak frequency is DETERMINED by evaluating the Stage 5 output (never assumed): the signed frequency of the
    UNQUANTIZED Stage 5 complex difference is measured by a linear fit of np.unwrap(np.angle(z)) versus time (no FFT, no dsp module),
    must have |f| = f_b = S (2 R / c + tau_rx - tau_lo) = 860 Hz (closed form) and the NLS estimate of the QUANTIZED Stage 7 record must
    agree in sign and value. Negative control: the conjugate record gives the opposite sign."""
    fs, n, t0 = 8600.0, 60, 2.5e-3
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=_cfg5(iq=iqm.IQConfig()))
    r7 = S7.simulate(cfg, fs, n, t0, adc.ADCConfig(8, 8.0), declared_fb_max_hz=860.0)
    t = t0 + np.arange(n) / fs
    zref = s5.simulate(cfg.stage5, t).complex_difference_v
    slope = np.polyfit(t, np.unwrap(np.angle(zref)), 1)[0]
    f_signed = slope / (2.0 * math.pi)
    assert abs(abs(f_signed) - 860.0) <= 1e-6                                                       # exact closed form |f_b|
    rec = R.from_stage7(r7)
    est = T.fit_tone(rec)
    assert math.copysign(1.0, est.f_hz) == math.copysign(1.0, f_signed)
    # tolerance: quantization noise Delta^2/12 per channel (sigma_c^2 = Delta^2/6), CRB std, x 5 (EMPIRICAL: deterministic error, not random)
    d = rec.delta_v["i"]
    crb_sd = math.sqrt(T.crb_frequency_complex(_amp_real(), d * d / 6.0, fs, n))
    assert abs(est.f_hz - f_signed) <= 5.0 * crb_sd
    conj = T.fit_tone(rec_cplx(np.conj(rec.samples), fs, t0))
    assert math.copysign(1.0, conj.f_hz) == -math.copysign(1.0, f_signed) and conj.f_hz == pytest.approx(-est.f_hz, abs=1e-6)
    assert est.input_certified is rec.input_certified and est.input_status is rec.input_status


# ====================================================================================== statistical comparison with the CRB
def mc_complex(n, fs, f, a, var_c, m, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    est = np.empty(m)
    for i in range(m):
        phi = rng.uniform(0.0, 2.0 * math.pi)
        w = math.sqrt(var_c / 2.0) * (rng.normal(size=n) + 1j * rng.normal(size=n))
        est[i] = T.fit_tone(rec_cplx(a * np.exp(1j * (2 * math.pi * f * k / fs + phi)) + w, fs)).f_hz
    return est


def mc_real(n, fs, f, a, var, m, seed):
    rng = np.random.default_rng(seed)
    k = np.arange(n)
    est = np.empty(m)
    for i in range(m):
        phi = rng.uniform(0.0, 2.0 * math.pi)
        est[i] = T.fit_tone(rec_real(a * np.cos(2 * math.pi * f * k / fs + phi) + rng.normal(0.0, math.sqrt(var), n), fs)).f_hz
    return est


def check_efficient(est, crb, f, m):
    res = T.mc_efficiency(est, crb, f)
    se = math.sqrt(2.0 / (m - 1.0))
    assert res.status == "EVALUATED" and res.m == m
    assert abs(res.variance_ratio - 1.0) <= 4.0 * se, (res.variance_ratio, se)
    assert abs(res.bias_hz) <= 4.0 * res.se_bias_hz
    assert res.se_ratio == pytest.approx(res.variance_ratio * se, rel=1e-12)
    assert res.se_ratio_kurtosis == pytest.approx(res.se_ratio, rel=0.35)            # Gaussian estimates: the two standard errors agree
    return res


def test_mc_complex_nls_reaches_the_exact_crb():
    n, fs, a, m = 128, 1000.0, 1.0, 1000
    nsnr = 400.0                                                                     # N SNR_line = 400 >> threshold 50
    var_c = n * a * a / nsnr
    f = 0.2137 * fs
    est = mc_complex(n, fs, f, a, var_c, m, 5101)
    rec = rec_cplx(cplx_tone(f, fs, n), fs)
    crb = T.tone_crb(rec, f, a, decl(var_c))
    assert crb.comparison_status == "EVALUATED" and crb.n_snr == pytest.approx(nsnr, rel=1e-12)
    res = check_efficient(est, crb, f, m)
    # independent oracle for the same number
    assert crb.crb_hz2 == pytest.approx(crb_numeric("complex", f, fs, n, a, var_c, 0.0), rel=1e-9)
    # the same data are NOT consistent with a wrong noise variance (negative control: sigma_c^2 / 2, a sigma_I^2 vs sigma_c^2 slip)
    wrong = T.tone_crb(rec, f, a, decl(var_c / 2.0))
    assert abs(T.mc_efficiency(est, wrong, f).variance_ratio - 1.0) > 4.0 * math.sqrt(2.0 / (m - 1.0))
    assert res.variance_hz2 == pytest.approx(float(np.var(est, ddof=1)), rel=1e-12)


def test_mc_iq_pair_of_independent_real_channels_uses_the_sum_of_variances():
    """I/Q of two independent real ADC-like channels with variances sigma_I^2 != sigma_Q^2: sigma_c^2 = sigma_I^2 + sigma_Q^2 (the
    circular-noise hypothesis is only the sum; for non-circular noise the CRB differs at second order, so sigma_I = sigma_Q is used)."""
    n, fs, a, m = 128, 1000.0, 1.0, 1000
    s_i = s_q = math.sqrt(n * a * a / 400.0 / 2.0)
    rng = np.random.default_rng(5202)
    f = -0.2713 * fs
    k = np.arange(n)
    est = np.empty(m)
    for i in range(m):
        phi = rng.uniform(0.0, 2.0 * math.pi)
        z = a * np.exp(1j * (2 * math.pi * f * k / fs + phi)) + rng.normal(0.0, s_i, n) + 1j * rng.normal(0.0, s_q, n)
        est[i] = T.fit_tone(rec_cplx(z, fs)).f_hz
    rec = rec_cplx(cplx_tone(f, fs, n), fs)
    crb = T.tone_crb(rec, f, a, decl(s_i ** 2 + s_q ** 2))
    check_efficient(est, crb, f, m)


@pytest.mark.parametrize("f_bins_from_edge, upper", [(None, False), (6.0, False), (6.0, True)])
def test_mc_real_nls_reaches_the_exact_crb_including_near_the_edges(f_bins_from_edge, upper):
    n, fs, a, m = 128, 1000.0, 1.0, 1000
    var = n * a * a / (4.0 * 400.0)                                                  # N SNR_line = 400
    if f_bins_from_edge is None:
        f = 0.2137 * fs
    elif upper:
        f = fs / 2.0 - f_bins_from_edge * fs / n
    else:
        f = f_bins_from_edge * fs / n
    est = mc_real(n, fs, f, a, var, m, 5303 + (1 if upper else 0) + (2 if f_bins_from_edge else 0))
    rec = rec_real(real_tone(f, fs, n), fs)
    crb = T.tone_crb(rec, f, a, decl(var), phi_rad=0.0)
    assert crb.status == "EVALUATED" and crb.comparison_status == "EVALUATED"
    check_efficient(est, crb, f, m)
    assert crb.crb_hz2 == pytest.approx(crb_numeric("real", f, fs, n, a, var, 0.0), rel=1e-9)
    if f_bins_from_edge is None:
        assert crb.closed_form_valid and abs(crb.closed_form_deviation) <= 5.0 / n      # interior: deviation <= 5 / N (EMPIRICAL)


def test_mc_below_the_nls_threshold_the_comparison_is_not_evaluated_and_the_variance_explodes():
    n, fs, a, m = 128, 1000.0, 1.0, 300
    nsnr = 10.0                                                                      # N SNR_line = 10 < 50 (about 10 dB)
    var = n * a * a / (4.0 * nsnr)
    f = 0.2137 * fs
    est = mc_real(n, fs, f, a, var, m, 5404)
    crb = T.tone_crb(rec_real(real_tone(f, fs, n), fs), f, a, decl(var))
    assert crb.status == "EVALUATED" and crb.comparison_status == "NOT_EVALUATED" and "threshold" in crb.comparison_reason
    res = T.mc_efficiency(est, crb, f)
    assert res.status == "NOT_EVALUATED" and "threshold" in res.reason
    assert res.variance_ratio > 100.0                                                # outliers: the CRB is not attained below the threshold (EMPIRICAL regime)
    # just ABOVE the threshold (N SNR_line = 100 = 2 x threshold) the estimator is efficient again (real, N = 128)
    var2 = n * a * a / (4.0 * 100.0)
    est2 = mc_real(n, fs, f, a, var2, 1000, 5405)
    crb2 = T.tone_crb(rec_real(real_tone(f, fs, n), fs), f, a, decl(var2))
    assert crb2.comparison_status == "EVALUATED"
    r2 = T.mc_efficiency(est2, crb2, f)
    assert r2.variance_ratio >= 1.0 - 4 * math.sqrt(2 / 999) and r2.variance_ratio < 1.6


@pytest.mark.parametrize("n, seed", [(64, 5601), (256, 5602)])
def test_mc_nls_threshold_constant_is_pinned_within_a_factor_of_two(n, seed):
    """Finding C5. NLS_THRESHOLD_NSNR (EMPIRICAL) is pinned from both sides with COMPLEX records: AT the threshold (N SNR_line = 50)
    the estimator is efficient (var / CRB = 1 within 4 standard errors, M = 500: se = sqrt(2 / (M - 1)) = 0.063) and the
    comparison is EVALUATED; at 20 (0.4 x threshold) the comparison is NOT_EVALUATED AND the estimator is measurably NOT efficient
    (outlier-dominated variance, ratio > 5; observed ~ 94 at N = 64). A threshold drifting to 20 or to 100 therefore fails here."""
    fs, a, m = 1000.0, 1.0, 500
    f = 0.2137 * fs
    rec = rec_cplx(cplx_tone(f, fs, n), fs)
    assert T.NLS_THRESHOLD_NSNR == 50.0
    # at the threshold
    var_c = n * a * a / T.NLS_THRESHOLD_NSNR
    est = mc_complex(n, fs, f, a, var_c, m, seed)
    crb = T.tone_crb(rec, f, a, decl(var_c))
    assert crb.n_snr == pytest.approx(50.0, rel=1e-12) and crb.comparison_status == "EVALUATED"
    check_efficient(est, crb, f, m)
    # below it (negative control: a threshold wrongly lowered to 20 would declare the comparison EVALUATED here). At N SNR = 20 the
    # variance is OUTLIER-DOMINATED, hence erratic from seed to seed (N = 64, M = 300, seeds 1..3: ratios 56, 0.97, 2.18 observed;
    # N = 256: 1.2, 1.1, 1.9; at 10: > 4000): the estimator is not RELIABLY efficient there, which is what a threshold must exclude.
    if n == 64:
        var_lo = n * a * a / 20.0
        crb_lo = T.tone_crb(rec, f, a, decl(var_lo))
        assert crb_lo.n_snr == pytest.approx(20.0, rel=1e-12) and crb_lo.comparison_status == "NOT_EVALUATED"
        ratios = [T.mc_efficiency(mc_complex(n, fs, f, a, var_lo, 300, s), crb_lo, f).variance_ratio for s in (1, 2, 3)]
        assert max(ratios) > 5.0 and min(ratios) < 5.0, ratios       # EMPIRICAL: erratic, with at least one clear failure (seed 1)
        assert T.mc_efficiency(mc_complex(n, fs, f, a, n * a * a / 10.0, 100, seed + 10), T.tone_crb(rec, f, a, decl(n * a * a / 10.0)),
                               f).variance_ratio > 100.0              # at 10 the failure is systematic
    crb_mid = T.tone_crb(rec, f, a, decl(n * a * a / 30.0))             # N SNR = 30: between 20 and 50 -> still NOT_EVALUATED (policy)
    assert crb_mid.comparison_status == "NOT_EVALUATED"
    # real record at the threshold (N = 128): efficient as well
    n_r, var_r = 128, 128 * a * a / (4.0 * T.NLS_THRESHOLD_NSNR)
    est_r = mc_real(n_r, fs, f, a, var_r, m, seed + 20)
    crb_r = T.tone_crb(rec_real(real_tone(f, fs, n_r), fs), f, a, decl(var_r))
    assert crb_r.comparison_status == "EVALUATED" and crb_r.n_snr == pytest.approx(50.0, rel=1e-12)
    check_efficient(est_r, crb_r, f, m)


def test_mc_efficiency_arithmetic_and_refusals():
    rec = rec_real(real_tone(213.7, 1000.0, 128), 1000.0)
    crb = T.tone_crb(rec, 213.7, 1.0, decl(1e-3))
    est = 213.7 + np.linspace(-1.0, 1.0, 201) * 0.05
    res = T.mc_efficiency(est, crb, 213.7)
    s2 = float(np.var(est, ddof=1))
    assert res.variance_hz2 == pytest.approx(s2, rel=1e-12) and res.bias_hz == pytest.approx(0.0, abs=1e-12)
    assert res.variance_ratio == pytest.approx(s2 / crb.crb_hz2, rel=1e-12) and res.se_bias_hz == pytest.approx(math.sqrt(s2 / 201), rel=1e-12)
    assert res.se_ratio == pytest.approx(res.variance_ratio * math.sqrt(2.0 / 200.0), rel=1e-12)
    assert T.mc_efficiency(est, crb).bias_hz is None
    for bad in (np.arange(5.0), np.array([1.0] * 5 + [math.nan] * 10), np.ones((4, 4)), []):
        with pytest.raises(R.Stage8Refusal) as e:
            T.mc_efficiency(bad, crb, 1.0)
        assert e.value.parameter == "estimates_hz"
    with pytest.raises(R.Stage8Refusal) as e:
        T.mc_efficiency(est, 1.0)
    assert e.value.parameter == "crb"


# ======================================================================== Stage 7.3 seeded quantization realizations
SEED_BASE = 7_300_800


def _chain_73():
    chain = CAS.IFChain(lpf=F.design("butterworth", 2, 100e3), gain_v=1.0, e_n_v_per_sqrt_hz=1e-8)
    src = NP.amplifier_source(chain)
    return chain, src, math.sqrt(NP.white_output_variance(chain, (src,)).variance_v2)


def _mc_73(alpha, m, seed_base):
    """Seeded Stage 6 realizations (if_noise_paths.observable_if: tone + filtered white noise, sampled every 80 us >> the noise correlation
    time ~ 1 / (2 pi 100 kHz), hence white at the samples) quantized by adc.quantize (7.1) at Delta = alpha sigma; the tone phase is
    random per trial (decorrelates the quantization error from the tone). Returns estimates, last record, f, A, sigma."""
    chain, src, sigma = _chain_73()
    n, sp = 128, 80e-6
    fs = 1.0 / sp
    t = np.arange(n) * sp
    cfg = AN.config_for_alpha(sigma, alpha, 12)
    a = 400.0 * sigma
    f = 0.2137 * fs
    rng = np.random.default_rng(seed_base)
    est = np.empty(m)
    rec = None
    for i in range(m):
        phi = rng.uniform(0.0, 2.0 * math.pi)
        obs = NP.observable_if(chain, t, a * np.cos(2 * math.pi * f * t + phi), sources=(src,), seed=seed_base + 1 + i,
                               deterministic_provenance="synthetic tone at the chain output", start="stationary")
        out = adc.quantize(obs.observable_v, cfg, t_s=t)
        rec = R.from_adc_output(out, fs, 0.0, analog_noise_sigma_v=math.sqrt(float(obs.noise_variance_v2)))
        est[i] = T.fit_tone(rec).f_hz
    return est, rec, f, a, sigma, cfg


def test_seeded_73_realizations_use_sigma2_plus_delta2_over_12_when_valid():
    m = 500
    est, rec, f, a, sigma, cfg = _mc_73(2.15, m, SEED_BASE)          # alpha = Delta / sigma = 2.15 <= 2.178: VALID
    assert rec.input_status.validity_7_3 == "VALID" and not rec.input_certified
    nv = T.effective_noise_variance(rec)
    d = cfg.step_v
    assert nv.status == "EVALUATED" and nv.variance_v2 == pytest.approx(sigma ** 2 + d * d / 12.0, rel=1e-6)   # sigma from observable_if: same value
    crb = T.tone_crb(rec, f, a, nv, phi_rad=0.0)
    assert crb.comparison_status == "EVALUATED" and "Delta^2/12" in crb.noise_source
    res = check_efficient(est, crb, f, m)
    # negative control: the analog sigma^2 ALONE changes the CRB by the factor 1 / (1 + alpha^2 / 12) = 1 / 1.385 (exact algebra) and fits
    # WORSE: more than 2 standard errors above 1, and farther from 1 than the correct model. (Measured ratio of the correct model:
    # 0.85 ... 0.94 over four seeds at alpha = 2.15, 0.98 ... 1.0 at alpha = 1: near the 7.3 validity limit the quantization error,
    # a deterministic function of the signal, is not exactly independent noise: ~ 10 % below the model, within 4 standard errors.)
    only = T.tone_crb(rec, f, a, decl(sigma ** 2), phi_rad=0.0)
    r_only = T.mc_efficiency(est, only, f).variance_ratio
    assert r_only == pytest.approx(res.variance_ratio * (1.0 + 2.15 ** 2 / 12.0), rel=1e-6)
    assert r_only - 1.0 > 2.0 * math.sqrt(2.0 / (m - 1.0)) and abs(r_only - 1.0) > abs(res.variance_ratio - 1.0)
    assert crb_numeric("real", f, 1.0 / 80e-6, 128, a, nv.variance_v2, 0.0) == pytest.approx(crb.crb_hz2, rel=1e-9)


def test_seeded_73_out_of_validity_is_not_evaluated():
    est, rec, f, a, sigma, cfg = _mc_73(6.0, 20, SEED_BASE + 50_000)  # alpha = 6: sigma << Delta, the model sigma^2 + Delta^2/12 fails
    assert rec.input_status.validity_7_3 == "OUT_OF_VALIDITY"
    nv = T.effective_noise_variance(rec)
    assert nv.status == "NOT_EVALUATED"
    crb = T.tone_crb(rec, f, a, nv)
    assert crb.status == "NOT_EVALUATED" and crb.comparison_status == "NOT_EVALUATED" and "OUT_OF_VALIDITY" in crb.reason
    res = T.mc_efficiency(est, crb, f)
    assert res.status == "NOT_EVALUATED" and math.isnan(res.variance_ratio)


def test_input_certified_is_carried_by_every_result():
    rec = rec_real(real_tone(150.0, 1000.0, 128), 1000.0)
    for res in (T.fit_tone(rec), T.zero_crossing_frequency(rec)):
        assert res.input_certified is False and res.input_status is rec.input_status
    crb = T.tone_crb(rec, 150.0, 1.0, decl(1e-3))
    assert crb.input_certified is False and crb.input_status is rec.input_status
    assert "NO certified accuracy bound" in T.__doc__ and "UNVERIFIED" in T.__doc__ and "DERIVED" in T.__doc__
    assert "EMPIRICAL" in T.__doc__ and "Rife & Boorstyn" in T.__doc__ and "NOT consulted" in T.__doc__     # honesty statements about sources
