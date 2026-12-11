"""PB6e, VAL678 gap 16: statistics (mean, variance, correlation of I and Q, Gaussianity) of the seeded I/Q noise realizations against their stated model.

What exists in the code (measured, not assumed): Stage 6 does NOT compose I/Q noise (Stage6Config refuses an I/Q scene with a noise block / chain e_n by name);
the building blocks are separate: 6.4a if_noise.iq_output_covariance (model: two-sided I/Q spectral matrix -> zero-lag covariance matrix of the filtered pair)
and 6.4b if_noise_paths.iq_sample_paths (realization). This file therefore tests (1) the REFUSAL, (2) 6.4a vs 6.4b vs closed forms for the same declared
matrix, (3) the sample statistics of 6.4b realizations against the model with DERIVED confidence tolerances, (4) the COMPOSITION RECIPE the 6.4a text states
for the per-branch amplifier noise (total = mixer matrix + diagonal amplifier variances) against a realization built from independent 6.4b pieces.
It does NOT make Stage 6 compose I/Q noise: that feature is absent (no module edited).

INDEPENDENT ORACLES: closed form of the one-sided noise bandwidth of a Butterworth-n filter fc (pi / 2n) / sin(pi / 2n); scipy.signal.butter (analog (b, a))
with the transfer function evaluated by polyval and integrated with scipy.integrate.quad for the I/Q cross term 2 S_IQ int_0^inf Re(H_I H_Q*) df; no 6.4
module value is used as its own tolerance.

STATISTICS (DERIVED). n = n_paths x n_t zero-lag pairs; the columns are spaced 2 ms >> the slowest correlation time of the chains (1 / (2 pi 1e4) ~ 16 us:
e^-120), so pairs are independent, jointly Gaussian N(0, [[sI, c], [c, sQ]]). With known zero mean: Var(mean) = sigma^2 / n; Var(sample variance about zero) =
2 sigma^4 / n; Var(mean of I Q) = (sI sQ + c^2) / n; Fisher z of the sample correlation: atanh(r) - atanh(rho) ~ N(0, 1 / (n - 3)) (first order); excess
kurtosis of a Gaussian: SE sqrt(24 / n). Every assertion is a 5 standard-error band (two-sided false-alarm 5.7e-7 each, ~ 1e-5 for the family; seeds are fixed so
the outcome is reproducible). NEGATIVE CONTROLS: a +6 % variance of the oracle, a rho + 0.05 of the oracle and an 8 standard-error DC offset of the data each fall outside the band (n = 40000).
SYNTHETIC; EXAMPLE parameters; the RF band shapes of the 5.5 mixer noise are NOT used here (6.4b generates white spectral matrices only).
"""
import math

import numpy as np
import pytest
from scipy import integrate, signal

import test_stage8_rdmap as T
from fmcwsim import if_cascade as C
from fmcwsim import if_filter as F
from fmcwsim import if_noise as N
from fmcwsim import if_noise_paths as NP
from fmcwsim import iq as iqm
from fmcwsim import stage6 as S6

TWO_PI = 2.0 * math.pi
S_II, S_QQ = 2.0e-16, 3.0e-16                 # two-sided V^2/Hz at the mixer plane (EXAMPLE)
RHO_IN = 0.45
S_IQ = RHO_IN * math.sqrt(S_II * S_QQ)
FC_I, FC_Q, ORD = 1.0e4, 1.2e4, 2
G_I, G_Q = 1.0, 1.1
B_EDGE = 5.0e6                                # the 6.4a source is constant on [0, B_EDGE]: tail beyond it is derived below
N_PATHS, N_T, DT = 2000, 20, 2.0e-3
SEED = 20261128
Z = 5.0                                       # standard-error band


def bn_butter(fc, n):
    """One-sided noise bandwidth int_0^inf |H|^2 df of a unity-DC Butterworth-n low-pass (closed form)."""
    return fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))


def chains(en_i=0.0, en_q=0.0):
    ci = C.IFChain(lpf=F.design("butterworth", ORD, FC_I), gain_v=G_I, e_n_v_per_sqrt_hz=en_i)
    cq = C.IFChain(lpf=F.design("butterworth", ORD, FC_Q), gain_v=G_Q, e_n_v_per_sqrt_hz=en_q)
    return ci, cq


def model_oracle():
    """(var_I, var_Q, cov) of the filtered pair for the two-sided matrix [[S_II, S_IQ], [S_IQ, S_QQ]], by closed form and by scipy quad."""
    vi = 2.0 * S_II * G_I ** 2 * bn_butter(FC_I, ORD)
    vq = 2.0 * S_QQ * G_Q ** 2 * bn_butter(FC_Q, ORD)
    bi, ai = signal.butter(ORD, TWO_PI * FC_I, analog=True)
    bq, aq = signal.butter(ORD, TWO_PI * FC_Q, analog=True)

    def re_hh(f):
        s = 2j * math.pi * f
        return G_I * G_Q * (np.polyval(bi, s) / np.polyval(ai, s) * np.conj(np.polyval(bq, s) / np.polyval(aq, s))).real
    x, err = integrate.quad(re_hh, 0.0, np.inf, epsabs=0.0, epsrel=1e-12, limit=400, points=None)
    return vi, vq, 2.0 * S_IQ * x, 2.0 * S_IQ * err


def iq_source():
    mk = lambda x: N._ro_map({"x": np.array(x)})                                                  # noqa: E731 (as tests/test_stage6_if_noise.py)
    return N.IQNoiseSource(name="declared white I/Q", kind="test", plane="mixer", edges_hz=np.array([0.0, B_EDGE, math.inf]), components=("x",),
                           s_ii_v2_hz=mk([S_II, 0.0]), s_qq_v2_hz=mk([S_QQ, 0.0]), s_iq_v2_hz=mk([S_IQ + 0j, 0j]),
                           evaluated=N._ro_map({"x": True}), reasons=N._ro_map({"x": ""}), a=1 + 0j, b=0j)


def test_stage6_refuses_to_compose_iq_noise_by_name():
    """Measured: an I/Q Stage 5 scene with a chain e_n is REFUSED by Stage 6 with the I/Q noise statement; the real channel with the same chain is accepted
    (negative control: the refusal is about the I/Q noise composition, not the chain)."""
    tg = [(0.7, 0.0, 1.0, T.calibrated(0.7))]
    ch = C.IFChain(lpf=F.design("butterworth", 4, 1500.0), e_n_v_per_sqrt_hz=3.0e-9)
    with pytest.raises(S6.Stage6Refusal, match="I/Q noise statistics"):
        S6.Stage6Config(chain=ch, stage5=T.cfg5(tg, iqm.IQConfig()), output_tolerance_v=1.0e3)
    S6.Stage6Config(chain=ch, stage5=T.cfg5(tg), output_tolerance_v=1.0e3)


def test_model_6_4a_matches_closed_form_and_quad_and_the_6_4b_theory_values():
    ci, cq = chains()
    vi, vq, cv, ecv = model_oracle()
    cov = N.iq_output_covariance(ci, cq, iq_source())
    assert cov.complete and cov.all_converged and not cov.identical_chains
    # truncation of the 6.4a source at B_EDGE: DERIVED tail of a Butterworth-2 power response, int_B^inf |H|^2 df <= fc^4 / (3 B^3) (|H|^2 <= (fc/f)^4)
    tail_i = G_I ** 2 * 2 * S_II * FC_I ** 4 / (3 * B_EDGE ** 3)
    tail_q = G_Q ** 2 * 2 * S_QQ * FC_Q ** 4 / (3 * B_EDGE ** 3)
    assert abs(cov.total_variance_i_v2 - vi) <= tail_i + 2e-9 * vi
    assert abs(cov.total_variance_q_v2 - vq) <= tail_q + 2e-9 * vq
    assert abs(cov.total_covariance_v2 - cv) <= 2.0 * S_IQ * G_I * G_Q * FC_I ** 2 * FC_Q ** 2 / (3 * B_EDGE ** 3) + ecv + 2e-9 * abs(cv)
    # 6.4b stationary theory values carried by iq_sample_paths (white to infinity): same oracle
    p = NP.iq_sample_paths(ci, cq, DT * np.arange(3), s_ii_v2_per_hz=S_II, s_qq_v2_per_hz=S_QQ, s_iq_v2_per_hz=S_IQ, seed=SEED, start="stationary")
    assert abs(p.variance_i_v2 - vi) <= 2e-9 * vi and abs(p.variance_q_v2 - vq) <= 2e-9 * vq
    assert abs(p.covariance_iq_v2 - cv) <= ecv + 2e-9 * abs(cv)
    assert p.correlation_iq == pytest.approx(cv / math.sqrt(vi * vq), rel=2e-9)
    # negative control: the oracle with the wrong correlation constant is far from the module value
    assert abs(cov.total_covariance_v2 - 2.0 * (S_IQ + 0.05 * math.sqrt(S_II * S_QQ)) * (cv / (2.0 * S_IQ))) > 10 * (ecv + 2e-9 * abs(cv))


def _pair_stats(i, q):
    i, q = np.ravel(i), np.ravel(q)
    n = i.size
    vi, vq = float(np.mean(i * i)), float(np.mean(q * q))
    c = float(np.mean(i * q))
    r = c / math.sqrt(vi * vq)
    k = lambda x: float(np.mean(x ** 4) / np.mean(x ** 2) ** 2 - 3.0)                              # noqa: E731
    return dict(n=n, mean_i=float(np.mean(i)), mean_q=float(np.mean(q)), var_i=vi, var_q=vq, cov=c, r=r, kurt_i=k(i), kurt_q=k(q))


def bands(st, vi, vq, cv):
    """Standardized deviations (in standard errors) of the sample statistics from the model."""
    n = st["n"]
    rho = cv / math.sqrt(vi * vq)
    return {
        "mean_i": st["mean_i"] / math.sqrt(vi / n), "mean_q": st["mean_q"] / math.sqrt(vq / n),
        "var_i": (st["var_i"] / vi - 1.0) / math.sqrt(2.0 / n), "var_q": (st["var_q"] / vq - 1.0) / math.sqrt(2.0 / n),
        "cov": (st["cov"] - cv) / math.sqrt((vi * vq + cv * cv) / n),
        "corr_fisher": (math.atanh(st["r"]) - math.atanh(rho)) * math.sqrt(n - 3.0),
        "kurt_i": st["kurt_i"] / math.sqrt(24.0 / n), "kurt_q": st["kurt_q"] / math.sqrt(24.0 / n)}


@pytest.fixture(scope="module")
def mixer_paths():
    ci, cq = chains()
    t = DT * np.arange(N_T)
    p = NP.iq_sample_paths(ci, cq, t, s_ii_v2_per_hz=S_II, s_qq_v2_per_hz=S_QQ, s_iq_v2_per_hz=S_IQ, seed=SEED, start="stationary", n_paths=N_PATHS)
    assert p.i_v.shape == (N_PATHS, N_T) and p.seed == SEED
    return p


def test_realization_statistics_match_the_model_inside_derived_confidence_bands(mixer_paths, capsys):
    vi, vq, cv, _ = model_oracle()
    st = _pair_stats(mixer_paths.i_v, mixer_paths.q_v)
    z = bands(st, vi, vq, cv)
    with capsys.disabled():
        print("\n[PB6e gap16] I/Q mixer-plane noise, n = %d pairs, deviations in standard errors: " % st["n"] + ", ".join(f"{k} {v:+.2f}" for k, v in z.items())
              + f"; r_hat = {st['r']:.4f} vs rho = {cv / math.sqrt(vi * vq):.4f} (declared input rho {RHO_IN})")
    for k, v in z.items():
        assert abs(v) <= Z, (k, v)
    assert st["n"] == N_PATHS * N_T and abs(st["r"]) < 1.0
    # NEGATIVE CONTROLS (the bands are able to reject a wrong model at this n)
    assert abs(bands(st, 1.06 * vi, vq, cv)["var_i"]) > Z                                               # +6 % variance
    rho_bad = (cv / math.sqrt(vi * vq) + 0.05) * math.sqrt(vi * vq)
    assert abs(bands(st, vi, vq, rho_bad)["corr_fisher"]) > Z                                          # rho + 0.05
    shifted = _pair_stats(mixer_paths.i_v + 8.0 * math.sqrt(vi / st["n"]), mixer_paths.q_v)          # a DC offset of 8 standard errors in I
    assert abs(bands(shifted, vi, vq, cv)["mean_i"]) > Z


def test_independence_of_the_paths_and_the_seed_reproducibility(mixer_paths):
    """Paths are independent realizations: the sample correlation between two different paths' samples at the same instant is within 5 / sqrt(n_paths)
    (Gaussian, rho = 0: SE 1 / sqrt(n)); the same seed reproduces the record bit for bit and another seed does not (the realization is seeded)."""
    a, b = mixer_paths.i_v[0::2, 0], mixer_paths.i_v[1::2, 0]
    n = a.size
    assert abs(float(np.mean(a * b)) / float(np.mean(a * a))) <= Z / math.sqrt(n)
    ci, cq = chains()
    t = DT * np.arange(N_T)
    kw = dict(s_ii_v2_per_hz=S_II, s_qq_v2_per_hz=S_QQ, s_iq_v2_per_hz=S_IQ, start="stationary", n_paths=8)
    p1 = NP.iq_sample_paths(ci, cq, t, seed=SEED, **kw)
    p2 = NP.iq_sample_paths(ci, cq, t, seed=SEED, **kw)
    p3 = NP.iq_sample_paths(ci, cq, t, seed=SEED + 1, **kw)
    assert np.array_equal(p1.i_v, p2.i_v) and np.array_equal(p1.q_v, p2.q_v) and not np.array_equal(p1.i_v, p3.i_v)


def test_amplifier_composition_recipe_of_the_6_4a_text_against_a_realization_of_independent_pieces(capsys):
    """6.4a states: total I/Q covariance = mixer matrix + the amplifier variances on the DIAGONAL ONLY (independent branch amplifiers, independent of the
    mixer noise: PROJECT ASSUMPTION). Model total from the 6.4a / 6.4b VALUES (iq_output_covariance + output_variance of amplifier_source), realization =
    iq_sample_paths (mixer, two-sided matrix) + sample_path of each branch amplifier (ONE-SIDED density e_n, plane amplifier_input) with independent seeds.
    Oracle of the amplifier term: e_n^2 G^2 B_n (closed form, Butterworth-2). Checks the side conventions (two-sided matrix vs one-sided density) and the
    zero cross term, with the same 5 standard-error bands (the correlation of the total is LOWER than the mixer-only one: asserted)."""
    vi0, vq0, cv0, _ = model_oracle()
    en_i = math.sqrt(0.5 * vi0 / (G_I ** 2 * bn_butter(FC_I, ORD)))        # V / sqrt(Hz) one-sided at the amplifier input: amplifier variance = 50 % of the mixer term (EXAMPLE)
    en_q = math.sqrt(0.8 * vq0 / (G_Q ** 2 * bn_butter(FC_Q, ORD)))        # 80 % in the Q branch (unequal branches)
    ci, cq = chains(en_i, en_q)
    amp_i = en_i ** 2 * G_I ** 2 * bn_butter(FC_I, ORD)
    amp_q = en_q ** 2 * G_Q ** 2 * bn_butter(FC_Q, ORD)
    assert amp_i > 0.2 * vi0 and amp_q > 0.2 * vq0                      # the amplifier term is NOT negligible: the recipe is really tested
    # module model values of the recipe
    cov = N.iq_output_covariance(ci, cq, iq_source())
    ai = N.output_variance(ci, N.amplifier_source(ci)).total_variance_v2
    aq = N.output_variance(cq, N.amplifier_source(cq)).total_variance_v2
    assert ai == pytest.approx(amp_i, rel=1e-8) and aq == pytest.approx(amp_q, rel=1e-8)             # closed-form oracle of the amplifier term
    vi, vq, cv = cov.total_variance_i_v2 + ai, cov.total_variance_q_v2 + aq, cov.total_covariance_v2
    t = DT * np.arange(N_T)
    pm = NP.iq_sample_paths(ci, cq, t, s_ii_v2_per_hz=S_II, s_qq_v2_per_hz=S_QQ, s_iq_v2_per_hz=S_IQ, seed=SEED + 11, start="stationary", n_paths=N_PATHS)
    sa_i = NP.sample_path(ci, t, density_v_per_sqrt_hz=en_i, seed=SEED + 12, start="stationary", n_paths=N_PATHS)
    sa_q = NP.sample_path(cq, t, density_v_per_sqrt_hz=en_q, seed=SEED + 13, start="stationary", n_paths=N_PATHS)
    st = _pair_stats(pm.i_v + sa_i.noise_v, pm.q_v + sa_q.noise_v)
    z = bands(st, vi, vq, cv)
    with capsys.disabled():
        print("\n[PB6e gap16] mixer + amplifier composition, deviations in standard errors: " + ", ".join(f"{k} {v:+.2f}" for k, v in z.items())
              + f"; total rho = {cv / math.sqrt(vi * vq):.4f} vs mixer-only {cv0 / math.sqrt(vi0 * vq0):.4f}")
    for k, v in z.items():
        assert abs(v) <= Z, (k, v)
    assert cv / math.sqrt(vi * vq) < 0.9 * cv0 / math.sqrt(vi0 * vq0)
    # NEGATIVE CONTROLS: omitting the amplifier term, or putting it ALSO in the covariance (wrong off-diagonal), is rejected
    assert abs(bands(st, cov.total_variance_i_v2, vq, cv)["var_i"]) > Z
    assert abs(bands(st, vi, vq, cv + math.sqrt(ai * aq))["cov"]) > Z

