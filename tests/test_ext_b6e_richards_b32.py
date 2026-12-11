"""PB6e, VAL678 gap 17: the Richards (B.32) constant (printed SQNR dB form "6.02 b - 20 log10(k) - 4.77" versus the book's own ratio line
sigma_s^2 / sigma_q^2 = (2^(b-1) Delta / k)^2 / (Delta^2 / 12) = 12 2^(2b-2) / k^2). SYNTHETIC / arithmetic only.

SOURCE READING (done by the PB6e agent, NOT by this test; recorded in build_ext/PB6e/GAP_STATUS.md): Richards FRSPMR.pdf (SHA-256 736255ff...4dc0 checked),
PDF page 849, the equation images are embedded raster images (scripts/richards_b32_extract.py extracts and upscales them into a scratch folder, nothing is
copied into the repository); the B.32 image was read on the EXTRACTED, 4x UPSCALED EMBEDDED RASTER (not on a rendered page; status CONFIRMED AS PRINTED, with
that caveat): the ratio line is as above and the printed dB line carries "- 4.77". The ratio line is exact
and its decibel value has "+ 4.77" (this file). Whether the printed sign is an erratum of the book or an artefact of the copy is UNKNOWN and not decidable by
computation. The printed constant is NOT adopted anywhere in the project (adc.py / docs); this file pins that arithmetic.

What the tests assert (independent of fmcwsim): (1) EXACT rational arithmetic (fractions) and 50-digit mpmath: dB(ratio) = 6.0206 b + 10 log10(3) - 20 log10 k,
so the printed form is 20 log10(3) = 9.5424 dB too LOW at every (b, k); (2) a Monte Carlo of a Gaussian input loaded at k sigma_s through an ideal rounding
quantizer (own code: floor(x / Delta + 1/2), clipped, no fmcwsim) agrees with the +4.77 form within a DERIVED tolerance and is 9.5 dB away from the printed form.
Tolerance (DERIVED): estimator SE of 10 log10(P_s / P_e): (10 / ln 10) sqrt(2 / n + 0.8 / n) [Var(mean y^2) = 2 sigma^4 / n for Gaussian; Var(e^2) = Delta^4 / 180
for the uniform error, so relative Var(mean e^2) = 0.8 / n]; 5 SE; plus the clipping error power (exact Gaussian integral, mpmath) and the Sheppard correction
(|rho_e| <= exp(-2 pi^2 sigma_s^2 / Delta^2), bounded and added). Negative control: the printed form lies outside the tolerance by > 9 dB.
"""
import hashlib
import math
import os
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest

PDF = r"E:\FMCW_EduSim_Backups\literature\09_Books\FRSPMR.pdf"
SHA_PREFIX, SHA_SUFFIX = "736255ff", "4dc0"
mp.mp.dps = 50


def sqnr_ratio(b, k):
    """The ratio line of (B.32) with exact rationals: (2^(b-1) Delta / k)^2 / (Delta^2 / 12) = 12 * 4^(b-1) / k^2 (Delta cancels)."""
    return Fraction(12 * 4 ** (b - 1)) / Fraction(k) ** 2


def db_exact(x: Fraction):
    return 10 * mp.log10(mp.mpf(x.numerator) / mp.mpf(x.denominator))


@pytest.mark.parametrize("b", [4, 8, 12, 16])
@pytest.mark.parametrize("k", [3, 4, 5, 6, 10])
def test_ratio_line_in_db_has_a_plus_4_77_constant_and_the_printed_minus_form_is_9_54_db_low(b, k):
    r = sqnr_ratio(b, k)
    assert r == Fraction(3 * 4 ** b, k * k)                                                    # 12 * 4^(b-1) = 3 * 4^b: exact
    exact = db_exact(r)
    c20 = 20 * mp.log10(mp.mpf(2))                                                              # = 6.0206 (the book rounds it to 6.02)
    plus = b * c20 - 20 * mp.log10(k) + 10 * mp.log10(3)                                       # the +4.77 form with exact constants
    minus = b * c20 - 20 * mp.log10(k) - 10 * mp.log10(3)                                      # the PRINTED sign
    assert abs(exact - plus) < mp.mpf(10) ** -40                                                # identity of the ratio line with the +4.7712 form
    assert abs((plus - minus) - 20 * mp.log10(3)) < mp.mpf(10) ** -40 and abs(float(plus - minus) - 9.5424) < 5e-5
    assert abs(exact - minus) > 9.5                                                             # the printed form does NOT equal the book's own ratio line
    # the book's rounded constants (6.02, 4.77) change the printed numbers by < 0.1 dB at b <= 16: the discrepancy is not a rounding effect
    assert abs(float(plus) - (6.02 * b - 20 * math.log10(k) + 4.77)) < 0.01 * b + 0.01
    # NEGATIVE CONTROL: with the printed sign the equality with the ratio line fails by 2 x 10 log10 3
    assert abs(float(exact - minus) - 9.5424) < 5e-5


def test_sign_of_the_constant_is_independent_of_k_and_b_and_is_positive():
    assert all(db_exact(sqnr_ratio(b, k)) - (b * 20 * mp.log10(2) - 20 * mp.log10(k)) > 4.77 - 1e-3 for b in (1, 2, 8, 16) for k in (1, 3, 7))


def _mc_sqnr(b, k, n, seed):
    """Own ideal rounding quantizer on a Gaussian input with sigma_s = 2^(b-1) Delta / k (Delta = 1): floor(x + 1/2) clipped to the b-bit two's-complement range."""
    g = np.random.default_rng(seed)
    sig = 2 ** (b - 1) / k
    x = sig * g.standard_normal(n)
    q = np.clip(np.floor(x + 0.5), -(2 ** (b - 1)), 2 ** (b - 1) - 1)
    e = q - x
    return 10 * math.log10(float(np.mean(x * x)) / float(np.mean(e * e))), sig, e


def test_monte_carlo_sqnr_of_a_gaussian_loaded_at_k_sigma_follows_the_plus_form_not_the_printed_one(capsys):
    b, k, n = 8, 5, 4_000_000
    mc, sig, e = _mc_sqnr(b, k, n, 20261128)
    plus = float(db_exact(sqnr_ratio(b, k)))
    minus = plus - 20 * math.log10(3)
    # DERIVED tolerance: estimator SE, clipping power (exact Gaussian tail integral), Sheppard bound
    se = (10 / math.log(10)) * math.sqrt(2.0 / n + 0.8 / n)
    fs = 2 ** (b - 1)                                                                           # full scale in Delta units: x beyond +fs - 1 or below -fs clips
    z = mp.mpf(fs) / sig                                                                        # = k
    clip_power = float(2 * sig ** 2 * mp.quad(lambda u: (u - z) ** 2 * mp.npdf(u), [z, mp.inf]))   # int over the upper tail, x2 for both tails (error ~ (x - fs)^2)
    p_unif = 1.0 / 12.0
    clip_db = 10 * math.log10(1.0 + clip_power / p_unif)                                       # SQNR lowers by at most this (offset by one LSB: bounded by the same order)
    sheppard = float(mp.exp(-2 * mp.pi ** 2 * sig ** 2))                                        # |correlation of error with the input harmonics| scale: far below 1e-100 here
    tol = 5 * se + clip_db + 4.343 * sheppard
    with capsys.disabled():
        print(f"\n[PB6e gap17] b = {b}, k = {k}, n = {n}: Monte Carlo SQNR = {mc:.4f} dB; +4.77 form = {plus:.4f} dB; printed form = {minus:.4f} dB; "
              f"deviation from + form = {mc - plus:+.4f} dB (tolerance {tol:.4f} dB: 5 SE {5 * se:.4f}, clipping {clip_db:.4f}); from printed form = {mc - minus:+.3f} dB")
    assert abs(mc - plus) <= tol
    assert abs(mc - minus) > 9.0                                                                # NEGATIVE CONTROL: the printed constant is rejected by > 9 dB
    assert abs(float(np.mean(e * e)) - 1.0 / 12.0) < 5 * math.sqrt(0.8 / n) / 12.0 + clip_power  # the Delta^2 / 12 power itself (relative SE sqrt(0.8 / n))


@pytest.mark.skipif(not os.path.isfile(PDF), reason="literature library not mounted on this machine")
def test_the_source_file_is_the_one_whose_page_849_was_read():
    """IDENTITY ONLY (the sign itself was read visually, see the module docstring): SHA-256 of the library copy, page 849 exists and its text layer carries the
    label (B.32) and the word SQNR, and the page holds embedded raster images (the equations are images, not text)."""
    sha = hashlib.sha256(open(PDF, "rb").read()).hexdigest()
    assert sha.startswith(SHA_PREFIX) and sha.endswith(SHA_SUFFIX), sha
    from pypdf import PdfReader
    pg = PdfReader(PDF).pages[848]
    txt = pg.extract_text()
    assert "(B.32)" in txt and "SQNR" in txt and "-4.77" not in txt and "4.77" not in txt            # the constant is NOT in the text layer: it lives in an image
    assert len(list(pg.images)) >= 5
