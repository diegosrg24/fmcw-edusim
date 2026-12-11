"""Generator for notebooks/NB-C3_adc_conversion.ipynb (Stage 7, ADC conversion: SCIENTIFIC VALIDATION notebook).
Edit THIS file, never the notebook.

Stage 7 increment 7.5. It is the Stage 7 stage notebook (not the final interactive NB-SIM, which is untouched).
Part 1 = ideal quantizer (7.1, fmcwsim/adc.py).
Part 2 = sampling of the Stage 6 output, aliasing, I/Q (7.2, fmcwsim/stage7.py).
Part 3 = quantization noise versus analog noise: alpha = Delta / sigma, conditional SQNR, seeded Stage 6 realizations,
         validity limits (7.3, fmcwsim/adc_noise.py).
Part 4 = full scale, saturation margin, Gaussian saturation probability with the actual asymmetric limits, dynamic
         range, voltage resolution (7.4, fmcwsim/adc_range.py).

Every figure follows the 7-section contract of build_nb_c1.py: Question, Prediction, Axes and units, Traces,
Assumptions, Invalid inferences (stated before the figure) and Interpretation (after it, followed by the check block of
the figure). Oracles are written in the notebook (exact rationals, scipy / mpmath quadrature, closed forms, direct calls
of the lower blocks) and never call the function they check. Every tolerance is DERIVED in the check text or labelled
EMPIRICAL. Seeds are fixed once and never changed after the first run. All results are SYNTHETIC; V_ref, N and f_s
are EXAMPLES; the laboratory ADC is UNKNOWN.

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_c3.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell, ROOT      # shared first cell: project import + provenance check (no computation)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fmcwsim.edusim import COPYRIGHT_NOTICE     # noqa: E402  (the same notice as NB-SIM; imported by the GENERATOR only)

NOTEBOOK_NAME = "NB-C3_adc_conversion.ipynb"
OUT = Path(__file__).resolve().parents[1] / NOTEBOOK_NAME
# display form of the notice: the two lines of COPYRIGHT_NOTICE, unchanged, each its own bold paragraph (as NB-SIM)
NOTICE_MARKDOWN = "\n\n".join("**" + line + "**" for line in COPYRIGHT_NOTICE.split("\n"))

FIGURE_SECTIONS = ("Question.", "Prediction.", "Axes and units.", "Traces.", "Assumptions.", "Invalid inferences.")
INTERPRETATION = "Interpretation."

# --------------------------------------------------------------------------------------------------------- cells
INTRO = r"""
# NB-C3 — ADC conversion (Stage 7): scientific validation of sampling, quantization, noise and full scale

**Chain so far:** generator (Stage 1), transmitter and antenna (Stage 2), propagation and targets (Stage 3), receiver
(Stage 4), mixer (Stage 5), IF filtering, noise and the analog anti-alias model (Stage 6, `stage6.simulate`).
**This notebook (Stage 7, increment 7.5)** adds the **ideal ADC**: the Stage 6 output is sampled at
$t_k=t_0+k/f_s$ and quantized. It is a **scientific validation** notebook of the four Stage 7 blocks; it is **not** the
final interactive notebook (NB-SIM, untouched here).

**Parts and questions.**
1. **Ideal quantizer** (7.1). What does the mid-tread two's-complement / straight-binary quantizer do exactly, how does
   its resolution grow with $N$, and when does the uniform-error model $\Delta^2/12$ hold or fail? (F1.1–F1.3)
2. **Sampling the Stage 6 output** (7.2). What does sampling an out-of-band tone do (aliasing), what does
   $f_s\ge 2f_{b,\max}$ guarantee and what does it **not** guarantee, how are two quadrature channels sampled? (F2.1–F2.4)
3. **Quantization noise versus analog noise** (7.3). How much does quantization raise the noise floor
   ($\alpha=\Delta/\sigma$), when does the independent-additive model fail, what is the conditional SQNR including
   saturation, and what about seeded Stage 6 realizations? (F3.1–F3.6)
4. **Full scale, saturation, dynamic range** (7.4). How much headroom does the Stage 6 peak leave, what is the
   Gaussian saturation probability for the **actual asymmetric** limits and an offset, and what are the dynamic range
   and the voltage resolution? (F4.1–F4.4)

**Model, with labels.** *EXACT:* integer codes, the half-open no-overload range
$[(c_{\min}-\tfrac12)\Delta,(c_{\max}+\tfrac12)\Delta)$, $\Delta=FS/2^N$ (bipolar $FS=2V_{ref}$, two's complement;
unipolar $FS=V_{ref}$, straight binary), $|e|\le\Delta/2$ inside the range, ties round up. *DERIVED:*
$10\log_{10}(1+\alpha^2/12)$, the full-scale-sine $\mathrm{SQNR}=6.0206\,N+1.7609$ dB, Gaussian clipping closed forms.
*MODEL (hypotheses stated where used):* $\sigma_q^2=\Delta^2/12$ and the additive independent total
$\sigma^2+\Delta^2/12$. *Literature:* Richards, *Fundamentals of Radar Signal Processing*, 2nd ed., Appendix B.2.2,
PDF pp. 846–849 (no printed page numbers: section + PDF page). The uniform-error model is described there as commonly
assumed, i.e. a model. Equations (B.27)–(B.31) were read visually and are CONFIRMED (the noise increase of (B.27) is
checked in F3.1 and its Fig. B.6 landmark; (B.28) in F4.3; (B.29)–(B.31) in F4.4). Equation (B.32) is confirmed
**as printed**, but its printed dB form disagrees by 9.54 dB with the book's own preceding line (sign of the constant,
$\pm4.77$ dB; whether this is an erratum or an artefact of this PDF copy is UNKNOWN): this notebook uses the **derived**
form and never the printed constant (F3.4). No book text is reproduced here.

**What this notebook does NOT show.** Sampling-clock jitter, aperture, DNL / INL, offset or gain error of a converter,
dither, ENOB, converter thermal noise, digital filtering or decimation; FFT, spectral estimation, range / Doppler
estimation or detection (Stage 8); any laboratory ADC (its $V_{ref}$, $N$, $f_s$, range and coding are **UNKNOWN**: every
value here is an **EXAMPLE**). Every number is **SYNTHETIC**: numerical consistency is not experimental validation and
is not hardware feasibility.

**Physical validity of the Nyquist condition.** $f_s\ge 2f_{b,\max}$ is a condition on the **beat frequency of the
in-range point targets** only. It does not make every component alias-free: transition-interval beats, beyond-range
echoes, LO / RF feedthrough (~$f_0$), the sum region (~$2f_0$), leakage tones, noise above $f_s/2$ (folded with the
finite attenuation of the analog chain) and I/Q image content are outside it. Part 2 (F2.2, F2.3, F2.4) shows what is
guaranteed and what is not. $\Delta^2/12$ and the additive independent quantization-noise variance are **MODEL claims**
whose hypotheses are listed in Part 1 and tested in Part 3.

**Execution status.** This notebook is executed **locally** (headless). Execution in Colab has **not** been confirmed
by the researcher.
"""

SETUP = r"""
import math, time, warnings, dataclasses
from fractions import Fraction
from decimal import Decimal, getcontext
import numpy as np
import matplotlib.pyplot as plt
import mpmath
from scipy import integrate, special, stats
from fmcwsim import adc, adc_noise as AN, adc_range as AR, stage6 as S6, stage7 as S7
from fmcwsim import if_aaf as AAF, if_cascade as CAS, if_filter as F, if_noise_paths as NP
from fmcwsim import antenna as an, iq as iqm, mixer as mx, mixer_delay as md, mixer_leakage as ml
from fmcwsim import receiver as rx, rx_chain as rc, stage3 as s3, stage4 as s4, stage5 as s5
from fmcwsim import transmitter as tx, waveform as wf
getcontext().prec = 60
mpmath.mp.dps = 40
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
T_NB = time.time()

checks = []                      # (part, name, PASS/FAIL, reference)
PART = 'P0'
def chk(name, ok, ref):
    checks.append((PART, name, 'PASS' if bool(ok) else 'FAIL', ref))
def n_checks():
    return sum(1 for c in checks if c[0] == PART)
def report(since=0):
    rows = [c for c in checks if c[0] == PART][since:]
    for c in rows:
        print(f'[{c[2]}] {c[1]}  ({c[3]})')
    return len(rows)
def bonf_z(m, alpha_fw=1.0e-3):
    # two-sided normal critical value for a family of m hypotheses at family-wise level alpha_fw (Bonferroni)
    return float(stats.norm.isf(alpha_fw / (2.0 * m)))
def bonf_t(m, dof, alpha_fw=1.0e-3):
    return float(stats.t.isf(alpha_fw / (2.0 * m), dof))
def dec_db(ratio):
    # 10 log10 of an exact rational ratio, evaluated in 60-digit decimal arithmetic
    return 10 * (Decimal(ratio.numerator) / Decimal(ratio.denominator)).log10()
print('EXAMPLE parameters only: V_ref, N, f_s, scene and noise levels are not laboratory values (laboratory ADC UNKNOWN).')
print('Labels: EXACT = integer / rational identity; DERIVED = analytic consequence; MODEL = hypothesis stated; EMPIRICAL = observed, not proven.')
"""

READ_MD = r"""
## 0. How to read the figures

Every figure below states, **before** it is drawn, six items; the seventh follows the figure:

* **Question** the figure answers; **Prediction** made from the equations before the computation;
* **Axes and units**; **Traces** (what each curve or marker is, and which independent oracle it is compared with);
* **Assumptions** (with the label EXACT / DERIVED / MODEL / EMPIRICAL of each claim and the EXAMPLE values used);
* **Invalid inferences** (what the figure does **not** show);
* **Interpretation** (after the figure, checked against the prediction in the check block that follows it).

**Oracles** are independent of the code they check: exact rationals (`fractions.Fraction`), 60-digit decimals,
`scipy.integrate.quad` and `mpmath.quad` of densities, closed forms, an independent folding formula (`math.fmod`), a
two-point tone fit of the Stage 5 field, and direct calls of the lower blocks on the notebook's own grid. A module value
is never its own tolerance. **Tolerances** are DERIVED in the check text (rounding or quadrature error) or labelled
EMPIRICAL. **Random seeds** were fixed when the notebook was written and never changed after the first run; every
Monte Carlo hypothesis belongs to a family tested with a Bonferroni critical value at family-wise level $10^{-3}$.

Voltages of the Stage 6 scene are **EDUCATIONALLY SCALED** (audio-range carrier 1 kHz, propagation speed 1000 m/s): the
equations are those of the full-scale radar, the numbers are not a physical radar.
"""

# ====================================================================================================== PART 1
P1_INTRO = r"""
# Part 1 — the ideal quantizer (increment 7.1, `fmcwsim/adc.py`)

The quantizer maps a real voltage $v$ to an integer code $c=\lfloor v/\Delta+\tfrac12\rfloor$ (mid-tread rounding, **ties
round up**), clipped to $[c_{\min},c_{\max}]$; the reconstructed level is $v_q=c\Delta$ and the error is $e=v_q-v$.
*Bipolar* range: $FS=2V_{ref}$, codes $-2^{N-1}\ldots2^{N-1}-1$ (two's complement, Richards App. B.2.2, PDF pp. 846–847);
*unipolar*: $FS=V_{ref}$, codes $0\ldots2^N-1$. Hence the no-overload range is **asymmetric**: bipolar
$[-V_{ref}-\Delta/2,\;V_{ref}-\Delta/2)$. The most positive level is $V_{ref}-\Delta$.
"""

F11_MD = r"""
## F1.1 The transfer function, the error sawtooth and the saturation range

* **Question.** What exactly does the quantizer do at, around and outside the decision levels, and is the no-overload
  range symmetric?
* **Prediction.** The level is a staircase with steps of $\Delta=FS/2^N$; $|e|\le\Delta/2$ **exactly** inside
  $[L,U)$ with $L=(c_{\min}-\tfrac12)\Delta$, $U=(c_{\max}+\tfrac12)\Delta$; a sample **equal** to a decision level
  $(c+\tfrac12)\Delta$ gets code $c+1$ (ties up), so $v=U$ saturates and $v=L$ does not; bipolar $|L|-U=\Delta$.
* **Axes and units.** Top: input $v$ [V] against level $v_q$ [V]; bottom: input $v$ [V] against $e/\Delta$ [1]. EXAMPLE
  $N=3$, $V_{ref}=1$ V (so $\Delta$ is a power of two and every limit is an exact double), bipolar (left) and
  unipolar (right).
* **Traces.** Module output (blue); saturated samples (red); ideal $v_q=v$ (dotted); $L$ and $U$ (vertical dashed).
  Oracle (not drawn): an exact-rational quantizer `floor(Fraction(v)/Delta + 1/2)` applied to every one of the plotted
  points, which include every decision level and its two neighbouring doubles.
* **Assumptions.** EXACT claims (integer arithmetic on exactly representable values); the only floating-point operation
  per sample is `v/Delta`, exact here because $\Delta=2^{-k}$. EXAMPLE $N$, $V_{ref}$.
* **Invalid inferences.** Nothing here says an ADC behaves like this: no DNL / INL, offset, gain error, jitter or
  aperture is modelled; the laboratory ADC is UNKNOWN.
"""

P1_SETUP = r"""
PART = 'P1'
def exact_quantizer(v, n_bits, input_range, v_ref):
    # independent exact-rational mid-tread quantizer: code = floor(v/Delta + 1/2), ties up, then clip; (code, saturated)
    fs_ = 2 * Fraction(v_ref) if input_range == 'bipolar' else Fraction(v_ref)
    d = fs_ / 2 ** n_bits
    cmin, cmax = ((-(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1) if input_range == 'bipolar' else (0, 2 ** n_bits - 1))
    c = math.floor(Fraction(v) / d + Fraction(1, 2))
    return min(max(c, cmin), cmax), not (cmin <= c <= cmax)
"""

F11_CODE = r"""
N1, VREF1 = 3, 1.0
f11 = {}
fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.6), sharex='col')
for j, rng in enumerate(('bipolar', 'unipolar')):
    cfg = adc.ADCConfig(N1, VREF1, rng)
    d = cfg.step_v
    lo, hi = cfg.no_overload_range_v
    ties = np.array([(c + 0.5) * d for c in range(cfg.code_min - 2, cfg.code_max + 2)])
    x = np.unique(np.concatenate((np.linspace(lo - 0.5, hi + 0.5, 2001), ties, np.nextafter(ties, -np.inf),
                                  np.nextafter(ties, np.inf))))
    out = adc.quantize(x, cfg)
    orc = [exact_quantizer(float(v), N1, rng, VREF1) for v in x]
    f11[rng] = dict(cfg=cfg, x=x, out=out, orc=orc, ties=ties)
    a0, a1 = ax[0, j], ax[1, j]
    a0.plot(x, x, 'k:', lw=0.8, label='ideal $v_q=v$')
    a0.plot(x, out.level_v, '-', color='tab:blue', lw=1.3, label='quantizer level')
    sat = out.saturated
    a0.plot(x[sat], out.level_v[sat], '.', color='tab:red', ms=3, label='SATURATED')
    a1.plot(x, out.error_v / d, '-', color='tab:blue', lw=0.9)
    a1.plot(x[sat], out.error_v[sat] / d, '.', color='tab:red', ms=3)
    for a_ in (a0, a1):
        a_.axvline(lo, color='gray', ls='--', lw=0.8); a_.axvline(hi, color='gray', ls='--', lw=0.8)
        a_.grid(alpha=0.3)
    a1.axhline(0.5, color='k', lw=0.6, ls=':'); a1.axhline(-0.5, color='k', lw=0.6, ls=':')
    a0.set_ylabel('level $v_q$ [V]'); a1.set_ylabel('error $e/\\Delta$ [1]'); a1.set_xlabel('input $v$ [V]')
    a0.set_title(f'{rng}: N = {N1}, V_ref = {VREF1:g} V, $\\Delta$ = {d:g} V, L = {lo:g}, U = {hi:g}')
    a0.legend(fontsize=8, loc='upper left')
fig.suptitle('F1.1 SYNTHETIC - ideal mid-tread quantizer, EXAMPLE N and V_ref (laboratory ADC UNKNOWN); dashed = L and U', fontsize=9)
plt.tight_layout(); plt.show()
for rng in ('bipolar', 'unipolar'):
    cfg = f11[rng]['cfg']; lo, hi = cfg.no_overload_range_v
    print(f'{rng:9s} codes {cfg.code_min:3d} .. {cfg.code_max:3d} ({cfg.coding}); Delta = {cfg.step_v:g} V; no-overload [{lo:g}, {hi:g}) V; '
          f'most positive level {cfg.code_max * cfg.step_v:g} V = V_ref - Delta = {VREF1 - cfg.step_v:g} V')
"""

F11_INTERP = r"""
**Interpretation.** The module output coincides with the exact-rational quantizer at every plotted point, including the
decision levels and their neighbouring doubles. The error is a sawtooth of height $\Delta$ with $|e|\le\Delta/2$ inside
$[L,U)$; outside it the level is clipped to the extreme code and the error grows linearly (red). The range is
asymmetric: the bipolar quantizer can represent $-V_{ref}$ but only $V_{ref}-\Delta$; the unipolar range starts at
$-\Delta/2$, not at 0.
"""

F11_CHECKS = r"""
n0 = n_checks()
for rng in ('bipolar', 'unipolar'):
    r = f11[rng]; cfg, x, out, orc = r['cfg'], r['x'], r['out'], r['orc']
    d = cfg.step_v
    c_or = np.array([o[0] for o in orc]); s_or = np.array([o[1] for o in orc])
    chk(f'F1.1 {rng}: codes equal the exact-rational quantizer at all {x.size} points (all ties, +-1 ulp around each tie, saturation)',
        np.array_equal(out.codes, c_or), 'EXACT (7.1 vs Fraction)')
    chk(f'F1.1 {rng}: the saturation flag equals the exact flag at all points', np.array_equal(out.saturated, s_or), 'EXACT')
    chk(f'F1.1 {rng}: level = code x Delta exactly (Delta = FS/2^N is a power of two for V_ref = 1 V)',
        np.array_equal(out.level_v, out.codes * d), 'EXACT')
    inside = ~out.saturated
    chk(f'F1.1 {rng}: |e| <= Delta/2 inside the no-overload range (DERIVED: e = c Delta - v is ONE correctly rounded subtraction; '
        'rounding is monotone and Delta/2 is a double, so the computed |e| cannot exceed Delta/2)',
        np.all(np.abs(out.error_v[inside]) <= 0.5 * d), 'EXACT')
    lo, hi = cfg.no_overload_range_v
    chk(f'F1.1 {rng}: limits are (c_min - 1/2) Delta and (c_max + 1/2) Delta in exact rationals',
        Fraction(lo) == (cfg.code_min - Fraction(1, 2)) * Fraction(d) and Fraction(hi) == (cfg.code_max + Fraction(1, 2)) * Fraction(d), 'EXACT')
    ties = r['ties']
    below = adc.quantize(np.nextafter(ties, -np.inf), cfg).codes
    at = adc.quantize(ties, cfg).codes
    cs = np.arange(cfg.code_min - 2, cfg.code_max + 2)
    ok_up = np.where((cs + 1 <= cfg.code_max) & (cs + 1 >= cfg.code_min), at == cs + 1, True)
    ok_dn = np.where((cs >= cfg.code_min) & (cs <= cfg.code_max), below == cs, True)
    chk(f'F1.1 {rng}: a sample exactly on the decision level (c + 1/2) Delta gets code c + 1, one ulp below gets c (ties up)',
        np.all(ok_up) and np.all(ok_dn), 'EXACT')
    sat_hi = adc.quantize(np.array([hi, np.nextafter(hi, -np.inf), lo, np.nextafter(lo, -np.inf)]), cfg).saturated
    chk(f'F1.1 {rng}: v = U saturates, v just below U does not, v = L does not, v just below L does (half-open range)',
        list(sat_hi) == [True, False, False, True], 'EXACT')
b = f11['bipolar']['cfg']
chk('F1.1 bipolar range is asymmetric: |L| - U = Delta (exact rationals)',
    -Fraction(b.no_overload_range_v[0]) - Fraction(b.no_overload_range_v[1]) == Fraction(b.step_v), 'EXACT')
u = f11['unipolar']['cfg']
chk('F1.1 unipolar range starts at -Delta/2 (exact rationals)', Fraction(u.no_overload_range_v[0]) == -Fraction(u.step_v) / 2, 'EXACT')
ok_codes = True
for n_ in range(1, 13):
    cb, cu = adc.ADCConfig(n_, 1.0, 'bipolar'), adc.ADCConfig(n_, 1.0, 'unipolar')
    ok_codes &= (cb.code_min, cb.code_max, cu.code_min, cu.code_max) == (-(2 ** (n_ - 1)), 2 ** (n_ - 1) - 1, 0, 2 ** n_ - 1)
    ok_codes &= Fraction(cb.step_v) == Fraction(2, 2 ** n_) and Fraction(cu.step_v) == Fraction(1, 2 ** n_)
chk('F1.1 two\'s-complement and straight-binary code ranges and Delta = FS/2^N for N = 1..12 (exact rationals; Richards App. B.2.2, PDF p. 846-847)', ok_codes, 'EXACT')
report(n0)
"""

F12_MD = r"""
## F1.2 Resolution, and the full-scale-sine SQNR $6.02\,N+1.76$ dB

* **Question.** How does the SQNR of a (nearly) full-scale sine grow with the number of bits $N$, and how far is the
  measured value from the MODEL line $10\log_{10}(1.5\cdot4^N)=6.0206\,N+1.7609$ dB?
* **Prediction.** $+6.02$ dB per bit. The MODEL line is DERIVED from $P_s=A^2/2$ with $A=FS/2$ and $P_q=\Delta^2/12$.
  The measured SQNR deviates from it by a relative error-power deviation that shrinks with $A/\Delta$ (bound
  $0.5192\sqrt{\Delta/A}$, an EMPIRICAL inequality of increment 7.3), and the **full-scale** sine ($A=V_{ref}$)
  saturates its top half LSB, which adds a small clipping error.
* **Axes and units.** Left: $N$ [bits] against SQNR [dB]. Right: measured − model [dB] against $N$.
* **Traces.** MODEL line; measured with $A=V_{ref}$ (full scale, as in the text-book formula) and with
  $A=V_{ref}-\Delta$ (strictly no overload). Measured = `adc.measured_sqnr_db` over $M=2^{20}$ **equispaced-phase**
  samples $A\sin(2\pi(j+\tfrac12)/M)$ (exactly uniform phase, no commensurate sampling). Oracles: an exact rational
  evaluation of $1.5\cdot4^N$ and the Bessel-series error power of increment 7.3 (an independent DERIVATION).
* **Assumptions.** MODEL hypotheses of $\Delta^2/12$: error uniform, signal-independent, white, input spanning many
  LSB, not synchronized with the sampling (here phases equidistributed), no saturation (violated on purpose for
  $A=V_{ref}$). EXAMPLE $V_{ref}=1$ V.
* **Invalid inferences.** "SQNR = $6.02N+1.76$ dB" is not a property of an ADC: it is a MODEL for an ideal rounding
  quantizer and a sine that fills the range. It says nothing about ENOB, noise, distortion or any real converter.
"""

F12_CODE = r"""
M1 = 2 ** 20
th1 = TWO_PI * (np.arange(M1) + 0.5) / M1
s1 = np.sin(th1)
rows12 = []
for nb in range(2, 10):
    cfg = adc.ADCConfig(nb, 1.0)
    d = cfg.step_v
    for kind, A in (('full', 1.0), ('nover', 1.0 - d)):
        out = adc.quantize(A * s1, cfg)
        pe = float(np.mean(out.error_v ** 2))
        ps = float(np.mean(out.x_v ** 2))
        sm = AN.sine_sqnr_model(A, cfg)
        emax = 0.5 * d if A < cfg.no_overload_range_v[1] else A - cfg.code_max * d      # analytic max |e|
        emax_b = emax + A * math.pi / M1                                                    # |e| is A-Lipschitz in theta
        tol_mid = math.pi * emax_b * A / M1                                                 # DERIVED midpoint-rule bound
        ser = AN.sine_quantization_power_series_v2(A, cfg) if kind == 'nover' else None
        rows12.append(dict(n=nb, kind=kind, A=A, d=d, pe=pe, ps=ps, meas_db=adc.measured_sqnr_db(out), sat=out.n_saturated,
                           model=sm, tol_mid=tol_mid, series=ser))
Nn = np.arange(2, 10)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
ax[0].plot(Nn, [adc.full_scale_sine_sqnr_db(int(n)) for n in Nn], 'k-', label='MODEL $6.0206N+1.7609$')
for kind, mk, lab in (('full', 'o', 'measured, $A=V_{ref}$ (full scale)'), ('nover', 's', 'measured, $A=V_{ref}-\\Delta$ (no overload)')):
    r_ = [r for r in rows12 if r['kind'] == kind]
    ax[0].plot(Nn, [r['meas_db'] for r in r_], mk, mfc='none', label=lab)
    ax[1].plot(Nn, [r['meas_db'] - adc.full_scale_sine_sqnr_db(r['n']) for r in r_], mk + '-', mfc='none', label=lab)
r_ = [r for r in rows12 if r['kind'] == 'nover']
bd = np.array([r['model'].deviation_bound_rel for r in r_])
okb = bd < 1.0
ax[1].fill_between(Nn[okb], [10 * math.log10(1 - b) for b in bd[okb]], [10 * math.log10(1 + b) for b in bd[okb]], color='tab:gray', alpha=0.2,
                   label='EMPIRICAL bound $\\pm10\\log_{10}(1\\pm0.5192\\sqrt{\\Delta/A})$ (where < 1)')
ax[1].axhline(0, color='k', lw=0.6)
ax[0].set_xlabel('bits N'); ax[0].set_ylabel('SQNR [dB]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[1].set_xlabel('bits N'); ax[1].set_ylabel('measured - MODEL [dB]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
ax[0].set_title('F1.2 SQNR of a sine versus N'); ax[1].set_title('deviation from the MODEL line')
fig.suptitle('SYNTHETIC - ideal rounding quantizer, EXAMPLE V_ref = 1 V; M = 2^20 equispaced phases', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'N':>2s} {'Delta [V]':>11s} {'A/Delta':>8s} {'MODEL dB':>9s} {'meas A=Vref':>12s} {'meas A=Vref-D':>14s} {'model status (A=Vref-D)':>26s}")
for n_ in Nn:
    a = [r for r in rows12 if r['n'] == n_ and r['kind'] == 'full'][0]; b = [r for r in rows12 if r['n'] == n_ and r['kind'] == 'nover'][0]
    print(f"{n_:2d} {a['d']:11.4e} {b['A'] / b['d']:8.1f} {adc.full_scale_sine_sqnr_db(int(n_)):9.3f} {a['meas_db']:12.3f} {b['meas_db']:14.3f} {b['model'].status:>26s}")
"""

F12_INTERP = r"""
**Interpretation.** The measured SQNR rises by about 6.02 dB per bit and approaches the MODEL line as $A/\Delta$ grows.
At small $N$ the sine spans few LSB and the module's own status is `OUT_OF_VALIDITY`: this is a conservative
5 % empirical certification bound that **cannot certify** the uniform-error MODEL there; it does not say the MODEL is
poor. In the table the measured value is already within 0.09 dB of the MODEL line at $N=6$ and 0.005 dB at $N=7$
although those rows are still flagged `OUT_OF_VALIDITY`. With $A=V_{ref}$ the top half LSB of the sine saturates, so the measured value sits slightly
**below** the no-overload one: the textbook "full-scale sine" exceeds the two's-complement range by $\Delta/2$.
"""

F12_CHECKS = r"""
n0 = n_checks()
ok_f = True; ok_s = True; ok_m = True; vac = 0
for r in rows12:
    d, A = r['d'], r['A']
    sm = r['model']
    if r['kind'] == 'nover':
        ok_f &= (r['sat'] == 0)
        v_ser, trunc = r['series']
        ok_s &= abs(r['pe'] - v_ser) <= r['tol_mid'] + trunc
    else:
        ok_f &= (r['sat'] > 0)
    tol_m = sm.deviation_bound_rel * d * d / 12.0 + r['tol_mid']
    vac += int(sm.deviation_bound_rel >= 1.0)
    ok_m &= abs(r['pe'] - sm.error_power_v2) <= tol_m
chk('F1.2 no overload for A = V_ref - Delta (0 saturated samples) and overload for A = V_ref (> 0): the full-scale sine saturates', ok_f, 'EXACT (counts)')
chk('F1.2 measured error power = Bessel-series value (independent derivation, 7.3) within DERIVED midpoint-rule bound pi e_max A / M + series truncation '
    '(f = e^2 is continuous and A-Lipschitz-bounded: |f\'| <= 2 e_max A, so the midpoint average errs by <= (2 pi/M)(2 e_max A)/4 per unit)', ok_s, 'DERIVED')
chk(f'F1.2 measured error power within the 7.3 bound 0.5192 sqrt(Delta/A) Delta^2/12 of the MODEL (+ midpoint bound), both amplitudes; {vac} of {len(rows12)} points are vacuous (bound >= 1)',
    ok_m, 'EMPIRICAL (module inequality, grid-checked, not proven)')
exact_ok = all(abs(adc.full_scale_sine_sqnr_db(n_) - float(dec_db(Fraction(3, 2) * 4 ** n_))) <= 8 * EPS * abs(adc.full_scale_sine_sqnr_db(n_)) for n_ in range(1, 31))
chk('F1.2 MODEL line 6.0206 N + 1.7609 equals 10 log10(1.5 x 4^N) in exact rationals / 60-digit decimals for N = 1..30 (8 eps relative)', exact_ok, 'DERIVED / EXACT')
chk('F1.2 the constants: 10 log10(1.5) = 1.7609 and 20 log10(2) = 6.0206 (to the 4 decimals shown)',
    abs(10 * math.log10(1.5) - 1.7609) < 5e-5 and abs(20 * math.log10(2) - 6.0206) < 5e-5, 'DERIVED')
sl = (rows12[-1]['meas_db'] - [r for r in rows12 if r['n'] == 5 and r['kind'] == 'nover'][0]['meas_db']) / 4.0
b5 = [r for r in rows12 if r['n'] == 5 and r['kind'] == 'nover'][0]['model'].deviation_bound_rel
b9 = rows12[-1]['model'].deviation_bound_rel
slope_tol = (10 * math.log10(1 + b5) - 10 * math.log10(1 - min(b5, 0.99)) + 10 * math.log10(1 + b9) - 10 * math.log10(1 - b9)) / 4.0
chk(f'F1.2 measured slope between N = 5 and N = 9 (no overload) = {sl:.3f} dB/bit is 6.0206 within the sum of the two bound widths / 4 = {slope_tol:.3f} dB',
    abs(sl - 20 * math.log10(2)) <= slope_tol, 'EMPIRICAL (uses the module bound)')
report(n0)
"""

F13_MD = r"""
## F1.3 When the uniform-error model $\Delta^2/12$ holds and when it fails

* **Question.** For which inputs is the quantization error uniform on $[-\Delta/2,\Delta/2]$, signal-independent, with
  power $\Delta^2/12$, and for which inputs does this MODEL fail?
* **Prediction.** (i) A *busy* input (Gaussian, $\sigma=10\Delta$): uniform histogram, mean 0, $\mathrm{corr}(e,x)\approx0$,
  power ratio $\approx1$. (ii) A busy sine with uniform phase: ratio within a few percent. (iii) **Failures**, each with a
  closed form: a constant $0.3\Delta$ gives $e=-0.3\Delta$ and ratio $12(0.3)^2=1.08$; a sine of amplitude $0.3\Delta$
  never reaches a decision level, $e=-x$ exactly, $\mathrm{corr}(e,x)=-1$, ratio $6(A/\Delta)^2=0.54$; a sine **sampled
  coherently** at $f_s/4$ with $A=1000.37\Delta$ sees only the samples $0,\pm A$: ratio $12\cdot0.37^2/2=0.8214$.
* **Axes and units.** Left: histogram of $e/\Delta$ against the uniform density; middle: $P_e/(\Delta^2/12)$ [1] per
  case, measured against the closed form; right: $\mathrm{corr}(e,x)$ [1].
* **Traces.** Measured (bars / markers) and independent closed forms (black ticks). Gaussian: $n=2\cdot10^5$ draws,
  seed 20261127, mean level $0.37\Delta$. Oracles: a $\chi^2$ test of uniformity (critical value at level $10^{-3}/3$), the
  standard error $\Delta/\sqrt{12n}$ of the mean error and $1/\sqrt n$ of the correlation (independence of $e$ and $x$
  is accurate to $\exp(-2\pi^2\sigma^2/\Delta^2)\approx10^{-860}$ here).
* **Assumptions.** EXAMPLE $N=14$, $V_{ref}=1$ V ($\Delta=2^{-13}$ V). The uniform-error claim is a MODEL (Richards App.
  B.2.2 calls it commonly assumed); the closed forms of the failures are EXACT.
* **Invalid inferences.** The Gaussian case does not prove the model for any signal; the failure cases are exact
  counter-examples, not typical ADC behaviour. Nothing says a real converter's error is uniform.
"""

F13_CODE = r"""
cfg13 = adc.ADCConfig(14, 1.0)
d13 = cfg13.step_v
n13 = 200_000
rng13 = np.random.default_rng(20261127)
xg = 0.37 * d13 + 10.0 * d13 * rng13.standard_normal(n13)
og = adc.quantize(xg, cfg13)
hist13, edges13 = np.histogram(og.error_v / d13, bins=20, range=(-0.5, 0.5))
chi2_13 = float(np.sum((hist13 - n13 / 20) ** 2 / (n13 / 20)))
# busy sine, uniform phase (midpoint nodes)
Ms = 2 ** 18
xs = 300.37 * d13 * np.sin(TWO_PI * (np.arange(Ms) + 0.5) / Ms)
os_ = adc.quantize(xs, cfg13)
# DC and tiny sine (golden-ratio phases) and coherent f_s/4 sine
nd = 200_000
phi = (math.sqrt(5.0) - 1.0) / 2.0
x_dc = np.full(nd, 0.3 * d13)
o_dc = adc.quantize(x_dc, cfg13)
x_tn = 0.3 * d13 * np.sin(TWO_PI * phi * np.arange(nd) + 0.3)
o_tn = adc.quantize(x_tn, cfg13)
A_co = (1000 + 0.37) * d13
x_co = np.tile(np.array([0.0, A_co, 0.0, -A_co]), nd // 4)
o_co = adc.quantize(x_co, cfg13)
cases13 = [('Gaussian\n$\\sigma=10\\Delta$', og), ('sine 300.37$\\Delta$\nuniform phase', os_), ('constant\n$0.3\\Delta$', o_dc),
           ('sine 0.3$\\Delta$', o_tn), ('sine 1000.37$\\Delta$\ncoherent $f_s/4$', o_co)]
pe13 = [float(np.mean(o.error_v ** 2)) / (d13 * d13 / 12.0) for _, o in cases13]
fr_dc = Fraction(0.3 * d13) / Fraction(d13)
fr_co = Fraction(A_co) / Fraction(d13) - 1000
closed13 = [1.0, None, float(12 * fr_dc ** 2), float(6 * fr_dc ** 2), float(6 * fr_co ** 2)]       # None: no closed form (equidistributed estimate)
def corr13(o):
    return float(np.corrcoef(o.x_v, o.error_v)[0, 1]) if np.std(o.error_v) > 0 and np.std(o.x_v) > 0 else float('nan')
cx13 = [corr13(o) for _, o in cases13]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1.3, 1]))
ax[0].bar(0.5 * (edges13[:-1] + edges13[1:]), hist13 / n13 * 20, width=0.05, color='tab:blue', alpha=0.8)
ax[0].axhline(1.0, color='k', lw=0.8); ax[0].set_xlabel('$e/\\Delta$'); ax[0].set_ylabel('density relative to uniform [1]')
ax[0].set_title(f'Gaussian $\\sigma=10\\Delta$: $\\chi^2_{{19}}$ = {chi2_13:.1f}'); ax[0].set_ylim(0, 1.4)
ax[1].bar(range(5), pe13, color=['tab:blue', 'tab:blue', 'tab:red', 'tab:red', 'tab:red'], alpha=0.8)
for i_, cf in enumerate(closed13):
    if cf is not None:
        ax[1].plot([i_ - 0.4, i_ + 0.4], [cf, cf], 'k-', lw=2)
ax[1].axhline(1.0, color='gray', ls='--', lw=0.8); ax[1].set_xticks(range(5)); ax[1].set_xticklabels([c[0] for c in cases13], fontsize=7)
ax[1].set_ylabel('$P_e/(\\Delta^2/12)$ [1]'); ax[1].set_title('error power relative to the MODEL (black = closed form)')
ax[2].bar(range(5), [0.0 if math.isnan(c) else c for c in cx13], color=['tab:blue', 'tab:blue', 'tab:red', 'tab:red', 'tab:red'], alpha=0.8)
ax[2].set_xticks(range(5)); ax[2].set_xticklabels(['G', 'sine', 'DC', 'tiny', 'coh.'], fontsize=8); ax[2].set_ylabel('corr(e, x) [1]')
ax[2].set_ylim(-1.1, 1.1); ax[2].set_title('independence of the error (NaN shown as 0)')
for a_ in ax: a_.grid(alpha=0.3)
fig.suptitle('F1.3 SYNTHETIC - uniform-error MODEL: holds for busy inputs, fails for constant, tiny and coherent ones (EXAMPLE N = 14)', fontsize=9)
plt.tight_layout(); plt.show()
print(f'Gaussian: chi2 = {chi2_13:.2f} (19 dof), mean e/Delta = {np.mean(og.error_v) / d13:+.2e}, corr(e,x) = {cx13[0]:+.2e}')
for (lab, o), p_, cf, cx in zip(cases13, pe13, closed13, cx13):
    print(f"{lab.replace(chr(10), ' '):38s} P_e/(Delta^2/12) = {p_:8.4f}   closed form: {('%.4f' % cf) if cf is not None else 'none (estimate)':>15s}   corr(e,x) = {cx:+.4f}   saturated {o.n_saturated}")
"""

F13_INTERP = r"""
**Interpretation.** For a busy input the error histogram is flat, uncorrelated with the input, with power
$\Delta^2/12$: this is the regime in which the MODEL is useful. The three red cases are exact counter-examples: a
constant or tiny signal never crosses a decision level, so the error is a deterministic function of the input
(correlation $-1$ for the tiny sine); a coherently sampled sine sees only a few distinct values, so the error power
depends on the fractional part of $A/\Delta$ (0.8214 here) and not on $\Delta^2/12$. The MODEL therefore needs an input
that spans many LSB and is **not synchronized** with the sampling.
"""

F13_CHECKS = r"""
n0 = n_checks()
z13 = bonf_z(2)
chi_crit = float(stats.chi2.isf(1.0e-3 / 3.0, 19))
chk(f'F1.3 Gaussian sigma = 10 Delta: error histogram uniform, chi2 = {chi2_13:.1f} < critical {chi_crit:.1f} (19 dof, level 1e-3/3)', chi2_13 < chi_crit, 'statistical (seed fixed)')
se_mean = d13 / math.sqrt(12.0 * n13)
chk(f'F1.3 Gaussian: mean error {np.mean(og.error_v) / d13:+.2e} Delta within {z13:.2f} standard errors Delta/sqrt(12 n)', abs(np.mean(og.error_v)) <= z13 * se_mean, 'statistical (seed fixed)')
chk(f'F1.3 Gaussian: corr(e, x) = {cx13[0]:+.2e} within {z13:.2f}/sqrt(n) of 0', abs(cx13[0]) <= z13 / math.sqrt(n13), 'statistical (seed fixed)')
chk(f'F1.3 Gaussian: error power ratio {pe13[0]:.4f} = 1 within {z13:.2f} standard errors (SE of the mean of e^2: Delta^2 sqrt(1/180 n) / (Delta^2/12))',
    abs(pe13[0] - 1.0) <= z13 * 12.0 * math.sqrt(1.0 / (180.0 * n13)), 'statistical (seed fixed)')
chk('F1.3 constant 0.3 Delta: e = -0.3 Delta exactly and P_e/(Delta^2/12) = 12 (0.3)^2 = 1.08 (exact rational of the double)',
    np.array_equal(o_dc.error_v, np.full(nd, -float(fr_dc) * d13)) and abs(pe13[2] - closed13[2]) <= 64 * EPS * closed13[2], 'EXACT (64 eps: pairwise summation of 2e5 equal terms)')
chk('F1.3 sine 0.3 Delta: never reaches a decision level: e = -x exactly, so corr(e, x) = -1 (to 64 eps)',
    np.array_equal(o_tn.error_v, -x_tn) and abs(cx13[3] + 1.0) <= 64 * EPS, 'EXACT (64 eps for the covariance / std roundings)')
tol_tn = 1.0 / (nd * abs(math.sin(TWO_PI * phi)))
chk(f'F1.3 sine 0.3 Delta: P_e/(Delta^2/12) = {pe13[3]:.5f} = 6 (0.3)^2 = 0.54 within {tol_tn:.1e} relative '
    '(DERIVED: |mean sin^2 - 1/2| <= 1/(2 n |sin 2 pi phi|) from the geometric sum of exp(i 4 pi phi k))',
    abs(pe13[3] / 0.54 - 1.0) <= tol_tn + 64 * EPS, 'DERIVED')
chk(f'F1.3 coherent f_s/4 sine A = 1000.37 Delta: P_e/(Delta^2/12) = {pe13[4]:.6f} = 12 (0.37)^2 / 2 = {closed13[4]:.6f} (exact rational of the double), NOT 1',
    abs(pe13[4] - closed13[4]) <= 64 * EPS * closed13[4] and abs(pe13[4] - 1.0) > 0.1, 'EXACT (64 eps: pairwise summation)')
bd13 = AN.sine_sqnr_model(300.37 * d13, cfg13).deviation_bound_rel
tol13 = math.pi * (0.5 * d13 + 300.37 * d13 * math.pi / Ms) * 300.37 * d13 / Ms / (d13 * d13 / 12.0)
chk(f'F1.3 busy sine (A = 300.37 Delta, uniform phase): P_e/(Delta^2/12) = {pe13[1]:.4f} within the 7.3 bound {bd13:.3f} + midpoint bound {tol13:.1e}',
    abs(pe13[1] - 1.0) <= bd13 + tol13, 'EMPIRICAL (module bound)')
report(n0)
"""

P1_CHECK_MD = r"""
## Check block (Part 1)
"""

P1_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P1")} checks (Part 1)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P1') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P1'), 'a Part 1 check failed'
"""

P1_SUMMARY = r"""
## Part 1 summary

| Topic | Status (SYNTHETIC; EXAMPLE parameters) |
|---|---|
| Mid-tread rounding, ties up, saturation, two's-complement / straight-binary codes, asymmetric no-overload range | EXACT; equal to an exact-rational quantizer on every tested point |
| $|e|\le\Delta/2$ inside $[L,U)$ | EXACT |
| $\Delta^2/12$ and $6.02N+1.76$ dB for a sine | MODEL (DERIVED from the uniform-error assumption); accurate for busy, non-synchronized inputs; **fails** for constant, tiny and coherently sampled inputs and under saturation |
| **Not shown** | DNL / INL, offset, gain error, jitter, aperture, dither, ENOB, any laboratory ADC (UNKNOWN) |
"""


# ====================================================================================================== PART 2
P2_INTRO = r"""
# Part 2 — sampling the Stage 6 output (increment 7.2, `fmcwsim/stage7.py`)

`stage7.simulate(cfg6, fs, n, t0, adc_cfg)` evaluates the Stage 6 output at $t_k=t_0+k/f_s$ (the **ideal instantaneous
sampler** applied to the Stage 6 propagation) and quantizes it with the Part 1 quantizer. It composes existing blocks and
adds no scientific algorithm of its own; aliasing happens **at the sampler**, not in the quantizer. A real route has one
ADC; an I/Q scene is two **independent real** ADCs on $i$ and $q$.

**Scene (EXAMPLE, EDUCATIONALLY SCALED; the scene of the Stage 6 integration tests).** $c=1000$ m/s, carrier
$f_0=1$ kHz, sawtooth $B=4$ kHz in $T_c=10$ ms, one stationary target at 1 m, receiver and LO path delays 0.25 ms and
0.1 ms: $|f_b|=S(2R/c+\tau_{rx}-\tau_{LO})=4\cdot10^5\cdot2.15\cdot10^{-3}=860$ Hz. With a **unity** IF chain the Stage 6
output is exactly the Stage 5 difference field, which inside the first ramp window $[2.25,10.1)$ ms is a **pure tone**:
it can be fitted from two instants of the Stage 5 field alone, an oracle independent of Stage 6 and Stage 7.
"""

P2_SETUP = r"""
PART = 'P2'
C_S = 1000.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('LNA', 20.0), rc.RxStage.from_db('cable', -3.0),
                                         rc.RxStage('1:4 transformer', 1.0, r_out_ohm=200.0),
                                         rc.RxStage('phase stage', 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_aperture')
MULT = mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5)
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
F0, BW, TC = 1.0e3, 4.0e3, 10e-3
S_CH = BW / TC
LP500 = F.design('butterworth', 4, 500.0)

def cfg5(targets=((1.0, 0.0),), iq=None, kind='sawtooth'):
    w = wf.make_waveform(wf.example_scaled(kind))
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, tuple(s3.TargetSpec(R, v) for R, v in targets),
                                                c=C_S, delay_model='exact'), antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, MULT, iq, md.DelayConfig(TAU_RX, TAU_LO), ml.LeakageConfig())

def fb_of(R):
    return S_CH * (2.0 * R / C_S + TAU_RX - TAU_LO)           # closed form re-derived here
UNITY = CAS.IFChain()
CFG_UNITY = S6.Stage6Config(chain=UNITY, stage5=cfg5())
ADC8 = adc.ADCConfig(8, 8.0)                                   # V_ref = 8 V, N = 8, Delta = 1/16 V (EXAMPLE)
F_B = fb_of(1.0)
F_B_DECL = 860.0                                               # the closed form rounded: |f_b| = 860 Hz (declared where Stage 6 has no AAF analysis)
T0 = 2.5e-3
S0_WIN, S1_WIN = 2.0 * 1.0 / C_S + TAU_RX, TC + TAU_LO         # pure-tone window [2.25 ms, 10.1 ms)
X_TOL = 1e-9

def cfg_aaf(fs, chain=LP500, extra=(), tol=1.0e3, rng=1.0):
    # LP500 chain + AAF declaration at the SAME f_s (an input of Stage 6); tol = refusal threshold of the certified bound
    return S6.Stage6Config(chain=chain, stage5=cfg5(), output_tolerance_v=tol,
                           aaf=S6.AAFSpec(fs_hz=fs, band_of_interest_hz=(0.0, 400.0), range_of_interest_m=rng,
                                          extra_components=tuple(extra)))
def grid(fs, n, t0=T0):
    return t0 + np.arange(n, dtype=float) / fs                 # the float expression of if_aaf.ideal_sample, re-stated
def n_in_window(fs, t0=T0):
    return int((S1_WIN - 2e-4 - t0) * fs)                      # every sample inside the pure-tone window (0.2 ms margin)
def eq_nan(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
def tone_fit(f, ta=4.0e-3):
    # x(t) = a cos(w t) + b sin(w t) solved EXACTLY from the Stage 5 difference field at two instants a quarter period apart
    # (det = sin(pi/2) = 1) and checked on a third instant: an oracle that does not use Stage 6 or Stage 7
    w = TWO_PI * f
    tb = ta + 0.25 / f
    tc = 5.0e-3
    dv = s5.simulate(CFG_UNITY.stage5, np.array([ta, tb, tc])).difference_v
    Mx = np.array([[math.cos(w * ta), math.sin(w * ta)], [math.cos(w * tb), math.sin(w * tb)]])
    a, b = np.linalg.solve(Mx, dv[:2])
    assert abs(a * math.cos(w * tc) + b * math.sin(w * tc) - dv[2]) <= 1e-9
    return float(a), float(b), float(math.hypot(a, b)), float(math.atan2(-b, a))
A_FIT, B_FIT, AMP, PHI = tone_fit(F_B)
def fold_indep(f, fs):
    # independent folding formula: r = fmod(f, fs); alias = r if r < fs/2 else fs - r; 'upper' (inverted zone) iff r >= fs/2
    r = math.fmod(f, fs)
    up = r >= 0.5 * fs
    return (fs - r if up else r), up
def alias_reference(fs, n, t0=T0, sign=None, f=F_B):
    # x_k = A cos(2 pi f_a k / f_s + s theta_0), theta_0 = 2 pi f t0 + phi, s = -1 in the inverted (even) zones (if_aaf phase rule re-derived)
    fa, up = fold_indep(f, fs)
    s = (-1.0 if up else 1.0) if sign is None else sign
    th0 = TWO_PI * f * t0 + PHI
    k = np.arange(n)
    return AMP * np.cos(TWO_PI * fa * k / fs + s * th0), fa, up
print(f'closed-form beat |f_b| = S (2R/c + tau_rx - tau_lo) = {F_B:.9f} Hz (declared where needed: {F_B_DECL:g} Hz); tone amplitude from the two-point fit {AMP:.6f} V, phase {PHI:+.6f} rad')
"""

F21_MD = r"""
## F2.1 Sampling an 860 Hz beat at five sampling rates

* **Question.** What do the samples and the codes of a beat tone look like when $f_s$ is far above, at, and below
  $2f_{b,\max}$, and are they exactly the samples of the **alias** tone?
* **Prediction.** $f_s=4000$ and $2100$ Hz: Nyquist SATISFIED, the sampled tone is the 860 Hz tone. $f_s=1720$ Hz
  ($=2f_{b,\max}$): SATISFIED in the non-strict sense only, the beat sits exactly at $f_s/2$. $f_s=1300$ Hz:
  VIOLATED, the beat folds to $f_s-860=440$ Hz (zone 2, **inverted**). $f_s=800$ Hz: VIOLATED, folds to
  $860-800=60$ Hz (zone 3, not inverted). The codes are those of the alias tone
  $A\cos(2\pi f_ak/f_s+s\theta_0)$ with $s=-1$ in even zones.
* **Axes and units.** Time [ms] against voltage [V] at the output of the unity IF chain; one panel per $f_s$.
* **Traces.** True 860 Hz tone (gray, from the Stage 5 two-point fit); alias tone (green dashed); Stage 7 samples
  (blue dots); quantized levels (red crosses; ADC EXAMPLE $N=8$, $V_{ref}=8$ V, $\Delta=1/16$ V). Oracles: the direct
  call `stage6.simulate` on the notebook's own grid, the tone fit, the independent fold `math.fmod`, exact rationals.
* **Assumptions.** Ideal instantaneous sampler (no jitter, no aperture). The unity chain has a negligible analog error
  bound ($\sim10^{-11}$ V), so these are the **exact-aliasing** cases; a real low-pass chain at a coarse $f_s$ has a large
  certified bound (reported below). $f_{b,\max}=860$ Hz is DECLARED (the unity chain has no anti-alias block, so Stage 6
  provides none): EXAMPLE.
* **Invalid inferences.** SATISFIED does not mean the output is alias-free (F2.3). Below Nyquist the codes are valid
  codes of a **different** signal: nothing in them identifies the true beat frequency. No statement about a real ADC clock.
"""

F21_CODE = r"""
FS_LIST = (4000.0, 2100.0, 1720.0, 1300.0, 800.0)
f21 = {}
tf = np.linspace(T0, S1_WIN - 2e-4, 800)
x_cont = A_FIT * np.cos(TWO_PI * F_B * tf) + B_FIT * np.sin(TWO_PI * F_B * tf)
th0_ = TWO_PI * F_B * T0 + PHI
fig, ax = plt.subplots(len(FS_LIST), 1, figsize=(11, 2.4 * len(FS_LIST)), sharex=True)
for a_, fs in zip(ax, FS_LIST):
    n = n_in_window(fs)
    r7 = S7.simulate(CFG_UNITY, fs, n, T0, ADC8, declared_fb_max_hz=F_B_DECL)
    ch = r7.channel('real')
    xref, fa, up = alias_reference(fs, n)
    f21[fs] = dict(r7=r7, n=n, xref=xref, fa=fa, upper=up)
    a_.plot(tf * 1e3, x_cont, '-', color='0.65', lw=1.0, label=f'true beat {F_B:.0f} Hz')
    a_.plot(tf * 1e3, AMP * np.cos(TWO_PI * fa * (tf - T0) + (-1.0 if up else 1.0) * th0_), '--', color='tab:green', lw=1.0, label=f'alias tone {fa:.1f} Hz')
    a_.plot(r7.grid.t_s * 1e3, ch.x_v, 'o', color='tab:blue', ms=4, label='samples')
    a_.plot(r7.grid.t_s * 1e3, ch.level_v, 'x', color='tab:red', ms=6, label='quantized level')
    nq = r7.nyquist
    zone = int(nq.fb_max_alias.zone)
    a_.set_title(f'f_s = {fs:g} Hz: f_s/(2 f_b,max) = {nq.margin_ratio:.3f}; Nyquist {nq.status}{" (AT BOUNDARY)" if nq.at_boundary else ""}; '
                 f'beat folds to {float(nq.fb_max_alias.alias_hz):.1f} Hz (zone {zone}{", inverted" if bool(nq.fb_max_alias.inverted) else ""})', fontsize=8.5)
    a_.set_ylabel('V'); a_.grid(alpha=0.3)
ax[0].legend(fontsize=7, ncol=4, loc='upper right'); ax[-1].set_xlabel('t [ms]')
fig.suptitle('F2.1 SYNTHETIC - Stage 6 output (unity chain, EXAMPLE scaled scene) sampled at t0 + k/f_s and quantized (EXAMPLE N = 8)', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'f_s [Hz]':>9s} {'n':>3s} {'f_s/2fb':>8s} {'status':>10s} {'alias [Hz]':>11s} {'zone':>5s} {'inverted':>9s}  first codes")
for fs in FS_LIST:
    r7 = f21[fs]['r7']; nq = r7.nyquist
    print(f"{fs:9.0f} {f21[fs]['n']:3d} {nq.margin_ratio:8.4f} {nq.status:>10s} {float(nq.fb_max_alias.alias_hz):11.3f} {int(nq.fb_max_alias.zone):5d} {str(bool(nq.fb_max_alias.inverted)):>9s}  {r7.channel('real').codes[:7].tolist()}")
r_lp = S7.simulate(cfg_aaf(1300.0), 1300.0, 9, T0, ADC8)
cl_ = r_lp.channel('real')
print(f"\nSame scene through the REAL low-pass chain (Butterworth-4, f_c = 500 Hz) at f_s = 1300 Hz, with the Stage 6 AAF analysis: f_b,max = {r_lp.nyquist.fb_max_hz:.9f} Hz "
      f"({r_lp.nyquist.fb_max_source}); certified analog bound of the samples {cl_.analog_error_bound_max_v:.3g} V = {cl_.bound_over_half_lsb:.0f} x Delta/2.")
print('warning issued:', [w for w in r_lp.warnings if 'NOT certified' in w][:1])
"""

F21_INTERP = r"""
**Interpretation.** Each sample sequence is **exactly** the sequence of the alias tone: above $2f_{b,\max}$ the alias is
the beat itself; at the boundary the beat sits at $f_s/2$ and the alternating samples have a phase-dependent amplitude
(F2.2); below it the codes belong to a tone of 440 Hz (inverted: the sign of the phase advance is reversed) or 60 Hz.
Through a **real** low-pass chain at a coarse $f_s$ the certified bound of the samples is hundreds of half-LSBs: the
module reports it and warns that individual codes are not certified, instead of hiding it.
"""

F21_CHECKS = r"""
n0 = n_checks()
for fs in FS_LIST:
    d_ = f21[fs]; r7 = d_['r7']; n = d_['n']; ch = r7.channel('real')
    t = grid(fs, n)
    r6 = S6.simulate(CFG_UNITY, t)
    chk(f'F2.1 f_s = {fs:g}: samples are bit-identical to stage6.simulate evaluated at the notebook\'s own instants t0 + k/f_s',
        eq_nan(ch.x_v, r6.output_v) and np.array_equal(r7.grid.t_s, t), 'EXACT')
    chk(f'F2.1 f_s = {fs:g}: samples equal the pure tone fitted from the Stage 5 field within {X_TOL:g} V '
        '(DERIVED: phases <= 60 rad, double rounding ~1e-13 rad x A ~ 6 V ~ 1e-12 V; >1000x margin)',
        np.max(np.abs(ch.x_v - (A_FIT * np.cos(TWO_PI * F_B * t) + B_FIT * np.sin(TWO_PI * F_B * t)))) <= X_TOL, 'DERIVED')
    q = d_['xref'] / ADC8.step_v
    tie_dist = np.abs(q - np.floor(q) - 0.5) * ADC8.step_v
    chk(f'F2.1 f_s = {fs:g}: codes equal the codes of the independent alias tone (all reference samples > 100 x {X_TOL:g} V from a decision level)',
        np.array_equal(ch.codes, adc.quantize(d_['xref'], ADC8).codes) and tie_dist.min() > 100 * X_TOL, 'EXACT')
    chk(f'F2.1 f_s = {fs:g}: Nyquist status = exact rational comparison Fraction(f_s) >= 2 Fraction(f_b,max)',
        (r7.nyquist.status == 'SATISFIED') == (Fraction(fs) >= 2 * Fraction(F_B_DECL)), 'EXACT')
    al = AAF.alias_frequency(F_B, fs)
    chk(f'F2.1 f_s = {fs:g}: if_aaf.alias_frequency = independent fmod fold within 1e-9 Hz (fold arithmetic ~1e-13 Hz) and the inversion flag = (fmod >= f_s/2)',
        abs(float(al.alias_hz) - d_['fa']) <= 1e-9 and bool(al.inverted) == d_['upper'], 'DERIVED')
    if d_['upper'] and not np.isclose(fs, 2 * F_B):
        wrong, _, _ = alias_reference(fs, n, sign=1.0)
        chk(f'F2.1 f_s = {fs:g}: discriminating: the NON-inverted alias would give other codes', not np.array_equal(ch.codes, adc.quantize(wrong, ADC8).codes), 'discriminating')
    chk(f'F2.1 f_s = {fs:g}: no saturated sample (|tone| = {AMP:.3f} V < U = {ADC8.no_overload_range_v[1]:.3f} V)', ch.n_saturated == 0, 'EXACT')
chk('F2.1 Stage 6 derived f_b,max (LP500 chain with AAF analysis) equals the closed form 860 Hz within 1e-9 relative (DERIVED: a few roundings)',
    abs(r_lp.nyquist.fb_max_hz - F_B) <= 1e-9 * F_B and r_lp.nyquist.fb_max_source.startswith('Stage 6 fb_max'), 'DERIVED')
chk('F2.1 a real low-pass chain at f_s = 1300 Hz: VIOLATED reported, certified bound > Delta/2 reported with a warning (never hidden)',
    r_lp.nyquist.status == 'VIOLATED' and cl_.analog_error_bound_max_v > 0.5 * ADC8.step_v and any('NOT certified' in w for w in r_lp.warnings)
    and any('NYQUIST VIOLATED' in w for w in r_lp.warnings), 'EXACT (flags)')
report(n0)
"""

F22_MD = r"""
## F2.2 The folding map, its sample-level identity, and the boundary $f=f_s/2$

* **Question.** For a fixed $f_s$, at which frequency does a tone of true frequency $f$ appear, is the folded tone
  **sample-for-sample** the same sequence, and what happens exactly at $f=f_s/2$?
* **Prediction.** Alias $=|f-m f_s|$ folded into $[0,f_s/2]$: a triangle wave of slope $\pm1$ with corners at
  multiples of $f_s/2$; zone $k=\lfloor f/(f_s/2)\rfloor+1$, inverted in even zones. $\cos(2\pi fk/f_s+\theta)=
  \cos(2\pi f_ak/f_s+s\theta)$ for every $k$, $s=-1$ in even zones (to rounding). At $f=f_s/2$ the samples are
  $(-1)^kA\cos\theta$: the amplitude depends on the phase and can vanish.
* **Axes and units.** (a) $f$ [Hz] (0–4 $f_s$) against alias [Hz], EXAMPLE $f_s=1000$ Hz; (b) sample index against
  voltage [V] for a tone exactly at $f_s/2$ with three phases; (c) $f$ [Hz] against the largest sample-level difference
  [1] between the true tone and its alias over 64 samples (log).
* **Traces.** (a) `if_aaf.alias_frequency` (line) and the independent `math.fmod` fold (markers, every 50th point);
  (b) amplitude $A=$ the 860 Hz tone amplitude; (c) 801 equispaced frequencies plus every multiple of $f_s/2$.
* **Assumptions.** Ideal sampler; unit-amplitude cosine of phase $\theta=0.7$ rad in (c). EXACT identities;
  floating-point tolerance DERIVED below.
* **Invalid inferences.** The map holds for the **sampler**; it says nothing about how much of a real component survives
  the analog chain before the sampler (that is the finite $|H(f)|$ of F2.3). It does not identify which of the infinitely
  many frequencies with the same alias was present.
"""

F22_CODE = r"""
fs_m = 1000.0
fm = np.linspace(0.0, 4.0 * fs_m, 4001)
fold_ind = np.array([fold_indep(x, fs_m)[0] for x in fm])
alias_mod = np.array([float(AAF.alias_frequency(x, fs_m).alias_hz) for x in fm])
zone_mod = np.array([int(AAF.alias_frequency(x, fs_m).zone) for x in fm])
kk = np.arange(24)
bnd = {}
for th_ in (0.0, math.pi / 4, math.pi / 2):
    xb = AMP * np.cos(math.pi * kk + th_)
    bnd[th_] = (xb, adc.quantize(xb, ADC8))
fr = np.unique(np.concatenate((np.linspace(0.0, 4000.0, 801), fs_m * np.arange(0, 9) / 2.0)))
kf = np.arange(64)
TH_T = 0.7
err_id = np.zeros(fr.size)
for i_, f_ in enumerate(fr):
    fa_, up_ = fold_indep(float(f_), fs_m)
    xa = np.cos(TWO_PI * f_ * kf / fs_m + TH_T)
    xb_ = np.cos(TWO_PI * fa_ * kf / fs_m + (-1.0 if up_ else 1.0) * TH_T)
    err_id[i_] = np.max(np.abs(xa - xb_))
fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.2))
ax[0].plot(fm, alias_mod, '-', color='tab:blue', label='if_aaf.alias_frequency')
ax[0].plot(fm[::50], fold_ind[::50], 'o', mfc='none', color='tab:orange', ms=4, label='independent fmod fold')
for m_ in range(0, 9):
    ax[0].axvline(m_ * fs_m / 2, color='gray', lw=0.5, ls=':')
ax[0].axvline(F_B, color='tab:green', ls='--', lw=0.8); ax[0].text(F_B + 30, 20, '860 Hz', color='tab:green', fontsize=8)
ax[0].set_xlabel('true frequency f [Hz]'); ax[0].set_ylabel('alias [Hz]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('(a) alias of a tone sampled at f_s = 1000 Hz (EXAMPLE)')
for (th_, (xb, ob)), c_ in zip(bnd.items(), ('tab:blue', 'tab:orange', 'tab:red')):
    ax[1].plot(kk, xb, 'o-', color=c_, ms=3, lw=0.8, label=f'$\\theta$ = {th_:.2f} rad: max |x| = {np.max(np.abs(xb)):.3f} V, codes {sorted(set(ob.codes.tolist()))}')
ax[1].set_xlabel('sample k'); ax[1].set_ylabel('V'); ax[1].legend(fontsize=6.5); ax[1].grid(alpha=0.3)
ax[1].set_title('(b) a tone exactly at f_s/2: amplitude A|cos $\\theta$|')
ax[2].semilogy(fr, np.maximum(err_id, 1e-18), '.', ms=3, color='tab:blue')
tol_id = 16 * EPS * (TWO_PI * fr.max() * kf.max() / fs_m + 1.0)
ax[2].axhline(tol_id, color='tab:red', ls='--', lw=0.8, label=f'DERIVED tolerance {tol_id:.1e}')
ax[2].set_xlabel('true frequency f [Hz]'); ax[2].set_ylabel('max |true - alias| over 64 samples [1]'); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
ax[2].set_title('(c) sample-level identity of tone and alias')
fig.suptitle('F2.2 SYNTHETIC - the folding map of the ideal sampler (EXAMPLE f_s)', fontsize=9)
plt.tight_layout(); plt.show()
print(f'max |true - alias| over the whole sweep: {err_id.max():.2e} (tolerance {tol_id:.2e}); module fold vs independent fold: max difference {np.max(np.abs(alias_mod - fold_ind)):.2e} Hz')
b_ = AAF.alias_frequency(0.5 * fs_m, fs_m)
print(f'boundary f = f_s/2: if_aaf places it in zone {int(b_.zone)} with alias {float(b_.alias_hz):g} Hz (inverted {bool(b_.inverted)})')
"""

F22_INTERP = r"""
**Interpretation.** The module's fold equals the independent formula over the whole sweep, and a tone of frequency $f$
produces, sample for sample, the same sequence as its alias (with the phase reversed in even zones) to rounding. At the
boundary the samples alternate in sign with amplitude $A|\cos\theta|$: for $\theta=\pi/2$ **every code is 0** although the
tone has amplitude 6 V. $f_s=2f_{b,\max}$ exactly is therefore not a safe design point; only $f_s>2f_{b,\max}$ is, even
for the deterministic beat alone.
"""

F22_CHECKS = r"""
n0 = n_checks()
chk('F2.2 module fold equals the independent math.fmod fold for 4001 frequencies in [0, 4 f_s] within 1e-9 Hz (fold arithmetic ~1e-13 Hz)',
    np.max(np.abs(alias_mod - fold_ind)) <= 1e-9, 'DERIVED')
chk('F2.2 zone index = floor(f / (f_s/2)) + 1 at every swept frequency not on a corner (corner convention: f = m f_s/2 is in zone m + 1)',
    np.all(zone_mod == np.floor(fm / (0.5 * fs_m)) + 1), 'EXACT')
chk(f'F2.2 sample-level identity cos(2 pi f k/fs + theta) = cos(2 pi f_a k/fs + s theta): max difference {err_id.max():.1e} <= 16 eps (2 pi f_max k_max/f_s + 1) = {tol_id:.1e} '
    '(DERIVED: the argument carries ~3 roundings of relative size eps/2, i.e. <= 1.5 eps x argument; cos adds ~1 ulp)', err_id.max() <= tol_id, 'DERIVED')
tol_b = 64 * EPS * (math.pi * kk[-1] + 2.0) * AMP
chk('F2.2 boundary: a tone at f_s/2 has samples (-1)^k A cos(theta): max |x| = A |cos theta| for theta = 0 and pi/4 (DERIVED tolerance 64 eps (pi k_max + 2) A)',
    abs(np.max(np.abs(bnd[0.0][0])) - AMP) <= tol_b and abs(np.max(np.abs(bnd[math.pi / 4][0])) - AMP / math.sqrt(2)) <= tol_b, 'DERIVED')
chk('F2.2 boundary: for theta = pi/2 the tone of amplitude A = 6 V gives max |x| < tol and EVERY code is 0 (|x| < Delta/2): f_s = 2 f_b is not safe',
    np.max(np.abs(bnd[math.pi / 2][0])) <= tol_b < 0.5 * ADC8.step_v and np.all(bnd[math.pi / 2][1].codes == 0), 'EXACT')
chk('F2.2 if_aaf places f = f_s/2 in zone 2 with alias f_s/2 and the inverted flag (documented convention: f = m f_s/2 in zone m + 1), and the independent fold puts it in the same (upper) class',
    int(b_.zone) == 2 and float(b_.alias_hz) == 0.5 * fs_m and bool(b_.inverted) is True and fold_indep(0.5 * fs_m, fs_m) == (0.5 * fs_m, True), 'EXACT')
report(n0)
"""

F23_MD = r"""
## F2.3 What $f_s\ge 2f_{b,\max}$ does **not** guarantee: out-of-band components and folded noise

* **Question.** With the Nyquist condition on the beat satisfied, which other components of the Stage 6 output can still
  alias, how strongly are they attenuated by the analog chain, and what fraction of a white noise input power folds into
  $[0,f_s/2]$?
* **Prediction.** The Stage 6 alias table lists components *outside* $f_{b,\max}$: the transition-interval beat
  (~$B$), the sum region (~$2f_0$), declared feedthrough and spurs. Each is attenuated only by the finite $|H(f)|$ of the
  analog chain and **folds** into $[0,f_s/2]$ if its frequency exceeds $f_s/2$. The folded fraction of a white input
  is $\int_{f_s/2}^{\infty}|H|^2df\,/\int_0^\infty|H|^2df$ (a chain property, DERIVED), here for the
  Butterworth-4, $f_c=500$ Hz chain: $|H|^2=1/(1+(f/f_c)^8)$, total $f_c(\pi/8)/\sin(\pi/8)$. It decreases with $f_s$ but is
  never zero.
* **Axes and units.** (a) $f_s$ [Hz] (log) against the folded fraction [1] (log), Stage 6 value (line) and independent
  quadrature (markers), with $2f_{b,\max}=1720$ Hz marked; (b) aliased amplitude after the chain [V] per declared
  component at $f_s=4000$ Hz (Nyquist **SATISFIED**), against half an LSB of two EXAMPLE ADCs.
* **Traces.** Stage 6 alias table seen by Stage 7 (`alias_rows`), `fold`; oracles: `math.fmod` fold, brute-force image
  of each band (20001 points), `scipy.integrate.quad` of $|H|^2$. Declared EXAMPLE components: a spur tone at 3 kHz
  (0.5 V at the mixer plane) and a feedthrough band $[f_0,f_0+B]=[1,5]$ kHz (0.1 V).
* **Assumptions.** Declared components and their amplitudes are EXAMPLES (ASSUMED coefficients); the white-input fold
  fraction is for a one-sided white input at the mixer plane and is **not** the fold fraction of the scene's own noise;
  1/f, phase and leakage-path noise are excluded by Stage 6.
* **Invalid inferences.** A small aliased amplitude is not a guarantee: it is a number for the declared components only.
  Digital filtering after sampling cannot remove a component that has already folded; the finite analog attenuation only
  lowers its amplitude.
"""

F23_CODE = r"""
EXTRAS = (AAF.tone_component('spur 3 kHz', 3000.0, 0.5), AAF.feedthrough_component('feedthrough [f0, f0+B]', 1000.0, 4000.0, 0.1))
FS23 = (1300.0, 2100.0, 4000.0, 8000.0)
f23 = {fs: S7.simulate(cfg_aaf(fs, extra=EXTRAS), fs, 3, T0, ADC8) for fs in FS23}
fs_dense = np.geomspace(1000.0, 20000.0, 24)
fold_dense = np.array([S7.simulate(cfg_aaf(f_), f_, 3, T0, ADC8).fold.fold_fraction for f_ in fs_dense])
FC23 = 500.0
tot23 = FC23 * (math.pi / 8.0) / math.sin(math.pi / 8.0)
tail_q = [integrate.quad(lambda f: 1.0 / (1.0 + (f / FC23) ** 8), f_ / 2.0, math.inf, epsabs=0, epsrel=1e-12) for f_ in fs_dense]
fold_q = np.array([t_[0] for t_ in tail_q]) / tot23
fold_qerr = np.array([t_[1] for t_ in tail_q]) / tot23
r4k = f23[4000.0]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
ax[0].loglog(fs_dense, fold_dense, '-', color='tab:blue', label='Stage 6 fold fraction (via Stage 7)')
ax[0].loglog(fs_dense, fold_q, 'o', mfc='none', color='tab:orange', ms=5, label='independent quad of $|H|^2$')
ax[0].axvline(2 * F_B, color='tab:red', ls='--', lw=0.9); ax[0].text(2 * F_B * 1.03, fold_dense.min() * 3, '$2f_{b,max}$', color='tab:red', fontsize=8)
ax[0].set_xlabel('$f_s$ [Hz]'); ax[0].set_ylabel('folded fraction of white input power [1]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('(a) noise power folding into [0, f_s/2]')
rows4k = [r for r in r4k.alias_rows]
names = [r.name for r in rows4k]
amps = [max(r.aliased_amplitude_v, 1e-30) for r in rows4k]
ax[1].bar(range(len(rows4k)), amps, color=['tab:red' if r.aliased_into_band else 'tab:gray' for r in rows4k], alpha=0.85)
for nb_, c_ in ((12, 'tab:blue'), (16, 'tab:purple')):
    ax[1].axhline(0.5 * adc.ADCConfig(nb_, 8.0).step_v, color=c_, ls='--', lw=0.9, label=f'$\\Delta/2$, N = {nb_}, V_ref = 8 V (EXAMPLE)')
ax[1].set_yscale('log'); ax[1].set_xticks(range(len(rows4k))); ax[1].set_xticklabels([n_.replace(' ', '\n', 1) for n_ in names], fontsize=7)
ax[1].set_ylabel('aliased amplitude after the chain [V]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('(b) f_s = 4000 Hz, Nyquist SATISFIED: red = folds into the band of interest [0, 400] Hz')
fig.suptitle('F2.3 SYNTHETIC - out-of-band content and noise folding through the EXAMPLE Butterworth-4 chain (laboratory chain UNKNOWN)', fontsize=9)
plt.tight_layout(); plt.show()
for fs in FS23:
    r_ = f23[fs]
    print(f"\nf_s = {fs:g} Hz: Nyquist {r_.nyquist.status} (f_s/2f_b,max = {r_.nyquist.margin_ratio:.3f}); folded white-noise fraction {r_.fold.fold_fraction:.3e}")
    print(f"  {'component':26s} {'f range [Hz]':>18s} {'zones':>7s} {'alias':>22s} {'atten [dB]':>11s} {'aliased amp [V]':>16s} {'in band':>8s}")
    for r in r_.alias_rows:
        al_ = f'{r.alias_hz:.1f} (inv {r.inverted})' if r.is_tone else ' / '.join(f'[{a:.0f}, {b:.0f}]' for a, b in r.alias_intervals_hz)
        amp_ = f'{r.aliased_amplitude_v:16.3e}' if not math.isnan(r.aliased_amplitude_v) else f"{'NOT_EVALUATED':>16s}"
        print(f"  {r.name:26s} {f'[{r.f_lo_hz:.0f}, {r.f_hi_hz:.0f}]':>18s} {f'{r.zone_lo}..{r.zone_hi}':>7s} {al_:>22s} {r.attenuation_db:11.2f} {amp_} {str(r.aliased_into_band):>8s}")
print("\nNote: NOT_EVALUATED = Stage 6 defines no aliased amplitude for the transition-interval beat (it has no steady state, so no tone amplitude "
      "exists to attenuate); its row shows where the component folds, not how large it is. Panel (b) therefore has no bar for it.")
"""

F23_INTERP = r"""
**Interpretation.** At $f_s=4000$ Hz $>2f_{b,\max}$ the Nyquist condition is satisfied, yet the table still lists
components that fold into $[0,f_s/2]$ and some land in the band of interest. For the rows that **have** an aliased
amplitude (spur, feedthrough, sum region) the amplitude is small only because the analog chain attenuates it by a
**finite** amount. The transition-interval beat has **no** evaluated amplitude (NOT_EVALUATED: no steady state), so the
table does not say how large it is after folding, only that it folds in band at some $f_s$; whether they matter depends on the converter step
(compare with $\Delta/2$ of an EXAMPLE 12- and 16-bit ADC). The white-noise fold fraction falls steeply with $f_s$
but is positive at every $f_s$ shown, including those above $2f_{b,\max}$: sampling does not change the variance of the
samples, so the folded noise stays in the codes.
"""

F23_CHECKS = r"""
n0 = n_checks()
ok_tone = True; ok_match = True; ok_int = True
for fs, r_ in f23.items():
    half = 0.5 * fs
    for r in r_.alias_rows:
        ok_match &= r.matches_stage6_row
        if r.is_tone:
            fa_, up_ = fold_indep(r.f_lo_hz, fs)
            ok_tone &= abs(r.alias_hz - fa_) <= 1e-9 and r.inverted is up_
        else:
            f_ = np.linspace(r.f_lo_hz, r.f_hi_hz, 20001)
            img = np.array([fold_indep(float(x), fs)[0] for x in f_])
            dd = (r.f_hi_hz - r.f_lo_hz) / 20000
            lo_, hi_ = r.alias_intervals_hz[0] if len(r.alias_intervals_hz) == 1 else (math.nan, math.nan)
            ok_int &= (len(r.alias_intervals_hz) == 1 and lo_ - 1e-9 <= img.min() and img.max() <= hi_ + 1e-9
                       and img.min() - lo_ <= dd + 1e-9 and hi_ - img.max() <= dd + 1e-9)
chk('F2.3 tone rows: alias and inversion equal the independent fmod fold (1e-9 Hz) at f_s = 1300, 2100, 4000, 8000 Hz', ok_tone, 'DERIVED')
chk('F2.3 band rows: alias interval = image of the band under the fold, covered and tight (brute force 20001 points; coverage 1e-9 Hz DERIVED from fold arithmetic ~1e-12 Hz; tightness: slope +-1, a sample within d = width/20000 of every extremum)', ok_int, 'DERIVED')
chk('F2.3 every Stage 7 alias row agrees with the Stage 6 row (matches_stage6_row)', ok_match, 'EXACT')
band_lo, band_hi = 0.0, 400.0
def hits_aliased(r, fs):
    # the image of the part of the component at f >= f_s/2 (zones >= 2) intersects the band of interest (Stage 6 definition of aliased_into_band)
    f_ = np.linspace(r.f_lo_hz, r.f_hi_hz, 20001) if not r.is_tone else np.array([r.f_lo_hz])
    f_ = f_[f_ >= 0.5 * fs]
    img = np.array([fold_indep(float(x), fs)[0] for x in f_])
    return bool(np.any((img >= band_lo) & (img <= band_hi)))
chk('F2.3 at f_s = 4000 Hz (Nyquist SATISFIED) the module\'s aliased_into_band flags equal the independent brute-force fold of the part of each component at f >= f_s/2 into [0, 400] Hz, and at least one component DOES alias into the band',
    all(r.aliased_into_band == hits_aliased(r, 4000.0) for r in r4k.alias_rows)
    and any(r.aliased_into_band for r in r4k.alias_rows) and r4k.nyquist.status == 'SATISFIED', 'DERIVED / EXACT')
rel = np.abs(fold_dense - fold_q) / fold_q
tol_f = 1e-7
chk(f'F2.3 fold fraction (Stage 6) = tail/total from scipy.integrate.quad of 1/(1 + (f/f_c)^8) within rel {tol_f:g} + quad error '
    f'(max rel difference {rel.max():.1e}); total = f_c (pi/8)/sin(pi/8)',
    np.all(np.abs(fold_dense - fold_q) <= tol_f * fold_q + fold_qerr), 'EMPIRICAL (tolerance of the difference form total - band; quad reports its own error)')
chk('F2.3 the folded fraction is strictly positive and strictly decreasing in f_s over 1-20 kHz (no sampling rate makes it zero)', np.all(fold_dense > 0) and np.all(np.diff(fold_dense) < 0), 'EXACT (monotone, sampled)')
chk('F2.3 Nyquist status flips exactly at 2 f_b,max: one ulp below VIOLATED, at SATISFIED (boundary), one ulp above SATISFIED strict (f_b,max of Stage 6, LP500 chain)',
    [S7.simulate(cfg_aaf(f_), f_, 3, T0, ADC8).nyquist.status for f_ in (math.nextafter(2 * r4k.nyquist.fb_max_hz, 0.0), 2 * r4k.nyquist.fb_max_hz, math.nextafter(2 * r4k.nyquist.fb_max_hz, math.inf))]
    == ['VIOLATED', 'SATISFIED', 'SATISFIED'], 'EXACT')
report(n0)
"""

F24_MD = r"""
## F2.4 The I/Q route: two independent real ADCs, the folded rotation sense

* **Question.** How is an I/Q scene sampled and quantized, which Nyquist statements can be made, and what does aliasing
  do to the sense of rotation of the I/Q beat?
* **Prediction.** `adc_cfg` may be one configuration (both channels) or a pair; each channel is the Part 1 quantizer
  of the Stage 6 channel, **bit for bit**; each is a pure real tone at the **same alias** $f_a$ as in F2.1. Stage 6
  does not analyse an I/Q scene's aliasing, so the Nyquist status is NOT_EVALUATED unless $f_{b,\max}$ is DECLARED. The
  quadrature phase difference $\psi=\varphi_q-\varphi_i$ of the fitted tones **changes sign** when the beat folds into an
  even (inverted) zone: the apparent beat rotates the other way, so the sign of the beat (approaching / receding) is lost
  or reversed.
* **Axes and units.** Time [ms] against $i$, $q$ [V]; and the I/Q plane ($i$ against $q$ [V]) of the samples; top row
  $f_s=4000$ Hz, bottom row $f_s=1300$ Hz.
* **Traces.** Unquantized samples (dots), quantized levels (crosses); EXAMPLE ADCs: $i$: $N=8$, $q$: $N=6$, both
  $V_{ref}=8$ V; EXAMPLE imbalance gain error 0.1, phase error 0.1 rad. Oracles: `adc.quantize` of the Stage 6 channel
  on the notebook's grid, a least-squares fit $x_k=a\cos(2\pi f_ak/f_s)+b\sin(2\pi f_ak/f_s)+c$ at the independently
  folded $f_a$.
* **Assumptions.** Ideal sampler; each of $i$ and $q$ is a **real** channel sampled at $f_s$ with the criterion
  $f_s\ge2|f_b|$; the image at $-f_b$ of a mismatched pair has the same $|f|$ and folds identically. EXAMPLE values.
* **Invalid inferences.** One cannot recover the sign of $f_b$, or whether the target approaches, from I/Q codes
  sampled below Nyquist. The figure says nothing about the **amplitude** of the image component of a real converter
  pair (converter gain / phase mismatch is not modelled; the imbalance here is that of the Stage 5 mixer).
"""

F24_CODE = r"""
IQ_CFG = iqm.IQConfig(gain_error=0.1, phase_error_rad=0.1)
CFG_IQ = S6.Stage6Config(chain=UNITY, stage5=cfg5(iq=IQ_CFG))
ADC_I, ADC_Q = adc.ADCConfig(8, 8.0), adc.ADCConfig(6, 8.0)
def lsq_tone(x, fa, fs):
    k = np.arange(x.size)
    Mx = np.column_stack((np.cos(TWO_PI * fa * k / fs), np.sin(TWO_PI * fa * k / fs), np.ones(x.size)))
    coef, *_ = np.linalg.lstsq(Mx, x, rcond=None)
    return coef, float(np.max(np.abs(Mx @ coef - x)))
def wrap(a):
    return float((a + math.pi) % TWO_PI - math.pi)
f24 = {}
fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.4))
for row, fs in enumerate((4000.0, 1300.0)):
    n = n_in_window(fs)
    r_nd = S7.simulate(CFG_IQ, fs, n, T0, (ADC_I, ADC_Q))
    r_dc = S7.simulate(CFG_IQ, fs, n, T0, (ADC_I, ADC_Q), declared_fb_max_hz=F_B_DECL)
    ci, cq = r_nd.channel('i'), r_nd.channel('q')
    fa, up = fold_indep(F_B, fs)
    (ai, bi, ci0), res_i = lsq_tone(ci.x_v, fa, fs)
    (aq, bq, cq0), res_q = lsq_tone(cq.x_v, fa, fs)
    psi = wrap(math.atan2(-bq, aq) - math.atan2(-bi, ai))
    f24[fs] = dict(r_nd=r_nd, r_dc=r_dc, n=n, fa=fa, up=up, res_i=res_i, res_q=res_q, psi=psi, amp=(math.hypot(ai, bi), math.hypot(aq, bq)))
    t_ms = r_nd.grid.t_s * 1e3
    ax[row, 0].plot(t_ms, ci.x_v, 'o', color='tab:blue', ms=4, label='i samples'); ax[row, 0].plot(t_ms, ci.level_v, 'x', color='tab:blue', ms=7)
    ax[row, 0].plot(t_ms, cq.x_v, 'o', color='tab:orange', ms=4, label='q samples'); ax[row, 0].plot(t_ms, cq.level_v, 'x', color='tab:orange', ms=7)
    ax[row, 0].set_xlabel('t [ms]'); ax[row, 0].set_ylabel('V'); ax[row, 0].grid(alpha=0.3); ax[row, 0].legend(fontsize=8)
    ax[row, 0].set_title(f'f_s = {fs:g} Hz: alias {fa:.0f} Hz{" (inverted)" if up else ""}; Nyquist (declared f_b,max) {r_dc.nyquist.status}', fontsize=9)
    ax[row, 1].plot(ci.x_v, cq.x_v, '.', color='gray', label='unquantized'); ax[row, 1].plot(ci.level_v, cq.level_v, 'x', color='tab:red', label='quantized (i: N=8, q: N=6)')
    ax[row, 1].set_xlabel('i [V]'); ax[row, 1].set_ylabel('q [V]'); ax[row, 1].set_aspect('equal', adjustable='datalim'); ax[row, 1].grid(alpha=0.3); ax[row, 1].legend(fontsize=8)
    ax[row, 1].set_title(f'I/Q plane: fitted quadrature phase difference psi = {psi:+.4f} rad', fontsize=9)
fig.suptitle('F2.4 SYNTHETIC - I/Q scene sampled by two independent real ADCs (EXAMPLE imbalance 0.1 / 0.1 rad, EXAMPLE N = 8 and 6)', fontsize=9)
plt.tight_layout(); plt.show()
for fs in f24:
    d_ = f24[fs]
    print(f"f_s = {fs:g} Hz: channels {[c.name for c in d_['r_nd'].channels]}; Nyquist without declaration: {d_['r_nd'].nyquist.status}; with declared f_b,max: {d_['r_dc'].nyquist.status} (source: DECLARED by the caller); "
          f"alias rows: {d_['r_nd'].statuses['alias_rows'].split(':')[0]}; LSQ residual i {d_['res_i']:.1e} V, q {d_['res_q']:.1e} V; psi = {d_['psi']:+.6f} rad; fitted amplitudes {d_['amp'][0]:.4f}, {d_['amp'][1]:.4f} V")
"""

F24_INTERP = r"""
**Interpretation.** Each channel is quantized exactly as a separate real signal with its own converter; both channels are
pure real tones at the folded frequency, so the criterion and the alias map of F2.2 apply to each. The fitted
quadrature phase difference at $f_s=1300$ Hz is the **negative** of that at $f_s=4000$ Hz: the aliased I/Q beat rotates the
opposite way. Stage 6 offers no AAF analysis for I/Q, so the Nyquist status is NOT_EVALUATED until the caller *declares*
$f_{b,\max}$, and then it is labelled DECLARED, not derived.
"""

F24_CHECKS = r"""
n0 = n_checks()
for fs, d_ in f24.items():
    n = d_['n']; t = grid(fs, n)
    r6 = S6.simulate(CFG_IQ, t)
    xi, xq = r6.deterministic.i.output_v, r6.deterministic.q.output_v
    ci, cq = d_['r_nd'].channel('i'), d_['r_nd'].channel('q')
    chk(f'F2.4 f_s = {fs:g}: i and q samples are bit-identical to stage6.simulate (deterministic.i / .q) on the notebook\'s grid', eq_nan(ci.x_v, xi) and eq_nan(cq.x_v, xq), 'EXACT')
    chk(f'F2.4 f_s = {fs:g}: codes of the two channels equal adc.quantize of i and q separately with their OWN configurations (N = 8 and N = 6), bit for bit; the two code streams differ',
        np.array_equal(ci.codes, adc.quantize(xi, ADC_I).codes) and np.array_equal(cq.codes, adc.quantize(xq, ADC_Q).codes) and not np.array_equal(ci.codes, cq.codes), 'EXACT')
    chk(f'F2.4 f_s = {fs:g}: each channel is a pure real tone at the independently folded frequency {d_["fa"]:.1f} Hz plus DC: LSQ residual {max(d_["res_i"], d_["res_q"]):.1e} V <= {X_TOL:g} V',
        max(d_['res_i'], d_['res_q']) <= X_TOL, 'DERIVED (as F2.1)')
    chk(f'F2.4 f_s = {fs:g}: Nyquist NOT_EVALUATED without declared f_b,max and alias rows NOT_EVALUATED (Stage 6 does not analyse I/Q aliasing)',
        d_['r_nd'].nyquist.status == 'NOT_EVALUATED' and d_['r_nd'].statuses['alias_rows'].startswith('NOT_EVALUATED'), 'EXACT')
    chk(f'F2.4 f_s = {fs:g}: with declared f_b,max = 860 Hz the status is {d_["r_dc"].nyquist.status} = exact rational comparison and the source says DECLARED',
        (d_['r_dc'].nyquist.status == 'SATISFIED') == (Fraction(fs) >= 2 * Fraction(F_B_DECL)) and d_['r_dc'].nyquist.fb_max_source.startswith('DECLARED'), 'EXACT')
chk('F2.4 the quadrature phase difference reverses sign when the beat folds into the inverted zone: psi(1300 Hz) = -psi(4000 Hz) within 1e-8 rad '
    '(DERIVED: phi_ch = s theta_ch with the same t0 term in both channels; LSQ phase error ~ residual / A ~ 1e-12)',
    abs(wrap(f24[1300.0]['psi'] + f24[4000.0]['psi'])) <= 1e-8 and f24[1300.0]['up'] and not f24[4000.0]['up'] and abs(f24[4000.0]['psi']) > 0.1, 'DERIVED')
report(n0)
"""

P2_CHECK_MD = r"""
## Check block (Part 2)
"""

P2_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P2")} checks (Part 2)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P2') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P2'), 'a Part 2 check failed'
"""

P2_SUMMARY = r"""
## Part 2 summary — what the sampler guarantees and what it does not

| Statement (SYNTHETIC; EXAMPLE scene) | Status |
|---|---|
| The samples are the Stage 6 output at $t_0+k/f_s$, bit for bit; codes are the Part 1 quantizer of those samples | EXACT |
| A tone above $f_s/2$ gives, sample for sample, the samples of its alias (phase reversed in even zones) | EXACT / DERIVED (rounding) |
| $f_s>2f_{b,\max}$ (strict) keeps the **beat of in-range point targets** from folding | DERIVED (triangle-inequality bound on the real channel) |
| At $f_s=2f_{b,\max}$ exactly the amplitude of the beat depends on its phase (can vanish) | EXACT |
| $f_s\ge2f_{b,\max}$ makes **every** component alias-free | **FALSE**: transition beats, beyond-range echoes, feedthrough, sum region, leakage, noise above $f_s/2$ and I/Q image content are outside it |
| A finite analog attenuation removes aliasing | **FALSE**: it only lowers the amplitude of the folded component |
| Digital filtering after sampling undoes aliasing | **FALSE** (not modelled; Stage 6 note) |
| I/Q: two independent real channels, same criterion and alias map; the sense of rotation reverses in inverted zones; Stage 6 gives no I/Q alias analysis | EXACT / DERIVED; f_b,max must be DECLARED |
| Samples through a real low-pass chain at a coarse $f_s$ | accurate only to the **certified** Stage 6 bound, reported and warned about |
| **Not shown** | jitter, aperture, any laboratory clock or ADC (UNKNOWN), FFT / estimation / detection (Stage 8) |
"""


# ====================================================================================================== PART 3
P3_INTRO = r"""
# Part 3 — quantization noise versus analog noise (increment 7.3, `fmcwsim/adc_noise.py`)

If the quantization error is **uniform, independent of the analog noise and of the signal, and uncorrelated from sample to
sample** (MODEL hypotheses H1–H4), the noise power at the quantizer output is $\sigma^2+\Delta^2/12$ and the noise floor
rises by $10\log_{10}(1+\alpha^2/12)$ dB with $\alpha=\Delta/\sigma$ (Richards App. B.2.2, Eq. (B.27), PDF p. 847, CONFIRMED
visually; Fig. B.6, PDF p. 848). These are **MODEL** claims. For a Gaussian analog noise added to a deterministic level
$\mu$ the exact error moments follow from the Fourier series of the sawtooth $e=Q(x)-x$ (DERIVED in 7.3); the corrections are
$O(\exp(-2\pi^2\sigma^2/\Delta^2))$: negligible for $\sigma\ge\Delta$, of order one for $\sigma\ll\Delta$.

**Analog noise of this Part (EXAMPLE).** A Butterworth-2, $f_c=100$ kHz Stage 6 chain with an IF-amplifier density
$e_n=10$ nV/$\sqrt{\rm Hz}$ at the amplifier input (unity gain): $\sigma^2=e_n^2B_n$, $B_n=f_c(\pi/4)/\sin(\pi/4)$ (Stage 6 noise
bandwidth of the Butterworth-2). Seeded realizations are drawn by `if_noise_paths.observable_if` with the exact
discretization at the stated spacing. A constant EXAMPLE level $\mu=0.3\Delta$ plays the deterministic signal, so the error
statistics depend on $\mu$ only through its fractional part. Realizations are **spaced** 80 µs ($\ge36$ time constants of
the chain, correlation $<10^{-15}$) so that the samples are independent to double precision; the lag-1 diagnostic is
checked as well.
"""

P3_SETUP = r"""
PART = 'P3'
CHAIN3 = CAS.IFChain(lpf=F.design('butterworth', 2, 100e3), gain_v=1.0, e_n_v_per_sqrt_hz=1e-8)
SRC3 = NP.amplifier_source(CHAIN3)
SIG3 = math.sqrt(NP.white_output_variance(CHAIN3, (SRC3,)).variance_v2)
SPACING3, N3 = 80e-6, 40000
T3 = np.arange(N3) * SPACING3
LOG10E4 = 10.0 / math.log(10.0)

def quad_moments_norm(mu_n, alpha):
    # EXACT Gaussian error moments by scipy.integrate.quad per quantizer cell, in units of sigma (sigma = 1, Delta = alpha, mu = mu_n):
    # e = k alpha - x on the cell [(k - 1/2) alpha, (k + 1/2) alpha); returns E e, E e^2, E[e n] (n = x - mu) and the sum of the quad error estimates.
    # Independent of the Fourier series used by fmcwsim.adc_noise.
    pdf = lambda x: stats.norm.pdf(x, mu_n, 1.0)
    k0 = int(math.floor((mu_n - 14.0) / alpha)) - 1
    k1 = int(math.ceil((mu_n + 14.0) / alpha)) + 1
    e1 = e2 = en = err = 0.0
    kw = dict(epsabs=1e-13, epsrel=1e-12, limit=200)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', integrate.IntegrationWarning)     # roundoff-level estimates; tolerances below add N_cells x eps
        for k in range(k0, k1 + 1):
            lo, hi = (k - 0.5) * alpha, (k + 0.5) * alpha
            a, ea = integrate.quad(lambda x: (k * alpha - x) * pdf(x), lo, hi, **kw)
            b, eb = integrate.quad(lambda x: (k * alpha - x) ** 2 * pdf(x), lo, hi, **kw)
            c, ec = integrate.quad(lambda x: (k * alpha - x) * (x - mu_n) * pdf(x), lo, hi, **kw)
            e1 += a; e2 += b; en += c; err += ea + eb + ec
    return e1, e2, en, err
def exact_norm(mu_n, alpha):
    # module series (increment 7.3) in the same normalised units
    cfg_ = AN.config_for_alpha(1.0, alpha, 12)
    return AN.gaussian_error_moments(mu_n * (cfg_.step_v / alpha), 1.0, cfg_)       # mu = mu_n sigma, Delta = cfg.step (= alpha up to rounding)
print(f'EXAMPLE Stage 6 noise chain: sigma = {SIG3:.6e} V (closed form e_n sqrt(B_n) = {1e-8 * math.sqrt(100e3 * (math.pi / 4) / math.sin(math.pi / 4)):.6e} V)')
"""

F31_MD = r"""
## F3.1 The noise increase $10\log_{10}(1+\alpha^2/12)$ against $\alpha=\Delta/\sigma$

* **Question.** By how many dB does quantization raise the noise floor of a Stage 6 analog noise of standard deviation
  $\sigma$, as a function of $\alpha=\Delta/\sigma$, and where does the MODEL stop describing a seeded realization?
* **Prediction.** MODEL (B.27): $1+\alpha^2/12$ in power, i.e. $0.09$ dB at $\alpha=0.5$, $0.35$ dB at $\alpha=1$, $1$ dB at
  $\alpha=1.7627$ (the landmark of Richards Fig. B.6), $3.0$ dB at $\alpha=\sqrt{12}$. The exact value for a Gaussian
  differs from the MODEL by a worst-case relative amount that grows steeply for $\alpha>2$ (VALID up to $\alpha\approx2.18$ at
  5 %); at $\alpha=8$ it is already a different curve.
* **Axes and units.** Left: $\alpha$ [1] (log) against the noise increase [dB]. Right: increase minus MODEL [dB].
* **Traces.** MODEL (black); exact Gaussian reference for $\mu=0.3\Delta$ (7.3 series, line; independent per-cell
  `scipy.integrate.quad`, markers); **measured** on one seeded Stage 6 realization of 40000 independent samples per
  point (error bars: $z$ standard errors, Bonferroni $z$ for the 10 points at family-wise $10^{-3}$); gray band: the
  rigorous worst-case-over-$\mu$ deviation bound of 7.3. Oracles: exact rationals, `quad` per quantizer cell.
* **Assumptions.** H1–H4: Gaussian analog noise (project assumption of Stage 6, white source filtered by the chain),
  stationary, independent of the level; quantization error uniform; **no overload**. Measured increase =
  $10\log_{10}(\overline{(y-s)^2}/\overline{n^2})$ with $y$ the quantizer level, $s$ the true deterministic level, $n$ the
  noise. EXAMPLE $N=12$ with $V_{ref}$ chosen so that $\Delta=\alpha\sigma$ (EXAMPLE).
* **Invalid inferences.** "$0.35$ dB at $\alpha=1$" is a statement about **additive independent** noise with an input that spans
  several LSB; it is not a property of a converter. For $\alpha\gtrsim2$ the MODEL is wrong, not merely approximate.
"""

F31_CODE = r"""
ALPHAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
MU_FRAC = 0.3
f31 = []
for i, al in enumerate(ALPHAS):
    cfg = AN.config_for_alpha(SIG3, al, 12)
    mu = MU_FRAC * cfg.step_v
    o = NP.observable_if(CHAIN3, T3, np.full(N3, mu), sources=(SRC3,), seed=740000 + i, start='stationary',
                         deterministic_provenance='constant level 0.3 Delta (EXAMPLE) at the output of an EXAMPLE Butterworth-2 chain')
    m = AN.measure_realization(o, cfg)
    a_eff = cfg.step_v / SIG3
    e1n, e2n, enn, qerr = quad_moments_norm(MU_FRAC * a_eff, a_eff)
    f31.append(dict(alpha=a_eff, cfg=cfg, m=m, obs=o, quad_ratio=1.0 + e2n + 2.0 * enn, quad_e=(e1n, e2n, enn), qerr=qerr))
al_d = np.geomspace(0.2, 10.0, 120)
mod_d = np.array([AN.noise_increase_db(a) for a in al_d])
ex_d = np.array([LOG10E4 * math.log(exact_norm(MU_FRAC * a, a).output_error_power_v2) for a in al_d])
dev_d = np.array([AN.model_deviation_bound(a).total_power_rel for a in al_d])
zf = bonf_z(len(ALPHAS))
al_p = np.array([d['alpha'] for d in f31])
meas = np.array([d['m'].noise_increase_db_measured for d in f31])
se_db = np.array([d['m'].se['noise_increase_db'] for d in f31])
quad_db = np.array([LOG10E4 * math.log(d['quad_ratio']) for d in f31])
mod_p = np.array([AN.noise_increase_db(a) for a in al_p])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
ax[0].semilogx(al_d, mod_d, 'k-', label='MODEL $10\\log_{10}(1+\\alpha^2/12)$ (B.27)')
ax[0].semilogx(al_d, ex_d, '-', color='tab:blue', label='exact Gaussian, $\\mu=0.3\\Delta$ (7.3 series)')
ax[0].semilogx(al_p, quad_db, 'o', mfc='none', color='tab:orange', ms=8, label='independent quad per cell')
ax[0].errorbar(al_p, meas, yerr=zf * se_db, fmt='s', color='tab:red', ms=4, capsize=3, label=f'measured, seeded realization ($\\pm${zf:.2f} SE)')
thr = AN.validity_alpha_threshold(0.05, 'noise_model')
ax[0].axvline(thr, color='tab:green', ls='--', lw=0.9); ax[0].text(thr * 1.03, 0.5, f'MODEL VALID (5 %)\nup to $\\alpha$ = {thr:.3f}', color='tab:green', fontsize=8)
ax[0].plot([AN.alpha_for_noise_increase_db(1.0)], [1.0], 'k^', ms=9, label='1 dB at $\\alpha$ = 1.7627 (Richards Fig. B.6 landmark)')
ax[0].set_xlabel('$\\alpha=\\Delta/\\sigma$ [1]'); ax[0].set_ylabel('noise increase [dB]'); ax[0].legend(fontsize=7, loc='upper left'); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('F3.1 noise floor increase from quantization')
ax[1].semilogx(al_d, ex_d - mod_d, '-', color='tab:blue', label='exact - MODEL')
ax[1].fill_between(al_d, [10 * math.log10(1 - min(b, 0.999)) for b in dev_d], [10 * math.log10(1 + b) for b in dev_d], color='tab:gray', alpha=0.25, label='rigorous worst-case bound over $\\mu$')
ax[1].errorbar(al_p, meas - mod_p, yerr=zf * se_db, fmt='s', color='tab:red', ms=4, capsize=3, label='measured - MODEL')
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_ylim(-1.5, 1.5); ax[1].axvline(thr, color='tab:green', ls='--', lw=0.9)
ax[1].set_xlabel('$\\alpha=\\Delta/\\sigma$ [1]'); ax[1].set_ylabel('difference [dB]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('deviation of the exact value and of the realizations from the MODEL')
fig.suptitle('SYNTHETIC - EXAMPLE Butterworth-2 chain (sigma = 3.33 uV), constant level 0.3 Delta, N = 12 (EXAMPLE), 40000 independent samples per point', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'alpha':>6s} {'Delta [V]':>11s} {'MODEL dB':>9s} {'exact dB (quad)':>16s} {'measured dB':>12s} {'SE':>7s} {'status':>16s} {'iid':>5s} {'corr(e,x)':>10s}")
for d, mo, qd, me, se in zip(f31, mod_p, quad_db, meas, se_db):
    print(f"{d['alpha']:6.3f} {d['cfg'].step_v:11.3e} {mo:9.4f} {qd:16.4f} {me:12.4f} {se:7.4f} {d['m'].model.status:>16s} {d['m'].iid_check:>5s} {d['m'].error_input_correlation:+10.4f}")
"""

F31_INTERP = r"""
**Interpretation.** For $\alpha\lesssim2$ the exact Gaussian value, the realizations and the MODEL agree to within the
statistical error and the small rigorous bound: quantization adds well under 1.3 dB and, at the practical $\alpha=0.25$–$0.5$
quoted in the literature, under 0.1 dB. Beyond $\alpha\approx2$ the exact curve leaves the MODEL (the quantization error
becomes a function of the noise, no longer independent of it) and the module's own status flips to `OUT_OF_VALIDITY`.
The independent per-cell quadrature reproduces the 7.3 series, so the exact reference is not self-referential.
"""

F31_CHECKS = r"""
n0 = n_checks()
chk('F3.1 sigma of the chain: closed form e_n^2 B_n (Butterworth-2: B_n = f_c (pi/4)/sin(pi/4)) = Stage 6 variance within 1e-9 relative',
    abs(SIG3 ** 2 / (1e-16 * 1e5 * (math.pi / 4) / math.sin(math.pi / 4)) - 1.0) <= 1e-9, 'DERIVED')
ok_ex = True
for al in (Fraction(1, 8), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(7, 3), Fraction(10), Fraction(1000)):
    ref = 10 * (Decimal(1) + Decimal(al.numerator) ** 2 / (12 * Decimal(al.denominator) ** 2)).log10()
    ok_ex &= abs(Decimal(AN.noise_increase_db(float(al))) - ref) <= Decimal(4 * EPS) * abs(ref)
chk('F3.1 10 log10(1 + alpha^2/12) equals the exact-rational / 60-digit value at alpha = 1/8, 1/2, 1, 2, 7/3, 10, 1000 (4 eps relative: ~4 roundings of the float path)', ok_ex, 'EXACT / DERIVED')
chk('F3.1 Richards Fig. B.6 landmark: 1 dB at alpha = 1.7627 (the prose: alpha < 1.76 gives <= 1 dB); inverse formula gives 1.76271 and 10 log10(1 + alpha^2/12) = 1.0000 dB there',
    abs(AN.alpha_for_noise_increase_db(1.0) - 1.7627) <= 5e-5 and abs(AN.noise_increase_db(1.7627) - 1.0) <= 5e-5, 'CONFIRMED (visual) / DERIVED')
chk('F3.1 practical alpha = 0.25 and 0.5: the MODEL increase is 0.0226 and 0.0895 dB (<= 0.1 dB)', abs(AN.noise_increase_db(0.25) - 0.02256) <= 5e-5 and abs(AN.noise_increase_db(0.5) - 0.08955) <= 5e-5, 'DERIVED')
ok_q = all(abs(d['m'].exact.output_error_power_v2 / SIG3 ** 2 - d['quad_ratio']) <= 10 * d['qerr'] + 1e-11 * (1.0 + d['quad_ratio']) for d in f31)
chk('F3.1 the 7.3 Fourier series equals the independent per-cell quad of the Gaussian density for every alpha (tolerance: 10 x the summed quad error estimates + 1e-11 (1 + P) in sigma^2 units: '
    'DERIVED as N_cells (<= 130) x 3 integrals x eps x integrand scale (<= alpha^2) <= 1e-12, series truncation < 1e-19)', ok_q, 'DERIVED')
chk(f'F3.1 every measured increase equals the exact (quad) value within {zf:.2f} standard errors (Bonferroni, 10 points, family-wise 1e-3; seeds fixed)', np.all(np.abs(meas - quad_db) <= zf * se_db), 'statistical (seeds fixed)')
ok_v = True; nv = 0
for d, me, se in zip(f31, meas, se_db):
    if d['m'].model.status == 'VALID':
        nv += 1
        bd = 10 * math.log10(1 + d['m'].model.deviation.total_power_rel)
        ok_v &= abs(me - AN.noise_increase_db(d['alpha'])) <= zf * se + bd
chk(f'F3.1 where the module status is VALID ({nv} points): |measured - MODEL| <= {zf:.2f} SE + 10 log10(1 + rigorous bound)', ok_v, 'statistical + DERIVED bound')
ok_b = all(abs(d['quad_ratio'] / (1 + d['alpha'] ** 2 / 12) - 1) <= AN.model_deviation_bound(d['alpha']).total_power_rel * (1 + 1e-9) + 1e-12 + 10 * d['qerr'] for d in f31)
chk('F3.1 the rigorous worst-case-over-mu deviation bound of 7.3 is >= the actual |exact - MODEL| / MODEL (independent quad oracle, mu = 0.3 Delta)', ok_b, 'DERIVED')
d8 = f31[-1]
chk(f'F3.1 at alpha = 8 the module status is OUT_OF_VALIDITY and the exact value (quad) differs from the MODEL by {abs(d8["quad_ratio"] / (1 + d8["alpha"] ** 2 / 12) - 1):.2f} relative (> 5 %)',
    d8['m'].model.status == 'OUT_OF_VALIDITY' and abs(d8['quad_ratio'] / (1 + d8['alpha'] ** 2 / 12) - 1) > 0.05, 'DERIVED')
chk('F3.1 the 5 % validity threshold of the module is alpha = 2.178 (sigma = 0.459 Delta) and the module statuses are VALID at alpha <= 2 and OUT_OF_VALIDITY at alpha >= 3 for the realizations',
    abs(thr - 2.178) <= 1e-3 and [d['m'].model.status for d in f31 if d['alpha'] <= 2.0] == ['VALID'] * 6 and [d['m'].model.status for d in f31 if d['alpha'] >= 3.0] == ['OUT_OF_VALIDITY'] * 4, 'DERIVED')
chk('F3.1 independence diagnostic of the noise (|lag-1| <= 4/sqrt(n): spacing 80 us >= 36 time constants, correlation < 1e-15 DERIVED) PASS and no saturated sample for every realization',
    all(d['m'].iid_check == 'PASS' and d['m'].n_saturated == 0 for d in f31), 'DERIVED / statistical')
report(n0)
"""

F32_MD = r"""
## F3.2 Why the MODEL fails for $\sigma\ll\Delta$: error correlated with the noise, and the dead zone

* **Question.** What exactly goes wrong when the analog noise is small compared with the step, and how does the
  quantization error depend on the deterministic level $\mu$?
* **Prediction.** For $\sigma\ge\Delta$ the error is uncorrelated with the input ($|\mathrm{corr}(e,x)|\lesssim10^{-8}$ at
  $\alpha=1$: $\propto\exp(-2\pi^2/\alpha^2)$). For $\sigma\ll\Delta$ the error is a deterministic function of the level and of
  the noise: the output noise power depends on $\mu/\Delta$ (it is $\approx0$ for $\mu=0$ and $\approx0.25\Delta^2$ for
  $\mu=0.5\Delta$, a decision level) and **not** on $\sigma^2+\Delta^2/12$, and $\mathrm{corr}(e,n)\to-1$ **as $\sigma\to0$**
  (once the distance from the level to the nearest decision level is many $\sigma$). This is only **asymptotic**: for
  $\mu=0.3\Delta$ the exact correlation is $+0.14$ at $\alpha=4$, $-0.07$ at $\alpha=8$, $-0.57$ at $\alpha=12$ and
  $-0.99$ at $\alpha=20$, so "$\sigma\ll\Delta$" alone does not give $-1$ (at $\alpha=4$ it is even positive). In the limit where the noise never reaches a decision
  level the quantizer output is **constant** and the output error power is exactly 0 while the MODEL claims $+15.4$ dB
  (at $\alpha=20$).
* **Axes and units.** (a) $\alpha$ [1] against $P_{out}/(\sigma^2+\Delta^2/12)$ [1] for $\mu/\Delta=0,\,0.25,\,0.5$;
  (b) $\alpha$ against $\mathrm{corr}(e,x)=\mathrm{corr}(e,n)$ [1]; (c) sample index against $x/\Delta$ [1] for $\alpha=20$.
* **Traces.** (a), (b): 7.3 exact series (lines), independent quad (markers), realizations at $\mu=0.3\Delta$ (red, error
  bars $z$ SE); (c): one seeded realization, decision levels $\pm\Delta/2$ (dashed).
* **Assumptions.** Gaussian additive noise, infinite-range quantizer (no overload) in (a), (b); the error depends on the
  **fractional part** of $\mu/\Delta$ only; EXAMPLE values.
* **Invalid inferences.** The figure does not say the quantization noise "disappears" at small $\sigma$: its power is
  set by $\mu$, not by $\Delta^2/12$; and a small $\sigma$ does not make the ADC output equal to the input.
"""

F32_CODE = r"""
al_g = np.geomspace(0.3, 30.0, 70)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for muf, c_ in ((0.0, 'tab:blue'), (0.25, 'tab:orange'), (0.5, 'tab:green')):
    rr = np.array([exact_norm(muf * a, a).output_error_power_v2 / (1 + a * a / 12.0) for a in al_g])
    ax[0].semilogx(al_g, rr, '-', color=c_, label=f'exact, $\\mu/\\Delta$ = {muf:g}')
    for a in (0.5, 2.0, 4.0, 8.0, 16.0):
        e1n, e2n, enn, _ = quad_moments_norm(muf * a, a)
        ax[0].plot([a], [(1 + e2n + 2 * enn) / (1 + a * a / 12.0)], 'o', mfc='none', color=c_, ms=6)
ax[0].semilogx(al_g, [exact_norm(MU_FRAC * a, a).output_error_power_v2 / (1 + a * a / 12.0) for a in al_g], '--', color='tab:red', lw=1.0, label='exact, $\\mu/\\Delta$ = 0.3')
ax[0].plot(al_p, 10 ** (meas / 10.0) / (1 + al_p ** 2 / 12.0), 's', color='tab:red', ms=4, label='measured, $\\mu$ = 0.3 $\\Delta$')
ax[0].axhline(1.0, color='k', lw=0.6); ax[0].set_ylim(0, 3.2)
ax[0].set_xlabel('$\\alpha=\\Delta/\\sigma$ [1]'); ax[0].set_ylabel('$P_{out}/(\\sigma^2+\\Delta^2/12)$ [1]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('(a) output noise power vs the MODEL')
corr_ex = np.array([exact_norm(MU_FRAC * a, a).error_input_correlation for a in al_g])
ax[1].semilogx(al_g, corr_ex, '-', color='tab:blue', label='exact (series), $\\mu$ = 0.3 $\\Delta$')
quad_corr = []
for d in f31:
    e1n, e2n, enn, _ = quad_moments_norm(MU_FRAC * d['alpha'], d['alpha'])
    quad_corr.append(enn / math.sqrt(e2n - e1n * e1n))                  # cov(e, x) = E[e n] (sigma = 1), var x = 1
quad_corr = np.array(quad_corr)
cm = np.array([d['m'].error_input_correlation for d in f31]); cse = np.array([d['m'].se['error_input_correlation'] for d in f31])
AL_X = (12.0, 20.0, 30.0)
quad_corr_x = []
for a in AL_X:
    e1n, e2n, enn, _ = quad_moments_norm(MU_FRAC * a, a)
    quad_corr_x.append(enn / math.sqrt(e2n - e1n * e1n))
quad_corr_x = np.array(quad_corr_x)
ax[1].semilogx(al_p, quad_corr, 'o', mfc='none', color='tab:orange', ms=8, label='independent quad')
ax[1].semilogx(AL_X, quad_corr_x, 'o', mfc='none', color='tab:orange', ms=8)
ax[1].errorbar(al_p, cm, yerr=zf * cse, fmt='s', color='tab:red', ms=4, capsize=3, label='measured')
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_xlabel('$\\alpha=\\Delta/\\sigma$ [1]'); ax[1].set_ylabel('corr(e, x) = corr(e, n) [1]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('(b) error-noise correlation')
cfg20 = AN.config_for_alpha(SIG3, 20.0, 12)
o20 = NP.observable_if(CHAIN3, T3, np.zeros(N3), sources=(SRC3,), seed=740100, start='stationary', deterministic_provenance='zero level (EXAMPLE) at the chain output of an EXAMPLE Butterworth-2 chain')
m20 = AN.measure_realization(o20, cfg20)
ax[2].plot(np.arange(150), o20.observable_v[:150] / cfg20.step_v, '.-', color='tab:blue', lw=0.7, label='$x/\\Delta$')
ax[2].plot(np.arange(150), m20.adc_output.level_v[:150] / cfg20.step_v, '-', color='tab:red', lw=2, label='quantizer level / $\\Delta$')
ax[2].axhline(0.5, color='k', ls='--', lw=0.8); ax[2].axhline(-0.5, color='k', ls='--', lw=0.8)
ax[2].set_xlabel('sample'); ax[2].set_ylabel('[1]'); ax[2].legend(fontsize=8); ax[2].grid(alpha=0.3)
ax[2].set_title('(c) $\\alpha$ = 20, $\\mu$ = 0: the output never leaves code 0')
fig.suptitle('F3.2 SYNTHETIC - failure of the independent-additive MODEL for sigma << Delta (EXAMPLE chain, N = 12); circles = independent quad', fontsize=9)
plt.tight_layout(); plt.show()
print(f"alpha = 20, mu = 0: codes used {sorted(set(m20.adc_output.codes.tolist()))}; measured output error power {m20.output_error_power_v2:.3e} V^2; "
      f"MODEL says {AN.noise_increase_db(m20.alpha):.2f} dB above sigma^2 = {SIG3 ** 2:.3e} V^2; module status {m20.model.status}")
"""

F32_INTERP = r"""
**Interpretation.** For $\alpha\le1$ the error is essentially uncorrelated with the input; for large $\alpha$ the
correlation approaches $-1$ only asymptotically (for $\mu=0.3\Delta$: $+0.14$ at $\alpha=4$, $-0.99$ at $\alpha=20$; the sign is
even positive for moderate $\alpha$): where it holds, the error equals minus the noise whenever the output code does not change (panel c), so the
quantizer does not *add* independent noise, it *removes* the noise it cannot resolve. Panel (a) shows that the output noise
power then depends on the fractional part of $\mu/\Delta$ (curves for different $\mu$ separate) and can fall far below,
or rise above, $\sigma^2+\Delta^2/12$. At $\alpha=20$ and $\mu=0$ the output is constant and the measured noise power is
exactly zero, against $+15.4$ dB predicted by the MODEL: the MODEL is a statement for noise spanning several LSB.
"""

F32_CHECKS = r"""
n0 = n_checks()
a1 = f31[3]['alpha']
gsum = sum(math.exp(-2 * math.pi ** 2 * k * k / a1 ** 2) for k in range(1, 6))
bound_corr = 2 * math.sqrt(12.0) * gsum / a1
chk(f'F3.2 at alpha = 1 the exact |corr(e, x)| = {abs(quad_corr[3]):.1e} (independent quad) is below the series bound 2 sqrt(12) sum_k exp(-2 pi^2 k^2/alpha^2)/alpha = {bound_corr:.1e} '
    '(DERIVED: |cov(e,x)| <= 2 sigma^2 sum g_k, var e ~ Delta^2/12) + quad error',
    abs(quad_corr[3]) <= bound_corr * (1 + 1e-2) + 1e-9, 'DERIVED')
chk(f'F3.2 every measured corr(e, x) equals the exact (quad) value within {zf:.2f} data-based standard errors (influence-function SE, seeds fixed)', np.all(np.abs(cm - quad_corr) <= zf * cse), 'statistical (seeds fixed)')
chk('F3.2 corr(e, n) = corr(e, x) for a constant level (x = mu + n): measured values agree to 1e-12', all(abs(d['m'].error_noise_correlation - d['m'].error_input_correlation) <= 1e-9 for d in f31), 'EXACT (identity)')
chk(f'F3.2 the error-noise correlation tends to -1 as sigma -> 0 for mu = 0.3 Delta: exact (quad) corr = {quad_corr_x[0]:+.3f}, {quad_corr_x[1]:+.3f}, {quad_corr_x[2]:+.3f} at alpha = 12, 20, 30 '
    '(DERIVED estimate at alpha = 20: crossing probability Q(4) = 3.2e-5, jump Delta: corr = -0.991) and < -0.98 at alpha = 20 and 30',
    quad_corr_x[1] < -0.98 and quad_corr_x[2] < -0.98 and quad_corr_x[0] > quad_corr_x[1] > quad_corr_x[2], 'DERIVED')
chk(f'F3.2 dead zone: at alpha = 20, mu = 0 the output code is constant ({sorted(set(m20.adc_output.codes.tolist()))}) so the measured output error power is EXACTLY 0 while the MODEL gives {AN.noise_increase_db(m20.alpha):.2f} dB (> 15 dB) '
    '(DERIVED: P(|n| > 10 sigma) < 1e-22 per sample)', np.all(m20.adc_output.codes == 0) and m20.output_error_power_v2 == 0.0 and AN.noise_increase_db(m20.alpha) > 15.0 and m20.model.status == 'OUT_OF_VALIDITY', 'EXACT / DERIVED')
rel_mu = {}
for a in (4.0, 8.0):
    rel_mu[a] = [(1 + quad_moments_norm(muf * a, a)[1] + 2 * quad_moments_norm(muf * a, a)[2]) / (1 + a * a / 12) - 1 for muf in (0.0, 0.25, 0.5)]
print('relative deviation of the exact output noise power from sigma^2 + Delta^2/12 (quad), mu/Delta = 0, 0.25, 0.5: alpha = 4:', np.round(rel_mu[4.0], 4), '; alpha = 8:', np.round(rel_mu[8.0], 4))
chk('F3.2 at alpha = 8 the exact output noise power differs from sigma^2 + Delta^2/12 by more than 5 % for mu/Delta = 0, 0.25 and 0.5 (independent quad), and its spread over mu/Delta exceeds 2 x the MODEL value: '
    'the output noise depends on the level, not on Delta^2/12 (at alpha = 4, mu = 0.25 Delta the two coincide to 1.4 %: a crossing of the two effects, not a validity region)',
    all(abs(r) > 0.05 for r in rel_mu[8.0]) and max(rel_mu[8.0]) - min(rel_mu[8.0]) > 2.0 and max(rel_mu[4.0]) - min(rel_mu[4.0]) > 1.0, 'DERIVED')
al_thr = AN.validity_alpha_threshold(0.05, 'noise_model')
worst = 0.0
for muf in np.linspace(0.0, 0.5, 21):
    e1n, e2n, enn, _ = quad_moments_norm(muf * al_thr, al_thr)
    p_ = 1 + e2n + 2 * enn
    s_ = p_ / (1 + al_thr ** 2 / 12.0) - 1.0
    ev_ = (e2n - e1n * e1n) / (al_thr ** 2 / 12.0) - 1.0
    worst = max(worst, abs(s_), abs(ev_))
chk(f'F3.2 at the validity threshold alpha = {al_thr:.3f} the true worst case over mu (21 levels, independent quad) is {worst:.4f} <= the rigorous bound 0.05 (the bound is conservative, not violated)', worst <= 0.05 * (1 + 1e-6), 'DERIVED')
report(n0)
"""

F33_MD = r"""
## F3.3 Conditional SQNR of a sine against its amplitude, including the saturation region

* **Question.** How does the SQNR of a sine of amplitude $A$ (optionally on a DC offset) behave from a few LSB up
  through the onset of saturation to hard clipping, and where does the closed-form MODEL hold?
* **Prediction.** Below the onset the SQNR rises at 20 dB per decade, $10\log_{10}\frac{A^2/2}{\Delta^2/12}$ (MODEL); the
  onset is the 7.1 no-overload edge $\min(U-\mathrm{off},\,\mathrm{off}-L)$, **earlier for an offset**; above it the clipping
  error (closed form, exact for the stated waveform) dominates and the SQNR **falls**, tending to a fixed value for hard
  clipping. For $A\lesssim100\Delta$ the module reports `OUT_OF_VALIDITY`: its conservative 5 % empirical bound
  $0.5192\sqrt{\Delta/A}$ is larger than 5 % there, so it **cannot certify** the uniform-error MODEL; this is not a
  statement that the MODEL is poor (the measured deviation stays inside the bound, oscillates with $A$ and shrinks as $A$
  grows; it reaches about 15 % of the error power near $A\approx5\Delta$ and falls below 5 % towards $A\approx100\Delta$).
* **Axes and units.** Left: $A/V_{ref}$ [1] (log) against SQNR [dB]; right: measured − model [dB].
* **Traces.** MODEL with clipping (7.3 `sine_sqnr_model`, solid); no-overload line (dotted); measured on $M=2^{18}$
  equispaced phases (markers); vertical lines: the saturation onset. Two curves: no offset and offset 0.25 $V_{ref}$.
  Oracles: independent numerical quadrature of the clipping power and fraction (4 amplitudes), exact edges of the range.
* **Assumptions.** Equidistributed phases (hypothesis S1: **not** coherent sampling); EXAMPLE $N=10$, $V_{ref}=1$ V;
  signal power includes the DC offset (convention of `adc.measured_sqnr_db`). The quantization part is the MODEL; the
  clipping part is exact.
* **Invalid inferences.** This is the SQNR of an ideal quantizer for one sine; it does not describe a radar record
  (many targets, noise), nor how a receiver should be gain-staged.
"""

F33_CODE = r"""
cfg33 = adc.ADCConfig(10, 1.0)
d33 = cfg33.step_v
M33 = 2 ** 18
s33 = np.sin(TWO_PI * (np.arange(M33) + 0.5) / M33)
amps33 = np.geomspace(0.01, 8.0, 64)
OFFS33 = (0.0, 0.25)
f33 = {off: [] for off in OFFS33}
for off in OFFS33:
    for A in amps33:
        x = off + float(A) * s33
        out = adc.quantize(x, cfg33)
        pe = float(np.mean(out.error_v ** 2)); ps = float(np.mean(x ** 2))
        sm = AN.sine_sqnr_model(float(A), cfg33, offset_v=off)
        emax_b = float(np.max(np.abs(out.error_v))) + float(A) * math.pi / M33
        f33[off].append(dict(A=float(A), pe=pe, ps=ps, sm=sm, sat=out.n_saturated, tol_mid=math.pi * emax_b * float(A) / M33))
def clip_oracle(A, off, cfg):
    # independent numerical quadrature of the clipping power and saturated fraction of x = off + A sin(theta), theta uniform
    lo, hi = cfg.no_overload_range_v
    cl, cu = cfg.code_min * cfg.step_v, cfg.code_max * cfg.step_v
    frac = p = err = 0.0
    ru = (hi - off) / A
    if ru < 1.0:
        t1 = math.asin(max(ru, -1.0))
        v, e = integrate.quad(lambda th: (cu - off - A * math.sin(th)) ** 2, t1, math.pi - t1, epsabs=0, epsrel=1e-13)
        p += v; err += e; frac += math.pi - 2 * t1
    rl = (lo - off) / A
    if rl > -1.0:
        p1 = math.asin(min(rl, 1.0))
        v, e = integrate.quad(lambda th: (cl - off - A * math.sin(th)) ** 2, math.pi - p1, TWO_PI + p1, epsabs=0, epsrel=1e-13)
        p += v; err += e; frac += math.pi + 2 * p1
    return frac / TWO_PI, p / TWO_PI, err / TWO_PI
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
for off, c_, ls in ((0.0, 'tab:blue', '-'), (0.25, 'tab:orange', '--')):
    rows = f33[off]
    sq_m = np.array([10 * math.log10(r['ps'] / r['pe']) for r in rows])
    sq_mod = np.array([r['sm'].sqnr_db for r in rows])
    ax[0].semilogx(amps33, sq_mod, ls, color=c_, label=f'MODEL with clipping, offset {off:g} $V_{{ref}}$')
    ax[0].semilogx(amps33, sq_m, 'o', mfc='none', color=c_, ms=4, label=f'measured, offset {off:g} $V_{{ref}}$')
    ax[1].semilogx(amps33, sq_m - sq_mod, 'o-', color=c_, ms=3, lw=0.6, label=f'offset {off:g} $V_{{ref}}$')
    on = AR.sine_onset_amplitude_v(cfg33, off)
    ax[0].axvline(on, color=c_, ls=':', lw=1.0); ax[1].axvline(on, color=c_, ls=':', lw=1.0)
ax[0].semilogx(amps33, [adc.sine_sqnr_db(float(A), cfg33) for A in amps33], 'k:', lw=1.0, label='no-overload line $10\\log_{10}((A^2/2)/(\\Delta^2/12))$')
ax[0].axvspan(amps33[0], 108 * d33, color='tab:gray', alpha=0.15); ax[0].text(0.012, 5, 'OUT_OF_VALIDITY: 5 % bound\ncannot certify the MODEL\n($A<108\\Delta$)', fontsize=7)
ax[0].set_xlabel('$A/V_{ref}$ [1]'); ax[0].set_ylabel('SQNR [dB]'); ax[0].legend(fontsize=6.5, loc='lower right'); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('F3.3 sine SQNR versus amplitude (dotted verticals: saturation onsets)')
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_xlabel('$A/V_{ref}$ [1]'); ax[1].set_ylabel('measured - MODEL [dB]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('deviation (largest at few-LSB amplitudes, where the 5 % bound cannot certify the MODEL)', fontsize=9)
fig.suptitle('SYNTHETIC - ideal quantizer, EXAMPLE N = 10, V_ref = 1 V; M = 2^18 equispaced phases (hypothesis S1: not coherent sampling)', fontsize=9)
plt.tight_layout(); plt.show()
for off in OFFS33:
    on = AR.sine_onset_amplitude_v(cfg33, off)
    print(f'offset {off:g} V_ref: saturation onset A = {on:.9f} V (7.1 range [{cfg33.no_overload_range_v[0]:.6f}, {cfg33.no_overload_range_v[1]:.6f}) V); maximum SQNR over the plotted amplitude grid below the onset (not the value at the onset) {max(10 * math.log10(r["ps"] / r["pe"]) for r in f33[off] if r["A"] < on):.2f} dB; hard clipping A = 8 V_ref: {10 * math.log10(f33[off][-1]["ps"] / f33[off][-1]["pe"]):.2f} dB')
"""

F33_INTERP = r"""
**Interpretation.** The SQNR climbs at 20 dB per decade until the sine reaches the edge of the 7.1 range, then collapses as
the clipping error (which grows like $A^2$) overtakes the quantization error: **more amplitude is not more SQNR beyond the
no-overload range**. The DC offset moves the onset to a smaller amplitude (the asymmetric range minus the offset), so the
collapse starts earlier. The closed-form clipping part agrees with an independent numerical integral and with the
measurement; for amplitudes of a few LSB (up to about $100\Delta$) the module's 5 % empirical bound cannot certify the
quantization-part MODEL and reports `OUT_OF_VALIDITY`; the measured deviation there stays inside the bound and is largest
(about 15 % of the error power) at the smallest amplitudes, falling as $A$ grows, so the status means "not certified to
5 %", not "the MODEL is poor".
With an offset the signal power includes the DC (convention of `adc.measured_sqnr_db`), so that curve is flat at small
amplitude: the SQNR then measures the DC against the quantization error and says little about the AC component.
"""

F33_CHECKS = r"""
n0 = n_checks()
ok_m = True; nvac = 0; ntot = 0
for off in OFFS33:
    for r in f33[off]:
        bd = r['sm'].deviation_bound_rel
        nvac += int(bd >= 1.0); ntot += 1
        ok_m &= abs(r['pe'] - r['sm'].error_power_v2) <= bd * d33 * d33 / 12.0 + r['tol_mid']
chk(f'F3.3 measured error power within the 7.3 quantization-part bound 0.5192 sqrt(Delta/A) Delta^2/12 (+ DERIVED midpoint bound pi e_max A/M) of the model, all {ntot} points, both offsets ({nvac} vacuous)',
    ok_m, 'EMPIRICAL (module bound; clipping part exact)')
ok_c = True
for A_, off_ in ((1.2, 0.0), (2.0, 0.25), (4.0, 0.25), (8.0, 0.0), (0.9, 0.25)):
    sm_ = AN.sine_sqnr_model(A_, cfg33, offset_v=off_)
    fr_, pc_, er_ = clip_oracle(A_, off_, cfg33)
    ok_c &= abs(sm_.saturated_fraction - fr_) <= 1e-12 + 1e-10 * fr_ and abs(sm_.clipping_power_v2 - pc_) <= 10 * er_ + 1e-10 * pc_ + 1e-15
chk('F3.3 the closed-form saturated fraction and clipping power of 7.3 equal the independent numerical quadrature over theta for A/V_ref = 1.2, 2, 4, 8 (and 0.9 with offset): fraction 1e-10 relative, power 10 x quad error + 1e-10 relative', ok_c, 'DERIVED')
ok_on = True
for off in OFFS33:
    on = AR.sine_onset_amplitude_v(cfg33, off)
    lo_, hi_ = cfg33.no_overload_range_v
    ok_on &= (on == min(hi_ - off, off - lo_))
    ok_on &= adc.quantize(off + on * (1 - 1e-6) * s33, cfg33).n_saturated == 0 and adc.quantize(off + on * (1 + 1e-6) * s33, cfg33).n_saturated > 0
chk('F3.3 the saturation onset min(U - offset, offset - L) separates 0 saturated samples (A = onset (1 - 1e-6)) from > 0 (A = onset (1 + 1e-6)) in adc.quantize, for both offsets (V_ref = 1 V: exact limits)', ok_on, 'EXACT')
chk('F3.3 the offset moves the onset to a smaller amplitude: onset(0.25 V_ref) = U - 0.25 V_ref < onset(0) = U (exact rationals)',
    Fraction(AR.sine_onset_amplitude_v(cfg33, 0.25)) == Fraction(cfg33.no_overload_range_v[1]) - Fraction(1, 4) and AR.sine_onset_amplitude_v(cfg33, 0.25) < AR.sine_onset_amplitude_v(cfg33, 0.0), 'EXACT')
sq0 = [10 * math.log10(r['ps'] / r['pe']) for r in f33[0.0]]
imax = int(np.argmax(sq0))
chk(f'F3.3 the measured SQNR (no offset) peaks at A/V_ref = {amps33[imax]:.3f}, within the no-overload range, and is lower at A = 8 V_ref by {sq0[imax] - sq0[-1]:.1f} dB: more amplitude is not more SQNR in saturation',
    amps33[imax] <= AR.sine_onset_amplitude_v(cfg33, 0.0) * 1.2 and sq0[imax] - sq0[-1] > 20.0, 'EMPIRICAL (sampled sweep)')
def meas_sqnr(A):
    x = A * s33
    return 10 * math.log10(np.mean(x ** 2) / np.mean(adc.quantize(x, cfg33).error_v ** 2))
bw = lambda b: 10 * math.log10((1 + b) / (1 - b))                             # dB width of the +-b bound
tol20 = bw(AN.sine_sqnr_model(0.5, cfg33).deviation_bound_rel) + bw(AN.sine_sqnr_model(0.05, cfg33).deviation_bound_rel)
chk(f'F3.3 below the onset the SQNR rises by 20 dB per decade: SQNR(0.5 V_ref) - SQNR(0.05 V_ref) = {meas_sqnr(0.5) - meas_sqnr(0.05):.2f} dB = 20 dB within the sum of the two 7.3 bound widths = {tol20:.2f} dB',
    abs(meas_sqnr(0.5) - meas_sqnr(0.05) - 20.0) <= tol20, 'EMPIRICAL (uses the module bound)')
report(n0)
"""

F34_MD = r"""
## F3.4 Gaussian input loaded at $k\sigma$: SQNR against the loading factor $k$ (Richards (B.29)–(B.32), derived form)

* **Question.** For a zero-mean Gaussian input whose maximum representable value is $k$ standard deviations
  ($k\sigma_s=V_{ref}$ up to the one-LSB difference), how does the SQNR depend on $k$ and on the clipping that a small
  $k$ causes?
* **Prediction.** Ignoring clipping, $\mathrm{SQNR}=\sigma_s^2/(\Delta^2/12)=3\cdot4^{N}/k^2$, i.e.
  $6.0206\,N-20\log_{10}k+4.77$ dB (**DERIVED here**; Richards' ratio line before (B.32) agrees; his printed dB form carries
  $-4.77$, a 9.54 dB disagreement with that line, not adopted). For small $k$ clipping adds error power and the SQNR falls
  below this line; for large $k$ the line holds but the signal is small compared with the range.
* **Axes and units.** Left: $k$ [1] (log) against SQNR [dB] for $N=8$; right: measured − derived line [dB].
* **Traces.** Measured on $4\cdot10^5$ seeded draws per $k$ ($\pm z$ SE, Bonferroni, 10 points); 7.3 model with
  clipping (closed form; solid); derived no-clipping line $6.0206N-20\log_{10}k+4.77$ (dashed); the **printed**
  $-4.77$ form (gray dotted, labelled NOT ADOPTED). Oracles: exact arithmetic of $3\cdot4^N/k^2$ and the delta-method
  standard error of the ratio of mean squares.
* **Assumptions.** Gaussian zero-mean input (Stage 6 assumption for the analog noise; here the *signal-like* input); EXAMPLE
  $N=8$, $V_{ref}=1$ V, $\sigma_s=V_{ref}/k$; MODEL hypotheses for the quantization part; the clipping part is exact.
* **Invalid inferences.** Neither the printed nor the derived dB form is a measured ADC performance. (B.32) is a Gaussian
  MODEL; "SQNR at $k=4$ is 40.9 dB" is a statement about an ideal rounding quantizer, not about SNR after processing
  (processing gain is not modelled).
"""

F34_CODE = r"""
cfg34 = adc.ADCConfig(8, 1.0)
KS34 = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0])
n34 = 400_000
f34 = []
for i, k in enumerate(KS34):
    sg = 1.0 / float(k)
    x = sg * np.random.default_rng(750000 + i).standard_normal(n34)
    out = adc.quantize(x, cfg34)
    u, v = x * x, out.error_v ** 2
    mu_, mv_ = float(np.mean(u)), float(np.mean(v))
    cov_uv = float(np.mean((u - mu_) * (v - mv_)))
    se_ln = math.sqrt(max(float(np.var(u)) / (n34 * mu_ * mu_) + float(np.var(v)) / (n34 * mv_ * mv_) - 2.0 * cov_uv / (n34 * mu_ * mv_), 0.0))
    gm = AN.gaussian_sqnr_model(sg, cfg34)
    f34.append(dict(k=float(k), meas=10 * math.log10(mu_ / mv_), se=LOG10E4 * se_ln, gm=gm, sat=out.n_saturated,
                    derived=20 * 8 * math.log10(2) - 20 * math.log10(k) + 10 * math.log10(3), printed=20 * 8 * math.log10(2) - 20 * math.log10(k) - 10 * math.log10(3)))
zf34 = bonf_z(len(KS34))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].semilogx(KS34, [d['gm'].sqnr_db for d in f34], 'o-', mfc='none', color='tab:blue', ms=6, lw=0.8, label='7.3 model with clipping (closed form)')
ax[0].semilogx(KS34, [d['derived'] for d in f34], '--', color='tab:green', label='derived $6.0206N-20\\log_{10}k+4.77$ (no clipping)')
ax[0].semilogx(KS34, [d['printed'] for d in f34], ':', color='0.5', label='printed constant $-4.77$ (NOT ADOPTED)')
ax[0].errorbar(KS34, [d['meas'] for d in f34], yerr=[zf34 * d['se'] for d in f34], fmt='s', color='tab:red', ms=4, capsize=3, label=f'measured ($\\pm${zf34:.2f} SE)')
ax[0].set_xlabel('loading factor $k=V_{ref}/\\sigma_s$ [1]'); ax[0].set_ylabel('SQNR [dB]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('F3.4 Gaussian SQNR, N = 8 (EXAMPLE)')
ax[1].semilogx(KS34, [d['meas'] - d['derived'] for d in f34], 's-', color='tab:red', ms=4, lw=0.7, label='measured - derived line')
ax[1].semilogx(KS34, [d['gm'].sqnr_db - d['derived'] for d in f34], 'o-', mfc='none', color='tab:blue', ms=6, lw=0.8, label='model with clipping - derived line')
ax[1].axhline(0, color='k', lw=0.6); ax[1].set_xlabel('$k$ [1]'); ax[1].set_ylabel('dB'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('clipping lowers the SQNR below the derived line at small k')
fig.suptitle('SYNTHETIC - ideal quantizer, Gaussian input sigma_s = V_ref/k, 4e5 seeded draws per k (EXAMPLE N = 8)', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'k':>5s} {'P_sat (model)':>14s} {'derived dB':>11s} {'model dB':>9s} {'measured dB':>12s} {'SE':>7s} {'printed dB':>11s}")
for d in f34:
    print(f"{d['k']:5.1f} {d['gm'].saturated_fraction:14.3e} {d['derived']:11.3f} {d['gm'].sqnr_db:9.3f} {d['meas']:12.3f} {d['se']:7.4f} {d['printed']:11.3f}")
"""

F34_INTERP = r"""
**Interpretation.** For $k\ge4$ the measured SQNR follows the derived line $6.02N-20\log_{10}k+4.77$ dB to within a fraction of
a dB; for $k\lesssim3$ clipping of the Gaussian tails (probability $\approx2.7\cdot10^{-3}$ at $k=3$) adds an error power that
the closed form of 7.3 captures and the simple line does not. The printed $-4.77$ form would lie 9.54 dB below the
measurement at every $k$: the digital copy disagrees with the book's own preceding line and is **not** used. For the same
$N$, a Gaussian loaded at $k=4$ has an SQNR $9.0$ dB below that of a full-scale sine ($6.02N-7.27$ against $6.02N+1.76$ dB): the
price of keeping the Gaussian tails inside the range.
"""

F34_CHECKS = r"""
n0 = n_checks()
ok_f = True
for d in f34:
    k_ = Fraction(str(d['k']))
    ratio = 3 * Fraction(4) ** 8 / k_ ** 2
    ok_f &= 12 * Fraction(4) ** 7 / k_ ** 2 == ratio                         # (2^(N-1) Delta/k)^2 / (Delta^2/12) = 12 x 4^(N-1) / k^2 = 3 x 4^N / k^2
    ok_f &= abs(float(dec_db(ratio)) - d['derived']) <= 8 * EPS * 60          # 10 log10 of it = 6.0206 N - 20 log10 k + 4.7712 (60-digit decimals)
chk('F3.4 the ratio line of (B.32) is exact: (2^(N-1) Delta/k)^2/(Delta^2/12) = 12 x 4^(N-1)/k^2 = 3 x 4^N/k^2 for N = 8 and every k (exact rationals), and its dB value equals 6.0206 N - 20 log10 k + 4.7712 (60-digit decimals, 8 eps x 60 dB)', ok_f, 'DERIVED / EXACT')
chk('F3.4 the printed form -4.77 is 9.54 dB below the derived +4.77 form at every k (2 x 10 log10(3) = 9.5424 dB): the printed dB form disagrees with the ratio line (not adopted)',
    all(abs((d['derived'] - d['printed']) - 20 * math.log10(3.0)) <= 32 * EPS * 60 and abs((d['derived'] - d['printed']) - 9.5424) <= 5e-5 for d in f34), 'DERIVED (arithmetic; 32 eps x 60 dB: <= 8 roundings of <= ulp(60 dB) per value)')
bd = [d['gm'].deviation_bound_rel * d['gm'].step_v ** 2 / 12.0 / d['gm'].error_power_v2 for d in f34]
tol_db = [LOG10E4 * b for b in bd]
chk(f'F3.4 measured SQNR equals the 7.3 model with clipping within {zf34:.2f} SE (Bonferroni, 10 points) + the dB form of the quantization-part bound (rigorous without overload, EMPIRICAL under overload)',
    all(abs(d['meas'] - d['gm'].sqnr_db) <= zf34 * d['se'] + t_ for d, t_ in zip(f34, tol_db)), 'statistical (seeds fixed) + bound')
chk('F3.4 for k >= 4 (clipping probability < 1e-4) the measured SQNR is closer to the derived +4.77 form than to the printed -4.77 form (|meas - derived| < |meas - printed|; at k = 3 the clipped value happens to lie near the printed line, which is why only k >= 4 is claimed)',
    all(abs(d['meas'] - d['derived']) < abs(d['meas'] - d['printed']) for d in f34 if d['k'] >= 4.0), 'EMPIRICAL')
chk('F3.4 for k >= 4 (clipping probability < 1e-4) the measured SQNR is within z SE + the clipping share 4.34 P_clip / P_q of the derived line',
    all(abs(d['meas'] - d['derived']) <= zf34 * d['se'] + LOG10E4 * d['gm'].clipping_power_v2 / (d['gm'].step_v ** 2 / 12.0) + t_ for d, t_ in zip(f34, tol_db) if d['k'] >= 4.0), 'statistical + DERIVED')
chk('F3.4 clipping lowers the SQNR below the derived line for small k: model(k = 1.5) < derived(k = 1.5) by more than 10 dB', f34[0]['gm'].sqnr_db < f34[0]['derived'] - 10.0, 'DERIVED')
report(n0)
"""

F35_MD = r"""
## F3.5 Is the quantization noise white? Oversampled correlated analog noise (hypothesis H5)

* **Question.** The total power $\sigma^2+\Delta^2/12$ needs no whiteness; but the statement "quantization noise is white over
  $[0,f_s/2]$" (a spectral claim, hypothesis H5) does. When does it fail?
* **Prediction.** For two samples with analog correlation $\rho$ the exact error correlation is a double Fourier series
  (7.3, DERIVED); to leading order $\approx(6/\pi^2)\exp(-4\pi^2(1-\rho)/\alpha^2)$, a rule that is within 15 % of the series only up to
  $\rho\approx0.99$ (it is 22 % low at $\rho=0.998$ and 30 % low at $\rho=0.9995$; $\alpha=1$, $\mu=0.3\Delta$). The error is white as long as the analog
  samples decorrelate ($1-\rho\gtrsim\alpha^2/4\pi^2$); for **oversampled** (strongly correlated) analog noise the error
  becomes correlated while the **total** power stays $\sigma^2+\Delta^2/12$. Butterworth-2 analog correlation at spacing
  $h$: $\rho=e^{-ah}(\cos ah+\sin ah)$, $a=\omega_c/\sqrt2$.
* **Axes and units.** (a) analog lag-1 correlation $\rho$ [1] against error lag-1 correlation [1]: series (line) and
  three measured spacings (markers, error bars: $t$-quantile × block standard error); (b) sample spacing $h$ [s] (log)
  against $P_{out}/(\sigma^2+\Delta^2/12)$ [1].
* **Traces.** 7.3 series; measured on $2\cdot10^5$ samples at $h=5$ µs, 0.2 µs, 0.05 µs (40 blocks of 5000; Bonferroni
  $t$ for 9 hypotheses); analytic $\rho(h)$ checked against a numerical cosine transform of $|H|^2$; EXAMPLE
  $\alpha=1$, $\mu=0.3\Delta$.
* **Assumptions.** Gaussian stationary analog noise; both samples of a pair at the same deterministic level; spectral
  whiteness of the quantization error is a **claim of Stage 7.3 that needs the analog correlation**; EXAMPLE chain.
* **Invalid inferences.** The lag-1 correlation does not bound the sum over higher lags; the figure does not give a PSD.
  The correlation of the error is not the correlation of a converter's real noise.
"""

F35_CODE = r"""
H35 = (5e-6, 2e-7, 5e-8)
NW, BLK = 200_000, 40
cfgw = AN.config_for_alpha(SIG3, 1.0, 12)
aeff_w = cfgw.step_v / SIG3
muw = 0.3 * cfgw.step_v
aw = TWO_PI * 100e3 / math.sqrt(2.0)
def lag1(u):
    return float(np.corrcoef(u[:-1], u[1:])[0, 1])
def rho_butter2(h):
    return math.exp(-aw * h) * (math.cos(aw * h) + math.sin(aw * h))
def rho_quad(h):
    # independent: cosine transform of |H|^2 = 1 / (1 + (f/f_c)^4) (QAWF), normalised by its integral
    with warnings.catch_warnings():
        # harmless: QAWF reports a roundoff-level error estimate for the oscillatory tail; the value is checked against the analytic rho below (1e-7)
        warnings.simplefilter('ignore', integrate.IntegrationWarning)
        num = integrate.quad(lambda f: 1.0 / (1.0 + (f / 100e3) ** 4), 0.0, math.inf, weight='cos', wvar=TWO_PI * h)[0]
        den = integrate.quad(lambda f: 1.0 / (1.0 + (f / 100e3) ** 4), 0.0, math.inf)[0]
    return num / den
f35 = []
for i, h in enumerate(H35):
    tw = np.arange(NW) * h
    o = NP.observable_if(CHAIN3, tw, np.full(NW, muw), sources=(SRC3,), seed=760000 + i, start='stationary',
                         deterministic_provenance='constant level 0.3 Delta (EXAMPLE) at the output of an EXAMPLE Butterworth-2 chain')
    m = AN.measure_realization(o, cfgw)
    assert m.n_used == NW
    e = m.adc_output.error_v; nz = o.noise_v; y_s = m.adc_output.level_v - o.deterministic_v
    be =[lag1(e[j * (NW // BLK):(j + 1) * (NW // BLK)]) for j in range(BLK)]
    bn = [lag1(nz[j * (NW // BLK):(j + 1) * (NW // BLK)]) for j in range(BLK)]
    bp = [float(np.mean(y_s[j * (NW // BLK):(j + 1) * (NW // BLK)] ** 2)) / SIG3 ** 2 for j in range(BLK)]
    rho = rho_butter2(h)
    pred = AN.gaussian_error_lag_correlation(muw, SIG3, cfgw, rho).error_correlation
    f35.append(dict(h=h, m=m, rho=rho, rho_q=rho_quad(h), pred=pred, be=np.array(be), bn=np.array(bn), bp=np.array(bp)))
tc35 = bonf_t(9, BLK - 1)
rho_g = np.array([-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 0.998, 0.9995])
pred_g = np.array([AN.gaussian_error_lag_correlation(muw, SIG3, cfgw, float(r_)).error_correlation for r_ in rho_g])
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.5))
rho_f = 1.0 - np.concatenate((np.geomspace(1.4, 0.01, 40), np.geomspace(0.01, 3e-4, 25)[1:]))
pred_f = np.array([AN.gaussian_error_lag_correlation(muw, SIG3, cfgw, float(r_)).error_correlation for r_ in rho_f])
ax[0].semilogx(1.0 - rho_f, pred_f, '-', color='tab:blue', label='exact series (7.3), $\\alpha$ = 1, $\\mu$ = 0.3 $\\Delta$')
ax[0].semilogx(1.0 - rho_f, (6 / math.pi ** 2) * np.exp(-4 * math.pi ** 2 * (1 - rho_f) / aeff_w ** 2), ':', color='0.5', label='leading-order $(6/\\pi^2)e^{-4\\pi^2(1-\\rho)/\\alpha^2}$')
for d in f35:
    ax[0].errorbar([1.0 - d['rho']], [d['be'].mean()], yerr=[tc35 * d['be'].std(ddof=1) / math.sqrt(BLK)], fmt='s', color='tab:red', capsize=3, ms=5)
    ax[0].annotate(f"h = {d['h']:.0e} s", (1.0 - d['rho'], d['be'].mean()), textcoords='offset points', xytext=(8, 6), fontsize=7)
ax[0].invert_xaxis()
ax[0].set_xlabel('1 - analog lag-1 correlation $\\rho$ [1] (log; samples decorrelate to the left)'); ax[0].set_ylabel('error lag-1 correlation [1]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('(a) the error is white only for decorrelated analog samples')
for d in f35:
    ax[1].errorbar([d['h']], [d['bp'].mean() / (1 + aeff_w ** 2 / 12)], yerr=[tc35 * d['bp'].std(ddof=1) / math.sqrt(BLK) / (1 + aeff_w ** 2 / 12)], fmt='s', color='tab:red', capsize=3, ms=5)
ax[1].axhline(1.0, color='k', lw=0.8); ax[1].set_xscale('log'); ax[1].set_ylim(0.8, 1.2)
ax[1].set_xlabel('sample spacing h [s]'); ax[1].set_ylabel('$P_{out}/(\\sigma^2+\\Delta^2/12)$ [1]'); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('(b) the TOTAL power is unaffected by the correlation')
fig.suptitle('F3.5 SYNTHETIC - EXAMPLE Butterworth-2 chain, alpha = 1, mu = 0.3 Delta; 2e5 samples per spacing, 40 blocks', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'h [s]':>8s} {'rho analytic':>13s} {'rho quad':>10s} {'rho meas':>10s} {'err lag1 meas':>14s} {'series':>8s} {'P_out ratio':>12s} {'whiteness diag':>15s}")
for d in f35:
    print(f"{d['h']:8.0e} {d['rho']:13.6f} {d['rho_q']:10.6f} {d['bn'].mean():10.6f} {d['be'].mean():14.4f} {d['pred']:8.4f} {d['bp'].mean() / (1 + aeff_w ** 2 / 12):12.4f} {d['m'].error_whiteness_check:>15s}")
"""

F35_INTERP = r"""
**Interpretation.** At 5 µs spacing the analog samples are almost independent ($\rho\approx0.02$) and the error is white;
at 0.2 µs and 0.05 µs the analog noise is oversampled ($\rho\approx0.98$–$0.9998$) and the error correlation rises
to the value predicted by the series, i.e. the quantization noise is **not** white: its low-frequency content is larger than
the "flat $\Delta^2/12$ over $[0,f_s/2]$" statement says, and an in-band noise estimate based on H5 would be optimistic.
(The leading-order rule of 7.3 is within 15 % of the exact series only up to $\rho\approx0.99$; beyond that it
underestimates the exact correlation: $-22$ % at $\rho=0.998$ and $-30$ % at $\rho=0.9995$ for $\alpha=1$, $\mu=0.3\Delta$.
The two oversampled spacings above lie in that range, so the exact series, not the rule, is the reference.)
The total power is unchanged within the statistical error (panel b): the whiteness hypothesis is needed for spectral
statements only.
"""

F35_CHECKS = r"""
n0 = n_checks()
chk('F3.5 analytic Butterworth-2 analog correlation exp(-a h)(cos a h + sin a h) equals the independent cosine transform of |H|^2 (QAWF) within 1e-7 at the three spacings',
    all(abs(d['rho'] - d['rho_q']) <= 1e-7 for d in f35), 'DERIVED (quad tolerance)')
chk(f'F3.5 measured analog lag-1 correlation (mean of 40 blocks) equals the analytic value within {tc35:.2f} block standard errors (t, Bonferroni, 9 hypotheses)',
    all(abs(d['bn'].mean() - d['rho']) <= tc35 * d['bn'].std(ddof=1) / math.sqrt(BLK) for d in f35), 'statistical (seeds fixed)')
chk(f'F3.5 measured error lag-1 correlation equals the 7.3 exact series (analytic rho) within {tc35:.2f} block standard errors',
    all(abs(d['be'].mean() - d['pred']) <= tc35 * d['be'].std(ddof=1) / math.sqrt(BLK) for d in f35), 'statistical (seeds fixed)')
chk(f'F3.5 total output noise power equals sigma^2 + Delta^2/12 (alpha = 1) within {tc35:.2f} block standard errors at all three spacings: the total power does not need whiteness',
    all(abs(d['bp'].mean() / (1 + aeff_w ** 2 / 12) - 1.0) <= tc35 * d['bp'].std(ddof=1) / math.sqrt(BLK) / (1 + aeff_w ** 2 / 12) + 1e-8 for d in f35), 'statistical (seeds fixed)')
chk('F3.5 the error is white at 5 us (|series lag-1| <= 0.05, the 7.3 policy) and NOT white at 0.2 us and 0.05 us (series lag-1 > 0.3)',
    abs(f35[0]['pred']) <= 0.05 and f35[1]['pred'] > 0.3 and f35[2]['pred'] > 0.3, 'DERIVED')
chk('F3.5 the module whiteness diagnostics agree: PASS at 5 us, SUSPECT at 0.2 us and 0.05 us (|error lag-1| vs 4/sqrt(n))',
    [d['m'].error_whiteness_check for d in f35] == ['PASS', 'SUSPECT', 'SUSPECT'], 'EMPIRICAL (seeds fixed)')
lead_g = (6 / math.pi ** 2) * np.exp(-4 * math.pi ** 2 * (1 - rho_g) / aeff_w ** 2)
with np.errstate(divide='ignore', invalid='ignore'):      # harmless: the exact series is 0 at rho = 0 (ratio unused there; only rho >= 0.9 is printed and checked)
    dev_l = lead_g / pred_g - 1.0
print('leading-order estimate / exact series - 1 at alpha = 1, mu = 0.3 Delta:', ', '.join(f'rho = {r_:g}: {v_:+.3f}' for r_, v_ in zip(rho_g, dev_l) if r_ >= 0.9))
chk('F3.5 the leading-order rule (6/pi^2) exp(-4 pi^2 (1 - rho)/alpha^2) is within 15 % of the exact series for 0.9 <= rho <= 0.99 and UNDERESTIMATES it beyond (22 % low at rho = 0.998): the exact series, not the rule, is used '
    '(a documented limit of the rule: higher harmonics matter as rho -> 1)',
    all(abs(v_) <= 0.15 for r_, v_ in zip(rho_g, dev_l) if 0.9 <= r_ <= 0.99) and dev_l[-1] < -0.15 and dev_l[-2] < -0.15, 'EMPIRICAL (this alpha and mu; finding recorded for the 7.3 text)')
report(n0)
"""

F36_MD = r"""
## F3.6 A Stage 6 scene in the loop: one seeded realization of the scene output, quantized

* **Question.** For the EXAMPLE Stage 6 scene (low-pass chain with an IF-amplifier noise source), what do the seeded observable
  realization and its quantization look like, and which of the statistical statements of F3.1 can be applied to it?
* **Prediction.** The realization is `observable_v = deterministic_v + noise_v` with the deterministic part equal to the
  Stage 6 output **bit for bit** and a variance equal to the Stage 6 noise block's; the codes equal the Part 1 quantizer
  of it; $|e|\le\Delta/2$ without saturation. At $f_s=65.536$ kHz the 500 Hz-bandwidth noise is **strongly correlated**
  from sample to sample, so the independence assumption of the standard errors **fails** and the module's independence
  diagnostic must say `SUSPECT`: the measured noise increase of this record is an illustration, not a test of F3.1.
* **Axes and units.** (a) time [ms] against voltage [V]; (b) time [ms] against $e/\Delta$ [1], for $\alpha=1$ and $\alpha=4$.
* **Traces.** Observable (gray), deterministic Stage 6 output (dashed), quantized level for $\alpha=1$ (red steps).
  EXAMPLE chain: Butterworth-4, $f_c=500$ Hz, $e_n=1$ mV/$\sqrt{\rm Hz}$ (scaled scene); $N=8$ with $V_{ref}$ set so that
  $\Delta=\alpha\sigma$; seed 7.
* **Assumptions.** MODEL: the analog noise is the Stage 6 white source filtered by the chain (Gaussian, stationary after
  warm-up; warm-up samples excluded by the module); EXACT: the deterministic part is the Stage 6 output at the sample instants
  (its certified bound is small at this $f_s$); EXAMPLE values and an EMPIRICAL (seeded) diagnostic.
* **Invalid inferences.** One short correlated record cannot validate or refute the MODEL; the standard errors printed for
  it are **not** valid (samples correlated). It is not a detection or SNR result (Stage 8).
"""

F36_CODE = r"""
CHAIN6S = CAS.IFChain(lpf=LP500, e_n_v_per_sqrt_hz=1e-3)
FS6S, N6S = 65536.0, 500
t6s = grid(FS6S, N6S)
CFG6S = S6.Stage6Config(chain=CHAIN6S, stage5=cfg5(), realization=S6.RealizationSpec(seed=7))
r6s = S6.simulate(CFG6S, t6s)
o6 = r6s.realization
sig6 = math.sqrt(o6.noise_variance_v2)
f36 = {}
for al in (1.0, 4.0):
    cfg = AN.config_for_alpha(sig6, al, 8)
    f36[al] = (cfg, AN.measure_realization(o6, cfg))
fig, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
tm = t6s * 1e3
ax[0].plot(tm, o6.observable_v, '-', color='0.55', lw=1.0, label='observable = deterministic + noise')
ax[0].plot(tm, o6.deterministic_v, '--', color='tab:blue', lw=1.0, label='Stage 6 deterministic output')
ax[0].step(f36[1.0][1].adc_output.t_s * 1e3, f36[1.0][1].adc_output.level_v, where='mid', color='tab:red', lw=1.0, label='quantized, $\\alpha$ = 1')
ax[0].set_ylabel('V'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
for al, c_ in ((1.0, 'tab:red'), (4.0, 'tab:green')):
    cfg, m = f36[al]
    ax[1].plot(m.adc_output.t_s * 1e3, m.adc_output.error_v / cfg.step_v, 'o-', ms=3, lw=0.6, color=c_, label=f'$\\alpha$ = {al:g}: e/$\\Delta$')
ax[1].axhline(0.5, color='k', ls=':', lw=0.8); ax[1].axhline(-0.5, color='k', ls=':', lw=0.8)
ax[1].set_xlabel('t [ms] (last 2 ms of the 7.6 ms record shown)'); ax[1].set_ylabel('$e/\\Delta$ [1]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_xlim(tm[-1] - 2.0, tm[-1])
fig.suptitle('F3.6 SYNTHETIC - Stage 6 scene (EXAMPLE, scaled) with one seeded noise realization (seed 7), f_s = 65.536 kHz, ADC EXAMPLE N = 8', fontsize=9)
plt.tight_layout(); plt.show()
print(f'sigma (Stage 6 noise block) = {sig6:.5f} V; n = {N6S}; warm-up samples excluded by the module: {f36[1.0][1].n_excluded_warm_up}; peak of the deterministic output {np.max(np.abs(o6.deterministic_v)):.4f} V')
for al, (cfg, m) in f36.items():
    print(f'alpha = {al:g}: Delta = {cfg.step_v:.5f} V, V_ref = {cfg.v_ref_v:.4f} V; n_used {m.n_used}; measured noise increase {m.noise_increase_db_measured:.3f} dB (MODEL {AN.noise_increase_db(m.alpha):.3f} dB; '
          f'SE {m.se["noise_increase_db"]:.3f} dB NOT valid: independence diagnostic = {m.iid_check}, lag-1 of the noise {m.lag1_noise_autocorrelation:.3f}); saturated {m.n_saturated}')
"""

F36_INTERP = r"""
**Interpretation.** The quantization error is confined to $\pm\Delta/2$ and, at $\alpha=1$, looks like noise of that size
superimposed on the realization; at $\alpha=4$ the steps are visible. Because the noise of this chain is oversampled by
$f_s/(2f_c)\approx65$, successive samples are almost identical (lag-1 correlation close to 1) and the module flags the
independence assumption as violated: the dB figures printed for this record carry no usable standard error. To test the
MODEL on Stage 6 noise one must decorrelate the samples (as in F3.1, spacing $\ge$ many correlation times) or use the exact
series, never a short oversampled record.
"""

F36_CHECKS = r"""
n0 = n_checks()
chk('F3.6 observable = deterministic + noise exactly (floating-point sum), and the deterministic part equals the Stage 6 output_v bit for bit',
    np.array_equal(o6.observable_v, o6.deterministic_v + o6.noise_v) and np.array_equal(o6.deterministic_v, r6s.output_v), 'EXACT')
chk('F3.6 the realization variance equals the Stage 6 noise block total variance within 16 eps relative (same Lyapunov solution)',
    abs(o6.noise_variance_v2 / r6s.noise.total_variance_v2 - 1.0) <= 16 * EPS, 'EXACT (same computation)')
ok_c = True; ok_e = True
for al, (cfg, m) in f36.items():
    idx = np.flatnonzero(~np.asarray(o6.noise_warm_up, dtype=bool))
    ref = adc.quantize(o6.observable_v[idx], cfg)
    ok_c &= np.array_equal(m.adc_output.codes, ref.codes) and m.n_used == idx.size
    ok_e &= m.n_saturated == 0 and np.all(np.abs(m.adc_output.error_v) <= 0.5 * cfg.step_v)
chk('F3.6 codes equal adc.quantize of the observable (warm-up excluded as the module states) for both alpha, bit for bit', ok_c, 'EXACT')
chk('F3.6 no saturation and |e| <= Delta/2 for both alpha (V_ref = alpha sigma 2^7 covers the deterministic peak plus noise)', ok_e, 'EXACT')
chk('F3.6 at f_s = 65.536 kHz the noise is oversampled: lag-1 correlation of the noise > 0.9 and the independence diagnostic is SUSPECT for both alpha (the printed SEs are not valid)',
    all(m.iid_check == 'SUSPECT' and m.lag1_noise_autocorrelation > 0.9 for _, (cfg, m) in f36.items()), 'EMPIRICAL (seed fixed; analytic lag-1 ~ 0.999)')
report(n0)
"""

P3_CHECK_MD = r"""
## Check block (Part 3)
"""

P3_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P3")} checks (Part 3)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P3') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P3'), 'a Part 3 check failed'
"""

P3_SUMMARY = r"""
## Part 3 summary — quantization noise versus analog noise

| Statement (SYNTHETIC; EXAMPLE chain and values) | Status |
|---|---|
| Total noise $\sigma^2+\Delta^2/12$ and the increase $10\log_{10}(1+\alpha^2/12)$ (Richards B.27) | MODEL; algebra EXACT; **valid for $\alpha\lesssim2.2$** (5 %), checked against the exact Gaussian reference and seeded realizations |
| For $\sigma\ll\Delta$ the error is correlated with the noise ($\to-1$), the output noise depends on $\mu/\Delta$, and can be exactly 0 | DERIVED (series, independent quad); the MODEL **fails** there |
| Conditional SQNR of a sine: 20 dB/decade, onset at the 7.1 range edge (earlier with offset), collapse under clipping | clipping part EXACT (closed form = quadrature); quantization part MODEL |
| Gaussian input at $k\sigma$: $6.02N-20\log_{10}k+4.77$ dB (derived; printed (B.32) constant NOT adopted) | DERIVED; clipping lowers it for $k\lesssim3$ |
| White quantization error over $[0,f_s/2]$ | MODEL H5; **fails** for oversampled correlated analog noise; the total power does not need it |
| Realization of the Stage 6 scene | seeded, exact discretization; oversampled records are flagged SUSPECT, never used for a test |
| **Not shown** | converter thermal noise, DNL / INL, jitter, dither, ENOB, 1/f noise (excluded by Stage 6), non-Gaussian noise |
"""


# ====================================================================================================== PART 4
P4_INTRO = r"""
# Part 4 — full scale, saturation, dynamic range, resolution (increment 7.4, `fmcwsim/adc_range.py`)

The 7.1 no-overload range $[L,U)=[(c_{\min}-\tfrac12)\Delta,(c_{\max}+\tfrac12)\Delta)$ is **asymmetric**. Hence (i) the margin of a
signal's extremes against it must use $L$ and $U$, not $\pm V_{ref}$; (ii) the Gaussian saturation probability is the
**general** expression $P=\Phi\!\left(\frac{L-\mu}{\sigma}\right)+1-\Phi\!\left(\frac{U-\mu}{\sigma}\right)$; the **centred** form
$P(|x|>V)=\mathrm{erfc}\!\left(\frac{V}{\sigma\sqrt2}\right)$ holds only for a zero-mean input and a symmetric range and is never
applied silently (it is refused for $\mu\ne0$ and for asymmetric limits); (iii) the dynamic range of the textbook formula
refers to a full-scale sine that slightly exceeds the range. Everything below is for the **EXAMPLE** ADCs stated; the
laboratory ADC is UNKNOWN. The peak of a record is the peak of its **samples**: the continuous-time extremum between samples
is not bounded.
"""

P4_SETUP = r"""
PART = 'P4'
def p_indep(mu, sigma, lo, hi):
    # Gaussian tail mass outside [lo, hi) by mpmath quadrature of the DENSITY (independent of the erfc closed form of 7.4)
    mu_, s_ = mpmath.mpf(mu), mpmath.mpf(sigma)
    pdf = lambda x: mpmath.exp(-((x - mu_) / s_) ** 2 / 2) / (s_ * mpmath.sqrt(2 * mpmath.pi))
    tot = mpmath.mpf(0)
    if lo != -math.inf:
        pts = [-mpmath.inf] + ([mu_] if mu_ < lo else []) + [mpmath.mpf(lo)]
        tot += mpmath.quad(pdf, pts)
    if hi != math.inf:
        pts = [mpmath.mpf(hi)] + ([mu_] if mu_ > hi else []) + [mpmath.inf]
        tot += mpmath.quad(pdf, pts)
    return float(tot)
def tol_erfc(sigma, mu, lo, hi):
    # DERIVED relative tolerance of a 0.5 erfc(z) tail: d ln erfc / dz ~ -2 z, z = (limit - mu)/(sigma sqrt 2) carries ~3 roundings: 16 eps z^2 + 16 eps
    z2 = max(((hi - mu) / (sigma * math.sqrt(2.0))) ** 2 if math.isfinite(hi) else 0.0, ((mu - lo) / (sigma * math.sqrt(2.0))) ** 2 if math.isfinite(lo) else 0.0)
    return 16 * EPS * z2 + 16 * EPS
print('EXAMPLE ADC configurations only; the laboratory ADC is UNKNOWN.')
"""

F41_MD = r"""
## F4.1 Saturation margin of the Stage 6 peak against the actual (asymmetric) range, and the reach of its bound

* **Question.** How much headroom does the Stage 6 deterministic output leave in an $N$-bit quantizer as a function of
  $V_{ref}$, can the margin be certified, and how much does a *sample* peak understate the continuous peak?
* **Prediction.** Margins are exact arithmetic against $U$ and $L$: $U-\max$, $\min-L$; the headroom (dB) is the
  minimum over both sides of $20\log_{10}(\mathrm{limit}/\mathrm{extreme})$; saturation sets in exactly when the extreme reaches
  $U$ (a sample **equal** to $U$ saturates, equal to $L$ does not). The certified Stage 6 deviation bound (routes 6.2a / 6.2b only)
  widens the extremes; it can be large (the scene below starts from rest at 3 ms). A sample peak of a tone sampled near
  Nyquist can be **well below** the continuous amplitude.
* **Axes and units.** (a) $V_{ref}$ [V] (log) against headroom [dB], nominal and with the certified bound; (b) the record [V]
  against sample index with the limits $U$, $L$ of three $V_{ref}$; (c) $f_s$ [Hz] against (sample peak)/(continuous
  amplitude) [1] for the 860 Hz beat of Part 2.
* **Traces.** (a), (b): Stage 6 real output of the EXAMPLE scaled scene, Butterworth-4 $f_c=500$ Hz chain, record of 300
  samples at $2^{17}$ Hz from $t_0=3$ ms (route 6.2a, output tolerance raised to 5 V because the certified bound of a record
  started from rest is large); ADC EXAMPLE $N=10$, $V_{ref}\in\{0.5,1,2,4,8\}$ V (powers of two: every limit exact). (c) Part 2
  samples. Oracles: exact rationals for margins, mpmath for headroom, `adc.quantize` at the exact edges.
* **Assumptions.** The peak is that of the supplied samples (warm-up samples included); the bound is the maximum finite
  `total_deviation_bound_v`; EXAMPLE $N$ and $V_{ref}$.
* **Invalid inferences.** A nominal margin is **not** a guarantee for the continuous signal (the extremum between samples is
  not bounded); a certified margin exists only where Stage 6 provides a bound (here yes, for the unity 6.3 route no: it
  is reported NOT_EVALUATED, never silently zero). No statement about any real receiver gain plan.
"""

F41_CODE = r"""
cfg41 = S6.Stage6Config(chain=CAS.IFChain(lpf=LP500), stage5=cfg5(), output_tolerance_v=5.0)
FS41, N41, T41 = 2.0 ** 17, 300, 3.0e-3
t41 = T41 + np.arange(N41) / FS41
r41 = S6.simulate(cfg41, t41)
pk41 = AR.stage6_peak(r41)
VREFS41, NB41 = (0.5, 1.0, 2.0, 4.0, 8.0), 10
rows41 = []
for v in VREFS41:
    cfg = adc.ADCConfig(NB41, v)
    rows41.append(dict(v=v, cfg=cfg, m=AR.saturation_margin_stage6(cfg, r41), out=adc.quantize(r41.output_v, cfg)))
r41u = S6.simulate(CFG_UNITY, grid(20000.0, 40))
pk41u = AR.stage6_peak(r41u)
m41u = AR.saturation_margin_from_peak(adc.ADCConfig(8, 8.0), pk41u)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
vv = np.array(VREFS41)
hn = np.array([r['m'].headroom_db for r in rows41]); hb = np.array([r['m'].headroom_bounded_db for r in rows41])
ax[0].semilogx(vv, hn, 'o-', color='tab:blue', label='nominal (sample peak)')
ax[0].semilogx(vv, hb, 's--', color='tab:red', label=f'with certified bound ({pk41.deviation_bound_v:.2f} V)')
for r in rows41:
    if r['out'].n_saturated:
        ax[0].plot([r['v']], [r['m'].headroom_db], 'o', ms=12, mfc='none', color='k')
ax[0].axhline(0, color='k', lw=0.8); ax[0].set_xlabel('$V_{ref}$ [V]'); ax[0].set_ylabel('headroom [dB]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('(a) headroom (ringed: adc.quantize saturates)')
ax[1].plot(r41.output_v, '-', color='tab:blue', lw=1.0, label='Stage 6 output (samples)')
for v, c_ in ((1.0, 'tab:red'), (2.0, 'tab:orange'), (4.0, 'tab:green')):
    lo, hi = adc.ADCConfig(NB41, v).no_overload_range_v
    ax[1].axhline(hi, color=c_, ls='--', lw=0.8, label=f'U, L for V_ref = {v:g} V'); ax[1].axhline(lo, color=c_, ls='--', lw=0.8)
ax[1].axhline(pk41.max_v + pk41.deviation_bound_v, color='k', ls=':', lw=0.8, label='max + certified bound')
ax[1].axhline(pk41.min_v - pk41.deviation_bound_v, color='k', ls=':', lw=0.8)
ax[1].set_xlabel('sample index'); ax[1].set_ylabel('V'); ax[1].legend(fontsize=6.5, loc='upper right'); ax[1].grid(alpha=0.3)
ax[1].set_title('(b) record against the asymmetric limits (N = 10)')
fsl = np.array(FS_LIST)
pk_ratio = np.array([np.max(np.abs(f21[f]['r7'].channel('real').x_v)) / AMP for f in FS_LIST])
ax[2].semilogx(fsl, pk_ratio, 'o-', color='tab:purple'); ax[2].axhline(1.0, color='k', lw=0.8)
ax[2].set_xlabel('$f_s$ [Hz]'); ax[2].set_ylabel('sample peak / continuous amplitude [1]'); ax[2].grid(alpha=0.3, which='both')
ax[2].set_title('(c) the sample peak understates the continuous peak')
fig.suptitle('F4.1 SYNTHETIC - saturation margin of the Stage 6 output (EXAMPLE scene, EXAMPLE ADC N = 10); (a), (b): LP500 chain record from rest', fontsize=9)
plt.tight_layout(); plt.show()
print(f'record: max {pk41.max_v:.4f} V, min {pk41.min_v:.4f} V, certified bound {pk41.deviation_bound_v:.4f} V ({pk41.deviation_status[:60]}...)')
print(f"{'V_ref':>6s} {'L [V]':>10s} {'U [V]':>10s} {'upper margin':>13s} {'lower margin':>13s} {'headroom dB':>12s} {'bounded dB':>11s} {'nominal':>8s} {'guaranteed':>11s} {'saturated (quantize)':>21s}")
for r in rows41:
    m = r['m']
    print(f"{r['v']:6.1f} {m.lower_limit_v:10.5f} {m.upper_limit_v:10.5f} {m.upper_margin_v:13.5f} {m.lower_margin_v:13.5f} {m.headroom_db:12.3f} {m.headroom_bounded_db:11.3f} {str(m.no_overload_nominal):>8s} {str(m.no_overload_guaranteed):>11s} {r['out'].n_saturated:21d}")
print(f'unity 6.3 route: deviation bound {pk41u.deviation_bound_v}; status: {pk41u.deviation_status[:70]}...; bounded headroom {m41u.headroom_bounded_db}')
"""

F41_INTERP = r"""
**Interpretation.** The margins and the headroom follow the asymmetric $L$, $U$ exactly and the nominal flag agrees with
`adc.quantize` at every $V_{ref}$. The certified bound of this record (started from rest) is larger than the signal itself, so a
margin *guaranteed* for the true waveform needs a $V_{ref}$ a factor 2 larger than the nominal one (4 V instead of 2 V here): the bound is
honest, not tight. For the unity route no bound exists and the bounded fields are NOT_EVALUATED. Panel (c): near
Nyquist the sample peak is a few percent below the true amplitude, so a headroom computed from samples overstates the
true headroom.
"""

F41_CHECKS = r"""
n0 = n_checks()
b41 = pk41.deviation_bound_v
ok_m = True; ok_f = True; ok_h = True; ok_e = True; ok_g = True
for r in rows41:
    m, cfg, out = r['m'], r['cfg'], r['out']
    lo, hi = cfg.no_overload_range_v
    up_ex = Fraction(hi) - Fraction(pk41.max_v); dn_ex = Fraction(pk41.min_v) - Fraction(lo)
    ok_m &= abs(Fraction(m.upper_margin_v) - up_ex) <= Fraction(EPS) * abs(up_ex) and abs(Fraction(m.lower_margin_v) - dn_ex) <= Fraction(EPS) * abs(dn_ex)
    nom_ex = (Fraction(pk41.min_v) >= Fraction(lo)) and (Fraction(pk41.max_v) < Fraction(hi))
    ok_f &= (m.no_overload_nominal == nom_ex == (out.n_saturated == 0))
    g_ex = (Fraction(pk41.min_v) - Fraction(b41) >= Fraction(lo)) and (Fraction(pk41.max_v) + Fraction(b41) < Fraction(hi))
    ok_g &= (m.no_overload_guaranteed == g_ex)
    up_h = mpmath.mpf(0) if pk41.max_v <= 0 else 20 * mpmath.log10(mpmath.mpf(hi) / mpmath.mpf(pk41.max_v))
    dn_h = mpmath.inf if pk41.min_v >= 0 else 20 * mpmath.log10(mpmath.mpf(lo) / mpmath.mpf(pk41.min_v))
    h_ex = float(min(up_h, dn_h)) if pk41.max_v > 0 else float(dn_h)
    ok_h &= abs(m.headroom_db - h_ex) <= 8 * EPS * max(abs(h_ex), 1.0)
    edges = adc.quantize(np.array([hi, np.nextafter(hi, -np.inf), lo, np.nextafter(lo, -np.inf)]), cfg).saturated
    ok_e &= list(edges) == [True, False, False, True]
chk('F4.1 upper and lower margins equal U - max and min - L in exact rationals (one correctly rounded subtraction: error <= eps/2 relative; V_ref powers of two make L, U exact)', ok_m, 'EXACT / DERIVED')
chk('F4.1 the nominal no-overload flag equals the exact rational test (min >= L and max < U) AND equals "adc.quantize saturates no sample" at every V_ref', ok_f, 'EXACT')
chk('F4.1 the guaranteed flag (extremes widened by the certified bound) equals the exact rational test at every V_ref', ok_g, 'EXACT')
chk('F4.1 headroom = min over the two sides of 20 log10(limit/extreme) equals the 40-digit mpmath value within 8 eps relative', ok_h, 'DERIVED')
chk('F4.1 the saturation edges are exactly the 7.1 limits: v = U saturates, just below U does not, v = L does not, just below L does (adc.quantize, every V_ref)', ok_e, 'EXACT')
chk('F4.1 sine_onset_amplitude_v equals min(U, -L) with no offset and U - offset with offset (exact rationals); the bipolar range edge is U = V_ref - Delta/2',
    all(Fraction(AR.sine_onset_amplitude_v(r['cfg'])) == min(Fraction(r['cfg'].no_overload_range_v[1]), -Fraction(r['cfg'].no_overload_range_v[0])) == Fraction(r['v']) - Fraction(r['cfg'].step_v) / 2 for r in rows41), 'EXACT')
rq = AR.required_v_ref(NB41, 'bipolar', pk41.max_v, pk41.min_v, b41, headroom_db=6.0)
l1, u1 = -(1 + Fraction(1, 2 ** NB41)), 1 - Fraction(1, 2 ** NB41)               # limits at V_ref = 1 V, N = 10 (exact)
req_ex = max((Fraction(pk41.max_v) + Fraction(b41)) / u1, (Fraction(pk41.min_v) - Fraction(b41)) / l1)
ext41 = np.array([pk41.max_v + b41, pk41.min_v - b41])
ok_v = (abs(Fraction(rq.required_v_ref_v) - req_ex) <= 4 * Fraction(EPS) * req_ex
        and abs(rq.recommended_v_ref_v / (rq.required_v_ref_v * 10 ** (6.0 / 20.0)) - 1) <= 8 * EPS
        and not adc.quantize(ext41, adc.ADCConfig(NB41, rq.recommended_v_ref_v)).saturated.any()
        and adc.quantize(ext41, adc.ADCConfig(NB41, rq.required_v_ref_v * (1 - 1e-9))).saturated.any())
chk('F4.1 required V_ref equals max((max + b)/u1, (min - b)/l1) in exact rationals (4 eps); recommended = required x 10^(6/20); no saturation of the widened extremes at the recommended V_ref, saturation 1e-9 below the required one (N = 10)', ok_v, 'EXACT / DERIVED')
chk('F4.1 the unity (6.3 real) route gives NO deviation bound: stage6_peak says NOT_EVALUATED naming deviation_bound_v and the bounded headroom is NaN (never silently 0)',
    pk41u.deviation_bound_v is None and pk41u.deviation_status.startswith('NOT_EVALUATED: deviation_bound_v') and math.isnan(m41u.headroom_bounded_db) and m41u.no_overload_guaranteed is None, 'EXACT')
chk('F4.1 the sample peak never exceeds the continuous amplitude (tone fit) by more than 1e-9 V and is below it by more than 1 % at f_s = 1720 Hz (sample peak understates the continuous peak)',
    np.all(pk_ratio * AMP <= AMP + X_TOL) and pk_ratio[2] < 0.99, 'DERIVED (tone fit) / EMPIRICAL')
report(n0)
"""

F42_MD = r"""
## F4.2 Gaussian saturation probability: the general expression, the centred special case, and an offset

* **Question.** What is the probability that a Gaussian input saturates the $N$-bit quantizer, how wrong is the **centred**
  formula $\mathrm{erfc}(V_{ref}/\sigma\sqrt2)$ for the actual asymmetric range, and what does an offset do?
* **Prediction.** $P=\tfrac12\mathrm{erfc}\frac{\mu-L}{\sigma\sqrt2}+\tfrac12\mathrm{erfc}\frac{U-\mu}{\sigma\sqrt2}$ with the actual
  $L=-V_{ref}-\Delta/2$, $U=V_{ref}-\Delta/2$: for a **zero-mean** input and loading $k=V_{ref}/\sigma$ it differs from
  $\mathrm{erfc}(k/\sqrt2)$ by a factor $\approx[Q(k(1-\epsilon))+Q(k(1+\epsilon))]/2Q(k)$, $\epsilon=\Delta/2V_{ref}=2^{-N}$:
  noticeable for $N=4$ ($\approx1.2$ at $k=3$), small for $N=8$. A **nonzero mean** moves mass toward one limit: $P$ is not even
  in $\mu$, and the unipolar range ($[-\Delta/2,V_{ref}-\Delta/2)$) is centred at $V_{ref}/2$, not at 0. $\sigma=0$ (a point mass) is
  defined with the quantizer semantics.
* **Axes and units.** (a) $k=V_{ref}/\sigma$ [1] against $P$ [1] (log); (b) $\mu/V_{ref}$ [1] against $P$ [1] at $\sigma=V_{ref}/4$
  (log).
* **Traces.** General expression (solid; N = 4 and 8), centred special case (dashed), independent mpmath quadrature of the
  Gaussian density (×), Monte Carlo with `adc.quantize` saturation counts (circles; $10^6$ seeded draws, exact binomial test at
  family-wise level $10^{-3}$).
* **Assumptions.** MODEL: the quantizer input is a Gaussian random variable with the stated mean and standard deviation (project
  assumption of Stage 6 for white-source noise; EXAMPLE $V_{ref}=1$ V, $N=4,8$; non-Gaussian or non-stationary noise is not covered). Richards (B.29) states the
  loading $k\sigma_s=2^{b-1}\Delta$ with $k$ typically 3–4 and no probability; $\mathrm{erfc}(k/\sqrt2)$ is **derived here**, not
  from the book (2.7e-3 at $k=3$, 6.3e-5 at $k=4$).
* **Invalid inferences.** The centred value is **not** a bound or an approximation to quote for an ADC range; the closed form says
  nothing about the probability of *any* noisy sample of a real receiver (non-Gaussian tails, 1/f noise, interference).
"""

F42_CODE = r"""
cfgs42 = {4: adc.ADCConfig(4, 1.0), 8: adc.ADCConfig(8, 1.0)}
ks42 = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0])
gen42 = {n: np.array([AR.adc_clipping_probability(c, 0.0, 1.0 / k).probability for k in ks42]) for n, c in cfgs42.items()}
cent42 = np.array([AR.centred_symmetric_clipping_probability(1.0 / k, lower_v=-1.0, upper_v=1.0).probability for k in ks42])
ind42 = {n: np.array([p_indep(0.0, 1.0 / k, *c.no_overload_range_v) for k in ks42]) for n, c in cfgs42.items()}
MC_K = (2.0, 3.0, 4.0)
mc42 = {}
pv_mc = []
for n, c in cfgs42.items():
    for j, k in enumerate(MC_K):
        x = np.random.default_rng(770000 + 10 * n + j).standard_normal(1_000_000) / k
        cnt = adc.quantize(x, c).n_saturated
        p_ = AR.adc_clipping_probability(c, 0.0, 1.0 / k).probability
        mc42[(n, k)] = (cnt, p_)
        pv_mc.append(float(stats.binomtest(cnt, 1_000_000, p_).pvalue))
mu42 = np.linspace(-0.6, 0.6, 25)
cfg_bi, cfg_un = adc.ADCConfig(8, 1.0), adc.ADCConfig(8, 1.0, 'unipolar')
gen_mu = {n_: np.array([AR.adc_clipping_probability(c, m_, 0.25).probability for m_ in mu42]) for n_, c in (('bipolar', cfg_bi), ('unipolar', cfg_un))}
ind_mu = {n_: np.array([p_indep(m_, 0.25, *c.no_overload_range_v) for m_ in mu42[::4]]) for n_, c in (('bipolar', cfg_bi), ('unipolar', cfg_un))}
MC_MU = (-0.5, 0.0, 0.5)
mcmu = {}
for n_, c in (('bipolar', cfg_bi), ('unipolar', cfg_un)):
    for j, m_ in enumerate(MC_MU):
        x = m_ + 0.25 * np.random.default_rng(771000 + 10 * (n_ == 'unipolar') + j).standard_normal(1_000_000)
        cnt = adc.quantize(x, c).n_saturated
        p_ = AR.adc_clipping_probability(c, m_, 0.25).probability
        mcmu[(n_, m_)] = (cnt, p_)
        pv_mc.append(float(stats.binomtest(cnt, 1_000_000, p_).pvalue))
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
for n, c_ in ((4, 'tab:red'), (8, 'tab:blue')):
    ax[0].semilogy(ks42, gen42[n], '-', color=c_, label=f'general, N = {n}')
    ax[0].semilogy(ks42, ind42[n], 'x', color=c_, ms=7, label=f'independent quad, N = {n}')
    ax[0].semilogy(MC_K, [mc42[(n, k)][0] / 1e6 for k in MC_K], 'o', mfc='none', color=c_, ms=8, label=f'Monte Carlo, N = {n}')
ax[0].semilogy(ks42, cent42, 'k--', label='centred special case erfc($k/\\sqrt{2}$)')
ax[0].set_xlabel('loading $k=V_{ref}/\\sigma$ [1]'); ax[0].set_ylabel('saturation probability [1]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('(a) zero-mean Gaussian, bipolar range')
for n_, c_ in (('bipolar', 'tab:blue'), ('unipolar', 'tab:green')):
    ax[1].semilogy(mu42, gen_mu[n_], '-', color=c_, label=f'general, {n_} (N = 8)')
    ax[1].semilogy(mu42[::4], ind_mu[n_], 'x', color=c_, ms=7)
    ax[1].semilogy(MC_MU, [mcmu[(n_, m_)][0] / 1e6 for m_ in MC_MU], 'o', mfc='none', color=c_, ms=8)
ax[1].axhline(AR.centred_symmetric_clipping_probability(0.25, lower_v=-1.0, upper_v=1.0).probability, color='k', ls='--', lw=0.8, label='centred value at $\\mu=0$ only')
ax[1].set_xlabel('mean $\\mu/V_{ref}$ [1]'); ax[1].set_ylabel('saturation probability [1]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('(b) offset: $\\sigma=V_{ref}/4$; x = quad, o = Monte Carlo')
fig.suptitle('F4.2 SYNTHETIC - Gaussian saturation probability with the actual asymmetric 7.1 limits (EXAMPLE V_ref = 1 V)', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'k':>4s} {'centred erfc(k/sqrt2)':>22s} {'general N=8':>13s} {'ratio':>7s} {'general N=4':>13s} {'ratio':>7s}")
for i, k in enumerate(ks42):
    print(f"{k:4.1f} {cent42[i]:22.4e} {gen42[8][i]:13.4e} {gen42[8][i] / cent42[i]:7.3f} {gen42[4][i]:13.4e} {gen42[4][i] / cent42[i]:7.3f}")
try:
    AR.centred_symmetric_clipping_probability(0.25, mu_v=0.1, lower_v=-1.0, upper_v=1.0); ref_mu = 'ACCEPTED'
except ValueError as e_:
    ref_mu = 'REFUSED: ' + str(e_)[:80]
try:
    AR.centred_symmetric_clipping_probability(0.25, lower_v=-1.0, upper_v=0.996); ref_lo = 'ACCEPTED'
except ValueError as e_:
    ref_lo = 'REFUSED: ' + str(e_)[:80]
print('centred special case with mu = 0.1 V:', ref_mu); print('centred special case with asymmetric limits [-1, 0.996):', ref_lo)
"""

F42_INTERP = r"""
**Interpretation.** For $N=8$ the centred formula agrees with the general one to about 0.1 % at $k=3$ (the half-LSB shift is $2^{-N}$ of $V_{ref}$); for a coarse quantizer ($N=4$) the half-LSB shift of the limits changes the probability by about a factor of
1.2 at $k=3$ in the direction of *more* saturation (the upper limit is $V_{ref}-\Delta/2$, so the tail beyond it is larger than
the centred one for the same $V_{ref}$). An offset breaks the symmetry completely: the probability rises
by orders of magnitude as the mean approaches either limit, and the unipolar range saturates already at a zero mean for
$\sigma=V_{ref}/4$ (the range starts at $-\Delta/2=-V_{ref}/512$, i.e. only 0.2 % of $V_{ref}$ lies below zero, but half of the Gaussian mass does). The centred special case is
refused by the module in exactly these cases, so it cannot be applied silently.
"""

F42_CHECKS = r"""
n0 = n_checks()
ok_g = True
for n, c in cfgs42.items():
    lo, hi = c.no_overload_range_v
    for i, k in enumerate(ks42):
        ok_g &= abs(gen42[n][i] - ind42[n][i]) <= (tol_erfc(1.0 / k, 0.0, lo, hi) + 1e-9) * ind42[n][i]
chk('F4.2 the general closed form equals the independent mpmath quadrature of the Gaussian density for N = 4 and 8 and k = 1.5 ... 6 (relative 16 eps z^2 + 16 eps DERIVED from the rounding of z + 1e-9 for the quadrature at 40 digits)', ok_g, 'DERIVED')
ok_mu = True
for n_, c in (('bipolar', cfg_bi), ('unipolar', cfg_un)):
    lo, hi = c.no_overload_range_v
    for gv, iv, m_ in zip(gen_mu[n_][::4], ind_mu[n_], mu42[::4]):
        ok_mu &= abs(gv - iv) <= (tol_erfc(0.25, m_, lo, hi) + 1e-9) * iv
chk('F4.2 the same with a nonzero mean (mu/V_ref = -0.6 ... 0.6) for the bipolar and the unipolar range (independent quadrature)', ok_mu, 'DERIVED')
zmc = len(pv_mc)
chk(f'F4.2 Monte Carlo saturation counts of adc.quantize agree with the closed form: exact binomial p-values all >= 1e-3/{zmc} (min {min(pv_mc):.3g}; {zmc} hypotheses, Bonferroni; seeds fixed)', min(pv_mc) >= 1e-3 / zmc, 'statistical (seeds fixed)')
chk('F4.2 for N = 4 the general probability exceeds the centred special case by > 10 % at k = 3 (DERIVED: [Q(2.8125) + Q(3.1875)] / (2 Q(3)) = 1.18); for N = 8 it is within 5 % at k = 3',
    gen42[4][3] / cent42[3] > 1.10 and abs(gen42[8][3] / cent42[3] - 1.0) < 0.05, 'DERIVED')
lo8, hi8 = cfg_bi.no_overload_range_v
chk('F4.2 the ADC range is never symmetric: |L| - U = Delta (bipolar), so the centred case never describes an ADCConfig (exact rationals)', -Fraction(lo8) - Fraction(hi8) == Fraction(cfg_bi.step_v), 'EXACT')
chk('F4.2 offset: P(mu = +0.5 V_ref) != P(mu = -0.5 V_ref) for the bipolar range (asymmetric limits) and the unipolar P(mu = 0) > 0.4 (half of the Gaussian mass is below 0 for sigma = V_ref/4)',
    abs(AR.adc_clipping_probability(cfg_bi, 0.5, 0.25).probability - AR.adc_clipping_probability(cfg_bi, -0.5, 0.25).probability) > 1e-6 and AR.adc_clipping_probability(cfg_un, 0.0, 0.25).probability > 0.4, 'EXACT / DERIVED')
chk('F4.2 the centred special case REFUSES a nonzero mean (message names mu_v) and asymmetric limits (message names lower_v) instead of being applied silently', ref_mu.startswith('REFUSED') and 'mu_v' in ref_mu and ref_lo.startswith('REFUSED') and 'lower_v' in ref_lo, 'EXACT')
Pc = AR.centred_symmetric_clipping_probability
chk('F4.2 centred values erfc(k/sqrt 2) = 4.55e-2, 2.70e-3, 6.33e-5 at k = 2, 3, 4 (derived here; Richards (B.29) gives no probability); equal to 2 Q(k) by the mpmath erfc',
    all(abs(Pc(1.0 / k, lower_v=-1.0, upper_v=1.0).probability / float(mpmath.erfc(mpmath.mpf(k) / mpmath.sqrt(2))) - 1) <= 16 * EPS * k * k for k in (2.0, 3.0, 4.0))
    and abs(Pc(0.5, lower_v=-1.0, upper_v=1.0).probability - 4.55e-2) < 5e-5 and abs(Pc(1 / 3, lower_v=-1.0, upper_v=1.0).probability - 2.70e-3) < 5e-5 and abs(Pc(0.25, lower_v=-1.0, upper_v=1.0).probability - 6.33e-5) < 5e-7, 'DERIVED')
lo8, hi8 = cfg_bi.no_overload_range_v
sat_pt = adc.quantize(np.array([hi8, lo8, np.nextafter(hi8, -np.inf)]), cfg_bi).saturated
pp = [AR.clipping_probability(m_, 0.0, lo8, hi8).probability for m_ in (hi8, lo8, np.nextafter(hi8, -np.inf))]
chk('F4.2 sigma = 0 is a point mass with the quantizer semantics: P = 1 at mu = U, 0 at mu = L and just below U, equal to the adc.quantize saturation flags',
    list(sat_pt) == [True, False, False] and pp == [1.0, 0.0, 0.0], 'EXACT')
cs_ = AR.adc_clipping_probability(cfg_bi, 0.0, 0.02)
lp_ex = float(mpmath.log10(mpmath.erfc((mpmath.mpf(hi8)) / (mpmath.mpf(0.02) * mpmath.sqrt(2))) / 2 + mpmath.erfc((mpmath.mpf(-lo8)) / (mpmath.mpf(0.02) * mpmath.sqrt(2))) / 2))
chk(f'F4.2 deep tail: at sigma = 0.02 V_ref the probability underflows a double (P = {cs_.probability:g}) while log10 P = {cs_.log10_probability:.6f} is finite and equals the mpmath value {lp_ex:.6f} within 1e-9 '
    '(DERIVED: erfcx accurate to ~2 ulp, z^2 ~ 1e3, so ~1e-12 in ln)', cs_.probability == 0.0 and math.isfinite(cs_.log10_probability) and abs(cs_.log10_probability - lp_ex) <= 1e-9, 'DERIVED')
cl6 = AR.clipping_probability_stage6(adc.ADCConfig(8, 1.0), r6s)
sel6 = np.flatnonzero(cl6.probabilities >= 1e-12)
idx6 = sel6[np.linspace(0, sel6.size - 1, min(13, sel6.size)).astype(int)]
ys = np.asarray(r6s.output_v, dtype=float)
sg6 = cl6.sigma_v
lo_, hi_ = adc.ADCConfig(8, 1.0).no_overload_range_v
p_mp = np.array([float(mpmath.erfc((mpmath.mpf(float(y)) - mpmath.mpf(lo_)) / (mpmath.mpf(sg6) * mpmath.sqrt(2))) / 2 + mpmath.erfc((mpmath.mpf(hi_) - mpmath.mpf(float(y))) / (mpmath.mpf(sg6) * mpmath.sqrt(2))) / 2) for y in ys])
p_q = np.array([p_indep(float(ys[i]), sg6, lo_, hi_) for i in idx6])
print(f'Stage 6 scene through the 8-bit, V_ref = 1 V ADC: sigma = {sg6:.5f} V; expected saturated fraction {cl6.expected_fraction:.5f}; max per-sample probability {cl6.max_probability:.4f}; '
      f'actual saturated samples of the seeded realization (correlated samples, illustration only): {adc.quantize(o6.observable_v, adc.ADCConfig(8, 1.0)).n_saturated} of {o6.observable_v.size}')
chk('F4.2 Stage 6 per-sample probabilities: the mean (expected saturated fraction) equals the mpmath 40-digit mean of the per-sample erfc sum (rel 1e-12) and up to 13 spot samples with P >= 1e-12 equal the independent density quadrature (relative 1e-9 + 16 eps z^2; the quadrature errs by ~1 % in tails below 1e-40, so deeper samples are checked through the erfc mean only)',
    abs(cl6.expected_fraction / float(np.mean(p_mp)) - 1) <= 1e-12 and np.all(np.abs(cl6.probabilities[idx6] - p_q) <= (1e-9 + 16 * EPS * 30) * np.maximum(p_q, 1e-300)), 'DERIVED')
report(n0)
"""

F43_MD = r"""
## F4.3 Dynamic range and resolution against the number of bits

* **Question.** How do the textbook dynamic range (Richards (B.28)), the quantization-limited dynamic range of a full-scale
  sine, and the dynamic range against a Stage 6 analog noise floor depend on $N$, and where does adding bits stop helping?
* **Prediction.** (B.28): the ratio of the largest to the smallest representable magnitude is $2^{N-1}$, i.e.
  $6.02(N-1)$ dB (CONFIRMED visually, PDF p. 848; a ratio of magnitudes, not an SFDR or ENOB measure). The full-scale sine against
  the quantization floor is $1.5\cdot4^N$, i.e. $6.0206N+1.7609$ dB (DERIVED, MODEL). Against a fixed analog noise floor $\sigma^2$
  the dynamic range saturates at $10\log_{10}\frac{(V_{ref}^2/2)}{\sigma^2}$ and the combined value
  (additive independence, MODEL) approaches it; the gap equals $10\log_{10}(1+\alpha^2/12)$ **exactly** (identity across 7.3 and
  7.4). Voltage resolution is $\Delta=FS/2^N$; $\Delta=\sqrt{12}\sigma$ ($\alpha=\sqrt{12}$, +3 dB) and $\Delta=\sigma/2$ ($+0.09$ dB)
  mark where quantization noise equals / is negligible against the analog noise.
* **Axes and units.** (a) $N$ [bits] against dynamic range [dB]; (b) $N$ against $\Delta$ [V] (log) with the minimum $N$ for
  four target steps.
* **Traces.** (B.28), quantization-limited (full-scale sine and the exact no-overload sine), analog-limited, combined
  (all `adc_range.dynamic_range`); oracles: exact rationals and 60-digit decimals; EXAMPLE $V_{ref}=1.25$ V; $\sigma=0.0227$ V from the
  Stage 6 scene noise block (F3.6).
* **Assumptions.** MODEL: quantization error uniform, white, independent of the signal and of the analog noise; the sine spans many
  LSB; Gaussian analog noise of constant $\sigma$ (project assumption). EXAMPLE values.
* **Invalid inferences.** None of these is the ENOB or the usable dynamic range of a converter; the combined value assumes
  additive independence (invalid for $\sigma\ll\Delta$, F3.1); processing gain (FFT) is not included.
"""

F43_CODE = r"""
V_REF43 = 1.25
SIG43 = math.sqrt(AR.stage6_analog_variance_v2(r6s))
Ns43 = np.arange(2, 17)
drs = [AR.dynamic_range(adc.ADCConfig(int(n), V_REF43), SIG43 ** 2) for n in Ns43]
alpha_n = np.array([d.step_v / SIG43 for d in drs])
n_3db = math.log2(2 * V_REF43 / (math.sqrt(12) * SIG43)); n_009 = math.log2(2 * V_REF43 / (0.5 * SIG43))
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
ax[0].plot(Ns43, [6.0206 * (n - 1) for n in Ns43], 'k-', label='Richards (B.28): $6.02(N-1)$ dB (magnitude ratio)')
ax[0].plot(Ns43, [d.vs_quantization_db for d in drs], '-', color='tab:blue', label='full-scale sine / $\\Delta^2/12$: $6.0206N+1.7609$')
ax[0].plot(Ns43, [d.no_overload_vs_quantization_db for d in drs], '--', color='tab:cyan', label='no-overload sine ($A=V_{ref}-\\Delta/2$) / $\\Delta^2/12$')
ax[0].plot(Ns43, [d.vs_analog_db for d in drs], '-', color='tab:red', label='full-scale sine / analog $\\sigma^2$ (Stage 6 scene)')
ax[0].plot(Ns43, [d.vs_total_db for d in drs], 'o-', color='tab:green', ms=4, label='full-scale sine / ($\\sigma^2+\\Delta^2/12$)')
ax[0].axvline(n_3db, color='gray', ls=':'); ax[0].text(n_3db + 0.1, 5, f'$\\alpha=\\sqrt{{12}}$ (+3 dB)\nN = {n_3db:.1f}', fontsize=7)
ax[0].axvline(n_009, color='gray', ls=':'); ax[0].text(n_009 + 0.1, 20, f'$\\alpha$ = 0.5 (+0.09 dB)\nN = {n_009:.1f}', fontsize=7)
ax[0].set_xlabel('bits N'); ax[0].set_ylabel('dynamic range [dB]'); ax[0].legend(fontsize=7, loc='upper left'); ax[0].grid(alpha=0.3)
ax[0].set_title('(a) dynamic range versus N ($V_{ref}$ = 1.25 V, $\\sigma$ = 22.7 mV: EXAMPLE)')
tgt43 = (1e-3, 1e-4, 1e-5, 1e-6)
nmin43 = [AR.min_bits_for_step(t_, V_REF43) for t_ in tgt43]
Nl43 = np.arange(2, 25)
ax[1].semilogy(Nl43, [adc.ADCConfig(int(n_), V_REF43).step_v for n_ in Nl43], 'o-', color='tab:blue', ms=4, label='$\\Delta=FS/2^N$')
for t_, n_ in zip(tgt43, nmin43):
    ax[1].axhline(t_, color='gray', ls=':', lw=0.8); ax[1].plot([n_], [adc.ADCConfig(n_, V_REF43).step_v], 's', color='tab:red', ms=7)
    ax[1].text(14.0, t_ * 1.15, f'target {t_:g} V: N = {n_}', fontsize=7)
ax[1].axhline(SIG43, color='tab:red', ls='--', lw=0.8, label='analog $\\sigma$ (Stage 6 scene)')
ax[1].set_xlabel('bits N'); ax[1].set_ylabel('voltage resolution $\\Delta$ [V]'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('(b) voltage resolution and the minimum N for a target step')
fig.suptitle('F4.3 SYNTHETIC - dynamic range and resolution of an ideal bipolar quantizer (EXAMPLE V_ref = 1.25 V, EXAMPLE noise from the Stage 6 scene)', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'N':>3s} {'Delta [V]':>10s} {'alpha':>7s} {'B.28 dB':>8s} {'7.1 max code ratio dB':>22s} {'vs quant dB':>12s} {'vs analog dB':>13s} {'vs total dB':>12s} {'no-overload dB':>15s}")
for n_, d_, a_ in zip(Ns43, drs, alpha_n):
    print(f"{n_:3d} {d_.step_v:10.3e} {a_:7.3f} {6.0206 * (n_ - 1):8.2f} {20 * math.log10((2 ** (n_ - 1) - 1)) :22.3f} {d_.vs_quantization_db:12.3f} {d_.vs_analog_db:13.3f} {d_.vs_total_db:12.3f} {d_.no_overload_vs_quantization_db:15.3f}")
"""

F43_INTERP = r"""
**Interpretation.** The quantization-limited dynamic range rises by 6.02 dB per bit; the analog-limited one is a **constant**
(set by $V_{ref}$ and $\sigma$), so beyond the $N$ at which $\Delta$ falls to a fraction of $\sigma$ more bits add almost nothing: the
combined curve flattens onto the analog value, and the gap between them is exactly $10\log_{10}(1+\alpha^2/12)$. Richards' dynamic range (B.28)
is the *ratio of magnitudes* $2^{N-1}$ (it is about 7.8 dB lower than the full-scale-sine/floor ratio in power terms and uses
$2^{N-1}$ where the 7.1 code range gives $2^{N-1}-1$: a one-LSB difference, which is negligible for $N\ge8$). The no-overload sine
differs from the full-scale one by a fraction of a dB for $N\ge8$.
"""

F43_CHECKS = r"""
n0 = n_checks()
ok_q = ok_a = ok_t = ok_n = ok_gap = ok_b28 = True
for n_, d_ in zip(Ns43, drs):
    cfg = adc.ADCConfig(int(n_), V_REF43)
    ps = Fraction(V_REF43) ** 2 / 2
    pq = Fraction(cfg.step_v) ** 2 / 12
    s2 = Fraction(SIG43 ** 2)
    ok_q &= abs(d_.vs_quantization_db - float(dec_db(ps / pq))) <= 8 * EPS * abs(d_.vs_quantization_db)
    ok_a &= abs(d_.vs_analog_db - float(dec_db(ps / s2))) <= 8 * EPS * abs(d_.vs_analog_db)
    ok_t &= abs(d_.vs_total_db - float(dec_db(ps / (s2 + pq)))) <= 8 * EPS * abs(d_.vs_total_db)
    a_no = Fraction(V_REF43) - Fraction(cfg.step_v) / 2
    ok_n &= abs(d_.no_overload_vs_quantization_db - float(dec_db(a_no ** 2 / 2 / pq))) <= 8 * EPS * abs(d_.no_overload_vs_quantization_db) and Fraction(d_.no_overload_amplitude_v) == a_no
    ok_gap &= abs((d_.vs_analog_db - d_.vs_total_db) - AN.noise_increase_db(cfg.step_v / SIG43)) <= 64 * EPS * max(d_.vs_analog_db, 1.0)
    ok_b28 &= abs(20 * math.log10(2 ** (int(n_) - 1)) - 6.0206 * (int(n_) - 1)) <= 5e-5 * (int(n_) - 1) and abs(float(dec_db(Fraction(4) ** (int(n_) - 1))) - 20 * (int(n_) - 1) * math.log10(2)) <= 8 * EPS * 100
chk('F4.3 dynamic range vs the quantization floor = 1.5 x 4^N: equals the exact-rational / 60-digit value (8 eps relative) for N = 2..16', ok_q, 'EXACT / DERIVED')
chk('F4.3 dynamic range vs the Stage 6 analog sigma^2 and vs sigma^2 + Delta^2/12: exact-rational values (8 eps relative); the combined value uses additive independence (MODEL)', ok_a and ok_t, 'EXACT / DERIVED (MODEL for the sum)')
chk('F4.3 the no-overload sine amplitude is exactly V_ref - Delta/2 (exact rationals) and its dynamic range equals the exact value', ok_n, 'EXACT')
chk('F4.3 identity across 7.3 and 7.4: DR(analog) - DR(combined) = 10 log10(1 + alpha^2/12) with alpha = Delta/sigma for every N (64 eps x 100 dB)', ok_gap, 'EXACT (identity)')
chk('F4.3 Richards (B.28): DR = 2^(b-1), i.e. 20 log10(2^(b-1)) = 6.02 (b - 1) dB (to the 4 printed decimals) for b = 2..16; the book\'s example "60 dB needs 11 bits": the smallest b with 6.0206 (b-1) >= 60 is 11',
    ok_b28 and min(b_ for b_ in range(2, 31) if 20 * (b_ - 1) * math.log10(2) >= 60.0) == 11, 'CONFIRMED (visual) / DERIVED')
chk('F4.3 the 7.1 code range gives a magnitude ratio 2^(N-1) - 1 against Richards 2^(N-1): the difference 20 log10(2^(N-1)/(2^(N-1)-1)) is 0.068 dB at N = 8 and 0.004 dB at N = 12 (a one-LSB difference, negligible for N >= 8)',
    abs(20 * math.log10(2 ** 7 / (2 ** 7 - 1)) - 0.0680) < 1e-3 and 20 * math.log10(2 ** 11 / (2 ** 11 - 1)) < 0.005, 'DERIVED')
ok_bits = all(AR.min_bits_for_step(t_, V_REF43) == min(n_ for n_ in range(1, 31) if Fraction(2 * V_REF43) / 2 ** n_ <= Fraction(t_)) for t_ in tgt43)
chk('F4.3 min_bits_for_step equals the smallest N with FS/2^N <= target in exact rationals for the four targets', ok_bits, 'EXACT')
chk('F4.3 voltage resolution Delta = FS/2^N equals voltage_resolution_v for N = 2..16 (exact rationals)', all(Fraction(AR.voltage_resolution_v(adc.ADCConfig(int(n_), V_REF43))) == Fraction(2 * V_REF43) / 2 ** int(n_) for n_ in Ns43), 'EXACT')
chk('F4.3 alpha = Delta/sigma = sqrt 12 (+3.01 dB) at N = ' + f'{n_3db:.2f}' + ' and 0.5 at N = ' + f'{n_009:.2f}' + ': beyond the latter quantization adds < 0.1 dB, so more bits do not raise the combined dynamic range by more than 0.1 dB (analog-limited)',
    abs(AN.noise_increase_db(math.sqrt(12)) - 10 * math.log10(2)) <= 1e-12 and AN.noise_increase_db(0.5) < 0.1 and drs[-1].vs_analog_db - drs[-1].vs_total_db < 0.001, 'DERIVED')
report(n0)
"""

F44_MD = r"""
## F4.4 Bits for a required input SNR, and the sensitivity to the rounding of 6.02 (Richards (B.29)–(B.31))

* **Question.** How many bits does a Gaussian input loaded at $k\sigma_s=V_{ref}$ need to reach a given input SNR for a chosen
  $\alpha=\Delta/\sigma_n$ (the quantization noise being a fraction of the analog noise), and does the result depend on whether
  $20\log_{10}2$ is taken as 6.0206 or as the printed 6.02?
* **Prediction.** (B.29)–(B.30): $k\sigma_s=2^{b-1}\alpha\sigma_n$ gives $\mathrm{SNR}_{IN}=2^{2b-2}\alpha^2/k^2$, i.e.
  $6.0206\,b-20\log_{10}(2k/\alpha)$ dB; (B.31): $b=\lceil(\mathrm{SNR}_{IN}+20\log_{10}(2k/\alpha))/6.0206\rceil$. The ratio
  is an **integer exactly** when the SNR sits on a boundary: for $\alpha=0.5$, $k=4$ ($20\log_{10}16=24.08$ dB) and
  $\mathrm{SNR}_{IN}=0$ dB the exact result is 4 bits, while the printed constant 6.02 gives $24.0824/6.02=4.0004$ and
  rounds **up to 5**. Elsewhere the two agree (e.g. 10 dB: 6 bits).
* **Axes and units.** (a) $b$ [bits] against $\mathrm{SNR}_{IN}$ [dB] for two $(\alpha,k)$ pairs (the two text examples), exact
  integer search (lines) and the formula with 6.02 (markers); (b) $\mathrm{SNR}_{IN}$ [dB] against the difference of the real-valued ratio of (B.31) for the two constants [1e-4 bits].
* **Traces.** Exact: smallest integer $b$ with $4^{b-1}\alpha^2/k^2\ge10^{\mathrm{SNR}/10}$ in exact rationals and 60-digit
  decimals; formula: float evaluation of (B.31) with 6.02. EXAMPLE pairs $(\alpha,k)=(0.5,4)$ and $(1,3)$.
* **Assumptions.** Two's-complement full scale $2^{b-1}\Delta$ (the off-by-one LSB is neglected, as in the book); Gaussian input
  loaded at $k\sigma_s$; the quantization noise adds to the analog noise independently (MODEL); no processing gain.
* **Invalid inferences.** The number of bits is a MODEL sizing rule for an ideal converter and the stated loading; it is not a
  converter selection, and (B.31) ignores saturation probability (it equals $\mathrm{erfc}(k/\sqrt2)$, F4.2) and processing gain.
"""

F44_CODE = r"""
def bits_exact(snr_db, alpha, k):
    # smallest integer b >= 1 with SNR_IN(b) = 4^(b-1) alpha^2 / k^2 >= 10^(SNR_dB/10) (B.30 inverted), exact rationals / 60-digit decimals
    a2, k2 = Fraction(str(alpha)) ** 2, Fraction(str(k)) ** 2
    target = Decimal(10) ** (Decimal(str(snr_db)) / 10)
    b = 1
    while Decimal(4 ** (b - 1)) * Decimal(a2.numerator) / Decimal(a2.denominator) * Decimal(k2.denominator) / Decimal(k2.numerator) < target:
        b += 1
    return b
def bits_formula(snr_db, alpha, k, const):
    return math.ceil((snr_db + 20 * math.log10(2 * k / alpha)) / const)
PAIRS44 = ((0.5, 4), (1.0, 3))
snr44 = np.concatenate(([0.0, 10.0], np.arange(1.0, 61.0, 1.0)))
snr44 = np.unique(snr44)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
for (al, k), c_ in zip(PAIRS44, ('tab:blue', 'tab:orange')):
    ax[0].step(snr44, [bits_exact(float(s), al, k) for s in snr44], where='post', color=c_, label=f'exact, $\\alpha$ = {al:g}, k = {k}')
    ax[0].plot(snr44, [bits_formula(float(s), al, k, 6.02) for s in snr44], '.', color=c_, ms=5, label='(B.31) with the printed 6.02')
ax[0].set_xlabel('required input SNR [dB]'); ax[0].set_ylabel('bits b [1]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
ax[0].set_title('(a) bits for a required SNR')
sg = np.linspace(-1.0, 30.0, 400)
c_ak = 20 * math.log10(2 * 4 / 0.5)
C_EX = 20 * math.log10(2)
dif = (sg + c_ak) * (1.0 / 6.02 - 1.0 / C_EX)
ax[1].plot(sg, dif * 1e4, color='tab:red', label='ratio(6.02) - ratio(exact)')
for s_, off_ in ((0.0, (25, 25)), (24.08, (-120, -30))):
    d_ = (s_ + c_ak) * (1.0 / 6.02 - 1.0 / C_EX) * 1e4
    ax[1].plot([s_], [d_], 'ko', ms=6)
    ax[1].annotate(f'SNR = {s_:g} dB: exact ratio {(s_ + c_ak) / C_EX:.5f}\n-> {bits_exact(s_, 0.5, 4)} bits (exact search), {bits_formula(s_, 0.5, 4, 6.02)} with 6.02', (s_, d_), textcoords='offset points', xytext=off_, fontsize=7.5, arrowprops=dict(arrowstyle='->'))
ax[1].set_xlabel('required input SNR [dB]'); ax[1].set_ylabel('(ratio with 6.02) - (ratio with 6.0206) [1e-4 bits]')
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3); ax[1].set_title('(b) $\\alpha$ = 0.5, k = 4: the printed constant adds < 1e-3 bits')
fig.suptitle('F4.4 SYNTHETIC - bits for a required input SNR, exact versus the printed constant 6.02 (MODEL sizing rule, EXAMPLE alpha and k)', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'SNR_IN [dB]':>11s} " + ' '.join(f'{"exact (a=%g,k=%d)" % p:>18s} {"6.02 (a=%g,k=%d)" % p:>17s}' for p in PAIRS44))
for s in (0.0, 3.0, 6.0, 10.0, 15.56, 20.0, 24.08, 30.0, 40.0, 60.0):
    print(f'{s:11.2f} ' + ' '.join(f'{bits_exact(s, al, k):18d} {bits_formula(s, al, k, 6.02):17d}' for al, k in PAIRS44))
print(f'20 log10(2k/alpha): (0.5, 4) -> {20 * math.log10(16):.4f} dB; (1, 3) -> {20 * math.log10(6):.4f} dB')
print(f'floating-point ratio at the 0 dB boundary with the exact constant: {(0.0 + 20 * math.log10(16)) / (20 * math.log10(2))!r} (a float evaluation of an exact integer may land on either side of it; boundary cases are decided here in exact arithmetic)')
"""

F44_INTERP = r"""
**Interpretation.** The bits required grow by one for every 6.02 dB of SNR; the two constants give the same staircase except
exactly on a boundary, where the printed 6.02 can add a bit (here at 0 dB: 5 instead of the exact 4). The text examples
$20\log_{10}(2k/\alpha)=24.08$ dB ($\alpha=0.5$, $k=4$) and $15.56$ dB ($\alpha=1$, $k=3$) reproduce, and (B.30) is an exact identity
in rationals. The constant sensitivity is a property of the rounding, not of the converter: use $20\log_{10}2=6.0206$ in sizing
code and never conclude "one bit more" from a boundary case computed with 6.02.
"""

F44_CHECKS = r"""
n0 = n_checks()
chk('F4.4 the text examples: 20 log10(2k/alpha) = 24.08 dB for (alpha 0.5, k 4) and 15.56 dB for (alpha 1, k 3) (to the 2 printed decimals)',
    abs(20 * math.log10(16) - 24.08) <= 5e-3 and abs(20 * math.log10(6) - 15.56) <= 5e-3, 'CONFIRMED (visual) / DERIVED')
ok_30 = True
for b_ in range(2, 17):
    for al, k in PAIRS44:
        snr_ex = Fraction(4) ** (b_ - 1) * Fraction(str(al)) ** 2 / Fraction(str(k)) ** 2          # (B.30) in exact rationals
        ok_30 &= abs(float(dec_db(snr_ex)) - (20 * b_ * math.log10(2) - 20 * math.log10(2 * k / al))) <= 32 * EPS * 100
chk('F4.4 (B.30) is an exact identity: SNR_IN = 2^(2b-2) alpha^2/k^2 in rationals equals 6.0206 b - 20 log10(2k/alpha) dB for b = 2..16 and both pairs (60-digit decimals, 32 eps x 100 dB)', ok_30, 'DERIVED / CONFIRMED (visual)')
chk('F4.4 (B.29): k sigma_s = 2^(b-1) alpha sigma_n implies sigma_s^2/sigma_n^2 = 4^(b-1) alpha^2 / k^2 (exact rationals for b = 2..16, both pairs)',
    all(((Fraction(2) ** (b_ - 1) * Fraction(str(al)) / Fraction(k)) ** 2 == Fraction(4) ** (b_ - 1) * Fraction(str(al)) ** 2 / Fraction(k) ** 2) for b_ in range(2, 17) for al, k in PAIRS44), 'EXACT')
chk('F4.4 the boundary case: SNR_IN = 0 dB with alpha = 0.5, k = 4 needs EXACTLY 4 bits (4^3 x 0.25 / 16 = 1 >= 1 in exact rationals; 4^2 x 0.25 / 16 = 0.25 < 1), but the formula with the printed 6.02 gives 24.0824 / 6.02 = 4.0004 and rounds up to 5',
    bits_exact(0.0, 0.5, 4) == 4 and bits_formula(0.0, 0.5, 4, 6.02) == 5 and abs(24.0824 / 6.02 - 4.0004) < 1e-4 and Fraction(4) ** 3 * Fraction(1, 4) / 16 == 1, 'EXACT / CONFIRMED (visual: example 4 bits)')
chk('F4.4 the same sensitivity at the book\'s rounded 24.08 dB (alpha 0.5, k 4; the exact value is 24.0824 dB): 8 bits are enough (SNR_IN(b = 8) = 256 = 24.082 dB >= 10^(2.408) = 255.9) but the printed 6.02 gives 48.1624 / 6.02 = 8.0004 and rounds up to 9',
    bits_exact(24.08, 0.5, 4) == 8 and bits_formula(24.08, 0.5, 4, 6.02) == 9 and Fraction(4) ** 7 * Fraction(1, 4) / 16 == 256 and 256 >= 10 ** 2.408, 'EXACT')
chk('F4.4 away from boundaries both constants agree: at 10 dB (alpha 0.5, k 4) the exact and the printed-constant results are both 6 bits; over SNR = 0 ... 60 dB in 1 dB steps the two differ ONLY at the boundary value 0 dB',
    bits_exact(10.0, 0.5, 4) == 6 == bits_formula(10.0, 0.5, 4, 6.02) and [s for s in snr44 if bits_exact(float(s), 0.5, 4) != bits_formula(float(s), 0.5, 4, 6.02)] == [0.0], 'EXACT')
chk('F4.4 bits grow by one per 6.0206 dB: exact bits at SNR and at SNR + 6.0206 differ by exactly 1 (alpha 0.5, k 4) for SNR = 5, 17, 29, 41 dB (away from boundaries)',
    all(bits_exact(s + 20 * math.log10(2), 0.5, 4) - bits_exact(s, 0.5, 4) == 1 for s in (5.0, 17.0, 29.0, 41.0)), 'EXACT / DERIVED')
report(n0)
"""

P4_CHECK_MD = r"""
## Check block (Part 4)
"""

P4_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P4")} checks (Part 4)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P4') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P4'), 'a Part 4 check failed'
"""

P4_SUMMARY = r"""
## Part 4 summary — full scale, saturation and dynamic range

| Statement (SYNTHETIC; EXAMPLE ADCs) | Status |
|---|---|
| Margins and headroom against the actual asymmetric $[L,U)$; saturation edges; required / recommended $V_{ref}$ (EXAMPLE arithmetic) | EXACT arithmetic on the **samples**; the continuous extremum between samples is not bounded |
| A certified margin needs the Stage 6 deviation bound | available on routes 6.2a / 6.2b only; elsewhere NOT_EVALUATED (named) |
| Gaussian saturation probability $P=\Phi((L-\mu)/\sigma)+1-\Phi((U-\mu)/\sigma)$ | DERIVED closed form; equal to independent quadrature and to Monte Carlo; the centred $\mathrm{erfc}(V/\sigma\sqrt2)$ is a refused special case |
| Dynamic range: $1.5\cdot4^N$ against the quantization floor, constant against an analog floor, gap $=10\log_{10}(1+\alpha^2/12)$ | MODEL (hypotheses stated); algebra EXACT |
| Richards (B.28)–(B.31) | CONFIRMED visually (ratio of magnitudes $2^{N-1}$; bit rule); printed 6.02 vs 6.0206 flips one boundary case |
| **Not shown** | any laboratory ADC, DNL / INL, offset or gain error, jitter, ENOB, processing gain, Stage 8 |
"""

# ================================================================================================= final summary
FINAL_MD = r"""
## NB-C3 summary — Stage 7 in this notebook

| What NB-C3 shows (SYNTHETIC, EXAMPLE parameters) | Where |
|---|---|
| The ideal quantizer exactly (ties up, saturation, asymmetric range) and where its uniform-error MODEL holds and fails | Part 1 |
| Sampling the Stage 6 output: bit-identical samples, alias map, what $f_s\ge2f_{b,\max}$ does **not** guarantee, I/Q as two real ADCs | Part 2 |
| Noise increase $10\log_{10}(1+\alpha^2/12)$ against exact references and seeded realizations; failure for $\sigma\ll\Delta$; conditional SQNR with saturation; whiteness | Part 3 |
| Saturation margin of the Stage 6 peak, Gaussian saturation probability with the actual limits and an offset, dynamic range, resolution | Part 4 |

| What NB-C3 does NOT show | Reason |
|---|---|
| Any laboratory ADC ($V_{ref}$, $N$, $f_s$, range, coding) | UNKNOWN; every value is an EXAMPLE |
| Sampling-clock jitter, aperture, DNL / INL, offset or gain error, dither, ENOB, converter noise | not in Stage 7 without separate authorization |
| FFT, spectral estimation, range / Doppler estimation, detection | Stage 8 |
| Alias-freedom of noise, leakage, feedthrough, sum-frequency content or I/Q images by $f_s\ge2f_{b,\max}$ | not guaranteed (F2.2–F2.4) |
| Any physical or experimental validation | every number is SYNTHETIC; numerical consistency is not experimental validation and is not hardware feasibility |

**Literature.** Richards, 2nd ed., App. B.2.2 (PDF pp. 846–849): the uniform-error model (commonly assumed, a model),
(B.27) and Fig. B.6, (B.28)–(B.31) confirmed visually; (B.32) confirmed as printed with a sign discrepancy in its dB form,
not adopted (F3.4). Nyquist and folding statements are qualitative support only (Jankiraman, PDF pp. 220 and 222).

**Findings carried for the coordinator.** (1) The leading-order whiteness rule of 7.3 is within 15 % of the exact series only
up to $\rho\approx0.99$ (22 % low at 0.998, 30 % at 0.9995 for $\alpha=1$, $\mu=0.3\Delta$): the exact series is the
reference (F3.5); the 7.3 module docstring was corrected accordingly. (2) The 7.3 module text used to say (B.27)–(B.32) are
NEEDS_VISUAL_VERIFICATION; the visual confirmation is recorded in `build_stage7/lit/LITERATURE_STATUS.md` and the docstrings were
updated (docstring text only). (3) $\mathrm{corr}(e,n)\to-1$ for $\sigma\ll\Delta$ is asymptotic only (F3.2).

**Execution.** Executed locally (headless, nbclient); **execution in Colab is pending** the researcher's confirmation.
**Acceptance.** Stage 7 is implemented and independently reviewed (increments 7.1–7.4); it is **not formally accepted**. The
Stage 6 gate A–J remains open.
"""

FINAL_CHECK = r"""
tot = {p: sum(1 for c in checks if c[0] == p) for p in ('P1', 'P2', 'P3', 'P4')}
npass = sum(1 for c in checks if c[2] == 'PASS'); nfail = sum(1 for c in checks if c[2] == 'FAIL')
print('checks per part:', tot, '| PASS', npass, '| FAIL', nfail)
print(f'NB-C3 execution time {time.time() - T_NB:.1f} s')
print('fingerprint check of the first cell:', 'MATCH' if PROVENANCE.get('match') else 'MISMATCH', PROVENANCE.get('fingerprint'))
print('NB-C3 ALL PASS' if nfail == 0 and npass == len(checks) else 'NB-C3 SOME CHECKS FAILED')
assert nfail == 0 and PROVENANCE.get('match') is True, 'NB-C3 has a failed check or a fingerprint mismatch'
"""

# ======================================================================================================= assembly
def build_cells(import_source=None):
    """The notebook cells (nbformat v4). `import_source`: the first code cell; None -> the shared import / provenance
    cell of _first_cell.import_cell() (computes the source fingerprint)."""
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))        # noqa: E731
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))          # noqa: E731

    def figure(contract, fig_code, interp, check_code):
        md(contract); code(fig_code); md(interp); code(check_code)

    cells.append(nbf.v4.new_markdown_cell(NOTICE_MARKDOWN))
    md(INTRO)
    cells.append(nbf.v4.new_code_cell((import_cell() if import_source is None else import_source).strip("\n")))
    code(SETUP)
    md(READ_MD)
    # ---- Part 1
    md(P1_INTRO); code(P1_SETUP)
    figure(F11_MD, F11_CODE, F11_INTERP, F11_CHECKS)
    figure(F12_MD, F12_CODE, F12_INTERP, F12_CHECKS)
    figure(F13_MD, F13_CODE, F13_INTERP, F13_CHECKS)
    md(P1_CHECK_MD); code(P1_CHECK); md(P1_SUMMARY)
    # ---- Part 2
    md(P2_INTRO); code(P2_SETUP)
    figure(F21_MD, F21_CODE, F21_INTERP, F21_CHECKS)
    figure(F22_MD, F22_CODE, F22_INTERP, F22_CHECKS)
    figure(F23_MD, F23_CODE, F23_INTERP, F23_CHECKS)
    figure(F24_MD, F24_CODE, F24_INTERP, F24_CHECKS)
    md(P2_CHECK_MD); code(P2_CHECK); md(P2_SUMMARY)
    # ---- Part 3
    md(P3_INTRO); code(P3_SETUP)
    figure(F31_MD, F31_CODE, F31_INTERP, F31_CHECKS)
    figure(F32_MD, F32_CODE, F32_INTERP, F32_CHECKS)
    figure(F33_MD, F33_CODE, F33_INTERP, F33_CHECKS)
    figure(F34_MD, F34_CODE, F34_INTERP, F34_CHECKS)
    figure(F35_MD, F35_CODE, F35_INTERP, F35_CHECKS)
    figure(F36_MD, F36_CODE, F36_INTERP, F36_CHECKS)
    md(P3_CHECK_MD); code(P3_CHECK); md(P3_SUMMARY)
    # ---- Part 4
    md(P4_INTRO); code(P4_SETUP)
    figure(F41_MD, F41_CODE, F41_INTERP, F41_CHECKS)
    figure(F42_MD, F42_CODE, F42_INTERP, F42_CHECKS)
    figure(F43_MD, F43_CODE, F43_INTERP, F43_CHECKS)
    figure(F44_MD, F44_CODE, F44_INTERP, F44_CHECKS)
    md(P4_CHECK_MD); code(P4_CHECK); md(P4_SUMMARY)
    # ---- closing
    md("## Check block (all parts)"); code(FINAL_CHECK)
    md(FINAL_MD)
    cells.append(nbf.v4.new_markdown_cell(NOTICE_MARKDOWN))
    return cells


def main():
    nb = nbf.v4.new_notebook(cells=build_cells(), metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}, "colab": {"provenance": []}})
    OUT.write_text(nbf.writes(nb), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()

