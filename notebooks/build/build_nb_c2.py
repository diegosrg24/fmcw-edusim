"""Generator for notebooks/NB-C2_if_filtering.ipynb (Stage 6, IF and filtering). Edit THIS file, never the notebook.

Part 1 = increment 6.1 (ideal analog filter primitives: RC, Butterworth, Chebyshev I, Bessel; magnitude, group delay,
step response and settling, white-noise bandwidth, ideal steady-state attenuation; fmcwsim/if_filter.py).
Figures F1.1 ... F1.5 follow the 9-point contract of the Stage 6 plan section 12, as specified in
docs/reviews/6.1_filter_primitives_preregistration.md section 5.

Part 2 = increment 6.2a (deterministic real-channel IF propagation through one ideal 6.1 filter; fmcwsim/if_chain.py).
Figures F2.1 ... F2.7 follow section 12 of docs/reviews/6.2a_if_propagation_preregistration.md (nine-point captions).
Part 2 cells are appended after the Part 1 summary; no Part 1 cell is changed. Part 2 uses only the public API of
fmcwsim/if_chain.py and accepted Stage 1-6.1 modules; its oracles (scipy designs and residues, closed forms, RK4)
are written in the notebook.

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_c2.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell      # shared first cell: project import + provenance check (no computation)

OUT = Path(__file__).resolve().parents[1] / "NB-C2_if_filtering.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# NB-C2 — IF and filtering (Stage 6), Part 1: ideal analog filter primitives

**Chain so far:** generator (Stage 1), transmitter and antenna (Stage 2), propagation and targets (Stage 3),
receiver (Stage 4), mixer (Stage 5, accepted: the IF port carries difference, sum, leakage and noise terms).
**This part (increment 6.1)** studies the **filter alone**: it is not yet connected to the mixer output.

**Questions of Part 1:**
1. How do RC, Butterworth, Bessel and Chebyshev-I filters trade pass-band flatness for roll-off? (F1.1)
2. How much delay does each family add, and what does that delay change in a radar measurement? (F1.2)
3. How long does a filter take to settle after a step, and why is "last violation" the right definition? (F1.3)
4. How far is the white-noise bandwidth from the cutoff frequency? (F1.4)
5. How strongly does an **ideal** low-pass attenuate a steady sinusoid at the carrier and twice the carrier, and why
   is that number not a bound on what a real IF output contains? (F1.5)

**Model (pre-registration revision 5, D6.1-1 ... D6.1-11):** $H(s)=K\prod_m(s-z_m)/\prod_k(s-p_k)$, poles from
closed forms (Butterworth, Chebyshev I) or from the reverse Bessel polynomial; high-pass by $s\to\omega_c^2/s$.
Magnitude by a log-pole sum, phase on a continuous branch ($\Phi_{LP}(0)=0$, $\Phi_{HP}(0^+)=n\pi/2$), group delay
$\tau_g=-d\Phi/d\omega$, noise bandwidth $B_n=\int_0^\infty|H|^2df/\max|H|^2$ (one-sided; two-sided
$\beta_n=2B_n$), analytic step response by residues, one real state-space realization.

**Conventions.** $f_c$ is the $-3$ dB frequency for RC, Butterworth and Bessel "mag" (default); the **ripple-band
edge** for Chebyshev I ($|H(f_c)|=-r$ dB); the delay normalization $\tau_g(0)\,\omega_c=1$ for Bessel "delay".

**What this notebook does NOT show.** No IF waveform, no radar scene, no noise realization, no SNR, no state
propagation of a radar signal (6.2a), no HPF·LPF cascade (6.3), no component tolerances, no source or load
impedances, no op-amp limits, no parasitic coupling. The laboratory IF filter (family, order, $f_c$) is **UNKNOWN**;
every design here is an EXAMPLE. Every number is **SYNTHETIC**. Settling times are **descriptive** and never a
validity or warm-up mask.

**Execution status.** This notebook was executed **locally** (automation/run_all.py). Execution in Colab has
**not** been confirmed by the researcher.
""")

code(import_cell())

code(r"""
import math
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal, integrate
from fmcwsim import if_filter as F
TWO_PI = 2.0 * math.pi
FC = 1.0 / TWO_PI            # normalized EXAMPLE cutoff: w_c = 1 rad/s, so t f_c and f/f_c are the plotted axes
RIP = 1.0                    # Chebyshev-I ripple (dB), EXAMPLE
FAM4 = [('rc', 1, None, 'mag', 'RC (n = 1, reference)'), ('butterworth', 4, None, 'mag', 'Butterworth-4'),
        ('bessel', 4, None, 'mag', 'Bessel-4 (mag)'), ('chebyshev1', 4, RIP, 'mag', 'Chebyshev-I-4, 1 dB')]
COL = {'rc': 'tab:gray', 'butterworth': 'tab:blue', 'bessel': 'tab:green', 'chebyshev1': 'tab:red'}

def design(fam, n, rip, bn, fc=FC, kind='lowpass'):
    return F.design(fam, n, fc, kind=kind, ripple_db=rip, bessel_norm=bn)

def scipy_zpk(fam, n, rip, bn, fc=FC, kind='lowpass'):
    # independent oracle: scipy's own analog design (RC = first-order Butterworth)
    wc = TWO_PI * fc
    if fam in ('rc', 'butterworth'):
        return signal.butter(n, wc, kind, analog=True, output='zpk')
    if fam == 'chebyshev1':
        return signal.cheby1(n, rip, wc, kind, analog=True, output='zpk')
    return signal.bessel(n, wc, kind, analog=True, output='zpk', norm=bn)

checks = []
def chk(name, ok, ref):
    checks.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
print('module label:', F.LABEL, '| scope:', F.SCOPE[:80], '...')
""")

md(r"""
## 0. How to read the figures

Every figure answers one question and is described by nine points: **(1)** question, **(2)** prediction made
before plotting, **(3)** axes and reference, **(4)** physical quantity, **(5)** validation evidence (independent
oracle on the same plot or in a residual table), **(6)** interpretation, **(7)** limitations, **(8)** what is and is
not justified, **(9)** an exercise. Module curves are solid lines; independent oracles (scipy, closed forms) are
markers.
""")

# ------------------------------------------------------------------------------------------------ F1.1
md(r"""
## F1.1 Magnitude across families

1. **Question.** How do RC (first order) and the fourth-order Butterworth, Bessel and Chebyshev-I filters trade
   pass-band flatness for roll-off? The RC curve is a **first-order reference**, not an equal-order competitor; the
   equal-order comparison is among the three $n=4$ families only.
2. **Prediction.** $-3.01$ dB at $f_c$ for RC, Butterworth and Bessel-mag; $-1$ dB at the ripple edge for Chebyshev;
   asymptotic slopes $-20$ dB/dec (RC) and $-80$ dB/dec ($n=4$); Chebyshev 1 dB ripple in the pass band.
3. **Axes.** $x$: $f/f_c$ (log, 0.01–100); $y$: $20\log_{10}|H|$ in dB re $\max|H|$ (= 1 for every family). No
   reference plane: the filter alone, ideal source and load.
4. **Quantity.** Voltage transfer magnitude of a linear filter in sinusoidal steady state.
5. **Validation.** Markers: scipy `freqs_zpk` of scipy's own design; residual table below the plot.
""")

code(r"""
x = np.logspace(-2, 2, 2001)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
rows = []
for fam, n, rip, bn, lab in FAM4:
    f = design(fam, n, rip, bn)
    R = F.response(f, x * f.fc_hz)
    z, p, k = scipy_zpk(fam, n, rip, bn)
    xs = np.logspace(-2, 2, 25)
    _, hs = signal.freqs_zpk(z, p, k, worN=TWO_PI * xs * f.fc_hz)
    for a_ in ax:
        a_.semilogx(x, R.mag_db, color=COL[fam], label=lab)
        a_.semilogx(xs, 20 * np.log10(np.abs(hs)), 'o', ms=3.5, mfc='none', color=COL[fam])
    Rc = F.response(f, [f.fc_hz])
    pred = -RIP if fam == 'chebyshev1' else -10 * math.log10(2.0)
    _, hc = signal.freqs_zpk(z, p, k, worN=[TWO_PI * f.fc_hz])
    slope = float(F.response(f, [1e2 * f.fc_hz]).mag_db[0] - F.response(f, [1e1 * f.fc_hz]).mag_db[0])
    res_sp = float(np.max(np.abs(F.response(f, xs * f.fc_hz).mag_db - 20 * np.log10(np.abs(hs)))))
    rows.append((lab, Rc.mag_db[0], pred, 20 * math.log10(abs(hc[0])), slope, -20 * n, res_sp))
    ax[0].plot([1.0], [pred], 'k+', ms=10)
ax[0].set_xlim(1e-2, 1e2); ax[0].set_ylim(-120, 5)
ax[1].set_xlim(0.1, 3); ax[1].set_ylim(-12, 1.5); ax[1].xaxis.set_minor_formatter(plt.NullFormatter()); ax[1].axhline(-RIP, color='tab:red', lw=0.6, ls=':')
ax[1].axhline(-10 * math.log10(2), color='k', lw=0.6, ls=':')
for a_ in ax:
    a_.set_xlabel('f / f_c'); a_.set_ylabel('20 log10|H|  (dB re max|H|)'); a_.grid(True, which='both', alpha=0.3)
ax[0].set_title('F1.1 magnitude (full range); + = predicted value at f_c')
ax[1].set_title('pass band and transition (zoom)'); ax[0].legend(fontsize=8)
fig.suptitle('SYNTHETIC - ideal filters, EXAMPLE designs (laboratory filter UNKNOWN); markers = scipy oracle', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'design':24s} {'|H(f_c)| module':>16s} {'predicted':>10s} {'scipy':>10s} {'slope 10-100 f_c':>17s} {'-20n':>6s} {'max|module-scipy| dB':>21s}")
for r in rows:
    print(f'{r[0]:24s} {r[1]:16.10f} {r[2]:10.5f} {r[3]:10.5f} {r[4]:17.4f} {r[5]:6d} {r[6]:21.2e}')
    chk(f'F1.1 {r[0]}: |H(f_c)| = prediction within 1e-11 dB', abs(r[1] - r[2]) <= 1e-11, 'T6.1-02')
    chk(f'F1.1 {r[0]}: module vs scipy <= 1e-9 dB on the marker grid', r[6] <= 1e-9, 'T6.1-09')
    chk(f'F1.1 {r[0]}: decade slope 10-100 f_c within 0.5 dB of -20n', abs(r[4] - r[5]) <= 0.5, 'asymptote')
""")

md(r"""
6. **Interpretation.** At equal order, the steeper transition of Chebyshev-I is paid for with pass-band ripple; the
   gentler transition of Bessel is traded for a flat delay (F1.2). Butterworth sits between them, maximally flat in
   magnitude. All $n=4$ curves fall at $-80$ dB/dec far from $f_c$; RC falls at $-20$ dB/dec.
7. **Limitations.** Ideal LTI filters: no component tolerances, no source/load impedances (D-3). $f_c$ means
   $-3$ dB for three families and the ripple edge for Chebyshev, so the Chebyshev curve is not "the same cutoff".
8. **Justified:** a family comparison at this normalization. **Not justified:** any statement about the laboratory
   filter (UNKNOWN) or a ranking of filters of unequal order.
9. **Exercise.** If all four curves were normalized to $-3$ dB, which conclusions about Chebyshev would change?
""")

# ------------------------------------------------------------------------------------------------ F1.2
md(r"""
## F1.2 Group delay $\tau_g\,\omega_c$

1. **Question.** How much delay does each family add, and how flat is it across the pass band?
2. **Prediction.** $\tau_g(0)\,\omega_c$ = 1 (RC), 2.61313 (Butterworth-4), 2.11392 (Bessel-4 mag), 2.69429
   (Chebyshev-4, 1 dB); Bessel flattest; Chebyshev peaked near $f_c$.
3. **Axes.** $x$: $f/f_c$ (log); $y$: $\tau_g\,\omega_c$ (dimensionless).
4. **Quantity.** Envelope (group) delay of a narrow-band component at that frequency. The **phase shift** of a
   sinusoid at $f$ is $\Phi(f)$, a different quantity (phase delay $-\Phi/\omega$).
5. **Validation.** Analytic module curve vs points from a central difference of the unwrapped scipy phase.
""")

code(r"""
x = np.logspace(-2, 1, 1201)
fig, ax = plt.subplots(figsize=(8, 4.2))
pred0 = {'rc': 1.0, 'butterworth': 2.61313, 'bessel': 2.11392, 'chebyshev1': 2.69429}
rows = []
for fam, n, rip, bn, lab in FAM4:
    f = design(fam, n, rip, bn)
    R = F.response(f, x * f.fc_hz)
    tgn = R.group_delay_s * f.wc_rad_s
    ax.semilogx(x, tgn, color=COL[fam], label=lab)
    z, p, k = scipy_zpk(fam, n, rip, bn)
    xs = np.logspace(-2, 1, 31)
    hstep = 1e-5
    w = TWO_PI * f.fc_hz * np.concatenate([xs * (1 - hstep), xs * (1 + hstep)])
    _, hh = signal.freqs_zpk(z, p, k, worN=w)
    ph = np.angle(hh)
    dph = np.angle(np.exp(1j * (ph[xs.size:] - ph[:xs.size])))
    tg_sp = -dph / (TWO_PI * f.fc_hz * xs * 2 * hstep) * f.wc_rad_s
    ax.semilogx(xs, tg_sp, 'o', ms=3.5, mfc='none', color=COL[fam])
    tg_mod = F.response(f, xs * f.fc_hz).group_delay_s * f.wc_rad_s
    rows.append((lab, float(F.response(f, [0.0]).group_delay_s[0] * f.wc_rad_s), pred0[fam],
                 float(np.max(np.abs(tg_mod - tg_sp) / np.abs(tg_sp)))))
ax.set_xlabel('f / f_c'); ax.set_ylabel('tau_g * w_c'); ax.grid(True, which='both', alpha=0.3); ax.legend(fontsize=8)
ax.set_title('F1.2 group delay (SYNTHETIC, ideal filters); markers = finite difference of scipy phase')
plt.tight_layout(); plt.show()
print(f"{'design':24s} {'tau_g(0) w_c module':>20s} {'pre-registered':>15s} {'max rel |module - scipy FD|':>28s}")
for r in rows:
    print(f'{r[0]:24s} {r[1]:20.6f} {r[2]:15.5f} {r[3]:28.2e}')
    chk(f'F1.2 {r[0]}: tau_g(0) w_c equals the printed value to 5 decimals', abs(r[1] - r[2]) <= 5e-6, 'section 3')
    chk(f'F1.2 {r[0]}: analytic tau_g vs scipy finite difference <= 1e-6 rel', r[3] <= 1e-6, 'T6.1-04')
""")

md(r"""
6. **Interpretation (kept separate, R6.1D-12).**
   (a) A steady-state LTI filter does **not change the frequency** of a surviving sinusoid: it multiplies its
   amplitude by $|H(f)|$ and shifts its phase by $\Phi(f)$. A frequency-based beat (range) estimate from a single
   steady-state tone is therefore not biased by the filter.
   (b) **CW homodyne baseband** ($f\approx0$): a low-pass has $\Phi(0)=0$, so there is no phase offset; the filter
   delays the slow displacement waveform by $\approx\tau_g(0)$ and scales its respiration harmonics by $|H(f_k)|$.
   A high-pass / AC coupling distorts it (6.3).
   (c) **FMCW absolute beat phase / fine range:** the beat phase absorbs $\Phi(f_b)$ — a calibration issue.
   (d) **FMCW slow-time relative displacement** (phase change from chirp to chirp at one range bin): $\Phi(f_b)$ is
   common to all chirps and cancels; the residual is $d\Phi/df\cdot\Delta f_b=-2\pi\tau_g\Delta f_b$, negligible for
   µm-scale motion.
   (e) The group delay also sets how long after a chirp start or reset the output is not yet in steady state (6.2a),
   and an amplitude slope $|H(f)|$ across closely spaced tones changes their relative weights — neither is a
   frequency shift of a single tone.
7. **Limitations.** Group delay is meaningless where $|H|$ is negligible; ideal LTI; no transient is shown here.
8. **Not justified:** a range-bias number for the laboratory radar; a claim that the filter "shifts the beat
   frequency".
9. **Exercise.** A filter shifts the phase of a 10 kHz beat by 45°. Which estimate changes — the beat frequency or
   the beat phase — and what would you need to calibrate it?
""")

# ------------------------------------------------------------------------------------------------ F1.3
md(r"""
## F1.3 Step response and settling

1. **Question.** How long after an abrupt input change does each filter's output stay within 2 % and 1 % of its
   final value?
2. **Prediction (section 3 of the pre-registration, $t\,f_c$ units).** Butterworth-4: overshoot 10.8302 %,
   $t_s$(2 %) = 1.5713, $t_s$(1 %) = 1.6589; Bessel-4 mag: 0.8354 %, 0.6169, 0.6404; Chebyshev-4 1 dB: 21.8572 %,
   3.0557, 4.0199; RC: 0, 0.6226, 0.7329. High-pass: Butterworth-2 undershoot 20.788 %, Butterworth-4 35.020 %.
3. **Axes.** $x$: $t\,f_c$; $y$: $s(t)/H(0)$ (LP) and $s(t)/|D|$ (HP); tolerance bands $\pm2$ % and $\pm1$ %.
4. **Quantity.** Response to a unit step at the filter input.
5. **Validation.** Analytic residue sum (module) vs `scipy.signal.step` of scipy's own design (markers); vertical
   lines at the **last violation** of each band.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
t = np.linspace(0.0, 6.0, 3001)            # t f_c
pre = {'rc': (0.0, 0.6226, 0.7329), 'butterworth': (10.8302, 1.5713, 1.6589), 'bessel': (0.8354, 0.6169, 0.6404),
       'chebyshev1': (21.8572, 3.0557, 4.0199)}
rows = []
for fam, n, rip, bn, lab in FAM4:
    f = design(fam, n, rip, bn)
    s = F.step_response(f, t / f.fc_hz) / f.h0_lowpass
    S = F.settling(f)
    ax[0].plot(t, s, color=COL[fam], label=lab)
    z, p, k = scipy_zpk(fam, n, rip, bn)
    b, a = signal.zpk2tf(z, p, k)
    ts_ = np.linspace(0.0, 6.0, 61)
    _, ysp = signal.step((b, a), T=ts_ / f.fc_hz)
    ax[0].plot(ts_, ysp / f.h0_lowpass, 'o', ms=3, mfc='none', color=COL[fam])
    ax[0].axvline(S.t_s_2pct_s * f.fc_hz, color=COL[fam], lw=0.8, ls='--')
    err_sp = float(np.max(np.abs(F.step_response(f, ts_ / f.fc_hz) - ysp)))
    rows.append((lab, 100 * S.overshoot, pre[fam][0], S.t_s_2pct_s * f.fc_hz, pre[fam][1], S.t_s_1pct_s * f.fc_hz,
                 pre[fam][2], S.grazing_2pct, S.grazing_1pct, err_sp))
for d_ in (0.02, 0.01):
    for sg in (1, -1):
        ax[0].axhline(1 + sg * d_, color='k', lw=0.5, ls=':' if d_ == 0.01 else '-.')
ax[0].set_ylim(0.85, 1.25); ax[0].set_xlim(0, 6)
ax[0].set_xlabel('t f_c'); ax[0].set_ylabel('s(t) / H(0)'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
ax[0].set_title('F1.3 low-pass step (dashed: last violation of the 2 % band)')
hp_pre = {('rc', 1): 0.0, ('butterworth', 2): 20.788, ('butterworth', 4): 35.020}
hp_rows = []
for (fam, n), u_pre in hp_pre.items():
    f = design(fam, n, None, 'mag', kind='highpass')
    S = F.settling(f)
    D = F.state_space(f).D
    ax[1].plot(t, F.step_response(f, t / f.fc_hz) / abs(D), label=f'{fam}-{n} HP', color=COL[fam],
               ls='-' if n != 2 else '--')
    hp_rows.append((f'{fam}-{n} HP', 100 * S.undershoot, u_pre, S.t_s_2pct_s * f.fc_hz, S.t_s_1pct_s * f.fc_hz))
for d_ in (0.02, 0.01):
    for sg in (1, -1):
        ax[1].axhline(sg * d_, color='k', lw=0.5, ls=':' if d_ == 0.01 else '-.')
ax[1].set_xlim(0, 6); ax[1].set_xlabel('t f_c'); ax[1].set_ylabel('s(t) / |D|'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
ax[1].set_title('high-pass step: s(0+) = D, s(inf) = 0, settling re |D|')
fig.suptitle('SYNTHETIC - descriptive step metrics, NOT a validity or warm-up mask; markers = scipy.signal.step', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'design':24s} {'OS % mod':>9s} {'pre':>8s} {'ts2 mod':>8s} {'pre':>7s} {'ts1 mod':>8s} {'pre':>7s} {'grazing 2/1':>12s} {'max|mod-scipy|':>15s}")
for r in rows:
    print(f'{r[0]:24s} {r[1]:9.4f} {r[2]:8.4f} {r[3]:8.4f} {r[4]:7.4f} {r[5]:8.4f} {r[6]:7.4f} {str(r[7])+"/"+str(r[8]):>12s} {r[9]:15.2e}')
    chk(f'F1.3 {r[0]}: overshoot and both t_s equal the printed values (half a unit of the last digit)',
        abs(r[1] - r[2]) <= 5e-5 and abs(r[3] - r[4]) <= 5e-5 and abs(r[5] - r[6]) <= 5e-5, 'T6.1-08')
    chk(f'F1.3 {r[0]}: analytic step vs scipy.signal.step <= 1e-8', r[9] <= 1e-8, 'T6.1-07 (looser grid check)')
for r in hp_rows:
    print(f'{r[0]:24s} undershoot {r[1]:8.3f} % (pre {r[2]:.3f}) ts2 {r[3]:.4f} ts1 {r[4]:.4f}')
    chk(f'F1.3 {r[0]}: undershoot equals the printed value', abs(r[1] - r[2]) <= 5e-4, 'T6.1-08 (HP)')
""")

md(r"""
6. **Interpretation.** Ringing families violate the band repeatedly; the **last** violation, not the first crossing,
   is the settling time. For ringing families $t_s$ jumps by about half a ringing period when a lobe peak crosses the
   band, so it is discontinuous in the design parameters: Chebyshev-10 at 1 % is flagged "grazing" (its last
   violating lobe exceeds the band by 0.40 %, the next misses it by 0.31 %), and Chebyshev-6 at 2 % has a lobe that
   misses the band by only 0.07 % (finding F-6.1-01 of the implementation record).
7. **Limitations.** A **descriptive metric only**: it does not set a warm-up or validity mask (those are
   bound-based, 6.2a). A step is not the RF-scale switch-on transient ($h(t)/\omega$ law, 6.2a).
8. **Not justified:** a blanking time for the laboratory chirp (slope and $f_c$ UNKNOWN).
9. **Exercise.** Why does Bessel settle faster than Butterworth at equal $-3$ dB frequency despite a gentler
   roll-off, and why does Chebyshev-10 need more than $10/f_c$ to reach 1 %?
""")

code(r"""
f10 = design('chebyshev1', 10, RIP, 'mag'); S10 = F.settling(f10)
f6 = design('chebyshev1', 6, RIP, 'mag'); S6 = F.settling(f6)
print(f'Chebyshev-10 1 dB: t_s(1 %) f_c = {S10.t_s_1pct_s * f10.fc_hz:.4f} (printed 10.8235), grazing_1pct = {S10.grazing_1pct}')
print(f'Chebyshev-6  1 dB: t_s(2 %) f_c = {S6.t_s_2pct_s * f6.fc_hz:.4f} (printed 4.9903),  grazing_2pct = {S6.grazing_2pct}')
chk('F1.3 Chebyshev-10 at 1 %: grazing flag set (pre-registered)', S10.grazing_1pct, 'T6.1-08')
chk('F1.3 Chebyshev-10: t_s(1 %) = 10.8235 (printed)', abs(S10.t_s_1pct_s * f10.fc_hz - 10.8235) <= 5e-5, 'T6.1-08')
""")

# ------------------------------------------------------------------------------------------------ F1.4
md(r"""
## F1.4 Noise bandwidth $B_n/f_c$ versus order

1. **Question.** How far is the white-noise bandwidth from the cutoff frequency?
2. **Prediction.** RC $\pi/2$; Butterworth $(\pi/2n)/\sin(\pi/2n)\to1$ from above; Chebyshev-I $<1$ for $n\ge4$
   (ripple-edge $f_c$); Bessel-mag minimum at $n=5$ (1.03857); Bessel-delay grows to 3.76716 at $n=10$.
3. **Axes.** $x$: $n$ (1–10); $y$: one-sided $B_n/f_c$; the table also gives the two-sided $\beta_n=2B_n$.
4. **Quantity.** Width of the rectangle (height $\max|H|^2$) that passes the same white-noise power.
5. **Validation.** Closed form (Butterworth, RC, Chebyshev $n=1$) and `scipy.integrate.quad` of $|H|^2$ from
   scipy's design plus the analytic tail bound (markers).
""")

code(r"""
ns = np.arange(1, 11)
fams = [('butterworth', None, 'mag', 'Butterworth'), ('chebyshev1', RIP, 'mag', 'Chebyshev-I 1 dB'),
        ('bessel', None, 'mag', 'Bessel (mag)'), ('bessel', None, 'delay', 'Bessel (delay)')]
fig, ax = plt.subplots(figsize=(8, 4.2))
table = {}
for fam, rip, bn, lab in fams:
    mod, qd = [], []
    for n in ns:
        f = design(fam, int(n), rip, bn)
        mod.append(F.noise_bandwidth(f).one_sided_hz / f.fc_hz)
        z, p, k = scipy_zpk(fam, int(n), rip, bn)
        W = 50.0 * float(np.max(np.abs(p)))
        val, est = integrate.quad(lambda w: abs(signal.freqs_zpk(z, p, k, worN=[w])[1][0]) ** 2, 0.0, W,
                                  limit=400, epsabs=0, epsrel=1e-12)
        rho = float(np.max(np.abs(p)))
        tail = k ** 2 / ((2 * n - 1) * (W - rho) ** (2 * n - 1))
        qd.append(val / TWO_PI / FC)          # integral over w -> Hz; max|H| = 1
        table[(lab, int(n))] = (mod[-1], qd[-1], est / TWO_PI / FC + tail / TWO_PI / FC)
    ax.plot(ns, mod, '-', color=COL[fam] if bn == 'mag' else 'tab:olive', label=lab)
    ax.plot(ns, qd, 'o', mfc='none', color=COL[fam] if bn == 'mag' else 'tab:olive')
rc = design('rc', 1, None, 'mag')
ax.plot([1], [F.noise_bandwidth(rc).one_sided_hz / rc.fc_hz], 'ks', mfc='none', label='RC (pi/2)')
ax.plot(ns, (np.pi / (2 * ns)) / np.sin(np.pi / (2 * ns)), 'k+', ms=9, label='Butterworth closed form')
ax.axhline(1.0, color='k', lw=0.5)
ax.set_xlabel('order n'); ax.set_ylabel('one-sided B_n / f_c'); ax.grid(True, alpha=0.3)
ax.legend(fontsize=8); ax.set_title('F1.4 white-noise bandwidth (SYNTHETIC); circles = quad of |H|^2 (scipy design)')
plt.tight_layout(); plt.show()
print(f"{'family':18s} {'n':>2s} {'B_n/f_c module':>15s} {'quad':>12s} {'quad err+tail':>14s} {'beta_n/f_c (two-sided)':>23s} {'10log10(B_n/f_c) dB':>20s}")
for (lab, n), (m_, q_, e_) in table.items():
    if n in (1, 2, 4, 5, 6, 10):
        print(f'{lab:18s} {n:2d} {m_:15.6f} {q_:12.6f} {e_:14.1e} {2 * m_:23.6f} {10 * math.log10(m_):20.3f}')
    chk(f'F1.4 {lab} n={n}: module vs quad within 10x quad error + tail + 1e-10 rel',
        abs(m_ - q_) <= 10 * e_ + 1e-10 * abs(q_) + 1e-12, 'T6.1-05')
bw = [F.noise_bandwidth(design('butterworth', int(n), None, 'mag')).one_sided_hz / FC for n in ns]
chk('F1.4 Butterworth closed form (pi/2n)/sin(pi/2n) <= 1e-10 rel',
    np.max(np.abs(np.array(bw) / ((np.pi / (2 * ns)) / np.sin(np.pi / (2 * ns))) - 1)) <= 1e-10, 'T6.1-05')
cheb1 = F.noise_bandwidth(design('chebyshev1', 1, RIP, 'mag')).one_sided_hz / FC
chk('F1.4 Chebyshev n = 1: (pi/2)/eps = 3.08697', abs(cheb1 - (math.pi / 2) / math.sqrt(10 ** (RIP / 10) - 1)) <= 1e-10 * cheb1, 'T6.1-05')
bm = [table[('Bessel (mag)', n)][0] for n in range(1, 11)]
chk('F1.4 Bessel-mag B_n/f_c minimum at n = 5 and B_n(10) > B_n(5)', int(np.argmin(bm[1:])) + 2 == 5 and bm[9] > bm[4], 'P (R6.1R-02)')
hp = F.noise_bandwidth(design('butterworth', 4, None, 'mag', kind='highpass'))
print('ideal high-pass B_n:', hp.one_sided_hz, '|', hp.reason)
chk('F1.4 ideal high-pass: B_n = inf with a reason', math.isinf(hp.one_sided_hz) and bool(hp.reason), 'T6.1-06')
""")

md(r"""
6. **Interpretation.** Using $f_c$ in place of $B_n$ misstates white-noise power by $10\log_{10}(B_n/f_c)$: 1.96 dB
   for RC; for Butterworth it decreases monotonically with $n$ (0.018 dB at $n=10$); for Bessel-mag it is **not
   monotone** (minimum 0.164 dB at $n=5$, 0.208 dB at $n=10$); for Bessel-delay ($f_c$ is a delay normalization,
   not a $-3$ dB edge) it grows to 5.76 dB at $n=10$; for Chebyshev-I it is 4.90 dB at $n=1$ and becomes an
   **under**-statement for $n\ge4$ ($B_n<f_c$).
7. **Limitations.** White input noise only; flicker noise excluded (for $1/f$ noise $B_n$ is not the relevant
   quantity). High-pass and HPF·LPF cascades are not shown (infinite for an ideal HPF; cascade deferred to 6.3).
8. **Not justified:** a receiver SNR (needs 6.4).
9. **Exercise.** Why can $B_n$ be smaller than the cutoff frequency for Chebyshev but not for Butterworth?
""")

# ------------------------------------------------------------------------------------------------ F1.5
md(r"""
## F1.5 Ideal steady-state attenuation at the fundamental ($\approx f_0$) and sum ($\approx 2f_0$) regions

1. **Question.** How strongly does an **ideal** LTI low-pass attenuate a sinusoid at $f_0$ and $2f_0$ in steady
   state?
2. **Prediction.** $\approx-20n\log_{10}(f/f_c)$ dB. EXAMPLE $f_c=100$ kHz, project EXAMPLE $f_0=2.1475$ GHz:
   Butterworth $n=4$ gives $-346.55$ dB at $f_0$ and $-370.64$ dB at $2f_0$ (other families differ, e.g.
   Chebyshev-4 1 dB: $-358.75$ dB at $f_0$).
3. **Axes.** $x$: $n$; $y$: steady-state $|H|$ in dB re pass band; EXAMPLE $f_c$ and $f_0$ labelled. Butterworth only.
4. **Quantity.** Sinusoidal steady-state voltage ratio of an ideal $H(s)$ only.
5. **Validation.** Module log-pole sum vs the exact Butterworth formula $-10\log_{10}(1+(f/f_c)^{2n})$ (markers) and
   scipy `freqs_zpk`.
""")

code(r"""
FC5, F0 = 100e3, 2.1475e9          # EXAMPLE values (laboratory IF filter UNKNOWN)
fig, ax = plt.subplots(figsize=(8, 4.2))
rows = []
for ff, lab, c_ in ((F0, 'f0 = 2.1475 GHz', 'tab:blue'), (2 * F0, '2 f0 = 4.295 GHz', 'tab:purple')):
    mod = np.array([F.response(design('butterworth', int(n), None, 'mag', fc=FC5), [ff]).mag_db[0] for n in ns])
    exact = np.array([-10 * math.log10(1 + (ff / FC5) ** (2 * int(n))) for n in ns])
    sp = []
    for n in ns:
        z, p, k = scipy_zpk('butterworth', int(n), None, 'mag', fc=FC5)
        sp.append(20 * math.log10(abs(signal.freqs_zpk(z, p, k, worN=[TWO_PI * ff])[1][0])))
    ax.plot(ns, mod, '-', color=c_, label=f'module, {lab}')
    ax.plot(ns, exact, 'o', mfc='none', color=c_, label=f'exact formula, {lab}')
    rows.append((lab, mod, exact, np.array(sp)))
ax.set_xlabel('Butterworth order n'); ax.set_ylabel('steady-state 20 log10|H| (dB re pass band)')
ax.grid(alpha=0.3); ax.legend(fontsize=8)
ax.set_title('F1.5 IDEAL steady-state attenuation, f_c = 100 kHz (EXAMPLE) - NOT a bound on transients or leakage')
plt.tight_layout(); plt.show()
for lab, mod, exact, sp in rows:
    print(f'{lab}: n = 4 module {mod[3]:.2f} dB, exact {exact[3]:.2f} dB; max |module - exact| {np.max(np.abs(mod - exact)):.1e} dB;'
          f' max |module - scipy| {np.max(np.abs(mod - sp)):.1e} dB')
    chk(f'F1.5 {lab}: module = exact Butterworth formula within 1e-9 dB (n = 1..10)', np.max(np.abs(mod - exact)) <= 1e-9, 'T6.1-09')
chk('F1.5 Butterworth-4 at f0: -346.55 dB', abs(rows[0][1][3] + 346.55) <= 5e-3, 'section 5 example')
chk('F1.5 Butterworth-4 at 2 f0: -370.64 dB', abs(rows[1][1][3] + 370.64) <= 5e-3, 'section 5 example')
c4 = F.response(design('chebyshev1', 4, RIP, 'mag', fc=FC5), [F0]).mag_db[0]
print(f'Chebyshev-4 1 dB at f0: {c4:.2f} dB (other families differ)')
chk('F1.5 Chebyshev-4 1 dB at f0: -358.75 dB', abs(c4 + 358.75) <= 5e-3, 'section 5 example')
""")

md(r"""
6. **Interpretation.** The ideal steady-state number is enormous (hundreds of dB).
7. **Limitations — it is NOT a bound on** (a) switching, switch-on or chirp-reset transients, which leak RF-scale
   components to leading order as $\approx h(t)/\omega$ for amplitude switching and $\approx h(t)|\Delta\omega|/\omega^2$
   for continuous-phase frequency jumps (Stage 6 plan, addendum 2 §13.1, Theorem U); nor (b) physical parasitic
   leakage: real filters have finite stop-band floors, capacitive/inductive coupling around the filter, finite
   op-amp bandwidth and board-level radiation, none of which an ideal $H(s)$ contains.
8. **Not justified:** that the sum or feedthrough term is "absent" in a real receiver or during transients; any
   number for the laboratory board.
9. **Exercise.** If the ideal steady-state attenuation at $2f_0$ is $-370$ dB, name two mechanisms by which a real
   IF output can still contain energy near $f_0$ or $2f_0$.
""")

# ------------------------------------------------------------------------------------------------ checks
md(r"""
## Check block (Part 1)
""")

code(r"""
for c_ in checks: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks), 'checks (Part 1)')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks) else 'SOME CHECKS FAILED')
assert all(c_[1] == 'PASS' for c_ in checks), 'a Part 1 check failed'
""")

md(r"""
## Part 1 summary

| Topic | Status (SYNTHETIC) |
|---|---|
| RC, Butterworth, Chebyshev I, Bessel (mag/delay), orders 1–10, LP and HP (6.1) | implemented, validated locally against independent oracles; independent code review recorded separately |
| Magnitude (log-pole), anchored phase, group delay | implemented |
| White-noise bandwidth (one-sided, two-sided; ideal HPF = inf) | implemented |
| Step response, settling (last violation; grazing flags) | implemented; **descriptive only** |
| State-space realization (D retained for HP; fidelity check) | implemented; propagation of a radar signal is 6.2a |
| **Not in Part 1** | IF waveform through the filter, transients, masks, HPF·LPF cascade, IF amplifier, noise realizations, SNR, laboratory filter values |

Executed locally; Colab execution of NB-C2 Part 1 is pending researcher confirmation.
""")

# ================================================================================================================
# PART 2 (increment 6.2a): IF propagation through the filter. Specification: docs/reviews/
# 6.2a_if_propagation_preregistration.md section 12 (figures F2.1 ... F2.7, nine-point captions).
# ================================================================================================================
md(r"""
# NB-C2 Part 2: the IF waveform through the filter (increment 6.2a)

**Chain.** Stage 5 mixer output (accepted) → **one ideal 6.1 filter** (this part, `fmcwsim/if_chain.py`). No
sampling, no noise, no ADC, no cascade yet.

**Questions of Part 2.**
1. What does a low-pass do to the mixer output? (F2.1)
2. How long does the filter remember its start? (F2.2)
3. What happens at a chirp reset? (F2.3)
4. What does the cutoff choice cost? (F2.4)
5. Is the residual bound the residual? (F2.5)
6. How accurate is the propagation? (F2.6)
7. Which initial state is honest? (F2.7)

**Model (pre-registration revision 8 + §22.10).** Method P propagates the state of the 6.1 realization
$(A,B,C,D)$ exactly over each cell for the first-order-hold (FOH) reconstruction of the samples; cells that contain a
predicted boundary use a one-sided hold plus guard slivers. The output carries **bounds**: $e_\mathrm{FOH}=\|h_{sp}\|_1
\Delta^2K_\mathrm{cell}/8$ plus gap, input and initial-state terms (`output_error_bound_v`), the Theorem U-C bound
$B_r(t)$ of the sum (s) and feedthrough (u) constituents when only `difference_v` is filtered (`residual_bound_v`),
and the memory horizon $\tau_\mathrm{mem}$. **Kinds are never mixed**: a *bound* is a guaranteed upper limit in
exact arithmetic under the stated hypotheses (every integral or supremum inside it is an upper **enclosure**
multiplied by $(1+10^{-9})$; the floating-point evaluation of the bound formulas themselves is not enclosed). Only the
six spec §5.1 full-norm enclosures are *certified*; the REST Theorem U-C bound uses only those full norms (flag F-8,
below), and each result states the basis of every field in its machine-readable `enclosure_basis`); an *estimate* has
no guarantee; `warm_up` and `reset_memory` are *indicators* and mask nothing.

**Status (read before the figures).**
* Increment 6.2a is in Phase B (production tests). **Researcher acceptance of 6.2a is pending**; nothing in this
  part is presented as accepted.
* **Flag F-8 (researcher decision 2026-11-25, option B).** The REST Theorem U-C bound uses the certified full norms
  $\|h_{sp}'\|_1\le$ `dh1_upper` and $\|h_{sp}\|_1\le$ `h1_upper` of spec §5.1 in place of the partial integrals
  $\int_0^\tau|h_{sp}'|$, $\int_0^\tau|h_{sp}|$ of Theorem U-C. Since a full norm is never smaller than a partial
  integral, the bound stays valid; it is larger, mostly just after $t_0$. Every REST `residual_bounds` series,
  `residual_bound_v` and `total_deviation_bound_v` below is therefore marked certified in `enclosure_basis`, in the
  §5.1 sense: an upper enclosure of the modal object built from the stored 6.1 poles, zeros and gain, with residue and
  floating-point error not enclosed (spec §2 policy). F2.5 checks this. The former partial-integral enclosures
  (flag F-PI) remain in the module only as a private **NOT certified** diagnostic, consumed by no bound field.
* **T-12 (b)** (second-order factor of P against oracle R on SC-B and SC-B′) was **revised post hoc** by researcher
  decision 2026-11-25. The asserted quantity is now the hold-corrected factor in $[3,5]$. The raw factor is asserted
  only on node-aligned boundaries under stated quantitative assumptions; on offset grids the raw factor and the
  boundary phase are reported as estimates. The original clause **failed in 3 of 16 cases** (SC-B′ offset grid:
  RC LPF 1.96, Chebyshev-4 2.77, RC HPF 2.60 in run 1); that record is kept. F2.6 studies SC-A only.
* Scaled teaching scenes (kHz carrier, $c=1000$ m/s): **not a physical radar**. The laboratory IF filter is UNKNOWN;
  every filter is an EXAMPLE. Every number is **SYNTHETIC**.
* Executed **locally** (headless); execution in Colab has **not** been run or confirmed.
""")

code(r"""
# ---- Part 2 set-up: scenes, filters and notebook-side oracles (independent of fmcwsim/if_chain.py internals) ----
import time
from scipy import optimize
from fmcwsim import if_chain as IC
from fmcwsim import waveform as wf, transmitter as tx, antenna as an, receiver as rx, rx_chain as rc
from fmcwsim import stage3 as s3, stage4 as s4, mixer as mx, mixer_delay as md, mixer_leakage as ml, stage5 as s5
T_PART2 = time.time()
EPS_Y = 1.0e-3                                   # output tolerance eps_y (V) of spec section 9.1
# EXAMPLE chain of NB-B1 ... NB-C1 (not laboratory hardware)
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
A_IN = 0.3
CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('LNA', 20.0), rc.RxStage.from_db('cable', -3.0),
                                      rc.RxStage('1:4 transformer', 1.0, r_out_ohm=200.0),
                                      rc.RxStage('phase stage', 1.0, insertion_phase_rad=math.pi / 3)))
C_S = 1000.0                                     # EDUCATIONALLY SCALED propagation speed (m/s)
SAW_S = wf.make_waveform(wf.example_scaled('sawtooth'))     # 1 -> 5 kHz in 10 ms, idle 2.25 ms
T_REP, T_C = float(SAW_S.T_rep), float(SAW_S.cfg.Tc)
F_MIN, F_MAX, S_RATE = 1.0e3, 5.0e3, 4.0e3 / 10e-3
ANT_S = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain')
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_aperture')
MULT = mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5)      # g = 0.5 (ASSUMED)
TAU_RX, TAU_LO = 0.25e-3, 0.1e-3
DELAYS = md.DelayConfig(TAU_RX, TAU_LO)
TS = s3.TargetSpec
TG = (TS(0.8), TS(1.3, 0.0, -0.6))               # SC-A / SC-B targets
TAU_T = (2 * 0.8 / C_S, 2 * 1.3 / C_S)           # round-trip delays (s)

def stage5(w, ant, t, targets=TG):
    cfg4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, A_IN, tuple(targets), c=C_S, phase_model='vco'),
                           antenna=ant, chain=CHAIN, noise=None)
    return s5.simulate(s5.Stage5Config(cfg4, MULT, None, DELAYS, ml.LeakageConfig()), np.asarray(t, dtype=np.float64))

# filters of spec section 9.1 (EXAMPLES): module design and an independent scipy design
FSPEC = {'B4': ('butterworth', 4, 1500.0, 'lowpass', None, 'Butterworth-4 LPF 1.5 kHz'),
         'RC': ('rc', 1, 1500.0, 'lowpass', None, 'RC LPF 1.5 kHz'),
         'CH4': ('chebyshev1', 4, 1500.0, 'lowpass', 1.0, 'Chebyshev-4 1 dB LPF 1.5 kHz'),
         'HP100': ('rc', 1, 100.0, 'highpass', None, 'RC HPF 100 Hz')}

def mod_design(fam, n, fc, kind='lowpass', rip=None):
    return F.design(fam, n, fc, kind=kind, ripple_db=rip)

class Ref:
    # test-side reference filter: scipy analog design, scipy residues, closed forms (no fmcwsim code)
    def __init__(self, fam, n, fc, kind='lowpass', rip=None):
        wc = TWO_PI * fc
        if fam in ('rc', 'butterworth'):
            z, p, k = signal.butter(n, wc, kind, analog=True, output='zpk')
        else:
            z, p, k = signal.cheby1(n, rip, wc, kind, analog=True, output='zpk')
        self.zpk = (z, p, k)
        b, a = signal.zpk2tf(z, p, k)
        r, pp, kk = signal.residue(b, a)
        self.r, self.p = np.asarray(r, complex), np.asarray(pp, complex)
        self.D = float(np.real(kk[0])) if len(kk) else 0.0
        self.ss = signal.zpk2ss(z, p, k)
    def H(self, f_hz):
        return signal.freqs_zpk(*self.zpk, worN=TWO_PI * np.atleast_1d(np.asarray(f_hz, float)))[1]
    def h(self, t):                      # h_sp(t), the strictly proper part of the impulse response
        return np.real(np.exp(np.outer(np.asarray(t, float), self.p)) @ self.r)
    def theta_bar(self, tau):            # sum |r_k| e^{sigma_k tau} / |sigma_k|
        s = np.real(self.p)
        return np.exp(np.outer(np.asarray(tau, float), s)) @ (np.abs(self.r) / np.abs(s))

REF = {k: Ref(*v[:5]) for k, v in FSPEC.items()}
FILT = {k: mod_design(*v[:5]) for k, v in FSPEC.items()}
NAME = {k: v[5] for k, v in FSPEC.items()}

def tau_mem_ref(ref, U, eps):
    # inf{tau >= 0 : U Theta_bar(tau) <= eps} by bracketing and brentq (Theta_bar is decreasing)
    g = lambda x: U * float(ref.theta_bar([x])[0]) - eps
    if g(0.0) <= 0.0:
        return 0.0
    hi = 1.0 / float(np.min(np.abs(np.real(ref.p))))
    while g(hi) > 0.0:
        hi *= 2.0
    return optimize.brentq(g, 0.0, hi, xtol=1e-16, rtol=4 * np.finfo(float).eps, maxiter=500)

def u_tones(tau, c, om):
    return np.real(np.exp(1j * np.outer(tau, om)) @ c)

def fit_tones(tau, u, om):
    # least squares u ~ sum a_i cos(w_i tau) + b_i sin(w_i tau); returns c_i = a_i - j b_i (u = Re sum c e^{jw tau})
    M = np.hstack([np.cos(np.outer(tau, om)), np.sin(np.outer(tau, om))])
    sol = np.linalg.lstsq(M, u, rcond=None)[0]
    n = len(om)
    return sol[:n] - 1j * sol[n:]

def oracle_A(ref, tau, c, om):
    # rest start at tau = 0 (spec section 5.5 (2)): y = D u + Re sum_k r_k sum_i 1/2 {c_i [e^{jw tau} - e^{p tau}]/(jw - p) + conj}
    tau = np.asarray(tau, float)
    y = ref.D * u_tones(tau, c, om)
    acc = np.zeros(tau.size, complex)
    for rk, pk in zip(ref.r, ref.p):
        ep = np.exp(pk * tau)
        for ci, wi in zip(c, om):
            acc += rk * 0.5 * (ci * (np.exp(1j * wi * tau) - ep) / (1j * wi - pk)
                               + np.conj(ci) * (np.exp(-1j * wi * tau) - ep) / (-1j * wi - pk))
    return y + np.real(acc)

def steady(ref, tau, c, om):
    return np.real(np.exp(1j * np.outer(tau, om)) @ (ref.H(np.asarray(om) / TWO_PI) * c))

def transient_env(ref, tau, A, om):
    # sum_k |r_k| e^{sigma_k tau} sum_i A_i / |j w_i - p_k| (spec section 5.5 (2))
    w = np.array([np.sum(np.asarray(A) / np.abs(1j * np.asarray(om) - pk)) for pk in ref.p])
    return np.exp(np.outer(tau, np.real(ref.p))) @ (np.abs(ref.r) * w)

checks2 = []
def chk2(name, ok, ref):
    checks2.append((name, 'PASS' if bool(ok) else 'FAIL', ref))

# ---- SC-A (spec section 9.1): SAW_S, constant aperture, targets 0.8 m and 1.3 m (Gamma = -0.6), real, delays ----
tA = 27.5e-3 + 1.0e-7 * np.arange(69001)
rA = stage5(SAW_S, ANT_SA, tA)
TAU_A = tA - tA[0]
D_I = [TAU_RX + ti - TAU_LO for ti in TAU_T]                   # differential delays 1.75 ms, 2.75 ms
F_B = [S_RATE * d for d in D_I]                                # beat frequencies 700 Hz, 1100 Hz (closed form)
OM_A = TWO_PI * np.array(F_B)
C_A = fit_tones(TAU_A, rA.difference_v, OM_A)                  # complex amplitudes at t_a = tA[0]
fit_res = float(np.max(np.abs(rA.difference_v - u_tones(TAU_A, C_A, OM_A))))
U_IN_A = float(np.sum(np.abs(C_A)))
print('SC-A: N =', tA.size, '| beat frequencies (closed form):', F_B, 'Hz | |c_i| =', np.abs(C_A),
      'V | two-tone fit residual', f'{fit_res:.2e} V', '| U_in =', f'{U_IN_A:.6f} V')
print('Stage 5 build', f'{time.time() - T_PART2:.1f} s; Stage 5 label:', rA.label)
chk2('setup SC-A: difference_v is two pure tones at the closed-form beat frequencies (fit residual <= 1e-11 V)',
     fit_res <= 1e-11, 'spec 9.1 SC-A facts (6.7e-13 V)')
chk2('setup SC-A: |c_1| = 9.411773741 V, |c_2| = 2.138533205 V (half a unit of the 9th decimal)',
     abs(abs(C_A[0]) - 9.411773741) <= 5e-10 and abs(abs(C_A[1]) - 2.138533205) <= 5e-10, 'spec 9.1 SC-A facts')
chk2('setup SC-A: no uncertain and no out-of-domain sample', (not np.any(rA.uncertain)) and (not np.any(rA.out_of_domain_any)),
     'spec 9.1 SC-A')
PD, PT = {}, {}                                                # REST propagations of SC-A reused by F2.5 / F2.6
""")

# ------------------------------------------------------------------------------------------------ F2.1
md(r"""
## F2.1 A low-pass on the mixer output

1. **Question.** What does a low-pass do to the mixer output?
2. **Prediction (before execution).** SC-A: the beat tones at 700 and 1100 Hz pass with $|H|=0.9989$ and $0.9606$
   (Butterworth-4, 1.5 kHz); the sum term (3.2–9.1 kHz) is reduced but **not removed** (frequency ratio only 2–6).
   "Removed" is read as "at most $\varepsilon_y$ after `warm_up`": on SC-A the sum residual stays above
   $\varepsilon_y$; on a wider-ratio scaled scene (the SC-A scene with $f_\mathrm{min}$ raised to 50 kHz, sum near
   100 kHz; 4.5 ms, 25 ns step) it falls below $\varepsilon_y$.
3. **Axes, units, plane.** $t$ (ms, mixer time = the Stage 5 instants) vs volts. Input plane: mixer IF port
   (`total_v`, `difference_v`); output plane: filter output (open-circuit voltage) at the same instants; overlaid.
4. **Meaning.** Instantaneous voltages (not envelopes, not RMS).
5. **Comparison.** `total_v`; P(total); P(difference); **oracle A** = closed-form rest-start response to the two
   tones of `difference_v` (scipy residues, amplitudes fitted at the closed-form beat frequencies) for the
   difference part.
""")

code(r"""
t0_ = time.time()
fb, R4 = FILT['B4'], REF['B4']
yd = IC.propagate(fb, rA, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
yt = IC.propagate(fb, rA, field='total', output_tolerance_v=EPS_Y)
PD['B4'], PT['B4'] = yd, yt
yA_ = oracle_A(R4, TAU_A, C_A, OM_A)
errA = np.abs(yd.output_v - yA_)
H_b = np.abs(R4.H(F_B))
ys_A = yt.output_v - yd.output_v
# wider-ratio scene: SC-A with f_min 50 kHz (same chirp slope, idle and delays; beat tones unchanged), 4.5 ms
# (longer than tau_mem), 25 ns step (sum near 100 kHz)
SAW_W = wf.SawtoothFMCW(50.0e3, 4.0e3, 10e-3, T_idle=2.25e-3, K_v=1.0e3)
tW = 27.5e-3 + 2.5e-8 * np.arange(180001)
rW = stage5(SAW_W, ANT_SA, tW)
TAU_W = tW - tW[0]
C_W = fit_tones(TAU_W, rW.difference_v, OM_A)
ydW = IC.propagate(fb, rW, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
ytW = IC.propagate(fb, rW, field='total', output_tolerance_v=EPS_Y)
ys_W = ytW.output_v - ydW.output_v
errW = np.abs(ydW.output_v - oracle_A(R4, TAU_W, C_W, OM_A))
outA, outW = ~yd.warm_up, ~ydW.warm_up
fig, ax = plt.subplots(2, 2, figsize=(13, 7.6))
ms = 1e3
for a_, lo, hi in ((ax[0, 0], tA[0], tA[-1]), (ax[0, 1], tA[0], tA[0] + 2e-3)):
    sel = (tA >= lo) & (tA <= hi)
    a_.plot(tA[sel] * ms, rA.total_v[sel], color='0.75', lw=0.6, label='input total_v (mixer IF port)')
    a_.plot(tA[sel] * ms, yt.output_v[sel], color='tab:blue', lw=1.0, label='P(total) (filter output)')
    a_.plot(tA[sel] * ms, yd.output_v[sel], color='tab:orange', lw=1.0, label='P(difference)')
    st = max(1, int(sel.sum() // 60))
    a_.plot(tA[sel][::st] * ms, yA_[sel][::st], 'k.', ms=3, label='oracle A (difference, closed form)')
    a_.set_xlabel('t (ms, mixer time)'); a_.set_ylabel('V'); a_.grid(alpha=0.3)
ax[0, 0].set_title('SC-A, Butterworth-4 1.5 kHz (EXAMPLE): sum term reduced, not removed'); ax[0, 0].legend(fontsize=7)
ax[0, 1].set_title('SC-A zoom: first 2 ms (rest start; warm_up)')
sel = (tW >= tW[0] + 3.0e-3) & (tW <= tW[0] + 3.4e-3)
ax[1, 0].plot(tW[sel] * ms, rW.total_v[sel], color='0.75', lw=0.4, label='input total_v (sum near 100 kHz)')
ax[1, 0].plot(tW[sel] * ms, ytW.output_v[sel], color='tab:blue', lw=1.0, label='P(total)')
ax[1, 0].plot(tW[sel] * ms, ydW.output_v[sel], color='tab:orange', lw=1.0, ls='--', label='P(difference)')
ax[1, 0].set_xlabel('t (ms)'); ax[1, 0].set_ylabel('V'); ax[1, 0].grid(alpha=0.3); ax[1, 0].legend(fontsize=7)
ax[1, 0].set_title('wider-ratio scene (f_min 50 kHz): 0.4 ms after warm_up')
ax[1, 1].semilogy(TAU_A * ms, np.abs(ys_A) + 1e-12, color='tab:red', lw=0.6, label='|P(total) - P(difference)|, SC-A')
ax[1, 1].semilogy(TAU_W * ms, np.abs(ys_W) + 1e-12, color='tab:green', lw=0.6, label='same, wider-ratio scene')
ax[1, 1].axhline(EPS_Y, color='k', ls=':', lw=0.8, label='eps_y')
ax[1, 1].axvline(yd.memory_horizon_s * ms, color='tab:red', ls='--', lw=0.8, label='end of warm_up (both scenes)')
ax[1, 1].set_xlabel('t - t0 (ms)'); ax[1, 1].set_ylabel('V (log)'); ax[1, 1].grid(alpha=0.3, which='both'); ax[1, 1].legend(fontsize=7)
ax[1, 1].set_title('sum-region output (difference of two P runs)')
fig.suptitle('F2.1 SYNTHETIC - scaled scenes (NOT a physical radar), ideal 6.1 filter, REST start; markers = oracle A', fontsize=9)
plt.tight_layout(); plt.show()
print('reference planes:', dict(yd.reference_planes))
print(f'|H| at 700 / 1100 Hz (scipy): {H_b[0]:.9f} / {H_b[1]:.9f}')
fs = np.array([3220.0, 3620.0, 8740.0, 9140.0])
print('|H| at the sum frequencies', fs, 'Hz:', np.round(np.abs(R4.H(fs)), 6))
print(f'SC-A: max|P(diff) - oracle A| = {errA.max():.3e} V; max stated output_error_bound_v = {yd.output_error_bound_v.max():.3e} V')
print(f'SC-A: max|sum-region output| after warm_up = {np.max(np.abs(ys_A[outA])):.4f} V (overall {np.max(np.abs(ys_A)):.4f} V)')
print(f'wide: max|sum-region output| after warm_up = {np.max(np.abs(ys_W[outW])):.3e} V; max|P(diff) - oracle A| = {errW.max():.3e} V')
print(f'cell time {time.time() - t0_:.1f} s')
chk2('F2.1 |H(700 Hz)| = 0.998877226 and |H(1100 Hz)| = 0.960633189 (scipy, half a unit of the 9th decimal)',
     abs(H_b[0] - 0.998877226) <= 5e-10 and abs(H_b[1] - 0.960633189) <= 5e-10, 'spec 12 F2.1 (2); T-11 values')
chk2('F2.1 SC-A: |P(difference) - oracle A| <= output_error_bound_v + roundoff_estimate_v at every instant',
     np.all(errA <= yd.output_error_bound_v + yd.roundoff_estimate_v), 'spec 12 F2.1 (8); T-06 criterion')
chk2('F2.1 SC-A: no instant masked; label SYNTHETIC', (not np.any(yd.masked)) and (not np.any(yt.masked))
     and yd.label == 'SYNTHETIC' and yt.label == 'SYNTHETIC', 'spec 2')
chk2('F2.1 SC-A: sum term NOT removed: max|P(total) - P(difference)| after warm_up > eps_y',
     np.max(np.abs(ys_A[outA])) > EPS_Y, 'spec 12 F2.1 (2)')
chk2('F2.1 wide scene: |P(difference) - oracle A| <= output_error_bound_v + roundoff_estimate_v at every instant',
     np.all(errW <= ydW.output_error_bound_v + ydW.roundoff_estimate_v), 'spec 12 F2.1 (6)')
chk2('F2.1 wide scene: sum residual after warm_up <= eps_y (removal needs f_sum >> f_c)',
     np.max(np.abs(ys_W[outW])) <= EPS_Y, 'spec 12 F2.1 (6)')
del rW
""")

md(r"""
6. **Interpretation.** Removal of the sum term needs $f_\Sigma\gg f_c$. On SC-A the sum frequencies are only 2–6
   times $f_c$, so a fourth-order filter passes several tenths of a volt of it; on the wider-ratio scene (ratio about
   70) the same filter leaves less than $\varepsilon_y$ after `warm_up`, while the beat tones are unchanged.
7. **Artifacts, assumptions, limits.** Scaled kHz carrier and $c=1000$ m/s; ideal 6.1 filter with ideal source
   and load; REST start at the first instant (the output inside `warm_up` is the start-up response, see F2.2); the
   wider-ratio scene is a second EXAMPLE, not a laboratory configuration.
8. **Justified:** P reproduces the closed form within its stated bound (`output_error_bound_v`, a certified bound).
   **Not justified:** any statement about the laboratory filter (UNKNOWN).
9. **Conceptual question.** Why does the same filter remove the sum term at 2.1 GHz but not here?
""")

# ------------------------------------------------------------------------------------------------ F2.2
md(r"""
## F2.2 Memory horizon: how long the filter remembers its start

1. **Question.** How long does the filter remember its start?
2. **Prediction.** $\tau_\mathrm{mem}(\varepsilon_y)=\inf\{\tau: U_\mathrm{in}\bar\Theta(\tau)\le\varepsilon_y\}$ =
   2.85995 ms (Butterworth-4, $U_\mathrm{in}=11.550307$ V, $\varepsilon_y=10^{-3}$ V); the deviation from the eternal
   steady state stays under the transient envelope of §5.5 (2), which stays under $U_\mathrm{in}\bar\Theta$.
3. **Axes.** $t-t_0$ (ms) vs $|y-y_\mathrm{ss}|$ (V, log).
4. **Meaning.** Deviation of the REST-start output from the eternal steady state
   $y_\mathrm{ss}=\mathrm{Re}\sum_iH(j\omega_i)c_ie^{j\omega_i\tau}$.
5. **Comparison.** Transient envelope (closed form), $U_\mathrm{in}\bar\Theta(\tau)$ (scipy residues), measured
   deviation of P, `output_error_bound_v`; `warm_up` shaded; the 6.1 step-settling time drawn for comparison only.
""")

code(r"""
t0_ = time.time()
yss = steady(R4, TAU_A, C_A, OM_A)
dev = np.abs(yd.output_v - yss)
env = transient_env(R4, TAU_A, np.abs(C_A), OM_A)
ub = U_IN_A * R4.theta_bar(TAU_A)
oeb = yd.output_error_bound_v
tm_mod = float(yd.memory_horizon_s)
tm_ref = tau_mem_ref(R4, U_IN_A, EPS_Y)
S61 = F.settling(fb)
wu_pred = tA < tA[0] + tm_mod
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.axvspan(0, tm_mod * 1e3, color='tab:orange', alpha=0.12, label='warm_up (indicator, masks nothing)')
ax.semilogy(TAU_A * 1e3, dev + 1e-16, color='tab:blue', lw=0.7, label='|P - y_ss| (measured)')
ax.semilogy(TAU_A * 1e3, env, color='k', lw=1.2, label='transient envelope (closed form, 5.5 (2))')
ax.semilogy(TAU_A * 1e3, ub, color='tab:red', lw=1.2, ls='--', label='U_in Theta_bar(t - t0) (memory bound)')
ax.semilogy(TAU_A * 1e3, oeb, color='tab:green', lw=0.8, ls=':', label='output_error_bound_v (bound)')
ax.axhline(EPS_Y, color='0.3', lw=0.8, ls='-.', label='eps_y')
ax.axvline(S61.t_s_1pct_s * 1e3, color='tab:purple', lw=0.9, ls='--', label='6.1 step settling t_s(1 %) (descriptive only)')
ax.set_ylim(1e-9, 1e2); ax.set_xlabel('t - t0 (ms)'); ax.set_ylabel('V (log)'); ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=7, loc='upper right')
ax.set_title('F2.2 SYNTHETIC - SC-A, Butterworth-4 1.5 kHz (EXAMPLE), difference field, REST start')
plt.tight_layout(); plt.show()
out = ~yd.warm_up
print(f'tau_mem: module {tm_mod * 1e3:.6f} ms, notebook root {tm_ref * 1e3:.6f} ms (printed 2.85995 ms); '
      f'6.1 t_s(1 %) = {S61.t_s_1pct_s * 1e3:.4f} ms')
print(f'max |P - y_ss| outside warm_up = {dev[out].max():.3e} V ({int(out.sum())} instants); '
      f'reset_memory instants in this record: {int(np.sum(yd.reset_memory))}')
print(f'cell time {time.time() - t0_:.1f} s')
chk2('F2.2 memory_horizon_s = notebook root of U_in Theta_bar = eps_y (1e-8 relative)',
     abs(tm_mod - tm_ref) <= 1e-8 * tm_ref, 'spec 5.5; T-44')
chk2('F2.2 memory_horizon_s = 2.85995 ms (half a unit of the last digit)', abs(tm_mod - 2.85995e-3) <= 5e-9, 'spec 12 F2.2; T-11')
chk2('F2.2 warm_up = [t0, t0 + tau_mem) element by element', np.array_equal(np.asarray(yd.warm_up), wu_pred), 'spec 5.5')
chk2('F2.2 |P - y_ss| <= transient envelope + output_error_bound_v at every instant', np.all(dev <= env + oeb), 'spec 5.5 (2)')
chk2('F2.2 justified statement: |P - y_ss| <= U_in Theta_bar + output_error_bound_v at every instant', np.all(dev <= ub + oeb),
     'spec 12 F2.2 (8)')
chk2('F2.2 outside warm_up: |P - y_ss| <= 2 eps_y + output_error_bound_v', np.all(dev[out] <= 2 * EPS_Y + oeb[out]), 'spec 5.5 (3)')
""")

md(r"""
6. **Interpretation.** The rest-start output is defined at every instant, but inside `warm_up` it is not yet the
   output of a filter that has been running: the start-up transient can exceed $\varepsilon_y$ there. The 6.1 step
   settling time (1.1 ms) is shorter than $\tau_\mathrm{mem}$ (2.86 ms): settling to 1 % of a unit step is not the
   same question as forgetting an arbitrary past bounded by $U_\mathrm{in}$ to within $\varepsilon_y$.
7. **Artifacts, assumptions, limits.** `warm_up` is an indicator, not a validity mask; $\bar\Theta$ is a modal bound
   (it ignores phase cancellations, so the measured deviation lies below it); the 6.1 settling time is drawn for
   comparison only (Departure D-D).
8. **Justified:** deviation $\le U_\mathrm{in}\bar\Theta+$ stated bound. **Not justified:** "settled after $3/B$" or
   any fixed rule of thumb in place of $\tau_\mathrm{mem}$.
9. **Conceptual question.** Is a rest-start sample inside `warm_up` wrong?
""")

# ------------------------------------------------------------------------------------------------ F2.3
md(r"""
## F2.3 What happens at a chirp reset

1. **Question.** What happens at a chirp reset?
2. **Prediction.** SC-B, offset grid ('constant_gain'): steps of the **instantaneous** `difference_v` at the ramp-end
   echo boundaries, $+6.52$ V at 11.85 ms (target 1) and $-1.67$ V at 12.85 ms (target 2); they depend on the phase
   at the boundary. Per-target **amplitude** steps $+7.529$ V and $+1.711$ V ($V\propto1/f_e$, factor 5 between
   $f_\mathrm{max}$ and $f_\mathrm{min}$). At the idle-end echo boundaries (14.10, 15.10 ms) and at the LO boundaries the
   amplitude is continuous; only the frequency changes. Transition intervals of 1.75 and 2.75 ms per boundary;
   `reset_memory` after each cluster.
3. **Axes.** $t$ (ms) vs volts; boundary families marked (L = LO, E1, E2 = echoes).
4. **Meaning.** Input and output voltages; per-target amplitude of the difference term.
5. **Comparison.** P; **oracle R** = RK4 integration of scipy's own state-space realization, restarted at the
   predicted boundaries, with Stage 5 evaluated at the solver's nodes and midpoints (record instants up to 16.5 ms);
   predicted boundaries (closed forms of §4.3); masks and indicators.
""")

code(r"""
t0_ = time.time()
tB = np.linspace(1.3e-7, 2.0 * T_REP - 1.7e-7, 122501)          # SC-B offset grid
rB = stage5(SAW_S, ANT_S, tB)
yB = IC.propagate(fb, rB, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
t_build = time.time() - t0_
# predicted boundaries (closed forms of section 4.3): waveform boundaries n T_rep and n T_rep + T_c
WB = sorted([n * T_REP + o for n in range(-2, 3) for o in (0.0, T_C)])
FAM = {'L': [b + TAU_LO for b in WB], 'E1': [b + TAU_RX + TAU_T[0] for b in WB], 'E2': [b + TAU_RX + TAU_T[1] for b in WB]}
inrec = lambda xs: np.array(sorted(x for x in xs if tB[0] <= x <= tB[-1]))
cons = {c.name: c for c in IC.constituents(rB)}
fam_ok = True
for cname, fams in (('d:target1', ('L', 'E1')), ('d:target2', ('L', 'E2'))):
    for fn in fams:
        mv = np.sort(np.asarray(cons[cname].families[fn], float)); pv = inrec(FAM[fn])
        fam_ok &= mv.shape == pv.shape and bool(np.all(np.abs(mv - pv) <= 4 * np.spacing(pv)))
TR = {cname: tuple(IC.transition_set(rB, cons[cname])) for cname in ('d:target1', 'd:target2')}
# jumps at the ramp-end echo boundaries, from Stage 5 on both sides (1e-14 s, far outside the 1e-16 s guard)
EPSB = 1.0e-14
bj = np.array([11.85e-3, 12.85e-3, 14.10e-3, 15.10e-3, 10.1e-3, 12.35e-3])
rJ = stage5(SAW_S, ANT_S, np.sort(np.concatenate([bj - EPSB, bj + EPSB])))
order = np.argsort(np.concatenate([bj - EPSB, bj + EPSB]))
vals = np.empty(2 * bj.size); vals[order] = rJ.difference_v
env_ = np.abs(rJ.signal.targets.target_difference_envelope_v)
amp = np.empty((2, 2 * bj.size)); amp[:, order] = env_
jump = vals[bj.size:] - vals[:bj.size]
ajump = amp[:, bj.size:] - amp[:, :bj.size]
A_HAT = np.abs(C_A)                                              # V at f_min ('constant_gain' amplitude at f_min = SC-A's)
# reset_memory predicted: last boundary b_e of each cluster (all families of one waveform boundary) + [b_e, b_e + tau_mem)
tmB = float(yB.memory_horizon_s)
rm_pred = np.zeros(tB.size, bool)
for b in WB:
    be = max(b + TAU_LO, b + TAU_RX + TAU_T[0], b + TAU_RX + TAU_T[1])
    rm_pred |= (tB >= be) & (tB < be + tmB)
# oracle R: RK4 on scipy's realization, restarted at the predicted boundaries, two step levels (record step, 2x)
T_END = 16.5e-3
bset = np.array(sorted(x for xs in FAM.values() for x in xs if tB[0] < x < T_END))
rec = tB[tB <= T_END]
def nodes_of(base):
    return np.unique(np.concatenate([base, bset - EPSB, bset + EPSB]))
N1, N2 = nodes_of(rec), nodes_of(rec[::2])
M1, M2 = 0.5 * (N1[1:] + N1[:-1]), 0.5 * (N2[1:] + N2[:-1])
# the step across a boundary, (b - eps, b + eps), has its midpoint on the boundary itself (an uncertain Stage 5
# instant); that one step uses the mean of its two end values instead (its effect is <= h_sup |jump| 2 eps ~ 1e-9 V)
JUMP = lambda N: np.diff(N) <= 3 * EPSB
E = np.unique(np.concatenate([N1, M1[~JUMP(N1)], N2, M2[~JUMP(N2)]]))
rE = stage5(SAW_S, ANT_S, E)
uE = np.asarray(rE.difference_v); assert not np.any(rE.uncertain), 'oracle R: an evaluation instant is uncertain'
del rE
uat = lambda x: uE[np.searchsorted(E, x)]
def rk4(ref, nodes, mids):
    A_, B_, C_, D_ = ref.ss; B_ = B_[:, 0]; C_ = C_[0]; D_ = float(D_[0, 0])
    u0s = uat(nodes); jm = JUMP(nodes)
    ums = np.empty(mids.size); ums[~jm] = uat(mids[~jm]); ums[jm] = 0.5 * (u0s[:-1][jm] + u0s[1:][jm])
    x = np.zeros(A_.shape[0]); y = np.empty(nodes.size); y[0] = D_ * u0s[0]
    for j in range(nodes.size - 1):
        h = nodes[j + 1] - nodes[j]; u0, um, u1 = u0s[j], ums[j], u0s[j + 1]
        k1 = A_ @ x + B_ * u0; k2 = A_ @ (x + 0.5 * h * k1) + B_ * um
        k3 = A_ @ (x + 0.5 * h * k2) + B_ * um; k4 = A_ @ (x + h * k3) + B_ * u1
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4); y[j + 1] = C_ @ x + D_ * u1
    return y
yR1 = rk4(R4, N1, M1)[np.searchsorted(N1, rec)]
yR2 = rk4(R4, N2, M2)[np.searchsorted(N2, rec[::2])]
eR = float(np.max(np.abs(yR1[::2] - yR2)))                      # ESTIMATE of the level-2 oracle error (>= level 1)
nW = rec.size
errR = np.abs(yB.output_v[:nW] - yR1)
fig, ax = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
w = (tB >= 9.5e-3) & (tB <= T_END)
ax[0].plot(tB[w] * 1e3, rB.difference_v[w], color='0.6', lw=0.6, label='input difference_v')
ax[0].plot(tB[w] * 1e3, yB.output_v[w], color='tab:blue', lw=1.0, label='P (Butterworth-4)')
st = 40
ax[0].plot(rec[rec >= 9.5e-3][::st] * 1e3, yR1[rec >= 9.5e-3][::st], 'k.', ms=2.5, label='oracle R (RK4, restarted)')
cols = {'L': '0.3', 'E1': 'tab:red', 'E2': 'tab:purple'}
for a_ in ax:
    for fn, xs in FAM.items():
        for x in xs:
            if 9.5e-3 <= x <= T_END:
                a_.axvline(x * 1e3, color=cols[fn], lw=0.8, ls='--')
for (s_, e_) in TR['d:target2']:
    ax[0].axvspan(max(s_, 9.5e-3) * 1e3, min(e_, T_END) * 1e3, color='tab:purple', alpha=0.07)
for (s_, e_) in TR['d:target1']:
    ax[0].axvspan(max(s_, 9.5e-3) * 1e3, min(e_, T_END) * 1e3, color='tab:red', alpha=0.07)
ax[0].fill_between(tB[w] * 1e3, -16, -15, where=np.asarray(yB.reset_memory)[w], color='tab:green', alpha=0.6, label='reset_memory (indicator)')
ax[0].set_ylim(-16, 16); ax[0].set_ylabel('V'); ax[0].legend(fontsize=7, ncol=2, loc='upper left'); ax[0].grid(alpha=0.3)
ax[0].set_title('SC-B offset grid: dashed = predicted boundaries (grey L, red E1, purple E2); shaded = transition intervals')
rJw = stage5(SAW_S, ANT_S, tB[w][::5])
envw = np.abs(rJw.signal.targets.target_difference_envelope_v)
ax[1].plot(tB[w][::5] * 1e3, envw[0], color='tab:red', label='|amplitude| target 1 (0.8 m)')
ax[1].plot(tB[w][::5] * 1e3, envw[1], color='tab:purple', label='|amplitude| target 2 (1.3 m)')
ax[1].set_ylabel('V'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7)
ax[1].set_title("per-target difference amplitude ('constant_gain': V proportional to 1/f_e)")
ax[2].semilogy(rec[rec >= 9.5e-3] * 1e3, errR[rec >= 9.5e-3] + 1e-14, color='tab:blue', lw=0.6, label='|P - oracle R|')
ax[2].semilogy(tB[w] * 1e3, yB.output_error_bound_v[w], color='tab:green', lw=0.9, label='output_error_bound_v (bound)')
ax[2].semilogy(tB[w] * 1e3, yB.gap_error_bound_v[w] + 1e-14, color='tab:orange', lw=0.6, ls=':', label='gap_error_bound_v (bound)')
ax[2].axhline(eR, color='k', lw=0.6, ls='-.', label='oracle R error estimate (estimate)')
ax[2].set_xlabel('t (ms)'); ax[2].set_ylabel('V (log)'); ax[2].grid(alpha=0.3, which='both'); ax[2].legend(fontsize=7)
fig.suptitle('F2.3 SYNTHETIC - scaled sawtooth, chirp reset at T_c = 10 ms; Butterworth-4 1.5 kHz (EXAMPLE), REST start', fontsize=9)
plt.tight_layout(); plt.show()
del rJw
print('instantaneous difference_v steps at', bj * 1e3, 'ms:', np.round(jump, 4), 'V')
print('per-target amplitude steps (target 1, target 2):', np.round(ajump, 4).tolist())
print('transition intervals (ms):', {k: [(round(a * 1e3, 6), round(b * 1e3, 6)) for a, b in v] for k, v in TR.items()})
print(f'tau_mem = {tmB * 1e3:.5f} ms; reset_memory instants {int(np.sum(yB.reset_memory))} (predicted {int(rm_pred.sum())}); '
      f'masked {int(np.sum(yB.masked))}')
print(f'oracle R: {N1.size} nodes, {E.size} Stage 5 instants; max|P - R| on [t0, 16.5 ms] = {errR.max():.3e} V; '
      f'max error/bound = {np.max(errR / yB.output_error_bound_v[:nW]):.3f}; level-2 estimate {eR:.1e} V')
print(f'Stage 5 + P build {t_build:.1f} s; cell time {time.time() - t0_:.1f} s')
chk2('F2.3 module boundary families (L, E1, E2) = closed-form predictions in the record (4 ulp)', fam_ok, 'spec 4.3')
chk2('F2.3 instantaneous steps +6.52 V at 11.85 ms and -1.67 V at 12.85 ms (2 decimals)',
     round(jump[0], 2) == 6.52 and round(jump[1], 2) == -1.67, 'spec 12 F2.3 (2)')
chk2('F2.3 amplitude steps = A_hat_i (1 - f_min/f_max): +7.529 V and +1.711 V (3 decimals; closed form to 1e-6 V)',
     round(ajump[0, 0], 3) == 7.529 and round(ajump[1, 1], 3) == 1.711
     and abs(ajump[0, 0] - A_HAT[0] * (1 - F_MIN / F_MAX)) <= 1e-6 and abs(ajump[1, 1] - A_HAT[1] * (1 - F_MIN / F_MAX)) <= 1e-6,
     'spec 12 F2.3 (2)')
chk2('F2.3 amplitude continuous at idle-end echo and LO boundaries (|step| <= 1e-6 V)',
     np.all(np.abs(ajump[0, [2, 4, 5]]) <= 1e-6) and np.all(np.abs(ajump[1, [3, 4, 5]]) <= 1e-6), 'spec 12 F2.3 (2)')
chk2('F2.3 transition intervals [10.10, 11.85) and [10.10, 12.85) ms present (lengths 1.75, 2.75 ms, 1e-12 s)',
     any(abs(a - 10.1e-3) <= 1e-12 and abs(b - 11.85e-3) <= 1e-12 for a, b in TR['d:target1'])
     and any(abs(a - 10.1e-3) <= 1e-12 and abs(b - 12.85e-3) <= 1e-12 for a, b in TR['d:target2']), 'spec 4.3; 12 F2.3')
chk2('F2.3 reset_memory = union of [b_e, b_e + tau_mem) over the last boundary of each cluster (element by element)',
     np.array_equal(np.asarray(yB.reset_memory), rm_pred), 'spec 5.5; T-44')
chk2('F2.3 offset grid: no masked instant, every sample valid', (not np.any(yB.masked)) and np.all(np.asarray(yB.sample_class) == 0),
     'spec 9.3 T-03')
chk2('F2.3 oracle R premise: level-2 error estimate <= 1e-2 x min stated bound in the window',
     eR <= 1e-2 * float(np.min(yB.output_error_bound_v[:nW])), 'oracle accuracy (estimate)')
chk2('F2.3 |P - oracle R| <= output_error_bound_v + oracle error estimate at every instant of [t0, 16.5 ms]',
     np.all(errR <= yB.output_error_bound_v[:nW] + eR), 'spec 12 F2.3 (8); T-12 (a) style')
del rB
""")

md(r"""
6. **Interpretation.** The state is carried across the reset: after it the output is the response to the new segment
   plus the decaying memory of the old one (`reset_memory`). Inside the transition interval the LO has already reset
   but the echo has not, so the beat there is large (here 4 kHz instead of 0.7 kHz) and the filter attenuates it.
7. **Artifacts, assumptions, limits.** The transition beat is resolved here only because the waveform is scaled; on
   RF waveforms it is a bounded gap. Ideal filter; one-sided hold in boundary cells (its error is part of the stated
   `gap_error_bound_v`); oracle R is checked only up to 16.5 ms, and its own error is an estimate.
8. **Justified:** the boundary instants and the masks / indicators. **Not justified:** that the transition beat is
   negligible in general.
9. **Conceptual question.** Which part of the record would you discard before estimating range?
""")

# ------------------------------------------------------------------------------------------------ F2.4
md(r"""
## F2.4 What the cutoff choice costs

1. **Question.** What does the cutoff choice cost?
2. **Prediction.** Per-target steady-state amplitude $|H(f_b)|\,gV_i$ (closed form) and
   $\tau_\mathrm{mem}\propto1/f_c$ for a fixed design (exactly: $\tau_\mathrm{mem}f_c$ is constant).
3. **Axes.** $f_c$ (Hz, log) vs amplitude ratio $|H(f_b)|$ (one design family per panel) and vs $\tau_\mathrm{mem}$ (ms).
4. **Meaning.** Steady-state amplitude ratio of each beat tone; memory horizon.
5. **Comparison.** Closed form (lines, scipy) against P after `warm_up` (markers: two-tone least-squares amplitude
   of the P output outside `warm_up`, shown where at least 2000 such instants exist in the 6.9 ms record).
""")

code(r"""
t0_ = time.time()
FC_LIST = [300.0, 500.0, 700.0, 1000.0, 1500.0, 2500.0, 4000.0]
FAMS24 = [('butterworth', 4, 'Butterworth-4'), ('rc', 1, 'RC (n = 1)')]
fcs = np.logspace(np.log10(200.0), np.log10(6000.0), 200)
res24 = {}
for fam, n, lab in FAMS24:
    for fc in FC_LIST:
        filt = mod_design(fam, n, fc); ref = Ref(fam, n, fc)
        y = IC.propagate(filt, rA, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
        out = ~np.asarray(y.warm_up)
        ratio, ok_ss = None, None
        if out.sum() >= 2000:
            cP = fit_tones(TAU_A[out], y.output_v[out], OM_A)
            ratio = np.abs(cP) / np.abs(C_A)
            ok_ss = bool(np.all(np.abs(y.output_v[out] - steady(ref, TAU_A[out], C_A, OM_A))
                                <= 2 * EPS_Y + y.output_error_bound_v[out]))
        res24[(fam, fc)] = (float(y.memory_horizon_s), tau_mem_ref(ref, U_IN_A, EPS_Y), ratio, ok_ss, np.abs(ref.H(F_B)))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for j, (fam, n, lab) in enumerate(FAMS24):
    Hc = np.array([np.abs(Ref(fam, n, fc).H(F_B)) for fc in fcs])
    for i, (c_, tl) in enumerate((('tab:red', 'target 1 (700 Hz beat)'), ('tab:purple', 'target 2 (1100 Hz beat)'))):
        ax[j].semilogx(fcs, Hc[:, i], color=c_, label=tl + ', closed form')
        xs = [fc for fc in FC_LIST if res24[(fam, fc)][2] is not None]
        ax[j].semilogx(xs, [res24[(fam, fc)][2][i] for fc in xs], 'o', mfc='none', color=c_, label=tl + ', P after warm_up')
    ax[j].set_xlabel('f_c (Hz)'); ax[j].set_ylabel('|H(f_b)| = output / input amplitude'); ax[j].grid(alpha=0.3, which='both')
    ax[j].set_title(f'{lab} low-pass (one design family per panel)'); ax[j].legend(fontsize=7)
    tmm = [res24[(fam, fc)][0] * 1e3 for fc in FC_LIST]
    ax[2].loglog(FC_LIST, tmm, 'o', mfc='none', color='tab:blue' if j == 0 else 'tab:gray', label=f'{lab}: memory_horizon_s (module)')
    ax[2].loglog(fcs, res24[(fam, 1500.0)][1] * 1e3 * 1500.0 / fcs, color='tab:blue' if j == 0 else 'tab:gray', lw=0.8,
                 label=f'{lab}: tau_mem(1.5 kHz) x 1.5 kHz / f_c (notebook)')
ax[2].axhline((tA[-1] - tA[0]) * 1e3, color='k', ls=':', lw=0.8, label='record length 6.9 ms')
ax[2].set_xlabel('f_c (Hz)'); ax[2].set_ylabel('tau_mem (ms)'); ax[2].grid(alpha=0.3, which='both'); ax[2].legend(fontsize=7)
ax[2].set_title('memory horizon at eps_y = 1e-3 V')
fig.suptitle('F2.4 SYNTHETIC - SC-A two targets, EXAMPLE designs; markers = P (module), lines = closed forms (scipy)', fontsize=9)
plt.tight_layout(); plt.show()
print(f"{'design':14s} {'f_c':>6s} {'tau_mem ms':>11s} {'notebook':>10s} {'|H| t1, t2 (closed)':>22s} {'P ratio t1, t2':>20s} {'|y-y_ss|<=2eps+b':>17s}")
for fam, n, lab in FAMS24:
    for fc in FC_LIST:
        tm, tr, ra, okss, Hb = res24[(fam, fc)]
        rs = '-' if ra is None else f'{ra[0]:.5f}, {ra[1]:.5f}'
        print(f'{lab[:14]:14s} {fc:6.0f} {tm * 1e3:11.5f} {tr * 1e3:10.5f} {Hb[0]:10.5f}, {Hb[1]:9.5f} {rs:>20s} {str(okss):>17s}')
print(f'cell time {time.time() - t0_:.1f} s')
for fam, n, lab in FAMS24:
    tmf = np.array([res24[(fam, fc)][0] * fc for fc in FC_LIST])
    chk2(f'F2.4 {lab}: tau_mem f_c constant over f_c (1e-6 relative spread)', np.ptp(tmf) <= 1e-6 * tmf.mean(), 'spec 5.5 (5)')
    chk2(f'F2.4 {lab}: memory_horizon_s = notebook root at every f_c (1e-8 relative)',
         all(abs(res24[(fam, fc)][0] - res24[(fam, fc)][1]) <= 1e-8 * res24[(fam, fc)][1] for fc in FC_LIST), 'spec 5.5')
    avail = [fc for fc in FC_LIST if res24[(fam, fc)][3] is not None]
    chk2(f'F2.4 {lab}: P after warm_up within 2 eps_y + stated bound of the closed-form steady state ({len(avail)} cutoffs)',
         len(avail) >= 3 and all(res24[(fam, fc)][3] for fc in avail), 'spec 12 F2.4 (5)')
    chk2(f'F2.4 {lab}: the far target (higher beat) has the smaller P amplitude ratio at every evaluated f_c',
         all(res24[(fam, fc)][2][1] < res24[(fam, fc)][2][0] for fc in avail), 'spec 12 F2.4 (6)')
""")

md(r"""
6. **Interpretation.** A low cutoff loses the far target first (its beat is higher) and lengthens the unusable start
   of each record or chirp ($\tau_\mathrm{mem}\propto1/f_c$); below about 700 Hz the Butterworth-4 memory horizon is
   longer than the whole 6.9 ms segment, so no instant of this record is outside `warm_up`.
7. **Artifacts, assumptions, limits.** Two targets; one design family per panel; amplitudes from a two-tone
   least-squares fit outside `warm_up` (a descriptive estimate; the check uses the pointwise bound instead).
8. **Justified:** the trade for these scenes. **Not justified:** an optimal cutoff (noise is increment 6.4).
9. **Conceptual question.** Which target disappears first as $f_c$ decreases, and why?
""")

# ------------------------------------------------------------------------------------------------ F2.5
md(r"""
## F2.5 Is the residual bound the residual?

1. **Question.** Is the residual bound the residual?
2. **Prediction.** $B_s(t)\ge|y_s(t)|$ with ratio 0.15–0.91 on SC-A (PoC: max$|y_s|$ = 1.3153 / 4.6270 / 0.9133 /
   11.6110 V for Butterworth-4 / RC LPF / Chebyshev-4 / RC HPF 100 Hz; ratio 0.192 / 0.263 / 0.147 / 0.907). The
   PoC ratios were computed with the partial-integral form; under flag F-8 the bound is never smaller, so the ratios
   can only decrease.
3. **Axes.** $t$ (ms) vs volts (log).
4. **Meaning.** Bound $B_s$ and actual sum-region output $y_s=y_P(\text{total})-y_P(\text{difference})$.
5. **Comparison.** $B_s$ from `residual_bounds` (REST, Theorem U-C on $[t_0,t]$), $|y_s|$, and a **notebook-side
   numerical cross-check** with two references, both computed from scipy residues (root bracketing and closed-form
   antiderivatives; Taylor series of $h_{sp}$ for $\max|p|\tau\le0.5$, where the modal sums cancel) and from the
   closed forms of §4.3 for $M_i$, $M_i'$:
   * the **F-8 formula** $\sum_i[M_i(|h_{sp}(\tau)|+|h_{sp}(0)|)+M_i\|h_{sp}'\|_1+M_i'\|h_{sp}\|_1]+|D|\sum_i\hat A_i$,
     with exact full norms (integrated to $60/|\sigma|$; the tail beyond that is negligible). It is checked two-sided;
   * the **original Theorem U-C formula**, with $\int_0^\tau|h_{sp}'|$ and $\int_0^\tau|h_{sp}|$ in place of the full
     norms. It is checked one-sided ($B_s$ must not lie below it) and kept as the original scientific check.

   Criterion: the §9.1 criteria widened by an absolute floating-point allowance $64\varepsilon_m\cdot4\sum_iM_i\sum_k|r_k|$
   (V), because the floating-point evaluation of the bound formulas is **not enclosed** (spec §2). The instants
   where $B_s$ lies below the F-8 reference are counted and printed.

**Flag F-8.** For a REST start the module's $B_s$ uses the certified §5.1 full norms `h1_upper` and `dh1_upper`.
The cell reads `enclosure_basis` and `validity_note`, and checks that every series it plots is marked certified
(§5.1 sense). It also checks that the former partial-integral enclosures (F-PI) are still labelled NOT certified
diagnostics. The cross-check below compares numbers on these four filters and one scene; it is a numerical check,
not a proof of the enclosure construction.
""")

code(r"""
t0_ = time.time()
def abs_partial(ref, deriv, tau, t_max, n_grid=1_400_001):
    # exact int_0^tau |g|, g = h_sp (deriv 0) or h_sp' (deriv 1), via its zero crossings and closed-form antiderivatives
    pf = ref.r / ref.p if deriv == 0 else ref.r          # antiderivative coefficients: of h is sum r/p e^{pt}; of h' is h
    gc = ref.r if deriv == 0 else ref.r * ref.p
    G = lambda x: np.real(np.exp(np.outer(np.atleast_1d(x), ref.p)) @ pf)
    g = lambda x: np.real(np.exp(np.outer(np.atleast_1d(x), ref.p)) @ gc)
    xs = np.linspace(0.0, t_max, n_grid); gv = g(xs)
    idx = np.nonzero(np.sign(gv[1:]) * np.sign(gv[:-1]) < 0)[0]
    roots = [optimize.brentq(lambda x: float(g(x)[0]), xs[i], xs[i + 1], xtol=1e-18) for i in idx]
    s = np.array([0.0] + roots + [t_max]); Gs = G(s)
    cum = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(Gs)))])
    j = np.clip(np.searchsorted(s, tau, side='right') - 1, 0, s.size - 2)
    return cum[j] + np.abs(G(tau) - Gs[j])
def taylor_uc(ref, taus, nterm=40, norms=None):
    # near t0 the modal sums cancel (h_sp ~ t^(n-1)): all-pole filters use the Taylor series of h_sp from the
    # denominator recurrence (h^(m)(0) = 0 for m < n - 1, k for m = n - 1); h_sp and h_sp' keep one sign near 0.
    # norms = (||h_sp||_1, ||h_sp'||_1): the F-8 form (full norms); None: the original U-C form (partial integrals)
    z, p, k = ref.zpk
    a = np.real(np.poly(p)); n = len(p)
    d = np.zeros(nterm); d[n - 1] = float(np.real(k))
    for m in range(n, nterm):
        d[m] = -sum(a[j] * d[m - j] for j in range(1, n + 1))
    c = np.array([d[m] / math.factorial(m) for m in range(nterm)])
    out = []
    for tau in taus:
        h = sum(c[m] * tau ** m for m in range(nterm))
        I0 = abs(sum(c[m] * tau ** (m + 1) / (m + 1) for m in range(nterm)))
        I1 = abs(h - c[0])
        if norms is not None:
            I0, I1 = norms
        out.append(sum(M_[i] * (abs(h) + abs(c[0])) + M_[i] * I1 + Mp_[i] * I0 for i in range(2)))
    return np.array(out)
# s-region constants (section 4.3; stationary targets, kappa = 1, constant aperture: r = 0); A_hat = rho g V_hat = |c_i|
W_FLOOR = TWO_PI * F_MIN * 2.0
OMDOT = TWO_PI * S_RATE * 2.0
M_ = A_HAT / W_FLOOR; Mp_ = A_HAT * OMDOT / W_FLOOR ** 2
res25 = {}
for key in ('B4', 'RC', 'CH4', 'HP100'):
    filt, ref = FILT[key], REF[key]
    if key not in PD:
        PD[key] = IC.propagate(filt, rA, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
        PT[key] = IC.propagate(filt, rA, field='total', output_tolerance_v=EPS_Y)
    yd_, yt_ = PD[key], PT[key]
    rb = IC.residual_bounds(filt, rA)
    Bs = np.asarray(rb.series['s'])
    ys = yt_.output_v - yd_.output_v
    I0 = abs_partial(ref, 0, TAU_A, TAU_A[-1]); I1 = abs_partial(ref, 1, TAU_A, TAU_A[-1])
    T_inf = 60.0 / abs(float(np.max(ref.p.real)))          # exp(-60) tail: negligible against the norms
    N0 = float(abs_partial(ref, 0, np.array([T_inf]), T_inf)[0]); N1 = float(abs_partial(ref, 1, np.array([T_inf]), T_inf)[0])
    h0 = float(ref.h([0.0])[0]); hab = np.abs(ref.h(TAU_A))
    DA = abs(ref.D) * float(np.sum(A_HAT))
    # original Theorem U-C form (partial integrals): kept as the one-sided original scientific check
    vpart = sum(M_[i] * (hab + abs(h0)) + M_[i] * I1 + Mp_[i] * I0 for i in range(2)) + DA
    # F-8 form (researcher decision 2026-11-25): certified full norms in place of the partial integrals
    vref = sum(M_[i] * (hab + abs(h0)) + M_[i] * N1 + Mp_[i] * N0 for i in range(2)) + DA
    near = np.abs(ref.p).max() * TAU_A <= 0.5
    if len(ref.zpk[0]) == 0:
        vpart[near] = taylor_uc(ref, TAU_A[near]) + DA
        vref[near] = taylor_uc(ref, TAU_A[near], norms=(N0, N1)) + DA
    # floating-point allowance: the bound formulas are evaluated in floating point and that error is NOT enclosed
    # (spec section 2); the |h_sp| terms are modal sums with absolute rounding ~ eps K_h; 64x margin
    dfp = 64 * np.finfo(float).eps * 4 * float(np.sum(M_)) * float(np.sum(np.abs(ref.r)))
    low = Bs < (1 - 1e-9) * vref
    res25[key] = dict(Bs=Bs, ys=ys, vref=vref, ident=Bs.tobytes() == np.asarray(yd_.residual_bound_v['s']).tobytes(),
                      Bu0=bool(np.all(np.asarray(rb.series['u']) == 0.0)), qual=rb.qualification,
                      valid=bool(np.all(np.abs(ys) <= Bs + yt_.output_error_bound_v + yd_.output_error_bound_v)),
                      dfp=dfp, nlow=int(low.sum()), maxdef=float(np.max(np.where(low, vref - Bs, 0.0))),
                      oklo=bool(np.all(Bs >= (1 - 1e-9) * vref - dfp)), okhi=bool(np.all(Bs <= (1 + 2e-5) * vref + dfp)),
                      hi=float(np.max(Bs[vref > 1e3 * dfp] / vref[vref > 1e3 * dfp])),
                      lo=float(np.min(Bs[vref > 1e3 * dfp] / vref[vref > 1e3 * dfp])),
                      # original U-C form (partial integrals), one-sided: B_s must not lie below it
                      vpart=vpart, okpart=bool(np.all(Bs >= (1 - 1e-9) * vpart - dfp)),
                      fullpart=float(np.max(vref[vpart > 1e3 * dfp] / vpart[vpart > 1e3 * dfp])),
                      # certification status (flag F-8, researcher decision 2026-11-25): certified full norms only;
                      # the F-PI partial-integral enclosures stay labelled NOT certified diagnostics
                      f8=bool(all(v == IC.ENCLOSURE_BASIS_CERTIFIED for v in rb.enclosure_basis.values())
                              and rb.validity_note == IC.F8_STATUS_NOTE
                              and yd_.enclosure_basis['residual_bound_v'] == IC.ENCLOSURE_BASIS_CERTIFIED
                              and yd_.enclosure_basis['total_deviation_bound_v'] == IC.ENCLOSURE_BASIS_CERTIFIED
                              and IC.ENCLOSURE_STATUS['I0_upper'] == IC.ENCLOSURE_STATUS_F_PI
                              and IC.ENCLOSURE_STATUS['I1_upper'] == IC.ENCLOSURE_STATUS_F_PI
                              and 'NOT certified' in IC.ENCLOSURE_STATUS_F_PI))
fig, ax = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
for a_, key in zip(ax, res25):
    d_ = res25[key]
    a_.semilogy(tA * 1e3, d_['Bs'], color='tab:red', lw=1.2, label='B_s (bound, REST U-C; flag F-8 full norms)')
    a_.semilogy(tA[::50] * 1e3, d_['vref'][::50], 'k.', ms=1.5, label='notebook F-8 cross-check')
    a_.semilogy(tA * 1e3, d_['vpart'], color='0.5', lw=0.8, ls='--', label='original U-C form (partial integrals)')
    a_.semilogy(tA * 1e3, np.abs(d_['ys']) + 1e-12, color='tab:blue', lw=0.5, label='|y_s| = |P(total) - P(difference)|')
    a_.set_title(NAME[key], fontsize=9); a_.set_xlabel('t (ms)'); a_.grid(alpha=0.3, which='both')
ax[0].set_ylabel('V (log)'); ax[0].set_ylim(1e-4, 1e2); ax[0].legend(fontsize=7)
fig.suptitle('F2.5 SYNTHETIC - SC-A; B_s is a bound, not the residual size; REST U-C with the certified full norms '
             '(flag F-8); researcher acceptance of 6.2a pending', fontsize=9)
plt.tight_layout(); plt.show()
print('qualification:', res25['B4']['qual'])
print(f"{'filter':30s} {'max|y_s| V':>11s} {'max B_s V':>10s} {'max|y_s|/max B_s':>17s} {'max_t |y_s|/B_s':>16s} {'B_s/ref min..max':>24s}"
      f" {'#B_s<ref':>9s} {'max deficit V':>14s} {'fp allowance V':>15s}")
for key, d_ in res25.items():
    print(f"{NAME[key]:30s} {np.max(np.abs(d_['ys'])):11.4f} {np.max(d_['Bs']):10.4f} {np.max(np.abs(d_['ys'])) / np.max(d_['Bs']):17.3f} "
          f"{np.max(np.abs(d_['ys']) / d_['Bs']):16.3f} {d_['lo']:.10f}..{d_['hi']:.8f} {d_['nlow']:9d} {d_['maxdef']:14.2e} {d_['dfp']:15.2e}")
print('(ref = the F-8 form; B_s/ref range over instants where the reference exceeds 1e3 x the allowance; #B_s<ref '
      'counts instants with B_s < (1 - 1e-9) ref, reported, not hidden)')
for key, d_ in res25.items():
    print(f"{NAME[key]:30s} max_t F-8 ref / original U-C ref = {d_['fullpart']:.4f}  (over instants where the original "
          "ref exceeds 1e3 x the allowance; >= 1: full norm >= partial integral)")
print(f'cell time {time.time() - t0_:.1f} s')
POC_YS = {'B4': 1.3153, 'RC': 4.6270, 'CH4': 0.9133, 'HP100': 11.6110}
for key, d_ in res25.items():
    chk2(f"F2.5 {NAME[key]}: enclosure_basis marks every residual_bounds series and the REST residual_bound_v / "
         "total_deviation_bound_v certified (flag F-8, section 5.1 sense); F-PI labelled NOT certified diagnostic",
         d_['f8'], 'researcher decision 2026-11-25 (F-8); spec 22.11')
    chk2(f"F2.5 {NAME[key]}: residual_bounds series 's' = REST propagate residual_bound_v['s'] bit for bit; B_u = 0",
         d_['ident'] and d_['Bu0'], 'spec 5.4 entry points; T-55 (a2)')
    chk2(f'F2.5 {NAME[key]}: validity |y_s| <= B_s + the two stated output bounds at every instant', d_['valid'], 'spec 12 F2.5 (8); T-13')
    chk2(f'F2.5 {NAME[key]}: (1 - 1e-9) ref - fp <= B_s <= (1 + 2e-5) ref + fp at every instant, ref = F-8 form, '
         f'fp = {d_["dfp"]:.1e} V (numerical cross-check)', d_['oklo'] and d_['okhi'], 'spec 9.1 criterion; T-13 (F-8)')
    chk2(f'F2.5 {NAME[key]}: B_s >= (1 - 1e-9) ref_partial - fp at every instant, ref_partial = original Theorem U-C '
         'form with partial integrals (original scientific check, one-sided)', d_['okpart'], 'spec 9.1 one-sided; T-13 (preserved)')
    chk2(f'F2.5 {NAME[key]}: max|y_s| reproduces the pre-registered PoC value {POC_YS[key]} V (half a unit of the 4th decimal)',
         abs(np.max(np.abs(d_['ys'])) - POC_YS[key]) <= 5e-5, 'spec 9.3 T-13 (PoC, NUMERICAL-AUTHOR)')
""")

md(r"""
6. **Interpretation.** $B_s$ is a guarantee built from first-order terms (switch-on term, persistent chirp term
   $M\|h_{sp}'\|$, $|D|\hat A$ for a high-pass); the actual sum-region output is smaller and filter-dependent. For the RC
   high-pass the sum term passes almost entirely, and the bound is close to the residual.
7. **Artifacts, assumptions, limits.** First-order persistent term; global frequency floor $\omega_i$ (the slowest sum
   frequency over the whole record). REST from $t_0$ only. Flag **F-8**: the full norms replace the partial
   integrals, so the bound is looser just after $t_0$ (and, for the RC high-pass, whose impulse response has not
   decayed within the record, along the whole record). The cross-check uses $M_i$, $M_i'$ from the closed forms and
   exact norms and partial integrals; it compares values and is not a proof of the module's enclosure construction.
8. **Justified:** validity of the bound on this scene for these filters. **Not justified:** reading $B$ as the
   residual size.
9. **Conceptual question.** Why may a correct simulation be refused because of $B$?
""")

# ------------------------------------------------------------------------------------------------ F2.6
md(r"""
## F2.6 How accurate is the propagation?

1. **Question.** How accurate is the propagation?
2. **Prediction.** The error against oracle A falls by 4 when $\Delta$ halves (second order); the FOH bound lies above
   it (error/bound 0.10–0.48 at $\Delta=10^{-7}$ s with the $K_\mathrm{cell}$ of §4.3; PoC errors 2.329·10⁻⁷ /
   2.061·10⁻⁷ / 2.253·10⁻⁷ / 4.431·10⁻⁸ V against $e_\mathrm{FOH}$ = 5.557·10⁻⁷ / 4.278·10⁻⁷ / 7.008·10⁻⁷ /
   4.278·10⁻⁷ V).
3. **Axes.** $\Delta$ (s, log) vs max error (V, log).
4. **Meaning.** Numerical error of method P.
5. **Comparison.** Measured max error against oracle A, max stated `foh_error_bound_v`, a slope-2 line.

**Scope note on T-12 (b).** The production clause T-12 (b) concerns SC-B and SC-B′ against oracle R (boundary
cells with one-sided hold). It was **revised post hoc** (researcher decision 2026-11-25): the hold-corrected factor
is asserted in $[3,5]$; the raw factor is asserted only on node-aligned boundaries; on offset grids the raw factor
and boundary phase are estimates. The original raw-factor clause failed in 3 of 16 cases (SC-B′ offset grid: RC LPF
1.96, Chebyshev-4 2.77, RC HPF 2.60 in run 1). This figure is restricted to SC-A (one affine segment, no boundary)
where oracle A applies; it says nothing about T-12 (b).
""")

code(r"""
t0_ = time.time()
M_LIST = [1, 2, 4, 8, 16, 32, 64]
RSUB = {1: rA}
for m in M_LIST[1:]:
    RSUB[m] = stage5(SAW_S, ANT_SA, tA[::m])
res26 = {}
for key in ('B4', 'RC', 'CH4', 'HP100'):
    rows = []
    for m in M_LIST:
        r_ = RSUB[m]
        # eps_y = 0.1 V on the coarse grids so that the acceptance inequality does not refuse; it changes neither
        # output_v nor foh_error_bound_v (it sets memory_horizon_s and the acceptance decision only)
        y = PD[key] if m == 1 else IC.propagate(FILT[key], r_, output_tolerance_v=0.1, residual_tolerance_v=math.inf)
        e = np.abs(y.output_v - oracle_A(REF[key], r_.t_s - tA[0], C_A, OM_A))
        rows.append((1e-7 * m, float(e.max()), float(np.max(y.foh_error_bound_v)),
                     bool(np.all(e <= y.output_error_bound_v + y.roundoff_estimate_v))))
    res26[key] = rows
fig, ax = plt.subplots(figsize=(8.5, 5))
colk = {'B4': 'tab:blue', 'RC': 'tab:gray', 'CH4': 'tab:red', 'HP100': 'tab:green'}
for key, rows in res26.items():
    d = np.array([r[0] for r in rows]); e = np.array([r[1] for r in rows]); b = np.array([r[2] for r in rows])
    ax.loglog(d, e, 'o-', color=colk[key], label=f'{NAME[key]}: max |P - oracle A| (measured)')
    ax.loglog(d, b, '--', color=colk[key], lw=0.9, label=f'{NAME[key]}: max foh_error_bound_v (bound)')
d = np.array([r[0] for r in res26['B4']])
ax.loglog(d, res26['B4'][0][1] * (d / d[0]) ** 2, 'k:', lw=1.0, label='slope 2')
ax.set_xlabel('Delta (s)'); ax.set_ylabel('V (log)'); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=6.5)
ax.set_title('F2.6 SYNTHETIC - SC-A only (single segment; oracle A); NOT the T-12 (b) boundary-cell regime')
plt.tight_layout(); plt.show()
POC26 = {'B4': (2.329e-7, 5.557e-7), 'RC': (2.061e-7, 4.278e-7), 'CH4': (2.253e-7, 7.008e-7), 'HP100': (4.431e-8, 4.278e-7)}
for key, rows in res26.items():
    fac = [rows[j + 1][1] / rows[j][1] for j in range(len(rows) - 1)]
    print(f"{NAME[key]:30s} error/bound at 1e-7 s: {rows[0][1] / rows[0][2]:.3f}; errors {[f'{r[1]:.3e}' for r in rows]}")
    print(f"{'':30s} factors per doubling: {np.round(fac, 4).tolist()}")
    chk2(f'F2.6 {NAME[key]}: every factor e(2 Delta)/e(Delta) in [3, 5] (Delta = 1e-7 ... 6.4e-6 s)',
         all(3.0 <= f_ <= 5.0 for f_ in fac), 'spec 12 F2.6 (2); T-09')
    chk2(f'F2.6 {NAME[key]}: |P - oracle A| <= output_error_bound_v + roundoff_estimate_v at every instant and level',
         all(r[3] for r in rows), 'spec 12 F2.6 (8)')
    chk2(f'F2.6 {NAME[key]}: max foh_error_bound_v at 1e-7 s = {POC26[key][1]:.3e} V (pre-registered, 1e-3 relative)',
         abs(rows[0][2] / POC26[key][1] - 1) <= 1e-3, 'spec 9.3 T-06, T-08')
    chk2(f'F2.6 {NAME[key]}: max error at 1e-7 s = PoC {POC26[key][0]:.3e} V (1 % relative)',
         abs(rows[0][1] / POC26[key][0] - 1) <= 1e-2, 'spec 9.3 T-06 (PoC, NUMERICAL-AUTHOR)')
print(f'cell time {time.time() - t0_:.1f} s')
del RSUB
""")

md(r"""
6. **Interpretation.** The bound is conservative (error/bound between about 0.1 and 0.5 with the $K_\mathrm{cell}$ of
   §4.3) and the error is second order: each halving of $\Delta$ divides it by 4.
7. **Artifacts, assumptions, limits.** Oracle A applies to this single-segment scene only. On grids with boundary
   cells the raw error of the one-sided hold does not converge at a uniform rate on offset grids (T-12 (b), revised
   post hoc: the hold-corrected quantity is second order; the raw factor there is only an estimate); the validity of
   the stated bound there is a separate clause (T-12 (a)).
8. **Justified:** second order here. **Not justified:** accuracy on unresolved grids, or a statement about T-12 (b).
9. **Conceptual question.** What would a first-order slope tell you?
""")

# ------------------------------------------------------------------------------------------------ F2.7
md(r"""
## F2.7 Which initial state is honest?

1. **Question.** Which initial state is honest?
2. **Prediction.** RC HPF $\tau=5.31$ s, $T_p=20$ ms: $\kappa_p=\|(I-\Phi)^{-1}\|_2=266.0003$; PERIODIC is **refused** for
   a drifting input (fixture A4-03a, $\cos(2\pi d\,t/T_p+0.3)$, $d=10^{-4}$: $E_x=0.1671378$, $J=4096$,
   $\gamma E_x>\varepsilon_y$) and **accepted** for an exactly periodic one.
3. **Axes.** $t$ (s) vs volts; three starts on the same record.
4. **Meaning.** Output and `initial_state_error_bound_v`.
5. **Comparison.** REST, PERIODIC (and the refusal message of the drifting input), EXPLICIT; closed-form references:
   oracle A from rest (REST; and from a switch-on 2 s earlier for EXPLICIT) and the exact periodic steady state
   (PERIODIC).

EXAMPLE input of the accepted runs: $u(t)=0.5+\cos(2\pi t/T_p)$ V (exactly periodic, declared $\delta_1=0$; declared
`input_sup_v` 1.5 V, Lipschitz $2\pi/T_p$ V/s, curvature $1.0001(2\pi/T_p)^2$ V/s², all ASSUMED statements of the
caller), $\Delta=0.1$ ms, 10 s. EXPLICIT: $x_0$ = `final_state` of a REST run over $[-2\text{ s},0]$ (the EXAMPLE
assumption "switched on 2 s before $t_0$"), no `x0_bound_v`, so no initial-state error is bounded.
""")

code(r"""
t0_ = time.time()
TAU_HP = 5.31; T_P = 0.02
fhp = mod_design('rc', 1, 1.0 / (TWO_PI * TAU_HP), 'highpass'); Rhp = Ref('rc', 1, 1.0 / (TWO_PI * TAU_HP), 'highpass')
# (a) drifting input, fixture A4-03a (spec 7.3): refused
td = 1e-4 * np.arange(401); dd = 1e-4
ud = np.cos(2 * math.pi * dd * td / T_P + 0.3)
try:
    IC.propagate_samples(fhp, td, ud, initial_state='periodic', periodic=(T_P, 2 * abs(math.sin(math.pi * dd)), 'A4-03a drift d=1e-4'),
                         input_sup_v=1.0, input_lipschitz_v_per_s=2 * math.pi * dd / T_P, curvature_v_per_s2=800.0,
                         input_error_bound_v=0.0, output_tolerance_v=EPS_Y)
    drift_exc = None
except ValueError as exc:
    drift_exc = exc
ddet = dict(drift_exc.details) if drift_exc is not None else {}
# (b) exactly periodic EXAMPLE input
OMP = TWO_PI / T_P
uf = lambda t: 0.5 + np.cos(OMP * t)
kw = dict(input_sup_v=1.5, input_lipschitz_v_per_s=OMP, curvature_v_per_s2=1.0001 * OMP ** 2, input_error_bound_v=0.0,
          output_tolerance_v=EPS_Y)
N7 = 100001
t7 = 1e-4 * np.arange(N7)
yP = IC.propagate_samples(fhp, t7, uf(t7), initial_state='periodic', periodic=(T_P, 0.0, 'exactly periodic EXAMPLE input'), **kw)
yR = IC.propagate_samples(fhp, t7, uf(t7), **kw)
tpre = 1e-4 * np.arange(-20000, 1)
ypre = IC.propagate_samples(fhp, tpre, uf(tpre), **kw)
yE = IC.propagate_samples(fhp, t7, uf(t7), initial_state='explicit', x0=np.array(ypre.final_state, dtype=np.float64),
                          provenance='final_state of a REST run over [-2 s, 0] (EXAMPLE: switch-on 2 s before t0)', **kw)
tlong = 1e-4 * np.arange(-20000, N7)
ylong = IC.propagate_samples(fhp, tlong, uf(tlong), **kw)
cP7 = np.array([0.5 + 0j, 1.0 + 0j]); omP7 = np.array([0.0, OMP])
y_ss7 = steady(Rhp, t7, cP7, omP7)                      # exact periodic steady state (H(0) = 0 removes the DC)
y_rest7 = oracle_A(Rhp, t7, cP7, omP7)                  # rest start at t = 0 (closed form)
cS = cP7 * np.exp(1j * omP7 * tpre[0])                  # the same input written from the switch-on at t = -2 s
y_sw7 = oracle_A(Rhp, t7 - tpre[0], cS, omP7)
eP, eR7, eE = np.abs(yP.output_v - y_ss7), np.abs(yR.output_v - y_rest7), np.abs(yE.output_v - y_sw7)
chain = float(np.max(np.abs(yE.output_v - ylong.output_v[20000:])))
kap_cf = 1.0 / (1.0 - math.exp(-T_P / TAU_HP))
per = lambda y: np.asarray(y)[:N7 - 1].reshape(-1, 200).mean(axis=1)    # mean over each period (shows the DC memory)
tper = t7[:N7 - 1].reshape(-1, 200).mean(axis=1)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
for y, lab, c_ in ((yR, 'REST (switch-on at t0)', 'tab:orange'), (yE, 'EXPLICIT (switch-on 2 s before t0, ASSUMED)', 'tab:green'),
                   (yP, 'PERIODIC (eternal periodic input, accepted)', 'tab:blue')):
    ax[0].plot(t7[::7], np.asarray(y.output_v)[::7], color=c_, lw=0.3, alpha=0.35)
    ax[0].plot(tper, per(y.output_v), color=c_, lw=2.0, label=lab + ': mean per period')
ax[0].set_xlabel('t (s)'); ax[0].set_ylabel('V'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7, loc='upper right')
ax[0].set_ylim(-1.3, 1.8)
ax[0].text(0.02, 0.03, 'drifting input (A4-03a, d = 1e-4): PERIODIC ' + ('REFUSED' if drift_exc is not None else 'accepted (!)')
           + f"\nE_x = {ddet.get('E_x', float('nan')):.7f}, kappa_p = {ddet.get('kappa_p', float('nan')):.4f}, J = {ddet.get('J')}",
           transform=ax[0].transAxes, fontsize=7.5, bbox=dict(fc='w', ec='0.6'))
ax[0].set_title('outputs (thin: raw 50 Hz; thick: per-period mean = DC memory)')
ax[1].semilogy(t7, np.asarray(yP.initial_state_error_bound_v) + 1e-18, color='tab:blue', label='PERIODIC initial_state_error_bound_v (bound)')
ax[1].semilogy(t7, np.asarray(yP.output_error_bound_v), color='tab:blue', ls=':', label='PERIODIC output_error_bound_v (bound)')
ax[1].semilogy(t7, eP + 1e-18, color='tab:blue', lw=0.3, alpha=0.5, label='|PERIODIC - exact steady state|')
ax[1].semilogy(t7, np.abs(yR.output_v - y_ss7) + 1e-18, color='tab:orange', lw=0.6, label='|REST - steady state| (start-up memory)')
ax[1].semilogy(t7, np.abs(yE.output_v - y_ss7) + 1e-18, color='tab:green', lw=0.6, label='|EXPLICIT - steady state|')
ax[1].axhline(EPS_Y, color='k', ls='-.', lw=0.8, label='eps_y')
ax[1].set_xlabel('t (s)'); ax[1].set_ylabel('V (log)'); ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=7)
ax[1].set_ylim(1e-9, 2)
fig.suptitle('F2.7 SYNTHETIC - RC high-pass tau = 5.31 s (AC coupling, EXAMPLE), T_p = 20 ms; three starts on one record', fontsize=9)
plt.tight_layout(); plt.show()
print('drifting input refusal:', (str(drift_exc)[:400] if drift_exc is not None else 'NOT refused'))
print('refusal details keys:', sorted(ddet.keys()))
print(f'accepted PERIODIC: kappa_p = {yP.kappa_p:.6f} (closed form {kap_cf:.6f}), max_power_norm = {yP.max_power_norm:.6f}, '
      f'gamma = {yP.gamma:.6f}, E_x = {yP.E_x:.3e}, J = {yP.J}; max output_error_bound_v = {np.max(yP.output_error_bound_v):.3e} V')
print(f'REST: memory_horizon_s = {yR.memory_horizon_s:.4f} s (> record 10 s: warm_up covers the record: {bool(np.all(yR.warm_up))})')
print('EXPLICIT: mode', yE.initial_state_mode, '| provenance:', yE.initial_state_provenance, '| initial_state_bound_v:', yE.initial_state_bound_v)
print(f'max errors vs closed forms: PERIODIC {eP.max():.2e}, REST {eR7.max():.2e}, EXPLICIT {eE.max():.2e} V; chaining identity {chain:.1e} V')
print(f'cell time {time.time() - t0_:.1f} s')
chk2('F2.7 drifting input (A4-03a): PERIODIC refused with the 14-key details mapping and no reason key',
     drift_exc is not None and 'reason' not in ddet and len(ddet) == 14, 'spec 5.6; T-46')
chk2('F2.7 drifting input: E_x = 0.1671378 (pre-registered, 2e-5 relative), J = 4096, gamma E_x > eps_y',
     drift_exc is not None and abs(ddet['E_x'] / 0.1671378 - 1) <= 2e-5 and int(ddet['J']) == 4096
     and ddet['gamma'] * ddet['E_x'] > EPS_Y, 'spec 7.3, T-46')
chk2('F2.7 kappa_p = 1/(1 - exp(-T_p/tau)) (1e-9 relative) = 266.0003 (printed)',
     abs(yP.kappa_p / kap_cf - 1) <= 1e-9 and abs(yP.kappa_p - 266.0003) <= 5e-5, 'spec 3 table; 12 F2.7 (2)')
chk2('F2.7 max_power_norm = 1 and gamma = 1 for the RC HPF (1e-6)', abs(yP.max_power_norm - 1) <= 1e-6 and abs(yP.gamma - 1) <= 1e-6,
     'spec 3 table')
chk2('F2.7 exactly periodic input: PERIODIC accepted; |y - exact steady state| <= output_error_bound_v + roundoff_estimate_v',
     yP.initial_state_mode == 'periodic' and np.all(eP <= yP.output_error_bound_v + yP.roundoff_estimate_v), 'spec 12 F2.7 (2)')
chk2('F2.7 REST: |y - closed-form rest response| <= output_error_bound_v + roundoff_estimate_v; warm_up covers the 10 s record',
     np.all(eR7 <= yR.output_error_bound_v + yR.roundoff_estimate_v) and bool(np.all(yR.warm_up)), 'spec 5.5, 5.6')
chk2('F2.7 EXPLICIT: chaining identity with one REST run from -2 s (<= 1e-9 V, implementation identity) and closed form within its bound',
     chain <= 1e-9 and np.all(eE <= ylong.output_error_bound_v[20000:] + ylong.roundoff_estimate_v[20000:] + 1e-9), 'spec 5.6 EXPLICIT')
chk2('F2.7 EXPLICIT without x0_bound_v: initial_state_error_bound_v = 0, initial_state_bound_v None, validity_note says ASSUMED',
     np.all(np.asarray(yE.initial_state_error_bound_v) == 0.0) and yE.initial_state_bound_v is None and 'ASSUMED' in yE.validity_note,
     'spec 5.6, 6')
""")

md(r"""
6. **Interpretation.** AC coupling remembers for seconds: the REST output carries the decaying DC of the switch-on
   (here $\tau_\mathrm{mem}$ is longer than the whole record), EXPLICIT carries the memory of whatever past the caller
   assumed, and PERIODIC removes it — but a periodic start is a claim about the **whole past**. With $\kappa_p=266$ a
   periodicity defect $\delta_1$ is amplified about $\kappa_p^2$ times, so the slightly drifting input is refused.
7. **Artifacts, assumptions, limits.** Stationary scenes only; the declared input bounds and $\delta_1$ are ASSUMED
   statements of the caller; the EXPLICIT state has no stated error; the PERIODIC bound is loose for an oscillating
   mismatch.
8. **Justified:** the refusal when the bound exceeds $\varepsilon_y$. **Not justified:** assuming periodicity from one
   repetition.
9. **Conceptual question.** What would you need to know about the laboratory to choose a start?
""")

# ------------------------------------------------------------------------------------------------ Part 2 checks
md(r"""
## Check block (Part 2)
""")

code(r"""
for c_ in checks2: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks2), 'checks (Part 2)')
print(f'Part 2 execution time {time.time() - T_PART2:.1f} s')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks2) else 'SOME CHECKS FAILED')
assert all(c_[1] == 'PASS' for c_ in checks2), 'a Part 2 check failed'
""")

md(r"""
## Part 2 summary

| Topic | Status (SYNTHETIC) |
|---|---|
| Method P on Stage 5 records and on caller samples (6.2a) | implemented; Phase B production tests in progress; **researcher acceptance pending** |
| Output bounds (FOH, gap, input, initial state), memory horizon, `warm_up` / `reset_memory` | shown against closed forms and an RK4 oracle on these scenes |
| REST Theorem U-C residual bound $B_s$ | shown; **flag F-8**: built from the certified §5.1 full norms (§5.1 sense: modal object of the stored 6.1 poles, zeros and gain; residue and floating-point error not enclosed); marked in `enclosure_basis`; the F-PI partial-integral enclosures are a NOT certified private diagnostic only |
| Second-order convergence | shown on SC-A only; **T-12 (b) revised post hoc** (researcher decision 2026-11-25): hold-corrected factor asserted, raw factor asserted only on node-aligned boundaries, estimates on offset grids; the original clause failed in 3 of 16 cases (record kept) |
| Initial states REST, EXPLICIT, PERIODIC | shown; `dc_equilibrium` not shown |
| **Not in Part 2** | I/Q propagation, moving targets, triangle and SFCW, HPF·LPF cascade (6.3), noise and SNR (6.4), sampling and ADC, laboratory filter values |

Executed locally (headless); Colab execution of NB-C2 Part 2 has not been run.
""")

# ================================================================================================================
# PARTS 3-5 (wave 2 of the Stage 6 completion, 2026-11-26; appended after the Part 2 summary, no Part 1-2 cell is
# changed). Engine blocks: 6.2b fmcwsim/if_motion.py, 6.3 fmcwsim/if_iq.py, 6.4a fmcwsim/if_noise.py,
# 6.4b fmcwsim/if_noise_paths.py, 6.5 fmcwsim/if_aaf.py (each implemented, independently reviewed and fixed; NOT
# formally accepted). Notebook-side oracles: scipy designs, residues, lsim, freqs_zpk, special.jv, quad, closed forms.
# ================================================================================================================
md(r"""
# NB-C2 Part 3: moving targets, triangle and SFCW, CW respiration and AC coupling, I/Q after filtering (6.2b + 6.3)

**Chain.** Stage 5 mixer output (accepted) → IF chain. 6.2b (`fmcwsim/if_motion.py`) propagates the REAL channel of
moving-target, triangle and SFCW scenes and the CW respiration **equivalent IF-node input** through ONE 6.1 filter
with method P of 6.2a (unchanged); 6.3 (`fmcwsim/if_iq.py`) propagates samples through a multi-section chain
(HPF → gain → LPF → post) and the two branches of a quadrature mixer.

**Questions of Part 3.**
1. How large is the filter's beat-phase bias versus range, and how does it change for a slowly moving target? (F3.1,
   plan experiment F3)
2. What do the up and down beats of a triangle look like after the filter? (F3.2)
3. How fast does each SFCW dwell settle, and what does AC coupling do to it? (F3.3)
4. What does an AC-coupling high-pass do to a respiration-like CW baseband? (F3.4, plan experiment F5)
5. How does a mismatch between the I and Q filters create a frequency-dependent image? (F3.5, plan experiment F6)

**Status (read before the figures).**
* 6.2b and 6.3 are wave-1 increments: implemented, independently reviewed, review findings resolved. They are **NOT
  formally accepted** (only the researcher grants that). Their carried limitations are in
  `build_stage6/6.2b/IMPLEMENTATION_NOTES.md` and `build_stage6/6.3/IMPLEMENTATION_NOTES.md`.
* Scaled teaching scenes (kHz carrier, $c=1000$ m/s, the Part 2 EXAMPLE chain): **not a physical radar**. Every filter
  is an EXAMPLE; the laboratory IF chain is UNKNOWN. Every number is **SYNTHETIC**.
* Every prediction is stated before the computation; every check compares a module result with a notebook-side oracle
  (scipy's own designs, residues, `lsim`, `freqs_zpk`, `special.jv`, closed forms) with the tolerance derived in the cell.
* Executed **locally** (headless); execution in Colab has **not** been run or confirmed.
""")

code(r"""
# ---- Part 3 set-up: scaled scenes, scipy oracles (no fmcwsim code inside the oracles), check list ----
import time
from scipy import special
from scipy import integrate as sint
from fmcwsim import if_cascade as CAS, if_motion as MO, if_iq as IQ, iq as iqm
from fmcwsim import waveform as wf, transmitter as tx, antenna as an, receiver as rx, rx_chain as rc
from fmcwsim import stage3 as s3, stage4 as s4, mixer as mx, mixer_delay as md, mixer_leakage as ml, stage5 as s5
T_PART3 = time.time()
C3 = 1000.0                                      # EDUCATIONALLY SCALED propagation speed (m/s), as in Part 2
TX3 = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
AN3 = an.AntennaConfig(20.0, 0.8)
RX3 = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('LNA', 20.0), rc.RxStage.from_db('cable', -3.0),
                                   rc.RxStage('1:4 transformer', 1.0, r_out_ohm=200.0),
                                   rc.RxStage('phase stage', 1.0, insertion_phase_rad=math.pi / 3)))
ANT3 = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_aperture')
MULT3 = mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5)      # g = 0.5 (ASSUMED, EXAMPLE)
TRX3, TLO3 = 0.25e-3, 0.1e-3                    # receive-path and LO-path delays (EXAMPLE)
F0_3, BW_3, TC_3, TI_3 = 1.0e3, 4.0e3, 10e-3, 2.25e-3     # waveform.example_scaled: f0, B, T_c, T_idle (sawtooth)
S3 = BW_3 / TC_3                                 # chirp slope (Hz/s)
EPS3 = 1.0e-3                                    # output tolerance eps_y (V), as in Part 2
RND = 1.0e-9                                     # stated floating-point allowance, relative to the signal scale

def st5(w, targets, t, iq=None, model='exact'):
    cfg4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TX3, AN3, 0.3, tuple(targets), c=C3, delay_model=model),
                           antenna=ANT3, chain=RX3, noise=None)
    return s5.simulate(s5.Stage5Config(cfg4, MULT3, iq, md.DelayConfig(TRX3, TLO3), ml.LeakageConfig()),
                       np.asarray(t, dtype=np.float64))

class SpRef:
    # notebook oracle for a cascade of analog sections (fam, n, fc, kind, ripple): scipy's own designs, the product
    # transfer function, its residues (h_sp(t) = Re sum r e^{p t}), lsim (first-order hold) and tail bounds
    def __init__(self, *secs):
        z, p, k = [], [], 1.0
        for fam, n, fc, kind, rip in secs:
            wc, bt = TWO_PI * fc, ('low' if kind == 'lowpass' else 'high')
            if fam in ('rc', 'butterworth'):
                zz, pp, kk = signal.butter(n, wc, bt, analog=True, output='zpk')
            elif fam == 'chebyshev1':
                zz, pp, kk = signal.cheby1(n, rip, wc, bt, analog=True, output='zpk')
            else:
                zz, pp, kk = signal.bessel(n, wc, bt, analog=True, output='zpk', norm='mag')
            z += list(zz); p += list(pp); k *= kk
        self.z, self.p, self.k = np.array(z, complex), np.array(p, complex), float(np.real(k))
        self.b, self.a = signal.zpk2tf(self.z, self.p, self.k)
        r, pr, kd = signal.residue(self.b, self.a)
        self.r, self.pr = np.asarray(r, complex), np.asarray(pr, complex)
        kd = np.atleast_1d(kd)
        self.D = float(np.real(kd[0])) if kd.size else 0.0
        self.h1 = float(np.sum(np.abs(self.r) / np.abs(self.pr.real))) * (1 + 1e-6)   # >= ||h_sp||_1
    def H(self, f_hz):
        return signal.freqs_zpk(self.z, self.p, self.k, worN=TWO_PI * np.atleast_1d(np.asarray(f_hz, float)))[1]
    def theta(self, tau):        # >= int_tau^inf |h_sp| (sum |r| e^{sigma tau} / |sigma|), tau >= 0
        tau = np.maximum(np.atleast_1d(np.asarray(tau, float)), 0.0)
        return (np.exp(np.multiply.outer(tau, self.pr.real)) @ (np.abs(self.r) / np.abs(self.pr.real))) * (1 + 1e-6)
    def lsim(self, t, u):        # response from rest at t[0] to the linear interpolation of the samples (uniform t)
        return signal.lsim((self.b, self.a), np.asarray(u, float), np.asarray(t, float) - t[0], interp=True)[1]

def ls_tones(tau, x, om):
    # least squares x ~ sum Re(c_i e^{j w_i tau}); returns c and the per-coefficient pinv row sums (error gain)
    M = np.hstack([np.cos(np.outer(tau, om)), -np.sin(np.outer(tau, om))])
    P = np.linalg.pinv(M)
    s = P @ x
    n = len(om)
    gain = np.abs(P).sum(axis=1)
    return s[:n] + 1j * s[n:], np.hypot(gain[:n], gain[n:])

checks3 = []
def chk3(name, ok, ref):
    checks3.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
print('if_motion label:', MO.LABEL, '| if_iq label:', IQ.LABEL)
print('respiration model label:', MO.RESPIRATION_MODEL)
""")

# ------------------------------------------------------------------------------------------------ F3.1
md(r"""
## F3.1 Beat-phase bias versus range, and for a slowly moving target (plan experiment F3)

1. **Question.** How much does the IF low-pass shift the phase of a beat tone as a function of target range, and how
   does that shift change when the target moves slowly?
2. **Prediction (before execution).** (a) Stationary target, up-ramp of the sawtooth: $f_b=-S D$, $D=2R/c+\tau_{rx}-
   \tau_{lo}$; in steady state the filter keeps the frequency and multiplies the tone by $H(f_b)$, so the phase bias is
   $\Phi(|f_b|)=\arg H(|f_b|)$ (for the real tone), a function of range only through $f_b$. For a linear-phase
   filter $\Phi\approx-2\pi\tau_g(0)|f_b|$ is proportional to range (a constant delay, calibratable); for Butterworth-4
   it bends near $f_c$. Four EXAMPLE targets at 0.6, 1.0, 1.4, 1.8 m give $|f_b|$ = 540, 860, 1180, 1500 Hz.
   (b) Moving target (receding, $v=1$ m/s, triangle): $f_b=\mp S D+f_D$ with $f_D<0$; the extra bias relative to a
   stationary target at the same instantaneous range is $\arg H(f_b)-\arg H(f_{b,\mathrm{range}})\approx-2\pi\tau_g
   (f_{b,\mathrm{range}})f_D$ (D2.5). This bias is evaluated at the **signed** $f_b$ (signed-frequency, complex-envelope
   convention): in that convention it has the same sign on up and down ramps because $f_D$ has the same sign. A single
   real channel observes the tone at $|f_b|$ ($|f_b|=SD-f_D$ on the up ramp, $SD+f_D$ on the down ramp): in the
   real-tone representation $\cos(2\pi|f_b|t+\varphi')$ the extra phase added to $\varphi'$ is $\approx+2\pi\tau_g f_D$
   on the up ramp and $\approx-2\pi\tau_g f_D$ on the down ramp, i.e. its sign flips between the ramps.
3. **Axes, units, plane.** (a) $x$: range $R$ (m); $y$: $\Phi$ (rad) at the filter output re the mixer IF port.
   (b) $x$: segment (up/down, triangle) ; $y$: phase bias (rad).
4. **Meaning.** Phase of a steady-state transfer factor (not a time delay, not a frequency shift).
5. **Comparison.** Curves: 6.1 `response` (continuous phase). Stars: phase of the transfer measured on the 6.2b
   propagation (least-squares tone fit of output vs input, scaled scene). Markers: scipy `freqs_zpk`. (b) the 6.2b
   segment records (exact and linearized bias) vs scipy.
""")

code(r"""
t0_ = time.time()
SAW3 = wf.make_waveform(wf.example_scaled('sawtooth'))
R31 = np.array([0.6, 1.0, 1.4, 1.8])                       # EXAMPLE ranges (m)
D31 = 2 * R31 / C3 + TRX3 - TLO3                            # differential delays (s)
FB31 = S3 * D31                                             # |f_b| (Hz), closed form
# record inside the third up-ramp: generator ramp [24.5, 34.5) ms; the 1.8 m echo is on it from 28.35 ms
t31 = 28.5e-3 + 2.0 ** -19 * np.arange(3140)
r31 = st5(SAW3, [s3.TargetSpec(float(R)) for R in R31], t31)
B31 = F.design('butterworth', 4, 1500.0)
O31 = SpRef(('butterworth', 4, 1500.0, 'lowpass', None))
e31 = MO.propagate_extended(B31, r31, output_tolerance_v=EPS3)
y31 = np.asarray(e31.output_v)
u31 = np.asarray(r31.difference_v)
tau31 = t31 - t31[0]
om31 = TWO_PI * FB31
c_in, _ = ls_tones(tau31, u31, om31)
fit_in = float(np.max(np.abs(u31 - np.real(np.exp(1j * np.outer(tau31, om31)) @ c_in))))
e_in31 = float(np.nanmax(np.asarray(r31.difference_error_bound_v)))
U31 = float(np.sum(np.abs(c_in))) * (1 + 1e-9)
K31 = float(np.sum(np.abs(c_in) * om31 ** 2))               # sup|u''| of a sum of tones
dt31 = float(t31[1] - t31[0])
foh31 = O31.h1 * dt31 ** 2 * K31 / 8.0
H_true = O31.H(FB31)                                        # real tones: H at +|f_b|
yss31 = np.real(np.exp(1j * np.outer(tau31, om31)) @ (H_true * c_in))
tol31 = foh31 + U31 * O31.theta(tau31) + (O31.h1 + abs(O31.D)) * (e_in31 + fit_in) + RND * U31 * (1 + O31.h1)
ok31 = ~np.asarray(e31.masked)
err31 = np.abs(y31 - yss31)
steady = ok31 & (U31 * O31.theta(tau31) <= EPS3)            # notebook-side warm-up (scipy residue tail)
c_out, gain = ls_tones(tau31[steady], y31[steady], om31)
eps_fit = float(np.max(tol31[steady]))
H_meas = c_out / c_in
H_meas_bound = gain * eps_fit / np.abs(c_in)                 # |c_out_hat - H c_in| <= gain eps (pinv row sums)
# continuous-phase curves (6.1 engine) for Butterworth-4 and Bessel-4 at the same f_c
Rg = np.linspace(0.02, 2.4, 400)
fbg = S3 * (2 * Rg / C3 + TRX3 - TLO3)
BE31 = F.design('bessel', 4, 1500.0)
ph_b = F.response(B31, fbg).phase_rad
ph_be = F.response(BE31, fbg).phase_rad
ph_rec = F.response(B31, FB31).phase_rad
ph_meas = ph_rec + np.angle(H_meas / H_true)                 # measured phase on the continuous branch
# moving target: triangle, receding v = 1 m/s at R = 0.8 m, Butterworth-4 750 Hz (record reused in F3.2)
TRI3 = wf.make_waveform(wf.example_scaled('triangle'))
t32 = 3.0 * 2.0 ** -24 + 2.0 ** -17 * np.arange(3000)
R32, V32 = 0.8, 1.0
r32 = st5(TRI3, [s3.TargetSpec(R32, V32)], t32)
B32 = F.design('butterworth', 4, 750.0)
O32 = SpRef(('butterworth', 4, 750.0, 'lowpass', None))
e32 = MO.propagate_extended(B32, r32, output_tolerance_v=0.05)
segs = [p for p in e32.predictions if p.settled]
bias_sp = [float(np.angle(O32.H(p.beat_frequency_hz)[0] / O32.H(p.range_beat_hz)[0])) for p in segs]
hh = 1e-3
tg_sp = []
for p in segs:
    ph2 = np.unwrap(np.angle(O32.H([p.range_beat_hz - hh, p.range_beat_hz + hh])))
    tg_sp.append(-(ph2[1] - ph2[0]) / (2 * hh * TWO_PI))
lin_sp = [-TWO_PI * g * (p.beat_frequency_hz - p.range_beat_hz) for g, p in zip(tg_sp, segs)]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(Rg, ph_b, color='tab:blue', label='Butterworth-4 1.5 kHz: arg H(|f_b(R)|) (6.1)')
ax[0].plot(Rg, ph_be, color='tab:green', label='Bessel-4 1.5 kHz (near-linear phase)')
ax[0].plot(R31, np.unwrap(np.angle(H_true)), 'ko', mfc='none', label='scipy freqs_zpk (Butterworth-4)')
ax[0].plot(R31, ph_meas, 'r*', ms=10, label='measured on the 6.2b propagation (tone fit)')
ax[0].set_xlabel('target range R (m, scaled scene)'); ax[0].set_ylabel('phase bias Phi (rad)'); ax[0].grid(alpha=0.3)
ax[0].legend(fontsize=7); ax[0].set_title('(a) stationary targets, sawtooth up-ramp')
xs = np.arange(len(segs))
ax[1].plot(xs, [p.filter_phase_bias_rad for p in segs], 'bs', ms=8, label='6.2b exact arg H(f_b) - arg H(f_b,range)')
ax[1].plot(xs, [p.filter_phase_bias_linear_rad for p in segs], 'g^', ms=8, label='6.2b linear -2 pi tau_g f_D (estimate)')
ax[1].plot(xs, bias_sp, 'k+', ms=12, label='scipy exact')
ax[1].set_xticks(xs); ax[1].set_xticklabels([f'{p.segment_label}\n f_D={p.doppler_frequency_hz:.2f} Hz' for p in segs])
ax[1].set_ylabel('extra phase bias (rad)'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7)
ax[1].set_title('(b) receding target v = 1 m/s, triangle, Butterworth-4 750 Hz')
fig.suptitle('F3.1 SYNTHETIC - scaled scenes (NOT a physical radar), EXAMPLE filters', fontsize=9)
plt.tight_layout(); plt.show()
print('|f_b| (closed form) =', FB31, 'Hz; input tone fit residual', f'{fit_in:.2e} V')
for i, R in enumerate(R31):
    print(f'R = {R:.1f} m: Phi(|f_b|) = {ph_rec[i]:+.5f} rad (6.1), measured {ph_meas[i]:+.5f} rad, '
          f'|H_meas - H| = {abs(H_meas[i] - H_true[i]):.2e} <= bound {H_meas_bound[i]:.2e}')
for p, b_, l_ in zip(segs, bias_sp, lin_sp):
    print(f'{p.segment_label:4s} f_b = {p.beat_frequency_hz:+9.3f} Hz, f_b,range = {p.range_beat_hz:+9.3f} Hz, f_D = '
          f'{p.doppler_frequency_hz:+.3f} Hz: bias {p.filter_phase_bias_rad:+.6f} (scipy {b_:+.6f}), linear '
          f'{p.filter_phase_bias_linear_rad:+.6f} (scipy {l_:+.6f}) rad; beat check {p.beat_check}')
print(f'cell time {time.time() - t0_:.1f} s')
pr31 = sorted([p for p in e31.predictions if p.settled], key=lambda p: p.target)   # one ramp record per target, in TargetSpec order
chk3('F3.1 sawtooth records: f_b = -S D_i for every target (closed form, 1e-9 f_max)',
     len(pr31) == 4 and all(abs(pr31[i].beat_frequency_hz + FB31[i]) <= 1e-9 * 5e3 for i in range(4)), 'D2.3, E11')
chk3('F3.1 sawtooth records: transfer_h = scipy H(f_b) at the signed f_b (1e-12)',
     all(abs(pr31[i].transfer_h - O31.H(-FB31[i])[0]) <= 1e-12 for i in range(4)), 'E7')
chk3('F3.1 input = four pure tones at the closed-form |f_b| (fit residual <= 1e-9 V)', fit_in <= 1e-9, 'Stage 5')
chk3('F3.1 |P output - scipy steady state| <= FOH + rest transient + input terms (notebook bounds) at every unmasked instant',
     bool(np.all(err31[ok31] <= tol31[ok31])), 'D2.3; oracle: freqs_zpk + residues')
chk3('F3.1 measured transfer (tone fit) = scipy H(|f_b|) within the pinv-propagated bound, 4 targets',
     bool(np.all(np.abs(H_meas - H_true) <= H_meas_bound)) and int(steady.sum()) > 300, 'D2.5 (a)')
chk3('F3.1 the phase bias grows in magnitude with range (stationary, Butterworth-4)', bool(np.all(np.diff(ph_rec) < 0)), 'prediction 2(a)')
chk3('F3.1 triangle: up beats < 0 < down beats, f_D < 0 (receding), beat sign CHECKED against Stage 5',
     all((p.beat_frequency_hz < 0) == (p.segment_label == 'up') and p.doppler_frequency_hz < 0 and p.beat_check == 'CHECKED'
         for p in segs) and len(segs) >= 2, 'E11, E12')
chk3('F3.1 triangle: f_D = f_b - f_b,range and |f_D| <= 2 v f_max / (c + v)',
     all(abs(p.doppler_frequency_hz - (p.beat_frequency_hz - p.range_beat_hz)) <= 1e-9 * 5e3
         and abs(p.doppler_frequency_hz) <= 2 * V32 * 5e3 / (C3 + V32) for p in segs), 'E11')
chk3('F3.1 triangle: exact bias = scipy arg H(f_b)/H(f_b,range) (1e-9 rad)',
     all(abs(p.filter_phase_bias_rad - b_) <= 1e-9 for p, b_ in zip(segs, bias_sp)), 'D2.5 (E15)')
chk3('F3.1 triangle: linear bias = -2 pi tau_g f_D with tau_g from a scipy phase difference (1e-5 relative)',
     all(abs(p.filter_phase_bias_linear_rad - l_) <= 1e-5 * abs(l_) for p, l_ in zip(segs, lin_sp)), 'D2.5 (E15)')
chk3('F3.1 triangle: the bias evaluated at the SIGNED f_b has the sign of -f_D on up and down ramps (tau_g > 0; the '
     'real-channel tone at |f_b| sees the opposite sign on the up ramp)',
     all(p.filter_phase_bias_rad * p.doppler_frequency_hz < 0 for p in segs), 'prediction 2(b)')
bias_real = [float(np.angle(O32.H(abs(p.beat_frequency_hz))[0] / O32.H(abs(p.range_beat_hz))[0])) for p in segs]
print('real-tone representation at |f_b| (scipy): extra phase per segment',
      [(p.segment_label, f'{b_:+.4f} rad') for p, b_ in zip(segs, bias_real)])
chk3('F3.1 triangle: in the real-tone representation at |f_b| the extra phase arg H(|f_b|) - arg H(|f_b,range|) (scipy) '
     'has the sign of +f_D on the up ramp and of -f_D on the down ramp',
     len(segs) >= 2 and all(b_ != 0.0 and ((b_ * p.doppler_frequency_hz > 0) == (p.segment_label == 'up'))
                            for p, b_ in zip(segs, bias_real)), 'prediction 2(b); real channel (RFE-07)')
""")

md(r"""
6. **Interpretation.** For a stationary target the filter adds a phase that depends on range through $f_b$ alone; the
   Bessel curve is almost a straight line (a pure delay, which a calibration can remove as a range offset), while
   Butterworth-4 bends towards $-\pi$ at $f_c$. For a moving target the Doppler shift moves $f_b$ away from the
   "range-only" beat, and the filter adds $\approx-2\pi\tau_g f_D$: tens of mrad here, same sign on up and down ramps
   in the signed-frequency convention (for the real-channel tone at $|f_b|$ the sign flips between the ramps, 2(b)).
7. **Artifacts, assumptions, limits.** Scaled scene with $v/c=10^{-3}$ (far larger than a physical
   respiration-like motion); steady state only (warm-up excluded); ideal 6.1 filter; the measured phase comes from a
   least-squares fit whose error is propagated from the pointwise bound (pinv row sums), not estimated.
8. **Justified:** the bias is a deterministic function of $f_b$ and of the filter; a frequency estimate is not biased
   by the filter (only the phase and amplitude). **Not justified:** any bias value for the laboratory radar (filter
   UNKNOWN), and any claim about a breathing target (this is a constant-velocity scaled target).
9. **Conceptual question.** If you calibrate the phase bias with a corner reflector at 1.0 m, what residual remains
   for a target at 1.8 m with Butterworth-4, and why is it smaller with Bessel-4?
""")

# ------------------------------------------------------------------------------------------------ F3.2
md(r"""
## F3.2 Triangle up and down beats after the filter

1. **Question.** What does the low-pass do to the up- and down-ramp beats of a triangle FMCW scene with a moving target?
2. **Prediction.** Up ramp $f_{b,\mathrm{up}}=-SD+f_D<0$, down ramp $f_{b,\mathrm{down}}=+SD+f_D>0$; with $f_D<0$
   (receding) $|f_{b,\mathrm{up}}|>|f_{b,\mathrm{down}}|$, so the low-pass (Butterworth-4, 750 Hz, EXAMPLE) attenuates the
   up beat a little more than the down beat: the up/down amplitude ratio is changed by the filter. Around the apex
   the beat sweeps through zero (in-band transition, no transition beat near $B$ for a triangle).
3. **Axes, units, plane.** $t$ (ms, mixer time) vs V; input plane: mixer IF port (`difference_v`); output plane:
   filter output (open-circuit voltage).
4. **Meaning.** Instantaneous voltages.
5. **Comparison.** Method P (6.2b → 6.2a) vs scipy `lsim` (first-order hold on scipy's own $(b,a)$) at every
   instant; lower panel: the difference against the notebook tolerance $B_P+\|h\|_1(\Delta^2K_t/8+e_\mathrm{in})$
   (both methods are compared with the true continuous response: $B_P$ is the certified bound of method P, the
   second term bounds the `lsim` interpolation error with $K_t\ge\sup|u''|$ derived in the cell).
""")

code(r"""
t0_ = time.time()
u32 = np.asarray(r32.difference_v)
y32 = np.asarray(e32.output_v)
yl32 = O32.lsim(t32, u32)
env32 = np.abs(np.asarray(r32.signal.targets.target_difference_envelope_v)[0])
e_in32 = float(np.nanmax(np.asarray(r32.difference_error_bound_v)))
kap = (C3 - V32) / (C3 + V32)
Rmin, Rmax = R32 - 0.05, R32 + 0.05                         # range over the 23 ms record (v = 1 m/s), generous
Dmax = 2 * Rmax / (C3 - V32) + TRX3                         # >= |tau_e - tau_lo|
fmax = F0_3 + BW_3
wb = TWO_PI * (S3 * Dmax + abs(1 - kap) * fmax)             # >= |omega_b|
a_max = float(np.max(env32)) + e_in32
ra, raa = 2 * V32 / Rmin, 6 * V32 ** 2 / Rmin ** 2          # |a'|/a, |a''|/a for an amplitude ~ 1/R^2
K_t = a_max * (wb ** 2 + TWO_PI * S3 * (1 + kap ** 2) + 2 * ra * wb + raa)   # >= sup|u''| (phase C^1 at the apex)
dt32 = float(t32[1] - t32[0])
ok32 = ~np.asarray(e32.masked)
tol32 = (np.asarray(e32.filtered.output_error_bound_v) + O32.h1 * (dt32 ** 2 * K_t / 8 + e_in32)
         + RND * a_max * (1 + O32.h1))
d32 = np.abs(y32 - yl32)
fb5 = np.asarray(r32.signal.targets.beat_frequency_hz)[0]
fig, ax = plt.subplots(2, 1, figsize=(13, 6.6), sharex=True)
ms_ = 1e3
ax[0].plot(t32 * ms_, u32, color='0.7', lw=0.6, label='input difference_v (mixer IF port)')
ax[0].plot(t32 * ms_, y32, color='tab:blue', lw=0.9, label='method P (6.2b)')
ax[0].plot(t32[::25] * ms_, yl32[::25], 'k.', ms=3, label='scipy lsim (oracle)')
for p in e32.predictions:
    ax[0].axvspan(p.window_start_s * ms_, p.window_end_s * ms_, color=('tab:orange' if p.segment_label == 'up' else 'tab:green'),
                  alpha=0.08)
    ax[0].text(p.window_midpoint_s * ms_, 1.05 * float(np.max(np.abs(u32))), f'{p.segment_label}: f_b={p.beat_frequency_hz:+.0f} Hz\n|H|={p.amplitude_factor:.3f}',
               ha='center', fontsize=7)
ax[0].set_ylabel('V'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7, loc='lower left')
ax[0].set_title('triangle, receding target R = 0.8 m, v = 1 m/s; Butterworth-4 750 Hz (EXAMPLE); shaded = segment steady windows')
ax[1].semilogy(t32 * ms_, d32 + 1e-16, color='tab:red', lw=0.7, label='|P - lsim|')
ax[1].semilogy(t32 * ms_, tol32, color='k', lw=0.8, ls='--', label='notebook tolerance B_P + ||h||_1 (dt^2 K_t / 8 + e_in)')
ax[1].set_xlabel('t (ms, mixer time)'); ax[1].set_ylabel('V (log)'); ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=7)
fig.suptitle('F3.2 SYNTHETIC - scaled triangle scene (NOT a physical radar); REST start', fontsize=9)
plt.tight_layout(); plt.show()
ups = [p for p in segs if p.segment_label == 'up']; downs = [p for p in segs if p.segment_label == 'down']
print(f'K_t = {K_t:.3e} V/s^2, ||h||_1 <= {O32.h1:.4f}, max|P - lsim| = {np.max(d32[ok32]):.3e} V, max tolerance {np.max(tol32):.3e} V')
for p in segs:
    k = int(np.argmin(np.abs(t32 - p.window_midpoint_s)))
    print(f'{p.segment_label:4s}: f_b = {p.beat_frequency_hz:+.3f} Hz (Stage 5 at the nearest instant {fb5[k]:+.3f} Hz), '
          f'|H(f_b)| = {p.amplitude_factor:.6f} (scipy {abs(O32.H(p.beat_frequency_hz)[0]):.6f}), quasi-static bound {p.quasi_static_bound_v:.3e} V')
print(f'cell time {time.time() - t0_:.1f} s')
chk3('F3.2 |method P - scipy lsim| <= B_P + ||h||_1 (dt^2 K_t/8 + e_in) + roundoff at every unmasked instant',
     bool(np.all(d32[ok32] <= tol32[ok32])) and int(ok32.sum()) == t32.size, '6.2a bound; D2.3')
chk3('F3.2 record beat = Stage 5 beat_frequency_hz at the nearest instant (within |f_b\'| |dt| + 1e-9 f_max)',
     all(abs(p.beat_frequency_hz - fb5[int(np.argmin(np.abs(t32 - p.window_midpoint_s)))])
         <= abs(p.beat_rate_hz_per_s) * float(np.min(np.abs(t32 - p.window_midpoint_s))) + 1e-9 * fmax for p in segs), 'E11')
chk3('F3.2 amplitude_factor = |scipy H(f_b)| (1e-12) for every settled segment',
     all(abs(p.amplitude_factor - abs(O32.H(p.beat_frequency_hz)[0])) <= 1e-12 for p in segs), 'E7')
chk3('F3.2 |f_b,up| > |f_b,down| and |H(f_b,up)| < |H(f_b,down)| (receding target, low-pass)',
     len(ups) >= 1 and len(downs) >= 1 and abs(ups[0].beat_frequency_hz) > abs(downs[0].beat_frequency_hz)
     and ups[0].amplitude_factor < downs[0].amplitude_factor, 'prediction 2')
chk3('F3.2 beat rate within a segment = (kappa^2 - 1) s (closed form, 1e-9 S)',
     all(abs(p.beat_rate_hz_per_s - (kap ** 2 - 1) * (S3 if p.segment_label == 'up' else -S3)) <= 1e-9 * S3 for p in segs), 'E12')
# steady window re-checked against Stage 5 (independent of 6.2b): inside [window_start, window_end) the LO and the echo
# must come from the SAME segment, so the Stage 5 beat is one linear chirp f_b + f_b' (t - t_mid) at every record instant
win_dev = []
for p in e32.predictions:
    kw = np.flatnonzero((t32 >= p.window_start_s) & (t32 < p.window_end_s) & np.isfinite(fb5))
    if kw.size:
        win_dev.append(float(np.max(np.abs(fb5[kw] - p.beat_frequency_hz - p.beat_rate_hz_per_s * (t32[kw] - p.window_midpoint_s)))))
print(f'steady windows: max |Stage 5 beat - linear chirp| inside each window = {np.round(win_dev, 12)} Hz')
chk3('F3.2 steady windows: the Stage 5 beat is ONE linear chirp f_b + f_b\' (t - t_mid) at every record instant inside every window (1e-9 f_max)',
     len(win_dev) >= 2 and max(win_dev) <= 1e-9 * fmax, 'E11, E12; window = max(b + tau_lo, E(b))')
""")

md(r"""
6. **Interpretation.** The filter does not change the beat frequencies; it scales and delays them, and because
   $|f_{b,\mathrm{up}}|\neq|f_{b,\mathrm{down}}|$ for a moving target it scales them **differently**. A triangle
   estimator that uses the up/down amplitude or phase must account for $H(f_b)$ at both beats. Near each apex the
   beat sweeps through 0 Hz in band, so there is no out-of-band transition beat for a triangle (unlike the sawtooth
   reset, F2.3).
7. **Artifacts, assumptions, limits.** Constant radial velocity (Stage 3); the quasi-static per-segment prediction
   ignores the slow beat drift except through its stated bound; scaled scene; REST start (warm-up at the record start).
8. **Justified:** method P agrees with an independent `lsim` within the stated bounds at every instant. **Not
   justified:** a Doppler or velocity estimate (Stage 8), any laboratory statement.
9. **Conceptual question.** Which combination of the up and down beats cancels the range term, and what does the
   filter do to it?
""")

# ------------------------------------------------------------------------------------------------ F3.3
md(r"""
## F3.3 SFCW dwell settling, DC-coupled versus AC-coupled IF

1. **Question.** How quickly does the filtered IF settle after each frequency step of a stepped-frequency (SFCW)
   waveform, and what does a high-pass (AC coupling) do to the per-dwell value?
2. **Prediction.** For a stationary target each dwell carries a constant IF level $\ell_j$ (a DC value that changes
   from step to step). A low-pass passes it with $H(0)=1$ after a settling time of order a few $1/f_c$
   (Butterworth-4, 2 kHz: $\approx$ 2 ms by the 6.2b criterion $2U\bar\Theta(\tau)\le$ tolerance, much shorter than the
   25 ms dwell). A high-pass has $H(0)=0$: the settled per-dwell value is **zero** — AC coupling erases the SFCW
   measurement.
3. **Axes, units, plane.** $t$ (ms) vs V; input plane: mixer IF port; output: filter output.
4. **Meaning.** Instantaneous voltages; diamonds = predicted settled value $H(0)\ell_j$ at the 6.2b level instant.
5. **Comparison.** 6.2b dwell records vs notebook values $H(0)\ell_j$ (scipy $H(0)$) with the notebook settling
   allowance $4A\Theta(t-w_0)+(\|h\|_1+|D|+|H(0)|)e_\mathrm{in}$; the settling claim re-checked with an accurately
   integrated kernel tail (scipy quad).
""")

code(r"""
t0_ = time.time()
TST = 25e-3
t33 = 3.0 * 2.0 ** -24 + 2.0 ** -14 * np.arange(1700)
r33 = st5(wf.example_sfcw_scaled(T_step=TST), [s3.TargetSpec(0.3)], t33)
u33 = np.asarray(r33.difference_v)
A33 = float(np.max(np.abs(np.asarray(r33.signal.targets.target_difference_envelope_v)[0]))) * (1 + 1e-9)
e_in33 = float(np.nanmax(np.asarray(r33.difference_error_bound_v)))
tau_e33 = TRX3 + 2 * 0.3 / C3
res33 = {}
for kind in ('lowpass', 'highpass'):
    res33[kind] = (MO.propagate_extended(F.design('butterworth', 4, 2000.0, kind), r33, output_tolerance_v=0.01),
                   SpRef(('butterworth', 4, 2000.0, kind, None)))

def tail_true(o, tau):
    # int_tau^inf |h_sp(s)| ds by adaptive quadrature of the scipy residue form (accurate, not a bound formula)
    h = lambda s: abs(float(np.real(np.sum(o.r * np.exp(o.pr * s)))))
    T = 60.0 / float(np.min(np.abs(o.pr.real)))
    return sint.quad(h, tau, tau + T, limit=400)[0]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(t33 * 1e3, u33, color='0.6', lw=1.0, label='input difference_v (per-dwell level)')
rows33 = []
for kind, col in (('lowpass', 'tab:blue'), ('highpass', 'tab:red')):
    res, o = res33[kind]
    y = np.asarray(res.output_v)
    ax[0].plot(t33 * 1e3, y, color=col, lw=0.9, label=f'Butterworth-4 2 kHz {kind} (6.2b)')
    H0 = float(np.real(o.H(0.0)[0]))
    for d in res.dwells:
        if not d.settled:
            continue
        j = d.dwell_index
        w0, w1 = j * TST + tau_e33, (j + 1) * TST + TLO3
        k = int(np.flatnonzero(t33 == d.level_instant_s)[0])
        allow = (4 * A33 * float(o.theta(t33[k] - w0)[0]) + (o.h1 + abs(o.D) + abs(H0)) * e_in33
                 + RND * A33 * (1 + o.h1 + abs(o.D)))
        rows33.append((kind, j, d.step_frequency_hz, u33[k], H0 * u33[k], float(y[k]), allow,
                       abs(d.window_start_s - max(w0, t33[0])) <= 1e-12 and abs(d.window_end_s - min(w1, t33[-1])) <= 1e-12,
                       abs(d.predicted_output_v - H0 * u33[k]) <= 1e-12 * abs(u33[k]) + 1e-15))
        ax[0].plot(t33[k] * 1e3, H0 * u33[k], 'D', color=col, mfc='none', ms=7)
ax[0].set_xlabel('t (ms)'); ax[0].set_ylabel('V'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
ax[0].set_title('SFCW (f0 = 1 kHz, df = 500 Hz, T_step = 25 ms), target 0.3 m; diamonds = H(0) x level')
resL, oL = res33['lowpass']
j1 = 1
sel = (t33 >= j1 * TST) & (t33 <= j1 * TST + 6e-3)
ax[1].plot((t33[sel] - j1 * TST) * 1e3, u33[sel], color='0.6', label='input')
ax[1].plot((t33[sel] - j1 * TST) * 1e3, np.asarray(resL.output_v)[sel], color='tab:blue', label='low-pass output')
ax[1].axvline((tau_e33 + resL.settling_time_s) * 1e3, color='k', ls='--', lw=0.8, label='window start + settling_time_s (6.2b)')
ax[1].set_xlabel('t - j T_step (ms), dwell j = 1'); ax[1].set_ylabel('V'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7)
ax[1].set_title('zoom: one frequency step')
fig.suptitle('F3.3 SYNTHETIC - scaled SFCW scene (NOT a physical radar); EXAMPLE filters', fontsize=9)
plt.tight_layout(); plt.show()
st_true = {k: 2 * res33[k][0].derived_inputs['U_in_v'] * tail_true(res33[k][1], res33[k][0].settling_time_s) for k in res33}
print(f"settling_time_s = {resL.settling_time_s * 1e3:.4f} ms (T_step = {TST * 1e3:.0f} ms), settling tolerance {resL.settling_tolerance_v} V; "
      f"2 U int_t^inf|h| (scipy quad) = {st_true['lowpass']:.3e} V")
for r_ in rows33:
    print(f'{r_[0]:8s} dwell {r_[1]} ({r_[2]:.0f} Hz): level {r_[3]:+9.4f} V, H(0) level {r_[4]:+9.4f} V, output {r_[5]:+9.4f} V, '
          f'|diff| {abs(r_[5] - r_[4]):.2e} <= {r_[6]:.2e}')
print(f'cell time {time.time() - t0_:.1f} s')
chk3('F3.3 settling_short and settling_time_s <= 0.1 T_step (both filters)',
     all(res33[k][0].settling_short and res33[k][0].settling_time_s <= 0.1 * TST for k in res33), 'E18, R6.0-16')
chk3('F3.3 settling claim re-checked: 2 U int_{t_s}^inf |h| (scipy quad) <= settling tolerance',
     all(st_true[k] <= res33[k][0].settling_tolerance_v * (1 + 1e-6) for k in res33), 'E18')
chk3('F3.3 dwell windows [j T + tau_e, (j+1) T + tau_lo) re-derived; predicted value = scipy H(0) x level',
     len(rows33) >= 6 and all(r_[7] and r_[8] for r_ in rows33), 'E18')
chk3('F3.3 |output - H(0) level| <= 4 A Theta(t - w0) + (||h||_1 + |D| + |H(0)|) e_in at every settled dwell',
     all(abs(r_[5] - r_[4]) <= r_[6] for r_ in rows33), 'test (d) of 6.2b, notebook-side')
chk3('F3.3 high-pass (AC coupling): settled dwell output ~ 0 (|y| <= allowance) although the levels differ by > 10 V',
     all(abs(r_[5]) <= r_[6] for r_ in rows33 if r_[0] == 'highpass')
     and np.ptp([r_[3] for r_ in rows33 if r_[0] == 'highpass']) > 10.0, 'prediction 2')
""")

md(r"""
6. **Interpretation.** Each SFCW dwell is a DC measurement of the target's complex response at one frequency. A
   DC-coupled low-pass reproduces it after a short settling (here ≈ 2 ms of a 25 ms dwell; the first samples of each
   dwell must be discarded); an AC-coupled IF returns zero in every settled dwell: the information is lost, not delayed.
7. **Artifacts, assumptions, limits.** Stationary target (a moving SFCW target gives Doppler tones per dwell, recorded by
   6.2b but not shown); the transition intervals at the steps are zero-filled and gap-bounded, not resolved (R6.0-27).
8. **Justified:** the settling time is a bound-based criterion (residue tail, conservative); the per-dwell values match
   $H(0)\ell_j$ within the stated allowance. **Not justified:** a choice of dwell time for the laboratory radar (whether
   it can step its frequency at all is UNKNOWN), any range profile (Stage 8).
9. **Conceptual question.** Why does a CW Doppler radar tolerate AC coupling while an SFCW radar measuring a static
   scene does not?
""")

# ------------------------------------------------------------------------------------------------ F3.4
md(r"""
## F3.4 CW respiration-like baseband: LPF only versus LPF + AC-coupling HPF (plan experiment F5)

**Label: "equivalent IF-node input, not an end-to-end respiration simulation"** (researcher decision R6.1A-06 (a)):
the input below is a phase-modulated CW baseband written directly at the IF node, $u(t)=d+A\cos(\phi_0+\beta\sin
\omega_r t)$, $\beta=4\pi x_r/\lambda$. Stage 3 has no breathing target; no antenna, clutter or amplitude modulation.

1. **Question.** How does an AC-coupling high-pass (EXAMPLE RC, $f_c$ = 0.3 Hz) distort a respiration-like baseband
   that a low-pass alone (EXAMPLE Butterworth-4, 2 Hz) passes almost unchanged?
2. **Prediction.** Jacobi–Anger: the input is a sum of harmonics $n f_r$ ($f_r$ = 0.25 Hz) with weights $J_n(\beta)$
   ($\beta$ = 0.503 rad for $x_r$ = 5 mm, $\lambda$ = 0.125 m, EXAMPLE). LPF only: $|H(nf_r)|\approx1$ for $n\le4$. With
   the RC high-pass: the DC line is removed ($H(0)=0$) and harmonic $n$ is scaled by $x/\sqrt{1+x^2}$, $x=nf_r/f_c$
   (0.640 at $n=1$, 0.857 at $n=2$) and phase-advanced by $\arctan(1/x)$: the waveform is distorted, not just shifted.
   The DC block itself: step response $e^{-t/\tau}$, $\tau=1/(2\pi f_c)$ = 0.531 s, 10 % at $2.303\tau$, 1 % at $4.605\tau$.
3. **Axes, units, plane.** (a) $t$ (s) vs V at the IF node / chain output (after warm-up); (b) harmonic index vs
   amplitude (V); (c) $t/\tau$ vs step response.
4. **Meaning.** Instantaneous voltage (a), magnitude of the harmonic phasors (b), unit-step response (c).
5. **Comparison.** Engine: LPF only by 6.2b `filter_equivalent_input` (method P); LPF + HPF by 6.3 `propagate_chain`;
   per-harmonic prediction by 6.2b `cw_harmonic_prediction`. Oracles: `scipy.special.jv` + `freqs_zpk` steady state,
   residue tail bounds, the RC closed form.
""")

code(r"""
t0_ = time.time()
t34 = np.arange(2560) * 2.0 ** -6                          # 40 s at 64 Hz (exact binary grid)
P34 = dict(amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.005, rate_hz=0.25, phase0_rad=0.6, dc_v=0.1)  # EXAMPLE
inp34 = MO.respiration_if_input(t34, **P34)
LP34 = F.design('butterworth', 4, 2.0)
HP34 = F.design('rc', 1, 0.3, kind='highpass')
CH34 = CAS.IFChain(hpf=HP34, lpf=LP34, name='AC-coupled')
eq34 = MO.filter_equivalent_input(LP34, inp34, output_tolerance_v=EPS3)          # 6.2b, LPF only
co34 = IQ.propagate_chain(CH34, t34, inp34.u_v, input_sup_v=inp34.sup_bound_v,    # 6.3, HPF -> LPF
                          input_lipschitz_v_per_s=inp34.lipschitz_bound_v_per_s,
                          curvature_v_per_s2=inp34.curvature_bound_v_per_s2, output_tolerance_v=EPS3)
pL = MO.cw_harmonic_prediction(LP34, inp34)
pC = MO.cw_harmonic_prediction(CH34, inp34)
# ---- notebook oracle J: two-sided Jacobi-Anger coefficients with scipy.special.jv, steady state with freqs_zpk
A_, ph0, dc_, fr = P34['amplitude_v'], P34['phase0_rad'], P34['dc_v'], P34['rate_hz']
beta = 4 * math.pi * P34['displacement_m'] / P34['wavelength_m']
NJ = 40
nn = np.arange(-NJ, NJ + 1)
an_ = (0.5 * A_ * special.jv(nn, beta) * (np.exp(1j * ph0) + (-1.0) ** nn * np.exp(-1j * ph0))).astype(complex)
an_[NJ] += dc_
OL = SpRef(('butterworth', 4, 2.0, 'lowpass', None))
OC = SpRef(('rc', 1, 0.3, 'highpass', None), ('butterworth', 4, 2.0, 'lowpass', None))
E34 = np.exp(1j * np.multiply.outer(t34, nn * TWO_PI * fr))
yssL = np.real(E34 @ (OL.H(nn * fr) * an_))
yssC = np.real(E34 @ (OC.H(nn * fr) * an_))
xb = beta / 2
trunc = 2 * abs(A_) * sum(xb ** m / math.factorial(m) for m in range(NJ + 1, NJ + 60)) * 1.01
U34 = abs(dc_) + abs(A_)
K34 = abs(A_) * beta * (TWO_PI * fr) ** 2 * (beta + 1)       # sup|u''| (derived by differentiation)
dt34 = float(t34[1] - t34[0])
rows = []
for nm, out, o, yss in (('LPF only (6.2b)', eq34.filtered, OL, yssL), ('LPF + HPF (6.3)', co34, OC, yssC)):
    y = np.asarray(out.output_v)
    tr = U34 * o.theta(t34 - t34[0])
    sel = (~np.asarray(out.masked)) & (tr <= EPS3)
    tol = o.h1 * dt34 ** 2 * K34 / 8 + tr + (o.h1 + abs(o.D)) * trunc + RND * U34 * (1 + o.h1)
    rows.append((nm, y, sel, float(np.max(np.abs(y - yss)[sel])), bool(np.all(np.abs(y - yss)[sel] <= tol[sel])), int(sel.sum())))
# ---- DC block (6.3): unit step of the RC high-pass and of the AC-coupled chain
tauHP = 1 / (TWO_PI * 0.3)
ts = np.linspace(0, 8 * tauHP, 801)
stepHP = IQ.chain_step_response(CAS.IFChain(hpf=HP34), ts)
stepC = IQ.chain_step_response(CH34, ts)
_, stepC_sp = signal.step((OC.b, OC.a), T=ts)
fs34 = IQ.first_order_settling(0.3)
ss34 = IQ.step_settling(CAS.IFChain(hpf=HP34))

fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
sh = t34 >= 20.0
ax[0].plot(t34[sh], inp34.u_v[sh], color='0.6', label='equivalent IF-node input u(t)')
ax[0].plot(t34[sh], rows[0][1][sh], color='tab:blue', label='LPF only (6.2b method P)')
ax[0].plot(t34[sh], rows[1][1][sh], color='tab:red', label='LPF + RC HPF 0.3 Hz (6.3)')
ax[0].plot(t34[sh][::8], yssL[sh][::8], 'k.', ms=3, label='oracle J (jv + freqs_zpk)')
ax[0].plot(t34[sh][::8], yssC[sh][::8], 'k.', ms=3)
ax[0].set_xlabel('t (s)'); ax[0].set_ylabel('V'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
ax[0].set_title('(a) after warm-up (t >= 20 s)')
nh = np.arange(0, 7)
ax[1].bar(nh - 0.25, np.abs(pL.input_coefficients_v[:7]) * np.where(nh == 0, 1, 2), 0.25, color='0.6', label='input |c_n|')
ax[1].bar(nh, np.abs(pL.output_coefficients_v[:7]) * np.where(nh == 0, 1, 2), 0.25, color='tab:blue', label='LPF only')
ax[1].bar(nh + 0.25, np.abs(pC.output_coefficients_v[:7]) * np.where(nh == 0, 1, 2), 0.25, color='tab:red', label='LPF + HPF')
xr_ = nh * fr / 0.3
ax[1].plot(nh + 0.25, np.abs(pL.input_coefficients_v[:7]) * np.where(nh == 0, 1, 2) * xr_ / np.sqrt(1 + xr_ ** 2) * np.abs(OL.H(nh * fr)),
           'k+', ms=10, label='RC closed form x/sqrt(1+x^2) |H_LP|')
ax[1].set_yscale('log'); ax[1].set_ylim(1e-6, 2); ax[1].set_xlabel('harmonic n (f = n f_r)'); ax[1].set_ylabel('V (peak of the real line)')
ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=7); ax[1].set_title('(b) per-harmonic prediction (6.2b)')
ax[2].plot(ts / tauHP, stepHP, color='tab:red', label='RC HPF step (6.3)')
ax[2].plot(ts[::20] / tauHP, np.exp(-ts[::20] / tauHP), 'ko', mfc='none', ms=4, label='e^{-t/tau}')
ax[2].plot(ts / tauHP, stepC, color='tab:purple', label='LPF + HPF chain step (6.3)')
ax[2].plot(ts[::20] / tauHP, stepC_sp[::20], 'k+', ms=6, label='scipy step (oracle)')
for lev, key in ((0.1, 't_0.1'), (0.01, 't_0.01')):
    ax[2].axvline(ss34[key] / tauHP, color='0.4', ls=':', lw=0.8)
    ax[2].axhline(lev, color='0.8', lw=0.6)
ax[2].set_xlabel('t / tau (tau = 1/(2 pi f_c))'); ax[2].set_ylabel('unit-step response'); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=7)
ax[2].set_title('(c) DC block: 10 % and 1 % settling (dotted)')
fig.suptitle('F3.4 SYNTHETIC - equivalent IF-node input, not an end-to-end respiration simulation; EXAMPLE filters', fontsize=9)
plt.tight_layout(); plt.show()
print(f'beta = {inp34.beta_rad:.6f} rad (4 pi x_r / lambda = {beta:.6f}); harmonics used by 6.2b: n_max = {pL.n_max}')
print('amplitude factors |H(n f_r)| LPF only:', np.round(pL.amplitude_factor[:5], 4), '| LPF + HPF:', np.round(pC.amplitude_factor[:5], 4))
for r_ in rows:
    print(f'{r_[0]:18s}: max|y - y_ss(oracle J)| after the notebook warm-up = {r_[3]:.2e} V over {r_[5]} instants')
print(f"RC DC block: tau = {tauHP:.4f} s; 10 % at {ss34['t_0.1']:.4f} s (tau ln 10 = {tauHP * math.log(10):.4f}), "
      f"1 % at {ss34['t_0.01']:.4f} s (tau ln 100 = {tauHP * math.log(100):.4f})")
print('model label:', inp34.model)
print(f'cell time {time.time() - t0_:.1f} s')
chk3('F3.4 beta = 4 pi x_r / lambda (1e-15 relative); model label says "not an end-to-end respiratory target simulation"',
     abs(inp34.beta_rad - beta) <= 1e-15 * beta and 'not an end-to-end' in inp34.model, 'R6.1A-06 (a), E1')
chk3('F3.4 Bessel values of the 6.2b prediction = scipy.special.jv (1e-12)',
     bool(np.max(np.abs(np.real(pL.bessel_j[:pL.n_max + 1]) - special.jv(np.arange(pL.n_max + 1), beta))) <= 1e-12), 'E3, E6')
chk3('F3.4 LPF only (6.2b method P): |y - y_ss| <= FOH + rest transient + truncation (notebook bounds) after the notebook warm-up',
     rows[0][4] and rows[0][5] > 1500, 'E4, E5, E9; oracle J')
chk3('F3.4 LPF + HPF (6.3 propagate_chain): |y - y_ss| <= FOH + rest transient + truncation after the notebook warm-up',
     rows[1][4] and rows[1][5] > 1000, '6.3 3.5, 3.7; oracle J')
chk3('F3.4 per-harmonic factors of the chain = |scipy H(n f_r)| (1e-12) and = RC closed form x/sqrt(1+x^2) |H_LP| (1e-12)',
     bool(np.max(np.abs(pC.amplitude_factor - np.abs(OC.H(pC.harmonic_frequencies_hz)))) <= 1e-12)
     and bool(np.max(np.abs(pC.amplitude_factor[1:6] - (np.arange(1, 6) * fr / 0.3) / np.sqrt(1 + (np.arange(1, 6) * fr / 0.3) ** 2)
                            * np.abs(OL.H(np.arange(1, 6) * fr)))) <= 1e-12), 'D3.2, 6.3 3.12')
chk3('F3.4 AC coupling removes the DC line (H_chain(0) = 0) and scales harmonic 1 by 0.640 (prediction, 1e-3)',
     IQ.dc_residual(CH34) == 0.0 and pC.amplitude_factor[0] == 0.0 and abs(pC.amplitude_factor[1] - 0.640) <= 1e-3, 'prediction 2')
chk3('F3.4 RC step = e^{-t/tau} (1e-12) and LPF + HPF step = scipy step (1e-9)',
     bool(np.max(np.abs(stepHP - np.exp(-ts / tauHP))) <= 1e-12) and bool(np.max(np.abs(stepC - stepC_sp)) <= 1e-9), '6.3 3.11')
chk3('F3.4 DC block settling: 10 % at tau ln 10, 1 % at tau ln 100 (closed form; grid + bisection within 1e-6 tau)',
     abs(fs34['t_10pct_s'] - tauHP * math.log(10)) <= 1e-12 and abs(ss34['t_0.1'] - tauHP * math.log(10)) <= 1e-6 * tauHP
     and abs(ss34['t_0.01'] - tauHP * math.log(100)) <= 1e-6 * tauHP, '6.3 3.11 (2.303 tau, 4.605 tau)')
""")

md(r"""
6. **Interpretation.** The low-pass alone leaves the respiration-like waveform essentially intact (factors 0.99–1 for
   the first harmonics, a small delay $\tau_g(0)$). The AC-coupling high-pass near the respiration rate removes the DC
   line and weights the harmonics unequally (0.64 at the fundamental, 0.86 at the second harmonic) with
   frequency-dependent phase advance: the output is a **distorted** waveform, and its DC-dependent part (which carries
   the static phase $\phi_0$) is gone. The DC block also needs $4.6\tau$ (2.4 s here) to settle to 1 %.
7. **Artifacts, assumptions, limits.** Equivalent IF-node input (no target, antenna, clutter or amplitude modulation);
   ideal filters; flicker (1/f) noise, which dominates at these frequencies in a real homodyne receiver (D-4), is not
   modelled anywhere in this part; the steady-state comparison starts after a notebook-side warm-up.
8. **Justified:** a per-harmonic prediction of LPF-only vs LPF + HPF distortion for this model input. **Not justified:**
   any statement about a breathing person, the laboratory AC coupling (UNKNOWN) or a respiration-rate estimate.
9. **Conceptual question.** Which harmonic carries the information lost by the AC coupling, and would a lower
   $f_c$ (0.03 Hz) solve the problem at the cost of what?
""")

# ------------------------------------------------------------------------------------------------ F3.5
md(r"""
## F3.5 I/Q with mismatched filters: a frequency-dependent image (plan experiment F6)

1. **Question.** When the I and Q branches use slightly different low-pass filters, how large is the image (the
   component at $-f$ created from a line at $+f$), and how does it depend on frequency?
2. **Prediction (6.3 §3.9, D3.1).** Ideal mixer: image/desired power ratio $|H_I-H_Q|^2/|H_I+H_Q|^2$: zero at DC,
   growing towards and beyond the cutoffs (EXAMPLE: Butterworth-4 at 1500 Hz on I and 1650 Hz on Q, 10 % mismatch;
   about −24 dB at 700 Hz). Imbalanced mixer (EXAMPLE gain error 4 %, phase error 0.07 rad): the mixer image
   $|b|^2/|a|^2$ is frequency independent; with both, filter and mixer images add as **amplitudes** (they can partly
   cancel at one sign of $f$ and add at the other).
3. **Axes, units.** (a) signed line frequency $f$ (Hz) vs image ratio (dB); (b) $t$ (ms) vs V.
4. **Meaning.** Power ratio of the image to the desired line at the chain outputs (steady state).
5. **Comparison.** 6.3 `image_ratio` vs the scipy closed form (ideal mixer); a Stage 5 quadrature record with the
   imbalanced mixer filtered by 6.3 `filter_iq`: the measured image ratio (least-squares fit of
   $I'+jQ'$ to $e^{\pm j2\pi700t}$) vs the 6.3 prediction.
""")

code(r"""
t0_ = time.time()
BI, BQ = F.design('butterworth', 4, 1500.0), F.design('butterworth', 4, 1650.0)
CI, CQ = CAS.IFChain(lpf=BI), CAS.IFChain(lpf=BQ)
OI, OQ = SpRef(('butterworth', 4, 1500.0, 'lowpass', None)), SpRef(('butterworth', 4, 1650.0, 'lowpass', None))
IMB3 = iqm.IQConfig(gain_error=0.04, phase_error_rad=0.07)                   # EXAMPLE mixer imbalance
t35 = 27.5e-3 + 1e-6 * np.arange(6000)                                         # inside one up-ramp
r35 = st5(SAW3, [s3.TargetSpec(0.8)], t35, iq=IMB3)
q35 = IQ.filter_iq(CI, CQ, r35, output_tolerance_v=EPS3)
a3, b3 = complex(q35.coefficient_a), complex(q35.coefficient_b)
fg = np.linspace(-3000, 3000, 601); fg = fg[fg != 0]
ir_f = np.asarray(IQ.image_ratio(CI, CQ, fg))                                  # ideal mixer: filters only
ir_or = np.abs(OI.H(fg) - OQ.H(fg)) ** 2 / np.abs(OI.H(fg) + OQ.H(fg)) ** 2   # scipy closed form
ir_c = np.asarray(IQ.image_ratio(CI, CQ, fg, a=a3, b=b3))                      # filters + mixer
ir_same = np.asarray(IQ.image_ratio(CI, CI, fg, a=a3, b=b3))                    # identical chains + mixer
# measured on the Stage 5 record: z' = I' + j Q' fitted to e^{-jw tau} (desired, f_b = -700 Hz) and e^{+jw tau} (image)
fb35 = -S3 * (2 * 0.8 / C3 + TRX3 - TLO3)
tau35 = t35 - t35[0]
zin = np.asarray(r35.signal.i_difference_v) + 1j * np.asarray(r35.signal.q_difference_v)
zout = np.asarray(q35.i.output_v) + 1j * np.asarray(q35.q.output_v)
Mz = np.stack([np.exp(1j * TWO_PI * fb35 * tau35), np.exp(-1j * TWO_PI * fb35 * tau35)], axis=1)
cz_in = np.linalg.lstsq(Mz, zin, rcond=None)[0]
fit_z = float(np.max(np.abs(zin - Mz @ cz_in)))
U35 = (abs(cz_in[0]) + abs(cz_in[1])) * (1 + 1e-9)                              # sup |I|, |Q| of the line pair
trn = U35 * (OI.theta(tau35) + OQ.theta(tau35))
sel35 = (~np.asarray(q35.i.masked)) & (~np.asarray(q35.q.masked)) & (trn <= EPS3)
eps35 = float(np.max((np.asarray(q35.i.output_error_bound_v) + np.asarray(q35.q.output_error_bound_v) + trn
                      + (OI.h1 + OQ.h1) * fit_z + RND * U35 * (2 + OI.h1 + OQ.h1))[sel35]))
Ms = Mz[sel35]
Pz = np.linalg.pinv(Ms)
cz_out = Pz @ zout[sel35]
dcz = np.abs(Pz).sum(axis=1) * eps35                                           # |coefficient error| <= row sum x eps
ir_meas = abs(cz_out[1]) ** 2 / abs(cz_out[0]) ** 2
ir_pred = float(np.asarray(IQ.image_ratio(CI, CQ, [fb35], a=a3, b=b3))[0])
lo_ = (max(abs(cz_out[1]) - dcz[1], 0) / (abs(cz_out[0]) + dcz[0])) ** 2
hi_ = ((abs(cz_out[1]) + dcz[1]) / (abs(cz_out[0]) - dcz[0])) ** 2
pred_z = np.asarray(q35.predicted_complex_steady_v)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(fg, 10 * np.log10(ir_f), color='tab:blue', label='filter mismatch only (ideal mixer), 6.3')
ax[0].plot(fg[::30], 10 * np.log10(ir_or[::30]), 'ko', mfc='none', ms=4, label='scipy |H_I - H_Q|^2 / |H_I + H_Q|^2')
ax[0].plot(fg, 10 * np.log10(ir_same), color='tab:gray', ls='--', label='mixer imbalance only (identical chains)')
ax[0].plot(fg, 10 * np.log10(ir_c), color='tab:red', label='mismatched filters + imbalanced mixer')
ax[0].plot([fb35], [10 * np.log10(ir_meas)], 'r*', ms=12, label='measured: Stage 5 record through filter_iq')
ax[0].set_xlabel('signed line frequency f (Hz)'); ax[0].set_ylabel('image / desired power (dB)'); ax[0].set_ylim(-70, 0)
ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7); ax[0].set_title('(a) image ratio after the I and Q chains')
sl = sel35 & (tau35 >= 4.5e-3)
ax[1].plot(t35[sl] * 1e3, zout[sl].real, color='tab:blue', label="I' (6.3)")
ax[1].plot(t35[sl] * 1e3, zout[sl].imag, color='tab:orange', label="Q' (6.3)")
ax[1].plot(t35[sl][::20] * 1e3, pred_z[sl][::20].real, 'k.', ms=4, label='predicted complex steady state (6.3)')
ax[1].plot(t35[sl][::20] * 1e3, pred_z[sl][::20].imag, 'k.', ms=4)
ax[1].set_xlabel('t (ms)'); ax[1].set_ylabel('V'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7)
ax[1].set_title('(b) filtered branches, target 0.8 m (f_b = -700 Hz)')
fig.suptitle('F3.5 SYNTHETIC - scaled scene; EXAMPLE filters and mixer imbalance', fontsize=9)
plt.tight_layout(); plt.show()
print(f'a = {a3:.6f}, b = {b3:.6f}, |b|^2/|a|^2 = {abs(b3) ** 2 / abs(a3) ** 2:.4e} ({10 * math.log10(abs(b3) ** 2 / abs(a3) ** 2):.2f} dB)')
print(f'filter-only image ratio at 700 Hz: {10 * math.log10(float(np.asarray(IQ.image_ratio(CI, CQ, [700.0]))[0])):.2f} dB')
print(f'f_b = {fb35:.1f} Hz: predicted combined image ratio {10 * math.log10(ir_pred):.3f} dB; measured {10 * math.log10(ir_meas):.3f} dB '
      f'(bound interval [{10 * math.log10(lo_):.3f}, {10 * math.log10(hi_):.3f}] dB); input fit residual {fit_z:.1e} V')
print(f'cell time {time.time() - t0_:.1f} s')
chk3('F3.5 filter-only image ratio = scipy |H_I - H_Q|^2/|H_I + H_Q|^2 (1e-9 relative + 1e-18) on the grid',
     bool(np.all(np.abs(ir_f - ir_or) <= 1e-9 * ir_or + 1e-18)), 'D3.1, 6.3 3.9')
chk3('F3.5 identical chains: image ratio = |b|^2/|a|^2 at every frequency (1e-12 relative)',
     bool(np.all(np.abs(ir_same - abs(b3) ** 2 / abs(a3) ** 2) <= 1e-12 * abs(b3) ** 2 / abs(a3) ** 2)), '6.3 3.9 consequence')
chk3('F3.5 filter-only image ratio at 700 Hz is about -24 dB (prediction, within 1 dB)',
     abs(10 * math.log10(float(np.asarray(IQ.image_ratio(CI, CQ, [700.0]))[0])) + 24.0) <= 1.0, 'prediction 2')
chk3('F3.5 combined image ratio is not symmetric in f (filter and mixer images add as amplitudes)',
     float(np.max(np.abs(10 * np.log10(ir_c) - 10 * np.log10(ir_c[::-1])))) > 1.0, 'prediction 2')
chk3('F3.5 Stage 5 record: measured image ratio inside the interval propagated from the pointwise bound, and that interval contains the 6.3 prediction',
     lo_ <= ir_pred <= hi_ and lo_ <= ir_meas <= hi_ and fit_z <= 1e-9 and int(sel35.sum()) > 1000, '6.3 filter_iq; Stage 5')
""")

md(r"""
6. **Interpretation.** With identical I and Q filters the image is set by the mixer alone and does not depend on
   frequency. A small cutoff mismatch adds a filter image that is negligible near DC and grows towards the cutoff
   (−24 dB at 700 Hz for a 10 % mismatch); with an imbalanced mixer the two images interfere, so the total depends on
   the sign of the line frequency. A digital I/Q correction calibrated at one frequency does not remove a
   frequency-dependent filter image.
7. **Artifacts, assumptions, limits.** Steady-state lines only (warm-up excluded); ideal filters; the mismatch is an
   explicit EXAMPLE parameter, not a tolerance model; stationary target (moving targets are 6.2b/6.6).
8. **Justified:** the composed formula of 6.3 reproduces a Stage 5 quadrature record within propagated bounds.
   **Not justified:** an image level for the laboratory receiver (filters and mixer UNKNOWN).
9. **Conceptual question.** At which frequency would you calibrate the I/Q imbalance, and what residual image would
   remain at 1500 Hz?
""")

md(r"""
## Check block (Part 3)
""")

code(r"""
for c_ in checks3: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks3), 'checks (Part 3)')
print(f'Part 3 execution time {time.time() - T_PART3:.1f} s')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks3) else 'SOME CHECKS FAILED')
assert all(c_[1] == 'PASS' for c_ in checks3), 'a Part 3 check failed'
""")

md(r"""
## Part 3 summary

| Topic | Status (SYNTHETIC) |
|---|---|
| Moving targets (constant radial velocity), triangle up/down beats, SFCW dwells through one 6.1 filter (6.2b) | shown against scipy `lsim`, closed forms and Stage 5; 6.2b implemented, reviewed, fixed — **not formally accepted** |
| Filter phase bias vs range and for a moving target (D2.5) | exact (deterministic transfer) and linearized (estimate) shown separately |
| CW respiration **equivalent IF-node input** (not an end-to-end respiration simulation), LPF vs LPF + AC coupling | per-harmonic prediction vs oracle J; 6.3 multi-section chain propagation |
| DC block / AC coupling step and settling (6.3) | closed forms $e^{-t/\tau}$, $2.303\tau$, $4.605\tau$ |
| I/Q after mismatched filters (6.3) | composed image formula vs scipy and vs a Stage 5 quadrature record |
| **Not in Part 3** | noise (Part 4), sampling / anti-alias (Part 5), moving targets through an I/Q or multi-section chain (6.6), 1/f noise (D-4), any laboratory value |
""")

# ================================================================================================================
# PART 4 (6.4a + 6.4b): noise PSD and variance through the chain, one observable realization, filtered SNR
# ================================================================================================================
md(r"""
# NB-C2 Part 4: noise through the IF chain, one observable realization, filtered SNR (6.4a + 6.4b)

**Chain.** Noise sources with a stated input plane (R6.0-15): the Stage 5 mixer noise at the mixer IF port
(converted RF noise for a CW LO, additive IF noise) and the IF amplifier's input-referred white density $e_n$ at the
amplifier input (after the HPF, before the gain $G_v$) → IF chain → chain output. 6.4a (`fmcwsim/if_noise.py`):
time-averaged PSD, band integrals, variance per source, chain noise bandwidth. 6.4b (`fmcwsim/if_noise_paths.py`):
exact Gaussian sample paths, one observable realization (signal + noise, seeded), filtered SNR (R6.0-06, D-2).

**Conventions (D-6, stated in every result).** Real channel: **one-sided** PSD $S^+(f)$, $f\ge0$, variance
$=\int_0^\infty|H|^2S^+df$; a one-sided white density $e^2$ is the two-sided SDE intensity $S_0=e^2/2$; noise
bandwidth one-sided $B_n=\int_0^\infty|H|^2df/\max|H|^2$, two-sided $\beta_n=2B_n$. Sources are mutually independent
and zero-mean (PROJECT ASSUMPTION); Gaussianity is assumed only for the sample paths (R6.0-14). Every 6.4a value is
a **steady-state** statistic.

**Questions of Part 4.**
1. What does the chain do to the noise PSD and variance, and how far is $B_n$ from the 3-dB bandwidth? (F4.1, plan F7)
2. What does one observable IF realization (signal + noise) look like, and do the sample statistics agree with the
   predicted variance? (F4.2)
3. What is the filtered SNR of a CW beat tone, how does it depend on the cutoff, and what is NOT evaluated? (F4.3)

**Status.** 6.4a and 6.4b: implemented, independently reviewed, findings resolved; **NOT formally accepted**.
Scaled EXAMPLE densities and filters; every number is **SYNTHETIC**; executed locally only (Colab not run).
""")

code(r"""
# ---- Part 4 set-up ----
from scipy import optimize, stats
from fmcwsim import if_noise as NZ, if_noise_paths as NP, mixer_noise as mn
T_PART4 = time.time()
checks4 = []
def chk4(name, ok, ref):
    checks4.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
def bn_butter(n, fc):            # closed form one-sided noise bandwidth of a Butterworth low-pass (max|H| = 1)
    return fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))
print('6.4a label:', NZ.LABEL, '| 6.4b label:', NP.LABEL)
""")

# ------------------------------------------------------------------------------------------------ F4.1
md(r"""
## F4.1 Noise PSD and variance before and after the chain; $B_n$ versus the 3-dB bandwidth (plan experiment F7)

1. **Question.** How does an EXAMPLE band-pass IF chain (Butterworth-2 HPF 50 Hz → gain 10 → Butterworth-4 LPF
   1 kHz, $e_n$ = 3 nV/√Hz) shape the mixer noise of a CW LO, what variance does each source contribute, and how far is
   the noise bandwidth from the 3-dB bandwidth?
2. **Prediction (before execution).** Stage 5 (5.5) mixer noise for a CW LO at $f_0$ = 1 kHz with white RF noise
   $S_0=N_0R$ on $[f_0-W,f_0+W]$ ($W$ = 200 Hz, EXAMPLE): converted difference region $[0,W]$ at $2g^2S_0$ (both
   sidebands fold), sum region $[2f_0-W,2f_0+W]$ at $g^2S_0$, additive IF white to 20 kHz. After the chain:
   output PSD $=|G_vH_{HP}H_{LP}|^2S^+$ per component; the sum region (1.8–2.2 kHz) is attenuated by the LPF
   ($|H_{LP}|^2\approx$ −20 to −27 dB over 1.8–2.2 kHz) but not removed; the HPF removes the converted noise near DC. $B_n/f_c$ of
   Butterworth-4 $=(\pi/8)/\sin(\pi/8)$ = 1.0262; for the band-pass, $B_n$ is close to (slightly above) the 3-dB width.
   A declared additive band that ends at 3 kHz, too close to the 1 kHz cutoff, must be **refused** (undefined input
   above the band carries more than $\varepsilon=10^{-6}$ of $\int|H|^2$, R6.0-12).
3. **Axes, units, plane.** (a) $f$ (Hz, log) vs one-sided PSD (V²/Hz, log); dashed = input plane (mixer IF port, or
   amplifier input for $e_n$), solid = chain output. (b) $f$ (Hz, log) vs $|H|^2/\max|H|^2$ (linear), rectangles of
   width $B_n$ (one-sided).
4. **Meaning.** Time-averaged one-sided PSD (V²/Hz) in steady state; variance = area under the output PSD.
5. **Comparison.** 6.4a `output_psd`, `output_variance`, `chain_noise_bandwidth` vs scipy (`freqs_zpk`, `quad`)
   and closed forms; the 5.5 source levels vs the closed forms $2g^2S_0$, $g^2S_0$.
""")

code(r"""
t0_ = time.time()
CW4 = wf.example_cw_scaled()                                  # CW LO at 1 kHz (scaled)
R_RF4, N0_4, W4 = 200.0, 1.0e-18, 200.0                       # EXAMPLE RF impedance, RF noise density, half-band
SP4 = mn.RFNoiseSpectrum(density_w_hz=N0_4, f_low_hz=1000.0 - W4, f_high_hz=1000.0 + W4, impedance_ohm=R_RF4)
E2_4 = 2.0e-17                                                # EXAMPLE additive IF density (V^2/Hz, one-sided)
NZ4 = mn.MixerNoiseConfig(rf_noise=SP4, additive_density_v2_hz=E2_4, additive_band_hz=2.0e4)
LP4n, HP4n = F.design('butterworth', 4, 1.0e3), F.design('butterworth', 2, 50.0, kind='highpass')
G4, EN4 = 10.0, 3.0e-9
BP4 = CAS.IFChain(hpf=HP4n, gain_v=G4, lpf=LP4n, e_n_v_per_sqrt_hz=EN4, name='EXAMPLE band-pass IF chain')
src4 = NZ.mixer_noise_source(MULT3, CW4, R_RF4, NZ4)
amp4 = NZ.amplifier_source(BP4)
f4 = np.logspace(0, np.log10(3.0e4), 1201)
ps4 = NZ.output_psd(BP4, src4, f4)
pa4 = NZ.output_psd(BP4, amp4, f4)
var4 = NZ.output_variance(BP4, (src4, amp4))
bn_lp = NZ.chain_noise_bandwidth(LP4n)
bn_bp = NZ.chain_noise_bandwidth(BP4)
try:
    NZ.output_variance(BP4, NZ.mixer_noise_source(MULT3, CW4, R_RF4, mn.MixerNoiseConfig(
        rf_noise=SP4, additive_density_v2_hz=E2_4, additive_band_hz=3000.0)))
    refusal4 = None
except ValueError as exc:
    refusal4 = str(exc)
# ---- notebook oracles
O4 = SpRef(('butterworth', 2, 50.0, 'highpass', None), ('butterworth', 4, 1000.0, 'lowpass', None))
OLP4 = SpRef(('butterworth', 4, 1000.0, 'lowpass', None))
h2bp = lambda f: G4 ** 2 * np.abs(O4.H(f)) ** 2
g4 = MULT3.k_m_per_v * MULT3.lo_amplitude_v / 2              # voltage conversion g = k A_LO / 2
S0_4 = N0_4 * R_RF4                                           # RF one-sided voltage density (V^2/Hz)
lv = dict(src4.levels_v2_hz)
ed = np.asarray(src4.edges_hz)
def level_at(comp, f):
    i = np.clip(np.searchsorted(ed, f, side='right') - 1, 0, len(ed) - 2)
    return np.asarray(lv[comp])[i]
psd_err = 0.0
for comp in ('converted_difference', 'converted_sum', 'additive'):
    ref_ = h2bp(f4) * level_at(comp, f4)
    m_ = np.asarray(ps4.components[comp])
    ok_ = np.isfinite(ref_)
    psd_err = max(psd_err, float(np.max(np.abs(m_[ok_] - ref_[ok_]) / np.maximum(np.abs(ref_[ok_]), 1e-300))))
pa_err = float(np.max(np.abs(np.asarray(pa4.output_psd_v2_hz) - EN4 ** 2 * G4 ** 2 * np.abs(OLP4.H(f4)) ** 2)
                      / (EN4 ** 2 * G4 ** 2 * np.abs(OLP4.H(f4)) ** 2)))
def quad_piece(f1, f2):
    pts = [x for x in (50.0, 1000.0) if f1 < x < f2]
    return sint.quad(lambda f: float(h2bp(f)[0]), f1, f2, points=pts or None, limit=400, epsabs=0, epsrel=1e-11)[0]
v_or = {'mixer:converted_difference': 2 * g4 ** 2 * S0_4 * quad_piece(0.0, W4),
        'mixer:converted_sum': g4 ** 2 * S0_4 * quad_piece(2000.0 - W4, 2000.0 + W4),
        'mixer:additive': E2_4 * (quad_piece(0.0, 1000.0) + quad_piece(1000.0, 2.0e4)),
        'amplifier_e_n:white': EN4 ** 2 * G4 ** 2 * bn_butter(4, 1000.0)}
rows4 = [(n_, v_, v_or.get(n_, 0.0)) for n_, v_ in zip(var4.names, var4.variance_v2)]
# band-pass B_n and 3-dB width (scipy)
fmax_bp = optimize.minimize_scalar(lambda lf: -float(h2bp(10 ** lf)[0]), bounds=(1.5, 3.0), method='bounded',
                                   options={'xatol': 1e-12}).x
h2max = float(h2bp(10 ** fmax_bp)[0])
I_bp = quad_piece(0.0, 1000.0) + quad_piece(1000.0, 1e5) + sint.quad(lambda f: float(h2bp(f)[0]), 1e5, np.inf, limit=200)[0]
Bn_bp_or = I_bp / h2max
f3lo = optimize.brentq(lambda f: float(h2bp(f)[0]) - h2max / 2, 1.0, 10 ** fmax_bp, xtol=1e-12)
f3hi = optimize.brentq(lambda f: float(h2bp(f)[0]) - h2max / 2, 10 ** fmax_bp, 1e4, xtol=1e-12)

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
cols = {'converted_difference': 'tab:blue', 'converted_sum': 'tab:orange', 'additive': 'tab:green'}
for comp, col in cols.items():
    li = level_at(comp, f4).astype(float); li[li <= 0] = np.nan
    lo_ = np.asarray(ps4.components[comp], float).copy(); lo_[lo_ <= 0] = np.nan
    ax[0].loglog(f4, li, ls='--', color=col, lw=0.9)
    ax[0].loglog(f4, lo_, color=col, lw=1.2, label=f'mixer {comp} (dashed: input, solid: output)')
ax[0].loglog(f4, np.full(f4.shape, EN4 ** 2), ls='--', color='tab:purple', lw=0.9)
ax[0].loglog(f4, pa4.output_psd_v2_hz, color='tab:purple', lw=1.2, label='amplifier e_n (dashed: amplifier input)')
ax[0].loglog(f4[::60], (h2bp(f4) * level_at('additive', f4))[::60], 'k.', ms=4, label='scipy |G H|^2 x level (additive)')
ax[0].set_ylim(1e-24, 1e-13); ax[0].set_xlabel('f (Hz)'); ax[0].set_ylabel('one-sided PSD (V^2/Hz)')
ax[0].grid(alpha=0.3, which='both'); ax[0].legend(fontsize=7); ax[0].set_title('(a) PSD at the input planes and at the chain output')
xx = np.logspace(0, 4, 2000)
ax[1].semilogx(xx, h2bp(xx) / h2max, color='tab:red', label=f'band-pass chain: B_n = {bn_bp.one_sided_hz:.1f} Hz')
ax[1].semilogx(xx, np.abs(OLP4.H(xx)) ** 2, color='tab:blue', label=f'Butterworth-4 LPF alone: B_n = {bn_lp.one_sided_hz:.1f} Hz')
ax[1].fill_between([1e-3, bn_lp.one_sided_hz], 0, 1, color='tab:blue', alpha=0.08, label='rectangle of width B_n (LPF)')
ax[1].axvline(f3lo, color='tab:red', ls=':', lw=0.8); ax[1].axvline(f3hi, color='tab:red', ls=':', lw=0.8, label='3-dB edges (band-pass)')
ax[1].set_xlim(1, 1e4); ax[1].set_xlabel('f (Hz)'); ax[1].set_ylabel('|H|^2 / max|H|^2'); ax[1].grid(alpha=0.3, which='both')
ax[1].legend(fontsize=7); ax[1].set_title('(b) noise bandwidth (one-sided) vs 3-dB bandwidth')
fig.suptitle('F4.1 SYNTHETIC - time-averaged one-sided PSD, steady state; EXAMPLE CW mixer noise and EXAMPLE chain', fontsize=9)
plt.tight_layout(); plt.show()
print(f'5.5 source levels: converted difference {lv["converted_difference"][0]:.3e} (2 g^2 S0 = {2 * g4 ** 2 * S0_4:.3e}), '
      f'converted sum {np.max(lv["converted_sum"]):.3e} (g^2 S0 = {g4 ** 2 * S0_4:.3e}), additive {E2_4:.1e} V^2/Hz')
print(f"{'row':34s} {'variance (6.4a) V^2':>20s} {'oracle (scipy/closed) V^2':>26s} {'status':>s}")
for (n_, v_, o_), st_ in zip(rows4, var4.status):
    print(f'{n_:34s} {v_:20.6e} {o_:26.6e}  {st_}')
print(f'total {var4.total_variance_v2:.6e} V^2 (sigma = {math.sqrt(var4.total_variance_v2) * 1e6:.3f} uV); complete = {var4.complete}; note: {var4.total_note}')
print(f'B_n LPF = {bn_lp.one_sided_hz:.6f} Hz (closed form {bn_butter(4, 1000.0):.6f}; {bn_lp.closed_form_name}); beta_n = {bn_lp.two_sided_hz:.6f} Hz (two-sided)')
print(f'B_n band-pass = {bn_bp.one_sided_hz:.6f} Hz (scipy {Bn_bp_or:.6f}); 3-dB width {f3hi - f3lo:.3f} Hz '
      f'[{f3lo:.3f}, {f3hi:.3f}]; ratio B_n / B_3dB = {bn_bp.one_sided_hz / (f3hi - f3lo):.4f}')
print('refusal (additive band 3 kHz):', (refusal4 or 'NOT refused')[:260])
print('excluded sources:', *var4.excluded_sources, sep='\n  - ')
print(f'cell time {time.time() - t0_:.1f} s')
chk4('F4.1 5.5 CW source levels = closed forms 2 g^2 S0 (difference), g^2 S0 (sum), declared additive (1e-12 rel)',
     abs(lv['converted_difference'][0] / (2 * g4 ** 2 * S0_4) - 1) <= 1e-12 and abs(np.max(lv['converted_sum']) / (g4 ** 2 * S0_4) - 1) <= 1e-12
     and abs(lv['additive'][0] / E2_4 - 1) <= 1e-12, '5.5 closed forms')
chk4('F4.1 output PSD per component = |G_v H_HP H_LP|^2 x input level (scipy, 1e-9 relative) on the grid',
     psd_err <= 1e-9 and pa_err <= 1e-9, 'D4.1; R6.0-15 planes')
chk4('F4.1 variance per row = scipy quad of |H|^2 x level (1e-7 relative) and amplifier row = e_n^2 G^2 B_n,LPF closed form',
     all(abs(v_ - o_) <= 1e-7 * o_ for n_, v_, o_ in rows4 if o_ > 0)
     and all(v_ == 0.0 for n_, v_, o_ in rows4 if o_ == 0), 'D4.1, D-6')
chk4('F4.1 total variance = sum of the rows (independent sources), complete',
     var4.complete and abs(var4.total_variance_v2 - sum(var4.variance_v2)) <= 1e-12 * var4.total_variance_v2, 'independence (PROJECT ASSUMPTION)')
chk4('F4.1 B_n of Butterworth-4 = f_c (pi/8)/sin(pi/8) = 1.0262 f_c (1e-10 rel); beta_n = 2 B_n exactly',
     abs(bn_lp.one_sided_hz / bn_butter(4, 1000.0) - 1) <= 1e-10 and bn_lp.two_sided_hz == 2 * bn_lp.one_sided_hz
     and bn_bp.two_sided_hz == 2 * bn_bp.one_sided_hz, 'D-6, R6.0-10')
chk4('F4.1 band-pass B_n = scipy integral / max |H|^2 (1e-7 relative) and differs from the 3-dB width',
     abs(bn_bp.one_sided_hz / Bn_bp_or - 1) <= 1e-7 and abs(bn_bp.one_sided_hz - (f3hi - f3lo)) > 1.0, 'R6.0-10')
chk4('F4.1 sum region attenuated but not removed: output sum-region variance > 0 and < 1 % of its input variance x G^2',
     0 < dict(zip(var4.names, var4.variance_v2))['mixer:converted_sum'] < 0.01 * G4 ** 2 * g4 ** 2 * S0_4 * 2 * W4, 'prediction 2')
chk4('F4.1 additive band ending at 3 kHz (undefined above, share > eps) is REFUSED with the R6.0-12 rule',
     refusal4 is not None and 'R6.0-12' in refusal4, 'R6.0-12 truncation rule')
chk4('F4.1 excluded sources stated: 1/f (D-4) and swept-LO converted noise (D-2)',
     any('1/f' in x for x in var4.excluded_sources) and any('swept' in x for x in var4.excluded_sources), 'D-2, D-4')
""")

md(r"""
6. **Interpretation.** The output PSD is the input PSD shaped by $|G_vH|^2$ component by component. The HPF removes
   the converted noise near DC, the LPF reduces but does not remove the sum-region noise, and the white additive and
   amplifier noise fill the whole pass band. The noise bandwidth is a property of $|H|^2$ alone: 1.026 $f_c$ for
   Butterworth-4, and for the band-pass close to — but not equal to — the 3-dB width.
7. **Artifacts, assumptions, limits.** Time averages over the LO period, steady state (after a REST start the record
   variance needs the warm-up to reach these values); ideal chain without loading (D-3); independence of the sources is
   a PROJECT ASSUMPTION; the additive band of 20 kHz is an EXAMPLE declaration (its undefined tail is below
   $\varepsilon$ and reported).
8. **Justified:** per-source variances at the chain output with stated conventions (one-sided, $B_n$ normalized by
   $\max|H|^2$). **Not justified:** a noise floor for the laboratory receiver; any statement at respiration
   frequencies, where 1/f noise (excluded, D-4) dominates.
9. **Conceptual question.** Why does a 3 kHz additive band have to be refused for a 1 kHz Butterworth-4, although
   $|H(3\,\mathrm{kHz})|^2$ is only $\approx 1.5\cdot10^{-4}$?
""")

# ------------------------------------------------------------------------------------------------ F4.2
md(r"""
## F4.2 One observable IF realization (signal + noise), and its statistics

1. **Question.** What does one realization of the observable IF look like at the output of a Butterworth-4 1.5 kHz
   low-pass (the F3.1 scene: four stationary sawtooth targets), and do the sample statistics of many independent
   realizations agree with the predicted variance?
2. **Prediction.** Observable = deterministic filtered signal (6.2b, F3.1) + filtered noise of two independent white
   sources (EXAMPLE: amplifier $e_n$ = 10 mV/√Hz, additive IF 8 mV/√Hz, chosen large to make the noise visible on a
   scaled scene). Steady-state variance $\sigma^2=(e_n^2+e_a^2)B_n$, $B_n=1.0262\cdot1500$ Hz → $\sigma\approx0.50$ V.
   From a REST start the variance grows as $S_0\int_0^t h^2$, $S_0=e^2/2$, and reaches $\sigma^2$ after a few
   $1/f_c$.
3. **Axes, units, plane.** (a) $t$ (ms) vs V at the chain output; (b) $t$ (ms) vs variance (V²).
4. **Meaning.** (a) one realization (kind `realization`, seed shown) and the deterministic part; (b) expected
   instantaneous variance (kind `expected_value`) and sample variances over independent paths.
5. **Comparison.** Closed forms from scipy residues ($\int_0^t h^2$ in closed form) and $B_n$; Monte Carlo with
   chi-square intervals (Gaussian paths, zero mean known: $\sum x^2/\sigma^2\sim\chi^2_n$), Bonferroni over 5 instants,
   family level $10^{-3}$, seeds fixed in the cell.
""")

code(r"""
t0_ = time.time()
EN42, EA42 = 0.01, 0.008                                       # EXAMPLE densities (V/sqrt(Hz), one-sided)
C42 = CAS.IFChain(lpf=B31, e_n_v_per_sqrt_hz=EN42, name='Butterworth-4 1.5 kHz, gain 1')
srcs42 = (NP.amplifier_source(C42), NP.WhiteNoiseSource('additive IF (EXAMPLE)', 'mixer', EA42, 'additive_if'))
SEED42 = 20261126
ob42 = NP.observable_if(C42, t31, y31, sources=srcs42, seed=SEED42, start='rest',
                        deterministic_provenance='F3.1: if_motion.propagate_extended (6.2b) of the stationary sawtooth '
                                                 'scene through the same Butterworth-4 1.5 kHz filter, REST start')
sig2_or = (EN42 ** 2 + EA42 ** 2) * bn_butter(4, 1500.0)
# rest-start instantaneous variance: S0 int_0^t h^2 = S0 sum_kl r_k r_l (e^{(p_k + p_l) t} - 1)/(p_k + p_l)
rr, pp = O31.r, O31.pr
def var_rest(t, s0):
    t = np.atleast_1d(np.asarray(t, float))
    sp_ = pp[:, None] + pp[None, :]
    rk = rr[:, None] * rr[None, :]
    return s0 * np.real(np.sum(rk[None] * (np.exp(sp_[None] * t[:, None, None]) - 1) / sp_[None], axis=(1, 2)))
tr42 = np.linspace(0.0, 2.0e-3, 41)
NPATH = 2000
SEED_MC = 7
mc42 = NP.sample_path(C42, tr42, density_v_per_sqrt_hz=EN42, seed=SEED_MC, start='rest', n_paths=NPATH)
s0 = EN42 ** 2 / 2
v_or42 = var_rest(tr42, s0)
idx5 = [8, 16, 24, 32, 40]
alpha = 1e-3 / len(idx5)
s2 = np.sum(np.asarray(mc42.noise_v)[:, idx5] ** 2, axis=0) / NPATH
lo42 = v_or42[idx5] * stats.chi2.ppf(alpha / 2, NPATH) / NPATH
hi42 = v_or42[idx5] * stats.chi2.ppf(1 - alpha / 2, NPATH) / NPATH
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
sig = math.sqrt(ob42.noise_variance_v2)
ax[0].plot(t31 * 1e3, ob42.observable_v, color='tab:blue', lw=0.6, label=f'observable_v: one realization (seed {ob42.seed})')
ax[0].plot(t31 * 1e3, ob42.deterministic_v, color='k', lw=1.0, label='deterministic part (6.2b, F3.1)')
ax[0].fill_between(t31 * 1e3, ob42.deterministic_v - 2 * sig, ob42.deterministic_v + 2 * sig, color='tab:blue', alpha=0.12,
                   label='deterministic +- 2 sigma (steady-state sigma)')
ax[0].set_xlabel('t (ms, mixer time)'); ax[0].set_ylabel('V (chain output)'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
ax[0].set_title('(a) observable IF = filtered signal + filtered noise')
ax[1].plot(tr42 * 1e3, mc42.instantaneous_variance_v2, color='tab:blue', label='6.4b instantaneous variance (REST start)')
ax[1].plot(tr42[::2] * 1e3, v_or42[::2], 'ko', mfc='none', ms=4, label='closed form S0 int_0^t h^2 (scipy residues)')
ax[1].plot(tr42[idx5] * 1e3, s2, 'r*', ms=9, label=f'sample variance, {NPATH} paths (seed {SEED_MC})')
ax[1].vlines(tr42[idx5] * 1e3, lo42, hi42, color='r', lw=2, alpha=0.4, label='chi-square interval (Bonferroni, family 1e-3)')
ax[1].axhline(EN42 ** 2 * bn_butter(4, 1500.0), color='0.5', ls='--', lw=0.8, label='steady state e_n^2 B_n')
ax[1].set_xlabel('t - t0 (ms)'); ax[1].set_ylabel('variance (V^2), amplifier source only'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7)
ax[1].set_title('(b) variance growth from a REST start')
fig.suptitle('F4.2 SYNTHETIC - one seeded realization (kind realization); EXAMPLE densities on a scaled scene', fontsize=9)
plt.tight_layout(); plt.show()
print(f'seed {ob42.seed}, rng {ob42.rng}, start {ob42.start}; kinds: observable_v = {ob42.kinds["observable_v"]}, '
      f'deterministic_v = {ob42.kinds["deterministic_v"]}, noise_variance_v2 = {ob42.kinds["noise_variance_v2"]}')
print(f'noise variance {ob42.noise_variance_v2:.6e} V^2 (closed form {sig2_or:.6e}); per source', dict(ob42.per_source_v2))
print('sample variances', np.round(s2, 6), '| intervals', np.round(lo42, 6), np.round(hi42, 6))
print(f'max |module - closed form| instantaneous variance = {np.max(np.abs(np.asarray(mc42.instantaneous_variance_v2) - v_or42)):.2e} V^2')
print(f'cell time {time.time() - t0_:.1f} s')
chk4('F4.2 observable_v = deterministic_v + noise_v exactly; deterministic_v = the F3.1 output',
     bool(np.array_equal(np.asarray(ob42.observable_v), np.asarray(ob42.deterministic_v) + np.asarray(ob42.noise_v)))
     and bool(np.array_equal(np.asarray(ob42.deterministic_v), y31)), '6.4b observable_if')
chk4('F4.2 kinds: observable_v and noise_v = realization (seed recorded), variances = expected_value',
     ob42.kinds['observable_v'] == 'realization' and ob42.kinds['noise_v'] == 'realization' and ob42.seed == SEED42
     and ob42.kinds['noise_variance_v2'] == 'expected_value', 'CONTRACTS 3')
chk4('F4.2 noise variance = (e_n^2 + e_a^2) B_n (Butterworth closed form, 1e-9 rel) = sum of the per-source variances',
     abs(ob42.noise_variance_v2 / sig2_or - 1) <= 1e-9 and abs(sum(ob42.per_source_v2.values()) - ob42.noise_variance_v2) <= 1e-12 * sig2_or,
     'D4.2, D-6')
chk4('F4.2 REST-start instantaneous variance = S0 int_0^t h^2 (scipy residue closed form, 1e-9 relative + 1e-15 V^2)',
     bool(np.all(np.abs(np.asarray(mc42.instantaneous_variance_v2) - v_or42) <= 1e-9 * np.max(v_or42) + 1e-15)), 'D4.4')
chk4('F4.2 Monte Carlo: sample variance of 2000 independent paths inside the chi-square interval at 5 instants (Bonferroni, family 1e-3)',
     bool(np.all((s2 >= lo42) & (s2 <= hi42))), 'Monte Carlo, seed fixed')
""")

md(r"""
6. **Interpretation.** The observable IF is the deterministic filtered beat signal plus a filtered-noise realization
   whose spread is $\sigma\approx0.5$ V here; a different seed gives a different realization with the same statistics.
   After a REST start the noise variance is not stationary for the first $\approx$ 1 ms: statistics of a record must
   exclude the noise warm-up just as the signal warm-up.
7. **Artifacts, assumptions, limits.** White Gaussian sources (Gaussianity: PROJECT ASSUMPTION of the sample paths);
   exact discretization (no Euler error); EXAMPLE densities chosen for visibility, unrelated to the Stage 5 noise of
   F4.1; Monte Carlo checks have a stated family error rate $10^{-3}$, not a guarantee.
8. **Justified:** this is what one realization of the model looks like. **Not justified:** a "measured" noise level, an
   SNR from this one realization, any laboratory statement.
9. **Conceptual question.** Why must the deterministic part of `observable_if` come from the same chain and the same
   start (REST here) as the noise?
""")

# ------------------------------------------------------------------------------------------------ F4.3
md(r"""
## F4.3 Filtered SNR of a CW beat tone versus cutoff; what is evaluated and what is not (D-2)

1. **Question.** How does the filtered SNR (R6.0-06) of a CW Doppler tone depend on the low-pass cutoff, and which
   SNRs can Stage 6 evaluate at all?
2. **Prediction.** Tone at $f_D$ = 40 Hz, peak amplitude 1 µV at the mixer IF port (EXAMPLE); white noise at the mixer
   (the F4.1 CW levels: converted $2g^2S_0=10^{-16}$ V²/Hz with band edge $W$ = 200 Hz, additive $2\cdot10^{-17}$ V²/Hz)
   plus $e_n$ = 3 nV/√Hz; Butterworth-4 LPF, gain 1. $\mathrm{SNR}=|H(f_D)|^2|c|^2/2\,/\,(\sum e^2B_n)$ with
   $B_n=1.0262f_c$: for $f_c\gg f_D$ the SNR falls by 10 dB per decade of $f_c$; for $f_c<f_D$ the tone is cut
   ($-80$ dB/dec): the maximum lies near $f_c\approx f_D$–$2f_D$. For a swept LO (FMCW) the converted RF noise is not
   derived in 6.4a/6.4b: an SNR with additive noise only must be labelled as such and is **not** the total receiver
   SNR (D-2); an SNR that includes swept-LO converted noise and a CW-respiration SNR are **NOT EVALUATED**.
3. **Axes, units.** $x$: $f_c$ (Hz, log); $y$: SNR (dB) at the chain output, powers referred to $R_\mathrm{IF}$.
4. **Meaning.** Ratio of the steady-state tone power to the noise variance at the chain output (partial: the noise
   categories included are listed).
5. **Comparison.** 6.4b `filtered_snr` vs the notebook closed form at every cutoff.
""")

code(r"""
t0_ = time.time()
FD43, C43, R_IF43 = 40.0, 1.0e-6 + 0j, 50.0                     # EXAMPLE tone and IF reference resistance
S_conv, S_add, EN43 = 2 * g4 ** 2 * S0_4, E2_4, 3.0e-9
def srcs43(chain, with_conv=True):
    s = [NP.WhiteNoiseSource('additive IF', 'mixer', math.sqrt(S_add), 'additive_if'), NP.amplifier_source(chain)]
    if with_conv:
        s.append(NP.WhiteNoiseSource('converted RF (CW LO)', 'mixer', math.sqrt(S_conv), 'converted_rf', band_edge_hz=W4))
    return tuple(s)
fcs = np.logspace(np.log10(15.0), np.log10(3000.0), 25)
snr_m, snr_o = [], []
for fc in fcs:
    ch = CAS.IFChain(lpf=F.design('butterworth', 4, float(fc)), e_n_v_per_sqrt_hz=EN43)
    r_ = NP.filtered_snr(ch, case='tone', lo='cw', r_if_ohm=R_IF43, noise=srcs43(ch), f_b_hz=FD43, amplitude_v=C43)
    snr_m.append(r_.snr_db)
    Hf = abs(SpRef(('butterworth', 4, float(fc), 'lowpass', None)).H(FD43)[0])
    snr_o.append(10 * math.log10(Hf ** 2 * abs(C43) ** 2 / 2 / ((S_conv + S_add + EN43 ** 2) * bn_butter(4, fc))))
snr_m, snr_o = np.array(snr_m), np.array(snr_o)
chB = CAS.IFChain(lpf=F.design('butterworth', 4, 80.0), e_n_v_per_sqrt_hz=EN43)
cases = {
    'CW tone (converted + additive + e_n)': NP.filtered_snr(chB, case='tone', lo='cw', r_if_ohm=R_IF43, noise=srcs43(chB),
                                                            f_b_hz=FD43, amplitude_v=C43),
    'FMCW tone, additive-only (swept LO)': NP.filtered_snr(chB, case='tone', lo='swept', r_if_ohm=R_IF43,
                                                           noise=srcs43(chB, with_conv=False), f_b_hz=FD43, amplitude_v=C43),
    'FMCW incl. swept-LO converted noise': NP.filtered_snr(chB, case='swept_lo_converted', lo='swept', r_if_ohm=R_IF43),
    'CW respiration (slow modulation)': NP.filtered_snr(chB, case='cw_respiration', lo='cw', r_if_ohm=R_IF43)}
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.semilogx(fcs, snr_m, color='tab:blue', label='6.4b filtered_snr (CW tone, partial: listed sources)')
ax.semilogx(fcs[::2], snr_o[::2], 'ko', mfc='none', ms=5, label='closed form |H(f_D)|^2 |c|^2/2 / (sum e^2 B_n)')
ax.axvline(FD43, color='0.5', ls=':', label='f_D = 40 Hz')
ax.set_xlabel('LPF cutoff f_c (Hz), Butterworth-4'); ax.set_ylabel('SNR at the chain output (dB)'); ax.grid(alpha=0.3, which='both')
ax.legend(fontsize=7); ax.set_title('F4.3 SYNTHETIC - CW Doppler tone; white-input model (EXAMPLE levels)')
plt.tight_layout(); plt.show()
k_best = int(np.argmax(snr_m))
hi_sl = (snr_m[-1] - snr_m[-6]) / math.log10(fcs[-1] / fcs[-6])
print(f'max SNR {snr_m[k_best]:.2f} dB at f_c = {fcs[k_best]:.1f} Hz; slope over the last decade-part {hi_sl:.2f} dB/decade')
for k_, r_ in cases.items():
    print(f'--- {k_}: status {r_.status}; SNR = {"n/a" if r_.snr_db is None else f"{r_.snr_db:.2f} dB"}')
    print('    label:', r_.snr_label if r_.status == 'EVALUATED' else r_.reason)
print('excluded (CW tone):', cases['CW tone (converted + additive + e_n)'].excluded_noise)
print(f'cell time {time.time() - t0_:.1f} s')
cw_ = cases['CW tone (converted + additive + e_n)']
sw_ = cases['FMCW tone, additive-only (swept LO)']
chk4('F4.3 filtered SNR = closed form |H(f_D)|^2 |c|^2/2 / (sum e^2 B_n) at every cutoff (1e-9 dB)',
     bool(np.max(np.abs(snr_m - snr_o)) <= 1e-9), 'R6.0-06')
chk4('F4.3 SNR maximum between f_D and 3 f_D; -10 dB/decade (within 0.5 dB) for f_c >> f_D',
     FD43 <= fcs[k_best] <= 3 * FD43 and abs(hi_sl + 10.0) <= 0.5, 'prediction 2')
chk4('F4.3 swept-LO additive-only SNR: EVALUATED and labelled additive-noise-only, NOT the total receiver SNR (D-2)',
     sw_.status == 'EVALUATED' and 'additive-noise-only' in sw_.snr_label and 'NOT the total receiver SNR' in sw_.snr_label, 'D-2')
chk4('F4.3 swept-LO converted and CW-respiration SNRs: NOT EVALUATED with a reason and no number',
     all(cases[k].status == 'NOT EVALUATED' and cases[k].snr is None and cases[k].reason
         for k in ('FMCW incl. swept-LO converted noise', 'CW respiration (slow modulation)')), 'D-2, R6.0-06')
chk4('F4.3 excluded noise listed on the CW SNR: 1/f (D-4), TX/LO phase noise and leakage-path noise (L5-09)',
     any('1/f' in x for x in cw_.excluded_noise) and any('phase noise' in x for x in cw_.excluded_noise)
     and any('leakage' in x for x in cw_.excluded_noise), 'D-2, D-4, L5-09')
""")

md(r"""
6. **Interpretation.** Narrowing the low-pass towards the tone raises the SNR (less noise bandwidth) until the filter
   starts to cut the tone itself; the best cutoff sits just above the tone frequency. For an FMCW (swept) LO the same
   machinery gives only an **additive-noise-only** SNR: the converted RF noise of a swept LO is not derived here
   (optional 6.4c is a separate increment and is not used in this part), so such a number is the SNR against the listed
   sources only; adding the missing noise can only lower it. It is not a receiver SNR.
7. **Artifacts, assumptions, limits.** White-input model: the converted noise is band-limited to $W$ = 200 Hz, so for
   $f_c>W$ the white model overstates it (the label states the white-approximation fraction); steady state; the tone
   amplitude and densities are EXAMPLE values on a scaled scene.
8. **Justified:** a partial SNR with its included and excluded noise categories. **Not justified:** a total receiver
   SNR, a detection probability (Stage 8), a respiration SNR (a phase-domain quantity, Stage 8).

**D-4 note (flicker noise and biosignal bands).** 1/f (flicker) noise of the mixer and of the IF amplifier is
**excluded** from every noise result of Parts 3–4. In a CW homodyne receiver the respiration (≈ 0.1–0.5 Hz,
EXAMPLE) and heartbeat (≈ 1–2 Hz, EXAMPLE) components lie at very low IF frequencies, where flicker noise is
significant (plan D4.3: below ≈ 100 kHz in homodyne receivers, Skolnik sec. 3.10, Jankiraman sec. 7.2.3). The white
noise variances and SNRs shown here therefore **understate** the low-frequency noise of such a receiver by an
**UNKNOWN** amount; they are not a noise floor for respiration or heartbeat sensing.

9. **Conceptual question.** If a real amplifier had a flicker corner at 1 kHz, how would the optimum cutoff of this
   figure change for a 40 Hz tone?
""")

md(r"""
## Check block (Part 4)
""")

code(r"""
for c_ in checks4: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks4), 'checks (Part 4)')
print(f'Part 4 execution time {time.time() - T_PART4:.1f} s')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks4) else 'SOME CHECKS FAILED')
assert all(c_[1] == 'PASS' for c_ in checks4), 'a Part 4 check failed'
""")

md(r"""
## Part 4 summary

| Topic | Status (SYNTHETIC) |
|---|---|
| Output PSD and variance per source (mixer noise of a CW LO, additive IF, amplifier $e_n$), $B_n$ one-sided and $\beta_n$ two-sided (6.4a) | shown against scipy quadrature and closed forms; truncation refusal (R6.0-12) shown |
| One observable realization (signal + noise, seed shown), REST-start variance growth, Monte Carlo statistics (6.4b) | shown; Gaussianity is a PROJECT ASSUMPTION of the paths only |
| Filtered SNR (R6.0-06): CW tone evaluated (partial, sources listed); FMCW additive-only labelled; swept-LO converted and CW respiration NOT EVALUATED (D-2) | shown |
| Excluded | 1/f noise (D-4), TX/LO phase noise and leakage-path noise (L5-09), mixer nonlinearity, swept-LO converted noise (optional 6.4c, not used here) |
| **Not in Part 4** | sampling and noise folding (Part 5 predicts the fold fraction only), I/Q noise covariance plots, a total receiver SNR, detection, any laboratory value |
""")

# ================================================================================================================
# PART 5 (6.5): the anti-alias filter as an analog filter; ideal-sampler demonstration
# ================================================================================================================
md(r"""
# NB-C2 Part 5: the anti-alias filter (6.5)

**Chain.** IF chain whose last low-pass section acts as the anti-alias filter (AAF) → an **ideal instantaneous
sampler** at a parametric rate $f_s$ (EXAMPLE; the laboratory ADC is UNKNOWN). 6.5 (`fmcwsim/if_aaf.py`) predicts
where every out-of-band component would land after sampling (alias table), the maximum beat $f_{b,\max}$, the white
noise that would fold, and the requirement trade-off; the only sampling performed is the ideal-sampler demonstration
(no quantization, jitter, aperture, full scale or clipping: those are Stage 7).

**Questions of Part 5.**
1. How strongly must a beyond-range echo be attenuated, versus AAF order, for a parametric $f_s$? (F5.1, plan F8)
2. Where do the scene's out-of-band components land, what is $f_{b,\max}$, and how much white noise would fold? (F5.2)
3. Why is a digital filter after the sampler **not** an anti-alias filter? (F5.3)

**Status.** 6.5: implemented, independently reviewed, findings resolved; **NOT formally accepted**. Every number is
**SYNTHETIC** (scaled scene, EXAMPLE filters and rates); executed locally only (Colab not run).
""")

code(r"""
# ---- Part 5 set-up ----
from fmcwsim import if_aaf as AA
T_PART5 = time.time()
checks5 = []
def chk5(name, ok, ref):
    checks5.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
R_MAX5 = 2.0                                     # declared range of interest (m, scaled scene, EXAMPLE)
TMAX5 = 2 * R_MAX5 / C3
FC5 = 2000.0                                     # AAF cutoff (EXAMPLE, ~1.2 f_b,max)
print('6.5 label:', AA.LABEL, '|', AA.NOT_EQUIVALENT_NOTE)
""")

# ------------------------------------------------------------------------------------------------ F5.1
md(r"""
## F5.1 Alias attenuation of a beyond-range echo versus AAF order, for a parametric $f_s$ (plan experiment F8)

1. **Question.** A target beyond the range of interest (4 m, range of interest 2 m, scaled sawtooth) produces a beat
   above $f_{b,\max}$. How much does a Butterworth AAF of order $n$ ($f_c$ = 2 kHz, EXAMPLE) attenuate it, where does it
   land after an ideal sampler at $f_s$ = 4, 5 or 8 kHz (EXAMPLE), and what $f_s$ does each order need?
2. **Prediction.** $f_{b,\max}=S(\tau_{\max}+\tau_{rx}-\tau_{lo})$ = 1660 Hz; echo beat $S(\tau_e+\tau_{rx}-\tau_{lo})$
   = 3260 Hz. Ideal sampler: alias $|f-kf_s|$ folded into $[0,f_s/2]$: 740 Hz at 4 kHz (**inside** the band of
   interest — it would look like a target at about 0.85 m), 1740 Hz at 5 kHz (outside the band, just above
   $f_{b,\max}$), 3260 Hz at 8 kHz (not aliased). Butterworth attenuation $10\log_{10}(1+(f/f_c)^{2n})$ dB: ≈ 9.1 dB
   ($n$ = 2), 17 dB ($n$ = 4), 34 dB ($n$ = 8) at 3260 Hz — the attenuation does not depend on $f_s$; $f_s$ decides
   where the residue lands. Requirement (40 dB at the lowest aliasing frequency $f_s-f_{b,\max}$, ≤ 1 dB droop at
   $f_{b,\max}$): $f_{s,\min}=f_{b,\max}(1+x_\mathrm{stop}/x_\mathrm{droop})$, $x=(10^{a/10}-1)^{1/2n}$.
3. **Axes, units, plane.** (a) order $n$ vs aliased amplitude at the chain output (V, log), plane: mixer IF port →
   chain output; (b) order $n$ vs $f_{s,\min}$ (Hz, log).
4. **Meaning.** Steady-state peak amplitude of the echo after the AAF, which an ideal sampler would place at the alias
   frequency.
5. **Comparison.** 6.5 `alias_table` and `design_aaf_requirements` vs scipy `freqs_zpk` and the Butterworth closed
   forms; the echo amplitude and frequency from a Stage 5 record of the 4 m target (tone fit).
""")

code(r"""
t0_ = time.time()
fbm_cf = S3 * (TMAX5 + TRX3 - TLO3)
bb5 = AA.fb_max(S3, TMAX5, tau_rx_s=TRX3, tau_lo_s=TLO3)
R_E5 = 4.0
tau_e5 = 2 * R_E5 / C3
fe_cf = S3 * (tau_e5 + TRX3 - TLO3)
# Stage 5 record of the 4 m target on the third up-ramp: echo on the ramp from 24.5 + 0.25 + 8 ms = 32.75 ms
t51 = 33.0e-3 + 2.0 ** -19 * np.arange(720)
r51 = st5(SAW3, [s3.TargetSpec(R_E5)], t51)
c51, _ = ls_tones(t51 - t51[0], np.asarray(r51.difference_v), np.array([TWO_PI * fe_cf]))
fit51 = float(np.max(np.abs(np.asarray(r51.difference_v) - np.real(c51[0] * np.exp(1j * TWO_PI * fe_cf * (t51 - t51[0]))))))
A_E5 = float(abs(c51[0]))
echo5 = AA.beyond_range_echo('echo at 4 m', S3, tau_e5, A_E5, tau_max_s=TMAX5, tau_rx_s=TRX3, tau_lo_s=TLO3)
# reference: the weakest in-range target (2 m) on the same model, amplitude ~ 1/R^2 (constant aperture)
A_2M = A_E5 * (R_E5 / R_MAX5) ** 2
FS5 = (4000.0, 5000.0, 8000.0)
ORD5 = np.arange(1, 9)
att5, att_sp, land5 = [], [], {}
for n in ORD5:
    ch = CAS.IFChain(lpf=F.design('butterworth', int(n), FC5))
    rows_ = [AA.alias_table(ch, fs, (echo5,), (0.0, bb5.fb_max_hz)).rows[0] for fs in FS5]
    att5.append(rows_[0].attenuation_db)
    att_sp.append(-20 * math.log10(abs(SpRef(('butterworth', int(n), FC5, 'lowpass', None)).H(fe_cf)[0])))
    land5[int(n)] = [(r_.alias_frequency_hz, r_.aliased_into_band, r_.lands_in_band, r_.aliased_amplitude_v) for r_ in rows_]
att5, att_sp = np.array(att5), np.array(att_sp)
req5 = AA.design_aaf_requirements('butterworth', tuple(int(n) for n in ORD5), bb5.fb_max_hz, 40.0, 1.0, fs_hz=FS5)
fsmin = np.array([q.fs_min_hz for q in req5.requirements])
xd = (10 ** (1.0 / 10) - 1) ** (1 / (2 * ORD5)); xs_ = (10 ** (40.0 / 10) - 1) ** (1 / (2 * ORD5))
fsmin_cf = bb5.fb_max_hz * (1 + xs_ / xd)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].semilogy(ORD5, A_E5 * 10 ** (-att5 / 20), 'b-o', label='echo amplitude after the AAF (6.5 alias_table)')
ax[0].semilogy(ORD5, A_E5 * 10 ** (-att_sp / 20), 'k+', ms=12, label='scipy |H(f_e)| A')
ax[0].axhline(A_2M, color='tab:green', ls='--', label='in-range target at 2 m (same model, ~1/R^2)')
ax[0].axhline(A_2M * 1e-2, color='tab:red', ls=':', label='40 dB below it (EXAMPLE criterion)')
ax[0].set_xlabel('Butterworth AAF order n (f_c = 2 kHz)'); ax[0].set_ylabel('V (peak, chain output)'); ax[0].grid(alpha=0.3, which='both')
ax[0].legend(fontsize=7)
ax[0].set_title('(a) echo at 4 m (f = 3260 Hz): lands at 740 Hz in band for f_s = 4 kHz')
ax[1].semilogy(ORD5, fsmin, 'b-o', label='f_s,min (6.5 design_aaf_requirements)')
ax[1].semilogy(ORD5, fsmin_cf, 'k+', ms=12, label='closed form f_b,max (1 + x_stop / x_droop)')
for fs in FS5:
    ax[1].axhline(fs, color='0.6', ls=':', lw=0.8)
ax[1].axhline(2 * bb5.fb_max_hz, color='tab:red', ls='--', lw=0.8, label='Nyquist minimum 2 f_b,max')
ax[1].set_xlabel('Butterworth AAF order n'); ax[1].set_ylabel('minimum f_s (Hz)'); ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=7)
ax[1].set_title('(b) 40 dB alias attenuation, 1 dB droop at f_b,max (dotted: f_s = 4, 5, 8 kHz)')
fig.suptitle('F5.1 SYNTHETIC - predictions for an ideal sampler (no sampling performed); scaled scene, EXAMPLE AAF and f_s', fontsize=9)
plt.tight_layout(); plt.show()
print(f'f_b,max = {bb5.fb_max_hz:.3f} Hz (closed form {fbm_cf:.3f}), status {bb5.status}; echo beat {echo5.f_lo_hz:.3f} Hz '
      f'(closed form {fe_cf:.3f}); Stage 5 echo amplitude {A_E5:.4f} V (tone fit residual {fit51:.1e} V)')
print(f"{'n':>2s} {'atten dB':>9s} {'scipy dB':>9s}  " + '  '.join(f'f_s={fs / 1e3:.0f}k: alias / in band' for fs in FS5) + f"  {'f_s,min':>9s}")
for i, n in enumerate(ORD5):
    print(f'{n:2d} {att5[i]:9.3f} {att_sp[i]:9.3f}  ' + '  '.join(f'{a_:8.1f} Hz / {str(b_):5s}      ' for a_, b_, _, _ in land5[int(n)])
          + f'  {fsmin[i]:9.1f}')
print(f'cell time {time.time() - t0_:.1f} s')
chk5('F5.1 f_b,max = S (tau_max + tau_rx - tau_lo) = 1660 Hz (closed form, 1e-12 rel); Nyquist minimum = 2 f_b,max',
     abs(bb5.fb_max_hz / fbm_cf - 1) <= 1e-12 and abs(fbm_cf - 1660.0) <= 1e-9 and bb5.nyquist_rate_min_hz == 2 * bb5.fb_max_hz, 'D5 (c)')
chk5('F5.1 echo beat = S (tau_e + tau_rx - tau_lo) = 3260 Hz; the Stage 5 record is one tone at that frequency (fit residual <= 1e-9 V)',
     abs(echo5.f_lo_hz / fe_cf - 1) <= 1e-12 and abs(fe_cf - 3260.0) <= 1e-9 and fit51 <= 1e-9, 'R6.0-20; Stage 5')
chk5('F5.1 attenuation_db = -20 log10 |scipy H(f_e)| for n = 1..8 (1e-9 dB) and increases with n',
     bool(np.max(np.abs(att5 - att_sp)) <= 1e-9) and bool(np.all(np.diff(att5) > 0)), 'D5 (a)')
chk5('F5.1 alias frequencies 740 / 1740 / 3260 Hz; aliased into the band only for f_s = 4 kHz (prediction)',
     all(abs(land5[n][0][0] - 740.0) <= 1e-9 and abs(land5[n][1][0] - 1740.0) <= 1e-9 and abs(land5[n][2][0] - 3260.0) <= 1e-9
         and [x[1] for x in land5[n]] == [True, False, False] for n in land5), 'ideal sampler folding')
chk5('F5.1 aliased amplitude = |scipy H(f_e)| A (1e-12 relative)',
     all(abs(land5[int(n)][0][3] / (A_E5 * 10 ** (-att_sp[i] / 20)) - 1) <= 1e-9 for i, n in enumerate(ORD5)), 'D5 (a)')
chk5('F5.1 f_s,min = f_b,max (1 + x_stop/x_droop) with the Butterworth closed forms (1e-6 relative), decreasing with n',
     bool(np.max(np.abs(fsmin / fsmin_cf - 1)) <= 1e-6) and bool(np.all(np.diff(fsmin) < 0)), '6.5 requirement pairs')
""")

md(r"""
6. **Interpretation.** The AAF attenuation of the echo grows with order (9.1 dB at $n$ = 2, 34 dB at $n$ = 8 here), but
   whether the residue matters depends on $f_s$: at 4 kHz it aliases to 740 Hz, **inside** the band of interest,
   where it is indistinguishable from a target at ≈ 0.85 m; at 8 kHz it is not aliased at all and a later
   range gate can reject it. Raising the order lowers the $f_s$ needed for a 40 dB guarantee.
7. **Artifacts, assumptions, limits.** Steady-state tone prediction for an ideal sampler (no sampling, quantization or
   jitter here); the echo amplitude uses the scaled constant-aperture model; the 40 dB criterion and $f_s$ values are
   EXAMPLES; a finite ramp spreads every beat by $\approx 1/T_c$ (L6.5-3), not included in the guard.
8. **Justified:** the attenuation and landing frequency of a stated component for a stated $f_s$. **Not justified:**
   an ADC or AAF choice for the laboratory radar (UNKNOWN), any statement about real clutter beyond 2 m.
9. **Conceptual question.** With $f_s$ = 5 kHz the 4 m echo lands at 1740 Hz, just above $f_{b,\max}$: which
   additional guard would you need if targets could move by ±0.2 m?
""")

# ------------------------------------------------------------------------------------------------ F5.2
md(r"""
## F5.2 Alias table of the scene, and the white-noise fold fraction versus $f_s$

1. **Question.** For an EXAMPLE AAF (Butterworth-4, 2 kHz) and $f_s$ = 10 kHz, where do the scene's components land
   (in-range targets, beyond-range echo, sawtooth reset beat, sum region, feedthrough), and what fraction of white
   noise at the AAF input lies above $f_s/2$ and would fold?
2. **Prediction.** In-range beats land directly in band; the 4 m echo lands directly at 3260 Hz (outside the band of
   interest); the reset (transition) beat of the 0.8 m target sweeps $[B-Sd,B]$ = [3300, 4000] Hz but lasts only
   $d$ = 1.75 ms per repetition, shorter than the AAF settling scale, so its steady-state factor is **not** its
   suppression (flagged; a time-domain bound is given instead); the sum region ($[2f_0,2(f_0+B)]$ = 2–10 kHz) is a
   swept band that folds across $[0,f_s/2]$; the feedthrough sweep (1–5 kHz) stays below $f_s/2$ and its lower part
   ($\le f_{b,\max}$) is **directly** in band. Fold fraction $\int_{f_s/2}^\infty|H|^2/\int_0^\infty
   |H|^2$ for a Butterworth-$n$ AAF decays as $f_s^{\,1-2n}$.
3. **Axes, units.** $x$: $f_s$ (Hz, log); $y$: fold fraction (dimensionless, log); table: frequencies (Hz),
   attenuation (dB re $|G_v|$), aliases (Hz).
4. **Meaning.** Fraction of the one-sided white-noise variance at the chain output that an ideal sampler would fold
   into $[0,f_s/2]$ (a prediction; folding itself is Stage 7).
5. **Comparison.** 6.5 `noise_fold_fraction` vs scipy `quad` of $|H|^2$ (scipy's own design) and the closed form total
   $f_c(\pi/2n)/\sin(\pi/2n)$; alias-table tone rows vs scipy `freqs_zpk`.
""")

code(r"""
t0_ = time.time()
FS52 = 10000.0
CH52 = CAS.IFChain(lpf=F.design('butterworth', 4, FC5), name='EXAMPLE AAF Butterworth-4 2 kHz')
O52 = SpRef(('butterworth', 4, FC5, 'lowpass', None))
# in-range targets of the F3.1 scene (amplitudes from its Stage 5 tone fit) and the components of the 6.5 catalogue
comps = [AA.tone_component(f'target {R:.1f} m', float(f), float(abs(c)), derivation='F3.1 Stage 5 tone fit')
         for R, f, c in zip(R31, FB31, c_in)]
comps.append(echo5)
d08 = 2 * 0.8 / C3 + TRX3 - TLO3
A08 = A_E5 * (R_E5 / 0.8) ** 2                             # 0.8 m target amplitude on the same ~1/R^2 model
comps.append(AA.transition_beat('reset beat, target 0.8 m', BW_3, TC_3, 2 * 0.8 / C3, A08, tau_rx_s=TRX3, tau_lo_s=TLO3,
                                waveform='sawtooth', t_idle_s=TI_3))
A_sum = float(np.nanmax(np.abs(np.asarray(r31.signal.sum_amplitude_v))))
comps.append(AA.sum_component('sum region (F3.1 scene)', F0_3, BW_3, A_sum))
comps.append(AA.feedthrough_component('LO/RF feedthrough (EXAMPLE 0.1 V)', F0_3, BW_3, 0.1))
tab52 = AA.alias_table(CH52, FS52, tuple(comps), (0.0, bb5.fb_max_hz))
print(f"{'component':34s} {'f_lo-f_hi (Hz)':>17s} {'zone':>5s} {'alias (Hz)':>22s} {'atten dB':>9s} {'in band':>8s} {'direct':>7s} {'steady?':>8s} {'burst bound V':>13s}")
for r_ in tab52.rows:
    al = (f'{r_.alias_frequency_hz:.1f}' if r_.is_tone else
          ' U '.join(f'[{a:.0f},{b:.0f}]' for a, b in r_.alias_intervals_hz[:2]) + (' ...' if len(r_.alias_intervals_hz) > 2 else ''))
    print(f'{r_.name:34s} {r_.f_lo_hz:8.1f}-{r_.f_hi_hz:<8.1f} {r_.zone_lo:5d} {al:>22s} {r_.attenuation_db:9.2f} '
          f'{str(r_.aliased_into_band):>8s} {str(r_.direct_in_band):>7s} {str(r_.steady_state_applicable):>8s} {r_.burst_output_bound_v:13.3e}')
# fold fraction vs f_s for n = 2, 4, 8 (module) and scipy oracle
fsg = np.logspace(np.log10(4.5e3), np.log10(2e5), 14)
ff = {}
for n in (2, 4, 8):
    ch = CAS.IFChain(lpf=F.design('butterworth', n, FC5))
    o = SpRef(('butterworth', n, FC5, 'lowpass', None))
    tot = bn_butter(n, FC5)
    mod = np.array([AA.noise_fold_fraction(ch, fs).fold_fraction for fs in fsg])
    orc = np.array([sint.quad(lambda f: float(np.abs(o.H(f)[0]) ** 2), fs / 2, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0] / tot
                    for fs in fsg])
    ff[n] = (mod, orc)
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for n, col in ((2, 'tab:orange'), (4, 'tab:blue'), (8, 'tab:green')):
    ax.loglog(fsg, ff[n][0], color=col, label=f'Butterworth-{n} AAF (6.5)')
    ax.loglog(fsg, ff[n][1], 'k+', ms=7)
ax.loglog([], [], 'k+', label='scipy quad / closed-form total')
ax.axvline(2 * bb5.fb_max_hz, color='tab:red', ls='--', lw=0.8, label='2 f_b,max')
ax.set_xlabel('sampling rate f_s (Hz, ideal sampler, EXAMPLE)'); ax.set_ylabel('fold fraction (one-sided white input)')
ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=7)
ax.set_title('F5.2 SYNTHETIC - white noise above f_s/2 that would fold (prediction; folding is Stage 7)', fontsize=9)
plt.tight_layout(); plt.show()
slopes = {n: math.log10(ff[n][0][-1] / ff[n][0][-2]) / math.log10(fsg[-1] / fsg[-2]) for n in ff}
print('high-f_s log-log slopes of the fold fraction:', {n: round(v, 3) for n, v in slopes.items()}, '(prediction 1 - 2n)')
print(f'cell time {time.time() - t0_:.1f} s')
rw = {r_.name: r_ for r_ in tab52.rows}
chk5('F5.2 fold fraction = scipy quad of the tail / closed-form total (1e-7 relative), n = 2, 4, 8, every f_s',
     all(bool(np.all(np.abs(ff[n][0] / ff[n][1] - 1) <= 1e-7)) for n in ff), '6.5 noise_fold_fraction; D5 (b)')
chk5('F5.2 fold fraction decays as f_s^(1 - 2n) at high f_s (log-log slope within 0.05)',
     all(abs(slopes[n] - (1 - 2 * n)) <= 0.05 for n in slopes), 'prediction 2')
chk5('F5.2 in-range targets land directly in band (not aliased); tone attenuation = -20 log10 |scipy H| (1e-9 dB)',
     all(rw[f'target {R:.1f} m'].direct_in_band and not rw[f'target {R:.1f} m'].aliased_into_band
         and abs(rw[f'target {R:.1f} m'].attenuation_db + 20 * math.log10(abs(O52.H(f)[0]))) <= 1e-9 for R, f in zip(R31, FB31)), 'D5 (a)')
chk5('F5.2 echo at 4 m: not aliased at f_s = 10 kHz and outside the band of interest',
     (not rw['echo at 4 m'].aliased_into_band) and (not rw['echo at 4 m'].lands_in_band) and abs(rw['echo at 4 m'].alias_frequency_hz - fe_cf) <= 1e-9,
     'prediction 2')
rb = rw['reset beat, target 0.8 m']
chk5('F5.2 reset beat: band [B - S d, B] = [3300, 4000] Hz, burst of d = 1.75 ms flagged (steady state NOT applicable, finite burst bound)',
     abs(rb.f_lo_hz - (BW_3 - S3 * d08)) <= 1e-9 and abs(rb.f_hi_hz - BW_3) <= 1e-9 and abs(rb.duration_s - d08) <= 1e-15
     and (not rb.steady_state_applicable) and np.isfinite(rb.burst_output_bound_v), 'R6.0-16; 6.5 3.5a')
rf_ = rw['LO/RF feedthrough (EXAMPLE 0.1 V)']
chk5('F5.2 sum region [2 f0, 2 (f0 + B)] folds into the band of interest; feedthrough [f0, f0 + B] below f_s/2 is directly in band, not aliased',
     abs(rw['sum region (F3.1 scene)'].f_lo_hz - 2 * F0_3) <= 1e-9 and abs(rw['sum region (F3.1 scene)'].f_hi_hz - 2 * (F0_3 + BW_3)) <= 1e-9
     and rw['sum region (F3.1 scene)'].aliased_into_band and abs(rf_.f_lo_hz - F0_3) <= 1e-9 and abs(rf_.f_hi_hz - F0_3 - BW_3) <= 1e-9
     and rf_.direct_in_band and not rf_.aliased_into_band, 'D5 (a); prediction 2')
""")

md(r"""
6. **Interpretation.** The table separates three situations: components that are already in band (targets: no AAF
   can or should remove them, and the lower part of the feedthrough sweep is in band directly too: no AAF removes it),
   components that are out of band and fold (the sum region): only the AAF attenuation before the sampler protects
   the band, and short bursts (the sawtooth reset beat), for which the steady-state $|H|$ is the wrong number and a time-domain bound is reported instead. The
   white-noise fold fraction falls steeply with $f_s$ and with the order ($f_s^{1-2n}$).
7. **Artifacts, assumptions, limits.** Band rows use a grid minimum of the attenuation (ESTIMATED); the burst bound is
   per isolated burst; the feedthrough amplitude is an EXAMPLE; the fold fraction is for white input at one plane only
   (1/f excluded, D-4); no sampling is performed.
8. **Justified:** where each component would land for an ideal sampler at this $f_s$. **Not justified:** a choice of
   $f_s$ for the laboratory ADC (UNKNOWN), any statement about quantization or jitter (Stage 7).
9. **Conceptual question.** Why does the sawtooth reset beat need a time-domain bound while the 4 m echo does not?
""")

# ------------------------------------------------------------------------------------------------ F5.3
md(r"""
## F5.3 Ideal-sampler demonstration: digital filtering after sampling is NOT anti-aliasing

1. **Question.** If the 3260 Hz echo reaches an ideal sampler at $f_s$ = 4 kHz, can a digital filter applied to the
   samples remove it?
2. **Prediction.** (a) The samples of $A\cos(2\pi\,3260\,t)$ at $t_k=k/f_s$ equal those of a true in-band tone at the
   alias $|3260-4000|$ = 740 Hz (zone 2, inverted phase) to rounding. (b) An analog AAF before the sampler multiplies
   the echo by $|H(3260)|=1/\sqrt{1+(3260/2000)^{8}}$ = 0.140 (Butterworth-4, 2 kHz; closed form of the Butterworth
   magnitude) and the samples then show a 740 Hz tone of that amplitude.
   (c) Any digital filter acting on the samples gives **identical** outputs for the aliased echo and for the true
   740 Hz tone: its discrimination is 0 dB, whereas the analog AAF discriminates by $20\log_{10}(|H(740)|/|H(3260)|)$
   ≈ 17 dB.
3. **Axes, units.** $t$ (ms) vs V; markers = samples.
4. **Meaning.** Instantaneous voltages and ideal samples (SYNTHETIC; no quantization).
5. **Comparison.** Notebook samples of the two cosines; scipy `lfilter` on the sample sequences; scipy `freqs_zpk`
   for $|H|$; the steady-state analog response with a residue-tail allowance.

**Statement (binding, 6.5):** digital filtering after sampling is **NOT** equivalent to analog anti-aliasing: the
samples of an aliased out-of-band component equal those of a true in-band tone at the alias frequency, so any digital
filter gives equal outputs for both; only an analog filter before the sampler attenuates the out-of-band component.
""")

code(r"""
t0_ = time.time()
FS53, N53 = 4000.0, 48
dm = AA.aliasing_demo(CAS.IFChain(lpf=F.design('butterworth', 4, FC5)), fe_cf, 1.0, FS53, N53)
tk = np.asarray(dm.t_s)
x_out = np.cos(TWO_PI * fe_cf * tk)                              # notebook samples of the out-of-band tone
fa53 = abs(fe_cf - FS53 * round(fe_cf / FS53))
x_al = np.cos(TWO_PI * fa53 * (tk - tk[0]) - TWO_PI * fe_cf * tk[0])  # inverted zone: phase -theta0 ... at k = 0 equal
x_al_mod = np.asarray(dm.samples_alias_tone_v)
yd_out = signal.lfilter(dm.digital_b, dm.digital_a, x_out)
yd_al = signal.lfilter(dm.digital_b, dm.digital_a, x_al_mod)
Hf, Ha = O52.H(fe_cf)[0], O52.H(fa53)[0]
y_ss = np.abs(Hf) * np.cos(TWO_PI * fe_cf * tk + np.angle(Hf))   # steady-state analog response at the sample instants
allow53 = 1.0 * O52.theta(tk) + 1e-9                                # rest-start transient <= sup|u| int_t^inf |h| (scipy)
tf = np.linspace(tk[0], tk[-1], 4000)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(tf * 1e3, np.cos(TWO_PI * fe_cf * tf), color='0.75', lw=0.6, label='out-of-band tone 3260 Hz (continuous)')
ax[0].plot(tf * 1e3, np.cos(TWO_PI * fa53 * (tf - tk[0]) - TWO_PI * fe_cf * tk[0]), color='tab:green', lw=0.8, label='in-band tone 740 Hz')
ax[0].plot(tk * 1e3, dm.samples_unfiltered_v, 'ko', ms=4, label='ideal samples (both tones)')
ax[0].set_xlim(tk[0] * 1e3, tk[16] * 1e3); ax[0].set_xlabel('t (ms)'); ax[0].set_ylabel('V'); ax[0].legend(fontsize=7)
ax[0].set_title('(a) identical samples'); ax[0].grid(alpha=0.3)
ax[1].plot(tk * 1e3, dm.analog_output_samples_v, 'bo', ms=4, label='analog AAF then sampler (6.5)')
ax[1].plot(tk * 1e3, y_ss, 'k+', ms=8, label='|H(f)| cos(2 pi f t + arg H) (scipy)')
ax[1].set_xlabel('t (ms)'); ax[1].set_ylabel('V'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
ax[1].set_title(f'(b) analog AAF: amplitude |H(3260 Hz)| = {abs(Hf):.4f}')
ax[2].plot(np.arange(N53), dm.digital_output_alias_v, 'r-', label='digital filter on the aliased echo samples')
ax[2].plot(np.arange(N53), dm.digital_output_true_v, 'k--', label='digital filter on a true 740 Hz tone')
ax[2].set_xlabel('sample index k'); ax[2].set_ylabel('V'); ax[2].legend(fontsize=7); ax[2].grid(alpha=0.3)
ax[2].set_title('(c) digital filter after sampling: identical outputs')
fig.suptitle('F5.3 SYNTHETIC - ideal sampler demonstration (quantization and ADC effects are Stage 7); EXAMPLE AAF, f_s, digital filter', fontsize=9)
plt.tight_layout(); plt.show()
print(f'alias {dm.alias_hz:.3f} Hz (zone {dm.zone}, inverted {dm.inverted}); analog discrimination {dm.analog_discrimination_db:.3f} dB '
      f'(scipy {20 * math.log10(abs(Ha) / abs(Hf)):.3f}); digital discrimination {dm.digital_discrimination_db:.2e} dB')
print('statement:', dm.not_equivalent_note)
print(f'cell time {time.time() - t0_:.1f} s')
chk5('F5.3 (a) samples of the 3260 Hz tone = samples of the 740 Hz alias tone (notebook cosines, 1e-11) and = module sequences',
     abs(dm.alias_hz - 740.0) <= 1e-9 and dm.zone == 2 and dm.inverted and float(np.max(np.abs(x_out - x_al))) <= 1e-11
     and float(np.max(np.abs(np.asarray(dm.samples_unfiltered_v) - x_out))) <= 1e-12 and float(np.max(np.abs(x_al_mod - x_out))) <= 1e-11,
     '6.5 3.11 (a)')
chk5('F5.3 (b) analog AAF samples = |H| cos(2 pi f t + arg H) within the rest-transient allowance (scipy residue tail)',
     bool(np.all(np.abs(np.asarray(dm.analog_output_samples_v) - y_ss) <= allow53)) and abs(dm.h_magnitude - abs(Hf)) <= 1e-12, '6.5 3.11 (b)')
chk5('F5.3 (c) digital outputs (scipy lfilter) identical for the aliased echo and the true tone (1e-11); module outputs = lfilter',
     float(np.max(np.abs(yd_out - yd_al))) <= 1e-11 and float(np.max(np.abs(np.asarray(dm.digital_output_alias_v) - yd_out))) <= 1e-12
     and float(np.max(np.abs(np.asarray(dm.digital_output_true_v) - yd_al))) <= 1e-12, '6.5 3.11 (c)')
chk5('F5.3 discrimination: digital 0 dB (|.| <= 1e-9), analog = 20 log10(|H(740)|/|H(3260)|) (scipy, 1e-9 dB) ~ 17 dB',
     abs(dm.digital_discrimination_db) <= 1e-9 and abs(dm.analog_discrimination_db - 20 * math.log10(abs(Ha) / abs(Hf))) <= 1e-9
     and 15 < dm.analog_discrimination_db < 19, 'prediction 2')
chk5('F5.3 the NOT-equivalent statement is carried by the result', 'NOT equivalent' in dm.not_equivalent_note, 'binding statement (6.5)')
chk5('F5.3 prediction 2(b): |H(3260)| = 1/sqrt(1 + (3260/2000)^8) = 0.140 to 3 decimals (closed form vs scipy, 1e-12)',
     abs(abs(Hf) - 1.0 / math.sqrt(1.0 + (fe_cf / FC5) ** 8)) <= 1e-12 and round(abs(Hf), 3) == 0.140, 'prediction 2 (RFE-06)')
""")

md(r"""
6. **Interpretation.** After the sampler the aliased echo and a genuine in-band tone are the **same numbers**; no
   digital operation on the samples can tell them apart. Only an analog filter **before** the sampler acts on the
   echo at its true frequency. A digital filter after a fast sampler (oversampling, decimation) is legitimate only
   because the analog AAF and the high $f_s$ have already prevented the folding.
7. **Artifacts, assumptions, limits.** Ideal instantaneous sampler, no quantization, jitter, aperture or clipping
   (Stage 7); one EXAMPLE first-order digital IIR; the analog response starts from rest well before the first sample.
8. **Justified:** the statement above (an identity of the sample values). **Not justified:** any performance number
   of a laboratory ADC (UNKNOWN).
9. **Conceptual question.** You sample at 40 kHz with a weak analog AAF and then decimate digitally to 4 kHz. Where
   must the strong attenuation of the 3260 Hz echo happen, and why is that legitimate here but not in (c)?
""")

md(r"""
## Check block (Part 5)
""")

code(r"""
for c_ in checks5: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks5), 'checks (Part 5)')
print(f'Part 5 execution time {time.time() - T_PART5:.1f} s')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks5) else 'SOME CHECKS FAILED')
assert all(c_[1] == 'PASS' for c_ in checks5), 'a Part 5 check failed'
""")

md(r"""
## Part 5 summary

| Topic | Status (SYNTHETIC) |
|---|---|
| $f_{b,\max}$, alias frequencies and zones, alias table with beyond-range echo, reset (transition) beat, sum region, feedthrough (6.5) | predictions for an ideal sampler at a parametric $f_s$ (EXAMPLE); bursts flagged with a time-domain bound |
| AAF requirement trade-off ($f_{s,\min}$ vs order) and white-noise fold fraction | shown against Butterworth closed forms and scipy quadrature |
| Ideal-sampler demonstration | shown; **digital filtering after sampling is NOT equivalent to analog anti-aliasing** |
| **Not in Part 5** | quantization, jitter, aperture, full scale, clipping, any ADC model (Stage 7); FFT, detection (Stage 8); laboratory AAF and ADC (UNKNOWN) |
""")

# ================================================================================================================
# PART 6 (wave 2, after 6.6, 2026-11-26): the integrated Stage 6 chain through fmcwsim/stage6.py simulate. Appended
# at the Part 5 insertion point; Parts 1-5 cells unchanged (only the placeholder cell and the final status cell of
# Parts 3-5 are replaced). Part 6 depends on the Part 1 and Part 3 set-up cells only (st5-style configuration objects,
# SpRef, ls_tones). Notebook-side oracles: scipy designs / residues / freqs_zpk, closed forms, quad.
# ================================================================================================================
md(r"""
# NB-C2 Part 6: the integrated Stage 6 chain (6.6, `stage6.simulate`)

**Chain.** Stage 5 mixer output (accepted) → IF chain (6.1 sections, R6.0-15 topology) → noise statistics at the
chain output (6.4a) → filtered SNR (6.4b, R6.0-06) → one seeded observable realization (6.4b) → anti-alias analysis
for a declared $f_s$ (6.5). One entry point, `stage6.simulate(config, t)`, **composes** the blocks of Parts 2–5 without
changing them: it contains no scientific algorithm of its own (no new bound, transfer or statistic). It picks the block
for each output from a **route table**, refuses every combination that no block supports (naming it), and refuses
every parameter that the routed blocks would silently ignore (Stage 5 rule C6).

**Questions of Part 6.**
1. On one representative scene, does the integrated chain give exactly what the blocks give when called directly, and
   does the result agree with independent predictions? (F6.1 deterministic IF through two routes)
2. What are the noise variance, the filtered SNR and one realization of the observable IF of that scene, and what is
   each of them (expected value, realization, partial SNR)? (F6.2)
3. Where would the scene's out-of-band components land after an ideal sampler at $f_s$, and how much white noise would
   fold? (F6.3)
4. Do the limiting cases behave as they must (unity chain, wide low-pass, two implementations of the same filter)?
   (F6.4)
5. Which block produces each output for each kind of scene, which combinations are refused, and what is the kind of
   every output (deterministic / bound / estimate / realization / NOT EVALUATED)? (route table, kinds table)

**Status (read before the figures).**
* 6.6 is implemented, verified by its own tests with independent oracles and focused mutation, independently reviewed
  (`docs/reviews/6.6_focused_review.md`: ACCEPT WITH CHANGES, 0 BLOCKER / 0 MAJOR / 4 MINOR / 4 NOTE) and its findings
  resolved. It is **NOT formally accepted**; neither are 6.2b–6.5. Only 6.1 and 6.2a are formally accepted.
* Scaled teaching scene (kHz carrier, $c=1000$ m/s, the Part 2–3 EXAMPLE chain): **not a physical radar**. Every filter,
  density and rate is an EXAMPLE; the laboratory IF chain, noise and ADC are UNKNOWN. Every number is **SYNTHETIC**.
* Executed **locally** (headless); execution in Colab has **not** been run or confirmed.
""")

code(r"""
# ---- Part 6 set-up: the representative scene and the Stage 6 configuration (EXAMPLE values) ----
import dataclasses
from fmcwsim import stage6 as S6, if_chain as IC, if_noise as NA, if_noise_paths as NB, if_aaf as AA
from fmcwsim import mixer_noise as mn
T_PART6 = time.time()
checks6 = []
def chk6(name, ok, ref):
    checks6.append((name, 'PASS' if bool(ok) else 'FAIL', ref))
H6 = 2.0 ** -19                                   # sample spacing of the sawtooth record (s), as in F3.1
T06 = 3.0 * 2.0 ** -24                            # first mixer instant (s)
N6 = 6400                                         # first ramp and its idle (12.2 ms)
t6 = T06 + H6 * np.arange(N6)
t6B = T06 + (H6 / 2) * np.arange(2 * N6)          # finer grid for the HPF x G x LPF chain (its FOH bound is doubled by G)
R_NEAR6, R_FAR6 = 0.3, 1.0                        # targets (m): beats 300 Hz (below f_c) and 860 Hz (above f_c)
LP6 = F.design('butterworth', 4, 500.0)           # IF low-pass (EXAMPLE)
HP6 = F.design('butterworth', 1, 200.0, kind='highpass')   # AC-coupling high-pass (EXAMPLE)
G6 = 2.0                                          # IF amplifier voltage gain (EXAMPLE)
E_N6 = 0.05                                       # amplifier density, V/sqrt(Hz) one-sided (EXAMPLE, large enough to be visible)
FS6, BAND6, RMAX6, GUARD6 = 1500.0, (0.0, 500.0), 0.5, 5.0   # declared f_s, band and range of interest, guard (EXAMPLE)
SEED6 = 20261126
TOL6, TOLB6 = 0.05, 0.1                           # refusal thresholds of the blocks (inputs of the blocks, not check tolerances)

def cfg6(kind, targets, iq=None, noise=None):
    # Stage 5 configuration of the Part 3 scaled scene (same objects as st5 in the Part 3 set-up)
    if kind in ('sawtooth', 'triangle'):
        w = wf.make_waveform(wf.example_scaled(kind))
    elif kind == 'sfcw':
        w = wf.example_sfcw_scaled()
    else:
        w = wf.example_cw_scaled()
    cfg4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TX3, AN3, 0.3, tuple(s3.TargetSpec(R, v) for R, v in targets),
                                                  c=C3, delay_model='exact'), antenna=ANT3, chain=RX3, noise=None)
    return s5.Stage5Config(cfg4, MULT3, iq, md.DelayConfig(TRX3, TLO3), ml.LeakageConfig(), noise=noise)

def fb6(R):          # |f_b| = S (2 R / c + tau_rx - tau_lo), stationary target, up-ramp (closed form, prediction)
    return S3 * (2.0 * R / C3 + TRX3 - TLO3)

def bn_bw6(n, fc):   # one-sided noise bandwidth of a Butterworth low-pass, fc (pi / 2n) / sin(pi / 2n) (Beta integral)
    return fc * (math.pi / (2 * n)) / math.sin(math.pi / (2 * n))

def same6(x, y):     # every dataclass field equal (arrays bitwise, NaN = NaN)
    for f_ in dataclasses.fields(x):
        u_, v_ = getattr(x, f_.name), getattr(y, f_.name)
        if isinstance(u_, np.ndarray) or isinstance(v_, np.ndarray):
            if not np.array_equal(np.asarray(u_), np.asarray(v_), equal_nan=True):
                return False
        elif isinstance(u_, float) and isinstance(v_, float) and math.isnan(u_):
            if not math.isnan(v_):
                return False
        elif u_ != v_:
            return False
    return True

eqn6 = lambda a, b: np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
SP_LP6 = SpRef(('butterworth', 4, 500.0, 'lowpass', None))
SP_B6 = SpRef(('butterworth', 1, 200.0, 'highpass', None), ('butterworth', 4, 500.0, 'lowpass', None))
print('stage6 label:', S6.LABEL, '| scope:', S6.SCOPE[:100], '...')
""")

# ------------------------------------------------------------------------------------------------ F6.1
md(r"""
## F6.1 The deterministic IF of the representative scene through two routes

1. **Question.** A scaled sawtooth scene with a near target (0.3 m) and a far target (1.0 m) goes through (A) one
   Butterworth-4 low-pass at 500 Hz and (B) an AC-coupling high-pass (first order, 200 Hz) → gain $G_v=2$ → the same
   low-pass. Which block does `stage6.simulate` use for each, does it return exactly what that block returns when called
   directly, and are the steady beat amplitudes those predicted by the transfer functions?
2. **Prediction (before execution).** Routes: (A) one 6.1 section, gain 1, stationary sawtooth → 6.2a
   `if_chain.propagate`; (B) multi-section → 6.3 `if_iq.propagate_chain` with the declared input bounds DERIVED from
   the 6.2a constituent catalogue (region d only; the feedthrough region u and the sum region s are named as not
   filtered and not bounded). Beats $|f_b|=S(2R/c+\tau_{rx}-\tau_{lo})$ = 300 Hz and 860 Hz. Steady amplitudes
   $|G\,H(f_b)|A_i$: (A) $|H(300)|$ ≈ 0.99, $|H(860)|$ ≈ 0.11 — the far beat is attenuated ~19 dB; (B) the HPF
   multiplies the near beat by $|H_{hp}(300)|$ ≈ 0.83 and the gain doubles both.
3. **Axes, units, plane.** (a) $t$ (ms) vs voltage (V): Stage 5 difference field at the mixer IF port and the two
   chain outputs (chain output plane); (b) beat frequency (Hz) vs peak amplitude (V, log).
4. **Meaning.** Deterministic (noise-free) IF waveform: kind `deterministic_value`, with the error bound of the routed
   block (kind `bound`): on route (A) a **CERTIFIED** bound (6.2a, enclosure basis certified); on route (B) a
   **bound (6.3: exact arithmetic under DERIVED declarations; not certified)**.
5. **Comparison.** Composition: the `stage6` fields against direct calls of `stage5.simulate`, `if_chain.propagate`
   and `if_iq.propagate_chain` on the same inputs (bitwise). Physics: least-squares tone fit on the steady window
   against scipy's own design ($|G H_{scipy}(f_b)|$ × the Stage 5 envelope), with a tolerance derived in the cell from
   scipy residues (no module bound used).
""")

code(r"""
t0_ = time.time()
c5A = cfg6('sawtooth', ((R_NEAR6, 0.0), (R_FAR6, 0.0)))
r5A = s5.simulate(c5A, t6)                                     # direct Stage 5 call (composition reference)
r5B = s5.simulate(c5A, t6B)
A6 = np.nanmax(np.abs(np.atleast_2d(np.asarray(r5A.signal.targets.target_difference_envelope_v))), axis=-1)
chainA = CAS.IFChain(lpf=LP6, e_n_v_per_sqrt_hz=E_N6)
cA = S6.Stage6Config(chain=chainA, stage5=c5A,
                     snr=S6.SNRSpec(case='tone', f_b_hz=fb6(R_NEAR6), amplitude_v=float(A6[0])),
                     realization=S6.RealizationSpec(seed=SEED6),
                     aaf=S6.AAFSpec(fs_hz=FS6, band_of_interest_hz=BAND6, range_of_interest_m=RMAX6, guard_hz=GUARD6))
rA = S6.simulate(cA, t6)
chainB = CAS.IFChain(hpf=HP6, gain_v=G6, lpf=LP6)
cB = S6.Stage6Config(chain=chainB, stage5=c5A, output_tolerance_v=TOLB6)
rB = S6.simulate(cB, t6B)
# ---- direct block calls on the same inputs (composition references)
dA = IC.propagate(LP6, r5A, field='difference', output_tolerance_v=TOL6, residual_tolerance_v=math.inf)
rowsB = [q for q in IC.constituents(r5B) if q.region == 'd' and q.branch == 'real']
U_B = math.fsum(abs(q.k) * q.A_hat for q in rowsB)
bset_B = tuple(sorted({float(x) for q in rowsB for iv in IC.transition_set(r5B, q) for x in iv}))
e_in_B = float(np.max(np.asarray(r5B.difference_error_bound_v))) + 2.0 * float(np.finfo(float).eps) * U_B
recB = rB.declared_input
dB = IQ.propagate_chain(chainB, np.asarray(r5B.t_s, float), np.asarray(r5B.difference_v, float), boundaries=bset_B,
                        uncertain=np.asarray(r5B.uncertain, bool), input_sup_v=U_B,
                        input_lipschitz_v_per_s=np.array(recB['input_lipschitz_v_per_s']),
                        curvature_v_per_s2=np.array(recB['curvature_v_per_s2']), input_error_bound_v=e_in_B,
                        output_tolerance_v=TOLB6)

def fit6(r, sp, gain=1.0, lag=6e-3):
    # LS fit of the two beats on [s0 + lag, s1) (s0: far echo arrives; s1: LO leaves ramp 0). On that window the Stage 5
    # difference field is exactly two tones; the output is the response to the FOH interpolant of the samples from
    # rest, so |y - y_tones| <= |G| (U + sum A) theta(t - s0 - h) + L1 (h^2 K / 8 + e5) + 1e-6 V (scipy residues:
    # theta >= tail of int |h|, L1 = |G| theta(0); K = sum A (2 pi f)^2; e5 = max Stage 5 bound), and the coefficient
    # error is <= ||dev||_2 / sigma_min(X).
    t = np.asarray(r.t_s); y = np.asarray(r.output_v); h = float(t[1] - t[0])
    s0 = 2.0 * R_FAR6 / C3 + TRX3
    s1 = TC_3 + TLO3
    sel = (t >= s0 + lag) & (t < s1) & np.isfinite(y)
    tt, yy = t[sel], y[sel]
    fq = np.array([fb6(R_NEAR6), fb6(R_FAR6)])
    X = np.column_stack([np.cos(TWO_PI * fq[0] * tt), np.sin(TWO_PI * fq[0] * tt), np.cos(TWO_PI * fq[1] * tt),
                         np.sin(TWO_PI * fq[1] * tt), np.ones_like(tt)])
    cf, *_ = np.linalg.lstsq(X, yy, rcond=None)
    env = np.atleast_2d(np.asarray(r.stage5.signal.targets.target_difference_envelope_v))
    A = np.array([float(np.nanmax(np.abs(env[i]))) for i in range(2)])
    U = float(np.nanmax(np.abs(r.stage5.difference_v)))
    K = float(np.sum(A * (TWO_PI * fq) ** 2))
    e5 = float(np.nanmax(r.stage5.difference_error_bound_v))
    L1 = abs(gain) * float(sp.theta(0.0)[0])
    dev = abs(gain) * (U + A.sum()) * sp.theta(tt - s0 - h) + L1 * (h * h * K / 8.0 + e5) + 1e-6
    tol = float(np.linalg.norm(dev)) / np.linalg.svd(X, compute_uv=False)[-1]
    fit = np.array([math.hypot(cf[0], cf[1]), math.hypot(cf[2], cf[3])])
    return fit, np.abs(gain * sp.H(fq)) * A, tol, A, int(sel.sum())

fitA, refA, tolA, A_A, nA = fit6(rA, SP_LP6)
fitB, refB, tolB, A_B, nB = fit6(rB, SP_B6, gain=G6)
no_hpf = abs(G6 * SP_LP6.H(fb6(R_NEAR6))[0]) * A_B[0]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ta, tb = np.asarray(rA.t_s) * 1e3, np.asarray(rB.t_s) * 1e3
ax[0].plot(ta, np.asarray(rA.stage5.difference_v), color='0.65', lw=0.6, label='Stage 5 difference field (mixer IF port)')
ax[0].plot(ta, np.asarray(rA.output_v), 'b-', lw=0.9, label='(A) LPF-4 500 Hz: route 6.2a')
ax[0].plot(tb, np.asarray(rB.output_v), color='tab:orange', lw=0.9, label='(B) HPF 200 Hz x 2 x LPF: route 6.3 real')
wu = np.asarray(rA.deterministic.warm_up, bool)
ax[0].axvspan(ta[0], ta[wu][-1] if wu.any() else ta[0], color='y', alpha=0.15, label='6.2a warm-up (A)')
ax[0].axvline((2 * R_FAR6 / C3 + TRX3 + 6e-3) * 1e3, color='k', ls=':', lw=0.8)
ax[0].axvline((TC_3 + TLO3) * 1e3, color='k', ls=':', lw=0.8)
ax[0].set_xlabel('t (ms)'); ax[0].set_ylabel('V'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7, loc='lower left')
ax[0].set_title('(a) deterministic IF, first ramp (dotted: steady fit window)')
fq = np.array([fb6(R_NEAR6), fb6(R_FAR6)])
ax[1].semilogy(fq, A_A, 'ks', mfc='none', ms=9, label='Stage 5 envelope A_i (input)')
ax[1].errorbar(fq - 8, fitA, yerr=tolA, fmt='bo', capsize=3, label='(A) fitted amplitude +- derived tolerance')
ax[1].plot(fq - 8, refA, 'k+', ms=12, label='|H_scipy(f_b)| A_i')
ax[1].errorbar(fq + 8, fitB, yerr=tolB, fmt='o', color='tab:orange', capsize=3, label='(B) fitted amplitude')
ax[1].plot(fq + 8, refB, 'kx', ms=9, label='|G H_hp H_lp|_scipy(f_b) A_i')
ax[1].set_xlabel('beat frequency (Hz)'); ax[1].set_ylabel('peak amplitude (V)'); ax[1].grid(alpha=0.3, which='both')
ax[1].legend(fontsize=7); ax[1].set_title('(b) steady beat amplitudes vs transfer-function prediction')
fig.suptitle('F6.1 SYNTHETIC - stage6.simulate on a scaled sawtooth scene (EXAMPLE chains); deterministic IF, no noise', fontsize=9)
plt.tight_layout(); plt.show()
print('route (A):', rA.route['deterministic'])
print('route (B):', rB.route['deterministic'][:110], '...')
print(f'f_b = {fb6(R_NEAR6):.3f} Hz and {fb6(R_FAR6):.3f} Hz; A_i = {A_A[0]:.4f} V, {A_A[1]:.5f} V')
print(f'(A) fit {fitA[0]:.4f} / {fitA[1]:.5f} V vs scipy {refA[0]:.4f} / {refA[1]:.5f} V, tolerance {tolA:.3f} V ({nA} samples)')
print(f'(B) fit {fitB[0]:.4f} / {fitB[1]:.5f} V vs scipy {refB[0]:.4f} / {refB[1]:.5f} V, tolerance {tolB:.3f} V ({nB} samples)')
print('route note (A):', rA.route_note[:200], '...')
print('route note (B):', rB.route_note[:160], '...')
print(f'max output bound: (A) {np.nanmax(rA.deterministic.output_error_bound_v):.3e} V [CERTIFIED, 6.2a]; '
      f'(B) {np.nanmax(rB.deterministic.output_error_bound_v):.3e} V [BOUND, 6.3, not certified]')
print(f'cell time {time.time() - t0_:.1f} s')
chk6('F6.1 routes: (A) one LPF -> 6.2a if_chain.propagate; (B) HPF x G x LPF -> 6.3 propagate_chain (real route)',
     rA.route['deterministic'] == S6.ROUTE_62A and rB.route['deterministic'] == S6.ROUTE_63_REAL, 'route table')
chk6('F6.1 composition: the Stage 5 result inside equals a direct stage5.simulate (bitwise, 5 fields)',
     all(eqn6(getattr(rA.stage5, f_), getattr(r5A, f_)) for f_ in
         ('difference_v', 'difference_error_bound_v', 'total_v', 'uncertain', 'domain_defined_all')), '6.6 composition')
chk6('F6.1 composition (A): output_v, output_error_bound_v, masked, warm_up = direct if_chain.propagate (bitwise)',
     all(eqn6(getattr(rA.deterministic, f_), getattr(dA, f_)) for f_ in ('output_v', 'output_error_bound_v', 'masked', 'warm_up'))
     and eqn6(rA.output_v, dA.output_v), '6.6 composition')
chk6('F6.1 composition (B): declared U and boundaries re-derived from the 6.2a catalogue; output_v and bound = direct '
     'if_iq.propagate_chain (bitwise); U >= max |samples|',
     recB['input_sup_v'] == U_B and recB['boundaries'] == bset_B and recB['input_error_bound_v'] == e_in_B
     and eqn6(rB.output_v, dB.output_v) and eqn6(rB.deterministic.output_error_bound_v, dB.output_error_bound_v)
     and float(np.nanmax(np.abs(r5B.difference_v))) <= U_B, '6.6 composition')
chk6('F6.1 beats: f_b = 300 Hz and 860 Hz (closed form, 1e-12 relative)',
     abs(fb6(R_NEAR6) - 300.0) <= 1e-12 * 300 and abs(fb6(R_FAR6) - 860.0) <= 1e-12 * 860, 'prediction 2')
chk6('F6.1 (A) fitted amplitudes = |H_scipy(f_b)| A_i within the derived tolerance; far beat attenuated (ref + tol < A/2)',
     bool(np.all(np.abs(fitA - refA) <= tolA)) and refA[1] + tolA < 0.5 * A_A[1] and refA[0] - tolA > 0.97 * A_A[0],
     'scipy design + residue tail')
chk6('F6.1 (B) fitted amplitudes = |G H_hp H_lp|_scipy A_i within tolerance; a chain without HPF or with G = 1 is > 2 tol away',
     bool(np.all(np.abs(fitB - refB) <= tolB)) and abs(no_hpf - refB[0]) > 2 * tolB and abs(refB[0] / G6 - refB[0]) > 2 * tolB,
     'scipy zpk product')
tdbA = np.asarray(rA.deterministic.total_deviation_bound_v, float)
chk6('F6.1 route notes: (A) residual refusal DISABLED with max total_deviation_bound_v; (B) u and s regions named as not filtered',
     'residual refusal DISABLED' in rA.route_note and f'max {float(np.max(tdbA[np.isfinite(tdbA)])):.6g} V' in rA.route_note
     and len(recB['excluded_regions']) == 2 and all(x in rB.route_note for x in recB['excluded_regions']), 'R6.6-01, R6.6-04')
chk6('F6.1 kinds: output_v deterministic_value, declared_input bound, label SYNTHETIC',
     rA.kinds['output_v'] == 'deterministic_value' and rB.kinds['declared_input'] == 'bound' and rA.label == 'SYNTHETIC'
     and rB.label == 'SYNTHETIC', 'vocabulary')
chk6('F6.1 evidence words: route (A) bound CERTIFIED (6.2a enclosure_basis certified); route (B) bound under DERIVED '
     'declarations (6.3 validity note and route), not a certified enclosure (if_iq CHAIN_NORMS_NOTE)',
     rA.deterministic.enclosure_basis['output_error_bound_v'] == IC.ENCLOSURE_BASIS_CERTIFIED
     and 'DERIVED' in rB.deterministic.validity_note and 'DERIVED' in rB.route['deterministic']
     and 'DERIVED, not a certified enclosure' in IQ.CHAIN_NORMS_NOTE
     and not hasattr(rB.deterministic, 'enclosure_basis'), 'CONTRACTS section 3 (RFE-01)')
""")

md(r"""
6. **Interpretation.** The integrated entry point is a router, not a new model: (A) is bit for bit the 6.2a result of
   Part 2 and (B) bit for bit the 6.3 cascade of Part 3, with its declared input bounds derived from the scene. The low-pass
   passes the near beat and attenuates the far one; the AC-coupling high-pass also attenuates the near beat (300 Hz is
   only 1.5 × its corner) — a range-dependent gain that a later range profile would inherit.
7. **Artifacts, assumptions, limits.** Ideal LTI sections, no loading (D-3); rest start (warm-up marked); route (A)
   output is the response to the **difference** field only: the response to the full $v_{IF}$ can differ from it by up
   to `total_deviation_bound_v` (feedthrough and sum regions, reported in `route_note`); route (B) does not filter or
   bound the u / s regions at all (named in `declared_input['excluded_regions']`). Moving targets, triangle and SFCW
   through a multi-section chain are refused (no block derives their bounds).
8. **Justified:** that the composition changes nothing, and the steady amplitudes of this EXAMPLE scene. **Not
   justified:** any statement about a laboratory filter (UNKNOWN), or that the IF contains only these two tones.
9. **Conceptual question.** Why does `stage6` refuse a moving target through HPF × G × LPF, although each section alone
   could filter it? What would a block need to provide to lift that refusal?
""")

# ------------------------------------------------------------------------------------------------ F6.2
md(r"""
## F6.2 Noise variance, filtered SNR and one realization of the observable IF

1. **Question.** The same scene (A) with a white amplifier density $e_n$ = 0.05 V/√Hz one-sided (EXAMPLE, chosen to be
   visible), referred to the amplifier input: what is the output noise variance, what is the filtered SNR of the near
   beat, and what does one realization of the observable IF (signal + noise) look like?
2. **Prediction (before execution).** $\sigma^2=e_n^2B_n$ with $B_n=f_c(\pi/2n)/\sin(\pi/2n)$ = 513.09 Hz for
   Butterworth-4 at 500 Hz, so $\sigma^2$ ≈ 1.283 V² ($\sigma$ ≈ 1.13 V). Filtered SNR (R6.0-06) of the near beat in
   steady state: $\mathrm{SNR}=\tfrac12|H(f_b)|^2A^2/\sigma^2$ (the IF impedance cancels) ≈ 32.3 dB. It is an
   **additive-noise-only** SNR of a swept LO: the swept-LO converted RF noise, phase noise, leakage-path noise and 1/f
   noise are excluded, so it is **not** the receiver SNR (D-2). The realization is ONE draw (seed 20261126); about 99.7 %
   of a Gaussian's values lie within ±3σ. The fraction of $\sigma^2$ above $f_s/2$ = 750 Hz is the fold fraction of F6.3.
3. **Axes, units, plane.** (a) $t$ (ms) vs V at the chain output (deterministic part, realization, ±3σ band); (b) $t$
   (ms) vs V: the noise part of the draw with ±σ and the noise warm-up of the rest start; (c) $f$ (Hz) vs the
   cumulative share $\int_0^f|H|^2\,df/\int_0^\infty|H|^2\,df$ of the output variance.
4. **Meaning.** $\sigma^2$: time-averaged (stationary) variance, kind `time_averaged`; SNR: ratio of expected powers,
   kind `expected_value`; the trace: kind `realization` with its seed.
5. **Comparison.** Butterworth closed forms (no fmcwsim code); the 6.6 cross-check of two independent methods (6.4a
   residue vs 6.4b Lyapunov); direct calls of 6.4a `output_variance`, 6.4b `filtered_snr` and `observable_if` on the
   same inputs (bitwise); scipy quad of the closed-form $|H|^2$ for panel (c).
""")

code(r"""
t0_ = time.time()
sig2_cf = E_N6 ** 2 * bn_bw6(4, 500.0)
xcA = rA.noise_cross_check['amplifier_e_n']
R_IF6 = float(rA.stage5.if_impedance_ohm)
H_near = abs(SP_LP6.H(fb6(R_NEAR6))[0])
snr_cf = 0.5 * (H_near * A6[0]) ** 2 / sig2_cf
dNA = NA.output_variance(chainA, (NA.amplifier_source(chainA),))
dnv6 = NB.DeclaredNoiseVariance(variance_v2=float(rA.noise.total_variance_v2), provenance='6.4a total',
                                included_noise=tuple(rA.noise.names), categories=('amplifier',))
dSNR = NB.filtered_snr(chainA, case='tone', lo='swept', r_if_ohm=R_IF6, noise=dnv6, f_b_hz=fb6(R_NEAR6),
                       amplitude_v=float(A6[0]))
dOBS = NB.observable_if(chainA, np.array(rA.t_s), rA.deterministic, sources=(NB.amplifier_source(chainA),), seed=SEED6,
                        deterministic_provenance=S6.ROUTE_62A, start='rest')
obs = rA.realization
yd, yo, nv = np.asarray(rA.output_v), np.asarray(obs.observable_v), np.asarray(obs.noise_v)
fin6 = np.isfinite(yd) & np.isfinite(yo)
g2 = lambda f: 1.0 / (1.0 + (f / 500.0) ** 8)                  # Butterworth-4 |H|^2 closed form (oracle)
tot_q = sint.quad(g2, 0.0, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
fgrid = np.linspace(0.0, 2000.0, 81)
cum = np.array([sint.quad(g2, 0.0, f_, epsabs=0, epsrel=1e-12, limit=200)[0] for f_ in fgrid]) / tot_q
share_ny = sint.quad(g2, 0.0, FS6 / 2, epsabs=0, epsrel=1e-12, limit=200)[0] / tot_q
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
ta = np.asarray(rA.t_s) * 1e3
w62 = (ta >= 8.0) & (ta <= 8.6)
sd = math.sqrt(sig2_cf)
ax[0].plot(ta[w62], yo[w62], color='tab:red', lw=0.7, label=f'observable IF: ONE realization (seed {obs.seed})')
ax[0].plot(ta[w62], yd[w62], 'b-', lw=1.2, label='deterministic part (route 6.2a)')
ax[0].plot(ta[w62], yd[w62] + 3 * sd, 'k--', lw=0.6, label='deterministic +- 3 sigma (closed form)')
ax[0].plot(ta[w62], yd[w62] - 3 * sd, 'k--', lw=0.6)
ax[0].set_xlabel('t (ms)'); ax[0].set_ylabel('V (chain output)'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
ax[0].set_title('(a) 0.6 ms of the steady window')
ax[1].plot(ta, nv, color='tab:red', lw=0.4, label='observable - deterministic (the noise of this draw)')
ax[1].axhline(sd, color='k', ls='--', lw=0.7, label='+- sigma (closed form, stationary)'); ax[1].axhline(-sd, color='k', ls='--', lw=0.7)
nwu = np.asarray(obs.noise_warm_up, bool)
if nwu.any():
    ax[1].axvspan(ta[0], ta[nwu][-1], color='y', alpha=0.2, label='noise warm-up (rest start)')
ax[1].set_xlabel('t (ms)'); ax[1].set_ylabel('V'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=7, loc='lower right')
ax[1].set_title('(b) the noise part of the realization')
ax[2].plot(fgrid, cum, 'k-', label='cumulative share of sigma^2 (scipy quad of the closed-form |H|^2)')
ax[2].axvline(500.0, color='tab:blue', ls=':', label='f_c = 500 Hz')
ax[2].axvline(bn_bw6(4, 500.0), color='tab:green', ls='--', label=f'B_n = {bn_bw6(4, 500.0):.1f} Hz (one-sided)')
ax[2].axvline(FS6 / 2, color='tab:red', ls='-.', label='f_s / 2 = 750 Hz (F6.3)')
ax[2].axhline(1.0 - float(rA.fold.fold_fraction), color='tab:red', lw=0.6)
ax[2].set_xlabel('f (Hz)'); ax[2].set_ylabel('share of the output variance'); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=7)
ax[2].set_title('(c) where the output noise variance lies (one-sided)')
fig.suptitle('F6.2 SYNTHETIC - noise at the chain output (EXAMPLE e_n); additive-noise-only SNR, NOT the receiver SNR (D-2)', fontsize=9)
plt.tight_layout(); plt.show()
print(f'sigma^2: 6.4a {rA.noise.total_variance_v2:.12e} V^2 ({rA.noise.methods}); 6.4b Lyapunov {xcA["variance_6_4b_v2"]:.12e}; '
      f'6.4a residue {xcA["variance_6_4a_residue_v2"]:.12e}; closed form {sig2_cf:.12e}')
print(f'independent-method relative difference {xcA["relative_difference_independent"]:.2e}; '
      f'plumbing relative difference {xcA["relative_difference"]:.2e}')
print(f'filtered SNR {rA.snr.snr:.6f} = {rA.snr.snr_db:.4f} dB (closed form {10 * math.log10(snr_cf):.4f} dB); R_IF = {R_IF6} ohm')
print('SNR label:', rA.snr.snr_label[:150], '...')
print('snr_note:', rA.snr_note)
print('excluded noise sources:'); [print('  -', x_) for x_ in rA.excluded_noise_sources]
print(f'realization: seed {obs.seed}, start {obs.start}; share of steady samples within 3 sigma of the deterministic part '
      f'{np.mean(np.abs(nv[fin6 & ~np.asarray(obs.noise_warm_up, bool)]) <= 3 * sd):.4f} (one draw, descriptive)')
print(f'cell time {time.time() - t0_:.1f} s')
chk6('F6.2 sigma^2 (6.4a, the value used) = e_n^2 B_n closed form within 1e-8 relative (6.4a rtol 1e-9 + rounding)',
     abs(rA.noise.total_variance_v2 - sig2_cf) <= 1e-8 * sig2_cf, 'Butterworth closed form')
chk6('F6.2 cross-check of two independent methods: 6.4a residue vs 6.4b Lyapunov <= 1e-8; Lyapunov vs closed form <= 1e-10',
     xcA['relative_difference_independent'] <= 1e-8 and abs(xcA['variance_6_4b_v2'] - sig2_cf) <= 1e-10 * sig2_cf
     and abs(xcA['variance_6_4a_residue_v2'] - sig2_cf) <= 1e-8 * sig2_cf
     and xcA['methods_independent'][0] == ('residue',) and rA.noise.methods == ('lyapunov',), 'R6.6-02')
chk6('F6.2 composition: noise = direct 6.4a output_variance on the same source (bitwise total and rows)',
     rA.noise.total_variance_v2 == dNA.total_variance_v2 and eqn6(rA.noise.variance_v2, dNA.variance_v2)
     and rA.noise.names == dNA.names, '6.6 composition')
chk6('F6.2 filtered SNR = (1/2) |H_scipy(f_b)|^2 A^2 / sigma^2_closed within 1e-7; signal power referred to R_IF within 1e-9',
     abs(rA.snr.snr - snr_cf) <= 1e-7 * snr_cf and abs(rA.snr.signal_power_w - 0.5 * (H_near * A6[0]) ** 2 / R_IF6)
     <= 1e-9 * rA.snr.signal_power_w and rA.snr.r_if_ohm == R_IF6, 'R6.0-06 closed form')
chk6('F6.2 composition: SNR = direct 6.4b filtered_snr with sigma^2 = the 6.4a total (bitwise); lo = swept',
     dSNR.snr == rA.snr.snr and rA.snr.lo == 'swept' and rA.snr.status == 'EVALUATED', '6.6 composition')
chk6('F6.2 D-2: the SNR is labelled additive-noise-only / partial, NOT the total receiver SNR; 1/f and swept-LO converted noise excluded',
     'NOT the total receiver SNR' in rA.snr_note and 'additive-noise-only' in rA.snr.snr_label
     and any('1/f' in x_ for x_ in rA.excluded_noise_sources) and any('swept' in x_.lower() for x_ in rA.snr.excluded_noise), 'D-2, D-4')
chk6('F6.2 composition: realization = direct 6.4b observable_if (same seed, bitwise); observable - deterministic = noise; '
     'deterministic warm-up carried',
     eqn6(obs.observable_v, dOBS.observable_v) and eqn6(obs.noise_v, dOBS.noise_v) and obs.seed == SEED6
     and float(np.max(np.abs((yo - yd)[fin6] - nv[fin6]))) <= 1e-15 * (1.0 + float(np.nanmax(np.abs(yd))))
     and np.array_equal(np.asarray(obs.deterministic_warm_up, bool), np.asarray(rA.deterministic.warm_up, bool)), 'R6.6-05')
chk6('F6.2 kinds: noise time_averaged, snr expected_value, realization realization, cross-check estimate',
     rA.kinds['noise'] == 'time_averaged' and rA.kinds['snr'] == 'expected_value' and rA.kinds['realization'] == 'realization'
     and rA.kinds['noise_cross_check'] == 'estimate', 'vocabulary')
chk6('F6.2 (c) share of sigma^2 below f_s/2 (scipy quad) = 1 - fold fraction of F6.3 within 1e-7',
     abs(share_ny - (1.0 - float(rA.fold.fold_fraction))) <= 1e-7, 'consistency with 6.5')
""")

md(r"""
6. **Interpretation.** The variance comes from 6.4a and is confirmed by an independent method (6.4b Lyapunov) and by
   the closed form; the SNR of 6.4b is built on that variance, never on a separate estimate. About 99 % of the output
   noise variance lies below $f_s/2$ here, so the noise that would fold (F6.3) is small for this chain and rate.
7. **Artifacts, assumptions, limits.** White amplifier noise only; the realization starts from rest (its own noise
   warm-up); the ±3σ band is a visual guide for one draw, not a test; no 1/f noise (D-4), no phase noise, no
   leakage-path noise, no swept-LO converted RF noise (6.4c is not wired into `stage6`).
8. **Justified:** the variance and the partial SNR of this EXAMPLE chain against the listed sources. **Not justified:**
   a receiver SNR, a detection probability, or any laboratory noise figure (UNKNOWN).
9. **Conceptual question.** Doubling $f_c$ of the low-pass doubles $B_n$. What happens to the SNR of the near beat, and
   why would the answer differ for the far beat?
""")

# ------------------------------------------------------------------------------------------------ F6.3
md(r"""
## F6.3 Anti-alias analysis of the same scene for a declared $f_s$

1. **Question.** With $f_s$ = 1500 Hz (EXAMPLE), a band of interest [0, 500] Hz and a range of interest of 0.5 m (guard
   5 Hz), which out-of-band components does the scene contain, where would an ideal sampler put them, how strongly does
   the chain attenuate them, and what fraction of white noise would fold?
2. **Prediction (before execution).** $f_{b,\max}=S(2R_{\max}/c+\tau_{rx}-\tau_{lo})+$ guard = 465 Hz. The 1.0 m target
   is beyond the range of interest: echo at 860 Hz, alias $|860-1500|$ = 640 Hz (zone 2), outside the band, attenuated
   $10\log_{10}(1+(860/500)^8)$ ≈ 18.9 dB. Each target also gives a transition (reset) beat sweeping $[B-SD_i,\,B]$ =
   [3700, 4000] and [3140, 4000] Hz: short bursts, not tones, flagged with a time-domain bound. The sum region
   $[2f_0,\,2(f_0+B)]$ = [2, 10] kHz is attenuated ≥ $10\log_{10}(1+4^8)$ ≈ 48.2 dB. Fold fraction of a white input at the
   mixer plane = $\int_{f_s/2}^\infty|H|^2/\int_0^\infty|H|^2$ ≈ 0.8 %.
3. **Axes, units, plane.** (a) $f$ (Hz, log) vs component: true interval (thin) and alias interval after an ideal
   sampler (thick, in $[0,f_s/2]$); band of interest shaded; (b) $f$ (Hz, log) vs $20\log_{10}|H|$ (dB), chain from the
   mixer plane, with the row attenuations.
4. **Meaning.** Predictions for an ideal sampler (no sample is produced): alias table (kind `deterministic_transfer`),
   $f_{b,\max}$ (kind `deterministic_value`, a bound on the beat), fold fraction (chain property for a WHITE input at
   the MIXER plane — not the fold fraction of the scene's own noise).
5. **Comparison.** Butterworth closed forms and scipy `freqs_zpk`; the alias arithmetic $|f-kf_s|$; scipy quad for the
   fold fraction; direct calls of 6.5 `alias_table` and `noise_fold_fraction` on the same components (bitwise).
""")

code(r"""
t0_ = time.time()
tab = rA.alias_table
by6 = {q.name: q for q in tab.rows}
comp6 = {q.name: q for q in rA.aaf_components}
dTAB = AA.alias_table(chainA, FS6, rA.aaf_components, BAND6)
dFOLD = AA.noise_fold_fraction(chainA, FS6, plane='mixer')
fbmax_cf = S3 * (2 * RMAX6 / C3 + TRX3 - TLO3) + GUARD6
att_cf = lambda f: 10 * math.log10(1.0 + (f / 500.0) ** 8)        # Butterworth-4 closed form (dB)
tail_q = sint.quad(g2, FS6 / 2, np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
echo = by6['target1 beyond range']
tr0, tr1, sumr = by6['target0 transition'], by6['target1 transition'], by6['sum region']
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
cols = ['tab:purple', 'tab:red', 'tab:brown', 'tab:gray']
for i, q in enumerate(tab.rows):
    lo_, hi_ = q.f_lo_hz, max(q.f_hi_hz, q.f_lo_hz * 1.004)
    ax[0].plot([lo_, hi_], [i, i], '-', color=cols[i % 4], lw=2)
    ax[0].plot([lo_], [i], '|', color=cols[i % 4], ms=10)
    for (a_, b_) in q.alias_intervals_hz:
        ax[0].plot([max(a_, 30.0), max(b_, a_ * 1.01, 31.0)], [i - 0.18, i - 0.18], '-', color=cols[i % 4], lw=6, alpha=0.5)
    tag = 'burst (bound %.3g V)' % q.burst_output_bound_v if math.isfinite(q.burst_output_bound_v) else ('in band' if q.lands_in_band else 'not in band')
    ax[0].text(lo_ * 1.05, i + 0.18, f'{q.name}: {q.attenuation_db:.1f} dB, {tag}', fontsize=7)
ax[0].axvspan(max(BAND6[0], 30.0), BAND6[1], color='tab:green', alpha=0.12, label='band of interest [0, 500] Hz')
ax[0].axvline(rA.fb_max.fb_max_hz, color='tab:green', ls='--', lw=0.9, label=f'f_b,max = {rA.fb_max.fb_max_hz:.0f} Hz')
ax[0].axvline(FS6 / 2, color='k', ls='-.', lw=0.9, label='f_s / 2')
ax[0].set_xscale('log'); ax[0].set_xlim(30, 2e4); ax[0].set_ylim(-0.8, len(tab.rows) - 0.2); ax[0].set_yticks([])
ax[0].set_xlabel('f (Hz)'); ax[0].legend(fontsize=7, loc='lower right'); ax[0].grid(alpha=0.3, which='both', axis='x')
ax[0].set_title('(a) components: true interval (thin) -> alias interval (thick)')
fx = np.logspace(1.5, 4.3, 400)
ax[1].semilogx(fx, 20 * np.log10(np.abs(CAS.chain_response(chainA, fx, plane='mixer').h)), 'b-', label='chain |H| (if_cascade, mixer plane)')
ax[1].semilogx(fx[::20], -np.array([att_cf(f_) for f_ in fx[::20]]), 'k+', ms=9, label='closed form -10 log10(1 + (f/f_c)^8)')
for q in tab.rows:
    ax[1].plot(q.f_lo_hz, -q.attenuation_db, 'ro', ms=5)
ax[1].plot([], [], 'ro', label='alias-table attenuation (at f_lo of each row)')
ax[1].axvline(FS6 / 2, color='k', ls='-.', lw=0.9)
ax[1].set_xlabel('f (Hz)'); ax[1].set_ylabel('dB'); ax[1].set_ylim(-110, 5); ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=7)
ax[1].set_title(f'(b) fold fraction (white input, mixer plane) = {float(rA.fold.fold_fraction):.4%}')
fig.suptitle('F6.3 SYNTHETIC - predictions for an ideal sampler at f_s = 1500 Hz (EXAMPLE); no sample is produced', fontsize=9)
plt.tight_layout(); plt.show()
for q in tab.rows:
    print(f'{q.name:22s} {q.source:18s} [{q.f_lo_hz:8.2f}, {q.f_hi_hz:8.2f}] Hz -> alias {q.alias_intervals_hz} | '
          f'att {q.attenuation_db:6.2f} dB | in band {q.lands_in_band} | burst bound {q.burst_output_bound_v:.3g} V')
print(f'f_b,max {rA.fb_max.fb_max_hz} Hz (closed form {fbmax_cf}); fold fraction {float(rA.fold.fold_fraction):.9e} '
      f'(scipy quad {tail_q / tot_q:.9e})')
print('fold units:', rA.units['fold'][:140], '...')
print(f'cell time {time.time() - t0_:.1f} s')
chk6('F6.3 components of the scene: the beyond-range echo, two transition beats, the sum region (6.5 constructors)',
     sorted(q.source for q in rA.aaf_components) == ['beyond_range_echo', 'sum_region', 'transition_beat', 'transition_beat']
     and set(by6) == {'target0 transition', 'target1 beyond range', 'target1 transition', 'sum region'}, 'prediction 2')
chk6('F6.3 f_b,max = S (2 R_max / c + tau_rx - tau_lo) + guard = 465 Hz (1e-12 relative); kind deterministic_value',
     abs(rA.fb_max.fb_max_hz - fbmax_cf) <= 1e-12 * fbmax_cf and abs(fbmax_cf - 465.0) <= 1e-9
     and rA.kinds['fb_max'] == 'deterministic_value', 'R6.0-20 closed form')
chk6('F6.3 echo: 860 Hz (1e-12) -> alias |860 - 1500| = 640 Hz (1e-9), not in the band; attenuation = closed form (1e-9 dB)',
     abs(echo.f_lo_hz - fb6(R_FAR6)) <= 1e-12 * 860 and len(echo.alias_intervals_hz) == 1
     and abs(echo.alias_intervals_hz[0][0] - abs(fb6(R_FAR6) - FS6)) <= 1e-9 and not echo.lands_in_band
     and not echo.aliased_into_band and abs(echo.attenuation_db - att_cf(fb6(R_FAR6))) <= 1e-9
     and abs(echo.attenuation_db + 20 * math.log10(abs(SP_LP6.H(fb6(R_FAR6))[0]))) <= 1e-9, 'alias arithmetic + scipy')
chk6('F6.3 transition beats sweep [B - S D_i, B] (1e-9 relative) and are flagged as bursts with a finite time-domain bound',
     abs(tr0.f_lo_hz - (BW_3 - fb6(R_NEAR6))) <= 1e-9 * BW_3 and abs(tr1.f_lo_hz - (BW_3 - fb6(R_FAR6))) <= 1e-9 * BW_3
     and tr0.f_hi_hz == BW_3 and tr1.f_hi_hz == BW_3 and not tr0.steady_state_applicable and not tr1.steady_state_applicable
     and math.isfinite(tr0.burst_output_bound_v) and tr0.burst_output_bound_v > 0 and math.isfinite(tr1.burst_output_bound_v),
     '6.5 transition_beat, R6.5-01')
chk6('F6.3 sum region [2 f0, 2 (f0 + B)] attenuated >= 48.16 dB (closed form at 2 f0, 1e-9 dB)',
     (sumr.f_lo_hz, sumr.f_hi_hz) == (2 * F0_3, 2 * (F0_3 + BW_3)) and abs(sumr.attenuation_db - att_cf(2 * F0_3)) <= 1e-9,
     '6.5 sum_component')
chk6('F6.3 composition: alias table = direct 6.5 alias_table on the same components (every field of every row)',
     len(dTAB.rows) == len(tab.rows) and all(same6(x_, y_) for x_, y_ in zip(tab.rows, dTAB.rows)), '6.6 composition')
chk6('F6.3 fold fraction = scipy quad tail / total within 1e-7; = direct noise_fold_fraction(plane mixer); WHITE / MIXER stated',
     abs(float(rA.fold.fold_fraction) - tail_q / tot_q) <= 1e-7 and float(rA.fold.fold_fraction) == float(dFOLD.fold_fraction)
     and 'WHITE' in rA.units['fold'] and 'MIXER' in rA.units['fold'], 'R6.6-03')
env6 = np.atleast_2d(np.asarray(rA.stage5.signal.targets.target_difference_envelope_v))
pk6 = [float(np.nanmax(np.abs(env6[i]))) for i in range(2)]
sum_pk6 = float(np.nanmax(np.abs(np.asarray(rA.stage5.signal.targets.sum_amplitude_v))))
chk6('F6.3 component amplitudes = peaks of the Stage 5 record (target envelopes, target sum amplitude; no leakage) at the mixer plane',
     comp6['target1 beyond range'].amplitude_v == pk6[1] and comp6['target0 transition'].amplitude_v == pk6[0]
     and comp6['target1 transition'].amplitude_v == pk6[1] and comp6['sum region'].amplitude_v == sum_pk6 and sum_pk6 > 0,
     '6.6 aaf_scene_components')
chk6('F6.3 kinds: alias_table and fold deterministic_transfer, aaf_components parameter',
     rA.kinds['alias_table'] == 'deterministic_transfer' and rA.kinds['fold'] == 'deterministic_transfer'
     and rA.kinds['aaf_components'] == 'parameter', 'vocabulary')
""")

md(r"""
6. **Interpretation.** The 1.0 m target, outside the declared range of interest, would alias to 640 Hz: outside the
   band of interest at this $f_s$, but only ~19 dB down — at a lower $f_s$ it would land inside the band (F5.1). The
   reset beats are the dangerous components: they are bursts whose aliases cover the band, so 6.5 reports a time-domain
   bound instead of a steady attenuation. The sum region is far down. The fold fraction is a property of the chain.
7. **Artifacts, assumptions, limits.** Ideal sampler (no quantization, jitter, aperture: Stage 7); amplitudes are peak
   values of the record at the mixer plane; components of moving targets, SFCW and I/Q scenes are refused by `stage6`
   (declare them instead); the fold fraction is for a WHITE input at the MIXER plane, not the scene's noise ($e_n$
   enters at the amplifier input).
8. **Justified:** where each listed component would land for this EXAMPLE chain and rate. **Not justified:** any ADC
   performance number (UNKNOWN), or that no other component exists.
9. **Conceptual question.** Which single change — higher filter order, higher $f_s$, or gating the reset intervals —
   removes the burst rows from the band of interest, and which one only moves them?
""")

# ------------------------------------------------------------------------------------------------ F6.4
md(r"""
## F6.4 Limiting cases of the integrated chain

1. **Question.** Does `stage6.simulate` behave as it must in three limiting cases: (a) a chain with no section (unity)
   on the CW respiration **equivalent IF-node input** (not an end-to-end respiration simulation), (b) a wide low-pass
   (Butterworth-4 1.5 kHz) on a stationary CW scene whose beat is a DC level, (c) the same single low-pass through two
   different implementations (route 6.2a and the 6.3 real route)?
2. **Prediction (before execution).** (a) output = input exactly (bitwise), route 6.3 with the 6.2b bounds;
   (b) $|y-x|\le U\,\theta(t-t_0)+(1+L_1)\,e_5+10^{-9}$ V ($\theta$: scipy-residue tail of $\int|h|$, $U$ = max input,
   $e_5$ = Stage 5 bound), settled to $10^{-6}U$ at the end; (c) if the 6.2a certified bound $b_a$ and the 6.3 bound
   $b_b$ (exact arithmetic under DERIVED declarations; not certified) both enclose the same exact response,
   $|y_a-y_b|\le b_a+b_b$ on every sample valid in both (triangle inequality).
3. **Axes, units, plane.** (a) $t$ (s) vs V; (b), (c) $t$ (ms) vs |difference| (V, log) with the bound.
4. **Meaning.** Deterministic values and their bounds (kind `bound`): CERTIFIED on route 6.2a; on the 6.3 real route a
   bound in exact arithmetic under DERIVED declarations, not certified.
5. **Comparison.** (a) the 6.2b `respiration_if_input` called directly; (b) scipy residues of scipy's design; (c) the
   two module bounds against each other (the claim under test is their mutual consistency).
""")

code(r"""
t0_ = time.time()
RESP6 = S6.RespirationInput(amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25, phase0_rad=0.6, dc_v=0.1)
tR6 = np.arange(4000) * 2.0 ** -9
rU = S6.simulate(S6.Stage6Config(chain=CAS.IFChain(), respiration=RESP6), tR6)
inpU = MO.respiration_if_input(tR6, amplitude_v=0.8, wavelength_m=0.125, displacement_m=0.02, rate_hz=0.25,
                               phase0_rad=0.6, dc_v=0.1)
LPW6 = F.design('butterworth', 4, 1500.0)
SP_W6 = SpRef(('butterworth', 4, 1500.0, 'lowpass', None))
tC6 = T06 + 2.0 ** -17 * np.arange(1500)
rC = S6.simulate(S6.Stage6Config(chain=LPW6, stage5=cfg6('cw', ((0.8, 0.0),))), tC6)
xC, yC, tC = np.asarray(rC.stage5.difference_v), np.asarray(rC.output_v), np.asarray(rC.t_s)
U_C = float(np.nanmax(np.abs(xC)))
bndC = U_C * SP_W6.theta(tC - tC[0]) + (1.0 + float(SP_W6.theta(0.0)[0])) * float(np.nanmax(rC.stage5.difference_error_bound_v)) + 1e-9
okC = np.isfinite(yC) & np.isfinite(xC)
bR6, _ = S6.propagate_real_chain(LP6, rA.stage5, output_tolerance_v=TOL6)
ya, yb = np.asarray(rA.deterministic.output_v), np.asarray(bR6.output_v)
ok2 = np.isfinite(ya) & np.isfinite(yb)
dif2 = np.abs(ya - yb)
lim2 = np.asarray(rA.deterministic.output_error_bound_v) + np.asarray(bR6.output_error_bound_v)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].plot(tR6, np.asarray(inpU.u_v), color='0.6', lw=3, label='equivalent IF-node input (6.2b, direct)')
ax[0].plot(tR6, np.asarray(rU.output_v), 'b--', lw=1, label='stage6 output, unity chain')
ax[0].set_xlabel('t (s)'); ax[0].set_ylabel('V'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=7)
ax[0].set_title('(a) unity chain: output = input')
ax[1].semilogy(tC[okC] * 1e3, np.maximum(np.abs(yC - xC)[okC], 1e-18), 'b-', lw=0.8, label='|y - x| (stage6, route 6.2a)')
ax[1].semilogy(tC * 1e3, bndC, 'k--', label='U theta(t - t0) + (1 + L1) e5 + 1e-9 (scipy)')
ax[1].set_xlabel('t (ms)'); ax[1].set_ylabel('V'); ax[1].grid(alpha=0.3, which='both'); ax[1].legend(fontsize=7)
ax[1].set_title('(b) wide LPF on a stationary CW (DC beat)')
ta = np.asarray(rA.t_s) * 1e3
ax[2].semilogy(ta[ok2], np.maximum(dif2[ok2], 1e-18), 'b-', lw=0.6, label='|y_6.2a - y_6.3real|')
ax[2].semilogy(ta[ok2], lim2[ok2], 'k--', label='bound_6.2a + bound_6.3real')
ax[2].set_xlabel('t (ms)'); ax[2].set_ylabel('V'); ax[2].grid(alpha=0.3, which='both'); ax[2].legend(fontsize=7)
ax[2].set_title('(c) one LPF, two implementations')
fig.suptitle('F6.4 SYNTHETIC - limiting cases of stage6.simulate (EXAMPLE scenes; (a) is an equivalent input, not a respiration simulation)', fontsize=9)
plt.tight_layout(); plt.show()
print('route (a):', rU.route['deterministic'][:90], '| route (b):', rC.route['deterministic'][:60])
print(f'(a) max |output - input| = {float(np.max(np.abs(np.asarray(rU.output_v) - np.asarray(inpU.u_v)))):.1e} V')
print(f'(b) max |y - x| / bound over valid samples = {float(np.max((np.abs(yC - xC) / bndC)[okC])):.3e}; '
      f'|y - x| at the end {abs(yC[-1] - xC[-1]):.2e} V (U = {U_C:.4f} V)')
print(f'(c) {int(ok2.sum())} samples valid in both; max |difference| {float(np.max(dif2[ok2])):.2e} V; smallest slack '
      f'{float(np.min((lim2 - dif2)[ok2])):.4f} V')
print(f'cell time {time.time() - t0_:.1f} s')
chk6('F6.4 (a) unity chain on the equivalent input: route 6.3 (6.2b bounds), output = 6.2b respiration_if_input (bitwise)',
     rU.route['deterministic'] == S6.ROUTE_63_RESP and eqn6(rU.output_v, inpU.u_v) and eqn6(rU.respiration_input.u_v, inpU.u_v),
     'limiting case: identity')
chk6('F6.4 (b) wide LPF on CW: route 6.2a; |y - x| <= scipy transient + Stage 5 bound on every valid sample; settled to 1e-6 U',
     rC.route['deterministic'] == S6.ROUTE_62A and okC.sum() > 1000 and bool(np.all(np.abs(yC - xC)[okC] <= bndC[okC]))
     and abs(yC[-1] - xC[-1]) <= 1e-6 * U_C, 'limiting case: H(0) = 1')
chk6('F6.4 (c) two implementations of one LPF agree within bound_a + bound_b on > 90 % of the samples (all valid ones)',
     ok2.sum() > 0.9 * ok2.size and bool(np.all(dif2[ok2] <= lim2[ok2])), 'triangle inequality')
chk6('F6.4 (c) evidence words: bound_a CERTIFIED (6.2a enclosure_basis), bound_b DERIVED (6.3 validity note), not certified',
     rA.deterministic.enclosure_basis['output_error_bound_v'] == IC.ENCLOSURE_BASIS_CERTIFIED
     and 'DERIVED' in bR6.validity_note and not hasattr(bR6, 'enclosure_basis'), 'CONTRACTS section 3 (RFE-01)')
""")

md(r"""
6. **Interpretation.** The router adds nothing: with nothing to filter it returns its input exactly; with a filter that
   passes DC it returns the Stage 5 beat after the transient; and two independent implementations of the same filter
   agree within the 6.2a certified bound plus the 6.3 bound (a violation would expose a wrong bound in one of them).
7. **Artifacts, assumptions, limits.** Rest start; (b) uses a scipy-residue tail bound; (c) tests the consistency of
   two bounds, not their tightness.
8. **Justified:** the three limiting behaviours for these EXAMPLE scenes. **Not justified:** anything about
   respiration sensing (the input of (a) is a labelled equivalent IF-node input).
9. **Conceptual question.** In (c) the 6.3 real route bounds only region d. Why is the comparison with the 6.2a
   route still legitimate on the difference field?
""")

# ------------------------------------------------------------------------------------------------ route table
md(r"""
## 6.R The route table and the refusals

**Question.** For each kind of scene, which block produces the deterministic IF, and which combinations are refused?
The route is decided from the configuration alone (`stage6.plan_route`, called by `Stage6Config` before any
computation). **Prediction:** the table of `docs/reviews/6.6_integration_record.md` section 2:

| input | chain | scene | block |
|---|---|---|---|
| Stage 5 real | single filter | stationary sawtooth / CW | 6.2a `if_chain.propagate` |
| Stage 5 real | single filter | moving targets, triangle, SFCW | 6.2b `if_motion.propagate_extended` |
| Stage 5 real | multi-section | stationary sawtooth / CW | 6.3 `if_iq.propagate_chain` (bounds DERIVED; region d only) |
| Stage 5 real | multi-section | moving, triangle, SFCW | **REFUSED** |
| Stage 5 I/Q | chain (I), chain_q (Q) | stationary sawtooth / CW | 6.3 `if_iq.filter_iq` |
| Stage 5 I/Q | any | moving, triangle, SFCW | **REFUSED** |
| respiration equivalent input | single filter | – | 6.2b `filter_equivalent_input` |
| respiration equivalent input | multi-section | – | 6.3 `propagate_chain` with the 6.2b bounds |

Other refusals: I/Q noise statistics; a realization with the Stage 5 (5.5) mixer-noise PSD; AAF components of moving
targets or SFCW; AAF of an I/Q scene; and every parameter the routed block would ignore (rule C6). Each refusal below
is shown **as a refusal** (its message), never replaced by an approximation.
""")

code(r"""
LP15_6 = F.design('butterworth', 4, 1500.0)
LP1_6 = F.design('butterworth', 4, 1.0)
HP01_6 = F.design('butterworth', 1, 0.1, kind='highpass')
two6 = CAS.IFChain(hpf=HP01_6, lpf=LP15_6)
SHORT6 = {S6.ROUTE_62A: '6.2a propagate', S6.ROUTE_62B: '6.2b propagate_extended', S6.ROUTE_63_REAL: '6.3 propagate_chain (real)',
          S6.ROUTE_63_IQ: '6.3 filter_iq', S6.ROUTE_62B_RESP: '6.2b filter_equivalent_input',
          S6.ROUTE_63_RESP: '6.3 propagate_chain (6.2b bounds)', S6.ROUTE_NOISE: '6.4a', S6.ROUTE_XCHECK: '6.4b Lyapunov',
          S6.ROUTE_SNR: '6.4b filtered_snr', S6.ROUTE_REAL: '6.4b observable_if', S6.ROUTE_AAF: '6.5', S6.NOT_REQUESTED: '-'}
ROUTED6 = [
    ('sawtooth near/far, LPF + e_n, SNR, realization, AAF (scene A)', cA, S6.ROUTE_62A),
    ('sawtooth near/far, HPF x 2 x LPF (scene B)', cB, S6.ROUTE_63_REAL),
    ('sawtooth, moving target 0.8 m at 0.3 m/s, LPF', S6.Stage6Config(chain=LP15_6, stage5=cfg6('sawtooth', ((0.8, 0.3),))), S6.ROUTE_62B),
    ('triangle, stationary 0.8 m, LPF', S6.Stage6Config(chain=LP15_6, stage5=cfg6('triangle', ((0.8, 0.0),))), S6.ROUTE_62B),
    ('SFCW, stationary 0.8 m, LPF', S6.Stage6Config(chain=LP15_6, stage5=cfg6('sfcw', ((0.8, 0.0),))), S6.ROUTE_62B),
    ('sawtooth I/Q, LPF 1500 / 1650 Hz', S6.Stage6Config(chain=LP15_6, chain_q=F.design('butterworth', 4, 1650.0),
                                                        stage5=cfg6('sawtooth', ((0.8, 0.0),), iq=iqm.IQConfig())), S6.ROUTE_63_IQ),
    ('respiration equivalent input, LPF 1 Hz', S6.Stage6Config(chain=LP1_6, respiration=RESP6), S6.ROUTE_62B_RESP),
    ('respiration equivalent input, HPF 0.1 Hz + LPF 1 Hz', S6.Stage6Config(chain=CAS.IFChain(hpf=HP01_6, lpf=LP1_6),
                                                                            respiration=RESP6), S6.ROUTE_63_RESP),
]
print(f"{'configuration':58s} | {'deterministic':34s} | noise | snr | realization | aaf")
for name_, c_, _ in ROUTED6:
    r_ = S6.plan_route(c_)
    print(f"{name_:58s} | {SHORT6[r_['deterministic']]:34s} | {SHORT6[r_['noise']]} | {SHORT6[r_['snr']]} | "
          f"{SHORT6[r_['realization']]} | {SHORT6[r_['aaf']]}")
saw08 = cfg6('sawtooth', ((0.8, 0.0),))
REFUSE6 = [
    ('moving target through HPF + LPF', 'moving targets through a multi-section',
     dict(chain=two6, stage5=cfg6('sawtooth', ((0.8, 0.3),)))),
    ('triangle through HPF + LPF', 'triangle waveform through a multi-section', dict(chain=two6, stage5=cfg6('triangle', ((0.8, 0.0),)))),
    ('I/Q with a moving target', 'I/Q architecture with moving',
     dict(chain=LP15_6, stage5=cfg6('sawtooth', ((0.8, 0.3),), iq=iqm.IQConfig()))),
    ('I/Q with amplifier noise', 'I/Q noise',
     dict(chain=CAS.IFChain(lpf=LP15_6, e_n_v_per_sqrt_hz=1e-6), stage5=cfg6('sawtooth', ((0.8, 0.0),), iq=iqm.IQConfig()))),
    ('realization with the 5.5 mixer-noise PSD', 'realization with the Stage 5',
     dict(chain=CAS.IFChain(lpf=LP15_6, e_n_v_per_sqrt_hz=1e-6),
          stage5=cfg6('sawtooth', ((0.8, 0.0),), noise=mn.MixerNoiseConfig(additive_density_v2_hz=2e-17, additive_band_hz=1e5)),
          realization=S6.RealizationSpec(seed=1))),
    ('AAF components of a moving target', 'moving targets or SFCW',
     dict(chain=LP15_6, stage5=cfg6('sawtooth', ((0.8, 0.3),)), aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0)))),
    ('AAF range of interest with a CW scene (rule C6)', 'range-to-beat',
     dict(chain=LP15_6, stage5=cfg6('cw', ((0.8, 0.0),)), aaf=S6.AAFSpec(fs_hz=4000.0, band_of_interest_hz=(0.0, 500.0), range_of_interest_m=0.5))),
    ('chain_q outside an I/Q scene (rule C6)', 'chain_q', dict(chain=LP15_6, chain_q=LP15_6, stage5=saw08)),
    ('SNR without a noise source', 'needs a noise source',
     dict(chain=LP15_6, stage5=saw08, snr=S6.SNRSpec(case='tone', f_b_hz=1.0, amplitude_v=1.0))),
    ('settling_policy outside 6.2b (rule C6)', 'settling_policy', dict(chain=LP15_6, stage5=saw08, settling_policy='flag')),
]
ref_ok6 = []
for name_, key_, kw_ in REFUSE6:
    try:
        S6.Stage6Config(**kw_)
        ref_ok6.append(False); print(f'NOT REFUSED: {name_}')
    except S6.Stage6Refusal as exc:
        ref_ok6.append(key_ in str(exc))
        print(f'REFUSED  {name_:46s}: {str(exc)[:150]} ...')
chk6('6.R every routed configuration takes the block of the route table (8 configurations, incl. SFCW and both respiration routes)',
     all(S6.plan_route(c_)['deterministic'] == exp_ for _, c_, exp_ in ROUTED6), '6.6 record section 2')
chk6('6.R scene A: noise 6.4a, cross-check 6.4b Lyapunov, SNR 6.4b, realization 6.4b, AAF 6.5; scene B: no noise, nothing else requested',
     tuple(rA.route[k_] for k_ in ('noise', 'noise_cross_check', 'snr', 'realization', 'aaf')) ==
     (S6.ROUTE_NOISE, S6.ROUTE_XCHECK, S6.ROUTE_SNR, S6.ROUTE_REAL, S6.ROUTE_AAF)
     and all(rB.route[k_] == S6.NOT_REQUESTED for k_ in ('noise', 'snr', 'realization', 'aaf')) and rB.noise is None, 'route table')
chk6(f'6.R every unsupported combination is REFUSED (Stage6Refusal) with a message naming it ({len(REFUSE6)} cases)',
     all(ref_ok6) and len(ref_ok6) == len(REFUSE6), 'rule C6, named refusals')
""")

# ------------------------------------------------------------------------------------------------ kinds table
md(r"""
## 6.K What each output is

**Question.** Which field of `Stage6Result` is a deterministic value, a bound, an estimate, a realization, an
expected / time-averaged value, a parameter or an indicator, and when is a result **NOT EVALUATED** or **NOT
COMPUTED**? **Prediction:** the kinds of `docs/reviews/6.6_integration_record.md` section 3; a swept-LO scene with a
declared RF noise spectrum gives a 6.4a total that is NOT EVALUATED (6.4c not wired), so its SNR is NOT COMPUTED
(D-2); the CW-respiration SNR case is NOT EVALUATED by 6.4b by design.
""")

code(r"""
META6 = {'validity_note', 'units', 'kinds', 'conventions', 'reference_planes', 'label', 'scope'}
FIELDS6 = [f_.name for f_ in dataclasses.fields(S6.Stage6Result) if f_.name not in META6]
VOCAB6 = {'deterministic_value', 'deterministic_transfer', 'expected_value', 'time_averaged', 'realization', 'bound',
          'indicator', 'estimate', 'parameter', 'coordinate', 'representation'}
print(f"{'field':24s} | {'kind':22s} | in scene A | unit")
for f_ in FIELDS6:
    v_ = getattr(rA, f_)
    present = 'None' if v_ is None else ('empty' if (isinstance(v_, (tuple, str)) and len(v_) == 0) else 'yes')
    print(f'{f_:24s} | {rA.kinds[f_]:22s} | {present:10s} | {rA.units[f_][:70]}')
# NOT EVALUATED / NOT COMPUTED cases
c5D = cfg6('sawtooth', ((R_NEAR6, 0.0),), noise=mn.MixerNoiseConfig(additive_density_v2_hz=2e-17, additive_band_hz=1e5))
r5D0 = s5.simulate(c5D, t6[:8])
spD = mn.RFNoiseSpectrum(density_w_hz=1.0e-18, f_low_hz=800.0, f_high_hz=1200.0, impedance_ohm=float(r5D0.rf_impedance_ohm))
c5D_rf = dataclasses.replace(c5D, noise=dataclasses.replace(c5D.noise, rf_noise=spD))
snrD = S6.SNRSpec(case='tone', f_b_hz=fb6(R_NEAR6), amplitude_v=float(A6[0]))
rD0 = S6.simulate(S6.Stage6Config(chain=CAS.IFChain(lpf=LP6, e_n_v_per_sqrt_hz=1e-6), stage5=c5D, snr=snrD), t6)
rD = S6.simulate(S6.Stage6Config(chain=CAS.IFChain(lpf=LP6, e_n_v_per_sqrt_hz=1e-6), stage5=c5D_rf, snr=snrD), t6)
rE = S6.simulate(S6.Stage6Config(chain=CAS.IFChain(lpf=LP1_6, e_n_v_per_sqrt_hz=1e-6), respiration=RESP6,
                                 snr=S6.SNRSpec(case='cw_respiration', r_if_ohm=50.0)), tR6)
print()
print('swept LO, additive 5.5 noise only     : SNR', rD0.snr.status, f'{rD0.snr.snr_db:.2f} dB |', rD0.snr_note[:90], '...')
print('swept LO + declared RF noise spectrum : 6.4a total', rD.noise.total_variance_v2, '| complete', rD.noise.complete,
      '| snr', rD.snr, '|', rD.snr_note[:110], '...')
print('CW respiration equivalent input       : SNR', rE.snr.status, '|', str(rE.snr.reason)[:110], '...')
print('Stage 5 noise cross-check             :', rD0.noise_cross_check['stage5_noise']['status'][:90])
chk6('6.K every Stage6Result field has a kind from the binding vocabulary and a unit; label SYNTHETIC on every run',
     set(rA.kinds) == set(FIELDS6) and set(rA.units) == set(FIELDS6) and set(rA.kinds.values()) <= VOCAB6
     and all(r_.label == 'SYNTHETIC' for r_ in (rA, rB, rC, rD, rE, rU)), 'vocabulary (CONTRACTS section 3)')
chk6('6.K swept LO with additive noise only: SNR EVALUATED but labelled partial (D-2); with an RF noise spectrum the 6.4a total '
     'is NOT EVALUATED (NaN) and the SNR NOT COMPUTED',
     rD0.snr.status == 'EVALUATED' and 'NOT the total receiver SNR' in rD0.snr_note and not rD.noise.complete
     and math.isnan(float(rD.noise.total_variance_v2)) and rD.snr is None and rD.snr_note.startswith('NOT COMPUTED'), 'D-2')
chk6('6.K CW respiration SNR is NOT EVALUATED by 6.4b design (no number); the 5.5 PSD is NOT CROSS-CHECKED (stated)',
     rE.snr.status == 'NOT EVALUATED' and rE.snr.snr is None
     and rD0.noise_cross_check['stage5_noise']['status'].startswith('NOT CROSS-CHECKED'), '6.4b, R6.6-02')
""")

md(r"""
## Check block (Part 6)
""")

code(r"""
for c_ in checks6: print(f'[{c_[1]}] {c_[0]}  ({c_[2]})')
print(len(checks6), 'checks (Part 6)')
print(f'Part 6 execution time {time.time() - T_PART6:.1f} s')
print('ALL PASS' if all(c_[1] == 'PASS' for c_ in checks6) else 'SOME CHECKS FAILED')
assert all(c_[1] == 'PASS' for c_ in checks6), 'a Part 6 check failed'
""")

md(r"""
## Part 6 summary — the Stage 6 chain in NB-C2

| What NB-C2 shows (SYNTHETIC, EXAMPLE parameters, scaled scenes) | Where |
|---|---|
| Ideal analog filter primitives: magnitude, group delay, step and settling, $B_n$, steady attenuation (6.1) | Part 1 |
| Deterministic IF through one filter with certified bounds, masks, warm-up (6.2a) | Part 2 |
| Moving targets, triangle, SFCW, CW respiration **equivalent IF-node input**; I/Q branches, AC coupling, cascades (6.2b, 6.3) | Part 3 |
| Noise PSD and variance, one-/two-sided conventions, sample paths, filtered SNR against listed sources (6.4a, 6.4b) | Part 4 |
| Anti-alias analysis for a parametric $f_s$; digital filtering after sampling is NOT equivalent to analog anti-aliasing (6.5) | Part 5 |
| The integrated chain `stage6.simulate`: route table, refusals, composition = direct block calls, limiting cases, the kind of every output (6.6) | Part 6 |

| What NB-C2 does NOT show | Reason |
|---|---|
| Any laboratory value (filters, gains, noise densities, ADC) | UNKNOWN; every value is an EXAMPLE |
| A total receiver SNR | D-2: only partial SNRs against listed sources; swept-LO converted RF noise is NOT EVALUATED (6.4c optional, not wired into `stage6`) |
| 1/f noise, TX/LO phase noise, leakage-path noise, mixer nonlinearity | excluded sources (D-4, L5-09) |
| I/Q noise statistics, AAF of I/Q scenes, multi-section chains for moving / triangle / SFCW scenes | refused by `stage6` (no composing block) |
| An end-to-end respiration simulation | Parts 3 and 6 use a labelled **equivalent IF-node input** |
| Sampling, quantization, ADC models; FFT, estimation, detection | Stage 7; Stage 8 |
| Any physical or experimental validation | every number is SYNTHETIC; numerical consistency ≠ experimental validation ≠ hardware feasibility |

**Execution.** Executed locally (headless, nbclient); **execution in Colab is pending** the researcher's confirmation.
**Acceptance.** Only 6.1 and 6.2a are FORMALLY ACCEPTED by the researcher; 6.2b, 6.3, 6.4a, 6.4b, 6.5 and 6.6 are
implemented, independently reviewed and their findings resolved, but **not formally accepted**. The Stage 6 A–J gate
remains open (G: Colab execution pending; J: researcher acceptance pending).
""")

md(r"""
## NB-C2 status (Parts 1–6)

| Part | Increment | Status (SYNTHETIC; executed locally, Colab execution pending researcher confirmation) |
|---|---|---|
| 1 | 6.1 filter primitives | FORMALLY ACCEPTED by the researcher (2026-11-21) |
| 2 | 6.2a IF propagation through one filter | FORMALLY ACCEPTED by the researcher (2026-11-25) |
| 3 | 6.2b moving targets / triangle / SFCW / CW respiration equivalent input; 6.3 I/Q, AC coupling, cascades | implemented, independently reviewed, findings resolved — **not formally accepted** |
| 4 | 6.4a noise PSD and variance; 6.4b sample paths, observable IF, filtered SNR | implemented, independently reviewed, findings resolved — **not formally accepted** |
| 5 | 6.5 anti-alias filter and ideal-sampler demonstration | implemented, independently reviewed, findings resolved — **not formally accepted** |
| 6 | 6.6 integration (`stage6.simulate`) | implemented, independently reviewed (ACCEPT WITH CHANGES, 0/0/4/4), findings resolved — **not formally accepted** |

The Part 2 status box ("researcher acceptance of 6.2a is pending") was written before the researcher accepted 6.2a
on 2026-11-25; Parts 1–2 cells are kept unchanged, and this table gives the current status.

**What NB-C2 does NOT show (Parts 1–6):** any laboratory value (filters, ADC, noise: UNKNOWN); 1/f noise (D-4);
TX/LO phase noise and leakage-path noise; swept-LO converted RF noise (optional 6.4c, not used); a total receiver SNR;
quantization and any ADC model (Stage 7); FFT, estimation and detection (Stage 8); an end-to-end respiration
simulation (Parts 3 and 6 use a labelled **equivalent IF-node input**); any physical validation. Every number is SYNTHETIC.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "colab": {"provenance": []}})
OUT.write_text(nbf.writes(nb), encoding="utf-8")
print("wrote", OUT)
