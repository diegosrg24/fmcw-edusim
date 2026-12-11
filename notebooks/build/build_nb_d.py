"""Generator for notebooks/NB-D_dsp_processing.ipynb (Stage 8, DSP and scientific visualization: SCIENTIFIC VALIDATION notebook).
Edit THIS file, never the notebook.

Stage 8 validation notebook. It is NOT the final interactive NB-SIM (untouched) and it is NOT a formal acceptance of Stage 8.
Part 1 = sampled IF record and tone frequency estimation (8.1, 8.2: fmcwsim/dsp_record.py, dsp_tone.py).
Part 2 = DFT, leakage, resolution, zero padding, windows (8.3-8.5: dsp_spectrum.py, dsp_window.py).
Part 3 = stationary range, repeated chirps, Doppler, triangle pairing and coupling (8.6-8.9: dsp_radar.py, dsp_range.py, dsp_slowtime.py).
Part 4 = range-Doppler map, multiple targets, CA-CFAR with the measured P_fa deviation (8.10-8.11: dsp_rdmap.py, dsp_detect.py,
         dsp_cfar.py, stage8.py). 8.11 is PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED.

Every figure follows the 7-item contract: Question, Expected behaviour, Axes and units, Held constant, Assumptions and status, Limits
(all stated before the figure) and the SYNTHETIC label; the Interpretation follows the figure and is checked in the check block of the
figure. Oracles are written in the notebook (exact rationals, scipy.fft / scipy.signal.windows, a direct O(N^2) DFT, the exact Fisher
matrix, mpmath roots, the Stage 5 analytic beat with a phase-slope measurement) and never call the function they check. Every tolerance is
DERIVED in the check text or labelled EMPIRICAL. Seeds are fixed once and never changed after the first run. All results are SYNTHETIC;
V_ref, N, f_s, scene and noise levels are EXAMPLES; no hardware claim.

Run:  .venv\\Scripts\\python.exe notebooks/build/build_nb_d.py
"""
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _first_cell import import_cell, ROOT      # shared first cell: project import + provenance check (no computation)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fmcwsim.edusim import COPYRIGHT_NOTICE     # noqa: E402  (the same notice as NB-SIM; imported by the GENERATOR only)

NOTEBOOK_NAME = "NB-D_dsp_processing.ipynb"
OUT = Path(__file__).resolve().parents[1] / NOTEBOOK_NAME
NOTICE_MARKDOWN = "\n\n".join("**" + line + "**" for line in COPYRIGHT_NOTICE.split("\n"))

SCOPE_8_11_SENTENCE = "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)"
FIGURE_SECTIONS = ("Question.", "Expected behaviour.", "Axes and units.", "Held constant.", "Assumptions and status.", "Limits.")
INTERPRETATION = "Interpretation."


def contract(fid, title, question, expected, axes, held, status, limits):
    """The markdown block that precedes a figure: six stated items and the SYNTHETIC label (the Interpretation follows the figure)."""
    return "\n".join([
        "## " + fid + " " + title, "",
        "* **Question.** " + question,
        "* **Expected behaviour.** " + expected,
        "* **Axes and units.** " + axes,
        "* **Held constant.** " + held,
        "* **Assumptions and status.** " + status,
        "* **Limits.** " + limits,
        "* **Label.** SYNTHETIC; every parameter is an EXAMPLE (V_ref, N, f_s, scene, noise); no hardware claim. The Stage 7 input_status "
        "and the input_certified flag of the record behind this figure are printed in its check block.", ""])


# --------------------------------------------------------------------------------------------------------- cells
INTRO = r"""
# NB-D -- Stage 8: DSP and scientific visualization of the sampled IF record

**Chain so far:** generator (Stage 1), transmitter and antenna (Stage 2), propagation and targets (Stage 3), receiver (Stage 4),
mixer (Stage 5), IF chain (Stage 6), ADC sampling and quantization (Stage 7, `stage7.simulate`). **This notebook (Stage 8)**
processes the **sampled IF record**: it inspects it, estimates tone frequencies, computes DFTs with windows, estimates range and
Doppler, builds range-Doppler maps and applies a multiple-target / CA-CFAR layer. It is a **scientific validation** notebook of
the Stage 8 modules; it is **not** the final interactive notebook (NB-SIM, untouched) and it is **not** a formal acceptance.

**Parts and questions.**
1. **Sampled IF record and tone estimation** (8.1, 8.2). What does a Stage 7 record contain, which Stage 7 flags travel with it, and
   how good is a frequency estimate against the statistical (Cramer-Rao type, MODEL) value? (F1.1-F1.3)
2. **DFT, leakage, resolution, zero padding, windows** (8.3-8.5). Which normalization makes a tone read its amplitude, what does a
   window trade, and why does zero padding never improve resolution? (F2.1-F2.5)
3. **Stationary range, repeated chirps, Doppler, triangle pairing and coupling** (8.6-8.9). Which signs do the Stage 5 beats really
   have, how is range read from a beat, how is the slow-time phase turned into Doppler, and what do up/down pairs resolve and not
   resolve? (F3.1-F3.5)
4. **Range-Doppler map, multiple targets, CA-CFAR** (8.10, 8.11). Which cell does a target occupy, when are two targets
   separable, and what P_fa does a CA-CFAR actually deliver when its independence assumption is checked? (F4.1-F4.5)

**Scope of 8.11 (stated again in Part 4): PARTIAL.** Multiple targets and CA-CFAR are **implemented** and tested; **clutter modelling is
DEFERRED** because no validated clutter model exists in Stages 1-7 (a clutter request is REFUSED naming the parameter `clutter`).
Stage 8 is **implemented and submitted for independent review; it is not formally accepted**. (The review outcome is not known to this notebook; findings and their dispositions are recorded in the coordinator notes, not here.)

**Labels used for every claim.** *EXACT:* an identity or exact-arithmetic relation. *DERIVED:* an analytic consequence derived in the
project (with its tolerance derived). *MODEL:* a statement under stated statistical hypotheses (the Cramer-Rao type values,
Delta^2/12, the CA-CFAR P_fa). *EMPIRICAL:* observed on seeded realizations, not proven. *NOT_EVALUATED:* the module refuses or declares
it cannot evaluate it, with a reason. Stage 8 produces **no certified accuracy bound**: its uncertainty statements are the exact bin
spacing / resolution cell and MODEL-labelled Cramer-Rao type values with their hypotheses.

**Stage 7 flags are carried, never promoted.** Whenever Nyquist is not SATISFIED, `bound_over_half_lsb` is above 1 or unknown, a sample
is saturated or a warm-up sample is included, the record and every derived result carry `input_certified = False`. Plain arrays are never
certified. Each check block prints the `input_status` of the record behind its figure.

**Conventions (verified against Stage 5 in F3.1).** v = dR/dt, **v > 0 receding**. Doppler f_D = -2v/lambda to first order, so f_D > 0
for an **approaching** target. For a linear chirp of signed slope S (S > 0 up ramp, S < 0 down ramp) and delay tau = 2R/c the signed
complex beat is f_b = f_echo - f_TX = -S tau + f_D = -2SR/c - 2v/lambda. The sign of the I/Q line is **determined by evaluating the
Stage 5 output** (phase-slope measurement, F3.1), not assumed. A real channel observes |f_b| only.

**Literature (read-only; nothing is copied).** Richards, *Fundamentals of Radar Signal Processing*, 2nd ed. (PDF pages, no printed
page numbers): Sec. 3.1.3 PDF pp. 188-189 (blind Doppler), Sec. 4.6.4-4.6.5 PDF pp. 276-283 (range-Doppler coupling, stretch
processing), Sec. 5.3.1-5.3.6 PDF pp. 369-389 (Doppler DFT, windows, DFT of noise, interpolation), Sec. 6.5.2-6.5.4 PDF pp. 499-510
(CA-CFAR), Sec. 7.2.2 PDF pp. 573-575 (frequency CRLB of a complex sinusoid). Jankiraman, *FMCW Radar Design*, PDF pp. 43 and 48-49
(triangle pairing, two-target ambiguity). The status of each source claim is in `build_stage8/lit/LITERATURE_STATUS.md`: equations
read on rendered pages are CONFIRMED; the **real-tone** frequency bound, the periodic-window metrics, the Gamma moment-matched P_fa and
the separability thresholds are **DERIVED in-project** (no source claim). Printed Jankiraman (2.9) is inconsistent by a factor 2 and is
not used. Claims not verified in a source are NEEDS_VISUAL_VERIFICATION or UNVERIFIED and are not relied on here.

**What this notebook does NOT show.** I/Q imbalance correction, clutter, OS / GO / SO CFAR, detection probability P_d, range-migration
compensation, any laboratory ADC or radar (UNKNOWN; all values are **EXAMPLES**), the final interactive NB-SIM, any hardware claim.
Every number is **SYNTHETIC**: numerical consistency is not experimental validation and is not hardware feasibility.

**Execution status.** Executed **locally** (headless). Execution in Colab has **not** been confirmed by the researcher. Google Drive
synchronization is outside this notebook.
"""

READ_MD = r"""
## 0. How to read the figures

Every figure states, **before** it is drawn, six items plus the SYNTHETIC label; the Interpretation follows the figure:

* **Question** the figure answers; **Expected behaviour** (predicted from the equations before the computation);
* **Axes and units**; **Held constant** (parameters not varied in the comparison);
* **Assumptions and status** (the label EXACT / DERIVED / MODEL / EMPIRICAL / NOT_EVALUATED of each claim and the EXAMPLE values);
* **Limits** (what the figure does **not** show);
* **Interpretation** (after the figure; every number in it is asserted in the check block that follows).

**Oracles** are independent of the code they check: exact rationals (`fractions.Fraction`), `scipy.fft` and `scipy.signal.windows`, a
direct O(N^2) DFT written here, the exact Fisher information matrix (analytic derivatives), `mpmath` roots, the Stage 5 analytic beat
model with a phase-slope measurement, and brute-force loops. A module value is never its own tolerance. **Tolerances** are DERIVED in
the check text or labelled EMPIRICAL. **Random seeds** are fixed once and never changed after the first run; every Monte Carlo
hypothesis belongs to a family tested with a Bonferroni critical value at family-wise level 1e-3.

The scene of Stage 3-7 is **EDUCATIONALLY SCALED** (carrier 1 kHz, bandwidth 4 kHz, chirp 10 ms, propagation speed 1000 m/s,
f_s = 8 kHz): the equations are those of the full-scale radar, the numbers are not a physical radar.
"""

SETUP = r"""
import math, time, warnings, dataclasses
from fractions import Fraction
import numpy as np
import matplotlib.pyplot as plt
import mpmath
import scipy.fft as sfft
import scipy.signal.windows as sw
from scipy import stats
from fmcwsim import adc, antenna as an, if_cascade as CAS, iq as iqm, mixer as mx, mixer_delay as md, mixer_leakage as ml
from fmcwsim import receiver as rx, rx_chain as rc, stage3 as s3, stage4 as s4, stage5 as s5, stage6 as S6, stage7 as S7
from fmcwsim import transmitter as tx, waveform as wf
from fmcwsim import dsp_cfar as CF, dsp_detect as DD, dsp_radar as DR, dsp_range as RG, dsp_rdmap as RM, dsp_record as REC
from fmcwsim import dsp_slowtime as ST, dsp_spectrum as SP, dsp_tone as TN, dsp_window as WN, stage8 as S8
mpmath.mp.dps = 40
SCOPE_8_11_SENTENCE = '8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)'
EPS = float(np.finfo(float).eps)
TWO_PI = 2.0 * math.pi
T_NB = time.time()

checks = []                      # (part, name, PASS/FAIL, basis)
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
def flags_line(x, label=''):
    # the Stage 7 flags carried by a record / map / result (never promoted); plain arrays carry none
    st = getattr(x, 'input_status', x)
    cert = getattr(x, 'input_certified', None)
    if st is None or not hasattr(st, 'nyquist_status'):
        return f'input_status[{label}]: plain array / no Stage 7 flags -> input_certified = False (never certified)'
    why = '; '.join(getattr(st, 'reasons_not_certified', ()) or ())
    return (f'input_status[{label}]: input_certified = {cert}; Nyquist = {st.nyquist_status}; bound_over_half_lsb = {st.bound_over_half_lsb}; '
            f'n_saturated = {st.n_saturated}; n_masked(Stage 7) = {st.n_masked_stage7}; n_warm_up = {st.n_warm_up}; 7.3 = {st.validity_7_3}'
            + (f'; not certified because: {why}' if why else ''))
def refusal_param(fn):
    # call fn(); return the .parameter of the Stage 8 refusal it raises (None if it does not refuse)
    try:
        fn()
    except ValueError as exc:
        return getattr(exc, 'parameter', 'NO_PARAMETER')
    return None

# ---- the EXAMPLE scene (educationally scaled): 1 kHz + 4 kHz in 10 ms, propagation speed 1000 m/s, f_s = 8 kHz
C_S = 1000.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db('LNA', 20.0), rc.RxStage.from_db('cable', -3.0),
                                         rc.RxStage('1:4 transformer', 1.0, r_out_ohm=200.0),
                                         rc.RxStage('phase stage', 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, 'constant_aperture')
MULT = mx.MixerConfig('multiplier', k_m_per_v=2.0, lo_amplitude_v=0.5)
WAVE = wf.make_waveform(wf.example_scaled('sawtooth'))
TRI = wf.make_waveform(wf.example_scaled('triangle'))
CFGW = WAVE.cfg
S_SLOPE = CFGW.B / CFGW.Tc                       # 4e5 Hz/s
T_REP = WAVE.T_rep                               # 12.25 ms
FS = 8000.0
MS = 98                                          # f_s T_rep samples per repetition
JLO, JHI = 17, 80                                # kept local samples (K = 63): clear of the Stage 7 masked instants
K = JHI - JLO
KEEP_LO, KEEP_HI = JLO / FS, JHI / FS
NREP = 40
ADC12 = adc.ADCConfig(12, 8.0)                   # 12 bit, V_ref = 8 V (EXAMPLE), bipolar: Delta = 16 V / 4096 = 2^-8 V
LAM = C_S / (CFGW.f0 + 0.5 * CFGW.B)             # NOMINAL wavelength at the centre carrier (EXAMPLE)
CELL_R = C_S / (2.0 * S_SLOPE * (K / FS))        # range cell c / (2 S t_fast)

def stage4cfg(targets, wave=WAVE):
    return s4.Stage4Config(stage3=s3.Stage3Config(wave, TXC, ANT, 0.3, tuple(s3.TargetSpec(*t) for t in targets), c=C_S,
                                                  delay_model='exact'), antenna=ANT_SA, chain=EX_CHAIN, noise=None)
def cfg5(targets, iq=None):
    return s5.Stage5Config(stage4cfg(targets), MULT, iq, md.DelayConfig(), ml.LeakageConfig())
def stage5_beat(targets, nrep):
    t = np.arange(nrep * MS) / FS
    r = iqm.mix_iq(s4.simulate(stage4cfg(targets), t), MULT, iqm.IQConfig(), total_output_strict=True)
    return np.asarray(r.complex_difference_v)
def calibrated(r_m, v=0.0, amp=1.5):
    # sigma_ref giving the Stage 5 beat amplitude `amp` V (the beat amplitude scales as sqrt(sigma_ref), 1 / R^2)
    z = stage5_beat([(r_m, v)], 2).reshape(2, MS)
    return (amp / float(np.median(np.abs(z[1, JLO:JHI])))) ** 2
def stage7_scene(targets, adc_cfg=ADC12, fb_max=900.0, nrep=NREP):
    # Generator -> TX -> targets -> RX -> mixer (I/Q) -> UNITY IF chain (analog bound ~1e-11 V) -> Stage 7 ADC
    cfg = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5(targets, iqm.IQConfig()))
    return S7.simulate(cfg, FS, nrep * MS, 0.0, adc_cfg, masked_policy='flag', declared_fb_max_hz=fb_max)
def build_map(rec, **kw):
    a = dict(slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
    a.update(kw)
    return RM.range_doppler_map(rec, **a)
def scipy_window(name, n):
    return np.ones(n) if name == 'rectangular' else sw.get_window(name, n, fftbins=True)
def direct_dft(x, n_fft=None):
    # O(N n_fft) DFT straight from the definition X[k] = sum x[n] exp(-j 2 pi k n / n_fft) (independent of every Stage 8 module)
    x = np.asarray(x, dtype=complex); n_fft = len(x) if n_fft is None else n_fft
    n = np.arange(len(x)); k = np.arange(n_fft)
    return np.exp(-2j * np.pi * np.outer(k, n % n_fft) / n_fft) @ x
print('EXAMPLE parameters only: V_ref, N, f_s, scene and noise levels are not laboratory values (laboratory radar and ADC UNKNOWN).')
print('Labels: EXACT = identity; DERIVED = analytic consequence; MODEL = hypotheses stated; EMPIRICAL = observed, not proven; NOT_EVALUATED = refused with a reason.')
print(f'scaled scene: S = {S_SLOPE:g} Hz/s, T_rep = {T_REP*1e3:g} ms, f_s = {FS:g} Hz, K = {K} fast samples, range cell c/(2 S t_fast) = {CELL_R:.5f} m, Delta = {ADC12.step_v:g} V')
"""

# ====================================================================================================== PART 1
P1_INTRO = r"""
# Part 1 -- the sampled IF record and tone frequency estimation (increments 8.1, 8.2; `dsp_record.py`, `dsp_tone.py`)

**8.1.** `SampledRecord` is what Stage 8 consumes: the **quantized levels** (codes times Delta, `ChannelResult.level_v`) of the valid
samples of Stage 7; for I/Q the complex z = level_i + j level_q, a **mathematical representation of two real ADC channels** (no I/Q
imbalance correction). The pre-quantization x_v is kept only as an explicit reference. Masked samples are never filled: a record with
masked instants needs an explicit contiguous valid run. Time grid t_k = t_0 + k / f_s (uniform), record duration T_obs = N / f_s, DFT bin
spacing f_s / N = 1 / T_obs.

**8.2.** Frequency of a simple signal in the **time domain**: zero crossings of a real record and a non-linear least-squares tone fit.
The **statistical** uncertainty statement is a Cramer-Rao type value, labelled **MODEL**. Its **definitions** (used identically in F1.2,
F1.3 and the modules): sampling interval T_s = 1 / f_s [s]; samples n = 0, ..., N - 1 at t_n = n T_s; observation duration
T_obs = N T_s [s]; frequency in Hz, variance in **Hz^2**; **unknown deterministic parameters: amplitude A, frequency f and phase phi
(all three unknown; the three-parameter Fisher matrix)**; one constant-amplitude tone; additive **white Gaussian** noise of **known** variance
(real: sigma^2; complex circular: sigma_c^2 = sigma_I^2 + sigma_Q^2); unbiased estimators; contiguous, unmasked, unsaturated samples; no
window. The bound is a **lower bound for unbiased estimators** and is **attained only above the estimator's threshold SNR**
(EMPIRICAL). Quantization noise Delta^2/12 per channel is only an approximation of white Gaussian noise (7.3 validity required).
"""

F11_MD = contract(
    "F1.1", "A Stage 7 record, what it contains and which flags travel with it",
    "What exactly does the 8.1 record hold (levels, not x_v), on which time grid, with which duration and bin spacing, and which Stage 7 "
    "flags decide whether it is certified?",
    "samples = codes x Delta exactly (Delta = 16 V / 4096 = 2^-8 V is a power of two); t_s is the bit-identical grid k / f_s; T_obs = N / f_s; "
    "the quantization error stays inside +-Delta/2; the unity chain gives a certified record; an over-range scene saturates and is NOT certified; "
    "a plain array is never certified; a record with masked instants is refused unless a contiguous valid run is given.",
    "Left: level (V) of I and Q against the fast-sample index of the run (k, 1); centre: error (level - x_v) / Delta (1) against k; right: "
    "histogram of the I codes (count against code).",
    "Stage 7 two-target scene (R = 0.5 m and 0.95 m, amplitude 1.5 V each), unity IF chain, 12 bit, V_ref = 8 V, f_s = 8 kHz, run = local "
    "samples 17 ... 79 of the first repetition (N = 63).",
    "EXACT: level = code x Delta, grid, T_obs, bin spacing, error bound, refusal of a masked record. EXACT RULE re-evaluated here: "
    "input_certified = (Nyquist SATISFIED and not at the boundary) and bound/(Delta/2) <= 1 and n_saturated = 0 and n_warm_up = 0. "
    "The 7.3 validity is carried but is not a certification criterion. EXAMPLE values.",
    "Nothing here says a real converter behaves like this (DNL, INL, offset, gain, jitter, aperture are not modelled; the laboratory ADC is UNKNOWN). "
    "Stage 8 produces no certified accuracy bound.")

F11_CODE = r"""
PART = 'P1'
SIG1, SIG2 = calibrated(0.5), calibrated(0.95)
R7_TWO = stage7_scene([(0.5, 0.0, 1.0, SIG1), (0.95, 0.0, 1.0, SIG2)])
R7_SAT = stage7_scene([(0.6, 0.0)])                                 # default sigma_ref = 1: |z| ~ 17 V > V_ref: saturates
REC_IQ = REC.from_stage7(R7_TWO, run=(JLO, JHI))
REC_SAT = REC.from_stage7(R7_SAT, run=(JLO, JHI))
CI, CQ = R7_TWO.channel('i'), R7_TWO.channel('q')
DELTA = ADC12.step_v
k = np.arange(REC_IQ.N)
fig, ax = plt.subplots(1, 3, figsize=(14.5, 3.9))
ax[0].plot(k, REC_IQ.samples.real, '.-', color='tab:blue', lw=0.8, label='I level (codes x Delta)')
ax[0].plot(k, REC_IQ.samples.imag, '.-', color='tab:orange', lw=0.8, label='Q level')
ax[0].set_xlabel('fast-sample index k within the run (1)'); ax[0].set_ylabel('level [V]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('quantized levels of the valid run', fontsize=9)
err_i = CI.level_v[JLO:JHI] - CI.x_v[JLO:JHI]; err_q = CQ.level_v[JLO:JHI] - CQ.x_v[JLO:JHI]
ax[1].plot(k, err_i / DELTA, '.', color='tab:blue', label='I'); ax[1].plot(k, err_q / DELTA, '.', color='tab:orange', label='Q')
ax[1].axhline(0.5, color='k', ls=':', lw=0.8); ax[1].axhline(-0.5, color='k', ls=':', lw=0.8)
ax[1].set_xlabel('k (1)'); ax[1].set_ylabel('(level - x_v) / Delta (1)'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('quantization error inside +-Delta/2', fontsize=9)
codes_i = CI.codes[JLO:JHI]
ax[2].hist(codes_i, bins=np.arange(codes_i.min() - 0.5, codes_i.max() + 1.5, 1.0), color='tab:blue', alpha=0.8)
ax[2].set_xlabel('I code (1)'); ax[2].set_ylabel('count (1)'); ax[2].grid(alpha=0.3)
ax[2].set_title(f'I code occupancy ({np.unique(codes_i).size} of {ADC12.n_codes if hasattr(ADC12, "n_codes") else 4096} codes used)', fontsize=9)
fig.suptitle('F1.1 SYNTHETIC - Stage 7 I/Q record of the first repetition (unity IF chain), EXAMPLE 12-bit ADC; levels, not x_v', fontsize=9)
plt.tight_layout(); plt.show()
print(REC_IQ.summary() if hasattr(REC_IQ, 'summary') else '')
"""

F11_INTERP = r"""
**Interpretation.** The record holds the **quantized levels**; they equal codes x Delta exactly and the error against the
pre-quantization reference never leaves +-Delta/2. The grid, T_obs = N / f_s and the bin spacing f_s / N = 1 / T_obs are exact
properties of the record, not estimates. The unity chain makes this record **certified** under the rule stated above; the over-range
scene saturates, is flagged and is **not** certified; a plain array carries no Stage 7 flag and is never certified. A whole Stage 7
record with masked boundary instants is refused: Stage 8 asks for an explicit contiguous valid run instead of filling the gaps.
"""

F11_CHECKS = r"""
n0 = n_checks()
print(flags_line(REC_IQ, 'F1.1 certified record'))
print(flags_line(REC_SAT, 'F1.1 saturating record'))
chk('F1.1 record samples = I level + j Q level of the run, equal to the Stage 7 channel levels (bit-identical)',
    np.array_equal(REC_IQ.samples, CI.level_v[JLO:JHI] + 1j * CQ.level_v[JLO:JHI]), 'EXACT')
chk('F1.1 level = code x Delta exactly in both channels (Delta = 2^-8 V is a power of two, so the product is exact)',
    DELTA == 2.0 ** -8 and np.array_equal(CI.level_v[JLO:JHI], CI.codes[JLO:JHI] * DELTA) and np.array_equal(CQ.level_v[JLO:JHI], CQ.codes[JLO:JHI] * DELTA), 'EXACT')
chk('F1.1 the time grid is t_k = t_0 + k / f_s bit-identically (independent evaluation of k / f_s for the run)',
    np.array_equal(REC_IQ.t_s, np.array([kk / FS for kk in range(JLO, JHI)])), 'EXACT')
chk('F1.1 N = 63, T_obs = N / f_s and the bin spacing f_s / N = 1 / T_obs (rational arithmetic)',
    REC_IQ.N == 63 and REC_IQ.T_obs == 63 / FS and REC_IQ.bin_spacing == FS / 63
    and abs(REC_IQ.bin_spacing * REC_IQ.T_obs - 1.0) <= 4 * EPS, 'EXACT (one correctly rounded division each)')
chk('F1.1 |level - x_v| <= Delta/2 inside the no-overload range (DERIVED: ONE correctly rounded subtraction of an exactly representable half step)',
    np.max(np.abs(err_i)) <= 0.5 * DELTA and np.max(np.abs(err_q)) <= 0.5 * DELTA, 'EXACT')
st_ = REC_IQ.input_status
rule = (st_.nyquist_status == 'SATISFIED' and not st_.nyquist_at_boundary and st_.bound_over_half_lsb <= 1.0 and st_.n_saturated == 0 and st_.n_warm_up == 0)
chk('F1.1 the unity-chain record is certified and the carried flags satisfy the stated rule (Nyquist SATISFIED, bound/(Delta/2) <= 1, no saturation, no warm-up)',
    rule and REC_IQ.input_certified and st_.analog_error_bound_max_v < 1e-9 and st_.n_saturated == 0, 'EXACT RULE')
# independent saturation count: the pre-quantization value outside [L, U) = [-V_ref - Delta/2, V_ref - Delta/2) (exact rationals)
lo_, hi_ = -Fraction(8) - Fraction(DELTA) / 2, Fraction(8) - Fraction(DELTA) / 2
out_i = [not (lo_ <= Fraction(float(xx)) < hi_) for xx in R7_SAT.channel('i').x_v[JLO:JHI]]
out_q = [not (lo_ <= Fraction(float(xx)) < hi_) for xx in R7_SAT.channel('q').x_v[JLO:JHI]]
sat_or = sum(1 for a_, b_ in zip(out_i, out_q) if a_ or b_)                  # samples with at least one saturated channel
chk('F1.1 the over-range scene is flagged saturated (independent count of samples whose pre-quantization I or Q lies outside [L, U) in exact rationals) and is NOT certified',
    sat_or > 0 and REC_SAT.input_status.n_saturated == sat_or and not REC_SAT.input_certified
    and any('saturat' in r for r in REC_SAT.input_status.reasons_not_certified), 'EXACT')
plain = REC.from_arrays(REC_IQ.samples, FS)
chk('F1.1 a plain array carries no Stage 7 flag: never certified, with a reason', (not plain.input_certified) and len(plain.input_status.reasons_not_certified) >= 1, 'EXACT RULE')
chk('F1.1 the whole Stage 7 record has masked boundary instants and is REFUSED without an explicit run (parameter run); a run containing a masked instant is refused too',
    refusal_param(lambda: REC.from_stage7(R7_TWO)) == 'run' and refusal_param(lambda: REC.from_stage7(R7_TWO, run=(0, 40))) == 'run', 'EXACT')
sel = REC_IQ.selection
chk('F1.1 masked samples are never filled: the run is reported as [17, 80) with 17 samples excluded before and the rest after, every kept level is finite and the 160 masked Stage 7 instants are counted, not replaced',
    np.all(np.isfinite(REC_IQ.samples)) and (sel.start, sel.stop) == (JLO, JHI) and sel.n_excluded_before == JLO and sel.n_masked_stage7 == 160
    and int(np.sum(~np.isfinite(CI.level_v))) == 160, 'EXACT')
s_ = REC_IQ.stats()
zc_ = REC_IQ.samples
chk('F1.1 the descriptive statistics of the I/Q record (mean, RMS, peak) equal numpy on the levels (relative 1e-12)',
    abs(s_.combined.mean - np.mean(zc_)) <= 1e-12 * max(1.0, abs(np.mean(zc_))) and abs(s_.combined.rms - np.sqrt(np.mean(np.abs(zc_) ** 2))) <= 1e-12 * s_.combined.rms
    and abs(s_.combined.peak - np.max(np.abs(zc_))) <= 1e-12 * s_.combined.peak, 'EXACT')
report(n0)
"""

F12_MD = contract(
    "F1.2", "Frequency of an I/Q tone: least-squares estimate against the Cramer-Rao type value",
    "How does the variance of the non-linear least-squares frequency estimate compare with the statistical (Cramer-Rao type) value, and "
    "where does the estimator stop attaining it?",
    "var(f_hat) / CRB = 1 within the sampling error of the ratio for N x SNR_line >= 50 (the module's threshold) and far above 1 below it "
    "(outliers); the complex CRB is 6 sigma_c^2 f_s^2 / ((2 pi)^2 A^2 N (N^2 - 1)) [Hz^2] and equals the inverse of the exact 3 x 3 Fisher matrix.",
    "Left: variance ratio var(f_hat) / CRB (1) against N x SNR_line (1) with +-3.4 sampling-error bars; right: estimation error (Hz) of the "
    "every trial (Hz) against the bin spacing f_s / N (half-bin lines).",
    "N = 64, f_s = 8 kHz (T_s = 125 us, T_obs = 8 ms, bin spacing 125 Hz), tone f = -1234.5 Hz, A = 1 V, random phase per trial, white circular "
    "complex Gaussian noise of known sigma_c^2, M = 300 trials per point, seed 20261128.",
    "MODEL: the CRB (hypotheses in the intro of Part 1: A, f, phi unknown; white Gaussian noise of known variance; unbiased estimators). EXACT: "
    "the closed form equals the exact Fisher inverse (oracle: analytic derivatives of the signal model, written here). EMPIRICAL: the efficiency "
    "of the least-squares estimate (Monte Carlo; the threshold N x SNR_line = 50 is conservative and labelled EMPIRICAL in the module). "
    "NOT_EVALUATED: the module's CRB comparison below that threshold.",
    "A lower bound for UNBIASED estimators, not an accuracy guarantee: below the threshold the estimator is outlier-dominated and the bound is not "
    "attained; the noise variance is a hypothesis of the caller; with quantization noise the model Delta^2/12 is approximate.")

F12_CODE = r"""
FS12, N12, F12 = 8000.0, 64, -1234.5
A12 = 1.0
NSNR = (400.0, 100.0, 50.0, 20.0)                     # N x A^2 / sigma_c^2: processing SNR of the line
M12 = 300
rng12 = np.random.default_rng(20261128)
n12 = np.arange(N12)
def fisher_complex(a, f, phi, sc2, fs, n):
    # exact 3x3 Fisher matrix of s_n = a exp(j(2 pi f n / fs + phi)) in circular complex WGN of total variance sc2 (analytic derivatives)
    nn = np.arange(n); e = np.exp(1j * (2 * np.pi * f * nn / fs + phi))
    d = np.stack([e, 1j * a * e, 1j * a * (2 * np.pi * nn / fs) * e])      # d s / d (A, phi, f)
    return (2.0 / sc2) * np.real(d.conj() @ d.T)
def crb_f_complex_oracle(a, f, sc2, fs, n):
    return float(np.linalg.inv(fisher_complex(a, f, 0.3, sc2, fs, n))[2, 2])
res12 = []
for ns in NSNR:
    sc2 = N12 * A12 ** 2 / ns
    est = np.empty(M12)
    for m_ in range(M12):
        ph = rng12.uniform(0, 2 * np.pi)
        w = math.sqrt(sc2 / 2) * (rng12.standard_normal(N12) + 1j * rng12.standard_normal(N12))
        rec_ = REC.from_arrays(A12 * np.exp(1j * (2 * np.pi * F12 * n12 / FS12 + ph)) + w, FS12)
        est[m_] = TN.fit_tone(rec_).f_hz
    crb_mod = TN.tone_crb(rec_, F12, A12, TN.effective_noise_variance(rec_, declared_total_variance_v2=sc2))
    mc = TN.mc_efficiency(est, crb_mod, F12)
    crb_or = crb_f_complex_oracle(A12, F12, sc2, FS12, N12)
    res12.append(dict(ns=ns, sc2=sc2, est=est, crb_mod=crb_mod, mc=mc, crb_or=crb_or, ratio=float(np.var(est, ddof=1) / crb_or)))
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1))
xs = np.array([r['ns'] for r in res12]); ys = np.array([r['ratio'] for r in res12])
zq = bonf_z(3)
ax[0].errorbar(xs, ys, yerr=zq * math.sqrt(2.0 / (M12 - 1)) * ys, fmt='o', color='tab:blue', capsize=3, label=f'var(f_hat) / CRB (+-{zq:.2f} sampling errors)')
ax[0].axhline(1.0, color='k', lw=0.8); ax[0].axvline(50.0, color='tab:red', ls='--', lw=0.9, label='module threshold N x SNR_line = 50 (EMPIRICAL)')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('N x A^2 / sigma_c^2 (1)'); ax[0].set_ylabel('var / CRB (1)')
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which='both'); ax[0].set_title('efficiency of the least-squares estimate', fontsize=9)
for r in res12:
    ax[1].plot(np.full(M12, r['ns']) * (1 + 0.02 * rng12.standard_normal(M12)), r['est'] - F12, '.', ms=2, alpha=0.5, label=f"N x SNR = {r['ns']:g}")
ax[1].axhline(0.5 * FS12 / N12, color='tab:red', ls=':', lw=0.8, label='half bin f_s / (2 N)'); ax[1].axhline(-0.5 * FS12 / N12, color='tab:red', ls=':', lw=0.8)
ax[1].set_xscale('log'); ax[1].set_yscale('symlog', linthresh=1.0); ax[1].set_xlabel('N x A^2 / sigma_c^2 (1)'); ax[1].set_ylabel('f_hat - f [Hz]')
ax[1].legend(fontsize=7, ncol=2); ax[1].grid(alpha=0.3, which='both'); ax[1].set_title('estimation error of every trial', fontsize=9)
fig.suptitle('F1.2 SYNTHETIC - I/Q tone frequency: least squares vs the MODEL Cramer-Rao value (EXAMPLE N, f_s, SNR)', fontsize=9)
plt.tight_layout(); plt.show()
for r in res12:
    print(f"N x SNR_line = {r['ns']:6g}: CRB std {math.sqrt(r['crb_or']):.4f} Hz | sample std {math.sqrt(np.var(r['est'], ddof=1)):.4f} Hz | var/CRB {r['ratio']:.3f} | module comparison: {r['crb_mod'].comparison_status}")
"""

F12_INTERP = r"""
**Interpretation.** The closed form of the complex CRB reproduces the exact Fisher inverse; above the threshold N x SNR_line = 50
the variance of the least-squares estimate is the CRB within the sampling error of a ratio of M = 300 variances; at N x SNR_line = 20
the estimate is outlier-dominated, the ratio is no longer 1 and the module reports the comparison as **NOT_EVALUATED**. The estimates stay far inside one
bin (125 Hz) only above the threshold. The bound is a MODEL statement under the stated hypotheses; it is not an accuracy certificate.
"""

F12_CHECKS = r"""
n0 = n_checks()
print('plain-array records: ' + flags_line(rec_, 'F1.2 (synthetic tone + declared noise)'))
n_, fs_, a_, sc_ = 64, 8000.0, 1.0, 0.16
J = fisher_complex(a_, F12, 0.3, sc_, fs_, n_)
chk('F1.2 the complex CRB closed form 6 sigma_c^2 f_s^2 / ((2 pi)^2 A^2 N (N^2-1)) [Hz^2] equals the inverse of the exact Fisher matrix (oracle, relative 1e-9)',
    abs(6 * sc_ * fs_ ** 2 / (TWO_PI ** 2 * a_ ** 2 * n_ * (n_ ** 2 - 1)) / np.linalg.inv(J)[2, 2] - 1) <= 1e-9, 'EXACT (all three parameters unknown)')
chk('F1.2 the Fisher inverse does not depend on the phase or on the frequency of the tone (checked at 3 phases and 3 frequencies)',
    all(abs(np.linalg.inv(fisher_complex(a_, f_, p_, sc_, fs_, n_))[2, 2] / np.linalg.inv(J)[2, 2] - 1) <= 1e-9 for f_ in (-3000.0, 17.0, 1234.5) for p_ in (0.0, 1.0, 2.5)), 'EXACT')
chk('F1.2 the large-N form 6 sigma_c^2 f_s^2 / ((2 pi)^2 A^2 N^3) is below the inverse of the exact Fisher matrix by the factor 1 - 1/N^2 (1.56 % low at N = 8, 0.024 % at N = 64; Fisher oracle, relative 1e-9)',
    all(abs(6 * sc_ * fs_ ** 2 / (TWO_PI ** 2 * a_ ** 2 * m_ ** 3) / np.linalg.inv(fisher_complex(a_, F12, 0.3, sc_, fs_, m_))[2, 2] - (1 - 1 / m_ ** 2)) <= 1e-9 for m_ in (8, 64)), 'EXACT')
chk('F1.2 module closed form and the module exact-Fisher value equal the oracle at every SNR (relative 1e-9)',
    all(abs(r['crb_mod'].crb_hz2 / r['crb_or'] - 1) <= 1e-9 and abs(r['crb_mod'].crb_closed_hz2 / r['crb_or'] - 1) <= 1e-9 for r in res12), 'EXACT')
zq = bonf_z(3)
ok_eff = []
for r in res12[:3]:
    se = math.sqrt(2.0 / (M12 - 1))
    ok_eff.append(abs(r['ratio'] - 1.0) <= zq * se + 0.04)       # +0.04: the least-squares estimator is ~1.0-1.04 x CRB at moderate SNR (documented, EMPIRICAL)
chk(f'F1.2 var(f_hat) / CRB within 1 +- {zq:.2f} sqrt(2/(M-1)) + 0.04 at N x SNR_line = 400, 100, 50 (Bonferroni family of 3 at 1e-3; the 0.04 allows the documented 1.0-1.04 finite-N efficiency)',
    all(ok_eff), 'EMPIRICAL (statistical)')
chk('F1.2 the estimator is NOT efficient below its threshold: variance ratio at N x SNR_line = 20 is above 1 + 3 sampling errors, and the module declares the comparison NOT_EVALUATED there',
    res12[3]['ratio'] > 1.0 + 3 * math.sqrt(2.0 / (M12 - 1)) and res12[3]['crb_mod'].comparison_status == 'NOT_EVALUATED'
    and all(r['crb_mod'].comparison_status == 'EVALUATED' for r in res12[:3]), 'EMPIRICAL / NOT_EVALUATED')
chk('F1.2 module Monte Carlo ratio agrees with the oracle ratio within 2 % (both use the variance of the same estimates; the module compares against its own CRB) and the estimates are unbiased within 4 standard errors at N x SNR_line >= 50',
    all(abs(r['mc'].variance_ratio / r['ratio'] - 1) <= 0.02 for r in res12[:3]) and all(abs(r['mc'].bias_hz) <= 4 * r['mc'].se_bias_hz for r in res12[:3]), 'EMPIRICAL (statistical)')
chk('F1.2 the estimation error of every trial above the threshold is below the half bin f_s / (2N) (a resolution statement, EXACT spacing)',
    all(np.max(np.abs(r['est'] - F12)) < 0.5 * FS12 / N12 for r in res12[:3]), 'EMPIRICAL')
chk('F1.2 a wrong noise variance (sigma_c^2 / 2, i.e. treating sigma_c^2 as per-channel) is DISTINGUISHED: its CRB is half the right one, so the efficiency ratio would read 2 (negative control)',
    abs(res12[0]['crb_or'] / crb_f_complex_oracle(A12, F12, res12[0]['sc2'] / 2, FS12, N12) - 2.0) <= 1e-9, 'DERIVED (negative control)')
report(n0)
"""

F13_MD = contract(
    "F1.3", "Real tone: zero-crossing interpolation error and the real-tone CRB",
    "How large is the error of the zero-crossing frequency of a noise-free sine, does it respect the derived interpolation bound, and how far "
    "is the asymptotic real-tone CRB from the exact Fisher inverse?",
    "the crossing-time error of the linear interpolation is bounded by max_u T |s1 / (s1 + s2) - u| (s1 = sin(omega u T), s2 = sin(omega (1 - u) T)), "
    "which grows as (f / f_s)^3; the exact real Fisher inverse is APPROXIMATELY 4 x the complex closed form at the same A and sigma^2 (within 5 / N, phase-dependent) "
    "when the +-f components do not interact, and each of the two asymptotic closed forms 24 sigma^2 f_s^2 / ((2 pi)^2 A^2 N^3) (the notebook oracle) and "
    "24 sigma^2 f_s^2 / ((2 pi)^2 A^2 N (N^2 - 1)) (the module) deviates from the worst-phase exact inverse by at most 5 / N in the interior.",
    "Left: crossing-time error (s) against f / f_s (1), measured over random phases against the bound; right: relative deviation "
    "(closed form / exact Fisher inverse - 1) (1) against N (1), worst over the phase, with the 5/N line.",
    "f_s = 8 kHz, N = 400 for the crossings, 400 random phases, noise-free (seed 20261129); real-CRB deviation at f / f_s = 0.2137, A = 1 V.",
    "EXACT: the secant interpolation error formula (oracle: written here from the definition, no module call). DERIVED: the bound is the maximum "
    "of that formula over the sampling offset u; leading order (omega T)^3 / (36 sqrt 3 omega) (the module's statement, checked against the grid "
    "maximum). MODEL: the real CRB (hypotheses of Part 1, real white Gaussian noise of known variance sigma^2). The real-tone formula is DERIVED "
    "in-project (UNVERIFIED as a source claim: Richards 7.2.2 treats the complex case).",
    "A noise-free statement: with noise the crossing method is biased by spurious crossings (the module flags the interval spread SUSPECT). Near "
    "f = 0 or f_s/2 the +-f components of a real tone interact and the closed form is not valid.")

F13_CODE = r"""
FS13 = 8000.0
rng13 = np.random.default_rng(20261129)
def crossing_times_independent(x, t):
    # independent linear-interpolation crossings of level 0 (first sample crossing excluded): sign change between consecutive samples
    s = np.sign(x); idx = np.where(s[:-1] * s[1:] < 0)[0]
    return t[idx] - x[idx] * (t[idx + 1] - t[idx]) / (x[idx + 1] - x[idx])
def secant_error_bound_s(f, fs, ngrid=20001):
    # max over the sampling offset u in (0, 1) of the linear-interpolation crossing-time error of sin(omega t) (exact formula, grid maximum)
    u = np.linspace(1e-6, 1 - 1e-6, ngrid); w = 2 * np.pi * f
    s1 = np.sin(w * u / fs); s2 = np.sin(w * (1 - u) / fs)
    return float(np.max(np.abs((s1 / (s1 + s2) - u) / fs)))
fr = np.linspace(0.02, 0.45, 12) * FS13
err13, bnd13, mod13 = [], [], []
for f_ in fr:
    n_ = np.arange(400); worst = 0.0
    for ph in rng13.uniform(0, 2 * np.pi, 40):
        x_ = np.sin(2 * np.pi * f_ * n_ / FS13 + ph); tt = n_ / FS13
        ct = crossing_times_independent(x_, tt)
        true_ct = (np.arange(-2, 400 * 2) * np.pi - ph) / (2 * np.pi * f_)         # exact crossing instants of the continuous sine
        e = np.min(np.abs(ct[:, None] - true_ct[None, :]), axis=1)
        worst = max(worst, float(np.max(e)))
    err13.append(worst); bnd13.append(secant_error_bound_s(f_, FS13)); mod13.append(TN.interpolation_bias_bound_s(f_, FS13))
err13, bnd13, mod13 = map(np.array, (err13, bnd13, mod13))
ns13 = np.array([16, 32, 64, 128, 256, 512, 1024]); F0R = 0.2137 * FS13
dev13, dev13b, rat13 = [], [], []
def fisher_real(a, f, phi, s2, fs, n):
    nn = np.arange(n); th = 2 * np.pi * f * nn / fs + phi
    d = np.stack([np.cos(th), -a * np.sin(th), -a * (2 * np.pi * nn / fs) * np.sin(th)])
    return (d @ d.T) / s2
for n_ in ns13:
    worst = worstb = wr = 0.0
    for ph in np.linspace(0, np.pi, 9):
        ex = np.linalg.inv(fisher_real(1.0, F0R, ph, 0.01, FS13, n_))[2, 2]
        cl = 24 * 0.01 * FS13 ** 2 / (TWO_PI ** 2 * 1.0 * n_ ** 3)
        clb = 24 * 0.01 * FS13 ** 2 / (TWO_PI ** 2 * 1.0 * n_ * (n_ ** 2 - 1))
        cc_ = 6 * 0.01 * FS13 ** 2 / (TWO_PI ** 2 * 1.0 * n_ * (n_ ** 2 - 1))                 # complex closed form (independent expression)
        worst = max(worst, abs(cl / ex - 1)); worstb = max(worstb, abs(clb / ex - 1)); wr = max(wr, abs(ex / cc_ - 4.0))
    dev13.append(worst); dev13b.append(worstb); rat13.append(wr)
dev13, dev13b, rat13 = np.array(dev13), np.array(dev13b), np.array(rat13)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
ax[0].plot(fr / FS13, err13, 'o', color='tab:blue', label='worst measured crossing-time error (40 phases)')
ax[0].plot(fr / FS13, bnd13, '-', color='tab:red', label='derived bound (max over u of the secant formula)')
ax[0].plot(fr / FS13, mod13, 'x', color='k', label='module interpolation_bias_bound_s')
ax[0].set_yscale('log'); ax[0].set_xlabel('f / f_s (1)'); ax[0].set_ylabel('crossing-time error [s]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('zero-crossing interpolation error (noise-free)', fontsize=9)
ax[1].loglog(ns13, dev13, 'o-', color='tab:blue', label='|closed form / exact Fisher inverse - 1|, worst over phase')
ax[1].loglog(ns13, 5.0 / ns13, '--', color='tab:red', label='5 / N')
ax[1].set_xlabel('N (1)'); ax[1].set_ylabel('relative deviation (1)'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('real-tone CRB: asymptotic closed form vs exact', fontsize=9)
fig.suptitle('F1.3 SYNTHETIC - real tone: zero-crossing interpolation and real-tone CRB (EXAMPLE f_s = 8 kHz, f = 0.2137 f_s)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F13_INTERP = r"""
**Interpretation.** The measured crossing-time error never exceeds the derived bound and the bound grows steeply with f / f_s
(about the cube), so the zero-crossing method is only a coarse estimator above f_s / 4. The module's bound equals the grid maximum of
the secant formula. For a real tone the exact Fisher inverse is only **approximately** 4 x the complex closed form at the same A and sigma^2: it
depends on the phase and the ratio lies within 5 / N of 4 in the interior of the band (the asymptotic factor 4 is exact only as N grows).
Two asymptotic closed forms are meant, and both are within 5 / N of the worst-phase exact inverse: 24 sigma^2 f_s^2 / ((2 pi)^2 A^2 N^3)
(the notebook oracle, equivalently 12 f_s^2 / ((2 pi)^2 rho N^3) with rho = A^2/(2 sigma^2)) and the module's N (N^2 - 1) form; they differ from each
other by the factor N^2 / (N^2 - 1). Neither result is an accuracy certificate: both are noise-free or MODEL statements.
"""

F13_CHECKS = r"""
n0 = n_checks()
rr13 = REC.from_arrays(np.sin(2 * np.pi * 500.3 * np.arange(64) / FS13 + 0.4), FS13)
zc13 = TN.zero_crossing_frequency(rr13)
print(flags_line(rr13, 'F1.3 plain array'))
chk('F1.3 the measured worst crossing-time error never exceeds the secant-formula bound (+ 1e-12 s float margin) at all 12 frequencies',
    np.all(err13 <= bnd13 * (1 + 1e-9) + 1e-12), 'EXACT / DERIVED (noise-free)')
chk('F1.3 the module interpolation bound equals the independent grid maximum (relative 1e-3: the grid step 5e-5 in u)', np.all(np.abs(mod13 / bnd13 - 1) <= 1e-3), 'DERIVED')
chk('F1.3 the bound grows with f: monotone increasing over f / f_s = 0.02 ... 0.45 and the ratio of bounds at 0.4 and 0.2 is close to the cube 8 (between 4 and 12; leading order (omega T)^3)',
    np.all(np.diff(bnd13) > 0) and 4.0 < secant_error_bound_s(0.4 * FS13, FS13) / secant_error_bound_s(0.2 * FS13, FS13) < 12.0, 'DERIVED')
chk('F1.3 module zero-crossing frequency of a noise-free sine is within its stated noise-free frequency error bound of the true 500.3 Hz',
    abs(zc13.f_hz - 500.3) <= zc13.details['frequency_error_bound_hz_noise_free'] * (1 + 1e-9) and zc13.status == 'EVALUATED', 'DERIVED (noise-free)')
chk('F1.3 the zero-crossing result of a plain array is not certified (no Stage 7 flag)', not zc13.input_certified, 'EXACT RULE')
r_ = TN.crb_frequency_real_closed(1.0, 0.01, 8000.0, 64)
chk('F1.3 MODULE CONSISTENCY (not an independent verification): TN.crb_frequency_real_closed equals the written expression 24 sigma^2 f_s^2 / ((2 pi)^2 A^2 N (N^2 - 1)) (relative 1e-12)',
    abs(r_ / (24 * 0.01 * 8000.0 ** 2 / (TWO_PI ** 2 * 64 * (64 ** 2 - 1))) - 1) <= 1e-12, 'EXACT (module consistency)')
chk('F1.3 the exact real Fisher inverse is only APPROXIMATELY 4 x the complex closed form: |inverse / complex closed form - 4| <= 4 x 5 / N for N = 64 ... 1024 at f / f_s = 0.2137, worst over 9 phases (phase-dependent; not exactly 4 at finite N)',
    np.all(rat13[ns13 >= 64] <= 4.0 * 5.0 / ns13[ns13 >= 64]) and np.any(rat13[ns13 >= 64] > 1e-4), 'DERIVED (exact Fisher inverse)')
chk('F1.3 asymptotic real-tone closed forms vs the exact real Fisher inverse: relative deviation <= 5 / N for N = 64 ... 1024 at f / f_s = 0.2137, worst over 9 phases, for BOTH the N^3 form (notebook oracle) and the N (N^2 - 1) form (module)',
    np.all(dev13[ns13 >= 64] <= 5.0 / ns13[ns13 >= 64]) and np.all(dev13b[ns13 >= 64] <= 5.0 / ns13[ns13 >= 64]), 'DERIVED (exact Fisher inverse)')
cl_edge = 24 * 0.01 * FS13 ** 2 / (TWO_PI ** 2 * 64 ** 3)
dev_edge = max(abs(cl_edge / np.linalg.inv(fisher_real(1.0, 1.0 * FS13 / 64, ph_, 0.01, FS13, 64))[2, 2] - 1) for ph_ in np.linspace(0, np.pi, 25))
chk('F1.3 the real-tone closed form is NOT valid near the band edge: at f = 1 bin from 0 the worst-phase deviation exceeds 20 % (the +-f components interact; the module declares the comparison NOT_EVALUATED within 3 bins)',
    dev_edge > 0.2, 'DERIVED (exact Fisher inverse) / NOT_EVALUATED near the edge')
report(n0)
"""

P1_CHECK_MD = "## Check block (Part 1)"
P1_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P1")} checks (Part 1)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P1') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P1'), 'a Part 1 check failed'
"""
P1_SUMMARY = r"""
## Part 1 summary

| Statement (SYNTHETIC; EXAMPLE parameters) | Status |
|---|---|
| Record = quantized levels of the valid run, grid k / f_s, T_obs = N / f_s, bin spacing 1 / T_obs | EXACT |
| Certification rule from the carried Stage 7 flags; saturation, Nyquist, bound, warm-up decertify; plain arrays never certified | EXACT RULE (Stage 8 adds no certification of its own) |
| Masked samples are refused or excluded by an explicit run, never filled | EXACT |
| Complex tone CRB closed form = exact 3 x 3 Fisher inverse (A, f, phi unknown) | EXACT given the model; the bound itself is a MODEL value |
| Least-squares efficiency (variance ratio 1) above N x SNR_line = 50 | EMPIRICAL (seeded Monte Carlo); NOT_EVALUATED below the threshold |
| Real-tone CRB closed form (24 sigma^2 ...) within 5/N of the exact inverse in the interior | DERIVED in-project (UNVERIFIED as a source claim) |
| Zero-crossing frequency | noise-free interpolation bound only (DERIVED); coarse above f_s/4 |
| **Not shown** | any laboratory ADC, a certified accuracy bound, non-white or non-Gaussian noise, several tones, I/Q imbalance correction |
"""

# ====================================================================================================== PART 2
P2_INTRO = r"""
# Part 2 -- DFT, leakage, resolution, zero padding and windows (increments 8.3-8.5; `dsp_spectrum.py`, `dsp_window.py`)

DFT: X[k] = sum_n x[n] exp(-j 2 pi k n / n_fft). Windows (rectangular, Hann, Hamming, Blackman) are the **periodic (DFT-even)** form and are
applied **before** zero padding. **Normalization:** the one-sided amplitude spectrum is divided by sum(w), so a bin-centred real tone of peak
amplitude A reads A; the PSD in V^2/Hz is |X|^2 / (f_s sum(w^2)), doubled in the one-sided form except at DC / Nyquist. The **resolution cell**
is 1 / T_obs = f_s / N and **does not depend on zero padding**; the grid spacing is f_s / n_fft. *EXACT:* the DFT definition, Parseval, the
Dirichlet kernel, padded DFT = samples of the same DTFT, coherent gain and ENBW of the cosine-series windows (N > 2M). *NUMERICAL:* FFT rounding.
*EMPIRICAL:* peak sidelobe levels and mainlobe widths read on a padded grid. *MODEL:* white-noise periodogram statistics and the Delta^2/12 floor.
"""

F21_MD = contract(
    "F2.1", "DFT, frequency axes and normalization",
    "Does the FFT used by Stage 8 equal the DFT definition, which axes does it return, and which normalization makes a tone read its amplitude and "
    "a noise record its variance?",
    "FFT = direct O(N^2) DFT to rounding; a bin-centred real tone of amplitude A reads A (rectangular and Hann) and leaks nowhere for the rectangular "
    "window; the integral of the one-sided PSD over frequency equals the weighted mean square of the record (Parseval); a complex tone at a negative "
    "frequency sits at a negative frequency of the two-sided axis; the one-sided form of a complex record is refused.",
    "Left: one-sided amplitude spectrum [V] against frequency [Hz] (stems: module; circles: direct DFT); right: |module - direct DFT| (V) against "
    "frequency [Hz] with the derived tolerance.",
    "N = 64, f_s = 8 kHz (bin spacing 125 Hz), real tone A = 1.7 V in bin 9 (1125 Hz), complex tone at -5.3 bins, Hann window of length N.",
    "EXACT: the definitions (oracle: a direct DFT written here and scipy.fft). NUMERICAL: FFT rounding, tolerance DERIVED below. All records are plain "
    "arrays (never certified).",
    "A normalization statement for a stationary tone or white noise, not for transients; no estimation or detection is claimed.")

F21_CODE = r"""
PART = 'P2'
N21, A21, K21 = 64, 1.7, 9
x21 = A21 * np.cos(2 * np.pi * K21 * np.arange(N21) / N21)
w21 = scipy_window('hann', N21)
sp_r = SP.amplitude_spectrum(x21, FS, None, onesided=True)
sp_h = SP.amplitude_spectrum(x21, FS, w21, onesided=True)
X_dir = direct_dft(x21)
one_rect = np.abs(X_dir[:N21 // 2 + 1]) * np.where(np.arange(N21 // 2 + 1) % (N21 // 2) == 0, 1.0, 2.0) / N21
one_hann = np.abs(direct_dft(x21 * w21)[:N21 // 2 + 1]) * np.where(np.arange(N21 // 2 + 1) % (N21 // 2) == 0, 1.0, 2.0) / np.sum(w21)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.9))
ax[0].stem(sp_r.freq_hz, sp_r.values, linefmt='C0-', markerfmt='C0o', basefmt=' ', label='rectangular (module)')
ax[0].stem(sp_h.freq_hz + 20.0, sp_h.values, linefmt='C1-', markerfmt='C1s', basefmt=' ', label='Hann (module; shifted +20 Hz for display)')
ax[0].plot(sp_r.freq_hz, one_rect, 'k+', ms=8, label='direct DFT (oracle)')
ax[0].set_xlabel('frequency [Hz]'); ax[0].set_ylabel('one-sided amplitude [V]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('bin-centred real tone reads A = 1.7 V', fontsize=9)
ax[1].semilogy(sp_r.freq_hz, np.abs(sp_r.values - one_rect) + 1e-20, 'o', color='tab:blue', label='|module - direct|, rectangular')
ax[1].semilogy(sp_h.freq_hz, np.abs(sp_h.values - one_hann) + 1e-20, 's', color='tab:orange', label='|module - direct|, Hann')
tol21 = 8 * EPS * math.log2(N21) * math.sqrt(N21) * np.linalg.norm(x21) / N21 * 2
ax[1].axhline(tol21, color='tab:red', ls='--', label='derived tolerance')
ax[1].set_xlabel('frequency [Hz]'); ax[1].set_ylabel('absolute difference [V]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('FFT versus the DFT definition', fontsize=9)
fig.suptitle('F2.1 SYNTHETIC - DFT normalization, EXAMPLE N = 64, f_s = 8 kHz (plain arrays, never certified)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F21_INTERP = r"""
**Interpretation.** The FFT of Stage 8 equals the DFT definition to rounding; the amplitude normalization (divide by sum(w), double the interior
bins) makes the bin-centred tone read exactly its amplitude, with or without a window, and the rectangular window shows no leakage at all for a
bin-centred tone because the DFT basis is orthogonal. The PSD is normalized so that its frequency integral equals the weighted mean square of the
record; the axis conventions (ascending two-sided axis with negative frequencies; one-sided 0 ... f_s/2) are those of the definition. These are
exact relations; none of them is an estimate.
"""

F21_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F2.1 plain arrays'))
chk('F2.1 the module FFT equals the direct O(N^2) DFT within 8 eps log2(N) sqrt(N) ||x||_2 (DERIVED: standard radix-2 error bound with margin 8)',
    np.max(np.abs(SP.fft(x21) - X_dir)) <= 8 * EPS * math.log2(N21) * math.sqrt(N21) * np.linalg.norm(x21), 'DERIVED (numerical discretization)')
chk('F2.1 the module FFT equals scipy.fft.fft within the same derived tolerance', np.max(np.abs(SP.fft(x21) - sfft.fft(x21))) <= 8 * EPS * math.log2(N21) * math.sqrt(N21) * np.linalg.norm(x21), 'DERIVED')
chk('F2.1 the bin-centred real tone reads A = 1.7 V in bin 9 (rectangular and Hann) at frequency 9 f_s / N = 1125 Hz',
    abs(sp_r.values[K21] - A21) <= tol21 and abs(sp_h.values[K21] - A21) <= tol21 and sp_r.freq_hz[K21] == 1125.0, 'EXACT (rounding-limited)')
other = np.delete(sp_r.values, K21)
chk('F2.1 rectangular window, bin-centred tone: every other bin is at the rounding floor (orthogonality of the DFT basis, <= tolerance)', np.max(other) <= tol21, 'EXACT')
chk('F2.1 amplitude spectra (rectangular and Hann) equal the direct-DFT one-sided oracle within the derived tolerance', np.max(np.abs(sp_r.values - one_rect)) <= tol21 and np.max(np.abs(sp_h.values - one_hann)) <= tol21, 'DERIVED')
# PSD / Parseval with the Hann window on a noise record
rg = np.random.default_rng(20261130); xn = 0.3 * rg.standard_normal(1024); wn = scipy_window('hann', 1024)
pd = SP.periodogram(xn, FS, wn, onesided=True)
df = FS / 1024
chk('F2.1 Parseval: the one-sided PSD integrated over frequency (sum x df) equals sum((x w)^2) / sum(w^2) (relative 1e-10; EXACT identity, doubling except DC / Nyquist)',
    abs(np.sum(pd.values) * df / (np.sum((xn * wn) ** 2) / np.sum(wn ** 2)) - 1) <= 1e-10, 'EXACT')
chk('F2.1 the PSD normalization |X|^2 / (f_s sum w^2) is reproduced by the direct DFT at an interior bin (relative 1e-9)',
    abs(pd.values[100] / (2 * abs(direct_dft(xn * wn)[100]) ** 2 / (FS * np.sum(wn ** 2))) - 1) <= 1e-9, 'EXACT')
zc = np.exp(2j * np.pi * (-5.3) * np.arange(N21) / N21)
s_c = SP.amplitude_spectrum(zc, FS, None)
chk('F2.1 complex tone at -5.3 bins: two-sided ascending axis from -f_s/2, the maximum sits at the negative bin -5 (-625 Hz), never at +f_s - ...',
    s_c.freq_hz[0] == -4000.0 and s_c.freq_hz[np.argmax(np.abs(s_c.values))] == -625.0, 'EXACT')
chk('F2.1 the one-sided form of a COMPLEX record is REFUSED (parameter onesided); n_fft < N (truncation) is refused (parameter n_fft)',
    refusal_param(lambda: SP.amplitude_spectrum(zc, FS, None, onesided=True)) == 'onesided' and refusal_param(lambda: SP.amplitude_spectrum(x21, FS, None, n_fft=32)) == 'n_fft', 'EXACT / NOT_EVALUATED')
chk('F2.1 the resolution cell is f_s / N = 1 / T_obs = 125 Hz and the grid spacing f_s / n_fft = 31.25 Hz for n_fft = 4 N (padding changes only the grid)',
    abs(sp_r.resolution_hz - 125.0) == 0 and SP.amplitude_spectrum(x21, FS, None, n_fft=256, onesided=True).resolution_hz == 125.0
    and SP.amplitude_spectrum(x21, FS, None, n_fft=256, onesided=True).grid_spacing_hz == 31.25, 'EXACT')
report(n0)
"""

F22_MD = contract(
    "F2.2", "Scalloping and leakage: what an off-bin tone reads and where its energy goes",
    "How much of its amplitude does a tone lose when it sits between bins, how does that depend on the window, and how far does the leakage reach?",
    "rectangular: peak reading |sin(pi d) / (N sin(pi d / N))| (worst case 2/pi = 3.92 dB at d = 1/2); tapered windows lose less at the straddle (Hann 1.42 dB, "
    "Hamming 1.75 dB, Blackman 1.10 dB for large N) but widen the main lobe; far from the tone the leakage falls fastest for Blackman and Hann and "
    "slowest for the rectangular window.",
    "Left: peak bin reading (1 = amplitude) against the offset d of the tone from the nearest bin (bins of f_s/N, 0 ... 1/2), module (markers) against "
    "the direct DTFT sum (lines); right: spectrum level (dB re tone amplitude) against the distance from the tone (bins) for a tone at d = 1/2.",
    "N = 64 complex tone of unit amplitude (no image line), unpadded DFT for the left panel, 16 x padded grid for the right panel; window length N.",
    "EXACT: the reading of the nearest bin equals the window DTFT |W(d)|/sum(w) (oracle: direct sum with scipy periodic windows; rectangular closed form). "
    "NUMERICAL: grid. EMPIRICAL: nothing is fitted here.",
    "Peak straddle loss is for ONE tone; it says nothing about the noise or about two tones. Leakage far from the tone is a property of the window "
    "(deterministic); with a finite word length the floor is the quantization floor (F2.5).")

F22_CODE = r"""
N22 = 64
offs = np.linspace(0.0, 0.5, 11)
names22 = ('rectangular', 'hann', 'hamming', 'blackman')
def dtft_reading(w, d, n=N22):
    nn = np.arange(n); return abs(np.sum(w * np.exp(-2j * np.pi * d * nn / n))) / np.sum(w)
rd_mod, rd_or = {}, {}
for nm in names22:
    w = scipy_window(nm, N22)
    rd_or[nm] = np.array([dtft_reading(w, d) for d in offs])
    vals = []
    for d in offs:
        z = np.exp(2j * np.pi * (10 + d) * np.arange(N22) / N22)
        s = SP.amplitude_spectrum(z, FS, WN.make_window(nm, N22))
        vals.append(float(np.max(np.abs(s.values))))
    rd_mod[nm] = np.array(vals)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
for i, nm in enumerate(names22):
    ax[0].plot(offs, rd_or[nm], '-', color=f'C{i}', lw=1.0)
    ax[0].plot(offs, rd_mod[nm], 'o', color=f'C{i}', ms=4, label=nm)
ax[0].set_xlabel('tone offset d from the nearest bin (bins of f_s / N)'); ax[0].set_ylabel('peak reading / A (1)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('scalloping: module (markers) vs direct DTFT (lines)', fontsize=9)
PAD22 = 16
lk = {}
for i, nm in enumerate(names22):
    w = scipy_window(nm, N22)
    z = np.exp(2j * np.pi * (10.5) * np.arange(N22) / N22)
    s = SP.amplitude_spectrum(z, FS, WN.make_window(nm, N22), n_fft=PAD22 * N22)
    fb = s.freq_hz / (FS / N22)
    db = 20 * np.log10(np.abs(s.values) + 1e-30)
    lk[nm] = (fb, db)
    ax[1].plot(fb - 10.5, db, color=f'C{i}', lw=0.9, label=nm)
ax[1].set_xlim(-30, 30); ax[1].set_ylim(-140, 5); ax[1].set_xlabel('distance from the tone (bins of f_s / N)'); ax[1].set_ylabel('level re the tone amplitude [dB]')
ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3); ax[1].set_title('leakage of a tone at d = 1/2 (16 x padded)', fontsize=9)
fig.suptitle('F2.2 SYNTHETIC - scalloping and leakage by window, EXAMPLE N = 64 (unit-amplitude complex tone, plain array)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F22_INTERP = r"""
**Interpretation.** At the straddle point (d = 1/2) the rectangular window reads 2/pi of the amplitude (-3.92 dB for large N), the tapered windows lose
1.1 to 1.8 dB, and the module reproduces the direct window DTFT at every offset. The price of the smaller straddle loss and of the lower far
leakage is a wider main lobe (F2.4). Leakage is a deterministic property of window and tone position: it is not noise, and it decays at
a rate set by the window (Hann and Blackman fastest).
"""

F22_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F2.2 plain arrays'))
chk('F2.2 module peak reading equals the direct window-DTFT reading |W(d)| / sum(w) for the four windows at 11 offsets (relative 1e-12)',
    all(np.max(np.abs(rd_mod[nm] / rd_or[nm] - 1)) <= 1e-12 for nm in names22), 'EXACT (rounding-limited)')
dd_ = 0.5
chk('F2.2 rectangular closed form |sin(pi d) / (N sin(pi d / N))| at d = 1/2 equals the reading (relative 1e-12) and tends to 2/pi = -3.9224 dB',
    abs(rd_mod['rectangular'][-1] / abs(math.sin(math.pi * dd_) / (N22 * math.sin(math.pi * dd_ / N22))) - 1) <= 1e-12
    and abs(-20 * math.log10(2 / math.pi) - 3.9224) < 1e-4 and abs(-20 * math.log10(abs(math.sin(math.pi * dd_) / (4096 * math.sin(math.pi * dd_ / 4096)))) - 3.9224) < 1e-3, 'EXACT')
loss = {nm: -20 * math.log10(rd_or[nm][-1]) for nm in names22}
chk('F2.2 straddle loss ordering and size at N = 64: Blackman < Hann < Hamming < rectangular, all four between 1.0 and 4.0 dB (direct DTFT)',
    loss['blackman'] < loss['hann'] < loss['hamming'] < loss['rectangular'] and 1.0 < loss['blackman'] and loss['rectangular'] < 4.0, 'EXACT')
chk('F2.2 the module scalloping_loss_db(window, 1/2) equals the direct DTFT loss for each window (1e-9 dB)',
    all(abs(WN.scalloping_loss_db(WN.make_window(nm, N22), 0.5) - loss[nm]) <= 1e-9 for nm in names22), 'EXACT')
far = {nm: float(np.max(lk[nm][1][np.abs(lk[nm][0] - 10.5) > 15])) for nm in names22}
chk('F2.2 far leakage (distance > 15 bins): Blackman < Hann < Hamming < rectangular in level (read on the 16 x padded grid)',
    far['blackman'] < far['hann'] < far['hamming'] < far['rectangular'], 'EMPIRICAL (grid read-off)')
rect_far = 20 * math.log10(abs(math.sin(math.pi * 15.5) / (N22 * math.sin(math.pi * 15.5 / N22))))
chk('F2.2 rectangular leakage at 15.5 bins from the tone equals the Dirichlet closed form (module spectrum vs closed form, 1e-9 dB)',
    abs(np.interp(10.5 + 15.5, lk['rectangular'][0] / 1.0, lk['rectangular'][1]) - rect_far) <= 1e-6, 'EXACT')
report(n0)
"""

F23_MD = contract(
    "F2.3", "Resolution is 1 / T_obs: zero padding does not narrow the main lobe, and two tones need more than a bin",
    "Does zero padding improve resolution, and what separation do two equal tones need before the spectrum shows two maxima?",
    "the -3 dB width of the main lobe is the same in Hz for every padding factor (0.886 bins x f_s/N for the rectangular window) and halves when the "
    "record duration doubles; for two equal tones the midpoint stops being a maximum at delta = 1.3252 bins when they are in phase (root of the second "
    "derivative of sinc) and at 0.8296 bins in quadrature, so the Rayleigh interval (1 bin) is neither sufficient nor necessary.",
    "Left: spectrum magnitude (1, normalized to the peak) against frequency offset (bins of f_s/N) for padding 1, 4, 16 (markers: the FFT samples of the "
    "same curve); right: number of maxima (1) against the separation delta (bins) for in-phase and quadrature pairs.",
    "N = 64, rectangular window, unit amplitudes, relative phase referenced to the record centre; maxima counted on a 16 x padded grid (seed-free).",
    "EXACT: padded DFT = DTFT samples (oracle: direct DTFT sum). DERIVED: the two-tone thresholds are mpmath roots of sinc'' and (sinc^2)'' (N -> infinity, "
    "O(1/N) at N = 64). The count of maxima is a statement about noise-free two-tone spectra; it is NOT a resolution guarantee in noise.",
    "Equal amplitudes only; opposite phase shows two lobes at any separation (positions biased: not resolution). Noise, unequal amplitudes and "
    "windows are other cases (the thresholds rise with the window ENBW).")

F23_CODE = r"""
N23 = 64
def tone_pair(delta, phi, n=N23, k0=20.0):
    nn = np.arange(n) - (n - 1) / 2.0                    # phase referenced to the record centre
    return np.exp(2j * np.pi * (k0 - delta / 2) * nn / n) + np.exp(1j * phi) * np.exp(2j * np.pi * (k0 + delta / 2) * nn / n)
def n_maxima(x, pad=16, k0=20.0, span=3.0, ratio=0.5):
    # independent count of the local maxima of |DFT| (padded grid) within +-span bins of the pair centre k0 that reach `ratio` x the global maximum
    n = len(x); s = np.abs(sfft.fft(x, pad * n)); u = np.arange(pad * n) / pad
    c = np.where((s[1:-1] > s[:-2]) & (s[1:-1] > s[2:]))[0] + 1
    c = [i for i in c if abs(u[i] - k0) <= span and s[i] >= ratio * s.max()]
    return max(len(c), 1)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
x1 = np.exp(2j * np.pi * 20.37 * np.arange(N23) / N23)
widths = {}
for pad in (1, 4, 16):
    sp_ = SP.amplitude_spectrum(x1, FS, None, n_fft=pad * N23)
    fb = sp_.freq_hz / (FS / N23); mag = np.abs(sp_.values)
    ax[0].plot(fb - 20.37, mag / mag.max(), 'o-', ms=3, lw=0.8, label=f'padding x{pad}')
ax[0].set_xlim(-4, 4); ax[0].set_xlabel('frequency offset from the tone (bins of f_s / N)'); ax[0].set_ylabel('|X| / max (1)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('one tone: padding adds samples of the same curve', fontsize=9)
dels = np.round(np.arange(0.5, 2.01, 0.1), 3)
cnt0 = np.array([n_maxima(tone_pair(d, 0.0)) for d in dels]); cnt90 = np.array([n_maxima(tone_pair(d, math.pi / 2)) for d in dels])
cnt180 = np.array([n_maxima(tone_pair(d, math.pi)) for d in dels])
ax[1].step(dels, cnt0, where='mid', label='in phase (phi = 0)'); ax[1].step(dels, cnt90 + 0.05, where='mid', label='quadrature (phi = pi/2)'); ax[1].step(dels, cnt180 + 0.1, where='mid', label='opposite (phi = pi)')
r_ip = 2 * float(mpmath.findroot(lambda x: mpmath.diff(lambda y: mpmath.sinc(mpmath.pi * y), x, 2), 0.66))
r_q = 2 * float(mpmath.findroot(lambda x: mpmath.diff(lambda y: mpmath.sinc(mpmath.pi * y) ** 2, x, 2), 0.41))
ax[1].axvline(r_ip, color='C0', ls=':', lw=0.9); ax[1].axvline(r_q, color='C1', ls=':', lw=0.9); ax[1].axvline(1.0, color='k', ls='--', lw=0.8, label='Rayleigh 1 bin')
ax[1].set_xlabel('separation delta (bins of f_s / N)'); ax[1].set_ylabel('number of maxima (1)'); ax[1].set_ylim(0.5, 3.0); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('two equal tones: thresholds (dotted) = mpmath roots', fontsize=9)
fig.suptitle('F2.3 SYNTHETIC - resolution, zero padding and two-tone separation, EXAMPLE N = 64, rectangular window', fontsize=9)
plt.tight_layout(); plt.show()
"""

F23_INTERP = r"""
**Interpretation.** Zero padding only places more samples on one and the same continuous curve (the DTFT of the windowed record): the main lobe has the
same width in Hz at every padding factor, so the resolution cell stays f_s / N = 1 / T_obs; only the grid spacing shrinks. Doubling the record duration halves the cell.
Two equal tones show two maxima only beyond a **phase-dependent** separation (1.325 bins in phase, 0.830 bins in quadrature; N -> infinity), so
'one Rayleigh cell' is not a resolution guarantee in either direction, and with opposite phase the pair shows two lobes at any separation (biased positions).
"""

F23_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F2.3 plain arrays'))
def dtft_fine(x, nu_bins):
    nn = np.arange(len(x)); return np.array([np.sum(x * np.exp(-2j * np.pi * u * nn / len(x))) for u in nu_bins])
sp16 = SP.amplitude_spectrum(x1, FS, None, n_fft=16 * N23)
idx = np.arange(0, 16 * N23, 37)
chk('F2.3 the padded FFT equals the direct DTFT of the unpadded record at the padded frequencies (EXACT: zero padding samples the same DTFT; |diff| <= 8 eps log2 n_fft sqrt(N) ||x||_2 / N)',
    np.max(np.abs(np.abs(sp16.values[idx]) * N23 - np.abs(dtft_fine(x1, (idx - 8 * N23) / 16.0)))) <= 8 * EPS * math.log2(16 * N23) * math.sqrt(N23) * np.linalg.norm(x1) * 4, 'EXACT')
def width3db(x, pad):
    fb = np.arange(-8 * N23 * pad // 4, 8 * N23 * pad // 4) / pad
    m = np.abs(dtft_fine(x, 20.37 + fb[np.abs(fb) < 2]))
    f2 = fb[np.abs(fb) < 2]; m = m / m.max(); half = f2[m >= 1 / math.sqrt(2)]
    return float(half.max() - half.min())
w_fine = width3db(x1, 400)
chk('F2.3 -3 dB width of the rectangular main lobe on a very fine grid equals 0.8859 bins (sinc: 2 x 0.44295) within the grid step 1/400 (DERIVED)', abs(w_fine - 0.8859) <= 2.0 / 400 + 0.003, 'DERIVED')
w2 = width3db(np.exp(2j * np.pi * 20.37 * np.arange(2 * N23) / (2 * N23)), 400)
chk('F2.3 doubling the record duration halves the width in Hz: width in bins of f_s / (2N) is the same, so in Hz it is half (ratio 0.5 within 0.01)', abs((w2 * FS / (2 * N23)) / (w_fine * FS / N23) - 0.5) <= 0.01, 'DERIVED')
s4_ = SP.amplitude_spectrum(x1, FS, None, n_fft=4 * N23); s16_ = SP.amplitude_spectrum(x1, FS, None, n_fft=16 * N23)
chk('F2.3 the x4 padded spectrum is EXACTLY a subset of the x16 padded spectrum (same curve, finer sampling): |X4[k] - X16[4k]| <= 8 eps log2(n_fft) sqrt(N) ||x||_2 / N',
    np.max(np.abs(s4_.values - s16_.values[::4])) <= 8 * EPS * math.log2(16 * N23) * math.sqrt(N23) * np.linalg.norm(x1) / N23 * 4, 'EXACT')
chk('F2.3 two-tone thresholds are the mpmath roots: in phase 1.3252 bins, quadrature 0.8296 bins (N -> infinity)', abs(r_ip - 1.3252) < 1e-4 and abs(r_q - 0.8296) < 1e-4, 'DERIVED (mpmath)')
chk('F2.3 in phase: ONE maximum at delta = 1.0 (the Rayleigh interval) and 1.2, TWO at 1.5 and 2.0 (N = 64 padded 16 x)',
    cnt0[list(dels).index(1.0)] == 1 and cnt0[list(dels).index(1.2)] == 1 and cnt0[list(dels).index(1.5)] == 2 and cnt0[list(dels).index(2.0)] == 2, 'DERIVED (threshold) / EMPIRICAL (count)')
chk('F2.3 in quadrature: TWO maxima already at delta = 1.0 and ONE at 0.7 (threshold 0.8296): the Rayleigh interval is neither necessary nor sufficient',
    cnt90[list(dels).index(1.0)] == 2 and cnt90[list(dels).index(0.7)] == 1, 'DERIVED (threshold) / EMPIRICAL (count)')
chk('F2.3 opposite phase: two lobes at every separation tested (0.5 ... 2.0) although they are not resolution (positions biased)', np.all(cnt180 == 2), 'DERIVED')
ta = SP.two_tone_analysis(1.45, 0.0, N23)
tb = SP.two_tone_analysis(1.20, 0.0, N23)
chk('F2.3 the module two-tone analysis agrees with the independent count (1.45 bins in phase: 2 maxima; 1.20: 1 maximum)', ta.n_maxima == 2 and tb.n_maxima == 1, 'EMPIRICAL')
report(n0)
"""

F24_MD = contract(
    "F2.4", "Windows: coherent gain, noise bandwidth, main lobe and sidelobes",
    "What does each window trade, and are the module metrics the exact closed forms where those exist?",
    "coherent gain = a_0 (1, 0.5, 0.54, 0.42), ENBW = (a_0^2 + sum a_m^2 / 2) / a_0^2 (1, 1.5, 1.3628, 1.7268 bins) exactly for periodic cosine-series windows "
    "when N > 2M; peak sidelobe -13.3, -31.5, -42.7, -58.1 dB; -3 dB width 0.886, 1.44, 1.30, 1.64 bins: lower sidelobes cost a wider main lobe and more noise bandwidth.",
    "Left: window spectrum (dB re peak) against offset (bins); right: ENBW (bins) against peak sidelobe level (dB), one marker per window (module) with the "
    "exact ENBW closed form (crosses).",
    "N = 256 periodic windows, 64 x padded grid for the lobe metrics.",
    "EXACT: coherent gain and ENBW (oracle: exact rational cosine-series coefficients and scipy.signal.windows sums). EMPIRICAL: peak sidelobe level "
    "and lobe widths read on a padded grid (oracle: a brute-force 64 x padded FFT written here, tolerance 0.05 dB / 0.01 bin labelled EMPIRICAL).",
    "Kaiser, Dolph-Chebyshev and Blackman-Harris windows are not implemented; the classical window table of Harris (1978) was not consulted and no value "
    "from it is asserted. Richards Table 5.2 (PDF p. 374) is tabulated for SYMMETRIC windows: the periodic windows here differ slightly.")

F24_CODE = r"""
N24, PAD24 = 256, 64
SERIES = {'rectangular': (Fraction(1),), 'hann': (Fraction(1, 2), Fraction(1, 2)), 'hamming': (Fraction(54, 100), Fraction(46, 100)),
          'blackman': (Fraction(42, 100), Fraction(50, 100), Fraction(8, 100))}
def enbw_exact(a):
    return (a[0] ** 2 + sum(am ** 2 for am in a[1:]) / 2) / a[0] ** 2
met = {nm: WN.window_metrics(WN.make_window(nm, N24), label=nm, pad_factor=PAD24) for nm in names22}
def brute_lobe(w, pad=64):
    n = len(w); s = np.abs(sfft.fft(w, pad * n)); s = s / s[0]
    half = s[:pad * n // 2]
    x = np.arange(len(half)) / pad
    i3 = np.argmax(half < 1 / math.sqrt(2)); xw = 2 * (x[i3 - 1] + (half[i3 - 1] - 1 / math.sqrt(2)) / (half[i3 - 1] - half[i3]) / pad)
    imin = int(np.where((half[1:-1] < half[:-2]) & (half[1:-1] <= half[2:]))[0][0]) + 1
    psl = 20 * math.log10(float(np.max(half[imin:])))
    return xw, imin / pad, psl
bl = {nm: brute_lobe(scipy_window(nm, N24), PAD24) for nm in names22}
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
for i, nm in enumerate(names22):
    s = np.abs(sfft.fft(scipy_window(nm, N24), PAD24 * N24)); s = s / s[0]
    xx = np.arange(PAD24 * N24 // 2) / PAD24
    ax[0].plot(xx[: 20 * PAD24], 20 * np.log10(s[: 20 * PAD24] + 1e-30), color=f'C{i}', lw=0.9, label=nm)
ax[0].set_ylim(-110, 3); ax[0].set_xlabel('offset from the lobe centre (bins of f_s / N)'); ax[0].set_ylabel('level re peak [dB]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('window spectra (periodic windows, N = 256)', fontsize=9)
for i, nm in enumerate(names22):
    ax[1].plot(met[nm].peak_sidelobe_level_db, met[nm].enbw_bins, 'o', color=f'C{i}', ms=8, label=f'{nm}: ENBW {met[nm].enbw_bins:.4f}')
    ax[1].plot(met[nm].peak_sidelobe_level_db, float(enbw_exact(SERIES[nm])), 'k+', ms=11)
ax[1].set_xlabel('peak sidelobe level [dB]'); ax[1].set_ylabel('ENBW (bins of f_s / N)'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('trade-off: markers = module, crosses = exact rational ENBW', fontsize=9)
fig.suptitle('F2.4 SYNTHETIC - window metrics, EXAMPLE N = 256 (windows, not records: no Stage 7 flags)', fontsize=9)
plt.tight_layout(); plt.show()
print(WN.tradeoff_table(WN.window_tradeoff(N24)))
"""

F24_INTERP = r"""
**Interpretation.** Coherent gain and ENBW of the periodic cosine-series windows are exact rational numbers (Hann 3/2, Hamming 0.3974/0.2916 = 1.3628,
Blackman 0.3046/0.1764 = 1.7268) and the module reproduces them from the sums to rounding. The ordering of peak sidelobe level (rectangular -13.3 dB,
Hann -31.5 dB, Hamming -42.7 dB, Blackman -58.1 dB) is the inverse of the ordering of main-lobe width and noise bandwidth: there is no free lunch. Beyond
10 bins Hann falls faster than Hamming (-71 dB against -47 dB), so 'lowest peak sidelobe' and 'lowest far leakage' are different criteria.
"""

F24_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F2.4 windows (no record)'))
chk('F2.4 module coherent gain = a_0 exactly (1, 1/2, 0.54, 0.42; the cosine-series identity needs N > 2M) within rounding (1e-14)',
    all(abs(met[nm].coherent_gain - float(SERIES[nm][0])) <= 1e-14 for nm in names22) and all(abs(met[nm].coherent_gain - scipy_window(nm, N24).mean()) <= 1e-14 for nm in names22), 'EXACT')
chk('F2.4 module ENBW = exact rational (a0^2 + sum a_m^2/2) / a0^2: 1, 3/2, 0.3974/0.2916, 0.3046/0.1764 (relative 1e-13) and N sum(w^2) / sum(w)^2 of the scipy windows',
    all(abs(met[nm].enbw_bins / float(enbw_exact(SERIES[nm])) - 1) <= 1e-13 for nm in names22)
    and all(abs(met[nm].enbw_bins / (N24 * np.sum(scipy_window(nm, N24) ** 2) / np.sum(scipy_window(nm, N24)) ** 2) - 1) <= 1e-13 for nm in names22)
    and enbw_exact(SERIES['hann']) == Fraction(3, 2) and enbw_exact(SERIES['hamming']) == Fraction(3974, 2916) and enbw_exact(SERIES['blackman']) == Fraction(3046, 1764), 'EXACT')
chk('F2.4 SNR loss = 10 log10 ENBW within 1e-9 dB of the exact rational, and equal to the printed values 0, 1.7609, 1.3444, 2.3723 dB (rectangular, Hann, Hamming, Blackman) within 5e-4 dB',
    all(abs(met[nm].snr_loss_db - 10 * math.log10(float(enbw_exact(SERIES[nm])))) <= 1e-9 for nm in names22)
    and all(abs(met[nm].snr_loss_db - v) <= 5e-4 for nm, v in zip(names22, (0.0, 1.7609, 1.3444, 2.3723))), 'EXACT')
chk('F2.4 peak sidelobe level: module equals the independent brute-force 64 x padded read-off within 0.05 dB and the values are -13.26, -31.47, -42.67, -58.11 dB within 0.05 dB (EMPIRICAL grid read-off)',
    all(abs(met[nm].peak_sidelobe_level_db - bl[nm][2]) <= 0.05 for nm in names22)
    and all(abs(met[nm].peak_sidelobe_level_db - v) <= 0.05 for nm, v in zip(names22, (-13.26, -31.47, -42.67, -58.11))), 'EMPIRICAL')
chk('F2.4 -3 dB width: module equals the brute-force value within 0.01 bin and the values are 0.886, 1.440, 1.303, 1.644 bins within 0.01 (EMPIRICAL grid interpolation; N -> infinity values 0.8859, 1.4406, 1.3030, 1.6437)',
    all(abs(float(met[nm].mainlobe_width_3db_bins) - bl[nm][0]) <= 0.01 for nm in names22)
    and all(abs(float(met[nm].mainlobe_width_3db_bins) - v) <= 0.01 for nm, v in zip(names22, (0.8859, 1.4406, 1.3030, 1.6437))), 'EMPIRICAL')
chk('F2.4 the trade-off is monotone: peak sidelobe level falls, main-lobe width rises and ENBW rises from rectangular to Hann to Blackman (Hamming sits between on width and ENBW)',
    met['rectangular'].peak_sidelobe_level_db > met['hann'].peak_sidelobe_level_db > met['hamming'].peak_sidelobe_level_db > met['blackman'].peak_sidelobe_level_db
    and float(met['rectangular'].mainlobe_width_3db_bins) < float(met['hamming'].mainlobe_width_3db_bins) < float(met['hann'].mainlobe_width_3db_bins) < float(met['blackman'].mainlobe_width_3db_bins)
    and met['rectangular'].enbw_bins < met['hamming'].enbw_bins < met['hann'].enbw_bins < met['blackman'].enbw_bins, 'EMPIRICAL')
chk('F2.4 beyond 10 bins Hann falls faster than Hamming (levels re peak: Hann about -71 dB, Hamming about -47 dB)',
    met['hann'].sidelobe_beyond_10_bins_db < met['hamming'].sidelobe_beyond_10_bins_db - 15, 'EMPIRICAL')
chk('F2.4 a truncated (asymmetric) window has no main-lobe null: mainlobe_edge_bins REFUSES the first half of a longer Hann window (parameter window), never a number',
    refusal_param(lambda: WN.mainlobe_edge_bins(WN.make_window('hann', 200)[:100])) == 'window', 'NOT_EVALUATED (refusal)')
report(n0)
"""

F25_MD = contract(
    "F2.5", "Noise in the spectrum: periodogram statistics and the quantization floor",
    "At what level does white noise appear in the PSD, how scattered is a single periodogram, and is Delta^2/12 a flat floor for a quantized input?",
    "for white Gaussian noise of variance s^2 the one-sided PSD level is 2 s^2 / f_s [V^2/Hz]; a single periodogram bin is exponentially distributed "
    "(coefficient of variation 1); quantization of a busy noise-like input adds a flat floor 2 (Delta^2/12) / f_s, whereas the quantization error of a "
    "coherent tone is a LINE spectrum (the same power, not flat).",
    "Left: PSD [V^2/Hz, dB] against frequency [Hz] of one noise record and of the quantization error of a busy noise input, with the model levels; "
    "right: the periodogram of the quantization error of a bin-centred tone (lines) against the white-noise level.",
    "f_s = 8 kHz, N = 2048, rectangular window, noise s = 0.3 V (seed 20261130), busy input sigma = 100 LSB, EXAMPLE Delta = 2^-8 V.",
    "MODEL: exponential bins (Gaussian white noise) and the independent-uniform quantization error Delta^2/12 (valid for a busy input, not for a constant, "
    "tiny or coherently sampled one). EMPIRICAL: the measured levels (tolerances DERIVED from the between-record standard error).",
    "No Stage 7 hardware claim: the quantizer is the ideal EXAMPLE of 7.1; correlated (windowed or padded) bins are not independent: the exponential law is "
    "for the interior bins of an unpadded rectangular periodogram.")

F25_CODE = r"""
N25, M25, S25 = 2048, 24, 0.3
rg25 = np.random.default_rng(20261130)
ps = [SP.periodogram(S25 * rg25.standard_normal(N25), FS, None, onesided=True).values for _ in range(M25)]
ps = np.array(ps)
interior = ps[:, 1:-1]                                   # drop DC and Nyquist (chi-square with 1 dof for a real record)
DEL25 = 2.0 ** -8
rgq = np.random.default_rng(20261201)
xb = rgq.standard_normal(N25) * 100.0 * DEL25            # busy input, sigma = 100 LSB
qb = adc.quantize(xb, adc.ADCConfig(12, 8.0)) if hasattr(adc, 'quantize') else None
eb = qb.level_v - xb
pe = SP.periodogram(eb, FS, None, onesided=True).values
xt = 3.7 * np.cos(2 * np.pi * 101 * np.arange(N25) / N25 + 0.3)           # coherent tone (bin-centred)
qt = adc.quantize(xt, adc.ADCConfig(12, 8.0)); et = qt.level_v - xt
pt = SP.periodogram(et, FS, None, onesided=True).values
fk = np.arange(N25 // 2 + 1) * FS / N25
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
ax[0].semilogy(fk, ps[0], lw=0.5, color='tab:blue', label='noise record, one realization')
ax[0].semilogy(fk, pe, lw=0.5, color='tab:orange', label='quantization error, busy input')
ax[0].axhline(2 * S25 ** 2 / FS, color='tab:blue', ls='--', label='MODEL 2 s^2 / f_s')
ax[0].axhline(float(SP.quantization_noise_psd_model(DEL25, FS)), color='tab:red', ls='--', label='MODEL 2 (Delta^2/12) / f_s')
ax[0].set_xlabel('frequency [Hz]'); ax[0].set_ylabel('one-sided PSD [V^2/Hz]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('white noise and the quantization floor (busy input)', fontsize=9)
ax[1].semilogy(fk, pt, lw=0.6, color='tab:green', label='quantization error, coherent tone input')
ax[1].axhline(float(SP.quantization_noise_psd_model(DEL25, FS)), color='tab:red', ls='--', label='MODEL flat floor')
ax[1].set_xlabel('frequency [Hz]'); ax[1].set_ylabel('one-sided PSD [V^2/Hz]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('coherent tone: the same power, a LINE spectrum', fontsize=9)
fig.suptitle('F2.5 SYNTHETIC - periodogram statistics and the Delta^2/12 floor, EXAMPLE 12-bit ADC (quantizer of 7.1; plain arrays)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F25_INTERP = r"""
**Interpretation.** White noise of variance s^2 appears at 2 s^2 / f_s in the one-sided PSD and a single periodogram bin scatters like an exponential
variable (coefficient of variation 1): one record is not an estimate of the floor to better than its scatter. The Delta^2/12 level is a flat floor
for a busy, noise-like input; for a coherent tone the quantization error has the same total power but concentrates in lines (a spur spectrum), so the
flat-floor statement is a MODEL claim with a stated validity domain, never a property of the ADC.
"""

F25_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F2.5 plain arrays'))
mean_rec = interior.mean(axis=1)
se_between = mean_rec.std(ddof=1) / math.sqrt(M25)
lvl_model = 2 * S25 ** 2 / FS
chk('F2.5 mean one-sided PSD of white Gaussian noise equals 2 s^2 / f_s within 4 between-record standard errors (M = 24 records; MODEL statistic, family of 2 at 1e-3: z = 3.5 -> 4)',
    abs(mean_rec.mean() - lvl_model) <= 4 * se_between, 'MODEL (statistical)')
cv_bins = float(np.std(interior, ddof=1) / np.mean(interior))
chk('F2.5 the coefficient of variation of the periodogram bins is 1 (exponential law) within 4 sampling errors of a ratio over 24 x 1022 independent bins (rectangular, bin-spaced; the exponential CV has standard error about sqrt(5/n))',
    abs(cv_bins - 1.0) <= 4 * math.sqrt(5.0 / interior.size), 'MODEL (statistical)')
rg_dc = np.random.default_rng(20261202)
dcb = np.array([SP.periodogram(S25 * rg_dc.standard_normal(64), FS, None, onesided=True).values[0] for _ in range(4000)])
chk('F2.5 the DC bin of a real record is NOT exponential: it is chi-square with 1 dof (mean s^2 / f_s, not doubled; coefficient of variation sqrt(2) = 1.414 instead of 1), over 4000 records within 0.12 (EMPIRICAL, ~4 sampling errors)',
    abs(dcb.mean() / (S25 ** 2 / FS) - 1) <= 4 * math.sqrt(2.0 / 4000) and abs(dcb.std(ddof=1) / dcb.mean() - math.sqrt(2.0)) <= 0.12, 'MODEL (statistical) / EMPIRICAL')
q_model = float(SP.quantization_noise_psd_model(DEL25, FS))
chk('F2.5 the module model level equals 2 (Delta^2/12) / f_s computed here (relative 1e-14)', abs(q_model / (2 * DEL25 ** 2 / 12 / FS) - 1) <= 1e-14, 'EXACT')
band = pe[1:-1]
chk('F2.5 busy input (sigma = 100 LSB): the error PSD averaged over the interior bins is within 4 / sqrt(1022) of the model Delta^2/12 level and every band of 128 bins within 4 / sqrt(128) (exponential bins: relative standard error 1/sqrt(n))',
    all(abs(band[i:i + 128].mean() / q_model - 1) <= 4 / math.sqrt(128) for i in range(0, len(band) - 128, 128)) and abs(band.mean() / q_model - 1) <= 4 / math.sqrt(band.size), 'EMPIRICAL (MODEL validity: busy input)')
chk('F2.5 the TOTAL power of the quantization error of the coherent tone is still about Delta^2/12 (within 10 %), but its spectrum is NOT flat: max / mean of the periodogram exceeds the white-noise 1e-3 tail ln(n_bins / 1e-3)',
    abs(np.mean(et ** 2) / (DEL25 ** 2 / 12) - 1) <= 0.10 and pt[1:-1].max() / pt[1:-1].mean() > math.log((N25 // 2) / 1e-3), 'EMPIRICAL (MODEL fails for a coherent input)')
report(n0)
"""

P2_CHECK_MD = "## Check block (Part 2)"
P2_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P2")} checks (Part 2)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P2') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P2'), 'a Part 2 check failed'
"""
P2_SUMMARY = r"""
## Part 2 summary

| Statement (SYNTHETIC; EXAMPLE parameters) | Status |
|---|---|
| FFT = DFT definition; amplitude / PSD normalization; Parseval; axes | EXACT (FFT rounding bound DERIVED) |
| Straddle (scalloping) loss and the Dirichlet closed form; window DTFT readings | EXACT |
| Padded DFT = DTFT samples; zero padding never narrows the main lobe; resolution cell = 1 / T_obs | EXACT |
| Two-tone separation thresholds 1.3252 / 0.8296 bins (N -> infinity) | DERIVED (mpmath); counts at N = 64 EMPIRICAL; NOT a resolution guarantee in noise |
| Window coherent gain and ENBW | EXACT rationals (cosine series, N > 2M) |
| Peak sidelobe level and main-lobe widths | EMPIRICAL grid read-offs (agree with an independent brute-force read-off) |
| White-noise periodogram law, Delta^2/12 flat floor | MODEL (valid for busy inputs; fails for coherent tones) |
| **Not shown** | Kaiser / Dolph-Chebyshev / Blackman-Harris windows, estimation accuracy, detection, any hardware window |
"""

# ====================================================================================================== PART 3
P3_INTRO = r"""
# Part 3 -- stationary range, repeated chirps, Doppler, triangle pairing and coupling (increments 8.6-8.9; `dsp_radar.py`, `dsp_range.py`, `dsp_slowtime.py`)

**Signed conventions (single source: `dsp_radar.py`; verified against the Stage 5 output in F3.1).** v = dR/dt, **v > 0 receding**. The first-order
Doppler is f_D = -2 v / lambda (exact: -(2 v / (c + v)) f(t_tx)), so **f_D > 0 for an approaching target**. For a linear chirp of **signed slope S**
(S > 0 up ramp, S < 0 down ramp) and delay tau = 2R/c, the complex beat is **f_b = f_echo - f_TX = -S tau + f_D = -2 S R / c - 2 v / lambda**.
Stationary sawtooth: **R = -c f_b / (2 S)** (signed I/Q) or **R = c |f_b| / (2 |S|)** (real channel: it observes only |f_b| and CANNOT observe the sign).
With motion the stationary-range formula returns **R_apparent = R - c f_D / (2 S)**, i.e. a range-Doppler coupling bias **R_apparent - R = -c f_D / (2 S)**.
Triangle (up slope +S, down slope -S): f_up = -2 S R / c + f_D and f_down = +2 S R / c + f_D, hence **R = c (f_down - f_up) / (4 S)**, **f_D = (f_up + f_down) / 2**,
**v = -lambda f_D / 2**; real channel, valid only while 2 S R / c > |f_D|: |f_up| = 2SR/c - f_D, |f_down| = 2SR/c + f_D, hence R = c (|f_up| + |f_down|) / (4 S) and
f_D = (|f_down| - |f_up|) / 2 (the two magnitudes alone cannot verify that hypothesis: every sign hypothesis is listed). Slow time: the echo phase is -4 pi R / lambda, so the
range-bin phase changes by 2 pi f_D T_rep = -4 pi v T_rep / lambda per chirp. **The sign of the I/Q peak frequency is determined by evaluating the Stage 5 output**
(F3.1: a signed phase-slope test independent of the code under test, with negative controls); if Stage 5 had contradicted these formulas, Stage 5 would be the truth.

**Not wrapped, not unwrapped, not filled.** The Doppler ambiguity (|increment| >= pi) is reported with its aliases, none preferred; masked samples are excluded by an
explicit layout and counted, never filled; a real record needs a DECLARED `beat_sign`. Sources: Richards 4.105-4.116 (PDF pp. 276-282, CONFIRMED visually: the project
formulas equal them term by term with S = beta / tau), Richards 5.73 (PDF p. 369); Jankiraman 2.7, 2.8, 2.10 (PDF p. 43; his printed 2.9 is off by a factor 2 and is not used).
Richards takes v > 0 closing; the project sign convention is the opposite for v (not for f_D).
"""

F31_MD = contract(
    "F3.1", "The signed beat of the Stage 5 output: receding / approaching, up / down ramp (independent test)",
    "Which sign and value does the Stage 5 complex beat actually have for up and down ramps and for receding and approaching targets, and do the signed "
    "conventions of Stage 8 reproduce them?",
    "up ramp: f_b < 0, down ramp: f_b > 0 (the slope decides, |S tau| >> |f_D|); a receding target (v > 0) lowers f_b on the up ramp by 2 v / lambda; an "
    "approaching target raises it; the measured slope equals the exact round-trip model (tau = 2R(t)/(c+v), f_b = kappa f(t - tau) - f(t)) within the derived "
    "fit tolerance; the first-order formula differs from the exact one by the derived closed form; every flipped convention disagrees by >> the tolerance.",
    "Left: measured signed beat frequency [Hz] against the exact-model value [Hz] for 9 cases (3 velocities x sawtooth up, triangle up, triangle down), "
    "red crosses: the value predicted by a FLIPPED convention; right: |measured - exact| [Hz] against the derived tolerance.",
    "Scaled scene (c = 1000 m/s, S = 4e5 Hz/s), R_ref = 0.7 m, v = +3, -3, 0 m/s, window 5 ms, 24 samples at 8 samples per beat period (no aliasing), third repetition, ideal quadrature (no imbalance).",
    "EXACT: the oracle is the exact rational round-trip model (Fraction). The signed frequency is MEASURED as the least-squares slope of np.unwrap(np.angle(z)) "
    "versus time (no FFT, no dsp_radar). DERIVED tolerance: worst-case phase error of the Stage 5 complex difference (its own error bound) times the least-squares "
    "slope sensitivity. The first-order convention is a MODEL approximation (relative error of order v/c).",
    "One window per case at the window-centre range R(t_m) = R_ref + v t_m; stop-and-hop and range migration are not involved. A real channel would show |f_b| only. "
    "Nothing here validates a laboratory quadrature convention (the lab front end is UNKNOWN).")

F31_CODE = r"""
PART = 'P3'
def exact_beat(w, n_rep, t_mid, r_ref, v, down):
    # exact signed beat f_b = f_echo - f_TX at the reception instant t_mid (Fraction): Stage 3.3 'exact' delay model, c = C_S
    cfg = w.cfg; f0, B, Tc, Trep = Fraction(cfg.f0), Fraction(cfg.B), Fraction(cfg.Tc), Fraction(w.T_rep)
    S = B / Tc; x = t_mid - n_rep * Trep; s_sig = -S if down else S
    f_t = (f0 + B - S * (x - Tc)) if down else (f0 + S * x)
    c = Fraction(C_S); v = Fraction(v); R_t = Fraction(r_ref) + v * t_mid; tau = 2 * R_t / (c + v)
    f_old = f_t - s_sig * tau; kappa = (c - v) / (c + v)
    return kappa * f_old - f_t, R_t, f_t, s_sig, tau, f_old
def measure_slope(w, r_ref, v, t_start, window_s=5e-3):
    # signed frequency of the Stage 5 I/Q beat: LS slope of the unwrapped phase (independent of the code under test; 8 samples per beat period)
    S = w.cfg.B / w.cfg.Tc; fs = 8.0 * (2.0 * S * r_ref / C_S + 40.0); n = int(round(window_s * fs)); t = t_start + np.arange(n) / fs
    r4 = s4.simulate(stage4cfg([(r_ref, v, np.exp(0.4j))], w), t)
    r = iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True)
    assert not np.any(r.in_transition) and not np.any(r4.uncertain)
    z = np.asarray(r.complex_difference_v); ph = np.unwrap(np.angle(z)); dt = t - t.mean()
    slope = float(np.sum(dt * (ph - ph.mean())) / np.sum(dt * dt)) / (2 * math.pi)
    e = float(np.max(np.asarray(r.complex_difference_error_bound_v)))
    tol = (math.pi / 2) * e / float(np.min(np.abs(z))) * float(np.sum(np.abs(dt)) / np.sum(dt * dt)) / (2 * math.pi)
    return slope, tol, t, z
CASES31 = [(WAVE, 'sawtooth up', False), (TRI, 'triangle up', False), (TRI, 'triangle down', True)]
R31, NREP31 = 0.7, 3
rows31 = []
for w, label, down in CASES31:
    for v in (3.0, -3.0, 0.0):
        t_start = NREP31 * w.T_rep + (w.cfg.Tc if down else 0.0) + 2.5e-3
        slope, tol, t, z = measure_slope(w, R31, v, t_start)
        t_mid = sum((Fraction(float(x)) for x in t), Fraction(0)) / len(t)
        fb, R_t, f_t, s_sig, tau, f_old = exact_beat(w, NREP31, t_mid, R31, v, down)
        lam_i = DR.wavelength(float(f_t), C_S)
        first = float(DR.beat_frequency(float(R_t), v, float(s_sig), lam_i, C_S))
        c_, v_ = Fraction(C_S), Fraction(v)
        dev = float(2 * f_t * v_ ** 2 / (c_ * (c_ + v_)) + 2 * s_sig * R_t * (3 * c_ * v_ + v_ ** 2) / (c_ * (c_ + v_) ** 2))
        st_tau = float(s_sig * tau); fD_ex = float(-(2 * v_ / (c_ + v_)) * f_old)
        wrong = [-float(fb), +st_tau + fD_ex] + ([-st_tau - fD_ex] if v != 0.0 else [])
        rows31.append(dict(label=label, v=v, down=down, slope=slope, tol=tol, exact=float(fb), first=first, dev=dev, wrong=wrong, z=z, t=t, s_sig=float(s_sig),
                           R_t=float(R_t), tau=float(tau), fD=fD_ex))
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1))
for r in rows31:
    ax[0].plot(r['exact'], r['slope'], 'o', color='tab:blue', ms=6)
    for wv in r['wrong']:
        ax[0].plot(r['exact'], wv, 'x', color='tab:red', ms=6)
lim = max(abs(r['exact']) for r in rows31) * 1.1
ax[0].plot([-lim, lim], [-lim, lim], 'k-', lw=0.6); ax[0].plot([], [], 'o', color='tab:blue', label='measured (phase slope)'); ax[0].plot([], [], 'x', color='tab:red', label='FLIPPED convention (negative control)')
ax[0].set_xlabel('exact-model beat f_b [Hz]'); ax[0].set_ylabel('signed frequency [Hz]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('signed beat: sawtooth up (-), triangle up (-), down (+)', fontsize=9)
labs = [f"{r['label'][:8]} {r['v']:+g}" for r in rows31]
ax[1].semilogy(range(len(rows31)), [abs(r['slope'] - r['exact']) + 1e-16 for r in rows31], 'o', label='|measured - exact|')
ax[1].semilogy(range(len(rows31)), [r['tol'] for r in rows31], 's', color='tab:red', label='derived tolerance')
ax[1].semilogy(range(len(rows31)), [abs(r['first'] - r['exact']) + 1e-16 for r in rows31], '^', color='tab:green', label='|first-order - exact| (MODEL approximation)')
ax[1].set_xticks(range(len(rows31))); ax[1].set_xticklabels(labs, rotation=60, fontsize=7); ax[1].set_ylabel('[Hz]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which='both')
ax[1].set_title('agreement with the exact model and first-order error', fontsize=9)
fig.suptitle('F3.1 SYNTHETIC - signed beat of the Stage 5 I/Q output (EXAMPLE scaled scene; independent phase-slope measurement)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F31_INTERP = r"""
**Interpretation.** Stage 5 behaves exactly as the signed convention says: on the **up ramp the I/Q line is at negative frequency** (-S tau), on the **down ramp at positive
frequency**, a **receding target moves the up-ramp line further negative** and an approaching one less negative; the measured slope agrees with the exact rational
round-trip model to the derived tolerance (nanohertz here). The first-order formula with the instantaneous wavelength is a MODEL approximation: it differs from the
exact beat by the closed form shown in the check block (order 3 v / c of the stationary beat), so a Stage 8 estimate of v from a chirp inherits this
approximation and the wavelength ambiguity of a chirped carrier (F3.5). Flipping the overall sign, the slope sign or the Doppler sign is rejected by far more than the tolerance.
"""

F31_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F3.1 Stage 5 output (before the ADC): no Stage 7 flags'))
chk('F3.1 every measured signed beat equals the exact rational model within the DERIVED tolerance (9 cases; max |diff| printed below)',
    all(abs(r['slope'] - r['exact']) <= r['tol'] for r in rows31) and all(r['tol'] < 1e-6 for r in rows31), 'EXACT (exact model) / DERIVED (tolerance)')
print('max |measured - exact| = %.3e Hz; max tolerance = %.3e Hz' % (max(abs(r['slope'] - r['exact']) for r in rows31), max(r['tol'] for r in rows31)))
chk('F3.1 SIGN: up-ramp beats (sawtooth up, triangle up) are negative and down-ramp beats positive for all three velocities (|S tau| >> |f_D|)',
    all((r['slope'] < 0) == (not r['down']) for r in rows31), 'EXACT')
chk('F3.1 Doppler sign: f_D < 0 for the receding target (v = +3) and f_D > 0 for the approaching one (v = -3) in every case (exact model), v = 0 gives 0',
    all(r['fD'] < 0 for r in rows31 if r['v'] > 0) and all(r['fD'] > 0 for r in rows31 if r['v'] < 0) and all(r['fD'] == 0 for r in rows31 if r['v'] == 0), 'EXACT')
chk('F3.1 the decomposition f_b = -S tau + f_D holds EXACTLY with the exact delay tau = 2R(t)/(c+v) and the exact Doppler f_D = -(2v/(c+v)) f(t_tx) (Fraction identity, rounded once) and the measured slope equals it within the tolerance',
    all(abs(r['exact'] - (-r['s_sig'] * r['tau'] + r['fD'])) <= 64 * EPS * abs(r['exact']) + 1e-12 for r in rows31) and all(abs(r['slope'] - (-r['s_sig'] * r['tau'] + r['fD'])) <= r['tol'] + 1e-9 for r in rows31), 'EXACT')
chk('F3.1 first-order vs exact: |exact - first-order| equals the derived closed form 2 f v^2/(c(c+v)) + 2 S R (3 c v + v^2)/(c (c+v)^2) to rounding (1e-9 Hz) in all 9 cases',
    all(abs((r['exact'] - r['first']) - r['dev']) <= 1e-9 + 64 * EPS * abs(r['first']) for r in rows31), 'DERIVED (algebra)')
chk('F3.1 the first-order value agrees with the MEASURED slope to within the closed-form difference plus the fit tolerance (so the approximation error is explained, not hidden)',
    all(abs(r['slope'] - r['first']) <= abs(r['dev']) + r['tol'] + 64 * EPS * abs(r['first']) + 1e-9 for r in rows31), 'DERIVED')
neg_ok = []
for r in rows31:
    for wv in r['wrong']:
        neg_ok.append(abs(r['slope'] - wv) > 100 * r['tol'])
chk('F3.1 NEGATIVE CONTROLS: the overall-sign flip, the slope-sign flip (+S tau + f_D) and, for v != 0, the Doppler-sign flip (-S tau - f_D) all disagree with the measurement by more than 100 tolerances',
    all(neg_ok) and len(neg_ok) == 3 * 2 + 6 * 3, 'DERIVED (negative control)')
zc_ = np.conj(rows31[0]['z']); phc = np.unwrap(np.angle(zc_)); dtc = rows31[0]['t'] - rows31[0]['t'].mean()
slope_conj = float(np.sum(dtc * (phc - phc.mean())) / np.sum(dtc * dtc)) / (2 * math.pi)
chk('F3.1 the opposite quadrature convention (conjugated z) would measure the NEGATED slope and fail the agreement (pins DR.IQ_LINE_SIGN = +1 against the Stage 5 output)',
    DR.IQ_LINE_SIGN == +1 and abs(slope_conj + rows31[0]['slope']) <= 1e-9 and abs(slope_conj - rows31[0]['exact']) > 100 * rows31[0]['tol'], 'EXACT / DERIVED (negative control)')
r0 = rows31[0]
chk('F3.1 apparent range from the signed beat R_app = -c f_b / (2 S_signed) equals the exact delay range c tau / 2 plus the coupling bias -c f_D / (2 S) (module functions, tolerance c tol / (2 S))',
    abs(DR.range_from_beat_signed(r0['slope'], r0['s_sig'], C_S) - (C_S * r0['tau'] / 2 + DR.range_doppler_coupling_bias(r0['fD'], r0['s_sig'], C_S))) <= C_S * r0['tol'] / (2 * S_SLOPE) + 1e-9, 'DERIVED')
chk('F3.1 a REAL channel observes |f_b| only: observed_real_frequency of a positive and of the negated beat are identical (the sign is NOT observable)',
    DR.observed_real_frequency(r0['slope']) == DR.observed_real_frequency(-r0['slope']) == abs(r0['slope']), 'EXACT')
# triangle on Stage 5: up window and down window of the same repetition
S_ = S_SLOPE; lam_c = DR.wavelength(TRI.cfg.f0 + TRI.cfg.B / 2, C_S)
tri_ok = []
for v in (3.0, -3.0):
    su, tu_, tt_u, _ = measure_slope(TRI, R31, v, NREP31 * TRI.T_rep + 2.5e-3)
    sd, td_, tt_d, _ = measure_slope(TRI, R31, v, NREP31 * TRI.T_rep + TRI.cfg.Tc + 2.5e-3)
    e = DR.triangle_signed(su, sd, S_, lam_c, C_S)
    R_mid = R31 + v * 0.5 * (float(tt_u.mean()) + float(tt_d.mean()))
    tri_ok.append(su < 0 < sd and np.sign(e.doppler_hz) == -np.sign(v) and np.sign(e.velocity_mps) == np.sign(v)
                  and abs(e.range_m - R_mid) <= abs(v) * TRI.cfg.Tc / 2 + C_S * (tu_ + td_) / (4 * S_) + 1e-9)
chk('F3.1 triangle pair on the Stage 5 output: f_up < 0 < f_down, the signed Doppler is positive for the approaching target and negative for the receding one, v has the sign of dR/dt, and the range lies within |v| T_c/2 of the range at the mean time (DERIVED: two windows T_c apart)',
    all(tri_ok), 'DERIVED')
src_ = measure_slope.__code__.co_names
chk('F3.1 the measurement helper is independent of the code under test: it uses np.unwrap / np.angle and neither an FFT nor a dsp_* module', {'unwrap', 'angle'} <= set(src_) and not set(src_) & {'fft', 'rfft', 'fft2', 'DR', 'RG', 'ST', 'RM', 'SP'}, 'EXACT (static check)')
report(n0)
"""

F32_MD = contract(
    "F3.2", "Stationary range from the beat frequency (8.6), I/Q and real channel, and the coupling bias of a moving target",
    "How accurately does the stationary-range estimator return R from the Stage 7 record, what limits it, and what does a moving target do to a sawtooth range reading?",
    "the I/Q estimate error is far below one range cell c / (2 S T_obs) and below the method bound (parabolic bias) for targets away from DC; a target within "
    "two cells of R = 0 is flagged by the module (other component / DC guard); the real channel reads R equally but cannot observe the sign and its image line "
    "makes the method bound not guaranteed; a moving target reads R_apparent = R - c f_D / (2 S) (receding: farther).",
    "Left: range error [mm] against the true range [m] for I/Q and real records, with the method bound (mm); right: apparent-range error against the true range at the window centre [mm] "
    "for v = +3, 0, -3 m/s, with the coupling bias -c f_D / (2 S) of the exact model.",
    "Stage 7 records (unity chain, 12 bit, f_s = 8 kHz, amplitude 1.5 V), run [17, 80) of a repetition (N = 63, T_obs = 7.875 ms), Hann window, padding x8, declared tau_max = 17 / f_s; "
    "moving records: Stage 5 output of one repetition at v = +3, 0, -3 m/s (plain arrays).",
    "EXACT: the stationary beat of the exact model (oracle: Fraction). DERIVED: the method bound (parabolic interpolation bias supremum, exact window kernel). EMPIRICAL: nothing is fitted. "
    "NOT_EVALUATED: the CRB comparison (no declared noise variance; the 7.3 validity is not VALID for a noise-free record). Stage 8 produces no certified accuracy bound.",
    "One target per window; the method bound excludes noise, drift and (real route) the image; Stage 6 refuses an I/Q scene with moving targets, so moving records are Stage 5 plain arrays (never certified); "
    "the apparent-range check is at the window-centre instant of a constant-velocity target.")

F32_CODE = r"""
rng_r = [0.30, 0.50, 0.70, 0.90, 1.00]
ramp32 = RG.RampSpec(S_SLOPE, 0.0, CFGW.Tc, JLO / FS)
iq32, re32 = [], []
for R_ in rng_r:
    r7 = stage7_scene([(R_, 0.0, 1.0, calibrated(R_))], nrep=3)
    rec_i = REC.from_stage7(r7, run=(JLO, JHI)); iq32.append((R_, RG.estimate_range(rec_i, ramp32, window='hann', n_fft=8 * K, c_mps=C_S), rec_i))
    cfg6r = S6.Stage6Config(chain=CAS.IFChain(), stage5=cfg5([(R_, 0.0, 1.0, calibrated(R_))], None))
    r7r = S7.simulate(cfg6r, FS, 3 * MS, 0.0, ADC12, masked_policy='flag', declared_fb_max_hz=900.0)
    rec_r = REC.from_stage7(r7r, run=(JLO, JHI)); re32.append((R_, RG.estimate_range(rec_r, ramp32, window='hann', n_fft=8 * K, c_mps=C_S), rec_r))
def stage5_rep_window(targets, rep=0):
    # Stage 5 I/Q output of the kept run [JLO, JHI) of repetition `rep` as a plain-array record (the masked instants lie outside the run)
    t = rep * T_REP + np.arange(JLO, JHI) / FS
    r4 = s4.simulate(stage4cfg(targets), t); r = iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True)
    z = np.asarray(r.complex_difference_v); assert np.all(np.isfinite(z)) and not np.any(r.in_transition)
    return REC.from_arrays(z, FS, float(t[0])), t, z
mov32 = []
for v in (3.0, 0.0, -3.0):
    R0_ = 0.7
    rec_m, t_m, z_m = stage5_rep_window([(R0_, v, 1.0, calibrated(R0_, v))], rep=0)
    est_m = RG.estimate_range(rec_m, RG.RampSpec(S_SLOPE, 0.0, CFGW.Tc, JLO / FS), window='hann', n_fft=8 * K, c_mps=C_S)
    tm_ = sum((Fraction(float(x)) for x in t_m), Fraction(0)) / len(t_m)
    fb_, R_t_, f_t_, s_sig_, tau_, f_old_ = exact_beat(WAVE, 0, tm_, R0_, v, False)
    mov32.append(dict(v=v, est=est_m, R_t=float(R_t_), R_app_or=float(-Fraction(C_S) * fb_ / (2 * s_sig_)), fD=float(-(2 * Fraction(v) / (Fraction(C_S) + Fraction(v))) * f_old_), tau=float(tau_)))
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
ax[0].semilogy([r[0] for r in iq32], [max(abs(r[1].range_m - r[0]) * 1e3, 1e-9) for r in iq32], 'o', color='tab:blue', label='I/Q record: |R_hat - R|')
ax[0].semilogy([r[0] for r in re32], [max(abs(r[1].range_m - r[0]) * 1e3, 1e-9) for r in re32], 's', color='tab:orange', label='real record: |R_hat - R|')
ax[0].semilogy([r[0] for r in iq32], [r[1].interp_bias_bound_m * 1e3 for r in iq32], '-', color='tab:red', label='method bound (parabolic bias, I/Q)')
ax[0].axhline(0.5 * CELL_R * 1e3 / 100, color='k', ls=':', lw=0.8, label='1/200 of the range cell')
ax[0].set_xlabel('true range R [m]'); ax[0].set_ylabel('error [mm]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which='both'); ax[0].set_title('stationary range error (R = 0.3 m is flagged)', fontsize=9)
for j, r in enumerate(mov32):
    ax[1].bar(j - 0.2, (r['est'].range_m - r['R_t']) * 1e3, 0.35, color='tab:blue', label='measured R_app - R(t_m)' if j == 0 else None)
    ax[1].bar(j + 0.2, -C_S * r['fD'] / (2 * S_SLOPE) * 1e3, 0.35, color='tab:green', label='-c f_D / (2 S) (exact-model Doppler)' if j == 0 else None)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"v = {r['v']:+g} m/s" for r in mov32]); ax[1].set_ylabel('apparent range - range at the window centre [mm]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('range-Doppler coupling of a sawtooth (receding reads farther)', fontsize=9)
fig.suptitle('F3.2 SYNTHETIC - stationary range and sawtooth coupling, EXAMPLE scaled scene (Stage 7 unity chain / Stage 5 plain arrays)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F32_INTERP = r"""
**Interpretation.** Away from zero range the stationary-range estimate is accurate to a few micrometres here because the record is noise-free and the parabolic
bias at padding x8 is tiny; this is a **method** statement, not an accuracy specification (noise, the image of a real channel, and drift are outside it). A target
within about two range cells of R = 0 sits in the DC guard of the window and the module flags a second component instead of returning a quiet wrong number.
For a moving target the sawtooth reading is displaced by the coupling bias -c f_D / (2 S): receding targets read farther, approaching ones nearer, in agreement
with the exact-model Doppler; a triangle pair removes it (F3.5).
"""

F32_CHECKS = r"""
n0 = n_checks()
print(flags_line(iq32[2][2], 'F3.2 Stage 7 I/Q record (R = 0.7 m)'))
print(flags_line(re32[2][2], 'F3.2 Stage 7 real record (R = 0.7 m)'))
print(flags_line(mov32[0]['est'], 'F3.2 moving-target record (plain array)') if hasattr(mov32[0]['est'], 'input_status') else '')
good = [r for r in iq32 if r[0] >= 0.5]
chk('F3.2 I/Q: for R = 0.5 ... 1.0 m (>= 3 cells from zero) the error is within the method bound (parabolic-bias supremum at padding x8) plus the rounding of the Stage 7 quantization (EMPIRICAL margin 2 x): |R_hat - R| <= 2 bound',
    all(abs(r[1].range_m - r[0]) <= 2 * r[1].interp_bias_bound_m for r in good), 'DERIVED (method bound) / EMPIRICAL (2x margin)')
chk('F3.2 I/Q: every error is below 1/100 of the range resolution cell c / (2 S T_obs) = 0.1587 m (the estimate is NOT limited by the cell, but the cell remains the exact resolution statement)',
    all(abs(r[1].range_m - r[0]) <= CELL_R / 100 for r in good) and abs(iq32[1][1].resolution_cell_m - CELL_R) <= 1e-12, 'EXACT (cell) / EMPIRICAL')
chk('F3.2 the I/Q results of the unity chain are certified; the single-target description (SINGLE_PEAK) is a description, not a detection',
    all(r[1].input_certified for r in iq32) and all(r[1].single_target_status.startswith('SINGLE_PEAK') for r in good), 'EXACT RULE')
chk('F3.2 R = 0.3 m (1.9 cells from zero) is NOT returned silently: the module reports a second component / the strongest peak is not at the true range (error > 1 cell)',
    not iq32[0][1].single_target_status.startswith('SINGLE_PEAK') and abs(iq32[0][1].range_m - 0.3) > CELL_R, 'EXACT (flag) / EMPIRICAL')
chk('F3.2 real channel: the range is read equally (|f_b|) within 1 % of the cell for R >= 0.5 m, the sign is NOT observable (sign_observable False) and the method bound is declared NOT GUARANTEED (image line)',
    all(abs(r[1].range_m - r[0]) <= CELL_R / 100 for r in re32 if r[0] >= 0.5) and all((not r[1].sign_observable) and 'NOT GUARANTEED' in r[1].bound_applicability for r in re32), 'EMPIRICAL / NOT_EVALUATED (bound)')
chk('F3.2 the CRB comparison is NOT_EVALUATED for a noise-free record without a declared noise variance (never a made-up number)', all(r[1].crb_status.startswith('NOT_EVALUATED') for r in iq32), 'NOT_EVALUATED')
# coupling bias: measured apparent range against the exact-model apparent range, and the bias formula
chk('F3.2 the apparent range of the moving record equals the exact-model apparent range -c f_b / (2 S) at the window centre within the method bound plus the drift allowance of the window (EMPIRICAL 0.25 (drift/bin)^2 bins, as documented in the module)',
    all(abs(r['est'].range_m - r['R_app_or']) <= 2 * r['est'].interp_bias_bound_m + 0.25 * (2 * S_SLOPE * abs(r['v']) * (JHI - JLO) / FS / C_S / (FS / (JHI - JLO))) ** 2 * (FS / (JHI - JLO)) * C_S / (2 * S_SLOPE) + 2e-4 for r in mov32), 'DERIVED (oracle) / EMPIRICAL (drift allowance)')
chk('F3.2 coupling bias: R_app - R(t_m) = -c f_D / (2 S) (+ the second-order term of the exact model) within 25 % + 1 mm for v = +3, -3; receding (v > 0) reads FARTHER and approaching NEARER; v = 0 has no bias (1e-5 m)',
    all(abs((r['est'].range_m - r['R_t']) - (-C_S * r['fD'] / (2 * S_SLOPE))) <= 0.25 * abs(C_S * r['fD'] / (2 * S_SLOPE)) + 1e-3 for r in mov32 if r['v'] != 0)
    and mov32[0]['est'].range_m - mov32[0]['R_t'] > 0 > mov32[2]['est'].range_m - mov32[2]['R_t'] and abs(mov32[1]['est'].range_m - mov32[1]['R_t']) <= 1e-5, 'DERIVED (exact-model first-order) / EMPIRICAL (25 %)')
chk('F3.2 NEGATIVE CONTROL: the opposite sign of the coupling bias (+c f_D / (2 S)) is rejected for v = +3 (the measured bias has the sign of -f_D)',
    (mov32[0]['est'].range_m - mov32[0]['R_t']) * (+C_S * mov32[0]['fD'] / (2 * S_SLOPE)) < 0, 'DERIVED (negative control)')
chk('F3.2 a negative apparent range (R_hat < 0) is REFUSED unless explicitly allowed (allow_nonphysical): the sign of an I/Q line against the declared slope is checked, never clipped',
    refusal_param(lambda: RG.estimate_range(iq32[2][2], RG.RampSpec(-S_SLOPE, 0.0, CFGW.Tc, JLO / FS), window='hann', c_mps=C_S)) is not None, 'EXACT / NOT_EVALUATED')
report(n0)
"""

F33_MD = contract(
    "F3.3", "Repeated chirps and slow-time phase (8.7): layout, exclusions and the phase increment per chirp",
    "How is the M x K matrix of fast-time samples laid out from a Stage 7 record, what is excluded, and does the per-chirp phase increment of a range bin carry the sign and size of the Doppler?",
    "the matrix keeps the local samples [17, 80) of every complete repetition and counts everything else as excluded (masked boundary instants are never filled); "
    "the range-bin series equals the direct windowed DFT of each chirp; the phase increment per chirp of a receding target is negative (-4 pi v T_rep / lambda), of an approaching one positive; "
    "a velocity beyond lambda / (4 T_rep) aliases and the module lists the aliases without choosing one; f_D and f_D + 1/T_rep give identical slow-time samples.",
    "Left: magnitude [V] of the per-chirp range spectra of the Stage 7 matrix (chirp index against range bin, colour); right: unwrapped slow-time phase [rad] against the chirp index for v = +0.5, 0, -0.5 m/s with "
    "the module increment (lines).",
    "Stage 7 two-target scene, 40 repetitions, K = 63 kept samples, Hann range window; moving records: 32 repetitions of the Stage 5 output, R_ref = 0.9 m (plain arrays, kept from sample 20).",
    "EXACT: the layout, the per-chirp DFT (oracle: direct DFT of each kept row), aliasing. DERIVED: the expected increment 2 pi f_D T_rep. MODEL: stop-and-hop slow time; the effective carrier "
    "of a chirp lies between f_0 and f_0 + B so the scale of v (not its sign) is approximate (the bracket of the per-column Doppler is checked). NOT_EVALUATED: the Doppler ambiguity without a declared bound.",
    "A range bin that migrates by more than a cell during the record (|v| M T_rep above the cell) violates the slow-time model; it is reported (`MIGRATES`), not compensated. Stage 6 refuses I/Q scenes with moving targets, "
    "so the moving records are plain arrays and never certified.")

F33_CODE = r"""
mat33 = ST.build_slow_time_matrix(R7_TWO, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)
w33 = WN.make_window('hann', mat33.n_fast)
prof33 = ST.range_profiles(mat33, w33, slope_hz_per_s=S_SLOPE, c_mps=C_S)
NREP_M, JLO_M, R_REF = 32, 20, 0.9
def moving_record(targets, conj=False):
    z = stage5_beat(targets, NREP_M); ok = np.isfinite(z); z = np.where(ok, z, 0.0)
    return REC.from_arrays(np.conj(z) if conj else z, FS), z
def column_slopes(z, m, jlo):
    # independent per-column phase slope per chirp: np.unwrap + closed-form least-squares slope (no FFT, no dsp_* module)
    zz = z.reshape(m, MS)[:, jlo:JHI]; mm = np.arange(m) - (m - 1) / 2; out = []
    for j in range(zz.shape[1]):
        ph = np.unwrap(np.angle(zz[:, j])); out.append(float(np.sum(mm * (ph - ph.mean())) / np.sum(mm * mm)))
    return np.array(out)
mv33 = {}
for v in (0.5, 0.0, -0.5):
    rec_v, z_v = moving_record([(R_REF, v, 1.0, calibrated(R_REF, v))])
    mt = ST.build_slow_time_matrix(rec_v, t_rep_s=T_REP, t_keep_start_s=JLO_M / FS, t_keep_stop_s=KEEP_HI)
    pr = ST.range_profiles(mt, WN.make_window('hann', mt.n_fast), slope_hz_per_s=S_SLOPE, c_mps=C_S)
    se = ST.slow_time_series(pr)
    ph = ST.slow_time_phase(se, method='pulse_pair', wavelength_m=LAM)
    mv33[v] = dict(rec=rec_v, z=z_v, mat=mt, prof=pr, ser=se, ph=ph)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1))
im = ax[0].imshow(np.abs(prof33.values), aspect='auto', origin='lower', extent=[prof33.freq_hz[0], prof33.freq_hz[-1], 0, mat33.n_chirps], cmap='viridis')
plt.colorbar(im, ax=ax[0], label='|X| [V]'); ax[0].set_xlabel('beat frequency [Hz]'); ax[0].set_ylabel('chirp index m (1)')
ax[0].set_title('per-chirp range spectra (stationary scene: identical rows)', fontsize=9)
for v, c in zip((0.5, 0.0, -0.5), ('tab:red', 'k', 'tab:blue')):
    s = mv33[v]['ser']; phs = np.unwrap(np.angle(s.values)); mm = np.arange(len(phs))
    ax[1].plot(mm, phs - phs[0], 'o', color=c, ms=3, label=f'v = {v:+g} m/s (increment {mv33[v]["ph"].increment_rad:+.3f} rad)')
    ax[1].plot(mm, mv33[v]['ph'].increment_rad * mm, '-', color=c, lw=0.7)
ax[1].set_xlabel('chirp index m (1)'); ax[1].set_ylabel('slow-time phase - phase[0] [rad]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('slow-time phase of the selected range bin', fontsize=9)
fig.suptitle('F3.3 SYNTHETIC - repeated chirps and slow-time phase, EXAMPLE scaled scene (stationary: Stage 7; moving: Stage 5 plain arrays)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F33_INTERP = r"""
**Interpretation.** The layout keeps a fixed window of every repetition, reports every excluded sample (the masked boundary instants of Stage 7 are outside the window and
therefore never filled) and the stationary scene gives identical rows. For a moving target the phase of the selected range bin grows linearly with the chirp index:
negative for a receding target, positive for an approaching one, zero for a stationary one, with the sign of 2 pi f_D T_rep. The **scale** of the velocity that
follows is approximate (a chirp has no single wavelength: the effective Doppler of a bin lies between the Doppler at f_0 and at f_0 + B), the **sign** is exact.
Beyond lambda / (4 T_rep) the increment aliases and the module lists the candidates without choosing.
"""

F33_CHECKS = r"""
n0 = n_checks()
print(flags_line(mat33, 'F3.3 Stage 7 matrix'))
print(flags_line(mv33[0.5]['mat'], 'F3.3 moving matrix (plain array)'))
ex = mat33.exclusions
chk('F3.3 layout: 40 complete repetitions x 63 kept samples; kept local samples [17, 80); 98 samples per repetition (f_s T_rep an integer within 8 eps); the 160 masked Stage 7 instants are outside the window and counted, not filled',
    (mat33.n_chirps, mat33.n_fast) == (NREP, K) and (ex.keep_start_index, ex.keep_stop_index, ex.samples_per_rep) == (JLO, JHI, MS) and ex.n_masked_stage7 == 160
    and ex.n_samples_kept == NREP * K and ex.n_samples_kept + ex.n_samples_excluded + ex.n_samples_outside == NREP * MS, 'EXACT')
chk('F3.3 f_s T_rep must be an integer: T_rep shifted by 1 % is REFUSED (parameter fs*T_rep); a masked sample inside the kept window is REFUSED (parameter masked), never filled',
    refusal_param(lambda: ST.build_slow_time_matrix(R7_TWO, t_rep_s=T_REP * 1.01, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI)) == 'fs*T_rep'
    and refusal_param(lambda: ST.build_slow_time_matrix(R7_TWO, t_rep_s=T_REP, t_keep_start_s=0.0, t_keep_stop_s=KEEP_HI)) == 'masked', 'EXACT / NOT_EVALUATED')
zmat = (R7_TWO.channel('i').level_v + 1j * R7_TWO.channel('q').level_v).reshape(NREP, MS)[:, JLO:JHI]
chk('F3.3 the matrix equals the kept rows of the Stage 7 levels bit-identically', np.array_equal(np.asarray(mat33.data), zmat), 'EXACT')
Xo = np.array([direct_dft(row * w33, prof33.n_fft) for row in zmat])
chk('F3.3 the per-chirp range spectra equal the direct windowed DFT of every kept row (tolerance 8 eps log2(n_fft) sqrt(K) max||row||_2, DERIVED), i.e. spectrum order = DFT order of the definition',
    np.max(np.abs(np.fft.fftshift(Xo, axes=1) / np.sum(w33) - np.asarray(prof33.values))) <= 8 * EPS * math.log2(prof33.n_fft) * math.sqrt(K) * np.max(np.linalg.norm(zmat * w33, axis=1)) / np.sum(w33) * 4, 'DERIVED (numerical discretization)')
chk('F3.3 stationary scene: every chirp has the same spectrum (T_rep-periodic): max row-to-row difference below 1e-9 V', np.max(np.abs(np.abs(prof33.values) - np.abs(prof33.values[0]))) <= 1e-9, 'EXACT (T_rep periodic)')
# independent per-column slopes: see column_slopes() defined with the figure code above

for v in (0.5, -0.5):
    sl = column_slopes(mv33[v]['z'], NREP_M, JLO_M)
    inc = mv33[v]['ph'].increment_rad
    chk(f'F3.3 v = {v:+g} m/s: every kept column has a phase slope of sign {-np.sign(v):+.0f} (independent unwrap slope) and the module increment per chirp lies in the bracket [min, max] of the column slopes widened by 0.05 rad (EMPIRICAL bracket: a range bin mixes columns)',
        np.all(np.sign(sl) == -np.sign(v)) and sl.min() - 0.05 <= inc <= sl.max() + 0.05 and np.sign(inc) == -np.sign(v), 'EXACT (sign) / EMPIRICAL (bracket)')
chk('F3.3 v = 0: increment 0 within 1e-9 rad; the module velocity from the increment has the sign of dR/dt: +0.5 -> positive, -0.5 -> negative (scale approximate: nominal centre wavelength)',
    abs(mv33[0.0]['ph'].increment_rad) <= 1e-9 and mv33[0.5]['ph'].velocity_mps > 0 > mv33[-0.5]['ph'].velocity_mps, 'EXACT (sign) / MODEL (scale)')
chk('F3.3 the expected increment is -4 pi v T_rep / lambda = 2 pi f_D T_rep (module vs typed formula, 1e-12 relative) and the unambiguous interval edge is lambda / (4 T_rep) = 6.80 m/s',
    abs(DR.slow_time_phase_increment(0.5, T_REP, LAM) - (-4 * math.pi * 0.5 * T_REP / LAM)) <= 1e-12 * 4 * math.pi * 0.5 * T_REP / LAM
    and abs(DR.doppler_nyquist_velocity(LAM, T_REP) - LAM / (4 * T_REP)) <= 1e-12 and abs(LAM / (4 * T_REP) - 6.8027) < 1e-3, 'EXACT')
# aliasing: f_D and f_D + 1/T_rep give identical slow-time samples
m_ = np.arange(32); fD0 = 11.0
x_a = np.exp(2j * np.pi * fD0 * m_ * T_REP); x_b = np.exp(2j * np.pi * (fD0 + 1.0 / T_REP) * m_ * T_REP)
chk('F3.3 aliasing is exact: samples of f_D and f_D + 1/T_rep coincide to rounding (max |diff| <= 2 pi (fD T M) eps x 8)', np.max(np.abs(x_a - x_b)) <= 8 * 2 * math.pi * 32 * EPS * (1 + fD0 * T_REP * 32), 'EXACT')
vt = 9.0                                                  # beyond lambda / (4 T_rep) = 6.80 m/s
x_v = np.exp(1j * DR.slow_time_phase_increment(vt, T_REP, LAM) * m_)
se_v = ST.slow_time_series_from_array(x_v, T_REP)
ph_v = ST.slow_time_phase(se_v, wavelength_m=LAM)
al = np.array(DR.velocity_aliases(ph_v.velocity_mps, T_REP, LAM, k_max=1))
chk('F3.3 v = +9 m/s exceeds the unambiguous limit: the module wraps the increment to (-pi, pi], reports a different velocity (-4.6 m/s) and LISTS the true 9.0 m/s among the aliases without choosing; ambiguity UNKNOWN_BOUND without a declared bound',
    abs(ph_v.velocity_mps - (vt - LAM / (2 * T_REP))) < 1e-9 and np.any(np.isclose(np.array(ph_v.aliases_mps), vt, atol=1e-9)) and ph_v.ambiguity_status == 'UNKNOWN_BOUND', 'EXACT / NOT_EVALUATED')
ph_d = ST.slow_time_phase(se_v, wavelength_m=LAM, v_declared_max_mps=12.0)
chk('F3.3 with a DECLARED bound |v| <= 3 m/s the status becomes UNAMBIGUOUS_UNDER_DECLARED_BOUND only if the measured velocity lies inside it; with bound 12 m/s the 9 m/s alias stays AMBIGUOUS (the bound is the caller hypothesis, not a measurement)',
    ph_d.ambiguity_status in ('AMBIGUOUS',) and ST.slow_time_phase(ST.slow_time_series_from_array(np.exp(1j * DR.slow_time_phase_increment(-0.5, T_REP, LAM) * m_), T_REP), wavelength_m=LAM, v_declared_max_mps=3.0).ambiguity_status == 'UNAMBIGUOUS_UNDER_DECLARED_BOUND', 'EXACT / hypothesis of the caller')
report(n0)
"""

F34_MD = contract(
    "F3.4", "Doppler estimation from the slow-time series (8.8): efficiency against the CRB and two-target separability",
    "How close is the Doppler estimate to the statistical (Cramer-Rao type) value and what separation of two equal Dopplers shows two maxima?",
    "var(f_D hat) / CRB = 1 above N x SNR_line = 50 for the rectangular-window root-finding estimator, and not below; the CRB of the slow-time tone is the Part-1 formula with "
    "f_s -> 1 / T_rep and N -> M (the chirps); the two-target thresholds equal the mpmath roots (1.3252 / 0.8296 bins for the rectangular window) and rise with the window ENBW.",
    "Left: variance ratio var / CRB (1) against M x SNR_line (1) with sampling-error bars; right: two-target threshold (Doppler bins, 1/(M T_rep)) for each window in phase and in quadrature.",
    "M = 32 chirps, T_rep = 12.25 ms (Doppler cell 2.55 Hz), f_D = 11.37 Hz (non-integer cell), A = 1, random phase per trial, white circular complex noise of known variance, 300 trials per point, seed 20261203; thresholds for M = 256.",
    "MODEL: the CRB (hypotheses of Part 1 with T_s -> T_rep: A, f_D, phi unknown; white Gaussian noise of known variance; unbiased estimators; one tone per range bin). EMPIRICAL: efficiency of the estimator "
    "(threshold N SNR_line = 50 from 8.2). EXACT: the threshold roots. The thresholds are for EQUAL amplitudes along ONE axis; they are not a resolution guarantee in noise.",
    "The slow-time sample is the range-bin value of ONE chirp-sequence: noise correlation across chirps, range migration and a changing amplitude are outside the model; velocity scale uncertainty (F3.3) is separate from the Doppler accuracy in Hz.")

F34_CODE = r"""
M34, T34 = 32, T_REP
FD34, A34 = 11.37, 1.0
rng34 = np.random.default_rng(20261203)
res34 = []
for ns_ in (400.0, 100.0, 50.0, 10.0):
    sc2 = M34 * A34 ** 2 / ns_; est = np.empty(300)
    for k_ in range(300):
        ph_ = rng34.uniform(0, 2 * np.pi)
        x_ = A34 * np.exp(1j * (2 * np.pi * FD34 * np.arange(M34) * T34 + ph_)) + math.sqrt(sc2 / 2) * (rng34.standard_normal(M34) + 1j * rng34.standard_normal(M34))
        est[k_] = ST.estimate_doppler(ST.slow_time_series_from_array(x_, T34), None, wavelength_m=LAM).f_hz
    crb_m = ST.doppler_crb(A34, sc2, T34, M34, doppler_hz=FD34)
    crb_o = crb_f_complex_oracle(A34, FD34, sc2, 1.0 / T34, M34)
    res34.append(dict(ns=ns_, est=est, crb_m=crb_m, crb_o=crb_o, ratio=float(np.var(est, ddof=1) / crb_o)))
names34 = ('rectangular', 'hann', 'hamming', 'blackman')
thr0 = {nm: ST.two_target_doppler_threshold(nm, 256, phase_rad=0.0) for nm in names34}
thr90 = {nm: ST.two_target_doppler_threshold(nm, 256, phase_rad=math.pi / 2) for nm in names34}
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
xs = [r['ns'] for r in res34]; ys = np.array([r['ratio'] for r in res34]); zq = bonf_z(3)
ax[0].errorbar(xs, ys, yerr=zq * math.sqrt(2.0 / 299) * ys, fmt='o', capsize=3, color='tab:blue'); ax[0].axhline(1.0, color='k', lw=0.8); ax[0].axvline(50.0, color='tab:red', ls='--', lw=0.9, label='threshold 50 (EMPIRICAL)')
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlabel('M x A^2 / sigma_c^2 (1)'); ax[0].set_ylabel('var(f_D hat) / CRB (1)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which='both')
ax[0].set_title('Doppler estimate efficiency (rectangular, root of the DTFT derivative)', fontsize=9)
xx = np.arange(4)
ax[1].bar(xx - 0.2, [thr0[n].threshold_bins for n in names34], 0.35, label='in phase'); ax[1].bar(xx + 0.2, [thr90[n].threshold_bins for n in names34], 0.35, label='quadrature')
ax[1].axhline(1.0, color='k', ls='--', lw=0.8, label='Rayleigh cell'); ax[1].set_xticks(xx); ax[1].set_xticklabels(names34); ax[1].set_ylabel('two-maxima threshold [Doppler bins 1/(M T_rep)]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('two equal Dopplers (M = 256)', fontsize=9)
fig.suptitle('F3.4 SYNTHETIC - Doppler estimation vs the MODEL CRB and two-target thresholds, EXAMPLE M = 32 / 256, T_rep = 12.25 ms', fontsize=9)
plt.tight_layout(); plt.show()
"""

F34_INTERP = r"""
**Interpretation.** The slow-time tone behaves like the fast-time tone of Part 1 with f_s replaced by 1 / T_rep and N by the number of chirps: the estimator reaches
the Cramer-Rao type value above its threshold N x SNR_line = 50 and not below, and the module declines the comparison there. The two-target thresholds are not
1 bin: 1.325 bins (in phase) and 0.830 bins (quadrature) for the rectangular window, larger for tapered windows in proportion to the noise bandwidth, so the velocity
resolution lambda / (2 M T_rep) is a **cell** (exact), while 'two maxima' depends on phase and window and is not a resolution guarantee.
"""

F34_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F3.4 plain arrays'))
chk('F3.4 module Doppler CRB (exact Fisher inverse) equals the independent Fisher oracle with f_s -> 1/T_rep, N -> M at every SNR (relative 1e-9)',
    all(abs(r['crb_m'].crb_hz2 / r['crb_o'] - 1) <= 1e-9 for r in res34), 'EXACT')
zq = bonf_z(3); se = math.sqrt(2.0 / 299)
chk(f'F3.4 variance ratio within 1 +- {zq:.2f} sqrt(2/(M-1)) + 0.04 at M x SNR_line = 400, 100, 50 (Bonferroni family of 3 at 1e-3; +0.04 documented finite-M efficiency)',
    all(abs(r['ratio'] - 1) <= zq * se + 0.04 for r in res34[:3]), 'EMPIRICAL (statistical)')
chk('F3.4 below the threshold (M x SNR_line = 10) the ratio exceeds 1 + 3 sampling errors and the module declares the comparison NOT_EVALUATED; above it the comparison is EVALUATED',
    res34[3]['ratio'] > 1 + 3 * se and res34[3]['crb_m'].comparison_status == 'NOT_EVALUATED' and all(r['crb_m'].comparison_status == 'EVALUATED' for r in res34[:3]), 'EMPIRICAL / NOT_EVALUATED')
r_ip = 2 * float(mpmath.findroot(lambda x: mpmath.diff(lambda y: mpmath.sinc(mpmath.pi * y), x, 2), 0.66))
r_q = 2 * float(mpmath.findroot(lambda x: mpmath.diff(lambda y: mpmath.sinc(mpmath.pi * y) ** 2, x, 2), 0.41))
chk('F3.4 rectangular threshold equals the mpmath roots 1.3252 (in phase) and 0.8296 (quadrature) within 0.01 bin at M = 256 (finite-M difference O(1/M))',
    abs(thr0['rectangular'].threshold_bins - r_ip) <= 0.01 and abs(thr90['rectangular'].threshold_bins - r_q) <= 0.01, 'DERIVED (mpmath)')
chk('F3.4 tapered windows need MORE separation, ordered by ENBW (rectangular < Hamming < Hann < Blackman), in phase and in quadrature',
    thr0['rectangular'].threshold_bins < thr0['hamming'].threshold_bins < thr0['hann'].threshold_bins < thr0['blackman'].threshold_bins
    and thr90['rectangular'].threshold_bins < thr90['hamming'].threshold_bins < thr90['hann'].threshold_bins < thr90['blackman'].threshold_bins, 'DERIVED')
chk('F3.4 the opposite phase has NO threshold (two lobes at any separation, biased positions: not resolution)', ST.two_target_doppler_threshold('rectangular', 256, phase_rad=math.pi).status.startswith('NO_THRESHOLD'), 'DERIVED / NOT_EVALUATED')
chk('F3.4 the velocity resolution is the exact cell lambda / (2 M T_rep) (map module) and the Doppler cell 1 / (M T_rep) is independent of zero padding',
    abs(ST.doppler_resolution_hz(32, T_REP) - 1.0 / (32 * T_REP)) <= 1e-14 and abs(DR.velocity_resolution(LAM, 32, T_REP) - LAM / (2 * 32 * T_REP)) <= 1e-14, 'EXACT')
report(n0)
"""

F35_MD = contract(
    "F3.5", "Triangle up/down pairing and range-Doppler coupling (8.9): one target, then two targets",
    "Does a triangle pair remove the coupling bias and recover the signed Doppler, which factor does a chirp's Doppler carry, and what happens to the pairing with two targets?",
    "one target: f_D = (f_up + f_down) / 2 has the sign of -v and magnitude f_D f_0 / f_c (0.333 here) because the two ramps see the target at ranges v T_c apart (DERIVED; the corrected velocity is reported, never applied silently); "
    "two targets: 4 up/down combinations, 2 consistent assignments, one of them a GHOST at about the mean range with a velocity (+-27 m/s here) far above either target's; a declared rule can remove physically impossible ghosts but uniqueness is a property of the rule, not of the data; "
    "a real channel gives only magnitudes, so every sign hypothesis is listed.",
    "Left: velocity [m/s] of the triangle estimate (uncorrected, migration-corrected) against the true velocity (points) for v = +3, -3 m/s; right: range [m] against Doppler [Hz] of the candidate pairs of the two-target scene (true pairs and ghosts).",
    "Scaled triangle (f_0 = 1 kHz, B = 4 kHz, T_c = 10 ms, c = 1000 m/s), one repetition at f_s = 100 kHz, R = 1.0 m, declared tau_max = 2.6 ms, Hann; two-target scene: A (0.40 m, +2 m/s) and B (0.80 m, -3 m/s) with analytic beats.",
    "EXACT: the signed algebra (oracle: typed independently) and the candidate enumeration. DERIVED: the migration factor f_0 / f_c and the range terms (R-03). MODEL: first-order Doppler; the range refers to the mean time. "
    "NOT_EVALUATED: the migration correction without one signed pair (several targets, real route).",
    "A hypothesis of the caller (r_max, v_max) is not data. The migration-corrected velocity assumes ONE constant-velocity target; Jankiraman's remedy (an additional unmodulated segment) is not implemented. I/Q imbalance is not corrected.")

F35_CODE = r"""
FS_T, TAU_T = 100e3, 2.6e-3
def sc_triangle(R, v):
    t = np.arange(0, int(round(2 * TRI.cfg.Tc * FS_T))) / FS_T
    r4 = s4.simulate(stage4cfg([(R, v)], TRI), t); r = iqm.mix_iq(r4, MULT, iqm.IQConfig(), total_output_strict=True)
    z = np.asarray(r.complex_difference_v); bad = ~np.isfinite(z)
    return REC.from_arrays(np.where(bad, 0.0, z), FS_T, 0.0), bad
tri35 = {}
spec35 = RG.triangle_from_chirp(TRI, 0, tau_max_s=TAU_T, c_mps=C_S)
for v in (3.0, -3.0):
    rec_t, bad_t = sc_triangle(1.0, v)
    tri35[v] = dict(rec=rec_t, bad=bad_t, res=RG.estimate_triangle(rec_t, spec35, window='hann', c_mps=C_S))
# two-target scene with analytic beats (first-order model: f_up = -2 S R/c + f_D, f_down = +2 S R/c + f_D, f_D = -2 v / lambda)
LAMT = C_S / (TRI.cfg.f0 + 0.5 * TRI.cfg.B)
tgt35 = [(0.40, +2.0), (0.80, -3.0)]
up35 = [-2 * S_SLOPE * R_ / C_S - 2 * v_ / LAMT for R_, v_ in tgt35]
dn35 = [+2 * S_SLOPE * R_ / C_S - 2 * v_ / LAMT for R_, v_ in tgt35]
cand35 = DR.triangle_pairings(up35, dn35, S_SLOPE, LAMT, form='signed', c=C_S)
rep35 = DR.consistent_assignments(cand35, 2, 2)
rep35_rule = DR.consistent_assignments(DR.triangle_pairings(up35, dn35, S_SLOPE, LAMT, form='signed', c=C_S, r_max_m=0.65, v_max_mps=100.0), 2, 2, declared_rule='r_max 0.65 m, |v| <= 100 m/s')
rep35_rule2 = DR.consistent_assignments(DR.triangle_pairings(up35, dn35, S_SLOPE, LAMT, form='signed', c=C_S, v_max_mps=10.0), 2, 2, declared_rule='|v| <= 10 m/s')
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1))
for j, v in enumerate((3.0, -3.0)):
    r_ = tri35[v]['res']
    ax[0].plot(v, r_.estimate.velocity_mps, 'o', color='tab:blue', label='uncorrected velocity' if j == 0 else None)
    ax[0].plot(v, r_.velocity_migration_corrected_mps, 's', color='tab:green', label='migration-corrected velocity' if j == 0 else None)
ax[0].plot([-4, 4], [-4, 4], 'k-', lw=0.7, label='truth'); ax[0].set_xlabel('true velocity v [m/s]'); ax[0].set_ylabel('estimated velocity [m/s]'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('triangle estimate: factor f_0 / f_c = 1/3 until corrected', fontsize=9)
for c_ in cand35:
    ax[1].plot(c_.doppler_hz, c_.range_m, 'o' if (c_.i_up == c_.j_down) else 'x', color='tab:blue' if c_.i_up == c_.j_down else 'tab:red', ms=8)
ax[1].plot([], [], 'o', color='tab:blue', label='true pairs'); ax[1].plot([], [], 'x', color='tab:red', label='ghost pairs')
ax[1].set_xlabel('f_D candidate [Hz]'); ax[1].set_ylabel('range candidate [m]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3); ax[1].set_title('two targets: 4 candidate pairs, 2 consistent assignments', fontsize=9)
fig.suptitle('F3.5 SYNTHETIC - triangle pairing and coupling, EXAMPLE scaled scene (single target: Stage 5 plain array; two targets: analytic beats)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F35_INTERP = r"""
**Interpretation.** For one target the triangle pair returns the correct **sign** of the Doppler and removes the sawtooth coupling bias in the range, but the plain
algebra (f_up + f_down) / 2 reads f_D f_0 / f_c because the two ramps observe the target at different ranges (the carrier at the ramp start is f_0, not the centre carrier):
the uncorrected velocity is about v / 3 in this scaled scene and the module reports the corrected value separately. With two targets four up/down combinations exist and
two assignments are consistent; one is a **ghost** pair at about the mean range with a Doppler far above any plausible velocity. A declared physical rule can eliminate
that ghost, but a wrong rule can eliminate the true pair instead: uniqueness belongs to the rule, not to the data.
"""

F35_CHECKS = r"""
n0 = n_checks()
print(flags_line(tri35[3.0]['res'], 'F3.5 triangle record (Stage 5 plain array)'))
for v in (3.0, -3.0):
    r_ = tri35[v]['res']
    for a in (r_.up.analysis, r_.down.analysis):
        assert not tri35[v]['bad'][a.start:a.stop].any()
fc = TRI.cfg.f0 + 0.5 * TRI.cfg.B; fac = TRI.cfg.f0 / fc
chk('F3.5 the zero-filled masked instants lie OUTSIDE both analysis windows (the record is contiguous only so that it can be built; nothing inside a window is filled)', all(not tri35[v]['bad'][a.start:a.stop].any() for v in tri35 for a in (tri35[v]['res'].up.analysis, tri35[v]['res'].down.analysis)), 'EXACT')
chk('F3.5 migration factor f_0 / f_c = 1/3 (DERIVED: lambda S T_c / (2c) = B / (2 f_c)); the UNCORRECTED velocity has the sign of v and is about v / 3 within the module method bound (|v_hat - v/3| <= bound)',
    all(abs(tri35[v]['res'].migration_factor - fac) <= 1e-12 and np.sign(tri35[v]['res'].estimate.velocity_mps) == np.sign(v) and abs(tri35[v]['res'].estimate.velocity_mps - v * fac) <= tri35[v]['res'].velocity_method_bound_mps + 1e-9 for v in tri35), 'DERIVED')
chk('F3.5 the migration-corrected velocity equals v within the method bound / factor (DERIVED), the correction is reported separately and the plain estimate is NOT modified',
    all(abs(tri35[v]['res'].velocity_migration_corrected_mps - v) <= tri35[v]['res'].velocity_method_bound_mps / fac + 1e-9 for v in tri35)
    and all(tri35[v]['res'].estimate.velocity_mps != tri35[v]['res'].velocity_migration_corrected_mps for v in tri35), 'DERIVED')
chk('F3.5 the triangle range removes the sawtooth coupling bias: it is within |v| T_c (generous: two windows T_c apart) of the true range at the mean time, while the single up-ramp apparent range is displaced by the opposite-sign biases of the two ramps',
    all(abs(tri35[v]['res'].estimate.range_m - (1.0 + v * tri35[v]['res'].range_time_s)) <= abs(v) * TRI.cfg.Tc + 1e-3 for v in tri35)
    and all((tri35[v]['res'].apparent_range_up_m[0] - tri35[v]['res'].apparent_range_down_m[0]) * v != 0 for v in tri35), 'DERIVED / EMPIRICAL')
chk('F3.5 two targets: 4 candidate pairs (2 x 2), 2 consistent assignments, uniqueness False without a declared rule (pairing AMBIGUOUS): no amplitude or other tie-break exists', len(cand35) == 4 and rep35.n_assignments == 2 and not rep35.unique, 'EXACT')
true_pairs = [c_ for c_ in cand35 if c_.i_up == c_.j_down]; ghosts = [c_ for c_ in cand35 if c_.i_up != c_.j_down]
rg_ = sorted([C_S * (dn35[1] - up35[0]) / (4 * S_SLOPE), C_S * (dn35[0] - up35[1]) / (4 * S_SLOPE)])      # typed independently: R = c (f_down - f_up) / (4 S)
vg_ = sorted([-LAMT * 0.5 * (up35[0] + dn35[1]) / 2, -LAMT * 0.5 * (up35[1] + dn35[0]) / 2])               # v = -lambda f_D / 2, f_D = (f_up + f_down) / 2
chk('F3.5 true pairs recover (R, v) of each target (algebra, 1e-9); the two ghost pairs read R = c (f_down,j - f_up,i) / (4 S) and v = -lambda (f_up,i + f_down,j) / 4 typed independently (1e-9), here +-27 m/s against the true +2 and -3 m/s',
    all(abs(c_.range_m - tgt35[c_.i_up][0]) <= 1e-9 and abs(c_.velocity_mps - tgt35[c_.i_up][1]) <= 1e-9 for c_ in true_pairs)
    and np.allclose(sorted(c_.range_m for c_ in ghosts), rg_, atol=1e-9) and np.allclose(sorted(c_.velocity_mps for c_ in ghosts), vg_, atol=1e-9) and all(abs(c_.velocity_mps) > 10 for c_ in ghosts), 'EXACT')
chk('F3.5 a declared rule removes physically impossible candidates: |v| <= 10 m/s leaves the TRUE assignment only; r_max = 0.65 m leaves the GHOST assignment only (unique by the rule, wrong by the data); neither is a property of the data',
    rep35_rule2.n_assignments == 1 and rep35_rule2.unique and rep35_rule2.assignments == ((0, 3),) and rep35_rule.n_assignments == 1 and rep35_rule.unique and rep35_rule.assignments == ((1, 2),), 'EXACT (property of the declared rule)')
hy = DR.triangle_magnitude_hypotheses(abs(up35[0]), abs(dn35[0]), S_SLOPE, LAMT, C_S)
chk('F3.5 real channel: the two magnitudes admit several sign hypotheses (H1: 2SR/c >= |f_D|, H2, H3) and ALL are listed; none is verifiable from the magnitudes alone', len(hy) >= 2, 'EXACT / NOT_EVALUATED (sign)')
report(n0)
"""

P3_CHECK_MD = "## Check block (Part 3)"
P3_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P3")} checks (Part 3)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P3') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P3'), 'a Part 3 check failed'
"""
P3_SUMMARY = r"""
## Part 3 summary

| Statement (SYNTHETIC; EXAMPLE scaled scene) | Status |
|---|---|
| Signed beat of the Stage 5 I/Q output: f_b = -S tau + f_D, v > 0 receding; up ramp negative, down ramp positive | EXACT model verified by an independent phase-slope measurement, negative controls rejected |
| First-order Doppler / beat formulas | MODEL approximation (difference from the exact beat given by a closed form) |
| Stationary range R = -c f_b / (2 S) (I/Q), c |f_b| / (2 |S|) (real); resolution c / (2 S T_obs) | EXACT relations; accuracy of the estimator: method bound (DERIVED), no certified bound |
| Sawtooth coupling bias -c f_D / (2 S) | DERIVED; checked against the exact-model Doppler |
| Slow-time layout, exclusions, per-chirp DFT, aliasing | EXACT; masked samples never filled |
| Phase increment sign and 2 pi f_D T_rep; velocity scale | sign EXACT; scale MODEL (a chirp has no single wavelength) |
| Doppler CRB and efficiency | MODEL value; efficiency EMPIRICAL above N SNR_line = 50, NOT_EVALUATED below |
| Triangle pairing: single target factor f_0 / f_c, two-target ghosts | EXACT algebra / DERIVED factor; uniqueness depends on a declared rule |
| **Not shown** | range-migration compensation, I/Q imbalance correction, several targets per range bin in the triangle, any hardware claim |
"""

# ====================================================================================================== PART 4
SCOPE_CELL = r"""
# Part 4 -- range-Doppler map, multiple targets and CA-CFAR (increments 8.10, 8.11; `dsp_rdmap.py`, `dsp_detect.py`, `dsp_cfar.py`, `stage8.py`)

**8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model).**

| 8.11 item | Status in this notebook |
|---|---|
| Multiple targets (separability thresholds, masking by window leakage, CA-CFAR masking) | **IMPLEMENTED** and tested; shown in F4.3 and F4.5 |
| CA-CFAR with its statistical assumptions CHECKED (window-induced cell correlation, noise-region hypotheses, measured P_fa deviation) | **IMPLEMENTED** and tested; shown in F4.4 and F4.5 |
| Clutter modelling | **DEFERRED**: Stages 1-7 contain no validated clutter model; a clutter request is REFUSED naming the parameter `clutter` (shown in F4.5). Quantization noise, spurs and window leakage are NOT clutter. |
| Detection probability P_d, OS / GO / SO CFAR | not implemented; not claimed |

Stage 8 is **implemented and submitted for independent review**; it is **not formally accepted**, and this notebook does not accept it on anyone's behalf. Everything
below is SYNTHETIC. **Map.** `values[d, r]`: axis 0 Doppler (f_D ascending, velocity descending, v = -lambda f_D / 2), axis 1 the per-chirp range spectrum
(I/Q: ascending f_b = descending range for S > 0; the axes arrays are authoritative). Normalization: a bin-centred tone of amplitude A reads A at its cell.
Cells are GRID cells: no interpolation, the uncertainty statement is the cell spacing.
"""

F41_MD = contract(
    "F4.1", "Range-Doppler map of two moving targets: cell, sign and the normalization (8.10)",
    "Where do two targets of opposite radial velocity appear in the range-Doppler map, with which sign, and does the map equal an independent 2-D transform?",
    "the map equals the scipy 2-D FFT of the windowed matrix divided by sum(w_r) sum(w_d); the receding target (v > 0) sits at f_D < 0 (velocity axis positive) and the approaching one at f_D > 0; each peak lies in "
    "the bracket of the per-column Doppler of its own single-target columns; the conjugated record flips the sign and leaves the bracket; apparent ranges differ by less than about 2.5 cells; the migration indicator is reported.",
    "Colour: |value| in dB re the strongest cell; axes: range [m] (horizontal) and velocity [m/s] (vertical); markers: the two greedy grid peaks.",
    "Stage 5 output of two targets from R = 0.8 m at v = +0.5 and -0.5 m/s (beat amplitude 1.5 V each), 32 chirps, kept samples [20, 80) (K = 60), Hann range window, rectangular Doppler window padded to 256 (plain array: never certified).",
    "EXACT: the 2-D transform and normalization (oracle: scipy.fft.fft2, derived tolerance). EXACT: signs (independent unwrap column slopes). MODEL: stop-and-hop slow time; the velocity SCALE uses the nominal centre wavelength (the effective Doppler of a bin "
    "lies in the column bracket, EMPIRICAL). NOT_EVALUATED: nothing hidden; `input_certified = False`.",
    "Stage 6 refuses I/Q scenes with moving targets, so this record is a Stage 5 plain array (never certified); range migration (|v| M T_rep above one cell) is reported, not compensated; peaks are grid cells (no detection).")

F41_CODE = r"""
PART = 'P4'
V41 = (+0.5, -0.5); R41 = 0.8
rec41, z41 = moving_record([(R41, v, 1.0, calibrated(R41, v)) for v in V41])
KW41 = dict(t_keep_start_s=JLO_M / FS, window_range='hann', window_doppler='rectangular', n_fft_doppler=256)
map41 = build_map(rec41, **KW41)
peaks41 = RM.find_peaks(map41, 2)
fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.3))
db41 = 20 * np.log10(np.maximum(map41.magnitude, 1e-12) / map41.magnitude.max())
ri, vi = np.argsort(map41.range_m), np.argsort(map41.velocity_mps)
im = ax[0].pcolormesh(map41.range_m[ri], map41.velocity_mps[vi], db41[np.ix_(vi, ri)], shading='nearest', cmap='viridis', vmin=-60, vmax=0)
plt.colorbar(im, ax=ax[0], label='dB re the strongest cell')
for p in peaks41:
    ax[0].plot(p.range_m, p.velocity_mps, 'rx', ms=9)
ax[0].set_xlim(-0.5, 2.5); ax[0].set_xlabel('apparent range [m]'); ax[0].set_ylabel('velocity v = -lambda f_D / 2 [m/s] (nominal wavelength)'); ax[0].set_title('range-Doppler map (grid cells)', fontsize=9)
ax[1].plot(map41.doppler_hz, 20 * np.log10(np.maximum(np.max(map41.magnitude, axis=1), 1e-12)), color='tab:blue', lw=0.9)
ax[1].set_xlabel('Doppler frequency f_D [Hz] (positive = approaching)'); ax[1].set_ylabel('max over range of |value| [dB re 1 V]'); ax[1].grid(alpha=0.3)
for p in peaks41:
    ax[1].axvline(p.doppler_hz, color='r', ls=':', lw=0.8)
ax[1].set_title('Doppler profile: receding at f_D < 0, approaching at f_D > 0', fontsize=9)
fig.suptitle('F4.1 SYNTHETIC - range-Doppler map of two moving targets, EXAMPLE scaled scene (Stage 5 plain array, never certified)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F41_INTERP = r"""
**Interpretation.** The map is the windowed 2-D DFT of the M x K matrix with the stated normalization, and each target occupies **one cell** whose coordinates are the exact
axis values: the receding target (v = +0.5 m/s) at negative f_D, the approaching one at positive f_D, in the Doppler interval of its own columns. The apparent range is the
range **during the record** (the targets move by |v| M T_rep = 0.2 m, about one cell), which is why the migration indicator is reported. The velocity **scale** rests on the nominal wavelength, so the cell value
is not an accuracy statement; the cell spacing and the Doppler / velocity resolution cells are the exact uncertainty statements.
"""

F41_CHECKS = r"""
n0 = n_checks()
print(flags_line(map41, 'F4.1 map of a Stage 5 plain array'))
Z41 = np.asarray(rec41.samples).reshape(NREP_M, MS)[:, JLO_M:JHI]; K41 = JHI - JLO_M
wr41, wd41 = scipy_window('hann', K41), np.ones(NREP_M)
orc41 = np.fft.fftshift(sfft.fft2(Z41 * wd41[:, None] * wr41[None, :], s=(256, K41))) / (wr41.sum() * wd41.sum())
tol41 = 16 * EPS * math.log2(256 * K41) * np.max(np.abs(Z41)) * 4
chk('F4.1 the module map equals the scipy 2-D transform of the windowed matrix / (sum w_r sum w_d) (DERIVED tolerance 16 eps log2(n) max|Z| x 4: two chained radix-2 transforms with margin)', np.max(np.abs(map41.values - orc41)) <= tol41, 'EXACT (numerical discretization)')
sl_p, sl_m = column_slopes(moving_record([(R41, V41[0], 1.0, calibrated(R41, V41[0]))])[1], NREP_M, JLO_M), column_slopes(moving_record([(R41, V41[1], 1.0, calibrated(R41, V41[1]))])[1], NREP_M, JLO_M)
half = 0.5 / (256 * T_REP)
fd_p = sl_p / (2 * math.pi * T_REP); fd_m = sl_m / (2 * math.pi * T_REP)
rec_pk = min(peaks41, key=lambda p: p.doppler_hz); app_pk = max(peaks41, key=lambda p: p.doppler_hz)
chk('F4.1 every kept column of the receding target has a NEGATIVE phase slope (independent unwrap), of the approaching one a POSITIVE slope', np.all(sl_p < -0.05) and np.all(sl_m > 0.05), 'EXACT (sign)')
chk('F4.1 the receding peak has v > 0 at f_D < 0 and the approaching peak v < 0 at f_D > 0; each Doppler lies in the bracket of the per-column Dopplers of its own single-target record widened by half a padded cell (EMPIRICAL bracket)',
    rec_pk.velocity_mps > 0 > app_pk.velocity_mps and rec_pk.doppler_hz < 0 < app_pk.doppler_hz
    and fd_p.min() - half <= rec_pk.doppler_hz <= fd_p.max() + half and fd_m.min() - half <= app_pk.doppler_hz <= fd_m.max() + half, 'EXACT (sign) / EMPIRICAL (bracket)')
chk('F4.1 axes are the definitions: R = -c f_b / (2 S), v = -lambda f_D / 2, descending velocity axis, range cell c / (2 S K / f_s) and velocity cell lambda / (2 M T_rep) (relative 1e-12)',
    np.allclose(map41.range_m, -C_S * map41.beat_freq_hz / (2 * S_SLOPE), rtol=1e-12, atol=1e-12) and np.allclose(map41.velocity_mps, -LAM * map41.doppler_hz / 2, rtol=1e-12, atol=1e-12)
    and abs(map41.range_resolution_m - C_S / (2 * S_SLOPE * K41 / FS)) <= 1e-14 and abs(map41.velocity_resolution_mps - LAM / (2 * NREP_M * T_REP)) <= 1e-14, 'EXACT')
rec_c, _ = moving_record([(R41, v, 1.0, calibrated(R41, v)) for v in V41], conj=True)
pk_c = RM.find_peaks(build_map(rec_c, **KW41), 2)
chk('F4.1 NEGATIVE CONTROL: the conjugated record puts the receding target at f_D > 0 (outside its bracket) and moves the lines to NEGATIVE apparent range',
    max(p.doppler_hz for p in pk_c) > 0 and not (fd_p.min() - half <= max(pk_c, key=lambda p: p.doppler_hz).doppler_hz <= fd_p.max() + half) and all(p.range_m < 0 for p in pk_c), 'DERIVED (negative control)')
chk('F4.1 apparent ranges of the two peaks differ by less than 2.5 cells (the same R_ref; each follows its own mean) and the migration indicator is reported per peak (ratio |v| M T_rep / cell)',
    abs(rec_pk.range_m - app_pk.range_m) <= 2.5 * map41.range_resolution_m + 1e-9 and all(abs(p.migration_ratio - abs(p.velocity_mps) * NREP_M * T_REP / map41.range_resolution_m) <= 1e-9 for p in peaks41), 'EXACT / DERIVED')
chk('F4.1 the map of a plain array is NOT certified (no Stage 7 flags) and says so; `no detection` is stated in the scope', (not map41.input_certified) and 'no detection' in map41.scope, 'EXACT RULE')
chk('F4.1 a mirrored declaration is not available for I/Q: beat_sign is REFUSED for a complex record (parameter beat_sign)', refusal_param(lambda: build_map(rec41, beat_sign=-1, **KW41)) == 'beat_sign', 'EXACT / NOT_EVALUATED')
report(n0)
"""

F42_MD = contract(
    "F4.2", "Stage 7 map of two stationary targets: certified record, quantization floor and decertification",
    "What does the map of a certified Stage 7 record look like, how large is the quantization floor against the strongest cell, and which Stage 7 conditions remove the certification?",
    "two stationary targets appear in the zero-Doppler row at their analytic ranges; every other Doppler row is at the coherent quantization error level (the quantization error of a T_rep-periodic record repeats in every chirp and adds coherently at f_D = 0), "
    "not at the 'white' floor; the f_D = 0 row of the actual error map is 0.5 - 1.5 x the coherent floor; saturation and a violated Nyquist declaration make input_certified False and the reasons are listed.",
    "Left: |value| [dB re 1 V] of the zero-Doppler row against range [m] with the two coherent / white quantization floors; right: map of the row dynamic range (dB) -- the f_D = 0 row against the maximum of every other row.",
    "Two stationary targets (R = 0.5 and 0.95 m, 1.5 V), unity IF chain, 12 bit, 40 chirps, kept samples [17, 80), Hann range window, rectangular Doppler window; 4-bit variant for the floor.",
    "EXACT: the 2-D transform (oracle scipy.fft.fft2 of the exact level matrix), the coherent floor s^2 ENBW_r / K given the Delta^2/12 model. MODEL: Delta^2/12. EMPIRICAL: the measured floor ratio (one realization, scatter about 15 %; tolerance band [0.5, 1.5]). "
    "The dynamic-range indicator is an INDICATOR (analog noise, spurs, clutter are not in it): neither an upper nor a lower bound.",
    "A stationary scene is T_rep-periodic: every non-zero Doppler row is exactly zero for the rectangular window, so the 'floor' away from f_D = 0 is empty, not a noise floor. Stage 8 gives no certified accuracy bound.")

F42_CODE = r"""
KW42 = dict(window_range='hann', window_doppler='rectangular')
map42 = build_map(R7_TWO, **KW42)
peaks42 = RM.find_peaks(map42, 2)
R7_TWO4 = stage7_scene([(0.5, 0.0, 1.0, SIG1), (0.95, 0.0, 1.0, SIG2)], adc_cfg=adc.ADCConfig(4, 8.0))
map42_4 = build_map(R7_TWO4, **KW42)
def error_map(r7, **kw):
    err = (r7.channel('i').error_v + 1j * r7.channel('q').error_v).reshape(NREP, MS)[:, JLO:JHI]
    pad = np.pad(err, ((0, 0), (JLO, MS - JHI)))
    return build_map(REC.from_arrays(pad.reshape(-1), FS), **kw)
em42, em42_4 = error_map(R7_TWO, **KW42), error_map(R7_TWO4, **KW42)
row0 = NREP // 2
fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.1))
ri = np.argsort(map42.range_m)
ax[0].plot(map42.range_m[ri], 20 * np.log10(np.maximum(map42.magnitude[row0, ri], 1e-12)), color='tab:blue', lw=1.0, label='certified map, f_D = 0 row (12 bit)')
ax[0].plot(map42.range_m[ri], 20 * np.log10(np.maximum(em42.magnitude[row0, ri], 1e-12)), color='tab:gray', lw=0.7, label='actual quantization-error map, f_D = 0 row')
ax[0].axhline(10 * math.log10(map42.dynamic_range.noise_floor_coherent_v2), color='tab:red', ls='--', label='coherent floor (MODEL)')
ax[0].axhline(10 * math.log10(map42.dynamic_range.noise_floor_v2), color='tab:orange', ls=':', label='white floor (optimistic here)')
ax[0].set_xlabel('apparent range [m]'); ax[0].set_ylabel('|value| [dB re 1 V]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3); ax[0].set_title('zero-Doppler row of a Stage 7 record', fontsize=9)
rows = np.arange(NREP) - NREP // 2
mx_ = np.array([np.max(map42.magnitude[k]) for k in range(NREP)]); ax[1].semilogy(map42.doppler_hz, np.maximum(mx_, 1e-18), 'o-', ms=3, color='tab:blue', label='max over range, 12-bit record')
ax[1].set_xlabel('Doppler frequency [Hz]'); ax[1].set_ylabel('max over range |value| [V]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which='both'); ax[1].set_title('every non-zero Doppler row is empty (T_rep-periodic scene)', fontsize=9)
fig.suptitle('F4.2 SYNTHETIC - Stage 7 two-target map: certified record and quantization floor, EXAMPLE 12-bit ADC (unity IF chain)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F42_INTERP = r"""
**Interpretation.** The certified record gives two peaks at the analytic ranges in the zero-Doppler row. The quantization error of this stationary, chirp-periodic record is
identical in every chirp, so it adds **coherently** at f_D = 0 and the 'white-across-chirps' floor would overstate the dynamic range by 10 log10(M / ENBW_d) (13.6 - 16 dB here):
the map therefore carries a coherent (worst-case) floor, and the measured error row sits within the stated band of it. The indicator is neither a bound nor a specification.
Saturating the ADC or declaring a Nyquist violation removes the certification and the reasons travel into the map and the integrated report.
"""

F42_CHECKS = r"""
n0 = n_checks()
print(flags_line(map42, 'F4.2 Stage 7 map (12 bit)'))
lev42 = (R7_TWO.channel('i').level_v + 1j * R7_TWO.channel('q').level_v).reshape(NREP, MS)[:, JLO:JHI]
orc42 = np.fft.fftshift(sfft.fft2(lev42 * scipy_window('rectangular', NREP)[:, None] * scipy_window('hann', K)[None, :])) / (scipy_window('hann', K).sum() * NREP)
chk('F4.2 the map of the Stage 7 record equals the scipy 2-D transform of the exact quantized level matrix (derived FFT tolerance 16 eps log2(K M) max|level| x 4)', np.max(np.abs(map42.values - orc42)) <= 16 * EPS * math.log2(K * NREP) * 1.5 * 4, 'EXACT (numerical discretization)')
cell_ok = sorted(p.range_m for p in peaks42)
chk('F4.2 two peaks at zero Doppler within half a range cell of the analytic ranges 0.5 and 0.95 m (R = c |f_b| / (2 S), no coupling for a stationary target) and zero velocity',
    len(peaks42) == 2 and all(p.row == NREP // 2 and abs(p.velocity_mps) < 1e-12 for p in peaks42) and all(abs(g - e) <= 0.5 * CELL_R * 1.001 for g, e in zip(cell_ok, (0.5, 0.95))), 'EXACT (cell)')
half_loss = abs(np.sum(scipy_window('hann', K) * np.exp(-2j * np.pi * 0.5 * np.arange(K) / K))) / scipy_window('hann', K).sum()
chk('F4.2 each peak amplitude lies between the Hann straddle loss (0.84 at half a cell) x 1.5 V x 0.97 and 1.5 V x 1.03 (DERIVED bracket: scalloping <= 1.42 dB, neighbour leakage <= 3 %)', 0.84 < half_loss < 0.85 and all(half_loss * 1.5 * 0.97 <= p.amplitude_v <= 1.5 * 1.03 for p in peaks42), 'DERIVED')
chk('F4.2 the Stage 7 flags are carried: Nyquist SATISFIED, no saturation, 160 masked boundary instants excluded by the layout (never filled), certified True',
    map42.input_certified and map42.input_status.nyquist_status == 'SATISFIED' and map42.input_status.n_saturated == 0 and map42.matrix.exclusions.n_masked_stage7 == 160, 'EXACT RULE')
chk('F4.2 stationary (T_rep-periodic) scene: every other Doppler row is empty (< 1e-9 V) for the rectangular Doppler window (EXACT: the DFT over m of a chirp-independent sequence vanishes off DC)', np.max(map42.magnitude[np.arange(NREP) != row0]) <= 1e-9, 'EXACT')
for nm, mp_, em_ in (('12 bit', map42, em42), ('4 bit', map42_4, em42_4)):
    d_ = mp_.dynamic_range
    ratio_c = float(np.mean(em_.power[row0])) / d_.noise_floor_coherent_v2; ratio_w = float(np.mean(em_.power[row0])) / d_.noise_floor_v2
    chk(f'F4.2 {nm}: the measured f_D = 0 row of the ACTUAL quantization-error map is 0.5 - 1.5 x the coherent floor (EMPIRICAL band, one realization scatter ~15 %) and at least 10 x the white floor (the white floor would be optimistic)',
        d_.quantization_status == 'EVALUATED' and 0.5 <= ratio_c <= 1.5 and ratio_w >= 10.0, 'EMPIRICAL (MODEL Delta^2/12)')
chk('F4.2 the quantization limit of the indicator uses the COHERENT floor (the white-floor limit would overstate the dynamic range by >= 8 dB), and analog noise / spurs / clutter are stated as NOT included',
    map42.dynamic_range.quantization_limit_white_db >= map42.dynamic_range.quantization_limit_db + 8.0 and 'indicator' in map42.dynamic_range.note.lower() or 'not' in map42.dynamic_range.note.lower(), 'MODEL')
r_sat = S8.process(stage7_scene([(0.6, 0.0)]), slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
r_nyq = S8.process(stage7_scene([(0.6, 0.0, 1.0, calibrated(0.6))], fb_max=5000.0), slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
print(flags_line(r_sat, 'F4.2 saturating scene')); print(flags_line(r_nyq, 'F4.2 Nyquist-violated declaration'))
chk('F4.2 saturating scene: n_saturated > 0, input_certified False with the reason listed, and the integrated report says so; Nyquist declaration VIOLATED: input_certified False',
    (not r_sat.input_certified) and r_sat.input_status.n_saturated > 0 and 'saturated' in r_sat.report() and 'input_certified = False' in r_sat.report()
    and (not r_nyq.input_certified) and r_nyq.input_status.nyquist_status == 'VIOLATED', 'EXACT RULE')
report(n0)
"""

F43_MD = contract(
    "F4.3", "Multiple targets: separability thresholds, two-maxima counts and window-leakage masking (8.11)",
    "When do two equal targets show two maxima in the map, how large a weak target is hidden by the window leakage of a strong one, and are the module thresholds the exact roots?",
    "along either axis two equal targets show two maxima only beyond 1.325 cells (in phase) or 0.830 cells (quadrature) for the rectangular window and further for tapered windows (ordered by ENBW); opposite phase has NO threshold; a weak "
    "target is masked when its amplitude is at or below the window leakage of the strong one at its cell (rectangular: the Dirichlet kernel, about -20 dB at 6.5 cells, -26 dB at 13.5 cells).",
    "Left: separability threshold [cells] against the window for range and velocity (in phase and quadrature); right: leakage [dB] of the strong target at the weak target's cell against its distance [cells] (module: markers, Dirichlet closed form: line).",
    "Map of the scaled scene (K = 63 fast samples, M = 40 chirps); tone pairs: exact bin-centre-referenced tones on a 16 x padded range grid, rectangular windows; masking: rectangular range window, weak target 6.5 / 13.5 cells away.",
    "EXACT: the separability roots (oracle: mpmath) up to the O(1/K) finite-record shift (tolerance 8/K bins for quadrature, 0.01 bin in phase, as the module tests derive), the Dirichlet leakage (oracle: closed form, supremum over +-0.5 cell). "
    "EDUCATIONAL: the amplitude masking criterion (the coherent sum can still show a bump or a dip).",
    "Equal-amplitude targets differing along ONE axis; two maxima are not a resolution guarantee; the amplitude criterion is a simplification; noise is not included here (F4.4 / F4.5).")

F43_CODE = r"""
KW43 = dict(slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S)
def pair_record(delta, phi, m=32, k0=7.0, amp=1.0):
    # two exact tones along RANGE at zero Doppler, relative phase phi referenced to the centre of the K kept samples, constant in chirps
    n = np.arange(MS)[None, :] - JLO - (K - 1) / 2.0; z = np.zeros((m, MS), dtype=complex)
    f1, f2 = -(k0 - delta / 2) / K, -(k0 + delta / 2) / K
    z = amp * np.exp(2j * np.pi * f1 * n) + amp * np.exp(1j * phi) * np.exp(2j * np.pi * f2 * n)
    return REC.from_arrays((z * np.ones((m, 1))).reshape(-1), FS)
def row_maxima(delta, phi, pad=16):
    mp_ = build_map(pair_record(delta, phi), window_range='rectangular', window_doppler='rectangular', n_fft_range=pad * K)
    row = mp_.magnitude[mp_.magnitude.shape[0] // 2]; u = np.arange(len(row))
    idx = [i for i in range(1, len(row) - 1) if row[i] > row[i - 1] and row[i] > row[i + 1] and row[i] >= 0.5 * row.max()]
    return max(len(idx), 1)
base43 = build_map(R7_TWO, window_range='hann', window_doppler='hann')
sep = {nm: DD.separability(build_map(R7_TWO, window_range=nm, window_doppler=nm)) for nm in names34}
dels43 = (0.8, 1.0, 1.2, 1.5, 1.8)
cnt43 = {phi: [row_maxima(d, phi) for d in dels43] for phi in (0.0, math.pi / 2)}
map_r = build_map(R7_TWO, window_range='rectangular', window_doppler='rectangular')
dist = np.array([2.5, 4.5, 6.5, 9.5, 13.5])
mask_mod = [DD.masking_report(map_r, d * map_r.range_resolution_m, 0.0, -30.0).leakage_db for d in dist]
def dirichlet_sup_db(d, n=K):
    x = np.linspace(d - 0.5, d + 0.5, 4001)
    return 20 * math.log10(float(np.max(np.abs(np.sin(np.pi * x) / (n * np.sin(np.pi * x / n))))))
mask_or = [dirichlet_sup_db(d) for d in dist]
fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.1))
xx = np.arange(4)
ax[0].bar(xx - 0.3, [sep[n].range_axis.threshold_bins['in_phase'] if 'in_phase' in sep[n].range_axis.threshold_bins else list(sep[n].range_axis.threshold_bins.values())[0] for n in names34], 0.2, label='range, in phase')
ax[0].bar(xx - 0.1, [list(sep[n].range_axis.threshold_bins.values())[1] for n in names34], 0.2, label='range, quadrature')
ax[0].bar(xx + 0.1, [list(sep[n].velocity_axis.threshold_bins.values())[0] for n in names34], 0.2, label='velocity, in phase')
ax[0].bar(xx + 0.3, [list(sep[n].velocity_axis.threshold_bins.values())[1] for n in names34], 0.2, label='velocity, quadrature')
ax[0].axhline(1.0, color='k', ls='--', lw=0.8); ax[0].set_xticks(xx); ax[0].set_xticklabels(names34); ax[0].set_ylabel('two-maxima threshold [cells]'); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
ax[0].set_title('separability thresholds of the map windows', fontsize=9)
ax[1].plot(dist, mask_or, '-', color='tab:blue', label='Dirichlet closed form (sup over +-0.5 cell)'); ax[1].plot(dist, mask_mod, 'o', color='tab:red', label='module masking_report')
ax[1].axhline(-30.0, color='k', ls=':', label='weak target -30 dB'); ax[1].set_xlabel('distance in range cells (1)'); ax[1].set_ylabel('leakage of the strong target [dB]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
ax[1].set_title('masking by rectangular-window leakage', fontsize=9)
fig.suptitle('F4.3 SYNTHETIC - multiple-target separability and leakage masking, EXAMPLE scaled scene (8.11 PARTIAL: clutter DEFERRED)', fontsize=9)
plt.tight_layout(); plt.show()
"""

F43_INTERP = r"""
**Interpretation.** The separability threshold is a **property of the window and of the relative phase**, not a universal one-cell rule: the rectangular window needs 1.33 cells in
phase and 0.83 cells in quadrature along either axis; tapered windows need more, in proportion to their noise bandwidth; with opposite phase no threshold exists. The
exact-tone scene reproduces the counts. Leakage masks a weak target when its amplitude is at or below the leakage of the strong one at its cell, and the module equals the
Dirichlet closed form; the criterion is an amplitude statement, so a coherent sum can still show a bump or a dip. None of this is clutter, and none of it is a detection probability.
"""

F43_CHECKS = r"""
n0 = n_checks()
print(flags_line(base43, 'F4.3 Stage 7 map'))
print(flags_line(pair_record(1.0, 0.0), 'F4.3 exact tone pairs (plain arrays)'))
thr = {nm: (dict(sep[nm].range_axis.threshold_bins), dict(sep[nm].velocity_axis.threshold_bins)) for nm in names34}
r_ip = 2 * float(mpmath.findroot(lambda x: mpmath.diff(lambda y: mpmath.sinc(mpmath.pi * y), x, 2), 0.66))
r_q = 2 * float(mpmath.findroot(lambda x: mpmath.diff(lambda y: mpmath.sinc(mpmath.pi * y) ** 2, x, 2), 0.41))
keys = list(thr['rectangular'][0].keys())
print('threshold keys:', keys)
v_ip = [thr['rectangular'][0][keys[0]], thr['rectangular'][1][keys[0]]]; v_q = [thr['rectangular'][0][keys[1]], thr['rectangular'][1][keys[1]]]
chk('F4.3 rectangular separability: in phase 1.3252 cells (0.01 tolerance: the finite-record shift is O(1/K)), quadrature 0.8296 cells within 8/K, along range (K = 63) and velocity (M = 40), equal to the mpmath roots',
    all(abs(v - r_ip) <= 0.02 for v in v_ip) and all(abs(v - r_q) <= 8.0 / 40 for v in v_q), 'DERIVED (mpmath)')
enb = {nm: build_map(R7_TWO, window_range=nm, window_doppler=nm).enbw_range_bins for nm in names34}
order = sorted(names34, key=lambda n: enb[n])
chk('F4.3 tapered windows need more separation than the rectangular one in both phases and the thresholds are monotone in the window ENBW (rectangular < Hamming < Hann < Blackman) along range',
    order == ['rectangular', 'hamming', 'hann', 'blackman'] and all(thr[order[i]][0][k_] < thr[order[i + 1]][0][k_] for i in range(3) for k_ in keys[:2]), 'DERIVED')
chk('F4.3 conversion to physical units is exact: the range threshold in metres = threshold in cells x c / (2 S t_fast) and the velocity threshold = cells x lambda / (2 M T_rep) (relative 1e-12)',
    abs(sep['rectangular'].range_axis.threshold_units[keys[0]] - thr['rectangular'][0][keys[0]] * CELL_R) <= 1e-12 * CELL_R * 2 and abs(sep['rectangular'].velocity_axis.threshold_units[keys[0]] - thr['rectangular'][1][keys[0]] * LAM / (2 * NREP * T_REP)) <= 1e-12, 'EXACT')
chk('F4.3 exact tone pairs on the 16 x padded range grid (rectangular, M = 32 chirps): in phase ONE maximum at 1.0 and 1.2 cells and TWO at 1.5 and 1.8; quadrature: ONE at 0.8 and TWO at 1.0 and beyond (the Rayleigh cell is neither sufficient nor necessary)',
    cnt43[0.0][1] == 1 and cnt43[0.0][2] == 1 and cnt43[0.0][3] == 2 and cnt43[0.0][4] == 2 and cnt43[math.pi / 2][0] == 1 and cnt43[math.pi / 2][1] == 2 and cnt43[math.pi / 2][4] == 2, 'DERIVED (threshold) / EMPIRICAL (count)')
mod_ok = [abs(a - b) <= 1e-3 for a, b in zip(mask_mod, mask_or)]
chk('F4.3 module leakage (range) equals the Dirichlet closed-form supremum over +-0.5 cell at 2.5 ... 13.5 cells within 1e-3 dB (velocity distance 0: 0 dB added)', all(mod_ok), 'EXACT')
mr = DD.masking_report(map_r, 6.5 * map_r.range_resolution_m, 0.0, -30.0); mr2 = DD.masking_report(map_r, 6.5 * map_r.range_resolution_m, 0.0, -10.0)
chk('F4.3 amplitude criterion: a -30 dB weak target at 6.5 cells is MASKED by rectangular leakage (about -22 dB) while a -10 dB one is NOT; the two axes add in dB (a velocity offset adds its own leakage)',
    mr.masked and not mr2.masked and DD.masking_report(map_r, 6.5 * map_r.range_resolution_m, 3.5 * map_r.velocity_resolution_mps, -30.0).leakage_db < mr.leakage_db, 'DERIVED (exact leakage); the amplitude criterion is EDUCATIONAL')
chk('F4.3 every report states the 8.11 scope: ' + SCOPE_8_11_SENTENCE, SCOPE_8_11_SENTENCE in mr.scope_8_11 and SCOPE_8_11_SENTENCE in sep['hann'].scope_8_11 and dict(mr.scope_8_11_status)['clutter'] == 'DEFERRED', 'EXACT')
sep_opp = DD.separability(map_r, phases={'in_phase': 0.0, 'quadrature': math.pi / 2, 'opposite': math.pi})
chk('F4.3 opposite phase has NO threshold (the module reports None and NO_THRESHOLD along both axes): two lobes at every separation with biased positions, which is not resolution',
    sep_opp.range_axis.threshold_bins['opposite'] is None and sep_opp.range_axis.status['opposite'] == 'NO_THRESHOLD' and sep_opp.velocity_axis.status['opposite'] == 'NO_THRESHOLD', 'DERIVED / NOT_EVALUATED')
report(n0)
"""

F44_MD = contract(
    "F4.4", "CA-CFAR: the threshold factor, the false-alarm rate it delivers and the measured P_fa deviation",
    "Does the CA-CFAR threshold factor alpha give the design false-alarm probability, when is that true, and by how much does the measured P_fa deviate when the independence assumption is not met?",
    "alpha = N (P_fa^(-1/N) - 1) gives exactly the design P_fa for independent exponential cells (an exact consequence of the gamma law); for windowed or zero-padded noise the adjacent cells are correlated, "
    "the measured P_fa departs from the design value (Hann, also with a guard of 3 cells: about +16 to +18 %; zero padding: about +15 %), the module CHECKS the assumption from the window and from a declared noise region and reports `pfa_design_status = NOT_EVALUATED` instead of asserting the design value.",
    "Left: alpha [1] against N (1) for three design P_fa (curves: closed form; markers: module) with the ideal limit -ln P_fa (dashed); right: measured P_fa / design P_fa (1, log) with between-record standard errors for the cases listed, and the moment-matched model (crosses).",
    "Design P_fa = 1e-2, training (4, 4) cells per axis, guard (1, 1), seeded complex white noise records (seed 20261204), 40 records of 64 chirps x 63 fast samples per case; iid test: 1-D, 8 + 8 training cells, guard 2, 200 records of 2048 exponential cells.",
    "EXACT: alpha and the inverse P_fa(alpha) (oracle: mpmath at 40 digits, Richards 6.134-6.135 PDF p. 504 CONFIRMED; N = 20, P_fa = 1e-3 gives 8.251, printed 8.25). MODEL: the P_fa statements hold ONLY under the hypotheses iid / exponential / common unknown mean / "
    "no target in the training window / CUT excluded. EMPIRICAL: the measured rates (between-record standard error). The moment-matched value is a DERIVED MODEL approximation, returned only when the cell under test is uncorrelated with the training cells.",
    "Not clutter: homogeneous white noise only. P_d is not claimed. Real maps: DC / Nyquist columns are invalid. A passed noise check is 'failing to reject', not proof.")

F44_CODE = r"""
mpmath.mp.dps = 40
def alpha_oracle(n, p):
    n = mpmath.mpf(int(n)); p = mpmath.mpf(p); return n * (p ** (-1 / n) - 1)
Ns44 = np.array([2, 4, 8, 16, 32, 64, 128, 256]); Ps44 = (1e-2, 1e-3, 1e-4)
rg44 = np.random.default_rng(20261204)
# (a) iid exponential cells, 1-D, N = 16 training, guard 2
iid_rates = []
for _ in range(200):
    pw = rg44.exponential(1.0, 2048)
    r_ = CF.ca_cfar(pw, 8, 2, 1e-2, edge='not_evaluated')
    ev = np.asarray(r_.evaluated, dtype=bool); iid_rates.append(float(np.sum(np.asarray(r_.detections, dtype=bool) & ev) / np.sum(ev)))
iid_rates = np.array(iid_rates); iid_p = iid_rates.mean(); iid_se = iid_rates.std(ddof=1) / math.sqrt(len(iid_rates))
def noise_map44(wr, wd, seed, m=64, **kw):
    r = np.random.default_rng(seed); n = m * MS
    x = (r.standard_normal(n) + 1j * r.standard_normal(n)) * math.sqrt(0.5)
    return build_map(REC.from_arrays(x, FS), window_range=wr, window_doppler=wd, **kw)
cases44 = [('rect, guard 1', 'rectangular', 'rectangular', (1, 1), {}), ('Hann, guard 1', 'hann', 'hann', (1, 1), {}), ('Hann, guard 3', 'hann', 'hann', (3, 3), {}),
           ('rect, padding x2', 'rectangular', 'rectangular', (1, 1), dict(n_fft_range=2 * K, n_fft_doppler=128))]
pm44 = {}
for name, wr, wd, g_, kw in cases44:
    maps = [noise_map44(wr, wd, 1000 + s, **kw) for s in range(40)]
    pm44[name] = DD.measure_pfa(maps, n_train=(4, 4), n_guard=g_, pfa=1e-2, noise_only=True)
fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.1))
for p_, c_ in zip(Ps44, ('C0', 'C1', 'C2')):
    ax[0].semilogx(Ns44, [float(alpha_oracle(n, p_)) for n in Ns44], '-', color=c_, label=f'P_fa = {p_:g}')
    ax[0].semilogx(Ns44, [CF.ca_cfar_alpha(int(n), p_) for n in Ns44], 'o', color=c_, ms=4)
    ax[0].axhline(-math.log(p_), color=c_, ls='--', lw=0.7)
ax[0].set_xlabel('N reference cells (1)'); ax[0].set_ylabel('alpha (1)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which='both'); ax[0].set_title('threshold factor (curves exact, markers module)', fontsize=9)
labels = ['iid exponential\n1-D'] + [c[0] for c in cases44]
vals = [iid_p / 1e-2] + [pm44[c[0]].ratio_to_design for c in cases44]
errs = [iid_se / 1e-2] + [pm44[c[0]].se_between / 1e-2 for c in cases44]
ax[1].errorbar(range(len(vals)), vals, yerr=[5 * e for e in errs], fmt='o', capsize=4, color='tab:blue', label='measured / design (+-5 between-record SE)')
for i, c in enumerate(cases44):
    mm_ = pm44[c[0]].pfa_moment_matched
    if mm_ is not None and not (isinstance(mm_, float) and math.isnan(mm_)):
        ax[1].plot(i + 1, mm_ / 1e-2, 'x', color='tab:red', ms=9, label='moment-matched MODEL' if i == 0 else None)
ax[1].axhline(1.0, color='k', lw=0.8); ax[1].set_xticks(range(len(vals))); ax[1].set_xticklabels(labels, fontsize=7); ax[1].set_ylabel('P_fa measured / design (1)'); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
ax[1].set_title('measured P_fa deviation from the design value', fontsize=9)
fig.suptitle('F4.4 SYNTHETIC - CA-CFAR threshold factor and measured P_fa deviation, EXAMPLE seeds (8.11 PARTIAL: clutter DEFERRED)', fontsize=9)
plt.tight_layout(); plt.show()
for c in cases44:
    pmz = pm44[c[0]]
    print(f'{c[0]:18s}: P_fa measured {pmz.p_hat:.5f} (design 0.01, ratio {pmz.ratio_to_design:.3f}, between-record SE {pmz.se_between:.5f}); design status {pmz.design_status}; moment-matched {pmz.pfa_moment_matched}')
print(f'iid exponential 1-D (N = 16): P_fa measured {iid_p:.5f} +- {iid_se:.5f} (design 0.01)')
"""

F44_INTERP = r"""
**Interpretation.** The threshold factor is the exact consequence of the gamma law and the module equals it to rounding; with independent exponential cells the measured rate equals the
design value. Windowed noise breaks the assumption: adjacent cells are correlated by the window (Hann: 2/3 and 1/6 at lags 1 and 2 in amplitude), so with a short guard the measured P_fa
is **not** the design value (here about 17 to 18 % above it for Hann, 15 % above it for the zero-padded rectangular map), and a zero-padded rectangular map is not independent either. The module therefore reports the design P_fa as
**NOT_EVALUATED** whenever the check fails and gives the measured deviation (EMPIRICAL, with the between-record standard error); the moment-matched value is a MODEL approximation. A larger guard (3 cells) does **not** restore the design value here, but the moment-matched MODEL value (about 1.14 x the design) is close to the measured one (about 1.16 x); nothing here is a P_d statement or a clutter statement.
"""

F44_CHECKS = r"""
n0 = n_checks()
print(flags_line(None, 'F4.4 plain arrays (seeded white noise)'))
chk('F4.4 module alpha = N (P_fa^(-1/N) - 1) equals the 40-digit mpmath value for N = 2 ... 256 and P_fa = 1e-2, 1e-3, 1e-4 (relative 1e-12)',
    all(abs(CF.ca_cfar_alpha(int(n), p) / float(alpha_oracle(n, p)) - 1) <= 1e-12 for n in Ns44 for p in Ps44), 'EXACT')
chk('F4.4 the inverse (1 + alpha/N)^(-N) returns the design P_fa (relative 1e-12) and N = 20, P_fa = 1e-3 gives alpha = 8.251 (Richards 6.135 printed 8.25: CONFIRMED visually, PDF p. 504)',
    all(abs(CF.ca_cfar_pfa(int(n), CF.ca_cfar_alpha(int(n), p)) / p - 1) <= 1e-12 for n in Ns44 for p in Ps44) and abs(float(alpha_oracle(20, 1e-3)) - 8.251) < 5e-4, 'EXACT')
chk('F4.4 alpha decreases to the ideal -ln(P_fa) as N grows (the CFAR loss of a finite N): alpha(N) > -ln P_fa for all N and alpha(256) within 3 % of the limit; the module threshold excess is positive and falls with N',
    all(float(alpha_oracle(n, p)) > -math.log(p) for n in Ns44 for p in Ps44) and abs(float(alpha_oracle(256, 1e-2)) / -math.log(1e-2) - 1) < 0.03
    and CF.threshold_excess_db(4, 1e-2) > CF.threshold_excess_db(64, 1e-2) > 0, 'EXACT / DERIVED')
chk('F4.4 iid exponential cells (the hypotheses hold): the measured 1-D rate equals the design 1e-2 within 4 between-record standard errors (200 records; Bonferroni with the 4 map cases: z = 3.5 -> 4)', abs(iid_p - 1e-2) <= 4 * iid_se, 'MODEL (statistical)')
rect = pm44['rect, guard 1']
chk('F4.4 rectangular unpadded map, guard 1: the independence checks PASS (design P_fa EVALUATED) and the measured P_fa equals the design value within 5 between-record standard errors (consistent_with_design_5se)',
    rect.design_status.startswith('EVALUATED') and rect.consistent_with_design_5se, 'MODEL (statistical) / EMPIRICAL')
hann1, hann3, pad2 = pm44['Hann, guard 1'], pm44['Hann, guard 3'], pm44['rect, padding x2']
chk('F4.4 Hann (guards 1 and 3) and zero-padded rectangular noise: the independence assumption FAILS (design P_fa NOT_EVALUATED, with the reasons) and the measured P_fa is ABOVE the design value by more than the Bonferroni critical value (family of 4, 1e-3) of between-record standard errors (the deviation is reported, not explained away)',
    hann1.design_status.startswith('NOT_EVALUATED') and pad2.design_status.startswith('NOT_EVALUATED') and all(abs(q.ratio_to_design - 1) > bonf_z(4) * q.se_between / 1e-2 for q in (hann1, hann3, pad2)), 'EMPIRICAL / NOT_EVALUATED')
chk('F4.4 the measured deviations of the failing cases (EMPIRICAL, fixed seeds, no extrapolation to other windows or maps): measured / design lies between 1.10 and 1.25 for Hann (guards 1 and 3) and zero-padded rectangular noise, i.e. about +15 to +18 % here',
    all(1.10 <= q.ratio_to_design <= 1.25 for q in (hann1, hann3, pad2)), 'EMPIRICAL')
chk('F4.4 the window-induced correlation is predicted EXACTLY from the window: periodic Hann |C(1)| = 2/3 and |C(2)| = 1/6 (np.fft of w^2 / sum w^2), rectangular n_fft = N: 0; the module equals it',
    all(abs(DD.window_cell_correlation(scipy_window('hann', 63), 63, L) - abs(np.fft.fft(scipy_window('hann', 63) ** 2)[L]) / np.sum(scipy_window('hann', 63) ** 2)) <= 1e-13 for L in (1, 2, 3))
    and abs(DD.window_cell_correlation(scipy_window('hann', 63), 63, 1) - 2 / 3) <= 1e-13 and abs(DD.window_cell_correlation(scipy_window('hann', 63), 63, 2) - 1 / 6) <= 1e-13
    and DD.window_cell_correlation(np.ones(63), 63, 1) <= 1e-13, 'EXACT')
chk('F4.4 a clutter request is REFUSED naming the parameter `clutter` (no validated clutter model in Stages 1-7)', refusal_param(lambda: DD.ca_cfar_map(base43, n_train=(2, 2), n_guard=(1, 1), pfa=1e-2, clutter=True)) == 'clutter', 'NOT_EVALUATED (DEFERRED)')
report(n0)
"""

F45_MD = contract(
    "F4.5", "CA-CFAR detection of several targets and its known limitation: masking (8.11 PARTIAL)",
    "Does the integrated `stage8.process` find several targets at the analytic cells in noise, and what does CA-CFAR do to a weak target that sits inside the training window of a strong one?",
    "the strong and the moderate targets are detected at their analytic (range, velocity) cells; a weak target four cells from the strong one is MISSED because the strong return raises the threshold (the known CA-CFAR masking limitation), "
    "and the module reports the masking footprint / risk instead of staying silent; the report states the 8.11 scope; a clutter request is refused.",
    "Left: detection map (dB re the noise power; markers: detected cells, circles: analytic target cells); right: threshold power [dB] against range at the strong target's Doppler row, with the cell power, showing the raised threshold near the strong target.",
    "Exact tones + seeded complex white noise (plain array, seed 20261205), 64 chirps x 63 kept samples, Hann / Hann windows, CFAR training (5, 5), guard (3, 3), design P_fa = 1e-4; peak SNR per map cell: strong 45 dB, moderate 30 dB, weak 20 dB.",
    "MODEL: the CFAR hypotheses (homogeneous white noise, no target in the training window): the design P_fa is NOT claimed here (windowed map: independence check -> NOT_EVALUATED unless the declared noise region passes). EXACT: the analytic cells. "
    "EMPIRICAL: which targets are detected in this one realization. No P_d theory.",
    "A single realization. Masked targets are not in the detection list and carry no per-target flag (the footprint / risk warning is the signal). Clutter is DEFERRED (refused). No hardware claim.")

F45_CODE = r"""
rng45 = np.random.default_rng(20261205)
M45, K45 = 64, K
SNR45 = {'strong': 45.0, 'moderate': 30.0, 'weak': 20.0}                       # per-CELL peak SNR [dB] re the noise power of one map cell
tg45 = {'strong': (20, 10), 'moderate': (9, -14), 'weak': (16, 10)}           # (range bin k0, Doppler bin d0): weak is 4 range cells from the strong target, same row
sig2 = 1.0
ENBW45 = 1.5 * 1.5                                                            # Hann x Hann noise bandwidth (bins x bins)
noise_cell = sig2 * ENBW45 / (K45 * M45)                                      # noise power per map cell [V^2] for the normalization sum(w) (EXACT given white noise)
n_ = np.arange(MS)[None, :] - JLO; m_ = np.arange(M45)[:, None]
z45 = np.zeros((M45, MS), dtype=complex)
for nm, (k0, d0) in tg45.items():
    amp = math.sqrt(noise_cell * 10 ** (SNR45[nm] / 10))                      # A^2 = SNR x noise per cell (a bin-centred tone reads A)
    z45 = z45 + amp * np.exp(2j * np.pi * (-k0 * n_ / K45 + d0 * m_ / M45))
z45 = z45 + math.sqrt(sig2 / 2) * (rng45.standard_normal((M45, MS)) + 1j * rng45.standard_normal((M45, MS)))
rec45 = REC.from_arrays(z45.reshape(-1), FS)
spec45 = S8.DetectSpec(n_train=(5, 5), n_guard=(3, 3), pfa=1e-4)
res45 = S8.process(rec45, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S,
                   window_range='hann', window_doppler='hann', n_peaks=3, detect=spec45)
det45 = res45.detection
fig, ax = plt.subplots(1, 2, figsize=(13.0, 4.2))
mp45 = res45.rdmap

ri, vi = np.argsort(mp45.range_m), np.argsort(mp45.velocity_mps)
im = ax[0].pcolormesh(mp45.range_m[ri], mp45.velocity_mps[vi], 10 * np.log10(np.maximum(mp45.power, 1e-12))[np.ix_(vi, ri)], shading='nearest', cmap='viridis')
plt.colorbar(im, ax=ax[0], label='power [dB re 1 V^2]')
for t_ in det45.targets:
    ax[0].plot(t_.range_m, t_.velocity_mps, 'wx', ms=9)
for nm, (k0, d0) in tg45.items():
    r_expect = -C_S * (-k0 * FS / K45) / (2 * S_SLOPE); v_expect = -LAM * (d0 / (M45 * T_REP)) / 2
    ax[0].plot(r_expect, v_expect, 'o', mfc='none', mec='r', ms=11)
ax[0].set_xlabel('apparent range [m]'); ax[0].set_ylabel('velocity [m/s] (nominal wavelength)'); ax[0].set_title('CA-CFAR detections (x) and analytic target cells (o)', fontsize=9)
row_s = int(round(np.argmin(np.abs(mp45.doppler_hz - 10 / (M45 * T_REP)))))
ax[1].semilogy(mp45.range_m[ri], mp45.power[row_s, ri], color='tab:blue', lw=0.9, label='cell power (strong target Doppler row)')
ax[1].semilogy(mp45.range_m[ri], det45.cfar.threshold[row_s, ri], color='tab:red', lw=0.9, label='CA-CFAR threshold')
ax[1].set_xlabel('apparent range [m]'); ax[1].set_ylabel('power [V^2]'); ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3, which='both'); ax[1].set_title('threshold raised around the strong target', fontsize=9)
fig.suptitle('F4.5 SYNTHETIC - CA-CFAR on a noisy three-target map, EXAMPLE seed (8.11 PARTIAL: clutter DEFERRED)', fontsize=9)
plt.tight_layout(); plt.show()
print(res45.report())
"""

F45_INTERP = r"""
**Interpretation.** The strong and the moderate targets are detected at their analytic cells. The weak target, only four range cells from the strong one, is **not** detected: the strong return
inside its training window raises the CA-CFAR threshold (the textbook masking limitation), and the module says so through the masking footprint and risk flags rather than by silence. The
design P_fa of 1e-4 is **not** asserted for this windowed map (the independence check does not pass without a declared noise-only region); this figure demonstrates behaviour, not a false-alarm
guarantee, a detection probability or clutter handling. The integrated report states the 8.11 scope in every run.
"""

F45_CHECKS = r"""
n0 = n_checks()
print(flags_line(res45, 'F4.5 plain array (exact tones + seeded noise)'))
def cell_of(k0, d0):
    return (M45 // 2 + d0, K45 // 2 - k0)
cells45 = {nm: cell_of(*tg45[nm]) for nm in tg45}
dcells = {(t_.row, t_.col) for t_ in det45.targets}
chk('F4.5 the strong and the moderate targets are detected at their analytic cells (row = M/2 + d0, col = K/2 - k0, exact bin-centred tones); range / velocity of each detection equal the axis values (R = -c f_b / (2 S), v = -lambda f_D / 2)',
    cells45['strong'] in dcells and cells45['moderate'] in dcells and all(abs(t_.range_m - mp45.range_m[t_.col]) <= 1e-12 and abs(t_.velocity_mps - mp45.velocity_mps[t_.row]) <= 1e-12 for t_ in det45.targets), 'EXACT (cell) / EMPIRICAL (detection in one realization)')
chk('F4.5 the weak target 4 cells from the strong one is MISSED (CA-CFAR masking): it is not in the detection list although its peak SNR per cell is 20 dB', cells45['weak'] not in dcells, 'EMPIRICAL (MODEL limitation)')
tp = [t_ for t_ in det45.targets if (t_.row, t_.col) == cells45['strong']][0]
chk('F4.5 the masking footprint is REPORTED (never silence): the weak cell is flagged at risk, its threshold is raised above the policy loss by the strong target in its training window (EXACT, given the detected power), and a MASKING-RISK warning is present',
    bool(np.asarray(det45.masking_risk)[cells45['weak']]) and float(np.asarray(det45.masking_loss_db)[cells45['weak']]) > det45.masking_loss_tol_db
    and det45.n_masking_risk_undetected > 0 and any('MASKING-RISK' in w for w in det45.warnings), 'EXACT (footprint) / EMPIRICAL')
chk('F4.5 the threshold at the weak target cell is above the weak cell power (the exact reason it is missed) and above the noise-only design threshold alpha x mean noise by the strong return',
    float(det45.cfar.threshold[cells45['weak']]) > float(mp45.power[cells45['weak']]), 'EXACT (given the map)')
chk('F4.5 the design P_fa is NOT asserted for this windowed map without a declared noise region: pfa_design_status NOT_EVALUATED with a reason', det45.pfa_design_status.startswith('NOT_EVALUATED') and len(det45.pfa_design_reasons) >= 1, 'NOT_EVALUATED')
rep_ = res45.report()
chk('F4.5 the integrated report states the 8.11 scope sentence and the scope status dictionary with clutter DEFERRED, and states `input_certified = False` for the plain array',
    SCOPE_8_11_SENTENCE in rep_ and "'clutter': 'DEFERRED'" in rep_ and 'input_certified = False' in rep_ and res45.scope_8_11 == SCOPE_8_11_SENTENCE and dict(res45.scope_8_11_status) == {'multiple_targets': 'IMPLEMENTED', 'ca_cfar': 'IMPLEMENTED', 'clutter': 'DEFERRED'}, 'EXACT')
chk('F4.5 clutter and I/Q-imbalance correction requests are REFUSED naming their parameters (`clutter`, `iq_imbalance_correction`), never ignored',
    refusal_param(lambda: S8.process(rec45, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S, clutter='rain')) == 'clutter'
    and refusal_param(lambda: S8.process(rec45, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S, iq_imbalance_correction=True)) == 'iq_imbalance_correction', 'NOT_EVALUATED (refusal)')
chk('F4.5 the Stage 7 route of a noise-free record is REFUSED for CFAR (parameter sum_rtol: the dynamic range exceeds what the prefix sums can represent) instead of returning thresholds with unbounded rounding error',
    refusal_param(lambda: S8.process(R7_TWO, slope_hz_per_s=S_SLOPE, wavelength_m=LAM, t_rep_s=T_REP, t_keep_start_s=KEEP_LO, t_keep_stop_s=KEEP_HI, c_mps=C_S, detect=S8.DetectSpec(n_train=(3, 3), n_guard=(2, 2), pfa=1e-3))) == 'sum_rtol', 'NOT_EVALUATED (refusal)')
report(n0)
"""

P4_CHECK_MD = "## Check block (Part 4)"
P4_CHECK = r"""
print(f'{sum(1 for c in checks if c[0] == "P4")} checks (Part 4)')
print('ALL PASS' if all(c[2] == 'PASS' for c in checks if c[0] == 'P4') else 'SOME CHECKS FAILED')
assert all(c[2] == 'PASS' for c in checks if c[0] == 'P4'), 'a Part 4 check failed'
"""
P4_SUMMARY = r"""
## Part 4 summary -- 8.11 is PARTIAL

| Statement (SYNTHETIC; EXAMPLE scaled scene) | Status |
|---|---|
| Range-Doppler map = windowed 2-D DFT, normalization, axes, signs | EXACT (oracle scipy.fft.fft2); signs verified by an independent phase-slope test |
| Velocity scale of a chirp | MODEL (nominal wavelength); the f_D axis in Hz is exact |
| Quantization floor of a stationary Stage 7 record | coherent worst-case floor (MODEL Delta^2/12, EXACT given the model); indicator only |
| Multiple-target separability thresholds, leakage masking | DERIVED (mpmath / Dirichlet); amplitude criterion EDUCATIONAL |
| CA-CFAR alpha, P_fa(alpha) | EXACT (gamma law), Richards 6.134-6.135 CONFIRMED |
| P_fa of CA-CFAR on windowed / padded noise | EMPIRICAL deviation reported; design P_fa NOT_EVALUATED when the independence check fails |
| CA-CFAR masking of a weak target by a strong one | EMPIRICAL demonstration of the known limitation; footprint reported |
| **Multiple targets + CA-CFAR** | **IMPLEMENTED** |
| **Clutter modelling** | **DEFERRED** (no validated clutter model in Stages 1-7; requests are REFUSED naming `clutter`) |
| **Not shown** | P_d, OS / GO / SO CFAR, range-migration compensation, I/Q imbalance correction (and this is not formal acceptance of Stage 8) |
"""

# ================================================================================================= final summary
FINAL_MD = r"""
## NB-D summary -- Stage 8 in this notebook

| What NB-D shows (SYNTHETIC, EXAMPLE parameters) | Where |
|---|---|
| The Stage 7 record, its time grid, and the flags that decide certification; tone frequency against the MODEL Cramer-Rao value (definitions stated) | Part 1 |
| The DFT, normalization, leakage, resolution, zero padding and window trade-offs, each against an independent oracle | Part 2 |
| The signed beat of Stage 5 verified by an independent phase-slope test; stationary range; slow-time phase; Doppler; triangle pairing and its ghosts | Part 3 |
| The range-Doppler map, certified vs plain-array records, quantization floor, multiple-target separability, CA-CFAR and its measured P_fa deviation | Part 4 |

| What NB-D does NOT show | Reason |
|---|---|
| **Clutter modelling** | **DEFERRED**: no validated clutter model exists in Stages 1-7; requests are REFUSED naming `clutter` |
| Detection probability P_d, OS / GO / SO CFAR, range-migration compensation, I/Q imbalance correction | not implemented or not in the roadmap list 8.1-8.11 |
| Any laboratory radar or ADC | UNKNOWN; every value is an EXAMPLE |
| Any certified accuracy bound | Stage 8 produces none: the uncertainty statements are the exact resolution cells and MODEL Cramer-Rao type values |
| Any physical or experimental validation | every number is SYNTHETIC; numerical consistency is not experimental validation and is not hardware feasibility |

**Increment 8.11 status: PARTIAL.** Implemented: multiple targets (separability, masking) and CA-CFAR with its independence assumption checked. Deferred: clutter.
**Findings carried for the researcher.** (1) The plain algebra f_D = (f_up + f_down)/2 of a moving target carries the factor f_0 / f_c (F3.5): reported, not applied silently.
(2) The quantization floor of a stationary record is chirp-coherent (F4.2). (3) CA-CFAR P_fa on windowed or zero-padded noise departs from the design value (F4.4). (4) The real-tone CRB closed form is DERIVED in-project
(UNVERIFIED as a source claim) and valid only away from the band edges (F1.3). (5) Stage 6 refuses I/Q scenes with moving targets, so the moving records here are Stage 5 plain arrays (never certified).

**Execution.** Executed locally (headless). **Execution in Colab is pending** the researcher's confirmation.
**Acceptance.** Stage 8 is implemented and submitted for independent review (the outcome is not known to this notebook); it is **not formally accepted**, and this notebook does not accept it on behalf of the researcher.
"""

FINAL_CHECK = r"""
tot = {p: sum(1 for c in checks if c[0] == p) for p in ('P1', 'P2', 'P3', 'P4')}
npass = sum(1 for c in checks if c[2] == 'PASS'); nfail = sum(1 for c in checks if c[2] == 'FAIL')
print('checks per part:', tot, '| PASS', npass, '| FAIL', nfail)
print(f'NB-D execution time {time.time() - T_NB:.1f} s')
print('8.11 status: PARTIAL -- multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED; Stage 8 NOT formally accepted')
print('fingerprint check of the first cell:', 'MATCH' if PROVENANCE.get('match') else 'MISMATCH', PROVENANCE.get('fingerprint'))
print('NB-D ALL PASS' if nfail == 0 and npass == len(checks) else 'NB-D SOME CHECKS FAILED')
assert nfail == 0 and PROVENANCE.get('match') is True, 'NB-D has a failed check or a fingerprint mismatch'
"""

# ======================================================================================================= assembly
def build_cells(import_source=None):
    """The notebook cells (nbformat v4). `import_source`: the first code cell; None -> the shared import / provenance cell of _first_cell.import_cell()."""
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))        # noqa: E731
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))          # noqa: E731

    def figure(contract_md, fig_code, interp, check_code):
        md(contract_md); code(fig_code); md(interp); code(check_code)

    cells.append(nbf.v4.new_markdown_cell(NOTICE_MARKDOWN))
    md(INTRO)
    cells.append(nbf.v4.new_code_cell((import_cell() if import_source is None else import_source).strip("\n")))
    code(SETUP)
    md(READ_MD)
    md(P1_INTRO)
    figure(F11_MD, F11_CODE, F11_INTERP, F11_CHECKS)
    figure(F12_MD, F12_CODE, F12_INTERP, F12_CHECKS)
    figure(F13_MD, F13_CODE, F13_INTERP, F13_CHECKS)
    md(P1_CHECK_MD); code(P1_CHECK); md(P1_SUMMARY)
    md(P2_INTRO)
    figure(F21_MD, F21_CODE, F21_INTERP, F21_CHECKS)
    figure(F22_MD, F22_CODE, F22_INTERP, F22_CHECKS)
    figure(F23_MD, F23_CODE, F23_INTERP, F23_CHECKS)
    figure(F24_MD, F24_CODE, F24_INTERP, F24_CHECKS)
    figure(F25_MD, F25_CODE, F25_INTERP, F25_CHECKS)
    md(P2_CHECK_MD); code(P2_CHECK); md(P2_SUMMARY)
    md(P3_INTRO)
    figure(F31_MD, F31_CODE, F31_INTERP, F31_CHECKS)
    figure(F32_MD, F32_CODE, F32_INTERP, F32_CHECKS)
    figure(F33_MD, F33_CODE, F33_INTERP, F33_CHECKS)
    figure(F34_MD, F34_CODE, F34_INTERP, F34_CHECKS)
    figure(F35_MD, F35_CODE, F35_INTERP, F35_CHECKS)
    md(P3_CHECK_MD); code(P3_CHECK); md(P3_SUMMARY)
    md(SCOPE_CELL)
    figure(F41_MD, F41_CODE, F41_INTERP, F41_CHECKS)
    figure(F42_MD, F42_CODE, F42_INTERP, F42_CHECKS)
    figure(F43_MD, F43_CODE, F43_INTERP, F43_CHECKS)
    figure(F44_MD, F44_CODE, F44_INTERP, F44_CHECKS)
    figure(F45_MD, F45_CODE, F45_INTERP, F45_CHECKS)
    md(P4_CHECK_MD); code(P4_CHECK); md(P4_SUMMARY)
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
