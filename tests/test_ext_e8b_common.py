"""E8b shared scenes and oracle helpers (no test here). SYNTHETIC EXAMPLE scenes, scaled propagation speed c = 1000 m/s.

SFCW scene (EXAMPLE): f0 = 1 kHz, df = 50 Hz, N = 16 steps, T_step = 40 ms (sweep 0.64 s), c = 1000 m/s:
    unambiguous range c/(2 df) = 10 m, synthetic bandwidth N df = 800 Hz, resolution cell c/(2 N df) = 0.625 m, round trip at 6 m 12 ms.
I/Q scene (EXAMPLE): up-ramp sawtooth f0 = 1 kHz, B = 4 kHz, Tc = 1 s (S = 4 kHz/s), c = 1000 m/s, stationary targets, Stage 5.2 imbalance,
unity IF chain, Stage 7 ideal ADC (12 bit, V_ref = 1/8 V: Delta = 2^-5 / 2^12 ... exact power of two), f_s = 800 Hz, N = 400 (0.5 s).
Every number is SYNTHETIC; nothing here is a hardware statement.
"""
import functools
import math

import numpy as np

from fmcwsim import adc
from fmcwsim import antenna as an
from fmcwsim import dsp_record as R
from fmcwsim import if_cascade as CAS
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
C_S = 1000.0
TXC = tx.TxConfig(gain_db=13.0, phase_rad=0.7, R_load=50.0)
ANT = an.AntennaConfig(20.0, 0.8)
EX_CHAIN = rc.ReceiverChainConfig(50.0, (rc.RxStage.from_db("LNA", 20.0), rc.RxStage.from_db("cable", -3.0),
                                         rc.RxStage("1:4 transformer", 1.0, r_out_ohm=200.0),
                                         rc.RxStage("phase stage", 1.0, insertion_phase_rad=math.pi / 3)))
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
TS = s3.TargetSpec


def cfg5(w, targets, iq=None, model=None, delays=None):
    c4 = s4.Stage4Config(stage3=s3.Stage3Config(w, TXC, ANT, 0.3, tuple(targets), c=C_S, delay_model="exact", phase_model=model),
                         antenna=ANT_SA, chain=EX_CHAIN, noise=None)
    return s5.Stage5Config(c4, MULT, iq, delays or md.DelayConfig(), ml.LeakageConfig())


# ------------------------------------------------------------------------------------------------------------ SFCW scene
SF_F0, SF_DF, SF_N, SF_T = 1000.0, 50.0, 16, 0.04
SF_W = wf.SteppedFrequencyWaveform(SF_F0, SF_DF, SF_N, SF_T)
SF_FS, SF_T0 = 1000.0, 0.0005           # t0 off the dwell boundaries (no sample on a boundary)
SF_NS = 2 * SF_N * 40                   # two sweeps, 40 samples per dwell
SF_SETTLE, SF_RMAX = 0.013, 6.0         # tau_max = 12 ms < 13 ms
SF_ADC = adc.ADCConfig(12, 1.0)         # Delta = 2/4096 V exactly


def sfcw_t(n=SF_NS):
    return SF_T0 + np.arange(n, dtype=float) / SF_FS


def sfcw_stage5(targets, iq=iqm.IQConfig(), model=None, delays=None, t=None, w=SF_W):
    t = sfcw_t() if t is None else t
    return s5.simulate(cfg5(w, targets, iq, model, delays), t)


def sfcw_record(targets, iq=iqm.IQConfig(), model=None, delays=None, n=SF_NS, adc_cfg=SF_ADC):
    """Digitalized SFCW record (ideal ADC pair on the Stage 5 I/Q difference field, or the real channel if iq is None). The Stage 6
    route refuses I/Q + SFCW, so Stage 5 feeds the Stage 7.1 quantizer directly (no IF filter: dwell transients are the mixer's own)."""
    t = sfcw_t(n)
    r = sfcw_stage5(targets, iq, model, delays, t)
    if iq is None:
        return R.from_adc_output(adc.quantize(r.difference_v, adc_cfg), SF_FS, SF_T0)
    z = r.complex_difference_v
    return R.from_adc_output((adc.quantize(z.real, adc_cfg), adc.quantize(z.imag, adc_cfg)), SF_FS, SF_T0)


def xref(rec):
    """The pre-quantization complex samples of a record (TEST-SIDE ground truth reference; never given to the estimator)."""
    if "real" in rec.x_ref_v:
        return rec.x_ref_v["real"] + 0j
    return rec.x_ref_v["i"] + 1j * rec.x_ref_v["q"]


def ideal_steps(rec, settle=SF_SETTLE, tail=0.0, sweep=0, t_step=SF_T, n_steps=SF_N, origin=0.0):
    """Independent re-implementation: z_k = mean of the pre-quantization samples with u in [settle, T - tail) of dwell j = sweep N + k."""
    z = xref(rec)
    t = rec.t_s
    out = np.full(n_steps, complex(np.nan, np.nan))
    for k in range(n_steps):
        j = sweep * n_steps + k
        lo, hi = origin + j * t_step + settle, origin + (j + 1) * t_step - tail
        m = (t >= lo) & (t < hi)
        if np.any(m):
            out[k] = np.mean(z[m])
    return out


def delta_err(adc_cfg=SF_ADC):
    """Largest |mean of quantization errors| of a complex I + jQ sample: hypot(Delta/2, Delta/2) (|e| <= Delta/2 per channel)."""
    return math.hypot(adc_cfg.step_v / 2.0, adc_cfg.step_v / 2.0)


# ----------------------------------------------------------------------------------------------------------- I/Q scene
IQ_CC = wf.ChirpConfig(f0=1000.0, B=4000.0, Tc=1.0, T_idle=0.0, waveform="sawtooth", K_v=1000.0, V0=0.0)
IQ_W = wf.make_waveform(IQ_CC)
IQ_S = 4000.0
IQ_FS, IQ_N, IQ_T0 = 800.0, 400, 0.15
IQ_ADC = adc.ADCConfig(12, 0.125)
IMB = iqm.IQConfig(gain_error=0.04, phase_error_rad=0.07, dc_offset_i_v=0.013, dc_offset_q_v=-0.021)


@functools.lru_cache(maxsize=None)
def iq_record(ranges=(10.0,), iq=IMB, tau_lo=0.0, adc_cfg=IQ_ADC, n=IQ_N, fs=IQ_FS, t0=IQ_T0):
    """Digitalized I/Q record through the Stage 6 / Stage 7 I/Q route (stationary sawtooth, unity IF chain). Lines at -S (tau - tau_lo)."""
    cfg = S6.Stage6Config(chain=CAS.IFChain(),
                          stage5=cfg5(IQ_W, [TS(r) for r in ranges], iq, None, md.DelayConfig(0.0, tau_lo)))
    r7 = S7.simulate(cfg, fs, n, t0, adc_cfg, declared_fb_max_hz=200.0)
    return R.from_stage7(r7)


def line_hz(range_m, tau_lo=0.0):
    return -IQ_S * (2.0 * range_m / C_S - tau_lo)
