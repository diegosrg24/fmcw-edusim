"""PB3 -- the SCALED SFCW scene (c = 1000 m/s, f0 = 1 kHz, df = 500 Hz, N = 8, T_step = 2 ms: cell 0.125 m, unambiguous range 1 m, sweep 16 ms) where the intra-sweep motion of a
2 Hz oscillation is large enough to be measured (no test here). SYNTHETIC EXAMPLE. Four samples per dwell (f_s = 2 kHz, u = 0.25, 0.75, 1.25, 1.75 ms); the settled window starts at
1.0 ms >= 2 R_max / c (R_max = 0.5 m), so the samples at 1.25 and 1.75 ms are used: their mean u = 1.5 ms is the window centre.
"""
import functools

import numpy as np

import test_ext_b3_common as K
from fmcwsim import adc
from fmcwsim import dsp_sfcw as SF
from fmcwsim import dsp_sfcw_motion as SM
from fmcwsim import ext_chain as ec
from fmcwsim import waveform as wf

C = 1000.0
F0, DF, N_STEPS, T_STEP = 1000.0, 500.0, 8, 2.0e-3
R0, X_R, F_M, PHI = 0.4, 0.03, 2.0, 0.9
FS = 2000.0
T0 = T_STEP / 8.0
W = wf.example_sfcw_scaled(T_STEP)


def plan(conv="coherent"):
    return SF.SfcwPlan.from_waveform(W, phase_convention=conv, settle_s=1.0e-3, max_range_m=0.5, c_mps=C, min_samples_per_dwell=1)


@functools.lru_cache(maxsize=None)
def scaled_run(r0=R0, x_r=X_R, f_m=F_M, n_sweeps=175, bits=14):
    spec = K.osc_spec(r0, x_r, f_m, PHI, refl=1.0)
    cfg = K.sfcw_scene([spec], W, "coherent", scaled=True)
    sc = ec.Scenario(cfg, FS, n_sweeps * N_STEPS * 4, T0, "b3_scaled", None, None, ec.ADCSpec(adc.ADCConfig(bits, 1.0)), (), masked_policy="refuse")
    return ec.run(sc, with_truth=False)


def scaled_result(f_m=F_M, x_r=X_R, r0=R0, n_sweeps=175, time_correction=True, centroid="measured_taper", n_fft=64, **kw):
    run = scaled_run(r0, x_r, f_m, n_sweeps)
    res = SM.displacement_from_sfcw(run.record, plan(), window="hann", n_fft=n_fft, dc="none", time_correction=time_correction, centroid=centroid, **kw)
    return run, res
