"""Shared helpers of the A1c compute-layer tests (fmcwsim/lab_compute_c.py): one ChainRunner whose cache is shared by every test of the process (a state that differs only downstream of
a block reuses the upstream blocks), cached full runs, the preset names of the scenes used, and small independent helpers. No test here; SYNTHETIC."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

SAW = "ref_sawtooth_iq_single_scaled_if"          # scaled sawtooth, I/Q, one oscillating target (2 Hz, 3 cm), Butterworth 2 / 3 kHz chain, 12-bit ADC, route fmcw_displacement
SAWM = "ref_sawtooth_iq_multi_scaled_if"          # the same with three targets (oscillating, static, constant velocity)
SAWR = "ref_sawtooth_real_single_scaled_if"       # a REAL channel
TRI = "ref_triangle_iq_single_scaled_if"
CWI = "ref_cw_iq_single_lab_if"                   # lab-class CW, I/Q, the researcher's 0.2 Hz oscillation (3 mm), route cw_displacement
CWR = "ref_cw_real_single_lab_if"                 # lab-class CW, real, route cw_sidebands
SFI = "ref_sfcw_iq_single_scaled_if"              # scaled SFCW, I/Q, route sfcw_displacement
LAB = "ref_sawtooth_iq_single_lab_if"             # lab-class sawtooth (50 000 samples): the researcher's 0.2 Hz case through the full chain (one heavy case)
LAB_NOIF = "ref_sawtooth_iq_single_lab_noif"

_RUNNER = C.ChainRunner()
_RUNS = {}


def preset(name, *fields):
    """A preset state with extra (path, value) fields set."""
    st = L.preset_state(name)
    return L.set_fields(st, list(fields)) if fields else st


def with_route(name, route, *fields):
    items = [("dsp.route", route)]
    if route == "stft_ridge":
        items += [("dsp.stft_segment_length", 512), ("dsp.stft_hop", 256)]                 # defaults first: an explicit field of the caller wins
    return preset(name, *(items + list(fields)))


def run_state(state, explicit=True):
    """A cached ChainRun up to B9 of a state (the process-wide runner cache reuses the unchanged upstream blocks)."""
    key = (state.to_json(), bool(explicit))
    if key not in _RUNS:
        _RUNS[key] = _RUNNER.run(state, "B9", explicit=explicit)
    return _RUNS[key]


def scene(name, *fields):
    """(state, run) of a preset with extra fields."""
    st = preset(name, *fields)
    return st, run_state(st)


def route_scene(name, route, *fields):
    st = with_route(name, route, *fields)
    return st, run_state(st)


def same(a, b):
    """Bitwise equality of two arrays (NaN equal NaN)."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def peak_near(freq, amp, f0, half_width):
    """Frequency of the largest amplitude inside [f0 - half_width, f0 + half_width]."""
    m = (freq >= f0 - half_width) & (freq <= f0 + half_width)
    k = int(np.argmax(np.where(m, amp, -np.inf)))
    return float(freq[k])
