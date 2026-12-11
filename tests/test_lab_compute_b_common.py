"""A1b -- shared helpers of the scopes 4-6 compute-layer tests (fmcwsim/lab_compute_b.py): cached chain runs, state builders and the closed forms used as ORACLES (they do not call any
function of lab_compute_b). No test here; SYNTHETIC."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import test_lab_chain_common as T  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

K_B = 1.380649e-23
FOUR_PI = 4.0 * math.pi
EPS = float(np.finfo(float).eps)
C0 = 299792458.0
CW = "ref_cw_iq_single_lab_noif"
CW_REAL_MULTI = "ref_cw_real_multi_lab_noif"
SCALED_SAW = T.SCALED_SAW
SCALED_TRI_MULTI = "ref_triangle_iq_multi_scaled_noif"
SCALED_SAW_REAL = "ref_sawtooth_real_single_scaled_noif"
_RUNS = {}


def run6(state, upto="B6"):
    """A cached explicit ChainRun of `state` up to `upto` (the lab_chain facade)."""
    key = (state.to_json(), upto)
    if key not in _RUNS:
        _RUNS[key] = C.ChainRunner().run(state, upto, explicit=True)
    return _RUNS[key]


def plot(pid, state, results=None, **opts):
    """plot_data of `pid` on the (cached) run of `state` with the given options."""
    return B.plot_data(pid, state, run6(state) if results is None else results, opts or None)


def cw(*items):
    """The CW laboratory preset (0.2 Hz oscillation, I/Q, no IF chain) with `(path, value)` items applied."""
    return T.setp(T.preset(CW), list(items))


def scaled_saw(*items, n_rep=40):
    """The educationally scaled sawtooth preset (c = 1000 m/s) with a SHORT record of `n_rep` whole repetitions."""
    return T.setp(T.short(T.preset(SCALED_SAW), n_rep), list(items))


def scaled_tri_multi(*items, n_rep=30):
    return T.setp(T.short(T.preset(SCALED_TRI_MULTI), n_rep), list(items))


def static(r, gamma=1.0, phase=0.0, rcs=1.0, tid="t1"):
    """Items that make target `tid` a static target at range r with reflection gamma e^{j phase} and reference cross section rcs."""
    p = f"targets[{tid}]."
    return [(p + "motion", "static"), (p + "range_m", r), (p + "reflection_mag", gamma), (p + "reflection_phase_rad", phase), (p + "rcs_m2", rcs)]


def tone_state(k_bins=5, range_m=100.0, *items):
    """CW laboratory scene with ONE constant-velocity target whose Doppler line f_D = -2 v / lambda sits EXACTLY on bin `k_bins` of the 1000-sample, 40 Hz record (bin spacing 0.04 Hz,
    negative frequency for a receding target): a bin-centred tone. The range is large so that the amplitude (~R^-2) changes by <1 % over the 25 s record."""
    lam = C0 / 2.4e9
    f_d = -k_bins * 40.0 / 1000.0
    v = -f_d * lam / 2.0
    return T.setp(T.preset(CW), [("targets[t1].motion", "constant_velocity"), ("targets[t1].range_m", range_m), ("targets[t1].velocity_mps", v), ("targets[t1].reflection_mag", 1.0),
                                  ("targets[t1].reflection_phase_rad", 0.0), ("targets[t1].azimuth_deg", 0.0)] + list(items))


def eirp_w(state):
    """EIRP of the state's transmit chain from an INDEPENDENT construction of the chain (test_lab_chain_common.d_scene): the Stage 2 budget."""
    return float(T.d_scene(state).build_chain().budget().eirp)


def echo_amplitude_closed_form(state, r, gamma=1.0, rcs=1.0):
    """a_b = sqrt(2 Q_b), Q_b = sigma EIRP / (4 pi R^2)^2, sigma = |Gamma|^2 sigma_ref (Richards eqs (2.4)-(2.6)): the radar equation as a closed form."""
    sigma = abs(gamma) ** 2 * rcs
    return math.sqrt(2.0 * sigma * eirp_w(state) / (FOUR_PI * r * r) ** 2)


def incident_amplitude_closed_form(state, r):
    """a_t = sqrt(2 Q_t), Q_t = EIRP / (4 pi R^2)."""
    return math.sqrt(2.0 * eirp_w(state) / (FOUR_PI * r * r))


def trace_of(pd, name):
    return pd.trace(name)
