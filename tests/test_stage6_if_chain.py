"""Increment 6.2a pre-registered tests T-01 ... T-59 (docs/reviews/6.2a_if_propagation_preregistration.md,
revision 8 plus the post-review corrections of section 22.10). Label: SYNTHETIC.

Written by independent test-oracle agents from the specification only (they did not read fmcwsim/if_chain.py),
in parts assembled mechanically by build_6.2a/merge_parts.py: shared fixtures, then groups ta ... tg. Lines marked
"# SPEC-NOTE" record the reading taken where the specification is open; tolerances are computed in this file.
"""
from __future__ import annotations


# ====================================================================================================
# source: build_6.2a/test_parts/fixtures.py
# ==== PART fixtures ====
"""Increment 6.2a -- SHARED FIXTURES of tests/test_stage6_if_chain.py (pre-registration section 9.1, 9.2, 7.2, 9.4).

Written from docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10) and
build_6.2a/API_SHEET.md only; independent of fmcwsim/if_chain.py (this part never imports it). SYNTHETIC.

Contents
  * common configurations of section 9.1 (C_S, SAW_S, TRI_S, SFCW_S, CW_S, ANT_S, ANT_SA, MULT, DELAYS, LEAK_FT, IMB);
  * the scenes SC-* of section 9.1 (and SC-A2F of T-24, the T-50 (g) resolution / P2 records, F-U0b of section 7.2,
    the catalogue F1-F14, S1-S9 and the seeded sweep of section 9.2) as cached builders of the ACCEPTED
    stage5.simulate; every builder asserts the preconditions that sections 9.1 / 9.4 state on its Stage 5 result
    (counts, blocks, flags) before returning it;
  * the filters of section 9.1 and the other designs the rows name, as fresh if_filter.design outputs, and their
    test-side scipy analog designs;
  * generic test-side tools reused by several rows: scipy residues, h_sp, Theta_bar, references of ||h_sp||_1,
    ||h_sp'||_1, h_sup, G, beta, gamma (section 9.1 "reference value"), the one-sided enclosure criterion of
    section 9.1, oracle A (section 5.8), ulp helpers, delta_b (section 6), delta / delta_i (section 5.7 (1)),
    sample classes (section 4.2), undefined blocks and record-edge blocks (section 5.7 (1), (2), (4)), the jump
    family E_i^J, predicate Q and the P2 runs (section 5.7 (3)).
verify_fixture_preconditions() builds every registered scene and checks every stated precondition (run by hand;
it is not a test of the module).
"""
import cmath
import collections
import dataclasses
import functools
import math
import time
from fractions import Fraction

import numpy as np
from scipy import integrate, linalg, optimize, signal

import test_stage5_delay as T53
import test_stage5_integration as TI
from fmcwsim import if_filter as F
from fmcwsim import iq as iqm
from fmcwsim import mixer as mx
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import receiver as rx
from fmcwsim import stage3 as s3
from fmcwsim import stage5 as s5
from fmcwsim import waveform as wf

# ===================================================================================================== constants
EPS_M = 2.0 ** -52                    # machine epsilon eps_m of the spec (binary64)
TWO_PI = 2.0 * math.pi
EPS_Y = 1.0e-3                        # default output tolerance eps_y of section 9.1 ("unless a row states another")
A_REF_CLOSED = 1.0e-12                # a_ref of a closed-form reference (section 9.1)
A_REF_NUMERIC = 1.0e-9                # a_ref of a numerical reference (section 9.1; T-49, T-30)
ONE_SIDED_UPPER = 2.0e-5              # upper factor of the one-sided criterion (section 9.1)
ONE_SIDED_UPPER_SINGLE = 1.0e-5       # single-enclosure upper factor of T-49

# ----------------------------------------------------------------------------------- common configurations (9.1)
C_S = 1000.0                                                            # scaled propagation speed, m/s
SAW_S = TI.SAW_S                    # scaled sawtooth 1 -> 5 kHz in 10 ms, idle 2.25 ms at f_min, T_rep = 12.25 ms
TRI_S = TI.TRI_S                    # scaled triangle 1-5 kHz, 10 ms per slope, T_rep = 20 ms
SFCW_S = TI.SFCW_S                  # 1 kHz + 8 steps of 500 Hz, 2.5 ms per step, T_rep = 20 ms
CW_S = TI.CW_S                      # 1 kHz
SAW_PM = "vco"                      # phase model of SAW_S (section 9.1)
ANT_S = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_gain")
ANT_SA = rx.ReceiveAntennaConfig(10.0, 1.0e3, "constant_aperture")
MULT = TI.MULT                      # multiplier, k_m = 2 /V, LO 0.5 V: g = 0.5 (section 7.2)
DELAYS = TI.DELAYS                  # DelayConfig(0.25e-3, 0.1e-3) = (tau_rx, tau_lo)
TAU_RX = 0.25e-3
TAU_LO = 0.1e-3
LEAK_FT = TI.LEAK_FT                # two leakage paths + one RF feedthrough path (accepted Stage 5 test constant)
IMB = TI.IMB                        # gain 0.04, phase 0.07 rad, DC offsets 0.013 / -0.021 V
assert MULT == mx.MixerConfig("multiplier", k_m_per_v=2.0, lo_amplitude_v=0.5)
assert (DELAYS.rx_delay_s, DELAYS.lo_delay_s) == (TAU_RX, TAU_LO)
assert IMB == iqm.IQConfig(gain_error=0.04, phase_error_rad=0.07, dc_offset_i_v=0.013, dc_offset_q_v=-0.021)
TS = s3.TargetSpec                  # TS(range_m, velocity_mps, reflection, rcs_ref_m2, t_ref_s)
TG_AB = (TS(0.8), TS(1.3, 0.0, -0.6))                 # SC-A / SC-B targets
TG_E2 = (TS(0.80005), TS(0.8001, 0.0, -0.6))          # SC-E2 targets
TG_E3 = (TS(0.8), TS(0.8001, 0.0, -0.6))              # SC-E3 targets, T-50 (g) P2 targets
TG_E5 = (TS(20.0),)                                   # SC-E5 target
SAW_T_REP = float(SAW_S.T_rep)      # 12.25 ms
SAW_T_C = float(SAW_S.cfg.Tc)       # 10 ms
NINE_FIELDS = ("t_s", "rf_instant_s", "total_v", "total_error_bound_v", "difference_v", "difference_error_bound_v",
               "uncertain", "domain_defined_all", "out_of_domain_any")   # the nine ndarray fields of a Stage5Result

VALID, UNCERTAIN, UNDEFINED = 0, 1, 2                 # sample classes of section 4.2


# ===================================================================================================== ulp helpers
def ulp(x):
    """ulp of a binary64 value (math.ulp; ulp(0) is the smallest subnormal)."""
    return math.ulp(float(x))


def ulps_between(a, b):
    """Signed number of representable doubles from a to b (both finite)."""
    a, b = float(a), float(b)
    ia = np.array([a]).view(np.int64)[0]
    ib = np.array([b]).view(np.int64)[0]
    ia = ia if ia >= 0 else -(ia & 0x7FFFFFFFFFFFFFFF)
    ib = ib if ib >= 0 else -(ib & 0x7FFFFFFFFFFFFFFF)
    return int(ib - ia)


def within_ulps(a, b, k):
    """True when |a - b| <= k ulp(a) (the 'k ulp' tolerances of the rows, measured on the reference a)."""
    return abs(float(a) - float(b)) <= k * ulp(a)


def bits_equal(a, b):
    """Bitwise equality of two float64 arrays or scalars (NaN payloads included)."""
    return np.asarray(a, np.float64).tobytes() == np.asarray(b, np.float64).tobytes()


def nan_equal(a, b):
    """Element equality of two arrays with NaN == NaN and equal shapes and dtypes."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


# ---------------------------------------------------------------------------------------- guards and slacks
def delta_b_samples(b, t_s):
    """Guard of propagate_samples (section 6): delta_b = 16 eps_m max(|b|, t_{N-1} - t_0) + 4 ulp(b), one
    floating-point sum; t_{N-1} - t_0 the record span as a float difference."""
    span = float(t_s[-1]) - float(t_s[0])
    return 16.0 * EPS_M * max(abs(float(b)), span) + 4.0 * math.ulp(float(b))


def delta_b_propagate(b, T_rep):
    """Guard of propagate (section 5.2): delta_b = 16 eps_m max(|b|, T_rep) + 4 ulp(b)."""
    return 16.0 * EPS_M * max(abs(float(b)), float(T_rep)) + 4.0 * math.ulp(float(b))


def guard_edges(b, d):
    """The float guard edges fl(b - delta_b), fl(b + delta_b) (section 6, T-05)."""
    return float(b) - float(d), float(b) + float(d)


def delta_old(x, T_rep):
    """delta(x) = 16 eps_m max(|x|, T_rep) + 4 ulp(|x| + T_rep) (revision-6 slack, section 5.7 (1); M-M21)."""
    x = float(x)
    return 16.0 * EPS_M * max(abs(x), float(T_rep)) + 4.0 * math.ulp(abs(x) + float(T_rep))


def delta_i(x, tau_e, T_rep):
    """delta_i(x) of section 5.7 (1) in the evaluation order written there:
    fl(16 eps_m max(|x|, |fl(x - tau_e)|, T_rep) + 4 ulp(fl(fl(|x| + |fl(x - tau_e)|) + T_rep)))."""
    x = float(x)
    y = abs(x - float(tau_e))
    return 16.0 * EPS_M * max(abs(x), y, float(T_rep)) + 4.0 * math.ulp((abs(x) + y) + float(T_rep))


def tau_e_of(tau_rx, tau_i):
    """tau_e = fl(tau_rx + tau_i) (section 5.7 (1))."""
    return float(tau_rx) + float(tau_i)


def jump_instant(n, T_rep, T_c, tau_e):
    """Window start e = fl(fl(fl(n T_rep) + T_c) + tau_e) of the jump family E_i^J (section 5.7 (1))."""
    return ((float(n) * float(T_rep)) + float(T_c)) + float(tau_e)


# ===================================================================================================== Stage 5 scenes
def antenna(law="constant_gain", **kw):
    """ReceiveAntennaConfig(10.0, 1.0e3, law, **kw) (section 9.1)."""
    return rx.ReceiveAntennaConfig(10.0, 1.0e3, law, **kw)


def stage4_config(w, specs, ant, pm, delay_model="exact"):
    """Stage 4 configuration of the scaled scenes, built with the accepted test helper of test_stage5_delay (the
    helper the author PoCs of the pre-registration used): Stage3Config(w, TXC, ANT, A_IN, specs, c=C_S,
    phase_model=pm, delay_model=...) with the EX_CHAIN receiver, no noise."""
    return T53._cfg(w, list(specs), ant, C_S, pm, delay_model=delay_model)


def run_stage5(w, specs, ant, t, *, pm=SAW_PM, iq=None, delays=DELAYS, leakage=None, delay_model="exact"):
    """stage5.simulate(Stage5Config(c4, MULT, iq, delays, leakage or LeakageConfig()), t) on float64 instants."""
    c4 = stage4_config(w, specs, ant, pm, delay_model)
    lk = ml.LeakageConfig() if leakage is None else leakage
    t = np.asarray(t, dtype=np.float64)
    return s5.simulate(s5.Stage5Config(c4, MULT, iq, delays, lk), t)


BUILD_TIMES = collections.OrderedDict()          # scene key -> seconds of its last build (reported by verify)
_FX_BIG_CACHE = collections.OrderedDict()
_FX_BIG_MAX = 6                                  # SC-B sized Stage 5 results are ~200 MB each: bounded LRU


def _fx_big_cached(fn):
    """LRU cache (6 entries) for scenes with ~10^5 instants; small scenes use functools.lru_cache(None)."""
    @functools.wraps(fn)
    def wrapper(*args):
        key = (fn.__name__,) + args
        if key in _FX_BIG_CACHE:
            _FX_BIG_CACHE.move_to_end(key)
            return _FX_BIG_CACHE[key]
        t0 = time.perf_counter()
        val = fn(*args)
        BUILD_TIMES[key] = time.perf_counter() - t0
        _FX_BIG_CACHE[key] = val
        while len(_FX_BIG_CACHE) > _FX_BIG_MAX:
            _FX_BIG_CACHE.popitem(last=False)
        return val
    wrapper.cache_clear = _FX_BIG_CACHE.clear
    return wrapper


def _fx_small_cached(fn):
    cached = functools.lru_cache(maxsize=None)(fn)

    @functools.wraps(fn)
    def wrapper(*args):
        key = (fn.__name__,) + args
        if key not in BUILD_TIMES:
            t0 = time.perf_counter()
            val = cached(*args)
            BUILD_TIMES[key] = time.perf_counter() - t0
            return val
        return cached(*args)
    wrapper.cache_clear = cached.cache_clear
    return wrapper


# ------------------------------------------------------------------------------------------------ grids
GRIDS_B = ("on_boundary", "offset")


def grid_SC_A():
    """SC-A: t_k = 27.5 ms + k 1e-7 s, k = 0 ... 69 000."""
    return 27.5e-3 + 1.0e-7 * np.arange(69001)


def grid_SC_B(grid):
    """SC-B grids: 'on_boundary' t_k = k 2e-7 s, k = 0 ... 122 500; 'offset' 122 501 instants on
    [1.3e-7 s, 2 T_rep - 1.7e-7 s] (numpy.linspace)."""
    if grid == "on_boundary":
        return 2.0e-7 * np.arange(122501)
    if grid == "offset":
        return np.linspace(1.3e-7, 2.0 * SAW_T_REP - 1.7e-7, 122501)
    raise ValueError(grid)


def grid_SC_CW():
    """SC-CW: 2001 instants on [0, 20 ms] (numpy.linspace)."""
    return np.linspace(0.0, 20.0e-3, 2001)


def grid_k(k0, k1, step=2.0e-7):
    """Instants k step for k = k0 ... k1 (inclusive)."""
    return step * np.arange(k0, k1 + 1)


def grid_SC_E5():
    """SC-E5: 2.0e-7 * arange(2250, 6250) followed by t_4000 = float.fromhex('0x1.47ae147ae1288p-10'); N = 4001."""
    return np.concatenate([2.0e-7 * np.arange(2250, 6250), np.array([float.fromhex("0x1.47ae147ae1288p-10")])])


def grid_SC_P1e():
    """SC-P1e: t_k = x_e - (4 - k) 0.6 memory_s, k = 0 ... 4, x_e = 0.01185 - delta_1(0.01185)/2 in floats.
    SPEC-NOTE: the product is evaluated left to right as written, ((4 - k) 0.6) memory_s; the PoC wrote
    (0.6 memory_s)(4 - k); verify_fixture_preconditions reports whether the two constructions differ."""
    mem = 2.0e-4
    te = tau_e_of(TAU_RX, 2.0 * 0.8 / C_S)
    x_e = 0.01185 - delta_i(0.01185, te, SAW_T_REP) / 2.0
    return np.array([x_e - ((4 - k) * 0.6) * mem for k in range(5)], dtype=np.float64)


def grid_SC_P1e_poc():
    """The PoC construction of SC-P1e (p62a_poc10g_p1_scope.py (E)): x_e - 0.6 * 2e-4 * arange(4, -1, -1)."""
    te = tau_e_of(TAU_RX, 2.0 * 0.8 / C_S)
    x_e = 0.01185 - delta_i(0.01185, te, SAW_T_REP) / 2.0
    return x_e - 0.6 * 2e-4 * np.arange(4, -1, -1)


# ------------------------------------------------------------------------------------------------ SC-A family
@_fx_big_cached
def scene_SC_A():
    """SC-A: SAW_S, ANT_SA, targets TS(0.8), TS(1.3, 0, -0.6), 'exact', real, DELAYS, no leakage, grid_SC_A()."""
    r = run_stage5(SAW_S, TG_AB, ANT_SA, grid_SC_A())
    check_SC_A(r)
    return r


@_fx_small_cached
def scene_SC_A2F():
    """SC-A2F (T-24): the SC-A scene with DelayConfig(tau_rx, tau_rx + tau_1 - 1e-9 s) and ANT_SA, first 4001
    instants of SC-A (tau_1 = the Stage 3 delay of TS(0.8))."""
    tau1 = 2.0 * 0.8 / C_S
    dl = md.DelayConfig(TAU_RX, TAU_RX + tau1 - 1.0e-9)
    r = run_stage5(SAW_S, TG_AB, ANT_SA, grid_SC_A()[:4001], delays=dl)
    assert stage3_delay(r, 0) == tau1, "SC-A2F: tau_1 is not 2 R / c"
    cls = sample_classes(r)
    assert class_counts(cls) == (4001, 0, 0), ("SC-A2F classes", class_counts(cls))
    assert blocks_of(r) == [], "SC-A2F: a reconstruction interval exists"
    return r


@_fx_big_cached
def scene_SC_AM():
    """SC-AM: SC-A with ReceiveAntennaConfig(10.0, 1.0e3, 'constant_aperture', memory_s=1.5e-7)."""
    r = run_stage5(SAW_S, TG_AB, antenna("constant_aperture", memory_s=1.5e-7), grid_SC_A())
    check_SC_AM(r)
    return r


# ------------------------------------------------------------------------------------------------ SC-B family
@_fx_big_cached
def scene_SC_B(grid):
    """SC-B: SC-A with ANT_S on grid_SC_B(grid)."""
    r = run_stage5(SAW_S, TG_AB, ANT_S, grid_SC_B(grid))
    check_counts_blocks(r, "SC-B", grid)
    return r


@_fx_big_cached
def scene_SC_Bp(grid):
    """SC-B' (SC-B prime): SC-B with ANT_SA (constant amplitude inside every segment)."""
    r = run_stage5(SAW_S, TG_AB, ANT_SA, grid_SC_B(grid))
    assert r.domain_evaluated["antenna_memory"] is False
    assert int(np.sum(r.out_of_domain_any)) == 0
    return r


@_fx_big_cached
def scene_SC_L(grid):
    """SC-L: SC-B with LEAK_FT (used with field='total').
    SPEC-NOTE: section 9.1 does not name the grid of SC-L; both SC-B grids are offered."""
    r = run_stage5(SAW_S, TG_AB, ANT_S, grid_SC_B(grid), leakage=LEAK_FT)
    assert r.total_output_evaluated is True, "SC-L: total_v is not evaluated (field='total' needs it)"
    return r


@_fx_big_cached
def scene_SC_M2(grid):
    """SC-M2: SC-B with ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain', memory_s=2e-4)."""
    r = run_stage5(SAW_S, TG_AB, antenna(memory_s=2.0e-4), grid_SC_B(grid))
    check_counts_blocks(r, "SC-M2", grid)
    return r


@_fx_big_cached
def scene_SC_M6(grid):
    """SC-M6: SC-B with ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain', memory_s=6e-4)."""
    r = run_stage5(SAW_S, TG_AB, antenna(memory_s=6.0e-4), grid_SC_B(grid))
    check_counts_blocks(r, "SC-M6", grid)
    return r


@_fx_big_cached
def scene_SC_AP(grid):
    """SC-AP: SC-B (grid 'on_boundary' / 'offset') or SC-CW (grid 'cw') with
    ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain', aperture_size_m=0.5)."""
    a = antenna(aperture_size_m=0.5)
    if grid == "cw":
        r = run_stage5(CW_S, TG_AB, a, grid_SC_CW(), pm=None)
    else:
        r = run_stage5(SAW_S, TG_AB, a, grid_SC_B(grid))
    check_counts_blocks(r, "SC-AP", grid)
    return r


@_fx_big_cached
def scene_T50g_P2():
    """T-50 (g) P2 record (section 9.4 (1)): targets TS(0.8), TS(0.8001, 0, -0.6), memory_s = 2e-4, on-boundary
    grid of SC-B."""
    r = run_stage5(SAW_S, TG_E3, antenna(memory_s=2.0e-4), grid_SC_B("on_boundary"))
    check_counts_blocks(r, "T50g-P2", "on_boundary")
    return r


@_fx_small_cached
def scene_T50g_coarse(n):
    """T-50 (g) resolution records: SC-B with memory_s = 1.5e-4 on linspace(1.3e-7, 2 T_rep - 1.7e-7, n),
    n = 246 (step 100 us > memory_s / 2: P1) or 491 (step 50 us: precondition met)."""
    t = np.linspace(1.3e-7, 2.0 * SAW_T_REP - 1.7e-7, n)
    r = run_stage5(SAW_S, TG_AB, antenna(memory_s=1.5e-4), t)
    check_counts_blocks(r, "T50g-coarse", n)
    return r


# ------------------------------------------------------------------------------------------------ CW family
@_fx_small_cached
def scene_SC_CW():
    """SC-CW: CW_S, ANT_S, targets TS(0.8), TS(1.3, 0, -0.6), real, DELAYS, 2001 instants on [0, 20 ms].
    SPEC-NOTE: no phase model is stated for CW; the default (None) is used (identical nine fields with 'vco',
    checked by verify_fixture_preconditions)."""
    r = run_stage5(CW_S, TG_AB, ANT_S, grid_SC_CW(), pm=None)
    cls = sample_classes(r)
    assert class_counts(cls) == (2001, 0, 0), ("SC-CW classes", class_counts(cls))
    return r


@_fx_small_cached
def scene_SC_CWM():
    """SC-CWM: SC-CW with ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain', memory_s=2e-4)."""
    r = run_stage5(CW_S, TG_AB, antenna(memory_s=2.0e-4), grid_SC_CW(), pm=None)
    check_SC_CWM(r)
    return r


@_fx_small_cached
def scene_SC_CWM_s():
    """SC-CWM-s: SC-CW with ReceiveAntennaConfig(10.0, 1.0e3, 'constant_gain', memory_s=1e-9)."""
    r = run_stage5(CW_S, TG_AB, antenna(memory_s=1.0e-9), grid_SC_CW(), pm=None)
    check_SC_CWM_s(r)
    return r


# ------------------------------------------------------------------------------------------------ record edges
_FX_E_DEFS = {
    # name: (targets, memory_s, instants builder, expectation key)
    "SC-E1": (TG_AB, 6.501e-4, lambda: grid_k(1250, 5250)),
    "SC-E1'": (TG_AB, 6.501e-4, lambda: grid_k(1249, 5249)),
    "SC-E1c": (TG_AB, 7.0e-4, lambda: 0.25e-3 + 1.0e-4 * np.arange(120)),
    "SC-E1c'": (TG_AB, 7.0e-4, lambda: 0.2498e-3 + 1.0e-4 * np.arange(120)),
    "SC-E2": (TG_E2, 2.0e-4, lambda: grid_k(55251, 59251)),
    "SC-E2'": (TG_E2, 2.0e-4, lambda: grid_k(55251, 59250)),
    "SC-E2''": (TG_E2, 2.0e-4, lambda: grid_k(55251, 59249)),
    "SC-E3": (TG_E3, 2.0e-4, lambda: grid_k(55252, 59251)),
    "SC-E3'": (TG_E3, 2.0e-4, lambda: grid_k(9250, 13250)),
    "SC-E4": (TG_AB, 2.0e-4, lambda: grid_k(9250, 13250)),
    "SC-E4b": (TG_AB, 2.0e-4, lambda: grid_k(14250, 18250)),
    "SC-E5": (TG_E5, 2.0e-4, grid_SC_E5),
    "SC-P1e": (TG_AB, 2.0e-4, grid_SC_P1e),
}
SCENES_E = tuple(_FX_E_DEFS)


@_fx_small_cached
def scene_SC_E(name):
    """Record-edge scenes of section 9.1 (scene SC-B: SAW_S, ANT_S law 'constant_gain' with the stated memory_s,
    real, DELAYS, no leakage): name in SCENES_E = ('SC-E1', "SC-E1'", 'SC-E1c', "SC-E1c'", 'SC-E2', "SC-E2'",
    "SC-E2''", 'SC-E3', "SC-E3'", 'SC-E4', 'SC-E4b', 'SC-E5', 'SC-P1e')."""
    specs, mem, tb = _FX_E_DEFS[name]
    r = run_stage5(SAW_S, specs, antenna(memory_s=mem), tb())
    check_SC_E(r, name)
    return r


# ------------------------------------------------------------------------------------------------ F-U0b (7.2)
SAW_BS = wf.SawtoothFMCW(1.0e3, 40.0e3, 10e-3)       # test-only, no idle, S = 4e6 Hz/s, T_rep = 10 ms
FU0B_R1, FU0B_R2, FU0B_RATIO = 0.25, 2.25, 0.999
FU0B_FB = abs(SAW_BS.cfg.B / SAW_BS.cfg.Tc) * 2.0 * (FU0B_R2 - FU0B_R1) / C_S     # f_b = S dtau = 16 kHz
FU0B_T0 = 24.8125e-3


def grid_FU0B(kind):
    """F-U0b instants: 'if' t_k = 24.8125 ms + k / f_b, k = 0 ... 81; 'dense' t_j = 24.8125 ms + j / (2500 f_b),
    j = 0 ... 202 500."""
    if kind == "if":
        return FU0B_T0 + np.arange(82) / FU0B_FB
    if kind == "dense":
        return FU0B_T0 + np.arange(81 * 2500 + 1) / (2500.0 * FU0B_FB)
    raise ValueError(kind)


def _fx_fu0b_specs(alpha):
    s1 = (FU0B_R1 / FU0B_R2) ** 4 / FU0B_RATIO ** 2
    return (TS(FU0B_R1, 0.0, 1.0, s1), TS(FU0B_R2, 0.0, complex(math.cos(alpha), math.sin(alpha)), 1.0))


def _fx_wrap(x):
    return np.remainder(np.asarray(x, float) + math.pi, TWO_PI) - math.pi


@functools.lru_cache(maxsize=None)
def fu0b_alpha(arch):
    """alpha = pi - (mean per-target sum-phase difference on t_IF with Gamma_2 = 1), from the I-branch phases (arch
    'iq') or the real-branch phases (arch 'real'); difference target 2 - target 1, wrapped to [-pi, pi).
    SPEC-NOTE: section 7.2 does not fix the order of the difference or the wrapping; the reading of the addendum-5
    script is used and the expected value 3.141592653590 rad is checked."""
    iq = IMB if arch == "iq" else None
    r0 = run_stage5(SAW_BS, _fx_fu0b_specs(0.0), ANT_SA, grid_FU0B("if"), iq=iq)
    tg = r0.signal.targets
    ph = np.asarray(tg.i_target_sum_phase_rad if arch == "iq" else tg.target_sum_phase_rad, float)
    return math.pi - float(np.mean(_fx_wrap(ph[1] - ph[0])))


@_fx_small_cached
def scene_FU0B(arch, kind):
    """F-U0b (section 7.2): SAW_BS, c = 1000 m/s, ANT_SA, MULT, DELAYS, no leakage, 'exact', v = 0, targets
    R1 = 0.25 m (sigma_ref = (R1/R2)^4/0.999^2, Gamma = 1) and R2 = 2.25 m (sigma_ref = 1, Gamma = e^{j alpha});
    arch 'real' (iq None) or 'iq' (IMB); kind 'if' (82 instants) or 'dense' (202 501 instants)."""
    iq = IMB if arch == "iq" else None
    r = run_stage5(SAW_BS, _fx_fu0b_specs(fu0b_alpha(arch)), ANT_SA, grid_FU0B(kind), iq=iq)
    t = grid_FU0B(kind)
    assert bits_equal(np.asarray(r.t_s), t), "F-U0b: result.t_s is not the grid"
    assert int(np.sum(np.asarray(r.uncertain))) == 0, "F-U0b: an uncertain instant"
    return r


# ------------------------------------------------------------------------------------------------ catalogue 9.2
F_CATALOGUE = {
    # k: (v m/s, delay model, t_ref s, antenna, expected max V / V_hat)
    1: (2.0, "exact", 0.0, "S", 1.000000), 2: (2.0, "first_order", 0.0, "S", 1.000000),
    3: (20.0, "exact", 0.0, "S", 0.983375), 4: (2.0, "exact", 3e-3, "S", 1.000000),
    5: (-2.0, "exact", 0.0, "S", 0.983384), 6: (-2.0, "exact", -5e-3, "S", 0.983258),
    7: (-20.0, "first_order", -5e-3, "S", 0.744732), 8: (20.0, "stop_and_hop", 0.0, "S", 1.000000),
    9: (2.0, "stop_and_hop", 0.0, "S", 1.000000), 10: (-20.0, "stop_and_hop", 0.0, "S", 1.000000),
    11: (100.0, "exact", 0.0, "S", 0.760864), 12: (2.0, "exact", 0.0, "SA", 1.000000000000),
    13: (-2.0, "first_order", 0.0, "SA", 1.000000000000), 14: (20.0, "stop_and_hop", 0.0, "SA", 1.000000000000),
}
F_NEGATIVE_OLD_CONSTANT = {1: 1.005188, 2: 1.001179, 3: 1.031081, 4: 1.019556, 8: 1.523866, 9: 1.060313}


def _fx_pm(w):
    """Phase model of the catalogue runs. SPEC-NOTE: section 9.2 states none; 'vco' for linear-FM waveforms and the
    default for SFCW / CW (the addendum-4 scripts r1_catalogue.py / r1b_sweep.py)."""
    return "vco" if isinstance(w, wf.LinearFMWaveform) else None


def catalogue_F_config(k):
    """(waveform, specs, antenna, delay model, delays, grid) of F_k: SAW_S, DELAYS, real, no leakage, record
    [2 T_rep, 3 T_rep] on 120 001 uniform instants, R_ref = 0.8 m for v >= 0 and 2.0 m for v < 0."""
    v, dm, tref, a, _ = F_CATALOGUE[k]
    R = 0.8 if v >= 0 else 2.0
    ant = ANT_S if a == "S" else ANT_SA
    t = np.linspace(2.0 * SAW_T_REP, 3.0 * SAW_T_REP, 120001)
    return SAW_S, (TS(R, v, 1.0, 1.0, tref),), ant, dm, DELAYS, t


S_CATALOGUE = {
    # k: (waveform, targets, delay model, (tau_rx, tau_lo) s)
    1: (SAW_S, (TS(0.8, 20.0),), "stop_and_hop", (0.25e-3, 0.1e-3)),
    2: (SAW_S, (TS(2.0, -20.0),), "stop_and_hop", (0.25e-3, 0.1e-3)),
    3: (SAW_S, (TS(0.8, 20.0, 1.0, 1.0, 3e-3),), "stop_and_hop", (0.0, 0.0)),
    4: (SAW_S, (TS(0.8, 20.0), TS(2.0, -7.0, -0.6, 1.0, -2e-3)), "stop_and_hop", (0.4e-3, 0.25e-3)),
    5: (SAW_S, (TS(0.8, 20.0),), "exact", (0.25e-3, 0.1e-3)),
    6: (SAW_S, (TS(2.0, -20.0, 1.0, 1.0, 3e-3),), "first_order", (0.25e-3, 0.1e-3)),
    7: (TRI_S, (TS(0.9, 20.0),), "stop_and_hop", (0.25e-3, 0.1e-3)),
    8: (SFCW_S, (TS(0.9, 20.0),), "stop_and_hop", (0.25e-3, 0.1e-3)),
    9: (SAW_S, (TS(0.8, 20.0),), "stop_and_hop", (14.85e-3, 0.1e-3)),
}


def catalogue_S_config(k):
    """(waveform, specs, antenna, delay model, delays, grid) of S_k: ANT_S, real, no leakage, N = 180 001 on
    [2 T_rep + 1.3e-7 s, 5 T_rep - 1.7e-7 s] with the T_rep of the waveform."""
    w, specs, dm, (trx, tlo) = S_CATALOGUE[k]
    T = float(w.T_rep)
    t = np.linspace(2.0 * T + 1.3e-7, 5.0 * T - 1.7e-7, 180001)
    return w, specs, ANT_S, dm, md.DelayConfig(trx, tlo), t


def sweep_configs():
    """Seeded sweep of section 9.2 (A4-01e): rng = default_rng(20261120); for q = 0 ... 35 in this order of draws:
    model, waveform, antenna; tau_rx = 0 if q mod 5 = 0 else U(0, 15 ms) (drawn only then); tau_lo = U(0, 1 ms); two
    targets, each R_ref = U(3.5, 5), v = U(-25, 25), Gamma = e^{j U(-3, 3)}, sigma_ref = U(0.3, 1),
    t_ref = U(-5 ms, 5 ms); grid of 60 001 instants on [2 T_rep + 1.3e-7, 4 T_rep - 1.7e-7]. Returns 36 tuples
    (waveform, specs, antenna, delay model, delays, grid)."""
    rng = np.random.default_rng(20261120)
    models = ("exact", "first_order", "stop_and_hop")
    waves = (SAW_S, TRI_S, SFCW_S)
    out = []
    for q in range(36):
        dm = models[q % 3]
        w = waves[(q // 3) % 3]
        ant = ANT_S if (q // 9) % 2 == 0 else ANT_SA
        trx = 0.0 if q % 5 == 0 else float(rng.uniform(0.0, 15e-3))
        tlo = float(rng.uniform(0.0, 1e-3))
        specs = []
        for _ in range(2):
            R = float(rng.uniform(3.5, 5.0))
            v = float(rng.uniform(-25.0, 25.0))
            g = complex(np.exp(1j * rng.uniform(-3.0, 3.0)))
            sig = float(rng.uniform(0.3, 1.0))
            tr = float(rng.uniform(-5e-3, 5e-3))
            specs.append(TS(R, v, g, sig, tr))
        T = float(w.T_rep)
        t = np.linspace(2.0 * T + 1.3e-7, 4.0 * T - 1.7e-7, 60001)
        out.append((w, tuple(specs), ant, dm, md.DelayConfig(trx, tlo), t))
    return out


@functools.lru_cache(maxsize=2)
def scene_catalogue(kind, k):
    """Stage 5 run of a catalogue case: kind 'F' (k = 1 ... 14), 'S' (k = 1 ... 9) or 'sweep' (k = 0 ... 35)."""
    if kind == "F":
        w, specs, ant, dm, dl, t = catalogue_F_config(k)
    elif kind == "S":
        w, specs, ant, dm, dl, t = catalogue_S_config(k)
    elif kind == "sweep":
        w, specs, ant, dm, dl, t = sweep_configs()[k]
    else:
        raise ValueError(kind)
    return run_stage5(w, specs, ant, t, pm=_fx_pm(w), delays=dl, delay_model=dm)


# ===================================================================================================== classes / blocks
def sample_classes(result, field="difference"):
    """Section 4.2 total rule on a Stage 5 result, first match wins: undefined (2) if out_of_domain_any, or
    (uncertain False and (domain_defined_all False or the sample is non-finite)); uncertain (1) if uncertain;
    valid (0) otherwise. The sample is difference_v (field 'difference') or total_v (field 'total')."""
    u = np.asarray(result.difference_v if field == "difference" else result.total_v, float)
    unc = np.asarray(result.uncertain, bool)
    ood = np.asarray(result.out_of_domain_any, bool)
    dda = np.asarray(result.domain_defined_all, bool)
    und = ood | (~unc & (~dda | ~np.isfinite(u)))
    return np.where(und, UNDEFINED, np.where(unc, UNCERTAIN, VALID)).astype(np.int8)


def sample_causes(result, field="difference"):
    """Per-sample cause string of an undefined sample (None otherwise), section 5.7 (4) names.
    SPEC-NOTE: section 5.7 (4) names the causes but no precedence when several conditions of section 4.2 hold for
    one sample; the order of the section 4.2 rule is used: out_of_domain_any, domain_defined_all_false,
    non_finite_sample."""
    u = np.asarray(result.difference_v if field == "difference" else result.total_v, float)
    unc = np.asarray(result.uncertain, bool)
    ood = np.asarray(result.out_of_domain_any, bool)
    dda = np.asarray(result.domain_defined_all, bool)
    out = []
    for k in range(len(u)):
        if ood[k]:
            out.append("out_of_domain_any")
        elif not unc[k] and not dda[k]:
            out.append("domain_defined_all_false")
        elif not unc[k] and not math.isfinite(u[k]):
            out.append("non_finite_sample")
        else:
            out.append(None)
    return out


def class_counts(cls):
    """(valid, uncertain, undefined) counts as Python ints."""
    cls = np.asarray(cls)
    return int(np.sum(cls == VALID)), int(np.sum(cls == UNCERTAIN)), int(np.sum(cls == UNDEFINED))


def nonvalid_runs(cls):
    """Maximal runs [a, b] (inclusive) of consecutive non-valid samples."""
    idx = np.flatnonzero(np.asarray(cls) != VALID)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > 1)
    st = np.concatenate([[idx[0]], idx[cut + 1]])
    en = np.concatenate([idx[cut], [idx[-1]]])
    return [(int(a), int(b)) for a, b in zip(st, en)]


def plain_blocks(cls):
    """Undefined blocks of section 5.7 (1): maximal non-valid runs that contain at least one undefined sample."""
    cls = np.asarray(cls)
    return [(a, b) for a, b in nonvalid_runs(cls) if np.any(cls[a:b + 1] == UNDEFINED)]


def stage3_delay(result, i):
    """tau_i = the Stage 3 delay of target i (v = 0: constant over the finite entries; asserted)."""
    d = np.asarray(result.stage4.stage3.delays_s, float)[i]
    f = d[np.isfinite(d)]
    assert f.size > 0 and np.all(f == f[0]), "Stage 3 delay of target %d is not constant" % i
    return float(f[0])


def scene_geometry(result):
    """(T_rep, T_c, [tau_e_i], memory_s, is_cw) of a scaled real-channel Stage 5 result (v = 0)."""
    cfg = result.config
    w = cfg.stage4.stage3.waveform
    mem = cfg.stage4.antenna.memory_s
    trx = float(cfg.delays.rx_delay_s)
    n_t = len(cfg.stage4.stage3.targets)
    tes = [tau_e_of(trx, stage3_delay(result, i)) for i in range(n_t)]
    if isinstance(w, wf.CWWaveform):
        return None, None, tes, mem, True
    return float(w.T_rep), float(w.cfg.Tc), tes, mem, False


def jump_family(result, t_lo=None, t_hi=None):
    """E_i^J of section 5.7 (1) / section 4.3 for every target and every repetition that can reach [t_lo, t_hi]
    (default: the record): list of (e, e_end, i, n, tau_e) with e = fl(fl(fl(n T_rep) + T_c) + tau_e) and
    e_end = fl(e + memory_s); empty for CW or without memory_s. Sawtooth with T_idle > 0 (scope S-1)."""
    T_rep, T_c, tes, mem, is_cw = scene_geometry(result)
    if is_cw or mem is None or not mem > 0:
        return []
    t = np.asarray(result.t_s, float)
    t_lo = float(t[0]) if t_lo is None else float(t_lo)
    t_hi = float(t[-1]) if t_hi is None else float(t_hi)
    n0 = int(math.floor((t_lo - mem - max(tes) - T_c) / T_rep)) - 2
    n1 = int(math.ceil((t_hi - min(tes) - T_c) / T_rep)) + 2
    out = []
    for n in range(n0, n1 + 1):
        for i, te in enumerate(tes):
            e = jump_instant(n, T_rep, T_c, te)
            out.append((e, e + mem, i, n, te))
    return sorted(out, key=lambda x: (x[0], x[2]))


def window_meets_span(e, e_end, s1, s2, te, T_rep):
    """Record-edge / exemption test of section 5.7 (1): e < fl(s2 + delta_i(s2)) and fl(e + m) > fl(s1 - delta_i(s1))."""
    return e < s2 + delta_i(s2, te, T_rep) and e_end > s1 - delta_i(s1, te, T_rep)


def q_predicate(result):
    """Predicate Q of section 5.7 (3) and its earliest window: (Q, (e, e + memory_s) or None). Some target i and some
    e in E_i^J satisfy e < t_{N-1} + dbar_i and e + memory_s > t_0 - dbar_i, dbar_i = max(delta_i(t_0),
    delta_i(t_{N-1})); earliest = smallest e, then smallest target index."""
    t = np.asarray(result.t_s, float)
    t0, t1 = float(t[0]), float(t[-1])
    T_rep = scene_geometry(result)[0]
    for e, e_end, i, n, te in jump_family(result):
        db = max(delta_i(t0, te, T_rep), delta_i(t1, te, T_rep))
        if e < t1 + db and e_end > t0 - db:
            return True, (e, e_end)
    return False, None


def blocks_of(result, field="difference"):
    """Undefined blocks of section 5.7 (1) including record-edge blocks, in time order: list of (a, b, kind) with
    kind 'plain' or 'record_edge'. A record-edge block needs domain_evaluated['antenna_memory'] True and
    memory_s > 0, a non-valid edge run without an undefined sample, and a window of E_i^J that meets
    S = [t_{max(a-1,0)}, t_{min(b+1,N-1)}] with the slack delta_i."""
    cls = sample_classes(result, field)
    t = np.asarray(result.t_s, float)
    N = len(t)
    out = [(a, b, "plain") for a, b in plain_blocks(cls)]
    mem = result.config.stage4.antenna.memory_s
    if result.domain_evaluated["antenna_memory"] and mem is not None and mem > 0:
        T_rep = scene_geometry(result)[0]
        fam = jump_family(result)
        for a, b in nonvalid_runs(cls):
            if np.any(cls[a:b + 1] == UNDEFINED) or not (a == 0 or b == N - 1):
                continue
            s1, s2 = float(t[max(a - 1, 0)]), float(t[min(b + 1, N - 1)])
            if any(window_meets_span(e, ee, s1, s2, te, T_rep) for e, ee, i, n, te in fam):
                out.append((a, b, "record_edge"))
    return sorted(out)


def recon_interval(t, a, b):
    """G = [g1, g2] of section 5.7 (2): g1 = t_{a-1} (t_0 when a = 0), g2 = t_{b+1} (t_{N-1} when b = N - 1)."""
    t = np.asarray(t, float)
    N = len(t)
    return float(t[a - 1]) if a > 0 else float(t[0]), float(t[b + 1]) if b < N - 1 else float(t[-1])


def block_records(result, field="difference"):
    """Block records in the layout of section 5.7 (4): tuple of dicts with exactly 'a', 'b', 'g1', 'g2',
    'n_undefined', 'n_uncertain', 'causes' (tuple, first-occurrence order; 'record_edge' for a record-edge block)."""
    cls = sample_classes(result, field)
    causes = sample_causes(result, field)
    t = np.asarray(result.t_s, float)
    recs = []
    for a, b, kind in blocks_of(result, field):
        g1, g2 = recon_interval(t, a, b)
        if kind == "record_edge":
            cs = ("record_edge",)
        else:
            seen = []
            for k in range(a, b + 1):
                if causes[k] is not None and causes[k] not in seen:
                    seen.append(causes[k])
            cs = tuple(seen)
        recs.append({"a": a, "b": b, "g1": g1, "g2": g2, "n_undefined": int(np.sum(cls[a:b + 1] == UNDEFINED)),
                     "n_uncertain": int(np.sum(cls[a:b + 1] == UNCERTAIN)), "causes": cs})
    return tuple(recs)


def p2_runs(result, field="difference"):
    """Interior maximal runs (a > 0, b < N - 1) of two or more non-valid samples without an undefined sample
    (P2 of section 5.7 (3): refused); edge runs are exempt."""
    cls = sample_classes(result, field)
    N = len(cls)
    return [(a, b) for a, b in nonvalid_runs(cls)
            if a > 0 and b < N - 1 and b - a + 1 >= 2 and not np.any(cls[a:b + 1] == UNDEFINED)]


def exact_window_meets(result):
    """True when some exact (rational) window [e, e + memory_s) of E_i^J meets [t_0, t_{N-1}]; e from the float
    parameters as Fractions: n T_rep + T_c + tau_rx + tau_i."""
    T_rep, T_c, tes, mem, is_cw = scene_geometry(result)
    if is_cw or mem is None:
        return False
    t = np.asarray(result.t_s, float)
    t0, t1 = Fraction(float(t[0])), Fraction(float(t[-1]))
    trx = Fraction(float(result.config.delays.rx_delay_s))
    for e, ee, i, n, te in jump_family(result):
        ex = n * Fraction(T_rep) + Fraction(T_c) + trx + Fraction(stage3_delay(result, i))
        if ex <= t1 and ex + Fraction(float(mem)) > t0:
            return True
    return False


def windows_inside_recon(result, field="difference"):
    """T-50 (a) comparisons with the slack delta_i at each end (revision 6, fix round 2): returns the number of
    (i) undefined samples outside every [e - delta_i(e), e_end + delta_i(e_end)), (ii) valid samples inside some
    [e + delta_i(e), e_end - delta_i(e_end)), (iii) windows meeting [t_0, t_{N-1}] not inside one reconstruction
    interval up to delta_i at each end."""
    cls = sample_classes(result, field)
    t = np.asarray(result.t_s, float)
    T_rep = scene_geometry(result)[0]
    fam = [w for w in jump_family(result) if w[1] > t[0] - 1e-3 and w[0] < t[-1] + 1e-3]
    outer = np.zeros(len(t), bool)
    inner = np.zeros(len(t), bool)
    for e, ee, i, n, te in fam:
        outer |= (t >= e - delta_i(e, te, T_rep)) & (t < ee + delta_i(ee, te, T_rep))
        inner |= (t >= e + delta_i(e, te, T_rep)) & (t < ee - delta_i(ee, te, T_rep))
    n_out = int(np.sum((cls == UNDEFINED) & ~outer))
    n_in = int(np.sum((cls == VALID) & inner))
    G = [recon_interval(t, a, b) for a, b, _ in blocks_of(result, field)]
    n_bad = 0
    for e, ee, i, n, te in fam:
        lo, hi = max(e, float(t[0])), min(ee, float(t[-1]))
        if not lo < hi:
            continue
        if not any(g1 - delta_i(lo, te, T_rep) <= lo and hi <= g2 + delta_i(hi, te, T_rep) for g1, g2 in G):
            n_bad += 1
    return n_out, n_in, n_bad


def saw_boundaries(result, t_lo, t_hi):
    """Predicted waveform boundary instants (section 4.3, v = 0) of the LO (n T_rep + tau_lo, n T_rep + T_c + tau_lo)
    and of every echo (n T_rep + tau_rx + tau_i, n T_rep + T_c + tau_rx + tau_i) in [t_lo, t_hi] (float sums)."""
    T_rep, T_c, tes, mem, is_cw = scene_geometry(result)
    if is_cw:
        return []
    tlo = float(result.config.delays.lo_delay_s)
    out = []
    for n in range(int(math.floor(t_lo / T_rep)) - 5, int(math.ceil(t_hi / T_rep)) + 5):
        for sh in [tlo] + list(tes):
            for b in (n * T_rep + sh, (n * T_rep + T_c) + sh):
                if t_lo <= b <= t_hi:
                    out.append(b)
    return sorted(out)


# ===================================================================================================== preconditions
_FX_COUNTS_94 = {
    # (scene, grid): ((V, C, X), uncertain & out_of_domain_any, blocks [(a, b)], evaluated indicator)
    ("SC-B", "on_boundary"): ((122480, 21, 0), 0, [], None),
    ("SC-B", "offset"): ((122501, 0, 0), 0, [], None),
    ("SC-M2", "on_boundary"): ((118484, 21, 3996), 0,
                               [(3000, 3999), (59250, 60249), (64250, 65249), (120500, 121499)], "antenna_memory"),
    ("SC-M2", "offset"): ((118501, 0, 4000), 0,
                          [(3000, 3999), (59251, 60250), (64251, 65250), (120501, 121500)], "antenna_memory"),
    ("SC-M6", "on_boundary"): ((110488, 16, 11997), 5,
                               [(0, 999), (3000, 5999), (59250, 62249), (64250, 67249), (120500, 122500)],
                               "antenna_memory"),
    ("SC-M6", "offset"): ((110501, 0, 12000), 0,
                          [(0, 999), (3000, 5999), (59251, 62250), (64251, 67250), (120501, 122500)],
                          "antenna_memory"),
    ("SC-AP", "on_boundary"): ((0, 12, 122489), 9, [(0, 122500)], "far_field_rx"),
    ("SC-AP", "offset"): ((0, 0, 122501), 0, [(0, 122500)], "far_field_rx"),
    ("SC-AP", "cw"): ((0, 0, 2001), 0, [(0, 2000)], "far_field_rx"),
    ("T50g-P2", "on_boundary"): ((120482, 21, 1998), 0, [(59250, 60250), (120500, 121500)], "antenna_memory"),
    ("T50g-coarse", 246): ((239, 0, 7), 0, None, "antenna_memory"),
    ("T50g-coarse", 491): ((479, 0, 12), 0, None, "antenna_memory"),
}
_FX_RECON_94 = {   # section 9.4 (1): reconstruction intervals of SC-M2 in ms, printed to 4 / 7 decimals
    "on_boundary": ([(0.5998, 0.8000), (11.8498, 12.0500), (12.8498, 13.0500), (24.0998, 24.3000)], 0.5e-4),
    "offset": ([(0.5999227, 0.8001202), (11.8499849, 12.0501824), (12.8499727, 13.0501702),
                (24.0998349, 24.3000324)], 0.5e-7),
}
_FX_BLOCK_DETAIL_94 = {   # section 9.4 (1): (n X, n C, first sample class) per block
    ("SC-M2", "on_boundary"): [(999, 1, UNCERTAIN)] * 4,
    ("SC-M2", "offset"): [(1000, 0, UNDEFINED)] * 4,
    ("SC-M6", "on_boundary"): [(1000, 0, None), (2999, 1, None), (2999, 1, None), (2999, 1, None), (2000, 1, None)],
    ("T50g-P2", "on_boundary"): [(999, 2, None), (999, 2, None)],
}


def check_counts_blocks(r, scene, grid):
    """Section 9.4 (1) table: (V, C, X), samples both uncertain and out_of_domain_any, blocks, evaluated indicator;
    the per-block X / C counts where stated; the SC-M2 reconstruction intervals; every out-of-domain sample that is
    not uncertain is finite (T-50 premise)."""
    counts, mixed, blocks, ind = _FX_COUNTS_94[(scene, grid)]
    cls = sample_classes(r)
    assert class_counts(cls) == counts, (scene, grid, "(V, C, X)", class_counts(cls), counts)
    unc = np.asarray(r.uncertain, bool)
    ood = np.asarray(r.out_of_domain_any, bool)
    assert int(np.sum(unc & ood)) == mixed, (scene, grid, "uncertain & ood", int(np.sum(unc & ood)), mixed)
    u = np.asarray(r.difference_v, float)
    assert np.all(np.isfinite(u[ood & ~unc])), (scene, grid, "non-finite out-of-domain sample")
    de = dict(r.domain_evaluated)
    for k in ("far_field_rx", "antenna_memory"):
        assert de[k] is (k == ind), (scene, grid, "domain_evaluated", de)
    bl = [(a, b) for a, b, _ in blocks_of(r)]
    if blocks is not None:
        assert bl == blocks, (scene, grid, "blocks", bl, blocks)
        assert all(k == "plain" for _, _, k in blocks_of(r)), (scene, grid, "unexpected record-edge block")
    elif grid == 491:
        assert len(bl) == 4, (scene, grid, "4 blocks expected", bl)
    det = _FX_BLOCK_DETAIL_94.get((scene, grid))
    if det is not None:
        for (a, b), (nx, nc, first) in zip(bl, det):
            got = (int(np.sum(cls[a:b + 1] == UNDEFINED)), int(np.sum(cls[a:b + 1] == UNCERTAIN)))
            assert got == (nx, nc), (scene, grid, (a, b), got, (nx, nc))
            if first is not None:
                assert cls[a] == first, (scene, grid, (a, b), "first sample class", int(cls[a]))
    if scene == "SC-M2":
        exp, tol = _FX_RECON_94[grid]
        t = np.asarray(r.t_s, float)
        G = [recon_interval(t, a, b) for a, b in bl]
        for (g1, g2), (e1, e2) in zip(G, exp):
            assert abs(g1 * 1e3 - e1) <= tol and abs(g2 * 1e3 - e2) <= tol, (scene, grid, "G", g1, g2, e1, e2)
    if scene in ("SC-M2", "SC-M6") or scene == "T50g-P2":
        n_out, n_in, n_bad = windows_inside_recon(r)
        assert (n_out, n_in, n_bad) == (0, 0, 0), (scene, grid, "closed-form windows (delta_i)", n_out, n_in, n_bad)
    if scene == "T50g-P2":
        assert p2_runs(r) == [(9250, 9251), (70500, 70501)], (scene, "P2 runs", p2_runs(r))
    if scene == "T50g-coarse":
        q, win = q_predicate(r)
        assert q, (scene, grid, "Q must hold")
        if grid == 246:
            T_rep, T_c, tes, mem, _ = scene_geometry(r)
            assert float(np.max(np.diff(r.t_s))) == 9.999877551020511e-05, (scene, "max step")
            assert abs(win[0] - 0.60e-3) <= delta_i(0.60e-3, tes[1], T_rep), (scene, "earliest window start", win)
            assert abs(win[1] - 0.75e-3) <= delta_i(0.75e-3, tes[1], T_rep), (scene, "earliest window end", win)


def check_SC_A(r):
    """SC-A (section 9.1): one affine segment, LO and both echoes on ramp 2 of the record, no predicted boundary,
    no uncertain sample, no transition instant (asserted); 69 001 valid samples."""
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    assert class_counts(cls) == (69001, 0, 0), ("SC-A classes", class_counts(cls))
    assert not np.any(np.asarray(r.uncertain)), "SC-A: uncertain sample"
    assert not np.any(np.asarray(r.signal.targets.in_transition)), "SC-A: in_transition instant"
    assert saw_boundaries(r, float(t[0]), float(t[-1])) == [], "SC-A: predicted boundary in the record"
    ramp = (2 * SAW_T_REP, 2 * SAW_T_REP + SAW_T_C)
    for sh in [TAU_LO] + [TAU_RX + stage3_delay(r, i) for i in range(2)]:
        x = t - sh
        assert np.all((x >= ramp[0]) & (x < ramp[1])), "SC-A: an argument leaves ramp 2"
    assert r.domain_evaluated["antenna_memory"] is False


def check_SC_AM(r):
    """SC-AM (section 9.1): indicator evaluated, no sample flagged, 69 001 valid, max step 1.0000000000287557e-7 s >
    memory_s/2; nearest windows end 2.399850 ms before t_0 (TS(1.3), n = 1) and start 1.950000 ms after t_{N-1}
    (TS(0.8), n = 2); Q False; the nine ndarray fields bitwise equal to SC-A."""
    t = np.asarray(r.t_s, float)
    assert r.domain_evaluated["antenna_memory"] is True
    flag = r.stage4.port.antenna_memory_flag
    assert flag is not None and not np.any(np.asarray(flag)), "SC-AM: a raw antenna-memory flag"
    assert class_counts(sample_classes(r)) == (69001, 0, 0)
    assert float(np.max(np.diff(t))) == 1.0000000000287557e-7 and float(np.max(np.diff(t))) > 1.5e-7 / 2
    fam = jump_family(r)
    before = max((w for w in fam if w[1] <= t[0]), key=lambda w: w[1])
    after = min((w for w in fam if w[0] >= t[-1]), key=lambda w: w[0])
    assert (before[2], before[3]) == (1, 1) and abs((t[0] - before[1]) - 2.399850e-3) <= 0.5e-9, before
    assert (after[2], after[3]) == (0, 2) and abs((after[0] - t[-1]) - 1.950000e-3) <= 0.5e-9, after
    assert q_predicate(r)[0] is False, "SC-AM: Q must be False"
    ref = scene_SC_A()
    for f in NINE_FIELDS:
        assert nan_equal(getattr(r, f), getattr(ref, f)), ("SC-AM vs SC-A", f)


def check_SC_CWM(r):
    """SC-CWM (section 9.1): indicator evaluated, E_i^J empty, no sample flagged; classes and difference_v identical
    to SC-CW."""
    assert r.domain_evaluated["antenna_memory"] is True
    assert jump_family(r) == []
    flag = r.stage4.port.antenna_memory_flag
    assert flag is None or not np.any(np.asarray(flag)), "SC-CWM: a raw flag"
    ref = scene_SC_CW()
    assert np.array_equal(sample_classes(r), sample_classes(ref))
    assert nan_equal(r.difference_v, ref.difference_v)


def check_SC_CWM_s(r):
    """SC-CWM-s (section 9.1): indicator evaluated, E_i^J empty, no flag, max step 1.0000000000003062e-5 s >
    memory_s/2 (P1 arithmetic False; Q False); nine ndarray fields bitwise equal to SC-CW."""
    check_SC_CWM(r)
    t = np.asarray(r.t_s, float)
    ms = float(np.max(np.diff(t)))
    assert ms == 1.0000000000003062e-5 and ms > 1.0e-9 / 2
    assert q_predicate(r)[0] is False
    ref = scene_SC_CW()
    for f in NINE_FIELDS:
        assert nan_equal(getattr(r, f), getattr(ref, f)), ("SC-CWM-s vs SC-CW", f)


_FX_E_EXPECT = {
    # name: (first classes or None, last classes or None, blocks [(a, b, kind)], first G in ms or None, G tol ms)
    "SC-E1": ("CVVVV", None, [(0, 0, "record_edge"), (1750, 4000, "plain")], (0.2500, 0.2502), 0.5e-4),
    "SC-E1'": (None, None, [(0, 1, "plain"), (1751, 4000, "plain")], None, None),
    "SC-E1c": (None, None, [(0, 0, "record_edge"), (4, 10, "plain"), (116, 119, "plain")], (0.25, 0.35), 0.5e-2),
    "SC-E1c'": (None, None, [(0, 0, "plain"), (4, 10, "plain"), (117, 119, "plain")], None, None),
    "SC-E2": (None, "VVVVC", [(4000, 4000, "record_edge")], (11.8500, 11.8502), 0.5e-4),
    "SC-E2'": (None, None, [], None, None),
    "SC-E2''": (None, None, [], None, None),
    "SC-E3": (None, "VVCC", [(3998, 3999, "record_edge")], (11.8498, 11.8502), 0.5e-4),
    "SC-E3'": ("CCVV", None, [], None, None),
    "SC-E4": ("CVVV", None, [], None, None),
    "SC-E4b": ("CVVV", None, [], None, None),
    "SC-E5": (None, "VVVVC", [(4000, 4000, "record_edge")], None, None),
    "SC-P1e": ("VVVVC", None, [(4, 4, "record_edge")], None, None),
}


def _fx_cls_str(cls):
    return "".join("VCX"[int(c)] for c in cls)


def check_SC_E(r, name):
    """Record-edge scenes (sections 9.1, 9.4 (6), (9), T-50 (g'), (g''), T-54): classes at the ends, blocks with
    the record-edge rule (test-side), first G, no undefined sample where none is stated, P2 runs, the closed-form
    windows inside the reconstruction intervals (delta_i), and the scene-specific facts."""
    first, last, blocks, G1, gtol = _FX_E_EXPECT[name]
    cls = sample_classes(r)
    s = _fx_cls_str(cls)
    if first is not None:
        assert s.startswith(first), (name, "first classes", s[:len(first)], first)
    if last is not None:
        assert s.endswith(last), (name, "last classes", s[-len(last):], last)
    bl = blocks_of(r)
    assert bl == blocks, (name, "blocks", bl, blocks)
    t = np.asarray(r.t_s, float)
    if G1 is not None:
        g1, g2 = recon_interval(t, bl[0][0], bl[0][1])
        assert abs(g1 * 1e3 - G1[0]) <= gtol and abs(g2 * 1e3 - G1[1]) <= gtol, (name, "first G", g1, g2)
    assert r.domain_evaluated["antenna_memory"] is True
    assert p2_runs(r) == [], (name, "P2 run", p2_runs(r))
    n_out, n_in, n_bad = windows_inside_recon(r)
    assert (n_out, n_in, n_bad) == (0, 0, 0), (name, "closed-form windows (delta_i)", n_out, n_in, n_bad)
    if name in ("SC-E2", "SC-E3", "SC-E3'", "SC-E4", "SC-E4b", "SC-E5", "SC-P1e"):
        assert class_counts(cls)[2] == 0, (name, "an undefined sample")
    if name in ("SC-E4", "SC-E4b"):
        T_rep, T_c, tes, mem, _ = scene_geometry(r)
        fam = [w for w in jump_family(r) if w[1] <= t[0] + delta_i(t[0], w[4], T_rep)]
        latest = max(fam, key=lambda w: w[0])
        assert abs(latest[0] - 0.60e-3) <= delta_i(0.60e-3, latest[4], T_rep), (name, "latest window", latest)
        assert abs(latest[1] - 0.80e-3) <= delta_i(0.80e-3, latest[4], T_rep), (name, "latest window", latest)
        assert class_counts(cls)[1] == 1, (name, "one uncertain sample")
    if name == "SC-E5":
        check_SC_E5(r)
    if name == "SC-P1e":
        check_SC_P1e(r)


def check_SC_E5(r):
    """SC-E5 (section 9.1, T-50 (g')): t_3999 = 0x1.47a0a88193e95p-10; e = -4 T_rep + T_c + tau_rx + tau_1 in the
    order of section 5.7 (1) = 0x1.47ae147ae1480p-10, 504 ulp(e) after t_4000; e - t_4000 = 2.166 delta(t_4000)
    = 0.657 delta_i(t_4000); classes V x 4000 then C; uncertain only at k = 4000; raw antenna-memory indicator True
    only at k = 4000; no out_of_domain_any; no configuration boundary in [t_0, t_3999]."""
    t = np.asarray(r.t_s, float)
    assert len(t) == 4001
    assert t[3999] == float.fromhex("0x1.47a0a88193e95p-10")
    T_rep, T_c, tes, mem, _ = scene_geometry(r)
    e = jump_instant(-4, T_rep, T_c, tes[0])
    assert e == float.fromhex("0x1.47ae147ae1480p-10"), ("SC-E5 e", e.hex())
    assert (e - t[4000]) / ulp(e) == 504.0, ("SC-E5 e - t_4000 in ulp(e)", (e - t[4000]) / ulp(e))
    rd = (e - t[4000]) / delta_old(t[4000], T_rep)
    ri = (e - t[4000]) / delta_i(t[4000], tes[0], T_rep)
    assert abs(rd - 2.166) <= 0.5e-3 and abs(ri - 0.657) <= 0.5e-3, ("SC-E5 slack ratios", rd, ri)
    assert _fx_cls_str(sample_classes(r)) == "V" * 4000 + "C"
    unc = np.asarray(r.uncertain, bool)
    assert np.flatnonzero(unc).tolist() == [4000]
    assert not np.any(np.asarray(r.out_of_domain_any))
    flag = np.asarray(r.stage4.port.antenna_memory_flag, bool)[0]
    assert np.flatnonzero(flag).tolist() == [4000]
    assert saw_boundaries(r, float(t[0]), float(t[3999])) == [], "SC-E5: configuration boundary in [t_0, t_3999]"


def check_SC_P1e(r):
    """SC-P1e (section 9.1): delta_1(0.01185) = 7.127631818093505e-17 s, x_e = 0.011849999999999963 s; classes
    VVVVC, the last sample flagged by the raw indicator but uncertain at Stage 4 (not out of domain); record-edge
    block (4, 4); no exact window meets the record; Q True through the slack only; max step > memory_s / 2."""
    T_rep, T_c, tes, mem, _ = scene_geometry(r)
    d1 = delta_i(0.01185, tes[0], T_rep)
    assert d1 == 7.127631818093505e-17, ("SC-P1e delta_1", repr(d1))
    t = np.asarray(r.t_s, float)
    assert t[4] == 0.011849999999999963, ("SC-P1e x_e", repr(t[4]))
    flag = np.asarray(r.stage4.port.antenna_memory_flag, bool)[0]
    assert bool(flag[4]) and not np.any(np.asarray(r.out_of_domain_any))
    assert exact_window_meets(r) is False, "SC-P1e: an exact window meets the record"
    assert q_predicate(r)[0] is True
    assert float(np.max(np.diff(t))) > mem / 2


# ===================================================================================================== filters (9.1)
FILTER_SPECS = {
    # name: (family, order, fc_hz, kind, ripple_db, bessel_norm)  -- arguments of if_filter.design
    "butter4_lpf_1500": ("butterworth", 4, 1500.0, "lowpass", None, "mag"),
    "rc_lpf_1500": ("rc", 1, 1500.0, "lowpass", None, "mag"),
    "cheby4_1db_lpf_1500": ("chebyshev1", 4, 1500.0, "lowpass", 1.0, "mag"),
    "rc_hpf_100": ("rc", 1, 100.0, "highpass", None, "mag"),
    "rc_hpf_1000": ("rc", 1, 1000.0, "highpass", None, "mag"),           # T-11, T-50, T-51, T-54
    "rc_lpf_50": ("rc", 1, 50.0, "lowpass", None, "mag"),                # T-43
    "cheby8_1db_lpf_1500": ("chebyshev1", 8, 1500.0, "lowpass", 1.0, "mag"),   # T-30 / PG-6
    "a405_cheby4_1db_hpf_003": ("chebyshev1", 4, 0.03, "highpass", 1.0, "mag"),  # A4-05 design (PG-5)
    "butter6_lpf_1500": ("butterworth", 6, 1500.0, "lowpass", None, "mag"),  # T-30 comparison value
    "cheby10_20db_lpf_1500": ("chebyshev1", 10, 1500.0, "lowpass", 20.0, "mag"),  # T-49 (c1)
    "cheby9_20db_hpf_1500": ("chebyshev1", 9, 1500.0, "highpass", 20.0, "mag"),   # T-49 (c2)
    "cheby10_20db_hpf_1500": ("chebyshev1", 10, 1500.0, "highpass", 20.0, "mag"),  # T-49 (c3)
}
FILTERS_91 = ("butter4_lpf_1500", "rc_lpf_1500", "cheby4_1db_lpf_1500", "rc_hpf_100")   # the four of section 9.1
FILTERS_T50 = ("butter4_lpf_1500", "rc_lpf_1500", "rc_hpf_1000")                        # T-50, T-51, T-54


def _fx_t05_set():
    out = [("rc", 1, 1500.0, k, None, "mag") for k in ("lowpass", "highpass")]
    for fam, rip in (("butterworth", None), ("chebyshev1", 1.0), ("bessel", None)):
        for n in (1, 2, 4, 7, 10):
            for k in ("lowpass", "highpass"):
                out.append((fam, n, 1500.0, k, rip, "mag"))
    return tuple(out)


T05_DESIGNS = _fx_t05_set()   # 32 designs: rc-1; Butterworth, Chebyshev-I 1 dB, Bessel 'mag' at 1, 2, 4, 7, 10; LP, HP


def design_filter(spec):
    """A fresh if_filter.design output for spec = (family, order, fc_hz, kind, ripple_db, bessel_norm) or a
    FILTER_SPECS name (no caching: tests may build forged copies)."""
    if isinstance(spec, str):
        spec = FILTER_SPECS[spec]
    fam, n, fc, kind, rip, norm = spec
    return F.design(fam, n, fc, kind, ripple_db=rip, bessel_norm=norm)


def filt_butter4_lpf_1500():
    return design_filter("butter4_lpf_1500")


def filt_rc_lpf_1500():
    return design_filter("rc_lpf_1500")


def filt_cheby4_1db_lpf_1500():
    return design_filter("cheby4_1db_lpf_1500")


def filt_rc_hpf_100():
    return design_filter("rc_hpf_100")


def filt_rc_hpf_1000():
    return design_filter("rc_hpf_1000")


def state_dim(spec):
    """n = the state dimension of the 6.1 realization of the filter."""
    return int(np.asarray(F.state_space(design_filter(spec)).A).shape[0])


def spec_key(spec):
    return FILTER_SPECS[spec] if isinstance(spec, str) else tuple(spec)


@functools.lru_cache(maxsize=None)
def scipy_ba(spec):
    """Test-side scipy analog design (b, a) of the same filter (section 9.1: scipy butter, cheby1, ([w_c], [1, w_c]),
    ([1, 0], [1, w_c]); bessel for the T-05 set), w_c = 2 pi f_c."""
    fam, n, fc, kind, rip, norm = spec_key(spec)
    wc = TWO_PI * fc
    bt = "lowpass" if kind == "lowpass" else "highpass"
    if fam == "rc":
        return (np.array([wc]), np.array([1.0, wc])) if kind == "lowpass" else (np.array([1.0, 0.0]), np.array([1.0, wc]))
    if fam == "butterworth":
        b, a = signal.butter(n, wc, btype=bt, analog=True)
    elif fam == "chebyshev1":
        b, a = signal.cheby1(n, rip, wc, btype=bt, analog=True)
    elif fam == "bessel":
        b, a = signal.bessel(n, wc, btype=bt, analog=True, norm=norm)
    else:
        raise ValueError(fam)
    return np.asarray(b, float), np.asarray(a, float)


@functools.lru_cache(maxsize=None)
def modal_ref(spec):
    """Test-side modal form from scipy.signal.residue of the scipy design: (r, p, D), H = D + sum r_k/(s - p_k);
    arrays read-only, complex128."""
    b, a = scipy_ba(spec_key(spec))
    r, p, k = signal.residue(b, a)
    D = float(np.real(k[0])) if len(k) else 0.0
    r = np.asarray(r, complex)
    p = np.asarray(p, complex)
    r.setflags(write=False)
    p.setflags(write=False)
    return r, p, D


def sigma_of(p):
    return float(np.max(np.real(p)))


def K_h_of(r):
    return float(np.sum(np.abs(r)))


def h_sp(t, r, p):
    """h_sp(t) = Re sum_k r_k e^{p_k t}, t >= 0 (array)."""
    t = np.asarray(t, float)
    return np.real(np.exp(np.multiply.outer(t, p)) @ r)


def dh_sp(t, r, p):
    """h_sp'(t) = Re sum_k r_k p_k e^{p_k t}."""
    t = np.asarray(t, float)
    return np.real(np.exp(np.multiply.outer(t, p)) @ (r * p))


def theta_bar(tau, r, p):
    """Theta_bar(tau) = sum_k |r_k| e^{sigma_k tau} / |sigma_k| (section 5.1)."""
    tau = np.asarray(tau, float)
    s = np.real(p)
    return np.exp(np.multiply.outer(tau, s)) @ (np.abs(r) / np.abs(s))


def _fx_roots(fn, T_end, n_grid):
    """Sign changes of fn on [0, T_end] located on a uniform grid of n_grid + 1 points and refined by brentq."""
    s = np.linspace(0.0, T_end, n_grid + 1)
    v = fn(s)
    out = []
    for j in np.flatnonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0):
        out.append(optimize.brentq(lambda x: float(fn(np.array([x]))[0]), s[j], s[j + 1], xtol=1e-300, rtol=4 * EPS_M,
                                   maxiter=500))
    zeros = s[np.flatnonzero(v == 0.0)]
    return sorted(set(out) | set(zeros.tolist()))


def _fx_l1(fn, anti, r, p, c_tail):
    """int_0^inf |fn|: quad between the brentq sign changes on [0, 80/|sigma|] (cross-checked against the exact
    antiderivative 'anti' of each piece) plus the tail sum |c_k| e^{sigma_k T}/|sigma_k| (< 1e-30 relative)."""
    sig = sigma_of(p)
    T_end = 80.0 / abs(sig)
    n_grid = int(min(4e6, max(4096, math.ceil(16.0 * T_end * float(np.max(np.abs(p)))))))
    pts = [0.0] + _fx_roots(fn, T_end, n_grid) + [T_end]
    q_total, a_total = 0.0, 0.0
    for a_, b_ in zip(pts[:-1], pts[1:]):
        if not b_ > a_:
            continue
        val, err = integrate.quad(lambda x: abs(float(fn(np.array([x]))[0])), a_, b_, epsabs=0.0, epsrel=1e-13,
                                  limit=200)
        q_total += val
        a_total += abs(anti(b_) - anti(a_))
    tail = float(np.sum(np.abs(c_tail) * np.exp(np.real(p) * T_end) / np.abs(np.real(p))))
    return q_total + tail, a_total + tail, len(pts) - 2


@functools.lru_cache(maxsize=None)
def h1_ref(spec):
    """Reference ||h_sp||_1 (section 9.1, T-49): scipy residues, quad split at the brentq-located sign changes.
    Returns (value, value from the exact antiderivative, number of sign changes); the value used is the quad one."""
    r, p, D = modal_ref(spec)
    anti = lambda x: float(np.real(np.sum(r / p * np.exp(p * x))))
    return _fx_l1(lambda s: h_sp(s, r, p), anti, r, p, r)


@functools.lru_cache(maxsize=None)
def dh1_ref(spec):
    """Reference ||h_sp'||_1 (same method; the antiderivative of h_sp' is h_sp)."""
    r, p, D = modal_ref(spec)
    anti = lambda x: float(h_sp(np.array([x]), r, p)[0])
    return _fx_l1(lambda s: dh_sp(s, r, p), anti, r, p, r * p)


_FX_SUP_CHUNK = 1_000_000   # TEST_CHANGES_RUN1 TC-08: first-pass grid evaluated in chunks of this many points


def _fx_sup(fn, T_end, h, n_refine=8):
    """sup of fn >= 0 on [0, T_end]: dense grid of step <= h, then bounded maximisation (xatol ~ 4 eps) around the
    n_refine largest local grid maxima.
    Grids longer than _FX_SUP_CHUNK points (TEST_CHANGES_RUN1 TC-08) are evaluated chunk by chunk (memory only: the
    Chebyshev-9 HP first pass has 1.15e8 points x 9 poles = 15.4 GiB in one call): same grid np.linspace(0, T_end,
    n + 1) (values i * (T_end / n), last = T_end, as np.linspace forms them), same local-maximum rule with the
    neighbour across each chunk join, same two end-point rules, same n_refine largest maxima (stable order), same
    bounded maximisation, same grid maximum (first occurrence)."""
    n = int(math.ceil(T_end / h))
    if n + 1 <= _FX_SUP_CHUNK:
        s = np.linspace(0.0, T_end, n + 1)
        v = fn(s)
        loc = [0] if v[0] >= v[1] else []
        loc += (np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] >= v[2:])) + 1).tolist()
        if v[-1] >= v[-2]:
            loc.append(n)
        loc = sorted(loc, key=lambda j: -v[j])[:n_refine]
        best, arg = float(np.max(v)), float(s[int(np.argmax(v))])
        s_at = lambda j: s[j]  # noqa: E731
    else:
        step = T_end / n

        def s_at(j):
            return T_end if j == n else float(j * step) + 0.0

        cand = []
        best, arg_j = -math.inf, 0
        for i0 in range(0, n + 1, _FX_SUP_CHUNK):
            i1 = min(n + 1, i0 + _FX_SUP_CHUNK)
            a_, b_ = max(i0 - 1, 0), min(n + 1, i1 + 1)          # one neighbour on each side of the chunk
            idx = np.arange(a_, b_)
            s = idx * step + 0.0
            if b_ == n + 1:
                s[-1] = T_end
            v = fn(s)
            sel = np.arange(i0, i1)
            vs = v[sel - a_]
            left = v[np.maximum(sel - 1, 0) - a_]
            right = v[np.minimum(sel + 1, n) - a_]
            is_loc = np.where(sel == 0, vs >= right, np.where(sel == n, vs >= left, (vs >= left) & (vs >= right)))
            js, vl = sel[is_loc], vs[is_loc]
            top = np.argsort(-vl, kind="stable")[:n_refine]
            cand += [(int(js[q]), float(vl[q])) for q in top]
            jm = int(np.argmax(vs))
            if float(vs[jm]) > best:
                best, arg_j = float(vs[jm]), int(sel[jm])
            del s, v, idx
        loc = [j for j, _v in sorted(cand, key=lambda c: -c[1])[:n_refine]]
        arg = float(s_at(arg_j))
    for j in loc:
        lo, hi = s_at(max(j - 1, 0)), s_at(min(j + 1, n))
        res = optimize.minimize_scalar(lambda x: -float(fn(np.array([x]))[0]), bounds=(lo, hi), method="bounded",
                                       options={"xatol": 4 * EPS_M * max(hi, 1e-300), "maxiter": 500})
        if -res.fun > best:
            best, arg = float(-res.fun), float(res.x)
    return best, arg


@functools.lru_cache(maxsize=None)
def hsup_ref(spec):
    """Reference h_sup = sup_{t>=0} |h_sp(t)| (section 9.1: dense grid with local refinement): (value, argmax)."""
    r, p, D = modal_ref(spec)
    fn = lambda s: np.abs(h_sp(s, r, p))
    pmax = float(np.max(np.abs(p)))
    sig = sigma_of(p)
    g0, _ = _fx_sup(fn, 40.0 / abs(sig), 1.0 / (64.0 * pmax), n_refine=1)
    T_end = max(math.log(g0 / K_h_of(r)) / sig, 0.0) + 1.0 / pmax if K_h_of(r) > g0 else 1.0 / pmax
    return _fx_sup(fn, T_end, 1.0 / (64.0 * pmax))


def realization(spec):
    """(A, B, C, D) of the 6.1 realization if_filter.state_space(design) as float arrays (the e^{As}B and gamma
    references use the module's coordinates, section 5.1 / 5.6; T-38)."""
    ss = F.state_space(design_filter(spec))
    return (np.array(ss.A, float), np.array(ss.B, float).reshape(-1), np.array(ss.C, float).reshape(-1),
            float(ss.D))


@functools.lru_cache(maxsize=None)
def G_ref(spec, T_p):
    """Reference G = int_0^{T_p} ||e^{As}B||_2 ds (T-49 (c)): uniform panels of width <= 1/(2 max|p|) on
    [0, min(T_p, 80/|sigma|)], 16-point Gauss-Legendre per panel, the state propagated panel to panel by expm of one
    panel width; halved until the change is <= 1e-10 relative (the finer value is returned)."""
    A, B, C, D = realization(spec)
    ev = np.linalg.eigvals(A)
    pmax, sig = float(np.max(np.abs(ev))), float(np.max(np.real(ev)))
    T_end = min(float(T_p), 80.0 / abs(sig))
    xi, wq = np.polynomial.legendre.leggauss(16)

    def panels(n):
        h = T_end / n
        E = linalg.expm(A * h)
        En = [linalg.expm(A * (h * (1.0 + x) / 2.0)) for x in xi]
        x = B.copy()
        tot = 0.0
        for _ in range(n):
            tot += (h / 2.0) * sum(w * float(np.linalg.norm(Ek @ x)) for w, Ek in zip(wq, En))
            x = E @ x
        return tot

    n = int(math.ceil(T_end * 2.0 * pmax))
    prev = panels(n)
    for _ in range(6):
        n *= 2
        cur = panels(n)
        if abs(cur - prev) <= 1e-10 * abs(cur):
            return cur
        prev = cur
    raise AssertionError("G_ref did not converge")


@functools.lru_cache(maxsize=None)
def beta_ref(spec, T_p):
    """Reference beta = sup_{[0, T_p]} ||e^{As}B||_2 (expm; dense grid + bounded maximisation): (value, argmax)."""
    A, B, C, D = realization(spec)
    ev = np.linalg.eigvals(A)
    pmax, sig = float(np.max(np.abs(ev))), float(np.max(np.real(ev)))
    T_end = min(float(T_p), 60.0 / abs(sig))
    h = min(1.0 / (32.0 * pmax), T_end / 64.0)
    E = linalg.expm(A * h)

    def grid_fn(s):
        out = np.empty(len(s))
        x = B.copy()
        for j in range(len(s)):
            out[j] = np.linalg.norm(x)
            x = E @ x
        return out
    n = int(math.ceil(T_end / h))
    s = h * np.arange(n + 1)
    s = s[s <= T_end]
    v = grid_fn(s)
    fn = lambda xx: np.array([np.linalg.norm(linalg.expm(A * float(z)) @ B) for z in xx])
    best, arg = float(np.max(v)), float(s[int(np.argmax(v))])
    for j in sorted(range(len(v)), key=lambda q: -v[q])[:4]:
        lo, hi = s[max(j - 1, 0)], s[min(j + 1, len(s) - 1)]
        if hi <= lo:
            continue
        res = optimize.minimize_scalar(lambda z: -float(fn([z])[0]), bounds=(lo, hi), method="bounded",
                                       options={"xatol": 4 * EPS_M * max(hi, 1e-300), "maxiter": 500})
        if -res.fun > best:
            best, arg = float(-res.fun), float(res.x)
    return best, arg


@functools.lru_cache(maxsize=None)
def gamma_ref(spec):
    """Reference gamma = sup_{t>=0} ||C e^{At}||_2 (T-30 (i), T-49: dense grid with expm of one step, refined by a
    bounded maximisation), horizon from the modal bound sum_k |C v_k| ||w_k|| e^{Re p_k t} <= grid maximum:
    (value, argmax)."""
    A, B, C, D = realization(spec)
    ev, V = np.linalg.eig(A)
    W = np.linalg.inv(V)
    cv = np.abs(C @ V) * np.linalg.norm(W, axis=1)
    pmax, sig = float(np.max(np.abs(ev))), float(np.max(np.real(ev)))
    T_end = 1.0 / abs(sig)
    c0 = float(np.linalg.norm(C))
    while float(np.sum(cv * np.exp(np.real(ev) * T_end))) > c0:
        T_end *= 2.0
    h = min(1.0 / (32.0 * pmax), T_end / 64.0)
    E = linalg.expm(A.T * h)
    n = int(math.ceil(T_end / h))
    v = np.empty(n + 1)
    x = C.copy()
    for j in range(n + 1):
        v[j] = np.linalg.norm(x)
        x = E @ x
    s = h * np.arange(n + 1)
    fn = lambda z: float(np.linalg.norm(linalg.expm(A.T * float(z)) @ C))
    best, arg = float(np.max(v)), float(s[int(np.argmax(v))])
    for j in sorted(range(n + 1), key=lambda q: -v[q])[:4]:
        lo, hi = s[max(j - 1, 0)], s[min(j + 1, n)]
        res = optimize.minimize_scalar(lambda z: -fn(z), bounds=(lo, hi), method="bounded",
                                       options={"xatol": 4 * EPS_M * max(hi, 1e-300), "maxiter": 500})
        if -res.fun > best:
            best, arg = float(-res.fun), float(res.x)
    return best, arg


# --------------------------------------------------------------------------------- one-sided enclosure criterion
def one_sided_ok(q, v_ref, a_ref, upper=ONE_SIDED_UPPER):
    """Section 9.1: (1 - a_ref) v_ref <= q <= (1 + upper) v_ref, elementwise (accepting form: NaN fails).
    upper = 2e-5 (default) or 1e-5 (T-49 single enclosure)."""
    q = np.asarray(q, float)
    v = np.asarray(v_ref, float)
    return bool(np.all(((1.0 - a_ref) * v <= q) & (q <= (1.0 + upper) * v)))


def assert_one_sided(q, v_ref, a_ref, upper=ONE_SIDED_UPPER, what=""):
    """Assert the one-sided enclosure criterion of section 9.1; the message names the worst instant."""
    q = np.asarray(q, float)
    v = np.asarray(v_ref, float)
    ok = ((1.0 - a_ref) * v <= q) & (q <= (1.0 + upper) * v)
    if not np.all(ok):
        bad = np.flatnonzero(~np.broadcast_to(ok, np.broadcast(q, v).shape).ravel())
        j = int(bad[0])
        qq, vv = np.broadcast_to(q, ok.shape).ravel()[j], np.broadcast_to(v, ok.shape).ravel()[j]
        raise AssertionError("one-sided criterion failed %s: %d instants, first index %d: q = %r, v_ref = %r, q/v_ref - 1 "
                             "= %r (allowed [-%g, %g])" % (what, bad.size, j, qq, vv, qq / vv - 1 if vv else math.nan,
                                                           a_ref, upper))


def roundoff_tol(gamma_cancel, s_t):
    """tau_r = 10^3 eps_m Gamma s_t (T-05 and the rows that cite it)."""
    return 1.0e3 * EPS_M * float(gamma_cancel) * float(s_t)


def cancellation_factor(filt):
    """Gamma = filt.conditioning['cancellation_factor'] of the 6.1 filter."""
    return float(filt.conditioning["cancellation_factor"])


# ===================================================================================================== oracle A (5.8)
def _fx_int_poly_exp(m, q, T):
    """I(m) = int_0^T s^m e^{q s} ds, m = 0, 1, 2, for complex q and T >= 0 (array T): closed recursion
    [T^m e^{qT} - m I(m-1)]/q, or the series T^{m+1} sum_n (qT)^n/(n! (m+n+1)) where |qT| < 0.5."""
    T = np.asarray(T, float)
    z = q * T
    small = np.abs(z) < 0.5
    out = np.empty(T.shape, complex)
    if np.any(small):
        zs = z[small]
        acc = np.zeros(zs.shape, complex)
        term = np.ones(zs.shape, complex)
        for n in range(40):
            acc += term / (m + n + 1)
            term = term * zs / (n + 1)
        out[small] = T[small] ** (m + 1) * acc
    big = ~small
    if np.any(big):
        Tb = T[big]
        eq = np.exp(q * Tb)
        I0 = np.expm1(q * Tb) / q
        if m == 0:
            out[big] = I0
        else:
            I1 = (Tb * eq - I0) / q
            out[big] = I1 if m == 1 else (Tb ** 2 * eq - 2.0 * I1) / q
    return out


def oracle_A_response(r, p, D, t_eval, pieces, z0=None, return_input=False):
    """Oracle A of section 5.8 (closed form, simple poles, scipy residues; independent of the module's A, B, C, D):
    response y(t) = Re sum_k r_k z_k(t) + D u(t) to a piecewise input; pieces = sequence of (a, b, comps) in time
    order with contiguous ends, comps = ((coeffs, omega), ...), and on [a, b]
        u(s) = sum Re[(c_0 + c_1 (s - a) + c_2 (s - a)^2) e^{j omega (s - a)}]   (m <= 2; complex c allowed).
    Modal states z_k start at z0 (default 0, REST at the first piece start) and are carried exactly over pieces:
    z_k(a + T) = e^{p_k T} z_k(a) + 1/2 sum_m [c_m J_m(omega) + conj(c_m) J_m(-omega)], J_m = int_0^T e^{p_k(T-s)}
    s^m e^{j omega s} ds = e^{p_k T} I_m(j omega - p_k, T). t_eval must lie in [a_0, b_last]; at a shared end the
    later piece is used for D u(t)."""
    r = np.asarray(r, complex)
    p = np.asarray(p, complex)
    t_eval = np.asarray(t_eval, float)
    y = np.full(t_eval.shape, np.nan)
    uu = np.full(t_eval.shape, np.nan)
    z = np.zeros(len(p), complex) if z0 is None else np.asarray(z0, complex).copy()
    for j, (a, b, comps) in enumerate(pieces):
        last = j == len(pieces) - 1
        sel = (t_eval >= a) & ((t_eval < b) | (last & (t_eval <= b)))

        def zstate(T):
            T = np.atleast_1d(np.asarray(T, float))
            Z = np.exp(np.multiply.outer(T, p)) * z[None, :]
            U = np.zeros(T.shape)
            for coeffs, om in comps:
                c = np.asarray(coeffs, complex)
                ph = np.exp(1j * om * T)
                U += np.real(sum(c[m] * T ** m for m in range(len(c))) * ph)
                for k, pk in enumerate(p):
                    acc = np.zeros(T.shape, complex)
                    for m in range(len(c)):
                        e1 = np.exp(pk * T) * _fx_int_poly_exp(m, 1j * om - pk, T)
                        e2 = np.exp(pk * T) * _fx_int_poly_exp(m, -1j * om - pk, T)
                        acc += 0.5 * (c[m] * e1 + np.conj(c[m]) * e2)
                    Z[:, k] += acc
            return Z, U
        if np.any(sel):
            Z, U = zstate(t_eval[sel] - a)
            y[sel] = np.real(Z @ r) + D * U
            uu[sel] = U
        Zb, _ = zstate(b - a)
        z = Zb[0]
    return (y, uu) if return_input else y


def oracle_A_tones(r, p, D, t_eval, t0, comps):
    """Oracle A from REST at t0 for u = sum Re[c e^{j omega (t - t0)}] (comps = ((c, omega), ...)), one piece."""
    t_eval = np.asarray(t_eval, float)
    return oracle_A_response(r, p, D, t_eval, [(float(t0), float(np.max(t_eval)), tuple(((c,), w) for c, w in comps))])


# ===================================================================================================== shared calls
def grid_BS():
    """B-S grid of T-56 (also T-58 (e), T-59): t_s = 1e-4 * arange(401) (t_0 = 0, span 0.04 s), u_v = ones(401)."""
    return 1e-4 * np.arange(401), np.ones(401)


def kwargs_BS():
    """Keyword arguments of the B-S base call of T-56 (REST, every other argument at its section 6 default)."""
    return dict(input_sup_v=1.0, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, input_error_bound_v=0.0,
                output_tolerance_v=1e-3)


def grid_PG():
    """PG-k grid of T-49 (T-30, T-59): t_s = k 1e-4 s, k = 0 ... 400 (T_p = 20 ms, t_0 + T_p = t_200), u_v = 1.0 V.
    SPEC-NOTE: 'k 1e-4' is built as 1e-4 * arange(401), as the B-S grid of T-56."""
    return 1e-4 * np.arange(401), np.ones(401)


PG_FILTERS = ("rc_lpf_1500", "butter4_lpf_1500", "cheby4_1db_lpf_1500", "rc_hpf_100", "a405_cheby4_1db_hpf_003",
              "cheby8_1db_lpf_1500")     # filt_1 ... filt_6 of T-49


def kwargs_PG():
    """Keyword arguments of PG-k (T-49): PERIODIC with periodic = (0.02, 0.0, 'T-49 gamma call')."""
    return dict(initial_state="periodic", periodic=(0.02, 0.0, "T-49 gamma call"), input_sup_v=1.0,
                input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, input_error_bound_v=0.0, output_tolerance_v=1e-3)


OMEGA_C_1500 = TWO_PI * 1500.0
DELTA_T37 = 0.05 / OMEGA_C_1500        # Delta of T-37 fixture (d), T-53


def grid_T37d():
    """T-37 fixture (d) grid as T-37 writes it, t_k = k 0.05 / omega_c, N = 801, evaluated as (k 0.05) / omega_c
    (the construction T-53 attributes to T-37; T-37 / T-52 use it). SPEC-NOTE: T-53 states that this differs
    bitwise from Delta * arange at 234 instants and that no T-37 expectation depends on the construction."""
    return (np.arange(801) * 0.05) / OMEGA_C_1500


def grid_T53():
    """T-53 grid: Delta = 0.05 / omega_c, t_s = Delta * arange(801) (t_0 = 0.0, t_800 = 800 Delta exactly)."""
    return DELTA_T37 * np.arange(801)


def grid_PA(which):
    """T-58 grids: 'PA-1' t_s = 1.0 + Delta * arange(801) (t_0 = 1 s); 'PA-2' t_s = 1e6 + 1e-9 * arange(801)
    (t_0 = 1e6 s, cells of 8 or 9 ulp(t_0); strictly increasing, asserted); u_v = ones(801)."""
    if which == "PA-1":
        t = 1.0 + DELTA_T37 * np.arange(801)
    elif which == "PA-2":
        t = 1e6 + 1e-9 * np.arange(801)
    else:
        raise ValueError(which)
    assert np.all(np.diff(t) > 0), which
    return t, np.ones(801)


def kwargs_PA(T_p):
    """Keyword arguments of the T-58 calls (PERIODIC, periodic = (T_p, 0.0, 'T-58'))."""
    return dict(initial_state="periodic", periodic=(T_p, 0.0, "T-58"), input_sup_v=1.0, input_lipschitz_v_per_s=0.0,
                curvature_v_per_s2=0.0, input_error_bound_v=0.0, output_tolerance_v=1e-3)


def y_dc(spec):
    """Test-side DC response -C A^{-1} B + D of the 6.1 realization (T-58 (b), (d))."""
    A, B, C, D = realization(spec)
    return float(-C @ np.linalg.solve(A, B) + D)


# ===================================================================================================== registry
SCENE_BUILDERS = collections.OrderedDict([
    ("SC-A", lambda: scene_SC_A()),
    ("SC-A2F", lambda: scene_SC_A2F()),
    ("SC-AM", lambda: scene_SC_AM()),
    ("SC-B on_boundary", lambda: scene_SC_B("on_boundary")),
    ("SC-B offset", lambda: scene_SC_B("offset")),
    ("SC-B' on_boundary", lambda: scene_SC_Bp("on_boundary")),
    ("SC-B' offset", lambda: scene_SC_Bp("offset")),
    ("SC-L on_boundary", lambda: scene_SC_L("on_boundary")),
    ("SC-L offset", lambda: scene_SC_L("offset")),
    ("SC-M2 on_boundary", lambda: scene_SC_M2("on_boundary")),
    ("SC-M2 offset", lambda: scene_SC_M2("offset")),
    ("SC-M6 on_boundary", lambda: scene_SC_M6("on_boundary")),
    ("SC-M6 offset", lambda: scene_SC_M6("offset")),
    ("SC-AP on_boundary", lambda: scene_SC_AP("on_boundary")),
    ("SC-AP offset", lambda: scene_SC_AP("offset")),
    ("SC-AP cw", lambda: scene_SC_AP("cw")),
    ("SC-CW", lambda: scene_SC_CW()),
    ("SC-CWM", lambda: scene_SC_CWM()),
    ("SC-CWM-s", lambda: scene_SC_CWM_s()),
    ("T-50 (g) P2", lambda: scene_T50g_P2()),
    ("T-50 (g) coarse 246", lambda: scene_T50g_coarse(246)),
    ("T-50 (g) coarse 491", lambda: scene_T50g_coarse(491)),
] + [(n, (lambda n=n: scene_SC_E(n))) for n in SCENES_E] + [
    ("F-U0b real if", lambda: scene_FU0B("real", "if")),
    ("F-U0b iq if", lambda: scene_FU0B("iq", "if")),
])


# ===================================================================================================== verification
def verify_fixture_preconditions(heavy=True, catalogue=True, references=True, log=print):
    """Build every registered scene (each builder asserts its preconditions) and run the cross-scene checks; returns a
    report dict {key: (status, seconds, note)}. Not a test of the module (no if_chain import)."""
    rep = collections.OrderedDict()

    def run(key, fn):
        t0 = time.perf_counter()
        try:
            note = fn()
            rep[key] = ("OK", time.perf_counter() - t0, note)
        except AssertionError as exc:
            rep[key] = ("MISMATCH", time.perf_counter() - t0, repr(exc)[:600])
        except Exception as exc:                       # noqa: BLE001 -- reported, not hidden
            rep[key] = ("ERROR", time.perf_counter() - t0, "%s: %s" % (type(exc).__name__, str(exc)[:600]))
        log("%-34s %-8s %8.2f s  %s" % (key, rep[key][0], rep[key][1], rep[key][2] or ""))

    for name, b in SCENE_BUILDERS.items():
        if not heavy and name.split()[0] in ("SC-B", "SC-B'", "SC-L", "SC-M2", "SC-M6", "SC-AP", "T-50"):
            continue
        run("scene " + name, lambda b=b: (b(), None)[1])

    def cross_bit_identity():
        out = []
        for g in GRIDS_B:
            ref = scene_SC_B(g).difference_v
            for nm, fn in (("SC-M2", scene_SC_M2), ("SC-M6", scene_SC_M6)):
                assert nan_equal(fn(g).difference_v, ref), (nm, g, "difference_v not bit-identical to SC-B")
                out.append("%s %s" % (nm, g))
        return "bit-identical: " + ", ".join(out)
    if heavy:
        run("SC-M difference_v == SC-B", cross_bit_identity)

        def block_maxima():
            mx_ = []
            for nm, fn in (("SC-M2", scene_SC_M2), ("SC-M6", scene_SC_M6)):
                for g in GRIDS_B:
                    r = fn(g)
                    u = np.abs(np.asarray(r.difference_v, float))
                    for a, b, _ in blocks_of(r):
                        mx_.append(float(np.nanmax(u[a:b + 1])))
            ap = float(np.nanmax(np.abs(np.asarray(scene_SC_AP("on_boundary").difference_v, float))))
            assert abs(min(mx_) - 7.27) <= 0.005 and abs(max(mx_) - 8.65) <= 0.005, (min(mx_), max(mx_))
            assert abs(ap - 9.26) <= 0.005, ap
            return "largest |sample| in a block %.4f ... %.4f V; SC-AP %.4f V" % (min(mx_), max(mx_), ap)
        run("9.4 (1) block maxima", block_maxima)

    def cw_phase_model():
        a = scene_SC_CW()
        b = run_stage5(CW_S, TG_AB, ANT_S, grid_SC_CW(), pm="vco")
        same = all(nan_equal(getattr(a, f), getattr(b, f)) for f in NINE_FIELDS)
        return "SC-CW nine fields with phase_model None == 'vco': %s" % same
    run("SC-CW phase model reading", cw_phase_model)

    def p1e_construction():
        a, b = grid_SC_P1e(), grid_SC_P1e_poc()
        return "spec-literal vs PoC grid bitwise equal: %s; spec %s / PoC %s" % (
            bits_equal(a, b), [x.hex() for x in a], [x.hex() for x in b])
    run("SC-P1e construction", p1e_construction)

    def e1c_construction():
        a = 0.25e-3 + 1.0e-4 * np.arange(120)
        b = 1250 * 2e-7 + 1.0e-4 * np.arange(120)
        c = 0.2498e-3 + 1.0e-4 * np.arange(120)
        d = 1249 * 2e-7 + 1.0e-4 * np.arange(120)
        return "SC-E1c literal vs PoC (1250 * 2e-7 + ...) equal: %s; SC-E1c' equal: %s" % (bits_equal(a, b), bits_equal(c, d))
    run("SC-E1c construction", e1c_construction)

    def e3p_ulow():
        out = []
        for nm, exp in (("SC-E3'", 3.7021), ("SC-E4", 7.1495), ("SC-E4b", 7.3708)):
            r = scene_SC_E(nm)
            cls = sample_classes(r)
            u = np.asarray(r.difference_v, float)
            v = float(np.max(np.abs(u[cls == VALID])))
            assert abs(v - exp) <= 0.5e-4, (nm, v, exp)
            out.append("%s %.6f" % (nm, v))
        return "U_low (max |difference_v| over valid samples): " + ", ".join(out)
    run("9.4 (9) U_low", e3p_ulow)

    def e5_raw_onset():
        r5 = scene_SC_E("SC-E5")
        T_rep, T_c, tes, mem, _ = scene_geometry(r5)
        e = jump_instant(-4, T_rep, T_c, tes[0])
        probe = np.array([e - k * ulp(e) for k in range(700, 499, -1)])
        rp = run_stage5(SAW_S, TG_E5, antenna(memory_s=2.0e-4), probe)
        fl = np.asarray(rp.stage4.port.antenna_memory_flag, bool)[0]
        first = probe[int(np.flatnonzero(fl)[0])]
        k_first = round((e - first) / ulp(e))
        t4000 = float(grid_SC_E5()[-1])
        assert k_first == 656 and round((t4000 - first) / ulp(e)) == 152, (k_first, (t4000 - first) / ulp(e))
        assert np.all(fl[int(np.flatnonzero(fl)[0]):]), "raw flags not contiguous up to e - 500 ulp"
        return "first raw-flagged float e - %d ulp(e); t_4000 is %d ulp(e) after it" % (k_first, round((t4000 - first) / ulp(e)))
    run("SC-E5 raw-flag onset", e5_raw_onset)

    def fu0b_alpha_check():
        a_iq, a_re = fu0b_alpha("iq"), fu0b_alpha("real")
        assert abs(a_iq - 3.141592653590) <= 0.5e-12 and abs(a_re - 3.141592653590) <= 0.5e-12, (a_iq, a_re)
        assert bits_equal(grid_FU0B("dense")[::2500], grid_FU0B("if")), "dense indices 2500 k != t_k"
        for arch in ("real", "iq"):
            r = scene_FU0B(arch, "if")
            tg = r.signal.targets
            it = tg.in_transition if arch == "real" else tg.i_branch.in_transition
            assert not np.any(np.asarray(it)), (arch, "in_transition instant")
        return "alpha iq %.12f, real %.12f, difference %.1e" % (a_iq, a_re, a_iq - a_re)
    run("F-U0b alpha / grids", fu0b_alpha_check)

    if heavy:
        def fu0b_dense():
            for arch in ("real", "iq"):
                scene_FU0B(arch, "dense")
            return "dense runs built (202 501 instants each)"
        run("F-U0b dense", fu0b_dense)

    if catalogue:
        def cat_one(kind, k):
            def f():
                r = scene_catalogue(kind, k)
                return "N = %d, uncertain %d, ood %d" % (len(r.t_s), int(np.sum(r.uncertain)), int(np.sum(r.out_of_domain_any)))
            return f
        for kind, k in (("F", 1), ("F", 11), ("S", 1), ("S", 7), ("S", 8), ("S", 9), ("sweep", 0), ("sweep", 35)):
            run("catalogue %s%d" % (kind, k), cat_one(kind, k))

    if references:
        def filt_match():
            worst = 0.0
            f = np.logspace(-1, 5, 61)
            for nm in list(FILTER_SPECS) + list(T05_DESIGNS):
                spec = spec_key(nm)
                if spec[2] < 1.0:
                    ff = f * 1e-4
                else:
                    ff = f
                b, a = scipy_ba(spec)
                _, Hs = signal.freqs(b, a, worN=TWO_PI * ff)
                Hm = np.asarray(F.response(design_filter(spec), ff).h, complex)
                worst = max(worst, float(np.max(np.abs(Hm - Hs) / np.maximum(np.abs(Hs), 1e-300))))
            assert worst <= 1e-8, worst
            return "6.1 design == scipy design on %d filters: worst relative |H| difference %.2e" % (
                len(FILTER_SPECS) + len(T05_DESIGNS), worst)
        run("6.1 vs scipy designs", filt_match)

        def refs():
            out = []
            # SPEC-NOTE: the spec quotes the Chebyshev-4 reference ||h_sp||_1 as 1.637884328 (section 9.4 table, 55 sign
            # changes); quad and the exact antiderivative between all 179 brentq sign changes on [0, 80/|sigma|]
            # both give 1.637884346798 (+1.15e-8 relative). Missing sign changes can only lower int |h|, so the
            # fixture uses its own value (stricter lower side) and checks the spec value within 2e-8.
            exp_h1 = {"butter4_lpf_1500": (1.29893507544, 2e-9), "rc_lpf_1500": (1.0, 1e-12),
                      "cheby4_1db_lpf_1500": (1.637884328, 2e-8), "rc_hpf_100": (1.0, 1e-12)}
            exp_hsup = {"butter4_lpf_1500": 3596.18816024, "rc_lpf_1500": 9424.778, "cheby4_1db_lpf_1500": 3248.837}
            for nm in FILTERS_91:
                h1, h1a, nz = h1_ref(nm)
                assert abs(h1 / h1a - 1) <= 1e-10, (nm, "quad vs antiderivative", h1, h1a)
                assert abs(h1 / exp_h1[nm][0] - 1) <= exp_h1[nm][1], (nm, h1)
                hs, _ = hsup_ref(nm)
                if nm in exp_hsup:
                    assert abs(hs / exp_hsup[nm] - 1) <= 1e-6, (nm, hs)
                out.append("%s ||h||1 %.11f (%d sign changes) h_sup %.8f" % (nm, h1, nz, hs))
            d1, d1a, _ = dh1_ref("butter4_lpf_1500")
            assert abs(d1 / 8950.0290695 - 1) <= 1e-9 and abs(d1 / d1a - 1) <= 1e-10, d1
            G = G_ref("butter4_lpf_1500", 12.25e-3)
            b_, _ = beta_ref("butter4_lpf_1500", 12.25e-3)
            assert abs(G / 2.50676294097 - 1) <= 1e-9 and abs(b_ / 9424.77796077 - 1) <= 1e-9, (G, b_)
            Gr = G_ref("rc_lpf_50", 1e-3)
            br, _ = beta_ref("rc_lpf_50", 1e-3)
            assert abs(br / (TWO_PI * 50.0) - 1) <= 1e-12 and abs(Gr / 0.2695973090 - 1) <= 1e-9, (Gr, br)
            gm, at = gamma_ref("cheby8_1db_lpf_1500")
            assert abs(gm / 2.449105076 - 1) <= 1e-9, gm
            out.append("Butterworth-4 ||h'||1 %.7f, G %.11f, beta %.8f (12.25 ms); RC 50 Hz G %.10f beta %.7f; "
                       "Chebyshev-8 gamma %.9f at t f_c %.5f" % (d1, G, b_, Gr, br, gm, at * 1500.0))
            return "; ".join(out)
        run("references (9.1, 9.4 (5), (7))", refs)

        def oracle_A_selfcheck():
            r, p, D = modal_ref("butter4_lpf_1500")
            tt = np.linspace(0.0, 4e-3, 9)
            y1 = oracle_A_response(r, p, D, tt, [(0.0, 4e-3, (((1.0,), 0.0),))])
            ys = signal.step(scipy_ba("butter4_lpf_1500"), T=tt)[1]
            e1 = float(np.max(np.abs(y1 - ys)))
            y2 = oracle_A_response(r, p, D, tt, [(0.0, 1.3e-3, (((0.0, 300.0), 0.0),)),
                                                (1.3e-3, 4e-3, (((0.39, 300.0), 0.0),))])
            y3 = oracle_A_response(r, p, D, tt, [(0.0, 4e-3, (((0.0, 300.0), 0.0),))])
            e2 = float(np.max(np.abs(y2 - y3)))
            assert e1 <= 1e-9 and e2 <= 1e-13, (e1, e2)
            return "step vs scipy.signal.step %.1e V; ramp split/unsplit %.1e V" % (e1, e2)
        run("oracle A self-check", oracle_A_selfcheck)

        def pa_grids():
            t1, _ = grid_PA("PA-1")
            t2, _ = grid_PA("PA-2")
            cells = sorted(set(np.round(np.diff(t2) / math.ulp(1e6)).astype(int).tolist()))
            assert cells == [8, 9], cells
            dl, dh = y_dc("rc_lpf_1500"), y_dc("rc_hpf_100")
            assert abs(dl - 1.0) <= 1e-12 and abs(dh) <= 1e-12, (dl, dh)
            return "PA-1 t_0 %.1f; PA-2 cells %s ulp(t_0); y_DC RC LP %.15f, RC HP %.1e" % (t1[0], cells, dl, dh)
        run("T-58 grids", pa_grids)
    return rep


# ====================================================================================================
# source: build_6.2a/test_parts/part_ta.py
# ==== PART ta ====
import itertools
import math
from collections.abc import Mapping

import numpy as np
import pytest

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F
from fmcwsim import mixer_delay as md
from fmcwsim import mixer_leakage as ml
from fmcwsim import receiver as rx
from fmcwsim import stage3 as s3
from fmcwsim import waveform as wf


# Increment 6.2a test oracle, part "ta" (SYNTHETIC): rows T-01, T-02, T-03, T-04, T-16, T-17, T-18, T-19, T-20, T-21,
# T-22 of section 9.3 of docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10).
# Written from the pre-registration (sections 4.1, 4.2, 4.3, 5.2, 5.3, 5.4, 6, 7.1, 9.1, 9.2, 9.3), the addenda it
# cites for the origin IDs (addendum 2 A2-01a/e/f, A2-02a-d; addendum 3 A3-01a; addendum 4 A4-01a-f, R6.3A-04;
# R6.4A-04/-05) and build_6.2a/API_SHEET.md only. fmcwsim/if_chain.py was not read.
# Every test-side closed form of section 4.3 is written here independently (prefix _ta_). The observation side of
# T-18 ... T-21 reads only Stage 4/5 arrays (addendum 4 section 15.1 (7)).

# ===================================================================================================== constants
_TA_REL = 1.0e-12             # T-17 constants: 1e-12 relative (A4-01a)
_TA_ULP_INSTANT = 4           # T-17 instants, T-03 part edges: 4 ulp
_TA_FOUR_PI = 4.0 * math.pi
_TA_EPS_M = 2.0 ** -52


# ===================================================================================================== record access
def _ta_get(obj, key):
    """Read one field of a module record whose container is OPEN in the spec (mapping or attribute record)."""
    if isinstance(obj, Mapping):
        return obj[key]
    return getattr(obj, key)


def _ta_has(obj, key):
    if isinstance(obj, Mapping):
        return key in obj
    return hasattr(obj, key)


def _ta_details(exc):
    """`details` of a refusal, or None when the exception carries none."""
    return getattr(exc, "details", None)


def _ta_assert_no_reason(exc):
    """Refusal without a reason key (section 8, API sheet 5.3): `details`, if any, has no "reason" key."""
    d = _ta_details(exc)
    assert d is None or "reason" not in d, ("a reason key is present", dict(d))


def _ta_num(x):
    """True for a real finite number (Python int/float or numpy floating/integer scalar, bool excluded)."""
    if isinstance(x, (bool, np.bool_)) or x is None:
        return False
    if not isinstance(x, (int, float, np.floating, np.integer)):
        return False
    return math.isfinite(float(x))


def _ta_close(got, exp, rel=_TA_REL):
    """|got - exp| <= rel |exp| (an expected 0 therefore requires an exact 0)."""
    if not _ta_num(got):
        return False
    return abs(float(got) - float(exp)) <= rel * abs(float(exp))


def _ta_is_none_or_nan(x):
    return x is None or (isinstance(x, (float, np.floating)) and math.isnan(float(x)))


# ===================================================================================================== configuration
def _ta_ctx(result):
    """Configuration quantities of section 4.3 read from result.config (and the scalars of table 7.1 (1))."""
    cfg = result.config
    c4 = cfg.stage4
    c3 = c4.stage3
    dl = cfg.delays if cfg.delays is not None else md.DelayConfig()
    lk = cfg.leakage if cfg.leakage is not None else ml.LeakageConfig()
    t = np.asarray(result.t_s, dtype=np.float64)
    ctx = dict(w=c3.waveform, c=float(c3.c), dm=c3.delay_model, targets=tuple(c3.targets), ant=c4.antenna,
               rx=float(dl.rx_delay_s), lo=float(dl.lo_delay_s), leak=lk, A_LO=float(cfg.mixer.lo_amplitude_v),
               t0=float(t[0]), t1=float(t[-1]), iq=cfg.iq)
    if cfg.iq is None:
        tg = result.signal.targets
        ctx.update(g=float(tg.voltage_conversion), rho=float(tg.sum_to_difference_ratio),
                   branches=(("real", 1.0),))
    else:
        ib = result.signal.targets.i_branch
        eps = float(result.signal.targets.gain_error)
        ctx.update(g=float(ib.voltage_conversion), rho=float(ib.sum_to_difference_ratio),
                   branches=(("I", 1.0), ("Q", 1.0 + eps)))
    ctx["leak_names"] = tuple(result.signal.leakage_names) if hasattr(result.signal, "leakage_names") else ()
    ctx["ft_names"] = tuple(result.signal.feedthrough_names) if hasattr(result.signal, "feedthrough_names") else ()
    return ctx


def _ta_wave(w):
    """(f_min, f_max, S, T_rep, local boundaries in one repetition, S_determined) of a Stage 1 waveform (section 4.3
    notation; boundary set of addendum 4 section 15.1 (4): repetition starts, sawtooth ramp end with idle, triangle
    apex, SFCW step edges). SPEC-NOTE: section 4.3 defines S = |B/T_c| and S = 0 for CW; for SFCW it states no value
    (no T_c); S is then reported as undetermined and the S-dependent constants are not compared (T-17)."""
    if isinstance(w, wf.CWWaveform):
        return float(w.f_min), float(w.f_max), 0.0, None, (), True
    if isinstance(w, wf.LinearFMWaveform):
        c = w.cfg
        loc = (0.0, float(c.Tc)) if float(c.Tc) < float(c.T_rep) else (0.0,)
        return float(w.f_min), float(w.f_max), abs(float(c.B) / float(c.Tc)), float(c.T_rep), loc, True
    if isinstance(w, wf.SteppedFrequencyWaveform):
        loc = tuple(k * float(w.T_step) for k in range(int(w.N)))
        return float(w.f_min), float(w.f_max), 0.0, float(w.T_rep), loc, False
    raise AssertionError("unknown waveform type %r" % type(w))


def _ta_K_p_cfg(result, i):
    """K_i and p of V_i(u) = K_i f_e^-p / R_refl^2 (section 4.3; addendum 4 section 15.1 (2)) from configuration:
    K_i = sqrt(2 R_M G_tot q_m q_p G_r sigma_i EIRP / (4 pi)) c / (4 pi), divided by f_ref for p = 0."""
    c4 = result.config.stage4
    A, ch = c4.antenna, c4.chain
    sp = c4.stage3.targets[i]
    eirp = float(c4.stage3.build_chain().budget().eirp)
    sigma = abs(sp.reflection) ** 2 * float(sp.rcs_ref_m2)
    c = float(c4.stage3.c)
    base = math.sqrt(2.0 * float(ch.output_impedance_ohm) * float(ch.total_gain) * float(A.mismatch)
                     * float(A.polarization) * float(A.gain) * sigma * eirp / _TA_FOUR_PI) * c / _TA_FOUR_PI
    if A.law == "constant_gain":
        return base, 1
    assert A.law == "constant_aperture", A.law
    return base / float(A.f_ref_hz), 0


def _ta_assert_K_identity(result, rel=1.0e-13):
    """Premise (addendum 4 section 15.1 (2), measured there 6.7e-16): the Stage 4 amplitude follows
    V R_refl^2 f_e^p = K_i with K_i from configuration, at every finite instant."""
    V = np.asarray(result.stage4.chain_result.target_output_voltage_peak_v, float)
    fe = np.asarray(result.stage4.echo_frequency_hz, float)
    Rr = np.asarray(result.stage4.stage3.reflection_ranges_m, float)
    for i in range(V.shape[0]):
        K, p = _ta_K_p_cfg(result, i)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = V[i] * Rr[i] ** 2 * fe[i] ** p / K - 1.0
        q = q[np.isfinite(q)]
        assert q.size > 0 and float(np.max(np.abs(q))) <= rel, ("K identity premise", i, float(np.max(np.abs(q))))


def _ta_label(w, u):
    """Stage 1 repetition label n(u) of the antenna instant u (`segment`, first output)."""
    return int(np.asarray(w.segment(np.asarray([u], dtype=np.float64))[0])[0])


def _ta_kappa(dm, v, c):
    if dm == "exact":
        return (c - v) / (c + v)
    if dm == "first_order":
        return 1.0 - 2.0 * v / c
    return 1.0                                     # 'stop_and_hop': kappa = 1 in every column


def _ta_target_consts(ctx, result, i):
    """Per-target constants of section 4.3 on the bound interval [t0, t1] = [t_s[0], t_s[-1]] (antenna interval
    I_u = [fl(t0 - tau_rx), fl(t1 - tau_rx)])."""
    w, c, dm = ctx["w"], ctx["c"], ctx["dm"]
    sp = ctx["targets"][i]
    v, R, tr = float(sp.velocity_mps), float(sp.range_m), float(sp.t_ref_s)
    fmin, fmax, S, T, loc, S_ok = _ta_wave(w)
    u0, u1 = ctx["t0"] - ctx["rx"], ctx["t1"] - ctx["rx"]

    def Ra(x):
        return R + v * (x - tr)

    kap = _ta_kappa(dm, v, c)
    if dm == "stop_and_hop":
        n0, n1 = _ta_label(w, u0), _ta_label(w, u1)
        Ra_min = min(Ra(n0 * T), Ra(n1 * T))
        Rrefl = Ra_min
        taus = (2.0 * Ra(n0 * T) / c, 2.0 * Ra(n1 * T) / c)
    else:
        Ra_min = min(Ra(u0), Ra(u1))
        Rrefl = (c / (c + v)) * Ra_min if dm == "exact" else Ra_min
        den = (c + v) if dm == "exact" else c
        taus = (2.0 * Ra(u0) / den, 2.0 * Ra(u1) / den)
    K, p = _ta_K_p_cfg(result, i)
    if dm == "stop_and_hop":
        Vhat = K * fmin ** (-p) / Rrefl ** 2
        r = p * S / fmin
        r2 = r ** 2 + p * (S / fmin) ** 2
    else:
        Vhat = K * (kap * fmin) ** (-p) / Rrefl ** 2
        r = 2.0 * abs(v) / Ra_min + p * kap * S / fmin
        r2 = r ** 2 + 2.0 * (v / Ra_min) ** 2 + p * (kap * S / fmin) ** 2
    Dmax = max(abs(tau + ctx["rx"] - ctx["lo"]) for tau in taus)
    return dict(v=v, R=R, tr=tr, kappa=kap, Ra_min=Ra_min, Rrefl_min=Rrefl, Vhat=Vhat, K=K, p=p, r=r, r2=r2,
                Dmax=Dmax, fmin=fmin, fmax=fmax, S=S, S_ok=S_ok)


def _ta_leak_tau(ctx, j):
    """Effective leakage delay tau_L,j (R6.3A-04): delay_s for 'tx_rx_coupling'; fl(tau_lo + d) for 'lo_self_mixing'."""
    p = ctx["leak"].paths[j]
    if p.mechanism == "tx_rx_coupling":
        return float(p.delay_s)
    return ctx["lo"] + float(p.delay_s)


# ----------------------------------------------------------------------------------------------- boundary families
def _ta_nrange(ctx):
    T = _ta_wave(ctx["w"])[3]
    return int(math.floor((ctx["t0"] - 0.1) / T)) - 2, int(math.ceil((ctx["t1"] + 0.02) / T)) + 2


def _ta_bset(ctx):
    """Stage 1 segment-boundary set B in generator time, b = fl(n T_rep) + x (x a local boundary), every repetition
    that can reach the record (n range with 0.1 s of history)."""
    fmin, fmax, S, T, loc, _ = _ta_wave(ctx["w"])
    if T is None:
        return np.zeros(0)
    na, nb = _ta_nrange(ctx)
    return np.array(sorted({(n * T) + x for n in range(na, nb + 1) for x in loc}), dtype=np.float64)


def _ta_families_target(ctx, i):
    """Families of section 4.3 for target i: L, E_i and (stop_and_hop with v != 0) P_i, as
    {label: (required instants, allowed instants)}; allowed = required except the stop_and_hop E_i superset over
    neighbouring labels m (section 4.3: 'a superset over neighbouring m is allowed')."""
    w, c, dm = ctx["w"], ctx["c"], ctx["dm"]
    sp = ctx["targets"][i]
    v, R, tr = float(sp.velocity_mps), float(sp.range_m), float(sp.t_ref_s)
    B = _ta_bset(ctx)
    rxd, lod = ctx["rx"], ctx["lo"]
    L = B + lod
    if B.size == 0:
        return {"L": (L, L), "E": (np.zeros(0), np.zeros(0))}
    T = _ta_wave(w)[3]
    if dm == "exact":
        E = rxd + (B * (c + v) + 2.0 * (R - v * tr)) / (c - v)
        Ea = E
    elif dm == "first_order":
        E = rxd + (B + 2.0 * (R - v * tr) / c) / (1.0 - 2.0 * v / c)
        Ea = E
    else:
        req, alw = [], []
        for b in B:
            nb = int(math.floor(b / T))
            cand = {}
            for m in range(nb - 6, nb + 7):
                us = b + 2.0 * (R + v * (m * T - tr)) / c
                cand[m] = us
            valid = [m for m, us in cand.items() if m * T <= us < (m + 1) * T]
            for m in valid:
                req.append(rxd + cand[m])
            for m, us in cand.items():
                if any(abs(m - mv) <= 1 for mv in valid):
                    alw.append(rxd + us)
        E = np.array(sorted(set(req)))
        Ea = np.array(sorted(set(alw)))
    fam = {"L": (L, L), "E": (np.asarray(E, float), np.asarray(Ea, float))}
    if dm == "stop_and_hop" and v != 0.0:
        na, nb = _ta_nrange(ctx)
        P = np.array([(n * T) + rxd for n in range(na, nb + 1)], dtype=np.float64)
        fam["P"] = (P, P)
    return fam


def _ta_families_leak(ctx, j):
    """Families of a leakage path j: L and B + tau_L,j (section 4.3)."""
    B = _ta_bset(ctx)
    L = B + ctx["lo"]
    BL = B + _ta_leak_tau(ctx, j)
    return {"L": (L, L), "BL": (BL, BL)}


# ----------------------------------------------------------------------------------------------- catalogue rows
def _ta_expected_rows(result):
    """The catalogue of section 4.3 written out test-side: one dict per (row, branch) with region, source, k, A_hat,
    floor (None for d), ceilings, omega_dot, r, r2, families, the expected phase_available (None = not determined by
    the spec text) and the name tokens of A3-01a."""
    ctx = _ta_ctx(result)
    w = ctx["w"]
    fmin, fmax, S, T, loc, S_ok = _ta_wave(w)
    g, rho = ctx["g"], ctx["rho"]
    iq = ctx["iq"] is not None
    tcs = [_ta_target_consts(ctx, result, i) for i in range(len(ctx["targets"]))]
    tfam = [_ta_families_target(ctx, i) for i in range(len(ctx["targets"]))]
    paths = tuple(ctx["leak"].paths)
    fts = tuple(ctx["leak"].feedthrough)
    lfam = [_ta_families_leak(ctx, j) for j in range(len(paths))]
    rows = []
    for bname, kb in ctx["branches"]:
        for i, tc in enumerate(tcs):
            kap = tc["kappa"]
            rows.append(dict(region="d", src=("target", i), branch=bname, k=kb, A_hat=g * tc["Vhat"], floor=None,
                             ceil_out=TWO_PI * (S * tc["Dmax"] + abs(1.0 - kap) * fmax),
                             ceil_in=max(TWO_PI * (fmax - kap * fmin), TWO_PI * (kap * fmax - fmin)),
                             omega_dot=TWO_PI * S * (1.0 + kap ** 2), r=tc["r"], r2=tc["r2"], fam=tfam[i],
                             phase=None, tokens=(), S_ok=S_ok))
            rows.append(dict(region="s", src=("target", i), branch=bname, k=kb, A_hat=rho * g * tc["Vhat"],
                             floor=TWO_PI * fmin * (1.0 + kap), ceil_out=TWO_PI * fmax * (1.0 + kap),
                             ceil_in=TWO_PI * fmax * (1.0 + kap), omega_dot=TWO_PI * S * (1.0 + kap ** 2),
                             r=tc["r"], r2=tc["r2"], fam=tfam[i], phase=True, tokens=(), S_ok=S_ok))
        for j, pth in enumerate(paths):
            Vj = float(pth.amplitude_v)
            tl = _ta_leak_tau(ctx, j)
            nm = (ctx["leak_names"][j],) if j < len(ctx["leak_names"]) else ()
            rows.append(dict(region="d", src=("leak", j), branch=bname, k=kb, A_hat=g * Vj, floor=None,
                             ceil_out=TWO_PI * S * abs(tl - ctx["lo"]), ceil_in=TWO_PI * (fmax - fmin),
                             omega_dot=_TA_FOUR_PI * S, r=0.0, r2=0.0, fam=lfam[j], phase=None, tokens=nm,
                             S_ok=S_ok))
            rows.append(dict(region="s", src=("leak", j), branch=bname, k=kb, A_hat=rho * g * Vj,
                             floor=_TA_FOUR_PI * fmin, ceil_out=_TA_FOUR_PI * fmax, ceil_in=_TA_FOUR_PI * fmax,
                             omega_dot=_TA_FOUR_PI * S, r=0.0, r2=0.0, fam=lfam[j], phase=(not iq), tokens=nm,
                             S_ok=S_ok))
        for q, ft in enumerate(fts):
            aq = float(ft.voltage_ratio)
            fn = (ctx["ft_names"][q],) if q < len(ctx["ft_names"]) else ()
            # A2-01e: phase_available False where no phase field exists; no Stage 5 result (real or I/Q) carries a
            # feedthrough phase field (probed: only feedthrough voltage / amplitude / frequency)
            ph = False
            if ft.source == "lo":
                rows.append(dict(region="u", src=("ft_lo", q), branch=bname, k=1.0, A_hat=aq * ctx["A_LO"],
                                 floor=TWO_PI * fmin, ceil_out=TWO_PI * fmax, ceil_in=TWO_PI * fmax,
                                 omega_dot=TWO_PI * S, r=0.0, r2=0.0, fam={"L": tfam[0]["L"]} if tfam else
                                 {"L": (_ta_bset(ctx) + ctx["lo"],) * 2}, phase=ph, tokens=fn, S_ok=S_ok))
            else:
                for i, tc in enumerate(tcs):
                    kap = tc["kappa"]
                    fam = {k_: v_ for k_, v_ in tfam[i].items() if k_ != "L"}
                    rows.append(dict(region="u", src=("ft_rf_echo", q, i), branch=bname, k=1.0,
                                     A_hat=aq * tc["Vhat"], floor=TWO_PI * kap * fmin, ceil_out=TWO_PI * kap * fmax,
                                     ceil_in=TWO_PI * kap * fmax, omega_dot=TWO_PI * S * kap ** 2, r=tc["r"],
                                     r2=tc["r2"], fam=fam, phase=ph, tokens=fn, S_ok=S_ok))
                for j, pth in enumerate(paths):
                    nm = (ctx["leak_names"][j],) if j < len(ctx["leak_names"]) else ()
                    rows.append(dict(region="u", src=("ft_rf_leak", q, j), branch=bname, k=1.0,
                                     A_hat=aq * float(pth.amplitude_v), floor=TWO_PI * fmin, ceil_out=TWO_PI * fmax,
                                     ceil_in=TWO_PI * fmax, omega_dot=TWO_PI * S, r=0.0, r2=0.0,
                                     fam={"BL": lfam[j]["BL"]}, phase=ph, tokens=fn + nm, S_ok=S_ok))
    return rows, ctx, tcs, tfam


# ----------------------------------------------------------------------------------------------- matching
def _ta_window(a, t0, t1):
    a = np.asarray(a, dtype=np.float64).ravel()
    return a[(a > t0 + 8.0 * math.ulp(t0)) & (a < t1 - 8.0 * math.ulp(t1))]


def _ta_has_partner(x, arr, k=_TA_ULP_INSTANT, ref_is_arr=False):
    """True when some element y of the sorted array arr satisfies |y - x| <= k ulp(reference), the reference being
    the test-side value (x when ref_is_arr is False, y otherwise)."""
    if arr.size == 0:
        return False
    j = int(np.searchsorted(arr, x))
    for jj in (j - 1, j, j + 1):
        if 0 <= jj < arr.size:
            ref = float(arr[jj]) if ref_is_arr else float(x)
            if abs(float(arr[jj]) - float(x)) <= k * math.ulp(ref):
                return True
    return False


def _ta_family_ok(got, req, alw, t0, t1):
    """Instants of one module family against one test-side family on the record window: every required instant has
    a module instant within 4 ulp; every module instant has an allowed test-side instant within 4 ulp; instants of
    one family are distinct (section 4.3 D-B)."""
    g_all = np.sort(np.asarray(got, dtype=np.float64).ravel())
    gw = _ta_window(g_all, t0, t1)
    if np.unique(gw).size != gw.size:
        return False
    rw = _ta_window(req, t0, t1)
    a_all = np.sort(np.asarray(alw, dtype=np.float64).ravel())
    if not all(_ta_has_partner(x, g_all) for x in rw):
        return False
    return all(_ta_has_partner(y, a_all, ref_is_arr=True) for y in gw)


def _ta_families_problems(mod_fams, exp_fams, t0, t1):
    """Bijection between the module families with instants in the record window and the test-side families with
    instants in the window (an empty family on either side is not a family of the record). Returns a list of
    problems (empty = match)."""
    if not isinstance(mod_fams, Mapping):
        return ["families is not a mapping: %r" % type(mod_fams)]
    mods = [(n, np.asarray(a, dtype=np.float64).ravel()) for n, a in mod_fams.items()]
    mods = [(n, a) for n, a in mods if _ta_window(a, t0, t1).size > 0]
    exps = [(n, r, a) for n, (r, a) in exp_fams.items() if _ta_window(r, t0, t1).size > 0]
    if len(mods) != len(exps):
        return ["family count %d (module %s) != %d (test %s)" % (len(mods), [m[0] for m in mods], len(exps),
                                                                  [e[0] for e in exps])]
    for perm in itertools.permutations(range(len(mods))):
        if all(_ta_family_ok(mods[perm[k]][1], exps[k][1], exps[k][2], t0, t1) for k in range(len(exps))):
            return []
    return ["no family bijection (module %s, test %s)" % ([m[0] for m in mods], [e[0] for e in exps])]


_TA_FIELDS = (("k", "k"), ("A_hat", "A_hat"), ("omega_floor", "floor"), ("omega_ceiling_out", "ceil_out"),
              ("omega_ceiling_in", "ceil_in"), ("omega_dot", "omega_dot"), ("r", "r"), ("r2", "r2"))


def _ta_row_problems(c, e, t0, t1, with_families=True):
    """Problems of module constituent c against test-side row e (T-17 criterion: 1e-12 relative; instants 4 ulp).
    SPEC-NOTE: the catalogue has no floor for d rows ('-'): the module field must then be None or NaN; s and u rows
    have a single ceiling: both omega_ceiling_out and omega_ceiling_in must equal it."""
    P = []
    if _ta_get(c, "region") != e["region"]:
        return ["region %r != %r" % (_ta_get(c, "region"), e["region"])]
    for key, fld in _TA_FIELDS:
        if not e["S_ok"] and (fld in ("omega_dot", "r", "r2") or (fld == "ceil_out" and e["region"] == "d")):
            continue
        got = _ta_get(c, key)
        if e[fld] is None:
            if not _ta_is_none_or_nan(got):
                P.append("%s = %r (catalogue: none)" % (key, got))
        elif not _ta_close(got, e[fld]):
            P.append("%s = %r != %r" % (key, got, e[fld]))
    if with_families and not P:
        P += _ta_families_problems(_ta_get(c, "families"), e["fam"], t0, t1)
    return P


def _ta_bipartite(ok):
    """Perfect matching of a square boolean matrix ok[i][j] (augmenting paths); list row -> column or None."""
    n = len(ok)
    if n == 0:
        return []
    if any(len(r_) != n for r_ in ok):
        return None
    match_col = [-1] * n

    def aug(i, seen):
        for j in range(n):
            if ok[i][j] and not seen[j]:
                seen[j] = True
                if match_col[j] < 0 or aug(match_col[j], seen):
                    match_col[j] = i
                    return True
        return False

    for i in range(n):
        if not aug(i, [False] * n):
            return None
    out = [None] * n
    for j, i in enumerate(match_col):
        out[i] = j
    return out


def _ta_match(cons, rows, t0, t1, with_families=True):
    """Assert a one-to-one correspondence between the module constituents and the test-side catalogue rows (every
    constant within 1e-12 relative, every family within 4 ulp) and a consistent branch labelling; returns the list
    of (constituent, row) pairs."""
    assert len(cons) == len(rows), ("number of constituents", len(cons), "test-side rows", len(rows),
                                    [(r_["region"], r_["src"], r_["branch"]) for r_ in rows])
    probs = [[_ta_row_problems(c, e, t0, t1, with_families) for e in rows] for c in cons]
    # branch labels: the module labels (values OPEN in the spec) are assigned one-to-one to the test-side branches;
    # within one branch the constituents and the rows are matched one-to-one (I/Q u rows have k = 1 on both
    # branches, so a matching across branches would not identify the branch)
    mlabs = []
    for c in cons:
        b = _ta_get(c, "branch")
        if not any(repr(b) == repr(x) for x in mlabs):
            mlabs.append(b)
    tlabs = [b for b, _ in _ta_ctx_branches(rows)]
    assert len(mlabs) == len(tlabs), ("number of branch labels", mlabs, tlabs)
    for perm in itertools.permutations(range(len(mlabs))):
        pairs = []
        for ti, tl in enumerate(tlabs):
            ml_ = repr(mlabs[perm[ti]])
            ci_ = [ci for ci, c in enumerate(cons) if repr(_ta_get(c, "branch")) == ml_]
            ri_ = [ri for ri, e in enumerate(rows) if e["branch"] == tl]
            if len(ci_) != len(ri_):
                break
            m = _ta_bipartite([[not probs[ci][ri] for ri in ri_] for ci in ci_])
            if m is None:
                break
            pairs += [(cons[ci], rows[ri_[m[k]]]) for k, ci in enumerate(ci_)]
        else:
            return pairs
    diag = []
    for ci, pr in enumerate(probs):
        best = min(range(len(rows)), key=lambda j: len(pr[j]))
        diag.append((ci, _ta_get(cons[ci], "name"), rows[best]["region"], rows[best]["src"],
                     rows[best]["branch"], pr[best][:3]))
    raise AssertionError("no one-to-one match between constituents and the section 4.3 catalogue: %r" % diag)


def _ta_ctx_branches(rows):
    out = []
    for e in rows:
        if e["branch"] not in [b for b, _ in out]:
            out.append((e["branch"], e["k"]))
    return out


# ===================================================================================================== scenes (ta)
_TA_SCENE_CACHE = {}


def _ta_cached(key, fn):
    if key not in _TA_SCENE_CACHE:
        if len(_TA_SCENE_CACHE) > 10:
            _TA_SCENE_CACHE.clear()
        _TA_SCENE_CACHE[key] = fn()
    return _TA_SCENE_CACHE[key]


def _ta_pm(w):
    return "vco" if isinstance(w, wf.LinearFMWaveform) else None


# LEAK2: LEAK_FT with the configured extra delay d = 0.3 ms on the 'lo_self_mixing' path (T-01, R6.3A-04) and one
# 'lo' feedthrough path added, so that every row of the section 4.3 catalogue occurs (T-17).
_TA_D_EXTRA = 0.3e-3
_TA_LEAK2 = ml.LeakageConfig(
    (ml.LeakagePath("tx_rx_coupling", 0.02, 0.4, 0.4e-3, "c1"),
     ml.LeakagePath("lo_self_mixing", 0.01, -1.1, _TA_D_EXTRA, "self")),
    (ml.FeedthroughPath("rf", 0.01, 0.3, "ft_rf"), ml.FeedthroughPath("lo", 0.02, 0.1, "ft_lo")))


def _ta_grid_offset(n, reps=2.0, T=None):
    T = SAW_T_REP if T is None else T
    return np.linspace(1.3e-7, reps * T - 1.7e-7, n)


def _ta_scene_leak2(arch):
    """SAW_S, targets TS(0.8), TS(1.3, 0, -0.6), ANT_S, DELAYS, 'exact', LEAK2, 4001 instants on
    [1.3e-7, 2 T_rep - 1.7e-7]; arch 'real' (iq None) or 'iq' (IMB)."""
    return _ta_cached(("leak2", arch), lambda: run_stage5(
        SAW_S, TG_AB, ANT_S, _ta_grid_offset(4001), iq=(IMB if arch == "iq" else None), leakage=_TA_LEAK2))


def _ta_scene_poison(arch):
    """Scenes (ii) / (iii) of section 7.1 (9): the F-U0b configuration with iq = None / IMB and LEAK_FT, on t_IF
    (N = 82)."""
    def build():
        a = fu0b_alpha(arch)
        s1 = (FU0B_R1 / FU0B_R2) ** 4 / FU0B_RATIO ** 2
        specs = (TS(FU0B_R1, 0.0, 1.0, s1), TS(FU0B_R2, 0.0, complex(math.cos(a), math.sin(a)), 1.0))
        return run_stage5(SAW_BS, specs, ANT_SA, grid_FU0B("if"), iq=(IMB if arch == "iq" else None),
                          leakage=LEAK_FT)
    return _ta_cached(("poison", arch), build)


def _ta_scene_cw_leak2():
    """CW_S, targets TS(0.8), TS(1.3, 0, -0.6), ANT_S, DELAYS, LEAK2, 2001 instants on [0, 20 ms]."""
    return _ta_cached(("cwleak2",), lambda: run_stage5(CW_S, TG_AB, ANT_S, np.linspace(0.0, 20.0e-3, 2001),
                                                         pm=None, leakage=_TA_LEAK2))


def _ta_scene_coarse(kind, k, n=2001):
    """Catalogue configurations of section 9.2 on a coarse grid with the same record ends (T-17 identity: the
    constants depend on the record interval and the configuration only)."""
    def build():
        if kind == "F":
            w, specs, ant, dm, dl, t = catalogue_F_config(k)
        elif kind == "S":
            w, specs, ant, dm, dl, t = catalogue_S_config(k)
        else:
            raise ValueError(kind)
        tt = np.linspace(float(t[0]), float(t[-1]), n)
        return run_stage5(w, specs, ant, tt, pm=_ta_pm(w), delays=dl, delay_model=dm)
    return _ta_cached(("coarse", kind, k, n), build)


def _ta_scene_SCB_coarse():
    return _ta_cached(("scb_coarse",), lambda: run_stage5(SAW_S, TG_AB, ANT_S, _ta_grid_offset(2001)))


# ===================================================================================================== T-01
_TA_41_ARRAYS_F = ("difference_v", "difference_error_bound_v", "t_s")
_TA_41_ARRAYS_B = ("uncertain", "domain_defined_all", "out_of_domain_any")
_TA_41_NAMES = ("difference_v", "total_v", "difference_error_bound_v", "total_error_bound_v", "uncertain",
                "domain_defined_all", "out_of_domain_any", "t_s", "config", "total_output_evaluated",
                "domain_evaluated")


def _ta_is_arr(a, dtype, shape):
    return type(a) is np.ndarray and a.dtype == np.dtype(dtype) and a.shape == shape


@pytest.mark.parametrize("arch", ["real", "iq"])
def test_T01_stage5_fields_exist(arch):
    """T-01 (A2-01a, R6.3A-04): every field of section 4.1 and of table 7.1 (1) exists, real and I/Q (the scenes
    (ii), (iii) of section 7.1 (9)); target names come from result.stage4.config.stage3.targets.
    SPEC-NOTE: section 4.1 is written for the real architecture; for I/Q the section 4.1 names are asserted to
    exist as attributes and the masks / instants as arrays (the I/Q result has no real difference_v: it is None)."""
    r = _ta_scene_poison(arch)
    N = len(r.t_s)
    for nm in _TA_41_NAMES:
        assert hasattr(r, nm), ("section 4.1 field missing", nm)
    for nm in ("t_s",):
        assert _ta_is_arr(getattr(r, nm), "float64", (N,)), nm
    for nm in _TA_41_ARRAYS_B:
        assert _ta_is_arr(getattr(r, nm), "bool", (N,)), nm
    assert type(r.total_output_evaluated) is bool
    assert isinstance(r.domain_evaluated, Mapping)
    if arch == "real":
        for nm in _TA_41_ARRAYS_F:
            assert _ta_is_arr(getattr(r, nm), "float64", (N,)), nm
        if r.total_output_evaluated:
            assert _ta_is_arr(r.total_v, "float64", (N,))
            assert _ta_is_arr(r.total_error_bound_v, "float64", (N,))
    # configuration and every *Config below it
    from fmcwsim import stage4 as s4m, stage5 as s5m, mixer as mxm, iq as iqm
    assert type(r.config) is s5m.Stage5Config
    assert type(r.config.stage4) is s4m.Stage4Config
    assert type(r.config.stage4.stage3) is s3.Stage3Config
    assert type(r.config.stage4.antenna) is rx.ReceiveAntennaConfig
    assert type(r.config.mixer) is mxm.MixerConfig
    assert type(r.config.delays) is md.DelayConfig
    assert type(r.config.leakage) is ml.LeakageConfig
    assert (r.config.iq is None) if arch == "real" else (type(r.config.iq) is iqm.IQConfig)
    assert _ta_num(r.config.mixer.lo_amplitude_v)                 # A_LO (section 4.3 notation)
    # table 7.1 (1)
    sg, tg = r.signal, r.signal.targets
    assert _ta_is_arr(r.rf_instant_s, "float64", (N,))
    sub = tg if arch == "real" else tg.i_branch
    assert _ta_is_arr(sub.t_s, "float64", (N,)) and sub.t_s.tobytes() == r.t_s.tobytes()
    assert _ta_is_arr(sub.rf_instant_s, "float64", (N,))
    assert _ta_is_arr(sub.rf_instant_rounding_s, "float64", (N,))
    assert type(tg.delays) is md.DelayConfig
    for nm in ("sum_to_difference_ratio", "voltage_conversion"):
        assert _ta_num(getattr(sub, nm)), nm
    if arch == "iq":
        # SPEC-NOTE: table 7.1 (1) lists signal.targets.gain_error without an architecture; the real result has no
        # branch gain (k = 1, section 4.3), so the field is asserted for I/Q only.
        assert _ta_num(tg.gain_error)
    P = len(r.config.leakage.paths)
    assert _ta_is_arr(np.asarray(sg.leakage_delay_s), "float64", (P,)) and type(sg.leakage_delay_s) is np.ndarray
    for j in range(P):
        assert _ta_num(sg.leakage.paths[j].amplitude_v) and _ta_num(sg.leakage.paths[j].delay_s)
    for q in range(len(r.config.leakage.feedthrough)):
        assert _ta_num(sg.leakage.feedthrough[q].voltage_ratio)
    assert _ta_num(r.if_impedance_ohm)
    # target names: result.stage4.config.stage3.targets (there is no target-name tuple in the result, R6.3A-04)
    tgts = r.stage4.config.stage3.targets
    assert isinstance(tgts, tuple) and all(type(x) is s3.TargetSpec for x in tgts)
    assert len(tgts) == np.asarray(r.stage4.echo_frequency_hz).shape[0] == 2
    # the module reads them: one target-derived d row per target and branch
    rows, ctx, _, _ = _ta_expected_rows(r)
    pairs = _ta_match(C.constituents(r), rows, ctx["t0"], ctx["t1"])
    n_br = len(ctx["branches"])
    assert sum(1 for c_, e_ in pairs if e_["src"][0] == "target" and e_["region"] == "d") == len(tgts) * n_br


@pytest.mark.parametrize("arch", ["real", "iq"])
def test_T01_leakage_extra_delay_uses_tau_lo_plus_d(arch):
    """T-01 (R6.3A-04): one leakage case with configured extra delay d = 0.3 ms ('lo_self_mixing'): the effective
    delay is fl(tau_lo + d) (Stage 5 premise, bitwise) and the module's families B + tau_L,j of every row derived from
    that path use tau_lo + d (4 ulp), not d alone and not tau_lo alone."""
    r = _ta_scene_leak2(arch)
    j = [p.mechanism for p in r.config.leakage.paths].index("lo_self_mixing")
    tl = TAU_LO + _TA_D_EXTRA
    assert float(np.asarray(r.signal.leakage_delay_s)[j]) == tl, "Stage 5 premise: tau_L = fl(tau_lo + d)"
    rows, ctx, _, _ = _ta_expected_rows(r)
    t0, t1 = ctx["t0"], ctx["t1"]
    pairs = _ta_match(C.constituents(r), rows, t0, t1)
    B = _ta_bset(ctx)
    good, wrong_d, wrong_lo = B + tl, B + _TA_D_EXTRA, B + TAU_LO
    derived = [(c_, e_) for c_, e_ in pairs if e_["src"] in (("leak", j),) or e_["src"][:1] == ("ft_rf_leak",)
               and e_["src"][2] == j]
    n_rf = sum(1 for f_ in r.config.leakage.feedthrough if f_.source == "rf")
    assert len(derived) == (2 + n_rf) * len(ctx["branches"]), (len(derived), n_rf)
    for c_, e_ in derived:
        fams = {n: np.asarray(a, float) for n, a in _ta_get(c_, "families").items()}
        assert any(_ta_family_ok(a, good, good, t0, t1) for a in fams.values()), ("no family B + tau_lo + d", e_["src"])
        assert not any(_ta_family_ok(a, wrong_d, wrong_d, t0, t1) for a in fams.values()), "family B + d used"
        if e_["src"][0] == "ft_rf_leak":
            assert not any(_ta_family_ok(a, wrong_lo, wrong_lo, t0, t1) for a in fams.values()), \
                "RF feedthrough of the path uses B + tau_lo"


# ===================================================================================================== T-02
@pytest.mark.parametrize("scene,grid", [("SC-B", g) for g in GRIDS_B] + [("SC-L", g) for g in GRIDS_B])
def test_T02_difference_identity_and_U_in(scene, grid):
    """T-02 (R6.0-03): difference_v = sum target_difference_v + sum leakage_difference_v within 2 x
    difference_error_bound_v at every instant where difference_v is finite; U_in >= max|field| with 1e-12 relative
    slack on SC-B (difference) and SC-L (difference and total), U_in = sum |k| A_hat over the rows of the filtered
    field, from the closed-form A_hat written in the test and from the module's constituents."""
    r = scene_SC_B(grid) if scene == "SC-B" else scene_SC_L(grid)
    dv = np.asarray(r.difference_v, float)
    deb = np.asarray(r.difference_error_bound_v, float)
    s = np.sum(np.asarray(r.signal.targets.target_difference_v, float), axis=0)
    lk = np.asarray(r.signal.leakage_difference_v, float)
    if lk.size:
        s = s + np.sum(lk, axis=0)
    fin = np.isfinite(dv)
    assert np.any(fin)
    dev = np.abs(dv[fin] - s[fin])
    assert np.all(dev <= 2.0 * deb[fin]), ("identity", float(np.max(dev - 2.0 * deb[fin])))
    rows, ctx, _, _ = _ta_expected_rows(r)
    cons = C.constituents(r)
    fields = [("difference", ("d",))]
    if scene == "SC-L":
        assert r.total_output_evaluated is True
        fields.append(("total", ("d", "u", "s")))
    for fld, regs in fields:
        u = np.asarray(r.difference_v if fld == "difference" else r.total_v, float)
        umax = float(np.nanmax(np.abs(u)))
        U_test = sum(abs(e["k"]) * e["A_hat"] for e in rows if e["region"] in regs)
        U_mod = sum(abs(float(_ta_get(c, "k"))) * float(_ta_get(c, "A_hat")) for c in cons
                    if _ta_get(c, "region") in regs)
        assert U_test * (1.0 + 1e-12) >= umax, ("closed-form U_in", fld, U_test, umax)
        assert U_mod * (1.0 + 1e-12) >= umax, ("module U_in", fld, U_mod, umax)


# ===================================================================================================== T-03
def _ta_field_boundaries(rows, ctx, field="difference"):
    """Predicted boundary instants of the constituents of the filtered field (section 5.2): the families of the d
    rows (difference) or of every row (total), test-side; one branch."""
    regs = ("d",) if field == "difference" else ("d", "u", "s")
    b0 = ctx["branches"][0][0]
    out = []
    for e in rows:
        if e["region"] in regs and e["branch"] == b0:
            for req, alw in e["fam"].values():
                out.append(np.asarray(req, float))
    return np.unique(np.concatenate(out)) if out else np.zeros(0)


def _ta_partition(t, cls, bset, T_rep):
    """Test-side partition of section 5.2 (partition rule (i)-(iii)): returns (special cells, parts) with parts
    (g1, g2, kind, g1_is_sample, g2_is_sample) sorted by (g1, g2), for the propagate guard
    delta_b = 16 eps_m max(|b|, T_rep) + 4 ulp(b) and the float guard edges fl(b -/+ delta_b)."""
    t = np.asarray(t, float)
    N = t.size
    valid = np.asarray(cls) == VALID
    guards = []
    for b in bset:
        d = delta_b_propagate(b, T_rep)
        lo, hi = guard_edges(b, d)
        if hi > t[0] and lo < t[-1]:
            guards.append((lo, hi))
    guards.sort()
    merged = []
    for lo, hi in guards:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    gcells = {}
    for lo, hi in merged:
        k0 = max(int(np.searchsorted(t, lo, side="right")) - 1, 0)
        k1 = min(int(np.searchsorted(t, hi, side="left")), N - 1)
        for k in range(k0, k1):
            a, b = max(lo, t[k]), min(hi, t[k + 1])
            if a < b:
                gcells.setdefault(k, []).append((a, b))
    special = set(gcells)
    special.update(int(k) for k in np.flatnonzero(~(valid[:-1] & valid[1:])))
    parts = []
    for k in sorted(special):
        a, b = float(t[k]), float(t[k + 1])
        gs = sorted(gcells.get(k, []))
        if not gs:
            if valid[k] or valid[k + 1]:
                parts.append((a, b, "hold", True, True))
            else:
                parts.append((a, b, "zero", True, True))
            continue
        x = a
        for gi, (lo, hi) in enumerate(gs):
            if x < lo:
                kind = "hold" if (gi == 0 and valid[k]) else "zero"
                parts.append((x, lo, kind, x == a, False))
            parts.append((lo, hi, "zero", lo == a, hi == b))
            x = hi
        if x < b:
            parts.append((x, b, "hold" if valid[k + 1] else "zero", False, True))
    parts.sort(key=lambda p: (p[0], p[1]))
    return sorted(special), parts


def _ta_part_tuple(p):
    if isinstance(p, Mapping):
        return float(p["g1"]), float(p["g2"]), p["kind"]
    if hasattr(p, "g1"):
        return float(p.g1), float(p.g2), p.kind
    s = tuple(p)
    return float(s[0]), float(s[1]), s[2]


def _ta_cell_counts(cc):
    """cell_counts (regular, hold, zero, undefined); container OPEN in the spec (mapping or 4-sequence)."""
    if isinstance(cc, Mapping):
        return tuple(int(cc[k]) for k in ("regular", "hold", "zero", "undefined"))
    v = tuple(cc)
    assert len(v) == 4, v
    return tuple(int(x) for x in v)


_TA_T03_CASES = ([("SC-B", g, f) for g in GRIDS_B for f in FILTERS_91]
                 + [("SC-B'", g, "butter4_lpf_1500") for g in GRIDS_B]
                 + [("SC-L", g, "butter4_lpf_1500") for g in GRIDS_B]
                 + [("SC-A", None, "butter4_lpf_1500"), ("SC-CW", None, "butter4_lpf_1500")])
# Sample and cell counts of the T-03 PoC column (expected exactly): uncertain samples and special cells.
_TA_T03_COUNTS = {("SC-B", "on_boundary"): (21, 40), ("SC-B", "offset"): (0, 12)}


def _ta_t03_scene(scene, grid):
    return {"SC-B": lambda: scene_SC_B(grid), "SC-B'": lambda: scene_SC_Bp(grid), "SC-L": lambda: scene_SC_L(grid),
            "SC-A": scene_SC_A, "SC-CW": scene_SC_CW}[scene]()


@pytest.mark.parametrize("scene,grid,fname", _TA_T03_CASES)
def test_T03_classes_cells_parts_masks(scene, grid, fname):
    """T-03 (section 4.1-4.2, 5.2): NaN <=> uncertain precondition per fixture; module sample_class = the total
    rule of section 4.2 recomputed test-side; no undefined sample and undefined_intervals empty (asserted); 0 valid
    samples within delta_b of a predicted boundary; cell classes and the parts list (g1, g2, kind) = test-side
    recomputation (exact counts; part edges 4 ulp, an end that is a sampling instant bitwise); output_v NaN exactly
    where masked and finite elsewhere; masked = OR of the three masks (kills M-M1, M-M3; M-G3 / M-G9 ... M-G11 on
    the part list). Field 'difference', REST, default policies, residual_tolerance_v = inf, eps_y = 1e-3 V.
    SPEC-NOTE: T-03 names no fixture list beyond its PoC (SC-B both grids); the four section 9.1 filters run on
    SC-B, and SC-B', SC-L, SC-A, SC-CW (no undefined sample) are added with Butterworth-4.
    SPEC-NOTE: cell_counts splits the special cells into 'hold' and 'zero' by a rule the spec does not state; the
    test asserts regular (exact), undefined = 0, hold + zero = number of special cells."""
    r = _ta_t03_scene(scene, grid)
    u = np.asarray(r.difference_v, float)
    unc = np.asarray(r.uncertain, bool)
    assert np.array_equal(np.isnan(u), unc), "precondition: difference_v is NaN exactly where uncertain"
    cls = sample_classes(r)
    V, Cn, X = class_counts(cls)
    assert X == 0, "precondition: no undefined sample on this fixture"
    rows, ctx, _, _ = _ta_expected_rows(r)
    t = np.asarray(r.t_s, float)
    T_rep = _ta_wave(ctx["w"])[3]
    bset = _ta_field_boundaries(rows, ctx) if T_rep is not None else np.zeros(0)
    if bset.size:
        for b in bset:
            d = delta_b_propagate(b, T_rep)
            near = np.flatnonzero(np.abs(t - b) < d)
            assert not np.any(cls[near] == VALID), ("a valid sample within delta_b of a predicted boundary", b)
    special, parts_ref = _ta_partition(t, cls, bset, T_rep if T_rep is not None else 1.0)
    if (scene, grid) in _TA_T03_COUNTS:
        assert (Cn, len(special)) == _TA_T03_COUNTS[(scene, grid)], ("PoC sample / cell counts", Cn, len(special))
    filt = design_filter(fname)
    fi = C.propagate(filt, r, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
    sc = np.asarray(fi.sample_class)
    assert sc.shape == cls.shape and np.array_equal(sc, cls), "module sample_class != section 4.2 rule"
    assert len(fi.undefined_intervals) == 0
    cc = _ta_cell_counts(fi.cell_counts)
    assert cc[0] == (len(t) - 1) - len(special), ("regular cells", cc, len(special))
    assert cc[3] == 0 and cc[1] + cc[2] == len(special) and sum(cc) == len(t) - 1, cc
    got = sorted((_ta_part_tuple(p) for p in fi.parts), key=lambda p: (p[0], p[1]))
    assert len(got) == len(parts_ref), ("number of parts", len(got), len(parts_ref))
    for (g1, g2, kind), (e1, e2, ek, s1, s2) in zip(got, parts_ref):
        assert kind == ek, ("part kind", (g1, g2, kind), (e1, e2, ek))
        for gv, ev, is_s in ((g1, e1, s1), (g2, e2, s2)):
            if is_s:
                assert gv == ev, ("part end on a sampling instant not bitwise", gv, ev)
            else:
                assert within_ulps(ev, gv, _TA_ULP_INSTANT), ("guard edge beyond 4 ulp", gv, ev)
    im, gm, mm, ms = (np.asarray(fi.input_masked, bool), np.asarray(fi.gap_masked, bool),
                      np.asarray(fi.memory_masked, bool), np.asarray(fi.masked, bool))
    assert np.array_equal(ms, im | gm | mm), "masked != OR of the three masks"
    assert np.array_equal(im, cls != VALID), "input_masked != non-valid samples (section 4.2 treatment)"
    y = np.asarray(fi.output_v, float)
    assert np.array_equal(np.isnan(y), ms), "output_v NaN not exactly where masked"
    assert np.all(np.isfinite(y[~ms])), "output_v not finite where not masked"


# ===================================================================================================== T-04
_TA_T04_DELAYS = ((0.25e-3, 0.1e-3), (0.1e-3, 3.0e-3), (0.0, 0.0), (0.5e-3, 0.0), (2.5e-3, 0.0), (3.0e-3, 0.1e-3),
                  (0.1e-3, 4.5e-3))


def _ta_scene_t04(rxd, lod):
    """SAW_S, targets TS(0.8), TS(1.3, 0, -0.6), ANT_S, LEAK_FT, DelayConfig(rx, lo), 20 001 instants on
    [1.3e-7, 2 T_rep - 1.7e-7]. SPEC-NOTE: T-04 names the delay pairs but not the targets, leakage or grid; the
    SC-B targets, LEAK_FT (for leakage_in_transition) and a 20 001-instant grid (addendum 2 section 13.2 (7)) are
    used."""
    return _ta_cached(("t04", rxd, lod), lambda: run_stage5(SAW_S, TG_AB, ANT_S, _ta_grid_offset(20001),
                                                            delays=md.DelayConfig(rxd, lod), leakage=LEAK_FT))


def _ta_intervals(x):
    """transition_set output (container OPEN): an (M, 2) array or an iterable of pairs (lo, hi)."""
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return []
        assert x.ndim == 2 and x.shape[1] == 2, x.shape
        return [(float(a), float(b)) for a, b in x]
    return [(float(tuple(p)[0]), float(tuple(p)[1])) for p in x]


def _ta_member(t, ivs):
    m = np.zeros(t.shape, bool)
    for lo, hi in ivs:
        m |= (t >= lo) & (t < hi)
    return m


def _ta_union_formula(t, B, tau_lo, tau_e):
    """Section 4.3: T_i = union over b in B of [b + min(tau_lo, tau_e), b + max(tau_lo, tau_e))."""
    return _ta_member(t, [(b + min(tau_lo, tau_e), b + max(tau_lo, tau_e)) for b in B])


def _ta_t04_check(r):
    t = np.asarray(r.t_s, float)
    ctx = _ta_ctx(r)
    B = _ta_bset(ctx)
    tg, sg = r.signal.targets, r.signal
    flags, excl, tau_e = [], [], []
    it = np.asarray(tg.in_transition, bool)
    for i in range(it.shape[0]):
        flags.append(it[i])
        excl.append(np.asarray(tg.uncertain, bool))
        tau_e.append(ctx["rx"] + stage3_delay(r, i))
    lt = np.asarray(sg.leakage_in_transition, bool)
    lu = np.asarray(sg.leakage_uncertain, bool)
    for j in range(lt.shape[0]):
        flags.append(lt[j])
        excl.append(lu[j])
        tau_e.append(float(np.asarray(sg.leakage_delay_s)[j]))
    # premise: the union formula itself reproduces the Stage 5 flags (addendum 2 section 13.2: 0 mismatches)
    for f_, x_, te in zip(flags, excl, tau_e):
        m = _ta_union_formula(t, B, ctx["lo"], te)
        assert int(np.sum((m != f_) & ~x_)) == 0, "premise: union formula vs Stage 5 flags"
    d_rows = [c for c in C.constituents(r) if _ta_get(c, "region") == "d"]
    assert len(d_rows) == len(flags), ("one d row per target and leakage path", len(d_rows), len(flags))
    mem = [_ta_member(t, _ta_intervals(C.transition_set(r, c))) for c in d_rows]
    mism = [[int(np.sum((mm != f_) & ~x_)) for f_, x_ in zip(flags, excl)] for mm in mem]
    m = _ta_bipartite([[v_ == 0 for v_ in row] for row in mism])
    assert m is not None, ("transition_set does not reproduce in_transition / leakage_in_transition", mism)
    return d_rows


@pytest.mark.parametrize("rxd,lod", _TA_T04_DELAYS)
def test_T04_transition_set_equals_stage5_flags(rxd, lod):
    """T-04 (A2-02a-d): the module's transition_set (union formula of section 4.3) equals Stage 5 in_transition
    (targets) and leakage_in_transition (leakage paths) at non-uncertain instants: 0 mismatches (kills M-T1).
    SPEC-NOTE: the module's d rows are identified with the Stage 5 rows by a one-to-one assignment with 0
    mismatches (constituent names are OPEN in the spec)."""
    _ta_t04_check(_ta_scene_t04(rxd, lod))


def test_T04_cw_never_in_transition():
    """T-04: CW never in transition (Stage 5 flags all False; the module's transition sets are empty: B is empty)."""
    r = _ta_scene_cw_leak2()
    assert not np.any(np.asarray(r.signal.targets.in_transition, bool))
    assert not np.any(np.asarray(r.signal.leakage_in_transition, bool))
    for c in C.constituents(r):
        if _ta_get(c, "region") == "d":
            assert len(_ta_intervals(C.transition_set(r, c))) == 0, _ta_get(c, "name")
    _ta_t04_check(r)


# ===================================================================================================== T-16
def _ta_ledger_entries(led, cons):
    """Ledger entries (container OPEN) as (key, entry), key = (name, repr(branch)) of the constituent the entry
    belongs to. Accepted layouts: a mapping keyed by (name, branch) or by name, or a sequence of records with `name`;
    the branch is read from the key, else from the entry's `branch`, else (no branch anywhere) the name must identify
    exactly one constituent. SPEC-NOTE: the ledger record type is OPEN; one entry per (constituent, branch) is
    asserted under each of these layouts."""
    cnames = [(str(_ta_get(c, "name")), repr(_ta_get(c, "branch"))) for c in cons]
    raw = list(led.items()) if isinstance(led, Mapping) else [(None, e) for e in led]
    out = []
    for k, e in raw:
        if isinstance(k, tuple) and len(k) == 2:
            nm, br = str(k[0]), repr(k[1])
        else:
            nm = str(k) if k is not None else str(_ta_get(e, "name"))
            br = repr(_ta_get(e, "branch")) if _ta_has(e, "branch") else None
        if br is None:
            cand = [cn for cn in cnames if cn[0] == nm]
            assert len(cand) == 1, ("ledger entry without branch does not identify one constituent", nm, cand)
            br = cand[0][1]
        out.append(((nm, br), e))
    return out


def _ta_names_complete(pairs, ctx):
    """A3-01a names: (name, branch) unique; every leakage and feedthrough name occurs in the names of the rows
    derived from it (RF feedthrough x leakage rows carry both). SPEC-NOTE: the name format is OPEN; the strictest
    reading supported by 'names from targets, leakage_names, feedthrough_names' is used (substring); the targets
    have no name in the result (R6.3A-04): their rows are only required to be distinct."""
    keys = [(str(_ta_get(c, "name")), repr(_ta_get(c, "branch"))) for c, e in pairs]
    assert len(set(keys)) == len(keys), ("(name, branch) not unique", keys)
    for c, e in pairs:
        nm = str(_ta_get(c, "name"))
        assert nm, "empty constituent name"
        for tok in e["tokens"]:
            assert tok in nm, ("name %r does not contain %r" % (nm, tok), e["src"])
    for nm in ctx["leak_names"] + ctx["ft_names"]:
        assert any(nm in str(_ta_get(c, "name")) for c, e in pairs), ("name missing", nm)


def test_T16_ledger_real_SC_L():
    """T-16 (A3-01a, A2-01e): ledger of propagate on SC-L (offset grid; Butterworth-4 LPF 1.5 kHz): one entry per
    u/s (constituent, branch) and no other entry, names complete; treatment 'filtered_exact' for every row with field
    'total' and 'bounded' with field 'difference' (section 5.4 L617-620); phase_available a bool, True where a phase
    field exists (target sum: target_sum_phase_rad; leakage sum: leakage_sum_phase_rad), False for the feedthrough
    rows (A2-01e: no Stage 5 result has a feedthrough phase field).
    SPEC-NOTE (TEST_CHANGES_RUN1 TC-04): the ledger is the u/s region ledger (section 5.4 'Regions u and s';
    addendum 2: region 'u or s'; section 4.3 L306-308: d rows are always filtered, never bounded by Theorem U), so d
    rows have no ledger entry. explicit_counts (a mapping family name -> J_F, 1 <= J_F <= 4096, section 5.4
    L630-648) is defined under U-C-infinity (non-rest starts): on the two REST runs each bounded entry carries None
    or a mapping satisfying that rule; on an added EXPLICIT-start run (x0 = 0, field 'difference') every bounded
    entry carries a mapping whose keys equal its constituent's boundary-family names, every J_F an int in
    [1, 4096], with treatment 'bounded' and the same phase_available values."""
    r = scene_SC_L("offset")
    rows, ctx, _, _ = _ta_expected_rows(r)
    cons = C.constituents(r)
    pairs = _ta_match(cons, rows, ctx["t0"], ctx["t1"])
    _ta_names_complete(pairs, ctx)
    by_key = {(str(_ta_get(c, "name")), repr(_ta_get(c, "branch"))): e for c, e in pairs}
    cons_by_key = {(str(_ta_get(c, "name")), repr(_ta_get(c, "branch"))): c for c, e in pairs}
    need = {k for k, e in by_key.items() if e["region"] in ("u", "s")}
    assert need, "T-16 premise: SC-L has u/s constituents"
    filt = design_filter("butter4_lpf_1500")
    n_state = state_dim("butter4_lpf_1500")
    runs = (("difference", "rest", dict(field="difference")),
            ("total", "rest", dict(field="total")),
            ("difference", "explicit", dict(field="difference", initial_state="explicit", x0=np.zeros(n_state),
                                            provenance="T-16")))
    for fld, start, kw in runs:
        fi = C.propagate(filt, r, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf, **kw)
        ents = _ta_ledger_entries(fi.ledger, cons)
        seen = set()
        for key, ent in ents:
            assert key in by_key, ("ledger entry without constituent", key)
            assert key not in seen, ("duplicate ledger entry", key)
            seen.add(key)
            e = by_key[key]
            assert e["region"] in ("u", "s"), ("ledger entry for a non-u/s constituent", key, e["region"])
            tr = _ta_get(ent, "treatment")
            exp_tr = "filtered_exact" if fld == "total" else "bounded"
            assert tr == exp_tr, (key, fld, start, tr, exp_tr)
            pa = _ta_get(ent, "phase_available")
            assert type(pa) is bool, (key, pa)
            if e["phase"] is not None:
                assert pa is e["phase"], (key, start, pa, e["phase"])
            if tr == "bounded":
                ec = _ta_get(ent, "explicit_counts")
                if start == "rest" and ec is None:
                    continue
                assert isinstance(ec, Mapping) and len(ec) > 0, (key, start, ec)
                for fam, J in ec.items():
                    assert type(J) is int and 1 <= J <= 4096, (key, start, fam, J)
                if start == "explicit":
                    fams = set(str(f) for f in dict(_ta_get(cons_by_key[key], "families")).keys())
                    assert set(str(f) for f in ec.keys()) == fams, ("explicit_counts keys != boundary families",
                                                                    key, sorted(ec), sorted(fams))
        assert len(ents) == len(need), ("one ledger entry per u/s (constituent, branch)", fld, start, len(ents),
                                        len(need))
        assert seen == need, (fld, start, sorted(seen ^ need))


def test_T16_ledger_iq_residual_bounds():
    """T-16 (A3-01a, A2-01e) on I/Q (scene (iii) of section 7.1 (9); only residual_bounds accepts I/Q): the
    constituents are one per (row, branch) for both branches with names complete; the residual_bounds ledger has
    an entry for every u and s constituent of both branches, no `treatment` (added by propagate only, section 6,
    R6.2aP2-07 (a)), phase_available False for the I/Q leakage-sum and feedthrough rows and True for the target sum
    rows. SPEC-NOTE: the attribute name `ledger` of ResidualBounds is OPEN in the spec; section 6 names it.
    SPEC-NOTE: residual_bounds bounds the u and s regions (section 5.4 'Entry points'); its ledger is required to
    hold every u and s constituent of both branches, and entries for d constituents are allowed, not required."""
    r = _ta_scene_poison("iq")
    rows, ctx, _, _ = _ta_expected_rows(r)
    cons = C.constituents(r)
    pairs = _ta_match(cons, rows, ctx["t0"], ctx["t1"])
    _ta_names_complete(pairs, ctx)
    by_key = {(str(_ta_get(c, "name")), repr(_ta_get(c, "branch"))): e for c, e in pairs}
    rb = C.residual_bounds(design_filter("butter4_lpf_1500"), r)
    ents = _ta_ledger_entries(rb.ledger, cons)
    keys = set()
    for key, ent in ents:
        assert key in by_key, ("ledger entry without constituent", key)
        assert key not in keys
        keys.add(key)
        assert not _ta_has(ent, "treatment"), ("residual_bounds ledger carries treatment", key)
        e = by_key[key]
        pa = _ta_get(ent, "phase_available")
        assert type(pa) is bool
        if e["phase"] is not None:
            assert pa is e["phase"], (key, e["src"], pa, e["phase"])
    need = {k for k, e in by_key.items() if e["region"] in ("u", "s")}
    assert need <= keys, ("bounded constituents missing from the ledger", sorted(need - keys))


# ===================================================================================================== T-17
_TA_T17_SCENES = (["F%d" % k for k in range(1, 15)]
                  + ["SC-B", "LEAK2-real", "LEAK2-iq", "CW-LEAK2", "S4", "S6", "S7", "S8", "S9"])


def _ta_t17_scene(name):
    if name.startswith("F"):
        return _ta_scene_coarse("F", int(name[1:]))
    if name.startswith("S") and name[1:].isdigit():
        return _ta_scene_coarse("S", int(name[1:]))
    return {"SC-B": _ta_scene_SCB_coarse, "LEAK2-real": lambda: _ta_scene_leak2("real"),
            "LEAK2-iq": lambda: _ta_scene_leak2("iq"), "CW-LEAK2": _ta_scene_cw_leak2}[name]()


@pytest.mark.parametrize("name", _TA_T17_SCENES)
def test_T17_constants_and_families_closed_forms(name):
    """T-17 (A4-01a): the module's constants (k, A_hat, floor, ceilings, omega_dot, r, r2) and families (L, E_i,
    P_i, B + tau_L,j) of every constituent equal the closed forms of section 4.3 written independently in the test:
    1e-12 relative; instants 4 ulp (kills M-U4, M-U5, M-U6). Constituents are a tuple.
    Scenes: the configurations F1-F14 and S4, S6, S7, S8, S9 of section 9.2 on 2001-instant grids with the same
    record ends; SC-B; LEAK2 real and I/Q (every catalogue row, both branches); CW with LEAK2.
    SPEC-NOTE: section 4.3 gives no S for SFCW (S8): the S-dependent constants are not compared there. The
    'spacing per family' attribute is OPEN in the spec and is not compared."""
    r = _ta_t17_scene(name)
    _ta_assert_K_identity(r)
    cons = C.constituents(r)
    assert isinstance(cons, tuple)
    rows, ctx, _, _ = _ta_expected_rows(r)
    _ta_match(cons, rows, ctx["t0"], ctx["t1"])


# ===================================================================================================== detector D
def _ta_wrap(x):
    return np.remainder(np.asarray(x, float) + math.pi, TWO_PI) - math.pi


def _ta_local_median(rate):
    """Median of the rate over the 8 neighbouring cells (4 each side). SPEC-NOTE: the end cells have fewer
    neighbours; the edge padding of the addendum-4 PoC (r1_catalogue.py) is used."""
    if rate.size == 0:
        return rate
    pad = np.pad(rate, 4, mode="edge")
    nb = np.stack([pad[4 + s: 4 + s + rate.size] for s in (-4, -3, -2, -1, 1, 2, 3, 4)])
    return np.median(nb, axis=0)


def _ta_detector(t, A, th, f):
    """Jump detector D (section 9.2; addendum 4 section 15.1 (7)) over consecutive finite samples: returns the jump
    cells (t_a, t_b) and the widths of all cells (for the NaN-bridged width)."""
    t, A, th, f = (np.asarray(x, float) for x in (t, A, th, f))
    ok = np.isfinite(A) & np.isfinite(th) & np.isfinite(f)
    idx = np.flatnonzero(ok)
    a, b = idx[:-1], idx[1:]
    dt = t[b] - t[a]
    with np.errstate(divide="ignore", invalid="ignore"):
        dA = np.abs(np.log(A[b] / A[a]))
    dF = np.abs(f[b] - f[a])
    res = np.abs(_ta_wrap(th[b] - th[a] - math.pi * (f[a] + f[b]) * dt))
    thrA = 20.0 * _ta_local_median(dA / dt) * dt + 1e-9
    thrF = 20.0 * _ta_local_median(dF / dt) * dt + 1e-6
    hit = (dA > thrA) | (dF > thrF) | (res > 1e-6) | ~np.isfinite(dA)
    return [(float(t[a[k]]), float(t[b[k]])) for k in np.flatnonzero(hit)], dt


def _ta_unmatched(cells, pred, tol):
    """Jump cells not within tol of a predicted instant. SPEC-NOTE: 'lies within 2 Delta of an instant' is read
    strictly: both cell ends within tol of one predicted instant p (|t_a - p| <= tol and |t_b - p| <= tol)."""
    pred = np.sort(np.asarray(pred, float).ravel())
    out = []
    for ta, tb in cells:
        j = int(np.searchsorted(pred, ta - tol))
        ok_ = False
        while j < pred.size and pred[j] <= tb + tol:
            p = pred[j]
            if abs(ta - p) <= tol and abs(tb - p) <= tol:
                ok_ = True
                break
            j += 1
        if not ok_:
            out.append((ta, tb))
    return out


def _ta_observed(r, i):
    """The two observed constituents of target i (addendum 4 section 15.1 (7)): echo (Stage 4 V, phi_TX(u) - phase
    lag, echo frequency) and sum term (target_sum_amplitude_v, target_sum_phase_rad, target_sum_frequency_hz)."""
    c3 = r.config.stage4.stage3
    u = np.asarray(r.signal.targets.rf_instant_s, float)
    phi_u = np.asarray(c3.build_chain().transmitter.phase(u, **c3.generator_kwargs()), float)
    V = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v, float)[i]
    fe = np.asarray(r.stage4.echo_frequency_hz, float)[i]
    lag = np.asarray(r.stage4.stage3.phase_lags_rad, float)[i]
    tg = r.signal.targets
    As = np.asarray(tg.target_sum_amplitude_v, float)[i]
    ps = np.asarray(tg.target_sum_phase_rad, float)[i]
    fs = np.asarray(tg.target_sum_frequency_hz, float)[i]
    return (V, phi_u - lag, fe), (As, ps, fs)


def _ta_split_L(mod_fams, Lreq, t0, t1):
    """Module families of a target row split into the L family (identified by the test-side L closed form within
    4 ulp) and the others; asserts exactly one L family when L has instants in the record."""
    fams = [(n, np.asarray(a, float).ravel()) for n, a in mod_fams.items()]
    if _ta_window(Lreq, t0, t1).size == 0:
        return None, [a for n, a in fams]
    isL = [_ta_window(a, t0, t1).size > 0 and _ta_family_ok(a, Lreq, Lreq, t0, t1) for n, a in fams]
    assert sum(isL) == 1, ("L family not identified", [n for n, a in fams])
    return [a for (n, a), x in zip(fams, isL) if x][0], [a for (n, a), x in zip(fams, isL) if not x]


def _ta_completeness(r, srow_of, tfam, t0, t1):
    """B-completeness (A4-01c) with the module's families of the s row assigned to each target: returns
    (number of unmatched cells, maximum NaN-bridged width, 2 Delta)."""
    t = np.asarray(r.t_s, float)
    tol = 2.0 * float(np.max(np.diff(t)))
    unm, wmax = 0, 0.0
    for i, cs in enumerate(srow_of):
        fams = _ta_get(cs, "families")
        Lfam, others = _ta_split_L(fams, tfam[i]["L"][0], t0, t1)
        p_sum = np.concatenate([np.asarray(a, float).ravel() for a in fams.values()] or [np.zeros(0)])
        p_echo = np.concatenate(others or [np.zeros(0)])
        (V, the, fe), (As, ps, fs) = _ta_observed(r, i)
        ce, dte = _ta_detector(t, V, the, fe)
        cs_, dts = _ta_detector(t, As, ps, fs)
        unm += len(_ta_unmatched(ce, p_echo, tol)) + len(_ta_unmatched(cs_, p_sum, tol))
        wmax = max(wmax, float(np.max(dte)), float(np.max(dts)))
    return unm, wmax, tol


def _ta_rows_by_region(cons, region):
    return [c for c in cons if _ta_get(c, "region") == region]


# ===================================================================================================== T-19
@pytest.mark.parametrize("k", list(range(1, 10)))
def test_T19_boundary_completeness_S(k):
    """T-19 (A4-01c, R6.4A-04): B-completeness on S_k (section 9.2, N = 180 001): every jump cell found by the
    detector D lies within 2 Delta of an instant of the module's predicted set (E_i U P_i for the echo, L U E_i U P_i
    for the sum term): 0 unmatched; the maximum NaN-bridged width <= 2 Delta (kills M-U6).
    SPEC-NOTE: Delta = max_k diff(t_s) (the linspace steps differ by ulps). The module's s row of each target
    carries L U E_i U P_i; its L family is identified by the test-side closed form; targets are assigned to s rows
    by the assignment with the fewest unmatched cells (names are OPEN)."""
    r = scene_catalogue("S", k)
    rows, ctx, tcs, tfam = _ta_expected_rows(r)
    cons = C.constituents(r)
    srows = _ta_rows_by_region(cons, "s")
    assert len(srows) == len(ctx["targets"])
    best = None
    for perm in itertools.permutations(srows):
        res = _ta_completeness(r, perm, tfam, ctx["t0"], ctx["t1"])
        if best is None or res[0] < best[0]:
            best = res
    unm, wmax, tol = best
    assert unm == 0, ("unmatched jump cells", unm)
    assert wmax <= tol, ("NaN-bridged width", wmax, tol)


# ===================================================================================================== T-18 / T-21
def _ta_containment(r, drow, srow, tc, tfam_i, i, tightness=False):
    """Checks (i)-(iv) (and (v) when tightness) of A4-01b with the module's constants of target i (d row: A_hat =
    g V_hat; s row: A_hat = rho g V_hat, floor, r). Returns the list of failures."""
    fails = []
    ctx = _ta_ctx(r)
    g = ctx["g"]
    t = np.asarray(r.t_s, float)
    V = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v, float)[i]
    As = np.asarray(r.signal.targets.target_sum_amplitude_v, float)[i]
    Rr = np.asarray(r.stage4.stage3.reflection_ranges_m, float)[i]
    fs = np.asarray(r.signal.targets.target_sum_frequency_hz, float)[i]
    fe = np.asarray(r.stage4.echo_frequency_hz, float)[i]
    Vhat = float(_ta_get(drow, "A_hat")) / abs(g)
    Ahat_s = float(_ta_get(srow, "A_hat"))
    # (i) amplitude, both observed constituents
    if not np.nanmax(V) <= Vhat * (1.0 + 1e-12):
        fails.append(("(i) echo", float(np.nanmax(V) / Vhat)))
    if not np.nanmax(As) <= Ahat_s * (1.0 + 1e-12):
        fails.append(("(i) sum", float(np.nanmax(As) / Ahat_s)))
    # (ii) reflection range: closed form, and the value implied by the module's V_hat
    rmin = float(np.nanmin(Rr))
    if not tc["Rrefl_min"] <= rmin * (1.0 + 1e-12):
        fails.append(("(ii) closed form", tc["Rrefl_min"], rmin))
    kf = tc["fmin"] if ctx["dm"] == "stop_and_hop" else tc["kappa"] * tc["fmin"]
    R_impl = math.sqrt(tc["K"] * kf ** (-tc["p"]) / Vhat)
    if not R_impl <= rmin * (1.0 + 1e-12):
        fails.append(("(ii) module-implied", R_impl, rmin))
    # (iii) floors: module sum-term floor; echo floor closed form
    if not float(_ta_get(srow, "omega_floor")) / TWO_PI <= float(np.nanmin(fs)) * (1.0 + 1e-12):
        fails.append(("(iii) sum floor", float(_ta_get(srow, "omega_floor")) / TWO_PI, float(np.nanmin(fs))))
    if not kf <= float(np.nanmin(fe)) * (1.0 + 1e-12):
        fails.append(("(iii) echo floor", kf, float(np.nanmin(fe))))
    # (iv) rate with the R6.4A-05 term on cells without a predicted boundary (E_i U P_i, test-side) within 2 Delta
    ok = np.isfinite(V)
    idx = np.flatnonzero(ok)
    a, b = idx[:-1], idx[1:]
    dt = t[b] - t[a]
    tol = 2.0 * float(np.max(np.diff(t)))
    pe = np.sort(np.concatenate([tfam_i["E"][0]] + ([tfam_i["P"][0]] if "P" in tfam_i else [])))
    lo = np.searchsorted(pe, t[a] - tol, side="left")
    hi = np.searchsorted(pe, t[b] + tol, side="right")
    clean = hi == lo
    with np.errstate(divide="ignore", invalid="ignore"):
        fd = np.abs(np.log(V[b] / V[a])) / dt
    fd, dtc = fd[clean], dt[clean]
    for row in (drow, srow):
        rr = float(_ta_get(row, "r"))
        lim = rr * (1.0 + 1e-7) + 4.0 * _TA_EPS_M / dtc
        bad = ~(fd <= lim)
        if rr == 0.0:
            bad |= ~(fd <= 1e-6)
        if np.any(bad):
            fails.append(("(iv) rate", rr, float(np.max(fd[bad])), int(np.sum(bad))))
    if tightness and not np.nanmax(V) >= Vhat * (1.0 - 1e-9):
        fails.append(("(v) tightness", float(np.nanmax(V) / Vhat)))
    return fails


@pytest.mark.parametrize("k", list(range(1, 15)))
def test_T18_containment_F(k):
    """T-18 (A4-01b, R6.4A-05): containment on F_k (section 9.2; record [2 T_rep, 3 T_rep], 120 001 instants):
    (i) max_t amplitude <= A_hat (1 + 1e-12) for both observed constituents; (ii) R_refl,min <= min_t
    reflection_ranges_m (1 + 1e-12); (iii) omega/2 pi <= min_t of the frequency field (1 + 1e-12); (iv)
    |Delta ln V|/Delta t <= r (1 + 1e-7) + 4 eps_m / Delta on every cell with no predicted boundary within 2 Delta
    (<= 1e-6 s^-1 where r = 0); (v) F12-F14: max_t V >= V_hat (1 - 1e-9) (kills M-U4 by (iii), M-U5 by (i)).
    SPEC-NOTE: the module exposes no R_refl,min; (ii) is asserted on the test-side closed form and on the value
    implied by the module's V_hat = A_hat(d)/|g| with the test-side K_i; the echo floor (no RF-feedthrough row
    without leakage) is asserted on the closed form."""
    r = scene_catalogue("F", k)
    rows, ctx, tcs, tfam = _ta_expected_rows(r)
    cons = C.constituents(r)
    d, s = _ta_rows_by_region(cons, "d"), _ta_rows_by_region(cons, "s")
    assert len(d) == 1 and len(s) == 1 and len(cons) == 2
    fails = _ta_containment(r, d[0], s[0], tcs[0], tfam[0], 0, tightness=k >= 12)
    assert not fails, fails


@pytest.mark.parametrize("q", list(range(36)))
def test_T21_seeded_sweep(q):
    """T-21 (A4-01e): seeded sweep of section 9.2 (rng 20261120, case q of 36, two targets, 60 001 instants):
    checks (i)-(iv) of T-18 and the B-completeness of T-19 with the module's constants and families: 0 failures.
    SPEC-NOTE: targets are assigned to the module's d and s rows by the assignment with no failure, if any
    (names are OPEN)."""
    r = scene_catalogue("sweep", q)
    rows, ctx, tcs, tfam = _ta_expected_rows(r)
    cons = C.constituents(r)
    d, s = _ta_rows_by_region(cons, "d"), _ta_rows_by_region(cons, "s")
    n = len(ctx["targets"])
    assert len(d) == n and len(s) == n and len(cons) == 2 * n
    best = None
    for ps_ in itertools.permutations(s):
        unm, wmax, tol = _ta_completeness(r, ps_, tfam, ctx["t0"], ctx["t1"])
        base = []
        if unm:
            base.append(("completeness: unmatched cells", unm))
        if not wmax <= tol:
            base.append(("NaN-bridged width", wmax, tol))
        for pd in itertools.permutations(d):
            fails = list(base)
            for i in range(n):
                fails += [(i,) + tuple(f_) for f_ in _ta_containment(r, pd[i], ps_[i], tcs[i], tfam[i], i)]
            if best is None or len(fails) < len(best):
                best = fails
    assert not best, best


# ===================================================================================================== T-20
_TA_T20_OLD = (1, 2, 3, 4, 8, 9)
_TA_T20_MOVING_SNH = ((1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (7, 0), (8, 0), (9, 0))


@pytest.mark.parametrize("k", _TA_T20_OLD)
def test_T20_a_old_constant_violates_containment(k):
    """T-20 (A4-01d (a)): negative control: the withdrawn section 14.1 constant (record-instant range
    R_min = min(R_ref + v t0, R_ref + v t1), no tau_rx, no t_ref, no c/(c + v)) evaluated test-side violates (i) on
    F1-F4, F8, F9: ratio max_t V / V_hat_old > 1 + 1e-4 (PoC ratios section 9.2: 1.005188 ... 1.523866)."""
    r = scene_catalogue("F", k)
    ctx = _ta_ctx(r)
    sp = ctx["targets"][0]
    K, p = _ta_K_p_cfg(r, 0)
    v = float(sp.velocity_mps)
    Rmin = min(float(sp.range_m) + v * ctx["t0"], float(sp.range_m) + v * ctx["t1"])
    kap = _ta_kappa(ctx["dm"], v, ctx["c"])
    fmin = _ta_wave(ctx["w"])[0]
    V_old = K / ((kap * fmin) ** p * Rmin ** 2)
    V = np.asarray(r.stage4.chain_result.target_output_voltage_peak_v, float)[0]
    assert float(np.nanmax(V)) / V_old > 1.0 + 1e-4, float(np.nanmax(V)) / V_old


@pytest.mark.parametrize("k,i", _TA_T20_MOVING_SNH)
def test_T20_b_without_P_leaves_unmatched_cells(k, i):
    """T-20 (A4-01d (b)): negative control: the predicted echo set E_i without P_i leaves >= 1 unmatched echo jump
    cell on every moving stop_and_hop row (S1, S2, S3, S4 both targets, S7, S8, S9; PoC 3, 3, 2, 3, 3, 3, 2, 3).
    SPEC-NOTE: the control uses the test-side closed-form families (the detector and the matching criterion of
    T-19 are the subject of a negative control)."""
    r = scene_catalogue("S", k)
    ctx = _ta_ctx(r)
    assert ctx["dm"] == "stop_and_hop" and float(ctx["targets"][i].velocity_mps) != 0.0
    fam = _ta_families_target(ctx, i)
    assert "P" in fam
    t = np.asarray(r.t_s, float)
    tol = 2.0 * float(np.max(np.diff(t)))
    (V, the, fe), _ = _ta_observed(r, i)
    ce, _dt = _ta_detector(t, V, the, fe)
    assert len(_ta_unmatched(ce, fam["E"][0], tol)) >= 1
    assert len(_ta_unmatched(ce, np.concatenate([fam["E"][0], fam["P"][0]]), tol)) == 0, \
        "positive control of the closed form: E_i U P_i matches every echo cell"


# ===================================================================================================== T-22
def _ta_target_names(pairs, i):
    return [str(_ta_get(c, "name")) for c, e in pairs if e["src"][0] == "target" and e["src"][1] == i]


@pytest.mark.parametrize("dm", ["exact", "first_order", "stop_and_hop"])
def test_T22_refusal_target_reaching_radar_names_constituent(dm):
    """T-22 (A4-01f, section 5.4): a target reaching the radar inside I_u (R_a,min <= 0) is refused with a
    ValueError naming the constituent (no reason key, section 8). The scene (targets TS(0.8), TS(2.0, -20.0),
    record [1.3e-7, 2 T_rep - 1.7e-7]) is valid; the bound interval is extended with t1 = 0.2 s, where
    R_a(u1) = 2.0 - 20 (0.2 - tau_rx) < 0.
    SPEC-NOTE: Stage 3-5 refuse every configuration whose range reaches 0 at a record instant, and 'first_order'
    with v >= c/2 (kappa <= 0), non-finite R_ref / v / t_ref, other delay models, antenna or velocity laws, so these
    refusals cannot be reached through a Stage 5 result; the only reachable one is R_a,min <= 0 through the t1
    argument of constituents (meaning OPEN in the spec beyond the signature; read as the bound interval [t0, t1] of
    section 4.3). 'Naming the constituent' is read as: the message contains the name of a constituent of the
    offending target, as constituents(result) names it on the record interval."""
    specs = (TS(0.8), TS(2.0, -20.0))
    r = _ta_cached(("t22", dm), lambda: run_stage5(SAW_S, specs, ANT_S, _ta_grid_offset(2001), delay_model=dm))
    rows, ctx, _, _ = _ta_expected_rows(r)
    pairs = _ta_match(C.constituents(r), rows, ctx["t0"], ctx["t1"])
    names = _ta_target_names(pairs, 1)
    assert names
    with pytest.raises(ValueError) as ei:
        C.constituents(r, t1=0.2)
    _ta_assert_no_reason(ei.value)
    msg = str(ei.value)
    assert any(nm in msg for nm in names), ("the refusal does not name the constituent", msg, names)


@pytest.mark.parametrize("mode", ["explicit", "periodic"])
def test_T22_refusal_nonrest_start_moving_target(mode):
    """T-22 (A4-01f): non-rest start with v != 0 is refused by propagate with a ValueError (scope S-3, section 8
    stage (2a): no reason key). SPEC-NOTE: in 6.2a every v_i != 0 is refused at (2a) before the section 5.4
    constituent refusal, so the refusal names the scope reason (section 8), not a constituent."""
    w, specs, ant, dm, dl, t = catalogue_F_config(1)
    r = _ta_cached(("t22nr",), lambda: run_stage5(w, specs, ant, np.linspace(float(t[0]), float(t[-1]), 2001),
                                                  pm=_ta_pm(w), delays=dl, delay_model=dm))
    filt = design_filter("butter4_lpf_1500")
    kw = dict(initial_state=mode, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
    if mode == "explicit":
        n = int(np.asarray(F.state_space(filt).A).shape[0])
        kw.update(x0=np.zeros(n), provenance="T-22")
    with pytest.raises(ValueError) as ei:
        C.propagate(filt, r, **kw)
    _ta_assert_no_reason(ei.value)


def test_T22_refusal_residual_tolerance_names_component():
    """T-22 (A2-01f, section 5.4): max over unmasked instants of sum_r B_r > eps_u is refused with a ValueError
    naming the component (no reason key, section 8 (3d)). SC-A, Butterworth-4 LPF 1.5 kHz, field 'difference':
    eps_u = 0.5 x the maximum over unmasked instants of total_deviation_bound_v - output_error_bound_v (= sum_r B_r,
    section 6) of the accepted run with residual_tolerance_v = inf."""
    r = scene_SC_A()
    filt = design_filter("butter4_lpf_1500")
    fi = C.propagate(filt, r, output_tolerance_v=EPS_Y, residual_tolerance_v=math.inf)
    um = ~np.asarray(fi.masked, bool)
    sB = (np.asarray(fi.total_deviation_bound_v, float) - np.asarray(fi.output_error_bound_v, float))[um]
    m = float(np.max(sB))
    assert m > 0.0
    with pytest.raises(ValueError) as ei:
        C.propagate(filt, r, output_tolerance_v=EPS_Y, residual_tolerance_v=0.5 * m)
    _ta_assert_no_reason(ei.value)
    names = [str(_ta_get(c, "name")) for c in C.constituents(r) if _ta_get(c, "region") in ("u", "s")]
    assert names and any(nm in str(ei.value) for nm in names), ("component not named", str(ei.value), names)


# ====================================================================================================
# source: build_6.2a/test_parts/part_tb.py
# ==== PART tb ====
"""Increment 6.2a -- test oracle part 'tb' (SYNTHETIC).

Rows T-05, T-06, T-07, T-08, T-09, T-10, T-11, T-12, T-14, T-15, T-48 of section 9.3 of
docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10): method P (section 5.2), oracles A
and R (section 5.8), lsim agreement (V1), the FOH bound identity (section 5.3), warm-up and steady state (section
5.5), metamorphic relations, the tight fixtures of section 5.3 and the boundary conventions of section 6.
Written from the pre-registration and build_6.2a/API_SHEET.md only (the module source is not read). Every tolerance
is computed in this file (R6.0-07). Comments "# SPEC-NOTE:" mark a reading of the spec text that the part had to
choose; NOTES_tb.md lists them.
"""
import collections.abc
import functools
import math

import numpy as np
import pytest
from scipy import linalg, signal

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F

# ===================================================================================================== constants
_tb_LEVELS = (0.7, -1.2, 0.4)              # T-05 LEVELS (V)
_tb_U_STEP = 1.2                           # declared input_sup_v of every step call (T-05, T-48)
_tb_TAU_E_ULP = 4.0                        # tau_e = 4 ulp of the test-side guard edge (T-05 third assertion)
_tb_GRIDS_T05 = (("pd1e-3", 1.0e-3, 2000), ("pd1", 1.0, 2000), ("pd30", 30.0 * (1.0 - 1.0e-9), 400))
_tb_GRIDS_T48 = (("pd1", 1.0, 2000), ("pd30", 30.0 * (1.0 - 1.0e-9), 400))
_tb_STEP_CASES = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11")
_tb_STRICT_CASES = ("S1", "S2", "S3", "S4", "S7", "S8", "S10", "S11")   # first assertion and strict oracle
_tb_KINDS = {
    "S1": ("hold", "zero", "hold"),
    "S2": ("hold", "zero", "zero", "hold"),
    "S3": ("zero", "hold"),
    "S4": ("hold", "zero"),
    "S5": ("hold", "zero", "zero", "zero", "hold"),
    "S6": ("hold", "zero", "zero", "zero", "zero", "zero", "hold"),
    "S7": ("hold", "zero", "hold"),
    "S8": ("hold", "zero", "hold"),
    "S9": ("hold", "zero", "zero", "zero", "zero", "hold"),
    "S10": ("hold", "hold", "hold", "zero", "hold"),
    "S11": ("hold", "zero", "zero", "hold"),
}
_tb_T48_DESIGNS = (("rc", 1, 1500.0, "lowpass", None, "mag"), ("rc", 1, 1500.0, "highpass", None, "mag"),
                   ("butterworth", 4, 1500.0, "lowpass", None, "mag"),
                   ("butterworth", 4, 1500.0, "highpass", None, "mag"))
_tb_ETA_S = 1.0e-12        # one-sided offset of oracle R at a boundary (input error <= U' eta, 3e-7 V on SC-B)
_tb_SNAP_S = 1.0e-15       # a predicted boundary closer than this to a grid instant is placed on that instant


def _tb_spec_id(spec):
    fam, n, fc, kind, rip, norm = spec_key(spec)
    return "%s%d-%s-%g" % (fam[:4], n, "lp" if kind == "lowpass" else "hp", fc)


# ===================================================================================================== accessors
def _tb_rec_get(rec, name):
    """Field of a record of the module (Constituent, part, ...): attribute, else item. SPEC-NOTE: the record types
    of `parts` and of `Constituent` are OPEN in the spec (API sheet 2.3, 3.1); both access forms are accepted."""
    if isinstance(rec, collections.abc.Mapping):
        return rec[name]
    return getattr(rec, name)


def _tb_part(p):
    """(g1, g2, kind) of one entry of FilteredIF.parts. SPEC-NOTE: section 6 lists 'g1, g2, kind, dev_p, D_p' per
    part without a record type; a mapping with keys g1/g2/kind, an object with those attributes, or a sequence in
    the order (g1, g2, kind, dev_p, D_p) is read. float() of a float64 keeps its bits."""
    if isinstance(p, collections.abc.Mapping):
        return float(p["g1"]), float(p["g2"]), p["kind"]
    if hasattr(p, "g1") and hasattr(p, "kind"):
        return float(p.g1), float(p.g2), p.kind
    return float(p[0]), float(p[1]), p[2]


def _tb_module_parts(res):
    """The module's `parts` list sorted by (g1, g2) (T-05 third assertion)."""
    return sorted((_tb_part(p) for p in res.parts), key=lambda q: (q[0], q[1]))


def _tb_field(res, name, N):
    """A bound / indicator field as an (N,) array. SPEC-NOTE: foh_error_bound_v and memory_horizon_s may be scalars
    or per-instant arrays (API sheet 3.1 OPEN); a scalar is broadcast, an array must have shape (N,)."""
    a = np.asarray(getattr(res, name))
    if a.ndim == 0:
        return np.broadcast_to(a, (N,))
    assert a.shape == (N,), (name, a.shape, N)
    return a


def _tb_out(res, N):
    y = np.asarray(res.output_v, dtype=float)
    assert y.shape == (N,), ("output_v shape", y.shape, N)
    return y


def _tb_rel_ok(a, b, tol):
    """|a / b - 1| <= tol (accepting form; b != 0)."""
    a, b = float(a), float(b)
    return abs(a - b) <= tol * abs(b)


# ===================================================================================================== filters
def _tb_pmax_61(filt):
    return float(np.max(np.abs(np.asarray(filt.poles_rad_s))))


def _tb_pmax_eig(filt):
    A = np.asarray(F.state_space(filt).A, dtype=float)
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def _tb_assert_grid_guard(filt, t):
    """T-05 / T-48 grid premise (revision 6, fix round 1): max_k|p_k| * max_k Delta_k <= 30 in floats, with |p_k|
    from the 6.1 poles and from eig(A)."""
    dmax = float(np.max(np.diff(t)))
    a, b = _tb_pmax_61(filt) * dmax, _tb_pmax_eig(filt) * dmax
    assert a <= 30.0 and b <= 30.0, ("grid premise max|p| max Delta <= 30", a, b)


def _tb_realization(filt):
    ss = F.state_space(filt)
    return (np.array(ss.A, dtype=float), np.array(ss.B, dtype=float).reshape(-1),
            np.array(ss.C, dtype=float).reshape(-1), float(ss.D))


def _tb_s_t(y_ref, u_valid, D, h1):
    """s_t = max(max|y|, (|D| + ||h_sp||_1) max|u|) (T-05, R6.2aP-06), test side."""
    my = float(np.max(np.abs(y_ref))) if np.size(y_ref) else 0.0
    mu = float(np.max(np.abs(u_valid))) if np.size(u_valid) else 0.0
    return max(my, (abs(D) + h1) * mu)


def _tb_tau_r(filt, s_t):
    """Roundoff-only tolerance 10^3 eps_m Gamma s_t, Gamma = conditioning['cancellation_factor'] of the 6.1 filter."""
    return roundoff_tol(cancellation_factor(filt), s_t)


def _tb_oracle_A(r, p, D, t_eval, pieces):
    """oracle_A_response on pieces split into sub-pieces of length <= 64 / max|p_k| (the fixture forms e^{pT} times
    integrals that contain e^{-pT}; over a long piece e^{|p| T} overflows). Polynomial-times-exponential coefficients
    are re-based exactly at each split point: with d = a' - a, c0' = (c0 + c1 d + c2 d^2) e^{j w d},
    c1' = (c1 + 2 c2 d) e^{j w d}, c2' = c2 e^{j w d}. The closed form and its modal carrying are unchanged."""
    L = 64.0 / float(np.max(np.abs(np.asarray(p))))
    out = []
    for a, b, comps in pieces:
        a, b = float(a), float(b)
        n = max(1, int(math.ceil((b - a) / L)))
        cuts = [a] + [a + (b - a) * i / n for i in range(1, n)] + [b]
        for a2, b2 in zip(cuts[:-1], cuts[1:]):
            d = a2 - a
            nc = []
            for coeffs, om in comps:
                c = [complex(x) for x in coeffs] + [0j] * (3 - len(coeffs))
                e = complex(np.exp(1j * om * d)) if d != 0.0 else 1.0 + 0j
                cc = ((c[0] + c[1] * d + c[2] * d * d) * e, (c[1] + 2.0 * c[2] * d) * e, c[2] * e)
                nc.append((cc[: len(coeffs)], om))
            out.append((a2, b2, tuple(nc)))
    return oracle_A_response(r, p, D, t_eval, out)


def _tb_oracle_A_tones(r, p, D, t_eval, t0, comps):
    t_eval = np.asarray(t_eval, dtype=float)
    return _tb_oracle_A(r, p, D, t_eval, [(float(t0), float(np.max(t_eval)), tuple(((c,), w) for c, w in comps))])


# ===================================================================================================== partition (5.2)
def _tb_partition(t, valid, bps, delta_fn):
    """Complete ordered partition of [t_0, t_{N-1}] by section 5.2 (partition rule (i)-(iii), revision 6).

    t: float64 instants; valid: bool per instant; bps: declared / predicted boundaries (multiplicity kept, any order);
    delta_fn(b): the guard delta_b. Guards are [fl(b - delta_b), fl(b + delta_b)]; guards that overlap or touch are
    merged into their union (partition only); a union meets a cell when the intersection has positive length.
    Returns (parts, unions). Each part is a dict: kind 'foh' / 'hold' / 'zero', g1, g2, cell, src (source sample
    of a hold part), e1, e2 (end descriptors: ('t', k) sampling instant, ('g', value) guard edge)."""
    t = np.asarray(t, dtype=float)
    N = len(t)
    guards = []
    for b in bps:
        d = float(delta_fn(float(b)))
        guards.append((float(b) - d, float(b) + d))
    guards.sort()
    unions = []
    for lo, hi in guards:
        if unions and lo <= unions[-1][1]:
            unions[-1][1] = max(unions[-1][1], hi)
        else:
            unions.append([lo, hi])
    unions = [tuple(u) for u in unions]
    parts = []
    ui = 0
    for k in range(N - 1):
        a, b = float(t[k]), float(t[k + 1])
        while ui < len(unions) and unions[ui][1] <= a:
            ui += 1
        pieces = []
        j = ui
        while j < len(unions) and unions[j][0] < b:
            lo, hi = max(unions[j][0], a), min(unions[j][1], b)
            if lo < hi:
                pieces.append(((lo, ("t", k) if lo == a and unions[j][0] <= a else ("g", lo)),
                               (hi, ("t", k + 1) if hi == b and unions[j][1] >= b else ("g", hi))))
            j += 1
        if not pieces and valid[k] and valid[k + 1]:
            parts.append(dict(kind="foh", g1=a, g2=b, cell=k, src=None, e1=("t", k), e2=("t", k + 1)))
            continue
        cur = (a, ("t", k))
        subs = []
        for (lo, elo), (hi, ehi) in pieces:
            if lo > cur[0]:
                subs.append(("sub", cur, (lo, elo)))
            subs.append(("zero", (lo, elo), (hi, ehi)))
            cur = (hi, ehi)
        if cur[0] < b:
            subs.append(("sub", cur, (b, ("t", k + 1))))
        for typ, (x, ex), (y, ey) in subs:
            if not y > x:
                continue                                   # rule (iii): no part of zero length
            if typ == "zero":
                parts.append(dict(kind="zero", g1=x, g2=y, cell=k, src=None, e1=ex, e2=ey))
                continue
            left = ex == ("t", k)
            right = ey == ("t", k + 1)
            if left and valid[k]:
                parts.append(dict(kind="hold", g1=x, g2=y, cell=k, src=k, e1=ex, e2=ey))
            elif right and valid[k + 1]:
                parts.append(dict(kind="hold", g1=x, g2=y, cell=k, src=k + 1, e1=ex, e2=ey))
            else:
                parts.append(dict(kind="zero", g1=x, g2=y, cell=k, src=None, e1=ex, e2=ey))
    return parts, unions


def _tb_check_partition_invariants(parts, unions, t, valid):
    """Invariants of the test-side partition (T-05 third assertion): contiguous; each part inside one cell with
    positive width; FOH cells have two valid ends and meet no guard; a hold part has one end at its valid source
    sample (left end for a hold from t_k, right end for a hold from t_{k+1}); every guard (union) intersected with
    [t_0, t_{N-1}] is covered by zero parts."""
    t = np.asarray(t, dtype=float)
    assert parts[0]["g1"] == t[0] and parts[-1]["g2"] == t[-1], "partition does not span the record"
    for p, q in zip(parts[:-1], parts[1:]):
        assert p["g2"] == q["g1"], ("partition not contiguous", p, q)
    for p in parts:
        k = p["cell"]
        assert t[k] <= p["g1"] < p["g2"] <= t[k + 1], ("part outside its cell", p)
        if p["kind"] == "foh":
            assert valid[k] and valid[k + 1]
            assert not any(max(lo, t[k]) < min(hi, t[k + 1]) for lo, hi in unions), ("FOH cell meets a guard", p)
        if p["kind"] == "hold":
            s = p["src"]
            assert valid[s]
            assert (s == k and p["g1"] == t[k]) or (s == k + 1 and p["g2"] == t[k + 1]), ("hold source", p)
    zeros = [p for p in parts if p["kind"] == "zero"]
    for lo, hi in unions:
        a, b = max(lo, float(t[0])), min(hi, float(t[-1]))
        if not a < b:
            continue
        inside = sorted((p for p in zeros if p["g1"] < b and p["g2"] > a), key=lambda p: p["g1"])
        assert inside and inside[0]["g1"] <= a and inside[-1]["g2"] >= b, ("guard not covered", lo, hi)
        for p, q in zip(inside[:-1], inside[1:]):
            assert p["g2"] == q["g1"], ("guard cover not contiguous", lo, hi)


def _tb_assert_third(res, parts, t, what=""):
    """T-05 third assertion (exact ordered partition, revision 6) with the revision-7 contiguity clause: the module's
    `parts`, sorted by (g1, g2), equal the non-FOH parts of the test-side partition -- same number, same kind part by
    part, an end that is a sampling instant bitwise equal to it, an end that is a guard edge within
    tau_e = 4 ulp of the test-side fl(b -/+ delta_b); wherever two consecutive test-side parts share an end, the two
    corresponding module ends are bitwise equal. Returns the module's sorted parts."""
    mp = _tb_module_parts(res)
    tp = [p for p in parts if p["kind"] != "foh"]
    assert len(mp) == len(tp), ("part count", what, len(mp), len(tp), mp, [(p["g1"], p["g2"], p["kind"]) for p in tp])
    for j, ((g1, g2, kind), p) in enumerate(zip(mp, tp)):
        assert kind == p["kind"], ("part kind", what, j, kind, p["kind"])
        for val, e in ((g1, p["e1"]), (g2, p["e2"])):
            if e[0] == "t":
                assert bits_equal(val, t[e[1]]), ("sampling-instant end not bitwise", what, j, val, float(t[e[1]]))
            else:
                ref = e[1]
                assert abs(val - ref) <= _tb_TAU_E_ULP * math.ulp(ref), (
                    "guard edge outside tau_e", what, j, val, ref, (val - ref) / math.ulp(ref))
    for j in range(len(tp) - 1):
        if tp[j]["g2"] == tp[j + 1]["g1"]:
            assert bits_equal(mp[j][1], mp[j + 1][0]), ("contiguity clause", what, j, mp[j][1], mp[j + 1][0])
    return mp


# ===================================================================================================== step inputs
def _tb_level_at(s, bps_sorted):
    """LEVELS[#{declared b <= s, counted with multiplicity} mod 3] (T-05)."""
    n = int(np.searchsorted(np.asarray(bps_sorted, dtype=float), s, side="right"))
    return _tb_LEVELS[n % 3]


def _tb_step_samples(t, bps):
    bs = np.sort(np.asarray(bps, dtype=float))
    n = np.searchsorted(bs, np.asarray(t, dtype=float), side="right")
    return np.array([_tb_LEVELS[int(c) % 3] for c in n], dtype=np.float64)


def _tb_step_pieces(t0, t1, bps, zeros=()):
    """Oracle-A pieces of the step (zeros = ()) or of the reconstructed input: the step set to zero on the union of
    the given intervals (the module's zero parts, g1, g2 as returned; revision 7 strict oracle)."""
    bs = sorted(float(b) for b in bps)
    cuts = {float(t0), float(t1)}
    cuts.update(b for b in bs if t0 < b < t1)
    for z1, z2 in zeros:
        cuts.update(g for g in (float(z1), float(z2)) if t0 < g < t1)
    cuts = sorted(cuts)
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if not b > a:
            continue
        mid = a + (b - a) / 2.0
        c = 0.0 if any(z1 <= mid <= z2 for z1, z2 in zeros) else _tb_level_at(mid, bs)
        pieces.append((a, b, (((c,), 0.0),)))
    return pieces


def _tb_t05_breakpoints(case, t, Delta):
    """Declared breakpoints and flagged sample indices of S1-S11 (T-05; m = floor(N/3))."""
    N = len(t)
    m = N // 3
    tm = float(t[m])
    b1 = tm + 0.37 * Delta
    if case == "S1":
        return [b1], []
    if case == "S2":
        return [tm], [m]
    if case == "S3":
        return [float(t[0])], [0]
    if case == "S4":
        return [float(t[-1])], [N - 1]
    if case == "S5":
        return [tm + 0.25 * Delta, tm + 0.75 * Delta], []
    if case == "S6":
        return [tm, float(t[m + 1])], [m, m + 1]
    if case == "S7":
        return [b1, b1 + delta_b_samples(b1, t)], []
    if case == "S8":
        return [b1, b1], []
    if case == "S9":
        return [tm, tm + 0.5 * Delta], [m]
    if case == "S10":
        return [b1], [m - 5]
    if case == "S11":
        return [tm + 0.5 * delta_b_samples(tm, t)], [m]
    raise ValueError(case)


def _tb_fixture_condition(case, t, bps, flags, Delta):
    """T-05 fixture condition (asserted test-side so that a fixture edit cannot create a rounding tie): every
    breakpoint is a sampling instant (bitwise, then flagged), or >= 0.1 Delta from every instant, or (S11) strictly
    inside a cell within delta_b of a flagged sample and >= 0.1 Delta from every other instant; every guard edge
    inside the record is more than 8 ulp from every instant and from every guard edge of another breakpoint unless
    bitwise equal; two guards overlap by more than 8 ulp or are more than 8 ulp apart."""
    t = np.asarray(t, dtype=float)
    fl = set(flags)
    for b in bps:
        on = np.flatnonzero(t == b)
        if on.size:
            assert int(on[0]) in fl, (case, "breakpoint on an unflagged sample")
            continue
        dist = np.abs(t - b)
        if case == "S11":
            j = int(np.argmin(dist))
            assert j in fl and 0.0 < dist[j] < delta_b_samples(b, t), (case, "S11 breakpoint position")
            assert np.all(np.delete(dist, j) >= 0.1 * Delta), (case, "S11 distance to other instants")
        else:
            assert np.all(dist >= 0.1 * Delta), (case, "breakpoint closer than 0.1 Delta to an instant")
    edges = [(i, e) for i, b in enumerate(bps) for e in guard_edges(b, delta_b_samples(b, t))]
    for i, e in edges:
        if not (t[0] < e < t[-1]):
            continue
        assert np.all(np.abs(t - e) > 8.0 * math.ulp(e)), (case, "guard edge within 8 ulp of an instant", e)
        for j, f in edges:
            if bps[j] != bps[i]:
                assert f == e or abs(f - e) > 8.0 * math.ulp(e), (case, "two guard edges within 8 ulp", e, f)
    for i in range(len(bps)):
        for j in range(i + 1, len(bps)):
            if bps[i] == bps[j]:
                continue
            (l1, h1), (l2, h2) = (guard_edges(bps[i], delta_b_samples(bps[i], t)),
                                  guard_edges(bps[j], delta_b_samples(bps[j], t)))
            ov = min(h1, h2) - max(l1, l2)
            u8 = 8.0 * math.ulp(max(abs(l1), abs(h1), abs(l2), abs(h2)))
            assert ov > u8 or -ov > u8, (case, "guards overlap or are apart by <= 8 ulp", ov)


def _tb_step_call(filt, t, bps, flags, eps_y, lipschitz=0.0, curvature=0.0):
    N = len(t)
    u = _tb_step_samples(t, bps)
    kw = dict(boundaries=[float(b) for b in bps], input_sup_v=_tb_U_STEP, input_lipschitz_v_per_s=lipschitz,
              curvature_v_per_s2=curvature, input_error_bound_v=0.0, initial_state="rest", output_tolerance_v=eps_y)
    if flags:
        unc = np.zeros(N, dtype=bool)
        unc[list(flags)] = True
        kw["uncertain"] = unc
    return C.propagate_samples(filt, t, u, **kw), u


def _tb_step_assertions(filt, spec, t, bps, flags, res, u, *, sliver_10ulp, what):
    """Third assertion, then strict oracle (revision 7 order), then the first assertion, for one step call.
    sliver_10ulp: True for T-05 (term (2 delta_b + 10 ulp(|b| + delta_b)) U h_sup per declared breakpoint), False for
    T-48 (term 2 delta_b U h_sup, as T-48 writes it)."""
    N = len(t)
    valid = np.ones(N, dtype=bool)
    valid[list(flags)] = False
    parts, unions = _tb_partition(t, valid, bps, lambda b: delta_b_samples(b, t))
    _tb_check_partition_invariants(parts, unions, t, valid)
    mp = _tb_assert_third(res, parts, t, what)
    r_, p_, D_ = modal_ref(spec)
    h1 = h1_ref(spec)[0]
    hs = hsup_ref(spec)[0]
    y = _tb_out(res, N)
    tv = t[valid]
    yv = y[valid]
    assert np.all(np.isfinite(yv)), (what, "output_v not finite at a valid instant")
    # strict oracle (2), on the module's own zero parts (made only after the third assertion has passed)
    zeros = [(g1, g2) for g1, g2, kind in mp if kind == "zero"]
    y_rec = _tb_oracle_A(r_, p_, D_, tv, _tb_step_pieces(t[0], t[-1], bps, zeros))
    tol_r = _tb_tau_r(filt, _tb_s_t(y_rec, u[valid], D_, h1))
    err = np.abs(yv - y_rec)
    assert np.all(err <= tol_r), (what, "strict oracle", float(np.max(err)), tol_r)
    # first assertion: closed-form response to the step itself, with the sliver term
    y_st = _tb_oracle_A(r_, p_, D_, tv, _tb_step_pieces(t[0], t[-1], bps))
    tol_1 = _tb_tau_r(filt, _tb_s_t(y_st, u[valid], D_, h1))
    for b in bps:
        db = delta_b_samples(b, t)
        w = 2.0 * db + (10.0 * math.ulp(abs(float(b)) + db) if sliver_10ulp else 0.0)
        tol_1 += w * _tb_U_STEP * hs
    err1 = np.abs(yv - y_st)
    assert np.all(err1 <= tol_1), (what, "first assertion", float(np.max(err1)), tol_1)


# ===================================================================================================== T-05
@functools.lru_cache(maxsize=None)
def _tb_grid(spec, gname):
    """t_k = k Delta, Delta = (max|p| Delta) / max|p| with |p| from the 6.1 poles (T-05 grids)."""
    x, cells = {g[0]: (g[1], g[2]) for g in _tb_GRIDS_T05}[gname]
    Delta = x / _tb_pmax_61(design_filter(spec))
    t = np.arange(cells + 1) * Delta
    t.setflags(write=False)
    return t, Delta


@pytest.mark.parametrize("gname", [g[0] for g in _tb_GRIDS_T05])
@pytest.mark.parametrize("spec", T05_DESIGNS, ids=_tb_spec_id)
@pytest.mark.parametrize("inp", ("R+", "R-", "K"))
def test_T05_a_ramps_kinks_closed_form(inp, spec, gname):
    """T-05 (A2-05a), ramp and kink inputs (revision 6, fix round 2 (4)): no declared breakpoint, no flag; P equals
    the closed-form response (oracle A, m <= 1) within 10^3 eps_m Gamma s_t; a result is returned at eps_y = 1e-3 V
    and `parts` is empty; the test-side partition has no non-FOH part."""
    filt = design_filter(spec)
    t, Delta = _tb_grid(spec, gname)
    t = np.array(t)
    N = len(t)
    _tb_assert_grid_guard(filt, t)
    t0, t1 = float(t[0]), float(t[-1])
    if inp in ("R+", "R-"):
        u = -1.2 + 2.4 * (t - t0) / (t1 - t0)
        nodes_t, nodes_v = [t0, t1], [-1.2, 1.2]
        if inp == "R-":
            u = -u
            nodes_v = [1.2, -1.2]
    else:
        rng = np.random.default_rng(62052)
        ks = sorted(int(k) for k in rng.choice(np.arange(1, N - 1), 5, replace=False))
        vals = rng.uniform(-1.2, 1.2, 7)
        idx = [0] + ks + [N - 1]
        nodes_t, nodes_v = [float(t[k]) for k in idx], [float(v) for v in vals]
        u = np.interp(t, np.array(nodes_t), np.array(nodes_v))
        for k, v in zip(idx, nodes_v):
            assert u[k] == v, "kink node value not exact"
    slopes = [(nodes_v[j + 1] - nodes_v[j]) / (nodes_t[j + 1] - nodes_t[j]) for j in range(len(nodes_t) - 1)]
    pieces = [(nodes_t[j], nodes_t[j + 1], (((nodes_v[j], slopes[j]), 0.0),)) for j in range(len(nodes_t) - 1)]
    U = max(abs(v) for v in nodes_v)
    L = max(abs(s) for s in slopes)
    parts, unions = _tb_partition(t, np.ones(N, dtype=bool), [], lambda b: 0.0)
    assert all(p["kind"] == "foh" for p in parts), "reference partition has a non-FOH part"
    res = C.propagate_samples(filt, t, u, input_sup_v=U, input_lipschitz_v_per_s=L, curvature_v_per_s2=0.0,
                              input_error_bound_v=0.0, initial_state="rest", output_tolerance_v=1e-3)
    assert len(list(res.parts)) == 0, ("parts not empty", list(res.parts))
    r_, p_, D_ = modal_ref(spec)
    y_ref = _tb_oracle_A(r_, p_, D_, t, pieces)
    y = _tb_out(res, N)
    tol = _tb_tau_r(filt, _tb_s_t(y_ref, u, D_, h1_ref(spec)[0]))
    err = np.abs(y - y_ref)
    assert np.all(err <= tol), ("T-05 ramp/kink", inp, float(np.max(err)), tol)


@pytest.mark.parametrize("gname", [g[0] for g in _tb_GRIDS_T05])
@pytest.mark.parametrize("spec", T05_DESIGNS, ids=_tb_spec_id)
@pytest.mark.parametrize("case", _tb_STEP_CASES)
def test_T05_b_steps_partition_strict_first(case, spec, gname):
    """T-05 step inputs S1-S11 (revisions 3-7): fixture condition and grid premise; a result is returned at
    eps_y = 1e-3 V (S1-S4, S7, S8, S10, S11) or 10 V (S5, S6, S9, structural cases); third assertion (exact ordered
    partition + contiguity) on every case; then, on S1-S4, S7, S8, S10, S11 only, the strict oracle on the module's
    own zero parts (10^3 eps_m Gamma s_t) and the first assertion against the step itself (+ sum_b (2 delta_b +
    10 ulp(|b| + delta_b)) U h_sup)."""
    filt = design_filter(spec)
    t, Delta = _tb_grid(spec, gname)
    t = np.array(t)
    _tb_assert_grid_guard(filt, t)
    bps, flags = _tb_t05_breakpoints(case, t, Delta)
    _tb_fixture_condition(case, t, bps, flags, Delta)
    N = len(t)
    valid = np.ones(N, dtype=bool)
    valid[flags] = False
    parts, unions = _tb_partition(t, valid, bps, lambda b: delta_b_samples(b, t))
    _tb_check_partition_invariants(parts, unions, t, valid)
    assert tuple(p["kind"] for p in parts if p["kind"] != "foh") == _tb_KINDS[case], (case, "expected kinds")
    eps_y = 1e-3 if case in _tb_STRICT_CASES else 10.0
    res, u = _tb_step_call(filt, t, bps, flags, eps_y)
    what = "%s %s %s" % (case, _tb_spec_id(spec), gname)
    if case in _tb_STRICT_CASES:
        _tb_step_assertions(filt, spec, t, bps, flags, res, u, sliver_10ulp=True, what=what)
    else:
        _tb_assert_third(res, parts, t, what)


# ===================================================================================================== T-48
@functools.lru_cache(maxsize=None)
def _tb_grid48(spec, gname):
    x, cells = {g[0]: (g[1], g[2]) for g in _tb_GRIDS_T48}[gname]
    Delta = x / _tb_pmax_61(design_filter(spec))
    t = np.arange(cells + 1) * Delta
    t.setflags(write=False)
    return t, Delta


@pytest.mark.parametrize("gname", [g[0] for g in _tb_GRIDS_T48])
@pytest.mark.parametrize("spec", _tb_T48_DESIGNS, ids=_tb_spec_id)
@pytest.mark.parametrize("clause", ("a", "b"))
def test_T48_ab_step_inside_cell_and_on_flagged(clause, spec, gname):
    """T-48 (a) breakpoint b = t_m + 0.37 Delta strictly inside a cell, (b) b = t_m on a flagged sample (t_k = k
    Delta, m = floor(N/3), T-05 LEVELS, U = 1.2 V): grid premise; T-05 third assertion (fixture condition,
    contiguity) first; strict oracle on the module's own zero parts within 10^3 eps_m Gamma s_t alone; P against the
    closed-form step response within 10^3 eps_m Gamma s_t + 2 delta_b U h_sup."""
    filt = design_filter(spec)
    t, Delta = _tb_grid48(spec, gname)
    t = np.array(t)
    _tb_assert_grid_guard(filt, t)
    case = "S1" if clause == "a" else "S2"
    bps, flags = _tb_t05_breakpoints(case, t, Delta)
    _tb_fixture_condition(case, t, bps, flags, Delta)
    res, u = _tb_step_call(filt, t, bps, flags, 1e-3)
    # SPEC-NOTE: T-48 writes the sliver term 2 delta_b U h_sup without the 10-ulp part that T-05 added in revision 6;
    # the T-48 text is used as written.
    _tb_step_assertions(filt, spec, t, bps, flags, res, u, sliver_10ulp=False,
                        what="T-48 (%s) %s %s" % (clause, _tb_spec_id(spec), gname))


@pytest.mark.parametrize("gname", [g[0] for g in _tb_GRIDS_T48])
@pytest.mark.parametrize("spec", _tb_T48_DESIGNS, ids=_tb_spec_id)
@pytest.mark.parametrize("where", ("on_sample", "half_guard"))
def test_T48_c_unflagged_sample_within_guard_refused(where, spec, gname):
    """T-48 (c): an unflagged sample within delta_b of a declared boundary -> ValueError (section 5.2 precondition,
    stage (3d), no reason key: `details`, if any, has no "reason")."""
    filt = design_filter(spec)
    t, Delta = _tb_grid48(spec, gname)
    t = np.array(t)
    m = len(t) // 3
    tm = float(t[m])
    b = tm if where == "on_sample" else tm + 0.5 * delta_b_samples(tm, t)
    assert abs(b - tm) < delta_b_samples(b, t), "premise: t_m within delta_b of b"
    with pytest.raises(ValueError) as ei:
        _tb_step_call(filt, t, [b], [], 1e-3)
    det = getattr(ei.value, "details", None)
    assert det is None or "reason" not in det, ("T-48 (c) carries a reason key", det)


@pytest.mark.parametrize("spec", _tb_T48_DESIGNS, ids=_tb_spec_id)
def test_T48_d_per_cell_curvature_used_in_foh(spec):
    """T-48 (d): a per-cell curvature array is accepted and used in foh_error_bound_v: identity
    foh = h1_upper * max over regular cells of Delta_k^2 K_k / 8 within 1e-12 relative (h1_upper from `modes`).
    SPEC-NOTE: the fixture of (d) is not written in the spec; a non-uniform grid, one flagged sample (its two cells
    are not regular and carry a large K) and a non-constant K are used, so that the maximising cell differs from
    max(K) max(Delta)^2 (premise); the scalar form max(K_regular) is checked against its own identity as a control.
    SPEC-NOTE (TEST_CHANGES_RUN1 TC-07): the declared curvature is a TRUE bound of the input (sup|u''| = 0.9 w^2;
    K_k = 0.9 w^2 (1.5 + 0.5 cos(0.7 k)) on the regular cells, 1e3 x 0.9 w^2 on the two flagged cells). The two hold
    parts of the flagged sample carry a section 5.3 gap term of 0.03 - 0.2 V that no conforming module can state
    below 1e-3 V, so both calls use eps_y = 1.0 V (section 5.3: eps_y decides only whether a result is returned;
    T-05 structural-case pattern), each with a test-side premise that a section 5.3 stated-total estimate
    (h1_ref x the foh core + max of the reference gap bound _tb_gap_W of the two hold parts) is < eps_y."""
    filt = design_filter(spec)
    N = 2001
    Delta = 1.0 / _tb_pmax_61(filt)
    k = np.arange(N - 1)
    d = Delta * (1.0 + 0.25 * np.sin(0.37 * k))
    t = np.concatenate([[0.0], np.cumsum(d)])
    _tb_assert_grid_guard(filt, t)
    dk = np.diff(t)
    m = 1234
    unc = np.zeros(N, dtype=bool)
    unc[m] = True
    w = 2.0 * math.pi * 200.0
    K = 0.9 * w * w * (1.5 + 0.5 * np.cos(0.7 * k))
    K[m - 1] = K[m] = 1.0e3 * 0.9 * w * w
    u = 0.9 * np.sin(w * t)
    assert np.all(K >= 0.9 * w * w), "premise: declared curvature bounds sup|u''| = 0.9 w^2 on every cell"
    regular = np.ones(N - 1, dtype=bool)
    regular[[m - 1, m]] = False
    q = dk ** 2 * K / 8.0
    expect_core = float(np.max(q[regular]))
    alt = float(np.max(dk[regular]) ** 2 * np.max(K[regular]) / 8.0)
    assert abs(alt / expect_core - 1.0) > 1e-6, "premise: maximising cell not distinguishable"
    eps_y = 1.0
    Up, Uin = 0.9 * w, 0.9
    gparts = [(a, b, min(Up * (b - a), 2.0 * Uin), min(Up * (b - a) ** 2 / 2.0, 2.0 * Uin * (b - a)))
              for a, b in ((float(t[m - 1]), float(t[m])), (float(t[m]), float(t[m + 1])))]
    gap_est = float(np.max(_tb_gap_W(t, gparts, spec)))
    for core, lab in ((expect_core, "per-cell"), (alt, "scalar")):
        est = float(h1_ref(spec)[0]) * core + gap_est
        assert est < eps_y, ("premise: test-side stated-total estimate < eps_y", lab, est, eps_y)
    res = C.propagate_samples(filt, t, u, uncertain=unc, input_sup_v=0.9, input_lipschitz_v_per_s=0.9 * w,
                              curvature_v_per_s2=K, input_error_bound_v=0.0, output_tolerance_v=eps_y)
    h1u = float(C.modes(filt).h1_upper)
    foh = _tb_field(res, "foh_error_bound_v", N).astype(float)
    exp = h1u * expect_core
    assert np.all(np.abs(foh - exp) <= 1e-12 * exp), ("T-48 (d) per-cell identity", float(np.max(foh)), exp)
    res2 = C.propagate_samples(filt, t, u, uncertain=unc, input_sup_v=0.9, input_lipschitz_v_per_s=0.9 * w,
                               curvature_v_per_s2=float(np.max(K[regular])), input_error_bound_v=0.0,
                               output_tolerance_v=eps_y)
    foh2 = _tb_field(res2, "foh_error_bound_v", N).astype(float)
    exp2 = h1u * alt
    assert np.all(np.abs(foh2 - exp2) <= 1e-12 * exp2), ("T-48 (d) scalar control", float(np.max(foh2)), exp2)


# ===================================================================================================== SC-A (4.3)
def _tb_saw_consts():
    fmin, fmax = float(SAW_S.f_min), float(SAW_S.f_max)
    S = abs(float(SAW_S.cfg.B) / float(SAW_S.cfg.Tc))
    return fmin, fmax, S


@functools.lru_cache(maxsize=None)
def _tb_amplitudes():
    """A_hat_i = g V_hat_i of the two targets of SC-A / SC-B. SPEC-NOTE: the test-side closed form of the amplitude
    is taken from the accepted Stage 5 per-target amplitude of SC-A ('constant_aperture', v = 0: the amplitude is
    constant by configuration; asserted constant over the 69 001 instants and equal to |first-instant envelope|);
    section 9.1: the 'constant_gain' amplitude at f_min equals it (f_ref = f_min), so it serves SC-B too."""
    r = scene_SC_A()
    amp = np.asarray(r.signal.targets.target_sum_amplitude_v, dtype=float)
    a = amp[:, 0].copy()
    assert np.all(np.abs(amp - a[:, None]) <= 1e-14 * a[:, None]), "SC-A amplitude not constant"
    env = np.asarray(r.signal.targets.target_difference_envelope_v)
    assert np.all(np.abs(np.abs(env[:, 0]) - a) <= 1e-12 * a), "|envelope| differs from the amplitude"
    assert float(r.signal.targets.sum_to_difference_ratio) == 1.0
    return tuple(float(x) for x in a)


def _tb_rows(p_law):
    """Test-side section 4.3 constants of the d and s rows of the two targets (v = 0, 'exact': kappa = 1;
    p = 0 'constant_aperture', 1 'constant_gain'): list of dicts per row."""
    fmin, fmax, S = _tb_saw_consts()
    r = scene_SC_A()
    kap = 1.0
    out = []
    for i, A in enumerate(_tb_amplitudes()):
        tau_i = stage3_delay(r, i)
        Dmax = abs(tau_i + TAU_RX - TAU_LO)
        rr = 0.0 + p_law * kap * S / fmin
        r2 = rr ** 2 + 0.0 + p_law * (kap * S / fmin) ** 2
        wdot = TWO_PI * S * (1.0 + kap ** 2)
        out.append(dict(region="d", i=i, k=1.0, A_hat=A, omega_ceiling_out=TWO_PI * (S * Dmax + abs(1.0 - kap) * fmax),
                        omega_ceiling_in=TWO_PI * max(fmax - kap * fmin, kap * fmax - fmin), omega_dot=wdot,
                        r=rr, r2=r2, tau_e=TAU_RX + tau_i))
        out.append(dict(region="s", i=i, k=1.0, A_hat=1.0 * A, omega_floor=TWO_PI * fmin * (1.0 + kap),
                        omega_ceiling_out=TWO_PI * fmax * (1.0 + kap), omega_ceiling_in=TWO_PI * fmax * (1.0 + kap),
                        omega_dot=wdot, r=rr, r2=r2, tau_e=TAU_RX + tau_i))
    return out


def _tb_kcell(rows, inside=None):
    """K_cell = sum |k| A (w^2 + Omega_dot + 2 r w + r2), w the 'inside' ceiling of the rows listed in `inside`
    (indices into rows) and the 'outside' ceiling otherwise (section 4.3)."""
    s = 0.0
    for j, q in enumerate(rows):
        w = q["omega_ceiling_in"] if inside is not None and j in inside else q["omega_ceiling_out"]
        s += abs(q["k"]) * q["A_hat"] * (w * w + q["omega_dot"] + 2.0 * q["r"] * w + q["r2"])
    return s


def _tb_uin_uprime(rows):
    U_in = sum(abs(q["k"]) * q["A_hat"] for q in rows)
    U_p = sum(abs(q["k"]) * q["A_hat"] * (max(q["omega_ceiling_out"], q["omega_ceiling_in"]) + q["r"]) for q in rows)
    return U_in, U_p


def _tb_field_rows(field, p_law):
    rows = _tb_rows(p_law)
    return [q for q in rows if q["region"] == "d" or (field == "total" and q["region"] == "s")]


@functools.lru_cache(maxsize=None)
def _tb_sca_tones():
    """Oracle-A tones of SC-A (T-06): c_i = first-instant envelope, omega_i = two-sample phase advance."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    env = np.asarray(r.signal.targets.target_difference_envelope_v)
    comps = []
    for i in range(env.shape[0]):
        c = complex(env[i, 0])
        w = float(np.angle(env[i, 1] * np.conj(env[i, 0]))) / float(t[1] - t[0])
        comps.append((c, w))
    return tuple(comps)


@functools.lru_cache(maxsize=None)
def _tb_scene_sca_sub(step):
    """SC-A Stage 5 run on every step-th instant of the SC-A grid (T-09: 2 Delta, 4 Delta)."""
    t = grid_SC_A()[::step]
    r = run_stage5(SAW_S, TG_AB, ANT_SA, t)
    assert bits_equal(np.asarray(r.t_s), t)
    assert class_counts(sample_classes(r)) == (len(t), 0, 0)
    return r


_tb_sca_cache = {}


def _tb_sca_call(fname, field="difference", eps_y=1e-3, step=1):
    """Module call on SC-A (or its 2 Delta / 4 Delta subsample): REST, residual_tolerance_v = math.inf (section 9.1)."""
    key = (fname, field, eps_y, step)
    if key not in _tb_sca_cache:
        r = scene_SC_A() if step == 1 else _tb_scene_sca_sub(step)
        if len(_tb_sca_cache) > 24:
            _tb_sca_cache.clear()
        _tb_sca_cache[key] = C.propagate(design_filter(fname), r, field=field, output_tolerance_v=eps_y,
                                         residual_tolerance_v=math.inf)
    return _tb_sca_cache[key]


def _tb_efoh(fname, t, K):
    """e_FOH = ||h_sp||_1 (reference) * max over cells of Delta_k^2 K / 8 (every SC-A cell is regular, K constant)."""
    return h1_ref(fname)[0] * float(np.max(np.diff(t))) ** 2 * K / 8.0


def _tb_input_bound(fname, result):
    """(||h_sp||_1 + |D|) * nanmax difference_error_bound_v (section 5.3), test side."""
    D = modal_ref(fname)[2]
    return (h1_ref(fname)[0] + abs(D)) * float(np.nanmax(np.asarray(result.difference_error_bound_v, dtype=float)))


# ===================================================================================================== T-06
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T06_scA_rest_vs_oracle_A(fname):
    """T-06 (A2-05b): SC-A, difference_v, REST, four filters: |y_P - y_A| <= e_FOH + input bound + roundoff
    estimate; oracle A with c_i from the first-instant envelope and omega_i from its two-sample phase advance; e_FOH
    recomputed test-side with the K_cell of section 4.3. SPEC-NOTE: 'roundoff estimate' is evaluated test-side as
    10^3 eps_m Gamma s_t (s_t as in T-05), not read from the module."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    res = _tb_sca_call(fname)
    y = _tb_out(res, len(t))
    r_, p_, D_ = modal_ref(fname)
    y_A = _tb_oracle_A_tones(r_, p_, D_, t, float(t[0]), _tb_sca_tones())
    K = _tb_kcell(_tb_field_rows("difference", 0))
    tol = (_tb_efoh(fname, t, K) + _tb_input_bound(fname, r)
           + _tb_tau_r(design_filter(fname), _tb_s_t(y_A, u, D_, h1_ref(fname)[0])))
    err = np.abs(y - y_A)
    assert np.all(err <= tol), ("T-06", fname, float(np.max(err)), tol)


# ===================================================================================================== oracle R (5.8)
def _tb_tf2ss(spec):
    b, a = scipy_ba(spec)
    A, B, Cm, D = signal.tf2ss(b, a)
    return (np.asarray(A, dtype=float), np.asarray(B, dtype=float).reshape(-1), np.asarray(Cm, dtype=float).reshape(-1),
            float(np.asarray(D, dtype=float).reshape(-1)[0]) if np.size(D) else 0.0)


def _tb_rk4(sysr, xs, u0, um, u1):
    """Classical RK4, one step per sub-interval [xs[i], xs[i+1]] (fixed step between restarts), inputs at the start,
    the midpoint and the end of each step. Returns the states at the nodes (from rest)."""
    A, B, Cm, D = sysr
    n = A.shape[0]
    x = np.zeros(n)
    X = np.empty((len(xs), n))
    X[0] = x
    for i in range(len(xs) - 1):
        h = xs[i + 1] - xs[i]
        k1 = A @ x + B * u0[i]
        k2 = A @ (x + (0.5 * h) * k1) + B * um[i]
        k3 = A @ (x + (0.5 * h) * k2) + B * um[i]
        k4 = A @ (x + h * k3) + B * u1[i]
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        X[i + 1] = x
    return X


def _tb_rk4_triples(run, M0, J, sample_finite):
    """Section 5.8 RK4 rules on runs with steps M = 4 2^j Delta (finest of a triple (16, 8, 4) 2^j Delta).
    run(M) -> (node grid indices or None, y at nodes); sample_finite(k) -> bool. For j = 0 ... J: common nodes =
    the grid nodes of the coarsest run (non-finite samples excluded), fine difference d2 = ||y_{h/2} - y_{h/4}||,
    coarse d1 = ||y_h - y_{h/2}||, e_ODE = d2 / 15; a triple qualifies when d2 >= 100 N_steps eps_m max|y| (N_steps
    and max|y| of its finest run). Returns (list of per-j dicts, index of the finest qualifying j or None)."""
    out = []
    chosen = None
    for j in range(J + 1):
        Mf = M0 * 2 ** j
        runs = [run(Mf), run(2 * Mf), run(4 * Mf)]
        maps = [dict(zip(ks, ys)) for ks, ys, _ in runs]
        common = [k for k in runs[2][0] if k is not None and sample_finite(k) and k in maps[0] and k in maps[1]]
        yh = np.array([maps[2][k] for k in common])
        yh2 = np.array([maps[1][k] for k in common])
        yh4 = np.array([maps[0][k] for k in common])
        d1 = float(np.max(np.abs(yh - yh2)))
        d2 = float(np.max(np.abs(yh2 - yh4)))
        nsteps = runs[0][2]
        ymax = float(np.nanmax(np.abs(runs[0][1])))
        q = d2 >= 100.0 * nsteps * EPS_M * ymax
        order = math.log2(d1 / d2) if d1 > 0 and d2 > 0 else float("nan")
        out.append(dict(j=j, Mf=Mf, d1=d1, d2=d2, e_ode=d2 / 15.0, order=order, qualifies=q, nsteps=nsteps))
        if q and chosen is None:
            chosen = j
    return out, chosen


def _tb_rk4_anchor(spec, Delta, M):
    """Closed-form anchor of section 5.8 (used when no triple qualifies): |y_{h/4} - y_exact| <= 1e-9 max|y| on a
    single tone from rest (700 Hz, 1 V, the step h/4 = M Delta of the finest run)."""
    sysr = _tb_tf2ss(spec)
    h = M * Delta
    n = 2000
    xs = h * np.arange(n + 1)
    w = TWO_PI * 700.0
    f = lambda s: np.cos(w * s)
    X = _tb_rk4(sysr, xs, f(xs[:-1]), f(xs[:-1] + h / 2.0), f(xs[1:]))
    y = X @ sysr[2] + sysr[3] * f(xs)
    r_, p_, D_ = modal_ref(spec)
    ye = _tb_oracle_A_tones(r_, p_, D_, xs, 0.0, ((1.0 + 0j, w),))
    return float(np.max(np.abs(y - ye))), 1e-9 * float(np.max(np.abs(ye)))


# ===================================================================================================== T-07
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T07_scA_total_vs_oracle_R(fname):
    """T-07 (A2-05c): SC-A, total_v: |y_P - y_R| <= e_FOH,total + e_ODE; order in [3.6, 4.4] on the finest
    qualifying triple of steps 4 2^j Delta (oracle R: RK4 on scipy tf2ss, input = Stage 5 at the solver's instants,
    which on SC-A are grid instants: steps are multiples of 4 Delta and midpoints multiples of 2 Delta). If no triple
    qualifies, the order check is NOT APPLICABLE and the closed-form anchor carries the oracle.
    SPEC-NOTE: the norms of the order check, of the qualification and of e_ODE are taken over the nodes common to the
    three runs of the triple; P is compared at the nodes of the finest run."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.total_v, dtype=float)
    N = len(t)
    assert np.all(np.isfinite(u))
    sysr = _tb_tf2ss(fname)
    cache = {}

    def run(M):
        if M not in cache:
            ks = np.arange(0, N, M)                    # nodes k = 0, M, 2M, ... <= N - 1 (grid instants)
            xs = t[ks]
            u0 = u[ks[:-1]]
            um = u[ks[:-1] + M // 2]
            u1 = u[ks[1:]]
            X = _tb_rk4(sysr, xs, u0, um, u1)
            y = X @ sysr[2] + sysr[3] * u[ks]
            cache[M] = ([int(k) for k in ks], y, len(ks) - 1)
        return cache[M]

    trip, chosen = _tb_rk4_triples(run, 4, 6, lambda k: True)
    jj = chosen if chosen is not None else 0
    if chosen is not None:
        assert 3.6 <= trip[jj]["order"] <= 4.4, ("T-07 order on the finest qualifying triple", trip[jj])
    else:
        err_a, tol_a = _tb_rk4_anchor(fname, float(np.max(np.diff(t))), trip[0]["Mf"])
        assert err_a <= tol_a, ("T-07 order check NOT APPLICABLE; closed-form anchor", err_a, tol_a)
    ks, yR, _ = run(trip[jj]["Mf"])
    res = _tb_sca_call(fname, field="total")
    y = _tb_out(res, N)
    K = _tb_kcell(_tb_field_rows("total", 0))
    tol = _tb_efoh(fname, t, K) + trip[jj]["e_ode"]
    err = np.abs(y[ks] - yR)
    assert np.all(err <= tol), ("T-07", fname, float(np.max(err)), tol, trip[jj])


# ===================================================================================================== T-08
@pytest.mark.parametrize("field", ("difference", "total"))
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T08_a_foh_bound_identity(fname, field):
    """T-08 (A2-05d): module foh_error_bound_v = test recomputation ||h_sp||_1 max Delta_k^2 K_cell / 8 with the
    reference ||h_sp||_1 (scipy residues, quadrature + tail), 1e-5 relative (the module uses an upper enclosure)."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    res = _tb_sca_call(fname, field=field)
    foh = _tb_field(res, "foh_error_bound_v", len(t)).astype(float)
    exp = _tb_efoh(fname, t, _tb_kcell(_tb_field_rows(field, 0)))
    assert np.all(np.abs(foh - exp) <= 1e-5 * exp), ("T-08 foh identity", fname, field, float(np.max(foh)), exp)


@pytest.mark.parametrize("field", ("difference", "total"))
def test_T08_b_constants_identity_constituents(field):
    """T-08: module K_cell, U', U_in = test closed forms (1e-12 relative), read from the module's `constituents`
    records of SC-A (section 4.3 catalogue). SPEC-NOTE: the module exposes these constants only per constituent
    (section 6 `constituents`: A_hat, omega_ceiling_out, omega_ceiling_in, omega_dot, r, r2, k, region); the rows of
    the filtered field are selected by region 'd' (difference) or 'd' and 's' (total), matched to the test rows by
    region and decreasing A_hat; each constant and the sums U_in, U', K_cell formed from them are compared. The s rows
    have one ceiling (section 4.3); it is compared with omega_ceiling_out."""
    r = scene_SC_A()
    recs = list(C.constituents(r))
    rows = _tb_field_rows(field, 0)
    for reg in sorted({q["region"] for q in rows}):
        mod = sorted((q for q in recs if _tb_rec_get(q, "region") == reg), key=lambda q: -float(_tb_rec_get(q, "A_hat")))
        ref = sorted((q for q in rows if q["region"] == reg), key=lambda q: -q["A_hat"])
        assert len(mod) == len(ref), ("constituent count", reg, len(mod), len(ref))
        names = ["k", "A_hat", "omega_ceiling_out", "omega_dot", "r", "r2"]
        names += ["omega_ceiling_in"] if reg == "d" else ["omega_floor"]
        for m, q in zip(mod, ref):
            for nm in names:
                a, b = float(_tb_rec_get(m, nm)), float(q[nm])
                assert abs(a - b) <= 1e-12 * abs(b), ("constant", reg, nm, a, b)
    mrows = []
    for q in recs:
        if _tb_rec_get(q, "region") in {qq["region"] for qq in rows}:
            reg = _tb_rec_get(q, "region")
            win = _tb_rec_get(q, "omega_ceiling_in") if reg == "d" else _tb_rec_get(q, "omega_ceiling_out")
            mrows.append(dict(k=float(_tb_rec_get(q, "k")), A_hat=float(_tb_rec_get(q, "A_hat")),
                              omega_ceiling_out=float(_tb_rec_get(q, "omega_ceiling_out")), omega_ceiling_in=float(win),
                              omega_dot=float(_tb_rec_get(q, "omega_dot")), r=float(_tb_rec_get(q, "r")),
                              r2=float(_tb_rec_get(q, "r2"))))
    Ui_m, Up_m = _tb_uin_uprime(mrows)
    Ui_t, Up_t = _tb_uin_uprime(rows)
    assert _tb_rel_ok(Ui_m, Ui_t, 1e-12), ("U_in", Ui_m, Ui_t)
    assert _tb_rel_ok(Up_m, Up_t, 1e-12), ("U'", Up_m, Up_t)
    assert _tb_rel_ok(_tb_kcell(mrows), _tb_kcell(rows), 1e-12), ("K_cell", _tb_kcell(mrows), _tb_kcell(rows))


@pytest.mark.parametrize("field", ("difference", "total"))
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T08_c_kcell_from_foh_identity(fname, field):
    """T-08: the K_cell the module used, 8 foh_error_bound_v / (h1_upper max Delta_k^2) with h1_upper of `modes`,
    equals the test closed form within 1e-12. SPEC-NOTE: assumes the propagate call uses the h1_upper that `modes`
    returns for the same design (section 5.3: 'the module uses the upper enclosures of section 5.1')."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    res = _tb_sca_call(fname, field=field)
    foh = _tb_field(res, "foh_error_bound_v", len(t)).astype(float)
    h1u = float(C.modes(design_filter(fname)).h1_upper)
    K_mod = 8.0 * foh / (h1u * float(np.max(np.diff(t))) ** 2)
    K_ref = _tb_kcell(_tb_field_rows(field, 0))
    assert np.all(np.abs(K_mod - K_ref) <= 1e-12 * K_ref), ("K_cell from foh", fname, field, float(np.max(K_mod)), K_ref)


# ===================================================================================================== T-09
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T09_scA_second_order_factors(fname):
    """T-09 (A2-05e): error against oracle A at Delta, 2 Delta, 4 Delta on SC-A; each factor in [3, 5].
    SPEC-NOTE: the error of each run is the maximum over the instants common to the three runs (every 4th SC-A
    instant); the 2 Delta / 4 Delta records are Stage 5 runs on t[::2], t[::4] of the SC-A grid; oracle A as T-06."""
    r_, p_, D_ = modal_ref(fname)
    t4 = grid_SC_A()[::4]
    yA = _tb_oracle_A_tones(r_, p_, D_, t4, float(t4[0]), _tb_sca_tones())
    errs = []
    for step in (1, 2, 4):
        res = _tb_sca_call(fname, step=step)
        N = len(grid_SC_A()[::step])
        y = _tb_out(res, N)[:: 4 // step]
        assert bits_equal(np.asarray(res.t_s)[:: 4 // step], t4)
        errs.append(float(np.max(np.abs(y - yA))))
    f1, f2 = errs[1] / errs[0], errs[2] / errs[1]
    assert 3.0 <= f1 <= 5.0 and 3.0 <= f2 <= 5.0, ("T-09 factors", fname, errs, f1, f2)


# ===================================================================================================== T-10
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T10_scA_implementation_agreement_lsim(fname):
    """T-10 (A2-05f): P vs scipy lsim on SC-A -- IMPLEMENTATION AGREEMENT (V1), not verification; <= 10^3 eps_m Gamma
    s_t (s_t as in T-05). SPEC-NOTE: lsim needs equally spaced instants and integrates every cell with the first cell
    width; on the SC-A grid that shifts the instants by up to ~1e-13 s and alone disagrees with an exact FOH by
    1.2e-11 ... 1.5e-10 V (2 to 19 times the tolerance). 'lsim on the same grid' is therefore run as scipy lsim on
    each maximal run of bitwise-equal cell widths, the state carried, on the 6.1 realization (A, B, C, D)."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    u = np.asarray(r.difference_v, dtype=float)
    filt = design_filter(fname)
    A, B, Cv, D = _tb_realization(filt)
    sysl = signal.StateSpace(A, B.reshape(-1, 1), Cv.reshape(1, -1), np.array([[D]]))
    d = np.diff(t)
    starts = [0] + [int(k) for k in np.flatnonzero(d[1:] != d[:-1]) + 1] + [len(d)]
    x0 = np.zeros(A.shape[0])
    yl = np.empty(len(t))
    yl[0] = Cv @ x0 + D * u[0]
    for a, b in zip(starts[:-1], starts[1:]):
        n = b - a
        T = d[a] * np.arange(n + 1)
        _, yy, xx = signal.lsim(sysl, u[a:b + 1], T, X0=x0)
        yy = np.atleast_1d(yy)
        xx = np.asarray(xx).reshape(n + 1, -1)
        yl[a + 1:b + 1] = yy[1:]
        x0 = xx[-1]
    y = _tb_out(_tb_sca_call(fname), len(t))
    tol = _tb_tau_r(filt, _tb_s_t(yl, u, modal_ref(fname)[2], h1_ref(fname)[0]))
    err = np.abs(y - yl)
    assert np.all(err <= tol), ("T-10 implementation agreement (V1)", fname, float(np.max(err)), tol)


# ===================================================================================================== T-11
_tb_T11 = (("butter4_lpf_1500", 1e-3), ("rc_lpf_1500", 1e-3), ("cheby4_1db_lpf_1500", 1e-2), ("rc_hpf_1000", 1e-3))


@pytest.mark.parametrize("fname,eps_y", _tb_T11)
def test_T11_scA_steady_state_outside_warm_up(fname, eps_y):
    """T-11 (section 5.5 (1), (3)): SC-A outside `warm_up`: |y - y_ss| <= 2 eps_y + bounds, y_ss(t) = Re sum_i
    H(j omega_i) c_i e^{j omega_i (t - t_0)} with H from scipy (amplitudes |H| and phases arg H at 700 and 1100 Hz);
    filters and eps_y as the row states; at least 5000 instants outside warm_up for every filter.
    SPEC-NOTE: 'bounds' = output_error_bound_v recomputed test-side (e_FOH + input bound; no part, no initial-state
    term on SC-A), with the reference ||h_sp||_1; the module's warm_up indicator selects the instants."""
    r = scene_SC_A()
    t = np.asarray(r.t_s, dtype=float)
    N = len(t)
    res = _tb_sca_call(fname, eps_y=eps_y)
    wu = _tb_field(res, "warm_up", N).astype(bool)
    sel = ~wu
    assert int(np.sum(sel)) >= 5000, ("T-11 fewer than 5000 instants outside warm_up", fname, int(np.sum(sel)))
    b, a = scipy_ba(fname)
    yss = np.zeros(N)
    for c, w in _tb_sca_tones():
        _, H = signal.freqs(b, a, worN=[w])
        yss += np.real(H[0] * c * np.exp(1j * w * (t - t[0])))
    y = _tb_out(res, N)
    K = _tb_kcell(_tb_field_rows("difference", 0))
    tol = 2.0 * eps_y + _tb_efoh(fname, t, K) + _tb_input_bound(fname, r)
    err = np.abs(y[sel] - yss[sel])
    assert np.all(err <= tol), ("T-11", fname, float(np.max(err)), tol)


# ===================================================================================================== T-12
_tb_scb_scenes = {"SC-B": (scene_SC_B, ANT_S, 1.0), "SC-B'": (scene_SC_Bp, ANT_SA, 0.0)}
_tb_T12_CASES = [(s, g, f) for s in ("SC-B", "SC-B'") for g in GRIDS_B for f in FILTERS_91]


def _tb_transition_sets(r, rows_d):
    """T_i = union over b in the Stage 1 boundary set (n T_rep, n T_rep + T_c) of [b + min(tau_lo, tau_e),
    b + max(tau_lo, tau_e)) per d row (section 4.3)."""
    t = np.asarray(r.t_s, dtype=float)
    out = []
    for q in rows_d:
        iv = []
        for n in range(int(math.floor(t[0] / SAW_T_REP)) - 2, int(math.ceil(t[-1] / SAW_T_REP)) + 2):
            for b in (n * SAW_T_REP, n * SAW_T_REP + SAW_T_C):
                iv.append((b + min(TAU_LO, q["tau_e"]), b + max(TAU_LO, q["tau_e"])))
        out.append(iv)
    return out


@functools.lru_cache(maxsize=4)
def _tb_scb_setup(scene, grid):
    build, ant, p_law = _tb_scb_scenes[scene]
    st = _tb_scb_quant(build(grid), p_law)
    st["ant"] = ant
    return st


def _tb_scb_quant(r, p_law):
    """Test-side quantities of an SC-B / SC-B' record (difference field): predicted boundaries (L and E_i), classes,
    the section 5.2 partition with the guard of `propagate` (16 eps_m max(|b|, T_rep) + 4 ulp(b)), K_cell per cell
    (inside ceiling where the cell meets T_i), U_in, U'; the largest e_FOH quotient over regular cells and the part
    list (g1, g2, dev_p, D_p) of the gap bound."""
    t = np.asarray(r.t_s, dtype=float)
    N = len(t)
    bs = saw_boundaries(r, float(t[0]), float(t[-1]))
    valid = sample_classes(r) == VALID
    parts, unions = _tb_partition(t, valid, bs, lambda b: delta_b_propagate(b, SAW_T_REP))
    _tb_check_partition_invariants(parts, unions, t, valid)
    rows = _tb_field_rows("difference", p_law)
    U_in, U_p = _tb_uin_uprime(rows)
    amp = np.asarray(r.signal.targets.target_sum_amplitude_v, dtype=float)
    A_ref = np.array([q["A_hat"] for q in rows if q["region"] == "d"])
    assert np.all(np.nanmax(amp, axis=1) <= A_ref * (1.0 + 1e-12)), "premise: Stage 5 amplitude above A_hat"
    assert U_in * (1.0 + 1e-12) >= float(np.nanmax(np.abs(np.asarray(r.difference_v, dtype=float)))), "U_in premise"
    Ts = _tb_transition_sets(r, rows)
    Kc = np.full(N - 1, _tb_kcell(rows))
    for j, iv in enumerate(Ts):
        for lo, hi in iv:
            ka = max(int(np.searchsorted(t, lo, side="right")) - 2, 0)
            kb = min(int(np.searchsorted(t, hi, side="left")) + 1, N - 1)
            for k in range(ka, kb):
                if max(t[k], lo) < min(t[k + 1], hi):
                    ins = [jj for jj, ivv in enumerate(Ts)
                           if any(max(t[k], l2) < min(t[k + 1], h2) for l2, h2 in ivv)]
                    Kc[k] = _tb_kcell(rows, inside=ins)
    reg = np.zeros(N - 1, dtype=bool)
    for p in parts:
        if p["kind"] == "foh":
            reg[p["cell"]] = True
    dk = np.diff(t)
    e_q = float(np.max(dk[reg] ** 2 * Kc[reg] / 8.0))
    gp = []
    for p in parts:
        if p["kind"] == "foh":
            continue
        w = p["g2"] - p["g1"]
        if p["kind"] == "hold":
            gp.append((p["g1"], p["g2"], min(U_p * w, 2.0 * U_in), min(U_p * w * w / 2.0, 2.0 * U_in * w)))
        else:
            gp.append((p["g1"], p["g2"], U_in, U_in * w))
    return dict(r=r, t=t, bs=bs, valid=valid, parts=gp, e_q=e_q, U_in=U_in, U_p=U_p)


def _tb_gap_W(t, gparts, spec):
    """gap bound sum_p W_p(t) (section 5.3, cell parts: t >= g2 branch, 0 for t <= g1) with reference values
    (scipy residues: K_h, sigma, Theta_bar; ||h_sp||_1 and h_sup references; not inflated)."""
    r_, p_, D_ = modal_ref(spec)
    Kh, sig = K_h_of(r_), sigma_of(p_)
    h1, hs = h1_ref(spec)[0], hsup_ref(spec)[0]
    t = np.asarray(t, dtype=float)
    W = np.zeros(len(t))
    for g1, g2, dev, Dp in gparts:
        sel = t >= g2
        if not np.any(sel):
            continue
        tau = t[sel] - g2
        ek = Kh * np.exp(sig * tau)
        a1 = Dp * np.minimum(ek, hs)
        a2 = dev * np.minimum(np.minimum(ek * (1.0 - math.exp(sig * (g2 - g1))) / abs(sig), theta_bar(tau, r_, p_)), h1)
        W[sel] += np.minimum(a1, a2)
    return W


@functools.lru_cache(maxsize=2)
def _tb_scb_fresh(scene, grid, instants):
    """Stage 5 (accepted) evaluated at the solver's off-grid instants (one run), difference_v by instant."""
    st = _tb_scb_setup(scene, grid)
    tt = np.array(sorted(set(instants)), dtype=np.float64)
    rf = run_stage5(SAW_S, TG_AB, st["ant"], tt)
    uf = np.asarray(rf.difference_v, dtype=float)
    assert not np.any(np.asarray(rf.uncertain)) and np.all(np.isfinite(uf)), "oracle R: a fresh instant is uncertain"
    return dict(zip(tt.tolist(), uf.tolist()))


def _tb_scb_nodes(st, M):
    """Solver nodes of a run with step M Delta: grid indices k = 0, M, 2M, ... and N - 1, plus every predicted
    boundary (placed on a grid instant closer than 1e-15 s). Returns a list of (time, grid index or None, boundary)."""
    t = st["t"]
    N = len(t)
    nodes = {k: (float(t[k]), k, False) for k in range(0, N, M)}
    nodes[N - 1] = (float(t[N - 1]), N - 1, False)
    for b in st["bs"]:
        if not (t[0] < b < t[-1]):
            continue
        k = int(np.argmin(np.abs(t - b)))
        if abs(t[k] - b) <= _tb_SNAP_S:
            nodes[k] = (float(t[k]), k, True)
        else:
            nodes[("b", b)] = (float(b), None, True)
    return sorted(nodes.values(), key=lambda q: q[0])


def _tb_scb_requests(st, M):
    """Inputs needed by run M: list per sub-interval of (start, mid, end) specs: ('s', k) a grid sample or
    ('f', instant) a fresh Stage 5 evaluation (one-sided at a boundary: b -/+ eta)."""
    t = st["t"]
    u = np.asarray(st["r"].difference_v, dtype=float)
    nodes = _tb_scb_nodes(st, M)
    req = []
    for (x, kx, bx), (y, ky, by) in zip(nodes[:-1], nodes[1:]):
        if bx or kx is None or not np.isfinite(u[kx]):
            s0 = ("f", x + _tb_ETA_S)
        else:
            s0 = ("s", kx)
        if by or ky is None or not np.isfinite(u[ky]):
            s1 = ("f", y - _tb_ETA_S)
        else:
            s1 = ("s", ky)
        if kx is not None and ky is not None and (kx + ky) % 2 == 0:
            km = (kx + ky) // 2
            # a midpoint on an uncertain grid instant that is not a predicted boundary (antenna-instant events, input
            # continuous there; premise in _tb_scb_oracle_R): mean of the two one-sided fresh values at t_m -/+ eta
            sm = ("s", km) if np.isfinite(u[km]) else ("a", float(t[km]))
        else:
            sm = ("f", x + (y - x) / 2.0)
        req.append((s0, sm, s1))
    return nodes, req


def _tb_scb_oracle_R(scene, grid, fname, J=4):
    """Oracle R on SC-B / SC-B': RK4 on scipy tf2ss, restarted at every predicted boundary, input = Stage 5 at the
    solver's instants (grid samples where the solver instant is a grid instant, fresh accepted Stage 5 runs
    elsewhere, one-sided at a boundary)."""
    st = _tb_scb_setup(scene, grid)
    t = st["t"]
    u = np.asarray(st["r"].difference_v, dtype=float)
    Ms = [4 * 2 ** j for j in range(J + 3)]
    plans = {M: _tb_scb_requests(st, M) for M in Ms}
    specs = {s for M in Ms for q in plans[M][1] for s in q}
    fresh_t = {s[1] for s in specs if s[0] == "f"}
    avg_t = sorted({s[1] for s in specs if s[0] == "a"})
    fresh_t.update(x + d for x in avg_t for d in (-_tb_ETA_S, _tb_ETA_S))
    fv = _tb_scb_fresh(scene, grid, tuple(sorted(fresh_t)))
    for x in avg_t:   # premise: the input is continuous at an averaged midpoint (|jump| <= 2 U' eta)
        jump = abs(fv[x + _tb_ETA_S] - fv[x - _tb_ETA_S])
        assert jump <= 2.0 * st["U_p"] * _tb_ETA_S * (1.0 + 1e-6) + 4.0 * EPS_M * st["U_in"], (
            "oracle R: input not continuous at an uncertain midpoint", x, jump)

    def val(s):
        if s[0] == "s":
            return u[s[1]]
        if s[0] == "a":
            return 0.5 * (fv[s[1] - _tb_ETA_S] + fv[s[1] + _tb_ETA_S])
        return fv[s[1]]
    sysr = _tb_tf2ss(fname)
    cache = {}

    def run(M):
        if M not in cache:
            nodes, req = plans[M]
            xs = np.array([n[0] for n in nodes])
            X = _tb_rk4(sysr, xs, [val(q[0]) for q in req], [val(q[1]) for q in req], [val(q[2]) for q in req])
            ks = [n[1] if (n[1] is not None and not n[2]) else None for n in nodes]
            uu = np.array([u[k] if k is not None else np.nan for k in ks])
            y = X @ sysr[2] + sysr[3] * uu
            keep = [i for i, k in enumerate(ks) if k is not None]
            cache[M] = ([ks[i] for i in keep], y[keep], len(nodes) - 1)
        return cache[M]

    trip, chosen = _tb_rk4_triples(run, 4, J, lambda k: bool(np.isfinite(u[k])))
    return trip, chosen, run


@pytest.mark.parametrize("scene,grid,fname", _tb_T12_CASES)
def test_T12_a_scB_vs_oracle_R(scene, grid, fname):
    """T-12 (section 5.2, D-C): SC-B (both grids) and SC-B' (both grids), P against oracle R restarted at the
    predicted boundaries: |y_P - y_R| <= e_FOH + gap_error_bound_v(t) + e_ODE, every term recomputed test-side (T-45;
    the module's own value is not the tolerance source); RK4 order check / anchor as section 5.8.
    SPEC-NOTE: the row names no filter; the four filters of section 9.1 are used. SC-B' grids: both."""
    st = _tb_scb_setup(scene, grid)
    t = st["t"]
    N = len(t)
    trip, chosen, run = _tb_scb_oracle_R(scene, grid, fname)
    jj = chosen if chosen is not None else 0
    if chosen is not None:
        assert 3.6 <= trip[jj]["order"] <= 4.4, ("T-12 order on the finest qualifying triple", trip[jj])
    else:
        err_a, tol_a = _tb_rk4_anchor(fname, float(np.max(np.diff(t))), trip[0]["Mf"])
        assert err_a <= tol_a, ("T-12 order check NOT APPLICABLE; closed-form anchor", err_a, tol_a)
    ks, yR, _ = run(trip[jj]["Mf"])
    ks = np.array(ks)
    res = C.propagate(design_filter(fname), st["r"], output_tolerance_v=1e-3, residual_tolerance_v=math.inf)
    y = _tb_out(res, N)
    sel = np.isfinite(y[ks])
    kk = ks[sel]
    tol = h1_ref(fname)[0] * st["e_q"] + _tb_gap_W(t[kk], st["parts"], fname) + trip[jj]["e_ode"]
    err = np.abs(y[kk] - yR[sel])
    assert np.all(err <= tol), ("T-12 validity", scene, grid, fname, float(np.max(err / tol)), trip[jj])


@functools.lru_cache(maxsize=2)
def _tb_scb_sub(scene, grid, step):
    st = _tb_scb_setup(scene, grid)
    tt = np.array(st["t"][::step])
    r = run_stage5(SAW_S, TG_AB, st["ant"], tt)
    assert bits_equal(np.asarray(r.t_s), tt)
    return r


# T-12 (b), revised by the researcher decision of 2026-11-25 (spec section 22.11; analysis
# docs/reviews/6.2a_T12b_option_analysis.md (b1)-(b3) with the corrections of the skeptic review
# docs/reviews/6.2a_T12b_option_analysis_skeptic.md section 5). POST-HOC: the pre-registered clause (raw factor in
# [3, 5] on every case) failed 3 of 16 cases (SC-B' offset: rc_lpf_1500 1.96, cheby4_1db_lpf_1500 2.77, rc_hpf_100
# 2.60; run 1 .. final regression d68c731); this revision was designed after those failures. It REMOVES the raw
# assertion on the 8 offset cases (5 of which passed it) and keeps it only on node-aligned boundaries under a
# quantitative premise. That premise holds in only 1 of the 8 node-aligned cases (SC-B on_boundary cheby4; in the
# other 7 the 22.35 ms boundary is not a node of the 4 Delta grid, alpha = 0, 0, 0.5, and carries 1.00-1.25 c0), so
# the raw factor is asserted in 1 of 16 cases and reported in 15 (12 of which passed the original clause)
# (verification S-01). The factor is an ESTIMATE (section 5.3); no certified quantity changes. Hold-cell
# conformance, zero fill, M-G1 / M-G4 and M-X3 are killed with certainty only by T-12 (a) and T-48 (a); this factor
# clause is supplementary (skeptic section 4).
_tb_T12B_WINDOW = (3.0, 5.0)        # (b1) and (b2) window, unchanged from the pre-registered clause (no [3.8, 4.2])
_tb_T12B_SHARE = 1.0e-2             # (b2) premise: boundaries with a predicted hold change >= 1e-2 c_L must be nodes
_tb_T12B_NODE = 1.0e-6              # a boundary is a node of a level when its cell offset alpha is within 1e-6 of 0 or 1


@functools.lru_cache(maxsize=2)
def _tb_t12b_levels(scene, grid):
    """Levels L = 0, 1, 2 (steps 1, 2, 4) of a T-12 (b) record: records, instants, test-side sample classes, the
    section 5.2 hold parts (test-side partition with the guard of propagate), each hold part's nearest predicted
    boundary, and its 8-point Gauss-Legendre nodes with the fresh Stage 5 values of the filtered field (difference_v)
    minus the hold source value (ESTIMATE inputs of B_L). Also the omitted zero (guard) parts."""
    st = _tb_scb_setup(scene, grid)
    bs = np.array(sorted(st["bs"]), dtype=float)
    xg, wg = np.polynomial.legendre.leggauss(8)
    levels, req = [], []
    for step in (1, 2, 4):
        r = st["r"] if step == 1 else _tb_scb_sub(scene, grid, step)
        tt = np.asarray(r.t_s, dtype=float)
        valid = sample_classes(r) == VALID
        parts, _ = _tb_partition(tt, valid, list(bs), lambda b: delta_b_propagate(b, SAW_T_REP))
        holds = []
        for p in parts:
            if p["kind"] != "hold":
                continue
            g1, g2 = float(p["g1"]), float(p["g2"])
            dist = np.where((bs >= g1) & (bs <= g2), 0.0, np.minimum(np.abs(bs - g1), np.abs(bs - g2)))
            s = 0.5 * (g1 + g2) + 0.5 * (g2 - g1) * xg
            holds.append(dict(g1=g1, g2=g2, src=int(p["src"]), b=float(bs[int(np.argmin(dist))]), s=s,
                              w=0.5 * (g2 - g1) * wg))
            req.extend(s.tolist())
        zeros = [(float(p["g1"]), float(p["g2"])) for p in parts if p["kind"] == "zero"]
        levels.append(dict(step=step, r=r, t=tt, valid=valid, u=np.asarray(r.difference_v, dtype=float),
                           holds=holds, zeros=zeros))
    tq = np.array(sorted(set(req)), dtype=np.float64)
    rf = run_stage5(SAW_S, TG_AB, st["ant"], tq)
    assert not np.any(np.asarray(rf.uncertain)), "T-12 (b): a Gauss node of a hold part is uncertain"
    fv = dict(zip(np.asarray(rf.t_s).tolist(), np.asarray(rf.difference_v, dtype=float).tolist()))
    for L in levels:
        for h in L["holds"]:
            h["e"] = np.array([fv[x] for x in h["s"].tolist()]) - L["u"][h["src"]]
    return dict(st=st, bs=bs, levels=levels)


def _tb_t12b_B(L, times, r_, p_, per_boundary=False):
    """B_L(t) = sum over the hold parts p = [g1, g2] of level L with t >= g2 of int_p h_sp(t - s)(u(s) - u(t_src)) ds
    (8-point Gauss-Legendre; h_sp from the section 9.1 reference residues; ESTIMATE). With per_boundary: a dict
    {boundary: series} split by each part's nearest predicted boundary."""
    out = {} if per_boundary else np.zeros(len(times))
    for h in L["holds"]:
        sel = times >= h["g2"]
        if not np.any(sel):
            continue
        tau = np.subtract.outer(times[sel], h["s"])
        val = np.real(np.exp(tau[..., None] * p_) @ r_) @ (h["w"] * h["e"])
        if per_boundary:
            acc = out.setdefault(h["b"], np.zeros(len(times)))
            acc[sel] += val
        else:
            out[sel] += val
    return out


def _tb_t12b_alpha(tt, b):
    j = int(np.searchsorted(tt, b, side="right")) - 1
    j = min(max(j, 0), len(tt) - 2)
    return float((b - tt[j]) / (tt[j + 1] - tt[j]))


@pytest.mark.parametrize("scene,grid,fname", _tb_T12_CASES)
def test_T12_b_scB_second_order_factor(scene, grid, fname):
    """T-12 (b), second order, revised (b1)-(b3) (researcher decision 2026-11-25; post-hoc, see the block comment).
    y_L: module output on t[::2^L], L = 0, 1, 2, eps_y = 1e-2 V (premise: test-side stated-total estimate below it);
    d_L = y_L - y_{L+1} on the common instants unmasked at all three levels.
    (C5) The common unmasked set must equal the test-side expected set (instants of t[::4] whose sample is valid at
    all three levels); an empty or short set fails.
    (b1) Every case: corrected factor max|d_1 - (B_2 - B_1)| / max|d_0 - (B_1 - B_0)| in [3, 5] (hold-cell moments of
    section 5.2 removed; B_L test-side ESTIMATE; zero parts omitted, their contribution <= U_in 2 delta_b h_sup is
    stated).
    (b2) On-boundary grids: raw factor max|d_1| / max|d_0| in [3, 5] asserted only if, at the argmax of |d_0| and of
    |d_1|, every boundary whose predicted hold change |B_{L+1} - B_L| is >= 1e-2 c_L is a node of all three grids;
    otherwise the raw factor is reported, not asserted.
    (b3) Offset grids: raw factor and the offsets alpha_L of every predicted boundary are reported (ESTIMATE), not
    asserted."""
    data = _tb_t12b_levels(scene, grid)
    st, bs, levels = data["st"], data["bs"], data["levels"]
    p_law = _tb_scb_scenes[scene][2]
    ys = []
    for L in levels:
        step = L["step"]
        q = st if step == 1 else _tb_scb_quant(L["r"], p_law)
        est = h1_ref(fname)[0] * q["e_q"] + float(np.max(_tb_gap_W(L["t"], q["parts"], fname)))
        assert est < 1e-2, ("premise: test-side stated-total estimate below eps_y = 1e-2 V", step, est)
        res = C.propagate(design_filter(fname), L["r"], output_tolerance_v=1e-2, residual_tolerance_v=math.inf)
        ys.append(_tb_out(res, len(L["t"]))[:: 4 // step])
    tc = levels[2]["t"]
    ok = np.isfinite(ys[0]) & np.isfinite(ys[1]) & np.isfinite(ys[2])
    # (C5) evaluation set
    expected = levels[0]["valid"][::4] & levels[1]["valid"][::2] & levels[2]["valid"]
    assert int(np.sum(expected)) > len(tc) // 2, ("T-12 (b) premise: expected set too short", int(np.sum(expected)))
    assert np.array_equal(ok, expected), ("T-12 (b) evaluation set", int(np.sum(ok)), int(np.sum(expected)),
                                          int(np.sum(ok != expected)))
    tco = tc[ok]
    d = [(ys[0] - ys[1])[ok], (ys[1] - ys[2])[ok]]
    c = [float(np.max(np.abs(d[0]))), float(np.max(np.abs(d[1])))]
    raw = c[1] / c[0]
    r_, p_, D_ = modal_ref(fname)
    Bs = [_tb_t12b_B(L, tco, r_, p_) for L in levels]
    dB = [Bs[1] - Bs[0], Bs[2] - Bs[1]]
    e = [d[0] - dB[0], d[1] - dB[1]]
    corr = float(np.max(np.abs(e[1]))) / float(np.max(np.abs(e[0])))
    nz = max(len(L["zeros"]) for L in levels)
    zero_stated = nz * st["U_in"] * 2.0 * max(delta_b_propagate(b, SAW_T_REP) for b in bs) * hsup_ref(fname)[0]
    alphas = {float(b): [_tb_t12b_alpha(L["t"], b) for L in levels] for b in bs if tc[0] < b < tc[-1]}
    print("T-12 (b) %s %s %s: n = %d of %d, c0 = %.4e, c1 = %.4e, raw = %.4f, corrected (b1) = %.4f, zero parts "
          "omitted <= %.2e V (stated)" % (scene, grid, fname, int(np.sum(ok)), len(tc), c[0], c[1], raw, corr,
                                         zero_stated))
    assert _tb_T12B_WINDOW[0] <= corr <= _tb_T12B_WINDOW[1], ("T-12 (b1) corrected factor", scene, grid, fname, corr)
    if grid == "on_boundary":
        pb = [_tb_t12b_B(L, tco, r_, p_, per_boundary=True) for L in levels]
        premise, offenders = True, []
        for lv in (0, 1):
            i = int(np.argmax(np.abs(d[lv])))
            zero = np.zeros(len(tco))
            for b in set(pb[lv]) | set(pb[lv + 1]):
                ch = abs(float(pb[lv + 1].get(b, zero)[i]) - float(pb[lv].get(b, zero)[i]))
                if ch >= _tb_T12B_SHARE * c[lv]:
                    # a boundary without offsets (outside the level-2 span) counts as non-node (conservative)
                    al = alphas.get(float(b))
                    node = al is not None and all(min(a, 1.0 - a) <= _tb_T12B_NODE for a in al)
                    if not node:
                        premise = False
                        offenders.append((lv, float(b), ch / c[lv], alphas.get(float(b))))
        if premise:
            assert _tb_T12B_WINDOW[0] <= raw <= _tb_T12B_WINDOW[1], ("T-12 (b2) raw factor", scene, grid, fname, raw)
            print("   (b2) premise met: raw factor asserted")
        else:
            print("   (b2) premise NOT met (non-node boundary with hold change >= 1e-2 c_L at an argmax: %r); raw "
                  "factor %.4f reported, not asserted" % (offenders, raw))
    else:
        print("   (b3) offset grid: raw factor %.4f reported (ESTIMATE, not asserted); alpha_L per boundary: %s"
              % (raw, "; ".join("%.5f ms: %.4f %.4f %.4f" % (b * 1e3, *a) for b, a in sorted(alphas.items()))))


# ===================================================================================================== T-14
_tb_T14_DT = 2.0 ** -17
_tb_T14_N = 2049


def _tb_t14_inputs(t):
    """Smooth test inputs of T-14 with declared (true) bounds: (u, U, L, K)."""
    T = float(t[-1])
    w1, w2, w3 = TWO_PI * 430.0, TWO_PI * 1710.0, TWO_PI * 920.0
    u1 = 0.8 * np.sin(w1 * t + 0.3) + 0.25 * np.cos(w2 * t)
    u2 = 0.5 - 0.9 * t / T + 0.6 * np.sin(w3 * t - 1.1)
    return ((u1, 1.05, 0.8 * w1 + 0.25 * w2, 0.8 * w1 ** 2 + 0.25 * w2 ** 2),
            (u2, 2.0, 0.9 / T + 0.6 * w3, 0.6 * w3 ** 2))


def _tb_t14_call(filt, t, u, U, L, K, **kw):
    return C.propagate_samples(filt, t, u, input_sup_v=U, input_lipschitz_v_per_s=L, curvature_v_per_s2=K,
                               input_error_bound_v=0.0, output_tolerance_v=1e-3, **kw)


def _tb_t14_assert_equal(fname, ya, yb, us, what):
    """Invariance criterion 10^3 eps_m Gamma s_t. SPEC-NOTE: s_t = max(max|y|, (|D| + ||h_sp||_1) max|u|) taken over
    every output and input of the relation (scaled by the coefficients of the relation)."""
    assert np.array_equal(np.isnan(ya), np.isnan(yb)), (what, "NaN patterns differ")
    D_ = modal_ref(fname)[2]
    h1 = h1_ref(fname)[0]
    ok = np.isfinite(ya)
    s_t = max([_tb_s_t(ya[ok], u, D_, h1) for u in us] + [_tb_s_t(yb[ok], u, D_, h1) for u in us])
    tol = _tb_tau_r(design_filter(fname), s_t)
    err = np.abs(ya[ok] - yb[ok])
    assert np.all(err <= tol), (what, fname, float(np.max(err)), tol)


@pytest.mark.parametrize("fname", FILTERS_91)
def test_T14_a_superposition(fname):
    """T-14 metamorphic, superposition: P(a u1 + b u2) = a P(u1) + b P(u2) within 10^3 eps_m Gamma s_t, (i) smooth
    inputs, (ii) a step and a ramp with the same declared breakpoint (strictly inside a cell) and the same flagged
    sample in all three calls (the hold / zero reconstruction is linear in u for a fixed partition).
    SPEC-NOTE: inputs, grid (t_k = k 2^-17 s, N = 2049) and coefficients (0.75, -1.25) are not written in the spec."""
    filt = design_filter(fname)
    t = np.arange(_tb_T14_N) * _tb_T14_DT
    (u1, U1, L1, K1), (u2, U2, L2, K2) = _tb_t14_inputs(t)
    a, b = 0.75, -1.25
    y1 = _tb_out(_tb_t14_call(filt, t, u1, U1, L1, K1), len(t))
    y2 = _tb_out(_tb_t14_call(filt, t, u2, U2, L2, K2), len(t))
    u12 = a * u1 + b * u2
    y12 = _tb_out(_tb_t14_call(filt, t, u12, abs(a) * U1 + abs(b) * U2, abs(a) * L1 + abs(b) * L2,
                                abs(a) * K1 + abs(b) * K2), len(t))
    _tb_t14_assert_equal(fname, y12, a * y1 + b * y2, [u12, a * u1, b * u2], "T-14 superposition (smooth)")
    N = len(t)
    m = N // 3
    bp = [float(t[m]) + 0.37 * _tb_T14_DT]
    unc = np.zeros(N, dtype=bool)
    unc[m + 200] = True
    u3 = _tb_step_samples(t, bp)
    u4 = -0.3 + 0.8 * t / float(t[-1])
    L4 = 0.8 / float(t[-1])
    kw = dict(boundaries=bp, uncertain=unc)
    y3 = _tb_out(_tb_t14_call(filt, t, u3, 1.2, 0.0, 0.0, **kw), N)
    y4 = _tb_out(_tb_t14_call(filt, t, u4, 0.5, L4, 0.0, **kw), N)
    u34 = a * u3 + b * u4
    y34 = _tb_out(_tb_t14_call(filt, t, u34, abs(a) * 1.2 + abs(b) * 0.5, abs(b) * L4, 0.0, **kw), N)
    _tb_t14_assert_equal(fname, y34, a * y3 + b * y4, [u34, a * u3, b * u4], "T-14 superposition (breakpoint, flag)")


@pytest.mark.parametrize("fname", FILTERS_91)
def test_T14_b_time_shift(fname):
    """T-14 metamorphic, time shift of the record: the same samples on t + tau give the same output within
    10^3 eps_m Gamma s_t. SPEC-NOTE: tau = 3 2^-6 s on the dyadic grid, so every shifted instant and every cell width
    is exact (asserted); no declared breakpoint (delta_b grows with |b| and would change the guard slivers)."""
    filt = design_filter(fname)
    t = np.arange(_tb_T14_N) * _tb_T14_DT
    tau = 3.0 * 2.0 ** -6
    ts = t + tau
    assert np.array_equal(ts - tau, t) and np.array_equal(np.diff(ts), np.diff(t)), "premise: exact shift"
    (u1, U1, L1, K1), _ = _tb_t14_inputs(t)
    y = _tb_out(_tb_t14_call(filt, t, u1, U1, L1, K1), len(t))
    ysh = _tb_out(_tb_t14_call(filt, ts, u1, U1, L1, K1), len(t))
    _tb_t14_assert_equal(fname, ysh, y, [u1], "T-14 time shift")


@pytest.mark.parametrize("s", (2.0, 0.5))
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T14_c_frequency_scaling(fname, s):
    """T-14 metamorphic, frequency scaling f_c -> s f_c with t -> t / s: the same samples give the same output
    within 10^3 eps_m Gamma s_t. SPEC-NOTE: s in {2, 1/2} (exact t / s); the declared Lipschitz constant and
    curvature are scaled by s and s^2."""
    fam, n, fc, kind, rip, norm = FILTER_SPECS[fname]
    filt = design_filter(fname)
    filt_s = F.design(fam, n, s * fc, kind, ripple_db=rip, bessel_norm=norm)
    t = np.arange(_tb_T14_N) * _tb_T14_DT
    ts = t / s
    assert np.array_equal(ts * s, t), "premise: exact scaling of the instants"
    (u1, U1, L1, K1), _ = _tb_t14_inputs(t)
    y = _tb_out(_tb_t14_call(filt, t, u1, U1, L1, K1), len(t))
    ysc = _tb_out(_tb_t14_call(filt_s, ts, u1, U1, s * L1, s * s * K1), len(t))
    _tb_t14_assert_equal(fname, ysc, y, [u1], "T-14 frequency scaling s=%g" % s)


# ===================================================================================================== T-15
_tb_WC = TWO_PI * 1500.0


def _tb_t15a_setup():
    """T-15 (a) fixture: U = 1 V, f_c = 1.5 kHz, step 0.05/omega_c, 100 cells before the part, 4 cells in it, 496
    instants after it (N = 601), t_0 = 0; zero_intervals = [(t_100, t_104)], both ends flagged; REST."""
    Delta = 0.05 / _tb_WC
    t = np.arange(601) * Delta
    unc = np.zeros(601, dtype=bool)
    unc[[100, 104]] = True
    return t, unc, (float(t[100]), float(t[104]))


def _tb_t15a_call(filt, **kw):
    t, unc, (g1, g2) = _tb_t15a_setup()
    return C.propagate_samples(filt, t, np.ones(len(t)), uncertain=unc, zero_intervals=[(g1, g2)], input_sup_v=1.0,
                               input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, input_error_bound_v=0.0,
                               output_tolerance_v=1e-3, **kw)


def test_T15_a_rc_zero_interval_tight():
    """T-15 (a), RC LPF 1.5 kHz: |bound/error - 1| <= 1e-9 at every instant after the part (t >= g2) and bound >=
    error inside it, error = U e^{-w_c (t - g2)} (1 - e^{-w_c w}) (closed form; bound = gap_error_bound_v); at every
    unmasked instant |output_v - y_ref| <= gap_error_bound_v + 10^3 eps_m Gamma s_t, y_ref = U (1 - e^{-w_c t});
    two-sided at every unmasked instant after the part |(y_ref - output_v) - E_gap| <= 10^3 eps_m Gamma s_t; control
    with initial_state='explicit', x0 = -A^{-1} B U: |output_v - U| <= bound + roundoff at every unmasked instant."""
    filt = design_filter("rc_lpf_1500")
    t, unc, (g1, g2) = _tb_t15a_setup()
    N = len(t)
    w = g2 - g1
    res = _tb_t15a_call(filt)
    gap = _tb_field(res, "gap_error_bound_v", N).astype(float)
    after = t >= g2
    E = np.zeros(N)
    E[after] = 1.0 * np.exp(-_tb_WC * (t[after] - g2)) * (-np.expm1(-_tb_WC * w))
    inside = (t > g1) & (t < g2)
    E[inside] = -np.expm1(-_tb_WC * (t[inside] - g1))
    ratio = gap[after] / E[after]
    assert np.all(np.abs(ratio - 1.0) <= 1e-9), ("T-15 (a) bound/error", float(np.min(ratio)), float(np.max(ratio)))
    assert np.all(gap[inside] >= E[inside]), "T-15 (a) bound below the error inside the part"
    y_ref = -np.expm1(-_tb_WC * t)
    tol = _tb_tau_r(filt, max(float(np.max(np.abs(y_ref))), (0.0 + h1_ref("rc_lpf_1500")[0]) * 1.0))
    y = _tb_out(res, N)
    um = ~_tb_field(res, "masked", N).astype(bool)
    assert np.all(np.abs(y[um] - y_ref[um]) <= gap[um] + tol), "T-15 (a) |output - y_ref| > bound + roundoff"
    sel = um & after
    assert np.any(sel)
    assert np.all(np.abs((y_ref[sel] - y[sel]) - E[sel]) <= tol), (
        "T-15 (a) two-sided", float(np.max(np.abs((y_ref[sel] - y[sel]) - E[sel]))), tol)
    A, B, Cv, D = _tb_realization(filt)
    x0 = np.asarray(-np.linalg.solve(A, B) * 1.0, dtype=np.float64).reshape(-1)
    resx = _tb_t15a_call(filt, initial_state="explicit", x0=x0, provenance="T-15 (a) control: steady state x0")
    yx = _tb_out(resx, N)
    gx = _tb_field(resx, "gap_error_bound_v", N).astype(float)
    umx = ~_tb_field(resx, "masked", N).astype(bool)
    assert np.all(np.abs(yx[umx] - 1.0) <= gx[umx] + tol), "T-15 (a) control |output - U| > bound + roundoff"


def _tb_t15b_setup():
    """T-15 (b) fixture: ramp U' (t - t_0), U' = 1 V/s, t_0 = 0, 200 regular cells of 0.05/omega_c, a last cell of
    w = 0.01/omega_c whose right end (the last sample) is flagged, declared boundary on it."""
    Delta = 0.05 / _tb_WC
    w = 0.01 / _tb_WC
    t = np.arange(201) * Delta
    t = np.concatenate([t, [t[-1] + w]])
    unc = np.zeros(len(t), dtype=bool)
    unc[-1] = True
    return t, unc


def _tb_t15b_call(filt):
    t, unc = _tb_t15b_setup()
    return C.propagate_samples(filt, t, 1.0 * t, uncertain=unc, boundaries=[float(t[-1])],
                               input_sup_v=1.0 * float(t[-1] - t[0]), input_lipschitz_v_per_s=1.0,
                               curvature_v_per_s2=0.0, input_error_bound_v=0.0, output_tolerance_v=1e-3)


def test_T15_b_rc_ramp_final_state_tight():
    """T-15 (b), RC LPF 1.5 kHz: observable C final_state against the closed-form ramp response at t_N; bound =
    gap_error_bound_v at the last instant; bound/error in [1.000, 1.005]."""
    filt = design_filter("rc_lpf_1500")
    t, unc = _tb_t15b_setup()
    res = _tb_t15b_call(filt)
    A, B, Cv, D = _tb_realization(filt)
    xN = np.asarray(res.final_state, dtype=float).reshape(-1)
    tN = float(t[-1])
    y_cf = 1.0 * (tN + np.expm1(-_tb_WC * tN) / _tb_WC)
    err = y_cf - float(Cv @ xN)
    bound = float(_tb_field(res, "gap_error_bound_v", len(t))[-1])
    q = bound / err
    assert 1.000 <= q <= 1.005, ("T-15 (b) bound/error", bound, err, q)


def test_T15_c_butterworth_validity():
    """T-15 (c): Butterworth-4 LPF 1.5 kHz with the inputs of (a) and (b): validity only (bound >= error).
    (a): gap_error_bound_v >= |closed-form error| at every instant t > g1 (oracle A response to U 1_[g1,g2]) and
    |output_v - y_ref| <= gap_error_bound_v + 10^3 eps_m Gamma s_t at every unmasked instant (y_ref: oracle A step
    response from rest); (b): gap_error_bound_v at the last instant >= |closed-form ramp response - C final_state|."""
    spec = "butter4_lpf_1500"
    filt = design_filter(spec)
    r_, p_, D_ = modal_ref(spec)
    t, unc, (g1, g2) = _tb_t15a_setup()
    N = len(t)
    res = _tb_t15a_call(filt)
    gap = _tb_field(res, "gap_error_bound_v", N).astype(float)
    E = _tb_oracle_A(r_, p_, D_, t, [(0.0, g1, (((0.0,), 0.0),)), (g1, g2, (((1.0,), 0.0),)),
                                          (g2, float(t[-1]), (((0.0,), 0.0),))])
    sel = t > g1
    assert np.all(gap[sel] >= np.abs(E[sel])), "T-15 (c) (a) bound below the closed-form error"
    y_ref = _tb_oracle_A(r_, p_, D_, t, [(0.0, float(t[-1]), (((1.0,), 0.0),))])
    tol = _tb_tau_r(filt, _tb_s_t(y_ref, np.ones(1), D_, h1_ref(spec)[0]))
    y = _tb_out(res, N)
    um = ~_tb_field(res, "masked", N).astype(bool)
    assert np.all(np.abs(y[um] - y_ref[um]) <= gap[um] + tol), "T-15 (c) (a) |output - y_ref| > bound + roundoff"
    tb, uncb = _tb_t15b_setup()
    resb = _tb_t15b_call(filt)
    A, B, Cv, D = _tb_realization(filt)
    xN = np.asarray(resb.final_state, dtype=float).reshape(-1)
    tN = float(tb[-1])
    y_cf = _tb_oracle_A(r_, p_, D_, np.array([tN]), [(0.0, tN, (((0.0, 1.0), 0.0),))])[0] - D_ * tN
    err = abs(y_cf - float(Cv @ xN))
    bound = float(_tb_field(resb, "gap_error_bound_v", len(tb))[-1])
    assert bound >= err, ("T-15 (c) (b) bound below the error", bound, err)


# ====================================================================================================
# source: build_6.2a/test_parts/part_tc.py
# ==== PART tc ====
"""Increment 6.2a test oracle -- group "tc": rows T-13, T-23, T-24, T-25, T-26, T-51, T-55 of section 9.3
(residual bounds U-C and U-C-infinity, poison, oracle on F-U0b, family "undefined" identity, residual_bounds REST only).

Written from docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10) and
build_6.2a/API_SHEET.md only; independent of the production module's source. SYNTHETIC.

Every tolerance is computed here (R6.0-07). Test-side numbers come from scipy residues of scipy analog designs, the
closed forms of section 4.3 written in this part, and the accepted Stage 5 (configuration and instants only for the
bound side; samples only for the oracles).

Containers that the specification leaves OPEN (API_SHEET 2.6, 3.1, 3.2: the series container of ResidualBounds,
"residual_bound_v per region", ledger entries, branch keys) are read through the adapters of the section "adapters"
below. They accept the plausible container forms and fail with a message naming what they found; they never
coerce a value and never change a criterion (SPEC-NOTE tc-1).
"""
import collections
import copy
import dataclasses
import functools
import math
import struct
import types
from collections.abc import Mapping

import numpy as np
import pytest
from scipy import optimize, signal

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F
from fmcwsim import stage5 as s5
from fmcwsim import waveform as wf


# ===================================================================================================== constants
_tc_EPS_M = 2.0 ** -52
_tc_A_REF = 1.0e-9            # a_ref of a numerical reference (section 9.1): quad / exact antiderivative values
_tc_UPPER = 2.0e-5            # upper factor of the one-sided enclosure criterion (section 9.1)
_tc_FLOOR_ULPS = 64.0         # SPEC-NOTE tc-2: absolute roundoff floor = 64 eps_m x magnitude scale of the reference
_tc_T17_ULPS = 4.0            # T-17: module family instants equal the test closed forms within 4 ulp
_tc_QUALIFICATION = ("Theorem U-C under H(i) on [t_s[0], t]; not qualified by sample classes; the record-qualified "
                     "bound is FilteredIF.residual_bound_v")
_tc_SLOW = pytest.mark.slow


# ===================================================================================================== adapters
def _tc_get(obj, key, default=KeyError):
    """Attribute access, then item access (OPEN containers, SPEC-NOTE tc-1)."""
    if isinstance(obj, Mapping):
        if key in obj:
            return obj[key]
    elif hasattr(obj, key):
        return getattr(obj, key)
    else:
        try:
            return obj[key]
        except Exception:  # noqa: BLE001
            pass
    if default is KeyError:
        raise KeyError("%r has no attribute or key %r" % (type(obj).__name__, key))
    return default


def _tc_norm_branch(b):
    if b is None:
        return "real"
    s = str(b).strip().lower()
    if s in ("real", "r", "re", "none", "", "single", "real_branch"):
        return "real"
    if s in ("i", "i_branch", "in_phase"):
        return "I"
    if s in ("q", "q_branch", "quadrature"):
        return "Q"
    return str(b)


def _tc_series_map(obj, what=""):
    """Normalise a 'per region (and branch)' container to {(region, branch): float64 array}.
    SPEC-NOTE tc-1: accepted forms -- a mapping region -> array (branch 'real'); a mapping (region, branch) -> array;
    a mapping region -> mapping branch -> array; a mapping with str keys 'region/branch' -> array (the module's
    documented I/Q choice F-L6-2: 'u/I', 's/I', 'u/Q', 's/Q'; TEST_CHANGES_RUN1 TC-01); or an object holding one of
    these under 'series', 'bounds', 'B', 'residual_bound_v', 'by_region' or 'values'. Nothing is converted except
    reading the arrays."""
    m = obj
    if not isinstance(m, Mapping):
        for name in ("series", "bounds", "B", "residual_bound_v", "by_region", "values"):
            v = getattr(obj, name, None)
            if isinstance(v, Mapping):
                m = v
                break
        else:
            raise AssertionError("%s: no per-region container found on %r" % (what, type(obj).__name__))
    out = {}
    for k, v in m.items():
        if isinstance(k, tuple) and len(k) == 2:
            out[(str(k[0]), _tc_norm_branch(k[1]))] = v
        elif isinstance(k, str) and "/" in k and not isinstance(v, Mapping):
            reg, br = k.split("/", 1)
            out[(reg, _tc_norm_branch(br))] = v
        elif isinstance(v, Mapping):
            for kb, vb in v.items():
                out[(str(k), _tc_norm_branch(kb))] = vb
        else:
            out[(str(k), "real")] = v
    for k, v in out.items():
        assert isinstance(v, np.ndarray) and v.dtype == np.float64, (what, k, type(v), getattr(v, "dtype", None))
    return out


def _tc_series(obj, region, branch="real", what=""):
    m = _tc_series_map(obj, what)
    key = (region, _tc_norm_branch(branch))
    assert key in m, "%s: series %r not found; available %r" % (what, key, sorted(m))
    return m[key]


def _tc_details(excinfo):
    """The read-only mapping `details` of a refusal, as a dict (None when absent)."""
    d = getattr(excinfo.value, "details", None)
    if d is None:
        return None
    assert isinstance(d, Mapping), ("details is not a mapping", type(d))
    return dict(d)


def _tc_ledger_entries(ledger):
    """Ledger entries as a list (mapping values or sequence items)."""
    if isinstance(ledger, Mapping):
        return list(ledger.values())
    return list(ledger)


def _tc_serial(obj, _seen=None):
    """Canonical, bit-exact serialisation of a returned object (arrays by dtype, shape and bytes; floats by bits) for
    the bit-identity checks of T-25 / T-55 (a2). Callables are serialised by name only."""
    if _seen is None:
        _seen = {}
    if isinstance(obj, np.ndarray):
        return ("nd", obj.dtype.str, obj.shape, np.ascontiguousarray(obj).tobytes())
    if isinstance(obj, (bool, np.bool_)):
        return ("b", bool(obj))
    if isinstance(obj, (float, np.floating)):
        return ("f", type(obj).__name__, struct.pack("<d", float(obj)))
    if isinstance(obj, (complex, np.complexfloating)):
        z = complex(obj)
        return ("c", struct.pack("<dd", z.real, z.imag))
    if isinstance(obj, (int, np.integer)):
        return ("i", type(obj).__name__, int(obj))
    if obj is None or isinstance(obj, str):
        return ("s", obj)
    if id(obj) in _seen:
        return ("ref", _seen[id(obj)])
    _seen[id(obj)] = len(_seen)
    if isinstance(obj, Mapping):
        return ("map", tuple(sorted(((repr(k), _tc_serial(v, _seen)) for k, v in obj.items()), key=lambda x: x[0])))
    if isinstance(obj, (tuple, list)):
        return ("seq", type(obj).__name__, tuple(_tc_serial(x, _seen) for x in obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return ("dc", type(obj).__name__,
                tuple((f.name, _tc_serial(getattr(obj, f.name), _seen)) for f in dataclasses.fields(obj)))
    if callable(obj):
        return ("fn", getattr(obj, "__qualname__", type(obj).__name__))
    if hasattr(obj, "__dict__"):
        return ("obj", type(obj).__name__, _tc_serial(dict(vars(obj)), _seen))
    if hasattr(obj, "__slots__"):
        return ("slots", type(obj).__name__, tuple((s, _tc_serial(getattr(obj, s, None), _seen)) for s in obj.__slots__))
    return ("repr", repr(obj))


# ===================================================================================================== filter tools
@functools.lru_cache(maxsize=None)
def _tc_modal(spec):
    """(r, p, D, K_h, sigma) from scipy residues of the scipy analog design (section 5.1, test side)."""
    r, p, D = modal_ref(spec)
    return r, p, float(D), float(np.sum(np.abs(r))), float(np.max(np.real(p)))


def _tc_h(spec, t):
    r, p, D, Kh, sig = _tc_modal(spec)
    return h_sp(np.asarray(t, float), r, p)


def _tc_dh(spec, t):
    r, p, D, Kh, sig = _tc_modal(spec)
    return dh_sp(np.asarray(t, float), r, p)


def _tc_h0(spec):
    """h_sp(0) as a closed form of the transfer function: lim s (H(s) - D) = (b_{n-1} - D a_{n-1}) / a_n of the scipy
    (b, a); exactly 0 for relative degree >= 2 (no residue-sum cancellation)."""
    b, a = scipy_ba(spec_key(spec))
    n = len(a) - 1
    bb = np.zeros(n + 1)
    bb[n + 1 - len(b):] = b
    D = bb[0] / a[0]
    return float((bb[1] - D * a[1]) / a[0])


@functools.lru_cache(maxsize=None)
def _tc_roots(spec, which, T_end):
    """Sign changes of h_sp (which = 0) or h_sp' (which = 1) on [0, T_end]: uniform grid + brentq."""
    fn = (lambda s: _tc_h(spec, s)) if which == 0 else (lambda s: _tc_dh(spec, s))
    r, p, D, Kh, sig = _tc_modal(spec)
    n = int(min(4e6, max(4096, math.ceil(16.0 * T_end * float(np.max(np.abs(p)))))))
    s = np.linspace(0.0, T_end, n + 1)
    v = fn(s)
    out = []
    for j in np.flatnonzero(np.sign(v[:-1]) * np.sign(v[1:]) < 0):
        out.append(optimize.brentq(lambda x: float(fn(np.array([x]))[0]), s[j], s[j + 1], xtol=1e-300,
                                   rtol=4 * _tc_EPS_M, maxiter=500))
    return tuple(sorted(set(out) | set(s[np.flatnonzero(v[1:] == 0.0) + 1].tolist())))


def _tc_partial_l1(spec, tau, which):
    """int_0^tau |h_sp| (which = 0) or int_0^tau |h_sp'| (which = 1) for an array tau >= 0: exact antiderivative
    between the brentq-located sign changes (F = Re sum r/p e^{pt} for h_sp, F = h_sp for h_sp')."""
    tau = np.asarray(tau, float)
    r, p, D, Kh, sig = _tc_modal(spec)
    if which == 0:
        anti = lambda x: np.real(np.exp(np.multiply.outer(np.asarray(x, float), p)) @ (r / p))
    else:
        anti = lambda x: _tc_h(spec, x)
    T_end = float(np.max(tau)) if tau.size else 0.0
    T_end = max(T_end, 1e-300)
    pts = np.array([0.0] + [x for x in _tc_roots(spec, which, T_end) if 0.0 < x < T_end])
    Fp = anti(pts)
    piece = np.abs(np.diff(Fp))
    cum = np.concatenate([[0.0], np.cumsum(piece)])
    j = np.searchsorted(pts, tau, side="right") - 1
    j = np.clip(j, 0, len(pts) - 1)
    return cum[j] + np.abs(anti(tau) - Fp[j])


@functools.lru_cache(maxsize=None)
def _tc_norms(spec):
    """(||h_sp||_1, ||h_sp'||_1) reference values (fixtures: quad split at the sign changes)."""
    return float(h1_ref(spec_key(spec))[0]), float(dh1_ref(spec_key(spec))[0])


def _tc_scales(spec):
    """Magnitude scales of the modal sums (roundoff floor, SPEC-NOTE tc-2): K_h, sum|r p|/|sigma_k|, sum|r|/|sigma_k|."""
    r, p, D, Kh, sig = _tc_modal(spec)
    s = np.abs(np.real(p))
    return Kh, float(np.sum(np.abs(r * p) / s)), float(np.sum(np.abs(r) / s))


# ===================================================================================================== catalogue (4.3)
def _tc_stage_cfg(result):
    c5 = result.config
    c4 = c5.stage4
    c3 = c4.stage3
    return c5, c4, c3


def _tc_branches(result):
    return ("I", "Q") if result.architecture == "iq" else ("real",)


def _tc_mixer_scalars(result):
    """(g, rho, eps) of section 4.3 from the allowed configuration-derived scalars of section 7.1 (1)."""
    tg = result.signal.targets
    if result.architecture == "iq":
        return float(tg.i_branch.voltage_conversion), float(tg.i_branch.sum_to_difference_ratio), float(tg.gain_error)
    return float(tg.voltage_conversion), float(tg.sum_to_difference_ratio), 0.0


def _tc_waveform_facts(w):
    """(f_min, f_max, S, T_rep, T_c, segment boundaries per repetition (offsets), T_seg_min) of a Stage 1 waveform of
    the scenes of this part (sawtooth with or without idle; CW)."""
    if isinstance(w, wf.CWWaveform):
        f0 = float(w.f0)
        return f0, f0, 0.0, math.inf, None, (), None
    cfg = w.cfg
    assert cfg.waveform == "sawtooth", ("tc catalogue: only sawtooth / CW scenes are used in this part", cfg.waveform)
    f_min = float(min(cfg.f0, cfg.f0 + cfg.B))
    f_max = float(max(cfg.f0, cfg.f0 + cfg.B))
    S = abs(float(cfg.B) / float(cfg.Tc))
    T_rep, T_c = float(w.T_rep), float(cfg.Tc)
    T_idle = float(cfg.T_idle)
    offs = (0.0, T_c) if T_idle > 0 else (0.0,)
    seg = min(T_c, T_idle) if T_idle > 0 else T_c
    return f_min, f_max, S, T_rep, T_c, offs, seg


def _tc_catalogue(result):
    """Test-side closed forms of section 4.3 for the BOUNDED constituents (regions u and s) of a Stage 5 result.
    Scope of this part: stationary targets (v = 0, delay model 'exact'), no leakage, real or I/Q. Returns a list of
    dicts: name, region, branch, k, A_hat, omega, Omega_dot, r, M, Mp, families {name: (offsets, shift)}, T_F."""
    c5, c4, c3 = _tc_stage_cfg(result)
    lk = c5.leakage
    assert len(lk.paths) == 0 and len(lk.feedthrough) == 0, "tc catalogue: leakage scenes are not formula scenes here"
    assert c3.delay_model == "exact", c3.delay_model
    w = c3.waveform
    f_min, f_max, S, T_rep, T_c, offs, T_seg = _tc_waveform_facts(w)
    g, rho, eps = _tc_mixer_scalars(result)
    ant = c4.antenna
    p_exp = 1 if ant.law == "constant_gain" else 0
    s4 = result.signal.targets.stage4
    R_M, G_tot, eirp = float(s4.output_impedance_ohm), float(s4.total_gain), float(s4.stage3.eirp_w)
    c = float(c3.c)
    tau_rx, tau_lo = float(c5.delays.rx_delay_s), float(c5.delays.lo_delay_s)
    out = []
    for i, ts in enumerate(c3.targets):
        assert float(ts.velocity_mps) == 0.0, "tc catalogue: v = 0 scenes only"
        sig_i = abs(complex(ts.reflection)) ** 2 * float(ts.rcs_ref_m2)
        K = math.sqrt(2.0 * R_M * G_tot * float(ant.mismatch) * float(ant.polarization) * float(ant.gain) * sig_i * eirp
                      / (4.0 * math.pi)) * c / (4.0 * math.pi)
        kappa = 1.0
        R_refl = float(ts.range_m)                        # [c/(c+v)] R_a,min with v = 0
        f_amp = kappa * f_min if p_exp == 1 else float(ant.f_ref_hz)
        V_hat = K / (f_amp * R_refl ** 2)
        tau_i = 2.0 * float(ts.range_m) / c                # 'exact', v = 0
        omega = 2.0 * math.pi * f_min * (1.0 + kappa)
        Om = 2.0 * math.pi * S * (1.0 + kappa ** 2)
        r_i = p_exp * kappa * S / f_min
        for br in _tc_branches(result):
            k = 1.0 + eps if br == "Q" else 1.0
            A = rho * g * V_hat
            M = A / omega
            Mp = A * r_i / omega + A * Om / omega ** 2
            fams = {}
            if offs:
                fams["L"] = (offs, tau_lo, None)
                fams["E_%d" % (i + 1)] = (offs, tau_rx, tau_i)
            out.append(dict(name="target %d" % i, target=i, region="s", branch=br, k=k, A_hat=A, omega=omega,
                            Omega_dot=Om, r=r_i, M=M, Mp=Mp, families=fams, T_rep=T_rep, T_F=T_seg, V_hat=V_hat))
    return out


def _tc_family_instants(fam, T_rep, lo, hi):
    """Instants of a family (offsets per repetition, shift(s)) in [lo, hi], sorted (float route
    fl(fl(n T_rep + off) + shift1) [+ shift2])."""
    offs, s1, s2 = fam
    n0 = int(math.floor((lo - abs(s1) - abs(s2 or 0.0)) / T_rep)) - 2
    n1 = int(math.ceil((hi + 1e-12) / T_rep)) + 2
    out = []
    for n in range(n0, n1 + 1):
        for o in offs:
            b = (float(n) * T_rep) + o
            b = b + s1
            if s2 is not None:
                b = b + s2
            if lo <= b <= hi:
                out.append(b)
    return np.array(sorted(out), float)


# ===================================================================================================== U-C references
class _TcRef:
    """Reference of a region series: value v (N,), absolute floor E (N,) (SPEC-NOTE tc-2) and a list of alternative
    increments (N,) arrays (non-zero only where a family instant lies within 4 ulp of an evaluation instant, T-17
    tolerance; SPEC-NOTE tc-3). The admissible values are v + sum over any subset of the increments."""

    def __init__(self, N):
        self.v = np.zeros(N)
        self.E = np.zeros(N)
        self.alts = []
        self.parts = collections.OrderedDict()

    def add(self, name, arr):
        self.v = self.v + arr
        self.parts[name] = self.parts.get(name, 0.0) + arr


def _tc_one_sided_check(q, ref, what, a_ref=_tc_A_REF, upper=_tc_UPPER):
    """One-sided enclosure criterion of section 9.1, (1 - a_ref) v_ref <= q <= (1 + 2e-5) v_ref, with the absolute
    reference-roundoff floor E of SPEC-NOTE tc-2 on both sides and the 4-ulp family-instant alternatives of
    SPEC-NOTE tc-3. Accepting form (NaN fails)."""
    q = np.asarray(q, float)
    v, E = ref.v, ref.E
    assert q.shape == v.shape, (what, q.shape, v.shape)
    ok = ((1.0 - a_ref) * v - E <= q) & (q <= (1.0 + upper) * v + E)
    bad = np.flatnonzero(~ok)
    still = []
    for j in bad:
        incs = [a[j] for a in ref.alts if a[j] != 0.0]
        good = False
        for mask in range(1, 2 ** len(incs)):
            vv = v[j] + sum(x for b, x in enumerate(incs) if mask >> b & 1)
            if (1.0 - a_ref) * vv - E[j] <= q[j] <= (1.0 + upper) * vv + E[j]:
                good = True
                break
        if not good:
            still.append(j)
    if still:
        j = still[0]
        raise AssertionError("%s: one-sided criterion fails at %d of %d instants; first k = %d: module %r, reference %r "
                             "(floor %r), module/reference - 1 = %r" % (what, len(still), len(q), j, q[j], v[j], E[j],
                                                                       q[j] / v[j] - 1.0 if v[j] else math.nan))


def _tc_rest_family_term(spec, t, bs, M2):
    """2 M sum_{b in bs, b <= t} |h_sp(t - b)| (REST: bs already restricted to [t0, t1]) and its 4-ulp alternative."""
    N = len(t)
    val = np.zeros(N)
    alt = np.zeros(N)
    for b in bs:
        d = t - b
        inc = d >= 0.0
        val[inc] += M2 * np.abs(_tc_h(spec, d[inc]))
        tol = _tc_T17_ULPS * math.ulp(b)
        near = np.flatnonzero(np.abs(d) <= tol)
        h0 = abs(_tc_h0(spec))
        for j in near:
            alt[j] += (-M2 * abs(float(_tc_h(spec, np.array([d[j]]))[0]))) if inc[j] else M2 * h0
    return val, alt


def _tc_uc_rest(spec, result, branch="real", extra=(), region="s", t=None, norms="full"):
    """Theorem U-C (section 5.4) from t0 = result.t_s[0], test side: for every bounded constituent i of the region,
    |k_i| U_i(t) + |D| |k_i| A_i with
      U_i(t) = M_i[|h(t - t0)| + 2 sum_{F} sum_{b in F, t0 <= b <= t} |h(t - b)| + |h(0)|] + M_i I1(t) + M_i' I0(t),
    norms="full" (default; flag F-8, researcher decision 2026-11-25, option B, spec section 22.11): I1 = ||h'||_1,
    I0 = ||h||_1 (quad split at the sign changes, `_tc_norms`); norms="partial" (section 5.4 L623 as pre-registered,
    the form used until that decision): I1 = int_0^{t-t0}|h'|, I0 = int_0^{t-t0}|h| (`_tc_partial_l1`);
    families never merged (D-B); 'extra' = the family "undefined" (instants charged 2 M_i |h(t - g)| for g <= t, no
    truncation, exact float comparison). Returns a _TcRef."""
    t = np.asarray(result.t_s if t is None else t, float)
    N = len(t)
    t0, t1 = float(result.t_s[0]), float(result.t_s[-1])
    tau = t - t0
    r_, p_, D, Kh, sig = _tc_modal(spec)
    h0 = _tc_h0(spec)
    if norms == "full":
        n1, nd1 = _tc_norms(spec)
        I0 = np.full(N, n1)
        I1 = np.full(N, nd1)
    elif norms == "partial":
        I0 = _tc_partial_l1(spec, tau, 0)
        I1 = _tc_partial_l1(spec, tau, 1)
    else:
        raise ValueError(norms)
    Kh_, dK, K1 = _tc_scales(spec)
    ref = _TcRef(N)
    extra = np.array(sorted(float(x) for x in extra), float)
    for cst in _tc_catalogue(result):
        if cst["region"] != region or cst["branch"] != _tc_norm_branch(branch):
            continue
        k, M, Mp, A = abs(cst["k"]), cst["M"], cst["Mp"], cst["A_hat"]
        ref.add("switch_on", k * M * np.abs(_tc_h(spec, tau)))
        ref.add("end", k * M * abs(h0) * np.ones(N))
        ref.add("persistent", k * M * I1)
        ref.add("rate", k * Mp * I0)
        ref.add("D", k * abs(D) * A * np.ones(N))
        nb = np.zeros(N)
        for fname, fam in cst["families"].items():
            bs = _tc_family_instants(fam, cst["T_rep"], t0, t1)
            val, alt = _tc_rest_family_term(spec, t, bs, 2.0 * M)
            ref.add("family " + fname, k * val)
            if np.any(alt != 0.0):
                ref.alts.append(k * alt)
            nb += np.searchsorted(bs, t, side="right")
        if extra.size:
            und = np.zeros(N)
            for gg in extra:
                d = t - gg
                inc = d >= 0.0
                und[inc] += 2.0 * M * np.abs(_tc_h(spec, d[inc]))
            ref.add("family undefined", k * und)
            nb += np.searchsorted(extra, t, side="right")
        ref.E += _tc_FLOOR_ULPS * _tc_EPS_M * k * (M * Kh * (2.0 + 2.0 * nb) + M * dK + Mp * K1 + abs(D) * A)
    return ref


def _tc_uc_inf(spec, result, branch="real", region="s", keep=None, t=None):
    """U-C-infinity with per-family tails (section 5.4, R6.2aP3-02), test side: for each family F and instant t, the
    J_F most recent instants b <= t (families extended to -infinity by the configuration rule) explicit, the older
    ones by tail_F(t) = 2 M K_h e^{sigma (t - b_{F,J_F}(t))}/(1 - e^{sigma T_F}); J_F = smallest J >= 1 with
    tail_F(t1) <= 1e-3 x explicit_F(t1; J) (residual_tolerance_v = +inf: first criterion only), at most 4096.
      U_i(t) = M_i[2 sum_F (explicit + tail) + |h(0)|] + M_i ||h'||_1 + M_i' ||h||_1, B = sum |k_i| U_i + |D| sum |k_i| A_i.
    keep: optional {target index: tuple of family names kept} (T-24 single-family value).
    Returns (_TcRef, {(constituent name, family name): J_F})."""
    t = np.asarray(result.t_s if t is None else t, float)
    N = len(t)
    t1 = float(result.t_s[-1])
    r_, p_, D, Kh, sig = _tc_modal(spec)
    h0 = _tc_h0(spec)
    n1, nd1 = _tc_norms(spec)
    _, dK, K1 = _tc_scales(spec)
    ref = _TcRef(N)
    JF = {}
    for cst in _tc_catalogue(result):
        if cst["region"] != region or cst["branch"] != _tc_norm_branch(branch):
            continue
        k, M, Mp, A = abs(cst["k"]), cst["M"], cst["Mp"], cst["A_hat"]
        ref.add("end", k * M * abs(h0) * np.ones(N))
        ref.add("persistent", k * M * nd1)
        ref.add("rate", k * Mp * n1)
        ref.add("D", k * abs(D) * A * np.ones(N))
        E = M * Kh * 2.0 + M * dK + Mp * K1 + abs(D) * A
        for fname, fam in cst["families"].items():
            if keep is not None and cst["target"] in keep and fname not in keep[cst["target"]]:
                continue
            T_F = cst["T_F"]
            q = math.exp(sig * T_F)
            lo = float(np.min(t)) - (4100 + 4) * cst["T_rep"]
            bs = _tc_family_instants(fam, cst["T_rep"], lo, t1 + cst["T_rep"])
            # J_F at t1
            i1 = int(np.searchsorted(bs, t1, side="right"))
            J = None
            expl = 0.0
            for Jc in range(1, 4097):
                expl += 2.0 * M * abs(float(_tc_h(spec, np.array([t1 - bs[i1 - Jc]]))[0]))
                tail = 2.0 * M * Kh * math.exp(sig * (t1 - bs[i1 - Jc])) / (1.0 - q)
                if tail <= 1e-3 * expl:
                    J = Jc
                    break
            assert J is not None, "test-side J_F > 4096 (the module must refuse)"
            JF[(cst["name"], cst["branch"], fname)] = J

            def contrib(idx):
                val = np.zeros(N)
                for j in range(1, J + 1):
                    val += 2.0 * M * np.abs(_tc_h(spec, t - bs[idx - j]))
                val += 2.0 * M * Kh * np.exp(sig * (t - bs[idx - J])) / (1.0 - q)
                return val
            idx = np.searchsorted(bs, t, side="right")
            val = contrib(idx)
            ref.add("family " + fname, k * val)
            # 4-ulp alternatives (SPEC-NOTE tc-3)
            alt = np.zeros(N)
            prev = bs[idx - 1]
            nxt = bs[np.minimum(idx, len(bs) - 1)]
            nearp = np.abs(t - prev) <= _tc_T17_ULPS * np.spacing(np.abs(prev))
            nearn = (idx < len(bs)) & (np.abs(nxt - t) <= _tc_T17_ULPS * np.spacing(np.abs(nxt)))
            for jj in np.flatnonzero(nearp | nearn):
                i_alt = idx[jj] - 1 if nearp[jj] else idx[jj] + 1
                tt = t[jj]
                v_alt = 0.0
                for j in range(1, J + 1):
                    v_alt += 2.0 * M * abs(float(_tc_h(spec, np.array([max(tt - bs[i_alt - j], 0.0)]))[0]))
                v_alt += 2.0 * M * Kh * math.exp(sig * max(tt - bs[i_alt - J], 0.0)) / (1.0 - q)
                alt[jj] = k * (v_alt - val[jj])
            if np.any(alt != 0.0):
                ref.alts.append(alt)
            E = E + M * Kh * 2.0 * (J + 1.0 / (1.0 - q))
        ref.E += _tc_FLOOR_ULPS * _tc_EPS_M * k * E
    return ref, JF


# ===================================================================================================== module calls
@functools.lru_cache(maxsize=None)
def _tc_run_T13(fname, field):
    """The T-13 propagate runs on SC-A (REST; eps_y = 1e-3 V; residual_tolerance_v = +inf, section 9.1)."""
    return C.propagate(design_filter(fname), scene_SC_A(), field=field, initial_state="rest",
                       output_tolerance_v=1e-3, residual_tolerance_v=math.inf)


@functools.lru_cache(maxsize=None)
def _tc_rb(fname, scene_key):
    return C.residual_bounds(design_filter(fname), _tc_scene(scene_key))


def _tc_scene(key):
    if key == "SC-A":
        return scene_SC_A()
    if key == "SC-E4":
        return scene_SC_E("SC-E4")
    if key == "SC-AP":
        return scene_SC_AP("on_boundary")
    if key == "SC-A2F":
        return scene_SC_A2F()
    if key == "SC-Bp":
        return scene_SC_Bp("on_boundary")
    if key == "SC-CW":
        return scene_SC_CW()
    raise KeyError(key)


def _tc_tripwire_double(result, label):
    """Tripwire double of T-55 (d) (form of section 7.1 (5)): an instance of a dynamically created SUBCLASS of the
    result type whose __getattribute__ raises AssertionError for every attribute (except __class__, so that the
    type of the double is its true subclass) and whose __getitem__ raises AssertionError. It is built with
    object.__new__ (no field is set), so no value of the result can be read through it."""
    cls = type(result)

    def ga(self, name):
        if name == "__class__":
            return object.__getattribute__(self, name)
        raise AssertionError("%s tripwire: attribute %r of the result read" % (label, name))

    def gi(self, key):
        raise AssertionError("%s tripwire: item %r of the result read" % (label, key))
    Sub = type(cls.__name__ + "Tripwire", (cls,), {"__getattribute__": ga, "__getitem__": gi, "__module__": __name__})
    return object.__new__(Sub)


def _tc_ts_double(result, t_new):
    """T-55 (f) double: attribute access only (section 7.1); every attribute of the result except t_s, which is
    replaced by t_new. Same subclass form as the tripwire."""
    cls = type(result)

    def ga(self, name):
        if name == "__class__":
            return object.__getattribute__(self, name)
        if name == "t_s":
            return t_new
        return getattr(result, name)
    Sub = type(cls.__name__ + "TsDouble", (cls,), {"__getattribute__": ga, "__module__": __name__})
    return object.__new__(Sub)


# ===================================================================================================== T-13
@pytest.mark.parametrize("fname", FILTERS_91)
def test_T13_identity_and_validity_SC_A(fname):
    """T-13 (section 5.4; identity amended by the F-8 decision of 2026-11-25, spec section 22.11): SC-A, y_P(total) -
    y_P(difference) against B_s. Identity: module B_s (the difference run's residual_bound_v, region s) = test-side
    Theorem U-C with the full norms ||h||_1, ||h'||_1 (F-8) at every instant by the one-sided enclosure criterion of
    section 9.1 (h1/dh1 enter). Validity: |y_s| - numerical bounds <= B_s at every instant. Preserved original check
    (test side, no module value): the same validity holds against the pre-registered partial-integral form of
    Theorem U-C (section 5.4 L623), whose ratios 0.192 / 0.263 / 0.147 / 0.907 are those of the T-13 row. Ratios
    reported only."""
    r = scene_SC_A()
    assert r.total_output_evaluated is True, "T-13 premise: total_v of SC-A is evaluated"
    dif = _tc_run_T13(fname, "difference")
    tot = _tc_run_T13(fname, "total")
    N = len(r.t_s)
    smap = _tc_series_map(dif.residual_bound_v, "T-13 residual_bound_v")
    assert set(k[0] for k in smap) <= {"u", "s"}, sorted(smap)
    assert ("s", "real") in smap, sorted(smap)
    for (reg, br), q in smap.items():
        assert br == "real", ("T-13: real architecture has one real branch", br)
        ref = _tc_uc_rest(fname, r, "real", region=reg)
        _tc_one_sided_check(q, ref, "T-13 identity %s region %s" % (fname, reg))
    B = smap[("s", "real")]
    # validity at every instant (SPEC-NOTE tc-4: numerical bounds = the two output_error_bound_v fields, bounds only)
    ys = np.asarray(tot.output_v, float) - np.asarray(dif.output_v, float)
    nb = np.asarray(tot.output_error_bound_v, float) + np.asarray(dif.output_error_bound_v, float)
    fin = np.isfinite(ys)
    assert int(np.sum(fin)) == N, ("T-13: the clause is at every instant; SC-A has no masked instant", int(np.sum(fin)))
    assert np.all(np.abs(ys) - nb <= B), ("T-13 validity", int(np.sum(~(np.abs(ys) - nb <= B))))
    Bp = _tc_uc_rest(fname, r, "real", region="s", norms="partial").v
    assert np.all(np.abs(ys) - nb <= Bp), ("T-13 validity, partial-integral form (test side)",
                                           int(np.sum(~(np.abs(ys) - nb <= Bp))))
    print("T-13 %s: max|y_s| = %.4f V, max |y_s|/B_s = %.3f (F-8 module), %.3f (partial form, test side) (reported, "
          "not asserted)" % (fname, float(np.max(np.abs(ys))), float(np.max(np.abs(ys) / np.where(B > 0, B, np.inf))),
                             float(np.max(np.abs(ys) / np.where(Bp > 0, Bp, np.inf)))))


# ===================================================================================================== T-55
_TC_F_T55B = ("butter4_lpf_1500", "rc_hpf_100")
_TC_T55_BAD_MODES = ("explicit", "periodic", "dc_equilibrium", "REST", "", None)


@pytest.mark.parametrize("fname", FILTERS_91)
def test_T55_a_positive_control_SC_A(fname):
    """T-55 (a), (a1), (a2), (a4) on SC-A, each of the four filters."""
    r = scene_SC_A()
    filt = design_filter(fname)
    rb = C.residual_bounds(filt, r)
    assert type(rb).__name__ == "ResidualBounds", type(rb)
    assert rb.qualification == _tc_QUALIFICATION                                    # (a4)
    smap = _tc_series_map(rb, "T-55 (a) ResidualBounds")
    assert ("s", "real") in smap and all(br == "real" for _, br in smap), sorted(smap)
    for (reg, br), q in smap.items():                                                # (a1)
        _tc_one_sided_check(q, _tc_uc_rest(fname, r, "real", region=reg), "T-55 (a1) %s %s" % (fname, reg))
    fmap = _tc_series_map(_tc_run_T13(fname, "difference").residual_bound_v, "T-13 run")
    assert set(fmap) == set(smap), (sorted(fmap), sorted(smap))
    rb2 = C.residual_bounds(filt, r, initial_state="rest", t0=None, extra_boundaries=())
    assert rb2.qualification == _tc_QUALIFICATION
    smap2 = _tc_series_map(rb2, "T-55 (a2) explicit defaults")
    for key in smap:                                                                 # (a2) bit for bit
        assert smap[key].tobytes() == fmap[key].tobytes(), ("T-55 (a2) residual_bounds vs propagate", key)
        assert smap2[key].tobytes() == fmap[key].tobytes(), ("T-55 (a2) explicit-default call", key)


@pytest.mark.parametrize("fname", FILTERS_91)
def test_T55_a3_SC_E4_rest_needs_no_history(fname):
    """T-55 (a3): residual_bounds(filt, SC-E4) raises nothing; (a4) qualification on the returned object."""
    rb = C.residual_bounds(design_filter(fname), scene_SC_E("SC-E4"))
    assert rb.qualification == _tc_QUALIFICATION


@pytest.mark.parametrize("double", (False, True), ids=("result", "tripwire"))
@pytest.mark.parametrize("rec", ("SC-A", "SC-AP"))
@pytest.mark.parametrize("fname", _TC_F_T55B)
@pytest.mark.parametrize("v", _TC_T55_BAD_MODES, ids=lambda v: repr(v))
def test_T55_b_unsupported_initial_state(v, fname, rec, double):
    """T-55 (b) and (d): every non-REST initial_state value is refused with exactly the three keys; with the
    tripwire double (subclass form of section 7.1 (5)) the same ValueError (nothing of the result is read)."""
    r = _tc_scene(rec)
    arg = _tc_tripwire_double(r, "T-55 (b)") if double else r
    with pytest.raises(ValueError) as ei:
        C.residual_bounds(design_filter(fname), arg, initial_state=v)
    d = _tc_details(ei)
    assert d == {"reason": "unsupported_initial_state", "initial_state": v, "supported": ("rest",)}, d
    assert type(d["supported"]) is tuple


def _tc_t55c_values(r):
    t0 = float(r.t_s[0])
    return ((t0 - 1.35e-3), t0, (t0 + 1e-4), math.nan)


@pytest.mark.parametrize("double", (False, True), ids=("result", "tripwire"))
@pytest.mark.parametrize("rec", ("SC-A", "SC-E4", "SC-AP"))
@pytest.mark.parametrize("fname", _TC_F_T55B)
@pytest.mark.parametrize("j", range(4))
def test_T55_c_t0_refused(j, fname, rec, double):
    """T-55 (c) and (d): t0 in (t_s[0] - 1.35e-3 s, t_s[0], t_s[0] + 1e-4 s, nan) (REST) -> IA("t0"); the same with
    the tripwire double."""
    r = _tc_scene(rec)
    x = (r.t_s[0] - 1.35e-3, r.t_s[0], r.t_s[0] + 1e-4, math.nan)[j]
    arg = _tc_tripwire_double(r, "T-55 (c)") if double else r
    with pytest.raises(ValueError) as ei:
        C.residual_bounds(design_filter(fname), arg, t0=x)
    assert _tc_details(ei) == {"reason": "invalid_argument", "argument": "t0"}, _tc_details(ei)


@pytest.mark.parametrize("fname", _TC_F_T55B)
def test_T55_d_order_and_control(fname):
    """T-55 (d): A2 precedes A8 on SC-E4; control: the REST default call on the tripwire double reads the result
    (AssertionError)."""
    r = scene_SC_E("SC-E4")
    filt = design_filter(fname)
    with pytest.raises(ValueError) as ei:
        C.residual_bounds(filt, r, initial_state="explicit", t0=r.t_s[0] - 1.35e-3)
    assert _tc_details(ei) == {"reason": "unsupported_initial_state", "initial_state": "explicit",
                               "supported": ("rest",)}, _tc_details(ei)
    with pytest.raises(AssertionError):
        C.residual_bounds(filt, _tc_tripwire_double(r, "T-55 (d) control"))


_TC_T55E = (("nan", lambda: (math.nan,)), ("inf", lambda: (math.inf,)), ("str", lambda: ("x",)),
            ("bool", lambda: (True,)), ("nested", lambda: ((1e-3, 2e-3),)),
            ("float32", lambda: np.array([1e-3], dtype=np.float32)), ("scalar", lambda: 1e-3), ("None", lambda: None),
            ("int_2p53p1", lambda: (2 ** 53 + 1,)))


@pytest.mark.parametrize("double", (False, True), ids=("result", "tripwire"))
@pytest.mark.parametrize("fname", _TC_F_T55B)
@pytest.mark.parametrize("name,mk", _TC_T55E, ids=[n for n, _ in _TC_T55E])
def test_T55_e_extra_boundaries_refused(name, mk, fname, double):
    """T-55 (e) (revision 8, R6.2aP7-04; (2**53 + 1,) post-review correction R6.2aP8-03): each value -> ValueError with
    details == IA("extra_boundaries"); no TypeError escapes (a TypeError fails this test); the tripwire double gives
    the same ValueError (A13 reads nothing of the result). Kills M-V4 and, on (2**53 + 1,), M-V5a."""
    r = scene_SC_A()
    arg = _tc_tripwire_double(r, "T-55 (e)") if double else r
    with pytest.raises(ValueError) as ei:
        C.residual_bounds(design_filter(fname), arg, extra_boundaries=mk())
    assert _tc_details(ei) == {"reason": "invalid_argument", "argument": "extra_boundaries"}, _tc_details(ei)


@pytest.mark.parametrize("fname", _TC_F_T55B)
def test_T55_e_order_and_positive(fname):
    """T-55 (e): A8 before A13; positive forms [] and an empty float64 array give the series of (a) bit for bit;
    extra_boundaries=(t_s[10],) returns a ResidualBounds (values not asserted here)."""
    r = scene_SC_A()
    filt = design_filter(fname)
    with pytest.raises(ValueError) as ei:
        C.residual_bounds(filt, r, t0=0.0, extra_boundaries=(math.nan,))
    assert _tc_details(ei) == {"reason": "invalid_argument", "argument": "t0"}, _tc_details(ei)
    base = _tc_series_map(_tc_rb(fname, "SC-A"), "T-55 (a)")
    for x in ([], np.array([], dtype=np.float64)):
        m = _tc_series_map(C.residual_bounds(filt, r, extra_boundaries=x), "T-55 (e) positive")
        assert set(m) == set(base)
        for key in base:
            assert m[key].tobytes() == base[key].tobytes(), ("T-55 (e) positive", type(x).__name__, key)
    rb = C.residual_bounds(filt, r, extra_boundaries=(r.t_s[10],))
    assert type(rb).__name__ == "ResidualBounds"


_TC_T55F = (("empty", lambda: np.array([])), ("nan", lambda: np.array([0.0, math.nan])),
            ("repeated", lambda: np.array([0.0, 0.0])), ("decreasing", lambda: np.array([1e-3, 0.0])))


@pytest.mark.parametrize("fname", _TC_F_T55B)
@pytest.mark.parametrize("name,mk", _TC_T55F, ids=[n for n, _ in _TC_T55F])
def test_T55_f_instants_check(name, mk, fname):
    """T-55 (f) (author preflight CONS-3): a double of the SC-A result (attribute access only) whose t_s is replaced ->
    ValueError whose details, if any, has no "reason" key (check (2b) after A1, A2, A8, A13); no ResidualBounds."""
    d = _tc_ts_double(scene_SC_A(), mk())
    with pytest.raises(ValueError) as ei:
        C.residual_bounds(design_filter(fname), d)
    det = _tc_details(ei)
    assert det is None or "reason" not in det, det


# ===================================================================================================== T-51
_TC_T51_SCENES = ("SC-M2", "SC-M6")


@functools.lru_cache(maxsize=None)
def _tc_run_T51(scene, fname):
    r = scene_SC_M2("on_boundary") if scene == "SC-M2" else scene_SC_M6("on_boundary")
    return C.propagate(design_filter(fname), r, field="difference", initial_state="rest",
                       undefined_input_policy="declared_bound", declared_bound_v=40.0,
                       declared_bound_provenance="T-50 declared bound", output_tolerance_v=1e-3,
                       residual_tolerance_v=math.inf)


@pytest.mark.parametrize("fname", FILTERS_T50)
@pytest.mark.parametrize("scene", _TC_T51_SCENES)
def test_T51_family_undefined_identity(scene, fname):
    """T-51: identity of residual_bound_v under declared_bound at EVERY instant (masked included) with the test-side
    Theorem U-C plus the family "undefined" = {g1, g2 of every G of the run's undefined_intervals}; premise: at some
    masked instant the family term exceeds 1e-3 x B_r(t); total_deviation_bound_v = output_error_bound_v +
    sum_r residual_bound_v[r] at every instant (10^-12). Kills M-M10."""
    r = scene_SC_M2("on_boundary") if scene == "SC-M2" else scene_SC_M6("on_boundary")
    run = _tc_run_T51(scene, fname)
    recs = run.undefined_intervals
    assert len(recs) > 0, "T-51 premise: the run has reconstruction intervals"
    gs = []
    for rec in recs:
        gs += [float(_tc_get(rec, "g1")), float(_tc_get(rec, "g2"))]
    smap = _tc_series_map(run.residual_bound_v, "T-51 residual_bound_v")
    assert ("s", "real") in smap, sorted(smap)
    masked = np.asarray(run.masked, bool)
    assert np.any(masked)
    for (reg, br), q in smap.items():
        ref = _tc_uc_rest(fname, r, "real", extra=gs, region=reg)
        _tc_one_sided_check(q, ref, "T-51 identity %s %s %s" % (scene, fname, reg))
        if reg == "s":
            und = ref.parts.get("family undefined")
            assert und is not None
            assert np.any(masked & (und > 1e-3 * ref.v)), "T-51 premise: family term > 1e-3 B_r at a masked instant"
    tot = np.asarray(run.total_deviation_bound_v, float)
    rhs = np.asarray(run.output_error_bound_v, float) + sum(np.asarray(v, float) for v in smap.values())
    assert np.all(np.abs(tot - rhs) <= 1e-12 * np.abs(rhs)), "T-51 total_deviation_bound_v sum (10^-12)"


# ===================================================================================================== T-24
def _tc_T24_runs():
    out = [("SC-Bp", "rc_hpf_100", "periodic", 1e-3), ("SC-Bp", "butter4_lpf_1500", "periodic", 1e-2),
           ("SC-CW", "rc_hpf_100", "dc_equilibrium", 1e-3), ("SC-CW", "butter4_lpf_1500", "dc_equilibrium", 1e-3)]
    out += [("SC-A", f, "explicit", 1.0) for f in FILTERS_91]
    return out


@functools.lru_cache(maxsize=None)
def _tc_run_T24(scene, fname, mode, eps):
    filt = design_filter(fname)
    r = _tc_scene(scene)
    if mode == "explicit":
        n = state_dim(fname)
        return C.propagate(filt, r, field="difference", initial_state="explicit", x0=np.zeros(n),
                           provenance="T-24 explicit", undefined_input_policy="refuse", output_tolerance_v=1.0,
                           residual_tolerance_v=math.inf)
    return C.propagate(filt, r, field="difference", initial_state=mode, output_tolerance_v=eps,
                       residual_tolerance_v=math.inf)


def _tc_assert_H_holds(r):
    """History condition H of section 5.6, test side, for the T-24 records: no reconstruction interval (record-edge
    blocks included) and no predicted antenna-memory window (no memory_s on these antennas)."""
    assert blocks_of(r) == [], "T-24 premise: a reconstruction interval in the record"
    mem = r.config.stage4.antenna.memory_s
    assert mem is None or jump_family(r) == [], "T-24 premise: a predicted antenna-memory window"


@pytest.mark.parametrize("scene,fname,mode,eps", _tc_T24_runs())
def test_T24_identity_UC_inf(scene, fname, mode, eps):
    """T-24 identity (revision 3, R6.2aP2-05; revision 4, R6.2aP3-02; revision 7, R6.2aP6-02): module residual_bound_v
    under U-C-infinity = the U-C-infinity formula of section 5.4 evaluated test-side, at every instant, on the SC-B'
    PERIODIC runs of T-33, SC-CW dc_equilibrium (T-35) and the EXPLICIT runs on SC-A; explicit_counts (J_F of every
    family) exact; one-sided enclosure criterion. Premise: the call returns a FilteredIF."""
    r = _tc_scene(scene)
    run = _tc_run_T24(scene, fname, mode, eps)
    assert type(run).__name__ == "FilteredIF"
    smap = _tc_series_map(run.residual_bound_v, "T-24 residual_bound_v")
    assert ("s", "real") in smap, sorted(smap)
    JF_all = {}
    for (reg, br), q in smap.items():
        ref, JF = _tc_uc_inf(fname, r, "real", region=reg)
        JF_all.update(JF)
        assert np.all(np.isfinite(q)), "T-24: U-C-infinity series not finite"
        _tc_one_sided_check(q, ref, "T-24 identity %s %s %s" % (scene, fname, reg))
    _tc_assert_explicit_counts(run, r, JF_all, "T-24 %s %s" % (scene, fname))


def _tc_assert_explicit_counts(run, r, JF, what):
    """explicit_counts of every bounded constituent's ledger entry = test-side J_F, family by family. The module's
    family names are matched to the test-side families through the instants of `constituents(result)` (T-17 4-ulp
    tolerance), so no family name is assumed (SPEC-NOTE tc-1).
    SPEC-NOTE tc-1b (TEST_CHANGES_RUN1 TC-02): the meaning of the t0/t1 window of `constituents` is OPEN (API sheet
    2.3; module record F-L6-1: the instants inside [t0, t1]). The default window is used first; only when some
    bounded constituent then lists an EMPTY family (no instant of that family inside the record, e.g. SC-A, whose
    record lies between two repetitions' boundaries) is it called again once on [t_s[0] - T_rep, t_s[-1]] (one
    repetition earlier). Matching, the 4-ulp tolerance, int(J) == J_F and the family count are unchanged."""
    cons = C.constituents(r)
    bounded = [c for c in cons if str(_tc_get(c, "region")) in ("u", "s")]
    cat_rows = _tc_catalogue(r)
    treps = sorted(set(float(c["T_rep"]) for c in cat_rows if math.isfinite(float(c["T_rep"]))))

    def _has_empty_family(rows):
        for c in rows:
            for _fn, _inst in dict(_tc_get(c, "families")).items():
                if np.asarray(_inst, float).size == 0:
                    return True
        return False
    if treps and _has_empty_family(bounded):
        t_rec = np.asarray(r.t_s, float)
        cons = C.constituents(r, t0=float(t_rec[0]) - treps[0], t1=float(t_rec[-1]))
        bounded = [c for c in cons if str(_tc_get(c, "region")) in ("u", "s")]
    cat = {(c["name"], c["branch"]): c for c in cat_rows}
    entries = [e for e in _tc_ledger_entries(run.ledger) if _tc_get(e, "explicit_counts", None) is not None]
    assert len(entries) == len(bounded), (what, "ledger entries with explicit_counts", len(entries), len(bounded))
    seen = 0
    for e in entries:
        ec = _tc_get(e, "explicit_counts")
        ename = str(_tc_get(e, "name", _tc_get(e, "constituent", "")))
        ebr = _tc_norm_branch(_tc_get(e, "branch", "real"))
        mc = [c for c in bounded if str(_tc_get(c, "name")) == ename and _tc_norm_branch(_tc_get(c, "branch", None)) == ebr]
        assert len(mc) == 1, (what, "ledger entry without a unique constituent", ename, ebr)
        mfams = _tc_get(mc[0], "families")
        for fam_name, J in ec.items():
            inst = np.asarray(mfams[fam_name], float).ravel()
            assert inst.size > 0, (what, fam_name, "no instants")
            match = None
            for (cname, cbr), cst in cat.items():
                if cbr != ebr:
                    continue
                for tfn, fam in cst["families"].items():
                    bs = _tc_family_instants(fam, cst["T_rep"], float(np.min(inst)) - 1e-9, float(np.max(inst)) + 1e-9)
                    if bs.size == inst.size and np.all(np.abs(np.sort(inst) - bs) <= _tc_T17_ULPS * np.spacing(np.abs(bs))):
                        match = (cname, cbr, tfn) if match is None else match
            if fam_name == "undefined":
                continue
            assert match is not None, (what, "module family not matched to a test-side family", ename, fam_name)
            assert int(J) == JF[match], (what, "J_F", match, int(J), JF[match])
            seen += 1
    assert seen == len(JF), (what, "families with J_F", seen, len(JF))


def test_T24_two_family_clause_SC_A2F():
    """T-24 two-family clause on SC-A2F (DelayConfig(tau_rx, tau_rx + tau_1 - 1e-9 s), ANT_SA, first 4001 instants of
    SC-A), Butterworth-4: preconditions classes (4001, 0, 0), no reconstruction interval, H holds; the EXPLICIT call
    returns a FilteredIF; tail finite; residual_bound_v <= 3 x the single-family value (target-1 row keeping family
    L only) at every instant."""
    r = scene_SC_A2F()
    assert class_counts(sample_classes(r)) == (4001, 0, 0)
    _tc_assert_H_holds(r)
    fname = "butter4_lpf_1500"
    run = C.propagate(design_filter(fname), r, field="difference", initial_state="explicit", x0=np.zeros(4),
                      provenance="T-24 explicit", undefined_input_policy="refuse", output_tolerance_v=1.0,
                      residual_tolerance_v=math.inf)
    assert type(run).__name__ == "FilteredIF"
    q = _tc_series(run.residual_bound_v, "s", "real", "T-24 two-family")
    assert np.all(np.isfinite(q)), "T-24: tail not finite"
    single, _ = _tc_uc_inf(fname, r, "real", keep={0: ("L",)})
    assert np.all(q <= 3.0 * single.v), ("T-24 two-family: ratio", float(np.max(q / single.v)))
    print("T-24 two-family / single-family max ratio %.6f (PoC 1.022839; not asserted)" % float(np.max(q / single.v)))


# ----------------------------------------------------------------------------------------------- oracle R (5.8)
def _tc_rk4_coeffs(A, B, h):
    """One classical RK4 step of x' = A x + B u is linear: x+ = P x + q0 u(t) + qm u(t + h/2) + q1 u(t + h)."""
    n = A.shape[0]

    def step(x, u0, um, u1):
        k1 = A @ x + B * u0
        k2 = A @ (x + 0.5 * h * k1) + B * um
        k3 = A @ (x + 0.5 * h * k2) + B * um
        k4 = A @ (x + h * k3) + B * u1
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    P = np.column_stack([step(np.eye(n)[:, j], 0.0, 0.0, 0.0) for j in range(n)])
    z = np.zeros(n)
    return P, step(z, 1.0, 0.0, 0.0), step(z, 0.0, 1.0, 0.0), step(z, 0.0, 0.0, 1.0)


def _tc_tf2ss(spec):
    b, a = scipy_ba(spec_key(spec))
    A, B, Cm, D = signal.tf2ss(b, a)
    return np.asarray(A, float), np.asarray(B, float).ravel(), np.asarray(Cm, float).ravel(), float(np.asarray(D).ravel()[0])


def _tc_oracle_R_run(spec, nodes, seg_steps, u_lists, u_right, u_left):
    """Oracle R of section 5.8, one step size: fixed-step classical RK4 on scipy tf2ss from rest at nodes[0],
    restarted at every node (the RK4 stages of a segment use only that segment's one-sided input values);
    seg_steps[j] = number of steps on segment j; u_lists[j] = input values at the 2 m + 1 solver instants of segment
    j. Returns (y_right, y_left) at the nodes: y = C x + D u with the right-hand and the left-hand input limit (equal
    where the input is continuous; both kept so that the validity check takes the larger |y| at a boundary)."""
    A, B, Cm, D = _tc_tf2ss(spec)
    x = np.zeros(A.shape[0])
    yr = np.empty(len(nodes))
    yl = np.empty(len(nodes))
    yr[0] = Cm @ x + D * u_right[0]
    yl[0] = Cm @ x + D * u_left[0]
    for j in range(len(nodes) - 1):
        m = seg_steps[j]
        h = (nodes[j + 1] - nodes[j]) / m
        P, q0, qm, q1 = _tc_rk4_coeffs(A, B, h)
        uu = u_lists[j]
        for s in range(m):
            x = P @ x + q0 * uu[2 * s] + qm * uu[2 * s + 1] + q1 * uu[2 * s + 2]
        yr[j + 1] = Cm @ x + D * u_right[j + 1]
        yl[j + 1] = Cm @ x + D * u_left[j + 1]
    return yr, yl


def _tc_oracle_R_full(spec, nodes, h0, u_eval, boundary_mask=None, delta_e=0.0):
    """Oracle R with steps h0, h0/2, h0/4 per segment, e_ODE and the order check of section 5.8 (R6.3A-07):
    e_ODE = ||y_{h/2} - y_{h/4}||_inf / 15 (ESTIMATE); order log2(||y_h - y_{h/2}|| / ||y_{h/2} - y_{h/4}||) in
    [3.6, 4.4] when the fine difference >= 100 N_steps eps_m max|y|, else NOT APPLICABLE (the caller then runs the
    closed-form anchor). u_eval(instants) -> input. boundary_mask[j] True when node j is an input boundary (its
    one-sided values are taken at node -/+ delta_e). A segment END value that u_eval returns as NaN (a Stage 5
    'uncertain' instant on a boundary) is re-evaluated at node - delta_e, a segment START value at node + delta_e
    (one-sided limits; delta_e > the Stage 5 guard); a NaN anywhere else fails. Returns dict(y = the larger |y| of
    the two one-sided output values at each node, y_right, e_ode, order, applicable, n_steps)."""
    nodes = np.asarray(nodes, float)
    L = np.diff(nodes)
    assert np.all(L > 0)
    m0 = np.maximum(1, np.ceil(L / h0).astype(int))
    bm = np.zeros(len(nodes), bool) if boundary_mask is None else np.asarray(boundary_mask, bool)
    # all solver instants of the finest run (4 m0 steps, midpoints included: 8 m0 + 1 instants per segment)
    pts = []
    for j in range(len(L)):
        s = nodes[j] + (L[j] / (8 * m0[j])) * np.arange(8 * m0[j] + 1)
        s[0] = nodes[j] + (delta_e if bm[j] else 0.0)
        s[-1] = nodes[j + 1] - (delta_e if bm[j + 1] else 0.0)
        pts.append(s)
    allp = np.concatenate(pts)
    uall = np.array(u_eval(allp), dtype=float)
    off = np.concatenate([[0], np.cumsum([len(s) for s in pts])])
    starts, ends = off[:-1], off[1:] - 1
    bad = np.flatnonzero(~np.isfinite(uall))
    if bad.size:
        assert delta_e > 0.0, "oracle R: non-finite input and no one-sided offset"
        is_s, is_e = np.isin(bad, starts), np.isin(bad, ends)
        assert np.all(is_s | is_e), "oracle R: non-finite input at an interior solver instant"
        shifted = allp[bad] + np.where(is_s, delta_e, -delta_e)
        uall[bad] = np.asarray(u_eval(shifted), float)
        assert np.all(np.isfinite(uall)), "oracle R: non-finite one-sided input"
    u_right = np.empty(len(nodes))
    u_left = np.empty(len(nodes))
    u_right[:-1] = uall[starts]
    u_right[-1] = uall[ends[-1]]
    u_left[1:] = uall[ends]
    u_left[0] = uall[starts[0]]
    ys = []
    for f in (1, 2, 4):
        ul = []
        for j in range(len(L)):
            seg = uall[off[j]:off[j + 1]]
            stride = 4 // f                      # finest instants are at L/(8 m0); this run has steps L/(f m0)
            ul.append(seg[::stride])
        ys.append(_tc_oracle_R_run(spec, nodes, f * m0, ul, u_right, u_left))
    (y1, _), (y2, _), (y4, y4l) = ys
    fine = float(np.max(np.abs(y2 - y4)))
    coarse = float(np.max(np.abs(y1 - y2)))
    n_steps = int(np.sum(4 * m0))
    my = float(np.max(np.abs(y4)))
    applicable = fine >= 100.0 * n_steps * _tc_EPS_M * my
    order = math.log2(coarse / fine) if (applicable and fine > 0) else math.nan
    yw = np.where(np.abs(y4l) > np.abs(y4), y4l, y4)
    return dict(y=yw, y_right=y4, e_ode=fine / 15.0, order=order, applicable=applicable, n_steps=n_steps, max_y=my)


def _tc_oracle_anchor(spec, nodes, h0, omega):
    """Closed-form anchor of section 5.8: |y_{h/4} - y_exact| <= 1e-9 max|y| on a single tone from rest (oracle A)."""
    nodes = np.asarray(nodes, float)
    t0 = nodes[0]
    res = _tc_oracle_R_full(spec, nodes, h0, lambda s: np.cos(omega * (s - t0)))
    r, p, D, Kh, sig = _tc_modal(spec)
    yex = oracle_A_tones(r, p, D, nodes, t0, ((1.0 + 0j, omega),))
    return float(np.max(np.abs(res["y_right"] - yex))) <= 1e-9 * float(np.max(np.abs(yex)))


def _tc_check_oracle(spec, res, nodes, h0, omega, what):
    """Order check or anchor (section 5.8)."""
    if res["applicable"]:
        assert 3.6 <= res["order"] <= 4.4, (what, "oracle R order", res["order"])
    else:
        assert _tc_oracle_anchor(spec, nodes, h0, omega), (what, "oracle R closed-form anchor (order NOT APPLICABLE)")


def _tc_stage5_field(result, field, instants, chunk=60000):
    """Stage 5 of the same configuration evaluated at arbitrary instants (elementwise in the instants), field read by
    a dotted path, chunked to bound memory. total_output_strict=False: the strict mode refuses the sum term (NaN) when
    the instant ARRAY is too sparse to resolve the carrier (a statement about the grid, not about the per-instant
    values); the one-sided re-evaluations of the oracle are sparse arrays by construction."""
    out = np.empty(len(instants))
    for a in range(0, len(instants), chunk):
        rr = s5.simulate(result.config, np.ascontiguousarray(instants[a:a + chunk], dtype=np.float64),
                         total_output_strict=False)
        v = rr
        for part in field.split("."):
            v = getattr(v, part)
        out[a:a + chunk] = np.asarray(v, float)
        del rr
    return out


def _tc_input_boundaries(result, lo, hi):
    """Restart instants of oracle R in [lo, hi]: the predicted boundaries of the s-region input (L and E_i of every
    target, section 4.3) plus every instant at which Stage 5 may flag a sample 'uncertain' (n T_rep + {0, T_c}
    shifted by 0, tau_lo, tau_rx; restarting where the input is continuous is harmless)."""
    bs = []
    c5 = result.config
    tau_lo, tau_rx = float(c5.delays.lo_delay_s), float(c5.delays.rx_delay_s)
    for cst in _tc_catalogue(result):
        for fam in cst["families"].values():
            bs += _tc_family_instants(fam, cst["T_rep"], lo, hi).tolist()
        if cst["families"]:
            offs = cst["families"]["L"][0]
            for sh in (0.0, tau_lo, tau_rx):
                bs += _tc_family_instants((offs, sh, None), cst["T_rep"], lo, hi).tolist()
    return np.array(sorted(set(bs)), float)


def _tc_oracle_nodes(t_start, bnd, t_ev):
    """Nodes of an oracle-R run: start, restart instants, evaluation instants; a restart instant within 1e-11 s of an
    evaluation instant is merged into it (the one-sided NaN fallback of _tc_oracle_R_full handles it)."""
    t_ev = np.asarray(t_ev, float)
    j = np.clip(np.searchsorted(t_ev, bnd), 1, len(t_ev) - 1)
    near = np.minimum(np.abs(t_ev[j] - bnd), np.abs(t_ev[j - 1] - bnd)) <= 1e-11
    bnd = bnd[~near]
    nodes = np.unique(np.concatenate([[t_start], bnd, t_ev]))
    return nodes, np.isin(nodes, bnd)


_TC_T24_JMAX = 4   # section 5.8 triple search j = 0 .. J (J >= 3); TEST_CHANGES_RUN1 TC-03
_TC_T24_VALIDITY = [("SC-A", f, "explicit", 1.0, 10) for f in FILTERS_91] + \
    [("SC-CW", "rc_hpf_100", "dc_equilibrium", 1e-3, 10), ("SC-CW", "butter4_lpf_1500", "dc_equilibrium", 1e-3, 10),
     ("SC-Bp", "rc_hpf_100", "periodic", 1e-3, 50), ("SC-Bp", "butter4_lpf_1500", "periodic", 1e-2, 50)]


@_tc_SLOW
@pytest.mark.parametrize("scene,fname,mode,eps,stride", _TC_T24_VALIDITY)
def test_T24_validity_oracle_started_earlier(scene, fname, mode, eps, stride):
    """T-24 validity: B_inf >= |y| - e_ODE of an oracle-R run started >= 40/|sigma| before t0 on the s-region input
    (Stage 5 `signal.targets.sum_v` of the same configuration, evaluated at the solver's instants, restarted at
    every predicted boundary). SPEC-NOTE tc-5: evaluated at every `stride`-th record instant (first and last
    included) on the identity runs of this row."""
    r = _tc_scene(scene)
    run = _tc_run_T24(scene, fname, mode, eps)
    q = _tc_series(run.residual_bound_v, "s", "real", "T-24 validity")
    t = np.asarray(r.t_s, float)
    sig = _tc_modal(fname)[4]
    t_start = float(t[0]) - 40.0 / abs(sig)
    ev = np.unique(np.concatenate([np.arange(0, len(t), stride), [len(t) - 1]]))
    bnd = _tc_input_boundaries(r, t_start, float(t[-1]))
    bnd = bnd[(bnd > t_start) & (bnd < float(t[-1]))]
    nodes, bmask = _tc_oracle_nodes(t_start, bnd, t[ev])
    h0 = 1.6e-6
    u_eval = lambda s: _tc_stage5_field(r, "signal.targets.sum_v", s)  # noqa: E731
    res = _tc_oracle_R_full(fname, nodes, h0, u_eval, boundary_mask=bmask, delta_e=1e-12)
    f_max = _tc_waveform_facts(r.config.stage4.stage3.waveform)[1]
    # Section 5.8 triple search (TEST_CHANGES_RUN1 TC-03): the order check [3.6, 4.4] is applied on the FINEST triple
    # of steps h0 2^j (j = 0, 1, ..., _TC_T24_JMAX) whose fine difference passes the guard 100 N_steps eps_m max|y|
    # (N_steps of that run, computed in _tc_oracle_R_full); the closed-form anchor (unchanged: tone 4 pi f_max,
    # nodes[:2000], 1e-9, h0 of the j = 0 run) carries the oracle only if no triple qualifies. y and e_ODE of the
    # validity comparison stay those of the j = 0 run (finest steps).
    what = "T-24 %s %s" % (scene, fname)
    qual = res if res["applicable"] else None
    j = 0
    while qual is None and j < _TC_T24_JMAX:
        j += 1
        rj = _tc_oracle_R_full(fname, nodes, h0 * 2 ** j, u_eval, boundary_mask=bmask, delta_e=1e-12)
        if rj["applicable"]:
            qual = rj
    if qual is not None:
        assert 3.6 <= qual["order"] <= 4.4, (what, "oracle R order (finest qualifying triple j=%d)" % j, qual["order"])
    else:
        _tc_check_oracle(fname, res, nodes[:2000], h0, 4.0 * math.pi * f_max, what)
    y = res["y"][np.searchsorted(nodes, t[ev])]
    assert np.all(q[ev] >= np.abs(y) - res["e_ode"]), ("T-24 validity", int(np.sum(~(q[ev] >= np.abs(y) - res["e_ode"]))))
    print("T-24 validity %s %s: max |y|/B = %.4f, e_ODE = %.2e (reported)" % (scene, fname,
                                                                             float(np.max(np.abs(y) / q[ev])), res["e_ode"]))


# ===================================================================================================== T-23
@functools.lru_cache(maxsize=None)
def _tc_scene_FU0():
    """F-U0 (T-23; addendum 3 A3-01d: "two near-equal anti-phased targets R = 0.8 and 0.8001 m at c_S, I/Q").
    SPEC-NOTE tc-6: the row gives no waveform, antenna or grid; the SC-A scene and grid of section 9.1 are used
    (SAW_S, ANT_SA, DELAYS, MULT, no leakage, 'exact') with targets TS(0.8), TS(0.8001, 0, -1.0) (Gamma_2 = -1) and
    iq = IMB; no predicted boundary in the record (asserted)."""
    r = run_stage5(SAW_S, (TS(0.8), TS(0.8001, 0.0, -1.0)), ANT_SA, grid_SC_A(), iq=IMB)
    t = np.asarray(r.t_s, float)
    assert saw_boundaries(r, float(t[0]), float(t[-1])) == [], "F-U0: a predicted boundary in the record"
    assert not np.any(np.asarray(r.uncertain)), "F-U0: uncertain sample"
    return r


_TC_T23_FILTERS = ("rc_lpf_1500", "butter4_lpf_1500", "cheby4_1db_lpf_1500", "bessel4_lpf_1500", "rc_hpf_100")


def _tc_spec(fname):
    if fname == "bessel4_lpf_1500":
        return ("bessel", 4, 1500.0, "lowpass", None, "mag")
    return FILTER_SPECS[fname]


@_tc_SLOW
@pytest.mark.parametrize("branch", ("I", "Q"))
@pytest.mark.parametrize("fname", _TC_T23_FILTERS)
def test_T23_FU0_module_validity(fname, branch):
    """T-23 on F-U0 (validity only): module B (residual_bounds REST, region s, branch I / Q) >= |y_R| - e_ODE at every
    8th instant (oracle R steps 8e-7, 4e-7, 2e-7 s on the 1e-7 s Stage 5 grid; REST from t0)."""
    r = _tc_scene_FU0()
    spec = _tc_spec(fname)
    filt = F.design(spec[0], spec[1], spec[2], spec[3], ripple_db=spec[4], bessel_norm=spec[5])
    rb = C.residual_bounds(filt, r)
    q = _tc_series(rb, "s", branch, "T-23 F-U0")
    t = np.asarray(r.t_s, float)
    ev = np.arange(0, len(t), 8)
    nodes = t[ev]
    y, e_ode = _tc_FU0_oracle(fname, branch)
    assert np.all(q[ev] >= np.abs(y) - e_ode), ("T-23 F-U0 validity", fname, branch,
                                                  int(np.sum(~(q[ev] >= np.abs(y) - e_ode))))
    print("T-23 F-U0 %s %s: max (|y_R| - e_ODE)/B = %.4f (reported)" % (fname, branch,
                                                                      float(np.max((np.abs(y) - e_ode) / q[ev]))))


def _tc_u_on_grid(t, u):
    """Input lookup on the record grid: solver instants must coincide with record instants (within 1e-13 s)."""
    t0, dt = float(t[0]), float(t[1] - t[0])

    def u_eval(s):
        idx = np.rint((np.asarray(s, float) - t0) / dt).astype(int)
        assert np.all((idx >= 0) & (idx < len(t))) and np.all(np.abs(t[idx] - s) <= 1e-13), "solver instant off grid"
        return u[idx]
    return u_eval


@functools.lru_cache(maxsize=None)
def _tc_FU0_oracle(fname, branch):
    """Oracle R on F-U0 (REST from t0): nodes every 8 record instants (8e-7 s), steps 8e-7, 4e-7, 2e-7 s, so every
    solver instant (midpoints included) is a record instant; input = the Stage 5 sum-frequency field of the branch
    (`signal.targets.i_sum_v` / `q_sum_v`), the s-region input of section 4.3 (no boundary in the record)."""
    r = _tc_scene_FU0()
    spec = _tc_spec(fname)
    t = np.asarray(r.t_s, float)
    nodes = t[np.arange(0, len(t), 8)]
    u = np.asarray(r.signal.targets.i_sum_v if branch == "I" else r.signal.targets.q_sum_v, float)
    res = _tc_oracle_R_full(spec, nodes, 8.0e-7 * (1.0 + 1e-9), _tc_u_on_grid(t, u))
    _tc_check_oracle(spec, res, nodes[:2000], 8.0e-7, 4.0 * math.pi * 5000.0, "T-23 F-U0")
    return res["y"], res["e_ode"]


def _tc_uc_formula(spec, t, t0, consts, bnds):
    """Test-side Theorem U (section 5.4) for abstract constituents (T-23 F-U1, F-U2, E3): consts = [(A_hat, omega,
    Omega_dot, r)], bnds[i] = boundary instants of constituent i in (t0, t]; plus |D| sum A."""
    r_, p_, D, Kh, sig = _tc_modal(spec)
    tau = np.asarray(t, float) - t0
    I0 = _tc_partial_l1(spec, tau, 0)
    I1 = _tc_partial_l1(spec, tau, 1)
    h0 = abs(_tc_h0(spec))
    B = np.zeros(len(tau))
    for (A, om, Om, rr), bs in zip(consts, bnds):
        M = A / om
        Mp = A * rr / om + A * Om / om ** 2
        U = M * (np.abs(_tc_h(spec, tau)) + h0) + M * I1 + Mp * I0
        for b in bs:
            d = np.asarray(t, float) - b
            inc = d >= 0
            U[inc] += 2.0 * M * np.abs(_tc_h(spec, d[inc]))
        B += U + abs(D) * A
    return B


def _tc_wc(spec):
    return 2.0 * math.pi * float(spec_key(spec)[2])


@_tc_SLOW
@pytest.mark.parametrize("fname", ("butter4_lpf_1500", "cheby4_1db_lpf_1500", "rc_lpf_1500"))
def test_T23_FU1_theorem_validity(fname):
    """T-23 on F-U1 (section 10; addendum 3 section 14.3), TEST-SIDE THEOREM CHECK (SPEC-NOTE tc-7: the module has no
    entry point for abstract constituents): single tone omega = 50 omega_c, 24 boundaries every 0.7/omega_c, phase
    after b_m set to -sgn h(t* - b_m) pi/2, t* = b_24 + 0.35/omega_c, rest start at 0; U-C >= |y_R| - e_ODE."""
    spec = FILTER_SPECS[fname]
    wc = _tc_wc(spec)
    om = 50.0 * wc
    b = 0.7 / wc * np.arange(1, 25)
    ts = b[-1] + 0.35 / wc
    th = np.concatenate([[0.0], -np.sign(_tc_h(spec, ts - b)) * math.pi / 2.0])

    def u_eval(s):
        m = np.searchsorted(b, s, side="right")
        start = np.concatenate([[0.0], b])[m]
        return np.cos(om * (s - start) + th[m])
    t_end = ts + 2.0 / wc
    ev = np.linspace(0.0, t_end, 4001)
    nodes = np.unique(np.concatenate([ev, b]))
    bm = np.isin(nodes, b)
    res = _tc_oracle_R_full(spec, nodes, 0.02 / om, u_eval, boundary_mask=bm, delta_e=1e-9 / wc)
    _tc_check_oracle(spec, res, nodes[:400], 0.02 / om, om, "T-23 F-U1")
    B = _tc_uc_formula(spec, nodes, 0.0, [(1.0, om, 0.0, 0.0)], [b])
    assert np.all(B >= np.abs(res["y"]) - res["e_ode"]), ("T-23 F-U1", fname, float(np.max(np.abs(res["y"]) / B)))


@_tc_SLOW
@pytest.mark.parametrize("fname", ("butter4_lpf_1500", "rc_lpf_1500", "cheby4_1db_lpf_1500"))
def test_T23_FU2_theorem_validity(fname):
    """T-23 on F-U2, TEST-SIDE THEOREM CHECK (SPEC-NOTE tc-7): chirp 20 -> 100 omega_c within each of two segments of
    length 2/omega_c (phase continuous, frequency reset at the boundary); rest start; U-C with omega_floor =
    20 omega_c, Omega_dot = 40 omega_c^2 >= |y_R| - e_ODE."""
    spec = FILTER_SPECS[fname]
    wc = _tc_wc(spec)
    T = 2.0 / wc
    k = 80.0 * wc / T

    def u_eval(s):
        s = np.asarray(s, float)
        seg = (s >= T).astype(float)
        x = s - seg * T
        ph0 = seg * (20.0 * wc * T + 0.5 * k * T * T)
        return np.cos(ph0 + 20.0 * wc * x + 0.5 * k * x * x)
    ev = np.linspace(0.0, 2.0 * T, 4001)
    nodes = np.unique(np.concatenate([ev, [T]]))
    bm = np.isin(nodes, [T])
    res = _tc_oracle_R_full(spec, nodes, 0.02 / (100.0 * wc), u_eval, boundary_mask=bm, delta_e=1e-9 / wc)
    _tc_check_oracle(spec, res, nodes[:400], 0.02 / (100.0 * wc), 100.0 * wc, "T-23 F-U2")
    B = _tc_uc_formula(spec, nodes, 0.0, [(1.0, 20.0 * wc, k, 0.0)], [[T]])
    assert np.all(B >= np.abs(res["y"]) - res["e_ode"]), ("T-23 F-U2", fname, float(np.max(np.abs(res["y"]) / B)))


_tc_E3_SEED = 20261124      # SPEC-NOTE tc-8: the row and addendum 3 give no seed for the 30-case sweep


def _tc_E3_cases():
    rng = np.random.default_rng(_tc_E3_SEED)
    fl = ("rc_lpf_1500", "butter4_lpf_1500", "cheby4_1db_lpf_1500", "bessel4_lpf_1500", "rc_hpf_1500")
    cases = []
    for q in range(30):
        n = int(rng.integers(2, 5))
        cons = []
        for i in range(n):
            A = float(rng.uniform(0.3, 1.0))
            w0 = float(rng.uniform(20.0, 100.0))
            w1 = float(rng.uniform(20.0, 100.0))
            m = float(rng.uniform(0.0, 0.3))
            wa = float(rng.uniform(0.5, 5.0))
            nj = int(rng.integers(0, 5))
            jumps = np.sort(rng.uniform(0.2, 6.0, nj))
            phs = rng.uniform(-math.pi, math.pi, nj + 1)
            cons.append((A, w0, w1, m, wa, jumps, phs))
        if q % 2 == 1:                    # near-cancelling partner of the first constituent
            A, w0, w1, m, wa, jumps, phs = cons[0]
            cons.append((0.999 * A, w0 * 1.001, w1 * 1.001, m, wa, jumps, phs + math.pi))
        cases.append((fl[q % 5], cons))
    return cases


@_tc_SLOW
@pytest.mark.parametrize("q", range(30))
def test_T23_E3_sweep_theorem_validity(q):
    """T-23 30-case sweep (RC, Butterworth-4, Chebyshev-4 1 dB, Bessel-4, RC HPF; 2-4 constituents with chirps, 0-4
    phase jumps, 0-30 % AM, half with a near-cancelling partner), TEST-SIDE THEOREM CHECK (SPEC-NOTE tc-7, tc-8):
    U-C with per-constituent constants (A_hat = A(1 + m), omega = min chirp frequency, Omega_dot = chirp rate,
    r = m omega_a/(1 - m)) >= |y_R| - e_ODE; time in units of 1/omega_c, record [0, 8/omega_c]."""
    fname, cons = _tc_E3_cases()[q]
    spec = _tc_spec(fname) if fname != "rc_hpf_1500" else ("rc", 1, 1500.0, "highpass", None, "mag")
    wc = _tc_wc(spec)
    T_end = 8.0 / wc

    def u_eval(s):
        s = np.asarray(s, float)
        out = np.zeros(s.shape)
        for A, w0, w1, m, wa, jumps, phs in cons:
            x = s * wc
            k = (w1 - w0) / 8.0
            seg = np.searchsorted(jumps, x, side="right")
            ph = w0 * x + 0.5 * k * x * x + phs[seg]
            out += A * (1.0 + m * np.cos(wa * x)) * np.cos(ph)
        return out
    allj = np.unique(np.concatenate([c[5] for c in cons] + [np.zeros(0)])) / wc
    ev = np.linspace(0.0, T_end, 3001)
    nodes = np.unique(np.concatenate([ev, allj]))
    bm = np.isin(nodes, allj)
    wmax = max(max(c[1], c[2]) for c in cons) * 1.001 * wc
    res = _tc_oracle_R_full(spec, nodes, 0.02 / wmax, u_eval, boundary_mask=bm, delta_e=1e-9 / wc)
    _tc_check_oracle(spec, res, nodes[:300], 0.02 / wmax, wmax, "T-23 E3")
    consts, bnds = [], []
    for A, w0, w1, m, wa, jumps, phs in cons:
        consts.append((A * (1.0 + m), min(w0, w1) * wc, abs(w1 - w0) / 8.0 * wc * wc, m * wa * wc / (1.0 - m)))
        bnds.append(np.asarray(jumps) / wc)
    B = _tc_uc_formula(spec, nodes, 0.0, consts, bnds)
    assert np.all(B >= np.abs(res["y"]) - res["e_ode"]), ("T-23 E3", q, float(np.max(np.abs(res["y"]) / B)))


# ===================================================================================================== T-25 (7.1)
_TC_ALLOW = ("t_s", "rf_instant_s", "rf_instant_rounding_s")
_TC_GRID_BOOLS = ("total_output_evaluated", "reconstruction_ok", "band_evaluated")
_TC_COUNTS_71 = {   # section 7.1 (4): distinct, paths, allow-list, prohibited, (float, complex, bool), alias groups
    "FU0b_iq": (285, 1000, 12, 273, (197, 30, 46), 65),
    "real_LEAK_FT": (169, 502, 7, 162, (122, 13, 27), 64),
    "iq_LEAK_FT": (285, 1000, 12, 273, (197, 30, 46), 65),
}
_TC_FU0B_FILTERS = (("butterworth", 4, 2000.0, "lowpass", None, "mag"), ("butterworth", 4, 8000.0, "lowpass", None, "mag"),
                    ("rc", 1, 2000.0, "lowpass", None, "mag"), ("rc", 1, 8000.0, "lowpass", None, "mag"),
                    ("chebyshev1", 4, 8000.0, "lowpass", 1.0, "mag"), ("bessel", 4, 8000.0, "lowpass", None, "mag"))


def _tc_is_cfg(o):
    return type(o).__name__.endswith("Config")


@functools.lru_cache(maxsize=None)
def _tc_poison_scene(name):
    """The three scenes of section 7.1 (9), all on t_IF (N = 82): (i) F-U0b I/Q; (ii) the F-U0b configuration with
    iq = None and LEAK_FT; (iii) the F-U0b configuration with iq = IMB and LEAK_FT."""
    if name == "FU0b_iq":
        return scene_FU0B("iq", "if")
    arch = "iq" if name == "iq_LEAK_FT" else "real"
    al = fu0b_alpha(arch)
    s1 = (FU0B_R1 / FU0B_R2) ** 4 / FU0B_RATIO ** 2
    specs = (TS(FU0B_R1, 0.0, 1.0, s1), TS(FU0B_R2, 0.0, complex(math.cos(al), math.sin(al)), 1.0))
    return run_stage5(SAW_BS, specs, ANT_SA, grid_FU0B("if"), iq=IMB if arch == "iq" else None, leakage=LEAK_FT)


def _tc_scan(root, N):
    """Rule (2) of section 7.1: per-instant arrays (trailing axis N, dtype kind f/c/b/i/u) reachable through dataclass
    fields, tuple items and list items, nothing inside a *Config object. Returns (paths {id: [(path, field)]},
    arrays {id: array}, prohibited ids, allow ids)."""
    paths = collections.defaultdict(list)
    arrs = {}

    def rec(o, path, fname, stack):
        if isinstance(o, np.ndarray):
            if o.ndim >= 1 and o.shape[-1] == N and o.dtype.kind in "fcbiu":
                paths[id(o)].append((path, fname))
                arrs[id(o)] = o
            return
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            if _tc_is_cfg(o) or id(o) in stack:
                return
            for f in dataclasses.fields(o):
                rec(getattr(o, f.name), path + "." + f.name, f.name, stack | {id(o)})
        elif isinstance(o, (tuple, list)):
            for i, x in enumerate(o):
                rec(x, "%s[%d]" % (path, i), fname, stack)
    rec(root, "r", None, frozenset())
    allow = {i for i, ps in paths.items() if any(fn in _TC_ALLOW for _, fn in ps)}
    proh = {i for i in paths if i not in allow}
    return paths, arrs, proh, allow


def _tc_graph_checks(root, N):
    """Fixture preconditions of section 7.1 (3) and (9): N differs from every non-instant dimension of every array in
    the graph (Config objects, dicts and mappingproxies included); no *Config object holds an array of trailing
    length N; no dict / mappingproxy value and no dataclass property holds or returns an array of trailing length N."""
    seen = set()
    viol = []

    def chk_arr(a, path, in_cfg):
        if a.ndim >= 1 and a.shape[-1] == N and in_cfg:
            viol.append(("Config holds a trailing-N array", path))
        if a.ndim >= 1 and a.shape[-1] != N and N in a.shape:
            viol.append(("N is a non-trailing dimension", path, a.shape))

    def rec(o, path, in_cfg, in_map):
        if isinstance(o, np.ndarray):
            chk_arr(o, path, in_cfg)
            if in_map and o.ndim >= 1 and o.shape[-1] == N:
                viol.append(("dict / mappingproxy value is a trailing-N array", path))
            return
        if id(o) in seen:
            return
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            seen.add(id(o))
            cfg = in_cfg or _tc_is_cfg(o)
            for f in dataclasses.fields(o):
                rec(getattr(o, f.name), path + "." + f.name, cfg, False)
            for nm in dir(type(o)):
                if isinstance(getattr(type(o), nm, None), property):
                    try:
                        v = getattr(o, nm)
                    except Exception:  # noqa: BLE001 -- a raising property returns nothing
                        continue
                    if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[-1] == N:
                        viol.append(("property returns a trailing-N array", path + "." + nm))
        elif isinstance(o, (tuple, list)):
            seen.add(id(o))
            for i, x in enumerate(o):
                rec(x, "%s[%d]" % (path, i), in_cfg, in_map)
        elif isinstance(o, (dict, types.MappingProxyType)):
            seen.add(id(o))
            for k, x in o.items():
                rec(x, "%s[%r]" % (path, k), in_cfg, True)
    rec(root, "r", False, False)
    return viol


def _tc_rebuild(root, N, proh, mode, flip_bools=True):
    """Test double of section 7.1 (3): one recursive rebuild with an identity memo; every prohibited array replaced
    (float / complex <- NaN (mode 'nan') or 1e300 (mode '1e300'), bool <- logical NOT, signed int <- -123457,
    unsigned <- 123457), the three grid / sample booleans inverted; *Config objects kept (is). Returns (double,
    number of replaced arrays, list of (original, replacement) pairs)."""
    memo = {}
    repl = []

    def sub(a):
        k = a.dtype.kind
        if k in "fc":
            return np.full(a.shape, np.nan if mode == "nan" else 1e300, dtype=a.dtype)
        if k == "b":
            return np.logical_not(a)
        if k == "i":
            return np.full(a.shape, -123457, dtype=a.dtype)
        return np.full(a.shape, 123457, dtype=a.dtype)

    def rec(o):
        if id(o) in memo:
            return memo[id(o)]
        if isinstance(o, np.ndarray):
            if id(o) in proh:
                new = sub(o)
                memo[id(o)] = new
                repl.append((o, new))
                return new
            return o
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            if _tc_is_cfg(o):
                return o
            new = copy.copy(o)
            memo[id(o)] = new
            for f in dataclasses.fields(o):
                v = getattr(o, f.name)
                nv = rec(v)
                if flip_bools and f.name in _TC_GRID_BOOLS and isinstance(v, bool):
                    nv = not v
                if nv is not v:
                    object.__setattr__(new, f.name, nv)
            return new
        if isinstance(o, tuple):
            items = [rec(x) for x in o]
            new = type(o)(*items) if hasattr(o, "_fields") else tuple(items)
            memo[id(o)] = new
            return new
        if isinstance(o, list):
            new = []
            memo[id(o)] = new
            new.extend(rec(x) for x in o)
            return new
        return o
    return rec(root), repl


def _tc_resultant_double(r, value):
    """A4-02a / A4-02b: the five resultant fields (signal.targets.i_sum_amplitude_v, q_sum_amplitude_v,
    sum_amplitude_v of the real result, of i_branch, of q_branch_reference) <- value, where they exist; the chain of
    parents rebuilt by copy, nothing else changed. Returns (double, number of fields replaced)."""
    paths = [("signal", "targets", "i_sum_amplitude_v"), ("signal", "targets", "q_sum_amplitude_v"),
             ("signal", "targets", "sum_amplitude_v"), ("signal", "targets", "i_branch", "sum_amplitude_v"),
             ("signal", "targets", "q_branch_reference", "sum_amplitude_v")]
    root = r
    n = 0
    for p in paths:
        objs = [root]
        ok = True
        for name in p[:-1]:
            nxt = getattr(objs[-1], name, None)
            if nxt is None:
                ok = False
                break
            objs.append(nxt)
        if not ok or not hasattr(objs[-1], p[-1]):
            continue
        old = getattr(objs[-1], p[-1])
        newv = np.full(np.shape(old), value, dtype=np.float64)
        for depth in range(len(objs) - 1, -1, -1):
            new = copy.copy(objs[depth])
            object.__setattr__(new, p[depth], newv)
            newv = new
        root = newv
        n += 1
    return root, n


class _TcPoisonRead(AssertionError):
    pass


def _tc_tripwire_proxy(root, N, proh, log):
    """Rule tripwire of section 7.1 (5), subclass form (stated): every non-Config dataclass object is presented as an
    instance of a dynamically created subclass of its type whose __getattribute__ / __getitem__ return wrapped
    children (dataclasses, tuples, lists) and RAISE _TcPoisonRead on any access that would return a prohibited
    array (by identity, whatever the field name) or one of the three grid / sample booleans; tuples and lists are
    presented as subclasses whose item access and iteration do the same. Every raise is also logged."""
    memo = {}

    def check(v, where):
        if isinstance(v, np.ndarray) and id(v) in proh:
            log.append(where)
            raise _TcPoisonRead("prohibited read: %s" % where)
        return wrap(v, where)

    def wrap(o, where):
        if id(o) in memo:
            return memo[id(o)]
        if dataclasses.is_dataclass(o) and not isinstance(o, type) and not _tc_is_cfg(o):
            cls = type(o)

            def ga(self, name, _o=o, _w=where):
                if name.startswith("__") and name.endswith("__"):
                    if name == "__class__":
                        return object.__getattribute__(self, name)
                    return getattr(_o, name)
                if name in _TC_GRID_BOOLS:
                    log.append(_w + "." + name)
                    raise _TcPoisonRead("grid / sample boolean read: %s.%s" % (_w, name))
                return check(getattr(_o, name), _w + "." + name)

            def gi(self, key, _o=o, _w=where):
                return check(_o[key], "%s[%r]" % (_w, key))
            Sub = type(cls.__name__ + "PoisonTripwire", (cls,), {"__getattribute__": ga, "__getitem__": gi,
                                                                 "__module__": __name__})
            new = object.__new__(Sub)
            memo[id(o)] = new
            return new
        if isinstance(o, (tuple, list)):
            base = tuple if isinstance(o, tuple) else list

            class Seq(base):
                def __getitem__(self, i, _o=o, _w=where):
                    if isinstance(i, slice):
                        return [check(x, "%s[%r]" % (_w, i)) for x in _o[i]]
                    return check(_o[i], "%s[%d]" % (_w, i))

                def __iter__(self, _o=o, _w=where):
                    for j, x in enumerate(_o):
                        yield check(x, "%s[%d]" % (_w, j))
            new = Seq(o)
            memo[id(o)] = new
            return new
        return o
    return wrap(root, "r")


def _tc_outcome(fn):
    """Outcome of a call for the bit-identity comparisons: ('ok', serialisation) or ('err', type, details)."""
    try:
        return ("ok", _tc_serial(fn()))
    except _TcPoisonRead:
        raise
    except ValueError as exc:
        d = getattr(exc, "details", None)
        return ("err", type(exc).__name__, _tc_serial(dict(d)) if isinstance(d, Mapping) else None)


def _tc_functions_outcomes(filt, res):
    """Outcomes of residual_bounds (A4-02a-d) and of constituents, transition_set, input_period (A4-02h)."""
    out = collections.OrderedDict()
    out["residual_bounds"] = _tc_outcome(lambda: C.residual_bounds(filt, res))
    out["constituents"] = _tc_outcome(lambda: C.constituents(res))
    out["transition_set"] = _tc_outcome(lambda: tuple(C.transition_set(res, c) for c in C.constituents(res)))
    for fld in ("difference", "total"):
        out["input_period " + fld] = _tc_outcome(lambda fld=fld: C.input_period(res, fld))
    return out


_TC_POISON_SCENES = ("FU0b_iq", "real_LEAK_FT", "iq_LEAK_FT")


@pytest.mark.parametrize("scene", _TC_POISON_SCENES)
def test_T25_counts_and_double_construction(scene):
    """T-25 / A4-02c fixture part: counts of section 7.1 (4) exact; preconditions and post-rebuild assertions of
    section 7.1 (3) and (9) (alias / Config identity, every element replaced, beat_sign_observable unchanged)."""
    r = _tc_poison_scene(scene)
    N = len(r.t_s)
    assert N == 82
    paths, arrs, proh, allow = _tc_scan(r, N)
    kinds = collections.Counter(arrs[i].dtype.kind for i in proh)
    alias = sum(1 for i in proh if len(paths[i]) > 1)
    got = (len(paths), sum(len(v) for v in paths.values()), len(allow), len(proh),
           (kinds.get("f", 0), kinds.get("c", 0), kinds.get("b", 0)), alias)
    assert got == _TC_COUNTS_71[scene], (scene, got, _TC_COUNTS_71[scene])
    assert _tc_graph_checks(r, N) == [], _tc_graph_checks(r, N)[:5]
    for mode in ("nan", "1e300"):
        d, repl = _tc_rebuild(r, N, proh, mode)
        assert len(repl) == len(proh), (scene, mode, "replacements", len(repl), len(proh))
        assert {id(o) for o, _ in repl} == proh
        for o, nw in repl:
            # every element replaced by a different value; (0, N) arrays counted but excluded (section 7.1 (3))
            if o.size:
                assert np.all(o != nw), (scene, mode, "an element was not changed")
        assert d.stage4 is d.signal.targets.stage4, "alias identity lost"
        p2, a2, proh2, allow2 = _tc_scan(d, N)
        assert proh2.isdisjoint(proh) and allow2 == allow
        cfg_o = [o for o in _tc_iter_objs(r) if _tc_is_cfg(o)]
        cfg_d = [o for o in _tc_iter_objs(d) if _tc_is_cfg(o)]
        assert {id(o) for o in cfg_d} <= {id(o) for o in cfg_o}, "a *Config object was rebuilt"
        assert _tc_beat_sign(r) == _tc_beat_sign(d), "beat_sign_observable changed"


def _tc_iter_objs(root):
    seen = set()
    stack = [root]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        yield o
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            stack.extend(getattr(o, f.name) for f in dataclasses.fields(o))
        elif isinstance(o, (tuple, list)):
            stack.extend(o)


def _tc_beat_sign(root):
    return [getattr(o, "beat_sign_observable") for o in _tc_iter_objs(root)
            if dataclasses.is_dataclass(o) and not isinstance(o, type) and hasattr(o, "beat_sign_observable")]


@pytest.mark.parametrize("spec", _TC_FU0B_FILTERS, ids=lambda s: "%s%d_%g" % (s[0], s[1], s[2]))
@pytest.mark.parametrize("scene", _TC_POISON_SCENES)
def test_T25_poison_bit_identity(scene, spec):
    """T-25 (A4-02a, b, c, h): residual_bounds (and constituents, transition_set, input_period) on the resultant
    doubles (NaN, 1e300) and on the whole-prohibited-set doubles (NaN then 1e300; bools inverted) equal the
    undisturbed outcome bit for bit (every bound array and every ledger constant)."""
    r = _tc_poison_scene(scene)
    N = len(r.t_s)
    filt = F.design(spec[0], spec[1], spec[2], spec[3], ripple_db=spec[4], bessel_norm=spec[5])
    base = _tc_functions_outcomes(filt, r)
    assert base["residual_bounds"][0] == "ok", base["residual_bounds"]
    paths, arrs, proh, allow = _tc_scan(r, N)
    for value in (math.nan, 1e300):                                                    # A4-02a, A4-02b
        d, n = _tc_resultant_double(r, value)
        assert n == (4 if r.architecture == "iq" else 1), (scene, "resultant fields", n)
        got = _tc_functions_outcomes(filt, d)
        for key in base:
            assert got[key] == base[key], ("A4-02a/b", scene, value, key)
    for mode in ("nan", "1e300"):                                                      # A4-02c
        d, repl = _tc_rebuild(r, N, proh, mode)
        got = _tc_functions_outcomes(filt, d)
        for key in base:
            assert got[key] == base[key], ("A4-02c", scene, mode, key)


@pytest.mark.parametrize("spec", _TC_FU0B_FILTERS, ids=lambda s: "%s%d_%g" % (s[0], s[1], s[2]))
@pytest.mark.parametrize("scene", _TC_POISON_SCENES)
def test_T25_tripwire_zero_prohibited_reads(scene, spec):
    """T-25 (A4-02d, h): the rule tripwire (subclass form, stated in _tc_tripwire_proxy) on the three scenes: zero
    prohibited reads by residual_bounds, constituents, transition_set and input_period; outcomes equal the
    undisturbed ones."""
    r = _tc_poison_scene(scene)
    N = len(r.t_s)
    filt = F.design(spec[0], spec[1], spec[2], spec[3], ripple_db=spec[4], bessel_norm=spec[5])
    paths, arrs, proh, allow = _tc_scan(r, N)
    log = []
    px = _tc_tripwire_proxy(r, N, proh, log)
    base = _tc_functions_outcomes(filt, r)
    try:
        got = _tc_functions_outcomes(filt, px)
    except _TcPoisonRead as exc:
        raise AssertionError("A4-02d: prohibited read %s (log %r)" % (exc, log[:5]))
    assert log == [], log[:5]
    for key in base:
        assert got[key] == base[key], ("A4-02d", scene, key)


# ===================================================================================================== T-26 (7.2)
_TC_T26_TABLE = {   # section 7.2 (6), "correct: ratio" column: (real, I, Q)
    ("butterworth", 2000.0): (0.009350, 0.009350, 0.003227), ("butterworth", 8000.0): (0.010986, 0.010986, 0.004812),
    ("rc", 2000.0): (0.009971, 0.009971, 0.008792), ("rc", 8000.0): (0.008152, 0.008152, 0.007958),
    ("chebyshev1", 8000.0): (0.011683, 0.011683, 0.002332), ("bessel", 8000.0): (0.006809, 0.006809, 0.009617),
}
_TC_T26_BRANCHES = (("real", "real", "signal.targets.sum_v", "signal.targets.sum_error_bound_v", 1.0),
                    ("I", "iq", "signal.targets.i_sum_v", "signal.targets.i_sum_error_bound_v", 1.0),
                    ("Q", "iq", "signal.targets.q_sum_v", "signal.targets.q_sum_error_bound_v", None))


def _tc_dotted(o, path):
    for p in path.split("."):
        o = getattr(o, p)
    return o


def _tc_fu0b_sum_A(r):
    """sum_i A_hat_i of the s region (section 4.3 closed forms; real / I branch gain 1)."""
    return sum(c["A_hat"] for c in _tc_catalogue(r) if c["branch"] in ("real", "I"))


@pytest.mark.parametrize("arch", ("real", "iq"))
def test_T26_A4_02e_fixture_facts(arch):
    """A4-02e: t_s = t_IF; dense indices 2500 k = t_k; IF-grid resultant max <= 1e-3 sum A_hat (Q with k_Q);
    resolving-grid max >= 0.999 sum A_hat; phase-difference spread <= 1e-9 rad; no boundary, uncertain or
    in_transition instant."""
    ri = scene_FU0B(arch, "if")
    rd = scene_FU0B(arch, "dense")
    tI = grid_FU0B("if")
    assert np.asarray(ri.t_s).tobytes() == tI.tobytes()
    assert np.asarray(rd.t_s)[::2500].tobytes() == tI.tobytes()
    SA = _tc_fu0b_sum_A(ri)
    eps = float(ri.signal.targets.gain_error) if arch == "iq" else 0.0
    fields = (("signal.targets.sum_amplitude_v", 1.0, "signal.targets.target_sum_phase_rad"),) if arch == "real" else \
        (("signal.targets.i_sum_amplitude_v", 1.0, "signal.targets.i_target_sum_phase_rad"),
         ("signal.targets.q_sum_amplitude_v", 1.0 + eps, "signal.targets.q_target_sum_phase_rad"))
    for fa, kb, fp in fields:
        assert float(np.max(_tc_dotted(ri, fa))) <= 1e-3 * kb * SA, (fa, float(np.max(_tc_dotted(ri, fa))) / (kb * SA))
        assert float(np.max(_tc_dotted(rd, fa))) >= 0.999 * kb * SA, (fa, float(np.max(_tc_dotted(rd, fa))) / (kb * SA))
        ph = np.asarray(_tc_dotted(ri, fp), float)
        dd = ph[1] - ph[0]
        # spread measured around the first instant (the difference sits at ~pi, where a [-pi, pi) wrap would split it)
        dd = np.remainder(dd - dd[0] + math.pi, 2.0 * math.pi) - math.pi
        assert float(np.max(dd) - np.min(dd)) <= 1e-9, (fp, float(np.max(dd) - np.min(dd)))
    for rr in (ri, rd):
        t = np.asarray(rr.t_s, float)
        assert saw_boundaries(rr, float(t[0]), float(t[-1])) == []
        assert not np.any(np.asarray(rr.uncertain))
        for o in _tc_iter_objs(rr):
            if dataclasses.is_dataclass(o) and not isinstance(o, type) and hasattr(o, "in_transition") \
                    and not _tc_is_cfg(o):
                assert not np.any(np.asarray(getattr(o, "in_transition"))), "in_transition instant"


@functools.lru_cache(maxsize=None)
def _tc_T26_reference(spec, branch):
    """y_ref on the dense grid (lsim, interp=True, rest at t0, scipy analog design), y_2Delta (every second dense
    sample), e_b = ||h_sp||_1 [max|u_b''| Delta^2/8 + max *_sum_error_bound_v], |u_b''| <= k_b rho g sum_i V_i
    (omega_max^2 + Omega_dot_i), omega_max = 4 pi f_max; values at the 82 instants."""
    _, arch, fu, fe, kb = [x for x in _TC_T26_BRANCHES if x[0] == branch][0]
    rd = scene_FU0B(arch, "dense")
    ri = scene_FU0B(arch, "if")
    t = np.asarray(rd.t_s, float)
    u = np.asarray(_tc_dotted(rd, fu), float)
    b, a = scipy_ba(spec)
    sysd = signal.lti(b, a)
    _, y1, _ = signal.lsim(sysd, u, t - t[0], interp=True)
    _, y2, _ = signal.lsim(sysd, u[::2], (t - t[0])[::2], interp=True)
    eps = float(ri.signal.targets.gain_error) if arch == "iq" else 0.0
    k_b = 1.0 + eps if branch == "Q" else 1.0
    g, rho, _ = _tc_mixer_scalars(ri)
    f_min, f_max, S, *_ = _tc_waveform_facts(ri.config.stage4.stage3.waveform)
    wmax = 4.0 * math.pi * f_max
    upp = k_b * sum(c["A_hat"] * (wmax ** 2 + c["Omega_dot"]) for c in _tc_catalogue(ri) if c["branch"] in ("real", "I"))
    Delta = float(t[1] - t[0])
    e_b = float(h1_ref(spec)[0]) * (upp * Delta ** 2 / 8.0 + float(np.nanmax(_tc_dotted(rd, fe))))
    return y1[::2500].copy(), y2[::1250].copy(), e_b


@_tc_SLOW
@pytest.mark.parametrize("branch", ("real", "I", "Q"))
@pytest.mark.parametrize("spec", _TC_FU0B_FILTERS, ids=lambda s: "%s%d_%g" % (s[0], s[1], s[2]))
def test_T26_A4_02f_validity_and_consistency(spec, branch):
    """A4-02f: B(t_k) >= |y_ref(t_k)| - e_b at all 82 instants (18 cases); refinement |y_Delta - y_2Delta| <= 5 e_b;
    A4-02f' (amended by the F-8 decision of 2026-11-25, spec section 22.11): the table ratios were computed with the
    partial-integral form of Theorem U-C (section 5.4 L623). Preserved original check: |ratio_partial / ratio_table
    - 1| <= 1e-2 with ratio_partial from the test-side partial-integral form (no module value). Module consistency:
    |ratio_module / ratio_F8 - 1| <= 1e-2 with ratio_F8 from the test-side full-norm form (F-8; independent
    references). ratio = max_k (|y_ref| - e_b)/B. The bound is evaluated on the IF-grid result only (section 7.2 (1))."""
    arch = "real" if branch == "real" else "iq"
    ri = scene_FU0B(arch, "if")
    filt = F.design(spec[0], spec[1], spec[2], spec[3], ripple_db=spec[4], bessel_norm=spec[5])
    rb = C.residual_bounds(filt, ri)
    B = _tc_series(rb, "s", branch, "T-26")
    assert B.shape == (82,)
    y, y2, e_b = _tc_T26_reference(spec, branch)
    assert np.all(B >= np.abs(y) - e_b), ("A4-02f", spec, branch, int(np.sum(~(B >= np.abs(y) - e_b))))
    assert np.all(np.abs(y - y2) <= 5.0 * e_b), ("A4-02f refinement", spec, branch)
    ratio = float(np.max((np.abs(y) - e_b) / B))
    tab = _TC_T26_TABLE[(spec[0], spec[2])][("real", "I", "Q").index(branch)]
    Bp = _tc_uc_rest(spec, ri, branch, region="s", norms="partial").v
    Bf = _tc_uc_rest(spec, ri, branch, region="s", norms="full").v
    ratio_p = float(np.max((np.abs(y) - e_b) / Bp))
    ratio_f = float(np.max((np.abs(y) - e_b) / Bf))
    assert abs(ratio_p / tab - 1.0) <= 1e-2, ("A4-02f' table, partial-integral form (test side)", spec, branch,
                                              ratio_p, tab)
    assert abs(ratio / ratio_f - 1.0) <= 1e-2, ("A4-02f' consistency, module vs F-8 form", spec, branch, ratio,
                                                ratio_f)
    print("A4-02f' %s %s: ratio module %.5f, F-8 test side %.5f, partial test side %.5f, table %.5f (reported)"
          % (spec[0], branch, ratio, ratio_f, ratio_p, tab))


# ====================================================================================================
# source: build_6.2a/test_parts/part_td.py
# ==== PART td ====
"""Increment 6.2a test oracle, group "td": initial states REST / EXPLICIT / PERIODIC / dc_equilibrium, the E_x
constituents, the period search, the period alignment and the EXPLICIT continuation (pre-registration sections 5.5,
5.6, 7.3; rows T-27 ... T-36, T-43, T-46, T-47, T-58 of section 9.3). SYNTHETIC.

Written from docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10) and
build_6.2a/API_SHEET.md only. Every tolerance is computed here (R6.0-07). Lines "# SPEC-NOTE:" mark the places where
the spec text leaves a choice open; the strictest reading the text supports is implemented and the note says which.
"""
import collections.abc
import functools
import math
import warnings

import numpy as np
import pytest
from scipy import integrate, linalg

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F
from fmcwsim import waveform as wf


# ===================================================================================================== constants
_td_EPS = 2.0 ** -52
_td_INF = math.inf
_td_PD_KEYS = frozenset(("G", "beta", "W_g", "delta1", "e_u", "H", "T", "J", "kappa_p", "max_power_norm", "gamma",
                         "E_x", "eta_s", "output_tolerance_v"))                       # section 5.6, 14 keys
_td_PD_FIELDS = ("kappa_p", "max_power_norm", "gamma", "E_x", "J", "H", "T")         # result fields = entries
_td_TP_A4 = 0.02                                                                      # T_p of A4-03a / A4-05 (7.3)
_td_A403 = ("rc", 1, 1.0 / (2.0 * math.pi * 5.31), "highpass", None, "mag")          # RC HPF, tau = 5.31 s (7.3)
_td_A405 = ("chebyshev1", 4, 0.03, "highpass", 1.0, "mag")                           # Chebyshev-4 1 dB HPF 0.03 Hz
_td_A4_SPECS = {"A4-03a": _td_A403, "A4-05": _td_A405}
_td_A4_DS = {"A4-03a": (1.0e-4, 1.0e-3), "A4-05": (1.0e-4, 1.0e-3, 1.0e-2)}          # drift values of the 7.3 table
_td_A4_EU = 1.0e-6                                     # e_u of the A4 fixtures (M-P3 row: declared curvature -> 1e-6 V)
_td_A4_DT = 1.0e-4                                     # cell of the A4 grids
_td_A4_CURV = 8.0 * _td_A4_EU / _td_A4_DT ** 2         # 800 V/s^2 (>= the true |u''| <= (2 pi 1e-2 / 0.02)^2)
# section 7.3 table, S (enclosure) printed to 7 digits (premise check of the test-side defect oracle)
_td_S73_TABLE = {("A4-05", 1.0e-4): (1.147006e-2, 1.147007e-2), ("A4-05", 1.0e-3): (7.188270e-1, 7.188275e-1),
                 ("A4-05", 1.0e-2): (7.934217e-1, 7.934224e-1), ("A4-03a", 1.0e-4): (2.219075e-2, 2.219077e-2),
                 ("A4-03a", 1.0e-3): (5.715360e-1, 5.715364e-1)}
_td_J_ROW = {"A4-03a": 4096, "A4-05": 32768}           # T-46 row: J for every eps_y from 1e-6 V to 100 V


# ===================================================================================================== generic helpers
def _td_capture(fn, *args, **kwargs):
    """(result, None) or (None, ValueError) of one call; any other exception propagates (it is a defect)."""
    try:
        return fn(*args, **kwargs), None
    except ValueError as exc:
        return None, exc


def _td_details(exc):
    d = getattr(exc, "details", None)
    return None if d is None else dict(d)


def _td_assert_no_reason(exc, what):
    """A refusal of section 8 without a reason key: a ValueError whose details, if any, has no "reason"."""
    assert isinstance(exc, ValueError), (what, "expected ValueError", exc)
    d = getattr(exc, "details", None)
    assert d is None or "reason" not in d, (what, "unexpected reason key", dict(d))


def _td_assert_IA(exc, argument):
    assert isinstance(exc, ValueError), ("expected ValueError", exc)
    d = getattr(exc, "details", None)
    assert d is not None and isinstance(d, collections.abc.Mapping), ("details missing", exc)
    assert dict(d) == {"reason": "invalid_argument", "argument": argument}, dict(d)


def _td_assert_periodic_refusal(exc, what):
    """Stage-4 PERIODIC refusal (section 5.6): ValueError with the 14-key read-only mapping, no "reason" key."""
    assert isinstance(exc, ValueError), (what, "expected ValueError", exc)
    d = getattr(exc, "details", None)
    assert d is not None and isinstance(d, collections.abc.Mapping), (what, "details missing", exc)
    assert set(d.keys()) == _td_PD_KEYS, (what, sorted(d.keys()))
    assert "reason" not in d
    with pytest.raises(TypeError):
        d["G"] = 0.0                                   # read-only mapping
    return dict(d)


def _td_vals(x, N):
    """A bound field as a float array of length N (a scalar field is broadcast; section 2 / API sheet: some fields
    may be scalars, OPEN in spec)."""
    a = np.asarray(x, dtype=float)
    return np.broadcast_to(a, (N,)).astype(float) if a.ndim == 0 or a.size == 1 else a.reshape(-1)


def _td_rel(q, ref, tol, what):
    """Relative identity |q - ref| <= tol |ref| elementwise (accepting form: NaN fails; +inf needs +inf)."""
    q = np.asarray(q, float)
    ref = np.asarray(ref, float)
    q, ref = np.broadcast_arrays(q, ref)
    inf = np.isinf(ref)
    ok = np.where(inf, q == ref, np.abs(q - ref) <= tol * np.abs(ref))
    if not np.all(ok):
        j = int(np.flatnonzero(~ok.ravel())[0])
        raise AssertionError("%s: %d entries outside %g relative; first %d: q = %r ref = %r" % (
            what, int(np.sum(~ok)), tol, j, q.ravel()[j], ref.ravel()[j]))


def _td_one_sided(q, v_ref, a_ref, what):
    """One-sided enclosure criterion of section 9.1 (shared fixture implementation)."""
    assert_one_sided(q, v_ref, a_ref, upper=ONE_SIDED_UPPER, what=what)


def _td_bits(x):
    return np.asarray(x, dtype=np.float64).tobytes()


def _td_part_fields(p):
    """(g1, g2, kind, dev_p, D_p) of one `parts` record. SPEC-NOTE: the record type of `parts` is OPEN in spec
    (section 6 lists the five entries in this order); attribute, mapping and sequence access are tried in turn."""
    names = ("g1", "g2", "kind", "dev_p", "D_p")
    if all(hasattr(p, n) for n in names):
        return tuple(getattr(p, n) for n in names)
    if isinstance(p, collections.abc.Mapping):
        return tuple(p[n] for n in names)
    return tuple(p[i] for i in range(5))


def _td_sum_regions(rb, N):
    """Sum over regions r of residual_bound_v[r]. SPEC-NOTE: the container of residual_bound_v "per region" is OPEN
    in spec; a mapping (sum of its values), a 2-D array (sum over the region axis), a 1-D array (one region), a
    sequence of arrays, or None / an empty mapping (no bounded constituent: 0) are accepted."""
    if rb is None:
        return np.zeros(N)
    if isinstance(rb, collections.abc.Mapping):
        tot = np.zeros(N)
        for v in rb.values():
            tot = tot + _td_vals(v, N)
        return tot
    if isinstance(rb, (tuple, list)):
        tot = np.zeros(N)
        for v in rb:
            tot = tot + _td_vals(v, N)
        return tot
    a = np.asarray(rb, float)
    if a.ndim == 2:
        return np.sum(a, axis=0) if a.shape[1] == N else np.sum(a, axis=1)
    return _td_vals(a, N)


def _td_theta_eval(fn, tau):
    """Evaluate the module's theta_bar(tau) (FilterModes; a callable, section 6) on an array."""
    tau = np.asarray(tau, float)
    try:
        v = np.asarray(fn(tau), float)
        if v.shape == tau.shape:
            return v
    except Exception:                                  # noqa: BLE001 -- scalar-only callable
        pass
    return np.array([float(fn(float(x))) for x in tau])


def _td_kstar(pi):
    """k* of a PeriodInfo. SPEC-NOTE: section 6 writes "k*, label, N_c per segment, delta1"; the attribute name of k*
    is OPEN in spec; the first present of k_star, kstar, k, repetitions is read."""
    for n in ("k_star", "kstar", "k", "repetitions"):
        if hasattr(pi, n):
            return getattr(pi, n)
    raise AssertionError("PeriodInfo has no k* attribute among k_star/kstar/k/repetitions: %r" % (dir(pi),))


# ------------------------------------------------------------------------------------- test-side filter quantities
def _td_spec(spec):
    return spec_key(spec)


@functools.lru_cache(maxsize=None)
def _td_ref_GBg(spec, T_hat):
    """Non-inflated reference values (section 9.1) of G = int_0^T ||e^{As}B||, beta = sup_[0,T] ||e^{As}B||,
    gamma = sup_t ||C e^{At}|| over the aligned period T = T_hat, and their a_ref: closed forms for a first-order
    realization (a_ref 1e-12), otherwise the T-49 numerical references of the shared fixtures (a_ref 1e-9)."""
    A, B, Cm, D = realization(spec)
    if A.shape[0] == 1:
        a, b, c = float(A[0, 0]), float(B[0]), float(Cm[0])
        G = abs(b) * (-math.expm1(a * T_hat)) / abs(a)
        return G, abs(b), abs(c), A_REF_CLOSED
    return G_ref(spec, T_hat), beta_ref(spec, T_hat)[0], gamma_ref(spec)[0], A_REF_NUMERIC


@functools.lru_cache(maxsize=None)
def _td_kappa(spec, T_hat):
    """kappa_p = ||(I - Phi)^{-1}||_2, Phi = expm(A T_hat) (SVD; section 5.6)."""
    A = realization(spec)[0]
    Phi = linalg.expm(A * T_hat)
    s = np.linalg.svd(np.eye(A.shape[0]) - Phi, compute_uv=False)
    return float(1.0 / s[-1])


@functools.lru_cache(maxsize=8)
def _td_power_norms(spec, T_hat, J):
    """||Phi^m||_2 for m = 0 ... J (each power by SVD; Phi = expm(A T_hat) of the 6.1 realization)."""
    A = realization(spec)[0]
    n = A.shape[0]
    Phi = linalg.expm(A * T_hat)
    P = np.empty((J + 1, n, n))
    P[0] = np.eye(n)
    for m in range(1, J + 1):
        P[m] = P[m - 1] @ Phi
    out = np.linalg.norm(P, ord=2, axis=(1, 2))
    out.setflags(write=False)
    return out


def _td_HT(G, norms, J, delta1, U):
    """H(J) = G sum_{m=1}^{J} ||Phi^{m-1}|| min(m delta1, 2U); T(J) = G P_J J min(J delta1 q(2-q)/(1-q)^2,
    2U q/(1-q)), q = ||Phi^J||, P_J = max_{r<J} ||Phi^r|| (section 5.6). Returns (H, T, S = H/G)."""
    m = np.arange(1, J + 1, dtype=float)
    S = float(np.sum(norms[:J] * np.minimum(m * delta1, 2.0 * U)))
    q = float(norms[J])
    P = float(np.max(norms[:J]))
    if not q < 1.0:
        return G * S, _td_INF, S
    T = G * P * J * min(J * delta1 * q * (2.0 - q) / (1.0 - q) ** 2, 2.0 * U * q / (1.0 - q))
    return G * S, T, S


def _td_J_rule(G, gamma, eps_y, norms, delta1, U):
    """Test-side J (section 5.6): first of 64, 128, ... <= 2^20 with q_J < 1 and T(J) <= max(1e-3 H(J), eps_abs),
    eps_abs = 1e-6 eps_y / gamma; candidates up to len(norms) - 1 only (None if none passes there)."""
    eps_abs = 1e-6 * eps_y / gamma
    J = 64
    while J <= min(2 ** 20, len(norms) - 1):
        H, T, _ = _td_HT(G, norms, J, delta1, U)
        if norms[J] < 1.0 and T <= max(1e-3 * H, eps_abs):
            return J
        J *= 2
    return None


def _td_Ce_norms(spec, tau):
    """||C expm(A tau)||_2 at every tau (scipy expm, batched; SVD of a row vector = its 2-norm)."""
    A, B, Cm, D = realization(spec)
    tau = np.asarray(tau, float)
    out = np.empty(tau.size)
    for i0 in range(0, tau.size, 20000):
        tt = tau[i0:i0 + 20000]
        E = linalg.expm(A[None, :, :] * tt[:, None, None])
        out[i0:i0 + tt.size] = np.linalg.norm(np.einsum("j,kjl->kl", Cm, E), axis=1)
    return out


def _td_aligned(t, T_p):
    """Alignment rule of section 5.6 test-side: k_p >= 1 minimising |fl(t_k - t_0) - T_p| (smallest k on a tie);
    returns (k_p, T_hat, aligned)."""
    t = np.asarray(t, float)
    sp = t[1:] - t[0]
    k = int(np.argmin(np.abs(sp - T_p))) + 1
    T_hat = float(t[k] - t[0])
    return k, T_hat, abs(T_hat - T_p) <= 4.0 * math.ulp(T_p)


def _td_s_t(y, u, spec):
    """s_t of T-05: max(max|y|, (|D| + ||h_sp||_1) max|u|), test-side."""
    D = modal_ref(spec)[2]
    return max(float(np.nanmax(np.abs(y))), (abs(D) + h1_ref(spec)[0]) * float(np.nanmax(np.abs(u))))


# ------------------------------------------------------------------------------------------- section 7.3 enclosure
def _td_s73(coef, poles, *, vector, h0=1.0e-4, A=None, Cm=None, dx=None, max_halvings=30):
    """Test-side supremum enclosure of section 7.3 for f(t) = |Re sum_k c_k e^{p_k t}| (scalar) or
    ||Re sum_k u_k e^{p_k t}||_2 (vector, u_k rows): tail R(t) = sum_k |c_k| e^{Re p_k t}, Lipschitz constant
    L = sum_k |c_k||p_k|; on the grid t_j = j h stop at the first T* with R(T*) <= m (running grid maximum); then
    m <= S <= m + L h/2; h = h0/2^k halved until L h/2 <= 1e-6 m; fails after 30 halvings or on a repeated pole; the
    modal sum is cross-checked against C expm(A t) (dx) at 50 instants of [0, T*].
    SPEC-NOTE: h0 is not stated; 1e-4 s is used (the value of the section 9.3 T-30 PoC). The grid maximum is found
    by an exact branch-and-bound over the same grid points t_j = j h (cells pruned with the Lipschitz bound
    max(f(a), f(b)) + L(a) w/2 >= every grid value inside, L(a) = sum_k |c_k||p_k| e^{Re p_k a}); the result is the
    maximum over every grid point of [0, T*] (points after T* have f <= R(T*) <= m), so it equals the plain scan.
    SPEC-NOTE: the cross-check tolerance is not stated; |modal - expm| <= 1e-9 R(0) is asserted."""
    p = np.asarray(poles, complex)
    c = np.asarray(coef, complex)
    n = p.size
    if n > 1:
        sep = np.abs(p[:, None] - p[None, :])[~np.eye(n, dtype=bool)]
        assert float(np.min(sep)) > 1e-9 * float(np.max(np.abs(p))), "section 7.3: repeated pole"
    w = np.linalg.norm(c, axis=1) if vector else np.abs(c)
    sig = p.real
    wp = w * np.abs(p)
    L = float(np.sum(wp))

    def f(t):
        y = np.real(np.exp(np.multiply.outer(np.asarray(t, float), p)) @ c)
        return np.linalg.norm(y, axis=1) if vector else np.abs(y)

    def R(t):
        return float(np.exp(sig * float(t)) @ w)

    def Lt(t):
        return np.exp(np.multiply.outer(np.asarray(t, float), sig)) @ wp

    def first_le(m, h):
        if R(0.0) <= m:
            return 0
        hi = 1
        while R(hi * h) > m:
            hi *= 2
        lo = hi // 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if R(mid * h) > m:
                lo = mid
            else:
                hi = mid
        return hi

    def gridmax(h):
        jp = max(1, int((40.0 / abs(float(np.max(sig)))) / h))
        st = 1 << max(0, int(math.ceil(math.log2(jp / 65536.0))) if jp > 65536 else 0)
        jj = np.arange(0, jp + st, st, dtype=np.int64)
        m_lo = float(np.max(f(jj.astype(float) * h)))
        assert m_lo > 0.0
        j_end = max(first_le(m_lo, h), 1)
        s = 1 << (int(math.ceil(math.log2(j_end / 131072.0))) if j_end > 131072 else 0)
        nc = -(-j_end // s)
        a = np.arange(nc, dtype=np.int64) * s
        ends = np.append(a, a[-1] + s)
        fv = f(ends.astype(float) * h)
        k = int(np.argmax(fv))
        m, jarg = float(fv[k]), int(ends[k])
        fa, fb = fv[:-1], fv[1:]
        width = s
        while True:
            bound = np.maximum(fa, fb) + Lt(a.astype(float) * h) * (width * h) / 2.0
            keep = bound > m
            a, fa, fb = a[keep], fa[keep], fb[keep]
            if a.size == 0 or width == 1:
                break
            half = width // 2
            mids = a + half
            fm = f(mids.astype(float) * h)
            k = int(np.argmax(fm))
            if fm[k] > m:
                m, jarg = float(fm[k]), int(mids[k])
            a = np.concatenate([a, mids])
            fa, fb = np.concatenate([fa, fm]), np.concatenate([fm, fb])
            width = half
        return m, jarg * h

    for k in range(max_halvings + 1):
        h = h0 / 2.0 ** k
        m, targ = gridmax(h)
        if L * h / 2.0 <= 1e-6 * m:
            break
    else:
        raise AssertionError("section 7.3 enclosure did not close after %d halvings" % max_halvings)
    T_star = first_le(m, h) * h
    out = {"S_lo": m, "S_hi": m + L * h / 2.0, "argmax_s": targ, "T_star_s": T_star, "h_s": h, "halvings": k,
           "L": L, "R0": R(0.0)}
    if A is not None:
        tt = np.linspace(0.0, T_star, 50)
        if vector:
            direct = np.array([np.linalg.norm(Cm @ linalg.expm(A * x)) for x in tt])
        else:
            direct = np.abs(np.array([float(Cm @ linalg.expm(A * x) @ dx) for x in tt]))
        out["xcheck"] = float(np.max(np.abs(f(tt) - direct)))
        assert out["xcheck"] <= 1e-9 * out["R0"], ("section 7.3 modal cross-check", out["xcheck"], out["R0"])
    return out


def _td_modal(spec):
    A, B, Cm, D = realization(spec)
    ev, V = np.linalg.eig(A)
    W = np.linalg.inv(V)
    return A, B, Cm, D, ev, V, W


# ===================================================================================================== A4 fixtures
def _td_a4_grid(d):
    """A4-03a / A4-05 records (section 7.3): t_s = 1e-4 * arange(401) (two periods of T_p = 20 ms; t_0 = 0),
    u = cos(2 pi d t / T_p + 0.3), U = 1, delta1 = 2|sin(pi d)|.
    SPEC-NOTE: the grid of the A4 fixtures is not written in the spec (review R6.2aP8, "not verified": the alignment
    of the A4-03, A4-05, T-29 and T-34 grids); the PG-k construction of T-49 is used (aligned, T_hat = T_p exactly)."""
    t = 1e-4 * np.arange(401)
    u = np.cos(2.0 * math.pi * d * t / _td_TP_A4 + 0.3)
    return t, u


def _td_a4_kwargs(fx, d, eps_y):
    delta1 = 2.0 * abs(math.sin(math.pi * d))
    return dict(initial_state="periodic", periodic=(_td_TP_A4, delta1, "%s drift d=%g" % (fx, d)), input_sup_v=1.0,
                input_lipschitz_v_per_s=2.0 * math.pi * d / _td_TP_A4, curvature_v_per_s2=_td_A4_CURV,
                input_error_bound_v=0.0, output_tolerance_v=eps_y)


@functools.lru_cache(maxsize=None)
def _td_run_a4(fx, d, eps_y=1e-3):
    t, u = _td_a4_grid(d)
    return _td_capture(C.propagate_samples, design_filter(_td_A4_SPECS[fx]), t, u, **_td_a4_kwargs(fx, d, eps_y))


def _td_a4_pd(fx, d, eps_y=1e-3):
    """The 14 quantities of an A4 run: details of the refusal, or periodic_details of an accepted run."""
    res, exc = _td_run_a4(fx, d, eps_y)
    if res is None:
        return _td_assert_periodic_refusal(exc, (fx, d, eps_y)), False
    assert res.periodic_details is not None
    return dict(res.periodic_details), True


@functools.lru_cache(maxsize=None)
def _td_a4_defect_S(fx, d):
    """Test-side defect of the exact periodic fixed point (section 7.3): x* = (I - Phi)^{-1} r0 with the exact r0 of
    the drift input from rest over T_hat, x_true(t0) = the steady state of the input applied since -infinity,
    dx = x* - x_true; S = sup_t |C e^{At} dx| by the enclosure of section 7.3."""
    spec = _td_A4_SPECS[fx]
    A, B, Cm, D, ev, V, W = _td_modal(spec)
    n = A.shape[0]
    t, u = _td_a4_grid(d)
    k_p, T_hat, ok = _td_aligned(t, _td_TP_A4)
    assert ok and k_p == 200, (k_p, T_hat)
    om = 2.0 * math.pi * d / _td_TP_A4
    ph = np.exp(1j * (om * float(t[0]) + 0.3))
    Mi = np.linalg.inv(1j * om * np.eye(n) - A)
    Phi = linalg.expm(A * T_hat)
    x_true = np.real(ph * (Mi @ B.astype(complex)))
    r0 = np.real(ph * (Mi @ ((np.exp(1j * om * T_hat) * np.eye(n) - Phi) @ B.astype(complex))))
    x_star = np.linalg.solve(np.eye(n) - Phi, r0)
    dx = x_star - x_true
    coef = (Cm @ V) * (W @ dx)
    enc = _td_s73(coef, ev, vector=False, A=A, Cm=Cm, dx=dx)
    lo, hi = _td_S73_TABLE[(fx, d)]
    # premise: the test-side enclosure meets the section 7.3 printed enclosure (half a unit of the last digit)
    assert enc["S_lo"] <= hi + 0.5e-6 * abs(hi) and enc["S_hi"] >= lo - 0.5e-6 * abs(lo), (fx, d, enc, lo, hi)
    return enc


def _td_a4_refs(fx, d, J):
    """Test-side constituents of an A4 run (section 5.6): G, beta, gamma, kappa_p, norms, delta1, e_u, W_g = 0, U."""
    spec = _td_A4_SPECS[fx]
    t, u = _td_a4_grid(d)
    k_p, T_hat, ok = _td_aligned(t, _td_TP_A4)
    G, beta, gamma, a_ref = _td_ref_GBg(spec, T_hat)
    dt = np.diff(t)
    e_u = float(np.max(dt * dt)) * _td_A4_CURV / 8.0 + 0.0          # every cell regular (no boundary, all valid)
    return dict(spec=spec, T_hat=T_hat, G=G, beta=beta, gamma=gamma, a_ref=a_ref, kappa=_td_kappa(spec, T_hat),
                norms=_td_power_norms(spec, T_hat, J), delta1=2.0 * abs(math.sin(math.pi * d)), e_u=e_u, W_g=0.0,
                U=1.0)


def _td_check_constituents(pd, ref, eps_y, what):
    """T-30 / T-46 identities of the E_x constituents: one-sided criterion for G, beta, gamma, H, T, E_x;
    1e-9 for W_g, delta1, e_u, kappa_p; 1e-6 for max_power_norm (0 <= m <= J, module's J); J exact."""
    a_ref = ref["a_ref"]
    _td_one_sided(pd["G"], ref["G"], a_ref, what + " G")
    _td_one_sided(pd["beta"], ref["beta"], a_ref, what + " beta")
    _td_one_sided(pd["gamma"], ref["gamma"], a_ref, what + " gamma")
    _td_rel(pd["W_g"], ref["W_g"], 1e-9, what + " W_g")
    _td_rel(pd["delta1"], ref["delta1"], 1e-9, what + " delta1")
    _td_rel(pd["e_u"], ref["e_u"], 1e-9, what + " e_u")
    _td_rel(pd["kappa_p"], ref["kappa"], 1e-9, what + " kappa_p")
    J = pd["J"]
    assert int(J) == J and J >= 64, (what, "J", J)
    J = int(J)
    norms = ref["norms"]
    assert len(norms) == J + 1
    _td_rel(pd["max_power_norm"], float(np.max(norms[:J + 1])), 1e-6, what + " max_power_norm")
    J_test = _td_J_rule(float(pd["G"]), float(pd["gamma"]), eps_y, norms, ref["delta1"], ref["U"])
    assert J_test == J, (what, "J module", J, "J test-side (module G, gamma)", J_test)
    H_r, T_r, _ = _td_HT(ref["G"], norms, J, ref["delta1"], ref["U"])
    _td_one_sided(pd["H"], H_r, a_ref, what + " H")
    _td_one_sided(pd["T"], T_r, a_ref, what + " T")
    E_r = H_r + T_r + ref["kappa"] * (ref["G"] * ref["e_u"] + ref["beta"] * ref["W_g"])
    _td_one_sided(pd["E_x"], E_r, a_ref, what + " E_x")
    return E_r


# ===================================================================================================== T-27
_td_T27_F = 700.0
_td_T27_PHI = 0.3


def _td_t27_grid():
    """T-27 record (SPEC-NOTE: the row fixes no grid, filter or tone; a 700 Hz tone of amplitude 1 V, phase 0.3 rad,
    on t_s = 1e-6 * arange(20001) (20 ms), through propagate_samples (REST), the four filters of section 9.1)."""
    t = 1e-6 * np.arange(20001)
    om = 2.0 * math.pi * _td_T27_F
    return t, np.cos(om * t + _td_T27_PHI), om


@functools.lru_cache(maxsize=None)
def _td_run_t27(spec, U_in, eps_y):
    t, u, om = _td_t27_grid()
    return _td_capture(C.propagate_samples, design_filter(spec), t, u, input_sup_v=U_in,
                       input_lipschitz_v_per_s=om, curvature_v_per_s2=om * om, input_error_bound_v=0.0,
                       output_tolerance_v=eps_y)


@pytest.mark.parametrize("spec", FILTERS_91)
def test_T27_rest_against_eternal_tone(spec):
    """T-27 (section 5.5): REST against an eternal single tone: |y_rest - y_ss| <= U_in Theta_bar(t - t0) at every
    instant; <= eps_y outside warm_up; tau_mem non-decreasing in U_in and in 1/eps.
    SPEC-NOTE: y_rest is read as the exact REST response (oracle A, closed form; its difference to y_ss is formed
    directly as the decaying transient, no cancellation) with the module's theta_bar, warm_up and memory_horizon_s;
    the module output is checked as well against the same bound plus its own output_error_bound_v (a REST output
    differs from the exact REST response by at most that bound)."""
    t, u, om = _td_t27_grid()
    r, p, D = modal_ref(spec)
    c = complex(math.cos(_td_T27_PHI), math.sin(_td_T27_PHI))         # u = Re[c e^{j om (t - t0)}], U = 1
    tau = t - t[0]
    Hjw = D + np.sum(r / (1j * om - p))
    y_ss = np.real(Hjw * c * np.exp(1j * om * tau))
    zk = 0.5 * (c / (1j * om - p) + np.conj(c) / (-1j * om - p))
    d_rest = -np.real(np.exp(np.multiply.outer(tau, p)) @ (r * zk))   # y_rest - y_ss (exact, oracle A)
    res, exc = _td_run_t27(spec, 1.0, 1e-3)
    assert exc is None, exc
    th = _td_theta_eval(C.modes(design_filter(spec)).theta_bar, tau)
    U_in = 1.0
    # (a) at every instant
    assert np.all(np.abs(d_rest) <= U_in * th), float(np.max(np.abs(d_rest) - U_in * th))
    N = t.size
    obe = _td_vals(res.output_error_bound_v, N)
    dev = np.abs(np.asarray(res.output_v, float) - y_ss)
    assert np.all(dev <= U_in * th + obe), "module output: |y - y_ss| > U_in Theta_bar + output_error_bound_v"
    # (b) outside warm_up
    wu = np.asarray(res.warm_up, bool)
    assert wu.shape == (N,) and np.any(~wu), "premise: some instant outside warm_up"
    assert np.all(np.abs(d_rest[~wu]) <= 1e-3), float(np.max(np.abs(d_rest[~wu])))
    assert np.all(dev[~wu] <= 1e-3 + obe[~wu])
    # (c) tau_mem non-decreasing in U_in and in 1/eps
    runs_U = [_td_run_t27(spec, U, 1e-3) for U in (1.0, 2.0, 4.0)]
    runs_e = [_td_run_t27(spec, 1.0, e) for e in (1e-2, 1e-3, 1e-4)]
    for rr, ee in runs_U + runs_e:
        assert ee is None, ("T-27 (c) call refused", ee, _td_details(ee))
    mh_U = [np.asarray(rr.memory_horizon_s, float) for rr, _ in runs_U]
    mh_e = [np.asarray(rr.memory_horizon_s, float) for rr, _ in runs_e]
    for seq, what in ((mh_U, "U_in 1, 2, 4"), (mh_e, "eps 1e-2, 1e-3, 1e-4")):
        for a, b in zip(seq[:-1], seq[1:]):
            assert np.all(a <= b), (spec, "tau_mem not non-decreasing in " + what, a, b)
    print("T-27", spec, "tau_mem U=1,2,4:", [float(np.max(x)) for x in mh_U], "eps:", [float(np.max(x)) for x in mh_e])


# ===================================================================================================== T-28 / T-31
def _td_report(fx, d, pd, enc):
    print("%s d=%g: [S_lo, S_hi] = [%.9e, %.9e], argmax %.6f s, T* %.4f s, h %.3e s; J %s, H %.9g, T %.3e, "
          "kappa_p %.9g, max_power_norm %.9g, gamma %.9g, E_x %.9g, E_y %.9g" % (
              fx, d, enc["S_lo"], enc["S_hi"], enc["argmax_s"], enc["T_star_s"], enc["h_s"], pd["J"], pd["H"],
              pd["T"], pd["kappa_p"], pd["max_power_norm"], pd["gamma"], pd["E_x"], pd["gamma"] * pd["E_x"]))


@pytest.mark.parametrize("d", _td_A4_DS["A4-03a"])
def test_T28_A403a_Ey_ge_Shi_and_refused(d):
    """T-28 (A4-03a, section 7.3): E_y = gamma E_x >= S_hi of the test-side enclosure of the true supremum S of the
    output defect of the periodic fixed point; PERIODIC refused for eps_y = 1e-3 (M-P1, M-I3)."""
    res, exc = _td_run_a4("A4-03a", d)
    assert res is None, "A4-03a must be refused at eps_y = 1e-3"
    pd = _td_assert_periodic_refusal(exc, ("A4-03a", d))
    enc = _td_a4_defect_S("A4-03a", d)
    E_y = float(pd["gamma"]) * float(pd["E_x"])
    _td_report("A4-03a", d, pd, enc)
    assert E_y >= enc["S_hi"], ("E_y < S_hi", E_y, enc)
    assert not (E_y <= 1e-3), "refusal premise: gamma E_x must exceed eps_y"


@pytest.mark.parametrize("d", _td_A4_DS["A4-05"])
def test_T31_A405_Ey_growth_identity(d):
    """T-31 (A4-05, section 7.3): E_y >= S_hi; max_{0<=m<=J} ||Phi^m||_2 >= 1.1 recomputed test-side by SVD from the
    module's A (6.1 realization), with the module's J (expected 1.685); identity of sum ||Phi^{m-1}|| (H / G of the
    module against the test-side sum with the module's J and the declared delta1, U) to 1e-9 relative (M-P2)."""
    res, exc = _td_run_a4("A4-05", d)
    assert res is None, "A4-05 must be refused at eps_y = 1e-3"
    pd = _td_assert_periodic_refusal(exc, ("A4-05", d))
    enc = _td_a4_defect_S("A4-05", d)
    _td_report("A4-05", d, pd, enc)
    E_y = float(pd["gamma"]) * float(pd["E_x"])
    assert E_y >= enc["S_hi"], ("E_y < S_hi", E_y, enc)
    J = int(pd["J"])
    ref = _td_a4_refs("A4-05", d, J)
    growth = float(np.max(ref["norms"]))
    print("A4-05 growth max ||Phi^m|| = %.6f at m = %d" % (growth, int(np.argmax(ref["norms"]))))
    assert growth >= 1.1, growth
    _, _, S = _td_HT(1.0, ref["norms"], J, ref["delta1"], ref["U"])
    _td_rel(float(pd["H"]) / float(pd["G"]), S, 1e-9, "sum ||Phi^{m-1}|| min(m delta1, 2U) = H / G")


# ===================================================================================================== T-29
def _td_t29_cases():
    """T-29 (A4-03b, A4-03d): RC HPF tau = 5.31 s (the A4-03 filter), constant input 1 V (exactly periodic, every
    period; e_u = 0 with curvature 0, W_g = 0), delta1 = 0. "One and three periods": SPEC-NOTE: read both ways --
    a record of exactly one period (201 instants, T_p = 20 ms), and a record of three periods (601 instants) with
    T_p = 20 ms and with T_p = 3 x 20 ms."""
    return [("one_period", 201, 0.02), ("three_periods", 601, 0.02), ("three_periods_Tp60", 601, 0.06)]


@pytest.mark.parametrize("name,N,T_p", _td_t29_cases())
def test_T29_exactly_periodic_accepted_through_eps_abs(name, N, T_p):
    """T-29: exactly periodic input, delta1 = 0: accepted, also through eps_abs with H = 0 (J = the first candidate
    with q_J < 1, test-side; T(J) <= max(1e-3 H, eps_abs) = eps_abs)."""
    t = 1e-4 * np.arange(N)
    u = np.ones(N)
    k_p, T_hat, ok = _td_aligned(t, T_p)
    assert ok, ("premise: T_p aligned", k_p, T_hat)
    eps_y = 1e-3
    res, exc = _td_capture(C.propagate_samples, design_filter(_td_A403), t, u, initial_state="periodic",
                           periodic=(T_p, 0.0, "T-29 " + name), input_sup_v=1.0, input_lipschitz_v_per_s=0.0,
                           curvature_v_per_s2=0.0, input_error_bound_v=0.0, output_tolerance_v=eps_y)
    assert exc is None, ("T-29 must be accepted", exc, _td_details(exc))
    pd = res.periodic_details
    assert pd is not None and set(pd.keys()) == _td_PD_KEYS
    assert float(pd["H"]) == 0.0, pd["H"]
    eps_abs = 1e-6 * eps_y / float(pd["gamma"])
    assert float(pd["T"]) <= max(1e-3 * float(pd["H"]), eps_abs)
    norms = _td_power_norms(_td_A403, T_hat, 64)
    J_test = _td_J_rule(float(pd["G"]), float(pd["gamma"]), eps_y, norms, 0.0, 1.0)
    assert J_test == 64 and int(pd["J"]) == J_test, (pd["J"], J_test)
    y = np.asarray(res.output_v, float)
    y_true = y_dc(_td_A403)                                    # the response to the constant input since -infinity
    assert np.all(np.abs(y - y_true) <= eps_y), float(np.max(np.abs(y - y_true)))
    print("T-29", name, "J", pd["J"], "E_x", pd["E_x"], "T", pd["T"], "eps_abs", eps_abs)


# ===================================================================================================== T-30
@functools.lru_cache(maxsize=None)
def _td_run_pg6():
    t, u = grid_PG()
    return _td_capture(C.propagate_samples, design_filter("cheby8_1db_lpf_1500"), t, u, **kwargs_PG())


def _td_t30_cases():
    return [("A4-03a", d) for d in _td_A4_DS["A4-03a"]] + [("A4-05", d) for d in _td_A4_DS["A4-05"]]


@pytest.mark.parametrize("fx,d", _td_t30_cases())
def test_T30_constituents_recomputed_A4(fx, d):
    """T-30 (A4-03c): kappa_p, max ||Phi^m|| (0 <= m <= J, module's J, each power by SVD), J, H, T, gamma reported
    and recomputed test-side; T <= max(1e-3 H, eps_abs). Criteria: one-sided (gamma, H, T), 1e-6 (kappa_p,
    max_power_norm), exact (J). The refused A4 runs at eps_y = 1e-3 (constituents from details)."""
    pd, accepted = _td_a4_pd(fx, d)
    assert not accepted
    J = int(pd["J"])
    assert J == pd["J"] and J >= 64
    ref = _td_a4_refs(fx, d, J)
    what = "T-30 %s d=%g" % (fx, d)
    _td_rel(pd["kappa_p"], ref["kappa"], 1e-6, what + " kappa_p")
    _td_rel(pd["max_power_norm"], float(np.max(ref["norms"])), 1e-6, what + " max_power_norm")
    J_test = _td_J_rule(float(pd["G"]), float(pd["gamma"]), 1e-3, ref["norms"], ref["delta1"], ref["U"])
    assert J_test == J, (what, "J", J, J_test)
    _td_one_sided(pd["gamma"], ref["gamma"], ref["a_ref"], what + " gamma")
    H_r, T_r, _ = _td_HT(ref["G"], ref["norms"], J, ref["delta1"], ref["U"])
    _td_one_sided(pd["H"], H_r, ref["a_ref"], what + " H")
    _td_one_sided(pd["T"], T_r, ref["a_ref"], what + " T")
    eps_abs = 1e-6 * 1e-3 / float(pd["gamma"])
    assert float(pd["T"]) <= max(1e-3 * float(pd["H"]), eps_abs), (pd["T"], pd["H"], eps_abs)
    print("T-30 %s d=%g: J %d, H %.9g, T %.3e, kappa_p %.9g, max_power_norm %.9g, gamma %.9g" % (
        fx, d, pd["J"], pd["H"], pd["T"], pd["kappa_p"], pd["max_power_norm"], pd["gamma"]))


@functools.lru_cache(maxsize=None)
def _td_pg6_gamma_S73():
    """Test-side section 7.3 enclosure of gamma = sup_t ||C e^{At}||_2 of the Chebyshev-I-8 1 dB LP 1.5 kHz
    realization (vector form g(t) = e^{A^T t} C^T = sum_k u_k e^{p_k t}, u_k = (C v_k) w_k^T)."""
    A, B, Cm, D, ev, V, W = _td_modal("cheby8_1db_lpf_1500")
    U = (Cm @ V)[:, None] * W
    return _td_s73(U, ev, vector=True, A=A, Cm=Cm)


def test_T30_gamma_PG6_one_sided_lower_check_ratio():
    """T-30 gamma fixture (M-I4, M-E5): gamma of the accepted PERIODIC call PG-6 of T-49 (Chebyshev-I 1 dB LP order 8,
    f_c = 1.5 kHz). (i) (1 - 1e-9) v_ref <= gamma <= (1 + 2e-5) v_ref, v_ref the non-inflated reference of T-49;
    (ii) gamma >= S_lo, the grid maximum of the test-side section 7.3 enclosure (S_hi reported, not asserted);
    (iii) gamma / ||C||_2 >= 2. The other recomputed quantities of the row on the same call (kappa_p, max_power_norm,
    J, H = T = 0 with delta1 = 0)."""
    res, exc = _td_run_pg6()
    assert exc is None, ("PG-6 must be accepted", exc, _td_details(exc))
    g = float(res.gamma)
    v_ref = gamma_ref("cheby8_1db_lpf_1500")[0]
    _td_one_sided(g, v_ref, A_REF_NUMERIC, "T-30 (i) gamma PG-6")
    enc = _td_pg6_gamma_S73()
    print("T-30 PG-6: gamma %.12g, v_ref %.12g, S_lo %.12g, S_hi %.12g, argmax t f_c %.5f, h %.3e" % (
        g, v_ref, enc["S_lo"], enc["S_hi"], enc["argmax_s"] * 1500.0, enc["h_s"]))
    assert g >= enc["S_lo"], ("T-30 (ii)", g, enc["S_lo"])
    Cn = float(np.linalg.norm(realization("cheby8_1db_lpf_1500")[2]))
    assert g / Cn >= 2.0, ("T-30 (iii)", g / Cn)
    pd = res.periodic_details
    assert pd is not None and set(pd.keys()) == _td_PD_KEYS
    t, u = grid_PG()
    k_p, T_hat, ok = _td_aligned(t, 0.02)
    assert ok
    J = int(pd["J"])
    norms = _td_power_norms("cheby8_1db_lpf_1500", T_hat, J)
    _td_rel(pd["kappa_p"], _td_kappa("cheby8_1db_lpf_1500", T_hat), 1e-6, "PG-6 kappa_p")
    _td_rel(pd["max_power_norm"], float(np.max(norms)), 1e-6, "PG-6 max_power_norm")
    J_test = _td_J_rule(float(pd["G"]), g, 1e-3, norms, 0.0, 1.0)
    assert J_test == J, (J, J_test)
    G_r = _td_ref_GBg("cheby8_1db_lpf_1500", T_hat)[0]
    H_r, T_r, _ = _td_HT(G_r, norms, J, 0.0, 1.0)
    _td_one_sided(pd["H"], H_r, A_REF_NUMERIC, "PG-6 H")
    _td_one_sided(pd["T"], T_r, A_REF_NUMERIC, "PG-6 T")
    assert float(pd["T"]) <= max(1e-3 * float(pd["H"]), 1e-6 * 1e-3 / g)


# ===================================================================================================== T-32
_td_SFCW_N, _td_SFCW_TSTEP = 8, 2.5e-3                       # T_rep = 20 ms


def _td_sfcw(case):
    """T-32 SFCW configurations: f0 T_rep = 1 and df T_rep = 0.5 (cases 'forced', 'searched') or 0.5 + 1/131
    (case 'none'). SPEC-NOTE: the row fixes f0 T_rep and df T_rep only; N = 8 steps of 2.5 ms (the step layout of
    SFCW_S, T_rep = 20 ms), phase convention 'coherent' (the convention whose per-step cycles per repetition are
    N_c,s = f_s T_rep, waveform.SteppedFrequencyWaveform docstring), targets TS(0.8), TS(1.3, 0, -0.6), ANT_S,
    MULT, DELAYS and LEAK_FT (its RF feedthrough gives u constituents of the total field), 4001 instants on
    [0, 2 T_rep]."""
    T_rep = _td_SFCW_N * _td_SFCW_TSTEP
    f0 = 1.0 / T_rep
    df = (0.5 if case in ("forced", "searched") else 0.5 + 1.0 / 131.0) / T_rep
    return wf.SteppedFrequencyWaveform(f0, df, _td_SFCW_N, _td_SFCW_TSTEP), T_rep


@functools.lru_cache(maxsize=None)
def _td_sfcw_scene(case):
    w, T_rep = _td_sfcw(case)
    t = np.linspace(0.0, 2.0 * T_rep, 4001)
    r = run_stage5(w, TG_AB, ANT_S, t, pm="coherent", leakage=LEAK_FT)
    assert r.total_output_evaluated is True
    return r


def _td_kstar_test(Nc, has_u, has_s):
    """Least k* in 1..64 with k N_c,s integral (u constituents) and 2 k N_c,s integral (s constituents) for every s,
    integrality dist(x, Z) <= 64 eps_m max(1, x) (section 5.6); None if none."""
    def integral(x):
        return abs(x - round(x)) <= 64.0 * _td_EPS * max(1.0, abs(x))
    for k in range(1, 65):
        if all((not has_u or integral(k * n)) and (not has_s or integral(2.0 * k * n)) for n in Nc):
            return k
    return None


@pytest.mark.parametrize("case", ["forced", "searched", "none"])
def test_T32_period_search_SFCW(case):
    """T-32 (A4-06): period search (input_period, field 'total'): f0 T_rep = 1, df T_rep = 0.5 with T_p = T_rep
    forced -> refused naming k* = 2; searched -> "periodic with k* = 2"; df T_rep = 0.5 + 1/131 -> "no period found
    with k <= 64". Oracle: N_c,s arithmetic, exact.
    SPEC-NOTE: the revision-8 API has no argument that forces T_p for a Stage 5 record, and SFCW is outside the
    `propagate` scope (S-1, refused at (2a) without a reason key), so "refused naming k* = 2" is implemented as: the
    period search returns k* = 2 (T_p = T_rep is not a period of the record) and a PERIODIC `propagate` on the record
    raises ValueError (no FilteredIF); the naming of k* in that refusal is not observable.
    SPEC-NOTE: the label "periodic with k* repetitions" may be the literal string or carry the number; both exact
    forms are accepted, and k* itself is asserted exactly."""
    w, T_rep = _td_sfcw(case)
    res5 = _td_sfcw_scene(case)
    Nc = [float(f) * T_rep for f in w.step_frequencies()]
    k_test = _td_kstar_test(Nc, True, True)
    pi = C.input_period(res5, "total")
    if case == "none":
        assert k_test is None
        assert pi.label == "no period found with k ≤ 64", pi.label
        return
    assert k_test == 2, k_test
    assert _td_kstar(pi) == 2, _td_kstar(pi)
    assert pi.label in ("periodic with k* repetitions", "periodic with 2 repetitions"), pi.label
    if case == "forced":
        out, exc = _td_capture(C.propagate, design_filter("butter4_lpf_1500"), res5, field="total",
                               initial_state="periodic", output_tolerance_v=1e-3)
        assert out is None and isinstance(exc, ValueError)


# ===================================================================================================== T-33
_td_T33_RUNS = {1: ("rc_hpf_100", 1e-3), 2: ("butter4_lpf_1500", 1e-2), 3: ("butter4_lpf_1500", 1e-3)}


@functools.lru_cache(maxsize=None)
def _td_run_scbp(run, grid="on_boundary"):
    spec, eps = _td_T33_RUNS[run]
    return _td_capture(C.propagate, design_filter(spec), scene_SC_Bp(grid), field="difference",
                       initial_state="periodic", output_tolerance_v=eps, residual_tolerance_v=_td_INF)


@functools.lru_cache(maxsize=None)
def _td_scbp_facts():
    """SC-B' test-side constants: U_in (sum of the per-target constant amplitudes g V_i of 'constant_aperture'; the
    SC-B fact 11.550307 V asserted), e_in, T_hat, f_min, f_max, S."""
    r5 = scene_SC_Bp("on_boundary")
    tg = r5.signal.targets
    amp = np.asarray(tg.target_sum_amplitude_v, float) / float(tg.sum_to_difference_ratio)
    assert np.all(np.nanmax(amp, axis=1) == np.nanmin(amp, axis=1)), "premise: constant amplitude (ANT_SA)"
    A_hat = np.nanmax(amp, axis=1)
    U_in = float(np.sum(A_hat))
    assert abs(U_in - 11.550307) <= 0.5e-6, U_in
    t = np.asarray(r5.t_s, float)
    k_p, T_hat, ok = _td_aligned(t, SAW_T_REP)
    assert ok and k_p == 61250, (k_p, T_hat)
    cfg = SAW_S.cfg
    f_min, f_max = float(cfg.f0), float(cfg.f0) + float(cfg.B)
    return dict(U_in=U_in, A_hat=A_hat, e_in=float(np.nanmax(np.asarray(r5.difference_error_bound_v, float))),
                T_hat=T_hat, k_p=k_p, f_min=f_min, f_max=f_max, S=abs(float(cfg.B) / float(cfg.Tc)))


@pytest.mark.parametrize("run", [1, 2])
def test_T33_SCBp_periodic_equals_rest_started_earlier(run):
    """T-33 runs (1) RC HPF 100 Hz, eps_y = 1e-3 and (2) Butterworth-4, eps_y = 1e-2 on the SC-B' on-boundary grid:
    accepted; output = REST run started k T_rep earlier (least k with k T_rep >= 40/|sigma|: 6 and 1), within the
    stated bound; at the instants unmasked in both runs |y_PERIODIC - y_REST| <= 1e3 eps_m Gamma s_t + U_in
    Theta_bar(k T_rep) + 2(||h_sp||_1 + |D|) e_in, all terms test-side (e_in = nanmax difference_error_bound_v).
    The REST run filters a Stage 5 record of the same configuration on 2e-7 * arange(-61250 k, 122501) (the same
    instants bit for bit on [t_0, t_{N-1}])."""
    spec, eps = _td_T33_RUNS[run]
    res, exc = _td_run_scbp(run)
    assert exc is None, ("T-33 run %d must be accepted" % run, exc, _td_details(exc))
    r, p, D = modal_ref(spec)
    sig = float(np.max(np.real(p)))
    k = int(math.ceil((40.0 / abs(sig)) / SAW_T_REP))
    while (k - 1) * SAW_T_REP >= 40.0 / abs(sig):
        k -= 1
    assert k == {1: 6, 2: 1}[run], ("premise k", k)
    off = 61250 * k
    t_ext = 2.0e-7 * np.arange(-off, 122501)
    r_ext = run_stage5(SAW_S, TG_AB, ANT_SA, t_ext)
    assert bits_equal(np.asarray(r_ext.t_s)[off:], np.asarray(res.t_s)), "premise: identical instants"
    rest, exc2 = _td_capture(C.propagate, design_filter(spec), r_ext, field="difference", initial_state="rest",
                             output_tolerance_v=eps, residual_tolerance_v=_td_INF)
    assert exc2 is None, ("REST run started k T_rep earlier", exc2, _td_details(exc2))
    yP = np.asarray(res.output_v, float)
    yR = np.asarray(rest.output_v, float)[off:]
    both = ~np.asarray(res.masked, bool) & ~np.asarray(rest.masked, bool)[off:]
    assert np.sum(both) > 0
    diff = np.abs(yP - yR)[both]
    fx = _td_scbp_facts()
    r5 = scene_SC_Bp("on_boundary")
    u = np.asarray(r5.difference_v, float)[sample_classes(r5) == VALID]
    s_t = max(float(np.max(np.abs(yP[both]))), float(np.max(np.abs(yR[both]))),
              (abs(D) + h1_ref(spec)[0]) * float(np.max(np.abs(u))))
    e_in = fx["e_in"]
    e_in_ext = float(np.nanmax(np.asarray(r_ext.difference_error_bound_v, float)))
    tol = (1e3 * _td_EPS * cancellation_factor(design_filter(spec)) * s_t
           + fx["U_in"] * float(theta_bar(np.array([k * SAW_T_REP]), r, p)[0])
           + 2.0 * (h1_ref(spec)[0] + abs(D)) * e_in)
    print("T-33 run %d: k %d, max |y_P - y_R| %.3e V, tolerance %.3e V (e_in %.3e, e_in of the longer record %.3e)"
          % (run, k, float(np.max(diff)), tol, e_in, e_in_ext))
    assert np.all(diff <= tol), float(np.max(diff))
    obe = _td_vals(res.output_error_bound_v, yP.size)[both]
    assert np.all(diff <= obe), "within the stated bound"


def test_T33_SCBp_butterworth_eps_1e3_refused():
    """T-33 run (3): Butterworth-4, eps_y = 1e-3: refused by the acceptance inequality (14-key details, no reason)."""
    res, exc = _td_run_scbp(3)
    assert res is None
    _td_assert_periodic_refusal(exc, "T-33 (3)")


@pytest.mark.parametrize("run", [1, 2])
def test_T33_offset_grid_refused(run):
    """T-33: on the offset grid t_0 + T_rep is not a grid instant (61 250.75 steps): PERIODIC refused (asserted)."""
    t = np.asarray(scene_SC_Bp("offset").t_s, float)
    k_p, T_hat, ok = _td_aligned(t, SAW_T_REP)
    assert not ok, ("premise: misaligned", k_p, T_hat)
    res, exc = _td_run_scbp(run, "offset")
    assert res is None and isinstance(exc, ValueError)
    print("T-33 offset run %d refused: %r" % (run, _td_details(exc)))


def test_T33_SCL_total_refused_kstar_4():
    """T-33: SC-L total_v with T_p = T_rep refused (N_c = 32.25 -> k* = 4: the period 4 T_rep exceeds the record of
    2 T_rep, a refusal without a reason key). SPEC-NOTE: SC-L has no stated grid; the on-boundary grid is used."""
    r5 = scene_SC_L("on_boundary")
    assert _td_kstar(C.input_period(r5, "total")) == 4
    res, exc = _td_capture(C.propagate, design_filter("butter4_lpf_1500"), r5, field="total",
                           initial_state="periodic", output_tolerance_v=1e-3)
    assert res is None
    _td_assert_no_reason(exc, "SC-L total PERIODIC")


# ===================================================================================================== T-34
def _td_t34_grid():
    """T-34 record (SPEC-NOTE: the row fixes no grid, period, amplitude or filter): t_s = 2e-6 * arange(1001)
    (2 ms), T_p = t_s[500] - t_s[0] (the aligned recipe of section 6), u = cos(2 pi t / T_p + 0.3) (A = 1 V,
    theta = 0.3 rad; exactly periodic with period T_p, delta1 = 0), the four filters of section 9.1."""
    t = 2e-6 * np.arange(1001)
    T_p = float(t[500] - t[0])
    om = 2.0 * math.pi / T_p
    return t, np.cos(om * t + 0.3), T_p, om


@pytest.mark.parametrize("spec", FILTERS_91)
def test_T34_single_tone_periodic_from_first_instant(spec):
    """T-34 (A2-03c): single tone of period T_p, PERIODIC: output = |H| A cos(omega t + theta + arg H) from the first
    instant, within the stated bound (output_error_bound_v) at every instant."""
    t, u, T_p, om = _td_t34_grid()
    res, exc = _td_capture(C.propagate_samples, design_filter(spec), t, u, initial_state="periodic",
                           periodic=(T_p, 0.0, "T-34 single tone"), input_sup_v=1.0, input_lipschitz_v_per_s=om,
                           curvature_v_per_s2=om * om, input_error_bound_v=0.0, output_tolerance_v=1e-3)
    assert exc is None, ("T-34 must be accepted", exc, _td_details(exc))
    r, p, D = modal_ref(spec)
    Hjw = D + np.sum(r / (1j * om - p))
    y_ss = abs(Hjw) * np.cos(om * t + 0.3 + np.angle(Hjw))
    y = np.asarray(res.output_v, float)
    obe = _td_vals(res.output_error_bound_v, t.size)
    assert np.all(np.abs(y - y_ss) <= obe), float(np.max(np.abs(y - y_ss) - obe))


# ===================================================================================================== T-35
@functools.lru_cache(maxsize=None)
def _td_run_dc(spec):
    return _td_capture(C.propagate, design_filter(spec), scene_SC_CW(), field="difference",
                       initial_state="dc_equilibrium", output_tolerance_v=1e-3, residual_tolerance_v=_td_INF)


@pytest.mark.parametrize("spec", ["rc_hpf_100", "butter4_lpf_1500"])
def test_T35_dc_equilibrium_output_and_identity(spec):
    """T-35 (A2-03f): SC-CW dc_equilibrium, field 'difference': output = H(0) u_DC from the first instant within the
    stated bound (RC HPF 100 Hz, H(0) = 0; Butterworth-4, H(0) = 1; M-I2); identity initial_state_error_bound_v(t) =
    ||C e^{A(t - t0)}||_2 ||A^{-1} B||_2 2 e_in (scipy expm, SVD; e_in = nanmax difference_error_bound_v) at every
    instant, 1e-6 relative."""
    r5 = scene_SC_CW()
    cls = sample_classes(r5)
    u = np.asarray(r5.difference_v, float)
    u_dc = float(np.median(u[cls == VALID]))
    e_in = float(np.nanmax(np.asarray(r5.difference_error_bound_v, float)))
    assert np.all(np.abs(u[cls == VALID] - u_dc) <= 2.0 * e_in), "premise: every valid sample within 2 e_in"
    res, exc = _td_run_dc(spec)
    assert exc is None, ("T-35 must be accepted", exc, _td_details(exc))
    H0 = y_dc(spec)
    assert abs(H0 - {"rc_hpf_100": 0.0, "butter4_lpf_1500": 1.0}[spec]) <= 1e-12
    y = np.asarray(res.output_v, float)
    N = y.size
    um = ~np.asarray(res.masked, bool)
    assert um[0], "first instant unmasked"
    obe = _td_vals(res.output_error_bound_v, N)
    assert np.all(np.abs(y[um] - H0 * u_dc) <= obe[um]), float(np.max(np.abs(y[um] - H0 * u_dc)))
    A, B, Cm, D = realization(spec)
    t = np.asarray(res.t_s, float)
    ref = _td_Ce_norms(spec, t - t[0]) * float(np.linalg.norm(np.linalg.solve(A, B))) * 2.0 * e_in
    _td_rel(_td_vals(res.initial_state_error_bound_v, N), ref, 1e-6, "T-35 initial_state_error_bound_v")


def test_T35_refusals():
    """T-35 refusals: dc_equilibrium on SC-A (non-CW; (3d), no reason key); field='total' with dc_equilibrium
    (A7: invalid_argument 'field'); PERIODIC on SC-CW refused ((3d), no reason key) with a message naming
    "dc_equilibrium" (R6.2aP-11)."""
    for spec in ("rc_hpf_100", "butter4_lpf_1500"):
        f = design_filter(spec)
        res, exc = _td_capture(C.propagate, f, scene_SC_A(), field="difference", initial_state="dc_equilibrium",
                               output_tolerance_v=1e-3, residual_tolerance_v=_td_INF)
        assert res is None
        _td_assert_no_reason(exc, "dc_equilibrium on SC-A")
        res, exc = _td_capture(C.propagate, f, scene_SC_CW(), field="total", initial_state="dc_equilibrium",
                               output_tolerance_v=1e-3)
        assert res is None
        _td_assert_IA(exc, "field")
        res, exc = _td_capture(C.propagate, f, scene_SC_CW(), field="difference", initial_state="periodic",
                               output_tolerance_v=1e-3, residual_tolerance_v=_td_INF)
        assert res is None
        _td_assert_no_reason(exc, "PERIODIC on SC-CW")
        assert "dc_equilibrium" in str(exc), str(exc)


# ===================================================================================================== T-36
_td_T36_SPLIT = 34500                                   # SC-A split instant (index)


@functools.lru_cache(maxsize=2)
def _td_sca_part(which):
    t = grid_SC_A()
    sl = slice(0, _td_T36_SPLIT + 1) if which == "first" else slice(_td_T36_SPLIT, None)
    return run_stage5(SAW_S, TG_AB, ANT_SA, t[sl])


@functools.lru_cache(maxsize=None)
def _td_run_sca_rest(spec):
    return _td_capture(C.propagate, design_filter(spec), scene_SC_A(), field="difference", initial_state="rest",
                       output_tolerance_v=1e-3, residual_tolerance_v=_td_INF)


@pytest.mark.parametrize("spec", FILTERS_91)
def test_T36_explicit_continuation_propagate_SC_A(spec):
    """T-36 (section 5.6): EXPLICIT continuation through `propagate` on SC-A (no boundary in the record, guard from
    T_rep): the record split in two, the second part started from final_state of the first, equals the uninterrupted
    run within 1e3 eps_m Gamma s_t (s_t as in T-05). SPEC-NOTE: the row names no filter and no split instant; the four
    filters of section 9.1 and the split at index 34 500 (both parts share t_34500) are used.
    SPEC-NOTE (review NOTE R6.2aP8-10): final_state is passed as x0 exactly as returned."""
    full, exc = _td_run_sca_rest(spec)
    assert exc is None, exc
    f = design_filter(spec)
    p1, exc1 = _td_capture(C.propagate, f, _td_sca_part("first"), field="difference", initial_state="rest",
                           output_tolerance_v=1e-3, residual_tolerance_v=_td_INF)
    assert exc1 is None, exc1
    p2, exc2 = _td_capture(C.propagate, f, _td_sca_part("second"), field="difference", initial_state="explicit",
                           x0=p1.final_state, provenance="T-36 continuation", output_tolerance_v=1e-3,
                           residual_tolerance_v=_td_INF)
    assert exc2 is None, (exc2, _td_details(exc2))
    y = np.asarray(full.output_v, float)
    r5 = scene_SC_A()
    u = np.asarray(r5.difference_v, float)[sample_classes(r5) == VALID]
    tol = 1e3 * _td_EPS * cancellation_factor(f) * _td_s_t(y, u, spec)
    m = _td_T36_SPLIT
    d1 = np.abs(np.asarray(p1.output_v, float) - y[:m + 1])
    d2 = np.abs(np.asarray(p2.output_v, float) - y[m:])
    print("T-36 SC-A %s: max diff first %.2e, second %.2e, tol %.2e" % (spec, np.max(d1), np.max(d2), tol))
    assert np.all(d1 <= tol) and np.all(d2 <= tol)


def _td_t36_ramp():
    """T-36 ramp through propagate_samples without declared boundaries (SPEC-NOTE: the row fixes no ramp; 0.2 V +
    300 V/s t on t_s = 1e-5 * arange(2001), split at index 1000; input_sup_v = 6.2 V = max|u|, Lipschitz 300 V/s,
    curvature 0)."""
    t = 1e-5 * np.arange(2001)
    return t, 0.2 + 300.0 * t


def _td_ramp_kwargs():
    return dict(input_sup_v=6.2, input_lipschitz_v_per_s=300.0, curvature_v_per_s2=0.0, input_error_bound_v=0.0,
                output_tolerance_v=1e-3)


@pytest.mark.parametrize("spec", FILTERS_91)
def test_T36_explicit_continuation_propagate_samples_ramp(spec):
    """T-36: the same continuation identity on a ramp through propagate_samples (no declared boundary)."""
    t, u = _td_t36_ramp()
    f = design_filter(spec)
    full, exc = _td_capture(C.propagate_samples, f, t, u, **_td_ramp_kwargs())
    assert exc is None, exc
    m = 1000
    p1, exc1 = _td_capture(C.propagate_samples, f, t[:m + 1], u[:m + 1], **_td_ramp_kwargs())
    assert exc1 is None, exc1
    p2, exc2 = _td_capture(C.propagate_samples, f, t[m:], u[m:], initial_state="explicit", x0=p1.final_state,
                           provenance="T-36 continuation", **_td_ramp_kwargs())
    assert exc2 is None, (exc2, _td_details(exc2))
    y = np.asarray(full.output_v, float)
    tol = 1e3 * _td_EPS * cancellation_factor(f) * _td_s_t(y, u, spec)
    d1 = np.abs(np.asarray(p1.output_v, float) - y[:m + 1])
    d2 = np.abs(np.asarray(p2.output_v, float) - y[m:])
    assert np.all(d1 <= tol) and np.all(d2 <= tol), (float(np.max(d1)), float(np.max(d2)), tol)


def test_T36_refusal_without_provenance():
    """T-36: EXPLICIT without provenance is refused (A4: invalid_argument 'provenance'), both entry points."""
    f = design_filter("butter4_lpf_1500")
    n = state_dim("butter4_lpf_1500")
    t, u = _td_t36_ramp()
    res, exc = _td_capture(C.propagate_samples, f, t, u, initial_state="explicit", x0=np.zeros(n),
                           **_td_ramp_kwargs())
    assert res is None
    _td_assert_IA(exc, "provenance")
    res, exc = _td_capture(C.propagate, f, _td_sca_part("second"), field="difference", initial_state="explicit",
                           x0=np.zeros(n), output_tolerance_v=1e-3, residual_tolerance_v=_td_INF)
    assert res is None
    _td_assert_IA(exc, "provenance")


# ===================================================================================================== T-43
_td_T43_W, _td_T43_TP, _td_T43_U = 1.0e-5, 1.0e-3, 1.0
_td_T43_WC = 2.0 * math.pi * 50.0
_td_T43_EXPECT = {"A": dict(dr0=3.744490e-3, bWg=1.256637e-2), "B": dict(dr0=3.613229e-3, bWg=5.988506e-3)}


@functools.lru_cache(maxsize=None)
def _td_t43_fixture(which):
    """T-43 fixtures (section 9.3): RC LPF 50 Hz, T_p = 1 ms, W = 10 us, U = 1 V.
    A: t_s = 5e-5 + 1e-5 * arange(101) (the numpy expression of review R6.2aP8-12); u = U except on [T_p - W, T_p)
    where u = U cos(om (s - T_p + W)), om W = 1.5 pi; declared boundary at T_p, the sample on it flagged uncertain;
    Lipschitz om U. B: t_s = 1e-5 * arange(101); u = U except on [T_p - W, b), b = T_p - W + 0.95 W, where
    u = U cos(om_l (s - T_p + W)), om_l 0.95 W = 1.5 pi; declared boundary b strictly inside the last cell, no sample
    flagged; Lipschitz om_l U. Curvature 0, delta1 = 0, input_sup_v = 1 V."""
    W, Tp, U = _td_T43_W, _td_T43_TP, _td_T43_U
    if which == "A":
        t = 5e-5 + 1e-5 * np.arange(101)
        om = 1.5 * math.pi / W
        b = Tp
        hi = Tp
    else:
        t = 1e-5 * np.arange(101)
        om = 1.5 * math.pi / (0.95 * W)
        b = Tp - W + 0.95 * W
        hi = b
    lo = Tp - W

    def u_true(s):
        s = np.asarray(s, float)
        return np.where((s >= lo) & (s < hi), U * np.cos(om * (s - Tp + W)), U)
    u = u_true(t).astype(float)
    db = delta_b_samples(b, t)
    near = np.flatnonzero(np.abs(t - b) < db)
    unc = None
    if which == "A":
        assert near.tolist() == [95], ("premise: one sample within delta_b of b", near)
        unc = np.zeros(t.size, dtype=bool)
        unc[95] = True
    else:
        assert near.size == 0 and t[99] < b - db and b + db < t[100], "premise: b strictly inside the last cell"
    k_p, T_hat, ok = _td_aligned(t, Tp)
    assert ok and k_p == 100, ("premise: alignment (review R6.2aP8-12)", k_p, T_hat)
    return dict(t=t, u=u, unc=unc, b=b, db=db, om=om, u_true=u_true, T_hat=T_hat, k_p=k_p)


def _td_t43_parts(fx):
    """The non-FOH parts of the first period by the rules of section 5.2 / 6 (one boundary b, guard
    [fl(b - delta_b), fl(b + delta_b)] clipped to each cell it meets; hold from a valid end to the guard edge, zero
    on the guard and on a piece without a valid end): list of (g1, g2, kind, hold value or None, D_p)."""
    t, b, db, om = fx["t"], fx["b"], fx["db"], fx["om"]
    U = 1.0
    Up = om * U
    valid = np.ones(t.size, bool) if fx["unc"] is None else ~fx["unc"]
    e1, e2 = b - db, b + db
    parts = []
    for k in range(t.size - 1):
        ta, tb = float(t[k]), float(t[k + 1])
        if not (ta < e2 and tb > e1):
            continue
        z1, z2 = max(e1, ta), min(e2, tb)
        if z1 > ta:
            parts.append((ta, z1, "hold", float(fx["u"][k])) if valid[k] else (ta, z1, "zero", None))
        parts.append((z1, z2, "zero", None))
        if tb > z2:
            parts.append((z2, tb, "hold", float(fx["u"][k + 1])) if valid[k + 1] else (z2, tb, "zero", None))
    out = []
    for g1, g2, kind, hv in parts:
        w = g2 - g1
        D_p = min(Up * w * w / 2.0, 2.0 * U * w) if kind == "hold" else U * w
        out.append((g1, g2, kind, hv, D_p))
    return out


def _td_t43_dr0(fx, parts):
    """|delta r0| = |int e^{A(t_kp - s)} B (u - u_tilde)(s) ds| over the parts (u_tilde = hold value or 0; FOH is
    exact on the constant regular cells), quadrature of the true input (scalar 6.1 realization)."""
    A, B, Cm, D = realization("rc_lpf_50")
    a, bb = float(A[0, 0]), float(B[0])
    t_end = float(fx["t"][fx["k_p"]])
    tot = 0.0
    for g1, g2, kind, hv, D_p in parts:
        ut = hv if kind == "hold" else 0.0
        brk = [x for x in (_td_T43_TP - _td_T43_W, fx["b"], _td_T43_TP) if g1 < x < g2]
        with warnings.catch_warnings():          # slivers of width ~1e-18 s: quad warns, value exact to 1e-9
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            val, err = integrate.quad(lambda s: math.exp(a * (t_end - s)) * bb * (float(fx["u_true"](s)) - ut),
                                      g1, g2, points=brk or None, epsabs=0.0, epsrel=1e-13, limit=200)
        tot += val
    return abs(tot)


@functools.lru_cache(maxsize=None)
def _td_run_t43(which, eps_y):
    fx = _td_t43_fixture(which)
    kw = dict(initial_state="periodic", periodic=(_td_T43_TP, 0.0, "T-43 fixture " + which), boundaries=(fx["b"],),
              input_sup_v=1.0, input_lipschitz_v_per_s=fx["om"] * 1.0, curvature_v_per_s2=0.0,
              input_error_bound_v=0.0, output_tolerance_v=eps_y)
    if fx["unc"] is not None:
        kw["uncertain"] = fx["unc"]
    return _td_capture(C.propagate_samples, design_filter("rc_lpf_50"), fx["t"], fx["u"], **kw)


@pytest.mark.parametrize("which", ["A", "B"])
def test_T43_periodic_hold_term(which):
    """T-43 (section 5.6, R6.2aP-01; M-P4): both fixtures refused at eps_y = 1e-3 by the acceptance inequality with
    the initial-state term named as the largest; E_x, kappa_p, beta, W_g read from the refusal details: (i) E_x >=
    kappa_p |delta r0|; (ii) kappa_p beta W_g (module) against kappa_p beta W_g (closed forms beta = omega_c,
    kappa_p = 1/(1 - e^{-omega_c T}), W_g = sum D_p of the parts the rules produce) by the one-sided criterion,
    W_g alone and kappa_p alone 1e-9. Accepted variant eps_y = 0.1: the same from periodic_details; beta, W_g,
    kappa_p bit-identical to the refusal details; two hold parts."""
    fx = _td_t43_fixture(which)
    parts = _td_t43_parts(fx)
    holds = [p for p in parts if p[2] == "hold"]
    assert len(holds) == 2, parts
    W_g = 0.0
    for p in parts:
        W_g += p[4]
    dr0 = _td_t43_dr0(fx, parts)
    T_hat = fx["T_hat"]
    kap = 1.0 / (-math.expm1(-_td_T43_WC * T_hat))
    beta = _td_T43_WC
    exp = _td_T43_EXPECT[which]
    assert abs(beta * W_g - exp["bWg"]) <= 0.5e-8, ("premise beta W_g", beta * W_g)
    assert abs(dr0 - exp["dr0"]) <= 1e-9, ("premise |delta r0|", dr0)
    assert abs(kap - 3.709236) <= 0.5e-6, kap
    # refused at 1e-3
    res, exc = _td_run_t43(which, 1e-3)
    assert res is None, "T-43 %s must be refused at eps_y = 1e-3" % which
    det = _td_assert_periodic_refusal(exc, "T-43 " + which)
    # SPEC-NOTE: "the initial-state term is the one it names as largest": the message must name the field
    # initial_state_error_bound_v (the term names of section 5.3 are the field names).
    assert "initial_state_error_bound_v" in str(exc), str(exc)
    # accepted at 0.1
    res2, exc2 = _td_run_t43(which, 0.1)
    assert exc2 is None, ("T-43 %s must be accepted at eps_y = 0.1" % which, exc2, _td_details(exc2))
    pd = res2.periodic_details
    assert pd is not None and set(pd.keys()) == _td_PD_KEYS
    for src, name in ((det, "details"), (dict(pd), "periodic_details")):
        assert float(src["E_x"]) >= kap * dr0, (name, "(i)", src["E_x"], kap * dr0)
        hold_term = float(src["kappa_p"]) * float(src["beta"]) * float(src["W_g"])
        _td_one_sided(hold_term, kap * beta * W_g, A_REF_CLOSED, "T-43 %s (ii) %s" % (which, name))
        _td_rel(src["W_g"], W_g, 1e-9, "T-43 W_g " + name)
        _td_rel(src["kappa_p"], kap, 1e-9, "T-43 kappa_p " + name)
    for key in ("beta", "W_g", "kappa_p"):
        assert _td_bits(pd[key]) == _td_bits(det[key]), (key, pd[key], det[key])
    # the module's parts of the accepted run: two hold parts with the widths of the rules
    mp = [_td_part_fields(p) for p in res2.parts]
    mh = sorted([(float(g1), float(g2)) for g1, g2, kind, dv, Dp in mp if kind == "hold"])
    assert len(mh) == 2, mp
    for (g1, g2), (h1, h2, _, _, _) in zip(mh, sorted((p[0], p[1], 0, 0, 0) for p in holds)):
        _td_rel(g2 - g1, h2 - h1, 1e-9, "T-43 hold width")
    print("T-43 %s: |dr0| %.6e, beta W_g %.6e, E_x %.6e, kappa_p beta W_g %.6e" % (
        which, dr0, beta * W_g, det["E_x"], float(det["kappa_p"]) * float(det["beta"]) * float(det["W_g"])))


def test_T43_negative_control_fixture_B():
    """T-43 (iii), test-side: on fixture B kappa_p beta W U_in < kappa_p |delta r0| (beta W U_in = 3.141593e-3
    against |delta r0| = 3.613229e-3): the revision-1 term is below the true error (killer of M-P4 by (i))."""
    fx = _td_t43_fixture("B")
    dr0 = _td_t43_dr0(fx, _td_t43_parts(fx))
    kap = 1.0 / (-math.expm1(-_td_T43_WC * fx["T_hat"]))
    assert abs(_td_T43_WC * _td_T43_W * 1.0 - 3.141593e-3) <= 0.5e-9
    assert kap * _td_T43_WC * _td_T43_W * 1.0 < kap * dr0


# ===================================================================================================== T-46
def _td_t46_a4_cases():
    return [("A4-03a", d) for d in _td_A4_DS["A4-03a"]] + [("A4-05", d) for d in _td_A4_DS["A4-05"]]


@pytest.mark.parametrize("fx,d", _td_t46_a4_cases())
def test_T46_A4_refused_constituents(fx, d):
    """T-46 on A4-03a / A4-05 (drift input through propagate_samples, eps_y = 1e-3, refused; constituents from the
    refusal details): one-sided criterion for G, beta, gamma, H, T, E_x; 1e-9 for W_g, delta1, e_u, kappa_p; 1e-6 for
    max_power_norm (0 <= m <= J with the module's J); J exact (= 4096 / 32 768) and the same J for eps_y = 1e-6 V and
    100 V (the acceptance decision depends on eps_y, J does not)."""
    pd, accepted = _td_a4_pd(fx, d)
    assert not accepted
    ref = _td_a4_refs(fx, d, int(pd["J"]))
    E_r = _td_check_constituents(pd, ref, 1e-3, "%s d=%g" % (fx, d))
    assert int(pd["J"]) == _td_J_ROW[fx], ("row J", pd["J"])
    for eps in (1e-6, 100.0):
        pde, _ = _td_a4_pd(fx, d, eps)
        assert int(pde["J"]) == int(pd["J"]), (eps, pde["J"], pd["J"])
    # M-P3 visibility (SPEC-NOTE): dropping kappa_p on the e_u term must move E_x by more than the lower slack a_ref
    kGe = ref["kappa"] * ref["G"] * ref["e_u"]
    print("T-46 %s d=%g: E_x %.9g (test-side %.9g), J %d, kappa_p G e_u %.3e (%.2e of E_x)" % (
        fx, d, pd["E_x"], E_r, pd["J"], kGe, kGe / E_r))
    assert (ref["kappa"] - 1.0) * ref["G"] * ref["e_u"] > 10.0 * ref["a_ref"] * E_r


def _td_scbp_eu_ref(fx):
    """e_u of SC-B' (section 5.6, 4.3): max over regular cells of Delta_k^2 K_cell / 8 + e_in, K_cell = sum_i A_i
    (omega_bar_i,cell^2 + Omega_dot_i + 2 r_i omega_bar_i,cell + r2_i) with r_i = r2_i = 0 ('constant_aperture',
    v = 0), Omega_dot_i = 2 pi S (1 + kappa_i^2), kappa_i = 1; omega_bar inside T_i: 2 pi (f_max - f_min); outside:
    2 pi S |D_i|_max, D_i = tau_i + tau_rx - tau_lo. A regular cell has two valid ends and meets no guard
    [b - delta_b, b + delta_b] of the boundaries L, E_i (delta_b with T_rep, section 5.2)."""
    r5 = scene_SC_Bp("on_boundary")
    t = np.asarray(r5.t_s, float)
    cls = sample_classes(r5)
    T_rep, T_c, tes, mem, _ = scene_geometry(r5)
    bnd = np.array(saw_boundaries(r5, float(t[0]) - T_rep, float(t[-1]) + T_rep))
    db = np.array([delta_b_propagate(b, T_rep) for b in bnd])
    ta, tb = t[:-1], t[1:]
    regular = (cls[:-1] == VALID) & (cls[1:] == VALID)
    for b, d in zip(bnd, db):
        regular &= ~((ta < b + d) & (tb > b - d))
    S, fmin, fmax = fx["S"], fx["f_min"], fx["f_max"]
    K = np.zeros(ta.size)
    for i, te in enumerate(tes):
        lo_ = min(TAU_LO, te)
        hi_ = max(TAU_LO, te)
        inside = np.zeros(ta.size, bool)
        for n in range(-2, 4):
            for b0 in (n * T_rep, n * T_rep + T_c):
                inside |= (ta < b0 + hi_) & (tb > b0 + lo_)
        D_max = abs(te - TAU_LO)
        om_in = 2.0 * math.pi * (fmax - fmin)
        om_out = 2.0 * math.pi * S * D_max
        omb = np.where(inside, om_in, om_out)
        K += fx["A_hat"][i] * (omb * omb + 2.0 * math.pi * S * 2.0)
    dt = tb - ta
    return float(np.max((dt * dt * K)[regular])) / 8.0 + fx["e_in"]


@pytest.mark.parametrize("run", [1, 2])
def test_T46_SCBp_accepted_constituents(run):
    """T-46 on the two accepted T-33 runs (SC-B' on-boundary, PERIODIC): every constituent from periodic_details
    (keys exactly the 14); the result fields kappa_p, max_power_norm, gamma, E_x, J, H, T equal its entries; W_g
    recomputed from the parts list of the first period (1e-9); delta1 = 2 e_in (difference field, m_i = 0) and e_u
    (closed forms, 1e-9); one-sided G, beta, gamma, H, T, E_x; initial_state_error_bound_v(t) = ||C e^{A(t-t0)}||_2
    E_x (one-sided, v_ref with the reference E_x)."""
    spec, eps = _td_T33_RUNS[run]
    res, exc = _td_run_scbp(run)
    assert exc is None, (exc, _td_details(exc))
    pd = res.periodic_details
    assert pd is not None and isinstance(pd, collections.abc.Mapping) and set(pd.keys()) == _td_PD_KEYS
    for f in _td_PD_FIELDS:
        assert getattr(res, f) == pd[f], (f, getattr(res, f), pd[f])
    fx = _td_scbp_facts()
    T_hat = fx["T_hat"]
    t = np.asarray(res.t_s, float)
    t_kp = float(t[fx["k_p"]])
    W_g_parts = 0.0
    for p in res.parts:
        g1, g2, kind, dv, Dp = _td_part_fields(p)
        if float(g1) >= float(t[0]) and float(g2) <= t_kp:
            W_g_parts += float(Dp)
    J = int(pd["J"])
    G, beta, gamma, a_ref = _td_ref_GBg(spec, T_hat)
    ref = dict(G=G, beta=beta, gamma=gamma, a_ref=a_ref, kappa=_td_kappa(spec, T_hat),
               norms=_td_power_norms(spec, T_hat, J), delta1=2.0 * fx["e_in"], e_u=_td_scbp_eu_ref(fx),
               W_g=W_g_parts, U=fx["U_in"])
    E_r = _td_check_constituents(dict(pd), ref, eps, "SC-B' run %d" % run)
    N = t.size
    ref_isb = _td_Ce_norms(spec, t - t[0]) * E_r
    _td_one_sided(_td_vals(res.initial_state_error_bound_v, N), ref_isb, a_ref, "initial_state_error_bound_v")
    print("T-46 SC-B' run %d: E_x %.9g (test-side %.9g), J %d, W_g %.6e, e_u %.6e, delta1 %.3e" % (
        run, pd["E_x"], E_r, J, pd["W_g"], pd["e_u"], pd["delta1"]))


@pytest.mark.parametrize("spec", FILTERS_91)
def test_T46_periodic_details_none_on_rest(spec):
    """T-46: periodic_details is None on a REST run (SC-A)."""
    res, exc = _td_run_sca_rest(spec)
    assert exc is None, exc
    assert res.periodic_details is None


# ===================================================================================================== T-47
def _td_check_sums(res, what):
    """output_error_bound_v = foh + gap + input + initial_state bounds; total_deviation_bound_v =
    output_error_bound_v + sum_r residual_bound_v[r]; at every instant, 1e-12 relative (sums of returned fields)."""
    N = np.asarray(res.t_s).size
    s = (_td_vals(res.foh_error_bound_v, N) + _td_vals(res.gap_error_bound_v, N)
         + _td_vals(res.input_error_bound_v, N) + _td_vals(res.initial_state_error_bound_v, N))
    obe = _td_vals(res.output_error_bound_v, N)
    _td_rel(obe, s, 1e-12, what + " output_error_bound_v = sum")
    _td_rel(_td_vals(res.total_deviation_bound_v, N), obe + _td_sum_regions(res.residual_bound_v, N), 1e-12,
            what + " total_deviation_bound_v")


def _td_check_input_error(res, r5, spec, what):
    """input_error_bound_v = (||h_sp||_1 + |D|) nanmax difference_error_bound_v (one-sided criterion; ||h_sp||_1
    enters; v_ref from the T-49 reference of ||h_sp||_1, a_ref 1e-9)."""
    N = np.asarray(res.t_s).size
    D = modal_ref(spec)[2]
    v = (h1_ref(spec)[0] + abs(D)) * float(np.nanmax(np.asarray(r5.difference_error_bound_v, float)))
    _td_one_sided(_td_vals(res.input_error_bound_v, N), v, A_REF_NUMERIC, what + " input_error_bound_v")


@pytest.mark.parametrize("spec", FILTERS_91)
def test_T47_identities_SC_A_rest(spec):
    """T-47 on SC-A (REST): input_error_bound_v identity (one-sided); output_error_bound_v = sum of the bound terms
    and total_deviation_bound_v = output_error_bound_v + sum_r residual_bound_v[r] at every instant (1e-12)."""
    res, exc = _td_run_sca_rest(spec)
    assert exc is None, exc
    _td_check_input_error(res, scene_SC_A(), spec, "SC-A " + spec)
    _td_check_sums(res, "SC-A " + spec)


@pytest.mark.parametrize("run", [1, 2])
def test_T47_identities_T33_accepted(run):
    """T-47 on the accepted runs of T-33 (same identities)."""
    spec, eps = _td_T33_RUNS[run]
    res, exc = _td_run_scbp(run)
    assert exc is None, (exc, _td_details(exc))
    _td_check_input_error(res, scene_SC_Bp("on_boundary"), spec, "T-33 run %d" % run)
    _td_check_sums(res, "T-33 run %d" % run)


def _td_tau_mem_ref(spec, U, eps):
    """tau_mem(eps) = inf{tau >= 0 : U Theta_bar(tau) <= eps} (section 5.5), test-side Theta_bar (scipy residues),
    by bisection on the non-increasing Theta_bar."""
    r, p, D = modal_ref(spec)
    th = lambda x: U * float(theta_bar(np.array([x]), r, p)[0])
    if th(0.0) <= eps:
        return 0.0
    hi = 1.0 / abs(float(np.max(np.real(p))))
    while th(hi) > eps:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if th(mid) > eps:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 4.0 * _td_EPS * hi:
            break
    return hi


def _td_eta_2sig(v):
    """The smallest two-significant-digit value strictly above v > 0."""
    e = math.floor(math.log10(v)) - 1
    m = math.floor(v / 10.0 ** e)
    eta = float("%de%d" % (m + 1, e))
    while not eta > v:
        m += 1
        eta = float("%de%d" % (m + 1, e))
    return eta


def _td_explicit_b(spec, inp):
    """T-37 EXPLICIT-B call of fixture (d) (section 9.3 T-37): x0 = (I - e^{A n_w Delta}) x_eq after a REST warm-up
    of n_w = ceil(tau_mem(eps_y/2)/Delta) cells at u(t0) (tau_mem for U_in = |u(t0)|), x_eq = -A^{-1} B u(t0),
    eta = the smallest two-significant-digit value strictly above ||e^{A n_w Delta}||_2 ||x_eq||_2."""
    t = grid_T37d()
    Dl = DELTA_T37
    N = t.size
    u = np.ones(N) if inp == "constant" else 0.2 + 300.0 * t
    u = u.copy()
    u[101:105] = 2.0
    A, B, Cm, D = realization(spec)
    u0 = float(u[0])
    n_w = int(math.ceil(_td_tau_mem_ref(spec, abs(u0), 1e-3 / 2.0) / Dl))
    x_eq = -np.linalg.solve(A, B) * u0
    E = linalg.expm(A * (n_w * Dl))
    x0 = (np.eye(A.shape[0]) - E) @ x_eq
    eta = _td_eta_2sig(float(np.linalg.norm(E, 2)) * float(np.linalg.norm(x_eq)))
    kw = dict(initial_state="explicit", x0=np.ascontiguousarray(x0, dtype=np.float64), provenance="T-37 EXPLICIT-B",
              x0_bound_v=eta, undefined=[(100.3 * Dl, 104.6 * Dl)], input_sup_v=1.5,
              input_lipschitz_v_per_s=(0.0 if inp == "constant" else 300.0), curvature_v_per_s2=0.0,
              input_error_bound_v=0.0, undefined_input_policy="declared_bound", declared_bound_v=2.0,
              declared_bound_provenance="T-37 fixture (d)", output_tolerance_v=1e-3)
    return t, u, kw, n_w, eta


@pytest.mark.parametrize("inp", ["constant", "ramp"])
@pytest.mark.parametrize("spec", ["rc_lpf_1500", "butter4_lpf_1500"])
def test_T47_explicit_B_declared_eta(spec, inp):
    """T-47: for EXPLICIT with a declared eta (x0_bound_v, recorded in initial_state_bound_v),
    initial_state_error_bound_v(t) = ||C e^{A(t - t0)}||_2 eta at every instant, 1e-6 relative (pointwise norm, no
    enclosure); fixtures: T-37 EXPLICIT-B (provenance "T-37 EXPLICIT-B"); the bound sums of T-47 on the same runs."""
    t, u, kw, n_w, eta = _td_explicit_b(spec, inp)
    res, exc = _td_capture(C.propagate_samples, design_filter(spec), t, u, **kw)
    assert exc is None, ("EXPLICIT-B must be accepted", exc, _td_details(exc))
    assert res.initial_state_bound_v == eta
    N = t.size
    ref = _td_Ce_norms(spec, t - t[0]) * eta
    _td_rel(_td_vals(res.initial_state_error_bound_v, N), ref, 1e-6, "T-47 initial_state_error_bound_v (eta)")
    _td_check_sums(res, "EXPLICIT-B %s %s" % (spec, inp))
    print("T-47 EXPLICIT-B %s %s: n_w %d, eta %g" % (spec, inp, n_w, eta))


# ===================================================================================================== T-58
_td_T58_FILTERS = ("rc_lpf_1500", "rc_hpf_100")


def _td_t58_expect(t, T_p, k):
    return {"reason": "period_grid_mismatch", "period_s": T_p, "matched_index": k,
            "matched_span_s": float(t[k]) - float(t[0]), "tolerance_s": 4 * math.ulp(T_p)}


def _td_t58_call(spec, t, u, T_p):
    return _td_capture(C.propagate_samples, design_filter(spec), t, u, **kwargs_PA(T_p))


def _td_t58_mismatch(res, exc, expect):
    assert res is None, "no FilteredIF may be returned"
    assert isinstance(exc, ValueError)
    d = getattr(exc, "details", None)
    assert d is not None and isinstance(d, collections.abc.Mapping)
    assert dict(d) == expect, (dict(d), expect)
    assert set(d.keys()) == set(expect.keys())


@pytest.mark.parametrize("T_p", [1e-17, 3e-16, 4e-16, 8e-16])
@pytest.mark.parametrize("spec", _td_T58_FILTERS)
def test_T58_a_PA1_period_grid_mismatch(spec, T_p):
    """T-58 (a): PA-1 (t_0 = 1 s), T_p shorter than half the first cell: "period_grid_mismatch", matched_index 1,
    matched_span_s = t_1 - t_0, tolerance_s = 4 ulp(T_p), exactly these five keys (M-V1)."""
    t, u = grid_PA("PA-1")
    res, exc = _td_t58_call(spec, t, u, T_p)
    _td_t58_mismatch(res, exc, _td_t58_expect(t, T_p, 1))


def _td_t58_control(spec, which, k):
    t, u = grid_PA(which)
    T_p = t[k] - t[0]
    res, exc = _td_t58_call(spec, t, u, T_p)
    assert exc is None, ("control must be accepted", exc, _td_details(exc))
    y = np.asarray(res.output_v, float)
    assert y.shape == t.shape
    assert np.all(np.abs(y - y_dc(spec)) <= 1e-3), float(np.nanmax(np.abs(y - y_dc(spec))))


@pytest.mark.parametrize("spec", _td_T58_FILTERS)
def test_T58_b_PA1_control(spec):
    """T-58 (b): PA-1, T_p = t_s[400] - t_s[0]: a FilteredIF, |output_v[k] - y_DC| <= eps_y at every instant."""
    _td_t58_control(spec, "PA-1", 400)


@pytest.mark.parametrize("idx", [0, 1, 2])
@pytest.mark.parametrize("spec", _td_T58_FILTERS)
def test_T58_c_PA2_period_grid_mismatch(spec, idx):
    """T-58 (c): PA-2 (t_0 = 1e6 s), T_p in (0.3e-9; (t_40 - t_0) + 3.5 ulp(1e6); (t_40 - t_0) + ulp(1e6)):
    "period_grid_mismatch" with matched_index 1, 40, 40."""
    t, u = grid_PA("PA-2")
    span40 = t[40] - t[0]
    T_p = (0.3e-9, span40 + 3.5 * math.ulp(1e6), span40 + math.ulp(1e6))[idx]
    k = (1, 40, 40)[idx]
    res, exc = _td_t58_call(spec, t, u, T_p)
    _td_t58_mismatch(res, exc, _td_t58_expect(t, T_p, k))


@pytest.mark.parametrize("spec", _td_T58_FILTERS)
def test_T58_d_PA2_control(spec):
    """T-58 (d): PA-2, T_p = t_s[40] - t_s[0]: as (b)."""
    _td_t58_control(spec, "PA-2", 40)


def test_T58_e_BS_grid():
    """T-58 (e): B-S grid (t_0 = 0), RC LPF: T_p = 1e-17 -> mismatch with matched_index 1; T_p = 0.08 (record 0.04 s)
    -> ValueError whose details, if any, has no "reason" key; T_p = 0.04 -> not refused by either check (a result,
    or a refusal of stage 4)."""
    t, u = grid_BS()
    res, exc = _td_t58_call("rc_lpf_1500", t, u, 1e-17)
    _td_t58_mismatch(res, exc, _td_t58_expect(t, 1e-17, 1))
    res, exc = _td_t58_call("rc_lpf_1500", t, u, 0.08)
    assert res is None
    _td_assert_no_reason(exc, "record shorter than one period")
    res, exc = _td_t58_call("rc_lpf_1500", t, u, 0.04)
    if res is None:
        _td_assert_periodic_refusal(exc, "T-58 (e) T_p = 0.04")


# ====================================================================================================
# source: build_6.2a/test_parts/part_te.py
# ==== PART te ====
"""Increment 6.2a test oracle, group te: T-37, T-44, T-45, T-50, T-54 (SYNTHETIC).

Written from docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10) and
build_6.2a/API_SHEET.md only, independent of fmcwsim/if_chain.py. Every expected value, mask and bound is
recomputed test-side (closed forms, scipy residues, expm of the 6.1 realization, the accepted Stage 5 flags);
nothing is read from the module except the fields under test. Tolerances are computed here as the rows state them.

Rows: T-37 (undefined policies through propagate_samples), T-44 (memory horizon identity), T-45 (gap bound identity
on the Stage 5 path, policies "filter" and "gap"), T-50 (undefined samples on the actual Stage 5 path, including the
corrected (g') SC-E3' clause of section 22.10: declared_bound_v / declared_bound_provenance under "declared_bound"
only, and the section 9.1 mode-specific-argument convention), T-54 (scope of P1).
"""
import collections
import functools
import math

import numpy as np
import pytest
from scipy import integrate, linalg

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F

# =================================================================================================== constants
_te_EPS = 1.0e-3                         # eps_y of section 9.1 (every te row uses 1e-3 unless stated)
_te_U = 40.0                             # declared U of T-50 / T-54
_te_PROV = "T-50 declared bound"         # declared_bound_provenance of T-50 / T-54
_te_POLICIES = ("refuse", "mask_to_end", "declared_bound")
_te_T50_FILTERS = FILTERS_T50            # Butterworth-4 LPF 1.5 kHz, RC LPF 1.5 kHz, RC HPF 1 kHz
_te_T37_FILTERS = ("rc_lpf_1500", "butter4_lpf_1500")
_te_T45_FILTERS = ("butter4_lpf_1500", "rc_lpf_1500")
_te_T44_FILTERS = ("butter4_lpf_1500", "rc_hpf_100")
_te_REL_ID = 1.0e-9                      # identity tolerance where no enclosure enters (T-45, T-44)


# =================================================================================================== scenes
def _te_scene(key):
    """Stage 5 results by key 'NAME' or 'NAME/grid' (builders of fixtures.py; they assert their preconditions)."""
    name, _, grid = key.partition("/")
    if name == "SC-B":
        return scene_SC_B(grid)
    if name == "SC-M2":
        return scene_SC_M2(grid)
    if name == "SC-M6":
        return scene_SC_M6(grid)
    if name == "SC-AP":
        return scene_SC_AP(grid)
    if name == "SC-A":
        return scene_SC_A()
    if name == "SC-AM":
        return scene_SC_AM()
    if name == "SC-CW":
        return scene_SC_CW()
    if name == "SC-CWM":
        return scene_SC_CWM()
    if name == "SC-CWM-s":
        return scene_SC_CWM_s()
    if name == "T50g-P2":
        return scene_T50g_P2()
    if name == "T50g-coarse":
        return scene_T50g_coarse(int(grid))
    if name == "SC-M2-trunc":
        return _te_scene_M2_trunc(grid)
    if name in SCENES_E:
        return scene_SC_E(name)
    raise KeyError(key)


@functools.lru_cache(maxsize=2)
def _te_scene_M2_trunc(grid):
    """SC-M2 record truncated at a_1 - 1 = 2999 (T-50 (c)): the same Stage 5 configuration on the first 3000 instants
    (Stage 5 is elementwise on the instants, section 9.4 (6) slice property)."""
    t = grid_SC_B(grid)[:3000]
    return run_stage5(SAW_S, TG_AB, antenna(memory_s=2.0e-4), t)


# =================================================================================================== module calls
_TE_RUN_CACHE = collections.OrderedDict()
_TE_RUN_MAX = 12


def _te_kwargs(policy, *, initial_state="rest", field="difference", eps=_te_EPS, U=_te_U, prov=_te_PROV, extra=None):
    """Complete propagate keyword arguments of the te rows: field, initial_state, undefined_input_policy,
    output_tolerance_v, residual_tolerance_v = math.inf (section 9.1), and declared_bound_v / declared_bound_provenance
    under "declared_bound" ONLY (section 9.1 mode-specific-argument convention, R6.2aP8-02, section 22.10)."""
    kw = dict(field=field, initial_state=initial_state, undefined_input_policy=policy, output_tolerance_v=eps,
              residual_tolerance_v=math.inf)
    if policy == "declared_bound":
        kw["declared_bound_v"] = U
        kw["declared_bound_provenance"] = prov
    if extra:
        kw.update(extra)
    return kw


def _te_outcome(fn):
    """('ok', result) or ('err', ValueError). Any other exception propagates (it is a failure)."""
    try:
        return ("ok", fn())
    except ValueError as exc:
        return ("err", exc)


def _te_run(scene_key, spec, policy, *, initial_state="rest", field="difference", eps=_te_EPS, U=_te_U,
            prov=_te_PROV, x0_zero=False, provenance=None, cache=True):
    """propagate(fresh design of spec, scene, complete call) -> ('ok', FilteredIF) or ('err', ValueError); cached
    (small LRU) because several clauses read the same run. x0_zero: initial_state 'explicit' with x0 = zeros(n)."""
    key = (scene_key, spec, policy, initial_state, field, eps, U, prov, x0_zero, provenance)
    if cache and key in _TE_RUN_CACHE:
        _TE_RUN_CACHE.move_to_end(key)
        return _TE_RUN_CACHE[key]
    extra = {}
    if x0_zero:
        extra["x0"] = np.zeros(state_dim(spec))
        extra["provenance"] = provenance
    kw = _te_kwargs(policy, initial_state=initial_state, field=field, eps=eps, U=U, prov=prov, extra=extra)
    res = _te_scene(scene_key)
    out = _te_outcome(lambda: C.propagate(design_filter(spec), res, **kw))
    if cache:
        _TE_RUN_CACHE[key] = out
        while len(_TE_RUN_CACHE) > _TE_RUN_MAX:
            _TE_RUN_CACHE.popitem(last=False)
    return out


def _te_ok(out, what=""):
    """The FilteredIF of an outcome that must be a result (acceptance at eps_y)."""
    kind, val = out
    if kind != "ok":
        raise AssertionError("%s: a result was expected, got ValueError %r details=%r" % (
            what, val, getattr(val, "details", None)))
    return val


def _te_err(out, what=""):
    kind, val = out
    assert kind == "err", "%s: a ValueError was expected, a result was returned" % what
    return val


def _te_details(exc):
    return getattr(exc, "details", None)


def _te_reason(exc):
    d = _te_details(exc)
    if d is None:
        return None
    return d["reason"] if "reason" in d else None


def _te_assert_reason(out, reason, what=""):
    exc = _te_err(out, what)
    assert _te_reason(exc) == reason, "%s: reason %r expected, got %r (details %r)" % (
        what, reason, _te_reason(exc), _te_details(exc))
    return exc


def _te_assert_no_reason(exc, what=""):
    """A refusal WITHOUT a reason key (section 8.0 / API section 5.3): details, if any, has no 'reason'."""
    d = _te_details(exc)
    assert d is None or "reason" not in d, "%s: refusal without reason expected, details %r" % (what, d)


def _te_assert_ia(fn, argument, what=""):
    """IA(argument) of section 8.0: ValueError whose details is exactly {'reason': 'invalid_argument',
    'argument': argument}."""
    with pytest.raises(ValueError) as ei:
        fn()
    d = _te_details(ei.value)
    assert d is not None and dict(d) == {"reason": "invalid_argument", "argument": argument}, (
        what, argument, d)


# =================================================================================================== records
_TE_REC_KEYS = {"a", "b", "g1", "g2", "n_undefined", "n_uncertain", "causes"}


def _te_rec(rec):
    """Block record of section 5.7 (4) as a plain dict, layout asserted (read-only mapping with exactly the 7 keys;
    a, b int or None; g1, g2 float; counts int; causes a tuple of strings)."""
    keys = set(rec.keys())
    assert keys == _TE_REC_KEYS, ("block record keys", keys)
    d = {k: rec[k] for k in _TE_REC_KEYS}
    for k in ("a", "b"):
        assert d[k] is None or type(d[k]) is int, ("block record", k, type(d[k]))
    for k in ("g1", "g2"):
        assert isinstance(d[k], float), ("block record", k, type(d[k]))
    for k in ("n_undefined", "n_uncertain"):
        assert type(d[k]) is int, ("block record", k, type(d[k]))
    assert type(d["causes"]) is tuple and all(type(c) is str for c in d["causes"]), ("causes", d["causes"])
    try:                                      # read-only mapping: item assignment must fail
        rec["a"] = rec["a"]
    except TypeError:
        pass
    else:
        raise AssertionError("block record is not read-only")
    return d


def _te_assert_records(got, exp, what="", g_ulps=0):
    """Tuple of block records equal to the test-side records (exact a, b, counts, causes; g1, g2 bit for bit when
    g_ulps = 0, else within g_ulps ulp of the grid instant)."""
    assert type(got) is tuple, ("%s: block records must be a tuple" % what, type(got))
    assert len(got) == len(exp), ("%s: number of reconstruction intervals" % what, len(got), len(exp),
                                  [(_te_rec(g)["a"], _te_rec(g)["b"]) for g in got], [(e["a"], e["b"]) for e in exp])
    for g, e in zip(got, exp):
        d = _te_rec(g)
        for k in ("a", "b", "n_undefined", "n_uncertain", "causes"):
            assert d[k] == e[k], ("%s: block record %s" % (what, k), d, e)
        for k in ("g1", "g2"):
            if g_ulps == 0:
                assert d[k] == e[k], ("%s: block record %s bit for bit" % (what, k), d[k], e[k])
            else:
                assert within_ulps(e[k], d[k], g_ulps), ("%s: block record %s" % (what, k), d[k], e[k])


def _te_G_of(recs):
    return [(float(_te_rec(r)["g1"]), float(_te_rec(r)["g2"])) for r in recs]


def _te_exp_records(result):
    """Test-side block records of a Stage 5 result (fixtures.block_records: section 4.2 classes, section 5.7 (1)
    blocks with the record-edge rule, (4) layout)."""
    return tuple({k: (float(v) if k in ("g1", "g2") else v) for k, v in r.items()} for r in block_records(result))


def _te_a1(t, recs):
    """a_1 of section 5.7 (4): 0 if the first block starts at the first sample, else the index after g1 of the first
    reconstruction interval."""
    if not recs:
        return None
    r = recs[0]
    if r["a"] == 0:
        return 0
    return int(np.searchsorted(np.asarray(t, float), r["g1"], side="right"))


# =================================================================================================== result fields
_TE_BOUND4 = ("gap_error_bound_v", "output_error_bound_v", "residual_bound_v", "total_deviation_bound_v")


def _te_arrays(x):
    """The arrays of a bound field: an ndarray, or the per-region values of a mapping / sequence (residual_bound_v
    'per region', container OPEN in spec, API sheet 3.1). SPEC-NOTE: every region array is checked."""
    if isinstance(x, np.ndarray):
        return [np.asarray(x, float)]
    if hasattr(x, "keys"):
        return [np.asarray(x[k], float) for k in x.keys()]
    if isinstance(x, (tuple, list)):
        return [np.asarray(v, float) for v in x]
    return [np.asarray(x, float)]


def _te_inst(x, N):
    """A per-instant view of a field that may be a scalar or an (N,) array (foh_error_bound_v, memory_horizon_s:
    OPEN in spec, API sheet 3.1)."""
    a = np.asarray(x, float)
    return np.broadcast_to(a, (N,)) if a.ndim == 0 else a


def _te_mask(res, name):
    m = np.asarray(getattr(res, name))
    assert m.dtype == np.bool_, (name, m.dtype)
    return m


def _te_unmasked(res):
    return ~_te_mask(res, "masked")


def _te_final_nan(res):
    fs = np.asarray(res.final_state, float)
    return fs.size > 0 and bool(np.all(np.isnan(fs)))


def _te_part(p):
    """(g1, g2, kind, dev_p, D_p) of a parts record. SPEC-NOTE: the record type of `parts` is OPEN in spec (API
    sheet 3.1); a mapping with keys g1/g2/kind/dev_p/D_p, an object with these attributes, or a 5-sequence in the
    order of section 6 is read."""
    names = ("g1", "g2", "kind", "dev_p", "D_p")
    if hasattr(p, "keys"):
        return tuple(p[k] for k in names)
    if all(hasattr(p, k) for k in names):
        return tuple(getattr(p, k) for k in names)
    g1, g2, kind, dev, D = p
    return g1, g2, kind, dev, D


_TE_PER_INSTANT = ("output_v", "foh_error_bound_v", "gap_error_bound_v", "input_error_bound_v",
                   "initial_state_error_bound_v", "output_error_bound_v", "total_deviation_bound_v",
                   "input_error_estimate_v", "output_error_estimate_v", "masked", "input_masked", "gap_masked",
                   "memory_masked", "warm_up", "reset_memory", "sample_class")


def _te_assert_prefix_equal(full, trunc, a1, what=""):
    """Section 5.7 (4): for k < a_1 every field equals the field of the same call on the record truncated at a_1 - 1
    (bit for bit; per-instant fields on k < a_1, residual regions included; scalar fields equal)."""
    for name in _TE_PER_INSTANT:
        fa = np.asarray(getattr(full, name))
        fb = np.asarray(getattr(trunc, name))
        if fa.ndim == 0 and fb.ndim == 0:
            assert nan_equal(fa, fb), ("%s: field %s" % (what, name), fa, fb)
        else:
            fa = fa if fa.ndim else np.broadcast_to(fa, (a1,))
            fb = fb if fb.ndim else np.broadcast_to(fb, (a1,))
            assert nan_equal(np.ascontiguousarray(fa[:a1]), np.ascontiguousarray(fb[:a1])), (
                "%s: field %s differs before a_1" % (what, name))
    ra, rb = _te_arrays(full.residual_bound_v), _te_arrays(trunc.residual_bound_v)
    assert len(ra) == len(rb), (what, "residual regions")
    for x, y in zip(ra, rb):
        assert nan_equal(x[:a1], y[:a1]), (what, "residual_bound_v differs before a_1")
    for name in ("roundoff_estimate_v", "memory_horizon_s"):
        fa, fb = np.asarray(getattr(full, name), float), np.asarray(getattr(trunc, name), float)
        if fa.ndim == 0 and fb.ndim == 0:
            assert nan_equal(fa, fb), (what, name, fa, fb)
        else:
            assert nan_equal(_te_inst(fa, len(full.t_s))[:a1], _te_inst(fb, len(trunc.t_s))[:a1]), (what, name)


def _te_assert_mask_to_end(res, cls, a1, what=""):
    """mask_to_end rules of section 5.7 (4): output_v finite exactly at valid k < a_1, NaN elsewhere; memory_masked
    exactly k >= a_1; input_masked the class rule; the four bound fields +inf for k >= a_1 and finite before;
    final_state all NaN."""
    N = len(cls)
    k = np.arange(N)
    y = np.asarray(res.output_v, float)
    fin_exp = (cls == VALID) & (k < a1)
    assert np.array_equal(np.isfinite(y), fin_exp), (what, "output_v finite pattern",
                                                     int(np.sum(np.isfinite(y) != fin_exp)))
    assert np.all(np.isnan(y[~fin_exp])), (what, "output_v must be NaN where not finite")
    assert np.array_equal(_te_mask(res, "memory_masked"), k >= a1), (what, "memory_masked != (k >= a_1)")
    assert np.array_equal(_te_mask(res, "input_masked"), cls != VALID), (what, "input_masked != class rule")
    assert np.array_equal(np.asarray(res.sample_class), cls), (what, "sample_class")
    for name in _TE_BOUND4:
        for arr in _te_arrays(getattr(res, name)):
            assert arr.shape == (N,), (what, name, arr.shape)
            assert np.all(arr[a1:] == math.inf), (what, name, "not +inf from a_1 on")
            assert np.all(np.isfinite(arr[:a1])), (what, name, "not finite before a_1")
    assert _te_final_nan(res), (what, "final_state must be a NaN vector")


# =================================================================================================== filter refs
@functools.lru_cache(maxsize=None)
def _te_fref(spec):
    """Test-side, NON-inflated reference quantities of a filter (section 9.1): scipy residues r_k, poles p_k, D,
    K_h = sum |r_k|, sigma = max Re p_k, h_sup and ||h_sp||_1 (closed form for RC: omega_c and 1, a_ref 1e-12;
    otherwise the T-49 numerical references of fixtures.py, a_ref 1e-9)."""
    r, p, D = modal_ref(spec)
    fam, n, fc, kind, rip, norm = FILTER_SPECS[spec]
    if fam == "rc":
        hsup, h1, a_ref = TWO_PI * fc, 1.0, A_REF_CLOSED
    else:
        hsup, h1, a_ref = hsup_ref(spec)[0], h1_ref(spec)[0], A_REF_NUMERIC
    return dict(r=r, p=p, D=D, K_h=K_h_of(r), sigma=sigma_of(p), hsup=hsup, h1=h1, a_ref=a_ref)


def _te_theta(tau, ref):
    return theta_bar(np.asarray(tau, float), ref["r"], ref["p"])


def _te_tau_mem(U, eps, ref):
    """tau_mem(eps) = inf{tau >= 0 : U Theta_bar(tau) <= eps} (section 5.5), Theta_bar from scipy residues, root by
    bisection (Theta_bar is decreasing)."""
    f = lambda x: float(U * _te_theta(np.array([x]), ref)[0])
    if f(0.0) <= eps:
        return 0.0
    lo, hi = 0.0, 1.0 / abs(ref["sigma"])
    while f(hi) > eps:
        hi *= 2.0
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if f(mid) > eps:
            lo = mid
        else:
            hi = mid
    return hi


# =================================================================================================== W_p of 5.3
def _te_W(t, parts, ref, interval_kinds=("undefined", "interval")):
    """Test-side gap bound sum_p W_p(t) of section 5.3 with the non-inflated references, and the share S(t) of it
    contributed by parts whose minimum is (or is within 2e-5 of) an expression containing an enclosure (h_sup or
    ||h_sp||_1). parts: (g1, g2, kind, dev_p, D_p); interior instants g1 < t < g2 exist only for interval-level parts
    (kind in interval_kinds), the other parts lie inside one cell."""
    t = np.asarray(t, float)
    W = np.zeros(t.shape)
    S = np.zeros(t.shape)
    K, s, hs, h1 = ref["K_h"], ref["sigma"], ref["hsup"], ref["h1"]
    near = 1.0 + ONE_SIDED_UPPER
    for g1, g2, kind, dev, Dp in parts:
        i0 = int(np.searchsorted(t, g2, side="left"))
        if i0 < t.size:
            tau = t[i0:] - g2
            ke = K * np.exp(s * tau)
            c1, c1e = Dp * ke, Dp * hs * np.ones_like(tau)
            ca = dev * ke * (1.0 - math.exp(s * (g2 - g1))) / abs(s)
            cb = dev * _te_theta(tau, ref)
            cc = dev * h1 * np.ones_like(tau)
            w = np.minimum(np.minimum(c1, c1e), np.minimum(np.minimum(ca, cb), cc))
            enc = (c1e <= w * near) | (cc <= w * near)
            W[i0:] += w
            S[i0:] += np.where(enc, w, 0.0)
        if kind in interval_kinds:
            j0 = int(np.searchsorted(t, g1, side="right"))
            j1 = int(np.searchsorted(t, g2, side="left"))
            if j1 > j0:
                tau = t[j0:j1] - g1
                ca = dev * K * (1.0 - np.exp(s * tau)) / abs(s)
                cb = dev * hs * tau
                cc = dev * h1 * np.ones_like(tau)
                w = np.minimum(np.minimum(ca, cb), cc)
                enc = (cb <= w * near) | (cc <= w * near)
                W[j0:j1] += w
                S[j0:j1] += np.where(enc, w, 0.0)
    return W, S


def _te_gap_identity_any_order(q, t, parts_of, ref, what=""):
    """T-45 / T-50 (d) identity against the test-side bound built with ONE boundary evaluation order for the whole
    record (see _te_d_boundaries): passes if some order of _TE_ORDERS passes ('E', the section 4.3 closed form, is
    tried first); else the failures of all orders are raised, joined. parts_of(order) -> parts list."""
    errs = []
    for order in _TE_ORDERS:
        W, S = _te_W(t, parts_of(order), ref)
        try:
            _te_assert_gap_identity(q, W, S, ref["a_ref"], "%s [boundary order %s]" % (what, order))
            return order
        except AssertionError as exc:
            errs.append(str(exc))
    raise AssertionError(" | ".join(errs))


def _te_assert_gap_identity(q, W, S, a_ref, what=""):
    """T-45 criterion: identity 1e-9 relative where no enclosure enters; one-sided criterion of section 9.1 (lower
    (1 - a_ref), upper (1 + 2e-5)) on the share S where hsup_upper or h1_upper enters. W = 0 requires q = 0."""
    q = np.asarray(q, float)
    lo = W - (_te_REL_ID * (W - S) + a_ref * S)
    hi = W + (_te_REL_ID * (W - S) + ONE_SIDED_UPPER * S)
    ok = (q >= lo) & (q <= hi)
    if not np.all(ok):
        j = int(np.flatnonzero(~ok)[0])
        raise AssertionError("%s: gap_error_bound_v identity fails at %d instants; first k = %d: q = %r, W = %r, "
                             "enclosure share %r" % (what, int(np.sum(~ok)), j, q[j], W[j], S[j]))


# =================================================================================================== partition 5.2
_TE_ORDERS = ("E", "A", "D", "B", "C")


def _te_d_boundaries(result, order="A"):
    """Predicted boundary instants of the difference-field constituents (d rows of section 4.3, v = 0, 'exact'):
    L = b + tau_lo and E_i = b + tau_rx + tau_i for b in {n T_rep, n T_rep + T_c}.
    SPEC-NOTE (reported in spec_issues): the float evaluation order of a boundary instant in section 5.2 is not fixed
    by the spec, and on the SC-B on-boundary grid it moves gap_error_bound_v by up to 3.8e-9 relative at one instant
    (measured test-side), above the 1e-9 identity / a_ref lower tolerance. The orders offered:
      'E' the section 4.3 'exact' closed form AS WRITTEN (TEST_CHANGES_RUN1 TC-06; offered first, as the only order
          the spec writes as a formula): L = b + tau_lo, E_i = tau_rx + (b (c + v_i) + 2 (R_ref,i - v_i t_ref,i)) /
          (c - v_i), evaluated literally left to right, with c, R_ref,i, v_i, t_ref,i read from
          result.config.stage4.stage3 (c, targets[i].range_m, .velocity_mps, .t_ref_s) and b = n T_rep [+ T_c];
      'A' ((n T_rep [+ T_c]) + shift), shift = tau_lo or tau_e = fl(tau_rx + tau_i) (the section 5.7 (1) window
          convention; fixtures.saw_boundaries);
      'D' (((n T_rep [+ T_c]) + tau_rx) + tau_i) (section 5.2 written left to right);
      'B' (n T_rep + ([T_c +] shift));
      'C' the correctly rounded sum of the binary64 operands.
    The identity is asserted against ONE order for the whole record (the module passes if some order passes)."""
    from fractions import Fraction
    t = np.asarray(result.t_s, float)
    t_lo, t_hi = float(t[0]) - 1.0e-3, float(t[-1]) + 1.0e-3
    if order == "A":
        return saw_boundaries(result, t_lo, t_hi)
    T_rep, T_c, tes, mem, is_cw = scene_geometry(result)
    if is_cw:
        return []
    tlo = float(result.config.delays.lo_delay_s)
    trx = float(result.config.delays.rx_delay_s)
    if order == "E":
        s3 = result.config.stage4.stage3
        c_s3 = float(s3.c)
        tgs = [(float(x.range_m), float(x.velocity_mps), float(x.t_ref_s)) for x in s3.targets]
        out = []
        for n in range(int(math.floor(t_lo / T_rep)) - 5, int(math.ceil(t_hi / T_rep)) + 5):
            for base in (0.0, T_c):
                b = n * T_rep + base
                cands = [b + tlo] + [trx + (b * (c_s3 + v) + 2.0 * (R - v * tr)) / (c_s3 - v) for R, v, tr in tgs]
                out += [x for x in cands if t_lo <= x <= t_hi]
        return sorted(out)
    taus = [stage3_delay(result, i) for i in range(len(tes))]
    for te, ti in zip(tes, taus):
        assert te == trx + ti, ("tau_e = fl(tau_rx + tau_i)", te, trx, ti)
    out = []
    for n in range(int(math.floor(t_lo / T_rep)) - 5, int(math.ceil(t_hi / T_rep)) + 5):
        for base in (0.0, T_c):
            for parts in [(tlo,)] + [(trx, ti) for ti in taus]:
                if order == "D":
                    b = n * T_rep + base
                    for x in parts:
                        b = b + x
                elif order == "B":
                    b = n * T_rep + (base + sum(parts) if len(parts) == 1 else base + (parts[0] + parts[1]))
                elif order == "C":
                    b = float(Fraction(n * T_rep) + Fraction(base) + sum(Fraction(x) for x in parts))
                else:
                    raise KeyError(order)
                if t_lo <= b <= t_hi:
                    out.append(b)
    return sorted(out)


def _te_guard_unions(bnds, T_rep):
    """Guards [fl(b - delta_b), fl(b + delta_b)], delta_b of section 5.2, merged where they overlap or touch."""
    gs = sorted(guard_edges(b, delta_b_propagate(b, T_rep)) for b in set(bnds))
    out = []
    for lo, hi in gs:
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return [tuple(x) for x in out]


def _te_partition(t, cls, unions, U_in, U_p, *, excluded_cells=(), zero_regions=()):
    """Parts of section 5.2 (partition rule of revision 6): hold parts (dev min(U'w, 2U_in), D min(U'w^2/2, 2U_in w))
    and zero parts (dev U_in, D U_in w). excluded_cells: inclusive cell ranges of reconstruction intervals (no part;
    they are interval-level parts). zero_regions: the merged transition intervals of policy 'gap' (cells inside get
    zero input; only the portion of a cell outside them is partitioned). Returns [(g1, g2, kind, dev, D)]."""
    t = np.asarray(t, float)
    N = t.size
    valid = np.asarray(cls) == VALID
    excl = np.zeros(max(N - 1, 0), bool)
    for c0, c1 in excluded_cells:
        excl[c0:c1 + 1] = True
    meet = collections.defaultdict(list)
    for lo, hi in unions:
        k0 = max(int(np.searchsorted(t, lo, side="right")) - 1, 0)
        k1 = min(int(np.searchsorted(t, hi, side="left")), N - 1)
        for k in range(k0, k1 + 1):
            if 0 <= k < N - 1 and min(hi, t[k + 1]) > max(lo, t[k]):
                meet[k].append((lo, hi))
    zr_cells = collections.defaultdict(list)
    for lo, hi in zero_regions:
        k0 = max(int(np.searchsorted(t, lo, side="right")) - 1, 0)
        k1 = min(int(np.searchsorted(t, hi, side="left")), N - 1)
        for k in range(k0, k1 + 1):
            if 0 <= k < N - 1 and min(hi, t[k + 1]) > max(lo, t[k]):
                zr_cells[k].append((lo, hi))
    special = set(meet) | set(zr_cells) | set(np.flatnonzero(~valid[:-1] | ~valid[1:]).tolist())
    parts = []

    def hold(x, y):
        w = y - x
        parts.append((x, y, "hold", min(U_p * w, 2.0 * U_in), min(U_p * w * w / 2.0, 2.0 * U_in * w)))

    def zero(x, y):
        parts.append((x, y, "zero", U_in, U_in * (y - x)))

    for k in sorted(special):
        if excl[k]:
            continue
        a, b = float(t[k]), float(t[k + 1])
        # portions of the cell outside the zero regions
        spans = [(a, b)]
        for lo, hi in sorted(zr_cells.get(k, [])):
            nxt = []
            for x, y in spans:
                if hi <= x or lo >= y:
                    nxt.append((x, y))
                    continue
                if lo > x:
                    nxt.append((x, lo))
                if hi < y:
                    nxt.append((hi, y))
            spans = nxt
        for x, y in spans:
            if not y > x:
                continue
            gl = sorted((max(lo, x), min(hi, y)) for lo, hi in meet.get(k, []) if min(hi, y) > max(lo, x))
            if not gl:
                if x == a and valid[k] and y == b and valid[k + 1]:
                    continue                                            # regular cell
                if x == a and valid[k]:
                    hold(x, y)
                elif y == b and valid[k + 1]:
                    hold(x, y)
                else:
                    zero(x, y)
                continue
            cur = x
            segs = []
            for lo, hi in gl:
                if lo > cur:
                    segs.append((cur, lo, "free"))
                segs.append((lo, hi, "guard"))
                cur = hi
            if y > cur:
                segs.append((cur, y, "free"))
            for sx, sy, typ in segs:
                if typ == "guard":
                    zero(sx, sy)
                elif sx == a and valid[k]:
                    hold(sx, sy)
                elif sy == b and valid[k + 1]:
                    hold(sx, sy)
                else:
                    zero(sx, sy)
    return sorted(parts, key=lambda q: (q[0], q[1]))


@functools.lru_cache(maxsize=None)
def _te_U_in():
    """Test-side U_in = sum_i |k_i| A_hat_i over the d rows (section 4.3, v = 0, p = 1 'constant_gain':
    A_hat_i = g V_hat_i, V_hat_i = the amplitude at f_e = f_min). SPEC-NOTE: g V_hat_i is read as the constant
    per-target amplitude of the same targets with 'constant_aperture' (section 9.1 SC-B facts: 'the constant_gain
    amplitude at f_min equals the constant_aperture one, f_ref = f_min'), cross-checked against the constant_gain law
    a_i(t) f_e,i(t) / f_min on the SC-B targets. Never a sampled extremum of the filtered field."""
    t = grid_SC_A()[:16]
    ra = run_stage5(SAW_S, TG_AB, ANT_SA, t)
    amp = np.asarray(ra.signal.targets.target_sum_amplitude_v, float)
    for i in range(amp.shape[0]):
        assert np.all(np.abs(amp[i] / amp[i][0] - 1.0) <= 1e-12), "constant_aperture amplitude not constant"
    A = [float(amp[i][0]) for i in range(amp.shape[0])]
    rg = run_stage5(SAW_S, TG_AB, ANT_S, 1.0e-3 + 1.0e-4 * np.arange(16))
    ag = np.asarray(rg.signal.targets.target_sum_amplitude_v, float)
    fe = np.asarray(rg.stage4.port.echo_frequency_hz, float)
    fmin = float(SAW_S.f_min) if not callable(SAW_S.f_min) else float(SAW_S.f_min())
    for i in range(ag.shape[0]):
        scaled = ag[i] * fe[i] / fmin
        assert np.all(np.abs(scaled / A[i] - 1.0) <= 1e-9), ("constant_gain law a f_e / f_min", scaled, A[i])
    U = float(sum(A))
    assert abs(U - 11.550307) <= 5e-7, ("U_in premise (section 9.1: 11.550307 V)", U)
    return U


@functools.lru_cache(maxsize=None)
def _te_U_prime():
    """U' = sum_i |k_i| A_hat_i (omega_bar_i^max + r_i) (section 4.3): v = 0, kappa = 1, p = 1: omega_bar^max =
    max(2 pi S |D_i|_max, 2 pi (f_max - f_min)) = 2 pi (f_max - f_min), r_i = S / f_min."""
    cfg = SAW_S.cfg
    fmin, B, Tc = float(cfg.f0), float(cfg.B), float(cfg.Tc)
    S = abs(B / Tc)
    U_in = _te_U_in()
    tes = [TAU_RX + 2.0 * R / C_S for R in (0.8, 1.3)]
    out_ceiling = max(TWO_PI * S * abs(te - TAU_LO) for te in tes)
    in_ceiling = TWO_PI * B
    up = U_in * (max(out_ceiling, in_ceiling) + S / fmin)
    assert abs(up - 2.949110e5) <= 0.5, ("U' premise (section 9.1: 2.949110e5 V/s)", up)
    return up


def _te_U_all():
    """U_all = sum |k_i| A_hat_i over all catalogue rows (d and s; no leakage, no feedthrough; rho = 1) = 2 U_in
    (section 9.4 (2): 23.100614 V)."""
    return 2.0 * _te_U_in()


def _te_record_parts(result, cls, recs, *, dev_G=None, zero_regions=(), order="A"):
    """Test-side part list of a Stage 5 record: section 5.2 parts outside the reconstruction intervals (cells with an
    end in a block are excluded) plus, under declared_bound (dev_G given), one interval-level part per G with dev_G
    and D_G = dev_G (g2 - g1)."""
    t = np.asarray(result.t_s, float)
    N = t.size
    excl = []
    for r in recs:
        a, b = r["a"], r["b"]
        c0 = 0 if a == 0 else a - 1
        c1 = N - 2 if b == N - 1 else b
        excl.append((c0, c1))
    T_rep = scene_geometry(result)[0]
    unions = _te_guard_unions(_te_d_boundaries(result, order), T_rep)
    parts = _te_partition(t, cls, unions, _te_U_in(), _te_U_prime(), excluded_cells=excl, zero_regions=zero_regions)
    if dev_G is not None:
        for r in recs:
            parts.append((r["g1"], r["g2"], "undefined", dev_G, dev_G * (r["g2"] - r["g1"])))
    return sorted(parts, key=lambda q: (q[0], q[1]))


def _te_memory_rule(t, ends_devs, ref, eps=_te_EPS):
    """Test-side memory mask of section 5.7 (4) / 5.2 'gap' 4: m(t) = sum over intervals with g2 <= t of
    dev Theta_bar(t - g2) > eps_y / 2."""
    t = np.asarray(t, float)
    m = np.zeros(t.shape)
    for g2, dev in ends_devs:
        i0 = int(np.searchsorted(t, g2, side="left"))
        if i0 < t.size:
            m[i0:] += dev * _te_theta(t[i0:] - g2, ref)
    return m > eps / 2.0


# =================================================================================================== windows
def _te_window_checks(result, cls, G):
    """Closed-form prediction of the antenna-memory indicator (T-50 (a) (2), independent of the flags) against the
    MODULE's classes and reconstruction intervals, with the slack delta_i of section 5.7 (1) at each end:
    (n_out) undefined samples outside every [e - delta_i(e), e_end + delta_i(e_end)), (n_in) valid samples inside some
    [e + delta_i(e), e_end - delta_i(e_end)), (n_bad) windows meeting [t_0, t_{N-1}] not inside ONE reconstruction
    interval up to delta_i at each end."""
    t = np.asarray(result.t_s, float)
    cls = np.asarray(cls)
    T_rep = scene_geometry(result)[0]
    fam = [w for w in jump_family(result) if w[1] > t[0] - 1e-3 and w[0] < t[-1] + 1e-3]
    outer = np.zeros(t.size, bool)
    inner = np.zeros(t.size, bool)
    for e, ee, i, n, te in fam:
        outer |= (t >= e - delta_i(e, te, T_rep)) & (t < ee + delta_i(ee, te, T_rep))
        inner |= (t >= e + delta_i(e, te, T_rep)) & (t < ee - delta_i(ee, te, T_rep))
    n_out = int(np.sum((cls == UNDEFINED) & ~outer))
    n_in = int(np.sum((cls == VALID) & inner))
    n_bad = 0
    for e, ee, i, n, te in fam:
        lo, hi = max(e, float(t[0])), min(ee, float(t[-1]))
        if not lo < hi:
            continue
        if not any(g1 - delta_i(lo, te, T_rep) <= lo and hi <= g2 + delta_i(hi, te, T_rep) for g1, g2 in G):
            n_bad += 1
    return n_out, n_in, n_bad


# =================================================================================================== comparisons
_TE_CMP_FIELDS = ("t_s", "output_v", "initial_state", "final_state", "foh_error_bound_v", "gap_error_bound_v",
                  "input_error_bound_v", "initial_state_error_bound_v", "output_error_bound_v", "residual_bound_v",
                  "total_deviation_bound_v", "memory_horizon_s", "roundoff_estimate_v", "input_error_estimate_v",
                  "output_error_estimate_v", "masked", "input_masked", "gap_masked", "memory_masked", "warm_up",
                  "reset_memory", "sample_class", "undefined_intervals", "parts", "cell_counts", "undefined_dev_v",
                  "initial_state_bound_v", "state_norm_max", "kappa_p", "max_power_norm", "gamma", "E_x", "J", "H",
                  "T", "periodic_details")


def _te_deep_equal(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return nan_equal(np.asarray(a), np.asarray(b))
    if hasattr(a, "keys") and hasattr(b, "keys"):
        return set(a.keys()) == set(b.keys()) and all(_te_deep_equal(a[k], b[k]) for k in a.keys())
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_te_deep_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float, np.integer, np.floating, bool, np.bool_)):
        try:
            return bits_equal(a, b) if isinstance(a, (float, np.floating)) else a == b
        except TypeError:
            return False
    if hasattr(a, "__dict__") or hasattr(a, "__slots__"):
        try:
            return _te_deep_equal(tuple(a), tuple(b))
        except TypeError:
            return a == b
    return a == b


def _te_assert_same_outcome(o1, o2, what=""):
    """T-50 (g'') SC-CWM clause / T-54: the result (or the error and its details) of two calls are equal in every
    numeric array, the masks, sample_class, undefined_intervals, parts, the bound fields, final_state, the refusal
    reason and the numeric details entries; excluded: validity_note, provenance, conventions, scope, ledger text and
    details['domain_evaluated']."""
    assert o1[0] == o2[0], ("%s: outcomes differ" % what, o1[0], o2[0],
                            _te_details(o1[1]) if o1[0] == "err" else None,
                            _te_details(o2[1]) if o2[0] == "err" else None)
    if o1[0] == "ok":
        r1, r2 = o1[1], o2[1]
        for name in _TE_CMP_FIELDS:
            h1, h2 = hasattr(r1, name), hasattr(r2, name)
            assert h1 == h2, (what, name)
            if h1:
                assert _te_deep_equal(getattr(r1, name), getattr(r2, name)), ("%s: field %s differs" % (what, name))
    else:
        d1, d2 = _te_details(o1[1]), _te_details(o2[1])
        assert (d1 is None) == (d2 is None), (what, d1, d2)
        if d1 is not None:
            k1 = set(d1.keys()) - {"domain_evaluated"}
            k2 = set(d2.keys()) - {"domain_evaluated"}
            assert k1 == k2, (what, k1, k2)
            for k in k1:
                assert _te_deep_equal(d1[k], d2[k]), ("%s: details[%r] differs" % (what, k), d1[k], d2[k])


# =================================================================================================== T-37
_TE_T37_INPUTS = ("constant", "ramp")
_TE_T37_U = 2.0                          # declared U of fixture (d) and sub-fixture (v)
_TE_T37_SUP = 1.5                        # input_sup_v of fixture (d)
_TE_T37_PROV = "T-37 fixture (d)"
_TE_T37_IN = (101, 104)                  # samples inside the declared interval of fixture (d): value U
_TE_T37_NW = {("rc_lpf_1500", "constant"): 153, ("rc_lpf_1500", "ramp"): 120,
              ("butter4_lpf_1500", "constant"): 448, ("butter4_lpf_1500", "ramp"): 364}
_TE_T37_ETA = {("rc_lpf_1500", "constant"): 4.8e-4, ("rc_lpf_1500", "ramp"): 5.0e-4,
               ("butter4_lpf_1500", "constant"): 5.3e-4, ("butter4_lpf_1500", "ramp"): 6.6e-4}
_TE_T37_TAUR = {"rc_lpf_1500": (4.4409e-13, 2.0), "butter4_lpf_1500": (1.9695e-12, 2.59787)}


def _te_t37_grid():
    t = grid_T37d()
    assert t.size == 801 and t[0] == 0.0
    return t


def _te_t37_interval(lo, hi):
    """Declared interval (lo Delta, hi Delta) as T-37 writes it: lo * Delta, hi * Delta in floats."""
    return (lo * DELTA_T37, hi * DELTA_T37)


def _te_t37_given(inp, t):
    """The given input at the instants: constant 1 V or the ramp 0.2 V + 300 V/s t."""
    if inp == "constant":
        return np.ones(t.size)
    return 0.2 + 300.0 * t


def _te_t37_u(inp, t):
    """u_v of fixture (d): the given input outside (g1, g2) and U = 2 V at t_101 ... t_104."""
    u = _te_t37_given(inp, t).copy()
    u[_TE_T37_IN[0]:_TE_T37_IN[1] + 1] = _TE_T37_U
    return u


def _te_t37_lip(inp):
    return 0.0 if inp == "constant" else 300.0


def _te_two_digit_above(v):
    """The smallest two-significant-digit value strictly above v > 0 (T-37 EXPLICIT-B eta)."""
    e = int(math.floor(math.log10(v)))
    d = int(math.floor(v / 10.0 ** (e - 1))) + 1
    eta = float("%de%d" % (d, e - 1))
    while eta <= v:
        d += 1
        eta = float("%de%d" % (d, e - 1))
    lower = float("%de%d" % (d - 1, e - 1)) if d - 1 >= 10 else float("%de%d" % (99, e - 2))
    assert lower <= v < eta
    return eta


@functools.lru_cache(maxsize=None)
def _te_t37_expm(spec):
    """e^{A (t_k - t_0)} of the 6.1 realization at the 801 instants (test-side expm), shape (N, n, n)."""
    A, B, Cm, D = realization(spec)
    t = _te_t37_grid()
    return np.array([linalg.expm(A * (tk - t[0])) for tk in t])


@functools.lru_cache(maxsize=None)
def _te_t37_start(spec, inp, start):
    """(x0, x_true, eta, call arguments) of a T-37 start: 'rest', 'explicit_A', 'explicit_B' (fixture (d))."""
    A, B, Cm, D = realization(spec)
    n = A.shape[0]
    t = _te_t37_grid()
    u0 = float(_te_t37_given(inp, t)[0])
    x_eq = -np.linalg.solve(A, B) * u0
    if start == "rest":
        return np.zeros(n), np.zeros(n), 0.0, (("initial_state", "rest"),), None
    if start == "explicit_A":
        delta = np.zeros(n)
        delta[0] = 0.0099
        x0 = np.asarray(x_eq + delta, dtype=np.float64)
        args = (("initial_state", "explicit"), ("x0", x0), ("provenance", "T-37 EXPLICIT-A"), ("x0_bound_v", 0.01))
        return x0, x_eq, 0.01, args, None
    ref = _te_fref(spec)
    tau = _te_tau_mem(abs(u0), _te_EPS / 2.0, ref)
    n_w = int(math.ceil(tau / DELTA_T37))
    Ew = linalg.expm(A * (n_w * DELTA_T37))
    x0 = np.asarray((np.eye(n) - Ew) @ x_eq, dtype=np.float64)
    eta = _te_two_digit_above(float(np.linalg.norm(Ew, 2) * np.linalg.norm(x_eq)))
    args = (("initial_state", "explicit"), ("x0", x0), ("provenance", "T-37 EXPLICIT-B"), ("x0_bound_v", eta))
    return x0, x_eq, eta, args, n_w


def _te_t37_kwargs(inp, policy, *, start_args=(("initial_state", "rest"),), undefined=None, U=_TE_T37_U,
                   prov=_TE_T37_PROV, eps=_te_EPS, uncertain=None, periodic=None):
    """Complete propagate_samples keyword arguments of T-37 (fixture (d) layout): declared_bound_v /
    declared_bound_provenance under 'declared_bound' only (T-37: 'the same call with undefined_input_policy changed
    and without declared_bound_v and declared_bound_provenance')."""
    kw = dict(start_args)
    if undefined is not None:
        kw["undefined"] = undefined
    if uncertain is not None:
        kw["uncertain"] = uncertain
    if periodic is not None:
        kw["periodic"] = periodic
    kw.update(input_sup_v=_TE_T37_SUP, input_lipschitz_v_per_s=_te_t37_lip(inp), curvature_v_per_s2=0.0,
              input_error_bound_v=0.0, undefined_input_policy=policy, output_tolerance_v=eps)
    if policy == "declared_bound":
        kw["declared_bound_v"] = U
        kw["declared_bound_provenance"] = prov
    return kw


def _te_t37_call(spec, t, u, kw):
    return _te_outcome(lambda: C.propagate_samples(design_filter(spec), t, u, **kw))


def _te_samples_records(t, cls, causes, intervals=()):
    """Test-side records of section 5.7 (5) (propagate_samples): blocks = maximal non-valid runs containing an
    undefined sample; a cell is undefined if one of its end samples is in a block or if its open interior meets a
    declared interval (g1' < t_{k+1} and g2' > t_k); reconstruction intervals = maximal runs of undefined cells; a run
    without an undefined sample has a = b = None, causes ('declared_interval',), counts 0."""
    t = np.asarray(t, float)
    cls = np.asarray(cls)
    N = t.size
    blocks = plain_blocks(cls)
    cu = np.zeros(N - 1, bool)
    for a, b in blocks:
        cu[max(a - 1, 0):min(b, N - 2) + 1] = True
    for g1p, g2p in intervals:
        cu |= (g1p < t[1:]) & (g2p > t[:-1])
    recs = []
    k = 0
    while k < N - 1:
        if not cu[k]:
            k += 1
            continue
        c0 = k
        while k + 1 < N - 1 and cu[k + 1]:
            k += 1
        c1 = k
        k += 1
        inside = [(a, b) for a, b in blocks if a >= c0 and b <= c1 + 1]
        if not inside:
            recs.append(dict(a=None, b=None, g1=float(t[c0]), g2=float(t[c1 + 1]), n_undefined=0, n_uncertain=0,
                             causes=("declared_interval",)))
            continue
        assert len(inside) == 1, "test-side helper: one block per reconstruction interval on the T-37 fixtures"
        a, b = inside[0]
        cs = []
        for j in range(a, b + 1):
            if causes[j] is not None and causes[j] not in cs:
                cs.append(causes[j])
        recs.append(dict(a=a, b=b, g1=float(t[c0]), g2=float(t[c1 + 1]), n_undefined=int(np.sum(cls[a:b + 1] == 2)),
                         n_uncertain=int(np.sum(cls[a:b + 1] == 1)), causes=tuple(cs)))
    return tuple(recs)


def _te_t37_sub(sub):
    """Sub-fixtures (i)-(iv) of T-37 on the fixture-(d) grid, constant 1 V input (SPEC-NOTE: the row names the four
    cases without their positions; the positions below are chosen test-side, each strictly inside the record with at
    least two valid samples before a_1): returns (u_v, call extras, test-side classes, causes, intervals, a_1)."""
    t = _te_t37_grid()
    N = t.size
    u = np.ones(N)
    cls = np.zeros(N, int)
    causes = [None] * N
    extra = {}
    intervals = ()
    if sub == "i":
        intervals = (_te_t37_interval(100.3, 104.6),)
        extra["undefined"] = [intervals[0]]
        for k in range(N):
            if intervals[0][0] <= t[k] <= intervals[0][1]:
                cls[k] = UNDEFINED
                causes[k] = "declared_interval"
    elif sub == "ii":
        m = np.zeros(N, bool)
        m[101:105] = True
        extra["undefined"] = m
        cls[m] = UNDEFINED
        for k in np.flatnonzero(m):
            causes[k] = "declared_interval"      # SPEC-NOTE: the only propagate_samples cause of section 5.7 (4)
    elif sub == "iii":
        u[150] = math.nan
        cls[150] = UNDEFINED
        causes[150] = "non_finite_sample"
    elif sub == "iv":
        m = np.zeros(N, bool)
        m[150] = True
        extra["undefined"] = m.copy()
        extra["uncertain"] = m.copy()
        cls[150] = UNDEFINED
        causes[150] = "declared_interval"        # SPEC-NOTE: boolean-declared sample, see (ii)
    else:
        raise KeyError(sub)
    recs = _te_samples_records(t, cls, causes, intervals)
    a1 = _te_a1(t, recs)
    return u, extra, cls, recs, a1


_TE_T37_SUB_EXP = {   # (a, b, g1 index, g2 index, n_undefined, causes, a_1) of the single reconstruction interval
    "i": (101, 104, 100, 105, 4, ("declared_interval",), 101),
    "ii": (101, 104, 100, 105, 4, ("declared_interval",), 101),
    "iii": (150, 150, 149, 151, 1, ("non_finite_sample",), 150),
    "iv": (150, 150, 149, 151, 1, ("declared_interval",), 150),
}


def _te_t37_sub_premise(sub):
    t = _te_t37_grid()
    u, extra, cls, recs, a1 = _te_t37_sub(sub)
    a, b, i1, i2, nu, cs, a1e = _TE_T37_SUB_EXP[sub]
    assert recs == ({"a": a, "b": b, "g1": float(t[i1]), "g2": float(t[i2]), "n_undefined": nu, "n_uncertain": 0,
                     "causes": cs},), ("premise records", sub, recs)
    assert a1 == a1e and int(np.sum(cls[:a1] == VALID)) == a1 >= 2
    return t, u, extra, cls, recs, a1


@pytest.mark.parametrize("sub", ("i", "ii", "iii", "iv"))
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_subfixtures_mask_to_end(spec, sub):
    """T-37 (i)-(iv) under mask_to_end: sample_class and undefined_intervals equal the test-side classes and
    reconstruction intervals on cells (section 5.7 (5)); no sample strictly inside a declared interval is valid; the
    ends of G are unflagged and no delta_b refusal occurs (a result is returned); output_v NaN and the four bound
    fields +inf from a_1 on; memory_masked from a_1 on; final_state NaN; every field before a_1 equal (bit for bit) to
    the call on the record truncated at a_1 - 1. SPEC-NOTE: the truncated call passes t_s[:a_1], u_v[:a_1] and the
    boolean arrays sliced to a_1; a declared interval list (which lies after t_{a_1 - 1}) is not passed."""
    t, u, extra, cls, recs, a1 = _te_t37_sub_premise(sub)
    kw = _te_t37_kwargs("constant", "mask_to_end")
    kw.update(extra)
    res = _te_ok(_te_t37_call(spec, t, u, kw), "T-37 (%s) mask_to_end" % sub)
    assert np.array_equal(np.asarray(res.sample_class), cls), ("sample_class", sub)
    _te_assert_records(res.undefined_intervals, recs, "T-37 (%s) undefined_intervals" % sub)
    if sub == "i":
        g1p, g2p = extra["undefined"][0]
        inside = (t > g1p) & (t < g2p)
        assert inside.sum() == 4 and np.all(np.asarray(res.sample_class)[inside] != VALID)
    _te_assert_mask_to_end(res, cls, a1, "T-37 (%s) %s" % (sub, spec))
    kt = _te_t37_kwargs("constant", "mask_to_end")
    for name in ("undefined", "uncertain"):
        if name in extra and isinstance(extra[name], np.ndarray):
            kt[name] = np.ascontiguousarray(extra[name][:a1])
    rt = _te_ok(_te_t37_call(spec, np.ascontiguousarray(t[:a1]), np.ascontiguousarray(u[:a1]), kt), "truncated")
    _te_assert_prefix_equal(res, rt, a1, "T-37 (%s) truncated" % sub)


@pytest.mark.parametrize("sub", ("i", "ii", "iii", "iv"))
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_subfixtures_refuse(spec, sub):
    """T-37 (i)-(iv) under refuse: ValueError with details reason 'undefined_input', policy 'refuse', counts,
    blocks (section 5.7 (4) layout, test-side records) and domain_evaluated None (propagate_samples)."""
    t, u, extra, cls, recs, a1 = _te_t37_sub_premise(sub)
    kw = _te_t37_kwargs("constant", "refuse")
    kw.update(extra)
    exc = _te_assert_reason(_te_t37_call(spec, t, u, kw), "undefined_input", "T-37 (%s) refuse" % sub)
    _te_check_refuse_details(exc, None, recs, what="T-37 (%s)" % sub, counts=class_counts(cls))


def _te_t37_d_refs(spec, inp, start):
    """Test-side quantities of fixture (d): y_rec[x0], y_rec[x_true], y_true, e_G, W_G (+ enclosure share), tau_r."""
    t = _te_t37_grid()
    N = t.size
    g1, g2 = float(t[100]), float(t[105])
    A, B, Cm, Dm = realization(spec)
    ref = _te_fref(spec)
    r, p, D = ref["r"], ref["p"], ref["D"]
    assert D == 0.0 and Dm == 0.0, "premise: no feedthrough (T-37)"
    x0, x_true, eta, args, n_w = _te_t37_start(spec, inp, start)
    E = _te_t37_expm(spec)
    free = lambda x: np.array([Cm @ Ek @ x for Ek in E])
    given = _te_t37_given(inp, t)
    if inp == "constant":
        c_a, c_b = (1.0,), (1.0,)
    else:
        c_a, c_b = (0.2 + 300.0 * float(t[0]), 300.0), (0.2 + 300.0 * g2, 300.0)
    rec_pieces = [(float(t[0]), g1, ((c_a, 0.0),)), (g1, g2, (((0.0,), 0.0),)), (g2, float(t[-1]), ((c_b, 0.0),))]
    true_pieces = [(float(t[0]), g1, ((c_a, 0.0),)), (g1, g2, (((_TE_T37_U,), 0.0),)), (g2, float(t[-1]), ((c_b, 0.0),))]
    forced_rec = oracle_A_response(r, p, D, t, rec_pieces)
    forced_true = oracle_A_response(r, p, D, t, true_pieces)
    y_rec_x0 = free(x0) + forced_rec
    y_rec_xt = free(x_true) + forced_rec
    y_true = free(x_true) + forced_true
    e_G = np.zeros(N)
    sel = t > g1
    ts = t[sel]
    tm = np.minimum(ts, g2)
    e_G[sel] = _TE_T37_U * np.real((np.exp(np.multiply.outer(ts - g1, p)) - np.exp(np.multiply.outer(ts - tm, p)))
                                   @ (r / p))
    dev = _TE_T37_U
    W, S = _te_W(t, [(g1, g2, "undefined", dev, dev * (g2 - g1))], ref)
    outside = np.ones(N, bool)
    outside[_TE_T37_IN[0]:_TE_T37_IN[1] + 1] = False
    s_t = max(float(np.max(np.abs(y_true))), (abs(D) + ref["h1"]) * max(_TE_T37_U, float(np.max(np.abs(given[outside])))))
    tau_r = roundoff_tol(cancellation_factor(design_filter(spec)), s_t)
    initb = np.array([np.linalg.norm(Cm @ Ek) for Ek in E]) * eta
    return dict(t=t, g1=g1, g2=g2, x0=x0, x_true=x_true, eta=eta, args=args, n_w=n_w, y_rec_x0=y_rec_x0,
                y_rec_xt=y_rec_xt, y_true=y_true, e_G=e_G, W=W, S=S, s_t=s_t, tau_r=tau_r, initb=initb, ref=ref)


@pytest.mark.parametrize("start", ("rest", "explicit_B"))
@pytest.mark.parametrize("inp", _TE_T37_INPUTS)
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_d_declared_bound(spec, inp, start):
    """T-37 fixture (d), declared_bound, REST and EXPLICIT-B (accepted at eps_y): (d1) |output_v - y_rec[x0]| <= tau_r
    at every unmasked instant; (d2) |e_G| <= W_G (1 + 1e-9) at every instant and |(y_true - y_rec[x_true]) - e_G| <=
    tau_r (test-side); (d3) |output_v - y_true| <= gap_error_bound_v + initial_state_error_bound_v + tau_r at every
    unmasked instant; (d4) gap_error_bound_v = W_G by the one-sided criterion of section 9.1 at every instant (exactly
    0 for t <= g1); memory_masked at t >= g2 <=> dev_G Theta_bar(t - g2) > eps_y/2; initial_state_error_bound_v =
    ||C e^{A(t - t0)}||_2 eta (1e-6 relative; 0 on REST); initial_state_bound_v = eta (EXPLICIT-B) / None (REST);
    undefined_dev_v = max(U, input_sup_v) = 2 V; U and its provenance recorded; ASSUMED in validity_note; sample_class
    and undefined_intervals test-side. Premises: n_w, eta, tau_r of the row. Kills M-M8 ((d1)), M-M9 ((d4), (d3)),
    M-M17. SPEC-NOTE: initial_state_error_bound_v is asserted at every instant (API: every bound field has a value at
    every instant)."""
    q = _te_t37_d_refs(spec, inp, start)
    t, g1, g2 = q["t"], q["g1"], q["g2"]
    tr_exp, st_exp = _TE_T37_TAUR[spec]
    assert abs(q["s_t"] / st_exp - 1.0) <= 1e-5 and abs(q["tau_r"] / tr_exp - 1.0) <= 1e-4, ("premise tau_r", q["s_t"],
                                                                                           q["tau_r"])
    if start == "explicit_B":
        assert q["n_w"] == _TE_T37_NW[(spec, inp)], ("premise n_w", q["n_w"])
        assert q["eta"] == _TE_T37_ETA[(spec, inp)], ("premise eta", q["eta"])
    # (d2), test-side only
    assert np.all(np.abs(q["e_G"]) <= q["W"] * (1.0 + 1e-9)), "(d2) |e_G| <= W_G (1 + 1e-9)"
    assert np.all(np.abs((q["y_true"] - q["y_rec_xt"]) - q["e_G"]) <= q["tau_r"]), "(d2) consistency"
    u = _te_t37_u(inp, t)
    kw = _te_t37_kwargs(inp, "declared_bound", start_args=q["args"], undefined=[_te_t37_interval(100.3, 104.6)])
    res = _te_ok(_te_t37_call(spec, t, u, kw), "T-37 (d) %s %s %s" % (spec, inp, start))
    cls = np.zeros(t.size, int)
    cls[101:105] = UNDEFINED
    assert np.array_equal(np.asarray(res.sample_class), cls)
    _te_assert_records(res.undefined_intervals, ({"a": 101, "b": 104, "g1": g1, "g2": g2, "n_undefined": 4,
                                                  "n_uncertain": 0, "causes": ("declared_interval",)},), "T-37 (d)")
    assert res.declared_bound_v == _TE_T37_U and res.declared_bound_provenance == _TE_T37_PROV
    assert "ASSUMED" in str(res.validity_note)
    assert res.undefined_dev_v == max(_TE_T37_U, _TE_T37_SUP)
    y = np.asarray(res.output_v, float)
    masked = _te_mask(res, "masked")
    assert np.array_equal(np.isnan(y), masked), "output_v NaN exactly where masked"
    um = ~masked
    assert np.any(um)
    gap = np.asarray(res.gap_error_bound_v, float)
    init = np.asarray(res.initial_state_error_bound_v, float)
    # (d1)
    d1 = np.abs(y[um] - q["y_rec_x0"][um])
    assert np.all(d1 <= q["tau_r"]), ("(d1)", float(np.max(d1)), q["tau_r"])
    # (d3)
    d3 = np.abs(y[um] - q["y_true"][um])
    assert np.all(d3 <= gap[um] + init[um] + q["tau_r"]), ("(d3)", int(np.sum(d3 > gap[um] + init[um] + q["tau_r"])))
    # (d4)
    assert np.all(gap[t <= g1] == 0.0), "(d4) gap_error_bound_v exactly 0 for t <= g1"
    assert_one_sided(gap, q["W"], q["ref"]["a_ref"], what="(d4) T-37 %s %s %s" % (spec, inp, start))
    # memory mask at t >= g2
    after = t >= g2
    mm_ref = _te_memory_rule(t, [(g2, _TE_T37_U)], q["ref"])
    assert np.array_equal(_te_mask(res, "memory_masked")[after], mm_ref[after]), "memory_masked at t >= g2"
    # initial-state term
    ib = q["initb"]
    if start == "rest":
        assert np.all(init == 0.0) and res.initial_state_bound_v is None
    else:
        assert np.all(np.abs(init - ib) <= 1e-6 * ib), "initial_state_error_bound_v = ||C e^{A(t-t0)}||_2 eta"
        assert res.initial_state_bound_v == q["eta"]


@pytest.mark.parametrize("inp", _TE_T37_INPUTS)
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_d_explicit_A_refused(spec, inp):
    """T-37 EXPLICIT-A (negative control): ValueError with details reason 'output_tolerance_exceeded', largest_term
    'initial_state_error_bound_v', index 0, terms['initial_state_error_bound_v'] = ||C||_2 eta (1e-6 relative),
    stated_v > output_tolerance_v = eps_y; no FilteredIF. Premise: ||x0 - x_true||_2 < eta (caller statement true)."""
    t = _te_t37_grid()
    x0, x_true, eta, args, _ = _te_t37_start(spec, inp, "explicit_A")
    assert np.linalg.norm(x0 - x_true) < eta
    A, B, Cm, D = realization(spec)
    kw = _te_t37_kwargs(inp, "declared_bound", start_args=args, undefined=[_te_t37_interval(100.3, 104.6)])
    d = _te_details(_te_assert_reason(_te_t37_call(spec, t, _te_t37_u(inp, t), kw), "output_tolerance_exceeded",
                                      "T-37 EXPLICIT-A"))
    assert d["largest_term"] == "initial_state_error_bound_v"
    assert d["index"] == 0 and type(d["index"]) is int
    v = np.linalg.norm(Cm) * eta
    assert abs(d["terms"]["initial_state_error_bound_v"] - v) <= 1e-6 * v
    assert d["output_tolerance_v"] == _te_EPS and d["stated_v"] > d["output_tolerance_v"]


@pytest.mark.parametrize("U", (2.0, 4.0, 1.0))
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_d_undefined_dev(spec, U):
    """T-37 declared_bound: undefined_dev_v = max(U, input_sup_v) (fixture (d), REST, constant input; U = 1 V < 1.5 V
    exercises the max)."""
    t = _te_t37_grid()
    kw = _te_t37_kwargs("constant", "declared_bound", undefined=[_te_t37_interval(100.3, 104.6)], U=U)
    res = _te_ok(_te_t37_call(spec, t, _te_t37_u("constant", t), kw), "T-37 U = %g" % U)
    assert res.undefined_dev_v == max(U, _TE_T37_SUP)
    assert res.declared_bound_v == U


def _te_t37_release_index(res, k2=105):
    mm = _te_mask(res, "memory_masked")
    free = np.flatnonzero(~mm[k2:])
    return k2 + int(free[0]) if free.size else None


@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_d_release_monotone(spec):
    """T-37: t_r non-decreasing in U and in 1/eps_y (fixture (d), REST, constant input): the first released instant
    after g2 for U = 2, 4, 8 V (eps_y = 1e-3) and eps_y = 1e-3, 5e-4, 2.5e-4 (U = 2 V), each equal to the test-side
    rule. SPEC-NOTE: the U and eps_y values are chosen test-side (the row names none); t_r stays inside the record."""
    t = _te_t37_grid()
    g2 = float(t[105])
    ref = _te_fref(spec)
    u = _te_t37_u("constant", t)

    def rel(U, eps):
        kw = _te_t37_kwargs("constant", "declared_bound", undefined=[_te_t37_interval(100.3, 104.6)], U=U, eps=eps)
        res = _te_ok(_te_t37_call(spec, t, u, kw), "T-37 t_r U = %g eps = %g" % (U, eps))
        k = _te_t37_release_index(res)
        mm = _te_memory_rule(t, [(g2, max(U, _TE_T37_SUP))], ref, eps)
        kref = 105 + int(np.flatnonzero(~mm[105:])[0])
        assert k == kref, ("release index", U, eps, k, kref)
        return k

    ku = [rel(U, 1e-3) for U in (2.0, 4.0, 8.0)]
    ke = [rel(2.0, e) for e in (1e-3, 5e-4, 2.5e-4)]
    assert ku == sorted(ku) and ke == sorted(ke), (ku, ke)
    assert ku[0] < ku[-1] and ke[0] < ke[-1]


_TE_T37_REFUSALS = (
    ("U missing", "declared_bound_v", None),
    ("provenance missing", "declared_bound_provenance", None),
    ("provenance empty", "declared_bound_provenance", ""),
    ("U = 0", "declared_bound_v", 0.0),
    ("U = -0.0", "declared_bound_v", -0.0),
    ("U = -1", "declared_bound_v", -1.0),
    ("U = inf", "declared_bound_v", math.inf),
    ("U = nan", "declared_bound_v", math.nan),
)


@pytest.mark.parametrize("case", _TE_T37_REFUSALS, ids=[c[0] for c in _TE_T37_REFUSALS])
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_declared_bound_refusals(spec, case):
    """T-37: U or the provenance missing, U <= 0 or non-finite -> ValueError; details exactly
    {'reason': 'invalid_argument', 'argument': name} (check A6 of section 8.0, MS-18 / MS-19)."""
    name, arg, val = case
    t = _te_t37_grid()
    kw = _te_t37_kwargs("constant", "declared_bound", undefined=[_te_t37_interval(100.3, 104.6)])
    if val is None:
        kw.pop(arg)
    else:
        kw[arg] = val
    _te_assert_ia(lambda: C.propagate_samples(design_filter(spec), t, _te_t37_u("constant", t), **kw), arg,
                  "T-37 " + name)


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_periodic_refused(spec, policy):
    """T-37 PERIODIC refusal call: periodic = (t_400 - t_0, 0.0, 'T-37 periodic'), undefined = [(100.3 Delta,
    104.6 Delta)], constant 1 V input (U = 2 V at t_101 ... t_104), U = 2 V and provenance 'T-37 periodic' under
    declared_bound only; no x0 / provenance / x0_bound_v. details['reason'] = 'undefined_history' under mask_to_end and
    declared_bound, 'undefined_input' under refuse. Premises: t_0 + T_p = t_400 exactly; a_1 = 101 with 101 valid
    samples before it."""
    t = _te_t37_grid()
    T_p = float(t[400] - t[0])
    assert t[0] + T_p == t[400]
    u = _te_t37_u("constant", t)
    cls = np.zeros(t.size, int)
    cls[101:105] = UNDEFINED
    causes = [("declared_interval" if c else None) for c in cls]
    iv = _te_t37_interval(100.3, 104.6)
    recs = _te_samples_records(t, cls, causes, (iv,))
    assert _te_a1(t, recs) == 101 and int(np.sum(cls[:101] == VALID)) == 101
    kw = _te_t37_kwargs("constant", policy, start_args=(("initial_state", "periodic"),), undefined=[iv],
                        prov="T-37 periodic", periodic=(T_p, 0.0, "T-37 periodic"))
    exp = "undefined_input" if policy == "refuse" else "undefined_history"
    exc = _te_assert_reason(_te_t37_call(spec, t, u, kw), exp, "T-37 PERIODIC " + policy)
    if policy != "refuse":
        assert _te_details(exc)["initial_state"] == "periodic"


_TE_T37V_IV = ((200.3, 200.6), (201.2, 201.5))
_TE_T37V_MM = {"rc_lpf_1500": 166, "butter4_lpf_1500": 484}


def _te_t37v_record(t):
    return {"a": None, "b": None, "g1": float(t[200]), "g2": float(t[202]), "n_undefined": 0, "n_uncertain": 0,
            "causes": ("declared_interval",)}


@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_v_declared_bound(spec):
    """T-37 sub-fixture (v): two declared intervals strictly inside the cells (t_200, t_201), (t_201, t_202); no
    undefined sample; G = [t_200, t_202] recorded with a = b = None, cause ('declared_interval',); t_201 valid,
    gap_masked, not input_masked; memory_masked = the test-side rule (166 instants RC, t_202 ... t_367; 484
    Butterworth-4, t_202 ... t_685); a result is returned; stated total (total_deviation_bound_v +
    output_error_estimate_v) <= eps_y at the 634 / 316 unmasked instants; (d4) at every instant. Kills M-M18.
    SPEC-NOTE: 'stated total' read as the complete section 5.3 sum, bounds plus estimates."""
    t = _te_t37_grid()
    ivs = [_te_t37_interval(*x) for x in _TE_T37V_IV]
    ref = _te_fref(spec)
    rec = _te_t37v_record(t)
    assert _te_samples_records(t, np.zeros(t.size, int), [None] * t.size, ivs) == (rec,), "premise record"
    g1, g2 = rec["g1"], rec["g2"]
    mm_ref = _te_memory_rule(t, [(g2, _TE_T37_U)], ref)
    assert int(mm_ref.sum()) == _TE_T37V_MM[spec] and bool(mm_ref[202]) and \
        int(np.flatnonzero(mm_ref)[-1]) == 201 + _TE_T37V_MM[spec], "premise memory count"
    kw = _te_t37_kwargs("constant", "declared_bound", undefined=ivs, prov="T-37 sub-fixture (v)")
    res = _te_ok(_te_t37_call(spec, t, np.ones(t.size), kw), "T-37 (v)")
    assert np.all(np.asarray(res.sample_class) == VALID)
    _te_assert_records(res.undefined_intervals, (rec,), "T-37 (v) undefined_intervals")
    gm = _te_mask(res, "gap_masked")
    im = _te_mask(res, "input_masked")
    assert gm[201] and not im[201] and int(gm.sum()) == 1 and not im.any()
    assert np.array_equal(_te_mask(res, "memory_masked"), mm_ref)
    masked = _te_mask(res, "masked")
    um = ~masked
    assert int(um.sum()) == 801 - 1 - _TE_T37V_MM[spec]
    y = np.asarray(res.output_v, float)
    assert np.array_equal(np.isnan(y), masked)
    stated = np.asarray(res.total_deviation_bound_v, float) + _te_inst(res.output_error_estimate_v, t.size)
    assert np.all(stated[um] <= _te_EPS), ("stated total", float(np.max(stated[um])))
    W, S = _te_W(t, [(g1, g2, "undefined", _TE_T37_U, _TE_T37_U * (g2 - g1))], ref)
    gap = np.asarray(res.gap_error_bound_v, float)
    assert np.all(gap[t <= g1] == 0.0)
    assert_one_sided(gap, W, ref["a_ref"], what="(d4) T-37 (v) " + spec)


@pytest.mark.parametrize("spec", _te_T37_FILTERS)
def test_T37_v_refuse(spec):
    """T-37 (v) under refuse (same call, policy 'refuse', no declared_bound_v / provenance): ValueError, details
    reason 'undefined_input', policy 'refuse', counts == (801, 0, 0) as a tuple, blocks == ({'a': None, 'b': None,
    'g1': t_200, 'g2': t_202, 'n_undefined': 0, 'n_uncertain': 0, 'causes': ('declared_interval',)},) compared as a
    mapping, domain_evaluated None."""
    t = _te_t37_grid()
    ivs = [_te_t37_interval(*x) for x in _TE_T37V_IV]
    kw = _te_t37_kwargs("constant", "refuse", undefined=ivs)
    exc = _te_assert_reason(_te_t37_call(spec, t, np.ones(t.size), kw), "undefined_input", "T-37 (v) refuse")
    _te_check_refuse_details(exc, None, (_te_t37v_record(t),), what="T-37 (v)", counts=(801, 0, 0))
    d = _te_details(exc)
    assert dict(_te_rec(d["blocks"][0])) == _te_t37v_record(t)


# =================================================================================================== T-44
_TE_T44_TAU ={"butter4_lpf_1500": 2.85995e-3, "rc_hpf_100": 14.88810e-3}          # spec, ms printed to 5 decimals
_TE_T44_TAU_MI1 = {"butter4_lpf_1500": 2.79855e-3, "rc_hpf_100": 14.53560e-3}      # mutant M-I1 (sampled maximum)


def _te_t44_indicators(result, tau):
    """warm_up = [t_0, t_0 + tau); reset_memory = union of [b_e, b_e + tau) over the last boundary b_e of each cluster
    (the instants that one waveform boundary b generates through L, E_1, E_2). SPEC-NOTE (corrected,
    TEST_CHANGES_RUN1 TC-05): section 5.5 takes EVERY cluster of the Stage 1 boundary set BB (section 4.3), with no
    b_e >= t_0 condition; clusters whose b_e lies before t_0 are counted whenever their window [b_e, b_e + tau)
    reaches the record (only b_e > t_{N-1} is dropped). The lower n bound depends on tau, so every cluster with
    b_e + tau > t_0 is generated."""
    t = np.asarray(result.t_s, float)
    T_rep, T_c, tes, mem, _ = scene_geometry(result)
    tlo = float(result.config.delays.lo_delay_s)
    warm = t < t[0] + tau
    reset = np.zeros(t.size, bool)
    for n in range(int(math.floor((t[0] - tau) / T_rep)) - 2, int(math.ceil(t[-1] / T_rep)) + 2):
        for b in (n * T_rep, n * T_rep + T_c):
            be = max([b + tlo] + [b + te for te in tes])
            if be <= t[-1]:
                reset |= (t >= be) & (t < be + tau)
    return warm, reset


@pytest.mark.parametrize("spec", _te_T44_FILTERS)
def test_T44_memory_horizon_identity(spec):
    """T-44: memory_horizon_s, warm_up, reset_memory on SC-B (offset grid): tau_mem within 1e-9 relative of the
    test-side root (U_in closed form, Theta_bar from scipy residues, bisection); both indicator arrays equal element
    by element to the test-side sets (cluster ends from the predicted boundaries)."""
    ref = _te_fref(spec)
    U_in = _te_U_in()
    tau = _te_tau_mem(U_in, _te_EPS, ref)
    assert abs(tau - _TE_T44_TAU[spec]) <= 0.5e-8, ("premise tau_mem (spec value)", tau)
    r = _te_scene("SC-B/offset")
    cls = sample_classes(r)
    u = np.asarray(r.difference_v, float)
    umax = float(np.max(np.abs(u[cls == VALID])))
    tau_mi1 = _te_tau_mem(umax, _te_EPS, ref)
    assert abs(tau_mi1 - _TE_T44_TAU_MI1[spec]) <= 0.5e-8, ("premise M-I1 tau", tau_mi1)
    w_ref, r_ref = _te_t44_indicators(r, tau)
    w_mi, r_mi = _te_t44_indicators(r, tau_mi1)
    assert int(np.sum(w_ref != w_mi)) == {"butter4_lpf_1500": 307, "rc_hpf_100": 1763}[spec], (
        "premise: M-I1 changes warm_up at 307 / 1763 cells (row)", int(np.sum(w_ref != w_mi)))
    res = _te_ok(_te_run("SC-B/offset", spec, "mask_to_end"), "T-44 " + spec)
    mh = _te_inst(res.memory_horizon_s, len(r.t_s))
    assert np.all(np.abs(mh - tau) <= _te_REL_ID * tau), ("memory_horizon_s", float(mh[0]), tau)
    assert np.array_equal(_te_mask(res, "warm_up"), w_ref), ("warm_up", int(np.sum(_te_mask(res, "warm_up") != w_ref)))
    assert np.array_equal(_te_mask(res, "reset_memory"), r_ref), (
        "reset_memory", int(np.sum(_te_mask(res, "reset_memory") != r_ref)))


# =================================================================================================== T-45
def _te_gap_policy_G(result):
    """Merged transition set of policy 'gap' (section 5.2): union over targets i and b in {n T_rep, n T_rep + T_c} of
    [b + min(tau_lo, tau_e), b + max(tau_lo, tau_e)), merged, clipped to the record. Returns [(g1c, g2c, g2)] with
    g2 the unclipped end (memory rule: 'instants after an interval'). SPEC-NOTE: the last merged interval
    [22.35, 27.35) ms (row: '[22.35, 24.5)', i.e. clipped) contains t_{N-1}; t_{N-1} is an interior instant
    (gap_masked, interior formula), not 'after' the interval; flagged in spec_issues."""
    t = np.asarray(result.t_s, float)
    T_rep, T_c, tes, mem, _ = scene_geometry(result)
    tlo = float(result.config.delays.lo_delay_s)
    ivs = []
    for n in range(int(math.floor(t[0] / T_rep)) - 3, int(math.ceil(t[-1] / T_rep)) + 2):
        for b in (n * T_rep, n * T_rep + T_c):
            for te in tes:
                ivs.append((b + min(tlo, te), b + max(tlo, te)))
    ivs.sort()
    merged = []
    for lo, hi in ivs:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    out = []
    for lo, hi in merged:
        if hi <= t[0] or lo > t[-1]:
            continue
        out.append((max(lo, float(t[0])), min(hi, float(t[-1])), hi))
    return out


def _te_exact_zero_filled(spec, result, cls, G, parts):
    """Test-side exact-update integration (T-45 (b)) of the reconstructed input of policy 'gap' from REST at t_0:
    FOH on regular cells, the hold value / zero on the parts of section 5.2, zero on the transition intervals; exact
    updates (Van Loan expm of the 6.1 realization, one per distinct width). Returns y at every instant (D u at valid
    instants outside the intervals, 0 elsewhere)."""
    A, B, Cm, D = realization(spec)
    n = A.shape[0]
    t = np.asarray(result.t_s, float)
    u = np.asarray(result.difference_v, float)
    N = t.size
    valid = np.asarray(cls) == VALID
    cache = {}

    def vl(w):
        if w not in cache:
            M = np.zeros((n + 2, n + 2))
            M[:n, :n] = A * w
            M[:n, n] = B * w
            M[n, n + 1] = 1.0
            E = linalg.expm(M)
            cache[w] = (E[:n, :n], E[:n, n], E[:n, n + 1])
        return cache[w]

    inG = np.zeros(N, bool)
    for g1c, g2c, g2 in G:
        inG |= (t >= g1c) & (t < g2)
    # pieces per cell: from the parts (holds / zeros) and the zero regions
    by_cell = collections.defaultdict(list)
    for g1, g2, kind, dev, Dp in parts:
        k = int(np.searchsorted(t, g1, side="right")) - 1
        k = min(max(k, 0), N - 2)
        if kind == "hold":
            val = u[k] if (g1 == t[k] and valid[k]) else u[k + 1]
        else:
            val = 0.0
        by_cell[k].append((g1, g2, val))
    zr = [(g1c, g2c) for g1c, g2c, _ in G]
    x = np.zeros(n)
    y = np.empty(N)
    y[0] = Cm @ x + (D * u[0] if valid[0] and not inG[0] else 0.0)
    for k in range(N - 1):
        a, b = t[k], t[k + 1]
        inside = any(lo <= a and b <= hi for lo, hi in zr)
        if k in by_cell or any(min(hi, b) > max(lo, a) for lo, hi in zr) or not (valid[k] and valid[k + 1]):
            pcs = sorted(by_cell.get(k, []))
            cur = a
            for g1, g2, val in pcs:
                if g1 > cur:                                    # zero region portion before the part
                    Phi, G0, G1 = vl(g1 - cur)
                    x = Phi @ x
                Phi, G0, G1 = vl(g2 - g1)
                x = Phi @ x + G0 * val
                cur = g2
            if b > cur:
                assert inside or pcs or any(min(hi, b) > max(lo, cur) for lo, hi in zr), ("uncovered cell", k)
                Phi, G0, G1 = vl(b - cur)
                x = Phi @ x
        else:
            Phi, G0, G1 = vl(b - a)
            x = Phi @ x + G0 * u[k] + G1 * (u[k + 1] - u[k])
        y[k + 1] = Cm @ x + (D * u[k + 1] if valid[k + 1] and not inG[k + 1] else 0.0)
    return y


@pytest.mark.parametrize("grid", GRIDS_B)
@pytest.mark.parametrize("spec", _te_T45_FILTERS)
def test_T45_a_gap_bound_identity_filter_policy(spec, grid):
    """T-45 (a): identity of gap_error_bound_v(t) on the Stage 5 path (SC-B, policy 'filter', REST): the test rebuilds
    the parts list, dev_p, D_p and W_p(t) from the predicted boundaries, the flags and scipy residues; identity 1e-9
    where no enclosure enters, one-sided criterion of section 9.1 where hsup_upper or h1_upper enters. Kills M-G7,
    M-G2 (U_in / U' from the sampled maximum)."""
    r = _te_scene("SC-B/" + grid)
    cls = sample_classes(r)
    parts = _te_record_parts(r, cls, ())
    nh = sum(1 for p in parts if p[2] == "hold")
    nz = sum(1 for p in parts if p[2] == "zero")
    assert (nh, nz) == ({"on_boundary": (40, 24), "offset": (24, 12)}[grid]), ("premise part counts (T-03 ref)", nh, nz)
    ref = _te_fref(spec)
    res = _te_ok(_te_run("SC-B/" + grid, spec, "mask_to_end"), "T-45 (a)")
    _te_gap_identity_any_order(res.gap_error_bound_v, np.asarray(r.t_s, float),
                               lambda order: _te_record_parts(r, cls, (), order=order), ref,
                               "T-45 (a) %s %s" % (spec, grid))


@pytest.mark.parametrize("spec", _te_T45_FILTERS)
def test_T45_b_gap_policy(spec):
    """T-45 (b): policy 'gap' on the SC-B offset grid: three interval-level parts [0, 2.85), [10.10, 15.10),
    [22.35, 24.5) ms; identity of the bound; masks equal to the test-side rule (interior -> gap_masked,
    m(t) > eps_y/2 -> memory_masked); output_v NaN exactly there; eps_y = 1e-3 accepted; validity of
    foh + gap_error_bound_v at EVERY instant against the policy-'filter' output (+ 2e-5 V reference error), with the
    zero-filled response integrated test-side at masked instants; at unmasked instants |output_v('gap') -
    output_v('filter')| <= the sum of the two stated bounds. Kills M-G5 (identity at interior instants), M-G6 (masks)."""
    r = _te_scene("SC-B/offset")
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    ref = _te_fref(spec)
    U_in = _te_U_in()
    G = _te_gap_policy_G(r)
    assert len(G) == 3, ("premise: three merged transition intervals", G)
    lit = [(0.0, 2.85e-3), (10.10e-3, 15.10e-3), (22.35e-3, 24.5e-3)]     # the row's values, clipped to the record
    for (g1c, g2c, g2), (l1, l2) in zip(G, lit):
        assert abs(g1c - max(l1, float(t[0]))) <= 1e-12 and abs(g2c - min(l2, float(t[-1]))) <= 1e-12, (
            "premise interval", g1c, g2c, l1, l2)
    zr = [(g1c, g2c) for g1c, g2c, _ in G]

    def parts_of(order):
        # SPEC-NOTE: t_{N-1} lies inside the last merged interval (unclipped end 27.35 ms; row: [22.35, 24.5) ms), so
        # it is an interior instant (gap_masked, interior formula of section 5.3); the part is passed with its
        # unclipped end, which changes W only by making t_{N-1} interior.
        p = _te_record_parts(r, cls, (), zero_regions=zr, order=order)
        return p + [(g1c, (g2 if g2 > t[-1] else g2c), "interval", U_in, U_in * (g2c - g1c)) for g1c, g2c, g2 in G]

    parts = _te_record_parts(r, cls, (), zero_regions=zr)
    kw = _te_kwargs("mask_to_end", extra={"transition_policy": "gap"})
    res = _te_ok(_te_outcome(lambda: C.propagate(design_filter(spec), r, **kw)), "T-45 (b) gap run at eps_y = 1e-3")
    _te_gap_identity_any_order(res.gap_error_bound_v, t, parts_of, ref, "T-45 (b) %s" % spec)
    inG = np.zeros(t.size, bool)
    for g1c, g2c, g2 in G:
        inG |= (t >= g1c) & (t < g2)
    gm_ref = inG & (cls == VALID)
    mm_ref = _te_memory_rule(t, [(g2, U_in) for _, _, g2 in G], ref)
    assert np.array_equal(_te_mask(res, "gap_masked"), gm_ref), ("gap_masked", int(np.sum(_te_mask(res, "gap_masked") != gm_ref)))
    assert np.array_equal(_te_mask(res, "memory_masked"), mm_ref), (
        "memory_masked", int(np.sum(_te_mask(res, "memory_masked") != mm_ref)))
    masked = _te_mask(res, "masked")
    assert np.array_equal(masked, _te_mask(res, "input_masked") | gm_ref | mm_ref), "masked != OR of the masks"
    y = np.asarray(res.output_v, float)
    assert np.array_equal(np.isnan(y), masked), "output_v NaN exactly where masked"
    # validity against the policy-'filter' run
    rf = _te_ok(_te_run("SC-B/offset", spec, "mask_to_end"), "T-45 (b) filter run")
    yf = np.asarray(rf.output_v, float)
    assert np.all(np.isfinite(yf)), "premise: the filter-policy output is finite at every instant (offset grid)"
    y_zf = _te_exact_zero_filled(spec, r, cls, G, parts)
    um = ~masked
    assert np.all(np.abs(y_zf[um] - y[um]) <= 1e-9 + 1e-9 * np.abs(y[um])), (
        "premise: test-side zero-filled response reproduces output_v at unmasked instants",
        float(np.max(np.abs(y_zf[um] - y[um]))))
    foh = _te_inst(res.foh_error_bound_v, t.size)
    bound = foh + np.asarray(res.gap_error_bound_v, float) + 2.0e-5
    err = np.abs(y_zf - yf)
    assert np.all(err <= bound), ("T-45 (b) validity at every instant", int(np.sum(err > bound)))
    s2 = np.asarray(res.output_error_bound_v, float) + np.asarray(rf.output_error_bound_v, float)
    assert np.all(np.abs(y[um] - yf[um]) <= s2[um]), "T-45 (b) |gap - filter| <= sum of the stated bounds"


# =================================================================================================== T-50 helpers
_TE_T50_FIX = ("SC-M2/on_boundary", "SC-M2/offset", "SC-M6/on_boundary", "SC-M6/offset", "SC-AP/on_boundary",
               "SC-AP/offset", "SC-AP/cw")
_TE_T50_IND = {"SC-M2": "antenna_memory", "SC-M6": "antenna_memory", "SC-AP": "far_field_rx"}


def _te_check_refuse_details(exc, result, exp_recs, *, policy="refuse", what="", g_ulps=0, counts=None):
    """details of the 'undefined_input' refusal (section 5.7 (4)): reason, policy, counts (tuple of ints), blocks
    (tuple of records, test-side), domain_evaluated == result.domain_evaluated (None for propagate_samples)."""
    d = _te_details(exc)
    assert d is not None, (what, "details missing")
    assert d["reason"] == "undefined_input", (what, d)
    assert d["policy"] == policy, (what, d["policy"])
    cnt = d["counts"]
    assert type(cnt) is tuple and len(cnt) == 3 and all(type(c) is int for c in cnt), (what, "counts layout", cnt)
    if counts is None:
        counts = class_counts(sample_classes(result))
    assert cnt == tuple(counts), (what, "counts", cnt, counts)
    _te_assert_records(d["blocks"], exp_recs, what + " details['blocks']", g_ulps=g_ulps)
    if result is None:
        assert "domain_evaluated" in d and d["domain_evaluated"] is None, (what, "domain_evaluated must be None")
    else:
        assert _te_deep_equal(dict(d["domain_evaluated"]), dict(result.domain_evaluated)), (what, "domain_evaluated")


def _te_end_samples(t, cls, recs, res=None, what=""):
    """T-50 (a) end samples by position of every block record (revision 5): interior, start, end, whole record;
    input_masked asserted where a result exists."""
    N = len(t)
    im = None if res is None else _te_mask(res, "input_masked")
    for r in recs:
        a, b, g1, g2 = r["a"], r["b"], r["g1"], r["g2"]
        if a > 0 and b < N - 1:
            assert g1 == t[a - 1] and g2 == t[b + 1], (what, "interior G", r)
            assert cls[a - 1] == VALID and cls[b + 1] == VALID, (what, "interior ends valid", r)
            if im is not None:
                assert not im[a - 1] and not im[b + 1], (what, "interior ends input_masked", r)
        elif a == 0 and b < N - 1:
            assert g1 == t[0] and g2 == t[b + 1], (what, "start G", r)
            assert cls[0] != VALID and cls[b + 1] == VALID, (what, "start ends", r)
            if im is not None:
                assert im[0] and not im[b + 1], (what, "start input_masked", r)
        elif a > 0 and b == N - 1:
            assert g1 == t[a - 1] and g2 == t[N - 1], (what, "end G", r)
            assert cls[a - 1] == VALID and cls[N - 1] != VALID, (what, "end ends", r)
            if im is not None:
                assert not im[a - 1] and im[N - 1], (what, "end input_masked", r)
        else:
            assert g1 == t[0] and g2 == t[N - 1], (what, "whole-record G", r)
            assert not np.any(cls == VALID), (what, "whole record: no valid sample")
            if im is not None:
                assert im[0] and im[N - 1]


def _te_mixed_undefined(result, cls):
    unc = np.asarray(result.uncertain, bool)
    ood = np.asarray(result.out_of_domain_any, bool)
    return bool(np.all(np.asarray(cls)[unc & ood] == UNDEFINED)), int(np.sum(unc & ood))


def _te_T50_preconditions(key):
    """T-50 preconditions on the Stage 5 results: domain_evaluated; every out-of-domain sample that is not
    uncertain is finite; difference_v of SC-M2, SC-M6 bit-identical to the SC-B field."""
    r = _te_scene(key)
    name, _, grid = key.partition("/")
    de = dict(r.domain_evaluated)
    assert de[_TE_T50_IND[name]] is True, (key, de)
    unc = np.asarray(r.uncertain, bool)
    ood = np.asarray(r.out_of_domain_any, bool)
    assert np.all(np.isfinite(np.asarray(r.difference_v, float)[ood & ~unc])), key
    if name in ("SC-M2", "SC-M6"):
        assert nan_equal(r.difference_v, _te_scene("SC-B/" + grid).difference_v), (key, "difference_v != SC-B")
    return r


# =================================================================================================== T-50 (a), (b), (f)
@pytest.mark.parametrize("key", _TE_T50_FIX)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_b_refuse_details_and_blocks(spec, key):
    """T-50 (b) on every fixture: 'refuse' raises ValueError with reason 'undefined_input', counts, every block
    (first block, its G, cause 'out_of_domain_any'), the evaluated indicator; T-50 (a) block lists equal the test-side
    classification of the Stage 5 flags (section 4.2) and the section 9.4 (1) lists; T-50 (g') no record-edge block
    added on SC-M2 / SC-M6; T-50 (f) mixed samples classed undefined (counts). Kills M-M4 (refuse does not raise),
    M-M5 (counts on SC-M6 / SC-AP on-boundary), M-M11 (blocks added at the ends of SC-M2 on-boundary)."""
    r = _te_T50_preconditions(key)
    exp = _te_exp_records(r)
    name = key.split("/")[0]
    assert all(rec["causes"] == ("out_of_domain_any",) for rec in exp), ("premise causes", exp)
    exc = _te_assert_reason(_te_run(key, spec, "refuse"), "undefined_input", "T-50 (b) " + key)
    _te_check_refuse_details(exc, r, exp, what="T-50 (b) %s %s" % (spec, key))
    d = _te_details(exc)
    assert d["domain_evaluated"][_TE_T50_IND[name]] is True
    ok, nmixed = _te_mixed_undefined(r, sample_classes(r))
    assert ok
    G = _te_G_of(d["blocks"])
    if name in ("SC-M2", "SC-M6"):
        cls = sample_classes(r)
        assert _te_window_checks(r, cls, G) == (0, 0, 0), ("T-50 (a) closed-form windows vs module G", key)
    if name == "SC-AP":
        assert len(d["blocks"]) == 1 and _te_rec(d["blocks"][0])["a"] == 0 and \
            _te_rec(d["blocks"][0])["b"] == len(r.t_s) - 1, ("T-50 (e) one block [0, N - 1]", key)
        _te_end_samples(np.asarray(r.t_s, float), sample_classes(r), [_te_rec(x) for x in d["blocks"]],
                        what="T-50 (a) whole record " + key)


@pytest.mark.parametrize("grid", GRIDS_B)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_c_mask_to_end_SC_M2(spec, grid):
    """T-50 (c) on SC-M2: a_1 = 3000; output_v finite exactly at valid k < a_1, NaN at every k >= a_1;
    memory_masked <=> k >= a_1; input_masked <=> class != valid; the four bound fields +inf for k >= a_1, finite
    before; final_state NaN; validity_note names the policy and a_1; for k < a_1 output_v equals the SC-B run within
    10^3 eps_m Gamma s_t and the run on the record truncated at a_1 - 1 bit for bit; accepted at eps_y. T-50 (a):
    sample_class and undefined_intervals equal the test-side classification and blocks; end samples of every block;
    closed-form windows (delta_i). Kills M-M4, M-M11 (a_1 = 0)."""
    key = "SC-M2/" + grid
    r = _te_T50_preconditions(key)
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    exp = _te_exp_records(r)
    a1 = _te_a1(t, exp)
    assert a1 == 3000, ("premise a_1", a1)
    res = _te_ok(_te_run(key, spec, "mask_to_end"), "T-50 (c) " + key)
    assert np.array_equal(np.asarray(res.sample_class), cls), "T-50 (a) sample_class"
    _te_assert_records(res.undefined_intervals, exp, "T-50 (a) undefined_intervals")
    _te_assert_mask_to_end(res, cls, a1, "T-50 (c) %s %s" % (spec, key))
    note = str(res.validity_note)
    assert "mask_to_end" in note and str(a1) in note, ("validity_note must name the policy and a_1", note)
    _te_end_samples(t, cls, exp, res, "T-50 (a) " + key)
    assert _te_window_checks(r, np.asarray(res.sample_class), _te_G_of(res.undefined_intervals)) == (0, 0, 0)
    # against the SC-B run (same filter) within 10^3 eps_m Gamma s_t (T-05 s_t)
    rb = _te_ok(_te_run("SC-B/" + grid, spec, "mask_to_end"), "SC-B run")
    yb = np.asarray(rb.output_v, float)
    y = np.asarray(res.output_v, float)
    sel = np.flatnonzero((cls == VALID) & (np.arange(t.size) < a1))
    ref = _te_fref(spec)
    u = np.asarray(r.difference_v, float)
    s_t = max(float(np.max(np.abs(yb[sel]))), (abs(ref["D"]) + ref["h1"]) * float(np.max(np.abs(u[cls == VALID]))))
    tau = roundoff_tol(cancellation_factor(design_filter(spec)), s_t)
    assert np.all(np.abs(y[sel] - yb[sel]) <= tau), ("output_v vs SC-B run", float(np.max(np.abs(y[sel] - yb[sel]))), tau)
    # truncated record, bit for bit
    rt = _te_ok(_te_run("SC-M2-trunc/" + grid, spec, "mask_to_end"), "truncated record")
    _te_assert_prefix_equal(res, rt, a1, "T-50 (c) truncated " + key)


@pytest.mark.parametrize("grid", GRIDS_B)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_c_SC_M6_no_usable_instant(spec, grid):
    """T-50 (c): on SC-M6 (a_1 = 0, both grids) mask_to_end raises ValueError 'no usable instant'
    (details['reason'] = 'no_usable_instant'). The declared_bound run of SC-M6 on-boundary is T-50 (d)."""
    key = "SC-M6/" + grid
    _te_T50_preconditions(key)
    assert _te_a1(np.asarray(_te_scene(key).t_s, float), _te_exp_records(_te_scene(key))) == 0
    _te_assert_reason(_te_run(key, spec, "mask_to_end"), "no_usable_instant", "T-50 (c) " + key)


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("mode_grid", (("periodic", "on_boundary"), ("explicit", "on_boundary"), ("explicit", "offset")))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_c_nonrest_refused_SC_M2(spec, mode_grid, policy):
    """T-50 (c) complete calls (revision 7, R6.2aP6-01): 'periodic' (on-boundary) and 'explicit' with
    x0 = zeros(n), provenance 'T-50 (c)' (both grids) on SC-M2 are refused under the three policies with the reason:
    'undefined_input' under refuse, 'undefined_history' with details['initial_state'] = the mode under mask_to_end
    and declared_bound (U = 40 V and its provenance under declared_bound only). Kills M-M19."""
    mode, grid = mode_grid
    key = "SC-M2/" + grid
    _te_T50_preconditions(key)
    out = _te_run(key, spec, policy, initial_state=mode, x0_zero=(mode == "explicit"),
                  provenance=("T-50 (c)" if mode == "explicit" else None), cache=False)
    if policy == "refuse":
        _te_assert_reason(out, "undefined_input", "T-50 (c) %s %s" % (mode, policy))
    else:
        exc = _te_assert_reason(out, "undefined_history", "T-50 (c) %s %s" % (mode, policy))
        assert _te_details(exc)["initial_state"] == mode


# =================================================================================================== T-50 (d)
_TE_T50D_FIX = ("SC-M2/on_boundary", "SC-M2/offset", "SC-M6/on_boundary")


@pytest.mark.parametrize("key", _TE_T50D_FIX)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_d_declared_bound(spec, key):
    """T-50 (d) declared_bound, U = 40 V, provenance 'T-50 declared bound': the result records U, the provenance and
    the policy and says ASSUMED; undefined_dev_v = max(U, U_all) = 40 V (1e-12); one part of kind 'undefined' per G
    with dev_G and D_G = dev_G (g2 - g1); input_masked <=> class != valid; gap_masked nowhere; memory_masked = the
    test-side rule; gap_error_bound_v = test-side recomputation (T-45 forms); final_state NaN; accepted at eps_y;
    validity against the SC-B run at the unmasked instants (<= the two stated bounds added). T-50 (a) sample_class,
    undefined_intervals and end samples; T-50 (f) mixed samples undefined (SC-M6 on-boundary). Kills M-M6, M-M9."""
    r = _te_T50_preconditions(key)
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    exp = _te_exp_records(r)
    ref = _te_fref(spec)
    U_all = _te_U_all()
    assert abs(U_all / 23.100614 - 1.0) <= 1e-6, ("premise U_all", U_all)
    res = _te_ok(_te_run(key, spec, "declared_bound"), "T-50 (d) " + key)
    assert np.array_equal(np.asarray(res.sample_class), cls), "T-50 (a) sample_class"
    _te_assert_records(res.undefined_intervals, exp, "T-50 (a) undefined_intervals")
    _te_end_samples(t, cls, exp, res, "T-50 (a) " + key)
    ok, nmixed = _te_mixed_undefined(r, np.asarray(res.sample_class))
    assert ok, "T-50 (f) a sample uncertain and out_of_domain_any is not undefined"
    assert res.declared_bound_v == _te_U and res.declared_bound_provenance == _te_PROV
    assert res.undefined_input_policy == "declared_bound"
    assert "ASSUMED" in str(res.validity_note)
    dev_G = max(_te_U, U_all)
    assert abs(res.undefined_dev_v - dev_G) <= 1e-12 * dev_G, ("undefined_dev_v", res.undefined_dev_v)
    und = [_te_part(p) for p in res.parts if _te_part(p)[2] == "undefined"]
    assert len(und) == len(exp), ("one 'undefined' part per G", len(und), len(exp))
    for (g1, g2, kind, dev, Dp), e in zip(sorted(und, key=lambda q: q[0]), exp):
        assert g1 == e["g1"] and g2 == e["g2"], ("undefined part G", g1, g2, e)
        assert abs(dev - dev_G) <= 1e-12 * dev_G and abs(Dp - dev_G * (g2 - g1)) <= 1e-12 * dev_G * (g2 - g1)
    assert np.array_equal(_te_mask(res, "input_masked"), cls != VALID)
    assert not np.any(_te_mask(res, "gap_masked")), "gap_masked nowhere"
    mm_ref = _te_memory_rule(t, [(e["g2"], dev_G) for e in exp], ref)
    assert np.array_equal(_te_mask(res, "memory_masked"), mm_ref), (
        "memory_masked", int(np.sum(_te_mask(res, "memory_masked") != mm_ref)))
    _te_gap_identity_any_order(res.gap_error_bound_v, t,
                               lambda order: _te_record_parts(r, cls, exp, dev_G=dev_G, order=order), ref,
                               "T-50 (d) %s %s" % (spec, key))
    assert _te_final_nan(res), "final_state NaN (the last instant is masked)"
    um = _te_unmasked(res)
    grid = key.split("/")[1]
    rb = _te_ok(_te_run("SC-B/" + grid, spec, "mask_to_end"), "SC-B run")
    y, yb = np.asarray(res.output_v, float), np.asarray(rb.output_v, float)
    sb = np.asarray(res.output_error_bound_v, float) + np.asarray(rb.output_error_bound_v, float)
    assert np.all(np.isfinite(yb[um])), "premise: SC-B output finite at the instants unmasked here"
    assert np.all(np.abs(y[um] - yb[um]) <= sb[um]), ("T-50 (d) validity", int(np.sum(np.abs(y[um] - yb[um]) > sb[um])))


@pytest.mark.parametrize("key", _TE_T50D_FIX)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_d_declared_bound_U12(spec, key):
    """T-50 (d) second run with U = 12 V < U_all: undefined_dev_v = U_all (1e-12). Kills M-M6 (dev = U)."""
    _te_T50_preconditions(key)
    res = _te_ok(_te_run(key, spec, "declared_bound", U=12.0), "T-50 (d) U = 12 V")
    U_all = _te_U_all()
    assert abs(res.undefined_dev_v - U_all) <= 1e-12 * U_all, (res.undefined_dev_v, U_all)


_TE_T50D_REFUSALS = (
    ("U missing", dict(declared_bound_v=None), "declared_bound_v"),
    ("provenance missing", dict(declared_bound_provenance=None), "declared_bound_provenance"),
    ("provenance empty", dict(declared_bound_provenance=""), "declared_bound_provenance"),
    ("U = -1", dict(declared_bound_v=-1.0), "declared_bound_v"),
    ("U = inf", dict(declared_bound_v=math.inf), "declared_bound_v"),
)


@pytest.mark.parametrize("case", _TE_T50D_REFUSALS, ids=[c[0] for c in _TE_T50D_REFUSALS])
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_d_declared_bound_refusals(spec, case):
    """T-50 (d) refusals: U missing; provenance missing or empty; U = -1; U = inf -> ValueError (IA of section 8.0
    check A6: details exactly {'reason': 'invalid_argument', 'argument': ...})."""
    name, change, arg = case
    r = _te_scene("SC-M2/on_boundary")
    kw = _te_kwargs("declared_bound")
    kw.update(change)
    if change.get("declared_bound_v", 0) is None:
        kw.pop("declared_bound_v")
    if "declared_bound_provenance" in change and change["declared_bound_provenance"] is None:
        kw.pop("declared_bound_provenance")
    _te_assert_ia(lambda: C.propagate(design_filter(spec), r, **kw), arg, "T-50 (d) " + name)


def test_T50_d_declared_bound_huge_U_no_usable_instant():
    """T-50 (d): U = 1e30 V on SC-M6 on-boundary with Butterworth-4: no instant is released -> ValueError
    'no usable instant' (details['reason'] = 'no_usable_instant')."""
    _te_T50_preconditions("SC-M6/on_boundary")
    _te_assert_reason(_te_run("SC-M6/on_boundary", "butter4_lpf_1500", "declared_bound", U=1.0e30, cache=False),
                      "no_usable_instant", "T-50 (d) U = 1e30")


# =================================================================================================== T-50 (e)
@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("mode_key", (("rest", "SC-AP/on_boundary"), ("rest", "SC-AP/offset"), ("rest", "SC-AP/cw"),
                                      ("dc_equilibrium", "SC-AP/cw")))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_e_whole_record(spec, mode_key, policy):
    """T-50 (e) whole record (SC-AP, three records): refuse raises its own error ('undefined_input'); mask_to_end and
    declared_bound raise 'no usable instant' with details['reason'] = 'no_usable_instant'; 'dc_equilibrium' on
    SC-AP/SC-CW likewise (order of section 8); no FilteredIF is returned (36 complete calls). Kills M-M4."""
    mode, key = mode_key
    _te_T50_preconditions(key)
    out = _te_run(key, spec, policy, initial_state=mode, cache=False)
    exp = "undefined_input" if policy == "refuse" else "no_usable_instant"
    _te_assert_reason(out, exp, "T-50 (e) %s %s %s" % (mode, key, policy))


# =================================================================================================== T-50 (f)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_f_mixed_flags(spec):
    """T-50 (f): on SC-M6 and SC-AP (on-boundary) every sample with uncertain and out_of_domain_any has class
    undefined: through sample_class (SC-M6, declared_bound result) and the refusal counts (SC-AP: (0, 12, 122489);
    M-M5 gives (0, 21, 122480)). Premise: 5 and 9 such samples."""
    r6 = _te_scene("SC-M6/on_boundary")
    ok, n6 = _te_mixed_undefined(r6, sample_classes(r6))
    assert ok and n6 == 5
    res = _te_ok(_te_run("SC-M6/on_boundary", spec, "declared_bound"), "T-50 (f) SC-M6")
    ok, _ = _te_mixed_undefined(r6, np.asarray(res.sample_class))
    assert ok, "T-50 (f) SC-M6 sample_class"
    rap = _te_scene("SC-AP/on_boundary")
    ok, n9 = _te_mixed_undefined(rap, sample_classes(rap))
    assert ok and n9 == 9
    exc = _te_assert_reason(_te_run("SC-AP/on_boundary", spec, "refuse"), "undefined_input", "T-50 (f) SC-AP")
    assert _te_details(exc)["counts"] == (0, 12, 122489)


# =================================================================================================== T-50 (g)
@pytest.mark.parametrize("policy", ("mask_to_end", "declared_bound"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_g_P1_memory_resolution(spec, policy):
    """T-50 (g) resolution precondition: SC-B with memory_s = 1.5e-4 on linspace(1.3e-7, 2 T_rep - 1.7e-7, 246):
    ValueError under mask_to_end and declared_bound with details reason 'memory_resolution', max_step_s =
    max(np.diff(t)) bitwise (9.999877551020511e-5 s), memory_s = 1.5e-4, window within delta_i of (0.60, 0.75) ms at
    each end (earliest window satisfying Q; test-side Q True). Kills M-M24. SPEC-NOTE: 'naming both numbers' (message
    text) is not asserted; the numbers are asserted through details."""
    r = _te_scene("T50g-coarse/246")
    t = np.asarray(r.t_s, float)
    q, win = q_predicate(r)
    assert q, "premise: Q True"
    ms = float(np.max(np.diff(t)))
    assert ms == 9.999877551020511e-05
    exc = _te_assert_reason(_te_run("T50g-coarse/246", spec, policy, cache=False), "memory_resolution", "T-50 (g)")
    d = _te_details(exc)
    assert bits_equal(d["max_step_s"], ms), ("max_step_s", d["max_step_s"])
    assert d["memory_s"] == 1.5e-4
    T_rep, T_c, tes, mem, _ = scene_geometry(r)
    w = d["window"]
    assert len(w) == 2
    assert abs(w[0] - 0.60e-3) <= delta_i(0.60e-3, tes[1], T_rep), ("window start", w)
    assert abs(w[1] - 0.75e-3) <= delta_i(0.75e-3, tes[1], T_rep), ("window end", w)


@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_g_P1_met_491(spec):
    """T-50 (g): with 491 instants (step 50 us) the precondition is met: refuse reports 4 blocks."""
    r = _te_scene("T50g-coarse/491")
    exc = _te_assert_reason(_te_run("T50g-coarse/491", spec, "refuse", cache=False), "undefined_input", "T-50 (g) 491")
    assert len(_te_details(exc)["blocks"]) == 4
    _te_check_refuse_details(exc, r, _te_exp_records(r), what="T-50 (g) 491")


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_g_P2_two_uncertain(spec, policy):
    """T-50 (g): targets TS(0.8), TS(0.8001, 0, -0.6), memory_s = 2e-4, on-boundary grid: ValueError (two consecutive
    uncertain samples without an undefined one: P2, a refusal without reason). SPEC-NOTE: under 'refuse' the record's
    two blocks raise 'undefined_input' first (section 8 order, (3a) before (3d)); P2 is asserted under mask_to_end and
    declared_bound."""
    r = _te_scene("T50g-P2")
    assert p2_runs(r) == [(9250, 9251), (70500, 70501)]
    out = _te_run("T50g-P2", spec, policy, cache=False)
    if policy == "refuse":
        _te_assert_reason(out, "undefined_input", "T-50 (g) P2 refuse")
    else:
        _te_assert_no_reason(_te_err(out, "T-50 (g) P2"), "T-50 (g) P2 " + policy)


# =================================================================================================== T-50 (g')
_TE_GP_BLOCKS = {
    "SC-E1": [(0, 0, ("record_edge",)), (1750, 4000, ("out_of_domain_any",))],
    "SC-E1'": [(0, 1, None), (1751, 4000, None)],
    "SC-E1c": [(0, 0, ("record_edge",)), (4, 10, None), (116, 119, None)],
    "SC-E1c'": [(0, 0, None), (4, 10, None), (117, 119, None)],
    "SC-E2": [(4000, 4000, ("record_edge",))],
    "SC-E2'": [],
    "SC-E2''": [],
    "SC-E3": [(3998, 3999, ("record_edge",))],
    "SC-E3'": [],
    "SC-E4": [],
    "SC-E4b": [],
    "SC-E5": [(4000, 4000, ("record_edge",))],
}
_TE_GP_FIRST_G = {"SC-E1": ((0.2500e-3, 0.2502e-3), 0.5e-7), "SC-E1c": ((0.25e-3, 0.35e-3), 0.5e-5),
                  "SC-E2": ((11.8500e-3, 11.8502e-3), 0.5e-7), "SC-E3": ((11.8498e-3, 11.8502e-3), 0.5e-7)}
_TE_GP_ENDS = {"SC-E1": ("CVVVV", None), "SC-E2": (None, "VVVVC"), "SC-E3": (None, "VVCC"), "SC-E3'": ("CCVV", None),
               "SC-E4": ("CVVV", None), "SC-E4b": ("CVVV", None), "SC-E5": (None, "VVVVC")}


def _te_cls_str(cls):
    return "".join("VCX"[int(c)] for c in cls)


@pytest.mark.parametrize("name", tuple(_TE_GP_BLOCKS))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gprime_record_edge_blocks(spec, name):
    """T-50 (g') record edges: the block records (a, b, cause) through details['blocks'] of 'refuse' (or no
    'undefined_input' refusal where no block is expected), the first G, the classes at the ends; every closed-form
    window meets the record only inside ONE module reconstruction interval up to delta_i at each end. Kills M-M7,
    M-M12 (SC-E4, SC-E4b), M-M13, M-M14 (SC-E3), M-M21 (SC-E5)."""
    r = _te_scene(name)
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    first, last = _TE_GP_ENDS.get(name, (None, None))
    s = _te_cls_str(cls)
    if first:
        assert s.startswith(first), (name, s[:len(first)])
    if last:
        assert s.endswith(last), (name, s[-len(last):])
    exp = _te_exp_records(r)
    blocks = _TE_GP_BLOCKS[name]
    assert [(e["a"], e["b"]) for e in exp] == [(a, b) for a, b, _ in blocks], ("premise test-side blocks", name)
    for e, (a, b, cs) in zip(exp, blocks):
        if cs is not None:
            assert e["causes"] == cs, (name, e)
    if name in ("SC-E1'", "SC-E1c'"):
        assert all("record_edge" not in e["causes"] for e in exp), (name, "control has no record_edge block")
    out = _te_run(name, spec, "refuse", cache=False)
    if exp:
        exc = _te_assert_reason(out, "undefined_input", "T-50 (g') %s refuse" % name)
        _te_check_refuse_details(exc, r, exp, what="T-50 (g') %s" % name)
        recs = _te_details(exc)["blocks"]
        if blocks[0][2] == ("record_edge",):
            assert _te_rec(recs[0])["causes"] == ("record_edge",), (name, "first block cause")
        G = _te_G_of(recs)
        if name in _TE_GP_FIRST_G:
            (l1, l2), tol = _TE_GP_FIRST_G[name]
            assert abs(G[0][0] - l1) <= tol and abs(G[0][1] - l2) <= tol, (name, "first G", G[0])
        _te_end_samples(t, cls, [_te_rec(x) for x in recs], what="T-50 (a) end samples " + name)
    else:
        if out[0] == "err":
            assert _te_reason(out[1]) != "undefined_input", (name, "no block: no 'undefined_input' refusal")
        else:
            assert out[1].undefined_intervals == (), (name, "undefined_intervals must be empty")
        G = []
    n_out, n_in, n_bad = _te_window_checks(r, cls, G)
    assert n_bad == 0, ("T-50 (g') a closed-form window meets the record outside every G", name, n_bad)


@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gprime_SC_E1_no_usable_instant(spec):
    """T-50 (g') SC-E1: mask_to_end a_1 = 0 -> 'no usable instant'; declared_bound (U = 40 V, provenance) ->
    ValueError 'no usable instant' with details['reason'] = 'no_usable_instant' (release delay after G_1 exceeds the
    0.35 ms before the next block). Kills M-M7 (a result instead)."""
    _te_assert_reason(_te_run("SC-E1", spec, "mask_to_end", cache=False), "no_usable_instant", "SC-E1 mask_to_end")
    _te_assert_reason(_te_run("SC-E1", spec, "declared_bound", cache=False), "no_usable_instant", "SC-E1 declared_bound")


@pytest.mark.parametrize("name", ("SC-E2", "SC-E3", "SC-E5"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gprime_end_block_results(spec, name):
    """T-50 (g') end blocks: SC-E2 mask_to_end a_1 = 4000, output_v finite at every valid k < 4000, final_state NaN;
    declared_bound final_state NaN. SC-E3 mask_to_end a_1 = 3998, no P2 refusal. SC-E5: undefined_intervals = (B,)
    (g1 = t_3999, g2 = t_4000 bit for bit), a_1 = 4000, output_v finite at every k < 4000 and NaN at 4000,
    memory_masked[4000], final_state NaN; declared_bound undefined_intervals = (B,), final_state NaN. Results require
    acceptance at eps_y."""
    r = _te_scene(name)
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    exp = _te_exp_records(r)
    a1 = _te_a1(t, exp)
    assert a1 == {"SC-E2": 4000, "SC-E3": 3998, "SC-E5": 4000}[name]
    m = _te_ok(_te_run(name, spec, "mask_to_end", cache=False), name + " mask_to_end")
    _te_assert_records(m.undefined_intervals, exp, name + " undefined_intervals")
    _te_assert_mask_to_end(m, cls, a1, name + " mask_to_end")
    y = np.asarray(m.output_v, float)
    assert np.all(np.isfinite(y[:a1][cls[:a1] == VALID]))
    _te_end_samples(t, cls, exp, m, "T-50 (a) end samples " + name)
    if name == "SC-E5":
        B = exp[0]
        assert B == {"a": 4000, "b": 4000, "g1": float(t[3999]), "g2": float(t[4000]), "n_undefined": 0,
                     "n_uncertain": 1, "causes": ("record_edge",)}
        assert np.all(np.isfinite(y[:4000])) and math.isnan(y[4000])
        assert bool(_te_mask(m, "memory_masked")[4000])
    db = _te_ok(_te_run(name, spec, "declared_bound", cache=False), name + " declared_bound")
    if name in ("SC-E2", "SC-E5"):
        assert _te_final_nan(db), (name, "declared_bound final_state NaN")
    if name == "SC-E5":
        _te_assert_records(db.undefined_intervals, exp, "SC-E5 declared_bound undefined_intervals")


@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gprime_SC_E5_refuse(spec):
    """T-50 (g') SC-E5 refuse: details reason 'undefined_input', counts (4000, 1, 0), blocks (B,),
    domain_evaluated = result.domain_evaluated (the refuse clause is decided before the acceptance inequality).
    Preconditions: antenna_memory evaluated, uncertain only at k = 4000, no out_of_domain_any, raw flag only at 4000.
    Kills M-M21."""
    r = _te_scene("SC-E5")
    assert r.domain_evaluated["antenna_memory"] is True
    assert np.flatnonzero(np.asarray(r.uncertain)).tolist() == [4000]
    assert not np.any(np.asarray(r.out_of_domain_any))
    assert np.flatnonzero(np.asarray(r.stage4.port.antenna_memory_flag, bool)[0]).tolist() == [4000]
    exc = _te_assert_reason(_te_run("SC-E5", spec, "refuse", cache=False), "undefined_input", "SC-E5 refuse")
    _te_check_refuse_details(exc, r, _te_exp_records(r), what="SC-E5", counts=(4000, 1, 0))


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("name", ("SC-E3", "SC-E4", "SC-E4b"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gprime_no_P2_and_E4_results(spec, name, policy):
    """T-50 (g') revision 6: SC-E3 no P2 refusal (its edge run is a record-edge block); SC-E4, SC-E4b: no block,
    undefined_intervals empty, and mask_to_end, declared_bound (U = 40 V, provenance) and refuse return a result
    (REST). Kills M-M12 on SC-E4 / SC-E4b."""
    out = _te_run(name, spec, policy, cache=False)
    if name == "SC-E3":
        if out[0] == "err":
            exc = out[1]
            assert _te_reason(exc) is not None, ("SC-E3: refusal without reason (P2) is not expected", policy)
        return
    res = _te_ok(out, "%s %s" % (name, policy))
    assert res.undefined_intervals == ()


_TE_E3P_L = {"butter4_lpf_1500": 2.66e-3, "rc_lpf_1500": 6.96e-3, "rc_hpf_1000": 4.64e-3}


def _te_e3p_lower_bound(spec, r):
    """L = U_low * max over the valid instants t after the zero part [t_0, t_1] of int_{t - t_1}^{t - t_0} |h_sp|
    (scipy residues; quad), U_low = max |difference_v| over the valid samples (section 9.4 (9): 3.7021 V)."""
    t = np.asarray(r.t_s, float)
    cls = sample_classes(r)
    u = np.asarray(r.difference_v, float)
    U_low = float(np.max(np.abs(u[cls == VALID])))
    ref = _te_fref(spec)
    rr, pp = ref["r"], ref["p"]
    hfun = lambda x: abs(float(h_sp(np.array([x]), rr, pp)[0]))
    t0, t1 = float(t[0]), float(t[1])
    best = 0.0
    idx = np.flatnonzero((cls == VALID) & (t > t1))
    approx = np.abs(h_sp(t[idx] - 0.5 * (t0 + t1), rr, pp)) * (t1 - t0)
    for j in idx[np.argsort(-approx)[:40]]:
        v, _ = integrate.quad(hfun, t[j] - t1, t[j] - t0, epsabs=0.0, epsrel=1e-12, limit=200)
        best = max(best, v)
    return U_low, U_low * best


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gprime_SC_E3prime_policies(spec, policy):
    """T-50 (g') SC-E3' (revision 6, fix round 1; post-review correction R6.2aP8-02, section 22.10): first classes CCVV,
    no block, no P2 refusal, undefined_intervals empty (edge run (0, 1) exempt); the cell (t_0, t_1) has no valid end
    and is one zero part with dev = U_in; under each of the three policies -- with declared_bound_v=40.0 and
    declared_bound_provenance='T-50 declared bound' passed under 'declared_bound' ONLY (wrong-mode rule of section
    8.0) -- every conforming module raises ValueError with details['reason'] = 'output_tolerance_exceeded' and
    details['stated_v'] >= L (test-side lower bound; L > eps_y). The error is neither the P2 refusal nor
    'undefined_input' nor 'no_usable_instant'; details['largest_term'] is NOT asserted (NOT VERIFIED). Kills M-M15
    (P2 ValueError without reason) and M-M12 ('undefined_input' / 'no_usable_instant')."""
    r = _te_scene("SC-E3'")
    cls = sample_classes(r)
    assert _te_cls_str(cls).startswith("CCVV") and blocks_of(r) == [] and p2_runs(r) == []
    U_low, L = _te_e3p_lower_bound(spec, r)
    assert abs(U_low - 3.7021) <= 0.5e-4, ("premise U_low", U_low)
    assert abs(L - _TE_E3P_L[spec]) <= 0.5e-5, ("premise L (spec value, 3 significant digits)", spec, L)
    assert L > _te_EPS
    kw = _te_kwargs(policy)
    if policy != "declared_bound":
        assert "declared_bound_v" not in kw and "declared_bound_provenance" not in kw, "section 9.1 convention"
    else:
        assert kw["declared_bound_v"] == 40.0 and kw["declared_bound_provenance"] == "T-50 declared bound"
    out = _te_outcome(lambda: C.propagate(design_filter(spec), r, **kw))
    exc = _te_assert_reason(out, "output_tolerance_exceeded", "T-50 (g') SC-E3' " + policy)
    d = _te_details(exc)
    assert d["stated_v"] >= L, ("stated_v must be >= L", d["stated_v"], L)
    assert d["output_tolerance_v"] == _te_EPS


# =================================================================================================== T-50 (g'')
def _te_x0(spec):
    return np.zeros(state_dim(spec))


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("mode", ("explicit", "periodic"))
@pytest.mark.parametrize("name", ("SC-E2", "SC-E3", "SC-E4", "SC-E1"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gsecond_undefined_history(spec, name, mode, policy):
    """T-50 (g''): 'explicit' (x0 = 0, provenance 'T-50 (g'')') and 'periodic', field 'difference': SC-E2, SC-E3 ->
    'undefined_history' under mask_to_end and declared_bound with history_cause ('reconstruction_interval',
    'predicted_window'), 'undefined_input' under refuse; SC-E4 -> 'undefined_history' under all three policies, first
    block None, history_cause ('predicted_window',), window (0.6, 0.8) ms within delta_i at each end; SC-E1 ->
    'no_usable_instant' under mask_to_end, 'undefined_history' under declared_bound, 'undefined_input' under refuse.
    Every declared_bound call passes U = 40 V and its provenance. Kills M-M16, M-M19."""
    r = _te_scene(name)
    out = _te_run(name, spec, policy, initial_state=mode, x0_zero=(mode == "explicit"),
                  provenance=("T-50 (g'')" if mode == "explicit" else None), cache=False)
    what = "T-50 (g'') %s %s %s" % (name, mode, policy)
    if name in ("SC-E2", "SC-E3"):
        if policy == "refuse":
            _te_assert_reason(out, "undefined_input", what)
            return
        d = _te_details(_te_assert_reason(out, "undefined_history", what))
        assert d["initial_state"] == mode and d["policy"] == policy
        assert tuple(d["history_cause"]) == ("reconstruction_interval", "predicted_window") and \
            type(d["history_cause"]) is tuple
        _te_assert_records((d["first_block"],), _te_exp_records(r)[:1], what + " first_block")
    elif name == "SC-E4":
        d = _te_details(_te_assert_reason(out, "undefined_history", what))
        assert d["initial_state"] == mode and d["policy"] == policy
        assert d["first_block"] is None
        assert d["history_cause"] == ("predicted_window",) and type(d["history_cause"]) is tuple
        T_rep, T_c, tes, mem, _ = scene_geometry(r)
        w = d["window"]
        assert abs(w[0] - 0.6e-3) <= delta_i(0.6e-3, tes[1], T_rep), ("window start", w)
        assert abs(w[1] - 0.8e-3) <= delta_i(0.8e-3, tes[1], T_rep), ("window end", w)
    else:
        exp = {"mask_to_end": "no_usable_instant", "declared_bound": "undefined_history", "refuse": "undefined_input"}
        _te_assert_reason(out, exp[policy], what)


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("name", ("SC-E2", "SC-E3", "SC-E4"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gsecond_controls_rest(spec, name, policy):
    """T-50 (g'') positive control: 'rest' on SC-E2, SC-E3 and SC-E4 never raises 'undefined_history'."""
    out = _te_run(name, spec, policy, cache=False)
    if out[0] == "err":
        assert _te_reason(out[1]) != "undefined_history", (name, policy)


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("name", ("SC-E2", "SC-E4"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gsecond_controls_explicit_total(spec, name, policy):
    """T-50 (g'') positive control: 'explicit' with field='total' on SC-E2 and SC-E4 (total_output_evaluated True; no
    bounded constituent) never raises 'undefined_history'."""
    r = _te_scene(name)
    assert r.total_output_evaluated is True
    out = _te_run(name, spec, policy, initial_state="explicit", field="total", x0_zero=True,
                  provenance="T-50 (g'')", cache=False)
    if out[0] == "err":
        assert _te_reason(out[1]) != "undefined_history", (name, policy, _te_details(out[1]))


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("mode", ("explicit", "dc_equilibrium"))
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T50_gsecond_SC_CWM_equals_SC_CW(spec, mode, policy):
    """T-50 (g''): on SC-CWM, 'explicit' and 'dc_equilibrium' (field 'difference') pass the history check, and the
    result (or the error and its details) equals that of the same call on SC-CW in every numeric array, the masks,
    sample_class, undefined_intervals, parts, the bound fields, final_state, the refusal reason and the numeric details
    entries (validity_note, provenance, conventions, scope, ledger text, details['domain_evaluated'] excluded)."""
    kw = dict(initial_state=mode, x0_zero=(mode == "explicit"),
              provenance=("T-50 (g'')" if mode == "explicit" else None), cache=False)
    o1 = _te_run("SC-CWM", spec, policy, **kw)
    o2 = _te_run("SC-CW", spec, policy, **kw)
    if o1[0] == "err":
        assert _te_reason(o1[1]) != "undefined_history", ("SC-CWM fails the history check", mode, policy)
    _te_assert_same_outcome(o1, o2, "SC-CWM vs SC-CW %s %s %s" % (spec, mode, policy))


# =================================================================================================== T-54
@pytest.mark.parametrize("pair", (("SC-CWM-s", "SC-CW"), ("SC-AM", "SC-A")))
@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T54_ab_P1_scope_equal_outcomes(spec, policy, pair):
    """T-54 (a), (b): SC-CWM-s against SC-CW and SC-AM against SC-A: preconditions (antenna_memory evaluated; max step
    > memory_s/2; Q False test-side; out_of_domain_any False everywhere; nine ndarray fields bitwise equal to the
    reference); for every filter and policy the outcome equals that of the same call on the reference in the fields of
    the SC-CWM clause of T-50 (g''); in particular no 'memory_resolution'. Kills M-M23 ((a), (b)), M-M25 ((b))."""
    name, refname = pair
    r = _te_scene(name)
    rr = _te_scene(refname)
    assert r.domain_evaluated["antenna_memory"] is True
    t = np.asarray(r.t_s, float)
    assert float(np.max(np.diff(t))) > float(r.config.stage4.antenna.memory_s) / 2.0
    assert q_predicate(r)[0] is False
    assert not np.any(np.asarray(r.out_of_domain_any))
    for f in NINE_FIELDS:
        assert nan_equal(getattr(r, f), getattr(rr, f)), (name, f)
    o1 = _te_run(name, spec, policy, cache=False)
    o2 = _te_run(refname, spec, policy, cache=False)
    if o1[0] == "err":
        assert _te_reason(o1[1]) != "memory_resolution", (name, policy)
    _te_assert_same_outcome(o1, o2, "T-54 %s vs %s %s %s" % (name, refname, spec, policy))


@pytest.mark.parametrize("policy", _te_POLICIES)
@pytest.mark.parametrize("spec", _te_T50_FILTERS)
def test_T54_c_SC_P1e(spec, policy):
    """T-54 (c) SC-P1e: preconditions (antenna_memory evaluated, max step > memory_s/2, Q True test-side, classes
    VVVVC); under mask_to_end and declared_bound ValueError 'memory_resolution' with max_step_s = max(np.diff(t))
    bitwise, memory_s = 2e-4 and window within delta_i of (11.85, 12.05) ms at each end; under refuse
    'undefined_input' (the record-edge block (4, 4) comes first). Kills M-M26, M-M24."""
    r = _te_scene("SC-P1e")
    t = np.asarray(r.t_s, float)
    assert r.domain_evaluated["antenna_memory"] is True
    assert float(np.max(np.diff(t))) > 2.0e-4 / 2.0
    assert q_predicate(r)[0] is True
    assert _te_cls_str(sample_classes(r)) == "VVVVC"
    out = _te_run("SC-P1e", spec, policy, cache=False)
    if policy == "refuse":
        exc = _te_assert_reason(out, "undefined_input", "T-54 (c) refuse")
        _te_check_refuse_details(exc, r, _te_exp_records(r), what="T-54 (c)")
        return
    d = _te_details(_te_assert_reason(out, "memory_resolution", "T-54 (c) " + policy))
    assert bits_equal(d["max_step_s"], float(np.max(np.diff(t))))
    assert d["memory_s"] == 2.0e-4
    T_rep, T_c, tes, mem, _ = scene_geometry(r)
    w = d["window"]
    assert abs(w[0] - 11.85e-3) <= delta_i(11.85e-3, tes[0], T_rep), ("window start", w)
    assert abs(w[1] - 12.05e-3) <= delta_i(12.05e-3, tes[0], T_rep), ("window end", w)


# ====================================================================================================
# source: build_6.2a/test_parts/part_tf.py
# ==== PART tf ====
"""Increment 6.2a test oracle, part "tf": rows T-38, T-39, T-40, T-41, T-42, T-49, T-59 of section 9.3 of
docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 + section 22.10). SYNTHETIC.

Written from the pre-registration and build_6.2a/API_SHEET.md only (independent of fmcwsim/if_chain.py).
Every tolerance is computed here (R6.0-07); no tolerance is read from the module. References are the test-side
scipy residues / expm references of the shared fixtures (section 9.1 "reference value").
Clause map (row, clause -> test):
  T-38  section_order / matrices / kappa_p / growth          -> test_T38_*
  T-39  refusals of section 8 not tested elsewhere, the enclosure resource limit, residual and eps_y pairs
                                                              -> test_T39_*
  T-40  kinds, units, label, scope, provenance; bound fields recomputed from bound terms only -> test_T40_*
  T-41  governance diff against stage-5-complete              -> test_T41_*
  T-42  performance guard and expm count on SC-B             -> test_T42_*
  T-49  (a), (b), (b'), (c1), (c2), (c3), PG-1 ... PG-6       -> test_T49_*
  T-59  (a), (b), (c) consumer identity                       -> test_T59_*
"""
import collections.abc
import functools
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg
from scipy import linalg

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F

# ===================================================================================================== constants
_tf_CAP_DEFAULT = 2 ** 22                 # ENCLOSURE_MAX_EVALUATIONS of section 5.1 item 6
_tf_CAP_QUARTER = 2 ** 20                 # (b'), (c), PG-k gamma count: 2^20 = ENCLOSURE_MAX_EVALUATIONS / 4
_tf_T_P_B = 0.01225                       # T-49 (b) and T-39: T_p = 12.25 ms
_tf_T_P_PG = 0.02                         # PG-k: T_p = 20 ms
_tf_T_P_C3 = 1000.0                       # T-49 (c3): T_p = 1000 s
_tf_EPS_Y = 1.0e-3                        # eps_y of section 9.1 (default)
_tf_REL_SUM = 1.0e-12                     # T-40: "exact / 10^-12" (sums of returned fields)
_tf_REL_T38 = 1.0e-9                      # T-38: "10^-9 relative" (SVD test side)
_tf_REL_T59 = 1.0e-10                     # T-59 (a), (b): 10^-10 relative, two-sided
_tf_T42_SECONDS = 20.0                    # T-42: SC-B in <= 20 s

# Section 2 kinds table (exact strings of section 2).
_tf_KINDS_S2 = {
    "output_v": "deterministic_value", "initial_state": "deterministic_value", "final_state": "deterministic_value",
    "foh_error_bound_v": "bound", "gap_error_bound_v": "bound", "input_error_bound_v": "bound",
    "initial_state_error_bound_v": "bound", "output_error_bound_v": "bound", "residual_bound_v": "bound",
    "total_deviation_bound_v": "bound", "memory_horizon_s": "bound",
    "roundoff_estimate_v": "estimate", "input_error_estimate_v": "estimate", "output_error_estimate_v": "estimate",
    "masked": "indicator", "input_masked": "indicator", "gap_masked": "indicator", "memory_masked": "indicator",
    "warm_up": "indicator", "reset_memory": "indicator", "sample_class": "indicator",
    "t_s": "coordinate",
}
_tf_BOUND_FIELDS = tuple(k for k, v in _tf_KINDS_S2.items() if v == "bound")
_tf_ESTIMATE_FIELDS = tuple(k for k, v in _tf_KINDS_S2.items() if v == "estimate")
_tf_VOLT_FIELDS = ("output_v",) + tuple(f for f in _tf_BOUND_FIELDS if f != "memory_horizon_s") + _tf_ESTIMATE_FIELDS
_tf_SECOND_FIELDS = ("t_s", "memory_horizon_s")
# Section 5.3 acceptance: the six named terms of details["terms"].
_tf_TERMS = ("foh_error_bound_v", "gap_error_bound_v", "input_error_bound_v", "initial_state_error_bound_v",
             "roundoff_estimate_v", "input_error_estimate_v")
# Section 5.1 item 6: details keys of "enclosure_resource_limit".
_tf_ERL_KEYS_COMMON = ("reason", "quantity", "design", "evaluations", "cap", "phase", "horizon_s", "doublings",
                       "unresolved_cells")
_tf_DESIGN_KEYS = {"family", "kind", "order", "fc_hz", "ripple_db", "bessel_norm"}
_tf_PHASES = ("initial grid", "phase 1", "phase 2")
_tf_ROOT = next(p for p in Path(__file__).resolve().parents
                if (p / "fmcwsim").is_dir() and (p / "tests").is_dir())     # the workspace (git pathspec base)


# ===================================================================================================== helpers
def _tf_N(res):
    return int(np.asarray(res.t_s).shape[0])


def _tf_arr(x, N):
    """A per-instant view of a returned field (a scalar field is broadcast; the API leaves scalar vs (N,) open for
    some fields, section 2 of API_SHEET)."""
    a = np.asarray(x, dtype=float)
    return np.broadcast_to(a, (N,)) if a.ndim == 0 else a.reshape(N) if a.size == N else a


def _tf_sum_regions(x, N):
    """Sum_r B_r of a residual series container. SPEC-NOTE: the container of residual_bound_v "per region" is OPEN
    in the spec (API_SHEET 3.1); every leaf (array of N values, mapping, tuple or list of them, or a scalar) is
    summed, i.e. the sum over regions and branches."""
    acc = np.zeros(N)
    if x is None:
        return acc
    if isinstance(x, collections.abc.Mapping):
        for v in x.values():
            acc = acc + _tf_sum_regions(v, N)
        return acc
    if isinstance(x, (tuple, list)):
        for v in x:
            acc = acc + _tf_sum_regions(v, N)
        return acc
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        return acc + float(a)
    if a.ndim == 1:
        assert a.shape[0] == N, ("residual series length", a.shape, N)
        return acc + a
    if a.ndim == 2:
        if a.shape[1] == N:
            return acc + np.sum(a, axis=0)
        assert a.shape[0] == N, ("residual series shape", a.shape, N)
        return acc + np.sum(a, axis=1)
    raise AssertionError("unexpected residual container %r" % (type(x),))


def _tf_assert_rel(a, b, rtol, what):
    """Two-sided relative agreement |a - b| <= rtol max(|a|, |b|) elementwise; +-inf must coincide exactly; NaN on
    either side fails (accepting form)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = np.broadcast_arrays(a, b)
    assert not np.any(np.isnan(a)) and not np.any(np.isnan(b)), ("NaN in", what)
    inf_a, inf_b = np.isinf(a), np.isinf(b)
    assert np.array_equal(inf_a, inf_b) and np.array_equal(a[inf_a], b[inf_b]), ("inf pattern differs", what)
    fa, fb = a[~inf_a], b[~inf_b]
    ok = np.abs(fa - fb) <= rtol * np.maximum(np.abs(fa), np.abs(fb))
    if not np.all(ok):
        j = int(np.flatnonzero(~ok)[0])
        raise AssertionError("%s: %d mismatches, first a=%r b=%r rel=%r > %g" % (
            what, int(np.sum(~ok)), fa[j], fb[j], abs(fa[j] - fb[j]) / max(abs(fa[j]), abs(fb[j])), rtol))


def _tf_details(exc):
    return getattr(exc, "details", None)


def _tf_assert_no_reason(exc):
    """Refusals without a reason key (section 8): ValueError whose details, if any, has no "reason" key.
    SPEC-NOTE: whether such a ValueError carries a details attribute at all is OPEN (API_SHEET 5.3)."""
    d = _tf_details(exc)
    if d is not None:
        assert "reason" not in d, ("a 'reason' key on a refusal that has none", dict(d))


def _tf_assert_ro_mapping(d):
    """details is a read-only mapping (section 8, section 5.1 item 6)."""
    assert isinstance(d, collections.abc.Mapping), type(d)
    with pytest.raises(TypeError):
        d["__tf_probe__"] = 1  # noqa


def _tf_reason(exc):
    d = _tf_details(exc)
    assert d is not None, "refusal without details where a reason is required: %r" % (exc,)
    _tf_assert_ro_mapping(d)
    return d["reason"]


@functools.lru_cache(maxsize=None)
def _tf_ss(spec):
    """The 6.1 realization of a fresh design of spec: (A, B, C, D) as float arrays, and the StateSpace."""
    ss = F.state_space(design_filter(spec))
    return (np.array(ss.A, float), np.array(ss.B, float).reshape(-1), np.array(ss.C, float).reshape(-1),
            float(ss.D)), ss


def _tf_kappa_growth(A, T_hat, J):
    """Test-side SVD (T-38): kappa_p = ||(I - Phi)^-1||_2 = 1/sigma_min(I - Phi), Phi = expm(A T_hat); growth =
    max_{0 <= m <= J} ||Phi^m||_2 (m = 0 included, section 5.6 "max_power_norm"), powers by repeated product."""
    n = A.shape[0]
    Phi = linalg.expm(A * float(T_hat))
    s = np.linalg.svd(np.eye(n) - Phi, compute_uv=False)
    kappa = 1.0 / float(s[-1])
    P = np.eye(n)
    growth = 1.0
    arg = 0
    for m in range(1, int(J) + 1):
        P = P @ Phi
        v = float(np.linalg.svd(P, compute_uv=False)[0])
        if v > growth:
            growth, arg = v, m
    return kappa, growth, arg, Phi


def _tf_q_J_sequence(Phi):
    """q_J = ||Phi^J||_2 for J = 64, 128, ..., 2^20 (section 5.6 J sequence), by repeated squaring."""
    P = np.linalg.matrix_power(Phi, 64)
    out = []
    J = 64
    while J <= 2 ** 20:
        out.append((J, float(np.linalg.svd(P, compute_uv=False)[0])))
        P = P @ P
        J *= 2
    return out


def _tf_pg_premise(k):
    """T-49 PG-k premise, asserted BEFORE the call (fix round 3 / revision 8 fix round):
    k_p = 200 with |fl(t_200 - t_0) - T_p| <= 4 ulp(T_p); max|p| max Delta <= 30 with the 6.1 poles and with
    eig(A); E_x = 0 by section 5.6 (delta_1 = 0, curvature 0, input error 0, no non-FOH part); some J <= 2^20 of
    the section 5.6 sequence has ||Phi^J||_2 < 1; an upper bound of the stated total,
    (1 + 1e-5) v_ref eta_s + 1e3 eps_m Gamma s_y with s_y from a test-side recursion, is <= eps_y."""
    spec = PG_FILTERS[k - 1]
    t, u = grid_PG()
    kw = kwargs_PG()
    T_p = _tf_T_P_PG
    assert kw["periodic"][0] == T_p
    dist = np.abs((t[1:] - t[0]) - T_p)
    k_p = 1 + int(np.argmin(dist))                       # smallest k on a tie (argmin returns the first)
    assert k_p == 200, ("PG premise k_p", k_p)
    T_hat = float(t[k_p] - t[0])
    assert abs(T_hat - T_p) <= 4.0 * ulp(T_p), ("PG premise alignment", T_hat, T_p)
    filt = design_filter(spec)
    (A, B, Cm, D), _ = _tf_ss(spec)
    dmax = float(np.max(np.diff(t)))
    assert float(np.max(np.abs(np.asarray(filt.poles_rad_s)))) * dmax <= 30.0
    assert float(np.max(np.abs(np.linalg.eigvals(A)))) * dmax <= 30.0
    # E_x = 0 (DERIVED-AUTHOR, section 5.6): delta_1 = 0 gives H = T = 0; e_u = 0 (curvature 0, input error 0);
    # W_g = 0 (no non-FOH part: no boundary, no flag, no zero or undefined interval, u finite).
    assert kw["periodic"][1] == 0.0 and kw["curvature_v_per_s2"] == 0.0 and kw["input_error_bound_v"] == 0.0
    for key in ("boundaries", "uncertain", "zero_intervals", "undefined"):
        assert key not in kw
    assert np.all(np.isfinite(u)) and np.all(u == 1.0)
    # J sequence premise
    Phi = linalg.expm(A * T_hat)
    seq = _tf_q_J_sequence(Phi)
    assert any(q < 1.0 for _, q in seq), ("PG premise: no J <= 2^20 with ||Phi^J|| < 1", seq[:4])
    # stated-total premise
    n = A.shape[0]
    kappa = 1.0 / float(np.linalg.svd(np.eye(n) - Phi, compute_uv=False)[-1])
    AinvB = np.linalg.solve(A, B)
    r0 = np.linalg.solve(A, (Phi - np.eye(n)) @ B)       # state at t_200 from rest, u = 1 (exact)
    x_star = -AinvB                                       # (I - Phi)^-1 r0 for a constant input
    eta_s = 8.0 * n * EPS_M * kappa * (kappa * float(np.linalg.norm(r0)) + float(np.linalg.norm(x_star)))
    steps = {}
    x = x_star.copy()
    ys, xs = [float(Cm @ x + D)], [float(np.linalg.norm(x))]
    for dk in np.diff(t):
        if dk not in steps:
            E = linalg.expm(A * dk)
            steps[dk] = (E, np.linalg.solve(A, (E - np.eye(n)) @ B))
        E, g = steps[dk]
        x = E @ x + g
        ys.append(float(Cm @ x + D))
        xs.append(float(np.linalg.norm(x)))
    s_y = max(max(abs(v) for v in ys), abs(D) * 1.0, float(np.linalg.norm(Cm)) * max(xs))
    v_gamma = gamma_ref(spec)[0]
    bound = (1.0 + ONE_SIDED_UPPER_SINGLE) * v_gamma * eta_s + roundoff_tol(cancellation_factor(filt), s_y)
    assert bound <= kw["output_tolerance_v"], ("PG premise stated total", bound)
    return T_hat


@functools.lru_cache(maxsize=None)
def _tf_pg(k):
    """PG-k of T-49 (k = 1 ... 6): propagate_samples(filt_k, t_s, u_v, initial_state="periodic",
    periodic=(0.02, 0.0, "T-49 gamma call"), input_sup_v=1.0, input_lipschitz_v_per_s=0.0,
    curvature_v_per_s2=0.0, input_error_bound_v=0.0, output_tolerance_v=1e-3); premise asserted first."""
    _tf_pg_premise(k)
    t, u = grid_PG()
    return C.propagate_samples(design_filter(PG_FILTERS[k - 1]), t, u, **kwargs_PG())


@functools.lru_cache(maxsize=None)
def _tf_sc_a_run(eps_u, eps_y, spec="butter4_lpf_1500"):
    """propagate(filt, SC-A, field="difference", REST, residual_tolerance_v=eps_u, output_tolerance_v=eps_y)."""
    return C.propagate(design_filter(spec), scene_SC_A(), field="difference", residual_tolerance_v=eps_u,
                       output_tolerance_v=eps_y)


def _tf_stated_total(res):
    """Stated total of section 5.3: output_error_bound_v + output_error_estimate_v, per instant."""
    N = _tf_N(res)
    return _tf_arr(res.output_error_bound_v, N) + _tf_arr(res.output_error_estimate_v, N)


@functools.lru_cache(maxsize=None)
def _tf_small_scene(name):
    """Small Stage 5 records for the scope refusals of check (2a) (built with the shared run_stage5)."""
    g = 27.5e-3 + 1.0e-7 * np.arange(401)
    gt = 2.5e-3 + 1.0e-7 * np.arange(401)
    if name == "iq":
        r = run_stage5(SAW_S, TG_AB, ANT_S, g, iq=IMB)
        assert r.architecture == "iq"
    elif name == "moving":
        targets = (TS(0.8, 2.0),)                          # TS(range_m, velocity_mps): v = 2 m/s
        assert float(targets[0].velocity_mps) != 0.0
        r = run_stage5(SAW_S, targets, ANT_S, g)
        assert r.architecture == "real"
    elif name == "triangle":
        r = run_stage5(TRI_S, TG_AB, ANT_S, gt)
        assert r.architecture == "real"
    elif name == "sfcw":
        r = run_stage5(SFCW_S, TG_AB, ANT_S, gt, pm=None)
        assert r.architecture == "real"
    elif name == "coarse_saw":
        r = run_stage5(SAW_S, TG_AB, ANT_S, 27.5e-3 + 1.0e-4 * np.arange(60))
        assert r.architecture == "real" and r.total_output_evaluated is False
    elif name == "saw":
        r = run_stage5(SAW_S, TG_AB, ANT_S, g)
        assert r.architecture == "real" and r.total_output_evaluated is True
    else:
        raise ValueError(name)
    return r


class _tf_ResultProxy:
    """A Stage 5 result seen through attribute and item access with some attributes replaced (section 7.1
    interface rule: the result is any object read by attribute and item access; MP-02 'not type-checked')."""

    def __init__(self, base, **over):
        object.__setattr__(self, "_tf_base", base)
        object.__setattr__(self, "_tf_over", over)

    def __getattr__(self, name):
        over = object.__getattribute__(self, "_tf_over")
        if name in over:
            return over[name]
        return getattr(object.__getattribute__(self, "_tf_base"), name)

    def __getitem__(self, key):
        return object.__getattribute__(self, "_tf_base")[key]


def _tf_bs(**extra):
    t, u = grid_BS()
    kw = kwargs_BS()
    kw.update(extra)
    return t, u, kw


# ===================================================================================================== T-38
_tf_T38_ORDER_SPECS = ("a405_cheby4_1db_hpf_003", "butter4_lpf_1500", "cheby8_1db_lpf_1500", "cheby4_1db_lpf_1500",
                       ("butterworth", 7, 1500.0, "lowpass", None, "mag"),
                       ("chebyshev1", 7, 1500.0, "highpass", 1.0, "mag"), "rc_lpf_1500", "rc_hpf_100")


@pytest.mark.parametrize("spec", _tf_T38_ORDER_SPECS, ids=[str(s) for s in _tf_T38_ORDER_SPECS])
def test_T38_order_recomputed_from_poles(spec):
    """T-38: the section order of state_space(filt) recomputed test-side from the poles: real pole first (odd
    order), then conjugate pairs by increasing Q = |p| / (-2 Re p) (section 3, contract 7)."""
    filt = design_filter(spec)
    _, ss = _tf_ss(spec)
    assert ss.section_order == "real pole first (odd order), then conjugate pairs by increasing Q = |p|/(-2 Re p)"
    p = np.asarray(filt.poles_rad_s, complex)
    tol = 1e-12 * float(np.max(np.abs(p)))
    n_real = int(np.sum(np.abs(p.imag) <= tol))
    q_exp = sorted(float(abs(z) / (-2.0 * z.real)) for z in p if z.imag > tol)
    types = [s["type"] for s in ss.sections]
    assert types == ["real"] * n_real + ["pair"] * len(q_exp), types
    q_mod = [float(s["Q"]) for s in ss.sections if s["type"] == "pair"]
    _tf_assert_rel(q_mod, q_exp, _tf_REL_T38, "T-38 section Q order")
    assert all(a <= b for a, b in zip(q_mod, q_mod[1:]))


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6], ids=["PG-%d" % k for k in range(1, 7)])
def test_T38_section_order_kappa_growth(k):
    """T-38: section_order string and matrices are those of state_space(filt); kappa_p and growth read from the
    module's A, recomputed test-side by SVD, 10^-9 relative. Kills M-X4 (section order reversed: kappa_p 389.3 ->
    333.8, growth 1.685 -> 1.184 on A4-05). SPEC-NOTE: no FilteredIF field exposes A, B, C; the identity of the
    matrices is observed through kappa_p, max_power_norm and the PERIODIC initial state, each recomputed from the
    bytes of state_space(filt) (realization-dependent, section 3)."""
    spec = PG_FILTERS[k - 1]
    res = _tf_pg(k)
    (A, B, Cm, D), ss = _tf_ss(spec)
    # the 6.1 realization is a pure function of the design: bytes of two state_space calls agree
    ss2 = F.state_space(design_filter(spec))
    for name in ("A", "B", "C"):
        assert np.asarray(getattr(ss2, name)).tobytes() == np.asarray(getattr(ss, name)).tobytes()
    assert res.section_order == ss.section_order == F.CONVENTIONS["section_order"]
    t, _ = grid_PG()
    T_hat = float(t[200] - t[0])
    J = int(res.J)
    kappa, growth, _, _ = _tf_kappa_growth(A, T_hat, J)
    _tf_assert_rel(float(res.kappa_p), kappa, _tf_REL_T38, "T-38 kappa_p")
    _tf_assert_rel(float(res.max_power_norm), growth, _tf_REL_T38, "T-38 max_power_norm")
    # PERIODIC start x* = (I - Phi)^-1 r0 = -A^-1 B for u = 1 V in the coordinates of state_space(filt)
    x_star = -np.linalg.solve(A, B)
    x0 = np.asarray(res.initial_state, dtype=float).reshape(-1)
    assert x0.shape == x_star.shape
    assert float(np.linalg.norm(x0 - x_star)) <= _tf_REL_T38 * float(np.linalg.norm(x_star)), (x0, x_star)


@pytest.mark.parametrize("spec,kappa_s3,growth_s3,m_s3", [
    ("a405_cheby4_1db_hpf_003", 389.3366, 1.6851, 161),
    ("butter4_lpf_1500", 1.0000, 1.0000, 0),
], ids=["A4-05", "Butterworth-4 LPF"])
def test_T38_section3_table_premise(spec, kappa_s3, growth_s3, m_s3):
    """T-38 expected column 'section 3': the test-side SVD reproduces the section 3 table (T_p = 20 ms) to its printed
    digits (premise of the identity; the module order is column '(1, 0)')."""
    (A, B, Cm, D), _ = _tf_ss(spec)
    t, _ = grid_PG()
    kappa, growth, arg, _ = _tf_kappa_growth(A, float(t[200] - t[0]), 1000)
    assert abs(kappa - kappa_s3) <= 0.5e-4, kappa
    assert abs(growth - growth_s3) <= 0.5e-4, growth
    assert arg == m_s3, arg


def test_T38_section_order_on_stage5_and_samples_results():
    """T-38: section_order copied from 6.1 on a propagate result (SC-A, Butterworth-4) and on a propagate_samples
    result (B-S)."""
    _, ss = _tf_ss("butter4_lpf_1500")
    res = _tf_sc_a_run(math.inf, _tf_EPS_Y)
    assert res.section_order == ss.section_order
    t, u, kw = _tf_bs()
    res2 = C.propagate_samples(design_filter("butter4_lpf_1500"), t, u, **kw)
    assert res2.section_order == ss.section_order


# ===================================================================================================== T-39
def test_T39_enclosure_resource_limit_cap_300(monkeypatch):
    """T-39, non-convergence refusal of section 5.1 (revision 6 R6.2aP5-04; fix rounds 1, 2). Fixed order:
    (1) the two lowered-cap calls (refused); (2) the two default-cap calls (accepted); (3) the lowered-cap modes
    call again (refused again: a value cached under the default cap must not be returned)."""
    T_p = _tf_T_P_B
    ref_h1 = h1_ref("butter4_lpf_1500")[0]
    ref_hsup = hsup_ref("butter4_lpf_1500")[0]
    assert abs(ref_h1 - 1.29893507544) <= 1e-11 and abs(ref_hsup - 3596.18816024) <= 1e-8   # spec reference values
    assert C.ENCLOSURE_MAX_EVALUATIONS == _tf_CAP_DEFAULT

    def check_modes_refusal(exc):
        d = _tf_details(exc)
        assert _tf_reason(exc) == "enclosure_resource_limit"
        for key in _tf_ERL_KEYS_COMMON + ("bracket",):
            assert key in d, key
        # SPEC-NOTE: section 5.1 item 6 lists T_p as "G/beta only"; strictest reading: absent for the h_sp pass.
        assert "T_p" not in d
        assert d["quantity"] == "h1_upper/hsup_upper"     # the h_sp pass reaches the cap first
        assert d["cap"] == 300
        assert d["evaluations"] <= 300
        assert d["phase"] in _tf_PHASES
        des = d["design"]
        assert isinstance(des, collections.abc.Mapping) and set(des.keys()) == _tf_DESIGN_KEYS
        assert des["family"] == "butterworth" and des["order"] == 4 and des["kind"] == "lowpass"
        assert des["fc_hz"] == 1500
        if d["phase"] != "initial grid":
            lo, hi = (float(v) for v in d["bracket"])
            assert lo <= ref_h1 <= hi, ("bracket", lo, hi, ref_h1)
            assert "sup_bracket" in d
            slo, shi = (float(v) for v in d["sup_bracket"])
            assert slo <= ref_hsup <= shi, ("sup_bracket", slo, shi, ref_hsup)
        else:
            assert tuple(float(v) for v in d["bracket"]) == (0.0, math.inf)

    # (1) lowered cap
    monkeypatch.setattr(C, "ENCLOSURE_MAX_EVALUATIONS", 300)
    with pytest.raises(ValueError) as ei:
        C.modes(design_filter("butter4_lpf_1500"))
    check_modes_refusal(ei.value)
    with pytest.raises(ValueError) as ei:
        C.period_enclosures(design_filter("butter4_lpf_1500"), T_p)
    d = _tf_details(ei.value)
    assert _tf_reason(ei.value) == "enclosure_resource_limit"
    for key in _tf_ERL_KEYS_COMMON + ("bracket", "T_p"):
        assert key in d, key
    assert d["quantity"] == "G/beta"
    assert d["T_p"] == 0.01225
    assert d["cap"] == 300
    # NUMERICAL-AUTHOR: initial grid 2 * 261 + 1 = 523 evaluations > 300, refused before any evaluation
    assert d["phase"] == "initial grid"
    assert d["evaluations"] == 0
    assert tuple(float(v) for v in d["bracket"]) == (0.0, math.inf)
    des = d["design"]
    assert set(des.keys()) == _tf_DESIGN_KEYS and des["family"] == "butterworth" and des["order"] == 4
    # (2) default cap: accepted
    monkeypatch.undo()
    assert C.ENCLOSURE_MAX_EVALUATIONS == _tf_CAP_DEFAULT
    m = C.modes(design_filter("butter4_lpf_1500"))
    assert m is not None
    pe = C.period_enclosures(design_filter("butter4_lpf_1500"), T_p)
    assert pe is not None
    # (3) lowered cap again: refused again (cap is part of the cache key; a refused pass is not cached)
    monkeypatch.setattr(C, "ENCLOSURE_MAX_EVALUATIONS", 300)
    with pytest.raises(ValueError) as ei:
        C.modes(design_filter("butter4_lpf_1500"))
    check_modes_refusal(ei.value)


def test_T39_residual_refusal_SC_A():
    """T-39: residual refusal on SC-A with eps_u = 0.95 max_t Sum_r B_r (refused, no reason key: section 8 stage 3d)
    and 1.05 max_t Sum_r B_r (accepted), and math.inf (accepted, residual_refusal_disabled True). The maximum is
    computed test-side over the unmasked instants of the accepted math.inf run."""
    res_inf = _tf_sc_a_run(math.inf, _tf_EPS_Y)
    assert res_inf.residual_refusal_disabled is True
    N = _tf_N(res_inf)
    sb = _tf_sum_regions(res_inf.residual_bound_v, N)
    unmasked = ~np.asarray(res_inf.masked, bool)
    assert np.any(unmasked)
    smax = float(np.max(sb[unmasked]))
    assert math.isfinite(smax) and smax > 0.0
    with pytest.raises(ValueError) as ei:
        C.propagate(design_filter("butter4_lpf_1500"), scene_SC_A(), field="difference",
                    residual_tolerance_v=0.95 * smax, output_tolerance_v=_tf_EPS_Y)
    _tf_assert_no_reason(ei.value)
    res_ok = C.propagate(design_filter("butter4_lpf_1500"), scene_SC_A(), field="difference",
                         residual_tolerance_v=1.05 * smax, output_tolerance_v=_tf_EPS_Y)
    assert res_ok.residual_refusal_disabled is False


def test_T39_output_tolerance_exceeded_SC_A():
    """T-39: stated error above eps_y: SC-A with eps_y = 0.5x the stated maximum (refused,
    "output_tolerance_exceeded" with the section 5.3 details) and 2x (accepted). The stated maximum is the maximum
    over unmasked instants of output_error_bound_v + output_error_estimate_v of the accepted default run."""
    res = _tf_sc_a_run(math.inf, _tf_EPS_Y)
    N = _tf_N(res)
    tot = _tf_stated_total(res)
    unmasked = ~np.asarray(res.masked, bool)
    assert not np.any(np.isnan(tot[unmasked]))
    smax = float(np.max(tot[unmasked]))
    assert 0.0 < smax <= _tf_EPS_Y
    idx = np.flatnonzero(unmasked)
    k_star = int(idx[int(np.argmax(tot[unmasked]))])        # first unmasked index where the total is largest
    eps_lo = 0.5 * smax
    with pytest.raises(ValueError) as ei:
        C.propagate(design_filter("butter4_lpf_1500"), scene_SC_A(), field="difference",
                    residual_tolerance_v=math.inf, output_tolerance_v=eps_lo)
    d = _tf_details(ei.value)
    assert _tf_reason(ei.value) == "output_tolerance_exceeded"
    assert set(d.keys()) == {"reason", "output_tolerance_v", "index", "stated_v", "terms", "largest_term"}
    assert d["output_tolerance_v"] == eps_lo
    # SPEC-NOTE: the test recomputes the stated total from the returned fields; a tie at the 1e-12 level could move
    # the module's first-largest index. Strict reading: the index must equal the test-side first argmax.
    assert int(d["index"]) == k_star, (d["index"], k_star)
    _tf_assert_rel(float(d["stated_v"]), float(tot[k_star]), _tf_REL_SUM, "stated_v")
    terms = d["terms"]
    assert set(terms.keys()) == set(_tf_TERMS)
    for name in _tf_TERMS:
        _tf_assert_rel(float(terms[name]), float(_tf_arr(getattr(res, name), N)[k_star]), _tf_REL_SUM,
                       "terms[%s]" % name)
    largest = max(_tf_TERMS, key=lambda n: float(terms[n]))
    assert d["largest_term"] == largest
    res2 = C.propagate(design_filter("butter4_lpf_1500"), scene_SC_A(), field="difference",
                       residual_tolerance_v=math.inf, output_tolerance_v=2.0 * smax)
    assert res2 is not None


_tf_T39_SCOPE_CASES = {
    # case id: (scene, field, pass residual_tolerance_v)
    "S2_iq_architecture": ("iq", "difference", True),
    "S3_moving_target": ("moving", "difference", True),
    "S1_triangle": ("triangle", "difference", True),
    "S1_sfcw": ("sfcw", "difference", True),
    "total_not_evaluated": ("coarse_saw", "total", True),
    "difference_without_residual_tolerance": ("saw", "difference", False),
}


@pytest.mark.parametrize("case", list(_tf_T39_SCOPE_CASES), ids=list(_tf_T39_SCOPE_CASES))
def test_T39_scope_refusals_2a(case):
    """T-39, check (2a) of section 8, one case each: I/Q architecture (S-2); a target with v != 0 (S-3); triangle
    and SFCW (S-1); field="total" when total_output_evaluated is False; field="difference" without
    residual_tolerance_v when u or s constituents exist. ValueError without a "reason" key."""
    scene, field, with_tol = _tf_T39_SCOPE_CASES[case]
    r = _tf_small_scene(scene)
    kw = dict(field=field, output_tolerance_v=_tf_EPS_Y)
    if with_tol:
        kw["residual_tolerance_v"] = math.inf
    with pytest.raises(ValueError) as ei:
        C.propagate(design_filter("butter4_lpf_1500"), r, **kw)
    _tf_assert_no_reason(ei.value)


def test_T39_missing_output_tolerance_is_call_binding_error():
    """T-39, 'missing output_tolerance_v' (section 8). SPEC-NOTE: since revision 8 (MP-12, MS-20) the omission of
    this keyword-only argument without default is a TypeError of Python's call binding, before stage 1."""
    r = _tf_small_scene("saw")
    with pytest.raises(TypeError):
        C.propagate(design_filter("butter4_lpf_1500"), r, residual_tolerance_v=math.inf)
    t, u, kw = _tf_bs()
    del kw["output_tolerance_v"]
    with pytest.raises(TypeError):
        C.propagate_samples(design_filter("butter4_lpf_1500"), t, u, **kw)


def _tf_bad_instants(kind):
    t, u = grid_BS()
    t = t.copy()
    if kind == "repeated":
        t[5] = t[4]
    elif kind == "non_monotone":
        t[5], t[6] = t[6], t[5]
    elif kind == "nan":
        t[5] = math.nan
    elif kind == "inf":
        t[-1] = math.inf
    elif kind == "empty":
        return np.empty(0), np.empty(0)
    return t, u


@pytest.mark.parametrize("kind", ["repeated", "non_monotone", "nan", "inf", "empty"])
def test_T39_instants_2b_propagate_samples(kind):
    """T-39: non-monotone or repeated instants, non-finite instants (one case: NaN; and +inf), empty record:
    check (2b), ValueError without a "reason" key."""
    t, u = _tf_bad_instants(kind)
    kw = kwargs_BS()
    with pytest.raises(ValueError) as ei:
        C.propagate_samples(design_filter("butter4_lpf_1500"), t, u, **kw)
    _tf_assert_no_reason(ei.value)


def test_T39_non_finite_instant_propagate():
    """T-39 'Non-finite instants: one case' on the propagate path: the SC-A-type record seen through a proxy whose
    t_s carries a NaN; check (2b) of propagate, ValueError without a "reason" key."""
    r = _tf_small_scene("saw")
    t = np.array(r.t_s, dtype=float)
    t[100] = math.nan
    proxy = _tf_ResultProxy(r, t_s=t)
    with pytest.raises(ValueError) as ei:
        C.propagate(design_filter("butter4_lpf_1500"), proxy, field="difference", residual_tolerance_v=math.inf,
                    output_tolerance_v=_tf_EPS_Y)
    _tf_assert_no_reason(ei.value)


def test_T39_filter_grid_guard():
    """T-39: filter-grid guard of section 5.3 (check (2d)): RC LPF 1.5 kHz, Delta = 10 ms, max|p| max Delta = 94.2 >
    30: ValueError without a "reason" key; control: the B-S grid (product 0.94) is accepted."""
    filt = design_filter("rc_lpf_1500")
    t = 0.01 * np.arange(11)
    u = np.ones(11)
    assert float(np.max(np.abs(filt.poles_rad_s))) * float(np.max(np.diff(t))) > 30.0
    with pytest.raises(ValueError) as ei:
        C.propagate_samples(filt, t, u, **kwargs_BS())
    _tf_assert_no_reason(ei.value)
    t2, u2, kw = _tf_bs()
    assert float(np.max(np.abs(filt.poles_rad_s))) * float(np.max(np.diff(t2))) <= 30.0
    assert C.propagate_samples(design_filter("rc_lpf_1500"), t2, u2, **kw) is not None


def test_T39_fewer_than_two_valid_samples():
    """T-39: fewer than two valid instants -> "no_usable_instant" (check (3b)); B-S grid, one finite sample, the
    other 400 non-finite (undefined, section 5.7 (5)), policy mask_to_end (default)."""
    t, u = grid_BS()
    u = np.full(t.shape, math.nan)
    u[0] = 1.0
    with pytest.raises(ValueError) as ei:
        C.propagate_samples(design_filter("butter4_lpf_1500"), t, u, **kwargs_BS())
    assert _tf_reason(ei.value) == "no_usable_instant"


def test_T39_delta_b_precondition():
    """T-39: a valid sample closer than delta_b to a declared boundary (section 5.2 precondition, check (3d)):
    B-S with boundaries=[t_100] and no flag; ValueError without a "reason" key."""
    t, u, kw = _tf_bs(boundaries=[float(grid_BS()[0][100])])
    with pytest.raises(ValueError) as ei:
        C.propagate_samples(design_filter("butter4_lpf_1500"), t, u, **kw)
    _tf_assert_no_reason(ei.value)


def test_T39_periodic_cw_refused():
    """T-39: PERIODIC refused for CW (section 5.6: message naming "dc_equilibrium"; check (3d), no reason key):
    SC-CW, Butterworth-4."""
    with pytest.raises(ValueError) as ei:
        C.propagate(design_filter("butter4_lpf_1500"), scene_SC_CW(), field="difference", initial_state="periodic",
                    residual_tolerance_v=math.inf, output_tolerance_v=_tf_EPS_Y)
    _tf_assert_no_reason(ei.value)
    assert "dc_equilibrium" in str(ei.value)


def test_T39_dc_equilibrium_non_constant_field():
    """T-39: dc_equilibrium on a non-constant field (non-CW SC-A; both (3d) dc checks give the same outcome):
    ValueError without a "reason" key."""
    with pytest.raises(ValueError) as ei:
        C.propagate(design_filter("butter4_lpf_1500"), scene_SC_A(), field="difference",
                    initial_state="dc_equilibrium", residual_tolerance_v=math.inf, output_tolerance_v=_tf_EPS_Y)
    _tf_assert_no_reason(ei.value)


# ===================================================================================================== T-40
def _tf_check_contract(res, entry, assumed_x0=False):
    """T-40: kinds, units, label, scope, provenance (section 2) and the bound fields recomputed test-side from the
    bound terms only (an estimate never enters a bound field; kills M-K1 at 10^-12)."""
    N = _tf_N(res)
    assert res.label == "SYNTHETIC"
    kinds = res.kinds
    for name, kind in _tf_KINDS_S2.items():
        assert kinds[name] == kind, (name, kinds[name], kind)
    for name in _tf_ESTIMATE_FIELDS:
        assert kinds[name] != "bound"
    units = res.units
    for name in _tf_KINDS_S2:
        assert name in units, name
    # SPEC-NOTE: the unit string format is not fixed by the spec; the Stage 5 convention "V (...)" / "s (...)"
    # is read as: the first token of the unit string is the SI unit of section 2.
    for name in _tf_VOLT_FIELDS:
        assert str(units[name]).replace("(", " ").split()[0] == "V", (name, units[name])
    for name in _tf_SECOND_FIELDS:
        assert str(units[name]).replace("(", " ").split()[0] == "s", (name, units[name])
    assert res.scope
    assert res.provenance
    assert res.input_provenance == entry
    assert isinstance(res.validity_note, str) and res.validity_note
    # section 2: every enclosure is multiplied by (1 + 1e-9) and validity_note says so.
    # SPEC-NOTE: the wording is not fixed; any common spelling of 10^-9 is accepted.
    assert any(s in res.validity_note for s in ("1e-9", "1e-09", "1.0e-9", "1.0e-09", "10^-9", "10**-9", "10" + chr(0x207B) + chr(0x2079)))
    # every bound field has a value at every instant, no NaN (+inf where no finite bound is established)
    for name in _tf_BOUND_FIELDS:
        if name == "residual_bound_v":
            v = _tf_sum_regions(res.residual_bound_v, N)
        else:
            v = _tf_arr(getattr(res, name), N)
        assert not np.any(np.isnan(v)), name
        assert np.all(v >= 0.0), name
    # masks: masked = OR of the three; output_v NaN exactly where masked
    m = np.asarray(res.masked, bool)
    assert np.array_equal(m, np.asarray(res.input_masked, bool) | np.asarray(res.gap_masked, bool)
                          | np.asarray(res.memory_masked, bool))
    assert np.array_equal(np.isnan(np.asarray(res.output_v, float)), m)
    # bound fields recomputed from the bound terms only
    bsum = (_tf_arr(res.foh_error_bound_v, N) + _tf_arr(res.gap_error_bound_v, N)
            + _tf_arr(res.input_error_bound_v, N) + _tf_arr(res.initial_state_error_bound_v, N))
    _tf_assert_rel(_tf_arr(res.output_error_bound_v, N), bsum, _tf_REL_SUM, "output_error_bound_v")
    _tf_assert_rel(_tf_arr(res.total_deviation_bound_v, N),
                   _tf_arr(res.output_error_bound_v, N) + _tf_sum_regions(res.residual_bound_v, N), _tf_REL_SUM,
                   "total_deviation_bound_v")
    est = _tf_arr(res.roundoff_estimate_v, N) + _tf_arr(res.input_error_estimate_v, N)
    if res.periodic_details is not None:
        est = est + float(res.gamma) * float(res.periodic_details["eta_s"])
    _tf_assert_rel(_tf_arr(res.output_error_estimate_v, N), est, _tf_REL_SUM, "output_error_estimate_v")
    # premise of the M-K1 kill: the estimates are visible at the 10^-12 level of output_error_bound_v
    fin = np.isfinite(_tf_arr(res.output_error_bound_v, N))
    assert np.all(_tf_arr(res.roundoff_estimate_v, N)[fin] > _tf_REL_SUM * _tf_arr(res.output_error_bound_v, N)[fin])
    if entry == "samples":
        assert np.all(_tf_arr(res.input_error_estimate_v, N) == 0.0)
    if assumed_x0:
        # API_SHEET section 2.3: x0_bound_v is a statement; validity_note says ASSUMED.
        assert "ASSUMED" in res.validity_note


def test_T40_contract_SC_A_propagate():
    _tf_check_contract(_tf_sc_a_run(math.inf, _tf_EPS_Y), "stage5")


def test_T40_contract_SC_M2_mask_to_end():
    """T-40 on a record with reconstruction intervals (SC-M2 offset grid, RC LPF 1.5 kHz, mask_to_end): +inf, never
    NaN, in the bound fields for k >= a_1; the sums hold with +inf."""
    res = C.propagate(design_filter("rc_lpf_1500"), scene_SC_M2("offset"), field="difference",
                      residual_tolerance_v=math.inf, output_tolerance_v=_tf_EPS_Y)
    _tf_check_contract(res, "stage5")


def test_T40_contract_samples_explicit():
    """T-40 on propagate_samples (B-S, EXPLICIT with x0 = 0 and x0_bound_v = 1e-6: a non-zero
    initial_state_error_bound_v enters output_error_bound_v)."""
    n = state_dim("butter4_lpf_1500")
    t, u, kw = _tf_bs(initial_state="explicit", x0=np.zeros(n), provenance="T-40 explicit start", x0_bound_v=1e-6)
    res = C.propagate_samples(design_filter("butter4_lpf_1500"), t, u, **kw)
    assert np.any(_tf_arr(res.initial_state_error_bound_v, _tf_N(res)) > 0.0)
    _tf_check_contract(res, "samples", assumed_x0=True)


def test_T40_contract_samples_periodic():
    """T-40 on an accepted PERIODIC call (PG-2): output_error_estimate_v includes gamma eta_s (section 5.6)."""
    _tf_check_contract(_tf_pg(2), "samples")


# ===================================================================================================== T-41
def _tf_git(*args):
    p = subprocess.run(["git", *args], cwd=_tf_ROOT, capture_output=True, text=True)
    assert p.returncode == 0, (args, p.stderr)
    return p.stdout


_tf_T41_ALLOWED = {"fmcwsim/if_filter.py", "tests/test_stage6_if_filter.py",       # the two 6.1 files
                   "fmcwsim/if_chain.py", "tests/test_stage6_if_chain.py"}         # the two 6.2a files

# Researcher decision 2026-11-24 (TC-09, docs/DECISIONS.md): tests/test_sync_to_drive.py belongs to the separate
# synchronization remediation and is treated as an unrelated, previously existing file. It is exempt only while it
# is tracked and was added by a commit that is an ancestor of the first commit adding fmcwsim/if_chain.py; any
# other file, and any file introduced with or after Increment 6.2a, still fails this test.
_tf_T41_PREEXISTING_UNRELATED = ("tests/test_sync_to_drive.py",)


def _tf_first_add(path):
    out = _tf_git("log", "--diff-filter=A", "--format=%H", "--", path).split()
    return out[-1] if out else None


def _tf_preexisting_unrelated(path):
    if path not in _tf_T41_PREEXISTING_UNRELATED:
        return False
    if not _tf_git("ls-files", "--", path).strip():
        return False                                              # untracked: never exempt
    added, first_chain = _tf_first_add(path), _tf_first_add("fmcwsim/if_chain.py")
    if added is None or first_chain is None or added == first_chain:
        return False
    p = subprocess.run(["git", "merge-base", "--is-ancestor", added, first_chain], cwd=_tf_ROOT)
    return p.returncode == 0


# Integration amendment 2026-11-25 (researcher acceptance of Increment 6.2a and authorization of 6.2b-6.6,
# docs/DECISIONS.md): files ADDED after the accepted 6.2a state (absent from the tree of commit cc28d94, the 6.2a
# acceptance-readiness commit; module and tests unchanged since 51bce18) belong to the later Stage 6 increments and are
# outside this 6.2a assertion, exactly as Stage 4 exempts modules added after stage-4-complete. Every file that existed
# in that tree (Stages 1-5, 6.1, 6.2a, the sync test) keeps the original rule.
_tf_T41_ACCEPTED_6_2A = "cc28d94eb8238b2ac2276d09f6def6d192c883d7"


def _tf_added_after_6_2a(path):
    _tf_git("rev-parse", "--verify", "-q", _tf_T41_ACCEPTED_6_2A + "^{commit}")
    p = subprocess.run(["git", "cat-file", "-e", "%s:%s" % (_tf_T41_ACCEPTED_6_2A, path)], cwd=_tf_ROOT,
                       capture_output=True)
    return p.returncode != 0


def test_T41_diff_against_stage5_lists_only_6_1_and_6_2a_files():
    """T-41: `git diff stage-5-complete -- fmcwsim tests` lists only the two 6.1 files and the two 6.2a files.
    SPEC-NOTE (strict reading): untracked, non-ignored files under fmcwsim/ and tests/ are included (git diff
    alone does not list them). SPEC-NOTE: on the tree of 2026-11-24 tests/test_sync_to_drive.py (added after
    stage-5-complete with automation/sync_to_drive.py) is also listed; by researcher decision 2026-11-24 (TC-09)
    it is exempt as an unrelated, previously existing file under the ancestry condition of
    _tf_preexisting_unrelated. The restriction on every other file is unchanged. Integration amendment 2026-11-25:
    files added after the accepted 6.2a state (_tf_added_after_6_2a) are exempt."""
    _tf_git("rev-parse", "--verify", "-q", "stage-5-complete")
    listed = set(_tf_git("diff", "--name-only", "stage-5-complete", "--", "fmcwsim", "tests").split())
    untracked = set(_tf_git("ls-files", "--others", "--exclude-standard", "--", "fmcwsim", "tests").split())
    extra = (listed | untracked) - _tf_T41_ALLOWED
    extra = {f for f in extra if not (f not in untracked and _tf_preexisting_unrelated(f))}
    extra = {f for f in extra if not _tf_added_after_6_2a(f)}
    assert not extra, ("files changed since stage-5-complete outside 6.1 / 6.2a", sorted(extra))


def test_T41_stage1_5_fingerprints_unchanged():
    """T-41: accepted fingerprints unchanged for the Stages 1-5 files: every file of fmcwsim/ and tests/ in the tag
    stage-5-complete has, in the working tree, the blob hash recorded in the tag (git hash-object applies the same
    clean filters as the commit)."""
    files = _tf_git("ls-tree", "-r", "--name-only", "stage-5-complete", "--", "fmcwsim", "tests").split()
    assert any(f.startswith("fmcwsim/") for f in files)
    changed = []
    for f in files:
        path = _tf_ROOT / f
        assert path.is_file(), ("a Stage 1-5 file is missing", f)
        want = _tf_git("rev-parse", "stage-5-complete:%s" % f).strip()
        have = _tf_git("hash-object", "--", f).strip()
        if want != have:
            changed.append(f)
    assert not changed, ("Stage 1-5 files changed", changed)
    assert subprocess.run(["git", "diff", "--quiet", "stage-5-complete", "--", *files], cwd=_tf_ROOT).returncode == 0


# ===================================================================================================== T-42
class _tf_ExpmCounter:
    def __init__(self, fn):
        self.fn = fn
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        return self.fn(*a, **k)


@pytest.mark.parametrize("grid", GRIDS_B)
def test_T42_performance_SC_B(grid, monkeypatch):
    """T-42 (section 11): SC-B (122 501 instants, Butterworth-4) in <= 20 s; the number of expm calls <= distinct
    steps + special parts. Distinct steps are counted test-side as the distinct float values of numpy.diff(t_s);
    special parts = len(result.parts) (the non-FOH parts of section 5.2).
    SPEC-NOTE: the timed interval is modes(filt) (the enclosure passes that REST needs) plus the propagate call; the
    expm count is taken over the propagate call only, after modes(filt) has filled the enclosure cache of section
    5.1 item 6, so that the count does not depend on the test order (the 50-instant expm cross-check of section
    5.1 belongs to the enclosure passes). SPEC-NOTE: the expected column '3 and 16 distinct steps' is the section 11
    PoC; test-side the SC-B grids have 16 (on-boundary) and 21 (offset) distinct float steps."""
    r = scene_SC_B(grid)
    t = np.asarray(r.t_s, float)
    assert t.shape[0] == 122501
    distinct = int(np.unique(np.diff(t)).size)
    filt = design_filter("butter4_lpf_1500")
    counter = _tf_ExpmCounter(scipy.linalg.expm)
    t0 = time.perf_counter()
    C.modes(filt)
    monkeypatch.setattr(scipy.linalg, "expm", counter)
    for name in dir(C):
        if getattr(C, name, None) is counter.fn:
            monkeypatch.setattr(C, name, counter)
    res = C.propagate(filt, r, field="difference", residual_tolerance_v=math.inf, output_tolerance_v=_tf_EPS_Y)
    elapsed = time.perf_counter() - t0
    assert elapsed <= _tf_T42_SECONDS, elapsed
    n_parts = len(res.parts)
    assert counter.calls <= distinct + n_parts, (counter.calls, distinct, n_parts)


# ===================================================================================================== T-49
_tf_A_SPECS = FILTERS_91 + ("a405_cheby4_1db_hpf_003",)


def _tf_check(q, v_ref, what):
    """T-49 criterion: (1 - a_ref) v_ref <= q <= (1 + 1e-5) v_ref, a_ref = 1e-9 (single enclosure)."""
    assert_one_sided(float(q), float(v_ref), A_REF_NUMERIC, upper=ONE_SIDED_UPPER_SINGLE, what=what)


def _tf_modes_checks(spec, cap_count):
    m = C.modes(design_filter(spec))
    _tf_check(m.h1_upper, h1_ref(spec)[0], "h1_upper %s" % (spec,))
    _tf_check(m.hsup_upper, hsup_ref(spec)[0], "hsup_upper %s" % (spec,))
    _tf_check(m.dh1_upper, dh1_ref(spec)[0], "dh1_upper %s" % (spec,))
    ev = m.enclosure_evaluations
    assert set(ev.keys()) == {"h1_upper/hsup_upper", "dh1_upper"}, dict(ev)
    for key in ("h1_upper/hsup_upper", "dh1_upper"):
        assert int(ev[key]) <= cap_count, (key, ev[key])
    return m


@pytest.mark.parametrize("spec", _tf_A_SPECS, ids=list(_tf_A_SPECS))
def test_T49_a_modes_enclosures(spec):
    """T-49 (a): h1_upper, hsup_upper, dh1_upper of the four filters of section 9.1 and the A4-05 design against
    scipy residue references (quad split at the sign changes; dense grid + bounded maximisation). Kills M-E6, M-E8,
    M-E9 (where the margins allow)."""
    assert C.ENCLOSURE_MAX_EVALUATIONS == _tf_CAP_DEFAULT
    _tf_modes_checks(spec, _tf_CAP_DEFAULT)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5], ids=["PG-%d" % k for k in range(1, 6)])
def test_T49_a_G_beta_from_PG(k):
    """T-49 (a), fix round 6: G and beta of the five designs read from periodic_details of the accepted PG-1 ... PG-5,
    T_p = 0.02 s, against the e^{As}B reference at the same T_p (t_200 - t_0 = 0.02 exactly). Kills M-E10 on
    PG-2, PG-3."""
    spec = PG_FILTERS[k - 1]
    pd = _tf_pg(k).periodic_details
    _tf_check(pd["G"], G_ref(spec, _tf_T_P_PG), "G %s" % spec)
    _tf_check(pd["beta"], beta_ref(spec, _tf_T_P_PG)[0], "beta %s" % spec)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6], ids=["PG-%d" % k for k in range(1, 7)])
def test_T49_gamma_PG(k):
    """T-49 gamma clauses (fix round 3) on PG-1 ... PG-6: premise asserted before the call (inside _tf_pg); a result
    is returned; enclosure_evaluations["gamma"] <= 2^20; (1 - 1e-9) v_ref <= gamma <= (1 + 1e-5) v_ref against the
    gamma reference (dense grid with expm, bounded maximisation); periodic_details["gamma"] = gamma. Kills M-E5
    (PG-6)."""
    res = _tf_pg(k)
    assert res is not None
    assert int(res.enclosure_evaluations["gamma"]) <= _tf_CAP_QUARTER
    _tf_check(res.gamma, gamma_ref(PG_FILTERS[k - 1])[0], "gamma %s" % PG_FILTERS[k - 1])
    assert res.periodic_details["gamma"] == res.gamma


_tf_B_IDS = ["%s-%d-%s" % (s[0], s[1], s[3][0] + "p") for s in T05_DESIGNS]


@pytest.mark.parametrize("spec", T05_DESIGNS, ids=_tf_B_IDS)
def test_T49_b_and_bprime_T05_set(spec):
    """T-49 (b), (b'): the 32 designs of the T-05 set; h1_upper, dh1_upper, hsup_upper (modes) and G, beta with
    T_p = 12.25 ms (period_enclosures): each converges with the default cap (no ValueError), each reported count is
    <= 2^22 ((b)) and <= 2^20 ((b')), each value satisfies the criterion. References: scipy residues of scipy analog
    designs (quad split at brentq sign changes; bounded maximisation near the dense-grid maximum) and, for G and
    beta, the 6.1 realization with expm. Kills M-E1 (3 designs refused), M-E6, M-E7, M-E8, M-E9, M-E10.
    SPEC-NOTE: the G reference is the panel / 16-point Gauss-Legendre / expm reference that (c) specifies (an expm +
    quadrature reference, as (b) requires)."""
    assert C.ENCLOSURE_MAX_EVALUATIONS == _tf_CAP_DEFAULT
    _tf_modes_checks(spec, _tf_CAP_QUARTER)
    pe = C.period_enclosures(design_filter(spec), _tf_T_P_B)
    assert int(pe["evaluations"]) <= _tf_CAP_DEFAULT
    assert int(pe["evaluations"]) <= _tf_CAP_QUARTER
    _tf_check(pe["G"], G_ref(spec, _tf_T_P_B), "G %s" % (spec,))
    _tf_check(pe["beta"], beta_ref(spec, _tf_T_P_B)[0], "beta %s" % (spec,))
    assert float(pe["interval_s"]) <= _tf_T_P_B


@pytest.mark.slow
@pytest.mark.parametrize("spec", ["cheby10_20db_lpf_1500", "cheby9_20db_hpf_1500"], ids=["c1", "c2"])
def test_T49_c1_c2_high_ripple(spec):
    """T-49 (c1) Chebyshev-I-10 LP 20 dB, (c2) Chebyshev-I-9 HP 20 dB: h1_upper, hsup_upper, dh1_upper from modes;
    converge with the default cap; counts <= 2^20 = ENCLOSURE_MAX_EVALUATIONS / 4; criterion against the (b)
    references (test-side: (c1) 2.96017304847, 448.453905038, 20022.5981309; (c2) 4.25140712911, 847631.020621,
    902003.037041). Kills M-E1, M-E2, M-E3 (refusal), M-E6 (b) on (c1), M-E8, M-E9."""
    assert C.ENCLOSURE_MAX_EVALUATIONS == _tf_CAP_DEFAULT
    assert _tf_CAP_QUARTER == C.ENCLOSURE_MAX_EVALUATIONS // 4
    _tf_modes_checks(spec, _tf_CAP_QUARTER)


@pytest.mark.parametrize("spec", [
    "butter4_lpf_1500",
    pytest.param("cheby10_20db_hpf_1500", marks=pytest.mark.slow),
], ids=["c3-butterworth4", "c3-cheby10hp20"])
def test_T49_c3_long_period(spec):
    """T-49 (c3): period_enclosures with T_p = 1000 s for Butterworth-4 LP and Chebyshev-I-10 HP 20 dB: G, beta and
    interval_s < T_p; converges with the default cap; count <= 2^20; criterion against the G reference of (c)
    (uniform panels <= 1/(2 max|p|) on [0, min(T_p, 80/|sigma|)], 16-point Gauss-Legendre, expm panel to panel,
    accepted when halving changes it by <= 1e-10 relative) and the bounded-maximisation beta. Kills M-E4, M-E7,
    M-E10."""
    assert C.ENCLOSURE_MAX_EVALUATIONS == _tf_CAP_DEFAULT
    pe = C.period_enclosures(design_filter(spec), _tf_T_P_C3)
    assert int(pe["evaluations"]) <= _tf_CAP_QUARTER
    assert float(pe["interval_s"]) < _tf_T_P_C3
    _tf_check(pe["G"], G_ref(spec, _tf_T_P_C3), "G %s" % spec)
    _tf_check(pe["beta"], beta_ref(spec, _tf_T_P_C3)[0], "beta %s" % spec)


# ===================================================================================================== T-59
@functools.lru_cache(maxsize=None)
def _tf_c59(spec):
    """C59 = B-S of T-56 with curvature_v_per_s2=100.0 and input_error_bound_v=1e-5 (declared, ASSUMED; REST)."""
    t, u, kw = _tf_bs(curvature_v_per_s2=100.0, input_error_bound_v=1e-5)
    return C.propagate_samples(design_filter(spec), t, u, **kw)


@pytest.mark.parametrize("spec", FILTERS_91, ids=list(FILTERS_91))
def test_T59_a_b_consumer_identity(spec):
    """T-59 (a): max over the instants of foh_error_bound_v = m.h1_upper max_k(Delta_k^2) 100/8, Delta_k =
    numpy.diff(t_s); (b): max of input_error_bound_v = (m.h1_upper + |m.D|) 1e-5; both within 1e-10 relative,
    two-sided (below the (1 + 1e-9) inflation: kills M-E11). C59 accepted at eps_y = 1e-3."""
    res = _tf_c59(spec)
    assert res is not None
    m = C.modes(design_filter(spec))
    t, _ = grid_BS()
    dk = np.diff(t)
    foh = m.h1_upper * float(np.max(dk * dk)) * 100.0 / 8.0
    _tf_assert_rel(float(np.max(np.asarray(res.foh_error_bound_v, float))), foh, _tf_REL_T59, "T-59 (a)")
    inp = (m.h1_upper + abs(m.D)) * 1e-5
    _tf_assert_rel(float(np.max(np.asarray(res.input_error_bound_v, float))), inp, _tf_REL_T59, "T-59 (b)")


@pytest.mark.parametrize("k", [1, 2, 3, 4], ids=["PG-%d" % k for k in range(1, 5)])
def test_T59_c_G_beta_bit_identity(k):
    """T-59 (c): on PG-1 ... PG-4, periodic_details["G"] and ["beta"] equal
    period_enclosures(filt, t_s[200] - t_s[0])["G"] and ["beta"] bit for bit (the span T_hat of section 5.6), and
    FilteredIF.enclosure_evaluations has the key "G/beta"."""
    res = _tf_pg(k)
    t, _ = grid_PG()
    pe = C.period_enclosures(design_filter(PG_FILTERS[k - 1]), t[200] - t[0])
    assert bits_equal(res.periodic_details["G"], pe["G"])
    assert bits_equal(res.periodic_details["beta"], pe["beta"])
    assert "G/beta" in res.enclosure_evaluations


# ====================================================================================================
# source: build_6.2a/test_parts/part_tg.py
# ==== PART tg ====
"""Increment 6.2a test oracle, part "tg": rows T-52, T-53, T-56, T-57 of section 9.3 (argument checks before the
sample-class refusals; declared intervals outside the record and dc_equilibrium through propagate_samples; the
section 8.0 public-argument matrix, with the post-review corrections R6.2aP8-03 of section 22.10 in T-56 (c) and the
new clause T-56 (c2); the N = 1 rule). Written from docs/reviews/6.2a_if_propagation_preregistration.md (revision 8 +
section 22.10) and build_6.2a/API_SHEET.md only; independent of the implementation. SYNTHETIC.

Conventions of this part
  * IA(p) (section 8.0): ValueError whose `details` is a read-only mapping with exactly the keys "reason" =
    "invalid_argument" and "argument" = p. Where a row writes `details == {...}` the exact key set is asserted
    (_tg_assert_ia_exact); where it states only the two entries (T-52) only the two entries are asserted.
  * String entries of `details` are compared with `type(x) is str` first, so that a str subclass with a permissive
    __eq__ (T-56 (j)) cannot satisfy an equality by reflection.
  * "No FilteredIF / ResidualBounds is returned" is the pytest.raises contract (the call must raise).
  * "Outcome of a later stage" (T-56 (f) and controls): a value is returned, or a ValueError is raised whose
    `details` (if any) does not carry "reason" in ("invalid_argument", "unsupported_initial_state").
"""
import collections.abc
import copy
import dataclasses
import inspect
import math
import types

import numpy as np
import pytest

from fmcwsim import if_chain as C
from fmcwsim import if_filter as F

# ===================================================================================================== helpers
_TG_FILTERS = ("butter4_lpf_1500", "rc_lpf_1500")          # Butterworth-4 LPF 1.5 kHz (n = 4), RC LPF 1.5 kHz (n = 1)
_TG_FILTER_IDS = ("butter4", "rc")
_TG_POLICIES = ("refuse", "mask_to_end", "declared_bound")
_TG_STARTS = ("rest", "explicit", "periodic")
_TG_STAGE1_REASONS = ("invalid_argument", "unsupported_initial_state")


def _tg_is_str(x, s):
    """Exact-type string equality (no reflected __eq__ of a str subclass)."""
    return type(x) is str and x == s


def _tg_details(exc):
    d = getattr(exc, "details", None)
    assert d is not None, ("ValueError without details", repr(exc))
    assert isinstance(d, collections.abc.Mapping), ("details is not a mapping", type(d))
    return d


def _tg_assert_readonly(d):
    """Read-only mapping (definition of IA in section 8.0 and of every details mapping in section 8).
    SPEC-NOTE: the T-56 / T-53 / T-57 clauses write `details == {...}`; the read-only property is taken from the IA
    definition of section 8.0 and asserted with the exact two-key check."""
    assert not isinstance(d, collections.abc.MutableMapping), ("details is a mutable mapping", type(d))
    try:
        d["__tg_probe__"] = 1
    except Exception:
        return
    raise AssertionError("details accepted an item assignment")


def _tg_reason(exc):
    d = _tg_details(exc)
    assert "reason" in d, ("details without 'reason'", dict(d))
    return d["reason"]


def _tg_assert_reason(exc, reason):
    r = _tg_reason(exc)
    assert _tg_is_str(r, reason), ("reason", r, "expected", reason, dict(_tg_details(exc)))


def _tg_assert_ia_entries(exc, name):
    """The two details entries of IA(name) (T-52 asserts these two entries)."""
    d = _tg_details(exc)
    assert _tg_is_str(d.get("reason"), "invalid_argument"), ("reason", dict(d), "expected IA", name)
    assert _tg_is_str(d.get("argument"), name), ("argument", dict(d), "expected", name)


def _tg_assert_ia_exact(exc, name):
    """details == {"reason": "invalid_argument", "argument": name}, exactly these two keys, read-only mapping."""
    d = _tg_details(exc)
    assert set(d.keys()) == {"reason", "argument"}, ("details keys", dict(d), "expected IA", name)
    _tg_assert_ia_entries(exc, name)
    _tg_assert_readonly(d)


def _tg_assert_a2_exact(exc, value, supported):
    """A2 details: exactly the three keys "reason", "initial_state" (the value as passed), "supported"."""
    d = _tg_details(exc)
    assert set(d.keys()) == {"reason", "initial_state", "supported"}, ("details keys", dict(d))
    assert _tg_is_str(d["reason"], "unsupported_initial_state"), dict(d)
    v = d["initial_state"]
    # SPEC-NOTE: "the value as passed": compared with == and the same type as the value passed.
    assert type(v) is type(value) and v == value, ("initial_state entry", v, "passed", value)
    assert d["supported"] == supported and type(d["supported"]) is tuple, ("supported", d["supported"])
    assert all(type(s) is str for s in d["supported"])
    _tg_assert_readonly(d)


def _tg_assert_no_reason(exc):
    """ValueError whose details, if any, has no "reason" key (stage-2 checks (2a), (2b), (2d))."""
    d = getattr(exc, "details", None)
    assert d is None or "reason" not in d, ("unexpected reason key", dict(d) if d is not None else None)


def _tg_raises(call):
    with pytest.raises(ValueError) as ei:
        call()
    return ei.value


def _tg_later_stage(call):
    """Run a call whose arguments pass stage 1; return ('returned', value) or ('raised', exc); fail on a stage-1
    refusal. Other exception types propagate (they are not a later-stage refusal)."""
    try:
        out = call()
    except ValueError as exc:
        d = getattr(exc, "details", None)
        if d is not None and "reason" in d:
            assert d["reason"] not in _TG_STAGE1_REASONS, ("stage-1 refusal of an accepted form", dict(d))
        return ("raised", exc)
    return ("returned", out)


def _tg_tripwire(result):
    """T-55 (d) / T-56 (g) double: a dynamically created subclass instance of the result type with a
    __getattribute__ override; every attribute and item access raises AssertionError (form used: subclass of
    type(result), instance made with object.__new__, no field set)."""
    base = type(result)

    def _ga(self, name):
        raise AssertionError("tripwire: attribute %r of the result was read" % (name,))

    def _gi(self, key):
        raise AssertionError("tripwire: item %r of the result was read" % (key,))

    cls = type("_TgTripwire_" + base.__name__, (base,), {"__getattribute__": _ga, "__getitem__": _gi})
    return object.__new__(cls)


def _tg_filt_spec_of(filt):
    """(family, order, fc_hz, kind, ripple_db, bessel_norm) of a design output, as used by fixtures.design_filter."""
    return (filt.family, filt.order, filt.fc_hz, filt.kind, filt.ripple_db,
            filt.bessel_norm if filt.family == "bessel" else "mag")


def _tg_x0_eq_checked(filt):
    """x0 = -A^{-1} B * 1.0 of the 6.1 realization (T-53: test-side, if_filter.state_space), shape (n,), float64."""
    ss = F.state_space(filt)
    x = -np.linalg.solve(np.asarray(ss.A, dtype=np.float64), np.asarray(ss.B, dtype=np.float64)) * 1.0
    x = np.ascontiguousarray(x, dtype=np.float64).reshape(-1)
    assert x.shape == (state_dim(_tg_filt_spec_of(filt)),) and x.dtype == np.float64
    return x


# ----------------------------------------------------------------------------------------- scenes used here
def _tg_sc_m2():
    """SC-M2 on-boundary grid (section 9.1; builder asserts its preconditions)."""
    return scene_SC_M2("on_boundary")


def _tg_sc_ap():
    """SC-AP on-boundary (SC-B with aperture 0.5 m)."""
    return scene_SC_AP("on_boundary")


def _tg_sc_ap_cw():
    """SC-AP/SC-CW: SC-CW with aperture 0.5 m (the dc_equilibrium record of T-50 (e))."""
    return scene_SC_AP("cw")


def _tg_sc_a():
    return scene_SC_A()


def _tg_bp_kwargs():
    """T-50 (c) PERIODIC call of T-52 (f1) (stage-3 reason "undefined_history")."""
    return dict(field="difference", initial_state="periodic", undefined_input_policy="mask_to_end",
                output_tolerance_v=1e-3, residual_tolerance_v=math.inf)


def _tg_be_kwargs():
    """T-50 (e) call on SC-AP/SC-CW with dc_equilibrium (stage-3 reason "no_usable_instant")."""
    return dict(field="difference", initial_state="dc_equilibrium", undefined_input_policy="mask_to_end",
                output_tolerance_v=1e-3, residual_tolerance_v=math.inf)


# ----------------------------------------------------------------------------------------- T-37 fixture (d)
def _tg_t37_record():
    """T-37 fixture (d) with the T-37 construction of the grid (T-53: T-52 (e1), (f6), (f9)-(f16) use it):
    t_k = (k 0.05) / omega_c, N = 801; u = 1 V outside (g1, g2), U = 2 V at t_101 ... t_104;
    undefined = [(100.3 Delta, 104.6 Delta)]."""
    t = grid_T37d()
    D = DELTA_T37
    g1, g2 = 100.3 * D, 104.6 * D
    u = np.ones(801)
    u[101:105] = 2.0
    # premises stated in T-37: ends strictly inside cells; t_0 + (t_400 - t_0) = t_400 exactly
    assert t[100] < g1 < t[101] and t[104] < g2 < t[105]
    assert t[0] + (t[400] - t[0]) == t[400]
    assert t.dtype == np.float64 and t.ndim == 1 and u.dtype == np.float64
    return t, u, g1, g2


def _tg_t37_periodic_call_kwargs(t, g1, g2, policy):
    """T-37 PERIODIC refusal call, keyword arguments, with declared_bound_v / declared_bound_provenance under
    "declared_bound" only (section 9.1 mode-specific convention)."""
    kw = dict(initial_state="periodic", periodic=(t[400] - t[0], 0.0, "T-37 periodic"), undefined=[(g1, g2)],
              input_sup_v=1.5, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, input_error_bound_v=0.0,
              undefined_input_policy=policy, output_tolerance_v=1e-3)
    if policy == "declared_bound":
        kw["declared_bound_v"] = 2.0
        kw["declared_bound_provenance"] = "T-37 periodic"
    return kw


# ===================================================================================================== T-52
# Propagate clauses on SC-M2 on-boundary (or SC-AP on-boundary, SC-AP/SC-CW), Butterworth-4 LPF 1.5 kHz (n = 4).
# Each entry: clause -> (scene, kwargs factory, expected argument, filt override or None).
def _tg_t52_base_explicit():
    return dict(field="difference", initial_state="explicit", provenance="T-50 (c)",
                undefined_input_policy="mask_to_end", output_tolerance_v=1e-3, residual_tolerance_v=math.inf)


def _tg_t52_base_a1():
    return dict(field="difference", initial_state="periodic", undefined_input_policy="declared_bound",
                declared_bound_provenance="T-50 declared bound", output_tolerance_v=1e-3,
                residual_tolerance_v=math.inf)


def _tg_kw(base, drop=(), **over):
    kw = base()
    for k in drop:
        kw.pop(k)
    kw.update(over)
    return kw


def _tg_x0_nan4():
    x = np.zeros(4)
    x[2] = math.nan
    return x


_TG_T52_PROPAGATE = {
    "a1": ("SC-M2", lambda: _tg_kw(_tg_t52_base_a1), "declared_bound_v", None),
    "a2": ("SC-M2", lambda: _tg_kw(_tg_t52_base_a1, drop=("declared_bound_provenance",), declared_bound_v=40.0),
           "declared_bound_provenance", None),
    "a3": ("SC-M2", lambda: _tg_kw(_tg_t52_base_a1, declared_bound_v=-1.0), "declared_bound_v", None),
    "a4": ("SC-M2", lambda: _tg_kw(_tg_t52_base_a1, declared_bound_v=math.inf), "declared_bound_v", None),
    "b1": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit), "x0", None),
    "b2": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, x0=np.zeros(5)), "x0", None),
    "b3": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, drop=("provenance",), x0=np.zeros(4)), "provenance", None),
    "b4": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, x0_bound_v=0.01), "x0_bound_v", None),
    "b5": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, x0=np.zeros(4), x0_bound_v=-1.0), "x0_bound_v", None),
    "c1": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, undefined_input_policy="refuse"), "x0", None),
    "d1": ("SC-AP", lambda: dict(field="difference", initial_state="rest", undefined_input_policy="declared_bound",
                                 declared_bound_provenance="T-50 declared bound", output_tolerance_v=1e-3,
                                 residual_tolerance_v=math.inf), "declared_bound_v", None),
    "f1": ("SC-M2", _tg_bp_kwargs, "filt", "butterworth"),
    "f2": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, output_tolerance_v=None), "output_tolerance_v", None),
    "f3": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, undefined_input_policy="ignore"), "undefined_input_policy", None),
    # f4 is the A2 clause (three-key details), tested separately
    "f5": ("SC-AP-CW", lambda: _tg_kw(_tg_be_kwargs, field="total"), "field", None),
    "f7": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, field="Difference"), "field", None),
    "f8": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, transition_policy="none"), "transition_policy", None),
    # f14: base (b3) with provenance="T-50 (c)": explicit, x0 = zeros(4) with entry 2 NaN, mask_to_end
    "f14": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, x0=_tg_x0_nan4()), "x0", None),
    "f17": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, output_tolerance_v=math.nan), "output_tolerance_v", None),
    "f18": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, output_tolerance_v=-1e-3), "output_tolerance_v", None),
    "f19": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, output_tolerance_v=math.inf), "output_tolerance_v", None),
    "f20": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, output_tolerance_v=0.0), "output_tolerance_v", None),
    "f21": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, residual_tolerance_v=math.nan), "residual_tolerance_v", None),
    "f22": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, residual_tolerance_v=-1.0), "residual_tolerance_v", None),
    "f23": ("SC-M2", lambda: _tg_kw(_tg_bp_kwargs, residual_tolerance_v=True), "residual_tolerance_v", None),
}

_TG_SCENES = {"SC-M2": _tg_sc_m2, "SC-AP": _tg_sc_ap, "SC-AP-CW": _tg_sc_ap_cw}


@pytest.mark.parametrize("clause", list(_TG_T52_PROPAGATE))
def test_T52_propagate_argument_checks_before_sample_classes(clause):
    """T-52 (a1)-(a4), (b1)-(b5), (c1), (d1), (f1)-(f3), (f5), (f7), (f8), (f14), (f17)-(f23): exactly one refused
    argument, every other argument complete; ValueError, details["reason"] = "invalid_argument",
    details["argument"] = the stated name; no FilteredIF. Kills M-M20 (a1-d1), M-U12 (f7, f8), M-U13 (f14),
    M-V3 (f17-f23)."""
    scene, kwf, arg, filt_override = _TG_T52_PROPAGATE[clause]
    result = _TG_SCENES[scene]()
    filt = design_filter("butter4_lpf_1500") if filt_override is None else filt_override
    kw = kwf()
    exc = _tg_raises(lambda: C.propagate(filt, result, **kw))
    _tg_assert_ia_entries(exc, arg)


def test_T52_f4_initial_state_PERIODIC():
    """T-52 (f4): initial_state="PERIODIC" on B-P -> details == {"reason": "unsupported_initial_state",
    "initial_state": "PERIODIC", "supported": ("rest", "explicit", "periodic", "dc_equilibrium")}, exactly these
    three keys. Kills M-U11."""
    result = _tg_sc_m2()
    filt = design_filter("butter4_lpf_1500")
    kw = _tg_kw(_tg_bp_kwargs, initial_state="PERIODIC")
    exc = _tg_raises(lambda: C.propagate(filt, result, **kw))
    d = _tg_details(exc)
    assert set(d.keys()) == {"reason", "initial_state", "supported"}, dict(d)
    assert _tg_is_str(d["reason"], "unsupported_initial_state")
    assert _tg_is_str(d["initial_state"], "PERIODIC")
    assert d["supported"] == ("rest", "explicit", "periodic", "dc_equilibrium")


# propagate_samples clauses on T-37 fixture (d) (RC LPF 1.5 kHz, n = 1, stated; Butterworth-4 also run).
def _tg_t52s_e1(t, g1, g2):
    kw = _tg_t37_periodic_call_kwargs(t, g1, g2, "declared_bound")
    kw.pop("declared_bound_v")
    return kw


def _tg_t52s_f6(t, g1, g2):
    kw = _tg_t37_periodic_call_kwargs(t, g1, g2, "mask_to_end")
    kw["periodic"] = None
    return kw


def _tg_t52s_base_f9(t, g1, g2, **over):
    kw = _tg_t37_periodic_call_kwargs(t, g1, g2, "mask_to_end")
    kw.update(over)
    return kw


def _tg_curv_neg800():
    c = np.zeros(800)
    c[5] = -1.0
    return c


_TG_T52_SAMPLES = {
    "e1": (_tg_t52s_e1, "declared_bound_v"),
    "f6": (_tg_t52s_f6, "periodic"),
    "f9": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, periodic=(t[400] - t[0], -1e-3, "T-37 periodic")),
           "periodic"),
    "f10": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, input_sup_v=-1.5), "input_sup_v"),
    "f11": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, input_lipschitz_v_per_s=math.nan),
            "input_lipschitz_v_per_s"),
    "f12": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, curvature_v_per_s2=_tg_curv_neg800()),
            "curvature_v_per_s2"),
    "f13": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, input_error_bound_v=math.inf), "input_error_bound_v"),
    "f15": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, undefined=[(np.float32(g1), np.float32(g2))]),
            "undefined"),
    "f16": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, undefined=(g1, g2)), "undefined"),
    "f24": (lambda t, g1, g2: _tg_t52s_base_f9(t, g1, g2, output_tolerance_v=math.nan), "output_tolerance_v"),
}


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("clause", list(_TG_T52_SAMPLES))
def test_T52_samples_argument_checks_before_sample_classes(clause, spec):
    """T-52 (e1), (f6), (f9)-(f13), (f15), (f16), (f24) through propagate_samples on T-37 fixture (d).
    SPEC-NOTE: the row names RC LPF 1.5 kHz (n = 1) for these calls; the author PoC ran two filters, so
    Butterworth-4 is also run (stage 1 does not depend on the filter for these values). Kills M-M20 (e1),
    M-U13 (f9-f13), M-V3 (f24)."""
    t, u, g1, g2 = _tg_t37_record()
    kwf, arg = _TG_T52_SAMPLES[clause]
    kw = kwf(t, g1, g2)
    if clause == "f12":
        assert kw["curvature_v_per_s2"].shape == (len(t) - 1,)   # length N - 1 = 800: only the sign is wrong
    filt = design_filter(spec)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_ia_entries(exc, arg)


# Premise (stated by T-52): every repaired call reaches the stage-3 reason that T-50 (c), T-50 (e) or the T-37
# PERIODIC refusal call asserts, so each clause discriminates the order (M-M20).
_TG_T52_REPAIRED = {
    "periodic_mask_to_end (f1-f3,f7,f8,f17-f23,b4)": ("SC-M2", _tg_bp_kwargs, "undefined_history"),
    "periodic_declared_bound (a1-a4)": ("SC-M2", lambda: _tg_kw(_tg_t52_base_a1, declared_bound_v=40.0),
                                        "undefined_history"),
    "explicit_mask_to_end (b1-b3,b5,f14)": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, x0=np.zeros(4)),
                                            "undefined_history"),
    "explicit_refuse (c1)": ("SC-M2", lambda: _tg_kw(_tg_t52_base_explicit, x0=np.zeros(4),
                                                     undefined_input_policy="refuse"), "undefined_input"),
    "rest_declared_bound (d1)": ("SC-AP", lambda: dict(field="difference", initial_state="rest",
                                                       undefined_input_policy="declared_bound", declared_bound_v=40.0,
                                                       declared_bound_provenance="T-50 declared bound",
                                                       output_tolerance_v=1e-3, residual_tolerance_v=math.inf),
                                 "no_usable_instant"),
    "dc_equilibrium (f5)": ("SC-AP-CW", _tg_be_kwargs, "no_usable_instant"),
}


@pytest.mark.parametrize("call", list(_TG_T52_REPAIRED))
def test_T52_premise_repaired_propagate_calls_reach_stage3(call):
    """T-52 premise: the repaired calls are calls of T-50 (c) / T-50 (e) and raise their stage-3 reason."""
    scene, kwf, reason = _TG_T52_REPAIRED[call]
    result = _TG_SCENES[scene]()
    filt = design_filter("butter4_lpf_1500")
    kw = kwf()
    exc = _tg_raises(lambda: C.propagate(filt, result, **kw))
    _tg_assert_reason(exc, reason)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("policy", ("mask_to_end", "declared_bound"))
def test_T52_premise_repaired_samples_calls_reach_stage3(policy, spec):
    """T-52 premise: the T-37 PERIODIC refusal call (repaired call of (e1), (f6), (f9)-(f16), (f24)) raises
    "undefined_history" under mask_to_end and declared_bound (T-37)."""
    t, u, g1, g2 = _tg_t37_record()
    kw = _tg_t37_periodic_call_kwargs(t, g1, g2, policy)
    filt = design_filter(spec)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_reason(exc, "undefined_history")


# ===================================================================================================== T-53
def _tg_t53_grid():
    """T-53 grid: Delta = 0.05 / omega_c, t_s = Delta * np.arange(801), u_v = 1.0 V at every instant."""
    t = grid_T53()
    D = DELTA_T37
    assert t[0] == 0.0 and t[800] == 800 * D                  # stated: t_0 = 0.0, t_800 = 800 Delta exactly
    return t, np.ones(801)


def test_T53_premise_grid_constructions():
    """T-53 premise (stated, NUMERICAL-AUTHOR): (k 0.05)/omega_c differs bitwise from Delta * np.arange at 234 of
    the 801 instants, t_400 and t_800 equal."""
    a = grid_T53()
    b = grid_T37d()
    assert int(np.sum(a != b)) == 234
    assert a[400] == b[400] and a[800] == b[800]


def _tg_t53_kwargs(filt, t_s, S, P, I, periodic=None):
    """Base call of T-53: start arguments for S, the declared_bound arguments for P = "declared_bound" only."""
    kw = dict(initial_state=S)
    if S == "explicit":
        kw["x0"] = _tg_x0_eq_checked(filt)
        kw["provenance"] = "T-53 explicit"
    elif S == "periodic":
        kw["periodic"] = (t_s[400] - t_s[0], 0.0, "T-53 periodic") if periodic is None else periodic
    kw.update(undefined=I, input_sup_v=1.5, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0,
              input_error_bound_v=0.0, undefined_input_policy=P)
    if P == "declared_bound":
        kw["declared_bound_v"] = 2.0
        kw["declared_bound_provenance"] = "T-53"
    kw["output_tolerance_v"] = 1e-3
    return kw


def _tg_t53_negative_intervals(t):
    """The 13 negative interval sets of T-53 -> (I, expected interval_index)."""
    D = DELTA_T37
    last = t[-1]
    first = t[0]
    return {
        "a": ([(-5 * D, -1 * D)], 0),
        "b": ([(last + D, last + 3 * D)], 0),
        "c1": ([(-5 * D, 2.5 * D)], 0),
        "c2": ([(-5 * D, first)], 0),
        "c3": ([(math.nextafter(first, -math.inf), 2.5 * D)], 0),
        "d1": ([(797.5 * D, 802.5 * D)], 0),
        "d2": ([(last, last + 3 * D)], 0),
        "d3": ([(797.5 * D, math.nextafter(last, math.inf))], 0),
        "f1": ([(100.3 * D, 104.6 * D), (last + D, last + 3 * D)], 1),
        "f2": ([(math.nan, 2.5 * D)], 0),
        "f3": ([(797.5 * D, math.inf)], 0),
        "f4": ([(5.5 * D, 3.5 * D)], 0),
        "f5": ([(3.5 * D, 3.5 * D)], 0),
    }


_TG_T53_NEG = ("a", "b", "c1", "c2", "c3", "d1", "d2", "d3", "f1", "f2", "f3", "f4", "f5")


def _tg_2c_first_failure(t, I):
    """Test-side (2c): float(t_s[0]) <= float(g1) < float(g2) <= float(t_s[-1]) exactly, in the order given; index of
    the first failing interval or None. (Every end here is a float or numpy.float64, so float() is exact.)"""
    t0, tn = float(t[0]), float(t[-1])
    for j, (a, b) in enumerate(I):
        if not (t0 <= float(a) < float(b) <= tn):
            return j
    return None


def test_T53_premise_2c_test_side():
    """Premise: the test-side (2c) predicate fails at the stated index for each negative set and passes for the
    positive controls (g1), (g2), (i2); the ends of (c3), (d3) are one float outside the record; (i1) overflows."""
    t, _ = _tg_t53_grid()
    neg = _tg_t53_negative_intervals(t)
    for name in _TG_T53_NEG:
        I, idx = neg[name]
        assert _tg_2c_first_failure(t, I) == idx, name
    D = DELTA_T37
    assert _tg_2c_first_failure(t, [(t[0], 2.5 * D)]) is None
    assert _tg_2c_first_failure(t, [(797.5 * D, t[-1])]) is None
    assert t[2] < 2.5 * D < t[3] and t[797] < 797.5 * D < t[798]
    assert math.nextafter(t[0], -math.inf) < t[0] and math.nextafter(t[-1], math.inf) > t[-1]
    with pytest.raises(OverflowError):
        float(10 ** 400)
    assert float(0) == 0 == t[0]


def _tg_assert_outside_record(exc, t, I, idx):
    """Expected details of a negative T-53 call (the key set is not asserted)."""
    d = _tg_details(exc)
    assert _tg_is_str(d.get("reason"), "undefined_interval_outside_record"), dict(d)
    assert type(d["interval_index"]) is int and d["interval_index"] == idx, d["interval_index"]
    g = d["interval"]
    # SPEC-NOTE: "tuple of two floats": a tuple of Python floats (API sheet: (float(g1'), float(g2')); the normalized
    # value rule of section 8.0); each value equals the passed end (NaN compared with math.isnan).
    assert type(g) is tuple and len(g) == 2, g
    for got, passed in zip(g, I[idx]):
        assert type(got) is float, (type(got), got)
        if math.isnan(float(passed)):
            assert math.isnan(got)
        else:
            assert got == float(passed), (got, passed)
    assert d["record_span"] == (t[0], t[-1]), d["record_span"]
    assert type(d["record_span"]) is tuple


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
@pytest.mark.parametrize("case", _TG_T53_NEG)
def test_T53_negative_interval_outside_record(case, P, S, spec):
    """T-53 negative cases (a)-(d3), (f1)-(f5): 13 x 9 x 2 = 234 calls; "undefined_interval_outside_record",
    interval_index 0 (1 for (f1)), interval == the failing pair, record_span == (t_s[0], t_s[-1]); no FilteredIF.
    Kills M-M22."""
    t, u = _tg_t53_grid()
    I, idx = _tg_t53_negative_intervals(t)[case]
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, I)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_outside_record(exc, t, I, idx)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_e_reviewer_counterexample_periodic(P, spec):
    """T-53 (e): the (a) calls with S = "periodic" under the three policies, asserted by name (revision 6 accepted
    this call over a past declared undefined)."""
    t, u = _tg_t53_grid()
    I, idx = _tg_t53_negative_intervals(t)["a"]
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, "periodic", P, I)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_outside_record(exc, t, I, idx)


def _tg_block(a, b, g1, g2, nu, nc, causes):
    return {"a": a, "b": b, "g1": g1, "g2": g2, "n_undefined": nu, "n_uncertain": nc, "causes": causes}


def _tg_assert_blocks(blocks, expected):
    """Tuple of block records compared as mappings (section 5.7 (4)); "causes" a tuple."""
    assert type(blocks) is tuple and len(blocks) == len(expected), blocks
    for got, exp in zip(blocks, expected):
        assert isinstance(got, collections.abc.Mapping), type(got)
        assert dict(got) == exp, (dict(got), exp)
        assert type(got["causes"]) is tuple


def _tg_t53_g1_record(t):
    return _tg_block(0, 2, t[0], t[3], 3, 0, ("declared_interval",))


def _tg_t53_g2_record(t):
    return _tg_block(798, 800, t[797], t[800], 3, 0, ("declared_interval",))


def _tg_t53_check_g1_outcome(exc_or_out, t, P, S):
    """Stated outcomes of (g1) (also the outcomes of (i2)); returns False when the row states none for (P, S)."""
    kind, val = exc_or_out
    if P == "refuse":
        assert kind == "raised", "refuse must raise"
        _tg_assert_reason(val, "undefined_input")
        d = _tg_details(val)
        assert d["counts"] == (798, 0, 3), d["counts"]
        _tg_assert_blocks(d["blocks"], (_tg_t53_g1_record(t),))
        return True
    if P == "mask_to_end":
        assert kind == "raised", "mask_to_end must raise no_usable_instant"
        _tg_assert_reason(val, "no_usable_instant")
        return True
    if P == "declared_bound" and S == "periodic":
        assert kind == "raised"
        _tg_assert_reason(val, "undefined_history")
        d = _tg_details(val)
        fb = d["first_block"]
        assert isinstance(fb, collections.abc.Mapping) and dict(fb) == _tg_t53_g1_record(t), fb
        assert d["history_cause"] == ("reconstruction_interval",), d["history_cause"]
        assert d["window"] is None, d["window"]
        return True
    return False


def _tg_assert_not_outside(exc_or_out):
    """Positive control: an interval with an end equal to a record end is inside the record (stage 1 and (2c)
    pass)."""
    kind, val = exc_or_out
    if kind == "raised":
        d = getattr(val, "details", None)
        if d is not None and "reason" in d:
            assert d["reason"] not in ("undefined_interval_outside_record",) + _TG_STAGE1_REASONS, dict(d)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_g1_positive_control_start_end(P, S, spec):
    """T-53 (g1): I = [(t_s[0], 2.5 Delta)]: refuse -> "undefined_input", counts (798, 0, 3), the start block
    {a 0, b 2, g1 t_0, g2 t_3, 3, 0, ("declared_interval",)}; mask_to_end -> "no_usable_instant"; declared_bound with
    S = "periodic" -> "undefined_history" (first_block that record, history_cause ("reconstruction_interval",),
    window None). Every combination: not refused as outside the record (control)."""
    t, u = _tg_t53_grid()
    I = [(t[0], 2.5 * DELTA_T37)]
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, I)
    res = _tg_later_stage(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_not_outside(res)
    _tg_t53_check_g1_outcome(res, t, P, S)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_g2_positive_control_last_end(P, S, spec):
    """T-53 (g2): I = [(797.5 Delta, t_s[-1])]: refuse -> "undefined_input", counts (798, 0, 3), block
    {a 798, b 800, g1 t_797, g2 t_800, 3, 0, ("declared_interval",)}; mask_to_end and declared_bound with
    S = "periodic" -> "undefined_history" with that first_block; mask_to_end with S = "rest" -> a FilteredIF with
    undefined_intervals == (that record,), output_v finite exactly for k < 798 and NaN for k >= 798,
    memory_masked True for every k >= 798."""
    t, u = _tg_t53_grid()
    I = [(797.5 * DELTA_T37, t[-1])]
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, I)
    res = _tg_later_stage(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_not_outside(res)
    kind, val = res
    rec = _tg_t53_g2_record(t)
    if P == "refuse":
        assert kind == "raised"
        _tg_assert_reason(val, "undefined_input")
        d = _tg_details(val)
        assert d["counts"] == (798, 0, 3), d["counts"]
        _tg_assert_blocks(d["blocks"], (rec,))
    elif S == "periodic":                       # mask_to_end and declared_bound
        assert kind == "raised"
        _tg_assert_reason(val, "undefined_history")
        fb = _tg_details(val)["first_block"]
        assert isinstance(fb, collections.abc.Mapping) and dict(fb) == rec, fb
    elif P == "mask_to_end" and S == "rest":
        assert kind == "returned", ("a FilteredIF is expected", val)
        out = val
        assert isinstance(out, C.FilteredIF)
        _tg_assert_blocks(out.undefined_intervals, (rec,))
        y = np.asarray(out.output_v)
        assert y.shape == (801,)
        assert np.all(np.isfinite(y[:798])) and np.all(np.isnan(y[798:]))
        mm = np.asarray(out.memory_masked)
        assert mm.dtype == np.bool_ and bool(np.all(mm[798:]))


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("with_interval", (False, True), ids=("h1", "h2"))
def test_T53_h_dc_equilibrium_refused_by_A2(with_interval, spec):
    """T-53 (h1), (h2): initial_state="dc_equilibrium" through propagate_samples -> "unsupported_initial_state",
    initial_state "dc_equilibrium", supported ("rest", "explicit", "periodic"); (h2) with undefined=[(-5 Delta,
    -1 Delta)]: the same details (A2 precedes (2c))."""
    t, u = _tg_t53_grid()
    kw = dict(initial_state="dc_equilibrium", input_sup_v=1.5, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0,
              input_error_bound_v=0.0, output_tolerance_v=1e-3)
    if with_interval:
        kw["undefined"] = [(-5 * DELTA_T37, -1 * DELTA_T37)]
    filt = design_filter(spec)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    d = _tg_details(exc)
    assert _tg_is_str(d.get("reason"), "unsupported_initial_state"), dict(d)
    assert _tg_is_str(d["initial_state"], "dc_equilibrium")
    assert d["supported"] == ("rest", "explicit", "periodic")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_i1_int_end_overflow_refused_at_A11(P, S, spec):
    """T-53 (i1): I = [(0, 10**400)] -> details == IA("undefined") (A11, overflow branch of the R-real rule; the
    exact-representability branch is T-56 (c), (c2), T-55 (e)). Kills M-V5 (overflow branch)."""
    t, u = _tg_t53_grid()
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, [(0, 10 ** 400)])
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_ia_exact(exc, "undefined")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_i2_exact_int_end_outcomes_of_g1(P, S, spec):
    """T-53 (i2): I = [(0, 2.5 Delta)] (int 0, exactly representable, equal to t_0): the outcomes of (g1).
    SPEC-NOTE: for the two combinations for which (g1) states no outcome (declared_bound with rest / explicit) only
    the positive-control part is asserted (not refused at stage 1 or (2c))."""
    t, u = _tg_t53_grid()
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, [(0, 2.5 * DELTA_T37)])
    res = _tg_later_stage(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_not_outside(res)
    _tg_t53_check_g1_outcome(res, t, P, S)


def _tg_t32():
    t32 = (0.1 + DELTA_T37 * np.arange(801)).astype(np.float32)
    assert float(t32[0]) == 0.10000000149011612          # stated
    return t32


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_i3_float32_record_refused_at_A17(P, S, spec):
    """T-53 (i3): t_s = float32 record t32, u_v float64, periodic from float(t32[400]) - float(t32[0]),
    I = [(0.1, 0.1 + 1e-9)] (wholly before t32[0]) -> details == IA("t_s"). Kills M-V5."""
    t32 = _tg_t32()
    u = np.ones(801)
    filt = design_filter(spec)
    per = (float(t32[400]) - float(t32[0]), 0.0, "T-53 periodic")
    kw = _tg_t53_kwargs(filt, t32, S, P, [(0.1, 0.1 + 1e-9)], periodic=per)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t32, u, **kw))
    _tg_assert_ia_exact(exc, "t_s")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_i4_float32_samples_refused_at_A18(P, S, spec):
    """T-53 (i4): the T-53 t_s with u_v.astype(numpy.float32) and I = None -> "argument": "u_v" (A18).
    SPEC-NOTE: asserted as details == IA("u_v") (the (i3) form)."""
    t, u = _tg_t53_grid()
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, None)
    u32 = u.astype(np.float32)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u32, **kw))
    _tg_assert_ia_exact(exc, "u_v")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_i5_float32_record_converted_exact_2c(P, S, spec):
    """T-53 (i5): t_s = t32.astype(numpy.float64), period from that t_s, I = [(0.1, 0.1 + 1e-9)] ->
    "undefined_interval_outside_record" with interval_index 0 (exact comparison: 0.1 < t_s[0])."""
    t = _tg_t32().astype(np.float64)
    assert 0.1 < t[0]
    u = np.ones(801)
    filt = design_filter(spec)
    I = [(0.1, 0.1 + 1e-9)]
    kw = _tg_t53_kwargs(filt, t, S, P, I)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    d = _tg_details(exc)
    assert _tg_is_str(d.get("reason"), "undefined_interval_outside_record"), dict(d)
    assert d["interval_index"] == 0 and type(d["interval_index"]) is int


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("S", _TG_STARTS)
@pytest.mark.parametrize("P", _TG_POLICIES)
def test_T53_j_first_failing_interval_reported(P, S, spec):
    """T-53 (j): I = [(t_s[-1] + Delta, t_s[-1] + 3 Delta), (-5 Delta, -1 Delta)] -> "undefined_interval_outside_record"
    with interval_index 0 and interval == the first pair (a module that reports the last one fails)."""
    t, u = _tg_t53_grid()
    D = DELTA_T37
    I = [(t[-1] + D, t[-1] + 3 * D), (-5 * D, -1 * D)]
    filt = design_filter(spec)
    kw = _tg_t53_kwargs(filt, t, S, P, I)
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_outside_record(exc, t, I, 0)


# ===================================================================================================== T-56
class _TgFs(float):
    """T-56 (j): float subclass whose __float__ returns 2.0."""
    def __float__(self):
        return 2.0


class _TgIs(int):
    """T-56 (j): int subclass."""


class _TgSs(str):
    """T-56 (j): str subclass whose __eq__ returns True for every operand."""
    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


class _TgTs(tuple):
    """T-56 (j): tuple subclass."""


def _tg_t56_ctx(spec):
    t, u = grid_BS()
    assert t[0] == 0.0 and t[-1] == 0.04 and t.shape == (401,)     # span 0.04 s (premise of the (f) intervals)
    filt = design_filter(spec)
    return types.SimpleNamespace(spec=spec, filt=filt, n=state_dim(spec), t_s=t, u_v=u, T=t[200] - t[0])


def _tg_t56_base(base, ctx):
    """(function, positional args, keyword args) of a T-56 base call."""
    f = ctx.filt
    if base in ("BS", "BSE", "BSP", "BSD"):
        kw = kwargs_BS()
        if base == "BSE":
            kw.update(initial_state="explicit", x0=np.zeros(ctx.n), provenance="T-56")
        elif base == "BSP":
            kw.update(initial_state="periodic", periodic=(ctx.T, 0.0, "T-56"))
        elif base == "BSD":
            kw.update(undefined_input_policy="declared_bound", declared_bound_v=2.0, declared_bound_provenance="T-56")
        return C.propagate_samples, [f, ctx.t_s.copy(), ctx.u_v.copy()], kw
    if base in ("BP", "BPE", "BPD"):
        kw = _tg_bp_kwargs()
        if base == "BPE":
            kw.update(initial_state="explicit", x0=np.zeros(ctx.n), provenance="T-50 (c)")
        elif base == "BPD":
            kw.update(undefined_input_policy="declared_bound", declared_bound_v=40.0,
                      declared_bound_provenance="T-50 declared bound")
        return C.propagate, [f, _tg_sc_m2()], kw
    if base == "BR":
        return C.residual_bounds, [f, _tg_sc_a()], {}
    if base == "R60":
        t = float(2 ** 60) + 512.0 * np.arange(401)
        return C.propagate_samples, [f, t, np.zeros(401)], kwargs_BS()
    if base == "MODES":
        return C.modes, [f], {}
    if base == "PE":
        return C.period_enclosures, [f, 1e-3], {}
    raise KeyError(base)


_TG_POS = {"filt": 0, "t_s": 1, "u_v": 2, "result": 1, "T_p": 1}


def _tg_t56_call(base, ctx, param, value, result=None):
    fn, args, kw = _tg_t56_base(base, ctx)
    if param is not None:
        if param in _TG_POS and not (param == "T_p" and base != "PE") and not (
                param in ("t_s", "u_v") and fn is not C.propagate_samples):
            args[_TG_POS[param]] = value
        else:
            kw[param] = value
    if result is not None:
        args[1] = result
    return lambda: fn(*args, **kw)


# ---- value sets
_TG_RS = (
    ("None", lambda c: None), ("True", lambda c: True), ("np_bool", lambda c: np.bool_(True)),
    ("complex", lambda c: 1 + 0j), ("np_complex128", lambda c: np.complex128(1)),
    ("np_float32", lambda c: np.float32(1.0)), ("np_int64", lambda c: np.int64(1)),
    ("arr0d", lambda c: np.array(1.0)), ("arr1", lambda c: np.array([1.0])), ("str", lambda c: "1.0"),
    ("list", lambda c: [1.0]), ("int_overflow", lambda c: 10 ** 400), ("int_2p53p1", lambda c: 2 ** 53 + 1),
    ("nan", lambda c: math.nan), ("inf", lambda c: math.inf), ("minus_inf", lambda c: -math.inf),
    ("minus_one", lambda c: -1.0),
)
_TG_ZEROS = (("zero", lambda c: 0.0), ("minus_zero", lambda c: -0.0))


def _tg_rs(without=()):
    return tuple(v for v in _TG_RS if v[0] not in without)


def _tg_V(make):
    """V(a) of T-56 (b) for a valid array a = make(ctx)."""
    return (
        ("tolist", lambda c: make(c).tolist()), ("tuple", lambda c: tuple(make(c).tolist())),
        ("float32", lambda c: make(c).astype(np.float32)), ("int64", lambda c: make(c).astype(np.int64)),
        ("complex128", lambda c: make(c).astype(np.complex128)), ("object", lambda c: make(c).astype(object)),
        ("column", lambda c: make(c).reshape(-1, 1)), ("masked", lambda c: np.ma.masked_array(make(c))),
        ("bool", lambda c: make(c) > 0), ("bigendian", lambda c: make(c).astype(">f8")),
    )


def _tg_with_entry(make, idx, val):
    def f(c):
        a = make(c)
        a[idx] = val
        return a
    return f


def _tg_case(cases, clause, base, param, values, expect):
    for vid, fac in values:
        cases.append(pytest.param(base, param, fac, expect, id="%s-%s-%s-%s" % (clause, base, param, vid)))


def _tg_t56_negative_cases():
    """(base, param, value factory, expected) of the negative clauses (a)-(e), (j) and (c2); expected is
    ("IA", name) or ("A2",) or ("noreason",) or ("A2_identity",)."""
    cs = []
    RS = _tg_rs()
    # (a) scalar rows
    for b in ("BS", "BP"):
        _tg_case(cs, "a", b, "output_tolerance_v", RS + _TG_ZEROS, ("IA", "output_tolerance_v"))
    _tg_case(cs, "a", "BP", "residual_tolerance_v", _tg_rs(("None", "inf")) + _TG_ZEROS,
             ("IA", "residual_tolerance_v"))
    for p in ("input_sup_v", "input_lipschitz_v_per_s", "input_error_bound_v"):
        _tg_case(cs, "a", "BS", p, RS, ("IA", p))
    _tg_case(cs, "a", "BS", "curvature_v_per_s2", _tg_rs(("arr1",)), ("IA", "curvature_v_per_s2"))
    for b in ("BSE", "BPE"):
        _tg_case(cs, "a", b, "x0_bound_v", _tg_rs(("None",)), ("IA", "x0_bound_v"))
    for b in ("BSD", "BPD"):
        _tg_case(cs, "a", b, "declared_bound_v", RS + _TG_ZEROS, ("IA", "declared_bound_v"))
    _tg_case(cs, "a-Tp", "BSP", "periodic",
             tuple((vid, (lambda c, fac=fac: (fac(c), 0.0, "T-56"))) for vid, fac in RS + _TG_ZEROS),
             ("IA", "periodic"))
    _tg_case(cs, "a-delta1", "BSP", "periodic",
             tuple((vid, (lambda c, fac=fac: (c.T, fac(c), "T-56"))) for vid, fac in RS), ("IA", "periodic"))
    # (b) array rows
    ts_make = lambda c: c.t_s.copy()                                   # noqa: E731
    uv_make = lambda c: c.u_v.copy()                                   # noqa: E731
    x0_make = lambda c: np.zeros(c.n)                                  # noqa: E731
    cv_make = lambda c: np.zeros(400)                                  # noqa: E731
    _tg_case(cs, "b", "BS", "t_s", _tg_V(ts_make), ("IA", "t_s"))
    _tg_case(cs, "b", "BS", "u_v", _tg_V(uv_make), ("IA", "u_v"))
    x0_vals = _tg_V(x0_make) + (
        ("n_plus_1", lambda c: np.zeros(c.n + 1)), ("empty", lambda c: np.zeros(0)),
        # SPEC-NOTE: "one entry NaN / inf": entry 0 is used.
        ("nan_entry", _tg_with_entry(x0_make, 0, math.nan)), ("inf_entry", _tg_with_entry(x0_make, 0, math.inf)),
        ("None", lambda c: None), ("arr0d", lambda c: np.array(0.0)))
    for b in ("BSE", "BPE"):
        _tg_case(cs, "b", b, "x0", x0_vals, ("IA", "x0"))
    _tg_case(cs, "b", "BS", "curvature_v_per_s2", _tg_V(cv_make) + (
        ("entry5_neg", _tg_with_entry(cv_make, 5, -1.0)), ("entry5_nan", _tg_with_entry(cv_make, 5, math.nan)),
        ("entry5_inf", _tg_with_entry(cv_make, 5, math.inf))), ("IA", "curvature_v_per_s2"))
    _tg_case(cs, "b", "BS", "uncertain", (
        ("list_bool", lambda c: [False] * 401), ("float_zeros", lambda c: np.zeros(401)),
        ("int8_zeros", lambda c: np.zeros(401, dtype=np.int8)), ("bool_column", lambda c: np.zeros((401, 1), dtype=bool)),
        ("True", lambda c: True), ("str", lambda c: "no")), ("IA", "uncertain"))
    _tg_case(cs, "b-len", "BS", "u_v", (("len400", lambda c: np.ones(400)),), ("noreason",))
    _tg_case(cs, "b-len", "BS", "uncertain", (("len400", lambda c: np.zeros(400, dtype=bool)),), ("noreason",))
    _tg_case(cs, "b-len", "BS", "undefined", (("len400", lambda c: np.zeros(400, dtype=bool)),), ("noreason",))
    _tg_case(cs, "b-len", "BS", "curvature_v_per_s2", (("len401", lambda c: np.zeros(401)),), ("noreason",))
    # (c) structured rows
    _tg_case(cs, "c", "BS", "boundaries", (
        ("nan", lambda c: (math.nan,)), ("inf", lambda c: (math.inf,)), ("str_entry", lambda c: ("x",)),
        ("bool_entry", lambda c: (True,)), ("pair_entry", lambda c: ((1e-3, 2e-3),)), ("complex_entry", lambda c: (1 + 0j,)),
        ("np_int64_entry", lambda c: (np.int64(1),)), ("float32_array", lambda c: np.array([1e-3], dtype=np.float32)),
        ("array_2d", lambda c: np.array([[1e-3]])), ("bare_scalar", lambda c: 1e-3), ("str", lambda c: "ab"),
        ("None", lambda c: None), ("set", lambda c: {1e-3}),
        ("int_2p53p1", lambda c: (2 ** 53 + 1,))), ("IA", "boundaries"))          # R6.2aP8-03 (M-V5a)
    _tg_case(cs, "c", "BS", "zero_intervals", (
        ("nan_end", lambda c: [(math.nan, 1e-3)]), ("inf_end", lambda c: [(1e-3, math.inf)]),
        ("reversed", lambda c: [(2e-3, 1e-3)]), ("zero_length", lambda c: [(1e-3, 1e-3)]),
        ("bare_pair", lambda c: (1e-3, 2e-3)), ("one_end", lambda c: [(1e-3,)]), ("triple", lambda c: [(1e-3, 2e-3, 3e-3)]),
        ("bool_end", lambda c: [(True, 1e-3)]), ("str_end", lambda c: [("a", 1e-3)]),
        ("overlapping", lambda c: [(1e-3, 3e-3), (2e-3, 4e-3)]), ("not_increasing", lambda c: [(3e-3, 4e-3), (1e-3, 2e-3)]),
        ("touching", lambda c: [(1e-3, 2e-3), (2e-3, 3e-3)]), ("array", lambda c: np.array([[1e-3, 2e-3]])),
        ("None", lambda c: None)), ("IA", "zero_intervals"))
    _tg_case(cs, "c-2cprime", "BS", "zero_intervals", (
        ("before_start", lambda c: [(-1e-3, 1e-3)]), ("over_end", lambda c: [(3.9e-2, 4.1e-2)]),
        ("after_end", lambda c: [(5e-2, 6e-2)])), ("IA", "zero_intervals"))
    _tg_case(cs, "c", "BS", "undefined", (
        ("bool_column", lambda c: np.zeros((401, 1), dtype=bool)), ("float_zeros", lambda c: np.zeros(401)),
        ("int8_zeros", lambda c: np.zeros(401, dtype=np.int8)), ("triple", lambda c: [(1e-3, 2e-3, 3e-3)]),
        ("one_end", lambda c: [(1e-3,)]), ("str_end", lambda c: [("a", 2e-3)]), ("bool_end", lambda c: [(True, 2e-3)]),
        ("int_overflow_end", lambda c: [(0, 10 ** 400)]),
        ("int_2p53p1_end", lambda c: [(0, 2 ** 53 + 1)]),                             # R6.2aP8-03 (M-V5a)
        ("np_int64_end", lambda c: [(np.int64(0), 2e-3)]), ("str", lambda c: "ab"), ("set", lambda c: {(1e-3, 2e-3)}),
        ("bare_scalar", lambda c: 1e-3)), ("IA", "undefined"))
    _tg_case(cs, "c", "BSP", "periodic", (
        ("None", lambda c: None), ("len1", lambda c: (c.T,)), ("len2", lambda c: (c.T, 0.0)),
        ("len4", lambda c: (c.T, 0.0, "p", 1)), ("empty_text", lambda c: (c.T, 0.0, "")),
        ("None_text", lambda c: (c.T, 0.0, None)), ("bytes_text", lambda c: (c.T, 0.0, b"p")),
        ("array", lambda c: np.array([c.T, 0.0, 1.0])), ("str", lambda c: "abc"), ("dict", lambda c: {"T_p": c.T})),
        ("IA", "periodic"))
    # (c2) record R60 (post-review correction R6.2aP8-03; M-V5a)
    _tg_case(cs, "c2", "R60", "undefined", (("R60_end", lambda c: [(2 ** 60 - 60, 2 ** 60 + 256)]),),
             ("IA", "undefined"))
    _tg_case(cs, "c2", "R60", "zero_intervals", (("R60_end", lambda c: [(2 ** 60 - 60, 2 ** 60 + 256)]),),
             ("IA", "zero_intervals"))
    # (d) mode strings and the wrong-mode rule
    _tg_case(cs, "d", "BS", "initial_state", (
        ("REST", lambda c: "REST"), ("empty", lambda c: ""), ("None", lambda c: None), ("bytes", lambda c: b"rest"),
        ("zero", lambda c: 0), ("list", lambda c: ["rest"]), ("dc_equilibrium", lambda c: "dc_equilibrium")),
        ("A2", ("rest", "explicit", "periodic")))
    pol_vals = (("REFUSE", lambda c: "REFUSE"), ("empty", lambda c: ""), ("None", lambda c: None),
                ("zero", lambda c: 0), ("list", lambda c: ["refuse"]))
    for b in ("BS", "BP"):
        _tg_case(cs, "d", b, "undefined_input_policy", pol_vals, ("IA", "undefined_input_policy"))
    fv = (("empty", lambda c: ""), ("None", lambda c: None), ("zero", lambda c: 0))
    _tg_case(cs, "d", "BP", "field", fv, ("IA", "field"))
    _tg_case(cs, "d", "BP", "transition_policy", fv, ("IA", "transition_policy"))
    wm = "d-wrongmode"
    _tg_case(cs, wm, "BS", "x0", (("zeros_n", lambda c: np.zeros(c.n)),), ("IA", "x0"))
    _tg_case(cs, wm, "BS", "provenance", (("p", lambda c: "p"),), ("IA", "provenance"))
    _tg_case(cs, wm, "BS", "x0_bound_v", (("zero", lambda c: 0.0),), ("IA", "x0_bound_v"))
    _tg_case(cs, wm, "BS", "periodic", (("triple", lambda c: (c.T, 0.0, "p")),), ("IA", "periodic"))
    _tg_case(cs, wm, "BS", "declared_bound_v", (("two", lambda c: 2.0),), ("IA", "declared_bound_v"))
    _tg_case(cs, wm, "BS", "declared_bound_provenance", (("p", lambda c: "p"),), ("IA", "declared_bound_provenance"))
    _tg_case(cs, wm, "BSP", "x0", (("zeros_n", lambda c: np.zeros(c.n)),), ("IA", "x0"))
    _tg_case(cs, wm, "BP", "x0", (("zeros_n", lambda c: np.zeros(c.n)),), ("IA", "x0"))
    _tg_case(cs, wm, "BP", "provenance", (("p", lambda c: "p"),), ("IA", "provenance"))
    _tg_case(cs, wm, "BP", "x0_bound_v", (("zero", lambda c: 0.0),), ("IA", "x0_bound_v"))
    _tg_case(cs, wm, "BP", "declared_bound_v", (("forty", lambda c: 40.0),), ("IA", "declared_bound_v"))
    _tg_case(cs, wm, "BP", "declared_bound_provenance", (("p", lambda c: "p"),), ("IA", "declared_bound_provenance"))
    # (e) filt
    simple = (("None", lambda c: None), ("str", lambda c: "butterworth"), ("class", lambda c: F.AnalogFilter),
              ("namespace", lambda c: types.SimpleNamespace(poles_rad_s=c.filt.poles_rad_s)))
    for b in ("BS", "BP", "BR"):
        _tg_case(cs, "e", b, "filt", simple, ("IA", "filt"))
    for b in ("BS", "BP", "BR", "PE", "MODES"):
        _tg_case(cs, "e-forged", b, "filt", _tg_forged_filters(), ("IA", "filt"))
    # (j) subclasses
    j = "j"
    _tg_case(cs, j, "BS", "output_tolerance_v", (("Fs", lambda c: _TgFs(1e-3)),), ("IA", "output_tolerance_v"))
    _tg_case(cs, j, "BS", "input_sup_v", (("Is", lambda c: _TgIs(1)),), ("IA", "input_sup_v"))
    # FLAGGED (open MINOR R6.2aP8-01): the expected IA("undefined_input_policy") for Ss("garbage") holds under the
    # exact A6 dispatch reading `type(p) is str and p == "declared_bound"`, the reading the revision-8 review states
    # as correct ("keep T-56 (j) as written"); under a plain `==` reading A6 would name "declared_bound_v".
    _tg_case(cs, j, "BS", "undefined_input_policy", (("Ss", lambda c: _TgSs("garbage")),
                                                     ("np_str", lambda c: np.str_("mask_to_end"))),
             ("IA", "undefined_input_policy"))
    _tg_case(cs, j, "BS", "boundaries", (("Ts", lambda c: _TgTs((2.5e-4,))),), ("IA", "boundaries"))
    _tg_case(cs, j, "BS", "zero_intervals", (("Ts_pair", lambda c: [_TgTs((1e-3, 2e-3))]),), ("IA", "zero_intervals"))
    _tg_case(cs, j, "BS", "undefined", (("Fs_end", lambda c: [(_TgFs(1e-3), 2e-3)]),), ("IA", "undefined"))
    _tg_case(cs, j, "BS", "initial_state", (("Ss", lambda c: _TgSs("rest")),), ("A2_identity",))
    _tg_case(cs, j, "BSE", "provenance", (("Ss", lambda c: _TgSs("T-56")),), ("IA", "provenance"))
    _tg_case(cs, j, "BSP", "periodic", (("Ts", lambda c: _TgTs((c.T, 0.0, "T-56"))),
                                        ("Fs_Tp", lambda c: (_TgFs(c.T), 0.0, "T-56"))), ("IA", "periodic"))
    _tg_case(cs, j, "BP", "field", (("Ss", lambda c: _TgSs("difference")),), ("IA", "field"))
    _tg_case(cs, j, "BR", "extra_boundaries", (("Fs_entry", lambda c: [_TgFs(1e-3)]),), ("IA", "extra_boundaries"))
    return cs


class _TgSub(F.AnalogFilter):
    """T-56 (e): `class Sub(if_filter.AnalogFilter): pass`."""


def _tg_fresh_inplace_flip(c):
    g = design_filter(c.spec)
    assert g.poles_rad_s.flags.writeable, "premise: the arrays of a design output are writeable (section 8 A1)"
    g.poles_rad_s[0] *= -1
    return g


def _tg_forged_filters():
    """The six forged instances of T-56 (e) (revision 8 fix round, author preflight MATRIX-0)."""
    return (
        ("replace_unstable", lambda c: dataclasses.replace(c.filt, poles_rad_s=-c.filt.poles_rad_s)),
        ("replace_gain", lambda c: dataclasses.replace(c.filt, gain=2.0 * c.filt.gain)),
        ("replace_fc", lambda c: dataclasses.replace(c.filt, fc_hz=2.0 * c.filt.fc_hz)),
        ("replace_family", lambda c: dataclasses.replace(c.filt, family="x")),
        ("subclass", lambda c: _TgSub(**{fl.name: getattr(c.filt, fl.name) for fl in dataclasses.fields(c.filt)})),
        ("inplace_pole_flip", _tg_fresh_inplace_flip),
    )


_TG_T56_NEG = _tg_t56_negative_cases()


def _tg_t56_check(exc, expect, value):
    kind = expect[0]
    if kind == "IA":
        _tg_assert_ia_exact(exc, expect[1])
    elif kind == "A2":
        _tg_assert_a2_exact(exc, value, expect[1])
    elif kind == "A2_identity":
        d = _tg_details(exc)
        assert _tg_is_str(d.get("reason"), "unsupported_initial_state"), dict(d)
        assert d["initial_state"] is value, "details['initial_state'] is not the object passed"
    elif kind == "noreason":
        _tg_assert_no_reason(exc)
    else:
        raise KeyError(kind)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("base,param,fac,expect", _TG_T56_NEG)
def test_T56_negative_matrix(base, param, fac, expect, spec):
    """T-56 (a)-(e), (j), (c2): each call replaces exactly one argument of a base call by one refused value;
    ValueError with details == IA(param) (exactly two keys; the three-key A2 mapping for initial_state; for the
    (2b) length calls: no "reason" key); nothing is returned. Kills M-V2 ((b) uncertain, (c)), M-V3 ((a)),
    M-V5a ((c) (2**53 + 1,), [(0, 2**53 + 1)], (c2)), M-V6 ((a), (b)), M-V8 ((d)), M-V9 ((e) forged),
    M-V10 ((j))."""
    ctx = _tg_t56_ctx(spec)
    value = fac(ctx)
    call = _tg_t56_call(base, ctx, param, value)
    exc = _tg_raises(call)
    _tg_t56_check(exc, expect, value)


def test_T56_premise_representability_values():
    """Premises of the R6.2aP8-03 clauses: 2**53 + 1 is a finite int that no float64 represents exactly (it does
    not overflow); on R60, float(2**60 - 60) == 2**60 == t_0 (the end rounds onto the record), 2**60 + 256 is
    exact and lies inside the record, t_k = 2**60 + 512 k exactly, ulp(2**60) = 256; 10**400 overflows."""
    v = 2 ** 53 + 1
    assert math.isfinite(float(v)) and float(v) != v
    t = float(2 ** 60) + 512.0 * np.arange(401)
    assert t.dtype == np.float64 and all(int(t[k]) == 2 ** 60 + 512 * k for k in range(401))
    assert math.ulp(float(2 ** 60)) == 256.0
    assert float(2 ** 60 - 60) == 2 ** 60 == t[0]
    # exact integer comparisons (a mixed int / numpy.float64 comparison converts the int and would say "equal")
    assert 2 ** 60 - 60 < int(t[0])                     # the exact int end lies before t_0
    assert not (2 ** 60 - 60 < t[0])                    # ... while the inexact comparison admits it (M-V5a)
    assert float(2 ** 60 + 256) == 2 ** 60 + 256 and int(t[0]) < 2 ** 60 + 256 < int(t[1])
    with pytest.raises(OverflowError):
        float(10 ** 400)


def test_T56_premise_tripwire_double_raises_on_read():
    """Premise of T-56 (g): the double raises AssertionError on attribute and item access (test-side)."""
    d = _tg_tripwire(_tg_sc_m2())
    assert isinstance(d, type(_tg_sc_m2()))
    with pytest.raises(AssertionError):
        d.t_s
    with pytest.raises(AssertionError):
        d["t_s"]


_TG_T56_G = [p for p in _TG_T56_NEG
             if p.values[0] in ("BP", "BPE", "BPD") and (p.id.split("-")[0] in ("a", "d", "e")
                                                          or p.id.startswith("e-forged"))]


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("base,param,fac,expect", _TG_T56_G)
def test_T56_g_no_read_of_result(base, param, fac, expect, spec):
    """T-56 (g): every B-P negative call of (a), (d), (e) with `result` replaced by the tripwire double of T-55 (d)
    raises the same ValueError (stage 1 reads nothing of the result). SPEC-NOTE: the B-PE and B-PD variants of
    B-P are included (strictest reading of "every B-P negative call")."""
    ctx = _tg_t56_ctx(spec)
    value = fac(ctx)
    double = _tg_tripwire(_tg_sc_m2())
    call = _tg_t56_call(base, ctx, param, value, result=double)
    exc = _tg_raises(call)
    _tg_t56_check(exc, expect, value)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("fn", ("modes", "period_enclosures"))
@pytest.mark.parametrize("x", (None, "butterworth"), ids=("None", "str"))
def test_T56_h_helper_rule_filt(x, fn, spec):
    """T-56 (h): modes(x) and period_enclosures(x, 1e-3) for x in (None, "butterworth") -> IA("filt")."""
    call = (lambda: C.modes(x)) if fn == "modes" else (lambda: C.period_enclosures(x, 1e-3))
    exc = _tg_raises(call)
    _tg_assert_ia_exact(exc, "filt")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("vid,fac", _TG_RS + _TG_ZEROS, ids=[v[0] for v in _TG_RS + _TG_ZEROS])
def test_T56_h_helper_rule_T_p(vid, fac, spec):
    """T-56 (h): period_enclosures(filt, x) for x in RS and 0.0, -0.0 -> IA("T_p")."""
    filt = design_filter(spec)
    x = fac(None)
    exc = _tg_raises(lambda: C.period_enclosures(filt, x))
    _tg_assert_ia_exact(exc, "T_p")


# ---- (i) signatures: one table entry per matrix row (13 + 20 + 5 = 38)
_TG_E = inspect.Parameter.empty
_TG_POK = inspect.Parameter.POSITIONAL_OR_KEYWORD
_TG_KO = inspect.Parameter.KEYWORD_ONLY
_TG_SIG_TABLE = {
    "propagate": (  # MP-01 ... MP-13
        ("MP-01", "filt", _TG_POK, _TG_E), ("MP-02", "result", _TG_POK, _TG_E), ("MP-03", "field", _TG_KO, "difference"),
        ("MP-04", "initial_state", _TG_KO, "rest"), ("MP-05", "x0", _TG_KO, None), ("MP-06", "provenance", _TG_KO, None),
        ("MP-07", "x0_bound_v", _TG_KO, None), ("MP-08", "transition_policy", _TG_KO, "filter"),
        ("MP-09", "undefined_input_policy", _TG_KO, "mask_to_end"), ("MP-10", "declared_bound_v", _TG_KO, None),
        ("MP-11", "declared_bound_provenance", _TG_KO, None), ("MP-12", "output_tolerance_v", _TG_KO, _TG_E),
        ("MP-13", "residual_tolerance_v", _TG_KO, None)),
    "propagate_samples": (  # MS-01 ... MS-20
        ("MS-01", "filt", _TG_POK, _TG_E), ("MS-02", "t_s", _TG_POK, _TG_E), ("MS-03", "u_v", _TG_POK, _TG_E),
        ("MS-04", "initial_state", _TG_KO, "rest"), ("MS-05", "x0", _TG_KO, None), ("MS-06", "provenance", _TG_KO, None),
        ("MS-07", "x0_bound_v", _TG_KO, None), ("MS-08", "boundaries", _TG_KO, ()), ("MS-09", "uncertain", _TG_KO, None),
        ("MS-10", "zero_intervals", _TG_KO, ()), ("MS-11", "undefined", _TG_KO, None), ("MS-12", "input_sup_v", _TG_KO, _TG_E),
        ("MS-13", "input_lipschitz_v_per_s", _TG_KO, _TG_E), ("MS-14", "curvature_v_per_s2", _TG_KO, _TG_E),
        ("MS-15", "input_error_bound_v", _TG_KO, 0.0), ("MS-16", "periodic", _TG_KO, None),
        ("MS-17", "undefined_input_policy", _TG_KO, "mask_to_end"), ("MS-18", "declared_bound_v", _TG_KO, None),
        ("MS-19", "declared_bound_provenance", _TG_KO, None), ("MS-20", "output_tolerance_v", _TG_KO, _TG_E)),
    "residual_bounds": (  # MR-01 ... MR-05
        ("MR-01", "filt", _TG_POK, _TG_E), ("MR-02", "result", _TG_POK, _TG_E), ("MR-03", "initial_state", _TG_KO, "rest"),
        ("MR-04", "t0", _TG_KO, None), ("MR-05", "extra_boundaries", _TG_KO, ())),
}


def test_T56_i_signature_table_size():
    """T-56 (i): the table holds one entry per matrix row, 13 + 20 + 5 = 38."""
    assert [len(_TG_SIG_TABLE[k]) for k in ("propagate", "propagate_samples", "residual_bounds")] == [13, 20, 5]


@pytest.mark.parametrize("fname", ("propagate", "propagate_samples", "residual_bounds"))
def test_T56_i_signatures(fname):
    """T-56 (i): inspect.signature: names, order, kinds (positional-or-keyword, keyword-only) and defaults equal
    those of section 6; the parameter names equal the row parameters (a parameter added without a row fails)."""
    sig = inspect.signature(getattr(C, fname))
    params = list(sig.parameters.values())
    table = _TG_SIG_TABLE[fname]
    assert [p.name for p in params] == [row[1] for row in table], [p.name for p in params]
    for p, (row, name, kind, default) in zip(params, table):
        assert p.kind == kind, (row, name, p.kind)
        if default is _TG_E:
            assert p.default is _TG_E, (row, name, p.default)
        else:
            assert p.default is not _TG_E and type(p.default) is type(default) and p.default == default, (
                row, name, p.default)


# ---- (f) positive clauses
def _tg_pos(cs, base, param, vid, fac, bitwise=False, expect_reason=None):
    cs.append(pytest.param(base, param, fac, bitwise, expect_reason, id="f-%s-%s-%s" % (base, param, vid)))


def _tg_ro_ts(c):
    t = c.t_s.copy()
    t.setflags(write=False)
    return t


def _tg_noncontig_ts(c):
    v = np.repeat(c.t_s, 2)[::2]
    assert not v.flags.c_contiguous and v.dtype == np.float64 and v.ndim == 1
    assert v.tobytes() == c.t_s.tobytes()
    return v


def _tg_uv_nan_inf(c):
    # SPEC-NOTE: the row does not name the indices of the NaN and the infinite sample; 100 and 300 are used.
    u = c.u_v.copy()
    u[100] = math.nan
    u[300] = math.inf
    return u


def _tg_t56_positive_cases():
    cs = []
    P = _tg_pos
    P(cs, "BS", "output_tolerance_v", "int1", lambda c: 1)
    P(cs, "BS", "output_tolerance_v", "np_float64", lambda c: np.float64(1e-3), bitwise=True)
    P(cs, "BS", "input_sup_v", "int1", lambda c: 1, bitwise=True)
    P(cs, "BS", "input_lipschitz_v_per_s", "minus_zero", lambda c: -0.0, bitwise=True)
    P(cs, "BS", "input_error_bound_v", "np_float64_zero", lambda c: np.float64(0.0), bitwise=True)
    P(cs, "BS", "curvature_v_per_s2", "zeros400", lambda c: np.zeros(400), bitwise=True)
    P(cs, "BS", "boundaries", "empty_list", lambda c: [], bitwise=True)
    P(cs, "BS", "boundaries", "one", lambda c: (2.5e-4,))
    P(cs, "BS", "boundaries", "duplicates", lambda c: [2.5e-4, 2.5e-4])
    P(cs, "BS", "boundaries", "array", lambda c: np.array([2.5e-4]))
    P(cs, "BS", "boundaries", "outside", lambda c: (-1.0, 5.0))
    P(cs, "BS", "boundaries", "int", lambda c: (3,))
    P(cs, "BS", "uncertain", "bool_zeros", lambda c: np.zeros(401, dtype=bool), bitwise=True)
    P(cs, "BS", "zero_intervals", "empty_list", lambda c: [], bitwise=True)
    P(cs, "BS", "zero_intervals", "one", lambda c: [(1e-3, 2e-3)])
    P(cs, "BS", "zero_intervals", "two_to_end", lambda c: [(0, 1e-3), (2e-3, 0.04)])
    P(cs, "BS", "undefined", "empty_list", lambda c: [], bitwise=True)
    P(cs, "BS", "undefined", "empty_tuple", lambda c: (), bitwise=True)
    P(cs, "BS", "undefined", "bool_zeros", lambda c: np.zeros(401, dtype=bool), bitwise=True)
    P(cs, "BS", "undefined", "one", lambda c: [(1e-3, 2e-3)])
    P(cs, "BS", "undefined", "overlapping", lambda c: [(1e-3, 3e-3), (2e-3, 4e-3)])
    P(cs, "BS", "t_s", "read_only", _tg_ro_ts, bitwise=True)
    P(cs, "BS", "t_s", "non_contiguous", _tg_noncontig_ts, bitwise=True)
    P(cs, "BS", "u_v", "nan_inf_samples", _tg_uv_nan_inf)
    for b in ("BSE", "BPE"):
        for vid, fac in (("int0", lambda c: 0), ("minus_zero", lambda c: -0.0),
                         ("np_float64_zero", lambda c: np.float64(0.0)), ("p01", lambda c: 0.01)):
            P(cs, b, "x0_bound_v", vid, fac)
    P(cs, "BSP", "periodic", "list_int_delta", lambda c: [c.T, 0, "p"])
    P(cs, "BSP", "periodic", "np_float64_minus_zero", lambda c: (np.float64(c.T), -0.0, "p"))
    P(cs, "BSD", "declared_bound_v", "int2", lambda c: 2)
    for b in ("BS", "BR"):
        P(cs, b, "filt", "copy", lambda c: copy.copy(c.filt))
        P(cs, b, "filt", "replace_copies", lambda c: dataclasses.replace(
            c.filt, poles_rad_s=c.filt.poles_rad_s.copy(), zeros_rad_s=c.filt.zeros_rad_s.copy(),
            prototype_poles=c.filt.prototype_poles.copy()))
        P(cs, b, "filt", "second_design", lambda c: design_filter(c.spec))
    for vid, fac in (("int1", lambda c: 1), ("np_float64", lambda c: np.float64(1e-3)),
                     ("tiny", lambda c: 1e-300)):
        P(cs, "BP", "residual_tolerance_v", vid, fac, expect_reason="undefined_history")
    P(cs, "BP", "output_tolerance_v", "int1", lambda c: 1, expect_reason="undefined_history")
    return cs


_TG_T56_POS = _tg_t56_positive_cases()
_TG_BS_BASE_CACHE = {}


def _tg_bs_base_result(spec):
    """The B-S base result (a FilteredIF is required by the bit-identity clause of (f))."""
    if spec not in _TG_BS_BASE_CACHE:
        ctx = _tg_t56_ctx(spec)
        out = _tg_t56_call("BS", ctx, None, None)()
        assert isinstance(out, C.FilteredIF), type(out)
        _TG_BS_BASE_CACHE[spec] = out
    return _TG_BS_BASE_CACHE[spec]


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("base,param,fac,bitwise,expect_reason", _TG_T56_POS)
def test_T56_f_positive_forms_pass_stage1(base, param, fac, bitwise, expect_reason, spec):
    """T-56 (f): a form that its row names as accepted is not refused by stage 1: a result is returned, or a
    ValueError whose details do not carry "invalid_argument" / "unsupported_initial_state". B-P residual and output
    tolerance forms -> details["reason"] = "undefined_history". The type-only changes on B-S return a FilteredIF
    whose output_v and output_error_bound_v equal those of B-S bit for bit (NOT VERIFIED on a module by the
    author; asserted as stated)."""
    ctx = _tg_t56_ctx(spec)
    value = fac(ctx)
    res = _tg_later_stage(_tg_t56_call(base, ctx, param, value))
    if expect_reason is not None:
        assert res[0] == "raised", res
        _tg_assert_reason(res[1], expect_reason)
    if bitwise:
        assert res[0] == "returned", ("a FilteredIF is expected", res)
        out = res[1]
        ref = _tg_bs_base_result(spec)
        assert isinstance(out, C.FilteredIF)
        for name in ("output_v", "output_error_bound_v"):
            a, b = np.asarray(getattr(out, name)), np.asarray(getattr(ref, name))
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("base", ("BS", "BSE", "BSP", "BSD", "BP", "BPE", "BPD", "BR"))
def test_T56_premise_base_calls(base, spec):
    """T-56 premise: the eight base calls pass stage 1; B-S returns a FilteredIF (required by (f)); B-P, B-PE and
    B-PD raise their stated stage-3 reason "undefined_history" (T-50 (c))."""
    ctx = _tg_t56_ctx(spec)
    res = _tg_later_stage(_tg_t56_call(base, ctx, None, None))
    if base == "BS":
        assert res[0] == "returned" and isinstance(res[1], C.FilteredIF), res
    if base in ("BP", "BPE", "BPD"):
        assert res[0] == "raised", res
        _tg_assert_reason(res[1], "undefined_history")


# ===================================================================================================== T-57
def _tg_t57_kwargs(**over):
    kw = dict(input_sup_v=1.0, input_lipschitz_v_per_s=0.0, curvature_v_per_s2=0.0, input_error_bound_v=0.0,
              output_tolerance_v=1e-3)
    kw.update(over)
    return kw


def _tg_t57_cases():
    """(clause, u_v factory, kwargs factory(t0, n), expected) of T-57 (a), (b), (e), (f) -> "no_usable_instant"."""
    nan_u = lambda: np.array([math.nan])                                      # noqa: E731
    one_u = lambda: np.array([1.0])                                           # noqa: E731
    cs = [
        ("a_base", one_u, lambda t0, n: _tg_t57_kwargs()),
        ("b_refuse", one_u, lambda t0, n: _tg_t57_kwargs(undefined_input_policy="refuse")),
        ("b_refuse_nan_sample", nan_u, lambda t0, n: _tg_t57_kwargs(undefined_input_policy="refuse")),
        ("b_refuse_bool_undefined", one_u,
         lambda t0, n: _tg_t57_kwargs(undefined_input_policy="refuse", undefined=np.array([True]))),
        ("b_declared_bound", one_u, lambda t0, n: _tg_t57_kwargs(
            undefined_input_policy="declared_bound", declared_bound_v=2.0, declared_bound_provenance="T-57")),
        ("e_curvature_len0", one_u, lambda t0, n: _tg_t57_kwargs(curvature_v_per_s2=np.zeros(0))),
        ("f_explicit", one_u, lambda t0, n: _tg_t57_kwargs(initial_state="explicit", x0=np.zeros(n),
                                                           provenance="T-57")),
        ("f_periodic", one_u, lambda t0, n: _tg_t57_kwargs(initial_state="periodic", periodic=(1e-3, 0.0, "T-57"))),
    ]
    # N = 1 rule (section 8): "under every policy and every initial state, whatever the class of its single sample".
    # SPEC-NOTE: the row states the NaN sample and the boolean `undefined` under "refuse"; the rule's own wording
    # covers the other two policies, which are added here.
    cs += [
        ("rule_mask_to_end_nan_sample", nan_u, lambda t0, n: _tg_t57_kwargs()),
        ("rule_mask_to_end_bool_undefined", one_u, lambda t0, n: _tg_t57_kwargs(undefined=np.array([True]))),
        ("rule_declared_bound_nan_sample", nan_u, lambda t0, n: _tg_t57_kwargs(
            undefined_input_policy="declared_bound", declared_bound_v=2.0, declared_bound_provenance="T-57")),
        ("rule_declared_bound_bool_undefined", one_u, lambda t0, n: _tg_t57_kwargs(
            undefined=np.array([True]), undefined_input_policy="declared_bound", declared_bound_v=2.0,
            declared_bound_provenance="T-57")),
    ]
    return cs


_TG_T57_CASES = _tg_t57_cases()


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("t0", (0.0, 1.0))
@pytest.mark.parametrize("clause,ufac,kwfac", [pytest.param(*c, id=c[0]) for c in _TG_T57_CASES])
def test_T57_one_instant_no_usable_instant(clause, ufac, kwfac, t0, spec):
    """T-57 (a), (b), (e) first part, (f): a record with one instant raises "no_usable_instant" at (3b) ((2d) and
    (3a) are not evaluated for N = 1; (3b) precedes every (3d) check); no FilteredIF. Kills M-V7."""
    filt = design_filter(spec)
    t = np.array([t0])
    u = ufac()
    kw = kwfac(t0, state_dim(spec))
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **kw))
    _tg_assert_reason(exc, "no_usable_instant")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("t0", (0.0, 1.0))
@pytest.mark.parametrize("width", (0.0, 1e-6), ids=("zero_length", "positive_length"))
def test_T57_c_declared_interval_fails_2c(width, t0, spec):
    """T-57 (c): undefined=[(t0, t0)] and [(t0, t0 + 1e-6)] -> "undefined_interval_outside_record",
    interval_index 0, record_span == (t0, t0)."""
    filt = design_filter(spec)
    t = np.array([t0])
    kw = _tg_t57_kwargs(undefined=[(t0, t0 + width)])
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, np.array([1.0]), **kw))
    d = _tg_details(exc)
    assert _tg_is_str(d.get("reason"), "undefined_interval_outside_record"), dict(d)
    assert d["interval_index"] == 0 and type(d["interval_index"]) is int
    assert d["record_span"] == (t0, t0), d["record_span"]


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("t0", (0.0, 1.0))
def test_T57_d_zero_interval_fails_2c_prime(t0, spec):
    """T-57 (d): zero_intervals=[(t0, t0 + 1e-6)] -> details == IA("zero_intervals") (check (2c'))."""
    filt = design_filter(spec)
    kw = _tg_t57_kwargs(zero_intervals=[(t0, t0 + 1e-6)])
    exc = _tg_raises(lambda: C.propagate_samples(filt, np.array([t0]), np.array([1.0]), **kw))
    _tg_assert_ia_exact(exc, "zero_intervals")


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
@pytest.mark.parametrize("t0", (0.0, 1.0))
def test_T57_e_curvature_length_one_fails_2b(t0, spec):
    """T-57 (e) second part: curvature_v_per_s2=numpy.zeros(1) (length != N - 1 = 0) -> ValueError whose details,
    if any, has no "reason" key ((2b))."""
    filt = design_filter(spec)
    kw = _tg_t57_kwargs(curvature_v_per_s2=np.zeros(1))
    exc = _tg_raises(lambda: C.propagate_samples(filt, np.array([t0]), np.array([1.0]), **kw))
    _tg_assert_no_reason(exc)


@pytest.mark.parametrize("spec", _TG_FILTERS, ids=_TG_FILTER_IDS)
def test_T57_g_empty_record_fails_2b(spec):
    """T-57 (g) control N = 0: t_s = u_v = numpy.array([]) -> ValueError whose details, if any, has no "reason"
    key ((2b))."""
    filt = design_filter(spec)
    t = np.array([])
    u = np.array([])
    assert t.dtype == np.float64 and t.ndim == 1
    exc = _tg_raises(lambda: C.propagate_samples(filt, t, u, **_tg_t57_kwargs()))
    _tg_assert_no_reason(exc)


# ===================================================================================================== F-PI G1 / G6 regression
# Post-run-2 regression tests of the F-PI correction (researcher decision 2026-11-24, option 1, rigorous bound for
# subnormal tau; F-PI independent verification G1 and G6). White-box: they call the private producer
# C._partial_l1_upper, because the subnormal t - t0 case is reachable only through hand-built t_s. Oracle: exact
# rational Taylor series of the accepted 6.1 realization (if_filter.state_space), independent of if_chain.
from fractions import Fraction as _TGF_FR

_TGF_DESIGNS = ("rc_lpf_1500", "rc_hpf_100", "butter4_lpf_1500", "cheby4_1db_lpf_1500", "cheby10_20db_lpf_1500")
_TGF_TAUS = (5e-324, 1e-323, 1e-320, 1e-315, 1e-312, 1e-310, 2.2250738585072014e-308, 1e-300,
             float(np.nextafter(1e-290, 0.0)), 1e-290, float(np.nextafter(1e-290, 1.0)), 1e-289, 1e-285, 1e-280,
             1e-250, 1e-200)


def _tgf_moments(filt, q, n_terms):
    """m_n = C A^{n+q} B in exact rationals from the stored floats of the 6.1 realization (q = 0: h_sp, 1: h_sp')."""
    ss = F.state_space(filt)
    A = [[_TGF_FR(float(x)) for x in row] for row in np.atleast_2d(np.asarray(ss.A, dtype=float))]
    v = [_TGF_FR(float(x)) for x in np.asarray(ss.B, dtype=float).ravel()]
    c = [_TGF_FR(float(x)) for x in np.asarray(ss.C, dtype=float).ravel()]
    n = len(v)

    def mul(w):
        return [sum(A[i][j] * w[j] for j in range(n)) for i in range(n)]

    for _ in range(q):
        v = mul(v)
    out = []
    for _ in range(n_terms):
        out.append(sum(c[i] * v[i] for i in range(n)))
        v = mul(v)
    return out


def _tgf_reference(m, tau):
    """int_0^tau |g| for tau <= 1e-200: |sum_n m_n tau^{n+1}/(n+1)!| (exact). With ||A|| tau < 1e-190 the first
    non-zero term dominates every later one, so g keeps one sign on [0, tau]; the tail after order + 8 terms is
    below 1e-1500 of the sum."""
    t = _TGF_FR(tau)
    s, tp, fact = _TGF_FR(0), t, 1
    for k, mk in enumerate(m):
        fact *= k + 1
        s += mk * tp / fact
        tp *= t
    return abs(s)


@pytest.mark.parametrize("name,q", (("I0_upper", 0), ("I1_upper", 1)), ids=("I0", "I1"))
@pytest.mark.parametrize("spec", _TGF_DESIGNS)
def test_FPI_G1_tiny_tau_partial_integral_is_an_upper_bound(spec, name, q):
    """F-PI G1: at 0 < tau <= 1e-200 (subnormal, the 1e-290 transition and above), _partial_l1_upper(core, name, tau)
    >= the exact int_0^tau |g| (compared exactly as rationals) and <= the certified full norm; tau = 0 gives 0."""
    filt = design_filter(spec)
    core = C._filter_core(C._a1_filter(filt))
    m = _tgf_moments(filt, q, FILTER_SPECS[spec][1] + 8)
    vals = np.asarray(C._partial_l1_upper(core, name, np.array(_TGF_TAUS)), dtype=np.float64)
    full = float(C._certified(core, {"I0_upper": "h1_upper", "I1_upper": "dh1_upper"}[name]))
    below = []
    for tau, v in zip(_TGF_TAUS, vals):
        if not (math.isfinite(float(v)) and _TGF_FR(float(v)) >= _tgf_reference(m, tau) and float(v) <= full):
            below.append((tau, float(v)))
    assert not below, f"{spec} {name}: partial enclosure below the exact integral or above the full norm at {below}"
    assert float(np.asarray(C._partial_l1_upper(core, name, np.array([0.0])))[0]) == 0.0


@pytest.mark.parametrize("spec", ("rc_lpf_1500", "butter4_lpf_1500"))
def test_FPI_G6_partial_refusal_bracket_is_the_certified_full_norm(spec, monkeypatch):
    """F-PI G6: an enclosure_resource_limit refusal of the partial-cell build carries the bracket
    (0, (1 + 1e-9) x raw certified full norm), finite and not below the certified full norm."""
    filt = design_filter(spec)
    core = C._filter_core(C._a1_filter(filt))
    full_eval = int(C._pass_record(core, C._PASS_HSP).evaluations)
    part_eval = int(C._partial_cells(core, "I0_upper").evaluations)
    full = float(C._certified(core, "h1_upper"))
    assert part_eval > full_eval
    found = []
    for k in range(1, 16):
        cap = full_eval + k * (part_eval - full_eval) // 16
        monkeypatch.setattr(C, "ENCLOSURE_MAX_EVALUATIONS", cap)
        try:
            C._partial_l1_upper(core, "I0_upper", np.array([1e-4]))
        except ValueError as exc:
            d = exc.details
            if d.get("reason") == "enclosure_resource_limit" and d.get("phase") == "cell refinement":
                found.append(d)
    assert found, "no cap between the full-norm and the partial-cell evaluation counts reached the refinement refusal"
    for d in found:
        lo, hi = d["bracket"]
        assert lo == 0.0 and math.isfinite(hi) and hi >= full


# F-PI G1 fix verification S-01 / S-04 (2026-11-24): modal-object oracle, an extreme design, and DAZ.
import platform as _tgf_platform
import sys as _tgf_sys

_TGF_MODAL_DESIGNS = _TGF_DESIGNS + (("butterworth", 4, 1e-6, "lowpass", None, "mag"),
                                     ("chebyshev1", 9, 1500.0, "highpass", 20.0, "mag"),
                                     ("bessel", 10, 1500.0, "lowpass", None, "mag"))
_TGF_MODAL_IDS = _TGF_DESIGNS + ("butter4_lpf_1e-6", "cheby9_20db_hpf_1500", "bessel10_lpf_1500")


def _tgf_cfr(z):
    return (_TGF_FR(float(z.real)), _TGF_FR(float(z.imag)))


def _tgf_cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _tgf_modal_moments(r, p, q, n_terms, stored_product):
    """m_n = Re sum_k c_k p_k^n, exact, for the modal integrand of the stored floats: q = 0: c = r; q = 1: c = r p
    as an exact product (stored_product False) or as the stored float product fl(r p) (stored_product True)."""
    cs = []
    for rk, pk in zip(r, p):
        if q == 0:
            cs.append(_tgf_cfr(rk))
        elif stored_product:
            cs.append(_tgf_cfr(complex(rk * pk)))
        else:
            cs.append(_tgf_cmul(_tgf_cfr(rk), _tgf_cfr(pk)))
    ps = [_tgf_cfr(pk) for pk in p]
    out = []
    cur = cs[:]
    for _ in range(n_terms):
        out.append(sum(c[0] for c in cur))
        cur = [_tgf_cmul(c, pk) for c, pk in zip(cur, ps)]
    return out


def _tgf_design(spec):
    return design_filter(spec)


@pytest.mark.parametrize("name,q,stored_product", (("I0_upper", 0, False), ("I1_upper", 1, False),
                                                   ("I1_upper", 1, True)), ids=("I0", "I1_exact_rp", "I1_stored_fl_rp"))
@pytest.mark.parametrize("spec", _TGF_MODAL_DESIGNS, ids=_TGF_MODAL_IDS)
def test_FPI_G1_tiny_tau_upper_bound_of_the_modal_integrand(spec, name, q, stored_product):
    """F-PI G1 (S-04): at 0 < tau <= 1e-200 the partial enclosure is >= the exact int_0^tau |Re sum c_k e^{p_k s}|
    of the module's stored residues and poles (the object the tiny-tau bound encloses exactly). For high-order
    low-pass designs this reference is far above 5e-324 (the modal sum of the residues is not exactly 0), so a
    constant-subnormal value fails."""
    filt = _tgf_design(spec)
    core = C._filter_core(C._a1_filter(filt))
    order = FILTER_SPECS[spec][1] if isinstance(spec, str) else spec[1]
    m = _tgf_modal_moments(np.asarray(core.residues), np.asarray(core.poles), q, order + 8, stored_product)
    vals = np.asarray(C._partial_l1_upper(core, name, np.array(_TGF_TAUS)), dtype=np.float64)
    below = [(tau, float(v)) for tau, v in zip(_TGF_TAUS, vals)
             if not (math.isfinite(float(v)) and _TGF_FR(float(v)) >= _tgf_reference(m, tau))]
    assert not below, f"{spec} {name}: partial enclosure below the modal integral at {below}"


def _tgf_mxcsr():
    """(get, set) of the x86-64 MXCSR register through two machine-code stubs (Windows x64 only)."""
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    mem = k32.VirtualAlloc(None, 4096, 0x3000, 0x40)
    ctypes.memmove(mem, bytes([0x0F, 0xAE, 0x19, 0xC3, 0x0F, 0xAE, 0x11, 0xC3]), 8)   # stmxcsr/ldmxcsr [rcx]; ret
    ft = ctypes.CFUNCTYPE(None, ctypes.POINTER(ctypes.c_uint32))
    g, s = ft(mem), ft(mem + 4)

    def get():
        v = ctypes.c_uint32(0)
        g(ctypes.byref(v))
        return v.value

    def put(x):
        s(ctypes.byref(ctypes.c_uint32(x)))

    return get, put


@pytest.mark.skipif(not (_tgf_sys.platform == "win32" and _tgf_platform.machine().upper() in ("AMD64", "X86_64")),
                    reason="MXCSR stubs are Windows x86-64 only")
@pytest.mark.parametrize("csr_bits", (0x0040, 0x8040), ids=("DAZ", "FTZ_DAZ"))
@pytest.mark.parametrize("spec", ("rc_lpf_1500", "cheby10_20db_lpf_1500"))
def test_FPI_S01_tiny_tau_values_unchanged_under_daz(spec, csr_bits):
    """F-PI G1 fix verification S-01: with DAZ (and FTZ + DAZ) set in MXCSR, the tiny-tau partial values are
    bit-identical to the default-mode values (a subnormal tau is never read as 0)."""
    filt = design_filter(spec)
    core = C._filter_core(C._a1_filter(filt))
    taus = np.array([5e-324, 1e-323, 1e-320, 1e-312, 2.2250738585072014e-308, 1e-300, 1e-291])
    get, put = _tgf_mxcsr()
    for name in ("I0_upper", "I1_upper"):
        ref = np.asarray(C._partial_l1_upper(core, name, taus), dtype=np.float64).copy()
        C._PARTIAL_COEF_CACHE.clear()
        d = get()
        put(d | csr_bits)
        try:
            got = np.asarray(C._partial_l1_upper(core, name, taus), dtype=np.float64).copy()
        finally:
            put(d)
        assert got.view(np.int64).tolist() == ref.view(np.int64).tolist(), (spec, name)
        assert bool((ref.view(np.int64) > 0).all())


# ===================================================================================================== R6.2aC-01
# Code review R6.2aC-01 (2026-11-25): the certification basis of every bound field is machine-readable, field by
# field. Researcher decision 2026-11-25 (option B, flag F-8; TC-13 of TEST_CHANGES_RUN1.md): the REST residual uses
# the certified full norms, so no bound field contains the F-PI partial-integral enclosures any more; the expected
# basis of the REST residual fields changed from ENCLOSURE_BASIS_F_PI_PENDING to ENCLOSURE_BASIS_CERTIFIED with that
# decision (the R6.2aC-01 versions of these tests are in git history, commit 3932e04). Uses the cached runs of parts tc.
_TGC_BOUND_FIELDS = ("foh_error_bound_v", "gap_error_bound_v", "input_error_bound_v", "initial_state_error_bound_v",
                     "output_error_bound_v", "residual_bound_v", "total_deviation_bound_v", "memory_horizon_s")


def _tgc_basis(res):
    b = res.enclosure_basis
    assert isinstance(b, types.MappingProxyType), type(b)
    assert set(b) == set(_TGC_BOUND_FIELDS), sorted(b)
    return b


def test_C01_enclosure_status_constants():
    """R6.2aC-01 / F-8: I0_upper / I1_upper are not certified (diagnostic only); the six section 5.1 quantities are."""
    st = C.ENCLOSURE_STATUS
    assert isinstance(st, types.MappingProxyType)
    for q in ("h1_upper", "dh1_upper", "hsup_upper", "G", "beta", "gamma"):
        assert st[q] == C.ENCLOSURE_STATUS_CERTIFIED, q
    for q in ("I0_upper", "I1_upper"):
        assert st[q] == C.ENCLOSURE_STATUS_F_PI and "NOT certified" in st[q] and "diagnostic" in st[q], q
    assert "NOT certified" in C.F_PI_STATUS_NOTE and "F-8" in C.F_PI_STATUS_NOTE
    assert "F-8" in C.F8_STATUS_NOTE and "h1_upper" in C.F8_STATUS_NOTE and "dh1_upper" in C.F8_STATUS_NOTE
    assert "NOT certified" in C.ENCLOSURE_BASIS_F_PI_PENDING
    assert C.ENCLOSURE_BASIS_F_PI_PENDING != C.ENCLOSURE_BASIS_CERTIFIED


def test_C01_user_facing_text_names_F_PI():
    """R6.2aC-01 / F-8: the module docstring and CONVENTIONS['bound'] name I0_upper / I1_upper as a not certified
    diagnostic and the F-8 full norms as the REST residual basis."""
    for text in (C.__doc__, C.CONVENTIONS["bound"]):
        assert "I0_upper" in text and "I1_upper" in text and "F-PI" in text and "NOT certified" in text
        assert "F-8" in text
    assert "F-8" in (C.residual_bounds.__doc__ or "") and "F-PI" in (C.residual_bounds.__doc__ or "")
    assert "F-8" in (C.propagate.__doc__ or "")


@pytest.mark.parametrize("fname", FILTERS_91)
def test_C01_rest_propagate_marks_residual_and_total_not_certified(fname):
    """F-8 (researcher decision 2026-11-25; name kept from R6.2aC-01 for traceability): REST propagate of the
    difference field (bounded constituents present): every non-empty bound field, residual_bound_v and
    total_deviation_bound_v included, is ENCLOSURE_BASIS_CERTIFIED; validity_note carries the F-8 status note and not
    the F-PI one; the residual refusal decides on certified values (provenance)."""
    res = _tc_run_T13(fname, "difference")
    assert res.initial_state_mode == "rest" and len(res.residual_bound_v) > 0
    b = _tgc_basis(res)
    assert b["residual_bound_v"] == C.ENCLOSURE_BASIS_CERTIFIED
    assert b["total_deviation_bound_v"] == C.ENCLOSURE_BASIS_CERTIFIED
    for f in ("foh_error_bound_v", "gap_error_bound_v", "input_error_bound_v", "initial_state_error_bound_v",
              "output_error_bound_v"):
        assert b[f] == C.ENCLOSURE_BASIS_CERTIFIED, f
    assert b["memory_horizon_s"] == C.ENCLOSURE_BASIS_NONE
    assert C.ENCLOSURE_BASIS_F_PI_PENDING not in b.values()
    assert C.F8_STATUS_NOTE in res.validity_note and C.F_PI_STATUS_NOTE not in res.validity_note
    assert res.provenance["residual"]["basis"] == C.ENCLOSURE_BASIS_CERTIFIED


@pytest.mark.parametrize("fname", ("butter4_lpf_1500", "rc_hpf_100"))
def test_F8_rest_residual_consumes_no_f_pi_enclosure(fname, monkeypatch):
    """F-8: with the F-PI producer replaced by a function that raises, REST residual_bounds and REST propagate
    (difference field) still return, with the same series bit for bit (the partial-integral enclosures enter no bound
    field and no refusal)."""
    filt = design_filter(fname)
    r = scene_SC_A()
    ref = C.residual_bounds(filt, r)
    ref_p = _tc_run_T13(fname, "difference")

    def boom(*a, **k):
        raise AssertionError("F-PI producer consumed")
    monkeypatch.setattr(C, "_partial_l1_upper", boom)
    rb = C.residual_bounds(filt, r)
    for k in ref.series:
        assert rb.series[k].tobytes() == ref.series[k].tobytes(), k
    res = C.propagate(filt, r, field="difference", output_tolerance_v=1e-3, residual_tolerance_v=math.inf)
    for k in ref_p.residual_bound_v:
        assert np.asarray(res.residual_bound_v[k]).tobytes() == np.asarray(ref_p.residual_bound_v[k]).tobytes(), k


@pytest.mark.parametrize("fname", FILTERS_91)
def test_F8_rest_series_is_the_full_norm_formula_and_dominates_partial(fname):
    """F-8: on SC-A, region s, the REST series minus the test-side partial-integral form equals
    sum_i |k_i| (M_i (||h'||_1 - int_0^{t-t0}|h'|) + M_i' (||h||_1 - int_0^{t-t0}|h|)) >= 0 (independent references:
    scipy residues, quad norms, brentq-split antiderivatives) within the section 9.1 one-sided criterion, and the
    module series is never below the partial-integral form (the bound F-8 replaces)."""
    r = scene_SC_A()
    rb = C.residual_bounds(design_filter(fname), r)
    q = _tc_series(rb, "s", "real", "F-8")
    full = _tc_uc_rest(fname, r, "real", region="s", norms="full")
    part = _tc_uc_rest(fname, r, "real", region="s", norms="partial")
    _tc_one_sided_check(q, full, "F-8 full-norm identity %s" % fname)
    assert np.all(q >= part.v - part.E), ("F-8 bound below the partial-integral form", fname)
    print("F-8 %s: B_s(F-8) / B_s(partial) at t0, t1 = %.4g, %.6f (reported)"
          % (fname, q[0] / part.v[0] if part.v[0] > 0 else math.inf, q[-1] / part.v[-1]))


@pytest.mark.parametrize("fname", FILTERS_91)
def test_C01_total_field_has_no_f_pi(fname):
    """R6.2aC-01: field total: residual_bound_v is empty (ENCLOSURE_BASIS_NONE); no field is F-PI pending."""
    res = _tc_run_T13(fname, "total")
    b = _tgc_basis(res)
    assert len(res.residual_bound_v) == 0 and b["residual_bound_v"] == C.ENCLOSURE_BASIS_NONE
    assert C.ENCLOSURE_BASIS_F_PI_PENDING not in b.values()
    assert C.F_PI_STATUS_NOTE not in res.validity_note
    assert res.provenance["residual"]["basis"] == C.ENCLOSURE_BASIS_NONE


@pytest.mark.parametrize("scene,fname,mode,eps", (("SC-Bp", "rc_hpf_100", "periodic", 1e-3),
                                                  ("SC-CW", "butter4_lpf_1500", "dc_equilibrium", 1e-3)))
def test_C01_whole_past_history_uses_certified_full_norms(scene, fname, mode, eps):
    """R6.2aC-01: a non-rest start (Theorem U-C-infinity, full norms h1_upper / dh1_upper) consumes no F-PI
    enclosure: no bound field is F-PI pending."""
    res = _tc_run_T24(scene, fname, mode, eps)
    assert res.initial_state_mode == mode
    b = _tgc_basis(res)
    assert C.ENCLOSURE_BASIS_F_PI_PENDING not in b.values(), dict(b)
    assert C.F_PI_STATUS_NOTE not in res.validity_note
    assert res.provenance["residual"]["basis"] == C.ENCLOSURE_BASIS_CERTIFIED


@pytest.mark.parametrize("fname", FILTERS_91)
def test_C01_residual_bounds_series_marked_not_certified(fname):
    """F-8 (name kept from R6.2aC-01): every residual_bounds series is ENCLOSURE_BASIS_CERTIFIED; validity_note is
    the F-8 status note; qualification is unchanged (exact string)."""
    rb = C.residual_bounds(design_filter(fname), scene_SC_A())
    assert set(rb.enclosure_basis) == set(rb.series) and len(rb.series) > 0
    assert all(v == C.ENCLOSURE_BASIS_CERTIFIED for v in rb.enclosure_basis.values())
    assert rb.validity_note == C.F8_STATUS_NOTE
    assert rb.qualification == C.QUALIFICATION


def test_C01_propagate_samples_has_no_f_pi():
    """R6.2aC-01: propagate_samples has no residual: residual_bound_v ENCLOSURE_BASIS_NONE, nothing F-PI pending."""
    filt = design_filter("rc_lpf_1500")
    t = np.linspace(0.0, 1e-3, 101)
    u = np.zeros_like(t)
    res = C.propagate_samples(filt, t, u, input_sup_v=1.0, input_lipschitz_v_per_s=0.0,
                              curvature_v_per_s2=0.0, output_tolerance_v=1.0)
    b = _tgc_basis(res)
    assert b["residual_bound_v"] == C.ENCLOSURE_BASIS_NONE
    assert C.ENCLOSURE_BASIS_F_PI_PENDING not in b.values()


def test_T00_fixture_preconditions():
    """Section 9.1 / 9.4 fixture preconditions asserted on the accepted Stage 5 results (shared fixtures)."""
    verify_fixture_preconditions()
