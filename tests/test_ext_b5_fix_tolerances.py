"""PB5-07 -- tight, per-family tolerances for every reference scenario (the blanket 15 % amplitude room and 5 %-of-resolution frequency room of test_ext_b4_all are kept as they are;
this file ADDS the tight checks, including the SIGNED displacement that an amplitude-only test cannot see). SYNTHETIC.

Each reference is RUN (E9 chain), the estimates are then compared with the truth by `ext_chain.evaluate` (truth enters AFTER the estimates). The checks:
  * frequency   |f_est - f_m| <= 0.2 % of the physical resolution 1 / T_obs. EMPIRICAL: the largest of the supported runs is 0.08 % (PB5 scan); the resolution stays the physical limit.
  * amplitude   |A / x_r - 1| <= a per-family room. EMPIRICAL: 2 to 4 x the largest observed error of the family in the PB5 scan (list in FAMILY below); the DERIVED budgets of those
                errors (window, range video, quantization, leakage, taper, chain group delay) are pinned in test_ext_b3_*, test_ext_b4_cw / fmcw / sfcw; here the aim is a room small
                enough that a wrong sign, a wrong scale or a dropped term cannot hide.
  * displacement  max |d_est(t) - d_true(t)| <= a per-family fraction of x_r (same scan, EMPIRICAL). DERIVED consequence: a displacement route with the wrong SIGN has the error
                2 x(t), whose maximum is 2 x_r (>= 25 x the largest room here), so every room below catches it; a CW record behind a 1 Hz chain is compared with the through-chain
                reference of ext_chain.evaluate (the chain delay of the plain displacement is physical, 0.29 x_r, still 7 x below the sign-flip error 2 x_r).
"""
import functools

import numpy as np
import pytest

from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr

NAMES = xr.names()
FREQ_ROOM = 0.002                       # of 1 / T_obs

# (amplitude room, displacement room [x_r]); keys: (waveform family, architecture-or-None, scale-or-None)
FAMILY = {
    ("cw", "iq", "disp"): (0.005, 0.01), ("cw", "iq", "side"): (0.025, None), ("cw", "real", "side"): (0.06, None),
    ("swept", "lab", "disp"): (0.01, 0.02), ("swept", "scaled", "disp"): (0.025, 0.08),
    ("sfcw", "lab", "disp"): (0.005, 0.01), ("sfcw", "scaled", "disp"): (0.006, 0.03),
}


def family(ref, step):
    if ref.waveform == "cw":
        return ("cw", ref.architecture, "disp" if step == "disp" else "side")
    return ("sfcw" if ref.waveform == "sfcw" else "swept", ref.scale, "disp")


@functools.lru_cache(maxsize=None)
def evaluated(name):
    ref = xr.by_name(name)
    run = ec.run(ref.scenario)
    return ref, run, ec.evaluate(run)


@pytest.mark.parametrize("name", [n for n in NAMES if xr.by_name(n).expected_run["status"] == "RUNS" and any(s["status"] == "SUPPORTED" for s in xr.by_name(n).planned_steps)])
def test_every_reference_is_inside_the_tight_per_family_rooms_including_the_signed_displacement(name):
    ref, run, ev = evaluated(name)
    x_r = ref.oscillation["x_r_m"]
    checked = 0
    for nm, e in ev.steps.items():
        amp_room, disp_room = FAMILY[family(ref, nm)]
        assert abs(e.errors["frequency_hz"]) <= FREQ_ROOM * e.uncertainty["resolution_hz"], (name, nm)
        rel = e.errors["amplitude_rel"] if "amplitude_rel" in e.errors else e.errors["x_r_rel"]
        assert abs(rel) <= amp_room, (name, nm, rel)
        if disp_room is not None:
            key = "displacement_max_abs_m_vs_truth_through_chain_at_f_m"
            if key in e.errors:         # CW behind the 1 Hz chain: the plain displacement carries the physical chain delay (measured 0.286 x_r), the through-chain reference does not
                assert e.errors[key] <= disp_room * x_r, (name, nm, e.errors[key] / x_r)
                assert e.errors["displacement_max_abs_m"] <= 0.35 * x_r, (name, nm, e.errors["displacement_max_abs_m"] / x_r)
            else:
                assert e.errors["displacement_max_abs_m"] <= disp_room * x_r, (name, nm, e.errors["displacement_max_abs_m"] / x_r)
            assert e.errors["displacement_max_abs_m"] < 2.0 * x_r / 5.0                                              # far below the sign-flip error 2 x_r
        checked += 1
    assert checked == len(ev.steps) >= 1


def test_a_sign_flipped_displacement_is_caught_by_the_displacement_room_while_the_amplitude_room_cannot_see_it():
    """Mutation of the evaluation itself: the amplitude of -d is the amplitude of d (so the amplitude rooms are blind to a sign flip), but the displacement error of -d is 2 x(t): its
    maximum is ~ 2 x_r, which every displacement room above rejects (DERIVED: max|x(t)| = x_r to within the mean removal)."""
    ref, run, ev = evaluated("ref_sawtooth_iq_single_lab_noif")
    x_r = ref.oscillation["x_r_m"]
    from fmcwsim import dsp_motion as M
    import test_ext_b4_common as K
    d = K.disp(run)
    x = K.truth_osc(np.asarray(d.t_s), ref.oscillation, ref.scenario.mixer.scene.c)
    est = np.asarray(d.displacement_m)
    assert float(np.max(np.abs(est - x))) <= FAMILY[("swept", "lab", "disp")][1] * x_r
    flipped = -est
    assert float(np.max(np.abs(flipped - x))) >= 1.9 * x_r > 25.0 * FAMILY[("swept", "lab", "disp")][1] * x_r
    fit = M.fit_oscillation(d, n_params=4, f_bracket_hz=(0.1, 0.4), t_ref_s=0.0)
    assert abs(fit.amplitude_m / x_r - 1.0) <= FAMILY[("swept", "lab", "disp")][0]


def test_the_real_scaled_heterogeneous_chain_scene_agrees_with_its_iq_twin_and_with_the_truth_within_tight_rooms():
    """Replaces the 50 % room of test_ext_b4_fmcw (real, heterogeneous, scaled, through the chain) by two tight checks. The real record IS the I branch of the same configuration
    (ext_mixer REAL_VERSUS_IQ), so its amplitude differs from the I/Q twin's only by the mirror-line leakage (a Hann sidelobe 11 bins away) and the quantization of one channel instead
    of two: |A_real - A_iq| <= 0.5 % x_r (EMPIRICAL: observed 0.12 %); the I/Q twin itself is inside the DERIVED leakage / taper / chain budget in test_ext_b4_fmcw. And the real
    amplitude is within 2 % of x_r (EMPIRICAL: observed 0.57 %)."""
    import test_ext_b4_common as K
    ref_r, run_r = K.reference_run("sawtooth", "real", "multi", "scaled", True, 12)
    ref_i, run_i = K.reference_run("sawtooth", "iq", "multi", "scaled", True, 12)
    a_r = run_r.dsp["disp"].results["fit"].amplitude_m
    a_i = run_i.dsp["disp"].results["fit"].amplitude_m
    x_r = ref_r.oscillation["x_r_m"]
    assert abs(a_r - x_r) <= 0.02 * x_r and abs(a_r - a_i) <= 0.005 * x_r, (a_r, a_i, x_r)
    d = K.disp(run_r)
    x = K.truth_osc(np.asarray(d.t_s), ref_r.oscillation, 1000.0)
    assert float(np.max(np.abs(np.asarray(d.displacement_m) - x))) <= 0.08 * x_r                      # EMPIRICAL (observed 3.1 % of x_r); a sign flip would give 2 x_r
