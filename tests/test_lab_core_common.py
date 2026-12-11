"""Shared helpers of the A0a lab-core tests (fmcwsim/lab_core.py): the independent expectations for the hashing matrix, value generators and the activation of conditional
fields. No test here; SYNTHETIC."""
import dataclasses
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmcwsim import lab_core as L  # noqa: E402

BLK = tuple(f"B{i}" for i in range(1, 10))
# the position of each block attribute in the chain, written down independently of lab_core (B4 'targets' is the shared scene list)
IDX = {"generator": 0, "tx": 1, "propagation": 2, "rx": 4, "mixer": 5, "if_chain": 6, "adc": 7, "dsp": 8}
EXTRA_ON_ACTIVATE = {("if_chain", "initial_state", "periodic"): {"period_s": 1.0}}
_SMALL = (1.0e-3, 0.5, 1.0, 2.0, 10.0, 100.0, 1.0e3, 1.0e6)


RX_ECHO = ("pattern", "pattern_width_m", "pattern_height_m", "pattern_diameter_m", "pol_factor")       # rx fields that also change the E3b echo amplitudes (B4): written down independently
# C1 (campaign C, build_lab/C1/IMPLEMENTATION_NOTES.md section 'test changes'): the receive boresight and the polarization states are NEW rx fields that enter the same E2 effective
# reflection Gamma sqrt(f_t f_r PLF) of the echo amplitudes (B4): PlacedAntenna orientation in f_r, monostatic_link in PLF; checked against the engine in tests/test_lab_c1_chain.py
RX_ECHO = RX_ECHO + ("boresight_azimuth_deg", "boresight_elevation_deg", "polarization_model", "pol_tx_state", "pol_tx_angle_deg", "pol_rx_state", "pol_rx_angle_deg")
TIMEBASE_ADC = ("jitter_sigma_s", "aperture_t_a_s")                                                    # adc fields that change the guard samples of the dense analog grid
ANGLES = ("azimuth_deg", "elevation_deg")


def expected_changed(path, meta, mode, state=None):
    """Independent oracle of the blocks whose hash must move when the ACTIVE field `path` changes (`state`: the state BEFORE the change)."""
    if meta["display"]:
        return ()
    if path.startswith("targets[") and path.split(".")[-1] in ANGLES:
        # a pattern is in use (tests set both): B2 reads the angles for its tx pattern readout, B3 ... B9 through the echo amplitudes (E2 TX factor of the patterned scene: VAL2 fix
        # sci-VAL2-01, checked against the engine in test_lab_val2_fixes); isolated: B2 (own), B4 and B5 (the user's rx pattern is in their view, B6 ... B9 see the canonical receiver;
        # B3 sees the canonical TX, pattern 'none', so it does not read the angles)
        return ("B2",) + BLK[2:] if mode == "integrated" else ("B2", "B4", "B5")
    if path == "propagation.c_mps":
        # VAL2 fix sci-VAL2-02 / ui-VALF-04: B2's pattern wavelength is c / f0
        return ("B2",) + BLK[2:] if mode == "integrated" else ("B2", "B3")
    if path.startswith("targets[") and path.split(".")[-1] == "enabled":
        # VAL fix ui-VAL-F03: B2's per-target readouts (pattern factor, EIRP toward each target) follow WHICH targets are enabled; checked against the engine in test_lab_val_fixes
        return ("B2",) + BLK[2:]
    if path.startswith("record.") or path.startswith("targets["):
        return BLK[2:]
    head, name = path.split(".")
    i = IDX[head]
    if head == "generator" and meta["local"]:
        return ("B1", "B2")                                                            # the Stage-2 TX window of B2 is computed on the generator view window
    if meta["local"]:
        return (BLK[i],)
    if head == "rx" and name in RX_ECHO:
        return BLK[3:] if mode == "integrated" else ("B4", "B5")
    if head == "adc" and (name in TIMEBASE_ADC or (name == "enabled" and state is not None and state.record.oversample > 1)):
        return BLK[2:] if mode == "integrated" else BLK[2:8]                           # the dense analog grid of B3 ... B7 changes (guard samples / dense factor)
    if mode == "isolated":
        return (BLK[i],)
    return BLK[i:]


def candidates(meta, current):
    k = meta["kind"]
    if k == "bool":
        return [not current]
    if k == "str":
        if meta["choices"] is None:
            return [current + "x", "zz"]
        return [c for c in meta["choices"] if c != current]
    lo, hi = meta["lo"], meta["hi"]
    out = []
    if k == "int":
        if current is not None:
            out += [current + 1, current - 1, current * 2, max(1, current // 2)]
        out += [8, 16, 1000, 12345]
        if lo is not None:
            out.append(int(lo) + 1)
        return [v for v in out if v != current]
    if current is not None and current != 0.0:
        out += [current * 1.25, current * 0.8, current * 1.0001]
    if current is not None:
        out += [current + 0.1, current - 0.1]
    out += list(_SMALL)
    if lo is not None and hi is not None and math.isfinite(hi):
        out.append(0.5 * (lo + min(hi, lo + 1.0)))
    return [v for v in out if v != current]


def change_value(state, path, meta):
    """The first valid value different from the current one (a LabRefusal candidate is skipped)."""
    cur = L.get_field(state, path)
    for v in candidates(meta, cur):
        try:
            st = state
            for k, val in EXTRA_ON_ACTIVATE.get((path.split('.')[0], path.split('.')[-1], v), {}).items():
                st = L.set_field(st, f"{path.split('.')[0]}.{k}", val)
            new = L.set_field(st, path, v)
        except L.LabRefusal:
            continue
        if path.endswith('.id'):
            if tuple(x.id for x in new.targets.targets) != tuple(x.id for x in state.targets.targets):
                return new
            continue
        if L.get_field(new, path) != cur:
            return new
    raise AssertionError(f"no valid alternative value found for {path} (current {cur!r})")


def activate(state, path, meta):
    """A state in which the field `path` is ACTIVE (its `when` conditions hold)."""
    head = path.split(".")[0]
    if path.startswith("targets["):
        tid = path[8:path.index("]")]
        for a, vals in meta["when"]:
            cur = L.get_field(state, f"targets[{tid}].{a}")
            if cur not in vals:
                state = L.set_field(state, f"targets[{tid}].{a}", vals[0])
        if path.split(".")[-1] in ANGLES:                       # the angles only matter where a pattern is in use
            state = L.set_field(L.set_field(state, "tx.pattern", "circular_aperture"), "rx.pattern", "circular_aperture")
        return state
    if head == "record":
        return state
    for a, vals in meta["when"]:
        if getattr(getattr(state, head), a) not in vals:
            sub = type(getattr(state, head)).specs()[a]
            state = activate(state, f"{head}.{a}", sub)
            for k, v in EXTRA_ON_ACTIVATE.get((head, a, vals[0]), {}).items():
                state = L.set_field(state, f"{head}.{k}", v)
            state = L.set_field(state, f"{head}.{a}", vals[0])
    return state


def deactivate(state, path, meta):
    """A state in which the field is INACTIVE (the first condition is made to fail)."""
    head = path.split(".")[0]
    a, vals = meta["when"][0]
    if path.startswith("targets["):
        tid = path[8:path.index("]")]
        spec = L.TargetSpec.specs()[a]
        p = f"targets[{tid}].{a}"
    else:
        spec = type(getattr(state, head)).specs()[a]
        p = f"{head}.{a}"
    if spec["kind"] == "bool":
        return L.set_field(state, p, not vals[0])
    other = [c for c in spec["choices"] if c not in vals]
    return L.set_field(state, p, other[0])


def two_target_state(mode="integrated", scale="lab_class_example"):
    """A lab state with an oscillating target t1 and a static target t2 (both enabled)."""
    s = L.default_state(scale)
    s = L.add_target(s, L.TargetSpec(id="t2", name="static", motion="static", range_m=3.0, reflection_mag=0.5, reflection_phase_rad=0.1))
    return dataclasses.replace(s, mode=mode)




