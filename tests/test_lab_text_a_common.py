"""A1a_text - shared helpers of the tests of fmcwsim/lab_text_a.py (no test here). SYNTHETIC.

The oracles of the tests are INDEPENDENT of the module under test: direct fmcwsim calls with an identical configuration, closed forms, scipy, exact fractions.
"""
import dataclasses
import importlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_a as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402

EPS = float(np.finfo(float).eps)
NB_BUILDERS = {"NB-A": ROOT / "notebooks" / "build" / "build_nb_a.py", "NB-B1": ROOT / "notebooks" / "build" / "build_nb_b1.py",
               "NB-B2": ROOT / "notebooks" / "build" / "build_nb_b2.py"}
NOTES = {"build_ext/E1 notes": ROOT / "build_ext" / "E1" / "IMPLEMENTATION_NOTES.md", "build_ext/E2 notes": ROOT / "build_ext" / "E2" / "IMPLEMENTATION_NOTES.md",
         "build_ext/E3a notes": ROOT / "build_ext" / "E3a" / "IMPLEMENTATION_NOTES.md", "build_ext/E3b notes": ROOT / "build_ext" / "E3b" / "IMPLEMENTATION_NOTES.md"}


def resolve(dotted: str):
    """fmcwsim.<module>.<attribute chain>: a class attribute, a property, a method or a dataclass field (the last is not a class attribute without a default)."""
    parts = dotted.split(".")
    obj = importlib.import_module(f"fmcwsim.{parts[0]}")
    for i, p in enumerate(parts[1:], 1):
        if hasattr(obj, p):
            obj = getattr(obj, p)
        elif dataclasses.is_dataclass(obj) and p in {f.name for f in dataclasses.fields(obj)}:
            return obj                                          # a dataclass field: the class is the object that carries it
        else:
            raise AttributeError(f"{dotted}: {'.'.join(parts[:i])} has no attribute {p}")
    return obj


def expand(path: str, state=None) -> str:
    """'targets[*].x' -> 'targets[<first id>].x'."""
    if "[*]" not in path:
        return path
    st = state or L.default_state()
    return path.replace("[*]", f"[{st.targets.targets[0].id}]")


def make_state(*items, scale="lab_class_example"):
    return L.set_fields(L.default_state(scale), dict(items))


def standard_states() -> dict:
    """A family of configurations that exercises every branch of the predicates."""
    S = make_state
    return {
        "lab_default": L.default_state(),
        "scaled": L.default_state("scaled_educational"),
        "cw": S(("generator.kind", "cw")),
        "triangle": S(("generator.kind", "triangle")),
        "sfcw": S(("generator.kind", "sfcw")),
        "rf_view": S(("generator.spectrum_representation", "rf"), ("generator.spectrum_fs_hz", 8.0e9)),
        "baseband_view": S(("generator.spectrum_representation", "baseband")),
        "rect": S(("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 0.44)),
        "circ_off": S(("tx.pattern", "circular_aperture"), ("tx.pattern_diameter_m", 0.44), ("targets[t1].azimuth_deg", 10.0)),
        "chain_off": S(("tx.chain_declared", False)),
        "moving": S(("targets[t1].motion", "constant_velocity"), ("targets[t1].velocity_mps", 1.0)),
    }


def case(values, truth, *, rtol=1e-12, atol=0.0, why="exact relation (rounding only)", post=None, period=None):
    return dict(values=values, truth=truth, rtol=rtol, atol=atol, why=why, post=post, period=period)
