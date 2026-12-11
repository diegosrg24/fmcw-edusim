"""Stage 6 shared IF-chain description (contract module of the Stage 6 coordinator, 2026-11-25). SYNTHETIC.

Topology fixed for Stage 6 (plan docs/reviews/6.0_stage6_plan.md section 11.2, R6.0-15):

    mixer IF port -> [HPF / DC block] -> IF amplifier (ideal voltage gain G_v, input-referred white
    voltage-noise density e_n at ITS INPUT) -> [LPF] -> [further low-pass sections, e.g. a separate anti-alias filter]

Every filter is a 6.1 design (`if_filter.design`, an `AnalogFilter`); the cascade is ideal (no loading between stages,
PROJECT ASSUMPTION D-3: ideal active realization, input at the Stage 5 IF node = voltage across R_IF). Gains and
densities are EXAMPLE values; laboratory values are UNKNOWN.

This module only DESCRIBES the chain and gives its steady-state transfer (product of the 6.1 responses, log-domain
magnitude). State propagation (6.2b, 6.3), noise statistics (6.4a, 6.4b) and anti-alias analysis (6.5) live in their
own modules and consume this description.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import if_filter as _f

LABEL = "SYNTHETIC"
PLANES = ("mixer", "amplifier_input")
UNITS = MappingProxyType({
    "gain_v": "1 (voltage ratio)", "e_n_v_per_sqrt_hz": "V/sqrt(Hz) (one-sided density, amplifier input)",
    "frequencies_hz": "Hz", "h": "1 (voltage ratio)", "mag_db": "dB re 1 (voltage ratio)", "phase_rad": "rad",
    "group_delay_s": "s",
})
KINDS = MappingProxyType({"h": "deterministic_transfer", "mag_db": "deterministic_transfer",
                          "phase_rad": "deterministic_transfer", "group_delay_s": "deterministic_transfer"})
CONVENTIONS = MappingProxyType({
    "topology": "mixer -> [HPF] -> amplifier (G_v; e_n referred to its input) -> [LPF] -> post sections (R6.0-15)",
    "planes": "'mixer': transfer from the mixer IF port (Stage 5 node) to the chain output; 'amplifier_input': "
              "transfer from the amplifier input (the plane of e_n) to the chain output (HPF excluded)",
    "magnitude_db": "sum of the 6.1 log-domain magnitudes plus 20 log10|G_v| (no polynomial evaluation)",
    "phase": "sum of the 6.1 continuous-branch phases, plus pi when G_v < 0; never reduced modulo 2 pi",
    "group_delay": "sum of the 6.1 group delays (the gain adds none)",
    "loading": "ideal cascade, no loading (PROJECT ASSUMPTION D-3)",
})


@dataclass(frozen=True)
class IFChain:
    """An IF chain of the fixed Stage 6 topology. hpf: a 6.1 high-pass (DC block / AC coupling) or None; gain_v: ideal
    amplifier voltage gain (finite, non-zero; EXAMPLE); lpf: a 6.1 low-pass or None; post: further 6.1 low-pass
    sections after the LPF (e.g. a separate anti-alias filter); e_n_v_per_sqrt_hz: one-sided input-referred white
    voltage-noise density of the amplifier (V/sqrt(Hz), >= 0, EXAMPLE). SYNTHETIC."""
    hpf: object = None
    gain_v: float = 1.0
    lpf: object = None
    post: tuple = ()
    e_n_v_per_sqrt_hz: float = 0.0
    name: str = ""
    label: str = LABEL

    def __post_init__(self):
        if self.hpf is not None:
            _check_filter(self.hpf, "hpf", "highpass")
        if self.lpf is not None:
            _check_filter(self.lpf, "lpf", "lowpass")
        if not isinstance(self.post, tuple):
            raise ValueError("post must be a tuple of 6.1 low-pass designs")
        for i, p in enumerate(self.post):
            _check_filter(p, f"post[{i}]", "lowpass")
        g = self.gain_v
        if isinstance(g, bool) or not isinstance(g, (int, float, np.integer, np.floating)) or not math.isfinite(
                float(g)) or float(g) == 0.0:
            raise ValueError(f"gain_v must be a finite, non-zero real number, got {g!r}")
        e = self.e_n_v_per_sqrt_hz
        if isinstance(e, bool) or not isinstance(e, (int, float, np.integer, np.floating)) or not math.isfinite(
                float(e)) or float(e) < 0.0:
            raise ValueError(f"e_n_v_per_sqrt_hz must be a finite real number >= 0, got {e!r}")


def _check_filter(filt, name, kind):
    if not isinstance(filt, _f.AnalogFilter):
        raise ValueError(f"{name} must be a 6.1 AnalogFilter (if_filter.design), got {type(filt).__name__}")
    if filt.kind != kind:
        raise ValueError(f"{name} must be a {kind} design, got kind {filt.kind!r}")


def sections(chain: IFChain, plane: str = "mixer") -> tuple:
    """Ordered (name, AnalogFilter) filter sections from `plane` to the chain output ("hpf", "lpf", "post0", ...)."""
    if not isinstance(chain, IFChain):
        raise ValueError("chain must be an IFChain")
    if plane not in PLANES:
        raise ValueError(f"plane must be one of {PLANES}")
    out = []
    if plane == "mixer" and chain.hpf is not None:
        out.append(("hpf", chain.hpf))
    if chain.lpf is not None:
        out.append(("lpf", chain.lpf))
    out += [(f"post{i}", p) for i, p in enumerate(chain.post)]
    return tuple(out)


@dataclass(frozen=True)
class ChainResponse:
    """Steady-state transfer of an IFChain at the requested frequencies. SYNTHETIC; deterministic_transfer."""
    frequencies_hz: np.ndarray
    h: np.ndarray
    mag_db: np.ndarray
    phase_rad: np.ndarray
    group_delay_s: np.ndarray
    plane: str
    units: MappingProxyType = UNITS
    kinds: MappingProxyType = KINDS
    conventions: MappingProxyType = CONVENTIONS
    label: str = LABEL


@dataclass(frozen=True)
class ChainStateSpace:
    """Series (block lower-triangular) realization of an IFChain from `plane` to the output: dx/dt = A x + B u,
    y = C x + D u, built from the 6.1 realization (`if_filter.state_space`) of every section with the ideal gain G_v
    inserted at its physical position (after the HPF). `blocks`: read-only {section name: (start, stop)} state slices.
    H(jw) = C (jwI - A)^-1 B + D equals chain_response(chain, f, plane).h up to rounding (direct evaluation: use
    chain_response, not this realization, for very small |H|). SYNTHETIC; a realization, not a new model."""
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: float
    blocks: MappingProxyType
    plane: str
    label: str = LABEL

    @property
    def strictly_proper(self):
        return self.D == 0.0


def combined_state_space(chain: IFChain, plane: str = "mixer") -> ChainStateSpace:
    """Series connection of the 6.1 section realizations (shared by the 6.3 cascade propagation and the 6.4b sample
    paths, so the chain has ONE realization). Sections in `sections(chain, plane)` order; G_v multiplies the signal
    after the HPF (for the 'amplifier_input' plane, before the first section)."""
    secs = sections(chain, plane)
    g = float(chain.gain_v)
    A = np.zeros((0, 0))
    B = np.zeros(0)
    C = np.zeros(0)
    D = 1.0
    blocks = {}
    gain_applied = False

    def _apply_gain(C, D):
        return C * g, D * g

    if plane == "amplifier_input" or chain.hpf is None:
        C, D = _apply_gain(C, D)
        gain_applied = True
    for name, filt in secs:
        ss = _f.state_space(filt)
        Ak = np.asarray(ss.A, float)
        Bk = np.asarray(ss.B, float).reshape(-1)
        Ck = np.asarray(ss.C, float).reshape(-1)
        Dk = float(ss.D)
        n0, nk = A.shape[0], Ak.shape[0]
        An = np.zeros((n0 + nk, n0 + nk))
        An[:n0, :n0] = A
        An[n0:, :n0] = np.outer(Bk, C)
        An[n0:, n0:] = Ak
        Bn = np.concatenate([B, Bk * D])
        Cn = np.concatenate([Dk * C, Ck])
        A, B, C, D = An, Bn, Cn, Dk * D
        blocks[name] = (n0, n0 + nk)
        if not gain_applied and name == "hpf":
            C, D = _apply_gain(C, D)
            gain_applied = True
    if not gain_applied:
        C, D = _apply_gain(C, D)
    for arr in (A, B, C):
        arr.setflags(write=False)
    return ChainStateSpace(A=A, B=B, C=C, D=float(D), blocks=MappingProxyType(blocks), plane=plane)


def chain_response(chain: IFChain, f_hz, plane: str = "mixer") -> ChainResponse:
    """H_chain(f) = G_v prod_sections H_k(f) from `plane` ("mixer" or "amplifier_input") to the output. SYNTHETIC."""
    secs = sections(chain, plane)
    f = np.atleast_1d(np.asarray(f_hz, dtype=float))
    if not np.all(np.isfinite(f)) or np.any(f < 0.0):
        raise ValueError("f_hz must be finite and >= 0")
    g = float(chain.gain_v)
    h = np.full(f.shape, complex(g))
    mag = np.full(f.shape, 20.0 * math.log10(abs(g)))
    ph = np.full(f.shape, math.pi if g < 0.0 else 0.0)
    gd = np.zeros(f.shape)
    for _name, filt in secs:
        r = _f.response(filt, f)
        h = h * r.h
        mag = mag + r.mag_db
        ph = ph + r.phase_rad
        gd = gd + r.group_delay_s
    return ChainResponse(frequencies_hz=f, h=h, mag_db=mag, phase_rad=ph, group_delay_s=gd, plane=plane)
