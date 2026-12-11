"""Stage 2 — Transmitter (NB-B1). Increment 2.3: ideal transmit antenna, GAIN ONLY. SYNTHETIC.

Predictions and source check: docs/reviews/2.3_antenna_validation.md. Plan: docs/reviews/2.0_stage2_plan.md row 2.3.

Chain and the two gains (never to be confused):

    generator  --P_in-->  TX electronics (G_PA, increment 2.1)  --P_t-->  antenna (G_t)  -->  EIRP

  * G_PA multiplies a real power: P_t = G_PA P_in is the carrier power AT THE ANTENNA TERMINALS. ASSUMPTION: matched
    terminals (the antenna input impedance equals R_load, no reflection), so the TX output power is the power
    accepted by the antenna. It is the only input of this module; G_PA is never applied again.
  * G_t = eta D is the transmit-antenna power gain: the ratio of the peak radiation intensity to that of a lossless
    isotropic antenna with the same input power (Richards 2nd ed. section 1.3.2, PDF p. 48, text). It creates no
    power: the antenna radiates P_rad = eta P_t <= P_t whatever D is. Richards writes G (one monostatic antenna);
    G_t is this project's symbol.

Definitions (standard antenna theory; directivity, efficiency and EIRP are NOT defined in Richards section 1.3.2):
    eta   = P_rad / P_t                     radiation efficiency, 0 < eta <= 1
    D     = U_max / (P_rad / 4 pi)          directivity; D >= 1 as a CONSEQUENCE (a maximum is >= the mean over
                                            the sphere); 0 dBi = isotropic
    G_t   = U_max / (P_t / 4 pi) = eta D    (DERIVED from the two definitions)
    EIRP  = 4 pi U_max = G_t P_t  [W]       equivalent isotropically radiated power: the input power a lossless
                                            isotropic antenna would need for the same peak radiation intensity.
                                            It is not a power that flows anywhere.
    U_max = EIRP / (4 pi)  [W/sr]           peak radiation intensity (far field; independent of range).

Ideal, gain only: eta and D independent of frequency, no delay, no pattern, no sidelobes, no polarization, boresight
only. The instantaneous frequency and phase of the transmitted waveform are unchanged. NOT modelled (Stage 3 and
later): range, power density at a target, propagation, reception, effective aperture.

Educational directive step (two beamwidths instead of a measured pattern):
  * gain_rule_of_thumb: Richards eq. (1.10), G ~ 26,000 / (theta_3 phi_3), 3-dB beamwidths in degrees (image read
    visually 2026-11-11; "a rule of thumb for a typical antenna"). It is a GAIN (losses included). Meant for narrow
    beams; refused where it would give G < 1 (theta_3 phi_3 > 26,000 deg^2).
  * directivity_uniform_beam: a "top-hat" beam used only for its peak value: all the radiated power uniform inside
    the angular rectangle of azimuth extent theta and elevation extent phi (centred on the horizon), none outside.
    Its solid angle is EXACT: Omega = theta * 2 sin(phi / 2) [sr], so D = 4 pi / Omega (DERIVED). For small phi,
    Omega ~ theta phi (1 - phi^2 / 24): the small-angle form 4 pi / (theta phi) is 0.14 dB low at phi = 51 deg.
    Corrected after review 2.3 A-1: the first version used theta * phi for every angle, which is not a solid
    angle for wide beams (its "whole sphere" case covered 84 % of the sphere).
    "Exact" refers to THIS region only (re-verification X3): an azimuth-elevation rectangle centred on the
    horizon. The two arguments are not interchangeable (2 deg x 30 deg and 30 deg x 2 deg differ by 0.05 dB; the
    difference grows with the elevation extent). A beam centred at elevation e0 has the solid angle Omega cos(e0),
    which this function does not model (it would be 3.0 dB low at e0 = 60 deg). A rectangular pyramid bounded by
    great circles is a different region (2.7 % different at 51 deg x 51 deg).
  * Units are not checked (X6): the rule of thumb takes DEGREES, the top-hat beam RADIANS, from_gain takes dBi.
    The rule of thumb bounds only the product of the beamwidths; an accepted value is not thereby a valid one
    (its refusal bound, G < 1, is far looser than its range of validity: narrow beams of a typical antenna).
  * To use a rule-of-thumb GAIN in the model, AntennaConfig.from_gain(gain_dbi, efficiency) sets D = G / eta; the
    efficiency is then an assumption of the user (the rule of thumb does not separate D and eta).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import transmitter as tx

FOUR_PI = 4.0 * math.pi
RULE_OF_THUMB_DEG2 = 26000.0          # Richards eq. (1.10), beamwidths in degrees


def gain_rule_of_thumb(theta3_deg, phi3_deg) -> float:
    """G ~ 26,000 / (theta_3 phi_3), 3-dB beamwidths in DEGREES (Richards eq. (1.10)). An approximate rule for a
    typical antenna, meant for narrow beams; not a property of the ideal model. Refused when it would give G < 1
    (theta_3 phi_3 > 26,000 deg^2: far outside the rule's intent; review 2.3 A-6)."""
    th = tx._real_scalar(theta3_deg, "theta3_deg")
    ph = tx._real_scalar(phi3_deg, "phi3_deg")
    if not (th > 0.0 and ph > 0.0):
        raise ValueError("beamwidths must be > 0 degrees")
    if th * ph > RULE_OF_THUMB_DEG2:
        raise ValueError("theta3 * phi3 > 26,000 deg^2: the narrow-beam rule of thumb would give G < 1")
    prod = th * ph
    if prod == 0.0 or not math.isfinite(RULE_OF_THUMB_DEG2 / prod):
        raise ValueError("beamwidths too small for float64 (theta3 * phi3 underflows)")
    return RULE_OF_THUMB_DEG2 / prod


def directivity_uniform_beam(theta_rad, phi_rad) -> float:
    """D = 4 pi / Omega for a top-hat beam: power uniform inside the angular rectangle of azimuth extent theta
    (0 < theta <= 2 pi) and elevation extent phi (0 < phi <= pi), centred on the horizon, zero outside.
    Omega = theta * 2 sin(phi / 2) [sr] exactly; theta = 2 pi, phi = pi is the whole sphere (D = 1).
    DERIVED idealization; only its peak value is used (no pattern is evaluated)."""
    th = tx._real_scalar(theta_rad, "theta_rad")
    ph = tx._real_scalar(phi_rad, "phi_rad")
    if not (0.0 < th <= 2.0 * math.pi and 0.0 < ph <= math.pi):
        raise ValueError("beam extents must satisfy 0 < theta <= 2 pi (azimuth) and 0 < phi <= pi (elevation) [rad]")
    omega = th * 2.0 * math.sin(0.5 * ph)
    if omega == 0.0 or not math.isfinite(FOUR_PI / omega):
        raise ValueError("beam extents too small for float64 (the solid angle underflows)")
    return FOUR_PI / omega


@dataclass(frozen=True)
class AntennaConfig:
    """Ideal gain-only transmit antenna. directivity_dbi: D in dBi (>= 0; 0 = isotropic). efficiency: radiation
    efficiency eta in (0, 1]. EXAMPLE values only; the default is the lossless isotropic radiator.
    dBi = decibels relative to the isotropic radiator (Richards writes dB for antenna gains)."""
    directivity_dbi: float = 0.0
    efficiency: float = 1.0

    def __post_init__(self):
        for name in ("directivity_dbi", "efficiency"):
            object.__setattr__(self, name, tx._real_scalar(getattr(self, name), name))
        if self.directivity_dbi < 0.0:
            raise ValueError(f"directivity must be >= 0 dBi (D >= 1: a maximum is >= the mean); got {self.directivity_dbi}")
        try:
            tx.db_to_power_ratio(self.directivity_dbi)
        except OverflowError:
            raise ValueError(f"directivity {self.directivity_dbi} dBi overflows float64") from None
        if not 0.0 < self.efficiency <= 1.0:
            raise ValueError(f"radiation efficiency must be in (0, 1]; got {self.efficiency}")

    @classmethod
    def from_gain(cls, gain_dbi, efficiency=1.0) -> "AntennaConfig":
        """Configuration with a given power gain G_t [dBi] (e.g. from the rule of thumb) and an ASSUMED radiation
        efficiency: D [dBi] = G_t [dBi] - 10 log10(eta). Refused if that gives D < 1."""
        g = tx._real_scalar(gain_dbi, "gain_dbi")
        eta = tx._real_scalar(efficiency, "efficiency")
        if not 0.0 < eta <= 1.0:
            raise ValueError(f"radiation efficiency must be in (0, 1]; got {eta}")
        d_dbi = g - 10.0 * math.log10(eta)
        if d_dbi < 0.0:
            raise ValueError(f"gain {g} dBi with efficiency {eta} would need a directivity of {d_dbi:.6g} dBi < 0 dBi "
                             "(D < 1); a rounded dB value of a D = 1 antenna can trigger this")
        return cls(directivity_dbi=d_dbi, efficiency=eta)

    @property
    def directivity(self) -> float:
        """D (linear) = 10**(D_dBi / 10)."""
        return tx.db_to_power_ratio(self.directivity_dbi)

    @property
    def gain(self) -> float:
        """G_t = eta D (linear)."""
        return self.efficiency * self.directivity

    @property
    def gain_dbi(self) -> float:
        """G_t [dBi] = D [dBi] + 10 log10(eta)."""
        return self.directivity_dbi + 10.0 * math.log10(self.efficiency)


class TransmitAntenna:
    """TX -> ideal gain-only antenna. The only power input is tx.P_t, the power at the antenna terminals
    (ASSUMPTION: matched terminals, so the TX output power is the power accepted by the antenna). The transmitter
    is read live: changing it changes the antenna's powers."""

    def __init__(self, transmitter: tx.Transmitter, cfg: AntennaConfig | None = None):
        if not isinstance(transmitter, tx.Transmitter):
            raise TypeError("transmitter must be a fmcwsim.transmitter.Transmitter (its P_t feeds the antenna)")
        if cfg is not None and not isinstance(cfg, AntennaConfig):
            raise TypeError("cfg must be an AntennaConfig (a TxConfig is the amplifier's configuration, not the antenna's)")
        self.transmitter = transmitter
        self.cfg = AntennaConfig() if cfg is None else cfg

    @property
    def P_t(self) -> float:
        """Carrier power at the antenna terminals [W] (= TX output, matched terminals; already includes G_PA)."""
        return self.transmitter.P_t

    @property
    def P_rad(self) -> float:
        """Total radiated power eta P_t [W] (independent of the directivity)."""
        return self.cfg.efficiency * self.P_t

    @property
    def P_loss(self) -> float:
        """Power dissipated in the antenna (1 - eta) P_t [W]."""
        return (1.0 - self.cfg.efficiency) * self.P_t

    @property
    def eirp(self) -> float:
        """EIRP = G_t P_t [W]."""
        return self.cfg.gain * self.P_t

    @property
    def eirp_dbm(self) -> float:
        return tx.watts_to_dbm(self.eirp)

    @property
    def U_max(self) -> float:
        """Peak radiation intensity EIRP / (4 pi) [W/sr]."""
        return self.eirp / FOUR_PI

    # ---- waveform: unchanged by an ideal gain-only antenna ----
    @property
    def t_lim(self) -> float:
        return self.transmitter.t_lim

    def inst_frequency(self, t):
        return self.transmitter.inst_frequency(t)

    def phase(self, t, **kw):
        return self.transmitter.phase(t, **kw)
