"""Stage 2 — Transmitter (NB-B1). Increment 2.4: the integrated transmit chain. SYNTHETIC.

    generator (Stage 1)  ->  ideal TX amplifier (2.1)  ->  [complex envelope (2.2)]  ->  ideal gain-only antenna (2.3)
       A_in, phi_gen           g, theta, R_load               reference f_c                    D, eta
       P_in = A_in^2/(2R)      P_t = G_PA P_in                 s_hat = A_out exp(j psi)         P_rad = eta P_t
                               phi = phi_gen + theta           (a representation, not a block)  EIRP = eta D P_t

This module adds NO physics and no arithmetic of its own: TransmitChain composes a `Transmitter` and a
`TransmitAntenna` and forwards to them, so every quantity is the one the validated blocks return (prediction C8 of
docs/reviews/2.4_chain_validation.md). The only addition is `budget()`, a labelled record of the powers.

Assumptions (those of the blocks): one matched reference impedance R_load at the TX input, the TX output and the
antenna terminals; frequency-independent gain, insertion phase, directivity and efficiency; no delay; boresight
only. Not modelled: anything after the antenna (propagation, target, receiver, mixer, IF, ADC: Stages 3-7).

Nomenclature: G_PA = electronic transmitter (amplifier) power gain; G_t = transmit-antenna gain (= eta D).

Consistency and its limits (final verification of 2.4, findings Y1-Y6):
  * `chain.transmitter` and `chain.antenna` are read-only, and every chain method first checks that the antenna
    is still bound to the chain's transmitter (RuntimeError otherwise).
  * The objects INSIDE are not frozen: `chain.transmitter.A_in`, `.cfg`, `.waveform` and `chain.antenna.cfg` can be
    reassigned after construction. The chain then follows the new values (the blocks are read live) and stays
    internally consistent, but such changes bypass the construction-time checks below. Build a new chain instead.
  * `PowerBudget` is an immutable SNAPSHOT: all twelve fields are taken from one state of the chain, and a budget
    taken earlier does not follow later changes.
  * Construction refuses (ValueError) configurations that float64 cannot represent accurately: a gain or a power
    that overflows, is zero or is subnormal (below 2.2e-308), including the block-level quantities
    `cfg.power_gain`, `p_inst_max` and `U_max`. The gains must be representable whatever A_in is (so also for
    A_in = 0). This is conservative: a representable result is refused when an intermediate quantity is not.
    The accepted range of G_PA depends on A_in, R_load, D and eta and is not symmetric (for 1 V, 50 ohm and an
    isotropic lossless antenna: -3045.5 dB ... +3082.5 dB, verifier's measurement). The blocks used alone do not
    make these checks: e.g. `chain.antenna.eirp_dbm` (increment 2.3, unchanged) still returns +inf for an EIRP above
    1.8e305 W; use `chain.budget().dbm('eirp')` (Z2).
  * The binding check runs in the chain's methods (budget, phase, inst_frequency, signal, complex_envelope,
    envelope_frequency). The properties `waveform` and `t_lim` do not check, and a block reached directly
    (`chain.antenna.P_t` after a re-binding) answers for whatever it is bound to. `object.__setattr__` on a
    frozen configuration shared by several objects changes all of them and is outside every check (Z11).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass

from . import antenna as an
from . import transmitter as tx
from . import waveform as wf


@dataclass(frozen=True)
class PowerBudget:
    """Powers along the transmit chain. Linear powers in W; gains as given in the configurations.
    P_in: generator power into R_load; P_t: carrier power at the antenna terminals (= G_PA P_in);
    P_rad: total radiated power (= eta P_t); P_loss: dissipated in the antenna; eirp: eta D P_t (the power of an
    equivalent isotropic radiator, not a power that flows)."""
    R_load: float            # ohm
    A_in: float              # V (peak)
    A_out: float             # V (peak)
    P_in: float              # W
    gain_pa_db: float        # dB   (amplifier power gain G_PA)
    P_t: float               # W
    efficiency: float        # -    (radiation efficiency eta)
    directivity_dbi: float   # dBi  (D)
    gain_t_dbi: float        # dBi  (transmit-antenna gain G_t = eta D)
    P_rad: float             # W
    P_loss: float            # W
    eirp: float              # W

    def dbm(self, name: str) -> float:
        """A power of the budget in dBm: name in {'P_in', 'P_t', 'P_rad', 'P_loss', 'eirp'} (undefined for 0 W)."""
        if name not in ("P_in", "P_t", "P_rad", "P_loss", "eirp"):
            raise ValueError("name must be one of 'P_in', 'P_t', 'P_rad', 'P_loss', 'eirp'")
        value = getattr(self, name)
        if not value > 0.0:
            raise ValueError(f"{name} = {value} W has no dBm value (e.g. P_loss of a lossless antenna, or A_in = 0)")
        return 10.0 * math.log10(value) + 30.0     # not log10(value / 1e-3): that overflows above 1.8e305 W (Y2)


class TransmitChain:
    """Generator -> TX amplifier -> antenna, for any Stage 1 Waveform (sawtooth, triangle, CW, SFCW)."""

    def __init__(self, waveform: wf.Waveform, tx_cfg: tx.TxConfig | None = None,
                 antenna_cfg: an.AntennaConfig | None = None, A_in: float = 1.0):
        if tx_cfg is not None and not isinstance(tx_cfg, tx.TxConfig):
            raise TypeError("tx_cfg must be a TxConfig (the amplifier's configuration)")
        self._transmitter = tx.Transmitter(waveform, tx_cfg, A_in=A_in)
        self._antenna = an.TransmitAntenna(self._transmitter, antenna_cfg)
        # Review 2.4 G-4 and final verification Y3, Y4: a finite gain in dB can still overflow or underflow
        # float64. The chain refuses at construction every configuration whose gains or powers are not finite,
        # nonzero and normal (>= sys.float_info.min), instead of failing or returning inf / NaN / 0 / an inaccurate
        # subnormal later. The blocks themselves are unchanged (their documented domain says "finite").
        T, a = self._transmitter, self._antenna
        tiny = sys.float_info.min
        try:
            b = self.budget()
            gains = (T.cfg.amplitude_gain, T.cfg.power_gain, a.cfg.directivity, a.cfg.gain)
            powers = (b.A_out, b.P_in, b.P_t, b.P_rad, b.eirp, T.p_inst_max, a.U_max,
                      b.A_in * b.A_in, b.A_out * b.A_out)      # the squares: Z3 (a subnormal A^2 over a tiny
            #                                                    R_load gives a normal but inaccurate power)
        except OverflowError:
            raise ValueError("the configured gains overflow float64") from None
        if not all(math.isfinite(v) and v >= tiny for v in gains):
            raise ValueError("a configured gain is not representable in float64 (non-finite, zero or subnormal)")
        if not all(math.isfinite(v) for v in powers + (b.P_loss,)):
            raise ValueError("the configured gains give non-finite powers in float64")
        if b.A_in > 0.0:
            if not all(v >= tiny for v in powers):
                raise ValueError("the configured gains or amplitude underflow a power below the float64 normal range")
            if b.efficiency < 1.0 and not b.P_loss >= tiny:
                raise ValueError("the antenna loss underflows below the float64 normal range")

    def _check_bound(self):
        # Final verification Y1: the antenna object allows its transmitter to be reassigned; a chain whose
        # antenna points to another transmitter would report P_t that is not G_PA P_in.
        if self._antenna.transmitter is not self._transmitter:
            raise RuntimeError("the chain's antenna is no longer bound to the chain's transmitter; build a new chain")

    # The two blocks are read-only attributes of the chain (review 2.4 G-3: replacing one of them would leave the
    # other bound to the old transmitter and give an inconsistent budget). Their own attributes are not frozen.
    transmitter = property(lambda self: self._transmitter)
    antenna = property(lambda self: self._antenna)
    waveform = property(lambda self: self.transmitter.waveform)
    t_lim = property(lambda self: self.transmitter.t_lim)

    # ---- waveform quantities (forwarded) ----
    def inst_frequency(self, t):
        """Instantaneous frequency of the transmitted waveform [Hz] (the generator's, unchanged)."""
        self._check_bound()
        return self.antenna.inst_frequency(t)

    def phase(self, t, **kw):
        """phi_gen(t) + theta [rad] (the amplifier's constant insertion phase; the antenna adds none)."""
        self._check_bound()
        return self.antenna.phase(t, **kw)

    def signal(self, t, fs: float | None = None, strict: bool = True, **kw):
        """Real RF voltage at the antenna terminals, g A_in cos(phi_gen + theta) [V]."""
        self._check_bound()
        return self.transmitter.signal(t, fs=fs, strict=strict, **kw)

    def complex_envelope(self, t, f_c, fs: float | None = None, strict: bool = True, **kw):
        """Complex envelope of that voltage about the reference f_c [V] (increment 2.2)."""
        self._check_bound()
        return self.transmitter.complex_envelope(t, f_c, fs=fs, strict=strict, **kw)

    def envelope_frequency(self, t, f_c):
        self._check_bound()
        return self.transmitter.envelope_frequency(t, f_c)

    # ---- powers ----
    def budget(self) -> PowerBudget:
        self._check_bound()
        T, a = self.transmitter, self.antenna
        return PowerBudget(R_load=T.cfg.R_load, A_in=T.A_in, A_out=T.A_out, P_in=T.P_in, gain_pa_db=T.cfg.gain_db,
                           P_t=a.P_t, efficiency=a.cfg.efficiency, directivity_dbi=a.cfg.directivity_dbi,
                           gain_t_dbi=a.cfg.gain_dbi, P_rad=a.P_rad, P_loss=a.P_loss, eirp=a.eirp)
