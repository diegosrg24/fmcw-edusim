"""PB6d -- shared helpers: (1) the CLOSED-FORM amplitude oracle of the declared amplitude model, (2) a slicing proxy so that the
60-digit PB2 oracle can be evaluated on a subset of the instants of an RF-rate window, (3) the lab-class window fixtures.
SYNTHETIC; every laboratory value is an EXAMPLE (2.1475 GHz / 505 MHz / 20 ms is the lab-LIKE sweep; 0.2 Hz is the researcher's oscillation).

Independence. Nothing here calls `ext_mixer`, `receiver`, `rx_chain`, `radar_equation`, `moving_target` or `motion_*` code to build a
reference: every constant of the amplitude model is re-derived from the CONFIGURATION numbers (Stage 2 power convention P_t =
(g A_in)^2 / (2 R_load), EIRP = eta D P_t, sigma = |Gamma|^2 sigma_ref, Q_b = sigma EIRP / (4 pi R^2)^2, A_e0 = lambda^2 G_r / (4 pi),
P_port = q_m q_p A_e0 Q_b, chain power gain, V_peak = sqrt(2 R_M P_out)); the kinematic inputs (range of reflection, echo frequency) come
from the 60-digit PB2 oracle (retarded-time Newton in mpmath), itself independent of the code under test.
"""
import math
from types import SimpleNamespace

import numpy as np

import test_ext_b2_common as K
import test_ext_b2_oracle_lib as O
import test_ext_e5_common as C

EPS = C.EPS
FOUR_PI = 4.0 * math.pi
TWO_PI = 2.0 * math.pi
FS_RF = 12.0e9                                      # RF-rate sampling of the lab-class windows: 2 (f_max + f_hi) = 10.61 GHz, so fs / 2 = 6 GHz > 5.305 GHz


# ------------------------------------------------------------------------------------------------ amplitude oracle
class AmpOracle:
    """Closed form of the DECLARED amplitude model (Stage 3.2 radar equation at the range of reflection x Stage 4 receive-antenna law x
    Stage 4.2 ideal chain):

        a_i(t)  = sqrt(2 Q_b,i),  Q_b,i = sigma_i EIRP / (4 pi R_r,i^2)^2                  [W^0.5/m]   (a ~ R_r^-2)
        V_i(t)  = sqrt(2 R_M G_chain q_m q_p A_e0(f_e,i) sigma_i EIRP) / (4 pi R_r,i^2)    [V peak]
        A_e0(f) = (c / f)^2 G_r / (4 pi)  ('constant_gain': V ~ f_e^-1)  or  (c / f_ref)^2 G_r / (4 pi)  ('constant_aperture': V ~ f_e^0)

    i.e. V_i = C f_e,i^-p R_r,i^-2 with p = 1 / 0, f_e,i = kappa_i f_TX(t_tx,i) the echo frequency (Doppler included) and R_r,i = R(t_r,i) the
    range of reflection (c (t - t_r) = R(t_r)). Everything is evaluated from configuration numbers at the antenna-port instants u = t - tau_rx
    (`Oracle.phases`: arrays `R_r`, `f_echo`)."""

    def __init__(self, cfg):
        sc = cfg.scene
        txc = sc.tx_config
        g_db, r_load = (0.0, 50.0) if txc is None else (float(txc.gain_db), float(txc.R_load))
        a_out = 10.0 ** (g_db / 20.0) * float(sc.A_in)
        p_t = a_out * a_out / (2.0 * r_load)
        ant = sc.antenna_config
        g_t = 1.0 if ant is None else float(ant.efficiency) * 10.0 ** (float(ant.directivity_dbi) / 10.0)
        self.eirp = g_t * p_t
        self.c = float(sc.c)
        self.sigma = np.array([abs(complex(s.reflection)) ** 2 * float(s.rcs_ref_m2) for s in sc.targets])
        A = cfg.antenna
        self.law, self.G_r, self.f_ref = A.law, float(A.gain), float(A.f_ref_hz)
        self.q_m, self.q_p = float(A.mismatch), float(A.polarization)
        ch = cfg.chain
        if ch is None:
            self.G_chain, self.R_M = 1.0, 50.0
        else:
            self.G_chain = float(np.prod([s.gain for s in ch.stages])) if ch.stages else 1.0
            r = float(ch.reference_impedance_ohm)
            for s in ch.stages:
                r = r if s.r_out_ohm is None else float(s.r_out_ohm)
            self.R_M = r
        self.p = 1 if self.law == "constant_gain" else 0

    def a_wave(self, R_r):
        """a (W^0.5/m), shape (N, n) from the range of reflection R_r (N, n)."""
        return np.sqrt(2.0 * self.sigma[:, None] * self.eirp) / (FOUR_PI * R_r ** 2)

    def aperture(self, f_e):
        lam = self.c / (f_e if self.law == "constant_gain" else self.f_ref)
        return lam * lam * self.G_r / FOUR_PI

    def V(self, R_r, f_e, *, p=None, R_exp=2.0):
        """Peak voltage at the chain output per target (N, n). `p` / `R_exp` override the exponents (CONTROLS used to show the comparison discriminates)."""
        if p is None:
            Ae = self.aperture(f_e)
        else:
            lam_ref = self.c / self.f_ref
            Ae = lam_ref ** 2 * self.G_r / FOUR_PI * (self.f_ref / f_e) ** (2 * p)
        return np.sqrt(2.0 * self.R_M * self.G_chain * self.q_m * self.q_p * Ae * self.sigma[:, None] * self.eirp) / (FOUR_PI * R_r ** R_exp)


# ------------------------------------------------------------------------------------------------ subset proxy of a result
def sub_result(r, idx):
    """The attributes of an `ExtendedMixerResult` the PB2 `Oracle` reads, restricted to the instants `idx` (the E5 result of the full RF-rate
    window is computed once; the 60-digit oracle is evaluated on a subset of its instants)."""
    idx = np.asarray(idx)
    T = r.targets
    hw = (T.i_branch if r.architecture == "iq" else T).hardware_phase_error_bound_rad
    return SimpleNamespace(
        architecture=r.architecture,
        stage4=SimpleNamespace(output_impedance_ohm=r.stage4.output_impedance_ohm,
                               chain_result=SimpleNamespace(target_output_voltage_peak_v=np.asarray(r.stage4.chain_result.target_output_voltage_peak_v)[:, idx])),
        phase_lag_error_bound_rad=np.asarray(r.phase_lag_error_bound_rad)[:, idx],
        targets=SimpleNamespace(hardware_phase_error_bound_rad=np.asarray(hw)[idx],
                                i_branch=SimpleNamespace(hardware_phase_error_bound_rad=np.asarray(hw)[idx])),
        signal=SimpleNamespace(leakage_phase_error_bound_rad=np.asarray(r.signal.leakage_phase_error_bound_rad)[:, idx]))


class WindowOracle(K.Oracle):
    """PB2 `Oracle` on a subset of the instants of a window, with the per-target amplitudes V_i replaced by the CLOSED-FORM amplitude of
    `AmpOracle` (so the complete output is checked against a reference in which NOTHING is data of the code under test).

    TOLERANCES of the RF-rate components (DERIVED; see each method). The difference channel keeps the PB2 budget (`tol_difference`: E3b lag bound +
    accepted 5.3 hardware bound + rounding of the instant of the scene evaluation + 8 eps). The SUM and the RF-scale FEEDTHROUGH need the ABSOLUTE
    TX phase (2 phi_TX enters the sum, phi_TX the RF feedthrough): the accepted generator forms phi_TX(t) as a float64 number of magnitude
    |phi| ~ 2 pi f t ~ 1e10 .. 1e11 rad at lab-class instants, so its rounding is `e_phi = 8 eps (|phi_TX| + 2 pi f_hi (|t| + T_rep + tau_max))`
    (the accepted Stage 5.1 record (6.2) budget: at most eight elementary roundings of operands of magnitude <= |phi| (1 + 2 pi f_hi (T_rep + tau) /
    |phi|), plus the rounding of the instant). The sum term of a target row additionally carries the rounding of the antenna-port instant,
    u_hat = fl(t - tau_rx), through 2 phi_TX(u_hat) (not through the exactly formed Delta): its phase error is 2 x 2 pi f_TX |r| = 4 pi f_TX |r| (first order,
    exact derivative of the phase; r = (t - tau_rx) - u_hat exact rational). This is the PB2 finding F-PB2-1 on the sum term."""

    def __init__(self, cfg, r, t, idx, *, use_closed_form_amplitude=True):
        self.idx = np.asarray(idx)
        super().__init__(cfg, sub_result(r, self.idx), np.asarray(t, dtype=float)[self.idx])
        self.amp = AmpOracle(cfg)
        self.V_code = np.array(self.V, copy=True)
        if use_closed_form_amplitude:
            self.V = self.amp.V(self.ph["R_r"], self.ph["f_echo"])
        self._hw = np.asarray(r.targets.i_branch.hardware_phase_error_bound_rad if r.architecture == "iq" else r.targets.hardware_phase_error_bound_rad,
                              dtype=float)[self.idx]
        self._lb = np.asarray(r.signal.leakage_phase_error_bound_rad, dtype=float)[:, self.idx]
        w = self.orc.wave
        vmax = 0.0
        for td in self.orc.targets:
            if td.kind == "osc":
                vmax = max(vmax, TWO_PI * float(td.fm) * float(td.xr))
            elif td.kind == "cv":
                vmax = max(vmax, abs(float(td.v)))
        self.f_hi = w.f_max * (self.orc.c + vmax) / (self.orc.c - vmax)
        self.T_rep = float(w.T_rep) if math.isfinite(float(w.T_rep)) else 0.0
        fin = self.ph["tau"][np.isfinite(self.ph["tau"])]
        self.tau_max = float(fin.max()) if fin.size else 0.0

    # ---- absolute TX phase and its rounding budget
    def phi_abs(self, delay=0.0):
        """|phi_TX(t_k - delay)| (unreduced, 60 digits) for the oracle instants [rad]."""
        with O.mp.workdps(O.DPS):
            return np.array([abs(float(self.orc.wave.phase(O.mpf(float(x)) - O.mpf(delay)))) for x in self.t])

    def e_phi(self, delay=0.0):
        """(n,) DERIVED rounding budget of the float64 absolute TX phase at the instants t_k - delay."""
        return 8.0 * EPS * (self.phi_abs(delay) + TWO_PI * self.f_hi * (np.abs(self.t) + self.T_rep + self.tau_max))

    # ---- tolerances of the components (DERIVED)
    def tol_sum_lab(self, br):
        th, k = self.branches[br]
        e_u, e_t = self.e_phi(self.tau_rx), self.e_phi(0.0)
        rr = np.abs(self.instant_rounding())
        amp = k * self.rho * self.g * self.V
        tol = np.sum(amp * (self.row_phase_error() + 2.0 * e_u + 2.0 * TWO_PI * self.f_hi * rr), axis=0) + 8.0 * EPS * np.sum(amp, axis=0)
        for j, p in enumerate(self.cfg.leakage.paths):
            a = k * self.rho * self.g * p.amplitude_v
            tol = tol + a * (2.0 * e_t + self._lb[j] + 8.0 * EPS * (np.abs(self.ph["LO"]) + 8.0)) + 8.0 * EPS * a
        return tol

    def tol_feed_lab(self, br):
        tol = np.zeros(self.t.size)
        e_u, e_t = self.e_phi(self.tau_rx), self.e_phi(0.0)
        rr = np.abs(self.instant_rounding())
        for fp in self.cfg.leakage.feedthrough:
            a = fp.voltage_ratio
            if fp.source == "lo":
                tol = tol + a * self.A_lo * (e_t + self._hw + 8.0 * EPS * (np.abs(self.ph["LO"]) + 8.0))
            else:
                tol = tol + a * np.sum(self.V * (self.row_phase_error() + e_u + TWO_PI * self.f_hi * rr), axis=0) + 8.0 * EPS * a * np.sum(self.V, axis=0)
                for j, p in enumerate(self.cfg.leakage.paths):
                    tol = tol + a * p.amplitude_v * (e_t + self._lb[j] + 8.0 * EPS * 16.0)
        return tol

    def tol_total_lab(self, br):
        return self.tol_difference(br) + self.tol_sum_lab(br) + self.tol_feed_lab(br)

    def sum_component(self, br):
        """oracle sum band of one branch (targets + leakage sum terms)."""
        return np.sum(self.target_sum(br), axis=0) + np.sum(self.leak_sum(br), axis=0)
