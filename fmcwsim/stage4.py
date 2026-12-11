"""Stage 4 — integrated receiver interface (increment 4.4): Generator -> TX -> Propagation/targets -> RX. SYNTHETIC.

Record (contracts, composition, predictions, tests): docs/reviews/4.4_stage4_integration_validation.md.

One entry point, `simulate(config, t)`. It only COMPOSES the reviewed blocks, unchanged, and contains no scientific
algorithm of its own:
    r3 = stage3.simulate(config.stage3, t)                       aperture-plane wave (Stage 3)
    p  = receiver.port_quantities(r3, config.antenna, ...)        receive antenna and port powers/phasors (4.1)
    c  = rx_chain.receive_chain(p, config.chain)                  port voltage and ideal linear chain (4.2)
    n  = rx_noise.rf_snr(c, config.noise)                         noise budget and RF SNR (4.3), if a NoiseConfig
The result keeps the four block results (`stage3`, `port`, `chain_result`, `noise_result`) and exposes their
principal fields under one object WITHOUT recomputing them. The only new arithmetic is numerical metadata: the dB
interval of the coherent SNR from the 4.3 absolute bound.

WHAT IT IS NOT. Every phasor is a TX-referenced complex amplitude (relative to phi_TX(t)); nothing here is an IF or beat
signal, a mixer output, a filtered or sampled signal, a spectrum, a detection or a measurement. SNR_RF is the RF SNR
at the antenna port in the RF noise bandwidth B_n (matched source), NOT a post-mixer, post-filter or post-processing
SNR. Noise quantities are EXPECTED values; no noise realization is generated. No receiver delay (deferred, record 4.2
section 3.4.5).

MISMATCH (record 4.4 section 2.1). For q_m != 1 the matched-source noise-figure model does not define the noise of the
source: every SNR and the system noise temperature, noise powers and noise-voltage statistics among the TOP-LEVEL
fields of this result are NaN. The matched-source budget stays available, labelled, as `matched_source_noise_budget`
and (the same object) as `noise_result.budget` inside the 4.3 block result, where `matched_source_assumed` and the
NoiseResult docstring label it; dividing a signal power by it is NOT a valid SNR (review 4.4 R4.4-02).

VALIDITY. Numerical error bounds (numerical error with respect to the selected models) are kept apart from the
physical-domain indicators. out_of_domain_any = False is not a validity certificate: see domain_evaluated and
domain_defined_all. Near a coherent null the SNR has an absolute bound only; the dB interval then has a lower end of
-inf (no useful relative precision).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import provenance as pv
from . import receiver as rx
from . import rx_chain as rc
from . import rx_noise as rn
from . import stage3 as s3

MATCHED_SOURCE_NOTE = ("matched-source assumption (q_m = 1, noise figure defined with a matched source at T0); for "
                       "q_m != 1 dividing a signal power by these noise values is NOT a valid SNR (noise parameters "
                       "of the receiver are not modelled; record 4.4 section 2.1)")
VALIDITY_NOTE = ("out_of_domain_any / snr_out_of_domain = False means only that no EVALUATED indicator failed: it is "
                 "not a validity certificate (indicators may be unevaluated, see domain_evaluated; undefined instants "
                 "also give False, see domain_defined_all). Numerical error bounds concern the selected models only, "
                 "never model error; antenna characteristics are modelling choices, not verified hardware")
RECEIVER_DELAY = ("NOT MODELLED: receiver delay deferred (record 4.2 section 3.4.5; the shortcut exp(-j 2 pi f_echo "
                  "tau_rx) is incorrect); needs a separately approved design")

UNITS = {
    "t_s": "s",
    "echo_frequency_hz": "Hz (per target)", "incident_power_density_w_m2": "W/m^2 (per target, aperture plane)",
    "effective_aperture_m2": "m^2 (per target, matched co-polarized A_e0 at f_echo)",
    "available_power_w": "W (per target, antenna port)", "delivered_power_w": "W (per target, into R_ref)",
    "coherent_available_power_w": "W (|b_av|^2 / 2)", "coherent_delivered_power_w": "W (|b_del|^2 / 2)",
    "port_voltage_phasor_v": "V (complex peak, across R_ref, relative to phi_TX(t))",
    "output_voltage_phasor_v": "V (complex peak, across R_M, relative to phi_TX(t))",
    "output_power_w": "W (receiver output)", "output_voltage_error_bound_v": "V (absolute, numerical)",
    "reference_impedance_ohm": "ohm", "output_impedance_ohm": "ohm", "total_gain": "1 (power ratio)",
    "total_gain_db": "dB (power)", "total_insertion_phase_rad": "rad (phase lag)",
    "noise_bandwidth_hz": "Hz (one-sided RF equivalent noise bandwidth; not the IF filter)",
    "receiver_noise_temperature_k": "K (input-referred, matched source)", "noise_figure_db": "dB (matched source at T0)",
    "system_noise_temperature_k": "K (antenna port)", "input_noise_power_w": "W (in B_n, referred to the antenna port)",
    "output_noise_power_w": "W (in B_n, receiver output)",
    "output_noise_envelope_mean_square_v2": "V^2 (E|n_v|^2 = 2 R_M N_out, expected value)",
    "output_noise_quadrature_variance_v2": "V^2 (R_M N_out per quadrature, expected value)",
    "snr_rf_coherent": "1", "snr_rf_coherent_db": "dB", "snr_rf_coherent_error_bound": "1 (absolute, numerical)",
    "snr_rf_coherent_db_interval": "dB ([lower, upper] from the absolute bound; lower -inf if SNR - e <= 0)",
    "snr_rf_target_db": "dB (per target)", "snr_rf_incoherent_sum": "1",
    "signal_outside_band": "bool (per target)", "snr_out_of_domain": "bool", "uncertain": "bool",
    "domain_defined_all": "bool", "out_of_domain_any": "bool",
}
CONVENTIONS = {
    "composition": "stage3.simulate -> receiver.port_quantities -> rx_chain.receive_chain -> rx_noise.rf_snr; no recomputation",
    "phasors": "TX-referenced complex PEAK amplitudes, P = |x|^2 / (2 R); NOT IF, beat or mixer signals",
    "snr": ("SNR_RF = P_av / (k T_sys B_n) at the antenna port, matched source, available powers; equals P_out / N_out "
            "for q_m = 1; NOT post-mixer, post-filter or post-processing SNR, NOT detection performance"),
    "noise": "expected values only (E|n_v|^2 = 2 R_M N_out); no noise realization exists in Stage 4",
    "mismatch": MATCHED_SOURCE_NOTE,
    "validity": VALIDITY_NOTE,
    "band": ("instant-wise band containment (necessary); covering a whole sweep needs the sweep inside the passband, "
             "[f_min, f_max] within [f_c - B_n/2, f_c + B_n/2] (B_n >= the frequency excursion is necessary, not sufficient)"),
    "receiver_delay": RECEIVER_DELAY,
}
REFERENCE_PLANES = {
    "aperture_plane": "Stage 3: incident power density Q_i [W/m^2], wave phasor z [W^0.5/m], lags L_i [rad]",
    "antenna_port": ("4.1/4.2/4.3: A_e0 [m^2], P_av, P_del [W], power-wave phasors [W^0.5], port voltage across R_ref "
                     "[V]; T_a, T_sys, N_in and SNR_RF are referred to this plane"),
    "receiver_output": "4.2/4.3: output voltage across R_M [V], P_out [W], N_out [W], E|n_v|^2 [V^2]",
}


@dataclass(frozen=True)
class Stage4Config:
    """Integrated Stage 1-4 configuration. stage3: Stage3Config; antenna: receiver.ReceiveAntennaConfig; chain:
    rx_chain.ReceiverChainConfig (default R_ref = 50 ohm, no stages); noise: rx_noise.NoiseConfig or None (no noise
    block); tx_aperture_size_m / tx_aperture_size_source: declared largest TX aperture dimension for the 4.1 far-field
    indicator (None = not evaluated). There is no receiver-delay parameter."""
    stage3: s3.Stage3Config
    antenna: rx.ReceiveAntennaConfig
    chain: rc.ReceiverChainConfig = field(default_factory=rc.ReceiverChainConfig)
    noise: rn.NoiseConfig | None = None
    tx_aperture_size_m: float | None = None
    tx_aperture_size_source: str = "ASSUMED"

    def __post_init__(self):
        if not isinstance(self.stage3, s3.Stage3Config):
            raise TypeError("stage3 must be a stage3.Stage3Config")
        if not isinstance(self.antenna, rx.ReceiveAntennaConfig):
            raise TypeError("antenna must be a receiver.ReceiveAntennaConfig")
        if not isinstance(self.chain, rc.ReceiverChainConfig):
            raise TypeError("chain must be a rx_chain.ReceiverChainConfig")
        if self.noise is not None and not isinstance(self.noise, rn.NoiseConfig):
            raise TypeError("noise must be a rx_noise.NoiseConfig or None")


@dataclass(frozen=True)
class Stage4Result:
    """Integrated Stage 4 result on the instants t. Block results are kept unchanged; the other fields are the same
    values as in the blocks (see the record, section 4). Noise fields are None without a NoiseConfig. SYNTHETIC."""
    config: Stage4Config
    stage3: s3.Stage3Result
    port: rx.PortResult
    chain_result: rc.ChainResult
    noise_result: rn.NoiseResult | None
    t_s: np.ndarray
    echo_frequency_hz: np.ndarray
    incident_power_density_w_m2: np.ndarray
    effective_aperture_m2: np.ndarray
    available_power_w: np.ndarray
    delivered_power_w: np.ndarray
    coherent_available_power_w: np.ndarray
    coherent_delivered_power_w: np.ndarray
    port_voltage_phasor_v: np.ndarray
    output_voltage_phasor_v: np.ndarray
    output_power_w: np.ndarray
    output_voltage_error_bound_v: np.ndarray
    reference_impedance_ohm: float
    output_impedance_ohm: float
    total_gain: float
    total_gain_db: float
    total_insertion_phase_rad: float
    noise_bandwidth_hz: float | None
    receiver_noise_temperature_k: float | None
    noise_figure_db: float | None
    system_noise_temperature_k: float | None
    input_noise_power_w: float | None
    output_noise_power_w: float | None
    output_noise_envelope_mean_square_v2: float | None
    output_noise_quadrature_variance_v2: float | None
    snr_rf_coherent: np.ndarray | None
    snr_rf_coherent_db: np.ndarray | None
    snr_rf_coherent_error_bound: np.ndarray | None
    snr_rf_coherent_db_interval: np.ndarray | None
    snr_rf_target_db: np.ndarray | None
    snr_rf_incoherent_sum: np.ndarray | None
    snr_defined: bool | None
    snr_undefined_reason: str | None
    matched_source_noise_budget: rn.NoiseBudget | None
    matched_source_noise_budget_note: str | None
    uncertain: np.ndarray
    domain_defined_all: np.ndarray
    out_of_domain_any: np.ndarray
    signal_outside_band: np.ndarray
    band_evaluated: bool
    snr_out_of_domain: np.ndarray
    domain_evaluated: dict
    validity_note: str = VALIDITY_NOTE
    receiver_delay: str = RECEIVER_DELAY
    units: dict = field(default_factory=lambda: dict(UNITS))
    conventions: dict = field(default_factory=lambda: dict(CONVENTIONS))
    reference_planes: dict = field(default_factory=lambda: dict(REFERENCE_PLANES))
    provenance: dict = field(default_factory=dict)
    label: str = "SYNTHETIC"
    scope: str = ("integrated receiver (aperture plane -> antenna port -> ideal linear chain -> noise budget and RF SNR); "
                  "TX-referenced complex amplitudes; NOT an IF or beat signal, NOT a mixer output, no filter, no "
                  "sampling, no noise realization, no receiver delay, NOT detection performance")


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def _db_interval(snr, e):
    """[10 log10(SNR - e) (or -inf where SNR - e <= 0), 10 log10(SNR + e)]; NaN where SNR or e is NaN."""
    snr, e = np.asarray(snr, dtype=float), np.asarray(e, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo_arg = snr - e
        lo = np.where(lo_arg > 0.0, 10.0 * np.log10(np.where(lo_arg > 0.0, lo_arg, 1.0)), -np.inf)
        hi = 10.0 * np.log10(snr + e)
        bad = np.isnan(snr) | np.isnan(e)
    return np.where(bad, np.nan, np.stack([lo, hi]))


def simulate(config: Stage4Config, t, *, exclude_uncertain: bool = True) -> Stage4Result:
    """Evaluate the integrated Stage 1-4 chain at the reception instants t [s] (scalar or array)."""
    if not isinstance(config, Stage4Config):
        raise TypeError("config must be a Stage4Config")
    r3 = s3.simulate(config.stage3, t, exclude_uncertain=exclude_uncertain)
    p = rx.port_quantities(r3, config.antenna, tx_aperture_size_m=config.tx_aperture_size_m,
                           tx_aperture_size_source=config.tx_aperture_size_source)
    c = rx_chain_result = rc.receive_chain(p, config.chain)
    n = rn.rf_snr(c, config.noise) if config.noise is not None else None

    noise = dict.fromkeys(("noise_bandwidth_hz", "receiver_noise_temperature_k", "noise_figure_db",
                           "system_noise_temperature_k", "input_noise_power_w", "output_noise_power_w",
                           "output_noise_envelope_mean_square_v2", "output_noise_quadrature_variance_v2",
                           "snr_rf_coherent", "snr_rf_coherent_db", "snr_rf_coherent_error_bound",
                           "snr_rf_coherent_db_interval", "snr_rf_target_db", "snr_rf_incoherent_sum", "snr_defined",
                           "snr_undefined_reason", "matched_source_noise_budget", "matched_source_noise_budget_note"))
    if n is not None:
        b = n.budget
        m = n.matched_source
        nan = math.nan
        noise.update(
            noise_bandwidth_hz=b.noise_bandwidth_hz, receiver_noise_temperature_k=b.receiver_noise_temperature_k,
            noise_figure_db=b.noise_figure_db,
            system_noise_temperature_k=b.system_noise_temperature_k if m else nan,
            input_noise_power_w=n.input_noise_power_w, output_noise_power_w=n.output_noise_power_w,
            output_noise_envelope_mean_square_v2=b.output_envelope_mean_square_v2 if m else nan,
            output_noise_quadrature_variance_v2=b.output_quadrature_variance_v2 if m else nan,
            snr_rf_coherent=n.snr_rf_coherent, snr_rf_coherent_db=n.snr_rf_coherent_db,
            snr_rf_coherent_error_bound=n.snr_rf_coherent_error_bound,
            snr_rf_coherent_db_interval=_ro(_db_interval(n.snr_rf_coherent, n.snr_rf_coherent_error_bound)),
            snr_rf_target_db=n.snr_rf_target_db, snr_rf_incoherent_sum=n.snr_rf_incoherent_sum,
            snr_defined=n.snr_defined, snr_undefined_reason=n.snr_undefined_reason,
            matched_source_noise_budget=b, matched_source_noise_budget_note=MATCHED_SOURCE_NOTE)
        outside, band, snr_ood, de = n.signal_outside_band, n.band_evaluated, n.snr_out_of_domain, dict(n.domain_evaluated)
    else:
        outside = _ro(np.zeros(np.shape(p.echo_frequency_hz), dtype=bool))
        band, snr_ood = False, c.out_of_domain_any
        de = dict(c.domain_evaluated)
        de["noise_band"] = False

    return Stage4Result(
        config=config, stage3=r3, port=p, chain_result=rx_chain_result, noise_result=n, t_s=c.t_s,
        echo_frequency_hz=p.echo_frequency_hz, incident_power_density_w_m2=p.incident_power_density_w_m2,
        effective_aperture_m2=p.effective_aperture_m2, available_power_w=p.available_power_w,
        delivered_power_w=p.delivered_power_w, coherent_available_power_w=p.coherent_available_power_w,
        coherent_delivered_power_w=p.coherent_delivered_power_w, port_voltage_phasor_v=c.port_voltage_phasor_v,
        output_voltage_phasor_v=c.output_voltage_phasor_v, output_power_w=c.output_power_w,
        output_voltage_error_bound_v=c.output_voltage_error_bound_v, reference_impedance_ohm=c.reference_impedance_ohm,
        output_impedance_ohm=c.output_impedance_ohm, total_gain=c.total_gain, total_gain_db=c.total_gain_db,
        total_insertion_phase_rad=c.total_insertion_phase_rad, uncertain=c.uncertain,
        domain_defined_all=c.domain_defined_all, out_of_domain_any=c.out_of_domain_any, signal_outside_band=outside,
        band_evaluated=band, snr_out_of_domain=snr_ood, domain_evaluated=de, provenance=pv.describe(), **noise)
