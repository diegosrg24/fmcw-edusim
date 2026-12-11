"""A1b -- fix pass round 4 of fmcwsim/lab_text_b.py (ped-fc-F15 residual and the two texts the previous round did not check).

1. The effect text of the aperture size controls (rx.pattern_width_m / rx.pattern_diameter_m) claimed that a wider aperture attenuates an off-boresight target MORE. For the uniform
   aperture F = sinc^2(w sin(theta) / lambda) this is true only INSIDE the main lobe (sin(theta) < lambda / w); beyond the first null the sidelobes oscillate and a wider aperture can
   be the LESS attenuating one at a given angle. The texts are pinned against direct engine calls (antenna_pattern) AND the closed form (math, not the engine) on two cases.
2. The '0.30 rad' of the I/Q texts is beta = 4 pi x_r / lambda for the default 3 mm oscillation at 2.4 GHz (closed form).
3. The two plots that share the I and Q arrays (s6.mixer_out, s6.iq_traces) say so in their text (the PLOT_IDS_6 merge is a coordinator decision, recorded in DECISIONS_PENDING).
SYNTHETIC."""
import dataclasses
import math

import pytest

from fmcwsim import antenna_pattern as AP
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB

C0 = 299792458.0
LAM = C0 / 2.4e9


def _flat(obj):
    if isinstance(obj, str):
        yield obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _flat(getattr(obj, f.name))
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _flat(x)


def _sinc2(x):
    """Closed form of the uniform-aperture factor, NOT the engine: (sin(pi x) / (pi x))^2."""
    return (math.sin(math.pi * x) / (math.pi * x)) ** 2


def _f_rect(w_over_lam, theta_deg):
    th = math.radians(theta_deg)
    pat = AP.RectangularAperturePattern(w_over_lam * LAM, 1.0 * LAM * 3.0, LAM)
    u = (math.cos(th), math.sin(th), 0.0)                                                          # azimuth direction in the antenna frame (y_A)
    return pat.power_pattern(u), _sinc2(w_over_lam * math.sin(th))


def test_inside_the_main_lobe_a_wider_aperture_attenuates_more_and_beyond_the_null_it_does_not_always():
    # inside the main lobe of both apertures: theta = 10 deg, w = 1.5 and 2.5 lambda (first nulls at 41.8 and 23.6 deg)
    (f_a, c_a), (f_b, c_b) = _f_rect(1.5, 10.0), _f_rect(2.5, 10.0)
    assert f_a == pytest.approx(c_a, rel=1e-9, abs=1e-12) and f_b == pytest.approx(c_b, rel=1e-9, abs=1e-12)   # engine = closed form (EMPIRICAL 1e-9: rounding of sinc)
    assert f_b < f_a                                                                              # the wider aperture attenuates more inside the main lobe
    # beyond the first null of the wider one: theta = 40 deg, w = 2.9 and 3.5 lambda: the WIDER aperture is the LESS attenuating
    (g_a, d_a), (g_b, d_b) = _f_rect(2.9, 40.0), _f_rect(3.5, 40.0)
    assert g_a == pytest.approx(d_a, rel=1e-9, abs=1e-12) and g_b == pytest.approx(d_b, rel=1e-9, abs=1e-12)
    assert g_b > g_a                                                                              # the counter-example to 'a wider aperture attenuates more at any angle'


def test_the_rx_aperture_texts_state_the_main_lobe_condition():
    eff = {e.path: e.effect for e in TB.control_effects("B5")}
    w = eff["rx.pattern_width_m"]
    assert "main lobe" in w and "first null" in w and "NOT always" in w and r"\sin\theta<\lambda/w" in w
    d = eff["rx.pattern_diameter_m"]
    assert "main lobe" in d and "first null" in d and "sidelobes oscillate" in d
    assert "attenuated more" not in eff["rx.pattern_height_m"]                                     # the height text defers to the width text (same role) and states no stronger claim


def test_the_oscillation_phase_swing_of_the_text_is_4_pi_xr_over_lambda_of_the_default_scene():
    st = L.default_state()
    tr = st.targets.targets[0]
    assert tr.motion == "oscillating" and tr.osc_amplitude_m == pytest.approx(3.0e-3, abs=0.0)    # the default scene: 3 mm
    beta = 4.0 * math.pi * tr.osc_amplitude_m / LAM
    assert beta == pytest.approx(0.30, abs=0.005) and 2.0 * beta == pytest.approx(0.60, abs=0.01)  # 0.3018 rad: printed '0.30'; peak-to-peak 0.60 rad
    txt = " ".join(_flat([p for p in TB.SCOPE_TEXTS["B6"].plots if p.plot_id in ("s6.iq_overlay", "s6.iq_plane")]))
    assert "0.30 rad" in txt and "0.60 rad" in txt


def test_the_two_plots_that_share_the_iq_arrays_say_so():
    plots = {p.plot_id: " ".join(_flat(p)) for p in TB.SCOPE_TEXTS["B6"].plots}
    assert "ARE the I and Q branches" in plots["s6.iq_traces"] and "not in the data" in plots["s6.iq_traces"]
    assert "I and Q" in plots["s6.mixer_out"]
    assert TB.PLOT_IDS_6.count("s6.mixer_out") == 1 and TB.PLOT_IDS_6.count("s6.iq_traces") == 1 and len(TB.PLOT_IDS_6) == 6   # the plot list is unchanged (coordinator decision)
