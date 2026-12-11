"""A1b -- fix pass round 2 of fmcwsim/lab_text_b.py, finding ped-fc-F06r: the I/Q plane of the default scene is a POLYGON through the samples even on its opening window.

The numbers printed in the text are evaluated here from the lab fields and from independent direct calls (never typed twice):
* samples per beat cycle = f_s / |f_b| with f_s the record rate of the default state and |f_b| = S * 2 R / c (the closed form of the static default target, the same -S tau of the other
  text tests): 2000 / 252.67 = 7.92, printed 'about 8';
* the opening window of 40 ms (two ramp repetitions) holds 80 samples; a window of 10 beat cycles.
The derived quantity named in the text exists in the compute layer and equals the same closed form. SYNTHETIC."""
import math

import pytest

import test_lab_compute_b_common as K
from fmcwsim import lab_compute_b as B
from fmcwsim import lab_core as L
from fmcwsim import lab_text_b as TB

C0 = 299792458.0


def _plot_text(plot_id):
    """The PlotText of a B6 plot (the lab_text_b object, read, never re-typed)."""
    return next(p for p in TB.SCOPE_TEXTS["B6"].plots if p.plot_id == plot_id)

def test_the_samples_per_cycle_in_the_text_are_the_closed_form_of_the_default_scene():
    st = L.default_state()
    g = st.generator
    S = g.bandwidth_hz / g.chirp_s
    fb = S * 2.0 * st.targets.targets[0].range_m / C0                                              # |f_b| = 2 S R / c of the static default target (252.67 Hz: the '253 Hz' of the text)
    n = st.record.fs_hz / fb
    assert fb == pytest.approx(252.67, abs=0.005) and n == pytest.approx(7.915, abs=0.001) and round(n) == 8     # 'about 8 samples per cycle'
    assert 2.0 * g.chirp_s * st.record.fs_hz == pytest.approx(80.0, abs=1e-9)                       # the opening window (40 ms) holds 80 record samples


def test_the_plane_derives_the_samples_per_cycle_and_the_text_names_it():
    st = L.default_state()
    pd = B.plot_data("s6.iq_plane", st, K.run6(st))
    g = st.generator
    fb = (g.bandwidth_hz / g.chirp_s) * 2.0 * st.targets.targets[0].range_m / C0
    names = [k for k in pd.derived if k.startswith("samples_per_beat_cycle_")]
    assert len(names) == 1
    d = pd.derived[names[0]]
    assert d.value == pytest.approx(st.record.fs_hz / fb, rel=1e-6) and d.kind == "indicator" and d.unit == "1"      # EMPIRICAL rel 1e-6: the beat is the MEDIAN of the engine's truth over the ramps
    pt = _plot_text("s6.iq_plane")
    assert "samples_per_beat_cycle" in " ".join(_flat(pt.patterns)) and "samples_per_beat_cycle" in " ".join(_flat(pt.artifacts))     # named where the pattern is explained AND where the artifact is
    txt = " ".join(_flat(_plot_text("s6.iq_plane")))
    assert "samples_per_beat_cycle" in txt and "about 8 samples per cycle" in txt and "polygon" in txt and "2 kHz" in txt and "253 Hz" in txt
    assert "not a measured circle" in txt and "octagon-like polygon" in txt                       # the opening window is stated as a polygon, not as a circle


def _flat(obj):
    """Every string inside a dataclass / tuple / list tree of lab_text_b."""
    import dataclasses
    if isinstance(obj, str):
        yield obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _flat(getattr(obj, f.name))
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from _flat(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _flat(x)
