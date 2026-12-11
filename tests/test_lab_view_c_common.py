"""Shared helpers of the A1c view tests (fmcwsim/lab_view_c.py): preset names, one ChainRunner shared by the labs under test (its cache is keyed by block hash, so it is safe to share)
and a SEPARATE oracle ChainRunner (the expected results are computed by an independent run of the same state through lab_chain / lab_compute_c), lab factories that drive the REAL
ipywidgets objects in-process with the 'manual' debouncer. No test here; SYNTHETIC."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_c as K  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_text_c as T  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import lab_view_c as V  # noqa: E402

SAW = "ref_sawtooth_iq_single_scaled_if"          # scaled sawtooth, I/Q, one oscillating target (2 Hz, 3 cm), Butterworth 2 / 3 kHz chain, 12-bit ADC, route fmcw_displacement (20 090 samples: cost 'run')
SAWM = "ref_sawtooth_iq_multi_scaled_if"
CWI = "ref_cw_iq_single_lab_if"                   # lab-class CW, the researcher's 0.2 Hz oscillation, 1000 samples at 40 Hz (cost 'auto')
SFI = "ref_sfcw_iq_single_scaled_if"
TRI = "ref_triangle_iq_single_scaled_if"

SHARED = C.ChainRunner()                          # the runner of the labs under test
ORACLE = C.ChainRunner()                          # an independent runner for the expected values
_ORACLE_RUNS = {}


def preset(name, *fields):
    st = L.preset_state(name)
    return L.set_fields(st, list(fields)) if fields else st


def short_saw(*fields):
    """The scaled sawtooth scene with a 5000-sample record (0.625 s): the chain up to B9 is cost class 'auto' (the debounced automatic update)."""
    return preset(SAW, ("record.n_samples", 5000), *fields)


def with_route(name, route, *fields):
    items = [("dsp.route", route)]
    if route == "stft_ridge":
        items += [("dsp.stft_segment_length", 512), ("dsp.stft_hop", 256)]
    return preset(name, *(items + list(fields)))


def oracle_run(state, upto="B9"):
    """The ChainRun of `state` computed by the oracle runner (explicit: the Run button), cached by the state's JSON."""
    key = (state.to_json(), upto)
    if key not in _ORACLE_RUNS:
        _ORACLE_RUNS[key] = ORACLE.run(L.canonical_state(state, upto), upto, explicit=True, with_truth=False)
    return _ORACLE_RUNS[key]


def oracle_plot(plot_id, state, options=None, explicit=False):
    sc = K.PLOT_SCOPE[plot_id]
    run = oracle_run(state, K.SCOPE_BLOCK[sc])
    return K.plot_data(plot_id, L.canonical_state(state, K.SCOPE_BLOCK[sc]), run, options, explicit=explicit)


def oracle_derived(scope, state, options=None):
    run = oracle_run(state, K.SCOPE_BLOCK[scope])
    return K.derived_quantities(scope, L.canonical_state(state, K.SCOPE_BLOCK[scope]), run, options)


def make_lab(scope, state=None, *, mode="integrated", options=None, start=True, shared=True, **kw):
    """A standalone one-scope laboratory (real widgets, manual debouncer); started and, for a 'run' block, run once."""
    lab = V.ScopeLab(scope, state=state if state is not None else short_saw(), mode=mode, options=options, backend="manual", runner=SHARED if shared else None, **kw)
    if start:
        lab.start()
        lab.settle()
    return lab


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))


def series_equal(pa, pb):
    """Two PlotData carry bitwise-identical series, images and markers (names, roles, arrays)."""
    if pa.status != pb.status or [s.name for s in pa.series] != [s.name for s in pb.series]:
        return False
    for a, b in zip(pa.series, pb.series):
        if a.role != b.role or not same(a.x, b.x) or not same(a.y, b.y):
            return False
    for a, b in zip(pa.images, pb.images):
        if a.name != b.name or not same(a.z, b.z):
            return False
    for a, b in zip(pa.markers, pb.markers):
        if a.name != b.name or not same(a.x, b.x) or not same(a.y, b.y):
            return False
    return True


def html_text(html_value: str) -> str:
    import re
    import html as _h
    return _h.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html_value or "")).strip())
