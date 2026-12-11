"""A1b -- fix pass round 2 of fmcwsim/lab_compute_b.py (scopes 4-6), finding ped-fc-NEW1: a masked ramp-restart instant is a gap in BOTH channels of the complex sample.

The accepted E5 mixer stores a masked instant of z = I + jQ as NaN + 0j: I is NaN and Q an exact 0 V. Drawn as such, Q showed a measurement where the instant is undefined. The ORACLE is a
direct call of the accepted mixer (hand-built configuration of test_lab_chain_common), never lab_compute_b: the unmasked samples must equal the engine's arrays bit for bit, and the NaN mask of
every plotted I / Q channel must be the UNION of the engine's NaN masks (a gap in one channel is a gap in the other). Nothing is filled, interpolated or repaired. SYNTHETIC."""
import numpy as np
import pytest

import test_lab_compute_b_common as K
from fmcwsim import ext_mixer as em
from fmcwsim import lab_compute_b as B

T = K.T


def e5(st):
    """The accepted extended mixer on the lab grid with a HAND-BUILT configuration (independent of lab_compute_b)."""
    return em.simulate(T.d_mixer_config(st), T.d_grid(st)[0])


def test_the_engine_stores_a_masked_instant_as_nan_plus_zero_so_the_test_is_not_vacuous():
    r = e5(K.scaled_saw())
    masked = np.isnan(r.i_v) | np.isnan(r.q_v)
    assert masked.sum() > 0                                                                             # one masked instant per ramp restart
    assert np.any(np.isnan(r.i_v) & ~np.isnan(r.q_v)), "the engine no longer stores NaN + 0j: review _iq_arrays"   # the CAUSE: I NaN, Q finite (an exact 0 V)


@pytest.mark.parametrize("pid, names", [("s6.iq_traces", ("I", "Q")), ("s6.mixer_out", ("I", "Q"))])
def test_a_masked_instant_is_nan_in_both_channels_and_every_other_sample_is_the_engines(pid, names):
    st = K.scaled_saw()
    pd = B.plot_data(pid, st, K.run6(st))
    r = e5(st)
    mask = np.isnan(r.i_v) | np.isnan(r.q_v)                                                           # the UNION of the engine's own masks
    i, q = pd.trace(names[0]).y, pd.trace(names[1]).y
    assert np.array_equal(np.isnan(i), mask) and np.array_equal(np.isnan(q), mask)                     # the same gaps in I and Q
    assert not np.any(q[mask] == 0.0) and np.count_nonzero(np.isnan(q)) == np.count_nonzero(mask)      # no 0 V sample stands in for a masked instant
    assert np.array_equal(i[~mask], r.i_v[~mask]) and np.array_equal(q[~mask], r.q_v[~mask])           # unmasked samples: the engine's values, untouched
    assert np.count_nonzero(np.isnan(r.q_v)) < np.count_nonzero(mask)                                  # (the engine's own Q mask is smaller: this is what the fix repairs)


def test_the_magnitude_and_phase_plot_keeps_the_engines_gaps_and_values_and_does_not_redraw_i_and_q():
    st = K.scaled_saw()
    pd = B.plot_data("s6.iq_overlay", st, K.run6(st))
    r = e5(st)
    mask = np.isnan(r.i_v) | np.isnan(r.q_v)
    assert pd.trace_names() == ("|z|", "arg z (wrapped)") and len(pd.panels) == 2                      # ped-fc-F15: I and Q are drawn once (s6.iq_traces), not repeated here
    for nm, ref in (("|z|", r.magnitude_v), ("arg z (wrapped)", r.phase_rad)):
        y = pd.trace(nm).y
        assert np.array_equal(y, ref, equal_nan=True)                                                  # the engine's own arrays, bit for bit, masked instants included
        assert np.array_equal(np.isnan(y), mask)
    ids = [B.plot_data(p, st, K.run6(st)).trace_names() for p in ("s6.iq_traces", "s6.mixer_out", "s6.iq_overlay")]
    assert sum(("I" in n and "Q" in n) for n in ids) == 2                                              # the same two arrays appear in TWO plots (mixer output and I/Q traces), no longer in three


class _Out:
    """A stand-in of a B6 BlockOut (`.arrays` and `.array`): a swept scene with a seeded realization is not reachable in the scaled record (envelope noise needs a CW LO, R-NOISE-ENV-SWEPT;
    RF-rate noise needs fs > 2 f_max, R-NOISE-RF-GHZ), so the four-branch union of the masks is pinned on the helper with hand-built arrays."""

    def __init__(self, **arrays):
        self.arrays = arrays

    def array(self, k):
        return self.arrays[k]


def test_the_four_branches_of_a_seeded_realization_share_the_union_of_their_masks_and_keep_the_other_samples():
    n = 12
    rng = np.random.default_rng(3)
    i, q, isg, qsg = (rng.normal(size=n) for _ in range(4))
    i[[0, 5]] = np.nan                                                                                  # engine mask: I only (Q = 0 V stands in)
    q[[0, 5]] = 0.0
    qsg[7] = np.nan                                                                                     # a mask that only the noise-free Q carries
    out = _Out(i_v=i, q_v=q, i_signal_v=isg, q_signal_v=qsg)
    got = B._iq_arrays(out)
    union = np.isnan(i) | np.isnan(q) | np.isnan(isg) | np.isnan(qsg)
    assert set(got) == {"i_v", "q_v", "i_signal_v", "q_signal_v"} and union.sum() == 3
    for k, ref in (("i_v", i), ("q_v", q), ("i_signal_v", isg), ("q_signal_v", qsg)):
        assert np.array_equal(np.isnan(got[k]), union), k
        assert np.array_equal(got[k][~union], ref[~union]), k
        assert not got[k].flags.writeable
    assert q[0] == 0.0                                                                                  # the engine's arrays are not modified
    clean = _Out(i_v=isg, q_v=np.ones(n))
    got2 = B._iq_arrays(clean)
    assert got2["i_v"] is isg and got2["q_v"] is clean.arrays["q_v"]                                    # nothing masked: the very arrays

def test_a_ramp_free_scene_is_returned_unchanged_the_very_arrays_of_the_engine_result():
    st = K.cw()
    res = K.run6(st)
    pd = B.plot_data("s6.iq_traces", st, res)
    assert np.array_equal(pd.trace("I").y, res["B6"].array("i_v")) and np.array_equal(pd.trace("Q").y, res["B6"].array("q_v"))      # no mask: nothing is touched
    assert not np.any(np.isnan(pd.trace("Q").y))


@pytest.mark.parametrize("pid, name", [("s6.iq_plane", "z = I + jQ"), ("s6.rf_lo", "RF t1 (oscillating target)")])
def test_a_complex_trace_has_no_half_masked_sample(pid, name):
    st = K.scaled_saw()
    y = B.plot_data(pid, st, K.run6(st)).trace(name).y
    assert np.iscomplexobj(y) and np.any(np.isnan(y))
    assert np.array_equal(np.isnan(y.real), np.isnan(y.imag))                                           # NaN + NaN j, never NaN + 0 j


def test_tracedata_makes_a_nan_plus_zero_sample_nan_in_both_parts_and_keeps_the_rest_bit_for_bit():
    y = np.array([1 + 2j, complex(np.nan, 0.0), complex(3.0, np.nan), -4 - 5j])
    td = B.TraceData("z", np.arange(4.0), y, "s", "V")
    assert np.array_equal(np.isnan(td.y.real), [False, True, True, False]) and np.array_equal(np.isnan(td.y.imag), [False, True, True, False])
    assert td.y[0] == y[0] and td.y[3] == y[3]
    assert not td.y.flags.writeable and y[1].imag == 0.0                                                # the caller's array is not modified


def test_the_plane_derives_the_samples_per_beat_cycle_from_the_record_rate_and_the_simulated_beat():
    """samples per turn = f_s / |f_b| with f_s the record rate and |f_b| = 2 S R / c of the static default target (closed form, the engine's truth beat is its median over the ramps).
    DERIVED tolerance: the truth beat of the first ramp interiors equals -S tau + f_D to the rounding of the delay (about 1e-12 relative); 1e-6 is EMPIRICAL headroom."""
    from fmcwsim import lab_core as L
    st = L.default_state()
    pd = B.plot_data("s6.iq_plane", st, K.run6(st))
    g = st.generator
    fb = (g.bandwidth_hz / g.chirp_s) * 2.0 * st.targets.targets[0].range_m / K.C0
    names = [k for k in pd.derived if k.startswith("samples_per_beat_cycle_")]
    assert len(names) == 1 and pd.derived[names[0]].value == pytest.approx(st.record.fs_hz / fb, rel=1e-6)
    assert pd.derived[names[0]].value == pytest.approx(7.915, abs=0.001)
    cw = K.cw()                                                                                          # a CW scene has no ramp: a beat that is not zero gives a finite count, a zero beat none
    pc = B.plot_data("s6.iq_plane", cw, K.run6(cw))
    for k, d in pc.derived.items():
        if k.startswith("samples_per_beat_cycle_"):
            assert d.value > 2.0 and np.isfinite(d.value)
    real = K.run6(K.T.setp(K.T.preset(K.CW_REAL_MULTI), []))
    assert not [k for k in B.plot_data("s6.iq_plane", K.T.preset(K.CW_REAL_MULTI), real).derived if k.startswith("samples_per_beat_cycle")]   # no Q: no plane, no count