"""A0a fix pass, round 4 -- ui-F9 residual risk: LabState.active_block was only tested at the lab_core level (hashes, invalidation, validation). The shell sets it from the open scope, so the
CHAIN RUNNER (lab_chain.ChainRunner, the isolated-mode `_iso` cache, lab_app.harden_runner / PropagationKeyedCache) must give the studied-block view the same numbers as the INTEGRATED chain
on that view, reuse exactly the blocks the invalidation says are current, and be independent of the order of the requests. Oracles: (1) the integrated ChainRunner on a state that is
HAND-BUILT here (blocks before min(a, b) replaced by the canonical ones; no lab_core.canonical_state call); (2) the radar-equation closed form for the transmit-gain edit (echo amplitude
proportional to the amplitude gain 10^(dB/20)); (3) a fresh runner per request. Scaled educational scene (about 1 s per full chain). SYNTHETIC. No tolerance is broadened: array equality is
EXACT (the same deterministic engine calls on the same configuration); the closed-form ratio uses 1e-9 relative (a double-precision rounding allowance: the two runs differ only by the
10^(6/20) factor applied to the same floats)."""
import dataclasses
import random

import numpy as np
import pytest

from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_app as A

BLK = L.BLOCKS
ATTRS = ("generator", "tx", "propagation", None, "rx", "mixer", "if_chain", "adc", "dsp")          # block order, written down independently (B4 = the shared scene)
PRESET = "ref_sawtooth_iq_single_scaled_noif"


def base(active):
    return dataclasses.replace(L.preset_state(PRESET), mode="isolated", active_block=active)


def view(state, b):
    """The INTEGRATED state that block b runs on when `state` (isolated, studied block B_a) is shown (hand-built; see the module docstring)."""
    ia = BLK.index(state.active_block) if state.active_block is not None else len(BLK)
    ib = BLK.index(b)
    pivot = min(ia, ib) if state.active_block is not None else ib
    canon = L.default_state(state.scale)
    kw = {ATTRS[j]: getattr(canon, ATTRS[j]) for j in range(pivot) if ATTRS[j] is not None}
    return dataclasses.replace(state, mode="integrated", active_block=None, **kw)


def arrays_equal(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape:
            return False
        if x.dtype.kind in "fc":
            if not np.array_equal(x, y, equal_nan=True):
                return False
        elif not np.array_equal(x, y):
            return False
    return True


def sig(o):
    return (o.status, tuple(sorted((k, np.asarray(v).tobytes()) for k, v in o.arrays.items())))


@pytest.mark.parametrize("active", ["B1", "B2", "B6", "B9"])
def test_the_chain_on_a_studied_block_equals_the_integrated_chain_on_the_view(active):
    """For every block b: ChainRunner on the isolated state with a studied block == the integrated ChainRunner on the hand-built view: same status, identical arrays (exact)."""
    s = base(active)
    s = L.set_fields(s, {"generator.f0_hz": s.generator.f0_hz * 1.02, "tx.gain_db": s.tx.gain_db + 3.0, "mixer.k_m_per_v": s.mixer.k_m_per_v * 1.5})
    run = C.ChainRunner().run(s, "B9", explicit=True)
    assert run.mode == "isolated" and tuple(run.blocks) == BLK
    for b in BLK:
        o = C.ChainRunner().block(view(s, b), b, explicit=True)
        assert run.blocks[b].status == o.status and run.blocks[b].mode == "isolated", (active, b)
        assert arrays_equal(run.blocks[b].arrays, o.arrays), (active, b)
        assert run.blocks[b].state_hash == L.block_hash(s, b)                                      # the block hash of the shown (studied-block) state
    assert [run.blocks[b].status for b in BLK].count("REFUSED") == 0


def test_a_transmit_gain_edit_reaches_the_blocks_after_the_studied_block_with_the_radar_equation_ratio():
    """Studied B2: +6 dB of transmit amplifier gain multiplies the B4 echo amplitudes by 10^(6/20) (radar equation: amplitude ~ sqrt(P_tx)); B1 does not move. Without a studied
    block the isolated B4 does NOT see the edit (canonical upstream): the previous semantics, bit for bit."""
    s0 = base("B2")
    s1 = L.set_field(s0, "tx.gain_db", s0.tx.gain_db + 6.0)
    r0, r1 = C.ChainRunner().run(s0, "B5", explicit=True), C.ChainRunner().run(s1, "B5", explicit=True)
    ratio = np.asarray(r1.blocks["B4"].arrays["echo_amplitudes"]) / np.asarray(r0.blocks["B4"].arrays["echo_amplitudes"])
    assert np.allclose(ratio, 10.0 ** (6.0 / 20.0), rtol=1e-9, atol=0.0)
    assert arrays_equal(r0.blocks["B1"].arrays, r1.blocks["B1"].arrays) and not arrays_equal(r0.blocks["B2"].arrays, r1.blocks["B2"].arrays)
    n0 = dataclasses.replace(s0, active_block=None)
    n1 = dataclasses.replace(s1, active_block=None)
    q0, q1 = C.ChainRunner().run(n0, "B5", explicit=True), C.ChainRunner().run(n1, "B5", explicit=True)
    for b in ("B3", "B4", "B5"):
        assert arrays_equal(q0.blocks[b].arrays, q1.blocks[b].arrays), b                            # no studied block: an upstream edit is not seen
    assert not arrays_equal(q0.blocks["B2"].arrays, q1.blocks["B2"].arrays)
    assert arrays_equal(q0.blocks["B4"].arrays, C.ChainRunner().block(view(n1, "B4"), "B4", explicit=True).arrays)


@pytest.mark.parametrize("active,edit,computed", [("B2", ("tx.gain_db", +3.0), BLK[1:]), ("B6", ("mixer.k_m_per_v", 1.5), BLK[5:])])
def test_the_runner_reuses_exactly_the_blocks_the_invalidation_says_are_current(active, edit, computed):
    """With a studied block the cache reuses what lab_core.invalidated_blocks leaves current: studied B2 and a transmit edit -> B2 ... B9 recomputed, B1 reused; studied B6 and a mixer
    edit -> B6 ... B9 recomputed, B1 ... B5 reused. The stale list of the runner is the same set."""
    s = base(active)
    r = C.ChainRunner()
    first = r.run(s, "B9", explicit=True)
    assert first.computed == BLK and first.reused == ()
    path, d = edit
    s2 = L.set_field(s, path, s.tx.gain_db + d if path == "tx.gain_db" else s.mixer.k_m_per_v * d)
    assert L.invalidated_blocks(path, "isolated", active) == computed and r.stale(s2) == computed
    second = r.run(s2, "B9", explicit=True)
    assert second.computed == computed and second.reused == tuple(b for b in BLK if b not in computed)
    again = r.run(s2, "B9", explicit=True)                                                           # nothing changed: everything reused
    assert again.computed == () and again.reused == BLK
    fresh = C.ChainRunner().run(s2, "B9", explicit=True)                                             # reuse never changes a number
    for b in BLK:
        assert sig(second.blocks[b]) == sig(fresh.blocks[b]) == sig(again.blocks[b]), b


def test_a_changed_studied_block_is_never_served_from_the_cache_of_another_view():
    """The same edited state with another studied block is another view downstream of the studied block: the cache must not return the result of the first view."""
    s = L.set_field(base("B2"), "tx.gain_db", 20.0)
    r = C.ChainRunner()
    a = r.run(s, "B5", explicit=True)
    b = r.run(dataclasses.replace(s, active_block="B4"), "B5", explicit=True)
    assert b.reused == ("B1", "B2") and b.computed == ("B3", "B4", "B5")                              # B1, B2: the same view under both studied blocks (B2 is at or before both)
    # B3 ... B5: studied B2 -> the learner's transmitter is upstream of them; studied B4 -> the canonical one (B3 is before the studied block, its upstream is canonical)
    assert not arrays_equal(a.blocks["B4"].arrays, b.blocks["B4"].arrays)
    c = C.ChainRunner().run(dataclasses.replace(s, active_block="B4"), "B5", explicit=True)
    assert all(sig(b.blocks[k]) == sig(c.blocks[k]) for k in ("B1", "B2", "B3", "B4", "B5"))


def test_the_ground_truth_is_that_of_the_scene_the_blocks_ran_on():
    """Studied B1 with an edited generator: the truth object is the one of the learner's scene (hand-built view of B4); with the edit unseen (studied B3) it is the canonical one."""
    for active in ("B1", "B3"):
        s = L.set_field(base(active), "generator.f0_hz", 1020.0)
        run = C.ChainRunner().run(s, "B4", explicit=True)
        want = C.truth_of(view(s, "B4"))
        for f in ("t_s", "position_m", "displacement_m", "radial_velocity_mps", "doppler_hz", "delay_s"):
            assert np.array_equal(np.asarray(getattr(run.truth, f)), np.asarray(getattr(want, f))), (active, f)


@pytest.mark.parametrize("harden", [False, True])
def test_the_results_do_not_depend_on_the_order_of_the_requests_with_a_studied_block(harden):
    """Random request orders over (studied block x edit) on a REUSED runner (plain, and hardened by the shell) equal one fresh runner per request."""
    s_a = L.set_field(base("B2"), "tx.gain_db", 20.0)
    s_b = L.set_field(base("B6"), "mixer.k_m_per_v", 3.0)
    s_c = L.set_field(base("B3"), "propagation.delay_model", "first_order")                       # B3 REFUSED by name: the downstream blocks are NOT_EVALUATED
    reqs = [(s, b) for s in (s_a, s_b, s_c) for b in ("B2", "B4", "B6")]
    want = {(i, b): sig(C.ChainRunner().block(s, b, explicit=True)) for i, (s, b) in enumerate(reqs)}
    for seed in (1, 2):
        order = list(range(len(reqs)))
        random.Random(seed).shuffle(order)
        r = C.ChainRunner()
        if harden:
            assert A.harden_runner(r) is True
        for i in order:
            s, b = reqs[i]
            assert sig(r.block(s, b, explicit=True)) == want[(i, b)], (harden, seed, i, b)
    assert C.ChainRunner().block(s_c, "B3", explicit=True).status == "REFUSED" and C.ChainRunner().block(s_c, "B4", explicit=True).status == "NOT_EVALUATED"
