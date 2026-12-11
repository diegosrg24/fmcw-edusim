"""G1 fix pass 1 (campaign C, 2026-11-30; finding G-01, MAJOR) -- on the NO-IF route a near-field configuration is no longer handed to scopes 8 / 9 SILENTLY.
SYNTHETIC; values are EXAMPLES.

The accepted engine's no-IF route (ext_chain, mirrored by lab_chain B8) masks only non-finite samples, so the samples that the engine itself flags out of domain (Stage 4.1
far field of the declared apertures, ext_mixer E5 `out_of_domain_any`) reach the ADC and the estimators. G1 does NOT change that route (a masking / refusal policy is a researcher
decision): B8 and B9 now CARRY the engine's own flag -- derived indicator `out_of_domain_unmasked_n`, a warning and a NOT_EVALUATED reason naming `out_of_domain_any` -- and
nothing else changes (samples, masks, statuses, every other output).

ORACLES (independent of the new lab_chain code): (i) the closed-form far-field threshold max(2 d^2 / lambda, N_LAMBDA lambda) with every target well inside it, so every DEFINED
dense instant (not uncertain) must be flagged; (ii) the engine's B6 array `out_of_domain_any` and the B8 `masked_indices` counted HERE; (iii) the PRESERVED PRE-G1 lab_chain
(build_lab/G1/lab_chain_pre_g1.py, SHA-pinned in test_lab_g1_bitid.py) on the declared-size path, whose engine sizes G1 does not change: the shipped run must equal it in every
array, status and pre-existing derived value / warning / reason, plus exactly the new flag. Exact integer / boolean / byte equality: no tolerance.
Display in scopes 7-9 (lab_compute_c / lab_view_c / lab_core.validate chips) is NOT owned by G1 and stays OPEN (build_lab/G1/DECISIONS_PENDING.md).
"""
from __future__ import annotations

import numpy as np
import pytest

from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import receiver as RX

import test_lab_g1_bitid as BITID                                       # the preserved pre-G1 oracle and the canonical run digest (same tests directory)

LAB, SCALED = "ref_sawtooth_iq_single_lab_noif", "ref_sawtooth_iq_single_scaled_noif"
SHORT = {}                                                               # the preset record as shipped (a shortened record makes the 0.2 Hz DSP route REFUSE: not this test)

# (id, preset, edits, oracle receive d, oracle transmit d): d written HERE from the closed definitions (largest declared dimension of each side)
NEAR = [
    ("lab-iq-declared-rx-0.9", LAB, {**SHORT, "rx.aperture_size_m": 0.9}, 0.9, None),
    ("lab-iq-rx-circ-0.9", LAB, {**SHORT, "rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 0.9}, 0.9, None),
    ("lab-iq-tx-circ-0.7", LAB, {**SHORT, "tx.pattern": "circular_aperture", "tx.pattern_diameter_m": 0.7}, 0.22, 0.7),
    ("lab-real-declared-rx-0.9", "ref_sawtooth_real_single_lab_noif", {**SHORT, "rx.aperture_size_m": 0.9}, 0.9, None),
    ("lab-cw-iq-declared-rx-0.9", "ref_cw_iq_single_lab_noif", {"rx.aperture_size_m": 0.9}, 0.9, None),
    ("scaled-iq-rx-circ-typed-2", SCALED, {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 2.0}, 2.0, None),
]
NEAR_IDS = [c[0] for c in NEAR]
_RUNS = {}


def _run(st):
    key = st.to_json()
    if key not in _RUNS:
        _RUNS[key] = C.run_chain(st, "B9", explicit=True)
    return _RUNS[key]


def _masked(run):
    b8 = run.blocks["B8"]
    n = int(np.asarray(run.blocks["B3"].objects["t_dense"]).size)
    m = np.zeros(n, dtype=bool)
    m[np.asarray(b8.arrays["masked_indices"], dtype=int)] = True
    return m


def _closed_form_near(st, run, d_rx, d_tx) -> bool:
    """Every enabled target well inside (r_hi < 0.95 threshold) the near field of the largest declared aperture, lambda the shortest echo wavelength of B5."""
    ev = L.engine_view(st)
    lam = float(ev.propagation.c_mps) / float(np.nanmax(np.asarray(run.blocks["B5"].arrays["echo_frequency_hz"])))
    thr = max(max(2.0 * d * d / lam, RX.N_LAMBDA * lam) for d in (d_rx, d_tx) if d is not None)
    r_hi = max(float(t.range_m) + (float(t.osc_amplitude_m) if t.motion == "oscillating" else 0.0) for t in ev.targets.enabled)
    return r_hi < 0.95 * thr


@pytest.mark.parametrize("cid,preset,edits,d_rx,d_tx", NEAR, ids=NEAR_IDS)
def test_a_noif_near_field_state_carries_the_engine_flag_into_b8_and_b9(cid, preset, edits, d_rx, d_tx):
    st = L.set_fields(L.preset_state(preset), edits)
    assert not st.if_chain.enabled and st.adc.enabled
    run = _run(st)
    assert _closed_form_near(st, run, d_rx, d_tx), cid                                    # oracle (i): the configuration IS near field by closed form
    assert run.blocks["B5"].derived["out_of_domain_any"].value is True
    assert run.status("B7") == "NOT_REQUESTED"
    r5 = run.blocks["B6"].objects["r5"]
    ood = np.asarray(r5.out_of_domain_any, dtype=bool)
    masked = _masked(run)
    defined = ~np.asarray(r5.uncertain, dtype=bool)
    assert np.array_equal(ood, defined), cid                                              # oracle (i): every defined instant is flagged by the engine
    n_expected = int(np.count_nonzero(ood & ~masked))                                     # oracle (ii): counted here from the engine array and the B8 masks
    assert n_expected > 0
    for blk in ("B8", "B9"):
        bo = run.blocks[blk]
        assert bo.status == "EVALUATED", (cid, blk, bo.status)                           # no refusal / masking policy invented by G1 (researcher decision)
        d = bo.derived[C.OOD_UNMASKED]
        assert (d.value, d.status, d.kind) == (n_expected, "EVALUATED", "indicator"), (cid, blk, d)
        rs = [r for r in bo.reasons if r.parameter == "out_of_domain_any"]
        assert len(rs) == 1 and rs[0].status == "NOT_EVALUATED", (cid, blk, rs)
        assert f"{n_expected} of {ood.size} dense analog instants" in rs[0].text and "NOT a physically valid far-field result" in rs[0].text
        assert rs[0].text in bo.warnings


def test_the_pattern_path_and_the_declared_path_of_the_same_d_give_the_same_flag():
    a = _run(L.set_fields(L.preset_state(LAB), {**SHORT, "rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 0.9}))
    b = _run(L.set_fields(L.preset_state(LAB), {**SHORT, "rx.aperture_size_m": 0.9}))
    for blk in ("B8", "B9"):
        assert a.blocks[blk].derived[C.OOD_UNMASKED].value == b.blocks[blk].derived[C.OOD_UNMASKED].value, blk


@pytest.mark.parametrize("preset", [LAB, "ref_cw_iq_single_lab_noif"])
def test_only_the_flag_is_added_everything_else_equals_the_pre_g1_chain(preset):
    """Oracle (iii): on the declared-size path (engine sizes unchanged by G1) the shipped run equals the preserved PRE-G1 chain in every block except B8 / B9, which differ ONLY by
    the new derived indicator, one appended warning and one appended reason: no sample, mask, status or other output is changed by the fix."""
    edits = {"rx.aperture_size_m": 0.9} if preset.startswith("ref_cw") else {**SHORT, "rx.aperture_size_m": 0.9}
    st = L.set_fields(L.preset_state(preset), edits)
    new, old = BITID._canon(_run(st)), BITID._canon(BITID._load_pre().run_chain(st, "B9", explicit=True))
    assert list(new) == list(old)
    for b in old:
        if b not in ("B8", "B9"):
            assert new[b] == old[b], b
            continue
        diff = sorted(k for k in old[b] if new[b][k] != old[b][k])
        assert diff == ["derived", "reasons", "warnings"], (b, diff)
        extra = set(new[b]["derived"]) - set(old[b]["derived"])
        assert extra == {C.OOD_UNMASKED} and all(new[b]["derived"][k] == v for k, v in old[b]["derived"].items()), b
        added = [r for r in new[b]["reasons"] if "parameter='out_of_domain_any'" in r]
        assert len(added) == 1 and tuple(r for r in new[b]["reasons"] if r not in added) == old[b]["reasons"], b     # the block's own reasons precede the validation findings
        assert set(new[b]["warnings"]) - set(old[b]["warnings"]) and set(old[b]["warnings"]) <= set(new[b]["warnings"]), b
        assert len(new[b]["warnings"]) == len(old[b]["warnings"]) + 1, b


def test_with_an_if_chain_the_masks_cover_the_flag_and_nothing_is_added():
    """IF path (Stage 6 masks carry the Stage 4 flags): every flagged instant is masked, so B8 adds nothing (B9 is REFUSED by the accepted masked-record rule)."""
    st = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_if"), {"rx.pattern": "circular_aperture", "rx.pattern_diameter_m": 2.0})
    run = _run(st)
    ood = np.asarray(run.blocks["B6"].objects["r5"].out_of_domain_any, dtype=bool)
    assert ood.any() and not np.any(ood & ~_masked(run))
    assert C.OOD_UNMASKED not in run.blocks["B8"].derived
    assert not [r for r in run.blocks["B8"].reasons if r.parameter == "out_of_domain_any"]
    assert run.status("B9") == "REFUSED"


def test_a_far_field_noif_state_gets_no_flag():
    """Non-vacuity of the other direction: the 0.2 Hz reference as shipped (far field) carries no flag (the bit identity of every pattern-'none' state is test_lab_g1_bitid)."""
    run = _run(L.set_fields(L.preset_state(LAB), SHORT))
    assert run.blocks["B5"].derived["out_of_domain_any"].value is False
    for blk in ("B8", "B9"):
        assert run.status(blk) == "EVALUATED" and C.OOD_UNMASKED not in run.blocks[blk].derived, blk
