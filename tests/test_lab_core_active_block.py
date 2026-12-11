"""A0a fix pass, round 3 -- ui-F9 at its cause: lab_core had no notion of WHICH block the learner is studying, so in isolated mode an edit could never reach "what is downstream of
it". LabState.active_block (None | B1 ... B9) adds it: the studied block B_a and everything after it are the learner's, everything before B_a is canonical; None keeps the previous
semantics (every block its own study) bit for bit. Oracles are written here, independent of lab_core's code paths: (1) a hand-written invalidation oracle over EVERY registry field and
EVERY studied block; (2) an equivalence with the INTEGRATED hash chain of a hand-built view state (isolated + studied block == the integrated chain on the view); (3) the
validation chain (a REFUSED block stops the blocks after it from the studied block on). SYNTHETIC; no engine run."""
import dataclasses
import json

import pytest

import test_lab_core_common as T
from fmcwsim import lab_core as L

BLK = T.BLK
ATTRS = ("generator", "tx", "propagation", None, "rx", "mixer", "if_chain", "adc", "dsp")          # block order, written down independently (B4 = the shared scene)
REG = L.field_registry(T.two_target_state())


def iso(active, **kw):
    s = T.two_target_state("isolated")
    return dataclasses.replace(s, active_block=active, **kw)


def view(state, b):
    """The INTEGRATED state that block b is judged on when `state` (isolated, studied block B_a) is shown: blocks before min(a, b) are the canonical ones of the scale (B4 excepted)."""
    ia = BLK.index(state.active_block) if state.active_block is not None else len(BLK)
    ib = BLK.index(b)
    pivot = min(ia, ib) if state.active_block is not None else ib
    canon = L.default_state(state.scale)
    kw = {ATTRS[j]: getattr(canon, ATTRS[j]) for j in range(pivot) if ATTRS[j] is not None}
    return dataclasses.replace(state, mode="integrated", active_block=None, **kw)


def moved_iso(s0, s1):
    ha, hb = L.block_hashes(s0), L.block_hashes(s1)
    return tuple(k for k in BLK if ha[k] != hb[k])


def oracle(path, meta, active, s0):
    """Hand-written: which blocks move when the ACTIVE field `path` changes in isolated mode with studied block `active` (None: every block its own study)."""
    ia = BLK.index(active) if active is not None else None
    if meta["display"]:
        return ()
    if path.startswith("targets[") and path.split(".")[-1] in T.ANGLES:
        # B6 ... see the learner's rx (pattern) only when B5 is not canonical in their view; VAL2 fix sci-VAL2-01: B3 reads the angles (the TX factor of its patterned scene) only when the
        # learner's TX is in its view, i.e. B1 / B2 is the studied block
        return ("B2",) + (("B3",) if (ia is not None and ia <= 1) else ()) + (BLK[3:] if (ia is not None and ia <= 4) else ("B4", "B5"))
    if path == "propagation.c_mps":
        return ("B2",) + (BLK[2:] if (ia is not None and ia <= 2) else ("B3",))                  # VAL2 fix sci-VAL2-02 / ui-VALF-04: B2's pattern wavelength is c / f0
    if path.startswith("targets[") and path.split(".")[-1] == "enabled":
        return ("B2",) + BLK[2:]
    if path.startswith("record.") or path.startswith("targets["):
        return BLK[2:]
    head, name = path.split(".")
    k = T.IDX[head]
    if head == "generator" and meta["local"]:
        return ("B1", "B2")
    if meta["local"]:
        return (BLK[k],)
    if head == "rx" and name in T.RX_ECHO:
        return BLK[3:] if (ia is not None and ia <= 4) else ("B4", "B5")
    if head == "adc" and (name in T.TIMEBASE_ADC or (name == "enabled" and s0.record.oversample > 1)):
        return BLK[2:] if (ia is not None and ia <= 7) else BLK[2:8]
    return BLK[k:] if (ia is not None and ia <= k) else (BLK[k],)


def _meta(path, info):
    return (L.TargetSpec.specs()[info.name] if path.startswith("targets[") else
            (L.RecordParams.specs()[info.name] if path.startswith("record.") else L.BLOCK_CLASSES[path.split(".")[0]].specs()[info.name]))


# ------------------------------------------------------------------------------------------------ state, serialization, paths
def test_active_block_is_validated_serialized_only_when_set_and_settable():
    s = T.two_target_state("isolated")
    assert s.active_block is None and "active_block" not in s.to_dict() and "active_block" not in L.to_flat(s)
    a = s.with_active_block("B6")
    assert a.active_block == "B6" and a.to_dict()["active_block"] == "B6" and L.to_flat(a)["active_block"] == "B6"
    assert L.LabState.from_json(a.to_json()) == a and L.LabState.from_json(s.to_json()) == s
    assert L.set_field(s, "active_block", "B3").active_block == "B3" and L.get_field(a, "active_block") == "B6"
    assert L.set_field(a, "active_block", None).active_block is None
    for bad in ("B10", "b3", 3, ""):
        with pytest.raises(L.LabRefusal) as e:
            dataclasses.replace(s, active_block=bad)
        assert e.value.parameter == "active_block"
        with pytest.raises(L.LabRefusal):
            L.set_field(s, "active_block", bad)
    d = json.loads(a.to_json())
    d["active_block"] = "B0"
    with pytest.raises(L.LabRefusal):
        L.LabState.from_json(json.dumps(d))
    d.pop("active_block")
    assert L.LabState.from_json(json.dumps(d)).active_block is None                  # absent = None (a state written before this field existed still loads)
    assert L.invalidated_blocks("active_block", "integrated") == () and L.invalidated_blocks("active_block", "isolated") == BLK
    with pytest.raises(L.LabRefusal):
        L.invalidated_blocks("generator.f0_hz", "isolated", "B10")
    with pytest.raises(L.LabRefusal):
        L.isolated_pivot("B3", "B10")


def test_a_state_without_an_active_block_hashes_exactly_as_before():
    """None keeps the previous semantics: the hash of block b (isolated) is the digest of the own parameters and the canonical chain up to b only (an edit of an upstream block never moves
    it); the integrated hashes ignore active_block altogether."""
    s = T.two_target_state("isolated")
    h = L.block_hashes(s)
    assert L.block_hashes(L.set_field(s, "generator.f0_hz", 2.2e9)) == dict(h, B1=L.block_hashes(L.set_field(s, "generator.f0_hz", 2.2e9))["B1"])
    assert L.block_hash(L.set_field(s, "if_chain.enabled", True), "B7") == L.block_hash(L.set_field(L.set_field(s, "if_chain.enabled", True), "mixer.k_m_per_v", 3.0), "B7")
    ti = T.two_target_state("integrated")
    for a in BLK:
        assert L.block_hashes(dataclasses.replace(ti, active_block=a)) == L.block_hashes(ti)


# ------------------------------------------------------------------------------------------------ the finding's own cases
def test_the_review_cases_isolated_edits_now_reach_what_is_downstream_of_the_studied_block():
    """build_lab/A0a/verify/cc_f9_isolated.py cases. The studied block and what follows it follow the edit; blocks before it do not; None keeps 'own block only'."""
    cases = (("generator.f0_hz", 2.2e9), ("tx.gain_db", 14.0), ("mixer.noise_mode", "envelope"), ("if_chain.lpf_fc_hz", 77.0))
    for path, val in cases:
        blk = "B%d" % (T.IDX[path.split(".")[0]] + 1)
        k = BLK.index(blk)
        for active in (None,) + BLK:
            s0 = L.set_field(iso(active), "if_chain.enabled", True)                          # the IF corner is an active field only with the IF chain on
            s1 = L.set_field(s0, path, val)
            assert L.get_field(s0, path) != L.get_field(s1, path)
            got = moved_iso(s0, s1)
            want = BLK[k:] if (active is not None and BLK.index(active) <= k) else (blk,)
            assert got == want, (path, active, got)
            assert got == L.invalidated_blocks(path, "isolated", active), (path, active)
        assert L.invalidated_blocks(path, "isolated") == (blk,)                                 # the old call is unchanged
        assert L.invalidated_blocks(path, "integrated") == BLK[k:]


def test_the_invalidation_matrix_for_every_field_and_every_studied_block():
    """EVERY field of the registry x every studied block (and None): the blocks whose hash moves equal the hand-written oracle; `invalidated_blocks` equals it (a superset on the dense-grid
    fields of the ADC, whose movement depends on the values) and always contains the exact set."""
    n = 0
    for active in (None,) + BLK:
        for path, info in REG.items():
            meta = _meta(path, info)
            s0 = dataclasses.replace(T.activate(T.two_target_state("isolated"), path, meta), active_block=active)
            s1 = T.change_value(s0, path, meta)
            want = oracle(path, meta, active, s0)
            got = moved_iso(s0, s1)
            assert got == want, f"active={active} {path}: moved {got}, expected {want}"
            inv = L.invalidated_blocks(path, "isolated", active)
            assert set(want) <= set(inv), (active, path)
            if not (path.startswith("adc.") and path.split(".")[1] in ("enabled",) + T.TIMEBASE_ADC):
                assert inv == want, (active, path, inv)
            n += 1
    assert n == 10 * len(REG)


def test_inactive_fields_move_nothing_with_a_studied_block():
    n = 0
    for active in ("B1", "B5", "B9"):
        for path, info in REG.items():
            meta = _meta(path, info)
            if not meta["when"]:
                continue
            s0 = dataclasses.replace(T.deactivate(T.two_target_state("isolated"), path, meta), active_block=active)
            s1 = T.change_value(s0, path, meta)
            assert moved_iso(s0, s1) == (), (active, path)
            assert set(moved_iso(s0, s1)) <= set(L.invalidated_blocks(path, "isolated", active))
            n += 1
    assert n >= 180


# ------------------------------------------------------------------------------------------------ equivalence with the integrated chain of the view
EDITS = (("generator.f0_hz", 2.2e9), ("generator.bandwidth_hz", 3.0e8), ("tx.gain_db", 14.0), ("propagation.delay_model", None), ("rx.lna_gain_db", 20.0), ("rx.pattern", "circular_aperture"),
         ("mixer.k_m_per_v", 3.0), ("if_chain.enabled", True), ("adc.n_bits", 12), ("adc.jitter_sigma_s", 1e-9), ("dsp.route", "range_time"), ("targets[t1].range_m", 1.7),
         ("targets[t1].azimuth_deg", 5.0), ("record.fs_hz", 1000.0))


def _edit(s, path, val):
    if val is None:                                                    # a choice field: the first other choice
        cur = L.get_field(s, path)
        val = [c for c in L.field_registry(s)[path].choices if c != cur][0]
    return L.set_field(s, path, val)


@pytest.mark.parametrize("path,val", EDITS, ids=[e[0] for e in EDITS])
def test_isolated_with_a_studied_block_is_the_integrated_chain_on_the_view(path, val):
    """The hash of block b (isolated, studied B_a) moves iff the hash of block b of the INTEGRATED state built by hand (blocks before min(a, b) replaced by the canonical blocks) moves:
    two different code paths (the isolated `up` list vs the integrated chain digest) must agree on every block, every studied block."""
    for active in BLK:
        s0 = iso(active)
        if path.startswith("targets[") and path.endswith("azimuth_deg") or path == "rx.pattern":      # angles matter where a pattern is in use
            s0 = dataclasses.replace(L.set_field(L.set_field(s0, "tx.pattern", "circular_aperture"), "rx.pattern", "circular_aperture"), active_block=active)
        s1 = _edit(s0, path, val)
        if s0 == s1:
            continue
        got = moved_iso(s0, s1)
        want = tuple(b for b in BLK if L.block_hashes(view(s0, b))[b] != L.block_hashes(view(s1, b))[b])
        assert got == want, (path, active, got, want)


def test_canonical_state_is_the_view_and_idempotent():
    s0 = iso("B6")
    s = L.set_fields(s0, {"generator.f0_hz": 2.2e9, "tx.gain_db": 14.0, "rx.lna_gain_db": 20.0, "mixer.k_m_per_v": 3.0, "adc.n_bits": 12})
    canon = L.default_state(s.scale)
    for b in BLK:
        cs = L.canonical_state(s, b)
        assert cs.active_block == "B6" and cs.mode == "isolated"
        want = view(s, b)
        for j, attr in enumerate(ATTRS):
            if attr is not None:
                assert getattr(cs, attr) == getattr(want, attr), (b, attr)
        assert cs.targets == s.targets and cs.record == s.record
        assert L.canonical_state(cs, b) == cs                                           # idempotent
    assert L.canonical_state(s, "B3").generator == canon.generator and L.canonical_state(s, "B3").tx == canon.tx          # before the studied block: canonical
    assert L.canonical_state(s, "B9").rx == s.rx and L.canonical_state(s, "B9").mixer == s.mixer                          # from the studied block on: the learner's
    assert L.canonical_state(s, "B9").tx == canon.tx and L.canonical_state(s, "B9").generator == canon.generator
    assert L.canonical_state(s, "B5").mixer == s.mixer and L.canonical_state(s, "B5").rx == s.rx                         # B5 < B6: B5 keeps its own study (blocks before B5 canonical)
    assert [L.isolated_pivot(b, "B6") for b in BLK] == [0, 1, 2, 3, 4, 5, 5, 5, 5]
    assert [L.isolated_pivot(b) for b in BLK] == [0, 1, 2, 3, 4, 5, 6, 7, 8]


def test_the_result_cache_flags_the_blocks_after_the_studied_one_stale():
    """The stale logic follows the new reach: studying B3, an edit of the propagation makes B3 ... B9 stale and leaves B1, B2 current."""
    c = L.ResultCache()
    s = iso("B3")
    for b in BLK:
        c.put(b, s, b)
    s2 = L.set_field(s, "propagation.delay_model", [x for x in L.field_registry(s)["propagation.delay_model"].choices if x != s.propagation.delay_model][0])
    assert [b for b in BLK if c.status(b, s2) == "stale"] == list(BLK[2:]) and [b for b in BLK if c.status(b, s2) == "current"] == ["B1", "B2"]
    s3 = L.set_field(s, "tx.gain_db", 14.0)                                            # an edit BEFORE the studied block: only B2 moves
    assert [b for b in BLK if c.status(b, s3) == "stale"] == ["B2"]
    assert c.status("B3", s.with_active_block("B4")) == "current" and c.status("B5", s.with_active_block("B4")) == "stale"        # a different studied block is a different view downstream


def test_reset_keeps_the_studied_block():
    st = L.LabStore(iso("B4"))
    assert st.reset().new.active_block == "B4" and st.state.active_block == "B4" and st.state.mode == "isolated"


# ------------------------------------------------------------------------------------------------ validation: the F9 consequence and the chain
def _cw_env(active):
    cw = L.set_fields(L.preset_state("ref_cw_iq_single_lab_noif"), {"mixer.noise_mode": "envelope", "mixer.noise_additive_band_hz": 5.0})
    return dataclasses.replace(cw, mode="isolated", active_block=active)


def _refused_ids(rep, b):
    return [f.id for f in rep.blocks[b].findings if f.status == "REFUSED"]


def test_the_cw_envelope_noise_study_follows_a_cw_generator_when_the_generator_is_the_studied_block():
    """The consequence that the review named: the user's CW generator now reaches B6 when B1 is the studied block (no R-NOISE-ENV-SWEPT, as in integrated mode), and does NOT when a later
    block is studied (the canonical sawtooth is the upstream there); the note says which rule applies."""
    integ = L.validate(dataclasses.replace(_cw_env(None), mode="integrated"))
    assert "R-NOISE-ENV-SWEPT" not in _refused_ids(integ, "B6")
    for active, refused in (("B1", False), ("B2", True), ("B5", True), ("B6", True), (None, True)):
        rep = L.validate(_cw_env(active))
        assert ("R-NOISE-ENV-SWEPT" in _refused_ids(rep, "B6")) == refused, active
        notes = [f for f in rep.blocks["B6"].findings if f.id == "I-ISOLATED-UPSTREAM"]
        if refused:
            assert notes and "B1" in notes[0].summary and "CANONICAL" in notes[0].summary
            assert notes[0].reason == (L.ISOLATED_MODE_STATEMENT if active is None else L.ISOLATED_ACTIVE_STATEMENT)
        else:
            assert not notes                                                           # nothing of the user's is hidden from B6
        assert rep.blocks["B6"].status == ("REFUSED" if refused else rep.blocks["B6"].status)
    assert "STUDIED" in L.ISOLATED_ACTIVE_STATEMENT and "INTEGRATED" in L.ISOLATED_ACTIVE_STATEMENT
    assert L.isolated_mode_statement(_cw_env("B2")) == L.ISOLATED_ACTIVE_STATEMENT and L.isolated_mode_statement(_cw_env(None)) == L.ISOLATED_MODE_STATEMENT


def test_unseen_blocks_follow_the_view():
    s = L.set_fields(iso("B5"), {"generator.f0_hz": 2.2e9, "tx.gain_db": 14.0, "mixer.k_m_per_v": 3.0})
    assert L.isolated_unseen_blocks(s, "B1") == () and L.isolated_unseen_blocks(s, "B2") == ("B1",)
    assert L.isolated_unseen_blocks(s, "B5") == ("B1", "B2") and L.isolated_unseen_blocks(s, "B9") == ("B1", "B2")          # B5 studied: B1, B2 canonical for B5 ... B9
    assert L.isolated_unseen_blocks(s, "B3") == ("B1", "B2")
    assert L.isolated_unseen_blocks(s.with_active_block("B1"), "B9") == ()                                                  # B1 studied: every block is the learner's
    assert L.isolated_unseen_blocks(s.with_active_block("B3"), "B9") == ("B1", "B2")
    assert L.isolated_unseen_blocks(s.with_active_block(None), "B9") == ("B1", "B2", "B6")                                 # no studied block: B9 sees none of the upstream edits
    assert L.isolated_unseen_blocks(dataclasses.replace(s, mode="integrated"), "B9") == ()


def _sawtooth_env(active, mode="isolated"):
    st = L.set_fields(L.preset_state("ref_sawtooth_iq_single_scaled_noif"), {"mixer.noise_mode": "envelope", "mixer.noise_additive_band_hz": 5.0})
    return dataclasses.replace(st, mode=mode, active_block=active)


def test_a_refused_block_stops_the_blocks_after_the_studied_one_like_the_integrated_chain():
    """envelope noise on a sawtooth is refused by B6 (R-NOISE-ENV-SWEPT). Integrated: B7 ... B9 NOT_EVALUATED by B6. Isolated, no studied block: every block on its own view (B7 not blocked).
    Studied B_a with a <= 6: the chain from B_a on behaves like the integrated one; a > 6: B7 ... are each their own view again (B6 is not part of their upstream chain)."""
    integ = L.validate(_sawtooth_env(None, "integrated"))
    assert integ.blocks["B6"].status == "REFUSED" and [integ.blocks[b].blocked_by for b in BLK[6:]] == ["B6"] * 3 and all(not integ.blocks[b].runnable for b in BLK[6:])
    own = L.validate(_sawtooth_env(None))
    assert own.blocks["B6"].status == "REFUSED" and all(own.blocks[b].blocked_by is None and own.blocks[b].runnable for b in BLK[6:])
    for active in ("B1", "B3", "B6"):
        rep = L.validate(_sawtooth_env(active))
        assert rep.blocks["B6"].status == "REFUSED"
        assert [rep.blocks[b].blocked_by for b in BLK[6:]] == ["B6"] * 3 and [rep.blocks[b].status for b in BLK[6:]] == ["NOT_EVALUATED"] * 3, active
        assert all(rep.blocks[b].blocked_by is None for b in BLK[:6])
    for active in ("B7", "B9"):
        rep = L.validate(_sawtooth_env(active))
        assert rep.blocks["B6"].status == "REFUSED" and all(rep.blocks[b].blocked_by is None for b in BLK), active
    # a refusal BEFORE the studied block does not stop the chain that starts at the studied block
    rep = L.validate(_sawtooth_env("B7"))
    assert rep.blocks["B7"].runnable
