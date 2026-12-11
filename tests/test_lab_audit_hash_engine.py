"""AUDIT fix pass 1 (campaign C, 2026-11-30), finding RV-AUD-02 (MAJOR): the block hash must be COMPLETE with respect to the ENGINE configuration. SYNTHETIC; no production code touched.

The audit's test (c) (tests/test_lab_audit_controls.py::test_invalidation_matches_hash_brute_force) compares lab_core.invalidated_blocks with lab_core.changed_blocks only in the
activated CONTEXT state of each field, so a field that is INACTIVE (left out of the hash by its lab_core `when`) but still handed to the engine was never seen (RV-AUD-01:
if_chain.period_s). This file adds the missing relation, with an oracle independent of lab_core's hash payloads: the engine configuration lab_chain.build_scenario(state, 'B9')
(flattened exactly as the audit does, floats by float.hex: EXACT, no tolerance).

  For every lab_core.field_registry field, on the default scene of BOTH scales and on EVERY preset, WITHOUT any context, set the first legal non-default value (the audit's own candidate
  list); if an engine leaf consumed by block X changed, block X's hash must change (integrated mode: the hash chain then moves every later block). A failure = a cached result of X would
  be shown as CURRENT for a configuration the engine treats differently.
  A build that becomes REFUSED while no block hash moves is the same defect (a cached result shown as current for a configuration the engine refuses).

Leaf -> first consuming block (written from the engine object structure, ext_chain.Scenario / ExtendedMixerConfig / MotionSceneConfig, NOT from lab_core): waveform / generator spec /
phase model / phi0 -> B1; tx_config / antenna_config / A_in -> B2; scene c / delay model / targets / time base -> B3; target reflections and the E2 antenna factors -> B4 (B3 sees the TX
factor too: B4 is the weaker requirement); receive antenna / receive chain / Stage-4 noise -> B5; every other mixer leaf -> B6; IF spec -> B7; ADC and the masked-sample policy (applied by
lab_chain._compute_b8) -> B8; DSP steps -> B9. Only the integrated mode is checked: in the isolated mode a block sees CANONICAL upstream blocks by design (lab_core.canonical_state), so
an upstream engine leaf is not expected to move a downstream isolated hash.

RV-AUD-01 (MAJOR) is CLOSED (B1a, campaign C: lab_core.engine_view strips every INACTIVE field before each lab_chain builder, and lab_chain.build_if_spec hands IFSpec the period only
when initial_state == 'periodic'). History: the audit found that build_if_spec passed if_chain.period_s unconditionally, so an inactive leftover period changed the engine configuration
(a fresh B7 run REFUSED) while no block hash moved (stale-as-current). The field was excluded from the general test (KNOWN_OPEN) and pinned by two strict-xfail tests; B1a removed the
markers, and B2t (2026-11-30) removed the exclusion: if_chain.period_s is now checked by the general test like every other field, and the closed behaviour is asserted explicitly by
test_rv_aud_01_closed_an_inactive_period_never_reaches_the_engine_and_an_active_one_moves_b7 (both directions) and the two rv4 round-trip tests. KNOWN_OPEN is kept, EMPTY, as the
documented mechanism for a future open field (build_lab/AUDIT/make_matrix.py reads it); test_no_field_is_known_open pins that it is empty.
"""
from __future__ import annotations

import functools
import re

import pytest

import test_lab_audit_controls as T
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim.lab_core import LabRefusal

CONSUMER_RULES = (
    (r"^\.mixer\.scene\.(waveform|phase_model|phi0)", "B1"), (r"^\.generator", "B1"),
    (r"^\.mixer\.scene\.(tx_config|antenna_config|A_in)", "B2"),
    (r"^\.mixer\.scene\.targets\[\d+\]\.reflection", "B4"), (r"^\.antenna_factors", "B4"),
    (r"^\.mixer\.scene\.(targets|c$|delay_model)", "B3"), (r"^\.(fs_hz|n_samples|t0_s)$", "B3"),
    (r"^\.mixer\.(antenna|chain|stage4_noise)", "B5"), (r"^\.mixer\.", "B6"), (r"^\.mixer$", "B6"),
    (r"^\.if_spec", "B7"), (r"^\.adc", "B8"), (r"^\.masked_policy$", "B8"), (r"^\.dsp", "B9"),
    (r"^\.require_certified_bounds$", "B1"),                               # Scenario-level policy (ext_chain.Scenario: refuses the WHOLE run): the most conservative consumer, B1
    (r"^\.(<type>|name)$", None),                                          # the Scenario record type and its display name: no block consumes them
)

RV_AUD_01 = ("RV-AUD-01 (MAJOR, CLOSED by B1a): lab_chain hands the engine IFSpec.period_s only when if_chain.initial_state == 'periodic' (the lab_core 'when' of the field; "
             "lab_core.engine_view strips the inactive leftover before every builder): an inactive leftover period changes neither the engine configuration nor a block hash, an active "
             "period moves IFSpec.period_s and the B7 hash")
KNOWN_OPEN = {}                    # field key -> reason of a field excluded from the general test; EMPTY since RV-AUD-01 closed (pinned by test_no_field_is_known_open)
PERIOD = "if_chain.period_s"


def consumer(leaf: str):
    """(matched, block or None) of an engine configuration leaf."""
    for rx, b in CONSUMER_RULES:
        if re.search(rx, leaf):
            return True, b
    return False, None


def all_states() -> tuple:
    return tuple(L.default_state(s).with_mode("integrated") for s in L.SCALES) + tuple(L.preset_state(n).with_mode("integrated") for n in L.preset_names())


STATE_NAMES = tuple(st.name for st in all_states())
assert len(set(STATE_NAMES)) == len(STATE_NAMES), "state names must identify the parametrized states"


@functools.lru_cache(maxsize=None)
def _state(name: str) -> L.LabState:
    return next(st for st in all_states() if st.name == name)


def first_legal_edit(st: L.LabState, path: str):
    """(value, new state, new engine config or None, refusal or None) of the FIRST legal non-default candidate (the audit's candidates(), at most 6 tried, as the reviewer's
    rv3_hash_vs_engine.py), or None when no candidate is accepted by lab_core.set_field."""
    try:
        spec = U.control_spec(path, st)
    except LabRefusal:
        return None
    cur = L.get_field(st, path)
    rail = spec.slider if spec.widget == "slider" else None
    for v in T.candidates(spec, cur, rail)[:6]:
        if v == cur:
            continue
        try:
            new = L.set_field(st, path, v)
        except LabRefusal:
            continue
        cfg, ref = T.engine_config(new)
        return v, new, cfg, ref
    return None


def stale_cases(st: L.LabState, paths) -> tuple:
    """(path, value, problem) of every edit of `paths` whose engine configuration moves (or becomes refused) while the hash of its first consuming block does not."""
    base_cfg, base_ref = T.engine_config(st)
    assert base_ref is None, f"{st.name}: the unedited state is refused {base_ref}: the relation cannot be checked"
    out, n_moved = [], 0
    for path in paths:
        e = first_legal_edit(st, path)
        if e is None:
            continue
        v, new, cfg, ref = e
        chg = set(L.changed_blocks(st, new))
        if cfg is None:
            if not chg:
                out.append((path, v, f"the engine configuration becomes REFUSED {ref} while no block hash changes"))
            continue
        diff = T.leaf_diff(base_cfg, cfg)
        if not diff:
            continue
        n_moved += 1
        need = set()
        for d in diff:
            ok, b = consumer(d)
            assert ok, f"engine leaf {d} has no consumer rule (extend CONSUMER_RULES from the engine object structure)"
            if b is not None:
                need.add(b)
        first = min(need, key=L.BLOCKS.index) if need else None
        if first is not None and first not in chg:
            out.append((path, v, f"engine leaves of {first} changed {T.compress(diff)[:6]} but the changed blocks are {sorted(chg)} (stale-as-current)"))
    return tuple(out), n_moved


def edit_paths(st: L.LabState) -> tuple:
    """Every registry field except the target display id / name (never handed to the engine, the target editor's labels)."""
    return tuple(p for p in L.field_registry(st) if not (p.startswith("targets[") and p.rsplit(".", 1)[1] in ("id", "name")))


def test_every_engine_leaf_has_a_consumer_rule():
    """The leaf -> block rules cover every leaf of every state's engine configuration (an unknown leaf would be silently unchecked)."""
    unknown = set()
    for st in all_states():
        cfg, ref = T.engine_config(st)
        assert ref is None, (st.name, ref)
        unknown |= {k for k in cfg if not consumer(k)[0]}
    assert not unknown, sorted(unknown)


@pytest.mark.parametrize("name", STATE_NAMES)
def test_an_engine_change_moves_the_hash_of_its_consuming_block(name):
    st = _state(name)
    paths = [p for p in edit_paths(st) if T.fkey(p) not in KNOWN_OPEN]
    assert PERIOD in paths                                                      # B2t: RV-AUD-01 closed, the period is checked here like every other field
    probs, n_moved = stale_cases(st, paths)
    assert n_moved > 0, f"{name}: no edit moved the engine configuration (vacuous)"
    assert not probs, probs


def test_no_field_is_known_open():
    """RV-AUD-01 was the only KNOWN_OPEN field; it is closed (B1a), so no field is excluded from the general relation."""
    assert KNOWN_OPEN == {}


def test_rv_aud_01_closed_an_inactive_period_never_reaches_the_engine_and_an_active_one_moves_b7():
    """The closed behaviour of RV-AUD-01, both directions (oracle: the engine configuration lab_chain.build_scenario, flattened EXACTLY, and lab_core.changed_blocks):
    (1) on EVERY state (the default scenes and every preset) where if_chain.period_s is INACTIVE, the audit's first legal edit of the period leaves the engine configuration identical
        and moves no block hash (the 26 '_if' / edusim presets with initial_state 'rest' were the stale-as-current cases before B1a);
    (2) on every state where the period is ACTIVE (presets with initial_state 'periodic'), the same edit moves the B7 hash and, when the configuration builds, IFSpec.period_s to exactly
        the edited value; and in the audit CONTEXT of each scale (IF chain on, initial_state 'periodic', static targets, period = T_rep) the edit moves IFSpec.period_s only, and the
        hashes of B7 and of every later block (integrated mode)."""
    n_inactive = n_active = 0
    for st in all_states():
        base_cfg = T.engine_config(st)[0]
        e = first_legal_edit(st, PERIOD)
        assert e is not None, st.name
        v, new, cfg, ref = e
        assert L.get_field(new, PERIOD) == v, st.name
        chg = L.changed_blocks(st, new)
        if not U._is_active(st, PERIOD)[0]:
            assert ref is None and cfg == base_cfg, f"{st.name}: an INACTIVE period changed the engine configuration ({ref})"
            assert chg == (), (st.name, chg)
            n_inactive += 1
        else:
            assert "B7" in chg, (st.name, chg)
            if cfg is not None:
                assert T.leaf_diff(base_cfg, cfg) == (".if_spec.period_s",) and cfg[".if_spec.period_s"] == float(v).hex(), st.name
            n_active += 1
    assert n_inactive + n_active == len(STATE_NAMES) >= 58 and n_inactive >= 26 and n_active >= 1, (n_inactive, n_active)
    for scale in L.SCALES:
        spec = next(s for sc, s in T.all_controls(scale) if sc == "S7" and s.path == PERIOD)
        case = T.make_case(scale, "S7", spec)
        assert U._is_active(case.base, PERIOD)[0] and case.build_refusal is None
        assert case.diff == (".if_spec.period_s",), case.diff
        assert C.build_if_spec(case.new).period_s == case.value != C.build_if_spec(case.base).period_s
        a, b = case.base.with_mode("integrated"), case.new.with_mode("integrated")
        assert set(L.changed_blocks(a, b)) == set(L.BLOCKS[L.BLOCKS.index("B7"):]), L.changed_blocks(a, b)


RV4_PRESET = "ref_cw_real_multi_lab_if"


def _rv4_states():
    """The reviewer's rv4 round trip: initial_state 'periodic' + period 1 ms, then back to 'rest' (the period stays in the state, INACTIVE)."""
    st = L.preset_state(RV4_PRESET)
    assert st.if_chain.enabled and st.if_chain.initial_state == "rest" and st.if_chain.period_s is None
    s2 = L.set_field(L.set_fields(st, {"if_chain.initial_state": "periodic", "if_chain.period_s": 1.0e-3}), "if_chain.initial_state", "rest")
    return st, s2


def test_rv4_round_trip_leaves_the_hash_and_validation_unchanged():
    """The hash side of RV-AUD-01 (by design: an inactive field is not hashed) and the validation side (nothing REFUSED): unchanged by the B1a fix, which acted on the engine side."""
    st, s2 = _rv4_states()
    assert s2.if_chain.period_s == 1.0e-3 and not U._is_active(s2, "if_chain.period_s")[0]
    assert L.block_hashes(st) == L.block_hashes(s2) and L.changed_blocks(st, s2) == ()
    assert not [f for f in L.validate(s2).findings if f.status == "REFUSED"]


def test_rv4_round_trip_hands_the_engine_the_same_configuration():
    """Equal hashes must mean an equal engine configuration and an equal fresh B7 result (before B1a: IFSpec.period_s None -> 0.001 and B7 EVALUATED -> REFUSED, parameter 'ValueError';
    since B1a: IFSpec.period_s None on both sides and the same EVALUATED B7)."""
    st, s2 = _rv4_states()
    assert C.build_if_spec(s2).period_s == C.build_if_spec(st).period_s is None
    assert T.engine_config(s2) == T.engine_config(st)
    a, b = C.run_chain(st, "B7").blocks["B7"], C.run_chain(s2, "B7").blocks["B7"]
    assert a.status == "EVALUATED"
    assert (b.status, [r.parameter for r in b.reasons]) == (a.status, [r.parameter for r in a.reasons])
