"""B1a (campaign C, 2026-11-30): RV-AUD-01 fixed at the cause. SYNTHETIC; laboratory values are EXAMPLES.

An INACTIVE field (its lab_core registry `when` is not satisfied) is left out of the block hash; it must therefore NEVER reach an engine object, otherwise a cached result is shown
CURRENT for a configuration the engine treats differently (RV-AUD-01: if_chain.period_s after initial_state 'periodic' -> 'rest'). lab_chain now hands every builder and every block
computation `lab_core.engine_view(state)` (inactive fields at their declared default) and build_if_spec passes period_s only while it is active.

Oracles (independent of the code under test):
  * inactivity: the registry's own `when` metadata (lab_core.field_registry(...).when) evaluated here on lab_core.get_field values (not lab_core.engine_view / is_active);
  * the engine configuration: lab_chain.build_scenario(state, 'B9') and the standalone builders, flattened by the AUDIT's `flat` (floats by float.hex, arrays by SHA-256): EXACT,
    no tolerance (a leftover must change NOTHING);
  * the block hashes: lab_core.block_hashes (EXACT string equality).
Generic relation, for EVERY registry field that has a `when` condition, in EVERY state where it is inactive (the two default scenes and all 56 presets, integrated mode) plus a
context built here in which it is inactive (both scales): a legal leftover value other than the current one changes neither the engine configuration nor any block hash nor the
lab_core.validate findings / block statuses (a REFUSED block is cached under its hash too), and the field stays inactive. Fields without a `when` are always active (asserted): the relation is vacuous for them.
"""
from __future__ import annotations

import dataclasses
import functools
from types import MappingProxyType

import numpy as np
import pytest

import test_lab_audit_controls as T
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim.lab_core import LabRefusal


def all_states() -> tuple:
    return tuple(L.default_state(s).with_mode("integrated") for s in L.SCALES) + tuple(L.preset_state(n).with_mode("integrated") for n in L.preset_names())


@functools.lru_cache(maxsize=None)
def _states():
    return all_states()


_REG = {}


def reg(st: L.LabState) -> dict:
    """lab_core.field_registry of `st` (it depends only on the target ids; cached per id tuple)."""
    k = tuple(t.id for t in st.targets.targets)
    if k not in _REG:
        _REG[k] = L.field_registry(st)
    return _REG[k]


def registry_inactive(st: L.LabState, path: str) -> bool:
    """True when `path` is INACTIVE in `st` by the registry metadata alone (every `when` attribute read with lab_core.get_field)."""
    info = reg(st)[path]
    prefix = path.rsplit(".", 1)[0]
    return not all(L.get_field(st, f"{prefix}.{a}") in vals for a, vals in info.when)


def declared_default(path: str):
    """The dataclass default of a field path (the value lab_core.engine_view must put in an inactive field)."""
    head, name = path.rsplit(".", 1)
    cls = L.TargetSpec if head.startswith("targets[") else (L.RecordParams if head == "record" else L.BLOCK_CLASSES[head])
    return next(f.default for f in dataclasses.fields(cls) if f.name == name)


def gated_keys() -> tuple:
    """Every registry field (targets as 'target.<field>') that carries a `when` condition."""
    return tuple(sorted({T.fkey(p) for p, i in reg(L.default_state("lab_class_example")).items() if i.when}))


GATED = gated_keys()


def concrete(st: L.LabState, key: str) -> tuple:
    """The concrete paths of a field key in `st` (one per target for 'target.<field>')."""
    if key.startswith("target."):
        return tuple(f"targets[{t.id}].{key.split('.', 1)[1]}" for t in st.targets.targets)
    return (key,)


def leftover_candidates(info, cur) -> list:
    """Legal-looking values other than `cur`, in order of preference (registry kind / bounds / choices only)."""
    if info.kind == "bool":
        return [not cur]
    if info.choices:
        return [c for c in info.choices if c != cur]
    out = []
    if info.kind == "int":
        base = [] if cur is None else [cur + 1, cur - 1, 2 * cur]
        out = base + [1, 2, 3, 8, 64]
        out += [x for x in (info.lo, info.hi) if x is not None]
        return [int(v) for v in out if v != cur]
    if cur not in (None, 0.0):
        out += [cur * 1.25, cur * 0.8, -cur]
    out += [0.5, 1.0e-3, 1.0, 0.1, 10.0, 1.0e-6, 100.0, -0.5]
    return [float(v) for v in out if v != cur]


def make_leftover(st: L.LabState, path: str):
    """(value, new state) of the first legal leftover accepted by lab_core.set_field, or None."""
    info = reg(st)[path]
    cur = L.get_field(st, path)
    for v in leftover_candidates(info, cur):
        try:
            return v, L.set_field(st, path, v)
        except LabRefusal:
            continue
    return None


def deactivated(scale: str, key: str):
    """A state of `scale` in which the field `key` is INACTIVE: its FIRST satisfiable `when` attribute moved to a value outside the allowed set (a context built from the registry)."""
    st = L.default_state(scale).with_mode("integrated")
    path = concrete(st, key)[0]
    if registry_inactive(st, path):
        return st
    info = reg(st)[path]
    prefix = path.rsplit(".", 1)[0]
    for a, vals in info.when:
        ap = f"{prefix}.{a}"
        ai = reg(st)[ap]
        opts = [not L.get_field(st, ap)] if ai.kind == "bool" else [c for c in (ai.choices or ()) if c not in vals]
        for v in opts:
            try:
                new = L.set_field(st, ap, v)
            except LabRefusal:
                continue
            if registry_inactive(new, path):
                return new
    return None


def _flat_or_refusal(fn, st):
    try:
        return ("ok", T.flat(fn(st)))
    except LabRefusal as exc:
        return ("refused", str(getattr(exc, "parameter", "")), str(exc))
    except (ValueError, TypeError, ArithmeticError, AttributeError, KeyError) as exc:
        return ("unnamed", type(exc).__name__, str(exc))


# every builder that hands lab values to an engine object (each one decorated in lab_chain); flattened with the AUDIT's exact `flat`
BUILDERS = {
    "build_scenario": lambda s: C.build_scenario(s, "B9"),
    "build_scene_b3": lambda s: C.build_scene(s, rx_factors=False),
    "build_if_spec": C.build_if_spec,
    "build_if_chain": C.build_if_chain,
    "build_adc_spec": C.build_adc_spec,
    "build_dsp_steps": C.build_dsp_steps,
    "build_mixer_parts": lambda s: (C.build_receive_antenna(s), C.build_receive_chain(s), C.build_stage4_noise(s), C.build_noise_insertion(s), C.build_leakage(s)),
    "patterns": lambda s: (C.tx_pattern(s), C.rx_pattern(s), C.placed_antenna(s, "tx"), C.placed_antenna(s, "rx"), C.effective_plf(s)),
    "waveform": C.build_waveform,
    "time_base": C.time_base,
    "masked_policy": C.masked_policy_of,
}


def engine_signature(st: L.LabState) -> dict:
    return {k: _flat_or_refusal(f, st) for k, f in BUILDERS.items()}


_BASE = {}


def base(st: L.LabState) -> tuple:
    """(block hashes, engine signature) of an unedited context state (cached by its JSON)."""
    k = st.to_json()
    if k not in _BASE:
        _BASE[k] = (L.block_hashes(st), engine_signature(st), validation_signature(st))
    return _BASE[k]


def validation_signature(st: L.LabState) -> tuple:
    """(findings as (id, block, status, parameter, expected_run, informational), block statuses) of lab_core.validate: a REFUSED block result is cached under the block hash by
    ChainRunner, so the validation must not depend on an inactive leftover either."""
    rep = L.validate(st)
    return (tuple(sorted((f.id, f.block, f.status, str(f.parameter), str(f.expected_run), bool(f.informational)) for f in rep.findings)),
            tuple(rep.status_of(b) for b in L.BLOCKS))


def check_leftover(st: L.LabState, path: str) -> list:
    """Problems of one leftover edit of an INACTIVE field (empty: none)."""
    assert registry_inactive(st, path), (st.name, path)
    e = make_leftover(st, path)
    if e is None:
        return []
    v, new = e
    probs = []
    h0, a, val0 = base(st)
    if not registry_inactive(new, path):
        probs.append(f"{path} = {v!r} became active")
    if L.block_hashes(new) != h0:
        probs.append(f"{path} = {v!r}: block hashes moved {L.changed_blocks(st, new)}")
    if validation_signature(new) != val0:
        probs.append(f"{path} = {v!r}: lab_core.validate findings / block statuses changed")
    b = engine_signature(new)
    for k in BUILDERS:
        if a[k] != b[k]:
            diff = T.leaf_diff(a[k][1], b[k][1]) if a[k][0] == b[k][0] == "ok" else (a[k][:2], b[k][:2])
            probs.append(f"{path} = {v!r}: {k} changed {diff if not isinstance(diff, tuple) or len(diff) < 8 else diff[:8]}")
    return probs


# ====================================================================================================== registry facts the relation rests on
def test_fields_without_a_when_are_always_active():
    """The relation is vacuous for a field without a `when`: such a field is active in every state (lab_ui-independent check of the registry)."""
    for st in _states():
        for p, i in reg(st).items():
            if not i.when:
                assert not registry_inactive(st, p)


def test_engine_view_resets_exactly_the_inactive_leftovers_and_keeps_the_hash():
    """engine_view: the same object without leftovers; otherwise every changed field is an inactive one now at its declared default, nothing else moves, the hash and the active
    field set are unchanged, and it is idempotent. The leftover stays in the user's state (and in its JSON)."""
    seen = 0
    for st in _states():
        st2 = L.set_fields(st, {"if_chain.initial_state": "periodic", "if_chain.period_s": 1.0e-3}) if st.if_chain.enabled else st
        st2 = L.set_field(st2, "if_chain.initial_state", "rest") if st.if_chain.enabled else st2
        for s in (st, st2):
            ev = L.engine_view(s)
            left = L.inactive_leftovers(s)
            if not left:
                assert ev is s, s.name
                continue
            seen += 1
            fa, fb = L.to_flat(s), L.to_flat(ev)
            moved = {k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k)}
            assert moved == set(left), (s.name, moved, left)
            for p in left:
                assert registry_inactive(s, p) and reg(s)[p].when
                dflt = declared_default(p)
                assert L.get_field(ev, p) is dflt or (type(L.get_field(ev, p)) is type(dflt) and L.get_field(ev, p) == dflt), p
            assert L.block_hashes(ev) == L.block_hashes(s), s.name
            assert all(getattr(ev, a).active_names() == getattr(s, a).active_names() for a in list(L.BLOCK_CLASSES) + ["record"] if a != "targets")
            assert L.engine_view(ev) is ev
            assert L.LabState.from_json(s.to_json()) == s                  # the leftover survives the JSON round trip of the USER state (unchanged behaviour)
    assert seen >= 20, seen                                                 # non-vacuous: the two default-scene / CW leftovers plus every '_if' round trip


def test_engine_view_refuses_a_non_state_by_name():
    with pytest.raises(LabRefusal) as ei:
        L.engine_view({"not": "a state"})
    assert ei.value.parameter == "state"


# ====================================================================================================== the generic relation
@pytest.mark.parametrize("key", GATED)
def test_an_inactive_leftover_changes_neither_the_engine_configuration_nor_the_hash(key):
    contexts = [st for st in _states() if any(registry_inactive(st, p) for p in concrete(st, key))]
    built = [d for d in (deactivated(s, key) for s in L.SCALES) if d is not None]
    contexts += built
    assert built, f"{key}: no context in which it is inactive could be built"
    probs, n = [], 0
    for st in contexts:
        for p in concrete(st, key):
            if not registry_inactive(st, p):
                continue
            n += 1
            probs += [f"{st.name}: {x}" for x in check_leftover(st, p)]
    assert n > 0, f"{key}: vacuous"
    assert not probs, probs


def test_the_generic_relation_covers_every_gated_field():
    reg_keys = {T.fkey(p) for st in _states() for p, i in reg(st).items() if i.when}
    assert set(GATED) == reg_keys and len(GATED) >= 80, len(GATED)


# ====================================================================================================== RV-AUD-01 itself (the reviewer's rv4 round trip, real run)
RV4 = ("ref_cw_real_multi_lab_if", 1.0e-3)


def _rv4():
    st = L.preset_state(RV4[0]).with_mode("integrated")
    s2 = L.set_field(L.set_fields(st, {"if_chain.initial_state": "periodic", "if_chain.period_s": RV4[1]}), "if_chain.initial_state", "rest")
    return st, s2


def test_rv4_leftover_period_never_reaches_ifspec_and_the_fresh_run_equals_the_clean_run():
    st, s2 = _rv4()
    assert s2.if_chain.period_s == RV4[1] and L.inactive_leftovers(s2) == ("if_chain.period_s",)
    assert C.build_if_spec(s2).period_s is None and C.build_if_spec(st).period_s is None
    assert C.build_if_spec.__wrapped__(s2).period_s is None                 # the builder's OWN gate (f.is_active('period_s')), without the engine-view decorator
    a, b = C.run_chain(st, "B7").blocks["B7"], C.run_chain(s2, "B7").blocks["B7"]
    assert a.status == b.status == "EVALUATED"
    assert a.state_hash == b.state_hash
    assert set(a.arrays) == set(b.arrays) and all(np.array_equal(a.arrays[k], b.arrays[k], equal_nan=True) for k in a.arrays)   # EXACT: the same engine call
    assert {k: (d.value, d.status) for k, d in a.derived.items()} == {k: (d.value, d.status) for k, d in b.derived.items()}


def test_an_active_period_still_reaches_ifspec():
    """Non-vacuous: the gate passes the period while initial_state is 'periodic' (the hash then carries it too)."""
    st, _ = _rv4()
    on = L.set_fields(st, {"if_chain.initial_state": "periodic", "if_chain.period_s": RV4[1]})
    assert C.build_if_spec(on).period_s == RV4[1]
    assert "B7" in L.changed_blocks(st, on)


def test_the_cache_of_the_clean_state_serves_the_leftover_state_with_an_equal_result():
    """The scenario of RV-AUD-01 with ONE runner (the cache shared): the cached B7 result is reused for the leftover state, and it is the result a fresh run gives."""
    st, s2 = _rv4()
    r = C.ChainRunner()
    a = r.run(st, "B7").blocks["B7"]
    b = r.run(s2, "B7")
    assert "B7" in b.reused and b.blocks["B7"] is a
    fresh = C.run_chain(s2, "B7").blocks["B7"]
    assert fresh.status == a.status == "EVALUATED" and all(np.array_equal(fresh.arrays[k], a.arrays[k], equal_nan=True) for k in a.arrays)


def test_the_if_bound_reference_cell_ignores_inactive_leftovers():
    """lab_core.if_bound_reference_differences (the R-IF-BOUND-TOLERANCE prediction) compares what reaches the engine: an inactive leftover is not a difference, an active edit is."""
    st = L.preset_state("ref_sawtooth_iq_single_scaled_if")
    assert L.if_bound_reference_differences(st) == ()
    left = L.set_field(L.set_fields(st, {"if_chain.initial_state": "periodic", "if_chain.period_s": 0.01225}), "if_chain.initial_state", "rest")
    left = L.set_field(left, "tx.pattern_width_m", 3.0)
    # B2p: the scaled preset itself holds the rule's 2 m in its three INACTIVE TX apertures (leftovers vs the declared default 0.22 m; reset by engine_view, hashes unchanged), so the
    # exact tuple (registry order, measured) lists them before the period; the edited tx.pattern_width_m (3.0) is among them. (B2x had added the three RX apertures; B2x fix pass 3
    # gated the receive side again, B2x-REV-01, so they hold the declared 0.22 m and are no leftovers.)
    # K1 (researcher decision G-02, 2026-12-01): the B2p rule is withdrawn, the scaled preset holds the declared 0.22 m again, so it has NO leftover; the edited
    # tx.pattern_width_m (3.0) is the only TX leftover of `left`, before the period (registry order). Same claim, the preset's own rows removed.
    assert L.inactive_leftovers(st) == ()
    assert L.inactive_leftovers(left) == ("tx.pattern_width_m", "if_chain.period_s") and left.tx.pattern_width_m == 3.0
    assert L.if_bound_reference_differences(left) == ()
    assert L.if_bound_reference_differences(L.set_field(st, "if_chain.gain_v", 2.0)) == ("if_chain",)
    assert L.if_bound_reference_differences(L.set_field(st, "tx.pattern", "circular_aperture")) == ("tx",)


# ====================================================================================================== the run path sees the engine view
def test_every_block_computation_receives_the_engine_view(monkeypatch):
    st = L.default_state("scaled_educational").with_mode("integrated")
    st = L.set_fields(st, {"if_chain.period_s": 2.0e-3, "mixer.leak_amplitude_v": 2.0e-3, "tx.pattern_width_m": 3.0})
    left = L.inactive_leftovers(st)
    assert {"if_chain.period_s", "mixer.leak_amplitude_v", "tx.pattern_width_m"} <= set(left), left
    seen = {}
    table = dict(C._COMPUTE)
    for b in ("B1", "B2"):
        def spy(state, _orig=table[b], _b=b, **kw):
            seen[_b] = state
            return _orig(state, **kw)
        table[b] = spy
    monkeypatch.setattr(C, "_COMPUTE", MappingProxyType(table))
    run = C.run_chain(st, "B2")
    assert run.status("B1") == run.status("B2") == "EVALUATED"
    assert set(seen) == {"B1", "B2"} and all(L.inactive_leftovers(s) == () for s in seen.values())
    assert all(L.block_hashes(s) == L.block_hashes(st) for s in seen.values())


def test_the_decorator_hands_the_builder_the_engine_view():
    """The mechanism itself (a probe builder decorated like the lab_chain builders): it receives a state without inactive leftovers and with the same hashes; a state without
    leftovers is passed as the SAME object; a non-state argument is passed through untouched."""
    probe = C._engine_input(lambda s, *a, **k: (s, a, k))
    st, s2 = _rv4()
    seen, a, k = probe(s2, 1, x=2)
    assert (a, k) == ((1,), {"x": 2}) and L.inactive_leftovers(seen) == () and L.block_hashes(seen) == L.block_hashes(s2) and seen.if_chain.period_s is None
    assert probe(st)[0] is st and probe("not a state")[0] == "not a state"


def test_every_engine_builder_is_decorated():
    names = ("build_waveform", "tx_pattern", "rx_pattern", "tx_antenna", "rx_antenna", "placed_antenna", "target_antenna_geometry", "effective_plf", "build_target_specs",
             "build_scene", "build_receive_antenna", "build_receive_chain", "build_stage4_noise", "build_noise_insertion", "build_mixer_config", "build_leakage", "build_if_chain",
             "build_if_spec", "build_adc_spec", "_generator_spec", "sfcw_plan_of", "build_dsp_steps", "masked_policy_of", "build_scenario", "time_base",
             "echo_envelope_window", "truth_of")
    assert [n for n in names if not getattr(getattr(C, n), "engine_input", False)] == []
    assert not getattr(C.design_if_chain, "engine_input", False)            # the documented exception: the scope-7 preview of a DISABLED chain's controls (no run, no B7 result)


# ====================================================================================================== a refusal names the lab field
@pytest.mark.parametrize("message, want", [
    ("initial_state 'rest' takes no x0, x0_bound_v or period_s", "if_chain.initial_state"),
    ("period_s must be a real number for a periodic initial state", "if_chain.period_s"),
    ("something the lab cannot attribute", "if_chain"),
])
def test_an_unnamed_engine_refusal_is_reported_with_the_lab_field(monkeypatch, message, want):
    st, _ = _rv4()

    def boom(state, **kw):
        raise ValueError(message)
    monkeypatch.setattr(C, "_COMPUTE", MappingProxyType(dict(C._COMPUTE, B7=boom)))
    b7 = C.run_chain(st, "B7").blocks["B7"]
    assert b7.status == "REFUSED" and [r.parameter for r in b7.reasons] == [want]
    assert want in L.field_registry(st) or want in L.BLOCK_CLASSES
    assert b7.reasons[0].source == "engine: ValueError"                   # the class stays visible as the SOURCE, never as the parameter
    with pytest.raises(LabRefusal) as ei:
        C.ChainRunner().run(st, "B7", raise_on_refusal=True)
    assert ei.value.parameter == want


def test_a_refusal_that_names_its_parameter_keeps_it():
    exc = LabRefusal("if_spec.output_tolerance_v", "x")
    assert C.lab_field_of("B7", exc) == "if_spec.output_tolerance_v"
    assert C.lab_field_of("B8", ValueError("n_bits too large")) == "adc.n_bits"
    assert C.lab_field_of("B1", ZeroDivisionError("division by zero")) == "generator"
    assert C.lab_field_of("B4", ValueError("range_m below zero")) == "targets.range_m"        # the 'targets.<field>' convention of lab_core (the target is not known to the engine)
