"""B1a fix pass 1 (B1a-REV-01, campaign C, 2026-11-30): the leftover relation on the RAW builders. SYNTHETIC; laboratory values are EXAMPLES.

Why a second variant. tests/test_lab_b1a_inactive.py runs the builders WITH lab_core.engine_view active: every builder receives the state with each INACTIVE field reset to its
declared default, so for the builder outputs the relation 'an inactive leftover changes nothing' is true by construction. It cannot see a builder (or a registry `when`) that
genuinely NEEDS a field the registry declares inactive: engine_view would silently hand that builder the declared default instead of the user's value, and the control would be
without effect while the hash and the widgets say otherwise.

This file disables engine_view (monkeypatched to the identity; lab_chain looks it up at call time, in the builder decorator and in ChainRunner) and repeats the relation on the
RAW builders: for EVERY registry field with a `when`, in every state where it is inactive (2 default scenes + every preset, integrated mode, plus a context built from the registry
on both scales), a legal leftover must change no flattened builder output. A difference means the builder reads a field the registry calls inactive: either the registry `when` is
too narrow (a real control the hash ignores) or the builder lacks its own gate (the RV-AUD-01 shape). Non-vacuity: the same relation flags a builder with the HEAD (pre-B1a) leak
of if_chain.period_s (test below; mutants M14 / M15 of build_lab/B1a/mutation.py).

Oracles (independent of the code under test): inactivity from the registry's own `when` metadata evaluated with lab_core.get_field (not engine_view / is_active); builder outputs
flattened by the AUDIT's exact `flat` (floats by float.hex, arrays by SHA-256). EXACT comparison, no tolerance.
"""
from __future__ import annotations

import dataclasses

import pytest

import test_lab_audit_controls as T
import test_lab_b1a_inactive as I
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

# every lab_chain builder that hands lab values to an engine object, looked up on the module AT CALL TIME (so a monkeypatched builder is the one exercised); the union of
# tests/test_lab_b1a_inactive.BUILDERS and the reviewer's probe build_lab/B1a/verify/rev_raw_builders.py
RAW_BUILDERS = {
    "build_scenario": lambda s: C.build_scenario(s, "B9"),
    "build_scene_b3": lambda s: C.build_scene(s, rx_factors=False),
    "build_if_spec": lambda s: C.build_if_spec(s),
    "build_if_chain": lambda s: C.build_if_chain(s),
    "build_adc_spec": lambda s: C.build_adc_spec(s),
    "build_dsp_steps": lambda s: C.build_dsp_steps(s),
    "build_mixer_parts": lambda s: (C.build_receive_antenna(s), C.build_receive_chain(s), C.build_stage4_noise(s), C.build_noise_insertion(s), C.build_leakage(s)),
    "patterns": lambda s: (C.tx_pattern(s), C.rx_pattern(s), C.placed_antenna(s, "tx"), C.placed_antenna(s, "rx"), C.effective_plf(s)),
    "waveform": lambda s: C.build_waveform(s),
    "time_base": lambda s: C.time_base(s),
    "masked_policy": lambda s: C.masked_policy_of(s),
    "truth": lambda s: C.truth_of(s),
    "geometry": lambda s: (C.target_antenna_geometry(s, "tx"), C.target_antenna_geometry(s, "rx")),
    "sfcw_plan": lambda s: C.sfcw_plan_of(s),
    "generator_spec": lambda s: C._generator_spec(s, C.build_waveform(s)),
}


def raw_signature(st: L.LabState) -> dict:
    return {k: I._flat_or_refusal(f, st) for k, f in RAW_BUILDERS.items()}


@pytest.fixture
def raw(monkeypatch):
    """engine_view disabled: every builder and every block computation receives the state exactly as the user holds it."""
    monkeypatch.setattr(L, "engine_view", lambda s: s)
    st = I._rv4()[1]
    assert L.inactive_leftovers(st) == ("if_chain.period_s",)            # precondition: a real leftover exists ...
    probe = C._engine_input(lambda s: s)
    assert probe(st) is st                                                  # ... and the decorator now passes it through untouched (the patch is effective)
    return {}                                                               # per-test cache of base signatures (computed under the patch only)


def raw_problems(st: L.LabState, path: str, cache: dict) -> list:
    """Raw builder outputs that move under one legal leftover of the INACTIVE field `path` of `st` (empty: none)."""
    assert I.registry_inactive(st, path), (st.name, path)
    e = I.make_leftover(st, path)
    if e is None:
        return []
    v, new = e
    k = st.to_json()
    if k not in cache:
        cache[k] = raw_signature(st)
    a, b = cache[k], raw_signature(new)
    out = []
    for name in RAW_BUILDERS:
        if a[name] != b[name]:
            diff = T.leaf_diff(a[name][1], b[name][1]) if a[name][0] == b[name][0] == "ok" else (a[name][:2], b[name][:2])
            out.append(f"{path} = {v!r}: RAW {name} changed {diff if not isinstance(diff, tuple) or len(diff) < 8 else diff[:8]}")
    return out


@pytest.mark.parametrize("key", I.GATED)
def test_no_raw_builder_reads_a_field_the_registry_declares_inactive(raw, key):
    contexts = [st for st in I._states() if any(I.registry_inactive(st, p) for p in I.concrete(st, key))]
    built = [d for d in (I.deactivated(s, key) for s in L.SCALES) if d is not None]
    assert built, f"{key}: no context in which it is inactive could be built"
    probs, n = [], 0
    for st in contexts + built:
        for p in I.concrete(st, key):
            if not I.registry_inactive(st, p):
                continue
            n += 1
            probs += [f"{st.name}: {x}" for x in raw_problems(st, p, raw)]
    assert n > 0, f"{key}: vacuous"
    assert not probs, probs


def test_the_raw_relation_detects_the_head_leak_of_the_period(raw, monkeypatch):
    """Non-vacuity of the probe: a build_if_spec that hands IFSpec the period unconditionally (the HEAD, pre-B1a, behaviour) is flagged on the rv4 leftover state, while the
    corrected builder is not. The defective builder is built here from the real one (only period_s differs), so the detection rests on the relation, not on a fixture value."""
    real = C.build_if_spec

    def leaky(state):
        spec = real(state)
        p = state.if_chain.period_s
        return spec if spec is None or p is None else dataclasses.replace(spec, period_s=p)

    st, _ = I._rv4()
    assert I.registry_inactive(st, "if_chain.period_s") and st.if_chain.period_s is None
    assert raw_problems(st, "if_chain.period_s", {}) == []
    monkeypatch.setattr(C, "build_if_spec", leaky)
    flagged = raw_problems(st, "if_chain.period_s", {})
    assert any("RAW build_if_spec changed" in x for x in flagged), flagged
    assert any("RAW build_scenario changed" in x for x in flagged), flagged   # build_scenario reaches build_if_spec through the module global, as in the real chain
