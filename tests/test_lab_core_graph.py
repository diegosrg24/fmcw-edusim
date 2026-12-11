"""A0a -- the block dependency graph of fmcwsim/lab_core.py: the hashing invalidation matrix (EVERY field of every block flips exactly the expected blocks, in both modes,
against an expectation written independently in tests/test_lab_core_common.py), inactive / display-only / disabled-target fields, determinism, the ResultCache stale logic and the
LabStore. SYNTHETIC; no engine run (hashes are pure functions of the state)."""
import dataclasses
import json
import subprocess
import sys

import pytest

import test_lab_core_common as T
from fmcwsim import lab_core as L

MODES = ("integrated", "isolated")
REG = L.field_registry(T.two_target_state())


def _hashes(state):
    return L.block_hashes(state)


def _moved(a, b):
    ha, hb = _hashes(a), _hashes(b)
    return tuple(k for k in T.BLK if ha[k] != hb[k])


def test_registry_covers_every_dataclass_field():
    """Every dataclass field of every block (and of a target and the record) is in the registry, with metadata (unit, fmcw mapping, doc)."""
    paths = set(REG)
    for attr, cls in L.BLOCK_CLASSES.items():
        if attr == "targets":
            continue
        for f in dataclasses.fields(cls):
            assert f"{attr}.{f.name}" in paths
    for f in dataclasses.fields(L.RecordParams):
        assert f"record.{f.name}" in paths
    for t in ("t1", "t2"):
        for f in dataclasses.fields(L.TargetSpec):
            assert f"targets[{t}].{f.name}" in paths
    expected = sum(len(dataclasses.fields(c)) for a, c in L.BLOCK_CLASSES.items() if a != "targets") + len(dataclasses.fields(L.RecordParams)) + 2 * len(dataclasses.fields(L.TargetSpec))
    assert len(paths) == expected and expected > 140
    for p, info in REG.items():
        assert info.fmcw, p
        assert info.doc, p
        assert info.unit, p


@pytest.mark.parametrize("mode", MODES)
def test_every_active_field_flips_exactly_the_expected_blocks(mode):
    """THE HASHING INVALIDATION MATRIX: for every field of the registry, in a state where the field is active, a changed value moves exactly the hashes of the blocks the
    independent oracle names (integrated: B_k ... B9, local view fields B_k only; isolated: B_k only; the shared scene B3 ... B9; display-only fields nothing). The static
    `invalidated_blocks` equals that set."""
    n = 0
    for path, info in REG.items():
        meta = info and (L.TargetSpec.specs()[info.name] if path.startswith("targets[") else
                         (L.RecordParams.specs()[info.name] if path.startswith("record.") else L.BLOCK_CLASSES[path.split(".")[0]].specs()[info.name]))
        s0 = T.activate(T.two_target_state(mode), path, meta)
        s1 = T.change_value(s0, path, meta)
        want = T.expected_changed(path, meta, mode, s0)
        got = _moved(s0, s1)
        assert got == want, f"{mode} {path}: moved {got}, expected {want}"
        if path.startswith("adc.") and path.split(".")[1] in ("enabled",) + T.TIMEBASE_ADC:
            assert set(want) <= set(L.invalidated_blocks(path, mode)), path           # conservative: whether the dense grid moves depends on the values (oversample, guard)
        else:
            assert L.invalidated_blocks(path, mode) == want, path
        n += 1
    assert n == len(REG)


@pytest.mark.parametrize("mode", MODES)
def test_inactive_fields_flip_nothing(mode):
    """A field whose `when` condition fails is ignored by the engine and therefore by the hash (no false stale)."""
    n = 0
    for path, info in REG.items():
        meta = (L.TargetSpec.specs()[info.name] if path.startswith("targets[") else
                (L.RecordParams.specs()[info.name] if path.startswith("record.") else L.BLOCK_CLASSES[path.split(".")[0]].specs()[info.name]))
        if not meta["when"]:
            continue
        s0 = T.deactivate(T.two_target_state(mode), path, meta)
        s1 = T.change_value(s0, path, meta)
        assert _moved(s0, s1) == (), f"{mode} {path} is inactive but moved {_moved(s0, s1)}"
        # the static answer is a SUPERSET of the exact one
        assert set(_moved(s0, s1)) <= set(L.invalidated_blocks(path, mode))
        n += 1
    assert n >= 60


def test_scale_and_mode_flip_everything_name_flips_nothing():
    for mode in MODES:
        s = T.two_target_state(mode)
        assert _moved(s, dataclasses.replace(s, name="another label")) == ()
    s = T.two_target_state()
    assert _moved(s, s.with_mode("isolated")) == T.BLK
    assert _moved(T.two_target_state(scale="lab_class_example"), T.two_target_state(scale="scaled_educational")) == T.BLK
    assert L.invalidated_blocks("name") == ()
    assert L.invalidated_blocks("mode") == T.BLK and L.invalidated_blocks("scale") == T.BLK


def test_disabled_target_is_not_part_of_the_scene():
    """Changing any field of a DISABLED target moves nothing; enabling it moves B3 ... B9; the order of the enabled targets matters."""
    s = T.two_target_state()
    s = L.set_field(s, "targets[t2].enabled", False)
    for p, v in (("targets[t2].range_m", 7.0), ("targets[t2].reflection_mag", 0.2), ("targets[t2].motion", "constant_velocity")):
        assert _moved(s, L.set_field(s, p, v)) == ()
    # VAL fix ui-VAL-F03: the per-target readouts of B2 (pattern factor, EIRP toward each target) follow WHICH targets are enabled, so B2 moves with the enabled flags (and with the number of targets)
    assert _moved(s, L.set_field(s, "targets[t2].enabled", True)) == ("B2",) + T.BLK[2:]
    both = T.two_target_state()
    swapped = dataclasses.replace(both, targets=L.TargetsParams(tuple(reversed(both.targets.targets))))
    assert _moved(both, swapped) == T.BLK[2:]
    one = L.remove_target(both, "t2")
    assert _moved(both, one) == ("B2",) + T.BLK[2:]
    assert _moved(both, L.add_target(both, L.TargetSpec(id="t3"))) == ("B2",) + T.BLK[2:]


def test_target_id_and_name_are_display_only():
    s = T.two_target_state()
    assert _moved(s, L.set_field(s, "targets[t1].name", "a heart")) == ()
    assert _moved(s, L.set_field(s, "targets[t1].id", "heart")) == ()
    assert L.invalidated_blocks("targets[t1].name") == () and L.invalidated_blocks("targets[t1].id") == ()
    assert L.invalidated_blocks("targets[t1].range_m") == T.BLK[2:]
    assert L.invalidated_blocks("targets") == T.BLK[2:]


def test_isolated_mode_depends_only_on_own_parameters_and_the_canonical_inputs():
    """In isolated mode a change of generator.f0_hz moves B1 only; the same change moves B1 ... B9 in integrated mode; the canonical upstream is that of the SCALE."""
    s = T.two_target_state("isolated")
    s2 = L.set_field(s, "generator.f0_hz", 2.2e9)
    assert _moved(s, s2) == ("B1",)
    s3 = L.set_field(T.two_target_state("integrated"), "generator.f0_hz", 2.2e9)
    assert _moved(T.two_target_state("integrated"), s3) == T.BLK
    # an isolated block's hash does not contain the user's upstream blocks: the same B7 params on two different upstream give the same B7 hash
    a = L.set_field(s, "if_chain.enabled", True)
    b = L.set_field(a, "mixer.k_m_per_v", 3.0)
    assert L.block_hash(a, "B7") == L.block_hash(b, "B7")
    # ... but it does contain the shared scene
    c = L.set_field(a, "targets[t1].range_m", 1.7)
    assert L.block_hash(a, "B7") != L.block_hash(c, "B7")
    # B1 and B2 do not depend on the shared scene in either mode
    for mode in MODES:
        x = T.two_target_state(mode)
        y = L.set_field(x, "record.fs_hz", 1000.0)
        assert L.block_hash(x, "B1") == L.block_hash(y, "B1") and L.block_hash(x, "B2") == L.block_hash(y, "B2")


def test_hash_chain_integrated_includes_all_upstream():
    s = T.two_target_state()
    for k in range(1, 9):
        up = L.set_field(s, "tx.gain_db", 14.0)
        assert L.block_hash(s, T.BLK[k]) != L.block_hash(up, T.BLK[k])
    assert L.block_hash(s, "B1") == L.block_hash(L.set_field(s, "tx.gain_db", 14.0), "B1")


def test_hash_is_deterministic_across_processes_and_serialization():
    """The same state hashes identically in a fresh interpreter (PYTHONHASHSEED differs) and after a JSON round trip; 0.0 and -0.0 are the same value."""
    s = T.two_target_state()
    code = ("import sys, json; sys.path.insert(0, %r); from fmcwsim import lab_core as L; "
            "s = L.add_target(L.default_state('lab_class_example'), L.TargetSpec(id='t2', name='static', motion='static', range_m=3.0, reflection_mag=0.5, reflection_phase_rad=0.1)); "
            "print(json.dumps(L.block_hashes(s), sort_keys=True))" % str(T.Path(__file__).resolve().parents[1]))
    outs = []
    for seed in ("1", "2"):
        env = dict(__import__("os").environ, PYTHONHASHSEED=seed)
        p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, env=env, timeout=120)
        assert p.returncode == 0, p.stderr
        outs.append(json.loads(p.stdout))
    assert outs[0] == outs[1] == L.block_hashes(s)
    assert L.block_hashes(L.LabState.from_json(s.to_json())) == L.block_hashes(s)
    z = L.set_field(s, "generator.phi0_rad", 0.0)
    nz = L.set_field(s, "generator.phi0_rad", -0.0)
    assert L.block_hashes(z) == L.block_hashes(nz)


def test_changed_blocks_is_exact_and_invalidated_blocks_is_a_superset():
    s = T.two_target_state()
    s2 = L.set_field(s, "mixer.lo_amplitude_v", 0.6)
    assert L.changed_blocks(s, s2) == T.BLK[5:]
    assert L.changed_blocks(s, s) == ()
    with pytest.raises(L.LabRefusal) as e:
        L.invalidated_blocks("mixer.no_such_field")
    assert e.value.parameter == "mixer.no_such_field"
    with pytest.raises(L.LabRefusal):
        L.invalidated_blocks("generator.f0_hz", "weird")


def test_dependency_graph_constants():
    assert L.BLOCKS == T.BLK
    assert L.DEPENDS_ON["B1"] == () and L.DEPENDS_ON["B2"] == ("B1",) and L.DEPENDS_ON["B9"][0] == "B8"
    assert all("targets" in L.DEPENDS_ON[b] for b in T.BLK[2:]) and all("targets" not in L.DEPENDS_ON[b] for b in T.BLK[:2])
    assert L.downstream_of("B7") == ("B7", "B8", "B9")
    assert L.ATTR_BLOCK["targets"] == "B4"


# ------------------------------------------------------------------------------------------------ ResultCache / LabStore
def test_result_cache_status_current_stale_missing():
    c = L.ResultCache()
    s = T.two_target_state()
    assert c.status("B6", s) == "missing" and not c.is_stale("B6", s)
    c.put("B6", s, {"x": 1}, cost_class="auto")
    assert c.status("B6", s) == "current" and c.get("B6", s).result == {"x": 1}
    s2 = L.set_field(s, "mixer.lo_amplitude_v", 0.6)
    assert c.status("B6", s2) == "stale" and c.is_stale("B6", s2) and c.get("B6", s2) is None
    assert c.latest("B6").result == {"x": 1}                     # still retrievable, but the caller sees it is stale
    # an upstream change makes the downstream entry stale even though its own parameters did not change
    c.put("B8", s, "adc")
    s3 = L.set_field(s, "generator.f0_hz", 2.2e9)
    assert c.status("B8", s3) == "stale"
    # a local view field of B1 does not make B8 stale
    s4 = L.set_field(s, "generator.spectrum_fs_hz", 1.0e9)
    assert c.status("B8", s4) == "current"
    # returning to the former configuration is a hit
    c.put("B6", s2, {"x": 2})
    assert c.status("B6", s) == "current" and c.get("B6", s).result == {"x": 1}
    assert c.stale_blocks(s3) == ("B6", "B8")
    c.clear(["B6"])
    assert c.status("B6", s) == "missing"


def test_result_cache_bounds_entries_per_block():
    c = L.ResultCache(max_per_block=2)
    s = L.set_field(T.two_target_state(), "if_chain.enabled", True)
    for i, v in enumerate((1.0, 2.0, 3.0)):
        c.put("B7", L.set_field(s, "if_chain.gain_v", v), i)
    assert c.get("B7", L.set_field(s, "if_chain.gain_v", 1.0)) is None
    assert c.get("B7", L.set_field(s, "if_chain.gain_v", 3.0)).result == 2
    with pytest.raises(L.LabRefusal):
        L.ResultCache(0)
    with pytest.raises(L.LabRefusal):
        c.put("B0", s, 1)


def test_store_set_reports_exact_changed_blocks_and_refuses_without_changing_state():
    st = L.LabStore(T.two_target_state())
    seen = []
    st.subscribe(seen.append)
    ch = st.set("mixer.lo_amplitude_v", 0.7)
    assert ch.changed == T.BLK[5:] and st.state.mixer.lo_amplitude_v == 0.7 and seen and seen[0] is ch
    before = st.state
    with pytest.raises(L.LabRefusal) as e:
        st.set("mixer.lo_amplitude_v", -1.0)
    assert e.value.parameter == "mixer.lo_amplitude_v" and st.state is before
    with pytest.raises(L.LabRefusal):
        st.set_many({"mixer.lo_amplitude_v": 0.8, "tx.gain_db": 1.0e9})
    assert st.state is before                                      # all-or-nothing
    ch = st.set_many({"tx.gain_db": 12.0, "mixer.lo_amplitude_v": 0.8})
    assert ch.changed == T.BLK[1:] and ch.paths == ("tx.gain_db", "mixer.lo_amplitude_v")
    st.cache.put("B6", st.state, "r")
    assert st.status("B6") == "current"
    st.set("rx.lna_gain_db", 10.0)
    assert st.status("B6") == "stale"
    ch = st.reset("ref_cw_iq_single_lab_noif")
    assert st.state.generator.kind == "cw" and st.state.mode == "integrated" and ch.changed
    st.reset()
    assert st.state.generator.kind == "sawtooth"


