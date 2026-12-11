"""F3 (campaign C): `lab_core.block_hashes` is memoized by state IDENTITY and stays bit-for-bit the hash of the pre-F3 code.

ORACLE (independent of the code under test): `build_lab/F3/hash_fixture_pre.json.gz`, written by the PRE-F3 lab_core (frozen package build_lab/F3/snap/pre, byte-identical to the
working-tree lab_core.py before F3, sha256 514516E0...; generator build_lab/F3/make_hash_fixture.py): 998 states (default scene and every preset x mode, the two-target scene with
every studied block, and for EVERY registry field in both modes the state where it is active and the state where its value changed) with their nine SHA-256 hashes. Each state is
rebuilt here from its plain data and must give EXACTLY those hashes, on the first call (memo miss) and on the repeated call (memo hit).
The memo invariants (fresh dict per call, identity check against a reused id, version constants, drop on garbage collection, one computation per object, threads) are checked
directly. SYNTHETIC. `F3_CODE_ROOT=<package root>` runs the file on another package (negative control / mutants; the file is then run alone)."""
import gc
import gzip
import json
import os
import sys
import threading
import weakref
from pathlib import Path

import pytest

if os.environ.get("F3_CODE_ROOT"):
    sys.path.insert(0, os.environ["F3_CODE_ROOT"])

from fmcwsim import lab_core as L  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "build_lab" / "F3" / "hash_fixture_pre.json.gz"


@pytest.fixture(scope="module")
def corpus():
    doc = json.loads(gzip.decompress(FIXTURE.read_bytes()).decode("utf-8"))
    assert doc["n"] == len(doc["entries"]) == 998
    assert doc["hash_version"] == L.HASH_VERSION, "the hash version moved: the pre-F3 oracle no longer describes this code (a deliberate hash change needs a new fixture)"
    return doc["entries"]


def test_the_memo_gives_the_pre_f3_hashes_bit_for_bit(corpus):
    seen = set()
    for e in corpus:
        st = L.LabState.from_dict(e["state"])
        first = L.block_hashes(st)                       # memo miss
        again = L.block_hashes(st)                       # memo hit
        assert first == e["hashes"], e["label"]
        assert again == e["hashes"], e["label"]
        assert list(first) == list(L.BLOCKS)             # the block order of the dict is unchanged too
        for b in L.BLOCKS:
            assert L.block_hash(st, b) == e["hashes"][b], (e["label"], b)
        seen.add(tuple(sorted(e["hashes"].items())))
    assert len(seen) > 500                               # the corpus really spans many distinct hash sets (not one state 998 times)


def test_the_uncached_function_is_the_pre_f3_body(corpus):
    for e in corpus[::7]:
        st = L.LabState.from_dict(e["state"])
        assert L._block_hashes_uncached(st) == e["hashes"], e["label"]


def test_each_state_object_is_hashed_once_and_a_new_object_is_hashed_again(monkeypatch):
    calls = []
    real = L._block_hashes_uncached

    def counting(state):
        calls.append(id(state))
        return real(state)
    monkeypatch.setattr(L, "_block_hashes_uncached", counting)
    st = L.set_field(L.default_state("scaled_educational"), "mixer.lo_phase_rad", 0.123)
    for _ in range(50):
        L.block_hashes(st)
    for b in L.BLOCKS:
        L.block_hash(st, b)
    h0 = L.block_hashes(st)
    assert len(calls) == 1 and h0 == real(st)
    twin = L.LabState.from_dict(st.to_dict())            # an EQUAL state, another object: computed for itself
    assert twin == st and twin is not st
    assert L.block_hashes(twin) == h0 and len(calls) == 2
    other = L.set_field(st, "mixer.lo_phase_rad", 0.2)
    ch = L.changed_blocks(st, other)
    assert "B6" in ch and len(calls) == 3                # `changed_blocks` reuses the memo of st and computes `other` once


def test_every_call_returns_a_fresh_dict():
    st = L.set_field(L.default_state(), "mixer.lo_phase_rad", 0.31)
    a = L.block_hashes(st)
    want = dict(a)
    a["B1"] = "tampered"
    a.pop("B9")
    b = L.block_hashes(st)
    assert b == want and b is not a and type(b) is dict


def test_a_reused_id_never_answers_for_another_state():
    """The entry of a dead (or other) object stored under the id of a live state is never returned for it: the weak reference must point at the very object."""
    s1 = L.set_field(L.default_state(), "mixer.lo_phase_rad", 0.41)
    s2 = L.set_field(L.default_state(), "mixer.lo_phase_rad", 0.42)
    h1, h2 = L._block_hashes_uncached(s1), L._block_hashes_uncached(s2)
    assert h1 != h2
    L._HASH_MEMO[id(s2)] = (weakref.ref(s1), L._hash_memo_context(), L.MappingProxyType(dict(h1)))       # what an id reuse would leave behind
    assert L.block_hashes(s2) == h2


def test_a_change_of_the_hash_version_is_never_answered_from_the_memo(monkeypatch):
    st = L.set_field(L.default_state(), "mixer.lo_phase_rad", 0.51)
    h = L.block_hashes(st)
    monkeypatch.setattr(L, "HASH_VERSION", L.HASH_VERSION + "-f3-probe")
    h_probe = L.block_hashes(st)
    assert h_probe != h and h_probe == L._block_hashes_uncached(st)
    monkeypatch.undo()
    assert L.block_hashes(st) == h


def test_a_collected_state_leaves_the_memo():
    st = L.set_field(L.default_state(), "mixer.lo_phase_rad", 0.61)
    L.block_hashes(st)
    key = id(st)
    assert key in L._HASH_MEMO and L._HASH_MEMO[key][0]() is st
    del st
    gc.collect()
    e = L._HASH_MEMO.get(key)
    assert e is None or e[0]() is not None               # gone (or the id already belongs to a LIVE object that stored its own entry)


def test_concurrent_hashing_of_the_same_states_agrees():
    states = [L.set_field(L.default_state(), "mixer.lo_phase_rad", 0.01 * k) for k in range(12)]
    want = [L._block_hashes_uncached(s) for s in states]
    got, errs = [], []
    start = threading.Barrier(8)

    def worker():
        try:
            start.wait(10)
            got.append([L.block_hashes(s) for s in states for _ in range(3)][::3])
        except BaseException as exc:      # surfaced below
            errs.append(exc)
    th = [threading.Thread(target=worker, daemon=True) for _ in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    assert not errs and len(got) == 8
    assert all(g == want for g in got)
