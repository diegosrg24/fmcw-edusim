"""G1 (campaign C, 2026-11-30) -- BIT IDENTITY of the G1 lab_chain correction on every state it must not change. SYNTHETIC; values are EXAMPLES.

ORACLE: the PRE-G1 lab_chain.py, preserved byte for byte in build_lab/G1/lab_chain_pre_g1.py (SHA-256 pinned below), loaded HERE as a sibling module of the same fmcwsim
package, so both mappings run on the SAME lab_core and the SAME engine: any difference is the G1 change itself. Compared for every pattern-'none' state the lab builds (both
default scenes and every preset, including every ref_* 0.2 Hz reference scenario): the full explicit B1-B9 run, block by block -- status, mode, scale, state hash, cost class,
every array (dtype, shape, bytes), units, kinds, every derived value (repr, unit, status, kind, note), every truth array, engine calls, warnings, reasons, formulation, notes.
Exact equality (the claim is bit identity; elapsed_s and the engine objects are not results). Plus the lab-class pattern state of the C1 run baseline (TX and RX patterns of
0.22 m with rx.aperture_size_m 0.22 m): the size the engine is given changes (TX None -> 0.22 m) but no result does, because the receive side already declared the same d.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

ROOT = Path(__file__).resolve().parents[1]
PRE_PATH = ROOT / "build_lab" / "G1" / "lab_chain_pre_g1.py"
PRE_SHA256 = "7ab0101d0163e6b678d5dc54d10ec62c1e815b38107d8b6fee6a159c3835508a"     # fmcwsim/lab_chain.py at HEAD before G1 (B2x c306480 tree), measured 2026-11-30


def _load_pre():
    name = "fmcwsim._g1_pre_lab_chain"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PRE_PATH)
    mod = importlib.util.module_from_spec(spec)                 # spec.parent == 'fmcwsim': the relative imports resolve to the shipped engine and lab_core
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _digest(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    h = hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _canon(run) -> dict:
    out = {}
    for b, bo in run.blocks.items():
        out[b] = dict(status=bo.status, mode=bo.mode, scale=bo.scale, state_hash=bo.state_hash, cost_class=bo.cost_class,
                      arrays={k: _digest(v) for k, v in bo.arrays.items()}, units=dict(bo.units), kinds=dict(bo.kinds),
                      derived={k: (repr(d.value), d.unit, d.status, d.kind, d.note) for k, d in bo.derived.items()},
                      truth={k: _digest(v) for k, v in bo.truth.items()}, truth_units=dict(bo.truth_units), engine_calls=tuple(bo.engine_calls),
                      warnings=tuple(bo.warnings), reasons=tuple(repr(r) for r in bo.reasons), formulation=bo.formulation, notes=tuple(bo.notes))
    return out


def _states():
    return [("default:" + s, L.default_state(s)) for s in L.SCALES] + [(n, L.preset_state(n)) for n in L.preset_names()]


STATES = _states()


def test_the_oracle_is_the_preserved_pre_g1_source():
    assert hashlib.sha256(PRE_PATH.read_bytes()).hexdigest() == PRE_SHA256
    pre = _load_pre()
    assert pre is not C and pre.L is L and pre._em is C._em                     # same lab_core, same engine modules
    assert not hasattr(pre, "_tx_aperture_kw") and hasattr(C, "_tx_aperture_kw")
    assert len(STATES) >= 58 and sum(1 for n, _ in STATES if n.startswith("ref_")) >= 48


@pytest.mark.parametrize("name,st", STATES, ids=[n for n, _ in STATES])
def test_every_pattern_none_state_is_bit_identical_b1_to_b9(name, st):
    assert st.rx.pattern == "none" and st.tx.pattern == "none", name
    pre = _load_pre()
    new, old = _canon(C.run_chain(st, "B9", explicit=True)), _canon(pre.run_chain(st, "B9", explicit=True))
    assert list(new) == list(old)
    for b in old:
        diff = [k for k in old[b] if new[b][k] != old[b][k]]
        assert not diff, (name, b, diff)


def test_the_c1_lab_class_pattern_case_is_bit_identical_and_only_the_declared_tx_size_changes():
    st = L.set_fields(L.preset_state("ref_sawtooth_iq_single_lab_noif"), {"record.n_samples": 4000, "tx.pattern": "rectangular_aperture", "rx.pattern": "circular_aperture",
                                                                            "rx.pol_factor": 0.5, "targets[t1].azimuth_deg": 5.0, "targets[t1].elevation_deg": -3.0})
    pre = _load_pre()
    rn, ro = C.run_chain(st, "B9", explicit=True), pre.run_chain(st, "B9", explicit=True)
    assert _canon(rn) == _canon(ro)
    dn, do = rn.blocks["B5"].objects["stage4"].port.declared_sizes, ro.blocks["B5"].objects["stage4"].port.declared_sizes
    assert do["tx_aperture_size_m"] is None and dn["tx_aperture_size_m"] == 0.22 and dn["rx_aperture_size_m"] == do["rx_aperture_size_m"] == 0.22
