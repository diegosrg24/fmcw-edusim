"""A1a_view - EVERY control of scopes 1-3 driven through a REAL Jupyter kernel (jupyter_client): for each control that is enabled in some documented configuration the test sets the widget
`.value` in the kernel and reads back (1) the LabState field (widget value x scale, SI), (2) the blocks the event log says became obsolete against lab_core's `changed_blocks` computed IN THIS
PROCESS on an independently built state, the STALE flags at once, (3) after the debounce every 'auto' block CURRENT, (4) that the compute layer's data of at least one plot or derived quantity
moved. The configurations: sawtooth (default), SFCW, rectangular and circular pattern, constant velocity, the optional reference carrier. A final test requires that every control path was driven.
The in-process twin (tests/test_lab_view_a_controls.py) checks the same properties with the figures' pixels; this one is the kernel-side proof with the real comm path and the asyncio debouncer.
Oracles: lab_core hashes / changed_blocks / set_field in the test process; a digest of the compute layer's arrays in the kernel before and after."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import lab_kernel_harness as KH  # noqa: E402
from test_lab_view_a_common import CA  # noqa: E402
from test_lab_view_a_kernel import BUILD  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402

HELPERS = r'''
import hashlib, numpy as np
from fmcwsim import lab_compute_a as CA
def _digest(pd):
    h = hashlib.sha256()
    for s in pd.series:
        h.update(np.ascontiguousarray(s.x).tobytes()); h.update(np.ascontiguousarray(np.real(s.y)).tobytes()); h.update(np.ascontiguousarray(np.imag(s.y)).tobytes())
    h.update(pd.status.encode())
    return h.hexdigest()
def _snap():
    data, der = {}, {}
    for b, p in PANELS.items():
        for pid in p.plots:
            data[pid] = _digest(p.plot_data(pid))
        der[b] = {k: [repr(d.value), d.status] for k, d in p.derived().items()}
    return {"data": data, "der": der}
def _pick(path):
    row = CTRL.rows[path]; spec = row.spec; w = row.widget
    st = STORE.state
    cur_state = L.get_field(st, path)
    cands = []
    if spec.kind == "toggle":
        cands = [not cur_state]
    elif spec.kind == "choice":
        cands = [c for c in spec.choices if c != cur_state]
    elif spec.kind == "int":
        cands = [int(w.value) + 1, int(w.value) + 7]
    else:
        cur = float(w.value)
        if hasattr(w, "min") and hasattr(w, "max"):
            lo, hi = float(w.min), float(w.max)
            cands = [cur + 0.25 * (hi - lo), cur - 0.25 * (hi - lo), cur + 0.1 * (hi - lo), cur - 0.1 * (hi - lo)]
            cands = [min(max(c, lo), hi) for c in cands]
        else:
            cands = [cur * 1.25 + 1e-3, cur * 0.75, cur * 2.0]
    for c in cands:
        if spec.kind in ("toggle", "choice"):
            wv, sv = c, c
        elif spec.kind == "int":
            wv, sv = c, c
        else:
            wv = U.clean_float(c)
            if wv == float(w.value):
                continue
            sv = row.to_state(wv)
        try:
            new = L.set_field(st, path, sv)
        except (L.LabRefusal, ValueError):
            continue
        if L.get_field(new, path) != cur_state:
            return {"wv": wv, "sv": sv, "scale": spec.scale, "kind": spec.kind}
    return None
def _enabled():
    return [p for p, r in CTRL.rows.items() if p != "mode" and not r.widget.disabled and r.auto is None]
def _last_change():
    ev = [e for e in CTRL.events if e[0] == "change"][-1]
    return {"paths": list(ev[1]), "changed": list(ev[2])}
def _statuses():
    return {b: CTRL.block_status(b) for b in PANELS}
def _unflagged_obsolete():
    """The plots on screen whose plot hash is no longer the hash of the displayed configuration but that are not flagged STALE (must be empty at every instant)."""
    out = []
    for b, p in PANELS.items():
        for pid, pp in p.plots.items():
            if pp.pd is not None and pp.pd.status == "EVALUATED" and pp.pd.state_hash != CA.plot_hash(pid, STORE.state) and pp.status_name != "STALE":
                out.append(pid)
    return out
def _shown_plots():
    return sum(1 for p in PANELS.values() for pp in p.plots.values() if pp.pd is not None and pp.pd.status == "EVALUATED")
def _attempts():
    return {b: sum(1 for e in CTRL.events if e[0] in ("compute", "refused", "error") and e[1] == b) for b in PANELS}
'''

TESTED = set()


@pytest.fixture(scope="module")
def ks():
    s = KH.KernelSession()
    s.start()
    yield s
    s.shutdown()


def setup_world(ks, scale, edits=()):
    ks.run(BUILD.replace("@REPO@", str(HERE.parent)).replace("@SCALE@", scale), timeout=240)
    ks.run(HELPERS, timeout=60)
    if edits:
        ks.run(f"STORE.replace(L.set_fields(STORE.state, {list(edits)!r}))")
    ks.wait_idle()
    base = L.set_fields(L.default_state(scale), list(edits)) if edits else L.default_state(scale)
    return base


def sweep(ks, base, scale, only=None):
    done = []
    paths = ks.eval_json("_enabled()")
    for path in paths:
        if (only is not None and path not in only) or (only is None and path in TESTED):
            continue
        pick = ks.eval_json(f"_pick({path!r})")
        assert pick is not None, f"no alternative valid value for {path}"
        tag = f"ctl:{path}"
        before = ks.eval_json("_snap()")
        n0 = ks.eval_json("_attempts()")
        cost = ks.eval_json("{b: CTRL.block_cost(b)[0] for b in PANELS}")
        ks.set_value(tag, pick["wv"])
        # (1) the intended field holds the widget value in SI (the oracle: widget value x scale; lab_core accepted it)
        now = ks.eval_json(f"L.get_field(STORE.state, {path!r})")
        if pick["kind"] == "float":
            assert now == pytest.approx(float(pick["wv"]) * pick["scale"], rel=1e-12), (path, now, pick)
        else:
            assert now == pick["sv"], (path, now, pick)
        # (2) obsolete blocks per lab_core, computed here on an independently built state
        new = L.set_field(base, path, now)
        changed = list(L.changed_blocks(base, new))
        ev = ks.eval_json("_last_change()")
        assert ev["paths"] == [path] and ev["changed"] == changed, (path, ev, changed)
        assert set(changed) <= set(ks.eval_json(f"CTRL.rows[{path!r}].spec.invalidates(STORE.state.mode)")) or path.startswith("targets["), (path, changed)
        st = ks.eval_json("_statuses()")
        for b in changed:
            if b in st:
                assert st[b] in ("STALE", "NOT_COMPUTED", "REFUSED", "NOT_EVALUATED"), (path, b, st)
        assert ks.eval_json("_unflagged_obsolete()") == [], path                                  # an obsolete figure is never current, not even for one callback
        assert ks.eval_json("_shown_plots()") >= 1                                                 # (a refused configuration leaves fewer figures on screen: those panels show reasons)
        ks.wait_idle()
        # (3) after the debounce: the 'auto' blocks that were obsolete are CURRENT and were computed exactly once
        st2 = ks.eval_json("_statuses()")
        n1 = ks.eval_json("_attempts()")
        coupled = [b for b in CA.GUARDED_BLOCKS if CA.coupling_key(b, base) != CA.coupling_key(b, new)]        # what lab_core's graph misses (finding G1): the cache guard makes these obsolete too
        for b in st2:
            want = 1 if ((b in changed or b in coupled) and cost[b] == "auto" and ks.eval_json(f"CTRL.report.blocks[{b!r}].runnable")) else 0
            assert n1[b] - n0[b] == want, (path, b, changed, coupled, n0, n1)
            if (b in changed or b in coupled) and cost[b] == "auto" and want == 1:
                assert st2[b] in ("CURRENT", "REFUSED", "NOT_EVALUATED"), (path, b, st2)               # a configuration the engine refuses (no enabled target ...) is REFUSED, never current
                if st2[b] != "CURRENT":
                    assert ks.eval_json(f"{b!r} in CTRL.refused_runtime or not CTRL.report.blocks[{b!r}].runnable"), (path, b)
        # (4) a real parameter: something moved
        after = ks.eval_json("_snap()")
        moved_p = [k for k in after["data"] if after["data"][k] != before["data"][k]]
        moved_d = [(b, k) for b in after["der"] for k in after["der"][b] if after["der"][b][k] != before["der"][b].get(k)]
        assert moved_p or moved_d, f"{path} moved neither a plot nor a derived quantity"
        assert ks.eval_json("[str(e) for e in CTRL.debouncer.errors]") == [] and ks.eval_json("[p.errors for p in PANELS.values()]") == [[], [], []], path
        TESTED.add(path)
        done.append(path)
        ks.eval_json("STORE.replace(_BASE) or 1")
        ks.wait_idle()
    return done


def prepare(ks, scale, edits=()):
    base = setup_world(ks, scale, edits)
    ks.run("_BASE = STORE.state")
    return base


def test_kernel_sweep_scaled_sawtooth_default(ks):
    base = prepare(ks, "scaled_educational")
    done = sweep(ks, base, "scaled_educational")
    # C2a: the floor was 30 with the 8 target fields scope 4 owns duplicated in scope 3 (enabled, motion, 3 oscillation, 2 reflection, rcs: now read-only linked rows); the default scene
    # gains 2 enabled scope-2 controls (tx.line_loss_db, rx.polarization_model): 29 enabled controls are driven here, and the final test still requires EVERY control path to be driven
    assert len(done) >= 29
    ks.wait_idle()


def test_kernel_sweep_optional_reference_carrier(ks):
    base = prepare(ks, "scaled_educational")
    auto, num = "ctl:generator.spectrum_f_c_hz:auto", "ctl:generator.spectrum_f_c_hz"
    assert ks.get(auto) is True and ks.info(num)["disabled"] is True                           # None: the number is not in use
    ks.set_value(auto, False)
    ks.wait_idle()
    assert ks.eval_json("STORE.state.generator.spectrum_f_c_hz") is not None and ks.info(num)["disabled"] is False
    ks.set_value(num, 3000.0)                                                                    # the display unit of this field is Hz
    ks.wait_idle()
    assert ks.eval_json("STORE.state.generator.spectrum_f_c_hz") == pytest.approx(3000.0, rel=1e-12)
    assert ks.eval_json("PANELS['B1'].derived()['reference_carrier'].value") == pytest.approx(3000.0, rel=1e-12)
    ks.set_value(auto, True)
    ks.wait_idle()
    assert ks.eval_json("STORE.state.generator.spectrum_f_c_hz") is None
    TESTED.add("generator.spectrum_f_c_hz")
    assert base is not None


def test_kernel_sweep_lab_class_stepped_frequency(ks):
    edits = [("generator.kind", "sfcw"), ("generator.phase_model", "continuous")]
    base = prepare(ks, "lab_class_example", edits)
    sweep(ks, base, "lab_class_example", only={"generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s"})


def test_kernel_sweep_lab_class_rectangular_pattern(ks):
    base = prepare(ks, "lab_class_example", [("tx.pattern", "rectangular_aperture")])
    sweep(ks, base, "lab_class_example", only={"tx.pattern_width_m", "tx.pattern_height_m"})


def test_kernel_sweep_lab_class_circular_pattern(ks):
    base = prepare(ks, "lab_class_example", [("tx.pattern", "circular_aperture")])
    sweep(ks, base, "lab_class_example", only={"tx.pattern_diameter_m"})


def test_kernel_sweep_scaled_polarization_states(ks):
    # C2a (replaces the constant-velocity sweep: the velocity is scope 4's control, a read-only linked row in scope 3)
    base = prepare(ks, "scaled_educational", [("rx.polarization_model", "states")])
    sweep(ks, base, "scaled_educational", only={"rx.pol_tx_state", "rx.pol_tx_angle_deg"})


def test_kernel_sweep_lab_class_rectangular_pattern_boresight(ks):
    # C2a: the transmit boresight (a rotation is REFUSED by name while its release is pending)
    base = prepare(ks, "lab_class_example", [("tx.pattern", "rectangular_aperture")])
    sweep(ks, base, "lab_class_example", only={"tx.boresight_azimuth_deg", "tx.boresight_elevation_deg"})


def test_every_control_of_the_three_scopes_was_driven_through_the_kernel():
    allp = {p for sid in CA.SCOPES for p in CA.control_paths(sid, L.default_state("scaled_educational"))}
    assert allp - TESTED == set(), sorted(allp - TESTED)
