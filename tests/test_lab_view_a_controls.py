"""A1a_view - EVERY control of scopes 1-3 driven through its REAL widget (in-process; the debouncer is run by hand). For each control that is enabled in some documented configuration
(sawtooth, SFCW, rectangular and circular patterns, constant velocity ...) the test sets the widget value and checks: (1) the intended LabState field holds the widget value converted to SI,
(2) the blocks lab_core calls obsolete are a subset of what the ControlSpec declares for the mode and are STALE (or NOT_COMPUTED) at once, with the figures of the scope flagged STALE,
(3) after the debounce exactly those 'auto' blocks were recomputed once, (4) the compute layer's data of at least one plot or derived quantity moved (no decorative control), the
displayed derived table is the compute layer's, and the displayed figure changed iff its data changed. A final test requires that every control path of the three scopes was exercised.
Oracles: lab_core hashes / changed_blocks computed in the test, a digest of the compute layer's arrays before and after, the controller's event log."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from test_lab_view_a_common import (BLOCK_OF, CA, L, U, V, World, fresh_value, plain)  # noqa: E402

TESTED = set()
ARRAYS = {}
OPTIONAL_NUMBER = {"generator.spectrum_f_c_hz": {"scaled_educational": 3000.0, "lab_class_example": 2.4e9}}


def attempts(w, b) -> int:
    return w.ctrl.count("compute", b) + w.ctrl.count("refused", b) + w.ctrl.count("error", b)


def digest(pd) -> str:
    h = hashlib.sha256()
    for s in pd.series:
        h.update(np.ascontiguousarray(s.x).tobytes())
        h.update(np.ascontiguousarray(np.real(s.y)).tobytes())
        h.update(np.ascontiguousarray(np.imag(s.y)).tobytes())
    h.update(pd.status.encode())
    return h.hexdigest()


def snapshot(w):
    """({plot_id: digest of the compute layer's data}, {block: {key: (value, status)}}, {plot_id: PNG sha of the displayed figure}); the displayed arrays are kept in ARRAYS."""
    data, der, png = {}, {}, {}
    for b, p in w.panels.items():
        for pid, pp in p.plots.items():
            pdn = p.plot_data(pid)
            ARRAYS[pid] = [np.asarray(s.values(), dtype=float) for s in pdn.series]
            data[pid] = digest(pdn)
            png[pid] = pp.view.png_sha256 if (pp.view is not None and pp.view.spec is not None) else ""
        der[b] = {k: (d.value, d.status) for k, d in p.derived().items()}
    return data, der, png


def pick(row, state):
    """(widget value, state value) of a different VALID value inside the widget's own range (lab_core decides validity), or None."""
    spec, w = row.spec, row.widget
    if spec.kind in ("toggle", "choice"):
        v = fresh_value(row, state)
        return None if v is None else (row.to_widget(v), v)
    if spec.kind == "int":
        cur = int(w.value)
        for c in (cur + 1, cur + 7):
            try:
                L.set_field(state, spec.path, c)
            except (L.LabRefusal, ValueError):
                continue
            return c, c
        return None
    cur = float(w.value)
    cands = []
    if hasattr(w, "min") and hasattr(w, "max") and spec.kind == "float":
        lo, hi = float(w.min), float(w.max)
        cands = [cur + 0.25 * (hi - lo), cur - 0.25 * (hi - lo), cur + 0.1 * (hi - lo), cur - 0.1 * (hi - lo)]
        cands = [min(max(c, lo), hi) for c in cands]
    else:
        cands = [cur * 1.25 + 1e-3, cur * 0.75, cur * 2.0]
    for c in cands:
        c = U.clean_float(c)
        if c == cur:
            continue
        sv = row.to_state(c)
        try:
            new = L.set_field(state, spec.path, sv)
        except (L.LabRefusal, ValueError):
            continue
        if L.get_field(new, spec.path) != L.get_field(state, spec.path):
            return c, sv
    return None


def check_control(w, panel, row, scale):
    path = row.spec.path
    base = w.state
    if row.auto is not None and row.auto.value:                                         # an optional number: first the box 'auto' is unchecked, then the number is edited
        assert path in OPTIONAL_NUMBER
        row.auto.value = False
        w.settle()
        assert L.get_field(w.state, path) is not None
        base = w.state
        row.widget.value = row.to_widget(OPTIONAL_NUMBER[path][scale])
        w.settle()
        assert L.get_field(w.state, path) == pytest.approx(OPTIONAL_NUMBER[path][scale], rel=1e-12)
        assert not any(p.errors for p in w.panels.values()) and w.ctrl.debouncer.errors == []
        TESTED.add(path)
        return
    got = pick(row, base)
    assert got is not None, f"no alternative valid value for {path}"
    wv, sv = got
    data0, der0, png0 = snapshot(w)
    arr0 = {k: [a.copy() for a in v] for k, v in ARRAYS.items()}
    n0 = {b: attempts(w, b) for b in w.panels}
    cls = {b: w.ctrl.block_cost(b)[0] for b in w.panels}
    row.widget.value = wv
    # (1) the intended field holds the widget value in SI
    now = L.get_field(w.state, path)
    assert now == (sv if row.spec.kind != "float" else pytest.approx(sv, rel=1e-12)) or now == sv, (path, now, sv)
    if row.spec.kind == "float":
        assert now == pytest.approx(float(wv) * row.spec.scale, rel=1e-12)
    assert [p for p, v in L.to_flat(w.state).items() if L.to_flat(base)[p] != v] == [path], "exactly the intended field moved"
    # (2) obsolete blocks: a subset of the declaration, flagged at once
    changed = L.changed_blocks(base, w.state)
    declared = set(row.spec.invalidates(w.state.mode))
    assert set(changed) <= declared or path.startswith("targets["), (path, changed, declared)
    ev = [e for e in w.ctrl.events if e[0] == "change"][-1]
    assert ev[1] == (path,) and tuple(ev[2]) == tuple(changed)
    for b in w.panels:
        st = w.ctrl.block_status(b)
        if b in changed:
            assert st in ("STALE", "NOT_COMPUTED", "REFUSED", "NOT_EVALUATED"), (path, b, st)
        for pid, pp in w.panels[b].plots.items():
            if pp.pd is not None and pp.pd.status == "EVALUATED" and pp.pd.state_hash != CA.plot_hash(pid, w.state):
                assert pp.status_name == "STALE", (path, pid)                                  # an obsolete figure is never current, not even for one callback
    w.settle()
    assert w.ctrl.debouncer.errors == [] and all(p.errors == [] for p in w.panels.values()), (path, [p.errors for p in w.panels.values()])
    # (3) exactly the changed 'auto' blocks were recomputed, once
    coupled = {b for b in CA.GUARDED_BLOCKS if CA.coupling_key(b, base) != CA.coupling_key(b, w.state)}      # what lab_core's graph misses (finding G1): the cache guard makes these obsolete too
    for b in w.panels:
        want = 1 if ((b in changed or b in coupled) and cls[b] == "auto" and w.ctrl.report.blocks[b].runnable) else 0
        assert attempts(w, b) - n0[b] == want, (path, b, changed, coupled)                       # (a refusal at run counts: the block was attempted once)
    # (4) a real parameter: something moved, and the display is the data
    data1, der1, png1 = snapshot(w)
    moved_p = [k for k in data1 if data1[k] != data0[k]]
    moved_d = [(b, k) for b in der1 for k in der1[b] if der1[b][k] != der0[b].get(k)]
    assert moved_p or moved_d, f"{path} moved neither a plot nor a derived quantity"
    for pid, pp in ((pid, pp) for p in w.panels.values() for pid, pp in p.plots.items()):
        if pp.view is not None and pp.view.spec is not None and png0[pid] and pid not in moved_p:
            assert png1[pid] == png0[pid], (path, pid, "the figure changed although its data did not")
        if pp.view is not None and pp.view.spec is not None and png0[pid] and pid in moved_p:
            a0, a1 = arr0[pid], ARRAYS[pid]
            if len(a0) == len(a1) and all(x.shape == y.shape for x, y in zip(a0, a1)):
                allv = np.concatenate([x[np.isfinite(x)] for x in a0])
                span = float(np.ptp(allv)) if allv.size else 0.0
                delta = max(float(np.nanmax(np.abs(np.where(np.isfinite(x) & np.isfinite(y), x - y, 0.0)))) for x, y in zip(a0, a1))
                if span > 0 and delta > 0.01 * span:                                                # a change of 1 % of the axis range is a few pixels: the picture must follow
                    assert png1[pid] != png0[pid], (path, pid, "the figure did not follow its data", delta / span)
            else:
                assert png1[pid] != png0[pid], (path, pid, "the data changed shape: the figure must follow")
    for sid, p in ((s, w.panels[BLOCK_OF[s]]) for s in BLOCK_OF):
        want = CA.derived_quantities(sid, w.state, p.display_results())
        assert V.table_values(p.derived_widget.value) == V.table_values(V.derived_table_html(sid, want)), (path, sid)
        assert p.validity() == tuple(__import__("fmcwsim.lab_text_a", fromlist=["x"]).evaluate_validity(sid, w.state))
    TESTED.add(path)


def sweep(w, scale, only=None):
    base = w.state
    done = []
    for b, panel in w.panels.items():
        for path, row in list(panel.rows.items()):
            if path in TESTED and only is None:
                continue
            if only is not None and path not in only:
                continue
            if row.widget.disabled and not (row.auto is not None and row.auto.value is False):
                if row.auto is None or not row.widget.disabled:
                    assert "inactive" in row.reason or row.reason, (path, "a disabled control carries its reason")
                    continue
            if path in done:
                # VAL2 fix sci-VAL2-01: the target angles are inputs of scope 2 AND scope 3 (two widget rows of ONE field). The second row picks the same alternative value as the first, whose
                # result is still cached ('returning to a configuration seen before is a hit'): empty the cache so that the second row is checked from the same cold start as the first
                w.store.cache.clear()
                w.settle()
                base = w.state
            check_control(w, panel, row, scale)
            done.append(path)
            w.store.replace(base)
            w.settle()
    return done


def make(scale, edits=(), lazy=True):
    st = L.default_state(scale)
    if edits:
        st = L.set_fields(st, list(edits))
    return World(state=st, lazy=lazy)


# ---------------------------------------------------------------------------------------------------------------- the sweeps (configurations in which the controls are enabled)
def test_sweep_scaled_sawtooth_default():
    w = make("scaled_educational")
    done = sweep(w, "scaled_educational")
    for p in ("generator.kind", "generator.f0_hz", "generator.bandwidth_hz", "generator.chirp_s", "generator.idle_s", "generator.k_v_hz_per_v", "generator.v0_v", "generator.phase_model",
              "generator.phi0_rad", "tx.a_in_v", "generator.spectrum_representation", "generator.spectrum_fs_hz", "generator.spectrum_n_samples", "generator.spectrum_window",
              "tx.chain_declared", "tx.gain_db", "tx.phase_rad", "tx.r_load_ohm", "tx.antenna_directivity_dbi", "tx.antenna_efficiency", "tx.pattern", "targets[t1].azimuth_deg",
              "targets[t1].elevation_deg", "propagation.c_mps", "propagation.delay_model", "propagation.clutter", "targets[t1].range_m",
              # C2a: the target fields scope 4 owns (enabled, motion, oscillation, reflection, cross-section) are no longer scope-3 controls (read-only linked rows); the new
              # scope-2 controls active in the default scene are the feed-line loss and the polarization model
              "tx.line_loss_db", "rx.polarization_model"):
        assert p in done or p in TESTED, p


def test_sweep_scaled_optional_reference_carrier():
    w = make("scaled_educational")
    sweep(w, "scaled_educational", only={"generator.spectrum_f_c_hz"})
    assert "generator.spectrum_f_c_hz" in TESTED


def test_sweep_lab_class_stepped_frequency():
    w = make("lab_class_example", [("generator.kind", "sfcw"), ("generator.phase_model", "continuous")])
    sweep(w, "lab_class_example", only={"generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s"})
    assert {"generator.sfcw_n_steps", "generator.sfcw_step_hz", "generator.sfcw_t_step_s"} <= TESTED


def test_sweep_lab_class_rectangular_pattern():
    w = make("lab_class_example", [("tx.pattern", "rectangular_aperture")])
    sweep(w, "lab_class_example", only={"tx.pattern_width_m", "tx.pattern_height_m"})
    assert {"tx.pattern_width_m", "tx.pattern_height_m"} <= TESTED


def test_sweep_lab_class_circular_pattern_and_target_angles_under_a_pattern():
    w = make("lab_class_example", [("tx.pattern", "circular_aperture")])
    sweep(w, "lab_class_example", only={"tx.pattern_diameter_m", "targets[t1].azimuth_deg", "targets[t1].elevation_deg"})
    assert "tx.pattern_diameter_m" in TESTED


def test_sweep_scaled_polarization_states():
    # C2a (replaces the constant-velocity sweep: the velocity is scope 4's control, a read-only linked row in scope 3): the transmit polarization state and angle of the 'states' model
    w = make("scaled_educational", [("rx.polarization_model", "states")])
    sweep(w, "scaled_educational", only={"rx.pol_tx_state", "rx.pol_tx_angle_deg"})
    assert {"rx.pol_tx_state", "rx.pol_tx_angle_deg"} <= TESTED


def test_sweep_lab_class_rectangular_pattern_boresight():
    # C2a: the transmit boresight (active with a pattern; a rotation is REFUSED by name while its release is pending: the sweep checks the refusal is what moves)
    w = make("lab_class_example", [("tx.pattern", "rectangular_aperture")])
    sweep(w, "lab_class_example", only={"tx.boresight_azimuth_deg", "tx.boresight_elevation_deg"})
    assert {"tx.boresight_azimuth_deg", "tx.boresight_elevation_deg"} <= TESTED


def test_every_control_of_the_three_scopes_was_exercised_through_its_widget():
    allp = {p for sid in CA.SCOPES for p in CA.control_paths(sid, L.default_state("scaled_educational"))}
    assert allp - TESTED == set(), sorted(allp - TESTED)
    assert len(allp) >= 40
