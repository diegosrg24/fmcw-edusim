"""C2b (campaign C, 2026-11-30) - scope 5: the receive polarization controls of C1 and the echo display modes of s5.echoes_sum. SYNTHETIC.

ORACLES (independent of lab_compute_b): the engine objects built directly from the raw lab fields (tests/test_lab_chain_common.d_scene / d_rx_chain / d_mixer_config) and
ext_mixer.build_stage4 called here, including one run PER TARGET ALONE (linearity: the coherent output phasor of the scene is the sum of the solo output phasors); closed forms of the
polarization loss factor (Jones vectors written here: |p_t . a_rx|^2 for the odd-bounce target).
"""
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_lab_chain_common as T  # noqa: E402
import test_lab_compute_b_common as K  # noqa: E402
from fmcwsim import ext_mixer as em  # noqa: E402
from fmcwsim import lab_chain as C  # noqa: E402
from fmcwsim import lab_compute_b as B  # noqa: E402
from fmcwsim import lab_core as L  # noqa: E402
from fmcwsim import lab_ui as U  # noqa: E402
from fmcwsim import polarization as P  # noqa: E402

EPS = float(np.finfo(float).eps)
U_RND = EPS / 2.0


def _direct_stage4(st, t, targets=None):
    scene = T.d_scene(st)
    if targets is not None:
        scene = dataclasses.replace(scene, targets=tuple(scene.targets[i] for i in targets))
    cfg = T.d_mixer_config(st)
    return em.build_stage4(scene, t, cfg.antenna, T.d_rx_chain(st), None, exclude_uncertain=True)


@pytest.fixture(scope="module")
def multi():
    st = K.scaled_tri_multi()                                       # three enabled targets (static, constant velocity, oscillating), I/Q, scaled scene, short record
    run = K.run6(st)
    assert run.blocks["B5"].status == "EVALUATED" and len(st.targets.enabled) == 3
    return st, run


def _traces(pd):
    return {tr.name: tr for p in pd.panels for tr in p.traces}


@pytest.mark.parametrize("plane", ["output", "port"])
def test_the_separate_echoes_are_the_engines_per_target_amplitudes(multi, plane):
    st, run = multi
    t = run.blocks["B5"].array("t_dense_s")
    r4 = _direct_stage4(st, t)
    want = np.asarray(r4.chain_result.target_output_voltage_peak_v if plane == "output" else r4.chain_result.target_port_voltage_peak_v)
    pd = B.plot_data("s5.echoes_sum", st, run, {"mode": "separate", "show_coherent": False, "plane": plane})
    tr = _traces(pd)
    labs = [B._label(x) for x in st.targets.enabled]
    assert sorted(tr) == sorted(f"echo {lab}" for lab in labs)
    for i, lab in enumerate(labs):
        assert T.same(tr[f"echo {lab}"].y, want[i]), lab                                      # exact: the same engine call with the same configuration


def test_the_coherent_sum_is_the_sum_of_the_separate_echoes_of_each_target_alone(multi):
    """Linearity of the receive chain: the coherent output phasor of the scene equals the SUM of the output phasors of runs with each target ALONE (ext_mixer.build_stage4 called here per
    target). The plotted coherent trace is |that phasor|, and each solo |phasor| is the plotted separate echo of that target."""
    st, run = multi
    t = run.blocks["B5"].array("t_dense_s")
    full = _direct_stage4(st, t)
    solo = [np.asarray(_direct_stage4(st, t, targets=(i,)).output_voltage_phasor_v) for i in range(3)]
    s = np.sum(solo, axis=0)
    coh = np.asarray(full.output_voltage_phasor_v)
    assert np.array_equal(np.isnan(s), np.isnan(coh))
    n_st = len(T.d_rx_chain(st).stages)
    mag = np.sum(np.abs(solo), axis=0)
    fin = np.isfinite(coh)
    # DERIVED: each stage multiplies a phasor by a complex constant (relative error <= sqrt(5) u per stage), applied to every solo term AND to the joint sum (2 n_st sqrt(5) u), plus N - 1
    # additions of the N terms (<= (N - 1) u sum|z_i|): |sum_i z_i - z| <= (2 n_st sqrt(5) + N) u sum_i |z_i|
    tol = (2 * n_st * math.sqrt(5.0) + 3) * U_RND * mag[fin]
    assert np.all(np.abs(s[fin] - coh[fin]) <= tol), float(np.max(np.abs(s[fin] - coh[fin]) / mag[fin]))
    pd = B.plot_data("s5.echoes_sum", st, run, {"mode": "coherent"})
    assert list(_traces(pd)) == ["coherent sum"]
    assert T.same(_traces(pd)["coherent sum"].y, np.abs(coh))                                  # exact: the plotted coherent trace is the engine's |coherent phasor|
    peaks = np.asarray(full.chain_result.target_output_voltage_peak_v)
    for i in range(3):
        f = np.isfinite(solo[i])
        # DERIVED: the per-target peak is sqrt(2 P R) of the power path, the solo magnitude |phasor| of the phasor path: both a few roundings (<= 8 eps relative)
        assert np.all(np.abs(np.abs(solo[i][f]) - peaks[i][f]) <= 8 * EPS * np.abs(solo[i][f])), i


@pytest.mark.parametrize("mode", ["single", "separate", "coherent"])
def test_a_display_mode_never_changes_the_scene_and_the_coherent_trace_is_the_same_in_every_mode(multi, mode):
    st, run = multi
    h = L.block_hashes(st)
    js = st.to_json()
    opts = {"mode": mode, "show_coherent": True}
    if mode == "single":
        opts["target"] = st.targets.enabled[1].id
    pd = B.plot_data("s5.echoes_sum", st, run, opts)
    assert st.to_json() == js and L.block_hashes(st) == h                                     # the state (every targets[...].enabled included) is untouched
    assert all(x.enabled for x in st.targets.targets)
    assert pd.derived["targets_in_scene"].value == tuple(x.id for x in st.targets.enabled)
    tr = _traces(pd)
    echoes = [n for n in tr if n.startswith("echo ")]
    assert len(echoes) == {"single": 1, "separate": 3, "coherent": 0}[mode]
    if mode == "single":
        assert echoes == [f"echo {B._label(st.targets.enabled[1])}"]
    ref = _traces(B.plot_data("s5.echoes_sum", st, run, {"mode": "coherent"}))["coherent sum"].y
    assert T.same(tr["coherent sum"].y, ref)


# ====================================================================================================== polarization (C1 fields, exposed by C2b)
def test_the_receive_polarization_controls_are_exposed_and_the_scalar_is_inactive_under_states():
    st = L.default_state("scaled_educational")
    paths = B.control_paths("B5", st)
    for p in ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg", "rx.pol_rx_state", "rx.pol_rx_angle_deg", "rx.pol_factor"):
        assert p in paths, p
    specs = {s.path: s for s in B.controls("B5", st)}
    assert specs["rx.polarization_model"].kind == "choice" and tuple(specs["rx.polarization_model"].choices) == ("scalar", "states")
    assert specs["rx.pol_tx_state"].choices == specs["rx.pol_rx_state"].choices == ("linear", "RHC", "LHC")
    # B1b (AUD-03 closed): scope 5 presents the angle exactly as scope 2 does (lab_compute_a.SHARED_STYLE): a slider over the whole legal range -180 ... 180 deg, step 0.5 deg (B2t)
    assert specs["rx.pol_tx_angle_deg"].kind == "float" and specs["rx.pol_tx_angle_deg"].widget == "slider" and specs["rx.pol_tx_angle_deg"].slider == (-180.0, 180.0, 0.5)
    from fmcwsim import lab_compute_a as A
    s2 = {s.path: s for s in A.controls(A.SCOPES[1], st)}
    for p in ("rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg"):                         # ONE presentation of each shared field (same kind, widget, rail, choices, unit)
        assert (specs[p].kind, specs[p].widget, specs[p].slider, specs[p].choices, specs[p].unit) == (s2[p].kind, s2[p].widget, s2[p].slider, s2[p].choices, s2[p].unit), p
    states = L.set_field(st, "rx.polarization_model", "states")
    assert U._is_active(st, "rx.pol_factor")[0] and not U._is_active(states, "rx.pol_factor")[0]           # ONE authoritative PLF: never both
    assert not U._is_active(st, "rx.pol_tx_state")[0] and U._is_active(states, "rx.pol_tx_state")[0]


def test_the_receive_boresight_is_exposed_only_after_its_release(monkeypatch):
    st = L.default_state("scaled_educational")
    assert L.BORESIGHT_ROTATION_RELEASED is True                                               # C3: released (gap-pin change, build_lab/C3/IMPLEMENTATION_NOTES.md)
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", False)                                # the gate itself is still exercised: hidden while the constant is False
    assert not {"rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"} & set(B.control_paths("B5", st))
    monkeypatch.setattr(L, "BORESIGHT_ROTATION_RELEASED", True)
    assert B.control_paths("B5", st)[-2:] == ("rx.boresight_azimuth_deg", "rx.boresight_elevation_deg")
    assert [s.path for s in B.controls("B5", st)][-2:] == ["rx.boresight_azimuth_deg", "rx.boresight_elevation_deg"]


def _jones(kind, ang_deg=0.0):
    """Unit Jones vectors written here (own-propagation naming of fmcwsim/polarization.py, exp(+j w t)): RHC = (1, -j) / sqrt 2, LHC = (1, +j) / sqrt 2, linear = (cos, sin)."""
    if kind == "RHC":
        return np.array([1.0, -1j]) / math.sqrt(2.0)
    if kind == "LHC":
        return np.array([1.0, 1j]) / math.sqrt(2.0)
    a = math.radians(ang_deg)
    return np.array([math.cos(a), math.sin(a)], dtype=complex)


@pytest.mark.parametrize("tx,ta,rx,ra", [("linear", 0.0, "linear", 60.0), ("RHC", 0.0, "LHC", 0.0), ("RHC", 0.0, "linear", 30.0), ("linear", 10.0, "linear", 10.0)])
def test_the_echo_amplitudes_carry_the_derived_plf_and_the_derived_rows_state_it(tx, ta, rx, ra):
    """'states' model: PLF = |p_t . a_rx|^2 (odd-bounce target: the returned wave is conj(p_t), PLF = |conj(p_t) . conj(a_rx)|^2) - closed form here. The B5 per-target output amplitudes
    are sqrt(PLF) x those of the matched scalar run (pol_factor 1), the derived rows say 'states' / the PLF, and scope 4 labels the factor MODEL (C1 residual: B4 no longer reads rx.pol_factor)."""
    base = L.default_state("scaled_educational")
    st = L.set_fields(base, {"rx.polarization_model": "states", "rx.pol_tx_state": tx, "rx.pol_tx_angle_deg": ta, "rx.pol_rx_state": rx, "rx.pol_rx_angle_deg": ra})
    plf = abs(complex(np.dot(_jones(tx, ta), _jones(rx, ra)))) ** 2
    plf_engine = P.monostatic_link(L.polarization_state(tx, ta), L.polarization_state(rx, ra)).plf
    assert plf_engine == pytest.approx(plf, abs=4 * EPS)                                     # DERIVED: unit vectors, two-term products and a square: a few u
    run, ref = C.ChainRunner().run(st, "B5", explicit=True), C.ChainRunner().run(base, "B5", explicit=True)
    a, a0 = run.blocks["B5"].array("target_output_voltage_peak_v"), ref.blocks["B5"].array("target_output_voltage_peak_v")
    f = np.isfinite(a0)
    # DERIVED: the amplitude scales as sqrt(PLF) through Gamma_eff = Gamma sqrt(PLF): a sqrt and a product more than the matched run (<= 8 eps relative)
    assert np.all(np.abs(a[f] - math.sqrt(plf) * a0[f]) <= 8 * EPS * a0[f])
    d = B.derived_quantities("B5", st, run)
    assert d["polarization_model"].value == "states" and d["polarization_model"].status == "MODEL"
    assert d["plf_effective"].value == pytest.approx(plf, abs=4 * EPS) and d["plf_effective"].status == "MODEL"
    geo = B.s4_geometry(st).derived
    tid = st.targets.enabled[0].id
    if plf_engine != 1.0:                                                                     # an effective PLF of exactly 1 (no pattern) needs no factor row: Gamma_eff = Gamma
        assert geo[f"{tid}.polarization_loss_factor"].status == "MODEL" and geo[f"{tid}.polarization_loss_factor"].value == pytest.approx(plf, abs=4 * EPS)
        assert geo[f"{tid}.gamma_eff_abs"].status == "MODEL"
    d0 = B.derived_quantities("B5", base, ref)
    assert d0["polarization_model"].value == "scalar" and d0["plf_effective"].value == 1.0 and d0["plf_effective"].status == "EVALUATED"


def test_the_scope4_factor_status_follows_the_effective_plf_not_the_inactive_scalar():
    """C1 residual (lab_compute_b ~1012): with the 'states' model rx.pol_factor is INACTIVE and may hold any value; the B4 status must follow lab_chain.effective_plf. Probe: states with
    PLF 0.25 and an inactive pol_factor left at 1 -> MODEL (before C2b: EVALUATED, wrong); scalar pol_factor 0.5 -> MODEL; scalar 1 without pattern -> no factor rows (Gamma_eff = Gamma)."""
    base = L.default_state("scaled_educational")
    tid = base.targets.enabled[0].id
    st = L.set_fields(base, {"rx.polarization_model": "states", "rx.pol_rx_angle_deg": 60.0})
    assert st.rx.pol_factor == 1.0
    g = B.s4_geometry(st).derived
    assert g[f"{tid}.pattern_factor_tx"].status == "MODEL" and g[f"{tid}.polarization_loss_factor"].value == pytest.approx(0.25, abs=4 * EPS)
    g2 = B.s4_geometry(L.set_field(base, "rx.pol_factor", 0.5)).derived
    assert g2[f"{tid}.polarization_loss_factor"].status == "MODEL" and g2[f"{tid}.polarization_loss_factor"].value == 0.5
    g3 = B.s4_geometry(base).derived
    assert g3[f"{tid}.gamma_eff_abs"].status == "EVALUATED" and f"{tid}.polarization_loss_factor" not in g3


@pytest.mark.parametrize("kw", [{"rx.pol_tx_state": "linear", "rx.pol_rx_state": "linear", "rx.pol_rx_angle_deg": 0.0},
                                {"rx.pol_tx_state": "RHC", "rx.pol_rx_state": "LHC"}])
def test_a_states_plf_of_exactly_one_is_labelled_model_in_scope4_as_in_scope5(kw):
    """C2b-RV-03: under 'states' with no pattern and a DERIVED PLF of exactly 1 (oracle: polarization.monostatic_link), scope 4 takes the no-factor branch (Gamma_eff = Gamma, value
    unchanged) but labels it MODEL like the scope-5 row plf_effective of the same state (the 'states' model is a MODEL even at PLF 1); the inactive rx.pol_factor is ignored."""
    base = L.default_state("scaled_educational")
    tid = base.targets.enabled[0].id
    st = L.set_fields(base, {"rx.polarization_model": "states", "rx.pol_factor": 0.3, **kw})
    rx = st.rx
    assert P.monostatic_link(L.polarization_state(rx.pol_tx_state, rx.pol_tx_angle_deg), L.polarization_state(rx.pol_rx_state, rx.pol_rx_angle_deg)).plf == 1.0
    g = B.s4_geometry(st).derived
    ge = g[f"{tid}.gamma_eff_abs"]
    assert ge.value == abs(st.targets.enabled[0].reflection)                                       # Gamma_eff = Gamma exactly (no factor applied)
    d5 = B.derived_quantities("B5", st, C.ChainRunner().run(st, "B5", explicit=True))
    assert d5["plf_effective"].status == "MODEL" and ge.status == d5["plf_effective"].status
    assert g[f"{tid}.pattern_factor_tx"].status == "EVALUATED"                                      # no pattern selected: f_t = 1 is a parameter
