"""A0c -- the cost class of every recomputation is declared (BlockOut.cost_class = lab_core.cost_class), enforced (a block of class 'run' is never computed without the Run button) and
measured (the wall-clock of a recomputation against the lab_core cost model, EMPIRICAL on this machine, one process). SYNTHETIC."""
import time

import pytest

import test_lab_chain_common as T
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L

BLK = L.BLOCKS
LAB_PRESETS = [n for n in L.reference_preset_names() if n.endswith("_lab_noif") or n.endswith("_lab_if")]
BAND = 3.0                    # EMPIRICAL: the factor-3 band of the lab_core calibration (the staged pipeline recomputes the E3b echoes in B3, B5 and B6: measured 1.8 x the cumulative estimate)


@pytest.mark.parametrize("name", LAB_PRESETS)
def test_the_run_button_gate_follows_the_declared_class_of_every_lab_class_preset(name):
    st = L.preset_state(name)
    classes = [L.cost_class(b, st) for b in BLK]
    assert classes[0] == classes[1] == "auto"
    k = classes.index("run") if "run" in classes else len(BLK)                      # the CW laboratory records (1 000 samples) are class 'auto' throughout: no Run button needed
    assert all(c == "run" for c in classes[k:])                                      # the cumulative estimate is monotone: once 'run', always 'run'
    run = C.ChainRunner().run(st, "B9")                                              # no Run button: only the auto blocks are computed
    assert [run[b].cost_class for b in BLK] == classes
    assert all(run.status(b) in ("EVALUATED", "NOT_REQUESTED", "REFUSED") for b in BLK[:k])
    assert all(run.status(b) == "NEEDS_RUN" for b in BLK[k:]) and run.needs_run == BLK[k:]
    assert run.computed == tuple(BLK[:k])
    assert (k < len(BLK)) == (not name.startswith("ref_cw_"))


def test_every_block_out_carries_the_class_of_lab_core_in_both_modes():
    st = T.short(T.preset(T.SCALED_SAW_IF), 40)
    for mode in ("integrated", "isolated"):
        s = st.with_mode(mode)
        run = C.ChainRunner().run(s, "B9", explicit=True)
        for b in BLK:
            assert run[b].cost_class == L.cost_class(b, s), (mode, b)
            assert run[b].elapsed_s > 0.0 and run[b].mode == mode


def test_a_reused_block_reports_the_time_of_its_own_computation_not_zero():
    r = C.ChainRunner()
    st = T.short(T.preset(T.SCALED_SAW), 30)
    a = r.run(st, "B9")
    b = r.run(st, "B9")
    assert b.computed == () and all(b[x].elapsed_s == a[x].elapsed_s > 0.0 for x in BLK)
    assert r.cache.get("B6", st).meta["elapsed_s"] == a["B6"].elapsed_s


def test_auto_class_recomputation_stays_inside_the_budget_band():
    st = L.default_state("scaled_educational")                                      # 20 090 samples: every block is class 'auto'
    assert all(L.cost_class(b, st) == "auto" for b in BLK)
    r = C.ChainRunner()
    r.run(st, "B9")
    new = L.set_field(st, "mixer.lo_phase_rad", 0.5)                                # B6 ... B9 recomputed
    t0 = time.perf_counter()
    run = r.run(new, "B9")
    wall = time.perf_counter() - t0
    assert run.computed == BLK[5:] and run.needs_run == ()
    assert wall <= BAND * L.AUTO_BUDGET_S                                           # EMPIRICAL (measured ~0.6 s on this machine): the 'auto' promise is a debounced, interactive update
    est = L.cost_estimate_s("B9", new)
    assert est <= L.AUTO_BUDGET_S and wall <= BAND * max(est, 0.05) + 1.0


@pytest.mark.parametrize("name", ["ref_sawtooth_iq_single_scaled_if", "ref_triangle_real_single_scaled_noif", "ref_sfcw_iq_single_scaled_if"])
def test_the_measured_cumulative_time_is_inside_the_cost_model_band(name):
    st = L.preset_state(name)
    run = C.ChainRunner().run(st, "B9", explicit=True)
    cum = 0.0
    for b in BLK[2:]:
        cum += run[b].elapsed_s
        est = L.cost_estimate_s(b, st)
        assert cum <= BAND * est + 0.5, (name, b, cum, est)                          # EMPIRICAL band, plus half a second of fixed overhead of the small blocks
    total = sum(run[b].elapsed_s for b in BLK)
    assert total >= 0.05 * L.cost_estimate_s("B9", st)                                # the model does not overestimate by more than 20 x


def test_the_default_lab_class_chain_needs_the_run_button_from_b3_and_costs_what_lab_core_says():
    st = L.default_state("lab_class_example")
    tab = L.cost_table(st)
    assert tab["B2"]["class"] == "auto" and all(tab[b]["class"] == "run" for b in BLK[2:])
    assert tab["B3"]["estimate_s"] > L.AUTO_BUDGET_S >= tab["B2"]["estimate_s"]
    run = C.ChainRunner().run(st, "B9", explicit=True)                              # one lab-class case: the researcher's 50 000-sample record (0.2 Hz, 5 periods), the only way to measure the Run cost
    total = sum(run[b].elapsed_s for b in BLK)
    assert L.AUTO_BUDGET_S < total <= BAND * (L.cost_estimate_s("B9", st) + 2.0)
