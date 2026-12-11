"""A1c compute layer: the cost class of every recomputation is DECLARED (lab_compute_c.PLOT_COST), ENFORCED (a 'run' plot is a NEEDS_RUN placeholder without the Run button, never a result) and
MEASURED (every 'auto' plot recomputes from an existing chain result in less than lab_core.AUTO_BUDGET_S on the lab-class record of 50 000 samples and on the scaled scenes; the single 'run'
plot costs clearly more than any 'auto' plot of the same scene). EMPIRICAL (this machine, best of three; a measured value and the band are stated). SYNTHETIC."""
import time

import pytest

from test_lab_compute_c_common import (C, K, L, LAB, SAW, SAWM, SFI, TRI, CWI, preset, route_scene, run_state, scene)

pytestmark = pytest.mark.filterwarnings("ignore")


def _best(fn, n=3):
    best, out = 1e9, None
    for _ in range(n):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def test_the_cost_class_of_every_plot_is_declared_and_only_the_cfar_view_is_run():
    assert set(K.PLOT_COST) == set(K.PLOT_SCOPE) and set(K.PLOT_COST.values()) <= set(L.COST_CLASSES)
    assert [p for p, c in K.PLOT_COST.items() if c == "run"] == ["s9_cfar"]
    for pid in K.PLOT_SCOPE:
        assert K.plot_cost(pid) == K.PLOT_COST[pid]


def test_a_run_plot_is_a_placeholder_without_the_run_button_and_costs_nothing():
    st, run = route_scene(SAWM, "range_doppler")
    t, pd = _best(lambda: K.plot_data("s9_cfar", st, run))
    assert pd.status == "NEEDS_RUN" and not pd.images and not pd.engine_calls and t < 0.05           # nothing was computed
    assert pd.cost_class == "run" and "Run" in pd.reason
    p2 = K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5}, explicit=True)
    assert p2.status == "EVALUATED" and p2.elapsed_s > 0.0 and p2.cost_class == "run"


@pytest.mark.parametrize("name", [SAW, TRI, CWI, SFI])
def test_every_auto_plot_of_the_scaled_and_cw_scenes_is_below_the_auto_budget(name):
    st, run = scene(name)
    for pid in K.PLOT_SCOPE:
        if K.PLOT_COST[pid] != "auto":
            continue
        t, pd = _best(lambda: K.plot_data(pid, st, run))
        assert t < L.AUTO_BUDGET_S, (name, pid, t)
        assert pd.cost_class == "auto" and 0.0 <= pd.elapsed_s < L.AUTO_BUDGET_S
    t, d = _best(lambda: K.derived_quantities("S9", st, run))
    assert t < L.AUTO_BUDGET_S


def test_every_auto_plot_of_the_lab_class_record_is_below_the_auto_budget():
    st, run = scene(LAB)                                                                # 50 000 samples at 2 kHz through the IF chain, the ADC and the digital processing
    assert st.record.n_samples == 50000 and run["B9"].status == "EVALUATED"
    worst = 0.0
    for pid in K.PLOT_SCOPE:
        if K.PLOT_COST[pid] != "auto":
            continue
        t, pd = _best(lambda: K.plot_data(pid, st, run))
        worst = max(worst, t)
        assert t < L.AUTO_BUDGET_S, (pid, t)                                            # measured: all below 0.2 s (the spectrogram / beat plots about 0.18 s)
    for sc in K.SCOPES:
        t, d = _best(lambda: K.derived_quantities(sc, st, run))
        assert t < L.AUTO_BUDGET_S, (sc, t)
    assert worst < 0.5 * L.AUTO_BUDGET_S * 2                                            # a comfortable margin on this machine (the band is the budget itself; machine dependent)


def test_the_cfar_view_costs_clearly_more_than_every_auto_plot_of_its_scene():
    st, run = route_scene(SAWM, "range_doppler")
    auto = max(_best(lambda p=pid: K.plot_data(p, st, run), 2)[0] for pid in K.PLOT_SCOPE if K.PLOT_COST[pid] == "auto")
    t, pd = _best(lambda: K.plot_data("s9_cfar", st, run, {"s9_cfar_sum_rtol": 0.5}, explicit=True), 2)
    assert pd.status == "EVALUATED" and t > 3.0 * auto                                  # EMPIRICAL: measured about 0.7 s against 0.03 s: a view of a 1024 x 1024 map is a Run-button operation


def test_a_stale_or_refused_result_costs_nothing_and_draws_nothing():
    st, run = scene(SAW)
    other = L.set_field(st, "if_chain.lpf_fc_hz", 2500.0)
    t, pd = _best(lambda: K.plot_data("s7_spectrum", other, run))
    assert pd.status == "STALE" and t < 0.01 and not pd.series
