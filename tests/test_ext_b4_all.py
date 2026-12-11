"""PB4 -- EVERY reference scenario of fmcwsim/ext_reference.py is RUN end to end exactly as it declares: `expected_run` RUNS (every planned SUPPORTED step produces an estimate whose frequency is within
a small fraction of the physical resolution 1 / T_obs and whose amplitude is within a stated room of the truth, evaluated AFTER the estimates) or REFUSED_AT_RUN (the named parameter). The
detailed budgets of each family are in test_ext_b4_cw / fmcw / sfcw; this file is the coverage statement: waveform x real / I/Q x single / heterogeneous x no chain / chain x lab / scaled. SYNTHETIC.

RUN-ONLY scenarios (PB4-R1): the six REAL SFCW references (R-SFCW-DISPLACEMENT-REAL: NOT IMPLEMENTED / NOT VERIFIED, no signed-displacement route for a real SFCW record) plan NO recovery
step, so for them the estimator loop below is EMPTY: the test only checks that the chain runs end to end and produces a real, uncertified record. They are NOT validated by a recovery
(test_ext_b4_fixes pins that they are exactly those six).

Tolerances: frequency |f - f_m| <= 5 % of 1 / T_obs (EMPIRICAL: observed <= 1e-3 of the resolution; the resolution is the physical limit, never claimed tighter); amplitude |A / x_r - 1| <= 15 %
(EMPIRICAL envelope of the DERIVED terms of the detailed files: observed <= 3.8 % for the real CW record whose |.|-based estimator bias dominates, <= 1.3 % elsewhere).
"""
import pytest

from fmcwsim import ext_chain as ec
from fmcwsim import ext_reference as xr

NAMES = xr.names()


@pytest.mark.parametrize("name", NAMES)
def test_the_reference_runs_as_declared_and_the_estimates_are_inside_the_stated_rooms(name):
    ref = xr.by_name(name)
    if ref.expected_run["status"] == "REFUSED_AT_RUN":
        with pytest.raises(ec.ExtChainRefusal) as ex:
            ec.run(ref.scenario)
        assert ex.value.parameter == ref.expected_run["parameter"]
        return
    run = ec.run(ref.scenario)
    assert run.label == "SYNTHETIC" and run.certified is False and run.record is not None and run.record.is_iq == (ref.architecture == "iq")
    supported = {s["name"] for s in ref.planned_steps if s["status"] == "SUPPORTED"}
    assert set(run.dsp) == supported == {s.name for s in ref.scenario.dsp}
    assert supported or (ref.waveform == "sfcw" and ref.architecture == "real")          # an empty estimator loop is allowed ONLY for the real SFCW (run-only) references
    ev = ec.evaluate(run)
    assert set(ev.steps) == supported
    for nm in supported:
        e = ev.steps[nm]
        assert abs(e.errors["frequency_hz"]) <= 0.05 * e.uncertainty["resolution_hz"], (nm, e.errors["frequency_hz"], e.uncertainty["resolution_hz"])
        rel = e.errors["amplitude_rel"] if "amplitude_rel" in e.errors else e.errors["x_r_rel"]
        assert abs(rel) <= 0.15, (nm, rel)
        assert e.label == "SYNTHETIC"
    # the stage statuses of the run are the ones the description announces
    assert run.status("if").status == ("EVALUATED" if ref.with_if else "NOT_REQUESTED") and run.status("adc").status == "EVALUATED"
    if ref.with_if and ref.waveform != "cw":
        assert run.if_.bound_status == "DERIVED_CONDITIONAL" and run.scenario.osc_swept_if()
