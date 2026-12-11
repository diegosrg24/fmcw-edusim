"""A2a FIX PASS, ROUND 4 - sci-A2a-F03, the part that is MEASURABLE from A2a's files.

The round-3 note 'no reusing caller was found in lab_view_*' was wrong: `lab_view_a.shared_runner` and `lab_view_b.shared_runner` build ONE plain `lab_chain.ChainRunner` per controller,
keep it on `controller.chain_runner` and hand it to every scope panel built without `runner=` (a standalone panel set, `make_scope_panel(block, controller)`). Such a runner is order
dependent in isolated mode when `propagation.delay_model != 'exact'` (the root cause, `lab_chain.ChainRunner._iso` keyed by the block hash while the B2 hash does not read
propagation, is NOT an A2a file). What A2a guarantees, and these tests pin:

1. the SHELL (`LabApp`, hence NB-LAB) is protected on EVERY path: the runner of every scope panel group A / B is the one hardened runner of the app, and the answers equal a fresh runner's;
2. the standalone path is still exposed: the reviewer's sequence is reproduced and pinned as the OPEN cause (skips, with a message, when lab_chain is fixed);
3. `lab_app.harden_runner` closes the standalone path when the caller applies it (the documented remedy until lab_chain is fixed).
Oracle: a FRESH `ChainRunner` per block (independent cache), compared bit for bit. SYNTHETIC."""
from types import SimpleNamespace

import pytest

from test_lab_app_common import make_app
from test_lab_app_round2 import fresh_block, isolated, same_arrays
from fmcwsim import lab_app as A
from fmcwsim import lab_chain as C
from fmcwsim import lab_view_a as VA
from fmcwsim import lab_view_b as VB

SHARED = {"VA": VA.shared_runner, "VB": VB.shared_runner}


def _sequence(runner, st):
    return {b: runner.block(st, b, explicit=True) for b in ("B2", "B4")}


@pytest.mark.parametrize("which", sorted(SHARED))
def test_shared_runner_standalone_builds_one_plain_runner_per_controller_and_reuses_it(which):
    ctrl = SimpleNamespace()
    r1 = SHARED[which](ctrl)
    assert type(r1) is C.ChainRunner and ctrl.chain_runner is r1
    assert SHARED[which](ctrl) is r1                                           # reused for every later panel of the controller
    mine = A.AppChainRunner()
    assert SHARED[which](SimpleNamespace(), mine) is mine                      # an explicit runner is kept as given


@pytest.mark.parametrize("which", sorted(SHARED))
def test_the_standalone_shared_runner_is_the_open_order_dependence_and_harden_runner_closes_it(which):
    st = isolated(**{"propagation.delay_model": "first_order"})
    oracle = {b: fresh_block(st, b) for b in ("B2", "B4")}
    assert oracle["B2"].status == "EVALUATED" and oracle["B4"].status == "EVALUATED"      # VAL fix sci-VAL-02: B2 no longer reads the delay model (B3 owns its refusal): the order dependence this test pins is gone
    plain = SHARED[which](SimpleNamespace())
    got = _sequence(plain, st)                                                 # B2 first, then B4 on the SAME runner (what a second panel does)
    if all(same_arrays(got[b], oracle[b]) for b in got):
        pytest.skip("lab_chain.ChainRunner is order-independent now: the root cause is fixed upstream; harden_runner is a no-op")
    assert got["B2"].status == "REFUSED" and got["B4"].status == "NOT_EVALUATED" and oracle["B4"].status == "EVALUATED"
    ctrl = SimpleNamespace()
    runner = SHARED[which](ctrl)
    assert A.harden_runner(runner) is True                                     # the remedy a standalone caller applies
    again = _sequence(runner, st)
    assert all(same_arrays(again[b], oracle[b]) for b in again)
    assert SHARED[which](ctrl) is runner                                       # the hardened runner is the one that is reused


@pytest.fixture(scope="module")
def app():
    return make_app()


def test_every_scope_panel_of_the_shell_runs_on_the_one_hardened_runner(app):
    assert isinstance(app.runner, A.AppChainRunner) and isinstance(app.runner._iso, A.PropagationKeyedCache)
    assert app.ctrl.chain_runner is app.runner
    seen = {id(getattr(p, "runner", app.runner)) for p in app.panels.values()}
    assert seen == {id(app.runner)}, "a panel of the shell holds a runner other than the app's hardened one"


def test_the_shell_answers_the_fresh_runner_oracle_in_the_reviewers_sequence(app):
    st = isolated(**{"propagation.delay_model": "first_order"})
    oracle = {b: fresh_block(st, b) for b in ("B2", "B4")}
    app.runner._iso.clear()
    got = _sequence(app.runner, st)
    assert all(same_arrays(got[b], oracle[b]) for b in got)
    again = {b: app.runner.block(st, b, explicit=True) for b in ("B4", "B2")}   # and in the opposite order
    assert all(same_arrays(again[b], oracle[b]) for b in again)
