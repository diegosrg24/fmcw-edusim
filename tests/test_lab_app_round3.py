"""A2a FIX PASS, ROUND 3 - what the shell CAN do about the three findings that remained (the rest is in files that A2a does not own and is stated in IMPLEMENTATION_NOTES section 11):

* sci-A2a-F03 (plain `lab_chain.ChainRunner` order dependence in isolated mode when `propagation.delay_model != 'exact'`): the cause is in lab_chain (`_iso` keyed by the block hash,
  whose B2 part does not read propagation). The shell's share: a plain runner HANDED TO the shell is hardened (`lab_app.harden_runner`). Oracle: a FRESH ChainRunner per block, compared bit for bit.
* ped-A2a-P10 (layout): scopes 1-3 listed 8 - 13 content accordions before the controls; scopes 4-9 hold them in ONE `Theory` accordion. The shell now gives scopes 1-3 the same shape.
  Oracles: a freshly built `lab_ui.scope_header` of the same text (titles and bodies of the sections), the widget multiset of an app built WITHOUT the grouping (nothing lost, nothing
  added except the outer accordion), and an independent document-order walk that counts the accordion headers a learner meets before the first figure.
* ui-A2a-N01 (lab_ui.py:1839, y label '()' of a unit '1'): lab_ui is not an A2a file; no test here.
Equality of arrays is exact (deterministic chain). SYNTHETIC."""
from collections import Counter

import ipywidgets as W
import pytest

from test_lab_app_common import make_app, reset_app
from test_lab_app_round2 import fresh_block, isolated, same_arrays
from fmcwsim import lab_app as A
from fmcwsim import lab_chain as C
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U


@pytest.fixture(scope="module")
def app():
    return make_app()


# ---------------------------------------------------------------------------------------------------------------- F03: the plain runner handed to the shell
ORDER_CASES = {"B2 then B4": ("B2", "B4"), "B4 then B2": ("B4", "B2")}


def _plain_after(order, st):
    r = C.ChainRunner()
    return {b: r.block(st, b, explicit=True) for b in order}


def test_a_hardened_plain_runner_gives_the_fresh_runner_answer_in_every_order():
    st = isolated(**{"propagation.delay_model": "first_order"})
    oracle = {b: fresh_block(st, b) for b in L.BLOCKS}
    assert oracle["B3"].status == "REFUSED" and oracle["B2"].status == "EVALUATED" and oracle["B4"].status == "EVALUATED"      # VAL fix sci-VAL-02: B3 owns the delay-model refusal
    for label, order in ORDER_CASES.items():
        r = C.ChainRunner()
        assert A.harden_runner(r) is True
        for b in order:
            assert same_arrays(r.block(st, b, explicit=True), oracle[b]), (label, b)
    r = C.ChainRunner()
    A.harden_runner(r)
    run = r.run(st, "B9", explicit=True, with_truth=False)                        # the one-call form, then a single block asked afterwards
    for b in L.BLOCKS:
        assert same_arrays(run.blocks[b], oracle[b]), b
    assert same_arrays(r.block(st, "B4", explicit=True), oracle["B4"])


def test_the_plain_runner_itself_is_still_order_dependent_this_is_the_open_root_cause():
    """Pins the OPEN cause in lab_chain (not an A2a file). If lab_chain is fixed this test says so and `harden_runner` becomes a harmless no-op."""
    st = isolated(**{"propagation.delay_model": "first_order"})
    oracle = {b: fresh_block(st, b) for b in ("B2", "B4")}
    got = _plain_after(("B2", "B4"), st)
    if all(same_arrays(got[b], oracle[b]) for b in got) and same_arrays(_plain_after(("B4", "B2"), st)["B2"], oracle["B2"]):
        pytest.skip("lab_chain.ChainRunner is order-independent now: the root cause is fixed upstream; harden_runner is a no-op")
    assert not same_arrays(got["B4"], oracle["B4"]) or not same_arrays(_plain_after(("B4", "B2"), st)["B2"], oracle["B2"])


def test_harden_runner_touches_only_a_plain_chain_runner_and_is_idempotent():
    plain = C.ChainRunner()
    integrated_cache = plain.cache
    assert A.harden_runner(plain) is True and isinstance(plain._iso, A.PropagationKeyedCache) and plain.cache is integrated_cache
    first = plain._iso
    assert A.harden_runner(plain) is False and plain._iso is first                 # already hardened: the cache (and what it holds) is kept
    assert A.harden_runner(A.AppChainRunner()) is False

    class Duck:                                                                      # not a ChainRunner: left alone
        _iso = "mine"
    d = Duck()
    assert A.harden_runner(d) is False and d._iso == "mine"


def test_a_plain_runner_handed_to_the_shell_is_hardened_and_the_shell_agrees_with_the_oracle():
    plain = C.ChainRunner()
    a = make_app(runner=plain)
    assert a.runner is plain and isinstance(plain._iso, A.PropagationKeyedCache)
    a.store.set("mode", "isolated")
    a.settle()
    a.store.set("propagation.delay_model", "first_order")
    a.settle()
    a.ctrl.run()
    a.settle()
    st = a.store.state
    assert st.mode == "isolated" and st.propagation.delay_model == "first_order"
    for b in ("B1", "B2", "B4", "B5", "B9"):
        assert same_arrays(a.ctrl.result(b), fresh_block(st, b)), b
    assert a.ctrl.block_status("B3") == "REFUSED" and a.ctrl.block_status("B2") == "CURRENT"


# ---------------------------------------------------------------------------------------------------------------- P10: the theory of scopes 1-3 in ONE accordion
INPUTS = (W.FloatSlider, W.FloatLogSlider, W.IntSlider, W.FloatText, W.BoundedFloatText, W.IntText, W.BoundedIntText, W.Dropdown, W.ToggleButtons, W.Checkbox, W.Text)


def _doc_order(w, collapsed=False):
    """Depth-first document order -> (widget, inside a collapsed accordion / tab page). Independent of lab_ui.walk."""
    yield w, collapsed
    if isinstance(w, (W.Accordion, W.Tab)):
        sel = getattr(w, "selected_index", None)
        for i, c in enumerate(w.children):
            yield from _doc_order(c, collapsed or sel != i)
    else:
        for c in getattr(w, "children", ()) or ():
            yield from _doc_order(c, collapsed)


def _headers_before_first_figure(panel):
    n = 0
    for w, coll in _doc_order(panel.widget):
        if isinstance(w, W.Image) or (isinstance(w, W.Output) and not coll):
            break
        if not coll and isinstance(w, W.Accordion):
            n += len(w.children)
    return n


def test_scopes_1_to_3_hold_their_content_sections_in_one_collapsed_theory_accordion(app):
    for blk in ("B1", "B2", "B3"):
        p = app.panels[blk]
        head = p.header
        assert len(head.children) == 2 and head.children[1] is p.theory
        th = p.theory
        assert isinstance(th, W.Accordion) and len(th.children) == 1 and th.selected_index is None and th.get_title(0) == A.THEORY_TITLE
        inner = th.children[0]
        assert isinstance(inner, W.Accordion) and inner.selected_index is None and len(inner.children) >= 8
        oracle = U.scope_header(p.text).children[1]                                  # the sections as lab_ui builds them for the same text
        assert [inner.get_title(i) for i in range(len(inner.children))] == [oracle.get_title(i) for i in range(len(oracle.children))]
        assert [c.value for c in inner.children] == [c.value for c in oracle.children]
        assert th._lab_tag == f"view:{blk}:theory" and inner._lab_tag == f"scope:{p.text.scope_id}:sections"
        assert not any(isinstance(w, INPUTS) for w in U.walk(head))                  # the header holds no control: the controls were not touched


def test_the_grouping_loses_and_adds_nothing_but_the_outer_accordion(monkeypatch):
    grouped = make_app(start=False)
    monkeypatch.setattr(A.LabApp, "_group_theory", lambda self: None)
    plain = make_app(start=False)
    for blk in L.BLOCKS:
        cg = Counter(type(w).__name__ for w in U.walk(grouped.panels[blk].widget))
        cp = Counter(type(w).__name__ for w in U.walk(plain.panels[blk].widget))
        extra = cg - cp
        assert not (cp - cg), blk                                                      # nothing lost
        if blk in ("B1", "B2", "B3"):
            assert extra == Counter({"Accordion": 1}), (blk, extra)                    # the only addition: the outer Theory accordion
        else:
            assert not extra, (blk, extra)                                             # scopes 4-9 already had it


def _tagged(w, tag, seen=None):
    """The widgets of the tree below `w` whose lab tag is `tag` (an independent walk of `.children`, not lab_ui.walk)."""
    seen = set() if seen is None else seen
    if id(w) in seen:
        return []
    seen.add(id(w))
    out = [w] if getattr(w, "_lab_tag", None) == tag else []
    for c in getattr(w, "children", ()) or ():
        out += _tagged(c, tag, seen)
    return out


def test_a_learner_meets_the_same_few_accordion_headers_before_the_first_figure_in_every_scope(app):
    """Measured before the change (build_lab/A2a/verify/v33_p10_layout_round2.py): 15 headers in scopes 1-3, 3 in 4-6, 2 in 7-9. Then the two groups of the first half had the
    same shape (Theory, Experiments, + the plot / record folds of the view).
    ONE presentation policy (VAL3 for scopes 6-9; I1, researcher P2, for scopes 1-3; build_lab/B1c/IMPLEMENTATION_NOTES.md): every scope that declares an Essential group shows it
    open and puts every other control under exactly ONE collapsed 'Advanced parameters' accordion; scope 1 also keeps its display-only view-window fields (lab_core `local`) in their
    own collapsed 'Display options' accordion (the role the 'Display options' bar has in scopes 7-9, already counted there). No other header is added before the first figure: the
    lists of hidden controls are inside the Advanced accordion, and scope 9's acquisition table sits after the figure (B1b). Exact per-scope numbers, not a bound."""
    from fmcwsim import lab_view_a as VA
    from fmcwsim import lab_view_b as VB
    from fmcwsim import lab_view_c as VC
    got = {b: _headers_before_first_figure(app.panels[b]) for b in L.BLOCKS}
    # the base shape, measured before the Essential / Advanced passes (3 for scopes 1-6, 2 for scopes 7-9; build_lab/I1 and B1b DECISIONS_PENDING)
    before = {"B1": 3, "B2": 3, "B3": 3, "B4": 3, "B5": 3, "B6": 3, "B7": 2, "B8": 2, "B9": 2}
    declared = set(VA.ESSENTIAL_CONTROLS) | set(VB.ESSENTIAL_CONTROLS) | {"B" + s[1:] for s in VC.ESSENTIAL_CONTROLS}         # the scopes that declare an Essential group
    has_advanced = {b: int(getattr(app.panels[b], "advanced_acc", None) is not None) for b in L.BLOCKS}
    assert has_advanced == {b: int(b in declared) for b in L.BLOCKS}, (has_advanced, declared)                                 # the policy: one Advanced accordion iff an Essential group
    # H2 (2026-11-30): applies build_lab/B2a/DECISIONS_PENDING.md row 1 -- the old pin ('scopes 4 / 5 have no Essential / Advanced split', B4: 0, B5: 0) stated the GAP B2a closed
    assert has_advanced == {"B1": 1, "B2": 1, "B3": 1, "B4": 1, "B5": 1, "B6": 1, "B7": 1, "B8": 1, "B9": 1}                    # pinned: every scope of the first half has its Essential / Advanced split (B2a)
    for b in L.BLOCKS:
        acc = getattr(app.panels[b], "advanced_acc", None)
        if acc is not None:
            assert isinstance(acc, W.Accordion) and len(acc.children) == 1 and acc.selected_index is None, b                    # ONE section, collapsed
    view_window = {b: len(_tagged(app.panels[b].widget, f"view:{b}:view-window")) for b in L.BLOCKS}
    assert view_window == {b: int(b == "B1") for b in L.BLOCKS}, view_window                                                   # scope 1's display-only accordion
    assert app.panels["B1"].view_acc.selected_index is None
    assert got == {b: before[b] + has_advanced[b] + view_window[b] for b in L.BLOCKS}, got
    # H2: B2a DECISIONS_PENDING row 1 (old: got["B4"] + 1 == ... and got["B6"] == got["B4"] + 1, i.e. scope 4 one header short of scopes 2 / 3 / 6: the gap B2a closed)
    assert got["B2"] == got["B3"] == got["B4"] == got["B5"] == got["B6"] == got["B1"] - 1, got                               # the shapes of the first half, stated directly


def test_the_theory_grouping_is_idempotent_and_leaves_other_shapes_alone(app):
    before = {b: app.panels[b].header.children for b in L.BLOCKS}
    app._group_theory()
    assert all(app.panels[b].header.children == before[b] for b in L.BLOCKS)
    reset_app(app)
