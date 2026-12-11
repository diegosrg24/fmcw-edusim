"""B2a fix pass 1, finding B2a-REV-01 (campaign C, 2026-11-30): the title of an 'Advanced parameters' accordion and the list of hidden controls INSIDE it must not disagree.
The title counts the controls hidden in the accordion; the list also names the ESSENTIAL controls hidden in the open group above. Since the fix the list is split in two sub-lists
(lab_ui.HIDDEN_HERE_HEAD / HIDDEN_ESSENTIAL_HEAD) whenever an essential control is hidden: the 'here' count equals the title's hidden count, and each sub-list holds exactly the
controls the independent oracle says are hidden in that place. Scopes 4, 5 and 6, in-process with the real ipywidgets objects. Oracles: lab_core's registry `when` conditions
(`active`, from test_lab_b2a_layout), the 'no pattern -> the angles have no effect' rule, the researcher's essential sets written out in test_lab_b2a_layout. SYNTHETIC."""
import re

import pytest

from test_lab_view_b_common import World  # noqa: F401  (sets sys.path)
from test_lab_b2a_layout import RES_B5, active, no_effect
from fmcwsim import lab_core as L
from fmcwsim import lab_ui as U
from fmcwsim import lab_view_b as VB

SECTION = re.compile(r"<b>([^<]*?) \((\d+)\): inactive for this configuration, each with the reason</b><ul>(.*?)</ul>", re.S)
CODE = re.compile(r"<code>(.*?)</code>")


def sections(markup: str) -> dict:
    """{heading: (stated count, [paths])} parsed from the list markup (independent of lab_ui's helper)."""
    out = {}
    for head, n, body in SECTION.findall(markup):
        out[head] = (int(n), CODE.findall(body))
    return out


def title_hidden(title: str) -> int:
    m = re.search(r", (\d+) hidden", title)
    return int(m.group(1)) if m else 0


def check_split(markup: str, title: str, here: set, essential: set):
    """The list agrees with the title and with the oracle's two sets."""
    sec = sections(markup)
    assert title_hidden(title) == len(here), (title, here)
    if not here and not essential:
        assert markup == ""
        return
    if not essential:                                                                   # nothing hidden above: the one-list wording, its count == the title's
        assert set(sec) == {"Hidden"} and sec["Hidden"][0] == len(sec["Hidden"][1]) == len(here) and set(sec["Hidden"][1]) == here
        return
    assert U.HIDDEN_ESSENTIAL_HEAD in sec and "Hidden" not in sec
    n_up, up = sec[U.HIDDEN_ESSENTIAL_HEAD]
    assert n_up == len(up) == len(essential) and set(up) == essential
    if here:
        n_here, lst = sec[U.HIDDEN_HERE_HEAD]
        assert n_here == len(lst) == len(here) == title_hidden(title) and set(lst) == here     # the title and the 'here' list say the same number
        assert markup.index(U.HIDDEN_HERE_HEAD) < markup.index(U.HIDDEN_ESSENTIAL_HEAD)
    else:
        assert U.HIDDEN_HERE_HEAD not in sec


def test_the_markup_without_essential_controls_is_the_one_list_wording_of_every_scope():
    items = [("a.b", "why <1>"), ("c.d", "because")]
    old = ('<div style="font-size:88%"><b>Hidden (2): inactive for this configuration, each with the reason</b><ul>'
           '<li><code>a.b</code>: why &lt;1&gt;</li><li><code>c.d</code>: because</li></ul></div>')           # the pre-fix wording, written out
    assert U.hidden_list_markup(items) == old == U.hidden_list_markup(items, essential=("x.y",))   # no hidden essential: unchanged
    assert U.hidden_list_markup([]) == "" == U.hidden_list_markup([], essential=("a.b",))
    split = sections(U.hidden_list_markup(items, essential=("c.d",)))
    assert split == {U.HIDDEN_HERE_HEAD: (1, ["a.b"]), U.HIDDEN_ESSENTIAL_HEAD: (1, ["c.d"])}
    assert sections(U.hidden_list_markup(items, essential=("a.b", "c.d"))) == {U.HIDDEN_ESSENTIAL_HEAD: (2, ["a.b", "c.d"])}


# ============================================================================================ scope 4 (one accordion for every target)
def b4_oracle(st):
    here, ess = set(), set()
    for t in st.targets.targets:
        for f in VB.TARGET_ADVANCED_FIELDS:
            p = f"targets[{t.id}].{f}"
            if not active(st, p) or no_effect(st, p):
                here.add(p)
        for f in VB.ESSENTIAL_CONTROLS["B4"]:
            p = f"targets[{t.id}].{f}"
            if f in U.TargetTable.FIELDS and not active(st, p):
                ess.add(p)
    return here, ess


@pytest.mark.parametrize("pattern", ["none", "circular_aperture"])
def test_scope4_the_title_count_and_the_hidden_list_agree(pattern):
    st0 = L.default_state("scaled_educational")
    w = World(state=L.set_fields(st0, {"rx.pattern": pattern}) if pattern != "none" else st0, blocks=("B4",), start=False)
    te = w.panels["B4"].targets
    te.add()
    te.row(te._ids[1])["motion"].widget.value = "constant_velocity"
    w.settle()
    here, ess = b4_oracle(w.state)
    assert ess and (bool(here) == (pattern == "none"))                                 # the default scene hides essentials in the rows (the other motion's fields)
    check_split(te.hidden_html.value, te.advanced_acc.get_title(0), here, ess)
    assert set(te.hidden_paths) == here | ess


# ============================================================================================ scopes 5 and 6 (lab_ui.hidden_controls_html with the essential paths)
@pytest.mark.parametrize("edits", [(), (("rx.noise_enabled", True),), (("rx.noise_enabled", True), ("mixer.noise_mode", "envelope")), (("rx.pattern", "circular_aperture"),)])
def test_scope5_the_title_count_and_the_hidden_list_agree(edits):
    st = L.set_fields(L.default_state("scaled_educational"), dict(edits)) if edits else L.default_state("scaled_educational")
    w = World(state=st, blocks=("B5",), start=False)
    p = w.panels["B5"]
    hidden = {path for path, s in p.slots.items() if not active(w.state, path) and not s.row.flag_status}   # the oracle of test_lab_b2a_layout (scope 5 has no angle)
    ess = {x for x in hidden if x in RES_B5}
    check_split(p.hidden_html.value, p.advanced_acc.get_title(0), hidden - ess, ess)
    if not edits:
        assert ess == {"rx.antenna_temperature_k", "rx.lna_noise_figure_db", "rx.noise_bandwidth_hz", "mixer.noise_seed"}    # the review's B5 case


def test_scope5_the_split_list_follows_a_live_edit():
    w = World(blocks=("B5",), start=False)
    p = w.panels["B5"]
    assert U.HIDDEN_ESSENTIAL_HEAD in p.hidden_html.value
    w.store.set("rx.noise_enabled", True)
    w.store.set("mixer.noise_mode", "envelope")
    w.settle()
    hidden = {path for path, s in p.slots.items() if not active(w.state, path) and not s.row.flag_status}
    assert not (hidden & RES_B5)
    check_split(p.hidden_html.value, p.advanced_acc.get_title(0), hidden, set())


def test_scope5_the_hidden_seed_says_that_the_realization_display_still_uses_it():
    """B2a-REV-02 (wording only; the activity rule stays the registry's, DECISIONS_PENDING row 8). Oracle of the claim: lab_compute_b's s5.before_after with noise = 'realization' and
    no plot seed, drawn on the SAME state with the mixer noise OFF, is the draw of the option seed equal to mixer.noise_seed and changes with mixer.noise_seed."""
    import numpy as np
    import test_lab_compute_b_common as K
    from test_lab_compute_b_s5 import nbb3
    from fmcwsim import lab_compute_b as CBm
    opts = {"noise": "realization", "noise_n_samples": 1024}
    st = nbb3(*K.static(1.5, 0.7, 0.9), ("mixer.noise_seed", 777))
    assert st.mixer.noise_mode == "off" and not active(st, "mixer.noise_seed") and st.rx.noise_enabled
    res = K.run6(st)
    lab = CBm.plot_data("s5.before_after", st, res, opts).trace("output, noisy (realization)").y
    assert np.array_equal(lab, CBm.plot_data("s5.before_after", st, res, dict(opts, noise_seed=777)).trace("output, noisy (realization)").y)
    st2 = L.set_fields(st, {"mixer.noise_seed": 778})
    assert not np.array_equal(lab, CBm.plot_data("s5.before_after", st2, K.run6(st2), opts).trace("output, noisy (realization)").y)    # the hidden field is NOT without effect
    w = World(state=st, blocks=("B5", "B6"), start=False)
    s = w.panels["B5"].slots["mixer.noise_seed"]
    reason = s.hidden_by.get("inactive", "")
    assert s.hidden and reason.startswith(U._is_active(w.state, "mixer.noise_seed")[1]) and VB.B5_SEED_NOTE in reason
    assert VB.B5_SEED_NOTE in w.panels["B5"].hidden_html.value.replace("&#x27;", "'")
    r6 = w.panels["B6"].rows["mixer.noise_seed"]
    assert r6 is s.row and all(VB.B5_SEED_NOTE not in v for v in r6.hidden_by.values())          # scope 6's presentation of the shared row is untouched


def test_scope6_the_title_count_and_the_hidden_list_agree():
    w = World(blocks=("B6",), start=False)
    p = w.panels["B6"]
    ess_paths = set(VB.ESSENTIAL_CONTROLS["B6"])
    hidden = {path for path, r in p.rows.items() if r.hidden}
    for path in hidden:
        assert not active(w.state, path) or path in U.NO_EFFECT_RULES, path            # hidden only for a registry or a documented no-effect reason
    check_split(p.hidden_html.value, p.advanced_acc.get_title(0), hidden - ess_paths, hidden & ess_paths)
