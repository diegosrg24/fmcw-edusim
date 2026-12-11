"""A1b - the pedagogical content of scopes 4-6 (fmcwsim/lab_text_b.py): completeness, form, honesty of the references, existence of every named fmcwsim function, notebook sections and named refusals.
Everything here checks the DATA (no numerical engine). The numerical content (equations, derivations, claims) is checked against fmcwsim in test_lab_text_b_equations.py, the predicates and the control effects
in test_lab_text_b_predicates.py. SYNTHETIC."""
import re
from pathlib import Path

import pytest

from test_lab_ui_common import L, U  # noqa: F401  (puts the repository on sys.path)
from fmcwsim import ext_chain
from fmcwsim import lab_text_b as T
from test_lab_text_b_common import all_text as _all_text, strings as _strings

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ("B4", "B5", "B6")


def test_the_module_is_internally_consistent():
    assert T.check_all() == []


def test_scope_registry_and_ids():
    assert tuple(T.SCOPE_TEXTS) == BLOCKS and tuple(T.PLOT_IDS) == BLOCKS
    assert dict(T.SCOPE_IDS) == {"B4": "scope4_targets", "B5": "scope5_rx", "B6": "scope6_mixer_iq"}
    for b in BLOCKS:
        t = T.scope_text(b)
        assert isinstance(t, U.ScopeText) and t.block == b and t.scope_id == T.SCOPE_IDS[b]
        assert tuple(p.plot_id for p in t.plots) == T.PLOT_IDS[b]
        assert U.check_scope_text(t) == []
    ids = [i for b in BLOCKS for i in T.PLOT_IDS[b]]
    assert len(ids) == 15 == len(set(ids)) == len(T.all_plot_texts())
    assert [len(T.PLOT_IDS[b]) for b in BLOCKS] == [6, 3, 6]                    # the plots of the task specification
    for i in ids:
        assert T.plot_text(i).plot_id == i
    with pytest.raises(L.LabRefusal) as e:
        T.plot_text("s9.nothing")
    assert e.value.parameter == "plot_id"
    with pytest.raises(L.LabRefusal) as e:
        T.scope_text("B1")
    assert e.value.parameter == "block"


@pytest.mark.parametrize("plot_id", [i for b in BLOCKS for i in T.PLOT_IDS[b]])
def test_every_plot_has_the_seven_items_with_substance(plot_id):
    pt = T.plot_text(plot_id)
    assert U.check_plot_text(pt) == []
    for attr, label in U.PLOT_ITEMS:
        items = (getattr(pt, attr),) if isinstance(getattr(pt, attr), str) else tuple(getattr(pt, attr))
        text = " ".join(items)
        assert len(text.split()) >= (8 if attr == "question" else 18), (plot_id, label, "an item of a plot explanation needs real content, not a stub")
    concl = " ".join((pt.conclusions,) if isinstance(pt.conclusions, str) else pt.conclusions)
    assert "Valid:" in concl and "Unsupported:" in concl                         # item 7 is valid AND unsupported conclusions
    ax = " ".join((pt.axes_units,) if isinstance(pt.axes_units, str) else pt.axes_units)
    assert "x" in ax.lower() and re.search(r"\b(m|s|Hz|V|rad|dB|W|m/s)\b|\\mathrm|\[", ax), plot_id     # axes AND units are named


def test_scope_sections_are_complete():
    mins = {"equations": 11, "derivations": 5, "units": 15, "assumptions": 7, "correspondence": 6, "limitations": 6, "references": 5}
    for b in BLOCKS:
        t = T.scope_text(b)
        for k, n in mins.items():
            assert len(getattr(t, k)) >= n, (b, k, len(getattr(t, k)))
        assert len(t.validity) == len(T.VALIDITY_PREDICATES[b]) >= 4
        assert len(t.interpretation) == len(T.CONTROL_EFFECTS[b]) >= 12
        assert len(T.EXPERIMENTS[b]) >= 3
        labels = [e.label for e in t.equations]
        assert len(set(labels)) == len(labels)
        titles = [d.title for d in t.derivations]
        assert len(set(titles)) == len(titles)
        assert "SYNTHETIC" in " ".join(t.limitations) and "SYNTHETIC" in " ".join(t.assumptions + t.limitations)


def test_each_scope_states_its_boundary_vocabulary():
    t4, t5, t6 = (T.scope_text(b) for b in BLOCKS)
    txt4 = " ".join(_all_text("B4"))
    assert "DEFERRED" in txt4 and "REFUSED" in txt4 and "R-CLUTTER" in txt4                       # clutter is named and refused
    assert "MECHANICAL" in txt4 and "NOT the Doppler frequency" in " ".join(e.effect for e in T.CONTROL_EFFECTS["B4"])
    assert "RECEDING" in txt4 and "ground" in txt4.lower() and "truth" in txt4.lower()               # sign convention and the truth rule
    txt5 = " ".join(_all_text("B5"))
    assert "budget" in txt5 and "realization" in txt5 and "N-NOISE-BOUND" in txt5 and "model_prediction" in txt5
    assert "never deactivates the physical target" in txt5 or "never removes a target" in txt5
    txt6 = " ".join(_all_text("B6"))
    assert "physical_real" in txt6 and "representation" in txt6 and "baseband" in txt6.lower()       # which representations are physical and which are baseband equivalents
    # C2b (gap pin changed, build_lab/C2b/IMPLEMENTATION_NOTES.md section 6): leakage is offered since C1, with ASSUMED values (laboratory leakage UNKNOWN) and the feedthrough outside the difference channel
    assert "ASSUMED" in txt6 and "UNKNOWN" in txt6 and "mixer_leakage" in txt6 and "L-LEAKAGE-FEED-DIFFERENCE" in txt6
    for b in BLOCKS:                                                                                 # nothing is certified, no laboratory value is claimed
        txt = " ".join(_all_text(b))
        assert "certified" in txt or "SYNTHETIC" in txt
        assert not re.search(r"\bcertified (bound|value)\b", txt.replace("never certified", "").replace("not certified", ""))
    assert "EQUAL" in " ".join(_strings(T.plot_text("s6.iq_plane")))                                 # equal axis scales are part of the plane's explanation


def test_texts_are_plain_ascii():
    for b in BLOCKS:
        for s in _all_text(b):
            assert s.isascii(), (b, [c for c in s if not c.isascii()][:5], s[:60])


def _balanced(s, o, c):
    d = 0
    for ch in s:
        d += (ch == o) - (ch == c)
        if d < 0:
            return False
    return d == 0


# the commands that MathJax and LaTeX both define (checked by eye against the MathJax supported-commands list); a typo such as \fracc or \lamda is not in it
_LATEX_OK = frozenset(r"frac sqrt sin cos log arg max pi tau varphi phi psi Gamma sigma lambda kappa beta epsilon gamma delta theta Theta omega Delta approx sum prod mathrm mathbf quad qquad big Big "
                      r"left right cdot propto Rightarrow mapsto to tfrac ge le lt ll pm text times dot hat tilde overline infty".split())


def test_latex_is_well_formed():
    used = set()
    for b in BLOCKS:
        t = T.scope_text(b)
        for e in t.equations:
            assert "$" not in e.latex and "\\\\" not in e.latex, e.label
            assert _balanced(e.latex, "{", "}"), e.label
            assert e.latex.count("(") == e.latex.count(")") and e.latex.count("[") == e.latex.count("]"), e.label
            assert e.latex.count(r"\left") == e.latex.count(r"\right"), e.label
            used |= set(re.findall(r"\\([A-Za-z]+)", e.latex))
        for s in _all_text(b):
            dollars = s.replace("$$", "").count("$")
            assert dollars % 2 == 0, (b, s[:80])                                      # every inline formula is closed
            assert s.count("$$") % 2 == 0, (b, s[:80])
            for m in re.finditer(r"\$\$?([^$]*)\$\$?", s):
                assert _balanced(m.group(1), "{", "}"), (b, m.group(1)[:60])
                used |= set(re.findall(r"\\([A-Za-z]+)", m.group(1)))
    assert used <= _LATEX_OK, sorted(used - _LATEX_OK)
    assert {"frac", "sqrt", "kappa", "varphi", "epsilon", "Gamma"} <= used                     # and the scan really saw the formulas


def test_equation_latex_is_html_safe_because_lab_ui_inserts_it_unescaped():
    """lab_ui.scope_section_html puts Equation.latex into the HTML as it is (a raw < would open a tag and swallow the rest of the formula: seen in the browser). A relation sign is written \\lt."""
    for b in BLOCKS:
        for e in T.scope_text(b).equations:
            assert "<" not in e.latex and "&" not in e.latex and ">" not in e.latex, e.label
            assert "<" not in e.latex.replace("\\lt", ""), e.label


def test_no_long_verbatim_quotation_marks():
    """The task rule: no quotation marks around more than 15 words (no copied book text). Single-quoted names ('constant_gain') are identifiers, not quotations."""
    for b in BLOCKS:
        for s in _all_text(b):
            for q in re.findall(r'"([^"]*)"', s):
                assert len(q.split()) <= 15, (b, q[:80])
            assert "ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“" not in s and "ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â" not in s and "``" not in s


_PAGES = re.compile(r"^PDF pp?\. \d+(-\d+)?(, \d+(-\d+)?)*$")
_PAGE_COUNT = {"Fundamentals of Radar Signal Processing, 2nd ed.": 894, "Radar Systems Analysis and Design Using MATLAB, 2022 ed.": 691, "FMCW Radar Design (Artech House, 2018)": 425,
               "Doppler Radar Physiological Sensing": 303}


def test_references_are_paraphrase_with_page_numbers():
    n = 0
    for b in BLOCKS:
        for r in T.scope_text(b).references:
            n += 1
            assert _PAGES.match(r.pages), (b, r.title, r.pages)
            nums = [int(x) for x in re.findall(r"\d+", r.pages)]
            if r.title.startswith("Arctangent"):
                assert max(nums) <= 7                                                  # the journal article has 7 pages
            else:
                assert max(nums) <= _PAGE_COUNT[r.title], (r.title, r.pages)
            assert len(r.paraphrase) <= U.MAX_PARAPHRASE and r.authors and r.source
            assert not re.search(r"\b(?:we|our)\b", r.paraphrase)                      # a paraphrase is not first-person author text
            assert r.paraphrase.count('"') == 0                                        # and contains no quotation
    assert n == 6 + 5 + 5
    # every reference of the three scopes is distinct enough: no two share title AND pages AND source
    keys = [(r.title, r.pages, r.source) for b in BLOCKS for r in T.scope_text(b).references]
    assert len(keys) == len(set(keys))


def _section_numbers(text):
    flat = text
    while True:
        new = re.sub(r"\([^()]*\)", " ", flat)
        if new == flat:
            break
        flat = new
    nums = set()
    for a, b in re.findall(r"(\d+)(?:-(\d+))?", flat):
        nums |= set(range(int(a), int(b or a) + 1))
    return nums


def test_correspondence_points_to_real_notebook_sections_records_and_functions():
    builders = {"NB-B2": "build_nb_b2.py", "NB-B3": "build_nb_b3.py", "NB-C1": "build_nb_c1.py"}
    for b in BLOCKS:
        for c in T.scope_text(b).correspondence:
            assert c.functions, (b, c)
            for fn in c.functions:
                obj = T.resolve_function(fn)                                           # raises when the name does not exist
                assert obj is not None
            if c.notebook.startswith("NB-"):
                src = (ROOT / "notebooks" / "build" / builders[c.notebook]).read_text(encoding="utf-8")
                heads = {int(m.group(1)) for m in re.finditer(r"^\s*## (\d+)\.", src, re.M)}
                wanted = _section_numbers(c.section)
                assert wanted and wanted <= heads, (b, c.notebook, sorted(wanted - heads))
            else:
                assert c.notebook.startswith("record:")
                assert (ROOT / c.notebook.split(":", 1)[1]).is_dir(), c.notebook
                assert (ROOT / c.notebook.split(":", 1)[1] / "IMPLEMENTATION_NOTES.md").is_file(), c.notebook


def test_named_refusals_exist_in_the_laboratory():
    src = (ROOT / "fmcwsim" / "lab_core.py").read_text(encoding="utf-8")
    known = set(re.findall(r'"([LRNS]-[A-Z0-9-]+)"', src)) | {e.id for e in ext_chain.SUPPORT_MATRIX}
    for b in BLOCKS:
        for s in _all_text(b):
            for tok in re.findall(r"\b([LRNS]-[A-Z][A-Z0-9]+(?:-[A-Z0-9]+)+)\b", s):
                assert tok in known, (b, tok)


def test_named_engine_parameters_exist_in_the_engine():
    """'MotionRefusal t_s', 'PatternRefusal direction', 'ExtMixerRefusal output', 'NoiseTimeRefusal n' ...: the cited refusal and its named parameter occur in the source of the module that raises it."""
    cases = {"MotionRefusal": ("motion_target.py", ["t_s", "velocity"]), "PatternRefusal": ("antenna_pattern.py", ["direction"]), "ExtMixerRefusal": ("ext_mixer.py", ["output"]),
             "NoiseTimeRefusal": ("rx_noise_time.py", ["n", "fs_hz"])}
    for b in BLOCKS:
        for s in _all_text(b):
            for cls, par in re.findall(r"\b(MotionRefusal|PatternRefusal|ExtMixerRefusal|NoiseTimeRefusal) '([a-z_]+)'", s):
                fname, pars = cases[cls]
                assert par in pars, (cls, par)
                src = (ROOT / "fmcwsim" / fname).read_text(encoding="utf-8")
                assert f'"{par}"' in src, (cls, par)


def test_html_rendering_keeps_math_delimiters_and_headings():
    for b in BLOCKS:
        t = T.scope_text(b)
        secs = U.scope_section_html(t)
        assert list(secs) == ["Equations", "Units and parameters", "Physical assumptions", "Validity conditions", "Correspondence with the scientific notebooks and fmcwsim",
                              "How to read the changes", "Limitations", "References (paraphrase, source, pages)"]
        assert secs["Equations"].count("$$") == 2 * len(t.equations)
        assert all(secs[k] for k in secs)
        refs = secs["References (paraphrase, source, pages)"]
        assert refs.count("<li>") == len(t.references) and "PDF pp." in refs
        for pt in t.plots:
            h = U.plot_text_html(pt)
            assert re.findall(r"<h4[^>]*>([^<]+)</h4>", h) == [lab for _, lab in U.PLOT_ITEMS]
            assert h.replace("$$", "").count("$") % 2 == 0
            assert "<script" not in h.lower()


def test_widgets_build_collapsed_with_the_expected_sections():
    ws = pytest.importorskip("ipywidgets")
    for b in BLOCKS:
        h = T.scope_header_widget(b)
        top = U.find_tagged(h, f"scope:{T.SCOPE_IDS[b]}:top")
        acc = U.find_tagged(h, f"scope:{T.SCOPE_IDS[b]}:sections")
        assert isinstance(top, ws.HTMLMath) and T.scope_text(b).title in top.value
        assert acc.selected_index is None and len(acc.children) == 8 + len(T.scope_text(b).derivations)
        titles = [acc.get_title(i) for i in range(len(acc.children))]
        assert titles[0] == "Equations" and titles[-1].startswith("Derivation: ")
        for pid in T.PLOT_IDS[b]:
            w = T.plot_explanation_widget(pid)
            assert U.find_tagged(w, f"plot-text:{pid}") is w and w.selected_index is None and "(7 items)" in w.get_title(0)


def test_experiments_are_escaped_html_without_math_and_have_checkable_numbers():
    for b in BLOCKS:
        h = T.experiments_html(b)
        assert "$" not in h and "<script" not in h and h.count("<h4>") == len(T.EXPERIMENTS[b])
        for x in T.EXPERIMENTS[b]:
            assert x.exp_id and x.title and x.steps and x.observe
            assert len({n for n, _, _ in x.numbers}) == len(x.numbers)
    with pytest.raises(L.LabRefusal):
        T.experiments_html("B1")


def test_interpretation_and_validity_are_generated_from_their_sources():
    for b in BLOCKS:
        t = T.scope_text(b)
        assert len(t.interpretation) == len(T.CONTROL_EFFECTS[b])
        for line, e in zip(t.interpretation, T.CONTROL_EFFECTS[b]):
            assert e.label in line and e.path in line and e.effect in line
        for line, p in zip(t.validity, T.VALIDITY_PREDICATES[b]):
            assert line == p.statement() and p.formula in line and all(r in line for r in p.reads)

def test_sign_conventions_are_stated_in_the_texts_that_the_engine_tests_verify():
    """The numerical tests verify the SIGNS (receding = positive speed = negative Doppler; f_b = -S tau; Q after I for a positive beat; counter-clockwise for f_b > 0). This test ties the
    sentences of the data to them: the verified statement must be the one written, and the opposite one must appear nowhere."""
    t4, t5, t6 = (" ".join(_all_text(b)) for b in BLOCKS)
    for phrase in ("negative for a receding target", "positive RECEDING", "v > 0 means RECEDING", "lies BELOW it by $S\\tau$"):
        assert phrase in t4, phrase
    latex6 = " ".join(e.latex for e in T.scope_text("B6").equations)
    for phrase in (r"Q peaks AFTER I for $f_b>0$ and BEFORE I for $f_b<0$", r"counter-clockwise for $f_b>0$ and clockwise for $f_b<0$", r"$f_b=-S\tau<0$: clockwise",
                   r"$f_D>0$: counter-clockwise", r"the line sits at $+f_b$"):
        assert phrase in t6, phrase
    assert r"f_b=-\Delta f=-S\tau+f_D" in latex6
    doppler_eq = next(e for e in T.scope_text("B4").equations if e.label == "Instantaneous Doppler shift")
    assert "negative for a receding target ($v>0$)" in doppler_eq.note and r"-\frac{2v}{\lambda}" in doppler_eq.latex                      # the equation itself carries the sign it was checked with
    for txt in (t4, t5, t6):
        low = txt.lower().replace("counter-clockwise", "ccw")
        for wrong in ("doppler shift is positive for a receding", "positive doppler for a receding", "positive for a receding target", "clockwise for $f_b>0$", "q peaks before i for $f_b>0$",
                      "receding target ($v<0$)", "approaching target ($v>0$)", "lies above it by $s\\tau$"):
            assert wrong not in low, wrong
