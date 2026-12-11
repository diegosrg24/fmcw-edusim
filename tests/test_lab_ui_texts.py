"""A0b - the explanation data structures and renderers of fmcwsim/lab_ui.py: the SEVEN items of every plot, the scope header, the checks that guard the teaching content."""
import dataclasses
import re
from html.parser import HTMLParser

import pytest

from test_lab_ui_common import L, U


def _plot(pid="p.one", **kw):
    d = dict(plot_id=pid, title="VCO law", question="What does f(t) look like?", axes_units="x time [s]; y frequency [Hz]", amplitude_color="one trace, blue",
             method="analytic law of the waveform, sampled", patterns=("linear ramps", "$S = B/T_c$"), artifacts="sampling of the flyback", conclusions="valid: slope; unsupported: phase noise")
    d.update(kw)
    return U.PlotText(**d)


def _scope(**kw):
    d = dict(scope_id="s1", block="B1", title="Scope 1", objective="Understand the ramp.", question="How does B change the slope?",
             equations=(U.Equation("Slope", r"S = \frac{B}{T_c}", "B swept bandwidth"),), derivations=(U.Derivation("Slope", "inside a ramp $f(t) = f_0 + S t$"),),
             units=(U.UnitRow("B", "bandwidth", "Hz"),), assumptions=("ideal VCO",), validity=("one ramp",), correspondence=(U.Correspondence("NB-A", "chirp", ("waveform.inst_frequency",)),),
             interpretation=("larger B, steeper ramp",), limitations=("demo",), references=(U.Reference("A. Author", "A radar book", "Publisher", "10-12", "short own-words statement"),),
             plots=(_plot(),))
    d.update(kw)
    return U.ScopeText(**d)


def test_the_seven_items_are_exactly_the_contract():
    assert [a for a, _ in U.PLOT_ITEMS] == ["question", "axes_units", "amplitude_color", "method", "patterns", "artifacts", "conclusions"]
    assert [lab.split(".")[0] for _, lab in U.PLOT_ITEMS] == ["1", "2", "3", "4", "5", "6", "7"]
    assert {f.name for f in dataclasses.fields(U.PlotText)} == {"plot_id", "title"} | {a for a, _ in U.PLOT_ITEMS}


@pytest.mark.parametrize("item", [a for a, _ in U.PLOT_ITEMS])
def test_a_plot_without_an_item_is_reported(item):
    for empty in ("", "   ", (), ("ok", " ")):
        probs = U.check_plot_text(_plot(**{item: empty}))
        assert len(probs) == 1 and dict(U.PLOT_ITEMS)[item] in probs[0], (item, empty, probs)
    assert U.check_plot_text(_plot()) == []


def test_scope_text_checks_and_validate_raises_by_name():
    assert U.check_scope_text(_scope()) == []
    assert U.validate_scope_text(_scope()).scope_id == "s1"
    cases = {"equations": (), "limitations": (), "assumptions": (), "validity": (), "correspondence": (), "plots": (), "objective": "", "question": " "}
    for k, v in cases.items():
        probs = U.check_scope_text(_scope(**{k: v}))
        assert probs and k in " ".join(probs), k
    with pytest.raises(L.LabRefusal) as e:
        U.validate_scope_text(_scope(limitations=()))
    assert "scope_text[s1]" == e.value.parameter
    assert any("block" in p for p in U.check_scope_text(_scope(block="B99")))
    assert any("duplicate" in p for p in U.check_scope_text(_scope(plots=(_plot(), _plot()))))
    bad_plot = U.check_scope_text(_scope(plots=(_plot(conclusions=""),)))
    assert bad_plot and "Valid and unsupported" in bad_plot[0]


def test_references_need_pages_and_cannot_be_long_quotations():
    ok = U.Reference("A", "T", "S", "5", "x" * U.MAX_PARAPHRASE)
    assert U.check_scope_text(_scope(references=(ok,))) == []
    no_pages = dataclasses.replace(ok, pages=" ")
    assert any("page numbers" in p for p in U.check_scope_text(_scope(references=(no_pages,))))
    long = dataclasses.replace(ok, paraphrase="x" * (U.MAX_PARAPHRASE + 1))
    assert any("paraphrase" in p for p in U.check_scope_text(_scope(references=(long,))))


def test_plot_lookup_by_id():
    s = _scope(plots=(_plot("a"), _plot("b")))
    assert s.plot("b").plot_id == "b"
    with pytest.raises(L.LabRefusal) as e:
        s.plot("zz")
    assert e.value.parameter == "plot_id"


def test_plot_html_has_the_seven_headings_in_order_escapes_markup_and_keeps_latex():
    pt = _plot(question="Is <b>x</b> & y real?", patterns=("first", "a $x < y$ b"))
    h = U.plot_text_html(pt)
    heads = re.findall(r"<h4[^>]*>([^<]+)</h4>", h)
    assert heads == [lab for _, lab in U.PLOT_ITEMS]
    assert "&lt;b&gt;x&lt;/b&gt; &amp; y" in h and "<b>x</b>" not in h
    assert "$x &lt; y$" in h and "<ul><li>first</li>" in h                    # '$' delimiters survive, '<' inside math is escaped for the DOM
    assert 'data-plot="p.one"' in h


def test_scope_sections_html():
    secs = U.scope_section_html(_scope())
    assert list(secs) == ["Equations", "Units and parameters", "Physical assumptions", "Validity conditions", "Correspondence with the scientific notebooks and fmcwsim",
                          "How to read the changes", "Limitations", "References (paraphrase, source, pages)"]
    assert "$$S = \\frac{B}{T_c}$$" in secs["Equations"] and "B swept bandwidth" in secs["Equations"]
    assert "waveform.inst_frequency" in secs["Correspondence with the scientific notebooks and fmcwsim"]
    assert "pp. 10-12" in secs["References (paraphrase, source, pages)"] and "<td>Hz</td>" in secs["Units and parameters"]


LATEX_CASES = [r"B<f_s", r"a<b \; \text{and} \; c>d", r"x \lt y", r"\begin{aligned} a &= b \\ c &\le d \end{aligned}",
               r"f(\tau)=\begin{cases} f_0, & 0\le\tau\lt T_c\\ f_0+B, & T_c\le\tau\end{cases}", r"p &amp; q", r"x \&amp y", r"a&lt;b", r"x &#60; y", r"u && v", r"<script>alert(1)</script>", r"a<=b, c>=d"]


class _TextOnly(HTMLParser):
    """Independent oracle: the text a browser's HTML tokenizer would hand to MathJax (tags dropped, character references decoded), plus the tags it saw."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.text, self.tags = [], []

    def handle_data(self, data):
        self.text.append(data)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


@pytest.mark.parametrize("latex", LATEX_CASES)
def test_equation_latex_reaches_mathjax_unchanged_whatever_characters_it_holds(latex):
    """ui-A0b-F04 / sci-A0b-04: the LaTeX was inserted into the HTML unescaped, so 'B<f_s' opened a tag and the formula vanished from the page ($$ad$$ was displayed)."""
    secs = U.scope_section_html(_scope(equations=(U.Equation("eq", latex, "note"),)))
    p = _TextOnly()
    p.feed(secs["Equations"])
    p.close()
    assert "$$" + latex + "$$" in "".join(p.text), (latex, secs["Equations"])
    assert set(p.tags) <= {"p", "b", "i"}, p.tags                              # nothing from the formula became markup


def test_latex_escape_keeps_ampersand_environments_readable_in_the_source():
    """A '&' that cannot start a character reference (space, '=', '\\') is left as written: the cases / aligned environments of the shipped texts are byte-identical."""
    s = r"\begin{cases} a, & b\\ c, &= d \end{cases}"
    assert U._latex_html(s) == s
    assert U._latex_html("p &amp; q") == "p &amp;amp; q" and U._latex_html("a<b>c") == "a&lt;b&gt;c"


def test_scope_header_widget_is_collapsed_and_complete():
    ws = pytest.importorskip("ipywidgets")
    h = U.scope_header(_scope())
    top = U.find_tagged(h, "scope:s1:top")
    acc = U.find_tagged(h, "scope:s1:sections")
    assert isinstance(top, ws.HTMLMath) and "Understand the ramp." in top.value and "How does B change the slope?" in top.value
    assert isinstance(acc, ws.Accordion) and acc.selected_index is None
    titles = [acc.get_title(i) for i in range(len(acc.children))]
    assert titles[:3] == ["Equations", "Units and parameters", "Physical assumptions"] and titles[-1] == "Derivation: Slope"
    assert all(isinstance(c, ws.HTMLMath) for c in acc.children)
    sparse = U.scope_header(_scope(units=(), derivations=(), interpretation=()))
    acc2 = U.find_tagged(sparse, "scope:s1:sections")
    assert len(acc2.children) == len(acc.children) - 3


def test_plot_explanation_widget_is_a_collapsed_accordion_with_the_seven_items():
    ws = pytest.importorskip("ipywidgets")
    w = U.plot_explanation(_plot())
    assert isinstance(w, ws.Accordion) and w.selected_index is None and "(7 items)" in w.get_title(0)
    assert w.children[0].value == U.plot_text_html(_plot()) and U.find_tagged(w, "plot-text:p.one") is w
