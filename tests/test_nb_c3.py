"""NB-C3 (Stage 7, increment 7.5): contract, provenance and execution tests of the generated validation notebook.

What is tested (nothing here re-derives the physics: that is done by the notebook's own PASS/FAIL checks, which are
oracle-based and independent of the modules; these tests make sure the notebook cannot silently lose them):

1. Structure: the generator `notebooks/build/build_nb_c3.py` is discovered by automation/run_all.py (name pattern), the
   first and the last cell are the copyright notice (the display form of `fmcwsim.edusim.COPYRIGHT_NOTICE`, as NB-SIM), the
   first code cell is the shared provenance import with the CURRENT source fingerprint.
2. Figure contract (7 sections, as NB-C1): every figure is a block (contract markdown with Question, Prediction, Axes and
   units, Traces, Assumptions, Invalid inferences in this order; the figure cell with `plt.show()` and a SYNTHETIC
   suptitle; the Interpretation; the check cell).
3. Scientific hygiene: every `chk(...)` carries a basis label (EXACT / DERIVED / EMPIRICAL / statistical / CONFIRMED /
   discriminating); no FFT or Stage 8 content; no NB-SIM / edusim use inside the notebook; no book text (no blockquote,
   no long quotation); the (B.32) printed constant is never adopted; every figure and the introduction say SYNTHETIC /
   EXAMPLE; the laboratory ADC is UNKNOWN.
4. The notebook's helper oracles (exact rational quantizer, folding formula, exact bit search, decimal dB) are executed
   here against hand-computed values; Part 1 and F4.4 are executed end to end (fast) with 0 FAIL.
5. If the notebook has been executed on disk (automation/run_all.py or the heavy-lock run): 0 error outputs, 0 [FAIL],
   every part ALL PASS, the embedded fingerprint MATCHES the current package, 17 figures.

Tolerances: none in this file is a numerical tolerance of a physical claim. The hand-computed values below are exact
(rational arithmetic done by hand in the comments).
"""
import ast
import fnmatch
import importlib.util
import json
import math
import os
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "notebooks" / "build"
NB_PATH = ROOT / "notebooks" / "NB-C3_adc_conversion.ipynb"
BASIS = ("EXACT", "DERIVED", "EMPIRICAL", "statistical", "CONFIRMED", "discriminating")
FIGURES = ("F1.1", "F1.2", "F1.3", "F2.1", "F2.2", "F2.3", "F2.4", "F3.1", "F3.2", "F3.3", "F3.4", "F3.5", "F3.6",
           "F4.1", "F4.2", "F4.3", "F4.4")
SECTIONS = ("Question.", "Prediction.", "Axes and units.", "Traces.", "Assumptions.", "Invalid inferences.")


def load_builder(path=None):
    """Import the generator as a module (its own directory is put on sys.path, as when it is run)."""
    path = Path(path) if path else BUILD / "build_nb_c3.py"
    sys.path.insert(0, str(BUILD))
    try:
        spec = importlib.util.spec_from_file_location("build_nb_c3_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(BUILD))
    return mod


def src(cell):
    s = cell["source"] if isinstance(cell, dict) else cell.source
    return "".join(s) if isinstance(s, list) else s


def ctype(cell):
    return cell["cell_type"] if isinstance(cell, dict) else cell.cell_type


# ----------------------------------------------------------------------------------------- reusable validators
def figure_blocks(cells):
    """[(figure id, contract md, figure code, interpretation md, check code)] for every '## F<digit>' heading."""
    out = []
    for i, c in enumerate(cells):
        if ctype(c) == "markdown" and re.match(r"## F\d\.\d ", src(c)):
            out.append((re.match(r"## (F\d\.\d) ", src(c)).group(1), src(c), src(cells[i + 1]), src(cells[i + 2]), src(cells[i + 3]),
                        [ctype(cells[i + k]) for k in (1, 2, 3)]))
    return out


def contract_problems(cells):
    """Every violation of the 7-section figure contract and of the figure-block layout (empty list = conforming)."""
    problems = []
    blocks = figure_blocks(cells)
    if [b[0] for b in blocks] != list(FIGURES):
        problems.append(f"figure ids {[b[0] for b in blocks]} != {list(FIGURES)}")
    for fid, md_, fig, interp, chk_, kinds in blocks:
        if kinds != ["code", "markdown", "code"]:
            problems.append(f"{fid}: block layout {kinds}")
        pos = [md_.find("**" + s + "**") for s in SECTIONS]
        if min(pos) < 0 or pos != sorted(pos):
            problems.append(f"{fid}: contract sections missing or out of order {pos}")
        if "plt.show()" not in fig:
            problems.append(f"{fid}: no plt.show() in the figure cell")
        if "fig.suptitle(" not in fig or "SYNTHETIC" not in fig:
            problems.append(f"{fid}: the figure is not labelled SYNTHETIC in a suptitle")
        if not interp.startswith("**Interpretation.**"):
            problems.append(f"{fid}: the cell after the figure is not an Interpretation")
        if "report(n0)" not in chk_ or "chk(" not in chk_ or "n0 = n_checks()" not in chk_:
            problems.append(f"{fid}: the check cell does not record and report its checks")
        ass = md_.split("**Assumptions.**")[1].split("**Invalid inferences.**")[0] if "**Assumptions.**" in md_ else ""
        if not re.search(r"EXACT|DERIVED|MODEL|EMPIRICAL|EXAMPLE|CONFIRMED", ass):
            problems.append(f"{fid}: the Assumptions state no basis label or EXAMPLE values")
    return problems


def chk_label_problems(cells):
    """Every chk(name, ok, basis) call has a third argument that is a string starting with a known basis label."""
    problems, n = [], 0
    for c in cells:
        if ctype(c) != "code":
            continue
        tree = ast.parse(src(c))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "chk":
                n += 1
                if len(node.args) != 3 or not isinstance(node.args[2], ast.Constant) or not isinstance(node.args[2].value, str) \
                        or not node.args[2].value.startswith(BASIS):
                    problems.append(f"chk at line {node.lineno} of a cell: {ast.dump(node.args[-1])[:60] if node.args else 'no args'}")
    return problems, n


# ------------------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def builder():
    return load_builder()


@pytest.fixture(scope="module")
def cells(builder):
    return builder.build_cells()


def run_cells(sources, ns=None):
    """Execute code-cell sources in one namespace with a non-interactive matplotlib backend (plt.show is a no-op)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ns = {} if ns is None else ns
    old_show = plt.show
    plt.show = lambda *a, **k: None
    cwd = os.getcwd()
    os.chdir(ROOT / "notebooks")
    try:
        for s in sources:
            exec(compile(s, "<nb-c3 cell>", "exec"), ns)
    finally:
        plt.show = old_show
        plt.close("all")
        os.chdir(cwd)
    return ns


# ------------------------------------------------------------------------------------------------- 1. structure
def test_generator_is_discovered_and_names_the_notebook(builder):
    """automation/run_all.py builds every notebooks/build/build_*.py and executes every notebooks/NB-*.ipynb: the name patterns
    must match (no other registration exists for NB-C1 / NB-C2 either)."""
    assert fnmatch.fnmatch("build_nb_c3.py", "build_*.py") and (BUILD / "build_nb_c3.py").is_file()
    assert builder.NOTEBOOK_NAME == "NB-C3_adc_conversion.ipynb" and fnmatch.fnmatch(builder.NOTEBOOK_NAME, "NB-*.ipynb")
    assert builder.OUT == ROOT / "notebooks" / builder.NOTEBOOK_NAME
    ra = (ROOT / "automation" / "run_all.py").read_text(encoding="utf-8")
    assert 'glob("build_*.py")' in ra and 'glob("NB-*.ipynb")' in ra


def test_first_and_last_cell_are_the_copyright_notice(cells):
    from fmcwsim import edusim
    want = "\n\n".join("**" + ln + "**" for ln in edusim.COPYRIGHT_NOTICE.split("\n"))
    for c in (cells[0], cells[-1]):
        assert ctype(c) == "markdown" and src(c) == want
    assert "Diego Sebastian Rojas Godoy" in src(cells[0]) and "mailto:" in src(cells[0])


def test_first_code_cell_is_the_provenance_import_with_the_current_fingerprint(cells):
    from fmcwsim import provenance
    first = next(src(c) for c in cells if ctype(c) == "code")
    assert "provenance.check(EXPECTED_FINGERPRINT" in first and "sys.modules" in first and "PROJECT_ROOT" in first
    assert f"EXPECTED_FINGERPRINT = '{provenance.source_fingerprint()}'" in first


def test_generator_is_deterministic_and_does_not_touch_the_frozen_modules(builder):
    a = [src(c) for c in builder.build_cells()]
    b = [src(c) for c in builder.build_cells()]
    assert a == b and len(a) == 97                                            # 4 parts: 17 figures x 4 cells + part cells + closing cells
    text = (BUILD / "build_nb_c3.py").read_text(encoding="utf-8")
    assert "write_text(" in text and text.count("write_text(") == 1          # only the notebook itself is written
    assert "build_nb_sim" not in text and "NB-SIM_fmcw_edusim.ipynb" not in text


# ---------------------------------------------------------------------------------------- 2. figure contract
def test_figure_contract_of_every_figure(cells):
    assert contract_problems(cells) == []


def test_figure_ids_are_the_planned_parts_and_unique(cells):
    ids = [b[0] for b in figure_blocks(cells)]
    assert ids == list(FIGURES) and len(set(ids)) == 17
    parts = [src(c).split("\n")[0] for c in cells if ctype(c) == "markdown" and src(c).startswith("# Part ")]
    assert [p.split(" — ")[0] for p in parts] == ["# Part 1", "# Part 2", "# Part 3", "# Part 4"]


def test_each_part_has_a_check_block_and_a_status_summary(cells):
    texts = [src(c) for c in cells]
    for k in (1, 2, 3, 4):
        i = texts.index(f"## Check block (Part {k})")
        assert f'c[0] == "P{k}"' in texts[i + 1] and "ALL PASS" in texts[i + 1] and "assert all(" in texts[i + 1]
        assert texts[i + 2].startswith(f"## Part {k} summary")
        assert "Not shown" in texts[i + 2] or "NOT shown" in texts[i + 2] or "**Not shown**" in texts[i + 2]
    assert "NB-C3 ALL PASS" in "".join(texts) and "PROVENANCE.get('match') is True" in "".join(texts)


# ---------------------------------------------------------------------------------- 3. scientific hygiene
def test_every_check_has_a_basis_label_and_there_are_many(cells):
    problems, n = chk_label_problems(cells)
    assert problems == [] and n >= 120


def test_introduction_labels_and_scope(cells):
    intro = src(cells[1])
    for word in ("SYNTHETIC", "EXAMPLE", "UNKNOWN", "MODEL", "DERIVED", "EXACT", "Stage 8", "jitter", "DNL", "ENOB", "Colab",
                 "not** the", "PDF pp. 846"):
        assert word in intro, word
    assert "f_s\\ge 2f_{b,\\max}" in intro and "alias-free" in intro                      # the Nyquist validity statement
    assert "(B.32)" in intro and "9.54 dB" in intro and "derived" in intro                # the discrepancy is stated
    assert "NEEDS_VISUAL_VERIFICATION" not in intro                                       # (B.27)-(B.31) are CONFIRMED visually


def test_no_stage8_no_nbsim_no_file_writing_in_notebook_code(cells):
    code = "\n".join(src(c) for c in cells if ctype(c) == "code")
    for bad in ("np.fft", "scipy.fft", "rfft", "fftfreq", "welch", "periodogram", "edusim", "build_nb_sim", "NB-SIM", "to_csv", "savefig",
                "open(", "subprocess", "serial", "requests", "urllib"):
        assert bad not in code, bad
    imports = set(re.findall(r"^from fmcwsim import (.+)$", code, flags=re.M))
    mods = {m.split(" as ")[0].strip() for line in imports for m in line.split(",")}
    allowed = {"adc", "adc_noise", "adc_range", "stage6", "stage7", "if_aaf", "if_cascade", "if_filter", "if_noise_paths", "antenna", "iq", "mixer",
               "mixer_delay", "mixer_leakage", "receiver", "rx_chain", "stage3", "stage4", "stage5", "transmitter", "waveform", "provenance"}
    assert mods <= allowed, mods - allowed


def test_no_book_text_in_the_notebook(cells):
    for c in cells:
        if ctype(c) != "markdown":
            continue
        t = src(c)
        assert not any(ln.lstrip().startswith(">") for ln in t.split("\n"))
        for q in re.findall(r'"([^"]+)"', t):
            assert len(q.split()) <= 15, q                                        # at most one short quotation, never a passage
    md_all = "\n".join(src(c) for c in cells if ctype(c) == "markdown")
    assert "PDF p" in md_all and "Richards" in md_all


def test_printed_b32_constant_is_never_adopted(cells):
    code = "\n".join(src(c) for c in cells if ctype(c) == "code")
    assert "NOT ADOPTED" in code and "printed constant $-4.77$" in code
    assert "10 * math.log10(3)" in code and "- 10 * math.log10(3)" in code             # derived +4.77 and the printed -4.77 form
    f34 = next(b for b in figure_blocks(cells) if b[0] == "F3.4")
    assert "DERIVED here" in f34[1] and "not adopted" in f34[1]


def test_every_figure_states_examples_and_unknown_laboratory_values(cells):
    for fid, md_, fig, interp, chk_, kinds in figure_blocks(cells):
        assert "EXAMPLE" in md_ or "EXAMPLE" in fig, fid
        assert "SYNTHETIC" in fig, fid
    summary = "\n".join(src(c) for c in cells if ctype(c) == "markdown" and "summary" in src(c)[:60].lower())
    assert summary.count("Not shown") + summary.count("NOT show") >= 4


# ------------------------------------------------------------------------ 4. helper oracles and fast execution
def test_helper_oracles_against_hand_computed_values(builder):
    ns = run_cells([builder.SETUP, builder.P1_SETUP])
    q = ns["exact_quantizer"]
    # N = 3 bipolar, V_ref = 1: Delta = 1/4, codes -4..3, L = -9/8, U = 7/8 (all exact)
    assert q(0.125, 3, "bipolar", 1.0) == (1, False)          # (1/8)/(1/4) + 1/2 = 1: a tie rounds UP
    assert q(-0.125, 3, "bipolar", 1.0) == (0, False)         # -1/2 + 1/2 = 0
    assert q(0.875, 3, "bipolar", 1.0) == (3, True)           # v = U = 7/8: raw code 4 > 3, clipped and flagged
    assert q(math.nextafter(0.875, 0.0), 3, "bipolar", 1.0) == (3, False)
    assert q(-1.125, 3, "bipolar", 1.0) == (-4, False)        # v = L: raw code floor(-4.5 + 1/2) = -4: inside
    assert q(math.nextafter(-1.125, -2.0), 3, "bipolar", 1.0) == (-4, True)
    assert q(-0.0625, 3, "unipolar", 1.0) == (0, False)       # unipolar Delta = 1/8: v = -Delta/2 = L: floor(-1/2 + 1/2) = 0
    assert q(0.9375, 3, "unipolar", 1.0) == (7, True)         # v = U = 15/16: raw 8 > 7
    # bonf_z / bonf_t: m = 1 at 1e-3 two-sided is the 0.9995 normal quantile 3.2905; Bonferroni with m = 10 is the 0.99995 quantile 3.8906
    assert ns["bonf_z"](1) == pytest.approx(3.290527, abs=1e-5) and ns["bonf_z"](10) == pytest.approx(3.890592, abs=1e-5)
    assert ns["bonf_t"](1, 1000) == pytest.approx(3.30, abs=0.02) and ns["bonf_t"](9, 39) > ns["bonf_z"](9)
    # dec_db: 10 log10(6) = 7.781512503836436 and 10 log10(3/2 x 4^8) = 1.7609 + 6.0206 x 8
    assert float(ns["dec_db"](Fraction(6))) == pytest.approx(7.781512503836436, rel=1e-15)
    assert float(ns["dec_db"](Fraction(3, 2) * 4 ** 8)) == pytest.approx(10 * math.log10(1.5) + 8 * 20 * math.log10(2), rel=1e-14)
    # the check bookkeeping
    ns["chk"]("a", True, "EXACT"); ns["chk"]("b", False, "EXACT")
    assert [c[2] for c in ns["checks"] if c[0] == "P1"] == ["PASS", "FAIL"] and ns["n_checks"]() == 2


def test_alias_oracles_of_part_2(builder):
    ns = run_cells([builder.SETUP, builder.P2_SETUP])
    f = ns["fold_indep"]
    assert f(860.0, 1300.0) == (440.0, True)                    # 860 >= 650: folds to 1300 - 860, inverted (zone 2)
    assert f(860.0, 800.0)[0] == pytest.approx(60.0, abs=1e-12) and f(860.0, 800.0)[1] is False    # 860 - 800 = 60 < 400
    assert f(500.0, 1000.0) == (500.0, True)                    # the boundary f = fs/2 is in the inverted class (zone 2)
    assert f(1000.0, 1000.0) == (0.0, False) and f(1500.0, 1000.0) == (500.0, True) and f(2500.0, 1000.0) == (500.0, True)
    assert ns["F_B"] == pytest.approx(860.0, abs=1e-9)           # S (2 R/c + tau_rx - tau_lo) = 4e5 x 2.15e-3
    assert ns["n_in_window"](2100.0) == 15 and ns["n_in_window"](800.0) == 5
    x, fa, up = ns["alias_reference"](1300.0, 9)
    assert fa == pytest.approx(440.0, abs=1e-9) and up is True and x.shape == (9,) and abs(x[0] - ns["AMP"] * math.cos(ns["TWO_PI"] * 860.0 * ns["T0"] + ns["PHI"])) < 1e-9
    assert ns["AMP"] == pytest.approx(6.0235, abs=1e-3)           # unity chain: the Stage 5 difference tone
    assert not (ns["alias_reference"](1300.0, 9, sign=1.0)[0] == x).all()


def test_part_1_executes_with_zero_failures(builder):
    srcs = [builder.SETUP, builder.P1_SETUP, builder.F11_CODE, builder.F11_CHECKS, builder.F12_CODE, builder.F12_CHECKS,
            builder.F13_CODE, builder.F13_CHECKS, builder.P1_CHECK]
    ns = run_cells(srcs)
    p1 = [c for c in ns["checks"] if c[0] == "P1"]
    assert len(p1) >= 30 and all(c[2] == "PASS" for c in p1)


def test_bit_rule_boundary_of_f44_is_exact_and_the_printed_constant_flips_it(builder):
    ns = run_cells([builder.SETUP, builder.F44_CODE, "PART = 'P4'", builder.F44_CHECKS])
    be, bf = ns["bits_exact"], ns["bits_formula"]
    # alpha = 0.5, k = 4, SNR 0 dB: 4^(b-1) x 0.25 / 16 >= 1  <=>  4^(b-1) >= 64  <=>  b >= 4 (by hand)
    assert be(0.0, 0.5, 4) == 4 and bf(0.0, 0.5, 4, 6.02) == 5
    assert be(10.0, 0.5, 4) == 6 == bf(10.0, 0.5, 4, 6.02)     # (10 + 24.0824)/6.0206 = 5.66: ceiling 6 with either constant
    assert be(24.08, 0.5, 4) == 8 and bf(24.08, 0.5, 4, 6.02) == 9
    assert be(0.0, 1.0, 3) == 3                                  # 4^(b-1)/9 >= 1  <=>  b >= 3 (4^1/9 < 1, 4^2/9 >= 1)
    assert all(c[2] == "PASS" for c in ns["checks"] if c[0] == "P4")


# ------------------------------------------------------------------------ 5. the executed notebook on disk
def _executed_notebook():
    if not NB_PATH.is_file():
        pytest.skip("NB-C3 has not been generated in this copy")
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if not any(c.get("outputs") for c in code):
        pytest.skip("NB-C3 is generated but not executed in this copy (run automation/run_all.py or the heavy-lock execution)")
    return nb, code


def test_executed_notebook_has_no_error_no_fail_and_every_part_all_pass():
    nb, code = _executed_notebook()
    out = []
    for c in code:
        for o in c.get("outputs", []):
            assert o["output_type"] != "error", o.get("ename")
            if o["output_type"] == "stream":
                out.append("".join(o["text"]))
    text = "".join(out)
    assert "[FAIL]" not in text and "SOME CHECKS FAILED" not in text
    assert text.count("ALL PASS") == 4 + 1                                   # four part blocks + the final block ('NB-C3 ALL PASS')
    assert "NB-C3 ALL PASS" in text
    m = re.search(r"checks per part: \{'P1': (\d+), 'P2': (\d+), 'P3': (\d+), 'P4': (\d+)\} \| PASS (\d+) \| FAIL (\d+)", text)
    assert m and int(m.group(6)) == 0 and sum(map(int, m.groups()[:4])) == int(m.group(5)) == text.count("[PASS]") and int(m.group(5)) >= 150


def test_executed_notebook_fingerprint_matches_the_current_package():
    from fmcwsim import provenance
    nb, code = _executed_notebook()
    first = code[0]
    text = "".join("".join(o.get("text", "")) for o in first.get("outputs", []) if o["output_type"] == "stream")
    fp = provenance.source_fingerprint()
    assert "-> MATCH" in text and "MISMATCH" not in text, text[-300:]
    assert f"fingerprint expected by this notebook: {fp}" in text, "the executed notebook was built with other package sources: rebuild and execute"


def test_executed_notebook_has_all_figures_and_their_check_outputs():
    nb, code = _executed_notebook()
    figs = sum(1 for c in code for o in c.get("outputs", []) if o["output_type"] in ("display_data", "execute_result") and "image/png" in o.get("data", {}))
    assert figs == len(FIGURES)
    # the executed notebook equals the generator's cells (nothing edited by hand): same sources
    from_builder = [src(c) for c in load_builder().build_cells() if ctype(c) == "code"]
    assert [("".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in code] == from_builder
