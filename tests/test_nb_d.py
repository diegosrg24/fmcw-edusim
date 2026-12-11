"""NB-D (Stage 8 scientific validation notebook): contract, provenance, scope and execution tests of the generated notebook.

What is tested (nothing here re-derives the physics: that is done by the notebook's own PASS/FAIL checks, which are oracle-based and
independent of the modules; these tests make sure the notebook cannot silently lose them):

1. Structure: the generator `notebooks/build/build_nb_d.py` is discovered by automation/run_all.py (name pattern), the first and the last cell
   are the copyright notice (display form of `fmcwsim.edusim.COPYRIGHT_NOTICE`, as NB-SIM and NB-C3), the first code cell is the shared provenance
   import with the CURRENT source fingerprint.
2. Figure contract (7 items): every figure is a block (contract markdown with Question, Expected behaviour, Axes and units, Held constant,
   Assumptions and status, Limits, in this order, plus the SYNTHETIC label; the figure cell with `plt.show()` and a SYNTHETIC suptitle; the
   Interpretation; the check cell that prints the Stage 7 input_status of the record behind the figure).
3. Scientific hygiene: every `chk(...)` carries a basis label (EXACT / DERIVED / MODEL / EMPIRICAL / NOT_EVALUATED); no NB-SIM / edusim use, no
   file writing, no network; no book text; only the Stage 1-8 modules are imported; the CRB definitions, the signed conventions, the independent
   signed test with negative controls and the PARTIAL scope of 8.11 are STATED in the notebook; Stage 8 is never called formally accepted.
4. The notebook's helper oracles (direct DFT, exact beat, Fisher matrices, secant bound, alpha, two-tone counter, column slopes) are executed
   here against hand-computed values; every code cell is executed end to end in-process (about 15 s) with 0 FAIL.
5. If the notebook has been executed on disk (heavy-lock execution or automation/run_all.py): 0 error outputs, 0 [FAIL], every part ALL PASS,
   the embedded fingerprint MATCHES the current package, 18 figures, the on-disk code equals the generator's code.

Tolerances: none in this file is a numerical tolerance of a physical claim. The hand-computed values below are exact or derived in the comments.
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
NB_PATH = ROOT / "notebooks" / "NB-D_dsp_processing.ipynb"
BASIS = ("EXACT", "DERIVED", "MODEL", "EMPIRICAL", "NOT_EVALUATED")
FIGURES = ("F1.1", "F1.2", "F1.3", "F2.1", "F2.2", "F2.3", "F2.4", "F2.5", "F3.1", "F3.2", "F3.3", "F3.4", "F3.5",
           "F4.1", "F4.2", "F4.3", "F4.4", "F4.5")
SECTIONS = ("Question.", "Expected behaviour.", "Axes and units.", "Held constant.", "Assumptions and status.", "Limits.")
SCOPE = "8.11 PARTIAL: multiple targets + CA-CFAR IMPLEMENTED; clutter DEFERRED (no validated clutter model)"


def load_builder(path=None):
    """Import the generator as a module (its own directory is put on sys.path, as when it is run)."""
    path = Path(path) if path else BUILD / "build_nb_d.py"
    sys.path.insert(0, str(BUILD))
    try:
        spec = importlib.util.spec_from_file_location("build_nb_d_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(BUILD))
    return mod


def src(cell):
    s = cell["source"] if isinstance(cell, dict) else cell.source
    return "".join(s) if isinstance(s, list) else s


def norm(t):
    """Markdown text with the bold markers removed and the whitespace (line breaks) collapsed."""
    return " ".join(t.replace("**", "").split())


def ctype(cell):
    return cell["cell_type"] if isinstance(cell, dict) else cell.cell_type


# ----------------------------------------------------------------------------------------- reusable validators
def figure_blocks(cells):
    """[(figure id, contract md, figure code, interpretation md, check code, kinds)] for every '## F<digit>' heading."""
    out = []
    for i, c in enumerate(cells):
        if ctype(c) == "markdown" and re.match(r"## F\d\.\d ", src(c)):
            out.append((re.match(r"## (F\d\.\d) ", src(c)).group(1), src(c), src(cells[i + 1]), src(cells[i + 2]), src(cells[i + 3]),
                        [ctype(cells[i + k]) for k in (1, 2, 3)]))
    return out


def contract_problems(cells):
    """Every violation of the 7-item figure contract and of the figure-block layout (empty list = conforming)."""
    problems = []
    blocks = figure_blocks(cells)
    if [b[0] for b in blocks] != list(FIGURES):
        problems.append(f"figure ids {[b[0] for b in blocks]} != {list(FIGURES)}")
    for fid, md_, fig, interp, chk_, kinds in blocks:
        if kinds != ["code", "markdown", "code"]:
            problems.append(f"{fid}: block layout {kinds}")
        pos = [md_.find("**" + s + "**") for s in SECTIONS]
        if min(pos) < 0 or pos != sorted(pos):
            problems.append(f"{fid}: contract items missing or out of order {pos}")
        if "**Label.** SYNTHETIC" not in md_:
            problems.append(f"{fid}: the SYNTHETIC label item is missing")
        if "plt.show()" not in fig:
            problems.append(f"{fid}: no plt.show() in the figure cell")
        if "fig.suptitle(" not in fig or "SYNTHETIC" not in fig:
            problems.append(f"{fid}: the figure is not labelled SYNTHETIC in a suptitle")
        if not interp.startswith("**Interpretation.**"):
            problems.append(f"{fid}: the cell after the figure is not an Interpretation")
        if "report(n0)" not in chk_ or "chk(" not in chk_ or "n0 = n_checks()" not in chk_:
            problems.append(f"{fid}: the check cell does not record and report its checks")
        if "flags_line(" not in chk_:
            problems.append(f"{fid}: the check cell does not print the Stage 7 input_status of its record")
        ass = md_.split("**Assumptions and status.**")[1].split("**Limits.**")[0] if "**Assumptions and status.**" in md_ else ""
        if not re.search(r"EXACT|DERIVED|MODEL|EMPIRICAL|NOT_EVALUATED", ass):
            problems.append(f"{fid}: the Assumptions state no status label")
        if "EXAMPLE" not in md_:
            problems.append(f"{fid}: no EXAMPLE statement")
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
                    problems.append(f"chk at line {node.lineno} of a cell: {ast.dump(node.args[-1])[:70] if node.args else 'no args'}")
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
            exec(compile(s, "<nb-d cell>", "exec"), ns)
    finally:
        plt.show = old_show
        plt.close("all")
        os.chdir(cwd)
    return ns


@pytest.fixture(scope="module")
def full_ns(cells):
    """Every code cell except the provenance import (first) and the final fingerprint check (last), executed once in one namespace."""
    code = [src(c) for c in cells if ctype(c) == "code"]
    assert "provenance.check(" in code[0] and "PROVENANCE.get('match')" in code[-1]
    return run_cells(code[1:-1])


# ------------------------------------------------------------------------------------------------- 1. structure
def test_generator_is_discovered_and_names_the_notebook(builder):
    """automation/run_all.py builds every notebooks/build/build_*.py and executes every notebooks/NB-*.ipynb: the name patterns must match."""
    assert fnmatch.fnmatch("build_nb_d.py", "build_*.py") and (BUILD / "build_nb_d.py").is_file()
    assert builder.NOTEBOOK_NAME == "NB-D_dsp_processing.ipynb" and fnmatch.fnmatch(builder.NOTEBOOK_NAME, "NB-*.ipynb")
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


def test_generator_is_deterministic_and_writes_only_the_notebook(builder):
    a = [src(c) for c in builder.build_cells()]
    b = [src(c) for c in builder.build_cells()]
    assert a == b and len(a) == 97                                            # intro, 4 parts, 18 figure blocks of 4 cells, check blocks, summaries
    text = (BUILD / "build_nb_d.py").read_text(encoding="utf-8")
    assert "write_text(" in text and text.count("write_text(") == 1           # only the notebook itself is written
    assert "build_nb_sim" not in text and "NB-SIM_fmcw_edusim.ipynb" not in text


# ---------------------------------------------------------------------------------------- 2. figure contract
def test_figure_contract_of_every_figure(cells):
    assert contract_problems(cells) == []


def test_figure_ids_are_the_planned_parts_and_unique(cells):
    ids = [b[0] for b in figure_blocks(cells)]
    assert ids == list(FIGURES) and len(set(ids)) == 18
    parts = [src(c).split("\n")[0] for c in cells if ctype(c) == "markdown" and src(c).startswith("# Part ")]
    assert [p.split(" -- ")[0] for p in parts] == ["# Part 1", "# Part 2", "# Part 3", "# Part 4"]


def test_each_part_has_a_check_block_and_a_status_summary(cells):
    texts = [src(c) for c in cells]
    for k in (1, 2, 3, 4):
        i = texts.index(f"## Check block (Part {k})")
        assert f'c[0] == "P{k}"' in texts[i + 1] and "ALL PASS" in texts[i + 1] and "assert all(" in texts[i + 1]
        assert texts[i + 2].startswith(f"## Part {k} summary")
        assert "**Not shown**" in texts[i + 2]
    assert "NB-D ALL PASS" in "".join(texts) and "PROVENANCE.get('match') is True" in "".join(texts)


# ---------------------------------------------------------------------------------- 3. scientific hygiene
def test_every_check_has_a_basis_label_and_there_are_many(cells):
    problems, n = chk_label_problems(cells)
    assert problems == [] and n >= 150


def test_introduction_labels_and_scope(cells):
    intro = src(cells[1])
    for word in ("SYNTHETIC", "EXAMPLE", "UNKNOWN", "MODEL", "DERIVED", "EXACT", "EMPIRICAL", "NOT_EVALUATED", "Colab", "Richards", "Jankiraman",
                 "not** a formal acceptance", "NB-SIM", "input_certified", "no certified accuracy bound", "Stage 7 flags are carried, never promoted"):
        assert word in intro, word
    assert "is not formally accepted" in intro and "PARTIAL" in intro and "DEFERRED" in intro and "REFUSED naming the parameter `clutter`" in intro
    assert "UNVERIFIED" in intro and "NEEDS_VISUAL_VERIFICATION" in intro                # unverified source claims are marked as such
    assert "inconsistent by a factor 2" in intro                                           # the printed Jankiraman (2.9) is not used


def test_signed_conventions_are_stated_and_independently_tested(cells):
    intro = src(cells[1])
    p3_ = next(src(c) for c in cells if src(c).startswith("# Part 3"))
    for text in (norm(intro), norm(p3_)):
        assert "v > 0 receding" in text and ("f_D = -2v/lambda" in text or "f_D = -2 v / lambda" in text)
        assert "f_D > 0 for an approaching target" in text or "f_D > 0 for an approaching" in text
    p3 = next(src(c) for c in cells if src(c).startswith("# Part 3"))
    for needle in ("f_b = f_echo - f_TX = -S tau + f_D", "R = -c f_b / (2 S)", "R = c |f_b| / (2 |S|)", "R_apparent - R = -c f_D / (2 S)", "R = c (f_down - f_up) / (4 S)",
                   "f_D = (f_up + f_down) / 2", "v = -lambda f_D / 2", "R = c (|f_up| + |f_down|) / (4 S)", "f_D = (|f_down| - |f_up|) / 2",
                   "-4 pi v T_rep / lambda", "determined by evaluating the Stage 5 output"):
        assert needle in norm(p3), needle
    f31 = next(b for b in figure_blocks(cells) if b[0] == "F3.1")
    for needle in ("np.unwrap(np.angle(z))", "no FFT, no dsp_radar", "DERIVED tolerance", "Fraction"):
        assert needle in f31[1].replace("**", "") or needle in f31[2], needle
    for needle in ("NEGATIVE CONTROLS", "IQ_LINE_SIGN", "flip", "independent of the code under test"):
        assert needle in f31[4] or needle.lower() in f31[4].lower(), needle
    assert "receding" in f31[1] and "approaching" in f31[1] and "up ramp" in f31[1] and "down" in f31[1]


def test_crb_definitions_are_stated_before_the_formula_is_used(cells):
    p1 = norm(next(src(c) for c in cells if src(c).startswith("# Part 1")))
    for needle in ("sampling interval T_s = 1 / f_s", "observation duration", "T_obs = N T_s", "Hz^2", "unknown deterministic parameters: amplitude A, frequency f and phase phi",
                   "white Gaussian", "known variance", "unbiased", "lower bound", "attained only above the estimator's threshold SNR", "no window", "MODEL"):
        assert needle in p1, needle
    f12 = next(b for b in figure_blocks(cells) if b[0] == "F1.2")
    assert "inverse of the exact 3 x 3 Fisher matrix" in f12[1] and "analytic derivatives" in f12[1]
    assert "np.linalg.inv(J)[2, 2]" in f12[4] and "EXACT (all three parameters unknown)" in f12[4]          # the formula is VERIFIED before it is used as an oracle
    f13 = next(b for b in figure_blocks(cells) if b[0] == "F1.3")
    assert "UNVERIFIED as a source claim" in f13[1] and "real white Gaussian noise" in f13[1]


def test_scope_of_811_is_partial_visible_and_clutter_is_deferred(cells):
    from fmcwsim import stage8
    assert SCOPE == stage8.SCOPE_8_11_TEXT
    texts = [src(c) for c in cells]
    i = next(k for k, t in enumerate(texts) if t.startswith("# Part 4"))
    scope = texts[i]
    assert f"**{SCOPE}.**" in scope and "**DEFERRED**" in scope and "**IMPLEMENTED**" in scope and "REFUSED naming the parameter `clutter`" in scope
    assert "not formally accepted" in scope and "Detection probability P_d" in scope
    p4_sum = next(t for t in texts if t.startswith("## Part 4 summary"))
    assert "8.11 is PARTIAL" in p4_sum and "**Clutter modelling** | **DEFERRED**" in p4_sum and "**Multiple targets + CA-CFAR** | **IMPLEMENTED**" in p4_sum
    final = next(t for t in texts if t.startswith("## NB-D summary"))
    assert "**Increment 8.11 status: PARTIAL.**" in final and "**Clutter modelling**" in final and "DEFERRED" in final and "not formally accepted" in final
    code = "\n".join(src(c) for c in cells if ctype(c) == "code")
    assert "8.11 status: PARTIAL" in code and "clutter DEFERRED; Stage 8 NOT formally accepted" in code and f"SCOPE_8_11_SENTENCE = '{SCOPE}'" in code
    f45 = next(b for b in figure_blocks(cells) if b[0] == "F4.5")
    assert "clutter" in f45[4] and "'clutter': 'DEFERRED'" in f45[4] and "SCOPE_8_11_SENTENCE in rep_" in f45[4]
    f44 = next(b for b in figure_blocks(cells) if b[0] == "F4.4")
    assert "measured P_fa deviation" in f44[1] and "NOT_EVALUATED" in f44[1] and "pm44" in f44[2]


def test_stage8_is_never_called_formally_accepted(cells):
    for c in cells:
        t = src(c) if ctype(c) == "markdown" else ""
        for m in re.finditer(r"formal(ly)? accept\w*", t, flags=re.I):
            before = t[max(0, m.start() - 16):m.start()].replace("*", "").lower()
            assert "not " in before or "no " in before or "neither" in before, t[max(0, m.start() - 60):m.end() + 20]
    assert "Execution in Colab is pending" in src(cells[-2]) or "Execution in Colab" in src(cells[-2])


def test_no_nbsim_no_file_writing_no_network_in_notebook_code(cells):
    code = "\n".join(src(c) for c in cells if ctype(c) == "code")
    for bad in ("edusim", "build_nb_sim", "NB-SIM", "to_csv", "savefig", "open("):
        assert bad not in code.replace("google.colab", "").replace("drive.mount", ""), bad
    assert not re.search(r"\b(import|from)\s+(subprocess|serial|requests|urllib|socket|shutil|pathlib)\b", code) and "os.system" not in code and "write_text" not in code
    imports = set(re.findall(r"^from fmcwsim import (.+)$", code, flags=re.M))
    mods = {m.split(" as ")[0].strip() for line in imports for m in line.split(",")}
    allowed = {"adc", "antenna", "if_cascade", "iq", "mixer", "mixer_delay", "mixer_leakage", "receiver", "rx_chain", "stage3", "stage4", "stage5", "stage6", "stage7",
               "transmitter", "waveform", "dsp_cfar", "dsp_detect", "dsp_radar", "dsp_range", "dsp_rdmap", "dsp_record", "dsp_slowtime", "dsp_spectrum", "dsp_tone",
               "dsp_window", "stage8", "provenance"}
    assert mods <= allowed, mods - allowed
    assert {"dsp_record", "dsp_tone", "dsp_spectrum", "dsp_window", "dsp_range", "dsp_slowtime", "dsp_radar", "dsp_rdmap", "dsp_detect", "dsp_cfar", "stage8"} <= mods


def test_no_book_text_in_the_notebook(cells):
    for c in cells:
        if ctype(c) != "markdown":
            continue
        t = src(c)
        assert not any(ln.lstrip().startswith(">") for ln in t.split("\n"))
        for q in re.findall(r'"([^"]+)"', t):
            assert len(q.split()) <= 15, q                                        # at most one short quotation, never a passage
    md_all = "\n".join(src(c) for c in cells if ctype(c) == "markdown")
    assert "PDF p" in md_all and "Richards" in md_all and "Jankiraman" in md_all


def test_every_figure_states_examples_and_the_stage7_status_in_its_check_block(cells):
    for fid, md_, fig, interp, chk_, kinds in figure_blocks(cells):
        assert "EXAMPLE" in md_ and "SYNTHETIC" in fig and "flags_line(" in chk_, fid
    assert "input_certified" in src(cells[1]) and "Stage 7 flags" in src(cells[1])


# ------------------------------------------------------------------------ 4. helper oracles and execution
def test_every_code_cell_executes_with_zero_failures(full_ns):
    checks = full_ns["checks"]
    per = {p: sum(1 for c in checks if c[0] == p) for p in ("P1", "P2", "P3", "P4")}
    assert all(c[2] == "PASS" for c in checks), [c[1][:80] for c in checks if c[2] != "PASS"]
    assert per["P1"] >= 25 and per["P2"] >= 35 and per["P3"] >= 45 and per["P4"] >= 38 and len(checks) >= 150


def test_helper_oracles_against_hand_computed_values(full_ns):
    ns = full_ns
    # direct DFT of [1, 2, 3, 4]: X = [10, -2 + 2j, -2, -2 - 2j] (by hand)
    import numpy as np
    X = ns["direct_dft"]([1, 2, 3, 4])
    assert np.allclose(X, [10, -2 + 2j, -2, -2 - 2j], atol=1e-14)
    # zero padding to 8 samples the same DTFT: X8[2k] = X4[k]
    assert np.allclose(ns["direct_dft"]([1, 2, 3, 4], 8)[::2], X, atol=1e-13)
    # two-sided normal critical value at family-wise 1e-3: m = 1 -> 0.9995 quantile 3.2905; m = 10 -> 0.99995 quantile 3.8906
    assert ns["bonf_z"](1) == pytest.approx(3.290527, abs=1e-5) and ns["bonf_z"](10) == pytest.approx(3.890592, abs=1e-5)
    # exact beat of a stationary target on the scaled sawtooth: f_b = -S tau = -4e5 x 2 x 0.7 / 1000 = -560 Hz (up) and +560 Hz (down ramp of the triangle)
    w, tri = ns["WAVE"], ns["TRI"]
    fb, R_t, f_t, s_sig, tau, f_old = ns["exact_beat"](w, 0, Fraction(1, 200), 0.7, 0.0, False)
    assert float(fb) == pytest.approx(-560.0, abs=1e-9) and float(s_sig) == 4.0e5 and float(tau) == pytest.approx(1.4e-3, rel=1e-15)
    fb_d = ns["exact_beat"](tri, 0, Fraction(3, 200), 0.7, 0.0, True)[0]
    assert float(fb_d) == pytest.approx(+560.0, abs=1e-9)
    # the exact identity f_b = -S tau + f_D with f_D = -(2 v / (c + v)) f(t_tx) holds in rational arithmetic for a moving target
    fb, R_t, f_t, s_sig, tau, f_old = ns["exact_beat"](w, 0, Fraction(1, 200), 0.7, 3.0, False)
    v, c = Fraction(3), Fraction(1000)
    assert fb == -s_sig * tau + (-(2 * v / (c + v))) * f_old and fb < Fraction(-560)
    # complex CRB, N = 2: var(f) = 6 s^2 fs^2 / ((2 pi)^2 A^2 N (N^2 - 1)) = s^2 fs^2 / (4 pi^2 A^2) = 0.5 / (4 pi^2) = 0.0126651 (A = 1, s^2 = 0.5, fs = 1)
    j2 = ns["fisher_complex"](1.0, 0.123, 0.3, 0.5, 1.0, 2)
    assert np.linalg.inv(j2)[2, 2] == pytest.approx(0.5 / (4 * math.pi ** 2), rel=1e-9)
    assert ns["crb_f_complex_oracle"](1.0, 0.123, 0.5, 1.0, 2) == pytest.approx(0.5 / (4 * math.pi ** 2), rel=1e-9)
    # real tone: the exact Fisher inverse at N = 1024 is 4 x the complex closed form (same A and sigma^2), within 5/N
    jr = ns["fisher_real"](1.0, 0.2137 * 8000.0, 0.7, 0.01, 8000.0, 1024)
    cc = 6 * 0.01 * 8000.0 ** 2 / ((2 * math.pi) ** 2 * 1.0 * 1024 * (1024 ** 2 - 1))
    assert np.linalg.inv(jr)[2, 2] / cc == pytest.approx(4.0, rel=5.0 / 1024 + 1e-3)
    # secant interpolation bound at f/fs = 0.01: leading order theta^2 / (36 sqrt(3) fs), theta = 2 pi / 100
    assert ns["secant_error_bound_s"](80.0, 8000.0) == pytest.approx((2 * math.pi / 100) ** 2 / (36 * math.sqrt(3) * 8000.0), rel=0.02)
    # CA-CFAR alpha = N (P^(-1/N) - 1): N = 20, P = 1e-3 -> 20 (10^0.15 - 1) = 8.25075 (Richards 6.135 prints 8.25)
    assert float(ns["alpha_oracle"](20, 1e-3)) == pytest.approx(8.250750892455088, rel=1e-12)
    assert float(ns["alpha_oracle"](np.int64(4), 1e-2)) == pytest.approx(4 * (100 ** 0.25 - 1), rel=1e-14)       # np.int64 accepted
    # two equal tones, rectangular, N = 64: ONE maximum in phase at 0.8 bins, TWO at 2.0 bins; quadrature: TWO already at 1.0 (thresholds 1.3252 / 0.8296)
    assert ns["n_maxima"](ns["tone_pair"](0.8, 0.0)) == 1 and ns["n_maxima"](ns["tone_pair"](2.0, 0.0)) == 2
    assert ns["n_maxima"](ns["tone_pair"](1.0, math.pi / 2)) == 2 and ns["n_maxima"](ns["tone_pair"](1.0, 0.0)) == 1
    # column slopes of a pure per-chirp phase ramp exp(j 0.3 m): 0.3 rad per chirp in every column
    m = 8
    z = np.exp(0.3j * np.arange(m))[:, None] * np.ones((1, ns["MS"]))
    assert np.allclose(ns["column_slopes"](z.reshape(-1), m, ns["JLO"]), 0.3, atol=1e-12)
    # check bookkeeping
    before = len(ns["checks"])
    ns["chk"]("a", True, "EXACT"); ns["chk"]("b", False, "EXACT")
    assert [c[2] for c in ns["checks"][before:]] == ["PASS", "FAIL"]
    del ns["checks"][before:]
    # flags_line: plain arrays are never certified; a Stage 7 record carries its flags
    assert "plain array" in ns["flags_line"](None, "x") and "input_certified = False" in ns["flags_line"](None, "x")
    assert "input_certified = True" in ns["flags_line"](ns["REC_IQ"], "r") and "Nyquist = SATISFIED" in ns["flags_line"](ns["REC_IQ"], "r")
    assert "n_saturated = 63" in ns["flags_line"](ns["REC_SAT"], "s") and "input_certified = False" in ns["flags_line"](ns["REC_SAT"], "s")
    assert ns["refusal_param"](lambda: ns["REC"].from_stage7(ns["R7_TWO"])) == "run" and ns["refusal_param"](lambda: 1) is None


def test_stage5_signed_measurement_helper_is_independent_of_the_code_under_test(full_ns):
    names = set(full_ns["measure_slope"].__code__.co_names)
    assert {"unwrap", "angle"} <= names and not names & {"fft", "rfft", "fft2", "DR", "RG", "ST", "RM", "SP"}
    names = set(full_ns["column_slopes"].__code__.co_names)
    assert {"unwrap", "angle"} <= names and not names & {"fft", "rfft", "fft2", "RM", "ST", "DR", "build_map"}


# ------------------------------------------------------------------ 4b. regressions of the review findings NBD-1 ... NBD-5
def chk_calls(cells):
    """[(name, source text of the whole chk call)] for every chk(...) call with a constant name."""
    out = []
    for c in cells:
        if ctype(c) != "code":
            continue
        for node in ast.walk(ast.parse(src(c))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "chk" and isinstance(node.args[0], ast.Constant):
                out.append((node.args[0].value, ast.unparse(node)))
    return out


def test_nbd1_real_crb_factor_four_is_not_a_tautology_and_is_called_approximate(cells, full_ns):
    """The check 'real closed form is exactly 4 x the complex closed form' compared the module with itself (crb_frequency_real_closed is 4 * the complex
    form by construction). The factor 4 is now tested on the EXACT real Fisher inverse (phase-dependent, therefore only approximate), and the module
    comparison is relabelled as module consistency."""
    calls = chk_calls(cells)
    assert not [n for n, _ in calls if "exactly 4 x the complex" in n]
    assert any(n.startswith("F1.3 MODULE CONSISTENCY (not an independent verification)") for n, _ in calls)
    f13 = next(b for b in figure_blocks(cells) if b[0] == "F1.3")
    interp, contract_md = norm(f13[3]), norm(f13[1])
    assert "APPROXIMATELY 4 x" in contract_md and "only **approximately** 4 x" in f13[3] and "N (N^2 - 1)" in interp and "N^3" in interp
    # numbers: worst-phase ratio of the exact real Fisher inverse to the complex closed form deviates from 4 (not exactly 4), within 4 x 5/N
    ns, n = full_ns, full_ns["ns13"]
    rat, dev, devb = ns["rat13"], ns["dev13"], ns["dev13b"]
    i64 = list(n).index(64)
    assert 0.05 < rat[i64] < 4.0 * 5.0 / 64                                  # about 4 x 4.2 % = 0.17 at N = 64 (phase-dependent): NOT exactly 4
    assert all(rat[k] <= 4.0 * 5.0 / n[k] for k in range(len(n)) if n[k] >= 64)
    assert devb[i64] <= 5.0 / 64 and dev[i64] <= 5.0 / 64 and abs(dev[i64] - devb[i64]) < 1e-3 and 0.03 < devb[i64] < 0.06   # both forms about 4.2 % low at N = 64
    # the module's closed form is the N (N^2 - 1) form (written independently), and the notebook oracle is the N^3 form
    assert full_ns["TN"].crb_frequency_real_closed(1.0, 0.01, 8000.0, 64) == pytest.approx(24 * 0.01 * 8000.0 ** 2 / ((2 * math.pi) ** 2 * 64 * (64 ** 2 - 1)), rel=1e-12)


def test_nbd2_the_large_n_form_check_uses_the_fisher_oracle(cells):
    """The check on N^2/(N^2-1) was a Fraction identity that could not fail; it must now call the Fisher oracle and must not be a Fraction-only identity."""
    calls = [(n, s) for n, s in chk_calls(cells) if "F1.2 the large-N form" in n]
    assert len(calls) == 1
    name, source = calls[0]
    assert "fisher_complex" in source and "np.linalg.inv" in source and "Fraction" not in source and "1 - 1 / m_ ** 2" in source
    assert "1.56 %" in name and "0.024 %" in name                              # 1/8^2 = 1.5625 %, 1/64^2 = 0.0244 %
    assert Fraction(1, 64) == Fraction(1, 8 ** 2) and f"{100 / 8 ** 2:.2f}" == "1.56" and f"{100 / 64 ** 2:.3f}" == "0.024"


def test_nbd3_window_snr_loss_labels_are_the_exact_values_and_are_asserted(cells):
    """10 log10 of the exact rational ENBW: Hann 3/2, Hamming 3974/2916, Blackman 3046/1764 (hand values 1.7609, 1.3444, 2.3723 dB)."""
    want = {k: f"{10 * math.log10(float(v)):.4f}" for k, v in (("hann", Fraction(3, 2)), ("hamming", Fraction(3974, 2916)), ("blackman", Fraction(3046, 1764)))}
    assert want == {"hann": "1.7609", "hamming": "1.3444", "blackman": "2.3723"}
    code = "\n".join(src(c) for c in cells if ctype(c) == "code")
    assert "1.3446" not in code and "2.3721" not in code
    name, source = next((n, s) for n, s in chk_calls(cells) if n.startswith("F2.4 SNR loss"))
    assert "1.7609, 1.3444, 2.3723" in name and "(0.0, 1.7609, 1.3444, 2.3723)" in source and "5e-4" in source     # the printed numbers are ASSERTED, not only printed


def test_nbd4_pfa_deviation_check_states_the_measured_band_without_extrapolation(cells, full_ns):
    f44 = next(b for b in figure_blocks(cells) if b[0] == "F4.4")
    code = f44[4]
    assert "factor of two" not in code and "two or three" not in code and "0.3 and 2.0" not in code
    name, source = next((n, s) for n, s in chk_calls(cells) if n.startswith("F4.4 the measured deviations"))
    assert "fixed seeds" in name and "no extrapolation" in name and "+15 to +18 %" in name and "1.1 <= q.ratio_to_design <= 1.25" in source
    pm = full_ns["pm44"]
    assert all(1.10 <= pm[k].ratio_to_design <= 1.25 for k in ("Hann, guard 1", "Hann, guard 3", "rect, padding x2"))     # EMPIRICAL, the measured ratios of the fixed seeds


def test_nbd5_no_review_outcome_is_claimed_by_the_notebook(cells):
    """At generation time the review outcome is unknown: the notebook says 'submitted for independent review', never 'independently reviewed'."""
    md_all = "\n".join(src(c) for c in cells if ctype(c) == "markdown")
    assert "independently reviewed" not in md_all and "independently reviewed" not in "\n".join(src(c) for c in cells if ctype(c) == "code")
    texts = [src(c) for c in cells]
    intro = norm(src(cells[1]))
    assert "submitted for independent review; it is not formally accepted" in intro
    p4 = norm(next(t for t in texts if t.startswith("# Part 4")))
    assert "submitted for independent review" in p4 and "not formally accepted" in p4
    final = norm(next(t for t in texts if t.startswith("## NB-D summary")))
    assert "submitted for independent review (the outcome is not known to this notebook)" in final and "not formally accepted" in final


# ------------------------------------------------------------------------ 5. the executed notebook on disk
def _executed_notebook():
    if not NB_PATH.is_file():
        pytest.skip("NB-D has not been generated in this copy")
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if not any(c.get("outputs") for c in code):
        pytest.skip("NB-D is generated but not executed in this copy (run automation/run_all.py or the heavy-lock execution)")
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
    assert text.count("ALL PASS") == 4 + 1                                   # four part blocks + the final block ('NB-D ALL PASS')
    assert "NB-D ALL PASS" in text and "8.11 status: PARTIAL" in text and "NOT formally accepted" in text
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


def test_executed_notebook_has_all_figures_and_equals_the_generator():
    nb, code = _executed_notebook()
    figs = sum(1 for c in code for o in c.get("outputs", []) if o["output_type"] in ("display_data", "execute_result") and "image/png" in o.get("data", {}))
    assert figs == len(FIGURES)
    # the executed notebook equals the generator's cells (nothing edited by hand): same sources
    from_builder = [src(c) for c in load_builder().build_cells() if ctype(c) == "code"]
    assert [("".join(c["source"]) if isinstance(c["source"], list) else c["source"]) for c in code] == from_builder
