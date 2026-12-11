"""A0b - the Colab guard, the display fallback and the ipywidgets 7.7 / 8.x API-subset checks of fmcwsim/lab_ui.py. Real Colab and the Colab-provided ipywidgets 7.7.1 are NOT testable here
(PENDING): these tests simulate the version / manager situations through the injectable arguments and prove the messages are explicit, never a silent blank."""
import ast
import re
from pathlib import Path

import pytest

from test_lab_ui_common import L, U

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"numpy": "2.5.4", "scipy": "1.18.1", "matplotlib": "3.11.2", "ipywidgets": "8.1.9"}

# the public widget classes of ipywidgets 7.7.x (written down from the 7.7 documentation, independent of the installed version)
IPYWIDGETS_7_7 = frozenset("""Accordion AppLayout Audio BoundedFloatText BoundedIntText Box Button ButtonStyle Checkbox ColorPicker Combobox Controller DatePicker Dropdown FileUpload FloatLogSlider
FloatProgress FloatRangeSlider FloatSlider FloatText GridBox GridspecLayout HBox HTML HTMLMath Image IntProgress IntRangeSlider IntSlider IntText Label Layout Output Play ProgressStyle
RadioButtons Select SelectMultiple SelectionRangeSlider SelectionSlider SliderStyle Tab Text Textarea ToggleButton ToggleButtons ToggleButtonsStyle TwoByTwoLayoutTemplate VBox Valid Video""".split())
# classes that exist only from ipywidgets 8 (must never be used)
IPYWIDGETS_8_ONLY = frozenset({"TagsInput", "ColorsInput", "FloatsInput", "IntsInput", "Stack", "NaiveDatetimePicker", "DatetimePicker", "TimePicker", "Combobox_8"})


def _src():
    return (ROOT / "fmcwsim" / "lab_ui.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- version policy
@pytest.mark.parametrize("wv,level,usable", [("7.6.5", "DISABLED", False), ("7.7", "COMPAT_7", True), ("7.7.0", "COMPAT_7", True), ("7.7.1", "COMPAT_7", True), ("8.0.5", "COMPAT_8", True),
                                             ("8.1.0", "FULL", True), ("8.1.9", "FULL", True), ("9.0.0", "FULL", True), (None, "DISABLED", False)])
def test_ipywidgets_level_policy(wv, level, usable):
    r = U.check_environment(in_colab=False, versions=dict(GOOD, ipywidgets=wv))
    assert r.level == level and r.usable is usable and r.widgets_version == wv
    assert r.messages and all(isinstance(m, str) and m for m in r.messages)
    if level == "DISABLED":
        assert any("DISABLED" in m and "ipywidgets" in m for m in r.messages)
    if level == "COMPAT_7":
        assert any("NOT TESTED" in m and "PENDING" in m for m in r.messages)
    assert any("Colab" in p and "PENDING" in p for p in r.pending)


@pytest.mark.parametrize("lib,bad", [("numpy", "1.26.4"), ("scipy", "1.12.0"), ("matplotlib", "3.7.5"), ("numpy", None)])
def test_numeric_library_below_its_floor_is_a_named_problem(lib, bad):
    r = U.check_environment(in_colab=False, versions=dict(GOOD, **{lib: bad}))
    assert not r.usable and len(r.problems) == 1 and lib in r.problems[0] and "restart" in r.problems[0] and r.level == "FULL"
    assert "PROBLEM: " + r.problems[0] in r.text()


def test_floors_equal_the_requirements_file():
    req = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*>=\s*([0-9.]+)", line.strip())
        if m:
            req[m.group(1).lower()] = m.group(2)
    for name, floor in U.FLOORS.items():
        assert req[name] == floor, name
    assert U.WIDGET_FLOOR == "7.7" and float(req["ipywidgets"]) >= float(U.WIDGET_FULL)      # the lab accepts 7.7 on purpose; NB-SIM's floor 8.1 is the VALIDATED level


def test_detected_environment_is_the_venv_and_full():
    r = U.check_environment()
    assert r.level == "FULL" and r.usable and r.versions["ipywidgets"].startswith("8.") and r.python.startswith("3.")
    assert r.in_colab is False


# ---------------------------------------------------------------------------------------------------------------- Colab manager (simulated)
class FakeOutput:
    def __init__(self, fail=None):
        self.calls, self.fail = 0, fail

    def enable_custom_widget_manager(self):
        self.calls += 1
        if self.fail:
            raise self.fail


def test_colab_manager_is_enabled_for_ipywidgets_8_only_and_failures_are_reported():
    full = U.check_environment(in_colab=True, versions=GOOD)
    out = FakeOutput()
    ok, msg = U.enable_colab_widget_manager(full, colab_output=out)
    assert ok and out.calls == 1 and "enabled" in msg
    bad = FakeOutput(fail=RuntimeError("no frontend"))
    ok, msg = U.enable_colab_widget_manager(full, colab_output=bad)
    assert not ok and "NOT enabled" in msg and "no frontend" in msg and "7.7" in msg            # a failure is reported with the documented fallback
    seven = U.check_environment(in_colab=True, versions=dict(GOOD, ipywidgets="7.7.1"))
    out7 = FakeOutput()
    ok, msg = U.enable_colab_widget_manager(seven, colab_output=out7)
    assert not ok and out7.calls == 0 and "native" in msg                                       # 7.x uses Colab's native manager: nothing to enable
    dis = U.check_environment(in_colab=True, versions=dict(GOOD, ipywidgets=None))
    assert U.enable_colab_widget_manager(dis, colab_output=FakeOutput())[0] is False
    local = U.check_environment(in_colab=False, versions=GOOD)
    assert U.enable_colab_widget_manager(local, colab_output=FakeOutput()) == (False, "not in Colab: nothing to enable")


def test_guard_setup_prints_the_report_and_never_stays_silent():
    lines = []
    r = U.guard_setup(print_fn=lines.append, in_colab=True, versions=dict(GOOD, ipywidgets="8.1.9"), colab_output=FakeOutput())
    text = "\n".join(lines)
    assert r.usable and "runtime: Google Colab" in text and "ipywidgets 8.1.9" in text and "enabled" in text and "PENDING" in text
    lines.clear()
    r = U.guard_setup(print_fn=lines.append, in_colab=True, versions=dict(GOOD, ipywidgets="7.6.0"))
    text = "\n".join(lines)
    assert not r.usable and "DISABLED" in text and "pip install" in text
    lines.clear()
    r = U.guard_setup(print_fn=lines.append, versions=dict(GOOD, numpy="1.0"))
    assert not r.usable and any(l.startswith("ACTION NEEDED") and "numpy" in l for l in lines)
    with pytest.raises(RuntimeError) as e:
        U.guard_setup(print_fn=lambda s: None, versions=dict(GOOD, ipywidgets=None), strict=True)
    assert "ipywidgets" in str(e.value)
    r = U.guard_setup(print_fn=lambda s: None, versions=dict(GOOD, ipywidgets=None), strict=False)
    assert not r.usable


def test_degraded_message_is_html_and_names_every_reason():
    r = U.check_environment(in_colab=False, versions=dict(GOOD, ipywidgets="7.0.0", numpy="1.0"))
    h = U.degraded_html(r)
    assert "cannot be shown" in h and "ipywidgets 7.0.0" in h and "numpy" in h and "<div" in h


# ---------------------------------------------------------------------------------------------------------------- show(): the text/plain fallback
def test_show_emits_a_bundle_with_the_widget_view_and_a_message_fallback(monkeypatch):
    ws = pytest.importorskip("ipywidgets")
    import IPython.display as ipd
    got = []
    monkeypatch.setattr(ipd, "display", lambda obj, **kw: got.append((obj, kw)))
    w = ws.HTML("hello")
    assert U.show(w) is None                       # ui-A0b-F03: returning the widget made `U.show(ROOT)` as the last expression of a cell display it a SECOND time
    assert len(got) == 1
    data, kw = got[0]
    assert kw == {"raw": True}
    assert data["application/vnd.jupyter.widget-view+json"] == {"version_major": 2, "version_minor": 0, "model_id": w.model_id}
    assert "widget manager" in data["text/plain"] and "guard_setup" in data["text/plain"]
    U.show(w, fallback="custom")
    assert got[1][0]["text/plain"] == "custom"
    got.clear()
    dis = U.check_environment(in_colab=False, versions=dict(GOOD, ipywidgets=None))
    assert U.show(w, report=dis) is None and "cannot be shown" in got[0][0].data


@pytest.mark.parametrize("lib,bad", [("numpy", "1.26.4"), ("scipy", "1.12.0"), ("matplotlib", "3.7.5"), ("numpy", None)])
def test_show_refuses_the_panels_when_a_numeric_library_is_below_its_floor(monkeypatch, lib, bad):
    """ui-A0b-F08: NB-SIM's setup cell raises for a below-floor numpy / scipy / matplotlib; the lab guard only printed ACTION NEEDED and `show` presented the panels anyway (it
    tested only level == 'DISABLED'). `show` now follows `report.usable`: the degraded message, no widget view."""
    ws = pytest.importorskip("ipywidgets")
    import IPython.display as ipd
    got = []
    monkeypatch.setattr(ipd, "display", lambda obj, **kw: got.append((obj, kw)))
    rep = U.check_environment(in_colab=False, versions=dict(GOOD, **{lib: bad}))
    assert rep.level == "FULL" and not rep.usable
    assert U.show(ws.HTML("hello"), report=rep) is None
    assert len(got) == 1 and "cannot be shown" in got[0][0].data and lib in got[0][0].data and not isinstance(got[0][0], dict)
    got.clear()
    ok = U.check_environment(in_colab=False, versions=GOOD)
    U.show(ws.HTML("hello"), report=ok)
    assert len(got) == 1 and "application/vnd.jupyter.widget-view+json" in got[0][0]                 # a usable environment still shows the widget (once)


def test_show_in_plain_python_prints_the_message_and_returns_none(monkeypatch, capsys):
    ws = pytest.importorskip("ipywidgets")
    import builtins
    real_import = builtins.__import__

    def no_ipython(name, *a, **k):
        if name.startswith("IPython"):
            raise ImportError("no IPython")
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_ipython)
    assert U.show(ws.HTML("x"), fallback="plain message") is None
    assert "plain message" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------------------------- API subset
def test_widget_classes_used_are_declared_and_exist_in_ipywidgets_7_7():
    used = set(U.widget_classes_used())
    assert used, "no widget class found"
    assert used <= set(U.WIDGET_CLASSES_USED), used - set(U.WIDGET_CLASSES_USED)
    assert set(U.WIDGET_CLASSES_USED) <= IPYWIDGETS_7_7, set(U.WIDGET_CLASSES_USED) - IPYWIDGETS_7_7
    assert not (used & IPYWIDGETS_8_ONLY)
    print("widget classes used:", sorted(used))


def test_every_widget_attribute_referenced_by_the_ast_is_in_the_7_7_class_list():
    tree = ast.parse(_src())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "W"}
    assert names and names <= IPYWIDGETS_7_7, names - IPYWIDGETS_7_7


def test_eight_only_traits_are_touched_only_through_the_guarded_helper():
    src = _src()
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    tip = funcs["_tip"]
    in_tip = {id(n) for n in ast.walk(tip)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in ("tooltip", "description_tooltip") and isinstance(n.ctx, ast.Store):
            assert id(n) in in_tip, f"line {n.lineno}: .{n.attr} assigned outside _tip"
    assert "trait_names()" in ast.get_source_segment(src, tip)
    # constructor keywords that 7.7 does not know
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == "W"):
        for kw in call.keywords:
            assert kw.arg not in ("tooltips", "titles", "autosize", "fit_columns"), (call.func.attr, kw.arg)
    # no widget API removed in 8 / added in 8 beyond the subset: jslink-free, no Stack, no Widget.widgets registry, no ipympl / plotly
    for banned in ("Widget.widgets", "ipympl", "plotly", "interact(", "import ipyleaflet", ".titles", "TagsInput"):
        assert banned not in src, banned


def test_the_module_imports_and_works_without_ipywidgets_for_the_pure_functions():
    import subprocess
    import sys
    code = ("import sys, types\nsys.modules['ipywidgets'] = None\n"
            "from fmcwsim import lab_ui as U, lab_core as L\n"
            "assert U.W is None\n"
            "r = U.check_environment(in_colab=False, versions={'numpy':'2.5','scipy':'1.18','matplotlib':'3.11','ipywidgets':None})\n"
            "assert r.level == 'DISABLED'\n"
            "import numpy as np\n"
            "tr = L.Trace('a', np.linspace(0,1,50), np.sin(np.linspace(0,6,50)), 's', 'V')\n"
            "png = U.render_png(U.FigureSpec('p','t',(U.PanelSpec((U.LineSpec(tr),)),)))\n"
            "assert png[:4] == b'\\x89PNG'\n"
            "try:\n    U.LabController()\nexcept L.LabRefusal as e:\n    assert e.parameter == 'ipywidgets', e.parameter\nelse:\n    raise SystemExit('no refusal')\n"
            "print('ok')\n")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "ok" in p.stdout, p.stdout + p.stderr

