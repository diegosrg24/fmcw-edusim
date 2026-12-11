"""A1c_text - shared helpers of the tests of fmcwsim/lab_text_c.py (scopes 7-9: IF filters, ADC, digital processing). No test lives here."""
import dataclasses
import importlib
import json
import re
from pathlib import Path

from fmcwsim import lab_core as L
from fmcwsim import lab_text_c as T
from fmcwsim import lab_ui as U

ROOT = Path(__file__).resolve().parents[1]
C0 = 299792458.0


def all_strings(obj):
    """Every string inside a (nested) dataclass / tuple / mapping, depth first."""
    if isinstance(obj, str):
        yield obj
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from all_strings(getattr(obj, f.name))
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            yield from all_strings(x)
    elif isinstance(obj, dict) or hasattr(obj, "items"):
        for k, v in obj.items():
            yield from all_strings(k)
            yield from all_strings(v)


def notebook_headings(stem):
    nb = json.loads((ROOT / "notebooks" / f"{stem}.ipynb").read_text(encoding="utf8"))
    heads = []
    for c in nb["cells"]:
        if c["cell_type"] == "markdown":
            for line in "".join(c["source"]).splitlines():
                if line.startswith("#"):
                    heads.append(line.lstrip("# ").strip())
    return heads


def resolve(dotted):
    """'module.attr[.attr]' of fmcwsim -> the object (AttributeError / ImportError if it does not exist)."""
    mod, *rest = dotted.split(".")
    obj = importlib.import_module("fmcwsim." + mod)
    for a in rest:
        obj = getattr(obj, a)
    return obj


def state(items=(), base=None):
    """The default LabState (or `base`) with the given (path, value) edits applied atomically."""
    items = list(items.items()) if hasattr(items, "items") else list(items)
    return L.set_fields(L.LabState.default() if base is None else base, items)


def quoted_spans(text):
    """The spans between straight or curly double quotes."""
    return re.findall(r'"([^"]*)"', text) + re.findall(r"“([^”]*)”", text)
