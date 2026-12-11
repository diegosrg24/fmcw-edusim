"""A1b - helpers shared by the lab_text_b tests (no test here): every string of the teaching content of a scope. SYNTHETIC."""
import dataclasses

from test_lab_ui_common import L, U  # noqa: F401  (puts the repository on sys.path)
from fmcwsim import lab_text_b as T

BLOCKS = ("B4", "B5", "B6")


def strings(x):
    """Every string of a (nested) data object: dataclasses, tuples."""
    if isinstance(x, str):
        yield x
    elif dataclasses.is_dataclass(x) and not isinstance(x, type):
        for f in dataclasses.fields(x):
            if f.name in ("units", "kinds", "conventions"):
                continue
            yield from strings(getattr(x, f.name))
    elif isinstance(x, (tuple, list)):
        for y in x:
            yield from strings(y)


def all_text(block):
    """The scope text, the control effects, the experiments and the validity predicates of a scope, as a flat list of strings."""
    out = list(strings(T.scope_text(block)))
    out += [s for e in T.CONTROL_EFFECTS[block] for s in (e.label, e.effect)]
    out += [s for x in T.EXPERIMENTS[block] for s in strings(x)]
    out += [s for p in T.VALIDITY_PREDICATES[block] for s in (p.name, p.formula, p.meaning)]
    return out
