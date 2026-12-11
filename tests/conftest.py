import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# --- Public repository: tests that compare the sources against the development repository's git tags ---------
# (stage-N-complete) need that history, which this curated repository does not carry. Skip them here instead of
# failing; they still run in the development checkout.
import inspect as _inspect
import re as _re
import subprocess as _subprocess

import pytest

_TAG_RE = _re.compile(r"stage-\d-complete")


def _has_stage_tags():
    try:
        return _subprocess.run(["git", "rev-parse", "--verify", "--quiet", "stage-1-complete"],
                               cwd=Path(__file__).resolve().parents[1], capture_output=True).returncode == 0
    except OSError:
        return False


# Tests of the NB-SIM / NB-LAB notebooks, which are not part of this repository (the interactive lab is
# notebooks/LAB-FMCW_EduSim.ipynb).
_REMOVED_NOTEBOOK_TESTS = (
    "tests/test_edusim.py::test_notebook_",
    "tests/test_edusim.py::test_generator_",
    "tests/test_edusim.py::test_generated_notebook_on_disk",
    "tests/test_lab_text_a_content.py::test_notebook_sections_exist_and_the_question_numbers_match",
    "tests/test_lab_val2_fixes.py::test_the_delivered_notebook_was_built_with_the_delivered_package",
    "tests/test_lab_val2_fixes.py::test_plot_explanations_do_not_call_laboratory_class_numbers_the_default",
)


def pytest_collection_modifyitems(config, items):
    gone = pytest.mark.skip(reason="tests the NB-SIM / NB-LAB notebooks, which are not part of this repository")
    for item in items:
        if item.nodeid.replace("\\", "/").startswith(_REMOVED_NOTEBOOK_TESTS):
            item.add_marker(gone)
    if _has_stage_tags():
        return
    skip = pytest.mark.skip(reason="needs the development repository's stage-N-complete git tags")
    for item in items:
        fn = getattr(item, "function", None)
        try:
            src = _inspect.getsource(fn) if fn is not None else ""
        except (OSError, TypeError):
            src = ""
        if _TAG_RE.search(src):
            item.add_marker(skip)
