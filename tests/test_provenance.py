"""Provenance of the imported package and of the generated notebooks (reproducibility; no scientific content).

The notebooks must not silently run against a stale or unrelated `fmcwsim`: each generated notebook embeds the
fingerprint of the package sources it was built with, and its first cell refuses a package with another
fingerprint (fmcwsim/provenance.py, notebooks/build/_first_cell.py).
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

import fmcwsim
from fmcwsim import provenance as pv

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(fmcwsim.__file__).resolve().parent


def _copy_pkg(tmp_path, transform=None):
    dst = tmp_path / "fmcwsim"
    shutil.copytree(PKG, dst, ignore=shutil.ignore_patterns("__pycache__"))
    if transform:
        for p in dst.rglob("*.py"):
            p.write_bytes(transform(p.read_bytes()))
    return dst


def test_fingerprint_is_the_documented_hash_and_deterministic():
    """Independent re-computation of the documented definition: sorted POSIX relative paths, path + NUL + content
    with LF line endings + NUL, SHA-256."""
    h = hashlib.sha256()
    for p in sorted(q for q in PKG.rglob("*.py") if "__pycache__" not in q.parts):
        h.update(p.relative_to(PKG).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n") + b"\0")
    assert pv.source_fingerprint() == h.hexdigest() == pv.source_fingerprint(PKG)
    assert len(pv.source_fingerprint()) == 64


def test_fingerprint_ignores_line_endings_and_detects_any_source_change(tmp_path):
    ref = pv.source_fingerprint()
    crlf = _copy_pkg(tmp_path / "crlf", lambda b: b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert pv.source_fingerprint(crlf) == ref                      # Windows checkout vs Colab/Drive copy
    lf = _copy_pkg(tmp_path / "lf", lambda b: b.replace(b"\r\n", b"\n"))
    assert pv.source_fingerprint(lf) == ref
    changed = _copy_pkg(tmp_path / "chg")
    with open(changed / "waveform.py", "ab") as f:
        f.write(b"\n# one more comment\n")
    assert pv.source_fingerprint(changed) != ref                   # any edit of any source file
    extra = _copy_pkg(tmp_path / "extra")
    (extra / "zz_new.py").write_text("x = 1\n", encoding="utf-8")
    assert pv.source_fingerprint(extra) != ref                     # an added module
    renamed = _copy_pkg(tmp_path / "ren")
    (renamed / "antenna.py").rename(renamed / "antenna2.py")
    assert pv.source_fingerprint(renamed) != ref                   # a renamed module (same bytes)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        pv.source_fingerprint(tmp_path / "empty")


def test_fingerprint_file_order_is_by_code_point_on_every_platform(tmp_path):
    """Re-verification Z1: the order of the files in the hash must not depend on the platform. Sorting Path objects
    is case-insensitive on Windows and case-sensitive on POSIX; the fingerprint sorts the POSIX relative paths as
    strings. Oracle: the hash computed here in explicit code-point order ('B.py' < 'a.py' < 'sub/c.py')."""
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    for name, body in (("a.py", b"x = 1\n"), ("B.py", b"y = 2\n"), ("sub/c.py", b"z = 3\n")):
        (root / name).write_bytes(body)
    h = hashlib.sha256()
    for name, body in (("B.py", b"y = 2\n"), ("a.py", b"x = 1\n"), ("sub/c.py", b"z = 3\n")):
        h.update(name.encode() + b"\0" + body + b"\0")
    assert pv.source_fingerprint(root) == h.hexdigest()


def test_describe_and_check(tmp_path, capsys):
    info = pv.describe()
    assert Path(info["path"]) == PKG and info["version"] == fmcwsim.__version__
    assert info["fingerprint"] == pv.source_fingerprint()
    assert set(info) >= {"path", "version", "fingerprint", "commit", "dirty"}
    ok = pv.check(info["fingerprint"], "unit test")
    out = capsys.readouterr().out
    assert ok["match"] is True and str(PKG) in out and info["fingerprint"] in out and "MATCH" in out and "unit test" in out
    assert pv.check(None, verbose=False)["match"] is None and capsys.readouterr().out == ""
    with pytest.raises(RuntimeError, match="not the one this notebook was built with"):
        pv.check("0" * 64, verbose=False)
    # a folder that is not a git checkout (as on Colab / Drive): no revision, no exception
    assert pv.git_revision(tmp_path) in ({"commit": None, "dirty": None},) or pv.git_revision(tmp_path)["commit"] is not None


def test_built_notebooks_embed_the_current_package_fingerprint():
    """The generated notebooks must have been built with the package sources that are in the tree: otherwise their
    first cell would (correctly) refuse to run. If this fails, rebuild with automation/run_all.py.
    Skipped where the notebooks are absent (isolated copies used for mutation runs)."""
    nbs = sorted((ROOT / "notebooks").glob("NB-*.ipynb")) if (ROOT / "notebooks").is_dir() else []
    if not nbs:
        pytest.skip("no generated notebooks in this copy")
    fp = pv.source_fingerprint()
    for nb in nbs:
        cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
        first = "".join(next(c for c in cells if c["cell_type"] == "code")["source"])
        assert "provenance.check(EXPECTED_FINGERPRINT" in first, nb.name
        assert f"EXPECTED_FINGERPRINT = '{fp}'" in first, f"{nb.name} was built with other package sources"
        assert "sys.modules" in first and "PROJECT_ROOT" in first, nb.name


def _run_import_cell(tmp_path, mutate=None, preload_fake=False):
    """Run the notebooks' first cell in a fresh interpreter, from <tmp>/notebooks, next to a copy of the package."""
    import subprocess
    import sys
    build = ROOT / "notebooks" / "build" / "_first_cell.py"
    if not build.is_file():
        pytest.skip("notebook builders are absent in this copy")
    sys.path.insert(0, str(build.parent))
    try:
        import _first_cell
        cell = _first_cell.import_cell()
    finally:
        sys.path.remove(str(build.parent))
    pkg = _copy_pkg(tmp_path)
    if mutate:
        mutate(pkg)
    (tmp_path / "notebooks").mkdir()
    pre = ""
    if preload_fake:
        pre = ("import sys, types\nfake = types.ModuleType('fmcwsim'); fake.__file__ = 'X:/elsewhere/fmcwsim/__init__.py'\n"
               "fake.__version__ = '9.9.9'; sys.modules['fmcwsim'] = fake\n"
               "sys.modules['fmcwsim.waveform'] = types.ModuleType('fmcwsim.waveform')\n")
    post = "\nprint('IMPORTED_FROM', fmcwsim.__file__)\nprint('VERSION', fmcwsim.__version__)\n"
    return subprocess.run([sys.executable, "-I", "-c", pre + cell + post], cwd=tmp_path / "notebooks",
                          capture_output=True, text=True, timeout=120)


def test_notebook_import_cell_uses_the_project_copy_and_replaces_a_preloaded_package(tmp_path):
    """A package already loaded in the kernel under the name fmcwsim (stale or unrelated) is discarded: the cell
    imports the copy next to the notebook and reports its path and fingerprint."""
    r = _run_import_cell(tmp_path, preload_fake=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert "MATCH" in r.stdout and "MISMATCH" not in r.stdout
    assert str(tmp_path / "fmcwsim") in r.stdout and "VERSION " + fmcwsim.__version__ in r.stdout
    assert "elsewhere" not in r.stdout and "9.9.9" not in r.stdout


def test_notebook_import_cell_prefers_the_project_copy_over_another_package_on_the_path(tmp_path):
    """An unrelated package named fmcwsim that comes EARLIER on sys.path (e.g. an installed one) must not be the one
    imported: the project copy is put first."""
    import subprocess
    import sys
    build = ROOT / "notebooks" / "build" / "_first_cell.py"
    if not build.is_file():
        pytest.skip("notebook builders are absent in this copy")
    sys.path.insert(0, str(build.parent))
    try:
        import _first_cell
        cell = _first_cell.import_cell()
    finally:
        sys.path.remove(str(build.parent))
    _copy_pkg(tmp_path)
    other = tmp_path / "other" / "fmcwsim"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("__version__ = '9.9.9'\n", encoding="utf-8")
    (tmp_path / "notebooks").mkdir()
    pre = f"import sys\nsys.path.insert(0, {str(tmp_path / 'other')!r})\n"
    post = "\nprint('VERSION', fmcwsim.__version__)\n"
    r = subprocess.run([sys.executable, "-I", "-c", pre + cell + post], cwd=tmp_path / "notebooks",
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert "VERSION " + fmcwsim.__version__ in r.stdout and "9.9.9" not in r.stdout and "MATCH" in r.stdout


def test_notebook_import_cell_refuses_sources_that_differ_from_the_build(tmp_path):
    """A package whose sources differ from those the notebook was built with (a stale Drive copy, a local edit
    without rebuilding) stops the notebook with a clear error instead of running silently."""
    def edit(pkg):
        with open(pkg / "transmitter.py", "ab") as f:
            f.write(b"\n# stale or edited copy\n")
    r = _run_import_cell(tmp_path, mutate=edit)
    assert r.returncode != 0
    assert "MISMATCH" in r.stdout and "not the one this notebook was built with" in r.stderr


def test_notebook_import_cell_refuses_a_missing_project_copy(tmp_path):
    def remove(pkg):
        import shutil as _sh
        _sh.rmtree(pkg)
    r = _run_import_cell(tmp_path, mutate=remove)
    assert r.returncode != 0 and "No fmcwsim package under" in r.stderr


def test_notebook_import_cell_explains_a_package_that_predates_the_provenance_module(tmp_path):
    """Re-verification Z8: with an older package copy (no provenance.py, e.g. an incomplete Drive sync) the cell
    stops with an explanation, not with a bare ImportError."""
    def remove(pkg):
        (pkg / "provenance.py").unlink()
    r = _run_import_cell(tmp_path, mutate=remove)
    assert r.returncode != 0 and "has no provenance module" in r.stderr and "RuntimeError" in r.stderr
