"""Provenance of the imported `fmcwsim` package (read-only diagnostic; no scientific computation).

Purpose (Stage 2 final verification, 2026-11-11): a notebook must not silently run against a stale or unrelated
`fmcwsim`. The notebooks are GENERATED together with the package (notebooks/build/build_*.py), and each one embeds
the fingerprint of the package sources it was built with. At run time the first cell
  1. removes any already-loaded `fmcwsim` modules from the kernel and puts the project folder first on sys.path;
  2. imports the package and prints its path, version, source fingerprint and, where available, the git revision;
  3. refuses to continue if the fingerprint differs from the one embedded at build time.

The fingerprint is the SHA-256 of the package's *.py files (relative path + content, sorted, line endings
normalised to LF), so it is the same on Windows, Linux (Colab) and for the Drive copy, and it changes whenever any
source file of the package changes. It identifies content, not history: the git commit is reported separately when
the package sits in a git checkout (never in Colab/Drive).

How to read the two identifiers (re-verification Z6):
  * The fingerprint is the reliable identifier of the code that runs. docs/FINGERPRINTS.md lists which commit
    first contained each fingerprint.
  * The "git revision" printed by a notebook is that of the working tree when the notebook was BUILT. A notebook is
    built before the commit that contains it, so it normally reads "commit X plus uncommitted changes"; it is
    informative only.

What this check is and is not (re-verification Z7). It is a consistency check against ACCIDENTS: a stale Drive
copy, an installed or previously loaded package of the same name, a notebook from another revision. It is not a
security control and does not cover: a deliberately replaced provenance.py (it could always report MATCH); a stale
__pycache__ whose source has the same size and modification time; sourceless .pyc files; the versions of NumPy,
SciPy or Matplotlib.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path


def package_dir() -> Path:
    """Directory of the imported fmcwsim package."""
    return Path(__file__).resolve().parent


def source_fingerprint(directory: str | os.PathLike | None = None) -> str:
    """SHA-256 (hex) over every *.py file below `directory` (default: this package), in sorted order of their
    POSIX relative paths; each file contributes its relative path, a NUL byte, its bytes with CRLF/CR normalised
    to LF, and a NUL byte. __pycache__ is ignored."""
    root = package_dir() if directory is None else Path(directory).resolve()
    h = hashlib.sha256()
    # Sorted by the POSIX relative path as a STRING (code-point order): sorting Path objects is case-insensitive
    # on Windows and case-sensitive on POSIX, which would give two fingerprints for one tree (re-verification Z1).
    files = sorted((p for p in root.rglob("*.py") if "__pycache__" not in p.parts),
                   key=lambda p: p.relative_to(root).as_posix())
    if not files:
        raise ValueError(f"no Python sources under {root}")
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n"))
        h.update(b"\0")
    return h.hexdigest()


def git_revision(directory: str | os.PathLike | None = None) -> dict:
    """{'commit': short hash or None, 'dirty': bool or None} of the git checkout containing `directory`
    (default: this package). None when git or a checkout is not available (e.g. Colab / the Drive copy).
    'dirty' refers to tracked files of the whole checkout."""
    root = package_dir() if directory is None else Path(directory).resolve()
    try:
        c = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        if c.returncode != 0:
            return {"commit": None, "dirty": None}
        s = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True, timeout=10)
        return {"commit": c.stdout.strip() or None, "dirty": bool(s.stdout.strip()) if s.returncode == 0 else None}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def describe() -> dict:
    """Path, version, fingerprint and git revision of the imported package."""
    from . import __version__
    info = {"path": str(package_dir()), "version": __version__, "fingerprint": source_fingerprint()}
    info.update(git_revision())
    return info


def check(expected_fingerprint: str | None = None, built_from: str | None = None, verbose: bool = True) -> dict:
    """Print (if verbose) and return describe(); if `expected_fingerprint` is given and differs from the imported
    package's fingerprint, raise RuntimeError: the notebook was built with other sources than the ones imported.
    `built_from` is free text recorded at build time (e.g. the builder's git revision), printed for information."""
    info = describe()
    info["expected_fingerprint"] = expected_fingerprint
    info["match"] = None if expected_fingerprint is None else (info["fingerprint"] == expected_fingerprint)
    if verbose:
        rev = "not a git checkout (e.g. Colab / Drive copy)" if info["commit"] is None else \
            f"{info['commit']}{' + uncommitted changes' if info['dirty'] else ''}"
        print(f"fmcwsim {info['version']} imported from: {info['path']}")
        print(f"  source fingerprint: {info['fingerprint']}")
        print(f"  git revision of that folder: {rev}")
        if built_from:
            print(f"  notebook built from: {built_from}")
        if expected_fingerprint is not None:
            print(f"  fingerprint expected by this notebook: {expected_fingerprint} -> "
                  f"{'MATCH' if info['match'] else 'MISMATCH'}")
    if info["match"] is False:
        raise RuntimeError(
            "The imported fmcwsim package is not the one this notebook was built with "
            f"(imported from {info['path']}, fingerprint {info['fingerprint'][:16]}..., expected "
            f"{expected_fingerprint[:16]}...). Use the notebook and the fmcwsim folder from the same copy of the "
            "project (same Drive sync or same checkout), or rebuild the notebook with automation/run_all.py.")
    return info
