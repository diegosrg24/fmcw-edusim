"""Shared first code cell of the generated notebooks (import of the project's `fmcwsim` with a provenance check).

Not a notebook generator itself (run_all only runs build_*.py). Used by every build_nb_*.py.
The cell does no scientific computation. See fmcwsim/provenance.py for what is checked and why.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build_info():
    """(fingerprint of the package sources at build time, free-text description of the builder's revision)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fmcwsim import provenance
    fp = provenance.source_fingerprint(ROOT / "fmcwsim")
    rev = provenance.git_revision(ROOT)
    if rev["commit"] is None:
        built = "a folder that is not a git checkout"
    else:
        built = f"the working tree at git commit {rev['commit']}" + (" plus uncommitted changes" if rev["dirty"] else "")
    return fp, built


IMPORT_CELL = r'''
# --- import the project's fmcwsim package and show where it comes from (no computation here) -----------------
import sys, os, importlib
EXPECTED_FINGERPRINT = '@FINGERPRINT@'      # fingerprint of the fmcwsim sources this notebook was built with
BUILT_FROM = '@BUILT_FROM@'
for _m in [k for k in sys.modules if k == 'fmcwsim' or k.startswith('fmcwsim.')]:
    del sys.modules[_m]                     # never reuse a copy already loaded in this kernel (it may be stale)
if 'google.colab' in sys.modules:
    PROJECT_ROOT = '/content/fmcw-edusim'     # Colab: fetch the public repository once per session
    if not os.path.isdir(os.path.join(PROJECT_ROOT, 'fmcwsim')):
        import subprocess
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/diegosrg24/fmcw-edusim', PROJECT_ROOT],
                       check=True)
else:
    PROJECT_ROOT = os.path.abspath('..')    # the notebook is run from the project's notebooks/ folder
if not os.path.isfile(os.path.join(PROJECT_ROOT, 'fmcwsim', '__init__.py')):
    raise RuntimeError(f'No fmcwsim package under {PROJECT_ROOT}. Open this notebook from the notebooks/ folder of '
                       'a clone of https://github.com/diegosrg24/fmcw-edusim.')
sys.path = [PROJECT_ROOT] + [p for p in sys.path if p != PROJECT_ROOT]   # the project copy takes precedence
importlib.invalidate_caches()
import fmcwsim
if not os.path.samefile(os.path.dirname(os.path.abspath(fmcwsim.__file__)), os.path.join(PROJECT_ROOT, 'fmcwsim')):
    raise RuntimeError(f'fmcwsim was imported from {fmcwsim.__file__}, not from {PROJECT_ROOT}.')
try:
    from fmcwsim import provenance
except ImportError:
    raise RuntimeError(f'The fmcwsim copy under {PROJECT_ROOT} has no provenance module: it is older than this '
                       'notebook (incomplete Drive sync?). Use the notebook and the fmcwsim folder from the same '
                       'copy of the project.') from None
PROVENANCE = provenance.check(EXPECTED_FINGERPRINT, BUILT_FROM)      # prints path, version, fingerprint, revision;
#                                                                      raises if the sources differ from the build
print('  (the fingerprint identifies the code that runs; docs/FINGERPRINTS.md maps it to a commit. The git revision '
      'is that of the working tree when the notebook was built. This check guards against accidents, not tampering.)')
'''


def import_cell() -> str:
    fp, built = build_info()
    return IMPORT_CELL.replace("@FINGERPRINT@", fp).replace("@BUILT_FROM@", built)
