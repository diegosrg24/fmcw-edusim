"""Write _build_info.json for the PyInstaller build (called by build_exe.ps1 with the .venv Python). SYNTHETIC.

Records the fmcwsim source fingerprint (fmcwsim.provenance), the git revision of the checkout and the versions of
the build environment, so that `FMCW_EduSim.exe --version` can report MATCH / MISMATCH of the bundled sources.
Usage: python -I -B apps/edusim_desktop/write_build_info.py OUT.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import desktop_model as M  # noqa: E402


def build_info() -> dict:
    info = M.version_info()
    return {"app": M.APP_NAME, "app_version": M.APP_VERSION, "fingerprint": info["fingerprint"],
            "fmcwsim_version": info["fmcwsim_version"], "git_commit": info["git_commit"],
            "git_dirty": info["git_dirty"], "python": info["python"], "numpy": info["numpy"],
            "scipy": info["scipy"], "label": M.LABEL}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: write_build_info.py OUT.json")
        return 2
    out = Path(argv[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    bi = build_info()
    out.write_text(json.dumps(bi, indent=1, sort_keys=True), encoding="utf-8")
    print(f"build info -> {out}: fingerprint {bi['fingerprint']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
