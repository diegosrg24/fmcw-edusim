# FMCW EduSim - desktop application

SYNTHETIC - educational simulator; not a measurement.

A tkinter + matplotlib front-end of the UI-agnostic adapter `fmcwsim.edusim` (the same adapter the interactive
notebook `NB-SIM_fmcw_edusim.ipynb` uses). The application adds no equation: every number, label, bound and refusal
comes from the adapter, which calls the validated engine blocks. Scene and filter values are EXAMPLES; laboratory
values are UNKNOWN.

## What it shows

* A scenario panel: preset (only the presets that serve the selected instrument, `edusim.instrument_presets`), the
  6.1 filter controls (family, order, cutoff, kind, ripple) and the instrument options declared by the adapter
  (`edusim.CONTROLS`). Values outside the adapter's declared limits, and every engine refusal, are shown as a
  refusal dialog with the adapter's own message.
* Instrument tabs (one or more views each): Waveform / VCO, IF oscilloscope, Line spectrum, Display DFT (display
  only), Bode / group delay, Step / settling, Moving / triangle / SFCW (6.2b), CW respiration (equivalent IF-node
  input, not an end-to-end respiratory target), Cascade / AC coupling (6.3), I/Q (6.3), Noise PSD (6.4a),
  Realization + SNR meter (6.4b; never the total receiver SNR), AAF / aliasing (6.5; a digital filter after
  sampling is NOT equivalent), Full Stage 6 chain (`stage6_simulate`, 6.6 `stage6.simulate`: the route used for
  every output, every output with its kind, CERTIFIED only on an unconditional certified 6.2a / 6.2b basis, BOUND on
  the 6.3 routes, NOT EVALUATED kept, engine refusals shown as refusals). A tab whose instrument the adapter does
  not dispatch is shown as NOT EVALUATED "not available in this build" with the adapter's message.
* Each tab: the figure (axes with units, legend entries with the evidence status), the evidence words of every
  series and value (CERTIFIED bound / bound NOT CERTIFIED / ESTIMATED / deterministic / realization + seed / NOT
  EVALUATED ...), reference planes, the validity note and the nine-item visualization contract
  (`edusim.describe`).
* Status bar "SYNTHETIC - educational simulator; not a measurement"; a busy indicator while the worker thread
  computes; Help -> About with the copyright notice and a clickable mail link; the notice also in the footer.

## Run from source (workspace root, .venv Python)

```
.\.venv\Scripts\python.exe apps\edusim_desktop\edusim_desktop.py                      # GUI
.\.venv\Scripts\python.exe -I -B apps\edusim_desktop\edusim_desktop.py --version      # versions + fingerprint
.\.venv\Scripts\python.exe -I -B apps\edusim_desktop\edusim_desktop.py --selftest OUT.json
.\.venv\Scripts\python.exe -I -B apps\edusim_desktop\edusim_desktop.py --smoke --out smoke.json
.\.venv\Scripts\python.exe -I -B apps\edusim_desktop\edusim_desktop.py --compare A.json B.json
```

* `--version`: application version, fmcwsim version, the source fingerprint of the imported fmcwsim
  (`fmcwsim.provenance`) and, in a frozen build, MATCH / MISMATCH against the fingerprint recorded at build time.
* `--selftest OUT.json`: every (tab, view, serving preset) headless through the adapter with the GUI's own parameter
  mapping; per plotted array the sha256 of its canonical float64 bytes (complex as (re, im) pairs), its shape and
  five sampled values; every reported value. Exit 0 when nothing was refused or failed.
* `--smoke`: opens the main window, opens the About box (checks that its text equals `edusim.COPYRIGHT_NOTICE`),
  renders every tab and every view once with the panel as built by the GUI, then closes itself; exit 0 = OK
  (1 = a refusal / failure / empty figure, 2 = watchdog timeout, 3 = Tk loop unresponsive).
* `--compare A B`: compares two selftest reports (e.g. the frozen exe against the .venv Python); exit 0 = identical.

Requirements: the project's `.venv` (Python 3.13, numpy, scipy, matplotlib with Tk). Nothing else is installed.

## Build the Windows executable (coordinator, after the final regression only)

```
powershell -ExecutionPolicy Bypass -File apps\edusim_desktop\build_exe.ps1
```

It writes `build\_build_info.json` (`write_build_info.py`), runs
`.\.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean edusim_desktop.spec` (onedir, windowed, name
`FMCW_EduSim`, fmcwsim bundled as a package plus its sources for the fingerprint, scipy and matplotlib TkAgg hidden
imports) into `dist\FMCW_EduSim\`, then verifies: `--version` MATCH, `--selftest` of the exe IDENTICAL to the .venv
selftest (`--compare`), `--smoke` exit 0. A windowed executable has no console: use `--out FILE` for text output.

## Tests

`tests/test_edusim_desktop_model.py` (no window is opened): parameter mapping, preset filtering, refusals, evidence
labels, selftest schema and hashes against independent recomputation, About text equal to the notice, the Stage 6
tab against direct adapter calls and its refusal path, and the NOT EVALUATED path on a stub adapter.

## Credits

© 2026 Diego Sebastian Rojas Godoy.

For inquiries, please contact me at: [diego.rojasg@pucp.edu.pe](mailto:diego.rojasg@pucp.edu.pe)
