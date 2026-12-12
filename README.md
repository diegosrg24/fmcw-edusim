# FMCW EduSim

**A block-by-block FMCW radar simulator, built and validated one stage at a time.**

FMCW EduSim models the full signal chain of a frequency-modulated continuous-wave (FMCW) radar, from the
VCO control voltage to the processed range and Doppler outputs. Every block is documented, derived
analytically, and tested against those predictions before the next block is connected.

```
Waveform / VCO → Transmitter → Propagation & targets → Receiver → Mixer (real / I/Q) → IF filtering → ADC → DSP
```

> All outputs are **synthetic**: the simulator is an educational and design tool, not a measurement.
> Scene, filter and hardware values in the examples are *example* values, not laboratory specifications.

Developed by **Diego Sebastián Rojas Godoy** (PUCP) as part of radar biosensing research with Prof. Miguel E. Urco.

---

## What it covers

| Stage | Block | Notebook | Status |
|---|---|---|---|
| 1 | Waveform generator / VCO: sawtooth, triangle, CW and stepped-frequency (SFCW) waveforms | `NB-A` | Complete (`stage-1-complete`) |
| 2 | Transmitter: amplifier, complex envelope, antenna gain | `NB-B1` | Complete (`stage-2-complete`) |
| 3 | Propagation and targets: stationary, moving and multi-target scenes, radar range equation | `NB-B2` | Complete (`stage-3-complete`) |
| 4 | Receiver: receive antenna, RX chain, thermal noise and Friis cascade | `NB-B3` | Complete (`stage-4-complete`) |
| 5 | Mixer: ideal and real mixers, I/Q, delay, leakage and mixer noise | `NB-C1` | Complete (`stage-5-complete`) |
| 6 | IF and filtering: filter design, IF propagation, noise, anti-aliasing | `NB-C2` | Implemented, formal acceptance in progress |
| 7 | ADC conversion: sampling, quantization, ADC noise and non-idealities | `NB-C3` | Implemented, formal acceptance in progress |
| 8 | DSP: range FFT, range–Doppler maps, CFAR detection, phase and motion processing | `NB-D` | Implemented, formal acceptance in progress |

Two interactive front-ends sit on top of the validated engine:

* **`notebooks/LAB-FMCW_EduSim.ipynb`** — the interactive radar laboratory: all nine blocks of the chain in one
  workspace, with live plots computed by `fmcwsim` (ipywidgets + Plotly; code in `lab/`).
* **`apps/edusim_desktop/`** — a desktop front-end (tkinter + matplotlib).

## How it was validated

Each stage passes a written gate before the next one starts: the mathematical model is documented with
variables, units and assumptions; analytical predictions are derived; numerical tests check them (tolerances
are never loosened without a written justification); limiting cases and integration with every earlier block are
tested; and limitations and the valid parameter domain are recorded. The test suite has about 19,000 tests.

* `docs/ROADMAP.md` — stages, gate criteria and increments
* `docs/SCENARIOS.md` — catalogue of scenarios with their acceptance tests
* `docs/TRACEABILITY.md` — from each claim to the test that checks it
* `docs/THEORY_SOURCES.md` — references used for each model
* `docs/OPEN_QUESTIONS_AND_LIMITATIONS.md` — what the simulator does **not** claim

## Quick start

### Google Colab

Open the laboratory, then Runtime ▸ Run all. The first cell clones this repository and imports `fmcwsim` from
it; a free CPU runtime is enough. The stage notebooks in `notebooks/` work the same way.

[![Open the lab in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/diegosrg24/fmcw-edusim/blob/main/notebooks/LAB-FMCW_EduSim.ipynb)

### Local

```bash
git clone https://github.com/diegosrg24/fmcw-edusim.git
cd fmcw-edusim
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab
jupyter lab notebooks/
```

Run the tests:

```bash
pip install pytest-xdist
pytest -n auto
```

Browser-based UI tests need a local JupyterLab and a headless browser; they skip or fail without them.

Known issues in this public copy:

* Tests that compare the sources against the development repository's `stage-N-complete` git tags are skipped
  here, because those tags are not part of this repository.
* On Linux with NumPy 2.5 / SciPy 1.18, a few strict-oracle step-response tests of the 10th-order Bessel filter in
  `tests/test_stage6_if_chain.py` exceed their tolerance at the 1e-10 level. They pass in the development
  environment; the tolerances are left unchanged on purpose while the difference is investigated.
* The full suite is memory-hungry: use `-n 2` or fewer workers on small machines.

## Repository layout

```
fmcwsim/        the simulator package (one module per block; stageN.py integrates each stage)
notebooks/      one notebook per stage, plus the interactive lab (LAB-FMCW_EduSim)
lab/            the interactive lab's workspace (widgets and plots)
notebooks/build the scripts that generate the notebooks
apps/           desktop front-end
tests/          the test suite
docs/           roadmap, scenarios, traceability, sources and limitations
```

## License

MIT — see [`LICENSE`](LICENSE).

## Contact

Diego Sebastián Rojas Godoy — rojasgodoyd@gmail.com
