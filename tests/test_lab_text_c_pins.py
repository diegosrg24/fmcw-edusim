"""A1c_text - change detection of the displayed mathematics. The numerical checks of test_lab_text_c_equations.py evaluate the formula written in the TEST for each equation and each
derivation of the text; they cannot read the LaTeX. These pins close that gap by change detection: the SHA-256 (first 16 hex digits) of the LaTeX of every equation and of the body of
every derivation, recorded when each one was checked against its numerical oracle. Editing a displayed equation or a derivation therefore fails here, and whoever edits it must re-read the
matching check in test_lab_text_c_equations.py, update it if the mathematics changed, and only then update the pin (the pin is NOT a proof that the equation is right; the numerical check is).
"""
import hashlib

import pytest

from fmcwsim import lab_text_c as T
EQUATION_PINS = {
    ("S7", "Chain transfer"): "ee2dba7c0d8b8f93",
    ("S7", "Butterworth and RC magnitude"): "8126996f2e60af3a",
    ("S7", "Chebyshev I magnitude"): "d8bd752dc0a48bf4",
    ("S7", "Bessel-Thomson transfer"): "1d19579fc3024773",
    ("S7", "High-pass from low-pass"): "86781eabd2cea565",
    ("S7", "Tone through the chain; group delay"): "3abdf83eb1bde201",
    ("S7", "Beat frequency of a target"): "26dfcca323010eaa",
    ("S7", "First-order step response and settling"): "645b9638a5725f56",
    ("S7", "White-noise bandwidth"): "44bf8acd47ebb077",
    ("S7", "Aliasing by the sampler"): "86225ee152870370",
    ("S7", "Digital filter after the sampler"): "cb9a9b8c9f7d2172",
    ("S7", "Spectrogram cell and quasi-stationarity"): "338bcda0845c5029",
    ("S8", "Sampling instants and Nyquist frequency"): "6c788a72cf97b325",           # A1c fix pass: f_s >= 2 f_b,max became the strict f_s > 2 f_b,max (check updated in test_lab_text_c_equations.py)
    ("S8", "Aliasing by the sampler"): "86225ee152870370",
    ("S8", "Full scale, LSB and code range"): "1e5f7a53ba51b427",
    ("S8", "Quantizer"): "81c59d0992df1b7f",
    ("S8", "Quantization noise power and floor"): "6757fa0282041957",
    ("S8", "SQNR of a sine"): "2cfb7e2ad8a4cab3",
    ("S8", "Effective number of bits"): "396528a05c9b27cf",
    ("S8", "Range use and headroom"): "81f29367071fa239",
    ("S8", "Clock jitter and aperture"): "c4157d12d43b357c",
    ("S8", "Gain, offset and dither"): "788697a87f79d77b",
    ("S9", "Fast-time and slow-time matrix"): "9e53d33efb95ebfa",
    ("S9", "Beat, range and range-Doppler coupling"): "a8fe161b96ff9993",
    ("S9", "Range cell, bin spacing and maximum range"): "41fa4c8c33dec2a9",
    ("S9", "Zero padding"): "b0d8ae1455cc8b04",
    ("S9", "Window gain and loss"): "dee0418b2abb4db8",
    ("S9", "Doppler, velocity cell and unambiguous speed"): "2a815c1609eb1b6c",
    ("S9", "Triangle pairing"): "90d0682ca9615fe5",
    ("S9", "CA-CFAR"): "54fca734a1b7c545",
    ("S9", "Displacement from the phase"): "f1519a936eba6094",
    ("S9", "Oscillation lines"): "021b080469c115d5",
    ("S9", "Spectrogram cell and quasi-stationarity"): "7d56cb6dda4e5c31",
    ("S9", "SFCW range profile"): "07943be4eb21cf9e",
}
DERIVATION_PINS = {
    ("S7", "Steady-state tone through a real linear filter"): "c56d2c50a03ea692",
    ("S7", "Low-pass to high-pass transformation"): "13b157235a1dcce5",
    ("S7", "Group delay at DC of a Butterworth filter"): "70529991264a85cf",
    ("S7", "First-order step response and settling time"): "7f1c08cee29ab661",
    ("S7", "White-noise bandwidth of the first-order and Butterworth low-pass"): "5eb66c83a5d4f9f0",
    ("S7", "Aliasing: why a digital filter cannot undo it"): "eefde60b7792f5c4",
    ("S7", "Chebyshev I ripple parameter and the meaning of the corner"): "f4389d29721c8b4f",
    ("S8", "Quantization noise power Delta squared over twelve"): "1a9b426945389cfc",
    ("S8", "SQNR of a full-scale sine"): "34900f913a8c53c5",
    ("S8", "LSB, codes and the synthetic 10-bit examples"): "55807a4f1d7080cb",
    ("S8", "Jitter-limited SNR"): "066f54f22566ae17",
    ("S8", "Aperture average of a tone"): "9e57fd5bd898c4c3",
    ("S8", "ENOB from the SINAD of a sine"): "a66015756d70f850",
    ("S8", "When the uniform-error model fails"): "6cda294302147e5c",
    ("S8", "A zero-mean beat into a unipolar converter"): "4952e250c8164267",
    ("S9", "Beat frequency, range and the range cell"): "0f4ac77c7004311d",
    ("S9", "Why zero padding does not improve resolution"): "79370370c3d86e79",
    ("S9", "Slow-time phase, Doppler cell and unambiguous speed"): "751b9bb388359fc3",
    ("S9", "Range-Doppler coupling of a sawtooth"): "ed9cc4babe263916",
    ("S9", "Triangle: separating range and Doppler"): "be8ae5244078bacb",
    ("S9", "CA-CFAR threshold factor"): "5928ae4ea2499edb",
    ("S9", "Displacement from the phase and the unwrap condition"): "32a30849fbb98321",
    ("S9", "Sidebands of an oscillating target"): "db1ea4b1d5e9037b",
    ("S9", "Time-frequency trade-off of the spectrogram"): "8f452823d1ea8ab8",
    ("S9", "SFCW range profile"): "7123d0089159edc7",
    ("S9", "Window coherent gain and noise bandwidth"): "28559c95f32276fe",
}


def _h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def test_every_displayed_equation_and_derivation_is_pinned():
    eq = {(sid, e.label) for sid, sc in T.SCOPE_TEXTS.items() for e in sc.equations}
    de = {(sid, d.title) for sid, sc in T.SCOPE_TEXTS.items() for d in sc.derivations}
    assert eq == set(EQUATION_PINS) and de == set(DERIVATION_PINS)
    assert len(eq) == 34 and len(de) == 26


@pytest.mark.parametrize("sid", ["S7", "S8", "S9"])
def test_equation_latex_and_derivation_bodies_are_unchanged_since_they_were_checked(sid):
    sc = T.SCOPE_TEXTS[sid]
    for e in sc.equations:
        assert _h(e.latex) == EQUATION_PINS[(sid, e.label)], f"the LaTeX of the equation {e.label!r} changed: re-check it against test_lab_text_c_equations.py"
    for d in sc.derivations:
        assert _h(d.body) == DERIVATION_PINS[(sid, d.title)], f"the derivation {d.title!r} changed: re-check it against test_lab_text_c_equations.py"