"""C2c (campaign C) -- the teaching text of scopes 7-9 (fmcwsim/lab_text_c.py) states what the C2c controls do: the IF topology (post sections), the scope-8 sliders (the same field as
the numeric entry), the one-click synthetic ADC examples, the I / Q channel inspection, the scope-9 acquisition editors (editors of the record fields) and the five-group separation of
acquisition, observation time, FFT grid, physical resolution and zero padding. The displayed equations and derivations are unchanged (their pins hold). SYNTHETIC."""
import pytest

from fmcwsim import lab_compute_c as K
from fmcwsim import lab_text_c as T
from fmcwsim import lab_ui as U


def text(sid) -> str:
    sc = T.scope_text(sid)
    parts = list(sc.interpretation) + list(sc.limitations) + list(sc.assumptions) + [e.note for e in sc.equations]
    for p in sc.plots:
        for attr, _ in U.PLOT_ITEMS:
            parts.extend(U._text_items(getattr(p, attr)))
    return " ".join(parts)


@pytest.mark.parametrize("sid", ["S7", "S8", "S9"])
def test_the_scope_texts_still_pass_the_lab_ui_contract_and_are_ascii(sid):
    sc = T.scope_text(sid)
    assert U.check_scope_text(sc) == []
    assert text(sid).isascii()


def test_scope_7_explains_the_post_sections_and_their_limit():
    t = text("S7")
    assert "post low-pass sections" in t.lower() and "N + 1" in t and "if_cascade.IFChain.post" in t
    assert "identical" in t.lower() and "not laboratory controls" in t                                    # the engine capability that stays a documented gap
    assert "'topology'" in t                                                                              # the derived row the plot carries (lab_compute_c)


def test_scope_8_explains_sliders_examples_and_the_channel_option():
    t = text("S8")
    assert "ONE field" in t and "slider" in t and "numeric entry" in t.lower()
    assert "one click" in t and "SYNTHETIC educational examples" in t and "WRITES the converter fields" in t
    assert "converter channel" in t.lower() and "I or the Q" in t
    for e in K.adc_examples():                                                                            # the texts quote the data the compute layer holds
        assert f"{e.n_bits} bit" in t and f"{e.v_ref_v:g} V" in t


def test_scope_9_separates_the_five_things_and_names_the_editors():
    t = text("S9")
    assert "Five things not to mix" in t and "never improves resolution" in t
    for word in ("physical acquisition", "observation duration", "bin spacing", "physical resolution", "zero-padding factor"):
        assert word in t, word
    assert "writes record.fs_hz" in t and "writes record.n_samples" in t and "refused by name, never rounded" in t
    assert len(K.ACQUISITION_GROUPS) == 5
