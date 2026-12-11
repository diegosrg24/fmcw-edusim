"""A1a_text - structure and integrity of the pedagogical content of scopes 1-3 (fmcwsim/lab_text_a.py): completeness of the seven items of every plot, unit tables against the
field registry, control effects against the invalidation graph, correspondence names that exist, notebook sections that exist, realisable experiments, references, quotation
guard. SYNTHETIC. No numerical oracle here (see test_lab_text_a_equations / _numbers)."""
import dataclasses
import re

import pytest

from test_lab_text_a_common import L, NB_BUILDERS, NOTES, T, U, expand, make_state, resolve, standard_states

SCOPES = list(T.SCOPE_TEXTS.items())
IDS = [s for s, _ in SCOPES]
REG = L.field_registry()


def _strings(scope):
    return T.all_strings(scope)


def test_the_module_contract_is_consistent():
    assert T.validate_all() == []
    assert tuple(T.SCOPE_TEXTS) == T.SCOPE_IDS == ("scope1_generation", "scope2_tx", "scope3_propagation")
    assert {k: v.block for k, v in T.SCOPE_TEXTS.items()} == dict(T.SCOPE_BLOCKS) == {"scope1_generation": "B1", "scope2_tx": "B2", "scope3_propagation": "B3"}
    assert all(isinstance(s, U.ScopeText) for s in T.SCOPE_TEXTS.values())
    assert T.get_scope_text("scope2_tx") is T.SCOPE_2
    with pytest.raises(L.LabRefusal) as e:
        T.get_scope_text("scope9")
    assert e.value.parameter == "scope_id"


@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_every_plot_has_the_seven_non_empty_items(sid, scope):
    assert len(scope.plots) == 3                                           # three primary plots per scope (the task); no residual / convergence plots in the teaching interface
    assert tuple(p.plot_id for p in scope.plots) == T.PLOT_IDS[sid]
    assert U.check_scope_text(scope) == []
    for p in scope.plots:
        assert U.check_plot_text(p) == []
        for attr, label in U.PLOT_ITEMS:
            body = " ".join(U._text_items(getattr(p, attr)))
            assert len(body) >= 60, f"{p.plot_id}: item '{label}' is a stub ({body!r})"
        assert p.title and p.plot_id.startswith(("b1.", "b2.", "b3."))
        # item 2 names axes AND units; item 7 contains both a valid and an unsupported statement
        axes = " ".join(U._text_items(p.axes_units)).lower()
        assert "x:" in axes and "y:" in axes
        concl = " ".join(U._text_items(p.conclusions))
        assert "Valid:" in concl and "Unsupported:" in concl, p.plot_id


def test_plot_lookup_helpers():
    for sid, ids in T.PLOT_IDS.items():
        for pid in ids:
            assert T.scope_text_of_plot(pid).scope_id == sid
            assert T.plot_text(pid).plot_id == pid
    with pytest.raises(L.LabRefusal) as e:
        T.plot_text("b4.nothing")
    assert e.value.parameter == "plot_id"


@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_scope_text_is_complete(sid, scope):
    assert " ".join(U._text_items(scope.objective)).strip() and " ".join(U._text_items(scope.question)).strip()
    assert len(scope.equations) >= 15
    assert len(scope.derivations) == 5                                       # every derivation is checked numerically in test_lab_text_a_equations
    assert len(scope.units) >= 15 and len(scope.assumptions) >= 6 and len(scope.correspondence) >= 6
    assert len(scope.interpretation) >= 8 and len(scope.limitations) >= 6 and len(scope.references) >= 5
    assert len(scope.validity) == len(T.CONDITIONS[sid])
    for c, s in zip(T.CONDITIONS[sid], scope.validity):                      # the validity strings are generated from the predicates: they cannot drift apart
        assert c.name in s and f"[{c.kind}]" in s and c.latex in s
    for d in scope.derivations:
        assert d.title and "Step 1." in d.body and "Step 4." in d.body
    assert T.equations_of(sid) == tuple(scope.equations)


@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_references_are_paraphrases_with_pages_and_a_source(sid, scope):
    for r in scope.references:
        assert r.authors.strip() and r.title.strip() and r.source.strip()
        assert re.search(r"\d", r.pages), r
        assert 40 <= len(r.paraphrase) <= U.MAX_PARAPHRASE, (r.title, len(r.paraphrase))
        assert not T.long_quotations(r.paraphrase)
    authors = {r.authors for r in scope.references}
    assert "M. A. Richards" in authors                                        # Richards is the verified source of all three scopes (docs/THEORY_SOURCES.md)


def test_the_quotation_guard_detects_what_it_must():
    fifteen = " ".join(f"w{i}" for i in range(15))
    sixteen = " ".join(f"w{i}" for i in range(16))
    assert T.long_quotations(f'He wrote "{fifteen}" once') == []
    assert T.long_quotations(f'He wrote "{sixteen}" once') == [sixteen]
    assert T.long_quotations("A “" + sixteen + "”.") == [sixteen]
    assert T.long_quotations("no quotation at all, only an apostrophe's") == []


@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_no_quotation_longer_than_fifteen_words_and_text_is_english_ascii(sid, scope):
    for s in _strings(scope):
        assert T.long_quotations(s) == [], s[:60]
        bad = sorted({ch for ch in s if ord(ch) > 127 and ch != "§"})   # the section sign of the notebook references is the only non-ASCII character
        assert not bad, (bad, s[:60])


@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_math_delimiters_are_balanced(sid, scope):
    for s in _strings(scope):
        assert len(re.findall(r"(?<!\\)\$", s)) % 2 == 0, s[:80]
        assert s.count("{") == s.count("}"), s[:80]
    for e in scope.equations:
        assert e.latex.count("{") == e.latex.count("}") and e.latex.count(r"\begin") == e.latex.count(r"\end")
        assert "$" not in e.latex                                              # lab_ui wraps the equation in $$ ... $$
        # lab_ui.scope_section_html inserts the LaTeX of an equation into the HTML of the widget WITHOUT escaping it: a '<' would open an HTML tag and the formula would not be typeset (found
        # by tests/test_lab_text_a_browser.py with the real MathJax); the equations therefore use \lt and \gt, and an ampersand is never followed by something that looks like an entity
        assert "<" not in e.latex and ">" not in e.latex, e.key
        assert not re.search(r"&[A-Za-z#]", e.latex), e.key
    for u in scope.units:
        assert "$" not in u.symbol                                             # lab_ui wraps the symbol in $ ... $


# ---------------------------------------------------------------------------------------------------------- correspondence with the notebooks and fmcwsim
@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_every_named_fmcwsim_function_exists(sid, scope):
    n = 0
    for c in scope.correspondence:
        for name in c.functions:
            assert resolve(name) is not None, name
            n += 1
    for d in T.DERIVED[sid]:
        resolve(d.source)
        n += 1
    assert n >= 25


@pytest.mark.parametrize("sid,scope", SCOPES, ids=IDS)
def test_notebook_sections_exist_and_the_question_numbers_match(sid, scope):
    checked = 0
    for c in scope.correspondence:
        if c.notebook in NOTES:
            assert NOTES[c.notebook].is_file(), c.notebook
            continue
        if c.notebook == "NB-LAB engine facade":
            continue
        text = NB_BUILDERS[c.notebook].read_text(encoding="utf-8")
        for sec, q in re.findall(r"§(\d+[a-z]?)(?: \(Q(\d+)\))?", c.section):
            m = re.search(rf"^## {sec}\. (.*)$", text, re.M)
            assert m, f"{c.notebook}: no heading '## {sec}.'"
            if q:
                assert f"Q{q}" in m.group(1), (c.notebook, sec, q, m.group(1))
            checked += 1
    assert checked >= 5


def test_the_unit_tables_agree_with_the_field_registry():
    for sid, mapping in T.SYMBOL_FIELDS.items():
        rows = {u.symbol: u for u in T.SCOPE_TEXTS[sid].units}
        for sym, path in mapping.items():
            assert sym in rows, (sid, sym)
            info = REG[expand(path)]
            assert rows[sym].unit == info.unit, (sid, sym, rows[sym].unit, info.unit)
        # every unit row that names a derived quantity says so, so that nobody reads it as a control
        for sym, u in rows.items():
            if sym not in mapping:
                assert u.unit.strip()
    assert all(len(set(m)) == len(m) for m in T.SYMBOL_FIELDS.values())


def test_every_condition_reads_existing_fields_and_variables():
    for sid, conds in T.CONDITIONS.items():
        keys = [c.key for c in conds]
        assert len(set(keys)) == len(keys)
        for c in conds:
            assert c.kind in T.CONDITION_KINDS and c.meaning and c.if_violated and c.latex
            for p in c.fields:
                assert expand(p) in REG, (sid, c.key, p)
    # every variable a condition reads exists for at least one standard state of the scope (a typo cannot hide)
    for sid, conds in T.CONDITIONS.items():
        seen = set()
        for st in standard_states().values():
            vals, _ = T.scope_variables(st, sid)
            seen |= set(vals)
        for c in conds:
            for v in c.variables:
                assert v in seen, (sid, c.key, v)


def test_every_derived_quantity_has_a_variable():
    for sid, specs in T.DERIVED.items():
        keys = [d.key for d in specs]
        assert len(set(keys)) == len(keys)
        seen = set()
        for st in standard_states().values():
            vals, _ = T.scope_variables(st, sid)
            seen |= set(vals)
        for d in specs:
            assert d.variable in seen, (sid, d.key, d.variable)
            assert d.unit and d.name and d.latex
        assert set(T.derived_values(sid, L.default_state())) == set(keys)


# ---------------------------------------------------------------------------------------------------------- control effects against the invalidation graph
def _scope_fields(sid):
    prefix = T.SCOPE_FIELD_PREFIXES[sid]
    return sorted(p for p in REG if p.startswith(prefix) and not p.startswith("targets["))


@pytest.mark.parametrize("sid", IDS)
def test_every_control_of_the_scope_has_a_documented_effect(sid):
    documented = {e.path for e in T.CONTROL_EFFECTS[sid]}
    missing = [p for p in _scope_fields(sid) if p not in documented]
    if sid == "scope1_generation":
        missing = [p for p in missing]                                           # all generator fields incl. the five view fields
    assert missing == [], f"undocumented controls of {sid}: {missing}"
    assert len({e.path for e in T.CONTROL_EFFECTS[sid]}) == len(T.CONTROL_EFFECTS[sid])


def test_scope_3_documents_every_target_field_that_reaches_the_propagation():
    documented = {e.path for e in T.CONTROL_EFFECTS["scope3_propagation"] if e.path.startswith("targets[*].")}
    reaching = {p for p, i in REG.items() if p.startswith("targets[t1].") and "B3" in i.invalidates_integrated}
    assert {expand(p) for p in documented} == reaching
    angle = {e.path for e in T.CONTROL_EFFECTS["scope2_tx"] if e.path.startswith("targets[*].")}
    assert angle == {"targets[*].azimuth_deg", "targets[*].elevation_deg"}


@pytest.mark.parametrize("sid", IDS)
def test_the_blocks_each_effect_says_it_invalidates_are_the_graphs(sid):
    for e in T.CONTROL_EFFECTS[sid]:
        info = REG[expand(e.path)]
        assert tuple(e.affects) == tuple(info.invalidates_integrated), (e.path, e.affects, info.invalidates_integrated)
        assert e.here.strip() and e.downstream.strip()
        # C2a: the transmit polarization of the 'states' model lives in the rx block (C1: a `when` reads its own block only), shared by scope 2 like tx.a_in_v is shared by scope 1
        shared = ("tx.a_in_v", "rx.polarization_model", "rx.pol_tx_state", "rx.pol_tx_angle_deg")
        assert info.block == T.SCOPE_BLOCKS[sid] or e.path.startswith("targets[") or e.path in shared, e.path
        # the scope's own block is among the invalidated blocks (a control of another block is documented only where the scope uses it)
        if not e.path.startswith("targets[*]") and e.path not in shared:
            assert T.SCOPE_BLOCKS[sid] in e.affects


def test_the_conservative_invalidations_are_the_ones_flagged_numerically_unchanged():
    flagged = {e.path for sid in IDS for e in T.CONTROL_EFFECTS[sid] if not e.numerically_downstream}
    assert flagged == {"generator.k_v_hz_per_v", "generator.v0_v"}            # verified with the engine in test_lab_text_a_numbers


# ---------------------------------------------------------------------------------------------------------- experiments
def _apply(exp):
    return L.set_fields(L.default_state(exp.base), dict(exp.set))


@pytest.mark.parametrize("sid", IDS)
def test_every_experiment_is_realisable_and_its_block_is_runnable_or_refused_by_name(sid):
    exps = T.EXPERIMENTS[sid]
    assert len(exps) >= 4
    assert len({e.key for e in exps}) == len(exps)
    block = T.SCOPE_BLOCKS[sid]
    for e in exps:
        st = _apply(e)
        rep = L.validate(st)
        assert e.title and e.observe and e.expected
        if e.expect_refused:
            assert rep.blocks[block].status == "REFUSED", e.key
            params = {f.parameter for f in rep.findings if f.block == block and f.status == "REFUSED"}
            assert e.expect_refused in params, (e.key, params)
            assert not rep.blocks[block].runnable
        else:
            assert rep.blocks[block].runnable, (e.key, rep.blocks[block])
            assert rep.blocks[block].status != "REFUSED"
        for path, _ in e.set:
            assert expand(path) in REG or path.startswith("targets["), path


def test_experiments_use_only_controls_that_exist_and_each_scope_has_a_refusal_or_a_baseline():
    assert any(e.expect_refused for e in T.EXPERIMENTS["scope3_propagation"])
    assert {e.expect_refused for e in T.EXPERIMENTS["scope3_propagation"] if e.expect_refused} == {"delay_model", "clutter"}


# ---------------------------------------------------------------------------------------------------------- predicates evaluate
def test_the_validity_predicates_evaluate_on_every_standard_state_without_surprises():
    for name, st in standard_states().items():
        for sid in T.SCOPE_IDS:
            res = T.evaluate_validity(sid, st)
            assert [r.key for r in res] == [c.key for c in T.CONDITIONS[sid]]
            for r in res:
                assert r.status in T.STATUSES, (name, sid, r)
                assert r.status != "NOT_EVALUATED", (name, sid, r)             # all engine objects of the standard states build
                assert r.text.startswith(r.name)
                if r.status == "NOT_SATISFIED":
                    assert r.reason


def test_a_refused_engine_object_gives_not_evaluated_with_the_engine_reason_never_a_silent_pass():
    st = make_state(("tx.pattern", "rectangular_aperture"), ("tx.pattern_width_m", 0.1))     # below one wavelength: antenna_pattern refuses
    vals, errs = T.scope_variables(st, "scope2_tx")
    assert "tx_pattern" in errs and "wavelength" in errs["tx_pattern"] and "aperture_min_over_lam" not in vals or "tx_pattern" in errs
    res = {r.key: r for r in T.evaluate_validity("scope2_tx", st)}
    # the aperture ratio itself is computable (0.1 / 0.1396 < 1): the condition is NOT satisfied and says so; the refusal is reported by the dependent ones
    assert res["pattern_aperture"].status == "NOT_SATISFIED" and res["pattern_aperture"].kind == "HARD"
    assert res["far_field"].status in ("NOT_EVALUATED", "NOT_APPLICABLE", "SATISFIED", "NOT_SATISFIED")
    assert res["directivity_consistent"].status == "NOT_EVALUATED" and "tx_pattern" in res["directivity_consistent"].reason


def test_unknown_scope_and_unsafe_expressions_are_refused():
    with pytest.raises(L.LabRefusal):
        T.scope_variables(L.default_state(), "scope7")
    with pytest.raises(L.LabRefusal):
        T.evaluate_expression("__import__('os')", {})
    with pytest.raises(L.LabRefusal):
        T.evaluate_expression("().__class__", {})
    assert T.evaluate_expression("np.sqrt(x) + pi", {"x": 4.0}) == pytest.approx(2.0 + 3.141592653589793)
    eq_def = next(e for e in T.SCOPE_1.equations if e.status == "DEFINITION")
    with pytest.raises(L.LabRefusal):
        T.evaluate_equation(eq_def, {})
    eq = next(e for e in T.SCOPE_1.equations if e.key == "wavelength")
    with pytest.raises(L.LabRefusal) as e:
        T.evaluate_equation(eq, {"c": 3.0e8})
    assert "'f'" in str(e.value) or "['f']" in str(e.value)


# ---------------------------------------------------------------------------------------------------------- prose symbols as inline math
def test_math_prose_converts_the_listed_symbols_and_merges_neighbours():
    mp = T.math_prose
    assert mp("the slope S = B/T_c") == "the slope $S=B/T_c$"
    assert mp("echo phase is -4 pi R / lambda") == r"echo phase is $-4\pi\,R/\lambda$"
    assert mp("f_echo - f_TX = -S tau + f_D") == r"$f_{echo}-f_{TX}=-S\tau+f_D$"
    assert mp("sigma = |Gamma|^2 sigma_ref") == r"$\sigma=|\Gamma|^2\,\sigma_{ref}$"
    assert mp("c/(2 N df) and Delta f") == r"$c/(2N\Delta f)$ and $\Delta f$"
    assert mp("falls as R^-4") == "falls as $R^{-4}$"
    assert mp("2R/c, -2v/lambda and v/c") == r"$2R/c$, $-2v/\lambda$ and $v/c$"
    assert mp("K_v and V_0") == "$K_v$ and $V_0$"


def test_math_prose_is_idempotent_leaves_math_and_code_names_alone():
    samples = ["the slope S = B/T_c", "P = A^2/(2 R_load)", "G_t = eta D", r"already $f_0+K_v\,v$ math and tau", "settle_s, delay_model, phase_model, max_range_m, wave_spectrum.signal_spectrum",
               "A rigid shift of the whole spectrum", "isn't a standalone t", "the 2 pi f_m x_r term", "Doppler -2v/lambda", "$$display$$ with f_0 stays"]
    for s in samples:
        once = T.math_prose(s)
        assert T.math_prose(once) == once, s
    assert T.math_prose(r"already $f_0+K_v\,v$ math and tau") == r"already $f_0+K_v\,v$ math and $\tau$"
    for ident in ("settle_s", "delay_model", "phase_model", "max_range_m", "wave_spectrum.signal_spectrum"):
        assert ident in T.math_prose(f"the parameter {ident} is named")
    assert T.math_prose("the names R_min_scene and f_s_hz and T_c_extra") == "the names R_min_scene and f_s_hz and T_c_extra"     # a symbol that is the head of a longer identifier is code, not math
    assert T.math_prose("A rigid shift") == "A rigid shift" and T.math_prose("isn't a standalone t") == "isn't a standalone t"
    assert T.math_prose("$$display$$ with f_0 stays") == "$$display$$ with f_0 stays"


def test_the_rendered_prose_of_the_scopes_uses_inline_math_but_the_plain_data_do_not():
    for sid, scope in SCOPES:
        prose = [*U._text_items(scope.objective), *U._text_items(scope.question), *scope.assumptions, *scope.interpretation, *scope.limitations, *scope.validity,
                 *(e.note for e in scope.equations), *(u.meaning for u in scope.units), *(d.body for d in scope.derivations)]
        for p in scope.plots:
            for attr, _ in U.PLOT_ITEMS:
                prose.extend(U._text_items(getattr(p, attr)))
        rendered = " ".join(prose)
        assert rendered.count("$") > 200                                              # the symbols of the prose are typeset
        for bad in ("f_0 ", " T_c ", " K_v ", "S tau", "2 pi ", "lambda", " tau "):    # no bare symbol name survives in the rendered text (the LaTeX forms replaced them)
            assert bad not in re.sub(r"\$[^$]*\$", "", rendered), (sid, bad)
        for e in T.CONTROL_EFFECTS[sid]:
            assert "$" not in e.here + e.downstream + e.unchanged                      # the tooltip texts stay plain
    assert "$" not in " ".join(e.expected for sid in IDS for e in T.EXPERIMENTS[sid])


# ---------------------------------------------------------------------------------------------------------- helpers for the view modules
def test_control_effect_lookup_resolves_target_ids_and_refuses_unknown_controls():
    assert T.control_effect("generator.f0_hz").path == "generator.f0_hz"
    assert T.control_effect("targets[t7].range_m").path == "targets[*].range_m"
    assert T.control_effect("targets[abc].azimuth_deg").path == "targets[*].azimuth_deg"
    with pytest.raises(L.LabRefusal) as e:
        T.control_effect("adc.n_bits")
    assert e.value.parameter == "path"
    # every field documented anywhere resolves, and the effect text is what a tooltip needs
    for sid in IDS:
        for eff in T.CONTROL_EFFECTS[sid]:
            assert T.control_effect(eff.path.replace("[*]", "[t1]")).path == eff.path


def test_experiment_state_applies_the_edits_and_names_unknown_experiments():
    st = T.experiment_state("scope2_tx", "efficiency_half")
    assert st.tx.antenna_efficiency == 0.4 and st.scale == "lab_class_example"
    sc = T.experiment_state("scope3_propagation", "scaled_speed")
    assert sc.scale == "scaled_educational" and sc.propagation.c_mps == 1000.0
    with pytest.raises(L.LabRefusal) as e:
        T.experiment_state("scope1_generation", "nope")
    assert e.value.parameter == "experiment"
    with pytest.raises(L.LabRefusal):
        T.experiment_state("scope9", "x")


def test_validity_html_uses_the_project_vocabulary_and_never_promotes_a_policy_threshold():
    chips = {}
    for st in standard_states().values():
        for sid in T.SCOPE_IDS:
            for r in T.evaluate_validity(sid, st):
                chips.setdefault((r.status, r.kind), set()).add(T.condition_chip_status(r))
    assert chips[("SATISFIED", "HARD")] == {"SUPPORTED"} and chips[("SATISFIED", "MODEL")] == {"MODEL"} and chips[("SATISFIED", "ADVISORY")] == {"DERIVED_CONDITIONAL"}
    assert chips[("NOT_SATISFIED", "ADVISORY")] == {"NOT_EVALUATED"}
    assert {c for (s, k), v in chips.items() if s == "NOT_APPLICABLE" for c in v} == {"INFO"}
    assert not any(c == "SUPPORTED" for (s, k), v in chips.items() if k in ("MODEL", "ADVISORY") for c in v)         # a policy threshold or a model condition is never SUPPORTED
    refused = T.evaluate_validity("scope3_propagation", L.set_fields(L.default_state(), {"propagation.delay_model": "first_order"}))
    assert T.condition_chip_status(refused[0]) == "REFUSED"
    h = T.validity_html(refused)
    assert h.startswith("<table") and "lab-chip-REFUSED" in h and "Exact retarded-time delay model" in h and "parameter delay_model" in h
    assert T.validity_html(T.evaluate_validity("scope1_generation", L.default_state())).count("<tr>") == len(T.CONDITIONS["scope1_generation"])
    esc = T.validity_html([T.ConditionResult("k", "A <b>&", "HARD", "NOT_SATISFIED", 1.5, "m", "t", "x < y")])
    assert "&lt;b&gt;" in esc and "<b>" not in esc and "x &lt; y" in esc and "1.5 m" in esc


# ---------------------------------------------------------------------------------------------------------- the widgets of lab_ui render the data
def test_scope_header_and_plot_explanations_render_with_ipywidgets():
    ws = pytest.importorskip("ipywidgets")
    for sid, scope in SCOPES:
        head = U.scope_header(scope)
        acc = U.find_tagged(head, f"scope:{sid}:sections")
        assert isinstance(acc, ws.Accordion) and acc.selected_index is None
        titles = [acc.get_title(i) for i in range(len(acc.children))]
        assert titles[0] == "Equations" and sum(t.startswith("Derivation: ") for t in titles) == 5
        for sec in ("Units and parameters", "Physical assumptions", "Validity conditions", "Limitations", "References (paraphrase, source, pages)"):
            assert sec in titles
        top = U.find_tagged(head, f"scope:{sid}:top")
        assert scope.title.split(" - ")[0] in top.value
        for p in scope.plots:
            w = U.plot_explanation(p)
            assert isinstance(w, ws.Accordion) and U.find_tagged(w, f"plot-text:{p.plot_id}") is w
            html = w.children[0].value
            heads = re.findall(r"<h4[^>]*>([^<]+)</h4>", html)
            assert heads == [lab for _, lab in U.PLOT_ITEMS]
        html = U.scope_section_html(scope)
        assert html["Equations"].count("$$") == 2 * len(scope.equations)
        for e in scope.equations:
            assert f"$${e.latex}$$" in html["Equations"]


def test_lab_ui_text_checks_catch_a_damaged_copy_of_the_real_text():
    sc = T.SCOPE_2
    broken = dataclasses.replace(sc, plots=(dataclasses.replace(sc.plots[0], artifacts=""),) + sc.plots[1:])
    assert any("Numerical or physical artifacts" in p for p in U.check_scope_text(broken))
    broken = dataclasses.replace(sc, references=(dataclasses.replace(sc.references[0], pages=" "),))
    assert any("page numbers" in p for p in U.check_scope_text(broken))
    broken = dataclasses.replace(sc, references=(dataclasses.replace(sc.references[0], paraphrase="x" * (U.MAX_PARAPHRASE + 1)),))
    assert any("paraphrase" in p for p in U.check_scope_text(broken))
