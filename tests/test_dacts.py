"""Unit tests for DACTS components. These run without the dataset."""
import numpy as np
import pandas as pd
import pytest

from dacts import (DACTS, DialectIdentifier, LexicalTransferTable,
                   FuzzyMemoryRetriever, NgramLM, normalize, CULTURAL_MARKERS)


@pytest.fixture
def toy():
    """Tiny synthetic DA/MSA corpus with a consistent dialectal substitution."""
    rows = []
    for _ in range(40):
        rows += [
            dict(dialect="egy", src="عايز اروح البيت",  tgt="اريد الذهاب البيت"),
            dict(dialect="egy", src="عايز اكل",         tgt="اريد الطعام"),
            dict(dialect="glf", src="ابغي اروح البيت",  tgt="اريد الذهاب البيت"),
            dict(dialect="glf", src="ابغي اكل",         tgt="اريد الطعام"),
        ]
    return pd.DataFrame(rows)


class TestNormalisation:
    def test_strips_diacritics_and_tatweel(self):
        assert normalize("مُحَمَّـــد") == "محمد"

    def test_unifies_alef_variants(self):
        assert normalize("أحمد") == normalize("احمد") == "احمد"

    def test_removes_urls_and_mentions(self):
        assert "http" not in normalize("مرحبا https://x.co @user")
        assert "@" not in normalize("مرحبا @user")

    def test_collapses_repeats(self):
        assert normalize("جمييييل") == "جمييل"

    def test_handles_non_string(self):
        assert normalize(None) == "" and normalize(3.5) == ""


class TestDialectIdentifier:
    def test_learns_separable_dialects(self, toy):
        did = DialectIdentifier(["egy", "glf"]).fit(toy.src.tolist(), toy.dialect.tolist())
        assert did.predict(["عايز اروح البيت"])[0] == "egy"
        assert did.predict(["ابغي اروح البيت"])[0] == "glf"

    def test_proba_is_normalised(self, toy):
        did = DialectIdentifier(["egy", "glf"]).fit(toy.src.tolist(), toy.dialect.tolist())
        p = did.predict_proba(["عايز اكل"])
        assert p.shape[1] == 2 and np.isclose(p.sum(), 1.0)


class TestDialectalityGate:
    def test_scores_are_bounded(self, toy):
        lex = LexicalTransferTable().fit(toy)
        assert all(0.0 <= v <= 1.0 for v in lex.dialectality.values())

    def test_msa_only_token_has_low_dialectality(self, toy):
        lex = LexicalTransferTable().fit(toy)
        # 'اريد' appears only on the MSA side
        assert lex.dialectality["اريد"] < 0.5

    def test_da_only_token_has_high_dialectality(self, toy):
        lex = LexicalTransferTable().fit(toy)
        assert lex.dialectality["عايز"] > 0.5

    def test_gate_reduces_substitutions(self, toy):
        gated = LexicalTransferTable(gate=True).fit(toy)
        ungated = LexicalTransferTable(gate=False).fit(toy)
        s = "عايز اروح البيت"
        assert gated.translate(s, "egy")[1] <= ungated.translate(s, "egy")[1]

    def test_learns_expected_substitution(self, toy):
        lex = LexicalTransferTable(min_prob=0.1, min_tgt_count=1).fit(toy)
        out, _ = lex.translate("عايز اكل", "egy")
        assert "اريد" in out


class TestCulturalPreservation:
    def test_markers_are_never_rewritten(self, toy):
        lex = LexicalTransferTable(min_prob=0.0, dia_thr=0.0, min_tgt_count=1).fit(toy)
        marker = next(iter(CULTURAL_MARKERS))
        out, _ = lex.translate(f"عايز {marker}", "egy")
        assert marker in out.split()

    def test_lexicon_non_empty(self):
        assert len(CULTURAL_MARKERS) >= 20


class TestLanguageModel:
    def test_probabilities_are_valid(self, toy):
        lm = NgramLM().fit(toy.tgt.tolist())
        assert lm.logp("اريد الطعام") < 0
        assert 0.0 < lm._p1("اريد") <= 1.0

    def test_seen_text_scores_above_gibberish(self, toy):
        lm = NgramLM().fit(toy.tgt.tolist())
        assert lm.score_norm("اريد الطعام") > lm.score_norm("زقز زقز زقز")


class TestRetriever:
    def test_exact_match_scores_near_one(self, toy):
        mem = FuzzyMemoryRetriever().fit(toy)
        out, sim = mem.query(["عايز اكل"], ["egy"])
        assert sim[0] > 0.9 and out[0] == "اريد الطعام"

    def test_restricts_search_to_dialect(self, toy):
        mem = FuzzyMemoryRetriever().fit(toy)
        assert len(mem.idx_by_d["egy"]) == (toy.dialect == "egy").sum()


class TestEndToEnd:
    def test_pipeline_runs_and_preserves_length(self, toy):
        m = DACTS().fit(toy, ["egy", "glf"])
        m.fit_gate(toy.head(8), lambda h, r: float(h == r))
        out, choice, dia = m.translate(["عايز اكل", "ابغي اروح البيت"], ["egy", "glf"])
        assert len(out) == 2 and all(isinstance(o, str) and o for o in out)
        assert set(choice.tolist()) <= {0, 1, 2}

    def test_infers_dialect_when_not_given(self, toy):
        m = DACTS().fit(toy, ["egy", "glf"])
        m.fit_gate(toy.head(8), lambda h, r: float(h == r))
        out, _, dia = m.translate(["عايز اكل"], None)
        assert dia[0] in ("egy", "glf") and len(out) == 1

    def test_memory_floor_blocks_bad_retrieval(self, toy):
        m = DACTS(sim_floor=0.99).fit(toy, ["egy", "glf"])
        m.fit_gate(toy.head(8), lambda h, r: float(h == r))
        _, choice, _ = m.translate(["نص غريب جدا لا يشبه شيئا"], ["egy"])
        assert choice[0] != 2
