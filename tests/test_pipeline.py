"""
Offline regression tests. No model downloads, no network.

These lock in the defects that were fixed, so they cannot silently return:

  * similarity must be `1 - cosine_distance`, never `1 / (1 + distance)`
  * quality bands must all be reachable
  * chunking must never merge across source pages
  * the inference input string must match the training template exactly
  * empty retrieval must set model_ran=False rather than fake a prediction

    python -m pytest tests/ -v          (or: python tests/test_pipeline.py)
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config                                              # noqa: E402
from build_database import chunk_records, to_metadata      # noqa: E402


# ----------------------------------------------------------------- config
def test_threshold_is_a_cosine_similarity():
    assert -1.0 <= config.SIMILARITY_THRESHOLD <= 1.0


def test_quality_bands_are_all_reachable():
    assert config.QUALITY_HIGH > config.QUALITY_MEDIUM > config.SIMILARITY_THRESHOLD


def test_training_contract_is_pinned():
    # Must match work.ipynb: "Claim: " + claim + "\n\nEvidence: " + evidence
    assert config.INPUT_TEMPLATE == "Claim: {claim}\n\nEvidence: {evidence}"
    assert config.MAX_LENGTH == 512
    assert config.EXPECTED_LABELS == [
        "supported", "contradicted", "insufficient_evidence"
    ]


# ------------------------------------------------------------- similarity
def test_distance_to_similarity_is_linear_cosine():
    from retriever import FactRetriever
    f = FactRetriever.distance_to_similarity
    assert abs(f(0.0) - 1.0) < 1e-9      # identical
    assert abs(f(1.0) - 0.0) < 1e-9      # orthogonal -> 0, NOT 0.5
    assert abs(f(2.0) + 1.0) < 1e-9      # opposite
    assert abs(f(0.5) - 0.5) < 1e-9


def test_unrelated_document_does_not_look_half_relevant():
    """Regression guard for the 1/(1+d) bug."""
    from retriever import FactRetriever
    assert FactRetriever.distance_to_similarity(1.0) < 0.01


# --------------------------------------------------------------- chunking
def _rec(text, url, stype="primary", topic=""):
    return {"text": text, "source_url": url, "organization": "X",
            "source_type": stype, "topic": topic,
            "editorial_label": "", "editorial_note": ""}


def test_chunking_never_merges_across_sources():
    records = [_rec(f"a{i}.", "urlA") for i in range(4)] + \
              [_rec(f"b{i}.", "urlB") for i in range(4)]
    chunks = chunk_records(records, 3, 1)
    for c in chunks:
        letters = {t[0] for t in c["text"].split() if t}
        assert len(letters) == 1, f"chunk mixed sources: {c['text']}"


def test_chunking_preserves_all_text():
    records = [_rec(f"s{i}.", "u") for i in range(9)]
    chunks = chunk_records(records, 3, 1)
    joined = " ".join(c["text"] for c in chunks)
    for i in range(9):
        assert f"s{i}." in joined


def test_chunking_disabled_is_identity():
    records = [_rec(f"s{i}.", "u") for i in range(5)]
    chunks = chunk_records(records, 1, 0)
    assert len(chunks) == 5
    assert all(c["chunk_size"] == 1 for c in chunks)


def test_metadata_has_no_none_values():
    """Chroma rejects None metadata values."""
    meta = to_metadata({"text": "t"})
    assert all(v is not None for v in meta.values())
    assert isinstance(meta["chunk_size"], int)


# ----------------------------------------------------------------- corpus
def _corpus_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_corpus_files_are_wellformed():
    required = {"text", "source_url", "organization", "source_type"}
    for path in config.CORPUS_PATHS:
        rows = _corpus_rows(path)
        assert len(rows) > 0, f"{path} is empty"
        for r in rows:
            assert required <= set(r), f"missing keys in {r}"
            assert r["text"].strip()
            assert r["source_type"] in {"primary", "curated"}


def test_every_primary_chunk_is_cited():
    for path in config.CORPUS_PATHS:
        for r in _corpus_rows(path):
            if r["source_type"] == "primary":
                assert r["source_url"].startswith("http"), \
                    f"primary record without citation: {r['text'][:60]}"


def test_inference_input_matches_training_formula_exactly():
    """
    work.ipynb builds training text as:
        "Claim: " + claim + "\n\nEvidence: " + evidence
    Inference must produce the identical string. A single-newline variant
    (the earlier bug) puts every prediction off the training distribution
    with no visible symptom.
    """
    import config as cfg
    from predictor import BioBERTPredictor

    claim = "Turmeric cures cancer"
    evidence = "There is no conclusive clinical evidence for that."

    training_side = "Claim: " + claim + "\n\nEvidence: " + evidence
    inference_side = BioBERTPredictor.build_input(claim, [evidence])
    assert inference_side == training_side, (
        f"\n  training : {training_side!r}\n  inference: {inference_side!r}"
    )
    assert cfg.MAX_LENGTH == 512


def test_multiple_evidence_passages_are_space_joined():
    from predictor import BioBERTPredictor
    out = BioBERTPredictor.build_input("C", ["  one. ", "two. ", " three."])
    assert out == "Claim: C\n\nEvidence: one. two. three."


# --------------------------------------------- full-text case handling
def test_fts_case_variants_cover_real_corpus_casing():
    """
    Chroma's `$contains` is case-SENSITIVE. Lowercasing query terms silently
    lost every uppercase match — "HPV" occurs 12 times in this corpus and
    never in lowercase.
    """
    from retriever import _case_variants
    assert "HPV" in _case_variants("hpv")
    assert "Curcumin" in _case_variants("curcumin")
    assert "curcumin" in _case_variants("curcumin")


def test_acronyms_survive_term_extraction():
    """HPV is 3 characters; a minimum length of 4 dropped it entirely."""
    import config as cfg
    assert cfg.HYBRID_MIN_TERM_LEN <= 3


def test_every_corpus_term_is_reachable_by_some_case_variant():
    """Each probe term must be found in the real corpus by some variant."""
    import json
    from retriever import _case_variants
    docs = [json.loads(l)["text"]
            for l in open(config.CORPUS_PATH, encoding="utf-8") if l.strip()]
    for term in ["hpv", "curcumin", "turmeric", "laetrile", "chemotherapy"]:
        hits = sum(1 for d in docs
                   if any(v in d for v in _case_variants(term)))
        expected = sum(1 for d in docs if term in d.lower())
        assert hits == expected, (
            f"{term}: case variants found {hits}, case-insensitive truth is {expected}"
        )


def test_stopwords_do_not_swallow_medical_terms():
    from retriever import _STOPWORDS
    for term in ["hpv", "cancer", "cure", "cures", "risk", "diet", "gene"]:
        assert term not in _STOPWORDS


# ------------------------------------------------------- evidence gating
class _FakeEvidence:
    def __init__(self, sim):
        self.similarity = sim
        self.text = "x"
        self.source_url = ""
        self.organization = ""
        self.source_type = "curated"
        self.editorial_label = ""
        self.retrieved_by = ["dense"]

    @property
    def is_cited(self):
        return False

    @property
    def citation(self):
        return "Curated - uncited"


def test_quality_bands_map_correctly():
    from retriever import FactRetriever
    band = FactRetriever.quality_band
    assert band([]) == "NONE"
    assert band([_FakeEvidence(config.QUALITY_HIGH + 0.05)]) == "HIGH"
    assert band([_FakeEvidence(config.QUALITY_MEDIUM + 0.01)]) == "MEDIUM"
    assert band([_FakeEvidence(config.SIMILARITY_THRESHOLD + 0.001)]) == "LOW"


def test_low_band_is_reachable():
    """The old code made LOW unreachable; prove it is not."""
    from retriever import FactRetriever
    midpoint = (config.SIMILARITY_THRESHOLD + config.QUALITY_MEDIUM) / 2
    assert FactRetriever.quality_band([_FakeEvidence(midpoint)]) == "LOW"


def test_calibration_temperature_is_positive():
    assert config.CALIBRATION_TEMPERATURE > 0


def test_temperature_never_changes_the_verdict():
    import torch
    from predictor import calibrated_softmax

    torch.manual_seed(0)
    logits = torch.randn(500, 3) * 8
    raw = calibrated_softmax(logits, 1.0)
    for t in (0.5, config.CALIBRATION_TEMPERATURE, 3.0):
        cal = calibrated_softmax(logits, t)
        assert torch.equal(raw.argmax(1), cal.argmax(1))
        assert torch.allclose(cal.sum(1), torch.ones(500))
    assert torch.allclose(raw, torch.softmax(logits, dim=1))


def test_temperature_above_one_lowers_confidence():
    import torch
    from predictor import calibrated_softmax

    logits = torch.tensor([[6.0, 1.0, 0.0]])
    assert calibrated_softmax(logits, 1.5).max() < calibrated_softmax(logits, 1.0).max()


def test_split_input_recovers_claim_and_evidence():
    from predictor import BioBERTPredictor, split_input
    text = BioBERTPredictor.build_input("Garlic cures HIV", ["There is no cure.", "Medicines help."])
    assert split_input(text) == ("Garlic cures HIV", "There is no cure. Medicines help.")


def test_split_input_survives_lime_masking():
    from predictor import split_input
    # LIME (bow=False) replaces removed words, labels included, with UNKWORDZ.
    masked = "UNKWORDZ: Garlic UNKWORDZ HIV\n\nUNKWORDZ: There is no UNKWORDZ."
    assert split_input(masked) == ("Garlic UNKWORDZ HIV", "There is no UNKWORDZ.")


if __name__ == "__main__":
    passed = failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
                passed += 1
            except Exception as exc:                       # noqa: BLE001
                print(f"FAIL  {name}: {exc}")
                failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
