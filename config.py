"""
Central configuration. Every tunable lives here exactly once.

IMPORTANT — the similarity scale
--------------------------------
The Chroma collection is built with `hnsw:space = "cosine"`, so `query()`
returns COSINE DISTANCE in [0, 2]. Cosine similarity is therefore:

    similarity = 1 - distance          # in [-1, 1]

    1.0  identical
    0.0  unrelated (orthogonal)
   -1.0  opposite

Do NOT use `1 / (1 + distance)`. That mapping compresses the whole scale
into [0.333, 1.0], so an entirely unrelated document scores 0.50 and looks
half-relevant to the user. Every threshold below is on the CORRECT scale.
"""

from pathlib import Path

# --- Paths (all relative to this file, so the app runs from any cwd) -------
ROOT = Path(__file__).resolve().parent
CHROMA_DB_DIR = str(ROOT / "chroma_db")
# Hand-built cancer corpus: NCI and WHO sentences plus curated statements on
# alternative cancer therapies.
CORPUS_PATH = str(ROOT / "corpus" / "corpus.jsonl")
# General health: MedlinePlus health-topic summaries (U.S. National Library of
# Medicine, public domain), built by tools/build_medlineplus_corpus.py.
MEDLINEPLUS_CORPUS_PATH = str(ROOT / "corpus" / "medlineplus.jsonl")
CORPUS_PATHS = [CORPUS_PATH, MEDLINEPLUS_CORPUS_PATH]
# BioBERT trained on real health claims (HealthVer + PUBHEALTH), seed 0 of
# benchmarks/train_v3.py (see docs/DATASET_CARD.md).
BIOBERT_MODEL_PATH = str(ROOT / "biobert_v3_model")
RESULTS_DIR = str(ROOT / "results")

COLLECTION_NAME = "health_facts"

# --- Corpus construction --------------------------------------------------
# The source corpus is sentence-level. Sentences are merged into overlapping
# windows so retrieved evidence carries context instead of being a fragment.
CHUNK_SENTENCES = 3          # sentences per chunk
CHUNK_OVERLAP = 1            # sentences shared with the next chunk

# --- Retrieval ------------------------------------------------------------
TOP_K_EVIDENCE = 3           # evidence passages shown to the classifier

# Cosine-similarity floor for a passage to count as evidence.
# Chosen by sweeping leave-one-out retrieval over the corpus; see
# `tools/tune_threshold.py` and results/threshold_sweep.csv.
SIMILARITY_THRESHOLD = 0.45

# Evidence-quality bands, on the same cosine scale. Must be ordered
# HIGH > MEDIUM > SIMILARITY_THRESHOLD or the bands become unreachable;
# `validate()` below enforces that.
QUALITY_HIGH = 0.70
QUALITY_MEDIUM = 0.55

# Hybrid retrieval: also run a Chroma full-text (FTS) pass and merge the
# results with the dense pass. Catches exact drug/treatment names such as
# "curcumin" or "laetrile" that dense embeddings often miss.
USE_HYBRID_SEARCH = True
HYBRID_FTS_CANDIDATES = 10   # FTS candidates fetched before re-scoring
HYBRID_MIN_TERM_LEN = 3      # 3 so acronyms like "HPV" are not dropped

# --- Classifier -----------------------------------------------------------
# MUST match training (benchmarks/train_v3.py via benchmarks/common.py):
#     text = "Claim: " + claim + "\n\nEvidence: " + evidence
#     tokenizer(..., truncation=True, max_length=512)
# Changing either of these silently shifts inference off the training
# distribution. `predictor.py` asserts the label order against the
# checkpoint's own id2label at load time.
MAX_LENGTH = 512
INPUT_TEMPLATE = "Claim: {claim}\n\nEvidence: {evidence}"
EXPECTED_LABELS = ["supported", "contradicted", "insufficient_evidence"]

# Temperature scaling: logits are divided by this before softmax. It lowers
# overconfidence and never changes which label wins. Fitted for THIS
# checkpoint (biobert_v3_model) on its 1,040-row validation split by
# `benchmarks/fit_app_temperature.py`; on the v3 test set it lowers ECE from
# 0.122 to 0.058 (results/calibration_app_temperature.json).
# Refit it whenever the checkpoint changes. 1.0 turns calibration off.
CALIBRATION_TEMPERATURE = 1.733

# --- LIME explainability --------------------------------------------------
LIME_NUM_SAMPLES = 500       # forward passes per explanation (GPU)
# On CPU, 500 passes take several minutes per claim, so the CPU build (for
# example the hosted demo) uses fewer samples. Fewer samples give a noisier
# explanation; the verdict and probabilities are unaffected.
LIME_NUM_SAMPLES_CPU = 100
LIME_NUM_FEATURES = 15       # words shown in the explanation
LIME_BATCH_SIZE = 32

USE_GPU = True               # auto-detects; set False to force CPU


def validate() -> None:
    """Fail loudly at import time rather than behaving oddly at runtime."""
    if not (-1.0 <= SIMILARITY_THRESHOLD <= 1.0):
        raise ValueError(
            f"SIMILARITY_THRESHOLD={SIMILARITY_THRESHOLD} is not a cosine "
            "similarity. Expected a value in [-1, 1]."
        )
    if not (QUALITY_HIGH > QUALITY_MEDIUM > SIMILARITY_THRESHOLD):
        raise ValueError(
            "Quality bands must satisfy "
            f"QUALITY_HIGH ({QUALITY_HIGH}) > QUALITY_MEDIUM ({QUALITY_MEDIUM}) "
            f"> SIMILARITY_THRESHOLD ({SIMILARITY_THRESHOLD}); otherwise a band "
            "can never be reached."
        )
    if CHUNK_OVERLAP >= CHUNK_SENTENCES:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SENTENCES.")
    if not CALIBRATION_TEMPERATURE > 0:
        raise ValueError("CALIBRATION_TEMPERATURE must be positive (1.0 = off).")
    if TOP_K_EVIDENCE < 1:
        raise ValueError("TOP_K_EVIDENCE must be at least 1.")


validate()
