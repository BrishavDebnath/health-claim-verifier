# Health Claim Verifier — RAG + BioBERT with LIME Explanations

Verifies natural-language health claims against an evidence base built from
MedlinePlus (U.S. National Library of Medicine) health-topic summaries, with
extra National Cancer Institute and World Health Organization material on
cancer, and classifies each claim as **supported**, **contradicted**, or
**insufficient evidence** using BioBERT fine-tuned on real fact-checked health
claims. Every prediction ships with the retrieved evidence, its citation, and
a word-level LIME attribution.

> Not medical advice. A research prototype for evidence-grounded claim
> classification, not a clinical tool.

**Live demo: [health-claim-verifier.streamlit.app](https://health-claim-verifier.streamlit.app)**
(free CPU hosting: if it has been idle, the first visit wakes it up, which
takes about a minute; a claim takes about 40 seconds with the LIME
explanation on, under a second without it)

---

## How it works

![How a claim is checked: the claim goes through hybrid retrieval over the evidence store, a similarity gate, the BioBERT classifier, and comes back as a verdict with cited evidence and LIME word weights. If no passage passes the gate, the answer is insufficient evidence and the classifier is not run.](docs/images/how-it-works.svg)

1. **Hybrid retrieval.** A dense embedding search runs alongside a Chroma
   full-text pass; the union is re-scored on one cosine scale. The full-text
   pass catches exact drug names (`curcumin`, `laetrile`) that dense search
   misses when the claim uses a different word (`turmeric`).
2. **Similarity gate.** Passages below the cosine threshold (0.45) are
   discarded.
3. **Classification.** BioBERT classifies the claim against the surviving
   evidence — once jointly, and once per passage so disagreement is visible.
   Its probabilities are temperature-scaled so the stated confidence matches
   how often it is right.
4. **Explanation.** LIME attributes the joint prediction to individual words.

If step 2 leaves nothing, the classifier is **not run**. Feeding a claim to the
model with no evidence is out of distribution, so the system reports an empty
retrieval instead of manufacturing a confident label.

---

## Results

### Training data

![Training data: PUBHEALTH and HealthVer are merged, cleaned and de-duplicated, split so that no claim or evidence passage is in both train and test, used to fine-tune BioBERT, and calibrated before deployment.](docs/images/training-data.svg)

The classifier is trained on public, real-world data only: HealthVer
(COVID-19 claims with evidence from scientific abstracts) and PUBHEALTH
(fact-checked health claims with the fact-check article text). Nothing is
generated, paraphrased or relabelled (`docs/DATASET_CARD.md`):

- every claim appears once, and near-duplicate claims are removed by meaning
  and wording;
- an evidence passage may be shared by different claims (each pair is a
  different question with its own label), but near-duplicate passages are
  removed;
- no claim and no evidence passage appears in both train and test, and no
  test claim is close in meaning to a training claim. HealthVer's official
  split reuses almost all its test evidence in train, so HealthVer is
  re-split by evidence passage.

Result: 10,399 training rows (1,136 HealthVer) and 1,019 test rows (85
HealthVer).

### Test set

BioBERT v1.1, 4 epochs, class-weighted loss, mean ± std of 3 seeds:

| Test set | Rows | Macro-F1 (%) | Accuracy (%) | ECE |
|---|---:|---:|---:|---:|
| All | 1,019 | **72.07 ± 0.68** | **77.56 ± 0.59** | 0.121 |
| PUBHEALTH part | 934 | 66.18 ± 0.96 | 79.30 ± 0.71 | 0.111 |
| HealthVer part | 85 | 49.63 ± 0.70 | 58.43 ± 2.72 | 0.250 |
| Cancer claims | 69 | 67.55 ± 0.68 | 80.68 ± 0.84 | 0.101 |
| Keyword baseline (TF-IDF + LR, claim + evidence) | 1,019 | 56.8 | 72.4 | – |

Per class (seed 0): supported F1 0.82, contradicted 0.74,
insufficient_evidence 0.62 (83 test rows).

**Effect of sharing evidence.** A strict build allowed each evidence passage
only once. That kept 481 of HealthVer's 10,590 pairs and left 27 HealthVer
test rows. On the 931 PUBHEALTH test rows both builds share, with identical
evidence:

| Build | Macro-F1 (%) | Accuracy (%) |
|---|---:|---:|
| Evidence once (strict) | 58.97 ± 4.55 | 77.94 ± 1.29 |
| Evidence shared across different claims | 66.35 ± 0.97 | 79.34 ± 0.72 |

The strict build's results are kept in `results/v3_strict/`
(`build_real_dataset.py --strict-evidence --out data/v3_strict`).

What this shows:

1. **BioBERT clearly beats keywords** (+15.3 macro-F1, +5.2 accuracy). On
   the 281 test rows the keyword model gets wrong, BioBERT is right half the
   time (`results/v3_dataset_shortcuts.json`). HealthVer data, where one
   evidence passage supports one claim and refutes another, forces the model
   to read the claim.
2. **Sharing evidence helps** (+7.4 macro-F1 on the same test rows) and makes
   runs more stable (std 1.0 against 4.6).
3. **Scientific-abstract evidence is still hard.** The HealthVer part scores
   about 50 macro-F1. Its 85 rows are too few for a firm number.
4. **The cancer subset is small** (69 rows), so its score has a wide
   interval (one seed's 95% interval spans 0.50–0.88).

Reproduce: `python tools/dataset/build_real_dataset.py`, then
`for s in 0 1 2; do python benchmarks/train_v3.py --seed $s; done`.

### Reference: the training setup on a published benchmark

To check that the training setup is sound, base BioBERT was fine-tuned the
same way on the official split of
[HealthVer](https://github.com/sarrouti/healthver) (Sarrouti et al.,
Findings of EMNLP 2021) and scored on its 1,823-pair test set:

| Model | Macro-F1 (%) | Accuracy (%) |
|---|---:|---:|
| BioBERT v1.1, fine-tuned here (5 epochs, mean ± std of 3 seeds) | 74.72 ± 1.10 | 75.97 ± 1.10 |
| BERT-base, published | 73.54 | 74.82 |
| BioBERT, published | 74.59 | 76.52 |
| SciBERT, published | 77.21 | 78.11 |
| T5-base, published | 79.60 | 80.69 |

Published rows: Table 5 of the HealthVer paper (20 epochs). The run here
matches the published BioBERT figure in a quarter of the epochs. The app's
model is not scored on this test set, because the re-split above puts some of
its claims in training. Reproduce with
`benchmarks/finetune_healthver.py` (see `benchmarks/README.md`).

---

## Evidence base

| | |
|---|---|
| Source sentences | 18,519 (`corpus/medlineplus.jsonl` 18,272, `corpus/corpus.jsonl` 247) |
| Indexed chunks | 9,015 after merging (MedlinePlus 8,896, cancer corpus 119) |
| Chunking | 3 sentences, 1-sentence overlap, never across source pages |
| Embeddings | 384-d (all-MiniLM-L6-v2), cosine space |

| Provenance | Sentences | Cited |
|---|---|---|
| MedlinePlus health-topic summaries — 1,017 English topics | 18,272 | yes (topic page) |
| NCI (`cancer.gov`) — 5 pages | 110 | yes |
| WHO (`who.int`) — 3 fact sheets | 90 | yes |
| Curated statements on alternative cancer therapies | 47 | **no** |

MedlinePlus sentences are built by `tools/build_medlineplus_corpus.py` from the
MedlinePlus Health Topic XML (`data/external/medlineplus/`, git-ignored;
download from https://medlineplus.gov/xml.html). Only the summary text is used;
HTML is removed, section headings are dropped, and a list is joined to the
sentence that introduces it. Nothing is reworded. Every MedlinePlus passage is
shown with "Source: MedlinePlus, National Library of Medicine" and its topic
URL, as MedlinePlus asks.

### End-to-end check on real claims

`benchmarks/eval_end_to_end.py` runs the whole app pipeline (retrieval, the
0.45 gate, the classifier) on the 1,019 test claims. Their gold labels were
set against each claim's own fact-check or abstract evidence, not this
corpus, so a claim the corpus does not address is rightly "insufficient" here
even when its gold label is "supported". Coverage is the cleaner measure.

| | Result |
|---|---:|
| Claims with any passage above 0.45 | 45.8% |
| Cancer claims (69) with any passage | 76.8% |
| Accuracy against the fact-checkers' labels, all claims | 31.8% |
| Accuracy where evidence was found (467 claims) | 62.7% |

Spot checks show the classifier still errs with the right evidence in hand:
"Vaccines cause autism" came out *supported* (51%) although the top passage
says studies found no link; "The MMR vaccine protects against measles" came
out *contradicted*; "Garlic cures HIV" came out *supported*. The app warns
users to read the evidence.

The store is regenerated from the files in `config.CORPUS_PATHS` by
`build_database.py`. The `chroma_db/` directory is disposable and git-ignored
— never edit it by hand.

---

## Install and run

```bash
git clone https://github.com/BrishavDebnath/health-claim-verifier.git
cd health-claim-verifier

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install torch first, matched to your CUDA — see requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# 1. get the model weights (~430 MB, from the v1.0.0 GitHub release,
#    SHA-256 checked): the app loads biobert_v3_model/ (config.BIOBERT_MODEL_PATH).
python tools/fetch_models.py          # add --store for a prebuilt evidence store (skips step 2)
#    To rebuild instead: tools/dataset/build_real_dataset.py, then
#    benchmarks/train_v3.py --seed 0 --save, and copy
#    benchmarks/checkpoints/v3_healthver+pubhealth_seed0 to biobert_v3_model/.
# 2. build the evidence store from corpus/*.jsonl (first run downloads the
#    embedding model, ~80 MB; indexing ~18,500 sentences takes several minutes)
python build_database.py --force

# 3. verify everything in one command
python verify.py

# optional deeper checks
python tools/inspect_db.py       # corpus stats + diagnostic queries
python tools/tune_threshold.py   # re-derive the similarity threshold
python benchmarks/eval_end_to_end.py --tag medlineplus_t045   # end-to-end check on real claims

# 4. run
streamlit run app.py
```

No paths need editing. Everything resolves relative to `config.py`.

Or run the CPU build in Docker, which fetches the model and builds the
evidence store inside the image:

```bash
docker build -t health-claim-verifier .
docker run -p 8501:8501 health-claim-verifier     # then open http://localhost:8501
```

On CPU, LIME uses `config.LIME_NUM_SAMPLES_CPU` (100) perturbed samples instead
of 500, because 500 take several minutes per claim on two cores. The verdict
and probabilities do not change; the word weights are noisier.

---

## Repository layout

```
config.py                    every tunable, defined once
build_database.py            rebuilds the vector store from the corpus files
retriever.py                 hybrid retrieval + cosine scoring
predictor.py                 BioBERT classification + LIME
app.py                       Streamlit interface
verify.py                    one-command health check

corpus/corpus.jsonl          247 cancer evidence sentences with provenance
corpus/medlineplus.jsonl     18,272 MedlinePlus health-topic sentences
docs/DATASET_CARD.md         how the training data is built and checked
docs/images/                 the diagrams in this README
results/                     metrics (JSON) for every reported number

tools/dataset/               training-data builder and keyword-shortcut check
tools/build_medlineplus_corpus.py  MedlinePlus XML -> corpus/medlineplus.jsonl
tools/tune_threshold.py      derives the similarity threshold from data
tools/inspect_db.py          corpus stats + diagnostic queries
tools/fetch_models.py        downloads the trained weights from the release
benchmarks/                  training, calibration, end-to-end and HealthVer runs
Dockerfile                   CPU image of the app
deploy/streamlit/            entry point and pinned CPU requirements for the hosted demo
tests/                       offline test suite, no downloads required
```

---

## Design notes

### Similarity is `1 - cosine_distance`

The collection uses `hnsw:space = "cosine"`, so Chroma returns cosine distance
in `[0, 2]` and cosine similarity is `1 - distance`. The tempting alternative,
`1 / (1 + distance)`, compresses the scale into `[0.333, 1.0]`, so an
**entirely unrelated passage would score 0.50** and look half-relevant.
`tests/test_pipeline.py` and `tests/test_retrieval_integration.py` both pin
the correct mapping.

### The threshold was measured, not guessed

`tools/tune_threshold.py` runs leave-one-out retrieval: every chunk queries the
store with itself excluded, so the nearest *other* chunk gives the best score a
paraphrase could plausibly reach. Real claims are shorter and worded
differently, so they score lower — the sweep is an optimistic bound.

With MedlinePlus in the store the sweep no longer discriminates: every chunk
has a neighbour above 0.42, because many topic pages share phrasing. The
threshold is 0.45; at that value 45.8% of real test claims retrieve evidence
(`coverage_at_threshold` in `results/end_to_end_medlineplus_t045.json` gives
the curve: 60.6% at 0.40, 31.5% at 0.50). Lowering it feeds the classifier
loosely related passages, which it labels with misplaced confidence.

### Inference reproduces the training contract exactly

`config.INPUT_TEMPLATE` and `config.MAX_LENGTH` are the ones training uses
(`benchmarks/common.py`):

```python
text = "Claim: " + claim + "\n\nEvidence: " + evidence
tokenizer(..., truncation=True, max_length=512)
```

`test_training_contract_is_pinned` fails if either drifts, and the app's
predictor reproduces the training run's predictions on all 1,019 test rows.

### Label order is verified, not assumed

`predictor.py` reads `model.config.id2label` and asserts it against
`config.EXPECTED_LABELS`, raising on mismatch. Hardcoding the order and hoping
it matches yields a system that looks perfect while being wrong on every
prediction — a failure mode with no visible symptom.

### Confidence is temperature-scaled

The app divides the model's logits by `config.CALIBRATION_TEMPERATURE`
(1.733) before softmax. Dividing every logit by the same positive number never
changes which label wins, so verdicts and accuracy are unchanged
(`tests/test_pipeline.py` checks this). Only the percentages move, and LIME
sees the same calibrated probabilities.

The value was fitted by `benchmarks/fit_app_temperature.py` on the training
run's 1,040-row validation split (never trained on; used only to pick the
epoch). Its effect was measured on the test set, which played no part in
training or fitting:

| Test set (1,019 rows) | Raw | Calibrated |
|---|---:|---:|
| ECE | 0.122 | **0.058** |
| Log-loss | 0.609 | **0.513** |
| Brier score | 0.340 | **0.307** |
| Mean confidence (accuracy 0.769) | 0.891 | 0.806 |
| Mean confidence on wrong answers | 0.781 | 0.675 |

On the 69 cancer test rows ECE moves only from 0.089 to 0.083. Calibration was
measured with fact-check and abstract evidence, so with evidence retrieved from
the app's own corpus the percentages are still rough; the app says so under the
probabilities. Refit the temperature whenever the checkpoint changes.

---

## Known limitations

1. **The evidence base explains; it rarely rebuts.** MedlinePlus states what
   is known, so myth-style claims outside cancer often find no passage that
   addresses them, and 54% of real test claims retrieve nothing above the
   threshold. That returns `insufficient evidence`, which is a coverage
   failure, not a judgement about the claim.
2. **47 of 247 cancer sentences are uncited.** The curated statements on
   alternative therapies track NCI and ACS positions but carry no
   `source_url`. The UI labels them as uncited. Attaching real citations is
   the top outstanding task.
3. **Mostly one training source.** 89% of training rows are PUBHEALTH, so
   results describe fact-checked health claims more than scientific-abstract
   evidence, and `insufficient_evidence` has only 83 test rows.
4. **LIME explains the full model input.** Evidence contributes most of the
   tokens, so highlighted words are mostly evidence words rather than claim
   words. The interface states this rather than implying otherwise.
5. **LIME is slow on CPU.** The hosted demo uses 100 samples per explanation
   (about 40 seconds) instead of 500; disable LIME in the sidebar for an
   instant verdict, or use a GPU.
6. **Retrieval has no labelled relevance set.** End-to-end accuracy is only
   roughly measured ("End-to-end check on real claims"), and the classifier
   makes clear mistakes even with relevant evidence.

---

## Licence and data

MedlinePlus health-topic summaries are U.S. government work and not
copyrighted; they are credited as "Source: MedlinePlus, National Library of
Medicine" with a link to each topic page. Cancer evidence text is quoted from
public NCI and WHO pages for research use; the `source_url` on each chunk
points at the original. Model weights derive from
`dmis-lab/biobert-v1.1`.

PUBHEALTH and HealthVer are not redistributed here: `data/v3/`, and the
prediction files that quote their claim and evidence text, are rebuilt
locally from the original datasets (`benchmarks/README.md` says where to get
them). The metrics computed from them are included.

Code: MIT licence (see `LICENSE`).
