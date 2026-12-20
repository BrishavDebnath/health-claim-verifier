# Dataset card: real health claims (`data/v3`)

The training and test data for the app's classifier. Every claim, evidence
passage and label comes from a public dataset. Nothing is generated, paraphrased or relabelled. The build is one
script, `tools/dataset/build_real_dataset.py`, and its full report is
`data/v3/build_report.json`.

## Sources

| Source | Licence | What it contributes |
|---|---|---|
| [HealthVer](https://github.com/sarrouti/healthver) (Sarrouti et al., Findings of EMNLP 2021) | CC BY 4.0 | COVID-19 claims checked against evidence sentences from scientific abstracts |
| [PUBHEALTH](https://huggingface.co/datasets/ImperialCollegeLondon/health_fact) (Kotonya & Toni, EMNLP 2020) | MIT | Health claims from fact-checking and health-news sites, with the fact-check article text |

Label mapping: Supports / true → `supported`; Refutes / false →
`contradicted`; Neutral / unproven → `insufficient_evidence`. PUBHEALTH
"mixture" rows (no single verdict) and unlabelled rows are dropped.

PUBHEALTH evidence is the 3 sentences of the fact-check article most similar
to the claim (TF-IDF), kept in article order. Sentences that state the
verdict ("Our ruling", "We rate", "Pants on Fire", "Rating", "Mostly
false"…) are skipped so the label is not handed to the model.

## Diversity rules

1. Each claim text appears once (one claim-evidence pair per claim).
2. An evidence passage may be shared by different claims. HealthVer pairs one
   abstract sentence with many different claims, each with its own label
   (57% of shared passages in train carry more than one label), so each pair
   is a different question.
3. No two claims are near-duplicates: meaning similarity ≥ 0.90, or ≥ 0.80
   together with word overlap (Jaccard, stop words removed) ≥ 0.50. Meaning
   similarity is the cosine between all-MiniLM-L6-v2 sentence embeddings.
4. A new evidence passage must not be a near-duplicate (same rule) of a
   different passage already accepted.
5. No claim and no evidence passage appears in both train and test, and no
   test claim has meaning similarity ≥ 0.80 to any training claim.

Rows are visited in a fixed random order, so which member of a near-duplicate
group survives, and which pair a claim keeps, is reproducible. Each source
keeps its own label mix.

### HealthVer re-split

HealthVer's official split is not evidence-disjoint: 453 of its 465 test
evidence passages also occur in its training set. Keeping the official split
under rule 5 would leave about 300 HealthVer training claims. Instead its
train and test pairs are pooled; each evidence passage goes to test with
probability 0.25 and each claim with probability 0.15 (seeded), and a pair is
kept only when its claim and its evidence fall on the same side. PUBHEALTH
keeps its official split (its validation split joins train).

Because of the re-split, a model trained on v3 must not be scored on
HealthVer's official test set: some of those claims are in v3 train.

| Removed from training candidates | Rows |
|---|---:|
| Repeated claim (claim already has a pair) | 5,532 |
| Near-duplicate claim | 1,048 |
| Near-duplicate evidence | 79 |
| Evidence reserved for test | 1 |

| Removed from test candidates | Rows |
|---|---:|
| Test claim too close to a training claim | 404 |
| Repeated claim | 129 |
| Near-duplicate claim | 3 |

## Result

| | Train | Test |
|---|---:|---:|
| Rows | 10,399 | 1,019 |
| PUBHEALTH / HealthVer | 9,263 / 1,136 | 934 / 85 |
| supported | 6,013 | 562 |
| contradicted | 3,589 | 374 |
| insufficient_evidence | 797 | 83 |
| Rows mentioning cancer | 807 | 69 |
| Distinct evidence passages | 9,588 | 991 |
| Most claims sharing one passage | 35 | 4 |

## Diversity

Measured on 700 random training claims:

| | Strict build | This build |
|---|---:|---:|
| Mean meaning similarity to the closest other claim | 0.478 | 0.486 |
| Claims with a near-twin in meaning (≥ 0.8) | 0.9% | 1.1% |
| Word-pair variety (distinct bigrams / all bigrams) | 0.903 | 0.852 |

Test claims' closest training claim: mean similarity 0.593, maximum 0.799.

The HealthVer part alone is much less varied (700 of its claims: mean
closest-claim similarity 0.760, 35.1% with a near-twin ≥ 0.8, bigram variety
0.613). All its claims are about COVID-19, and many pass rule 3 because their
wording differs even when their meaning is close.

## Shortcut check

TF-IDF + logistic regression, trained on train, scored on test
(`tools/dataset/shortcut_report.py`, results in `results/v3_dataset_shortcuts.json`):

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Training-set majority class | 55.2% | – |
| Claim text only | 68.9% | 56.9% |
| Evidence text only | 72.0% | 56.4% |
| Claim + evidence, keywords only | 72.4% | 56.8% |
| **BioBERT (mean of 3 seeds)** | **77.6%** | **72.1%** |

On the 281 test rows the keyword model gets wrong, BioBERT (seed 0) is right
50.5% of the time, against 87.0% on the rest.

## Strict build

An alternative build allowed each evidence passage once and used HealthVer's
official split. It had 9,735 / 962 rows, but only 481 HealthVer training
rows and 27 HealthVer test rows. It is reproducible with
`build_real_dataset.py --strict-evidence --out data/v3_strict`; its model
results are in `results/v3_strict/` and the comparison is in the README.

## Known limitations

- **Mostly one source.** 89% of training rows are PUBHEALTH. Results describe
  fact-checked health claims more than scientific-abstract evidence.
- **insufficient_evidence is scarce** (7.7% of train, 83 test rows). Training
  uses class weights; scores on that class have wide error bars.
- **The HealthVer test portion is 85 rows**, enough for a rough figure only.
- **The HealthVer part is all COVID-19** and less varied than the rest (see above).
- **Some PUBHEALTH "true" rows are uncontested news headlines** (for example
  a drug approval reported by a news agency), not disputed claims.
- **Fact-check articles discuss the claim directly.** Their sentences are
  real text, but closer to the claim than what a retriever would find in a
  general corpus. End-to-end accuracy with retrieval is lower.
- **Labels are the sources' own.** No one in this project re-checked them.
