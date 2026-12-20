# Training and evaluation scripts

Training of the app's classifier, its calibration, the end-to-end check, and
the HealthVer reference runs. Results and method are in the main README.

## Data

Third-party data is not redistributed; put it under `data/external/`
(git-ignored):

```
data/external/healthver/train.csv, test.csv      https://github.com/sarrouti/healthver (CC BY 4.0)
data/external/pubhealth/*.parquet                https://huggingface.co/datasets/ImperialCollegeLondon/health_fact (MIT)
```

`tools/dataset/build_real_dataset.py` builds `data/v3/` from them.

## Scripts

| Script | What it does |
|---|---|
| `common.py` | Label mapping, the training input template from `config.py`, batched prediction, metrics (accuracy, macro-F1, ECE, bootstrap 95% intervals), temperature fitting |
| `train_v3.py` | Trains BioBERT on `data/v3` and scores its test set overall, per source and on cancer claims; `--save` keeps the checkpoint |
| `fit_app_temperature.py` | Fits the temperature the app uses (`config.CALIBRATION_TEMPERATURE`) on the training run's validation split and measures it on the test set |
| `eval_end_to_end.py` | Runs the whole app pipeline (retrieval, similarity gate, classifier) on the test claims |
| `finetune_healthver.py` | Fine-tunes a checkpoint on the official HealthVer train split (claim-grouped 10% validation) and scores the official test set once |
| `evaluate_checkpoint.py` | Scores a checkpoint on the official HealthVer test set with no HealthVer training |
| `summarize.py` | Pools the runs in `results/healthver/` into `summary.md`, next to the published baselines |

## Base BioBERT weights on torch < 2.6

The `main` branch of `dmis-lab/biobert-v1.1` ships only `pytorch_model.bin`,
which transformers refuses to load on torch < 2.6 (CVE-2025-32434). The
BioBERT runs used the `model.safetensors` from the same Hugging Face repo's
`refs/pr/9`, after checking that all 199 tensors are identical to the official
`.bin`, placed with the `main` config and vocabulary in
`benchmarks/checkpoints/biobert-v1.1-base/` and passed as `--init`.

Outputs go to `results/v3/` and `results/healthver/` (metrics JSON; the
per-pair prediction files quote dataset text and are git-ignored).
Checkpoints saved with `--save` go to `benchmarks/checkpoints/`, which is
git-ignored.
