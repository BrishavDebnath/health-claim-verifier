"""
Measure how far the labels can be predicted from surface wording.

    python tools/dataset/shortcut_report.py
    python tools/dataset/shortcut_report.py --data-dir data/v3_strict --out results/v3_strict_dataset_shortcuts.json \
        --biobert-predictions results/v3_strict/healthver+pubhealth_seed0_predictions.csv

Trains simple TF-IDF + logistic-regression models on the training set and
scores them on the test set: majority class, claim only, evidence only, and
claim + evidence. If these come close to BioBERT, the dataset rewards keyword
matching rather than reading. Also reports BioBERT on the "hard" test rows
(those the claim + evidence keyword model gets wrong), and the cue words most
tied to each label. Writes results/v3_dataset_shortcuts.json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
CUES = ["cure", "prevent", "exactly", "100%", "instantly", "guarantee", "does not mean", "insufficient",
        "no evidence", "unproven", "increases", "risk"]


def clean(ev: str) -> str:
    ev = str(ev).split("Source:")[0]
    return re.sub(r"https?://\S+", "", ev).strip()


def load(data_dir: Path):
    return pd.read_csv(data_dir / "train.csv"), pd.read_csv(data_dir / "test.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/v3")
    ap.add_argument("--out", default="results/v3_dataset_shortcuts.json")
    ap.add_argument("--biobert-predictions", default="results/v3/healthver+pubhealth_seed0_predictions.csv",
                    help="BioBERT predictions on the same test set (train_v3.py output, column pred)")
    args = ap.parse_args()
    tr, te = load(ROOT / args.data_dir)
    for df in (tr, te):
        df["ev"] = df["evidence"].map(clean)

    def fit_score(a, b):
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(max_iter=3000, C=4)).fit(a, tr.label)
        p = m.predict(b)
        return m, p, {"accuracy": accuracy_score(te.label, p), "macro_f1": f1_score(te.label, p, average="macro")}

    majority = tr.label.value_counts().idxmax()
    res = {"n_train": len(tr), "n_test": len(te),
           "majority_class": {"accuracy": float((te.label == majority).mean())}}
    _, _, res["claim_only"] = fit_score(tr.claim, te.claim)
    _, _, res["evidence_only"] = fit_score(tr.ev, te.ev)
    _, p_both, res["claim_plus_evidence"] = fit_score(tr.claim + " || " + tr.ev, te.claim + " || " + te.ev)

    hard = p_both != te.label.values
    res["hard_subset_size"] = int(hard.sum())
    bp = ROOT / args.biobert_predictions
    if bp.exists():
        pred = pd.read_csv(bp)
        if len(pred) == len(te) and (pred["claim"].values == te["claim"].values).all():
            ok = pred["pred"].values == te["label"].values
            res["biobert"] = {"accuracy_all": float(ok.mean()),
                              "accuracy_hard_subset": float(ok[hard].mean()) if hard.any() else None,
                              "accuracy_easy_subset": float(ok[~hard].mean())}
        else:
            res["biobert"] = "predictions file does not match this test set"

    cues = {}
    for w in CUES:
        for field in ("claim", "ev"):
            m = tr[field].str.lower().str.contains(re.escape(w))
            if m.sum() >= 10:
                cues[f"{field}:{w}"] = {"n": int(m.sum()),
                                        **{k: round(v, 2) for k, v in tr[m].label.value_counts(normalize=True).items()}}
    res["cue_words_train"] = cues
    out = ROOT / args.out
    out.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k in ("majority_class", "claim_only", "evidence_only", "claim_plus_evidence"):
        print(f"{k:22s} " + "  ".join(f"{m} {v:.3f}" for m, v in res[k].items()))
    print("hard subset:", res["hard_subset_size"], "| biobert:", res.get("biobert"))


if __name__ == "__main__":
    main()
