"""
End-to-end check of the app pipeline (retrieval from the app's evidence store +
the app's classifier) on the real v3 test claims.

The gold labels were assigned against each claim's own fact-check or abstract
evidence, not against this app's corpus. A claim the corpus does not address is
rightly "insufficient evidence" here even when its gold label is "supported", so
these numbers are a rough guide to usefulness, not a benchmark. Coverage (how
many claims retrieve any passage above the threshold) is the cleaner measure.

    python benchmarks/eval_end_to_end.py --tag medlineplus

Writes results/end_to_end_<tag>.json and results/end_to_end_<tag>_predictions.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402


def score(df: pd.DataFrame) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    if df.empty:
        return {"n": 0}
    return {"n": int(len(df)),
            "accuracy": float(accuracy_score(df.label, df.pred)),
            "macro_f1": float(f1_score(df.label, df.pred, labels=config.EXPECTED_LABELS, average="macro")),
            "predicted": df.pred.value_counts().to_dict()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from predictor import BioBERTPredictor
    from retriever import FactRetriever

    retriever, predictor = FactRetriever(), BioBERTPredictor()
    test = pd.read_csv(ROOT / "data" / "v3" / "test.csv")
    if args.limit:
        test = test.head(args.limit)

    rows = []
    for claim in test.claim:
        top = retriever.retrieve_evidence(claim, top_k=config.TOP_K_EVIDENCE, threshold=-1.0)
        ev = [e for e in top if e.similarity >= config.SIMILARITY_THRESHOLD]
        res = predictor.analyze_claim(claim, ev, explain=False)
        rows.append({"pred": res.label, "model_ran": res.model_ran,
                     "top_similarity": max((e.similarity for e in top), default=float("nan")),
                     "top_source": top[0].organization if top else ""})
    out = pd.concat([test.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    sims = out.top_similarity.to_numpy()
    result = {
        "tag": args.tag, "model": Path(config.BIOBERT_MODEL_PATH).name, "collection": config.COLLECTION_NAME,
        "threshold": config.SIMILARITY_THRESHOLD, "top_k": config.TOP_K_EVIDENCE,
        "coverage": float(out.model_ran.mean()),
        "coverage_cancer": float(out[out.is_cancer].model_ran.mean()),
        "coverage_at_threshold": {f"{t:.2f}": float(np.mean(sims >= t)) for t in np.arange(0.30, 0.71, 0.05)},
        "median_top_similarity": float(np.nanmedian(sims)),
        "top_source_counts": out.top_source.value_counts().to_dict(),
        "all": score(out), "cancer": score(out[out.is_cancer]),
        "evidence_found": score(out[out.model_ran]),
    }
    res_dir = ROOT / "results"
    (res_dir / f"end_to_end_{args.tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    out.to_csv(res_dir / f"end_to_end_{args.tag}_predictions.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
