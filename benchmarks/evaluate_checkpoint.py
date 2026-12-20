"""
Score a 3-class checkpoint on the official HealthVer test set, with no
HealthVer training (zero-shot).

    python benchmarks/evaluate_checkpoint.py --model benchmarks/checkpoints/deberta-v3-base-mnli-fever-anli --tag deberta_zeroshot
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from common import LABELS, ROOT, bootstrap_ci, load_classifier, load_healthver, metrics, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local folder (relative to the project) or a Hugging Face model id")
    ap.add_argument("--tag", required=True, help="name for the output files")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = str(ROOT / args.model) if (ROOT / args.model).is_dir() else args.model
    tokenizer, model = load_classifier(model_path, device)
    if model.config.num_labels != len(LABELS):
        raise SystemExit(f"Checkpoint has {model.config.num_labels} classes, expected {len(LABELS)}")

    df = load_healthver("test")
    probs = predict(model, tokenizer, df, args.batch_size, device)
    y = df["label_id"].to_numpy()
    m = metrics(y, probs)
    m.update(bootstrap_ci(y, probs.argmax(1)))
    m["model"] = str(args.model)

    tag = args.tag
    out = ROOT / "results" / "healthver"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    pred = df.copy()
    pred["pred"] = [LABELS[i] for i in probs.argmax(1)]
    pred["confidence"] = probs.max(1)
    pred.to_csv(out / f"{tag}_predictions.csv", index=False)

    print(f"healthver test | n={m['n']} | accuracy={m['accuracy']:.4f} {np.round(m['accuracy_95ci'], 4)} "
          f"| macro-F1={m['macro_f1']:.4f} {np.round(m['macro_f1_95ci'], 4)} "
          f"| mean conf={m['mean_confidence']:.3f} | ECE={m['ece']:.3f}")
    print(m["report"])
    print("confusion (rows=true, cols=pred, order", LABELS, ")")
    for row in m["confusion_matrix"]:
        print("  ", row)


if __name__ == "__main__":
    main()
