"""
Fit the temperature the Streamlit app applies to its model (biobert_v3_model,
train_v3.py seed 0).

The temperature is fitted on that run's 10% validation split, which the model
never trained on (it was used only to pick the epoch), and its effect is
measured on the v3 test set, which played no part in training or fitting.

    python benchmarks/fit_app_temperature.py --model biobert_v3_model

Writes results/calibration_app_temperature.json. Copy the temperature into config.py.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from common import LABELS, ROOT, brier, config, fit_temperature, metrics, nll, predict, softmax


def summary(probs: np.ndarray, y: np.ndarray) -> dict:
    m = metrics(y, probs)
    wrong = probs.argmax(1) != y
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "mean_confidence": m["mean_confidence"],
            "ece": m["ece"], "nll": nll(probs, y), "brier": brier(probs, y),
            "wrong_answers_mean_confidence": float(probs.max(1)[wrong].mean()) if wrong.any() else None}


def v3_frames(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import train_test_split

    full = pd.read_csv(ROOT / "data" / "v3" / "train.csv")
    full = full[full.source.isin(["healthver", "pubhealth"])].reset_index(drop=True)
    _, val = train_test_split(full, test_size=0.10, stratify=full["label"], random_state=seed)  # as train_v3.py
    test = pd.read_csv(ROOT / "data" / "v3" / "test.csv")
    val = val.reset_index(drop=True)
    for d in (val, test):
        d["label_id"] = d["label"].map(LABELS.index)
    return val, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.BIOBERT_MODEL_PATH)
    ap.add_argument("--seed", type=int, default=0, help="train_v3.py seed of the model (picks its validation split)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/calibration_app_temperature.json")
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    path = str(ROOT / args.model) if (ROOT / args.model).is_dir() else args.model
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(args.device)

    def logits_of(df):
        # common.predict applies no temperature: these are the raw model's probabilities.
        return np.log(np.clip(predict(model, tok, df, 32, args.device), 1e-12, 1))

    val, test = v3_frames(args.seed)
    lv, lt = logits_of(val), logits_of(test)
    yv, yt = val["label_id"].to_numpy(), test["label_id"].to_numpy()
    t = fit_temperature(lv, yv)
    raw, cal = softmax(lt), softmax(lt / t)
    assert (raw.argmax(1) == cal.argmax(1)).all()
    cancer = test["is_cancer"].to_numpy(dtype=bool)
    result = {
        "model": args.model,
        "fitted_on": f"train_v3.py seed-{args.seed} validation split ({len(yv)} rows, not trained on)",
        "temperature": round(t, 4),
        "measured_on": f"data/v3/test.csv ({len(yt)} rows, not used for training or fitting)",
        "test_raw": summary(raw, yt), "test_calibrated": summary(cal, yt),
        "cancer_test_raw": summary(raw[cancer], yt[cancer]),
        "cancer_test_calibrated": summary(cal[cancer], yt[cancer]),
    }
    (ROOT / args.out).write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
