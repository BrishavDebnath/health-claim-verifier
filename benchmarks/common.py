"""
Shared pieces for the external-benchmark scripts.

Everything that decides what the model sees goes through `build_input`, so the
benchmark runs use exactly the training contract in `config.py`
(INPUT_TEMPLATE, MAX_LENGTH, EXPECTED_LABELS).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

LABELS = list(config.EXPECTED_LABELS)  # ["supported", "contradicted", "insufficient_evidence"]

# HealthVer labels -> this project's labels.
# HealthVer "Neutral" means the evidence is related but neither supports nor
# refutes the claim, which is what "insufficient_evidence" means here.
HEALTHVER_TO_PROJECT = {
    "Supports": "supported",
    "Refutes": "contradicted",
    "Neutral": "insufficient_evidence",
}

HEALTHVER_DIR = ROOT / "data" / "external" / "healthver"


def clean_evidence(text: str) -> str:
    """Same cleaning as training and the app: drop a trailing 'Source: ...' and URL."""
    import re

    if not isinstance(text, str) or not text.strip():
        return text
    cleaned = re.split(r"Source\s*:", text, flags=re.IGNORECASE, maxsplit=1)[0]
    cleaned = re.sub(r"https?://\S+$", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def build_input(claim: str, evidence: str) -> str:
    return config.INPUT_TEMPLATE.format(claim=str(claim).strip(), evidence=clean_evidence(str(evidence)))


def input_format(model) -> str:
    """'pair' (evidence, claim) for NLI-style checkpoints; 'template' for the BioBERT ones."""
    return getattr(model.config, "input_format", "template")


def encode(tokenizer, model, claims, evidences, device=None):
    """Tokenize claim/evidence pairs the way this checkpoint was trained."""
    claims = [str(c).strip() for c in claims]
    evidences = [clean_evidence(str(e)) for e in evidences]
    if input_format(model) == "pair":
        enc = tokenizer(evidences, claims, truncation=True, max_length=config.MAX_LENGTH,
                        padding=True, return_tensors="pt")
    else:
        enc = tokenizer([build_input(c, e) for c, e in zip(claims, evidences)], truncation=True,
                        max_length=config.MAX_LENGTH, padding=True, return_tensors="pt")
    return enc.to(device) if device else enc


def load_healthver(split: str) -> pd.DataFrame:
    """Load a HealthVer split and map its labels onto this project's labels."""
    path = HEALTHVER_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the HealthVer CSVs there (see benchmarks/README.md)."
        )
    df = pd.read_csv(path)
    unknown = set(df["label"]) - set(HEALTHVER_TO_PROJECT)
    if unknown:
        raise ValueError(f"Unexpected HealthVer labels: {unknown}")
    df = df.dropna(subset=["claim", "evidence"]).reset_index(drop=True)
    df["label_name"] = df["label"].map(HEALTHVER_TO_PROJECT)
    df["label_id"] = df["label_name"].map(LABELS.index)
    return df


def predict(model, tokenizer, df: pd.DataFrame, batch_size: int = 32, device: str = "cuda") -> np.ndarray:
    """Return an (n, 3) array of class probabilities, in LABELS order."""
    import torch

    claims, evidences = df["claim"].tolist(), df["evidence"].tolist()
    # Sort by length so batches pad less; restore order at the end.
    order = np.argsort([len(str(c)) + len(str(e)) for c, e in zip(claims, evidences)])
    probs = np.zeros((len(claims), len(LABELS)), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(claims), batch_size):
            idx = order[start:start + batch_size]
            enc = encode(tokenizer, model, [claims[i] for i in idx], [evidences[i] for i in idx], device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**enc).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return probs


def metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Accuracy, macro-F1, per-class report, confusion matrix and calibration (ECE)."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    # Expected calibration error, 10 equal-width bins.
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs((y_pred[mask] == y_true[mask]).mean() - conf[mask].mean())

    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "mean_confidence": float(conf.mean()),
        "ece": float(ece),
        "report": classification_report(
            y_true, y_pred, labels=list(range(len(LABELS))), target_names=LABELS, digits=4, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist(),
    }


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature that minimises log-loss on (logits, y)."""
    from scipy.optimize import minimize_scalar

    res = minimize_scalar(lambda log_t: nll(softmax(logits / np.exp(log_t)), y),
                          bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """95% bootstrap intervals for accuracy and macro-F1."""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    accs, f1s = [], []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        accs.append((y_true[i] == y_pred[i]).mean())
        f1s.append(f1_score(y_true[i], y_pred[i], average="macro"))
    return {
        "accuracy_95ci": [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))],
        "macro_f1_95ci": [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))],
    }


# NLI checkpoints name their classes entailment / neutral / contradiction, in
# their own order. These map onto this project's labels.
NLI_TO_LABEL = {"entailment": "supported", "contradiction": "contradicted", "neutral": "insufficient_evidence"}


def load_classifier(init: str, device: str = "cpu"):
    """
    Load a 3-class sequence classifier whose outputs are in LABELS order.

    A checkpoint already labelled with LABELS loads as is. An NLI checkpoint
    (entailment / neutral / contradiction) keeps its trained head, with the rows
    reordered so output i means LABELS[i]; passing id2label to from_pretrained
    alone would rename the outputs without moving the weights. Any other
    checkpoint gets a new, randomly initialised head.
    """
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(init)
    cfg = AutoConfig.from_pretrained(init)
    names = [str(cfg.id2label[i]).lower() for i in range(cfg.num_labels)] if cfg.num_labels == 3 else []
    kw = dict(num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    if names == LABELS:
        model = AutoModelForSequenceClassification.from_pretrained(init)
    elif sorted(names) == sorted(NLI_TO_LABEL):
        import torch
        model = AutoModelForSequenceClassification.from_pretrained(init)
        order = [names.index(n) for n in sorted(NLI_TO_LABEL, key=lambda n: LABELS.index(NLI_TO_LABEL[n]))]
        head = model.classifier if hasattr(model.classifier, "weight") else model.classifier.out_proj
        with torch.no_grad():
            head.weight.copy_(head.weight[order].clone())
            head.bias.copy_(head.bias[order].clone())
        model.config.id2label, model.config.label2id = kw["id2label"], kw["label2id"]
        # NLI models were trained on (premise, hypothesis) pairs: evidence first, claim second.
        # Saved with the checkpoint so every later load uses the same format.
        model.config.input_format = "pair"
    else:
        model = AutoModelForSequenceClassification.from_pretrained(init, ignore_mismatched_sizes=True, **kw)
    # Some checkpoints store fp16 weights; training uses fp32 weights with fp16 autocast.
    return tok, model.float().to(device)
