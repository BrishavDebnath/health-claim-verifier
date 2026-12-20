"""
Train and evaluate on the real-data health claim dataset (data/v3).

    python benchmarks/train_v3.py --seed 0                         # train on all sources
    python benchmarks/train_v3.py --train-sources healthver --seed 0   # cross-source check
    python benchmarks/train_v3.py --train-sources pubhealth --seed 0

10% of the training rows are held out (stratified by label) to pick the best
epoch; claims are unique in v3, so no claim can sit on both sides. The test
set is scored once with the chosen epoch, overall, per source and on the
cancer subset. Writes results/v3/<tag>_metrics.json and predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd

from common import LABELS, ROOT, bootstrap_ci, config, encode, input_format, load_classifier, metrics, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="benchmarks/checkpoints/biobert-v1.1-base",
                    help="base weights (dmis-lab/biobert-v1.1; the local copy is the safetensors version)")
    ap.add_argument("--train-sources", default="healthver,pubhealth")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--name", default="", help="prefix for output names, e.g. deberta (default: none, i.e. BioBERT)")
    args = ap.parse_args()

    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sources = args.train_sources.split(",")
    tag = f"{args.name + '_' if args.name else ''}{'+'.join(sources)}_seed{args.seed}"

    full = pd.read_csv(ROOT / "data" / "v3" / "train.csv")
    full = full[full.source.isin(sources)].reset_index(drop=True)
    test = pd.read_csv(ROOT / "data" / "v3" / "test.csv")
    for d in (full, test):
        d["label_id"] = d["label"].map(LABELS.index)
    train, val = train_test_split(full, test_size=0.10, stratify=full["label"], random_state=args.seed)
    train, val = train.reset_index(drop=True), val.reset_index(drop=True)
    print(f"{tag}: train={len(train)} val={len(val)} test={len(test)}", train.label.value_counts().to_dict(), flush=True)

    init = str(ROOT / args.init) if (ROOT / args.init).is_dir() else args.init
    tok, model = load_classifier(init, device)

    # Class weights: the sources are imbalanced (PUBHEALTH has few 'unproven' claims).
    counts = np.bincount(train["label_id"], minlength=3)
    weights = torch.tensor(len(train) / (3 * np.maximum(counts, 1)), dtype=torch.float32, device=device)

    texts = list(range(len(train)))  # row indices; encode() builds the model's input format
    claims, evidences = train.claim.tolist(), train.evidence.tolist()
    print("input format:", input_format(model), flush=True)
    y_all = train["label_id"].to_numpy()
    steps = math.ceil(len(texts) / args.batch_size)
    total = steps * args.epochs
    nd = ("bias", "LayerNorm.weight")
    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in nd)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in nd)], "weight_decay": 0.0}], lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best, best_state, best_epoch, history = -1.0, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(texts)); run = 0.0
        for s in range(steps):
            idx = perm[s * args.batch_size:(s + 1) * args.batch_size]
            enc = encode(tok, model, [claims[i] for i in idx], [evidences[i] for i in idx], device)
            y = torch.tensor(y_all[idx], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y, weight=weights)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
            run += loss.item()
        vp = predict(model, tok, val, 64, device)
        vf1 = f1_score(val["label_id"], vp.argmax(1), average="macro")
        history.append({"epoch": epoch, "train_loss": run / steps, "val_macro_f1": float(vf1),
                        "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch}: loss={run / steps:.4f} val_macroF1={vf1:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if vf1 > best:
            best, best_epoch = vf1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    probs = predict(model, tok, test, 64, device)
    y = test["label_id"].to_numpy()
    out = {"tag": tag, "train_sources": sources, "seed": args.seed, "best_epoch": best_epoch, "history": history,
           "n_train": len(train), "hyperparameters": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                                                      "class_weights": weights.tolist(), "init": args.init}}
    subsets = {"all": np.ones(len(test), bool), "cancer": test.is_cancer.to_numpy()}
    for s in test.source.unique():
        subsets[s] = (test.source == s).to_numpy()
    for name, m in subsets.items():
        if m.sum() == 0:
            continue
        r = metrics(y[m], probs[m]); r.update(bootstrap_ci(y[m], probs[m].argmax(1)))
        r["n"] = int(m.sum())
        out[name] = r
    res = ROOT / "results" / "v3"; res.mkdir(parents=True, exist_ok=True)
    (res / f"{tag}_metrics.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    pred = test.copy(); pred["pred"] = [LABELS[i] for i in probs.argmax(1)]; pred["confidence"] = probs.max(1)
    pred.to_csv(res / f"{tag}_predictions.csv", index=False)
    if args.save:
        ck = ROOT / "benchmarks" / "checkpoints" / f"v3_{tag}"
        model.save_pretrained(ck); tok.save_pretrained(ck)
    for name in subsets:
        if name in out:
            r = out[name]
            print(f"TEST {tag} [{name}] n={r['n']} acc={r['accuracy']:.4f} macroF1={r['macro_f1']:.4f} "
                  f"{np.round(r['macro_f1_95ci'], 3)} ECE={r['ece']:.3f}")


if __name__ == "__main__":
    main()
