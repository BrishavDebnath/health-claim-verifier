"""
Fine-tune a 3-class checkpoint on HealthVer train and evaluate on HealthVer test.

Validation: 10% of HealthVer *train* claims, split by claim (GroupShuffleSplit),
so no claim appears in both train and validation. The best epoch is chosen on
validation macro-F1; the test set is scored once, with that epoch.

    python benchmarks/finetune_healthver.py --init benchmarks/checkpoints/biobert-v1.1-base --name base-biobert-5ep --epochs 5 --seed 0

Writes results/healthver/finetune_<name>_seed<k>_metrics.json and predictions.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from common import LABELS, ROOT, bootstrap_ci, config, encode, input_format, load_classifier, load_healthver, metrics, predict


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="benchmarks/checkpoints/biobert-v1.1-base",
                    help="local folder (relative to the project) or a Hugging Face model id")
    ap.add_argument("--name", default=None, help="short name for outputs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--save", action="store_true", help="keep the best checkpoint on disk")
    args = ap.parse_args()

    import torch
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupShuffleSplit
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    init = args.init
    if (ROOT / init).is_dir():
        init = str(ROOT / init)
    name = args.name or Path(args.init).name

    # ---- data -----------------------------------------------------------
    full = load_healthver("train")
    test = load_healthver("test")
    gss = GroupShuffleSplit(n_splits=1, test_size=args.val_frac, random_state=args.seed)
    tr_idx, va_idx = next(gss.split(full, groups=full["claim"]))
    train, val = full.iloc[tr_idx].reset_index(drop=True), full.iloc[va_idx].reset_index(drop=True)
    assert not set(train["claim"]) & set(val["claim"]), "claim leak between train and val"
    assert not set(full["claim"]) & set(test["claim"]), "claim leak between train and test"
    print(f"train={len(train)} val={len(val)} test={len(test)} | init={init} | seed={args.seed}")

    # ---- model ----------------------------------------------------------
    tokenizer, model = load_classifier(init, device)

    texts = list(range(len(train)))  # row indices; encode() builds the model's input format
    claims, evidences = train["claim"].tolist(), train["evidence"].tolist()
    print("input format:", input_format(model), flush=True)
    labels = train["label_id"].to_numpy()

    steps_per_epoch = math.ceil(len(texts) / args.batch_size)
    total = steps_per_epoch * args.epochs
    no_decay = ("bias", "LayerNorm.weight")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(len(texts))
        running = 0.0
        for step in range(steps_per_epoch):
            idx = perm[step * args.batch_size:(step + 1) * args.batch_size]
            enc = encode(tokenizer, model, [claims[i] for i in idx], [evidences[i] for i in idx], device)
            y = torch.tensor(labels[idx], device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()

        val_probs = predict(model, tokenizer, val, 64, device)
        val_f1 = f1_score(val["label_id"], val_probs.argmax(1), average="macro")
        val_acc = float((val_probs.argmax(1) == val["label_id"].to_numpy()).mean())
        history.append({"epoch": epoch, "train_loss": running / steps_per_epoch,
                        "val_accuracy": val_acc, "val_macro_f1": float(val_f1),
                        "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch}: loss={running / steps_per_epoch:.4f} val_acc={val_acc:.4f} "
              f"val_macroF1={val_f1:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

    model.load_state_dict(best_state)
    probs = predict(model, tokenizer, test, 64, device)
    y = test["label_id"].to_numpy()
    m = metrics(y, probs)
    m.update(bootstrap_ci(y, probs.argmax(1)))
    m.update({"init": args.init, "seed": args.seed, "best_epoch": best_epoch, "history": history,
              "hyperparameters": {"epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                                  "max_length": config.MAX_LENGTH, "val_frac": args.val_frac,
                                  "warmup": 0.1, "weight_decay": 0.01, "fp16": device == "cuda"}})

    out = ROOT / "results" / "healthver"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"finetune_{name}_seed{args.seed}"
    (out / f"{tag}_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    pred = test.copy()
    pred["pred"] = [LABELS[i] for i in probs.argmax(1)]
    pred["confidence"] = probs.max(1)
    pred.to_csv(out / f"{tag}_predictions.csv", index=False)

    if args.save:
        ck = ROOT / "benchmarks" / "checkpoints" / tag
        model.save_pretrained(ck)
        tokenizer.save_pretrained(ck)

    print(f"TEST {tag} | best_epoch={best_epoch} | accuracy={m['accuracy']:.4f} {np.round(m['accuracy_95ci'], 4)} "
          f"| macro-F1={m['macro_f1']:.4f} {np.round(m['macro_f1_95ci'], 4)} | ECE={m['ece']:.3f}")
    print(m["report"])


if __name__ == "__main__":
    main()
