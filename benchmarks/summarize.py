"""
Collect results/healthver/*_metrics.json into one table (mean +- std over seeds).

    python benchmarks/summarize.py
Writes results/healthver/summary.md and prints it.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from common import ROOT

OUT = ROOT / "results" / "healthver"

# Sarrouti et al., Findings of EMNLP 2021, Table 5 (HealthVer test, macro P/R/F1 and accuracy).
PUBLISHED = [
    ("BERT-base (published)", 73.54, 74.82),
    ("BioBERT (published)", 74.59, 76.52),
    ("SciBERT (published)", 77.21, 78.11),
    ("T5-base (published)", 79.60, 80.69),
]


def main() -> None:
    groups = defaultdict(list)
    for f in sorted(OUT.glob("*_metrics.json")):
        name = re.sub(r"_seed\d+$", "", f.name.replace("_metrics.json", ""))
        groups[name].append(json.loads(f.read_text(encoding="utf-8")))

    rows = ["| Model | Runs | Macro-F1 (%) | Accuracy (%) | ECE |", "|---|---:|---:|---:|---:|"]
    for name, runs in groups.items():
        f1 = np.array([r["macro_f1"] for r in runs]) * 100
        acc = np.array([r["accuracy"] for r in runs]) * 100
        ece = np.array([r["ece"] for r in runs])
        if len(runs) > 1:
            rows.append(f"| {name} | {len(runs)} | {f1.mean():.2f} ± {f1.std(ddof=1):.2f} | "
                        f"{acc.mean():.2f} ± {acc.std(ddof=1):.2f} | {ece.mean():.3f} |")
        else:
            lo, hi = (np.array(runs[0]["macro_f1_95ci"]) * 100)
            rows.append(f"| {name} | 1 | {f1[0]:.2f} (95% CI {lo:.1f}–{hi:.1f}) | {acc[0]:.2f} | {ece[0]:.3f} |")
    for name, f1, acc in PUBLISHED:
        rows.append(f"| {name} | – | {f1:.2f} | {acc:.2f} | – |")

    text = "\n".join(rows) + "\n"
    (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
