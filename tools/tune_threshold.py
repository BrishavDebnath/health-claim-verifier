"""
Derive SIMILARITY_THRESHOLD from the corpus instead of guessing it.

Method — leave-one-out retrieval. Every chunk in the store is used as a query
against the store with itself excluded. The similarity of the nearest OTHER
chunk is the best score a paraphrase of that chunk could plausibly achieve.
Real user claims are shorter and worded differently, so they score lower;
this sweep therefore gives an OPTIMISTIC bound. A threshold that already
rejects most retrievals here will reject essentially everything in production.

    python tools/tune_threshold.py

Writes results/threshold_sweep.csv.
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb                                            # noqa: E402
import config                                              # noqa: E402


def main():
    client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
    collection = client.get_collection(name=config.COLLECTION_NAME)
    n = collection.count()
    if n < 2:
        raise SystemExit("Need at least 2 chunks to sweep.")

    data = collection.get(include=["embeddings", "documents"])
    vectors = np.asarray(data["embeddings"], dtype=np.float32)
    print(f"Loaded {vectors.shape[0]} vectors of dimension {vectors.shape[1]}")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms

    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)              # exclude self-match

    best = sim.max(axis=1)
    order = np.sort(sim, axis=1)
    k = min(config.TOP_K_EVIDENCE, sim.shape[1] - 1)
    topk = order[:, -k:]

    print("\nNearest OTHER chunk, cosine similarity")
    print(f"  min {best.min():.3f} | 25th {np.percentile(best, 25):.3f} | "
          f"median {np.median(best):.3f} | 75th {np.percentile(best, 75):.3f} | "
          f"max {best.max():.3f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(config.RESULTS_DIR, "threshold_sweep.csv")

    print(f"\n{'thresh':>7} {'chunks w/ >=1 hit':>18} {'% of top-k kept':>16}")
    rows = []
    for t in np.arange(0.20, 0.91, 0.05):
        any_hit = float((best >= t).mean())
        kept = float((topk >= t).mean())
        rows.append({
            "threshold": round(float(t), 2),
            "frac_chunks_with_at_least_one_hit": round(any_hit, 4),
            "frac_topk_retrievals_kept": round(kept, 4),
        })
        print(f"{t:>7.2f} {any_hit * 100:>17.1f}% {kept * 100:>15.1f}%")

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    current = config.SIMILARITY_THRESHOLD
    at_current = float((best >= current).mean())
    print(f"\nConfigured SIMILARITY_THRESHOLD = {current:.2f}")
    print(f"  {at_current * 100:.1f}% of chunks retrieve at least one passage "
          f"at or above it (optimistic bound).")
    if at_current < 0.60:
        print("  WARNING: under 60% even in the best case. Real claims will "
              "mostly return no evidence. Consider lowering it.")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
