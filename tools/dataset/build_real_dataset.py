"""
Build the real-data health claim dataset (v3). No text is generated or edited:
every claim, evidence passage and label comes from a public dataset.

Sources (put them in data/external/, see benchmarks/README.md):
  HealthVer  (Sarrouti et al. 2021, CC BY 4.0)  claims + evidence from scientific abstracts
  PUBHEALTH  (Kotonya & Toni 2020, MIT)         fact-checked claims + fact-check article text

Diversity rules (the dataset's requirement: entries must differ in meaning and wording):
  1. each claim text appears once (one claim-evidence pair per claim);
  2. an evidence passage may be shared by different claims (HealthVer pairs one abstract
     sentence with many different claims, each with its own label); --strict-evidence
     instead allows each passage once, which keeps only ~5% of HealthVer;
  3. no two claims are near-duplicates: semantic cosine >= SEM_MAX, or
     semantic >= SEM_PAIR and word-overlap (Jaccard) >= LEX_PAIR;
  4. a new evidence passage must not be a near-duplicate of a different accepted passage;
  5. test claims must not be near-duplicates of any training claim (same rule, SEM_TEST),
     and no evidence passage appears in both training and test: every passage in a
     source's test split is reserved for test, and training pairs that use one are dropped
     (with --strict-evidence, training is chosen first and test may not reuse its evidence).

HealthVer re-split (default, not with --strict-evidence): the official HealthVer split is not
evidence-disjoint (453 of its 465 test passages also occur in train), so the official split
would leave almost no HealthVer training data. Instead its train+test pairs are pooled;
each evidence passage is put in test with probability HV_EV_TEST and each claim with
probability HV_CLAIM_TEST (seeded), and a pair is kept only when its claim and evidence
fall on the same side. No claim and no passage then appears in both splits.

Which pair a claim keeps: in the default build the first in the seeded random order, so labels
follow each source's own mix; with --strict-evidence the rarest label is preferred (original v3).
Rows are visited in a fixed random order, so which member of a near-duplicate
group survives is arbitrary but reproducible.

Labels:  HealthVer Supports/Refutes/Neutral -> supported/contradicted/insufficient_evidence
         PUBHEALTH true/false/unproven      -> supported/contradicted/insufficient_evidence
         PUBHEALTH mixture and unlabelled rows are dropped (no single verdict).
PUBHEALTH evidence = the 3 article sentences most similar to the claim (TF-IDF),
in article order, skipping sentences that state the fact-checker's verdict.

    python tools/dataset/build_real_dataset.py
    python tools/dataset/build_real_dataset.py --strict-evidence --out data/v3_strict
Writes <out>/{train,test}.csv and <out>/build_report.json (default out: data/v3).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "v3"

SEM_MAX, SEM_PAIR, LEX_PAIR, SEM_TEST = 0.90, 0.80, 0.50, 0.80
SEED = 0
HV_EV_TEST, HV_CLAIM_TEST = 0.25, 0.15
HV_MAP = {"Supports": "supported", "Refutes": "contradicted", "Neutral": "insufficient_evidence"}
PH_MAP = {0: "contradicted", 2: "supported", 3: "insufficient_evidence"}  # 1 mixture, -1 unlabelled dropped
VERDICT = re.compile(r"\brating\b|our ruling|we rate|pants on fire|truth-o-meter|mostly (?:true|false)|"
                     r"half true|this claim is (?:true|false)|\bunproven\b|\bmixture\b|\bclaim:", re.I)
CANCER = re.compile(r"\bcancer|\btumou?r|\boncolog|\bcarcinogen|\bleukemia|\blymphoma|\bmelanoma|"
                    r"\bchemotherap|\bmetasta|\bmalignan|\bcarcinoma|\bsarcoma|\bmammogra|\bhpv\b", re.I)


def words(s: str) -> frozenset:
    return frozenset(w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ENGLISH_STOP_WORDS)


def top_sentences(text: str, claim: str, k: int = 3) -> str:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "")
             if 25 < len(s.strip()) < 400 and not VERDICT.search(s)]
    if not sents:
        return ""
    vec = TfidfVectorizer().fit(sents + [claim])
    sim = (vec.transform(sents) @ vec.transform([claim]).T).toarray().ravel()
    return " ".join(sents[i] for i in sorted(np.argsort(-sim)[:k]))


def resplit_healthver(df: pd.DataFrame) -> pd.DataFrame:
    hv, rest = df[df.source == "healthver"], df[df.source != "healthver"]
    rng = np.random.default_rng(SEED)
    ev = sorted(hv.evidence.unique()); cl = sorted(hv.claim.unique())
    ev_test = dict(zip(ev, rng.random(len(ev)) < HV_EV_TEST))
    cl_test = dict(zip(cl, rng.random(len(cl)) < HV_CLAIM_TEST))
    e, c = hv.evidence.map(ev_test), hv.claim.map(cl_test)
    hv = hv[e == c].assign(source_split=np.where(e[e == c], "test", "train"))
    return pd.concat([rest, hv], ignore_index=True)


def load_sources() -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        hv = pd.read_csv(EXT / "healthver" / f"{split}.csv")
        rows.append(pd.DataFrame({"source": "healthver", "source_split": split, "source_id": hv["id"].astype(str),
                                  "claim": hv["claim"], "evidence": hv["evidence"], "label": hv["label"].map(HV_MAP)}))
    for split in ("train", "validation", "test"):
        ph = pd.read_parquet(EXT / "pubhealth" / f"{split}.parquet")
        ph = ph[ph["label"].isin(PH_MAP)]
        ev = [top_sentences(t, c) for t, c in zip(ph["main_text"], ph["claim"])]
        rows.append(pd.DataFrame({"source": "pubhealth", "source_split": "test" if split == "test" else "train",
                                  "source_id": ph["claim_id"].astype(str), "claim": ph["claim"], "evidence": ev,
                                  "label": ph["label"].map(PH_MAP)}))
    df = pd.concat(rows, ignore_index=True)
    df["claim"] = df["claim"].astype(str).str.strip()
    df["evidence"] = df["evidence"].astype(str).str.strip()
    return df[(df.claim.str.len() > 10) & (df.evidence.str.len() > 20) & df.label.notna()].reset_index(drop=True)


class DiversityIndex:
    """Accepts a text only if it is not a near-duplicate of any text already accepted."""

    def __init__(self, embed):
        self.embed, self.E, self.W = embed, [], []

    def too_close(self, e: np.ndarray, w: frozenset, sem_max=SEM_MAX) -> bool:
        if not self.E:
            return False
        sims = np.stack(self.E) @ e
        if sims.max() >= sem_max:
            return True
        for j in np.where(sims >= SEM_PAIR)[0]:
            union = len(w | self.W[j])
            if union and len(w & self.W[j]) / union >= LEX_PAIR:
                return True
        return False

    def add(self, e, w):
        self.E.append(e)
        self.W.append(w)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-evidence", action="store_true", help="each evidence passage at most once (v3 strict)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)

    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    ef = DefaultEmbeddingFunction()

    def embed(texts):
        out = []
        for i in range(0, len(texts), 256):
            out.extend(ef(list(texts[i:i + 256])))
        E = np.asarray(out, dtype=np.float32)
        return E / np.linalg.norm(E, axis=1, keepdims=True)

    df = load_sources()
    if not args.strict_evidence:
        df = resplit_healthver(df)
    report = {"candidates": {f"{s}/{p}": int(n) for (s, p), n in df.groupby(["source", "source_split"]).size().items()}}
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    print("embedding", df.claim.nunique(), "claims and", df.evidence.nunique(), "evidence passages ...", flush=True)
    uc, ue = df.claim.unique(), df.evidence.unique()
    ce = dict(zip(uc, embed(uc)))
    ee = dict(zip(ue, embed(ue)))

    drops = Counter()

    def select(part: pd.DataFrame, claim_idx: DiversityIndex, ev_idx: DiversityIndex, banned_ev: set,
               train_claims: DiversityIndex | None) -> pd.DataFrame:
        # Strict (original v3): prefer the rarest label first. Default: keep the seeded random
        # order, so each source keeps its own label mix (rarest-first turned HealthVer into
        # 75% insufficient_evidence, a source->label shortcut).
        freq = part.label.value_counts()
        part = part.assign(_r=part.label.map(freq) if args.strict_evidence else 0).sort_values("_r", kind="stable")
        seen_c, seen_e, keep = set(), set(), []
        for i, r in part.iterrows():
            if r.claim in seen_c:
                drops["repeat claim"] += 1; continue
            if r.evidence in banned_ev:
                drops["evidence reserved for the other split"] += 1; continue
            shared = r.evidence in seen_e
            if shared and args.strict_evidence:
                drops["repeat evidence"] += 1; continue
            cw, ew = words(r.claim), words(r.evidence)
            if train_claims is not None and train_claims.too_close(ce[r.claim], cw, sem_max=SEM_TEST):
                drops["test claim too close to a training claim"] += 1; continue
            if claim_idx.too_close(ce[r.claim], cw):
                drops["near-duplicate claim"] += 1; continue
            if not shared and ev_idx.too_close(ee[r.evidence], ew):
                drops["near-duplicate evidence"] += 1; continue
            claim_idx.add(ce[r.claim], cw)
            if not shared:
                ev_idx.add(ee[r.evidence], ew)
            seen_c.add(r.claim); seen_e.add(r.evidence); keep.append(i)
        return part.loc[keep].drop(columns="_r")

    tr_c, tr_e = DiversityIndex(embed), DiversityIndex(embed)
    # Strict mode reproduces the original v3 build (train chosen first, test may not reuse its evidence).
    reserved = set() if args.strict_evidence else set(df.loc[df.source_split == "test", "evidence"])
    train = select(df[df.source_split == "train"], tr_c, tr_e, reserved, None)
    report["train_drops"] = dict(drops); drops.clear()
    te_c, te_e = DiversityIndex(embed), DiversityIndex(embed)
    test = select(df[df.source_split == "test"], te_c, te_e, set(train.evidence), tr_c)
    report["test_drops"] = dict(drops)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("test", test)):
        part = part.assign(is_cancer=part.claim.str.contains(CANCER) | part.evidence.str.contains(CANCER))
        part[["source", "source_split", "source_id", "claim", "evidence", "label", "is_cancer"]].to_csv(
            out_dir / f"{name}.csv", index=False)
        report[name] = {"rows": len(part),
                        "by_source": part.source.value_counts().to_dict(),
                        "by_label": part.label.value_counts().to_dict(),
                        "by_source_label": {f"{s}/{l}": int(n) for (s, l), n in part.groupby(["source", "label"]).size().items()},
                        "cancer_rows": int(part.is_cancer.sum()),
                        "unique_claims": int(part.claim.nunique()),
                        "unique_evidence": int(part.evidence.nunique()),
                        "max_claims_per_evidence": int(part.evidence.value_counts().max())}
    if not args.strict_evidence:
        report["healthver_resplit"] = {"HV_EV_TEST": HV_EV_TEST, "HV_CLAIM_TEST": HV_CLAIM_TEST}
    report["evidence_rule"] = "once" if args.strict_evidence else "shared across different claims"
    report["thresholds"] = {"SEM_MAX": SEM_MAX, "SEM_PAIR": SEM_PAIR, "LEX_PAIR": LEX_PAIR, "SEM_TEST": SEM_TEST,
                            "embedding": "chromadb DefaultEmbeddingFunction (all-MiniLM-L6-v2)"}
    (out_dir / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
