"""
Evidence retrieval over the ChromaDB store.

Two changes matter relative to a naive top-k retriever:

1. Similarity is `1 - cosine_distance`, a real cosine similarity. The previous
   implementation used `1 / (1 + distance)`, which maps an unrelated document
   to 0.50 and makes every displayed relevance figure meaningless.

2. Retrieval is hybrid. A dense (embedding) pass runs alongside a Chroma
   full-text pass, and the union is re-scored by cosine similarity. Dense
   retrieval alone routinely misses exact drug names ("curcumin", "laetrile")
   when the claim phrases them differently ("turmeric").
"""

import re
from dataclasses import dataclass, field
from typing import List

import chromadb

import config

_STOPWORDS = {
    "about", "after", "against", "all", "also", "and", "any", "are", "been",
    "before", "being", "between", "both", "but", "can", "cause", "causes",
    "did", "does", "doing", "during", "each", "for", "from", "had", "has",
    "have", "having", "how", "into", "its", "may", "more", "most", "not",
    "one", "only", "other", "over", "same", "some", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this",
    "through", "two", "under", "until", "use", "very", "was", "were", "what",
    "when", "where", "which", "while", "who", "why", "will", "with", "would",
    "you", "your",
}


def _case_variants(term: str):
    """
    Chroma's `$contains` is a CASE-SENSITIVE substring match, so a lowercased
    query term silently misses differently-cased text. In this corpus that is
    not a corner case: "HPV" appears 12 times and never in lowercase, and
    "Curcumin" appears capitalised 3 times.

    Returns the distinct spellings worth querying for one term.
    """
    return list(dict.fromkeys([term, term.capitalize(), term.upper()]))


@dataclass
class Evidence:
    """One retrieved passage and everything the UI needs to display it."""
    text: str
    similarity: float                      # cosine similarity in [-1, 1]
    source_url: str = ""
    organization: str = ""
    source_type: str = ""
    editorial_label: str = ""
    retrieved_by: List[str] = field(default_factory=list)   # "dense" / "fts"

    @property
    def is_cited(self) -> bool:
        return bool(self.source_url)

    @property
    def citation(self) -> str:
        if self.source_url:
            return f"{self.organization or 'Source'} — {self.source_url}"
        return "Curated - uncited"


class FactRetriever:
    def __init__(self, chroma_path: str = None, collection_name: str = None,
                 embedding_function=None):
        """
        `embedding_function` is normally left as None so Chroma uses whatever
        the collection was built with. It exists so the test suite can inject
        a deterministic stub and exercise retrieval without a model download.
        """
        self.client = chromadb.PersistentClient(
            path=chroma_path or config.CHROMA_DB_DIR
        )
        try:
            kwargs = {"name": collection_name or config.COLLECTION_NAME}
            if embedding_function is not None:
                kwargs["embedding_function"] = embedding_function
            self.collection = self.client.get_collection(**kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Could not open collection "
                f"'{collection_name or config.COLLECTION_NAME}' at "
                f"'{chroma_path or config.CHROMA_DB_DIR}'.\n"
                f"Run `python build_database.py` first.\nUnderlying error: {exc}"
            ) from exc

        self.doc_count = self.collection.count()
        if self.doc_count == 0:
            raise RuntimeError(
                "The evidence collection is empty. Run `python build_database.py --force`."
            )

    # -- scoring ----------------------------------------------------------
    @staticmethod
    def distance_to_similarity(distance: float) -> float:
        """Cosine distance in [0, 2] -> cosine similarity in [-1, 1]."""
        return 1.0 - float(distance)

    # -- retrieval passes -------------------------------------------------
    def _dense(self, claim: str, n: int):
        res = self.collection.query(
            query_texts=[claim],
            n_results=min(n, self.doc_count),
            include=["documents", "metadatas", "distances"],
        )
        out = {}
        for cid, doc, meta, dist in zip(res["ids"][0],
                                        res["documents"][0],
                                        res["metadatas"][0],
                                        res["distances"][0]):
            out[cid] = {"sim": self.distance_to_similarity(dist),
                        "meta": meta or {}, "doc": doc}
        return out

    def _fts_terms(self, claim: str) -> List[str]:
        """Salient terms from the claim, preserving the user's own casing."""
        words = re.findall(r"[A-Za-z][A-Za-z\-]*", claim)
        return [w for w in words
                if len(w) >= config.HYBRID_MIN_TERM_LEN
                and w.lower() not in _STOPWORDS]

    def _fts(self, claim: str, n: int):
        """
        Full-text pass. Chroma's `$contains` takes a single substring, so each
        salient term is queried separately and the hits are unioned. FTS gives
        no distance, so hits are re-scored densely below.
        """
        hits = {}
        for term in self._fts_terms(claim):
            for variant in _case_variants(term):
                try:
                    res = self.collection.get(
                        where_document={"$contains": variant},
                        limit=n,
                        include=["documents", "metadatas"],
                    )
                except Exception:
                    continue                  # FTS unavailable — dense still works
                for cid, doc, meta in zip(res.get("ids") or [],
                                          res.get("documents") or [],
                                          res.get("metadatas") or []):
                    hits[cid] = {"doc": doc, "meta": meta or {}}
        return hits

    # Ceiling on how deep the re-scoring ranking goes. The whole corpus is
    # ranked whenever it fits under this, which it does for this project.
    _RESCORE_MAX_DEPTH = 2000

    def _rescore(self, claim: str, chunk_ids: List[str]):
        """
        Score FTS hits on the same cosine scale as the dense pass.

        The ranking depth must cover the ENTIRE collection. An earlier version
        capped it at 50, which silently discarded any full-text hit that dense
        search ranked below 50th — defeating the whole point of the hybrid
        pass, since those are exactly the chunks dense search is bad at.
        """
        if not chunk_ids:
            return {}
        depth = min(self.doc_count, self._RESCORE_MAX_DEPTH)
        res = self.collection.query(
            query_texts=[claim],
            n_results=depth,
            include=["distances"],
        )
        ranked = {cid: self.distance_to_similarity(dist)
                  for cid, dist in zip(res["ids"][0], res["distances"][0])}
        return {cid: ranked[cid] for cid in chunk_ids if cid in ranked}

    # -- public API -------------------------------------------------------
    def retrieve_evidence(self, claim: str, top_k: int = None,
                          threshold: float = None) -> List[Evidence]:
        """
        Return up to `top_k` passages with cosine similarity >= `threshold`,
        highest first. Returns [] when nothing clears the bar — callers must
        treat that as "no evidence", not as a weak prediction.
        """
        if not claim or not claim.strip():
            return []

        top_k = config.TOP_K_EVIDENCE if top_k is None else top_k
        threshold = config.SIMILARITY_THRESHOLD if threshold is None else threshold

        pool = {}
        for cid, entry in self._dense(claim, max(top_k * 4, 20)).items():
            pool[cid] = {"sim": entry["sim"], "meta": entry["meta"],
                         "doc": entry["doc"], "by": ["dense"]}

        if config.USE_HYBRID_SEARCH:
            fts_hits = self._fts(claim, config.HYBRID_FTS_CANDIDATES)
            new_ids = [c for c in fts_hits if c not in pool]
            for cid, sim in self._rescore(claim, new_ids).items():
                pool[cid] = {"sim": sim, "meta": fts_hits[cid]["meta"],
                             "doc": fts_hits[cid]["doc"], "by": ["fts"]}
            for cid in fts_hits:
                if cid in pool and "fts" not in pool[cid]["by"]:
                    pool[cid]["by"].append("fts")

        results = [
            Evidence(
                text=entry["doc"],
                similarity=entry["sim"],
                source_url=entry["meta"].get("source_url", ""),
                organization=entry["meta"].get("organization", ""),
                source_type=entry["meta"].get("source_type", ""),
                editorial_label=entry["meta"].get("editorial_label", ""),
                retrieved_by=entry["by"],
            )
            for entry in pool.values()
            if entry["sim"] >= threshold
        ]
        results.sort(key=lambda e: e.similarity, reverse=True)
        return results[:top_k]

    @staticmethod
    def quality_band(evidence: List[Evidence]) -> str:
        """HIGH / MEDIUM / LOW / NONE from mean similarity."""
        if not evidence:
            return "NONE"
        mean = sum(e.similarity for e in evidence) / len(evidence)
        if mean >= config.QUALITY_HIGH:
            return "HIGH"
        if mean >= config.QUALITY_MEDIUM:
            return "MEDIUM"
        return "LOW"
