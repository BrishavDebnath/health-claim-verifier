"""
End-to-end retrieval test against a real ChromaDB instance.

Uses a deterministic stub embedding function so it runs offline with no model
download. The stub returns hand-built unit vectors whose cosine similarities
are known exactly, which means the assertions below check real numbers rather
than "did it return something".

    python tests/test_retrieval_integration.py
"""

import math
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb                                            # noqa: E402
from chromadb.api.types import EmbeddingFunction           # noqa: E402

import config                                              # noqa: E402
from retriever import FactRetriever                        # noqa: E402

DIM = 8


def _unit(*components):
    vec = [0.0] * DIM
    for index, value in components:
        vec[index] = value
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# Cosine similarity to QUERY is engineered per document.
QUERY = "does curcumin cure cancer"
DOCS = {
    # exact axis match -> cosine 1.0
    "Curcumin cannot cure cancer in humans.": _unit((0, 1.0)),
    # 45 degrees -> cosine ~0.707
    "Turmeric shows promise only in laboratory research.": _unit((0, 1.0), (1, 1.0)),
    # ~0.447
    "Chemotherapy is an evidence-based cancer treatment.": _unit((0, 1.0), (2, 2.0)),
    # orthogonal -> cosine 0.0
    "Cervical cancer screening uses HPV testing.": _unit((3, 1.0)),
    # orthogonal, but contains the literal term for the FTS pass
    "A curcumin supplement may interact with blood thinners.": _unit((4, 1.0)),
    # orthogonal, UPPERCASE acronym — unreachable before the case-variant fix
    "HPV infection is a cause of cervical cancer.": _unit((5, 1.0)),
    # orthogonal, Capitalised term — also unreachable before the fix
    "Curcumin has not been shown to cure cancer in humans.": _unit((6, 1.0)),
}
VECTORS = dict(DOCS)
VECTORS[QUERY] = _unit((0, 1.0))


class StubEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        pass

    def __call__(self, input):                             # noqa: A002
        return [VECTORS.get(text, _unit((7, 1.0))) for text in input]

    @staticmethod
    def name():
        return "stub"


def build_store(path):
    client = chromadb.PersistentClient(path=path)
    collection = client.create_collection(
        name="test_collection",
        metadata={"hnsw:space": "cosine"},
        embedding_function=StubEmbeddingFunction(),
    )
    texts = list(DOCS)
    collection.add(
        ids=[f"d{i}" for i in range(len(texts))],
        documents=texts,
        embeddings=[DOCS[t] for t in texts],
        metadatas=[{
            "source_url": "https://example.org/a" if i % 2 == 0 else "",
            "organization": "NCI" if i % 2 == 0 else "author-curated",
            "source_type": "primary" if i % 2 == 0 else "curated",
            "topic": "", "editorial_label": "", "chunk_size": 1,
        } for i in range(len(texts))],
    )
    return collection


def run():
    tmp = tempfile.mkdtemp(prefix="chroma_test_")
    failures = []

    def check(name, condition, detail=""):
        if condition:
            print(f"PASS  {name}")
        else:
            print(f"FAIL  {name}: {detail}")
            failures.append(name)

    try:
        build_store(tmp)
        retriever = FactRetriever(
            chroma_path=tmp,
            collection_name="test_collection",
            embedding_function=StubEmbeddingFunction(),
        )

        check("store loads with expected size", retriever.doc_count == 7,
              f"got {retriever.doc_count}")

        # --- similarities are true cosines -----------------------------
        allhits = retriever.retrieve_evidence(QUERY, top_k=8, threshold=-1.0)
        sims = {h.text: h.similarity for h in allhits}
        top = "Curcumin cannot cure cancer in humans."
        mid = "Turmeric shows promise only in laboratory research."
        orth = "Cervical cancer screening uses HPV testing."

        check("identical vector scores 1.0", abs(sims[top] - 1.0) < 1e-4,
              f"got {sims[top]:.4f}")
        check("45-degree vector scores ~0.707", abs(sims[mid] - 0.7071) < 1e-3,
              f"got {sims[mid]:.4f}")
        check("orthogonal vector scores ~0.0 (not 0.5)",
              abs(sims[orth]) < 1e-3, f"got {sims[orth]:.4f}")

        # --- ordering ---------------------------------------------------
        check("results sorted by similarity descending",
              all(allhits[i].similarity >= allhits[i + 1].similarity
                  for i in range(len(allhits) - 1)))

        # --- threshold gating ------------------------------------------
        strict = retriever.retrieve_evidence(QUERY, top_k=8, threshold=0.60)
        check("threshold excludes everything below it",
              all(h.similarity >= 0.60 for h in strict), str([h.similarity for h in strict]))
        check("threshold keeps the qualifying passages", len(strict) == 2,
              f"got {len(strict)}")

        impossible = retriever.retrieve_evidence(QUERY, top_k=8, threshold=1.01)
        check("unreachable threshold returns empty list", impossible == [],
              f"got {len(impossible)}")

        # --- top_k ------------------------------------------------------
        limited = retriever.retrieve_evidence(QUERY, top_k=2, threshold=-1.0)
        check("top_k caps the result count", len(limited) == 2, f"got {len(limited)}")

        # --- hybrid FTS: uppercase acronym ------------------------------
        hpv = retriever.retrieve_evidence("does HPV cause cancer",
                                          top_k=8, threshold=-1.0)
        hpv_texts = [h.text for h in hpv]
        check("UPPERCASE acronym is reachable via FTS",
              "HPV infection is a cause of cervical cancer." in hpv_texts,
              str(hpv_texts))

        # --- hybrid FTS: capitalised term, queried in lowercase ---------
        cur = retriever.retrieve_evidence("is curcumin a cancer cure",
                                          top_k=8, threshold=-1.0)
        cur_texts = [h.text for h in cur]
        check("Capitalised term reachable from a lowercase query",
              "Curcumin has not been shown to cure cancer in humans." in cur_texts,
              str(cur_texts))

        # --- hybrid FTS -------------------------------------------------
        fts_doc = "A curcumin supplement may interact with blood thinners."
        check("hybrid pass surfaces exact-term match dense search ranks last",
              fts_doc in sims, "FTS document missing from pool")
        tagged = [h for h in allhits if h.text == fts_doc]
        check("FTS-retrieved document is tagged with its retrieval path",
              tagged and "fts" in tagged[0].retrieved_by,
              str(tagged[0].retrieved_by) if tagged else "not found")

        # --- no duplicates ---------------------------------------------
        check("hybrid merge does not duplicate documents",
              len({h.text for h in allhits}) == len(allhits))

        # --- metadata passthrough --------------------------------------
        cited = [h for h in allhits if h.is_cited]
        uncited = [h for h in allhits if not h.is_cited]
        check("citations pass through", len(cited) == 4, f"got {len(cited)}")
        check("uncited passages are labelled",
              all(h.citation == "Curated - uncited" for h in uncited))

        # --- quality bands ----------------------------------------------
        check("empty evidence maps to NONE",
              FactRetriever.quality_band([]) == "NONE")
        check("strong evidence maps to HIGH",
              FactRetriever.quality_band(strict) == "HIGH",
              FactRetriever.quality_band(strict))

        # --- degenerate input -------------------------------------------
        check("empty query returns empty list",
              retriever.retrieve_evidence("") == [])
        check("whitespace query returns empty list",
              retriever.retrieve_evidence("   ") == [])

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{'ALL PASSED' if not failures else str(len(failures)) + ' FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run())
