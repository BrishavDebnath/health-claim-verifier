"""
Inspect the evidence store and run diagnostic queries.

    python tools/inspect_db.py
    python tools/inspect_db.py "turmeric cures cancer" "laetrile works"

Replaces the earlier check_db.py / diagnose_database.py pair. Uses the same
`1 - distance` cosine similarity as retriever.py, so the numbers printed here
match what the app shows.
"""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb                                            # noqa: E402
import config                                              # noqa: E402
from retriever import FactRetriever                        # noqa: E402

DEFAULT_QUERIES = [
    "turmeric cures cancer",
    "chemotherapy is an evidence-based cancer treatment",
    "an alkaline diet prevents cancer",
    "HPV infection can cause cervical cancer",
    "laetrile is an effective cancer treatment",
]


def summarise():
    client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
    names = [c.name for c in client.list_collections()]
    print(f"Database : {config.CHROMA_DB_DIR}")
    print(f"Collections: {names}")

    collection = client.get_collection(name=config.COLLECTION_NAME)
    data = collection.get(include=["documents", "metadatas"])
    docs, metas = data["documents"], data["metadatas"]

    print(f"\nChunks: {len(docs)}")
    words = [len(d.split()) for d in docs]
    words.sort()
    print(f"Words per chunk — min {words[0]} | median {words[len(words) // 2]} "
          f"| max {words[-1]}")

    by_type = Counter(m.get("source_type", "?") for m in metas)
    by_org = Counter(m.get("organization", "?") for m in metas)
    print(f"By source_type : {dict(by_type)}")
    print(f"By organization: {dict(by_org)}")

    uncited = sum(1 for m in metas if not m.get("source_url"))
    print(f"Uncited chunks : {uncited}")

    dupes = [t for t, c in Counter(docs).items() if c > 1]
    print(f"Exact duplicate chunks: {len(dupes)}")


def probe(queries):
    retriever = FactRetriever()
    print("\n" + "=" * 78)
    print("DIAGNOSTIC QUERIES  (threshold "
          f"{config.SIMILARITY_THRESHOLD:.2f}, top-k {config.TOP_K_EVIDENCE})")
    print("=" * 78)
    for query in queries:
        print(f"\nQuery: {query!r}")
        hits = retriever.retrieve_evidence(query)
        if not hits:
            print("   NO EVIDENCE above threshold.")
            unfiltered = retriever.retrieve_evidence(query, threshold=-1.0)
            for h in unfiltered[:3]:
                print(f"   [below cutoff] {h.similarity:.3f}  {h.text[:110]}...")
            continue
        for h in hits:
            tag = h.organization or "curated"
            via = "+".join(h.retrieved_by)
            print(f"   {h.similarity:.3f}  [{tag}/{via}]  {h.text[:110]}...")


if __name__ == "__main__":
    summarise()
    probe(sys.argv[1:] or DEFAULT_QUERIES)
