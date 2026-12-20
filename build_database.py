"""
Rebuild the ChromaDB evidence store from the corpus files in config.CORPUS_PATHS
(corpus/corpus.jsonl, cancer; corpus/medlineplus.jsonl, general health).

This is the single source of truth for the vector database. The database
directory is disposable; this script regenerates it exactly.

    python build_database.py            # rebuild (refuses to clobber)
    python build_database.py --force    # delete existing DB and rebuild
    python build_database.py --no-chunk # ingest sentence-level, no merging

Why chunking matters: corpus.jsonl is sentence-level. A lone sentence such as
"Widespread metastases are the primary cause of death from cancer." is true but
useless as evidence for a specific claim. Sentences from the same source page
are merged into overlapping windows so retrieved evidence carries context.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import chromadb

import config


def load_corpus(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no} is not valid JSON — {exc}")
    if not records:
        raise SystemExit(f"{path} contained no records.")
    return records


def chunk_records(records, n_sentences, overlap):
    """
    Merge consecutive sentences into overlapping windows.

    Records are grouped by (source_url, source_type, topic) and, critically,
    only CONSECUTIVE records are merged — corpus.jsonl preserves the original
    page order, so consecutive records come from the same passage. Sentences
    from different pages are never merged together.
    """
    if n_sentences <= 1:
        return [dict(r, chunk_size=1) for r in records]

    step = n_sentences - overlap
    chunks, buffer = [], []

    def group_key(r):
        return (r.get("source_url", ""), r.get("source_type", ""), r.get("topic", ""))

    def flush(buf):
        if not buf:
            return
        for start in range(0, len(buf), step):
            window = buf[start:start + n_sentences]
            if not window:
                continue
            # Skip a trailing window fully contained in the previous one.
            if start > 0 and len(window) <= overlap:
                continue
            head = window[0]
            chunks.append({
                "text": " ".join(w["text"].strip() for w in window),
                "source_url": head.get("source_url", ""),
                "organization": head.get("organization", ""),
                "source_type": head.get("source_type", ""),
                "topic": head.get("topic", ""),
                # Editorial flags are per-sentence; keep any that fired in
                # this window so the UI can surface a caveat.
                "editorial_label": next(
                    (w["editorial_label"] for w in window if w.get("editorial_label")
                     and w["editorial_label"] != "verified"), ""),
                "chunk_size": len(window),
            })

    for record in records:
        if buffer and group_key(buffer[-1]) != group_key(record):
            flush(buffer)
            buffer = []
        buffer.append(record)
    flush(buffer)
    return chunks


def to_metadata(chunk):
    """Chroma metadata values must be str/int/float/bool — never None."""
    return {
        "source_url": chunk.get("source_url") or "",
        "organization": chunk.get("organization") or "",
        "source_type": chunk.get("source_type") or "",
        "topic": chunk.get("topic") or "",
        "editorial_label": chunk.get("editorial_label") or "",
        "chunk_size": int(chunk.get("chunk_size", 1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="delete an existing database directory first")
    parser.add_argument("--no-chunk", action="store_true",
                        help="ingest sentence-level without merging")
    args = parser.parse_args()

    db_dir = Path(config.CHROMA_DB_DIR)
    if db_dir.exists():
        if not args.force:
            raise SystemExit(
                f"{db_dir} already exists. Re-run with --force to rebuild it."
            )
        shutil.rmtree(db_dir)
        print(f"Removed existing database at {db_dir}")

    records = []
    for path in config.CORPUS_PATHS:
        part = load_corpus(path)
        print(f"Loaded {len(part)} source sentences from {path}")
        records.extend(part)

    if args.no_chunk:
        chunks = chunk_records(records, 1, 0)
        print("Chunking disabled — ingesting sentence-level.")
    else:
        chunks = chunk_records(records, config.CHUNK_SENTENCES, config.CHUNK_OVERLAP)
        print(f"Merged into {len(chunks)} chunks "
              f"({config.CHUNK_SENTENCES} sentences, {config.CHUNK_OVERLAP} overlap)")

    client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},   # retriever.py assumes cosine
    )

    ids = [f"chunk_{i:05d}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [to_metadata(c) for c in chunks]

    print("Embedding and indexing (first run downloads the embedding model)...")
    batch = 100
    for start in range(0, len(chunks), batch):
        stop = min(start + batch, len(chunks))
        collection.add(
            ids=ids[start:stop],
            documents=documents[start:stop],
            metadatas=metadatas[start:stop],
        )
        print(f"  indexed {stop}/{len(chunks)}")

    count = collection.count()
    if count != len(chunks):
        raise SystemExit(f"Index verification FAILED: expected {len(chunks)}, got {count}")

    # Round-trip check: the store must actually be queryable, not merely populated.
    probe = collection.query(query_texts=[documents[0]], n_results=1)
    if not probe["documents"][0]:
        raise SystemExit("Index verification FAILED: query returned nothing.")

    curated = sum(1 for m in metadatas if m["source_type"] == "curated")
    print(f"\nDone. {count} chunks indexed at {config.CHROMA_DB_DIR}")
    for org in sorted({m["organization"] for m in metadatas}):
        print(f"  {org:<45}: {sum(1 for m in metadatas if m['organization'] == org)}")
    if curated:
        print("\n  NOTE: curated chunks have no source_url. The app labels them\n"
              "  'Curated - uncited' in the evidence panel. Attaching real\n"
              "  citations to these is tracked in the README under Known Limits.")


if __name__ == "__main__":
    sys.exit(main())
