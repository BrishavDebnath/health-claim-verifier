"""
One-command health check. Run this before `streamlit run app.py`.

    python verify.py

Reports exactly which stages are ready and which are not, in dependency order,
so a failure points at the thing that needs fixing rather than surfacing as a
stack trace inside the UI.
"""

import importlib
import json
import os
import subprocess
import sys

import config

OK, WARN, BAD = "  OK  ", " WARN ", " FAIL "
failures = []
warnings_ = []


def report(status, name, detail=""):
    print(f"[{status}] {name}" + (f"\n         {detail}" if detail else ""))
    if status == BAD:
        failures.append(name)
    elif status == WARN:
        warnings_.append(name)


def check_python():
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 9):
        report(BAD, "Python version", f"{major}.{minor} — need 3.9+")
    else:
        report(OK, "Python version", f"{major}.{minor}")


def check_packages():
    required = ["torch", "transformers", "chromadb", "lime",
                "sklearn", "numpy", "pandas", "streamlit"]
    missing = []
    versions = []
    for name in required:
        try:
            mod = importlib.import_module(name)
            versions.append(f"{name} {getattr(mod, '__version__', '?')}")
        except ImportError:
            missing.append(name)
    if missing:
        report(BAD, "Dependencies", f"missing: {', '.join(missing)} "
                                    "— run: pip install -r requirements.txt")
    else:
        report(OK, "Dependencies", " | ".join(versions))


def check_config():
    try:
        config.validate()
        report(OK, "Config", f"threshold {config.SIMILARITY_THRESHOLD:.2f}, "
                             f"top-k {config.TOP_K_EVIDENCE}, "
                             f"max_length {config.MAX_LENGTH}")
    except Exception as exc:                               # noqa: BLE001
        report(BAD, "Config", str(exc))


def check_gpu():
    try:
        import torch
        if torch.cuda.is_available():
            report(OK, "GPU", torch.cuda.get_device_name(0))
        else:
            report(WARN, "GPU", "not available — CPU works but LIME is slow. "
                                "Uncheck LIME in the sidebar if needed.")
    except Exception:                                      # noqa: BLE001
        report(WARN, "GPU", "could not query torch")


def check_corpus():
    missing = [p for p in config.CORPUS_PATHS if not os.path.exists(p)]
    if missing:
        report(BAD, "Corpus", f"missing {', '.join(missing)}")
        return
    rows = [json.loads(l) for p in config.CORPUS_PATHS
            for l in open(p, encoding="utf-8") if l.strip()]
    cited = sum(1 for r in rows if r.get("source_url"))
    report(OK, "Corpus", f"{len(rows)} sentences, {cited} cited, "
                         f"{len(rows) - cited} curated/uncited")


def check_database():
    if not os.path.isdir(config.CHROMA_DB_DIR):
        report(BAD, "Vector store", "not built — run: python build_database.py")
        return
    try:
        import chromadb
        client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)
        collection = client.get_collection(name=config.COLLECTION_NAME)
        count = collection.count()
        if count == 0:
            report(BAD, "Vector store", "empty — run: python build_database.py --force")
            return
        probe = collection.query(query_texts=["cancer treatment"], n_results=1)
        if not probe["documents"][0]:
            report(BAD, "Vector store", f"{count} chunks but queries return nothing")
            return
        distance = probe["distances"][0][0]
        report(OK, "Vector store", f"{count} chunks, query works "
                                   f"(top cosine similarity {1 - distance:.3f})")
    except Exception as exc:                               # noqa: BLE001
        report(BAD, "Vector store", str(exc))


def check_model():
    path = config.BIOBERT_MODEL_PATH
    if not os.path.isdir(path):
        report(BAD, "Model", f"{path} does not exist")
        return
    files = set(os.listdir(path))
    weights = files & {"model.safetensors", "pytorch_model.bin"}
    if not weights:
        report(BAD, "Model", "no weight file — see README, Setup step 1")
        return
    if "config.json" not in files:
        report(BAD, "Model", "config.json missing")
        return
    checkpoints = [f for f in files if f.startswith("checkpoint-")]
    total = sum(
        os.path.getsize(os.path.join(root, f))
        for root, _, fs in os.walk(path) for f in fs
    ) / (1024 ** 3)
    detail = f"{', '.join(sorted(weights))}, {total:.2f} GB"
    if checkpoints:
        report(WARN, "Model", detail + f" — {len(checkpoints)} optimizer "
                                       "checkpoint folder(s) present; run "
                                       "python tools/prune_model_dir.py")
    else:
        report(OK, "Model", detail)


def check_tests():
    for name in ("test_pipeline.py", "test_retrieval_integration.py"):
        script = os.path.join("tests", name)
        full = os.path.join(str(config.ROOT), "tests", name)
        if not os.path.exists(full):
            report(BAD, script, "missing")
            continue
        proc = subprocess.run([sys.executable, full], capture_output=True, text=True)
        last = [l for l in proc.stdout.strip().splitlines() if l.strip()]
        summary = last[-1] if last else "no output"
        report(OK if proc.returncode == 0 else BAD, script, summary)


def main():
    print("=" * 68)
    print("Health Claim Verifier — health check")
    print("=" * 68)
    check_python()
    check_packages()
    check_config()
    check_gpu()
    check_corpus()
    check_database()
    check_model()
    check_tests()

    print("=" * 68)
    if failures:
        print(f"{len(failures)} blocking issue(s): {', '.join(failures)}")
        print("Fix these before running the app.")
        return 1
    if warnings_:
        print(f"Ready, with {len(warnings_)} warning(s): {', '.join(warnings_)}")
    else:
        print("All checks passed.")
    print("\nStart the app with:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
