"""
Download the trained model weights (and optionally the evidence store) from the GitHub release.

    python tools/fetch_models.py            # the app's model (biobert_v3_model)
    python tools/fetch_models.py --store    # also the prebuilt evidence store
                                            # (instead of build_database.py)

Each archive is checked against its SHA-256 before it is unpacked. Folders
that already exist are left alone.
"""

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/BrishavDebnath/health-claim-verifier/releases/download/v1.0.0"

# folder name: (sha256 of <folder>.zip, file whose presence means "already there")
ASSETS = {
    "biobert_v3_model": ("3ba4fe71878204c01a17d872560a34845638449d773bb6f14fd081a650dd7b03",
                         "model.safetensors"),
    # chroma_db/ built by build_database.py from corpus/*.jsonl (9,015 chunks)
    "chroma_db": ("64b3b2743df03eb6198c0ead0ee833caae3ea19f958ce21c6812bab8082dd0fd",
                  "chroma.sqlite3"),
}
APP_MODEL = "biobert_v3_model"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> None:
    expected, marker = ASSETS[name]
    target = ROOT / name
    if (target / marker).is_file():
        print(f"{name}: already present, skipped")
        return
    archive = ROOT / f"{name}.zip.part"
    url = f"{RELEASE}/{name}.zip"
    print(f"{name}: downloading {url}")
    with urllib.request.urlopen(url) as resp, open(archive, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    actual = sha256(archive)
    if actual != expected:
        archive.unlink()
        raise RuntimeError(f"{name}: checksum mismatch ({actual}), archive deleted")
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            if not member.startswith(f"{name}/") or ".." in Path(member).parts:
                archive.unlink()
                raise RuntimeError(f"{name}: unexpected path in archive: {member}")
        zf.extractall(ROOT)
    archive.unlink()
    print(f"{name}: ready")


def ensure_app_assets() -> None:
    """What the app needs to start: its model and the evidence store."""
    for name in (APP_MODEL, "chroma_db"):
        fetch(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--store", action="store_true", help="also fetch the prebuilt evidence store")
    args = ap.parse_args()
    names = [APP_MODEL] + (["chroma_db"] if args.store else [])
    for name in names:
        fetch(name)


if __name__ == "__main__":
    main()
