"""
Turn the MedlinePlus health-topic summaries into corpus records.

Source: MedlinePlus Health Topic XML, U.S. National Library of Medicine
(https://medlineplus.gov/xml.html). Health-topic summaries are U.S. government
work, not copyrighted; MedlinePlus asks for the credit "Source: MedlinePlus,
National Library of Medicine", which is the `organization` of every record and
is shown with every passage in the app. Only the <full-summary> text of English
topics is used. Linked third-party sites, encyclopedia articles, drug and
supplement monographs and images (some copyrighted) are not.

No text is generated or reworded. HTML tags are removed; each paragraph is split
into sentences; section headings are dropped; a list is joined to the sentence that introduces it
("Symptoms include: fever; cough; ...") so its items keep their context.
The closing attribution line naming the NIH institute is dropped.

    python -I tools/build_medlineplus_corpus.py data/external/medlineplus/mplus_topics_2026-12-19.xml

Writes corpus/medlineplus.jsonl (same fields as corpus/corpus.jsonl).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

from defusedxml import ElementTree as ET  # the XML is a download: refuse entity tricks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "corpus" / "medlineplus.jsonl"
ORG = "MedlinePlus, National Library of Medicine"

ABBREV = ["U.S.", "e.g.", "i.e.", "Dr.", "vs.", "etc.", "Mr.", "Mrs.", "Ms.", "St.", "No.", "approx."]
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")


class Blocks(HTMLParser):
    """Collect paragraph and list-item text; mark headings; skip <p class="attribution">."""

    def __init__(self):
        super().__init__()
        self.blocks, self.buf, self.kind, self.skip = [], [], None, False

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "li", "h3", "h4"):
            self._flush()
            self.kind = {"li": "li", "p": "p"}.get(tag, "h")
            self.skip = tag == "p" and ("class", "attribution") in attrs

    def handle_endtag(self, tag):
        if tag in ("p", "li", "h3", "h4", "ul", "ol"):
            self._flush()

    def handle_data(self, data):
        if not self.skip:
            self.buf.append(data)

    def _flush(self):
        text = re.sub(r"\s+", " ", "".join(self.buf)).strip()
        if text and not self.skip:
            self.blocks.append((self.kind or "p", text))
        self.buf, self.kind, self.skip = [], None, False

    def close(self):
        super().close()
        self._flush()


def sentences(text: str) -> list[str]:
    protected = text
    for i, a in enumerate(ABBREV):
        protected = protected.replace(a, f"\x00{i}\x00")
    out = []
    for s in SPLIT.split(protected):
        for i, a in enumerate(ABBREV):
            s = s.replace(f"\x00{i}\x00", a)
        s = s.strip()
        if len(s) >= 20:
            out.append(s)
    return out


def end(text: str) -> str:
    return text if text[-1:] in ".?!" else text + "."


def summary_units(html: str) -> list[str]:
    parser = Blocks()
    parser.feed(unescape(html) if "&lt;" in html else html)
    parser.close()
    units, i, blocks = [], 0, parser.blocks
    while i < len(blocks):
        kind, text = blocks[i]
        if kind == "h":  # section headings ("What causes X?") are not evidence
            i += 1
            continue
        if kind == "li":  # a list with no introducing sentence
            items = []
            while i < len(blocks) and blocks[i][0] == "li":
                items.append(blocks[i][1].rstrip(".;")); i += 1
            if len("; ".join(items)) >= 20:
                units.append(end("; ".join(items)))
            continue
        sents = sentences(text)
        i += 1
        if sents and text.endswith(":") and i < len(blocks) and blocks[i][0] == "li":
            items = []
            while i < len(blocks) and blocks[i][0] == "li":
                items.append(blocks[i][1].rstrip(".;")); i += 1
            joined = end(sents[-1] + " " + "; ".join(items))
            if len(joined) <= 700:
                sents[-1] = joined
            else:  # very long lists: keep items as their own units
                sents += [end(it) for it in items]
        units.extend(sents)
    return units


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("xml")
    args = ap.parse_args()

    root = ET.parse(args.xml).getroot()
    records, topics, seen = [], 0, set()
    for t in root.iter("health-topic"):
        if t.get("language") != "English":
            continue
        fs = t.find("full-summary")
        if fs is None or not (fs.text or "").strip():
            continue
        units = [u for u in summary_units(fs.text) if u not in seen]
        if not units:
            continue
        topics += 1
        for u in units:
            seen.add(u)  # the same sentence on several topic pages is kept once
            records.append({"text": u, "source_url": t.get("url"), "organization": ORG,
                            "source_type": "primary", "topic": t.get("title"), "editorial_label": ""})

    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    print(f"{topics} English topics -> {len(records)} sentences -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
