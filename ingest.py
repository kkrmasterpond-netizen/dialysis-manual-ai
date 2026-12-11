"""Build the search index from PDFs in ./manuals.

Run:  .venv/Scripts/python ingest.py
Re-run whenever you add/remove manuals. Device names come from manifest.json
(auto-created on first run; edit the "device" / "doc_type" fields if needed).
"""
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pymupdf

from search import EMBED_MODEL, tokenize

ROOT = Path(__file__).parent
MANUALS = ROOT / "manuals"
INDEX = ROOT / "index"
MANIFEST = ROOT / "manifest.json"

# filename keyword -> device label (first match wins; order matters)
DEVICE_RULES = [
    (r"5008S", "5008S"),
    (r"5008", "5008"),
    (r"4008S", "4008S"),
    (r"4008A", "4008A"),
    (r"4008", "4008"),
    (r"AquaUNO", "AquaUNO"),
    (r"AquaB ?plus", "AquaB plus"),
    (r"BCM", "BCM (Body Composition Monitor)"),
    (r"Silencia", "Silencia"),
    (r"multiFiltrate ?PRO", "multiFiltratePRO"),
    (r"sleep-?safe", "sleep•safe"),
    (r"MD Test", "MD Test"),
]


def guess(fname: str):
    device = next((lab for pat, lab in DEVICE_RULES if re.search(pat, fname, re.I)), Path(fname).stem)
    if re.search(r"_SM_|service", fname, re.I):
        doc_type = "Service Manual"
    elif re.search(r"_IFU_|instructions", fname, re.I):
        doc_type = "Instructions for Use"
    else:
        doc_type = "Manual"
    return device, doc_type


def load_manifest(files):
    man = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for f in files:
        if f.name not in man:
            d, t = guess(f.name)
            man[f.name] = {"device": d, "doc_type": t}
    man = {k: v for k, v in man.items() if (MANUALS / k).exists()}
    MANIFEST.write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    return man


def page_chunks(text: str, max_chars=2400, overlap=300):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    out, i = [], 0
    while i < len(text):
        out.append(text[i : i + max_chars])
        i += max_chars - overlap
    return out


def main():
    files = sorted(MANUALS.rglob("*.pdf"))
    man = load_manifest(files)
    chunks, low_text = [], []
    for f in files:
        rel = f.relative_to(MANUALS).as_posix()
        meta = man[f.name]
        doc = pymupdf.open(f)
        title = (doc.metadata or {}).get("title") or f.stem
        for pno in range(len(doc)):
            txt = doc[pno].get_text()
            if len(txt.strip()) < 40:
                low_text.append((rel, pno + 1))
                continue
            for c in page_chunks(txt):
                chunks.append({
                    "file": rel, "device": meta["device"], "doc_type": meta["doc_type"],
                    "title": title, "page": pno + 1, "text": c,
                })
        print(f"{meta['device']:<32} {meta['doc_type']:<22} {len(doc):4d} pages  {rel}")

    print(f"\n{len(chunks)} chunks; {len(low_text)} pages with no text (images/blank)")

    from fastembed import TextEmbedding
    model = TextEmbedding(EMBED_MODEL)
    texts = [f"{c['device']} {c['doc_type']}\n{c['text']}" for c in chunks]
    vecs = np.array(list(model.embed(texts, batch_size=64)), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9

    INDEX.mkdir(exist_ok=True)
    np.save(INDEX / "vectors.npy", vecs)
    with open(INDEX / "chunks.pkl", "wb") as fh:
        pickle.dump({"chunks": chunks, "tokens": [tokenize(t) for t in texts]}, fh)
    print("index saved ->", INDEX)


if __name__ == "__main__":
    main()
