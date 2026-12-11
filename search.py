"""Hybrid retrieval: BM25 (exact words / alarm codes) + dense embeddings, fused with RRF."""
import os
import pickle
import re
from pathlib import Path

import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
INDEX = Path(__file__).parent / "index"


def tokenize(s: str):
    return re.findall(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]|[a-z0-9]", s.lower())


class Searcher:
    def __init__(self):
        from fastembed import TextEmbedding
        from rank_bm25 import BM25Okapi

        with open(INDEX / "chunks.pkl", "rb") as fh:
            d = pickle.load(fh)
        self.chunks = d["chunks"]
        self.bm25 = BM25Okapi(d.pop("tokens"))
        del d
        self.vecs = np.load(INDEX / "vectors.npy")
        self.model = TextEmbedding(EMBED_MODEL, cache_dir=os.environ.get("FASTEMBED_CACHE"), threads=1)
        self.files = {c["file"] for c in self.chunks}
        self.devices = sorted({c["device"] for c in self.chunks})
        self.dev_arr = np.array([c["device"] for c in self.chunks])

    def _embed_query(self, q):
        v = np.array(list(self.model.query_embed([q]))[0], dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def search(self, queries, devices=None, k=8, per_query=30):
        mask = np.ones(len(self.chunks), bool)
        if devices:
            mask = np.isin(self.dev_arr, list(devices))
            if not mask.any():
                mask[:] = True
        scores = {}
        for q in [q for q in queries if q and q.strip()]:
            bm = np.where(mask, self.bm25.get_scores(tokenize(q)), -1e9)
            de = np.where(mask, self.vecs @ self._embed_query(q), -1e9)
            for ranking in (np.argsort(-bm)[:per_query], np.argsort(-de)[:per_query]):
                for r, i in enumerate(ranking):
                    scores[int(i)] = scores.get(int(i), 0) + 1 / (60 + r)
        best = sorted(scores, key=scores.get, reverse=True)
        out, seen = [], set()
        for i in best:  # one chunk per page
            key = (self.chunks[i]["file"], self.chunks[i]["page"])
            if key in seen:
                continue
            seen.add(key)
            out.append(self.chunks[i])
            if len(out) >= k:
                break
        return out
