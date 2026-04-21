from __future__ import annotations
import re
import time
import json
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from loguru import logger

from src.indexer.embedder import CLIPEmbedder
from src.indexer.vector_store import VectorStore
from src.indexer.frame_sampler import FrameSample

@dataclass
class SearchResult:
    rank: int
    timestamp: str
    timestamp_sec: float
    score: float
    frame_path: str
    video_path: str
    video_name: str
    query: str

    def to_dict(self): return asdict(self)

class QueryEngine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.embedder = CLIPEmbedder(cfg)
        self.store = VectorStore(cfg)
        try:
            self.store.load()
            logger.info(f"Query engine ready — {self.store.ntotal()} frames")
        except FileNotFoundError:
            logger.warning("No index found yet")

    def ensure_loaded(self):
        if self.store._index is None:
            self.store.load()

    def search(self, query: str, top_k: int = None, time_range_str: str = None,
               video_filter: str = None, min_score: float = None) -> tuple[list[SearchResult], float]:
        self.ensure_loaded()
        top_k = top_k or self.cfg.top_k
        min_score = min_score if min_score is not None else self.cfg.min_score
        t0 = time.perf_counter()

        time_range = self._parse_time_range(time_range_str) if time_range_str else None
        subqueries = self._decompose(query)

        candidates: dict[int, dict] = {}
        for sq in subqueries:
            vec = self.embedder.encode_text(sq)
            fetch_k = self.cfg.rerank_top_k if self.cfg.enable_rerank else top_k
            hits = self.store.search(vec, top_k=fetch_k, time_range=time_range)
            for hit in hits:
                fid = hit["id"]
                if video_filter and video_filter not in hit.get("video_path",""):
                    continue
                if fid not in candidates or hit["score"] > candidates[fid]["score"]:
                    candidates[fid] = hit

        cands = sorted(candidates.values(), key=lambda x: x["score"], reverse=True)

        if self.cfg.enable_rerank and len(cands) > top_k:
            cands = self._rerank(query, cands)

        results = []
        for rank, c in enumerate(cands[:top_k], 1):
            if c["score"] < min_score:
                continue
            results.append(SearchResult(
                rank=rank,
                timestamp=c["timestamp_str"],
                timestamp_sec=c["timestamp_sec"],
                score=round(c["score"], 4),
                frame_path=c["frame_path"],
                video_path=c["video_path"],
                video_name=Path(c["video_path"]).name,
                query=query,
            ))

        latency = (time.perf_counter()-t0)*1000
        return results, latency

    def _rerank(self, query: str, candidates: list[dict]) -> list[dict]:
        qv = self.embedder.encode_text(query)
        valid, samples = [], []
        for c in candidates:
            img = cv2.imread(c["frame_path"])
            if img is None: continue
            valid.append(c)
            samples.append(FrameSample(c["frame_idx"], c["timestamp_sec"],
                                       c["timestamp_str"], img, c["video_path"]))
        if not samples: return candidates
        fv = self.embedder.encode_frames(samples)
        scores = (fv @ qv.T).squeeze()
        for i, c in enumerate(valid):
            c["score"] = float(scores[i]) if scores.ndim > 0 else float(scores)
        valid.sort(key=lambda x: x["score"], reverse=True)
        return valid

    def _decompose(self, query: str) -> list[str]:
        clean = re.sub(r'\b(after|before|between|from|at)\s+\d{1,2}[:\d]*\s*(am|pm)?\b', '', query, flags=re.IGNORECASE).strip()
        parts = [clean]
        for conj in [" and ", " with ", " carrying ", " holding ", " wearing ", " while "]:
            new = []
            for p in parts:
                if conj in p.lower():
                    sp = re.split(conj, p, flags=re.IGNORECASE, maxsplit=1)
                    subj = sp[0].split()[:3]
                    new.extend([sp[0].strip(), " ".join(subj + sp[1].strip().split())])
                else:
                    new.append(p)
            parts = new
        seen, res = set(), []
        for p in [query] + parts:
            k = p.strip().lower()
            if k and k not in seen:
                seen.add(k); res.append(p.strip())
        return res[:4]

    def _parse_time_range(self, s: str):
        def to_sec(t):
            m = re.match(r'^(\d{1,2})(?::(\d{2}))?(?:\s*(am|pm))?$', t.strip(), re.IGNORECASE)
            if not m: return 0.0
            h, mn, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
            if ap == "pm" and h < 12: h += 12
            if ap == "am" and h == 12: h = 0
            return h*3600 + mn*60
        m = re.match(r'(.+?)(?:\s*-\s*|\s+to\s+)(.+)', s, re.IGNORECASE)
        if m: return (to_sec(m.group(1)), to_sec(m.group(2)))
        m = re.match(r'after\s+(.+)', s, re.IGNORECASE)
        if m: return (to_sec(m.group(1)), float('inf'))
        m = re.match(r'before\s+(.+)', s, re.IGNORECASE)
        if m: return (0.0, to_sec(m.group(1)))
        return None

    def save_results(self, results: list[SearchResult], query: str) -> Path:
        out = self.cfg.results_dir / "results.json"
        existing = []
        if out.exists():
            try:
                with open(out) as f: existing = json.load(f)
            except: pass
        existing.append({"query": query, "results": [r.to_dict() for r in results]})
        with open(out, "w") as f: json.dump(existing, f, indent=2)
        return out
