from __future__ import annotations
import faiss
import numpy as np
import sqlite3
import time
from pathlib import Path
from loguru import logger

class VectorStore:
    def __init__(self, cfg):
        self.cfg = cfg
        cfg.index_dir.mkdir(parents=True, exist_ok=True)
        self._index = None
        self._db = sqlite3.connect(str(cfg.db_path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY,
                video_path TEXT, frame_idx INTEGER,
                timestamp_sec REAL, timestamp_str TEXT,
                frame_path TEXT, video_id TEXT
            )""")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS videos (
                video_id TEXT PRIMARY KEY, path TEXT,
                duration_sec REAL, fps REAL, indexed_at TEXT, frame_count INTEGER
            )""")
        self._db.commit()

    def build_index(self, embeddings: np.ndarray):
        D, N = embeddings.shape[1], embeddings.shape[0]
        if N < 50:
            self._index = faiss.IndexFlatIP(D)
        else:
            nlist = min(self.cfg.faiss_nlist, N // 5)
            q = faiss.IndexFlatIP(D)
            self._index = faiss.IndexIVFFlat(q, D, nlist, faiss.METRIC_INNER_PRODUCT)
            self._index.train(embeddings.astype(np.float32))
        self._index.add(embeddings.astype(np.float32))
        if hasattr(self._index, 'nprobe'):
            self._index.nprobe = self.cfg.faiss_nprobe
        logger.info(f"FAISS index: {self._index.ntotal} vectors")

    def add_to_index(self, embeddings: np.ndarray):
        if self._index is None:
            self.build_index(embeddings)
        else:
            self._index.add(embeddings.astype(np.float32))

    def save(self):
        faiss.write_index(self._index, str(self.cfg.index_dir / "faiss.index"))

    def load(self):
        p = self.cfg.index_dir / "faiss.index"
        if not p.exists():
            raise FileNotFoundError("No index found. Please index a video first.")
        self._index = faiss.read_index(str(p))
        if hasattr(self._index, 'nprobe'):
            self._index.nprobe = self.cfg.faiss_nprobe
        logger.info(f"Index loaded: {self._index.ntotal} vectors")

    def insert_frames(self, rows: list[dict]):
        self._db.executemany("""
            INSERT OR REPLACE INTO frames
            (id, video_path, frame_idx, timestamp_sec, timestamp_str, frame_path, video_id)
            VALUES (:id,:video_path,:frame_idx,:timestamp_sec,:timestamp_str,:frame_path,:video_id)
        """, rows)
        self._db.commit()

    def insert_video(self, row: dict):
        self._db.execute("""
            INSERT OR REPLACE INTO videos (video_id,path,duration_sec,fps,indexed_at,frame_count)
            VALUES (:video_id,:path,:duration_sec,:fps,:indexed_at,:frame_count)
        """, row)
        self._db.commit()

    def get_all_videos(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM videos").fetchall()
        cols = [d[0] for d in self._db.execute("SELECT * FROM videos LIMIT 0").description]
        return [dict(zip(cols, r)) for r in rows]

    def fetch_frames(self, ids: list[int]) -> list[dict]:
        ph = ",".join("?"*len(ids))
        rows = self._db.execute(f"SELECT * FROM frames WHERE id IN ({ph})", ids).fetchall()
        cols = [d[0] for d in self._db.execute("SELECT * FROM frames LIMIT 0").description]
        by_id = {r[0]: dict(zip(cols, r)) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def search(self, vec: np.ndarray, top_k: int = 10, time_range=None) -> list[dict]:
        if self._index is None:
            raise RuntimeError("Index not loaded")
        fetch_k = top_k * 5 if time_range else top_k
        t0 = time.perf_counter()
        scores, idxs = self._index.search(vec.astype(np.float32), fetch_k)
        ms = (time.perf_counter()-t0)*1000
        valid_ids = [int(i) for i in idxs[0] if i >= 0]
        score_map = {int(i): float(s) for i,s in zip(idxs[0], scores[0]) if i >= 0}
        rows = self.fetch_frames(valid_ids)
        if time_range:
            lo, hi = time_range
            rows = [r for r in rows if lo <= r["timestamp_sec"] <= hi]
        for r in rows:
            r["score"] = score_map.get(r["id"], 0.0)
        rows.sort(key=lambda x: x["score"], reverse=True)
        logger.debug(f"Search: {ms:.1f}ms, {len(rows[:top_k])} results")
        return rows[:top_k]

    def ntotal(self) -> int:
        return self._index.ntotal if self._index else 0

    def delete_video(self, video_id: str):
        self._db.execute("DELETE FROM frames WHERE video_id=?", (video_id,))
        self._db.execute("DELETE FROM videos WHERE video_id=?", (video_id,))
        self._db.commit()
