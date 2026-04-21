from __future__ import annotations
import hashlib
import time
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from loguru import logger
from tqdm import tqdm

from src.indexer.frame_sampler import VideoFrameSampler
from src.indexer.embedder import CLIPEmbedder
from src.indexer.vector_store import VectorStore

SUPPORTED = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

class IndexingPipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        cfg.index_dir.mkdir(parents=True, exist_ok=True)
        cfg.frames_dir.mkdir(parents=True, exist_ok=True)
        cfg.results_dir.mkdir(parents=True, exist_ok=True)
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = CLIPEmbedder(cfg)
        self.store = VectorStore(cfg)

    def video_id(self, path: Path) -> str:
        return hashlib.md5(str(path.resolve()).encode()).hexdigest()[:10]

    def is_indexed(self, path: Path) -> bool:
        vid = self.video_id(path)
        rows = self.store._db.execute(
            "SELECT 1 FROM videos WHERE video_id=?", (vid,)).fetchone()
        return rows is not None

    def index_video(self, video_path: str | Path, progress_cb=None) -> dict:
        video_path = Path(video_path)
        video_id = self.video_id(video_path)
        logger.info(f"Indexing {video_path.name}")

        sampler = VideoFrameSampler(str(video_path), self.cfg)
        start_id = self.store.ntotal()

        samples = []
        frame_rows = []
        total_est = min(int(sampler.duration_sec * self.cfg.uniform_fps), self.cfg.max_frames)

        for i, sample in enumerate(sampler.sample()):
            fp = self._save_thumbnail(sample, video_id)
            faiss_id = start_id + len(samples)
            frame_rows.append({
                "id": faiss_id,
                "video_path": str(video_path),
                "frame_idx": sample.frame_idx,
                "timestamp_sec": sample.timestamp_sec,
                "timestamp_str": sample.timestamp_str,
                "frame_path": str(fp),
                "video_id": video_id,
            })
            samples.append(sample)
            if progress_cb:
                pct = min(int((i+1) / max(total_est,1) * 50), 50)
                progress_cb(pct, f"Sampling frames... {i+1}")

        if not samples:
            raise ValueError("No frames could be sampled from this video")

        if progress_cb:
            progress_cb(55, "Generating embeddings...")

        t0 = time.perf_counter()
        embeddings = self.embedder.encode_frames(samples)
        embeddings = self.embedder.apply_temporal_context(embeddings)
        embed_time = time.perf_counter() - t0

        if progress_cb:
            progress_cb(85, "Building search index...")

        self.store.add_to_index(embeddings)
        self.store.insert_frames(frame_rows)
        self.store.insert_video({
            "video_id": video_id,
            "path": str(video_path),
            "duration_sec": sampler.duration_sec,
            "fps": sampler.fps,
            "indexed_at": datetime.utcnow().isoformat(),
            "frame_count": len(samples),
        })
        self.store.save()

        if progress_cb:
            progress_cb(100, "Done!")

        return {
            "video_id": video_id,
            "video": video_path.name,
            "frames": len(samples),
            "duration_sec": round(sampler.duration_sec, 1),
            "embed_fps": round(len(samples)/max(embed_time,0.001), 1),
        }

    def _save_thumbnail(self, sample, video_id: str) -> Path:
        out_dir = self.cfg.frames_dir / video_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{sample.frame_idx:08d}.jpg"
        if not out.exists():
            rgb = cv2.resize(sample.frame, (320, 180))
            cv2.imwrite(str(out), rgb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return out
