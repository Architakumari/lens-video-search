from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import torch

@dataclass
class Config:
    # Sampling
    sampling_strategy: str = "scene"
    uniform_fps: float = 1.0
    scene_threshold: float = 27.0
    max_frames: int = 1800

    # Temporal
    temporal_window: int = 3
    temporal_alpha: float = 0.5

    # CLIP
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"
    embed_dim: int = 512
    batch_size: int = 64
    use_fp16: bool = False

    # FAISS
    faiss_nlist: int = 100
    faiss_nprobe: int = 10

    # Paths
    index_dir: Path = Path("data/index")
    frames_dir: Path = Path("data/frames")
    results_dir: Path = Path("results")
    db_path: Path = Path("data/index/metadata.db")
    uploads_dir: Path = Path("data/uploads")

    # Query
    top_k: int = 10
    rerank_top_k: int = 20
    min_score: float = 0.20
    enable_rerank: bool = True

    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

CFG = Config()
