from __future__ import annotations
import numpy as np
import torch
import open_clip
from PIL import Image
from loguru import logger
import time

class CLIPEmbedder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        logger.info(f"Loading CLIP {cfg.clip_model} on {self.device}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            cfg.clip_model, pretrained=cfg.clip_pretrained, device=self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(cfg.clip_model)
        self._dtype = torch.float16 if cfg.use_fp16 and "cuda" in cfg.device else torch.float32
        if self._dtype == torch.float16:
            self.model = self.model.half()
        logger.info("CLIP loaded")

    def encode_frames(self, samples) -> np.ndarray:
        all_emb = []
        for i in range(0, len(samples), self.cfg.batch_size):
            batch = samples[i:i+self.cfg.batch_size]
            tensors = torch.stack([
                self.preprocess(Image.fromarray(s.frame[:,:,::-1]))
                for s in batch
            ]).to(self.device, dtype=self._dtype)
            with torch.no_grad():
                feats = self.model.encode_image(tensors)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            all_emb.append(feats.float().cpu().numpy())
        return np.vstack(all_emb)

    def apply_temporal_context(self, embeddings: np.ndarray) -> np.ndarray:
        w = self.cfg.temporal_window
        alpha = self.cfg.temporal_alpha
        N = len(embeddings)
        smoothed = np.empty_like(embeddings)
        for i in range(N):
            ctx = embeddings[max(0,i-w):min(N,i+w+1)].mean(axis=0)
            blended = (1-alpha)*embeddings[i] + alpha*ctx
            smoothed[i] = blended / (np.linalg.norm(blended) + 1e-8)
        return smoothed

    def encode_text(self, query: str) -> np.ndarray:
        tokens = self.tokenizer([query]).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.float().cpu().numpy()
