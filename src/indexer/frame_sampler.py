from __future__ import annotations
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from loguru import logger
from typing import Generator

@dataclass
class FrameSample:
    frame_idx: int
    timestamp_sec: float
    timestamp_str: str
    frame: np.ndarray
    video_path: str

def sec_to_hms(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"

class VideoFrameSampler:
    def __init__(self, video_path: str, cfg):
        self.video_path = Path(video_path)
        self.cfg = cfg
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration_sec = self.total_frames / self.fps
        logger.info(f"Video: {self.video_path.name} | {self.duration_sec:.1f}s | {self.fps:.1f}fps")

    def __del__(self):
        if hasattr(self, "_cap"):
            self._cap.release()

    def sample(self) -> Generator[FrameSample, None, None]:
        scene_frames = self._detect_scenes()
        if len(scene_frames) >= 5:
            logger.info(f"Scene detection: {len(scene_frames)} key frames")
            frames_to_use = scene_frames
        else:
            logger.info("Using uniform sampling")
            step = max(1, int(self.fps / self.cfg.uniform_fps))
            frames_to_use = list(range(0, self.total_frames, step))

        count = 0
        for idx in frames_to_use[:self.cfg.max_frames]:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self._cap.read()
            if not ok:
                continue
            ts = idx / self.fps
            yield FrameSample(idx, ts, sec_to_hms(ts), frame, str(self.video_path))
            count += 1
        logger.info(f"Sampled {count} frames")

    def _detect_scenes(self) -> list[int]:
        try:
            from scenedetect import open_video, SceneManager
            from scenedetect.detectors import ContentDetector
            video = open_video(str(self.video_path))
            sm = SceneManager()
            sm.add_detector(ContentDetector(threshold=self.cfg.scene_threshold))
            sm.detect_scenes(video, show_progress=False)
            return [s[0].get_frames() for s in sm.get_scene_list()]
        except Exception as e:
            logger.warning(f"Scene detection failed: {e}")
            return []
