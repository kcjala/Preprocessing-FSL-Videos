import os
import cv2
import json
import zipfile
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, Tuple
from datetime import datetime


@dataclass
class PreprocessConfig:
    input_video: str
    out_dir: str
    crop_box: Optional[Tuple[int, int, int, int]] = None
    template_image: Optional[str] = None
    normalize_lighting: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    max_frames: Optional[int] = None
    export_png: bool = False  # now optional, video export is the default


@dataclass
class VideoMetadata:
    input_video: str
    fps: float
    frame_count: int
    original_size: Tuple[int, int]
    crop_box: Optional[Tuple[int, int, int, int]]
    normalize_lighting: bool
    exported_frames: int
    output_video: str
    started_at: str
    finished_at: str


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_first_frame_preview(video_path: str, out_path: str):
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read first frame.")
    cv2.imwrite(out_path, frame)
    h, w = frame.shape[:2]
    return {"width": w, "height": h, "preview_path": out_path}


def apply_light_normalization(frame: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)


def preprocess_video(cfg: PreprocessConfig) -> VideoMetadata:
    ensure_dir(cfg.out_dir)

    cap = cv2.VideoCapture(cfg.input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg.input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    crop_box = cfg.crop_box
    started = datetime.utcnow().isoformat()
    max_frames = cfg.max_frames if cfg.max_frames is not None else total

    video_writer = None
    out_video_path = os.path.join(cfg.out_dir, "processed.mp4")
    count_exported = 0

    for i in range(min(total, max_frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        # apply crop
        if crop_box is not None:
            x, y, w_box, h_box = crop_box
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            w_box = max(1, min(w_box, width - x))
            h_box = max(1, min(h_box, height - y))
            frame = frame[y:y+h_box, x:x+w_box]

        # normalize lighting if enabled
        if cfg.normalize_lighting:
            frame = apply_light_normalization(frame, cfg.clahe_clip_limit, cfg.clahe_grid_size)

        # initialize writer with correct frame size (only once)
        if video_writer is None:
            frame_h, frame_w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(out_video_path, fourcc, fps, (frame_w, frame_h))
            if not video_writer.isOpened():
                # fallback to avi if mp4 fails
                out_video_path = os.path.join(cfg.out_dir, "processed.avi")
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                video_writer = cv2.VideoWriter(out_video_path, fourcc, fps, (frame_w, frame_h))
                if not video_writer.isOpened():
                    raise RuntimeError("Failed to initialize video writer for both MP4 and AVI.")

        video_writer.write(frame)
        count_exported += 1

    cap.release()
    if video_writer:
        video_writer.release()

    finished = datetime.utcnow().isoformat()

    meta = VideoMetadata(
        input_video=cfg.input_video,
        fps=float(fps),
        frame_count=total,
        original_size=(width, height),
        crop_box=crop_box,
        normalize_lighting=cfg.normalize_lighting,
        exported_frames=count_exported,
        output_video=out_video_path,
        started_at=started,
        finished_at=finished
    )

    with open(os.path.join(cfg.out_dir, "metadata.json"), "w") as f:
        json.dump(asdict(meta), f, indent=2)

    return meta


def zip_output_dir(out_dir: str, zip_path: str):
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(out_dir):
            for fname in files:
                fp = os.path.join(root, fname)
                arc = os.path.relpath(fp, start=os.path.dirname(out_dir))
                zf.write(fp, arc)
