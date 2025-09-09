import os
import cv2
import json
import zipfile
import numpy as np
from dataclasses import dataclass, asdict
from typing import Optional, Tuple
from datetime import datetime
from ultralytics import YOLO


@dataclass
class PreprocessConfig:
    input_video: str
    out_dir: str
    crop_box: Optional[Tuple[int, int, int, int]] = None
    use_yolo: bool = False
    yolo_model: str = "yolov8n.pt"
    yolo_conf: float = 0.5
    normalize_lighting: bool = False
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    max_frames: Optional[int] = None
    export_png: bool = True
    export_video: bool = True          
    video_codec: str = "mp4v"          
    video_name: str = "processed.mp4"  


@dataclass
class VideoMetadata:
    input_video: str
    fps: float
    frame_count: int
    original_size: Tuple[int, int]
    crop_mode: str
    normalize_lighting: bool
    exported_frames: int
    output_dir: str
    export_format: str
    started_at: str
    finished_at: str
    video_file: Optional[str] = None   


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


def detect_and_crop(frame, model, conf=0.5):
    results = model(frame)[0]
    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy()

    if len(boxes) == 0:
        return frame

    person_idxs = [i for i, c in enumerate(classes) if int(c) == 0 and confs[i] >= conf]
    if not person_idxs:
        return frame

    best_idx = max(person_idxs, key=lambda i: boxes[i][0])
    x1, y1, x2, y2 = boxes[best_idx].astype(int)
    return frame[y1:y2, x1:x2]


def preprocess_video(cfg: PreprocessConfig) -> VideoMetadata:
    ensure_dir(cfg.out_dir)
    frames_dir = os.path.join(cfg.out_dir, "frames")
    ensure_dir(frames_dir)

    cap = cv2.VideoCapture(cfg.input_video)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {cfg.input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    crop_mode = "none"
    yolo_model = None
    if cfg.use_yolo:
        crop_mode = "YOLO"
        yolo_model = YOLO(cfg.yolo_model)
    elif cfg.crop_box is not None:
        crop_mode = "manual"

    video_writer = None
    video_path = None
    if cfg.export_video:
        video_path = os.path.join(cfg.out_dir, cfg.video_name)
        fourcc = cv2.VideoWriter_fourcc(*cfg.video_codec)
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))

    count_exported = 0
    started = datetime.utcnow().isoformat()
    max_frames = cfg.max_frames if cfg.max_frames is not None else total

    for i in range(min(total, max_frames)):
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        if cfg.use_yolo:
            frame = detect_and_crop(frame, yolo_model, cfg.yolo_conf)
        elif cfg.crop_box is not None:
            x, y, w, h = cfg.crop_box
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            w = max(1, min(w, width - x))
            h = max(1, min(h, height - y))
            frame = frame[y:y + h, x:x + w]

        if cfg.normalize_lighting:
            frame = apply_light_normalization(frame, cfg.clahe_clip_limit, cfg.clahe_grid_size)

        # save frames
        ext = "png" if cfg.export_png else "jpg"
        out_path = os.path.join(frames_dir, f"frame_{i:06d}.{ext}")
        if cfg.export_png:
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        count_exported += 1

        
        if video_writer:
            if (frame.shape[1], frame.shape[0]) != (width, height):
                frame = cv2.resize(frame, (width, height))
            video_writer.write(frame)

    cap.release()
    if video_writer:
        video_writer.release()

    finished = datetime.utcnow().isoformat()

    meta = VideoMetadata(
        input_video=cfg.input_video,
        fps=float(fps),
        frame_count=total,
        original_size=(width, height),
        crop_mode=crop_mode,
        normalize_lighting=cfg.normalize_lighting,
        exported_frames=count_exported,
        output_dir=cfg.out_dir,
        export_format="PNG" if cfg.export_png else "JPG",
        started_at=started,
        finished_at=finished,
        video_file=video_path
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
