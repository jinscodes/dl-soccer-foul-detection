"""
pipeline.py — High-performance Soccer Foul clip download + preprocessing pipeline.
Optimised for Apple Silicon M4 Pro (48 GB Unified Memory).

Pipeline stages
───────────────
  Stage 1  [ThreadPoolExecutor]  yt-dlp segment download → data/clips/<id>.mp4
  Stage 2  [ThreadPoolExecutor]  PyAV in-memory decode   → numpy (T, H, W, 3)
  Stage 3  [Main thread / MPS]   Resize + normalise       → (T, C, H, W) fp16 tensor
  Stage 4  [Main thread]         Save manifest + .pt files

CSV schema (header required, start_t / end_t in seconds):
  clip_id, url, start_t, end_t, label

Usage:
  python scripts/pipeline.py --csv data/clips_template.csv
  python scripts/pipeline.py --csv data/clips_template.csv \\
      --size 448 --fps 25 --workers 6 --val_ratio 0.2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import numpy as np
import torch
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("pipeline")

# Suppress the duplicate-dylib warning that appears when both av and cv2
# are installed (they each bundle libavdevice). Harmless for this pipeline.
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

# ImageNet statistics — compatible with Video Swin Transformer / TimeSformer
# pretrained weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

_SENTINEL = None   # signals the MPS consumer that the queue is exhausted


# ── Config ───────────────────────────────────────────────────────────────────
@dataclass
class PipelineConfig:
    csv_path:       Path
    clips_dir:      Path  = Path("data/clips")
    processed_dir:  Path  = Path("data/processed")
    models_dir:     Path  = Path("models")
    frame_size:     int   = 448       # 224 or 448
    target_fps:     float = 25.0
    val_ratio:      float = 0.2
    dl_workers:     int   = 4         # download threads
    decode_workers: int   = 4         # decode threads
    jpeg_quality:   int   = 95        # only used if saving frames to disk
    save_frames:    bool  = False     # save JPEG frames alongside .pt tensors
    retries:        int   = 2
    seed:           int   = 42

    def __post_init__(self):
        for attr in ("clips_dir", "processed_dir", "models_dir"):
            getattr(self, attr).mkdir(parents=True, exist_ok=True)


# ── Data record ──────────────────────────────────────────────────────────────
@dataclass
class ClipRecord:
    clip_id:  str
    url:      str
    start_t:  float   # seconds
    end_t:    float   # seconds
    label:    str
    split:    str = "train"   # assigned by stratified split

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t

    @property
    def section_str(self) -> str:
        """yt-dlp --download-sections format: *HH:MM:SS.mmm-HH:MM:SS.mmm"""
        def fmt(s: float) -> str:
            h = int(s // 3600)
            m = int((s % 3600) // 60)
            sec = s % 60
            return f"{h:02d}:{m:02d}:{sec:06.3f}"
        return f"*{fmt(self.start_t)}-{fmt(self.end_t)}"


# ── CSV loader ────────────────────────────────────────────────────────────────
def load_csv(csv_path: Path, val_ratio: float, seed: int) -> List[ClipRecord]:
    import csv as _csv
    with open(csv_path, newline="") as f:
        rows = list(_csv.DictReader(f))

    records = [
        ClipRecord(
            clip_id=r["clip_id"].strip(),
            url=r["url"].strip(),
            start_t=float(r["start_t"]),
            end_t=float(r["end_t"]),
            label=r["label"].strip(),
        )
        for r in rows
    ]

    # Stratified train/val split per label class
    if len(records) >= 2:
        try:
            indices = list(range(len(records)))
            labels  = [r.label for r in records]
            train_idx, val_idx = train_test_split(
                indices, test_size=val_ratio, stratify=labels, random_state=seed
            )
            for i in val_idx:
                records[i].split = "val"
        except ValueError:
            # Too few samples per class to stratify — just use first N as val
            n_val = max(1, int(len(records) * val_ratio))
            for i in range(n_val):
                records[i].split = "val"

    return records


# ── Stage 1: Download ─────────────────────────────────────────────────────────
def _check_tools() -> None:
    missing = []
    if not shutil.which("ffmpeg"):
        missing.append("ffmpeg  (brew install ffmpeg)")
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        missing.append("yt-dlp  (pip install yt-dlp)")
    if missing:
        raise RuntimeError("Missing required tools:\n  " + "\n  ".join(missing))


def download_clip(record: ClipRecord, clips_dir: Path, retries: int = 2) -> Optional[Path]:
    """
    Download only the requested time segment via yt-dlp.
    Returns the output path, or None on failure.

    --download-sections tells yt-dlp (and the underlying ffmpeg muxer) to
    fetch only the byte range covering the segment — dramatically faster and
    smaller than a full download.
    --force-keyframes-at-cuts  re-encodes the boundary frames so the clip
    starts/ends at the exact timestamp rather than the nearest keyframe.
    """
    out_path = clips_dir / f"{record.clip_id}.mp4"
    if out_path.exists() and out_path.stat().st_size > 1024:
        log.debug("Cache hit  %s", record.clip_id)
        return out_path

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--quiet", "--no-warnings",
        "--format", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "--download-sections", record.section_str,
        "--force-keyframes-at-cuts",
        "--no-playlist",
        "--output", str(out_path),
        record.url,
    ]

    for attempt in range(1, retries + 2):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if res.returncode == 0 and out_path.exists() and out_path.stat().st_size > 1024:
                return out_path
            log.warning("yt-dlp attempt %d failed [%s]: %s",
                        attempt, record.clip_id, res.stderr[-300:].strip())
        except subprocess.TimeoutExpired:
            log.warning("Timeout on attempt %d [%s]", attempt, record.clip_id)
        if attempt <= retries:
            time.sleep(2 ** attempt)

    log.error("Download failed: %s  %s", record.clip_id, record.url)
    return None


# ── Stage 2: In-memory frame decode ──────────────────────────────────────────
def decode_frames(
    video_path: Path,
    target_fps: float,
) -> Optional[np.ndarray]:
    """
    Decode video entirely in memory using PyAV (no per-frame disk I/O).

    Returns ndarray of shape (T, H, W, 3) uint8, or None on failure.

    How memory-efficiency is achieved:
      • av.open() streams packets; individual frames are decoded one at a time
        and immediately appended — no full-video buffer is held.
      • Frame-skip logic avoids decoding frames we won't use (pts arithmetic).
      • The returned array is the only allocation proportional to clip length.
    """
    frames: List[np.ndarray] = []

    try:
        container = av.open(str(video_path))
        stream = container.streams.video[0]

        src_fps = float(stream.average_rate or stream.base_rate or 25)
        # Skip ratio: take 1 frame every `interval` source frames
        interval = max(1, round(src_fps / target_fps))

        stream.codec_context.skip_frame = "NONREF"  # skip B-frames for speed

        src_idx = 0
        for packet in container.demux(stream):
            for frame in packet.decode():
                if src_idx % interval == 0:
                    # to_ndarray() returns (H, W, 3) RGB uint8 — zero-copy
                    frames.append(frame.to_ndarray(format="rgb24"))
                src_idx += 1

        container.close()

    except Exception as exc:
        log.error("Decode failed [%s]: %s", video_path.name, exc)
        return None

    if not frames:
        log.warning("0 frames decoded from %s", video_path.name)
        return None

    return np.stack(frames, axis=0)   # (T, H, W, 3)


# ── Stage 3: MPS preprocessing ───────────────────────────────────────────────
class MPSPreprocessor:
    """
    Resize + normalise a numpy (T, H, W, 3) uint8 array on MPS.

    Output: torch.Tensor (T, C, H, W) float16  on CPU (ready to save as .pt).

    Why MPS?
      Resize via bilinear interpolation is a GPU-native op. With 48 GB unified
      memory there is no PCIe transfer cost — the MPS tensor shares the same
      physical DRAM as the numpy array, so the copy in is near-free.

    Why float16?
      Halves the .pt file size (~380 MB → ~190 MB for a 250-frame 448×448 clip)
      with no loss meaningful for visual features.
    """

    def __init__(self, size: int, device: torch.device):
        self.size   = size
        self.device = device
        # Pre-allocate mean/std on device once
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self._std  = torch.tensor(IMAGENET_STD,  device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, frames_np: np.ndarray) -> torch.Tensor:
        """
        frames_np : (T, H, W, 3) uint8
        returns   : (T, 3, H, W) float16 on CPU
        """
        # (T, H, W, 3) uint8  →  (T, 3, H, W) float32 on MPS
        t = torch.from_numpy(frames_np)           # zero-copy share
        t = t.permute(0, 3, 1, 2).float() / 255.0
        t = t.to(self.device, non_blocking=True)

        # Resize every frame: (T, 3, H, W)
        # TF.resize accepts a 4-D batch tensor in torchvision ≥ 0.17
        t = TF.resize(t, [self.size, self.size],
                      interpolation=TF.InterpolationMode.BILINEAR,
                      antialias=True)

        # Normalise (broadcast over T)
        t = (t - self._mean) / self._std

        return t.half().cpu()     # float16, moved back to CPU for saving


# ── Stage 4: Save tensor + optional frames ───────────────────────────────────
def save_output(
    tensor: torch.Tensor,
    record: ClipRecord,
    processed_dir: Path,
    clips_dir: Path,
    save_frames: bool,
    jpeg_quality: int,
) -> dict:
    """
    Saves:
      processed_dir/<split>/<label>/<clip_id>.pt   — (T, C, H, W) fp16 tensor
      processed_dir/<split>/<label>/<clip_id>/     — JPEG frames (optional)
    Returns a manifest entry dict.
    """
    out_dir = processed_dir / record.split / record.label
    out_dir.mkdir(parents=True, exist_ok=True)

    pt_path = out_dir / f"{record.clip_id}.pt"
    torch.save(tensor, pt_path)

    if save_frames:
        import cv2 as _cv2
        frames_dir = out_dir / record.clip_id
        frames_dir.mkdir(exist_ok=True)
        # tensor is (T, C, H, W) float16 — convert back for JPEG
        frames_np = (
            (tensor.float() * torch.tensor(IMAGENET_STD).view(1, 3, 1, 1) +
             torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            .clamp(0, 1)
            .mul(255)
            .byte()
            .permute(0, 2, 3, 1)   # (T, H, W, C)
            .numpy()
        )
        params = [_cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        for i, frame in enumerate(frames_np):
            bgr = _cv2.cvtColor(frame, _cv2.COLOR_RGB2BGR)
            _cv2.imwrite(str(frames_dir / f"frame_{i:05d}.jpg"), bgr, params)

    T, C, H, W = tensor.shape
    return {
        "clip_id":    record.clip_id,
        "label":      record.label,
        "split":      record.split,
        "pt_path":    str(pt_path.relative_to(processed_dir)),
        "frames":     T,
        "shape":      [T, C, H, W],
        "dtype":      str(tensor.dtype),
        "duration_s": record.duration,
        "url":        record.url,
        "start_t":    record.start_t,
        "end_t":      record.end_t,
    }


# ── Pipeline orchestrator ────────────────────────────────────────────────────
class DataPipeline:
    """
    Coordinates all four stages.

    Threading model
    ───────────────
    • Stage 1 (download) runs in a ThreadPoolExecutor — network I/O releases
      the GIL so N threads truly run concurrently.
    • Stage 2 (decode) runs in a second ThreadPoolExecutor — PyAV releases
      the GIL during packet demux/decode.
    • Stage 3+4 (MPS preprocess + save) run on the main thread, consuming
      from a bounded Queue fed by stage-2 threads.
      → MPS must NOT be called from a forked/spawned child process on macOS.
        Using the main thread avoids that restriction entirely.

    Queue is bounded (maxsize = decode_workers × 2) to apply back-pressure
    and cap in-flight numpy arrays, limiting peak RAM usage.
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.device = (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cpu")
        )
        self.preprocessor = MPSPreprocessor(cfg.frame_size, self.device)
        log.info("MPS device: %s", self.device)

    # ── Public entry point ──────────────────────────────────────────────────
    def run(self, records: List[ClipRecord]) -> List[dict]:
        log.info("Starting pipeline: %d clips | size=%d | fps=%.0f | workers=%d+%d",
                 len(records), self.cfg.frame_size, self.cfg.target_fps,
                 self.cfg.dl_workers, self.cfg.decode_workers)

        # Phase 1: download all clips
        clip_paths = self._phase_download(records)

        # Phase 2+3+4: decode → MPS preprocess → save
        manifest = self._phase_decode_and_preprocess(records, clip_paths)

        return manifest

    # ── Phase 1 ─────────────────────────────────────────────────────────────
    def _phase_download(
        self, records: List[ClipRecord]
    ) -> Dict[str, Optional[Path]]:
        log.info("[Phase 1] Downloading %d clips (workers=%d)…",
                 len(records), self.cfg.dl_workers)
        results: Dict[str, Optional[Path]] = {}

        with ThreadPoolExecutor(max_workers=self.cfg.dl_workers) as pool:
            future_map = {
                pool.submit(
                    download_clip, rec, self.cfg.clips_dir, self.cfg.retries
                ): rec.clip_id
                for rec in records
            }
            with tqdm(total=len(future_map), desc="Download", unit="clip",
                      colour="cyan") as pbar:
                for fut in as_completed(future_map):
                    clip_id = future_map[fut]
                    results[clip_id] = fut.result()
                    status = "✓" if results[clip_id] else "✗"
                    pbar.set_postfix(last=f"{status} {clip_id}")
                    pbar.update(1)

        ok = sum(1 for v in results.values() if v is not None)
        log.info("[Phase 1] Done  %d/%d downloaded", ok, len(records))
        return results

    # ── Phase 2+3+4 ─────────────────────────────────────────────────────────
    def _phase_decode_and_preprocess(
        self,
        records:     List[ClipRecord],
        clip_paths:  Dict[str, Optional[Path]],
    ) -> List[dict]:
        """
        Producer (threads): decode → numpy → queue
        Consumer (main):    numpy → MPS → .pt
        """
        log.info("[Phase 2+3] Decode → MPS preprocess → save…")

        q: queue.Queue = queue.Queue(
            maxsize=self.cfg.decode_workers * 2  # back-pressure
        )
        manifest: List[dict] = []
        errors:   List[str]  = []

        # ── Producer ──────────────────────────────────────────────────────
        valid_records = [r for r in records if clip_paths.get(r.clip_id)]

        def _decode_worker(rec: ClipRecord) -> None:
            path = clip_paths[rec.clip_id]
            frames = decode_frames(path, self.cfg.target_fps)
            # blocks if queue is full (back-pressure from slow MPS consumer)
            q.put((rec, frames))

        producer_pool = ThreadPoolExecutor(max_workers=self.cfg.decode_workers)
        futures = [producer_pool.submit(_decode_worker, rec)
                   for rec in valid_records]

        # Background thread drains futures and sends sentinel when done
        def _sentinel_watcher():
            for fut in as_completed(futures):
                exc = fut.exception()
                if exc:
                    log.error("Decode thread error: %s", exc)
            producer_pool.shutdown(wait=False)
            q.put(_SENTINEL)

        threading.Thread(target=_sentinel_watcher, daemon=True).start()

        # ── Consumer (main thread / MPS) ───────────────────────────────────
        with tqdm(total=len(valid_records), desc="Preprocess", unit="clip",
                  colour="green") as pbar:
            while True:
                item = q.get()
                if item is _SENTINEL:
                    break

                rec, frames_np = item
                if frames_np is None:
                    errors.append(rec.clip_id)
                    pbar.set_postfix(status=f"✗ {rec.clip_id}")
                    pbar.update(1)
                    continue

                try:
                    tensor = self.preprocessor(frames_np)
                    del frames_np   # free numpy array immediately

                    entry = save_output(
                        tensor, rec,
                        self.cfg.processed_dir,
                        self.cfg.clips_dir,
                        self.cfg.save_frames,
                        self.cfg.jpeg_quality,
                    )
                    manifest.append(entry)
                    pbar.set_postfix(
                        label=rec.label,
                        frames=entry["frames"],
                        split=rec.split,
                    )
                except Exception as exc:
                    log.error("Preprocess/save failed [%s]: %s", rec.clip_id, exc)
                    errors.append(rec.clip_id)
                finally:
                    pbar.update(1)

        if errors:
            log.warning("[Phase 2+3] Failed clips: %s", errors)
        log.info("[Phase 2+3] Done  %d/%d processed", len(manifest), len(valid_records))
        return manifest


# ── Summary + manifest ───────────────────────────────────────────────────────
def print_summary(manifest: List[dict], processed_dir: Path) -> None:
    total_frames = sum(e["frames"] for e in manifest)
    by_label: Dict[str, int] = {}
    by_split: Dict[str, int] = {}
    for e in manifest:
        by_label[e["label"]] = by_label.get(e["label"], 0) + 1
        by_split[e["split"]] = by_split.get(e["split"], 0) + 1

    print("\n" + "─" * 52)
    print(f"  Clips processed  : {len(manifest)}")
    print(f"  Total frames     : {total_frames:,}")
    if manifest:
        s = manifest[0]["shape"]
        dtype = manifest[0]["dtype"]
        print(f"  Tensor shape     : ({s[0]}, {s[1]}, {s[2]}, {s[3]})  {dtype}")
    print(f"  Label counts     : {by_label}")
    print(f"  Split counts     : {by_split}")
    print(f"  Output root      : {processed_dir}")
    print("─" * 52 + "\n")


def save_manifest(manifest: List[dict], processed_dir: Path) -> Path:
    path = processed_dir / "manifest.json"
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info("Manifest saved → %s", path)
    return path


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Soccer foul clip download + preprocessing pipeline (MPS-optimised)"
    )
    p.add_argument("--csv",         default="data/clips_template.csv",
                   help="Input CSV (clip_id, url, start_t, end_t, label)")
    p.add_argument("--clips_dir",   default="data/clips")
    p.add_argument("--out_dir",     default="data/processed")
    p.add_argument("--size",        type=int, default=448, choices=[224, 448],
                   help="Frame size in pixels (448 recommended for Swin/TimeSformer)")
    p.add_argument("--fps",         type=float, default=25.0,
                   help="Target frames per second to extract")
    p.add_argument("--val_ratio",   type=float, default=0.2,
                   help="Validation fraction (stratified by label)")
    p.add_argument("--dl_workers",  type=int, default=4,
                   help="Download threads")
    p.add_argument("--dec_workers", type=int, default=4,
                   help="Decode threads")
    p.add_argument("--save_frames", action="store_true",
                   help="Also write JPEG frames alongside .pt tensors")
    p.add_argument("--dry_run",     action="store_true",
                   help="Parse CSV and print plan — no downloads")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _check_tools()

    cfg = PipelineConfig(
        csv_path=Path(args.csv),
        clips_dir=Path(args.clips_dir),
        processed_dir=Path(args.out_dir),
        frame_size=args.size,
        target_fps=args.fps,
        val_ratio=args.val_ratio,
        dl_workers=args.dl_workers,
        decode_workers=args.dec_workers,
        save_frames=args.save_frames,
        seed=args.seed,
    )

    records = load_csv(cfg.csv_path, cfg.val_ratio, cfg.seed)
    log.info("Loaded %d clips from %s", len(records), cfg.csv_path)

    # Distribution preview
    by_label: Dict[str, int] = {}
    by_split: Dict[str, int] = {}
    for r in records:
        by_label[r.label] = by_label.get(r.label, 0) + 1
        by_split[r.split] = by_split.get(r.split, 0) + 1
    log.info("  Labels : %s", by_label)
    log.info("  Splits : %s", by_split)
    log.info("  Device : %s | size=%d | fps=%.0f",
             "MPS" if torch.backends.mps.is_available() else "CPU",
             cfg.frame_size, cfg.target_fps)

    if args.dry_run:
        log.info("Dry run — exiting.")
        return

    pipeline = DataPipeline(cfg)
    manifest = pipeline.run(records)

    print_summary(manifest, cfg.processed_dir)
    save_manifest(manifest, cfg.processed_dir)


if __name__ == "__main__":
    main()
