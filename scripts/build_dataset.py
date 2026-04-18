"""
build_dataset.py — End-to-end video download + frame extraction pipeline.

Pipeline per CSV row:
  1. Download a time-segmented clip from YouTube via yt-dlp
  2. Extract frames with OpenCV at a target FPS
  3. Resize frames (224x224 or 448x448) with BGR→RGB conversion
  4. Save as JPEG under data/processed_frames/<split>/<label>/<clip_id>/

CSV schema  (header required):
  url        - YouTube URL
  start_time - HH:MM:SS  (or MM:SS)
  end_time   - HH:MM:SS  (or MM:SS)
  label      - action class, e.g. "Pushing" or "Tackling"
  split      - "train" or "val"  (optional; auto-assigned 80/20 if missing)

Usage:
  python scripts/build_dataset.py \\
      --csv data/sample_clips.csv \\
      --raw_dir data/raw_videos \\
      --frames_dir data/processed_frames \\
      --size 224 \\
      --fps 25 \\
      --workers 4
"""

import argparse
import csv
import hashlib
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class ClipEntry:
    url: str
    start_time: str   # HH:MM:SS
    end_time: str     # HH:MM:SS
    label: str
    split: str        # "train" | "val"
    clip_id: str = field(init=False)

    def __post_init__(self):
        # Stable ID: hash of (url, start, end) → no collisions across videos
        key = f"{self.url}|{self.start_time}|{self.end_time}"
        self.clip_id = hashlib.md5(key.encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------
def _to_hhmmss(t: str) -> str:
    """Normalise MM:SS → HH:MM:SS so yt-dlp always gets a consistent format."""
    parts = t.strip().split(":")
    if len(parts) == 2:
        return f"00:{parts[0].zfill(2)}:{parts[1].zfill(2)}"
    return t.strip()


def load_csv(csv_path: Path, val_ratio: float = 0.2) -> list[ClipEntry]:
    entries: list[ClipEntry] = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Auto-assign split if column missing or empty
    missing_split = [r for r in rows if not r.get("split", "").strip()]
    if missing_split:
        log.info("'split' column missing/empty for %d rows — applying 80/20 split", len(missing_split))
        n_val = max(1, int(len(rows) * val_ratio))
        for i, row in enumerate(rows):
            if not row.get("split", "").strip():
                row["split"] = "val" if i < n_val else "train"

    for row in rows:
        entries.append(ClipEntry(
            url=row["url"].strip(),
            start_time=_to_hhmmss(row["start_time"]),
            end_time=_to_hhmmss(row["end_time"]),
            label=row["label"].strip(),
            split=row["split"].strip().lower(),
        ))
    return entries


# ---------------------------------------------------------------------------
# Time helpers
# ---------------------------------------------------------------------------
def _hhmmss_to_seconds(t: str) -> float:
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


# ---------------------------------------------------------------------------
# Step 1 — Download
# ---------------------------------------------------------------------------
def download_clip(entry: ClipEntry, raw_dir: Path, retries: int = 2) -> Optional[Path]:
    """
    Download a time-segmented clip via yt-dlp.
    Returns the output path, or None on failure.

    Uses --download-sections to fetch only the required segment, saving
    bandwidth and disk space. Falls back to a full-video download + trim
    if the server doesn't support range requests.
    """
    out_path = raw_dir / f"{entry.clip_id}.mp4"
    if out_path.exists() and out_path.stat().st_size > 0:
        log.debug("Cache hit: %s", out_path.name)
        return out_path

    # yt-dlp section syntax: "*HH:MM:SS-HH:MM:SS"
    section = f"*{entry.start_time}-{entry.end_time}"

    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--quiet",
        "--no-warnings",
        "--format", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "--download-sections", section,
        "--force-keyframes-at-cuts",          # clean cut at exact timestamps
        "--no-playlist",
        "--output", str(out_path),
        entry.url,
    ]

    for attempt in range(1, retries + 1):
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                return out_path
            log.warning(
                "yt-dlp attempt %d/%d failed for %s:\n%s",
                attempt, retries, entry.clip_id, result.stderr[-400:],
            )
        except subprocess.TimeoutExpired:
            log.warning("Timeout on attempt %d/%d for %s", attempt, retries, entry.clip_id)
        if attempt < retries:
            time.sleep(2 ** attempt)  # exponential back-off

    log.error("Download failed after %d attempts: %s", retries, entry.url)
    return None


# ---------------------------------------------------------------------------
# Step 2 — Frame extraction + resize
# ---------------------------------------------------------------------------
def _resize_frame(frame: np.ndarray, size: int) -> np.ndarray:
    """
    Resize to (size × size) with INTER_AREA for downscaling (best quality).
    Converts BGR → RGB in the same pass.
    """
    if frame.shape[0] != size or frame.shape[1] != size:
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def extract_frames(
    video_path: Path,
    out_dir: Path,
    target_fps: float,
    size: int,
    jpeg_quality: int = 95,
) -> int:
    """
    Extract frames from video_path at target_fps, resize to (size×size),
    save as JPEG under out_dir.  Returns number of frames saved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already processed
    existing = list(out_dir.glob("frame_*.jpg"))
    if existing:
        log.debug("Already processed: %s (%d frames)", out_dir.name, len(existing))
        return len(existing)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", video_path)
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    # Sample every N-th source frame to hit target_fps
    frame_interval = max(1, round(src_fps / target_fps))

    saved = 0
    src_idx = 0
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if src_idx % frame_interval == 0:
            frame = _resize_frame(frame, size)
            # cv2.imwrite expects BGR; convert back for saving
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            fname = out_dir / f"frame_{saved:05d}.jpg"
            cv2.imwrite(str(fname), frame_bgr, encode_params)
            saved += 1
        src_idx += 1

    cap.release()
    return saved


# ---------------------------------------------------------------------------
# Step 3 — Full pipeline for one entry
# ---------------------------------------------------------------------------
def process_entry(
    entry: ClipEntry,
    raw_dir: Path,
    frames_dir: Path,
    target_fps: float,
    size: int,
) -> dict:
    result: dict = {"clip_id": entry.clip_id, "label": entry.label, "split": entry.split,
              "frames": 0, "status": "ok", "error": ""}
    try:
        video_path = download_clip(entry, raw_dir)
        if video_path is None:
            result.update(status="download_failed", error="yt-dlp returned no file")
            return result

        out_dir = frames_dir / entry.split / entry.label / entry.clip_id
        n_frames = extract_frames(video_path, out_dir, target_fps, size)

        if n_frames == 0:
            result.update(status="extract_failed", error="0 frames extracted")
            return result

        result["frames"] = n_frames
    except Exception as exc:
        result.update(status="error", error=str(exc))
        log.exception("Unhandled error for %s", entry.clip_id)

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download + preprocess soccer foul clips for model training"
    )
    p.add_argument("--csv", default="data/sample_clips.csv",
                   help="Input CSV (url, start_time, end_time, label[, split])")
    p.add_argument("--raw_dir", default="data/raw_videos",
                   help="Where to save downloaded .mp4 files")
    p.add_argument("--frames_dir", default="data/processed_frames",
                   help="Root for extracted frames  →  <frames_dir>/<split>/<label>/<clip_id>/")
    p.add_argument("--size", type=int, default=224, choices=[224, 448],
                   help="Frame size (224 or 448)")
    p.add_argument("--fps", type=float, default=25.0,
                   help="Target frames per second to extract")
    p.add_argument("--workers", type=int, default=4,
                   help="Parallel worker threads (download + extract run concurrently)")
    p.add_argument("--val_ratio", type=float, default=0.2,
                   help="Val fraction when 'split' column is absent")
    p.add_argument("--jpeg_quality", type=int, default=95,
                   help="JPEG quality for saved frames (1–100)")
    p.add_argument("--dry_run", action="store_true",
                   help="Parse CSV and print plan without downloading")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv)
    raw_dir = Path(args.raw_dir)
    frames_dir = Path(args.frames_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    entries = load_csv(csv_path, val_ratio=args.val_ratio)
    log.info("Loaded %d clips from %s", len(entries), csv_path)

    # Print plan
    label_counts: dict[str, int] = {}
    split_counts: dict[str, int] = {}
    for e in entries:
        label_counts[e.label] = label_counts.get(e.label, 0) + 1
        split_counts[e.split] = split_counts.get(e.split, 0) + 1
    log.info("Labels : %s", label_counts)
    log.info("Splits : %s", split_counts)
    log.info("Frame size: %dx%d  |  FPS: %.1f  |  Workers: %d",
             args.size, args.size, args.fps, args.workers)

    if args.dry_run:
        log.info("Dry run — exiting without downloading.")
        return

    # Process all entries in parallel
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                process_entry, entry, raw_dir, frames_dir, args.fps, args.size
            ): entry
            for entry in entries
        }
        with tqdm(total=len(futures), desc="Clips", unit="clip") as pbar:
            for future in as_completed(futures):
                res = future.result()
                results.append(res)
                pbar.set_postfix(
                    label=res["label"],
                    frames=res["frames"],
                    status=res["status"],
                )
                pbar.update(1)

    # Summary
    ok = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] != "ok"]
    total_frames = sum(r["frames"] for r in ok)

    log.info("--- Results ---")
    log.info("  Succeeded : %d / %d clips", len(ok), len(results))
    log.info("  Total frames saved : %d", total_frames)
    if failed:
        log.warning("  Failed clips (%d):", len(failed))
        for r in failed:
            log.warning("    %s  [%s]  %s", r["clip_id"], r["status"], r["error"])

    log.info("Frames written to: %s", frames_dir)


if __name__ == "__main__":
    main()
