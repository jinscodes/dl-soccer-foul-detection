"""
collector.py — Automated YouTube Foul Clip Downloader
======================================================
Reads dataset.csv and downloads exact time-segment clips using yt-dlp + ffmpeg.

Dataset CSV columns expected
─────────────────────────────
  video_id        : unique identifier for this clip
  url             : full YouTube URL
  foul_type       : Pushing | Tackling
  start_t         : clip start in seconds (float)
  end_t           : clip end   in seconds (float)
  attacking_team  : team label string
  defending_team  : team label string
  referee_decision: Foul | No-Foul
  camera_angle    : Close-up | Wide
  contact_point   : body part string
  is_penalty_box  : True | False

Usage
──────
  python scripts/collector.py --csv data/dataset.csv --output data/raw_clips
  python scripts/collector.py --csv data/dataset.csv --output data/raw_clips --workers 4 --quality 720
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger('collector')


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ClipEntry:
    video_id:         str
    url:              str
    foul_type:        str
    start_t:          float
    end_t:            float
    attacking_team:   str
    defending_team:   str
    referee_decision: str
    camera_angle:     str
    contact_point:    str
    is_penalty_box:   bool

    @property
    def duration(self) -> float:
        return self.end_t - self.start_t

    @property
    def safe_video_id(self) -> str:
        """Filesystem-safe version of video_id."""
        return ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(self.video_id))


@dataclass
class DownloadResult:
    video_id:    str
    success:     bool
    output_path: Optional[str] = None
    error:       Optional[str] = None
    duration_s:  Optional[float] = None


# ─────────────────────────────────────────────────────────────────────────────
# CSV loading & validation
# ─────────────────────────────────────────────────────────────────────────────

REQUIRED_COLUMNS = {
    'video_id', 'url', 'foul_type', 'start_t', 'end_t',
    'attacking_team', 'defending_team', 'referee_decision',
    'camera_angle', 'contact_point', 'is_penalty_box',
}

VALID_FOUL_TYPES  = {'Pushing', 'Tackling', 'Holding', 'Handling'}
VALID_DECISIONS   = {'Foul', 'No-Foul'}
VALID_ANGLES      = {'Close-up', 'Wide'}


def load_csv(csv_path: str) -> List[ClipEntry]:
    """Parse and validate the dataset CSV. Raises on schema errors."""
    df = pd.read_csv(csv_path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f'CSV is missing required columns: {missing}')

    # Type coercion
    df['start_t']        = df['start_t'].astype(float)
    df['end_t']          = df['end_t'].astype(float)
    df['is_penalty_box'] = df['is_penalty_box'].astype(str).str.lower().isin(
        ['true', '1', 'yes']
    )

    # Validation warnings (not hard errors — your CSV may have unknowns)
    bad_foul = df[~df['foul_type'].isin(VALID_FOUL_TYPES)]
    if not bad_foul.empty:
        log.warning(f'{len(bad_foul)} rows have unrecognised foul_type: '
                    f'{bad_foul["foul_type"].unique().tolist()}')

    bad_duration = df[df['end_t'] <= df['start_t']]
    if not bad_duration.empty:
        log.warning(f'{len(bad_duration)} rows have end_t ≤ start_t — skipping them.')
        df = df[df['end_t'] > df['start_t']]

    entries = [
        ClipEntry(
            video_id         = str(row.video_id),
            url              = str(row.url),
            foul_type        = str(row.foul_type),
            start_t          = float(row.start_t),
            end_t            = float(row.end_t),
            attacking_team   = str(row.attacking_team),
            defending_team   = str(row.defending_team),
            referee_decision = str(row.referee_decision),
            camera_angle     = str(row.camera_angle),
            contact_point    = str(row.contact_point),
            is_penalty_box   = bool(row.is_penalty_box),
        )
        for row in df.itertuples()
    ]
    log.info(f'Loaded {len(entries)} clip entries from {csv_path}')
    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Core downloader
# ─────────────────────────────────────────────────────────────────────────────

def _check_tool(tool: str) -> bool:
    """Return True if a CLI tool is available on PATH."""
    try:
        subprocess.run([tool, '--version'], capture_output=True)
        return True
    except FileNotFoundError:
        return False


def _build_ytdlp_cmd(
    url: str, quality: int, tmp_path: str,
    cookies_from_browser: Optional[str] = None,
    cookies_file: Optional[str] = None,
) -> List[str]:
    """
    yt-dlp command to download the best video+audio stream up to `quality`p.
    We download the full video first, then trim with ffmpeg for frame accuracy.

    YouTube bot-detection bypass:
      cookies_from_browser: e.g. 'chrome', 'safari', 'firefox'
      cookies_file:         path to a Netscape-format cookies.txt export
    """
    fmt = (
        f'bestvideo[height<={quality}][ext=mp4]+bestaudio[ext=m4a]'
        f'/bestvideo[height<={quality}]+bestaudio'
        f'/best[height<={quality}]'
    )
    cmd = [
        'yt-dlp',
        '--format', fmt,
        '--merge-output-format', 'mp4',
        '--no-playlist',
        '--no-warnings',
        '--quiet',
        '--output', tmp_path,
    ]
    if cookies_from_browser:
        cmd += ['--cookies-from-browser', cookies_from_browser]
    elif cookies_file:
        cmd += ['--cookies', cookies_file]
    cmd.append(url)
    return cmd


def _build_ffmpeg_trim_cmd(
    src: str, dst: str,
    start: float, end: float,
) -> List[str]:
    """
    Frame-accurate ffmpeg trim.
    Using -ss BEFORE -i is fast (keyframe seek); a second -ss after re-encodes
    from keyframe for sample accuracy. We do a fast copy to avoid re-encode
    latency while still getting precise cuts via force-keyframe pre-seek.
    """
    duration = end - start
    return [
        'ffmpeg',
        '-ss',      str(start),     # fast pre-seek (keyframe)
        '-i',       src,
        '-ss',      '0',            # fine-grained offset from keyframe
        '-t',       str(duration),
        '-c:v',     'libx264',      # re-encode for exact frame boundary
        '-preset',  'fast',
        '-crf',     '18',           # near-lossless quality
        '-c:a',     'aac',
        '-movflags', '+faststart',  # progressive MP4 (streaming-friendly)
        '-y',                       # overwrite existing
        dst,
    ]


def download_clip(
    entry: ClipEntry,
    output_dir: Path,
    quality: int = 720,
    max_retries: int = 3,
    retry_delay: float = 5.0,
    cookies_from_browser: Optional[str] = None,
    cookies_file: Optional[str] = None,
) -> DownloadResult:
    """
    Download and trim a single YouTube clip.

    Strategy
    ─────────
    1. Download full video to a tmp file (yt-dlp handles format selection).
    2. Trim with ffmpeg to [start_t, end_t] → final .mp4.
    3. Delete the tmp file.
    4. On failure, retry up to max_retries times.
    """
    t_start = time.perf_counter()
    foul_dir = output_dir / entry.foul_type
    foul_dir.mkdir(parents=True, exist_ok=True)

    clip_name  = f'{entry.safe_video_id}.mp4'
    clip_path  = foul_dir / clip_name
    tmp_path   = output_dir / f'_tmp_{entry.safe_video_id}.mp4'

    # Skip if already downloaded
    if clip_path.exists() and clip_path.stat().st_size > 10_000:
        log.info(f'[SKIP]  {entry.video_id} — already exists')
        return DownloadResult(entry.video_id, True, str(clip_path))

    for attempt in range(1, max_retries + 1):
        try:
            # ── Step 1: yt-dlp download ────────────────────────────────────
            ytdlp_cmd = _build_ytdlp_cmd(
                entry.url, quality, str(tmp_path),
                cookies_from_browser=cookies_from_browser,
                cookies_file=cookies_file,
            )
            result = subprocess.run(
                ytdlp_cmd,
                capture_output=True, text=True, timeout=300
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f'yt-dlp failed (code {result.returncode}): {result.stderr.strip()}'
                )

            if not tmp_path.exists():
                raise FileNotFoundError(f'yt-dlp produced no output file at {tmp_path}')

            # ── Step 2: ffmpeg trim ────────────────────────────────────────
            ffmpeg_cmd = _build_ffmpeg_trim_cmd(
                str(tmp_path), str(clip_path),
                entry.start_t, entry.end_t,
            )
            result = subprocess.run(
                ffmpeg_cmd,
                capture_output=True, text=True, timeout=120
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f'ffmpeg failed (code {result.returncode}): {result.stderr[-500:]}'
                )

            # ── Step 3: cleanup tmp ────────────────────────────────────────
            tmp_path.unlink(missing_ok=True)

            elapsed = time.perf_counter() - t_start
            log.info(f'[OK]    {entry.video_id}  →  {clip_path.name}  ({elapsed:.1f}s)')
            return DownloadResult(
                video_id=entry.video_id,
                success=True,
                output_path=str(clip_path),
                duration_s=elapsed,
            )

        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            log.warning(f'[RETRY] {entry.video_id}  attempt {attempt}/{max_retries}  — {exc}')
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)

    error_msg = f'All {max_retries} download attempts failed for {entry.video_id}'
    log.error(f'[FAIL]  {error_msg}')
    return DownloadResult(video_id=entry.video_id, success=False, error=error_msg)


# ─────────────────────────────────────────────────────────────────────────────
# Manifest writer (saves metadata alongside clips)
# ─────────────────────────────────────────────────────────────────────────────

def save_manifest(entries: List[ClipEntry], results: List[DownloadResult],
                  output_dir: Path) -> None:
    """
    Write a JSON manifest of all downloaded clips with full metadata.
    Useful for the processor and training scripts.
    """
    result_map = {r.video_id: r for r in results}
    manifest = []
    for entry in entries:
        res = result_map.get(entry.video_id)
        if res and res.success:
            record = asdict(entry)
            record['clip_path'] = res.output_path
            manifest.append(record)

    manifest_path = output_dir / 'manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)
    log.info(f'Manifest saved → {manifest_path}  ({len(manifest)} clips)')


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_collection(
    csv_path:             str,
    output_dir:           str,
    quality:              int = 720,
    workers:              int = 2,      # keep ≤ 3 to avoid YouTube rate-limiting
    max_retries:          int = 3,
    log_file:             Optional[str] = None,
    cookies_from_browser: Optional[str] = None,
    cookies_file:         Optional[str] = None,
) -> None:
    """Main entry point: load CSV, download all clips, write manifest."""

    # Optional file handler for persistent logs
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(logging.Formatter('%(asctime)s  %(levelname)-8s  %(message)s'))
        log.addHandler(fh)

    # Preflight checks
    if not _check_tool('yt-dlp'):
        log.error('yt-dlp not found. Install: pip install yt-dlp')
        sys.exit(1)
    if not _check_tool('ffmpeg'):
        log.error('ffmpeg not found. Install: brew install ffmpeg')
        sys.exit(1)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = load_csv(csv_path)
    results: List[DownloadResult] = []

    log.info(f'Starting download of {len(entries)} clips  '
             f'(quality={quality}p  workers={workers})')

    dl_kwargs = dict(
        quality=quality,
        max_retries=max_retries,
        cookies_from_browser=cookies_from_browser,
        cookies_file=cookies_file,
    )

    # Serial download when workers=1 (avoids YouTube throttle on small sets)
    if workers == 1:
        for entry in tqdm(entries, desc='Downloading', unit='clip'):
            results.append(download_clip(entry, out_dir, **dl_kwargs))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(download_clip, e, out_dir, **dl_kwargs): e
                for e in entries
            }
            for fut in tqdm(as_completed(futures), total=len(futures),
                            desc='Downloading', unit='clip'):
                results.append(fut.result())

    # Summary
    ok    = sum(1 for r in results if r.success)
    fails = sum(1 for r in results if not r.success)
    log.info(f'Done — {ok} succeeded, {fails} failed.')

    if fails:
        log.warning('Failed video_ids:')
        for r in results:
            if not r.success:
                log.warning(f'  {r.video_id}  →  {r.error}')

    save_manifest(entries, results, out_dir)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Download time-segmented soccer foul clips from YouTube.'
    )
    parser.add_argument('--csv',     default='data/training_manifest.csv',
                        help='Path to dataset CSV (default: data/training_manifest.csv)')
    parser.add_argument('--output',  default='data/raw_clips',
                        help='Output directory for .mp4 clips')
    parser.add_argument('--quality', type=int, default=720,
                        help='Max resolution (360/480/720/1080)')
    parser.add_argument('--workers', type=int, default=2,
                        help='Parallel download threads (keep ≤ 3)')
    parser.add_argument('--retries', type=int, default=3,
                        help='Max retries per clip on failure')
    parser.add_argument('--log',     default='logs/collector.log',
                        help='Path to write log file')
    parser.add_argument('--cookies-from-browser', default=None,
                        metavar='BROWSER',
                        help='Pass YouTube cookies from browser (chrome/safari/firefox)')
    parser.add_argument('--cookies-file', default=None,
                        metavar='FILE',
                        help='Path to Netscape-format cookies.txt export')
    args = parser.parse_args()

    Path(args.log).parent.mkdir(parents=True, exist_ok=True)

    run_collection(
        csv_path             = args.csv,
        output_dir           = args.output,
        quality              = args.quality,
        workers              = args.workers,
        max_retries          = args.retries,
        log_file             = args.log,
        cookies_from_browser = args.cookies_from_browser,
        cookies_file         = args.cookies_file,
    )
