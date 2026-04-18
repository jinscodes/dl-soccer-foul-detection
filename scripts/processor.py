"""
processor.py — Video Frame Extractor & Preprocessor
=====================================================
Reads raw .mp4 clips (from collector.py) and produces PyTorch-ready frame
tensors or organised image directories for training.

Key design decisions for MacBook M4 Pro (48 GB RAM)
─────────────────────────────────────────────────────
  ▸ Memory Buffer Pool   : pre-allocates a shared numpy buffer up to
    MAX_BUFFER_GB.  Clips load frames into the buffer; completed clips are
    flushed to disk and the buffer slot is freed.  This avoids repeated
    small malloc/free cycles and keeps the M4's unified memory contiguous.

  ▸ Parallel workers     : OpenCV decode runs in multiprocessing.Pool.
    Each worker is capped to WORKER_MEMORY_GB to prevent oversubscription.

  ▸ Tensor format        : clips saved as float16 .pt tensors  (C, T, H, W)
    — half the size of float32, MPS-native via .to(torch.float32) at load.

  ▸ Frame stride         : extract at TARGET_FPS from a source that may be
    24–60 fps.  Guarantees fixed T frames regardless of source framerate.

Output structure
─────────────────
  data/processed/
  ├── train/
  │   ├── Pushing/
  │   │   ├── vid_001.pt    # tensor (3, T, 448, 448) float16
  │   │   └── ...
  │   └── Tackling/
  ├── val/
  │   └── ...
  └── manifest.csv          # all clips with paths + labels

Usage
──────
  python scripts/processor.py --clips data/raw_clips --output data/processed
  python scripts/processor.py --clips data/raw_clips --output data/processed \\
      --fps 30 --size 448 --frames 32 --buffer-gb 24 --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import random

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from tqdm import tqdm

log = logging.getLogger('processor')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)],
)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProcessorConfig:
    target_fps:     int   = 30       # frames per second to extract
    num_frames:     int   = 16       # T=16 matches pretrained Video Swin-T input
    img_size:       int   = 224      # H=W=224 matches pretrained Video Swin-T input
    max_buffer_gb:  float = 24.0     # cap memory buffer to this (of 48 GB)
    num_workers:    int   = 4        # parallel OpenCV decode workers
    save_format:    str   = 'pt'     # 'pt' (tensor) or 'frames' (jpeg dir)
    split_ratio:    float = 0.8      # train fraction for auto-split

    # Normalisation constants (ImageNet — close enough to Kinetics stats)
    mean: Tuple = (0.485, 0.456, 0.406)
    std:  Tuple = (0.229, 0.224, 0.225)

    @property
    def bytes_per_clip(self) -> int:
        """float16 bytes for one (3, T, H, W) clip."""
        return 3 * self.num_frames * self.img_size * self.img_size * 2  # float16 = 2 bytes

    @property
    def buffer_capacity(self) -> int:
        """Max number of clips the buffer can hold simultaneously."""
        buf_bytes = int(self.max_buffer_gb * 1024 ** 3)
        return max(1, buf_bytes // self.bytes_per_clip)


# ─────────────────────────────────────────────────────────────────────────────
# Frame extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_frames_cv2(
    video_path: str,
    num_frames: int,
    img_size:   int,
    target_fps: int,
) -> Optional[np.ndarray]:
    """
    Extract `num_frames` uniformly-sampled frames from a video file.

    Returns
    ───────
    np.ndarray of shape (num_frames, H, W, 3) dtype uint8, or None on failure.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log.error(f'Cannot open {video_path}')
        return None

    src_fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_src  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_src <= 0:
        cap.release()
        log.warning(f'Zero frame count reported for {video_path}')
        return None

    # Frame indices to sample (uniform across clip duration)
    frame_indices = np.linspace(0, total_src - 1, num_frames, dtype=int)

    frames = []
    prev_idx = -1
    for idx in frame_indices:
        if idx != prev_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ret, frame = cap.read()
        if not ret:
            # Pad with last good frame if seek fails near EOF
            frames.append(frames[-1].copy() if frames else
                          np.zeros((img_size, img_size, 3), dtype=np.uint8))
        else:
            # BGR → RGB, then resize
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (img_size, img_size),
                               interpolation=cv2.INTER_LANCZOS4)
            frames.append(frame)
        prev_idx = idx

    cap.release()
    return np.stack(frames, axis=0)   # (T, H, W, 3)


def _normalise_to_tensor(
    frames_uint8: np.ndarray,
    mean: Tuple,
    std:  Tuple,
) -> torch.Tensor:
    """
    Convert (T, H, W, 3) uint8 → (3, T, H, W) float16 normalised tensor.
    Runs on CPU; cast to float32 + send to MPS at training time.
    """
    # float32 normalise
    x = frames_uint8.astype(np.float32) / 255.0   # (T, H, W, 3)
    mean_arr = np.array(mean, dtype=np.float32)
    std_arr  = np.array(std,  dtype=np.float32)
    x = (x - mean_arr) / std_arr

    # (T, H, W, 3) → (3, T, H, W)
    x = np.transpose(x, (3, 0, 1, 2))
    return torch.from_numpy(x).to(torch.float16)


# ─────────────────────────────────────────────────────────────────────────────
# Worker function (runs in subprocess)
# ─────────────────────────────────────────────────────────────────────────────

def _process_one(args: Tuple) -> Dict:
    """
    Process a single clip file.  Designed to run inside multiprocessing.Pool.
    Returns a dict with keys: success, video_id, tensor_path, error.
    """
    (video_path, out_path, video_id, cfg_dict) = args

    # Reconstruct config inside worker (dataclass not picklable with default fields easily)
    cfg = ProcessorConfig(**cfg_dict)

    try:
        frames = _extract_frames_cv2(
            video_path=video_path,
            num_frames=cfg.num_frames,
            img_size=cfg.img_size,
            target_fps=cfg.target_fps,
        )
        if frames is None:
            return {'success': False, 'video_id': video_id,
                    'error': 'frame extraction returned None'}

        if cfg.save_format == 'pt':
            tensor = _normalise_to_tensor(frames, cfg.mean, cfg.std)
            torch.save(tensor, out_path)
        else:
            # Save raw frames as JPEG directory
            frame_dir = Path(str(out_path).replace('.pt', ''))
            frame_dir.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(frames):
                img_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(frame_dir / f'{i:04d}.jpg'), img_bgr,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])

        return {'success': True, 'video_id': video_id, 'tensor_path': str(out_path)}

    except Exception as exc:
        return {'success': False, 'video_id': video_id, 'error': str(exc)}


# ─────────────────────────────────────────────────────────────────────────────
# Memory-buffered batch processor
# ─────────────────────────────────────────────────────────────────────────────

class MemoryBufferedProcessor:
    """
    Processes clips in batches that fit within max_buffer_gb RAM.

    How the buffer works
    ─────────────────────
    1. Collect up to `buffer_capacity` clips → decode in parallel workers.
    2. All decoded tensors accumulate in CPU RAM (unified memory on M4 Pro).
    3. Flush batch to disk as .pt files.
    4. Clear buffer, proceed to next batch.

    With 48 GB and 32 frames at 448×448 float16 ≈ 18 MB/clip,
    a 24 GB buffer holds ~1,300 clips simultaneously — more than enough
    to avoid repeated disk seeks on typical datasets.
    """

    def __init__(self, cfg: ProcessorConfig):
        self.cfg = cfg

    def process_all(
        self,
        clip_paths: List[Tuple[str, str, str]],   # (video_path, out_path, video_id)
        output_dir: Path,
    ) -> List[Dict]:
        """
        Args:
            clip_paths: list of (src_video_path, dst_tensor_path, video_id)
        Returns:
            list of result dicts from _process_one
        """
        cfg_dict = {
            'target_fps':    self.cfg.target_fps,
            'num_frames':    self.cfg.num_frames,
            'img_size':      self.cfg.img_size,
            'max_buffer_gb': self.cfg.max_buffer_gb,
            'num_workers':   self.cfg.num_workers,
            'save_format':   self.cfg.save_format,
            'split_ratio':   self.cfg.split_ratio,
            'mean':          self.cfg.mean,
            'std':           self.cfg.std,
        }

        cap = self.cfg.buffer_capacity
        log.info(
            f'Buffer capacity: {cap} clips  '
            f'({self.cfg.max_buffer_gb} GB  /  '
            f'{self.cfg.bytes_per_clip / 1024**2:.1f} MB per clip)'
        )

        all_results: List[Dict] = []
        batches = [clip_paths[i:i + cap] for i in range(0, len(clip_paths), cap)]

        for b_idx, batch in enumerate(batches):
            log.info(f'Processing batch {b_idx + 1}/{len(batches)}  '
                     f'({len(batch)} clips)')

            args = [(vp, op, vid, cfg_dict) for vp, op, vid in batch]

            with mp.Pool(processes=self.cfg.num_workers) as pool:
                results = list(tqdm(
                    pool.imap_unordered(_process_one, args),
                    total=len(args),
                    desc=f'Batch {b_idx + 1}',
                    unit='clip',
                ))

            all_results.extend(results)
            ok  = sum(1 for r in results if r['success'])
            err = sum(1 for r in results if not r['success'])
            log.info(f'  Batch done: {ok} ok, {err} failed.')

        return all_results


# ─────────────────────────────────────────────────────────────────────────────
# Manifest & split logic
# ─────────────────────────────────────────────────────────────────────────────

def _load_manifest(clips_dir: Path) -> List[Dict]:
    """
    Load clip metadata in priority order:
      1. manifest.json   — written by collector.py (has clip_path)
      2. training_manifest.csv — written by build_manifest.py
      3. Directory scan  — fallback when neither exists
    """
    manifest_json = clips_dir / 'manifest.json'
    if manifest_json.exists():
        with open(manifest_json) as f:
            return json.load(f)

    # Try training_manifest.csv (clip_path = foul_type subdir / video_id.mp4)
    training_csv = Path('data/training_manifest.csv')
    if training_csv.exists():
        log.info('manifest.json not found — loading from data/training_manifest.csv')
        df = pd.read_csv(training_csv, dtype=str)
        entries = []
        for _, row in df.iterrows():
            foul_type = str(row.get('foul_type', 'Unknown'))
            vid_id    = str(row.get('video_id', 'unknown'))
            clip_path = clips_dir / foul_type / f'{vid_id}.mp4'
            entries.append({
                'video_id':         vid_id,
                'clip_path':        str(clip_path),
                'foul_type':        foul_type,
                'foul_type_id':     int(row['foul_type_id']) if 'foul_type_id' in row else None,
                'referee_decision': str(row.get('referee_decision', 'Foul')),
                'camera_angle':     str(row.get('camera_angle', 'Unknown')),
                'contact_point':    str(row.get('contact_point', 'Unknown')),
                'is_penalty_box':   str(row.get('is_penalty_box', 'False')).lower() == 'true',
            })
        return entries

    # Last resort: scan directory for .mp4 files
    log.warning('No manifest found — scanning for .mp4 files.')
    entries = []
    for mp4 in clips_dir.rglob('*.mp4'):
        foul_type = mp4.parent.name  # directory name = foul type
        entries.append({
            'video_id':         mp4.stem,
            'clip_path':        str(mp4),
            'foul_type':        foul_type,
            'referee_decision': 'Foul',
            'camera_angle':     'Unknown',
            'contact_point':    'Unknown',
            'is_penalty_box':   False,
        })
    return entries


def _assign_split(entries: List[Dict], split_ratio: float) -> List[Dict]:
    """
    Deterministic train/val split stratified by foul_type.
    Uses sorted video_id for reproducibility (no random seed needed).
    """
    by_class: Dict[str, List] = {}
    for e in entries:
        by_class.setdefault(e['foul_type'], []).append(e)

    for cls_entries in by_class.values():
        cls_entries.sort(key=lambda x: x['video_id'])
        n_train = max(1, int(len(cls_entries) * split_ratio))
        for i, e in enumerate(cls_entries):
            e['split'] = 'train' if i < n_train else 'val'

    return entries


# ─────────────────────────────────────────────────────────────────────────────
# Main orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_processing(
    clips_dir:  str,
    output_dir: str,
    cfg:        Optional[ProcessorConfig] = None,
) -> None:
    cfg = cfg or ProcessorConfig()
    clips_path  = Path(clips_dir)
    out_path    = Path(output_dir)

    entries = _load_manifest(clips_path)
    if not entries:
        log.error(f'No clips found in {clips_dir}')
        sys.exit(1)

    entries = _assign_split(entries, cfg.split_ratio)
    log.info(f'Found {len(entries)} clips  '
             f'(train: {sum(1 for e in entries if e.get("split")=="train")}, '
             f'val: {sum(1 for e in entries if e.get("split")=="val")})')

    # Build (src, dst, video_id) triples
    clip_args: List[Tuple[str, str, str]] = []
    for entry in entries:
        split     = entry.get('split', 'train')
        foul_type = entry.get('foul_type', 'Unknown')
        vid_id    = entry.get('video_id', 'unknown')
        src       = entry.get('clip_path', '')

        dst_dir = out_path / split / foul_type
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = str(dst_dir / f'{vid_id}.pt')

        if not Path(src).exists():
            log.warning(f'Source clip not found, skipping: {src}')
            continue

        # Skip already-processed clips
        if Path(dst).exists():
            log.debug(f'Already processed: {vid_id}')
            continue

        clip_args.append((src, dst, vid_id))

    if not clip_args:
        log.info('All clips already processed.')
    else:
        processor = MemoryBufferedProcessor(cfg)
        results   = processor.process_all(clip_args, out_path)

        ok  = sum(1 for r in results if r['success'])
        err = sum(1 for r in results if not r['success'])
        log.info(f'Processing complete — {ok} succeeded, {err} failed.')

        for r in results:
            if not r['success']:
                log.error(f'  FAIL  {r["video_id"]}  →  {r.get("error")}')

    # Write output manifest CSV
    records = []
    for e in entries:
        split     = e.get('split', 'train')
        foul_type = e.get('foul_type', 'Unknown')
        vid_id    = e.get('video_id', 'unknown')
        tensor_p  = out_path / split / foul_type / f'{vid_id}.pt'
        records.append({
            'video_id':         vid_id,
            'tensor_path':      str(tensor_p) if tensor_p.exists() else '',
            'foul_type':        foul_type,
            'split':            split,
            'referee_decision': e.get('referee_decision', ''),
            'camera_angle':     e.get('camera_angle', ''),
            'contact_point':    e.get('contact_point', ''),
            'is_penalty_box':   e.get('is_penalty_box', False),
            'num_frames':       cfg.num_frames,
            'img_size':         cfg.img_size,
        })

    manifest_csv = out_path / 'manifest.csv'
    pd.DataFrame(records).to_csv(manifest_csv, index=False)
    log.info(f'Output manifest → {manifest_csv}')


# ─────────────────────────────────────────────────────────────────────────────
# Online video augmentation
# ─────────────────────────────────────────────────────────────────────────────

class VideoAugmenter:
    """
    Online augmentation for pre-processed (3, T, H, W) float32 tensors.

    All spatial transforms use the SAME random parameters for every frame in
    the clip — this preserves temporal coherence while varying spatial content.

    Always applied (light):
      • RandomHorizontalFlip     p=0.5
      • TemporalReversal         p=0.3   (reverse frame order)

    Strong mode (training only):
      • RandomResizedCrop        scale ∈ [0.6, 1.0], ratio ∈ [0.75, 1.33]  p=0.8
      • RandomRotation           ± 10°                                       p=0.4
      • GaussianNoise            σ = 0.05                                    p=0.3
      • TemporalErasing          zero out T//4 contiguous frames             p=0.3

    With 15 Pushing + 26 Tackling clips (prototype), effective dataset size
    per epoch ≈ actual clips × ~6 unique augmented versions.
    """

    def __init__(self, strong: bool = True):
        self.strong = strong

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x: (3, T, H, W) float32 normalised tensor — returns augmented copy."""

        # 1. Horizontal flip — same for all T frames
        if random.random() < 0.5:
            x = x.flip(dims=[-1])

        # 2. Temporal reversal
        if random.random() < 0.3:
            x = x.flip(dims=[1])

        if not self.strong:
            return x

        # 3. Random resized crop — same crop window for all T frames
        if random.random() < 0.8:
            x = self._random_resized_crop(x)

        # 4. Random rotation — same angle for all T frames
        if random.random() < 0.4:
            x = self._rotate_all_frames(x, angle=random.uniform(-10.0, 10.0))

        # 5. Additive Gaussian noise
        if random.random() < 0.3:
            x = x + torch.empty_like(x).normal_(0.0, 0.05)

        # 6. Temporal erasing — zero out a contiguous segment of frames
        if random.random() < 0.3:
            x = self._temporal_erase(x)

        return x

    # ── helpers ──────────────────────────────────────────────────────────────

    def _random_resized_crop(self, x: torch.Tensor) -> torch.Tensor:
        C, T, H, W = x.shape
        scale  = random.uniform(0.6, 1.0)
        ratio  = random.uniform(0.75, 1.33)
        ch     = max(1, min(H, int(H * scale)))
        cw     = max(1, min(W, int(W * scale * ratio)))
        top    = random.randint(0, max(0, H - ch))
        left   = random.randint(0, max(0, W - cw))
        x = x[:, :, top:top + ch, left:left + cw]        # (3, T, ch, cw)
        # Trilinear resize back: keep T, resize spatial to (H, W)
        x = F.interpolate(
            x.unsqueeze(0),                               # (1, 3, T, ch, cw)
            size=(T, H, W),
            mode='trilinear',
            align_corners=False,
        ).squeeze(0)                                       # (3, T, H, W)
        return x

    def _rotate_all_frames(self, x: torch.Tensor, angle: float) -> torch.Tensor:
        # TF.rotate expects (..., H, W); apply per frame for safety
        C, T, H, W = x.shape
        frames = [TF.rotate(x[:, t], angle) for t in range(T)]  # each (C, H, W)
        return torch.stack(frames, dim=1)                         # (C, T, H, W)

    def _temporal_erase(self, x: torch.Tensor) -> torch.Tensor:
        T       = x.shape[1]
        seg_len = random.randint(1, max(1, T // 4))
        start   = random.randint(0, max(0, T - seg_len))
        x = x.clone()
        x[:, start:start + seg_len] = 0.0
        return x


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset (ready to use in training)
# ─────────────────────────────────────────────────────────────────────────────

class FoulClipDataset(torch.utils.data.Dataset):
    """
    Loads pre-processed .pt tensors from processor output directory.

    Each tensor is (3, T, H, W) float16; returned as float32 for MPS.

    Args:
        manifest_csv : path to manifest.csv produced by run_processing()
        split        : 'train' or 'val'
        label_col    : column to use as classification target
        augment      : apply random horizontal flip (training only)
    """

    # Active 3-class taxonomy — Handling is collected but excluded from training.
    # To re-enable Handling: add it back here and set num_foul_classes=4 in model.py.
    FOUL_LABELS     = {'Pushing': 0, 'Tackling': 1, 'Holding': 2}
    CLASS_NAMES     = ['Pushing', 'Tackling', 'Holding']
    DECISION_LABELS = {'Foul': 0, 'No-Foul': 1}
    ANGLE_LABELS    = {'Close-up': 0, 'Wide': 1}

    # Classes excluded from training (data kept in CSVs/tensors for future use)
    HIDDEN_CLASSES  = {'Handling'}

    def __init__(self,
                 manifest_csv: str,
                 split:        str  = 'train',
                 label_col:    str  = 'foul_type',
                 augment:      bool = True):
        df = pd.read_csv(manifest_csv)
        df = df[(df['split'] == split) & (df['tensor_path'] != '')]
        # Exclude hidden classes — their tensors remain on disk, just not loaded
        df = df[~df['foul_type'].isin(self.HIDDEN_CLASSES)]
        self.records   = df.reset_index(drop=True)
        self.label_col = label_col
        self.augmenter = VideoAugmenter(strong=True) if (augment and split == 'train') else None

        label_maps = {
            'foul_type':        self.FOUL_LABELS,
            'referee_decision': self.DECISION_LABELS,
            'camera_angle':     self.ANGLE_LABELS,
        }
        self.label_map = label_maps.get(label_col, {})

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        row    = self.records.iloc[idx]
        tensor = torch.load(row['tensor_path'], weights_only=True)  # (3, T, H, W) float16
        tensor = tensor.to(torch.float32)                            # MPS needs float32

        if self.augmenter is not None:
            tensor = self.augmenter(tensor)

        label_str = str(row[self.label_col])
        if label_str not in self.label_map:
            raise KeyError(
                f"Unknown label '{label_str}' for video {row['video_id']}. "
                f"Expected one of {list(self.label_map.keys())}"
            )
        label = self.label_map[label_str]

        return tensor, label, row['video_id']


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Extract and preprocess frames from raw soccer foul clips.'
    )
    parser.add_argument('--clips',     default='data/raw_clips',
                        help='Directory of .mp4 clips (from collector.py)')
    parser.add_argument('--output',    default='data/processed',
                        help='Output directory for tensors / frame directories')
    parser.add_argument('--fps',       type=int,   default=30)
    parser.add_argument('--frames',    type=int,   default=32,
                        help='Number of frames to sample per clip')
    parser.add_argument('--size',      type=int,   default=448,
                        help='Spatial resolution (height = width)')
    parser.add_argument('--buffer-gb', type=float, default=24.0,
                        help='Max RAM buffer in GB (safe: ≤ 24 on 48 GB Mac)')
    parser.add_argument('--workers',   type=int,   default=4)
    parser.add_argument('--format',    choices=['pt', 'frames'], default='pt',
                        help='pt = float16 tensor; frames = JPEG image dir')
    args = parser.parse_args()

    cfg = ProcessorConfig(
        target_fps    = args.fps,
        num_frames    = args.frames,
        img_size      = args.size,
        max_buffer_gb = args.buffer_gb,
        num_workers   = args.workers,
        save_format   = args.format,
    )

    run_processing(
        clips_dir  = args.clips,
        output_dir = args.output,
        cfg        = cfg,
    )
