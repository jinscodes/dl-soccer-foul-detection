"""
MVFoul Multi-View Dataset — Memory-Efficient Pipeline
======================================================
Designed for MacBook M4 Pro (48 GB unified RAM).

Key strategies
--------------
1. Lazy-decode frames with PyAV (no full-video-in-RAM).
2. Temporal strided sampling → fixed T frames regardless of clip length.
3. Shared-memory pin_memory + persistent DataLoader workers.
4. Pad to max_views with zeros; supply padding_mask to the model.
5. On-the-fly augmentation applied per-view independently.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FOUL_CLASSES = [
    'Standing tackling', 'Tackling', 'High leg', 'Pushing',
    'Holding', 'Elbowing', 'Challenge', 'Dive/Simulation',
]

SEVERITY_CLASSES = [
    'No offence', 'Offence + No card',
    'Offence + Yellow card', 'Offence + Red card',
]

FOUL2IDX     = {c: i for i, c in enumerate(FOUL_CLASSES)}
SEVERITY2IDX = {c: i for i, c in enumerate(SEVERITY_CLASSES)}


# ---------------------------------------------------------------------------
# Helper: frame extraction with PyAV
# ---------------------------------------------------------------------------

def _decode_frames_av(
    video_path: str,
    num_frames: int,
    start_sec: float = 0.0,
    end_sec:   Optional[float] = None,
) -> torch.Tensor:
    """
    Decode `num_frames` evenly-spaced frames from [start_sec, end_sec].

    Returns:
        Tensor of shape (num_frames, H, W, 3) in uint8.
    """
    container = av.open(video_path)
    stream    = container.streams.video[0]

    duration = float(stream.duration * stream.time_base) if stream.duration else None
    end_sec  = min(end_sec or duration or 10.0, duration or 10.0)

    pts_start = int(start_sec / float(stream.time_base))
    pts_end   = int(end_sec   / float(stream.time_base))

    # Collect all frames in window
    container.seek(pts_start, stream=stream)
    raw_frames = []
    for packet in container.demux(stream):
        for frame in packet.decode():
            if frame.pts is None or frame.pts > pts_end:
                break
            raw_frames.append(frame.to_ndarray(format='rgb24'))
        if raw_frames and raw_frames[-1] is not None and \
                (len(raw_frames) > 0 and frame.pts > pts_end):
            break

    container.close()

    if len(raw_frames) == 0:
        raise ValueError(f'No frames decoded from {video_path}')

    # Uniformly sample num_frames
    indices = torch.linspace(0, len(raw_frames) - 1, num_frames).long().tolist()
    frames  = [torch.from_numpy(raw_frames[i]) for i in indices]
    return torch.stack(frames)   # (T, H, W, 3)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def _build_transform(img_size: int, is_train: bool) -> T.Compose:
    """Spatial transform applied per-frame."""
    if is_train:
        return T.Compose([
            T.ToPILImage(),
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            T.ToTensor(),                         # → (3, H, W) float32 in [0, 1]
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])
    else:
        return T.Compose([
            T.ToPILImage(),
            T.Resize(int(img_size * 1.14)),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MVFoulDataset(Dataset):
    """
    SoccerNet-MVFoul dataset loader.

    Expected annotation JSON format (same as official sn-mvfoul repo):
    {
        "Actions": {
            "0": {
                "Offence": "Offence",
                "Severity": "1.0",                  # maps to card type
                "Action class": "Tackling",
                "Clips": {
                    "0": {"Url": "...", "Camera type": "Main camera center"},
                    "1": {"Url": "..."},
                    ...
                }
            },
            ...
        }
    }

    Args:
        annotation_path: path to the split JSON.
        video_root:      directory containing the video files.
        num_frames:      frames to sample per clip.
        img_size:        spatial resize target.
        max_views:       pad / truncate to this many views.
        is_train:        toggles augmentation.
        target_classes:  if set, only include actions of these foul types.
    """

    SEVERITY_MAP = {
        '1.0': 'Offence + No card',
        '2.0': 'Offence + Yellow card',
        '3.0': 'Offence + Yellow card',
        '4.0': 'Offence + Red card',
        '5.0': 'Offence + Red card',
    }

    def __init__(
        self,
        annotation_path: str,
        video_root:  str,
        num_frames:  int  = 16,
        img_size:    int  = 224,
        max_views:   int  = 4,
        is_train:    bool = True,
        target_classes: Optional[List[str]] = None,
    ):
        self.video_root  = Path(video_root)
        self.num_frames  = num_frames
        self.img_size    = img_size
        self.max_views   = max_views
        self.transform   = _build_transform(img_size, is_train)

        with open(annotation_path) as f:
            raw = json.load(f)

        self.samples: List[Dict] = []
        for action_id, action in raw['Actions'].items():
            foul_type = action.get('Action class', '')
            if target_classes and foul_type not in target_classes:
                continue

            offence  = action.get('Offence', 'No offence')
            severity = action.get('Severity', '')
            if offence == 'No offence':
                severity_label = 'No offence'
            else:
                severity_label = self.SEVERITY_MAP.get(severity, 'Offence + No card')

            clips = []
            for clip_info in action.get('Clips', {}).values():
                url = clip_info.get('Url', '')
                # Resolve relative video paths
                video_path = self.video_root / url.lstrip('/')
                if video_path.exists():
                    clips.append(str(video_path))

            if clips:
                self.samples.append({
                    'clips':          clips,
                    'foul_label':     FOUL2IDX.get(foul_type, 0),
                    'severity_label': SEVERITY2IDX.get(severity_label, 0),
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        clips  = sample['clips']

        # ── 1. Decode & transform each view ──────────────────────────────
        view_tensors: List[torch.Tensor] = []
        for path in clips[:self.max_views]:
            try:
                frames = _decode_frames_av(path, self.num_frames)
                # frames: (T, H, W, 3) uint8
                processed = torch.stack([
                    self.transform(frames[t].numpy()) for t in range(self.num_frames)
                ])                                          # (T, 3, H, W)
                view_tensors.append(processed.permute(1, 0, 2, 3))  # (3, T, H, W)
            except Exception:
                # Skip corrupt / missing files; fill with zeros later
                pass

        # ── 2. Pad to max_views ───────────────────────────────────────────
        num_valid = len(view_tensors)
        while len(view_tensors) < self.max_views:
            view_tensors.append(torch.zeros(3, self.num_frames,
                                            self.img_size, self.img_size))

        clips_tensor = torch.stack(view_tensors)   # (V, 3, T, H, W)

        # Build padding mask: True = this slot is padding
        padding_mask = torch.zeros(self.max_views, dtype=torch.bool)
        if num_valid < self.max_views:
            padding_mask[num_valid:] = True

        return {
            'clips':          clips_tensor,
            'padding_mask':   padding_mask,
            'foul_label':     torch.tensor(sample['foul_label'],     dtype=torch.long),
            'severity_label': torch.tensor(sample['severity_label'], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# DataLoader factory — memory-efficient settings for M4 Pro
# ---------------------------------------------------------------------------

def build_dataloader(
    annotation_path: str,
    video_root:      str,
    batch_size:      int  = 4,
    num_workers:     int  = 4,    # 4 is sweet spot on M4 Pro; keep < 8
    num_frames:      int  = 16,
    img_size:        int  = 224,
    max_views:       int  = 4,
    is_train:        bool = True,
    target_classes:  Optional[List[str]] = None,
) -> DataLoader:
    """
    RAM-efficient loader tips for 48 GB M4 Pro:
    ─────────────────────────────────────────────
    • num_workers=4 → 4 processes × ~2 GB video cache ≈ 8 GB peak worker RAM
    • pin_memory=False — MPS does NOT benefit from pinned memory (it uses
      unified memory; pinning wastes RAM on Apple Silicon).
    • persistent_workers=True → workers stay alive between epochs (saves
      ~0.5 s per epoch fork overhead).
    • prefetch_factor=2 → each worker pre-fetches 2 batches ahead;
      bump to 4 if your storage is NVMe-fast.
    """
    dataset = MVFoulDataset(
        annotation_path=annotation_path,
        video_root=video_root,
        num_frames=num_frames,
        img_size=img_size,
        max_views=max_views,
        is_train=is_train,
        target_classes=target_classes,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=False,            # ← unified memory: don't pin on MPS
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=is_train,
    )
