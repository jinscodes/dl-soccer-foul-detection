"""
Boilerplate data-loading script for SoccerNet-MVFoul.

Loads Labels-v2.json (a.k.a. annotations.json) for each split and filters
actions down to 'Pushing' and 'Tackling' fouls that occurred in the penalty box.

JSON schema (per action entry inside the top-level "Actions" dict):
  {
    "Action class":  str,          # e.g. "Tackling", "Pushing", ...
    "Offence":       str,          # "Offence" | "Between" | "No Offence"
    "Severity":      str,          # "1.0" – "5.0"
    "Upper body part": str,        # optional
    "Contact":       str,          # optional
    "Bodypart":      str,          # optional
    "Clips": [
      {"Url": str, "Clip start": ..., "Clip stop": ...},
      ...
    ]
  }

Usage:
    python scripts/load_data.py --data_root data/raw --splits train valid
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.io import read_video

from config.classes import (
    EVENT_DICTIONARY_action_class,
    EVENT_DICTIONARY_offence_severity_class,
    INVERSE_EVENT_DICTIONARY_action_class,
    INVERSE_EVENT_DICTIONARY_offence_severity_class,
    TARGET_ACTIONS,
)

# ---------------------------------------------------------------------------
# Device — prefer MPS on Apple Silicon, fall back to CPU
# ---------------------------------------------------------------------------
def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# JSON loading helpers
# ---------------------------------------------------------------------------
ANNOTATION_FILENAMES = ("Labels-v2.json", "annotations.json")


def _find_annotation_file(split_dir: Path) -> Path:
    for name in ANNOTATION_FILENAMES:
        candidate = split_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No annotation file found in {split_dir}. "
        f"Expected one of: {ANNOTATION_FILENAMES}"
    )


def load_annotations(split_dir: Path) -> dict:
    annotation_file = _find_annotation_file(split_dir)
    with open(annotation_file, "r") as f:
        data = json.load(f)
    return data


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def filter_target_actions(
    actions: dict,
    target_classes: set = TARGET_ACTIONS,
    require_offence: bool = False,
) -> dict:
    """
    Keep only actions whose 'Action class' is in target_classes.

    Args:
        actions:        The 'Actions' dict from the annotation JSON.
        target_classes: Set of action class strings to keep.
        require_offence: If True, also discard 'No Offence' entries.
    """
    filtered = {}
    for action_id, meta in actions.items():
        action_class = meta.get("Action class", "").strip()
        if action_class not in target_classes:
            continue
        if action_class in ("", "Dont know"):
            continue
        if require_offence and meta.get("Offence", "") == "No Offence":
            continue
        filtered[action_id] = meta
    return filtered


def build_label_vector(meta: dict) -> torch.Tensor:
    """
    Returns a 2-element int64 tensor:
      [action_class_idx, offence_severity_idx]
    """
    action_idx = EVENT_DICTIONARY_action_class.get(
        meta.get("Action class", ""), -1
    )

    offence = meta.get("Offence", "No offence").strip()
    severity = meta.get("Severity", "1.0").strip()

    # Map (Offence, Severity) -> combined offence+severity label
    if offence in ("No Offence", "No offence"):
        sev_idx = EVENT_DICTIONARY_offence_severity_class["No offence"]
    elif severity in ("1.0", "2.0"):
        sev_idx = EVENT_DICTIONARY_offence_severity_class["Offence + No card"]
    elif severity in ("3.0", "4.0"):
        sev_idx = EVENT_DICTIONARY_offence_severity_class["Offence + Yellow card"]
    else:  # 5.0
        sev_idx = EVENT_DICTIONARY_offence_severity_class["Offence + Red card"]

    return torch.tensor([action_idx, sev_idx], dtype=torch.long)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class MVFoulDataset(Dataset):
    """
    Minimal PyTorch Dataset for SoccerNet-MVFoul.

    Each sample is a dict with:
      - "action_id"  : str
      - "clip_paths" : list[Path]  (paths to the .mp4 clips for this action)
      - "label"      : torch.Tensor shape (2,) — [action_idx, severity_idx]
      - "meta"       : dict  (raw annotation fields)
    """

    def __init__(
        self,
        split_dir: Path,
        target_classes: set = TARGET_ACTIONS,
        require_offence: bool = False,
        num_views: int = 2,
        transform=None,
    ):
        self.split_dir = Path(split_dir)
        self.num_views = num_views
        self.transform = transform

        raw = load_annotations(self.split_dir)
        all_actions: dict = raw.get("Actions", raw)  # some versions wrap in "Actions"

        self.actions = filter_target_actions(
            all_actions,
            target_classes=target_classes,
            require_offence=require_offence,
        )
        self.action_ids = sorted(self.actions.keys())

        print(
            f"[{self.split_dir.name}] {len(self.action_ids)} actions "
            f"after filtering for {target_classes}"
        )

    def __len__(self) -> int:
        return len(self.action_ids)

    def __getitem__(self, idx: int) -> dict:
        action_id = self.action_ids[idx]
        meta = self.actions[action_id]

        # Locate clip files on disk
        action_dir = self.split_dir / action_id
        clip_paths = sorted(action_dir.glob("clip_*.mp4")) if action_dir.exists() else []
        clip_paths = clip_paths[: self.num_views]  # cap at num_views

        label = build_label_vector(meta)

        sample = {
            "action_id": action_id,
            "clip_paths": [str(p) for p in clip_paths],
            "label": label,
            "meta": meta,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    def summary(self) -> None:
        """Print class-distribution statistics for the filtered split."""
        action_counts: dict[str, int] = {}
        severity_counts: dict[str, int] = {}

        for action_id in self.action_ids:
            meta = self.actions[action_id]
            ac = meta.get("Action class", "Unknown")
            action_counts[ac] = action_counts.get(ac, 0) + 1

            label = build_label_vector(meta)
            sev_label = INVERSE_EVENT_DICTIONARY_offence_severity_class[label[1].item()]
            severity_counts[sev_label] = severity_counts.get(sev_label, 0) + 1

        print("\n--- Action class distribution ---")
        for k, v in sorted(action_counts.items()):
            print(f"  {k:<22} {v}")

        print("\n--- Offence/Severity distribution ---")
        for k, v in sorted(severity_counts.items()):
            print(f"  {k:<30} {v}")


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------
def make_dataloader(
    split_dir: Path,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,   # 0 = main process (safe on macOS)
    **dataset_kwargs,
) -> DataLoader:
    dataset = MVFoulDataset(split_dir, **dataset_kwargs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=_collate_fn,
    )


def _collate_fn(batch: list[dict]) -> dict:
    """Custom collate: keeps variable-length clip_paths as a list of lists."""
    return {
        "action_ids": [s["action_id"] for s in batch],
        "clip_paths": [s["clip_paths"] for s in batch],
        "labels": torch.stack([s["label"] for s in batch]),
        "metas": [s["meta"] for s in batch],
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Load and inspect MVFoul annotations")
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/raw",
        help="Root directory containing split sub-folders (train, valid, test)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid"],
        choices=["train", "valid", "test", "challenge"],
    )
    parser.add_argument(
        "--target_actions",
        nargs="+",
        default=list(TARGET_ACTIONS),
        help="Action classes to keep (default: Pushing Tackling)",
    )
    parser.add_argument(
        "--require_offence",
        action="store_true",
        help="Drop 'No Offence' entries",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    data_root = Path(args.data_root)
    target_classes = set(args.target_actions)

    for split in args.splits:
        split_dir = data_root / split.capitalize()
        if not split_dir.exists():
            # Try lower-case variant
            split_dir = data_root / split
        if not split_dir.exists():
            print(f"[WARN] Split directory not found: {split_dir}, skipping.")
            continue

        loader = make_dataloader(
            split_dir=split_dir,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            target_classes=target_classes,
            require_offence=args.require_offence,
        )

        loader.dataset.summary()

        # Inspect first batch
        batch = next(iter(loader))
        print(f"\nFirst batch labels shape : {batch['labels'].shape}")
        print(f"First batch action IDs   : {batch['action_ids'][:4]}")
        print(f"First batch clip paths   : {batch['clip_paths'][0]}")
        print()


if __name__ == "__main__":
    main()
