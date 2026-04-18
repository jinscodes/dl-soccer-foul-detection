"""
Training Script — MVFoul on Apple M4 Pro (MPS)
================================================
Run:
    python scripts/train.py --config config/train_config.yaml

Key MPS-specific choices:
  • dtype=float32  — bfloat16 / autocast not fully supported on MPS yet.
  • GradScaler disabled on MPS — use plain backward().
  • Gradient clipping — essential for Swin-style models.
  • Gradient checkpointing in backbone — halves activation memory.
  • Empty MPS cache after each epoch — reclaims fragmented GPU memory.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# project imports
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mvfoul_model import MVFoulConfig, MVFoulModel
from scripts.dataset import FOUL_CLASSES, SEVERITY_CLASSES, build_dataloader

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s  %(levelname)s  %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        log.info('Hardware: Apple MPS')
        return torch.device('mps')
    log.warning('MPS not available — falling back to CPU.')
    return torch.device('cpu')


def compute_class_weights(labels: list, num_classes: int,
                          device: torch.device) -> torch.Tensor:
    """Inverse-frequency weights to handle MVFoul's class imbalance."""
    counts = torch.zeros(num_classes)
    for l in labels:
        counts[l] += 1
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    return weights.to(device)


@torch.no_grad()
def evaluate(model: MVFoulModel, loader, device: torch.device) -> dict:
    model.eval()
    all_foul_pred, all_foul_true = [], []
    all_sev_pred,  all_sev_true  = [], []

    for batch in loader:
        clips        = batch['clips'].to(device)
        padding_mask = batch['padding_mask'].to(device)
        foul_true    = batch['foul_label'].numpy()
        sev_true     = batch['severity_label'].numpy()

        out = model(clips, padding_mask)
        all_foul_pred.extend(out['foul_logits'].argmax(1).cpu().numpy())
        all_sev_pred.extend( out['severity_logits'].argmax(1).cpu().numpy())
        all_foul_true.extend(foul_true)
        all_sev_true.extend( sev_true)

    bal_acc_foul = balanced_accuracy_score(all_foul_true, all_foul_pred)
    bal_acc_sev  = balanced_accuracy_score(all_sev_true,  all_sev_pred)
    return {
        'bal_acc_foul':     bal_acc_foul,
        'bal_acc_severity': bal_acc_sev,
        'mean_bal_acc':     (bal_acc_foul + bal_acc_sev) / 2,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(cfg_path: str):
    with open(cfg_path) as f:
        cfg_dict = json.load(f)

    device = get_device()

    # ── Model ──────────────────────────────────────────────────────────────
    model_cfg = MVFoulConfig(
        num_frames=cfg_dict.get('num_frames', 16),
        img_size=cfg_dict.get('img_size', 224),
        use_grad_checkpoint=True,   # always ON for MPS memory efficiency
    )
    model = MVFoulModel(model_cfg).to(device)
    log.info(f'Trainable parameters: {model.num_parameters():,}')

    # ── Data ───────────────────────────────────────────────────────────────
    train_loader = build_dataloader(
        annotation_path=cfg_dict['train_annotation'],
        video_root=cfg_dict['video_root'],
        batch_size=cfg_dict.get('batch_size', 4),
        num_workers=cfg_dict.get('num_workers', 4),
        num_frames=model_cfg.num_frames,
        img_size=model_cfg.img_size,
        is_train=True,
    )
    val_loader = build_dataloader(
        annotation_path=cfg_dict['val_annotation'],
        video_root=cfg_dict['video_root'],
        batch_size=cfg_dict.get('batch_size', 4),
        num_workers=cfg_dict.get('num_workers', 4),
        num_frames=model_cfg.num_frames,
        img_size=model_cfg.img_size,
        is_train=False,
    )

    # ── Class weights (imbalance fix) ──────────────────────────────────────
    foul_labels = [s['foul_label'] for s in train_loader.dataset.samples]
    sev_labels  = [s['severity_label'] for s in train_loader.dataset.samples]
    cw_foul = compute_class_weights(foul_labels, model_cfg.num_foul_classes, device)
    cw_sev  = compute_class_weights(sev_labels,  model_cfg.num_severity_classes, device)

    # ── Optimiser — differential LR ────────────────────────────────────────
    base_lr    = cfg_dict.get('lr', 1e-4)
    param_groups = model.param_groups(base_lr=base_lr, backbone_lr_scale=0.1)
    optimizer  = AdamW(param_groups, weight_decay=cfg_dict.get('weight_decay', 0.01))

    num_epochs = cfg_dict.get('epochs', 30)
    scheduler  = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    # ── Checkpoint dir ─────────────────────────────────────────────────────
    ckpt_dir = Path(cfg_dict.get('checkpoint_dir', 'models/checkpoints'))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_score = 0.0

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            clips        = batch['clips'].to(device)         # (B, V, 3, T, H, W)
            padding_mask = batch['padding_mask'].to(device)
            foul_labels_b = batch['foul_label'].to(device)
            sev_labels_b  = batch['severity_label'].to(device)

            optimizer.zero_grad(set_to_none=True)

            # ── Forward ───────────────────────────────────────────────────
            # NOTE: No autocast on MPS — use native float32
            out = model(clips, padding_mask)

            losses = MVFoulModel.compute_loss(
                out, foul_labels_b, sev_labels_b,
                class_weights_foul=cw_foul,
                class_weights_severity=cw_sev,
            )

            losses['total'].backward()

            # Gradient clipping — important for transformer stability
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += losses['total'].item()

            if step % 20 == 0:
                log.info(
                    f'Epoch {epoch}/{num_epochs}  step {step}/{len(train_loader)}'
                    f'  loss={losses["total"].item():.4f}'
                    f'  foul={losses["foul"].item():.4f}'
                    f'  sev={losses["severity"].item():.4f}'
                )

        scheduler.step()

        # ── Free MPS cache after every epoch ──────────────────────────────
        if device.type == 'mps':
            torch.mps.empty_cache()

        # ── Validation ────────────────────────────────────────────────────
        metrics = evaluate(model, val_loader, device)
        log.info(
            f'[Val] epoch {epoch}  '
            f'bal_acc_foul={metrics["bal_acc_foul"]:.4f}  '
            f'bal_acc_sev={metrics["bal_acc_severity"]:.4f}  '
            f'mean={metrics["mean_bal_acc"]:.4f}  '
            f'time={time.time()-t0:.1f}s'
        )

        if metrics['mean_bal_acc'] > best_score:
            best_score = metrics['mean_bal_acc']
            ckpt_path  = ckpt_dir / 'best_model.pt'
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'metrics':     metrics,
                'cfg':         cfg_dict,
            }, ckpt_path)
            log.info(f'✓ New best: {best_score:.4f}  →  saved to {ckpt_path}')

    log.info(f'Training complete. Best mean balanced accuracy: {best_score:.4f}')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str,
                        default='config/train_config.json',
                        help='Path to training config JSON.')
    args = parser.parse_args()
    train(args.config)
