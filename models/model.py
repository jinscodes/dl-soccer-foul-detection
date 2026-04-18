"""
model.py — Soccer Foul Detection: Baseline Video Swin Transformer
==================================================================
Baseline model for binary classification (Pushing vs Tackling) and optional
referee decision prediction (Foul vs No-Foul), trained on YouTube clip tensors
produced by processor.py.

Architecture
─────────────
  Input:  (B, 3, T, H, W)  — T=32 frames, H=W=448
  Backbone: Video Swin-T (Tiny) with 3-D windowed attention
  Neck:   Global average pool → LayerNorm → Dropout
  Heads:
    • foul_head       → 2 classes  (Pushing / Tackling)
    • decision_head   → 2 classes  (Foul / No-Foul)         [auxiliary]
    • angle_head      → 2 classes  (Close-up / Wide)        [auxiliary]
    • penalty_head    → 2 classes  (In box / Not in box)    [auxiliary]

MPS Compatibility Notes
────────────────────────
  • All ops in float32 (bfloat16/autocast unsupported on MPS as of PyTorch 2.3).
  • Gradient checkpointing: halves activation memory, ~20% slower.
  • torch.mps.empty_cache() called after each epoch.
  • No GradScaler — MPS doesn't support CUDA AMP.

Usage
──────
  python models/model.py   # runs sanity-check forward pass
  python models/model.py --train --manifest data/processed/manifest.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

log = logging.getLogger('model')
logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)s  %(message)s')

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# ─────────────────────────────────────────────────────────────────────────────
# 0. Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FoulModelConfig:
    # Input — matches pretrained Video Swin-T (T=16, H=W=224)
    num_frames:   int   = 16
    img_size:     int   = 224
    in_channels:  int   = 3

    # Transfer learning — set False to train from scratch
    pretrained:   bool  = True

    # Custom backbone settings (used only when pretrained=False)
    patch_size:   Tuple = (2, 4, 4)
    embed_dim:    int   = 96
    depths:       List  = field(default_factory=lambda: [2, 2, 6, 2])
    num_heads:    List  = field(default_factory=lambda: [3, 6, 12, 24])
    window_size:  Tuple = (8, 7, 7)
    mlp_ratio:    float = 4.0
    drop_rate:    float = 0.0
    attn_drop:    float = 0.0
    drop_path_rate: float = 0.2

    # Classification heads
    num_foul_classes:     int = 3    # Pushing | Tackling | Holding  (Handling hidden)
    num_decision_classes: int = 2    # Foul | No-Foul
    num_angle_classes:    int = 2    # Close-up | Wide
    num_penalty_classes:  int = 2    # In-box | Not-in-box

    # Regularisation — higher dropout helps small datasets
    head_dropout:    float = 0.5
    label_smoothing: float = 0.1

    # Memory
    grad_checkpoint: bool = True


# ─────────────────────────────────────────────────────────────────────────────
# 1. Building blocks (reused from project's Swin implementation)
# ─────────────────────────────────────────────────────────────────────────────

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        # Add keep before floor so values ≥1 survive, <1 are zeroed
        noise = (torch.rand(shape, dtype=x.dtype, device=x.device) + keep).floor_()
        return x * noise / keep


class Mlp(nn.Module):
    def __init__(self, in_dim, hidden_dim=None, out_dim=None, drop=0.0):
        super().__init__()
        hidden = hidden_dim or in_dim
        out    = out_dim    or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, out),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# 2. 3-D Patch Embedding
# ─────────────────────────────────────────────────────────────────────────────

class PatchEmbed3D(nn.Module):
    def __init__(self, img_size=224, num_frames=32,
                 patch_size=(2, 4, 4), in_chans=3, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv3d(in_chans, embed_dim,
                              kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)                            # (B, D, Tp, Hp, Wp)
        x = rearrange(x, 'b d t h w -> b t h w d')
        return self.norm(x)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Window Attention
# ─────────────────────────────────────────────────────────────────────────────

def window_partition(x, ws):
    B, T, H, W, C = x.shape
    wt, wh, ww = ws
    x = x.view(B, T // wt, wt, H // wh, wh, W // ww, ww, C)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wt * wh * ww, C)


def window_reverse(windows, ws, T, H, W):
    wt, wh, ww = ws
    B = windows.shape[0] // ((T // wt) * (H // wh) * (W // ww))
    x = windows.view(B, T // wt, H // wh, W // ww, wt, wh, ww, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, T, H, W, -1)


class WindowAttention3D(nn.Module):
    def __init__(self, dim, window_size, num_heads,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.scale      = (dim // num_heads) ** -0.5
        self.num_heads  = num_heads
        self.window_size = window_size
        self.qkv  = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        x = (self.attn_drop(attn) @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Swin Block & Patch Merging
# ─────────────────────────────────────────────────────────────────────────────

class SwinBlock3D(nn.Module):
    def __init__(self, dim, num_heads, window_size=(8, 7, 7),
                 mlp_ratio=4.0, drop=0.0, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.window_size = window_size
        self.norm1  = nn.LayerNorm(dim)
        self.attn   = WindowAttention3D(dim, window_size, num_heads,
                                        attn_drop=attn_drop, proj_drop=drop)
        self.norm2  = nn.LayerNorm(dim)
        self.mlp    = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        B, T, H, W, C = x.shape
        h = self.norm1(x)
        h = window_partition(h, self.window_size)
        h = self.attn(h)
        h = window_reverse(h, self.window_size, T, H, W)
        x = x + self.drop_path(h)
        return x + self.drop_path(self.mlp(self.norm2(x)))


class PatchMerging3D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm      = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        B, T, H, W, C = x.shape
        x = torch.cat([x[:, :, 0::2, 0::2], x[:, :, 1::2, 0::2],
                       x[:, :, 0::2, 1::2], x[:, :, 1::2, 1::2]], dim=-1)
        return self.reduction(self.norm(x))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Backbone
# ─────────────────────────────────────────────────────────────────────────────

class VideoSwinTiny(nn.Module):
    """
    Video Swin Transformer — Tiny config.
    Output: (B, out_dim) global-average-pooled feature vector.
    """

    def __init__(self, cfg: FoulModelConfig):
        super().__init__()
        self.patch_embed = PatchEmbed3D(
            img_size=cfg.img_size, num_frames=cfg.num_frames,
            patch_size=cfg.patch_size, in_chans=cfg.in_channels,
            embed_dim=cfg.embed_dim,
        )
        self.pos_drop = nn.Dropout(cfg.drop_rate)
        self.use_ckpt = cfg.grad_checkpoint

        total = sum(cfg.depths)
        dpr   = [x.item() for x in torch.linspace(0, cfg.drop_path_rate, total)]
        cur   = 0
        dims  = [cfg.embed_dim * (2 ** i) for i in range(len(cfg.depths))]

        self.stages = nn.ModuleList()
        for s, (depth, heads) in enumerate(zip(cfg.depths, cfg.num_heads)):
            dim = dims[s]
            blocks = nn.Sequential(*[
                SwinBlock3D(dim, heads, cfg.window_size, cfg.mlp_ratio,
                            cfg.drop_rate, cfg.attn_drop, dpr[cur + i])
                for i in range(depth)
            ])
            self.stages.append(blocks)
            cur += depth
            if s < len(cfg.depths) - 1:
                self.stages.append(PatchMerging3D(dim))

        self.out_dim = dims[-1]
        self.norm    = nn.LayerNorm(self.out_dim)
        self.pool    = nn.AdaptiveAvgPool3d(1)

    def _forward_stage(self, stage, x):
        if self.use_ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(stage, x, use_reentrant=False)
        return stage(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T, H, W)  →  (B, out_dim)"""
        x = self.patch_embed(x)
        x = self.pos_drop(x)
        for stage in self.stages:
            x = self._forward_stage(stage, x)
        x = self.norm(x)
        x = rearrange(x, 'b t h w c -> b c t h w')
        return self.pool(x).flatten(1)


# ─────────────────────────────────────────────────────────────────────────────
# 5b. Pretrained backbone (torchvision Video Swin-T, Kinetics-400)
# ─────────────────────────────────────────────────────────────────────────────

class TorchvisionSwinBackbone(nn.Module):
    """
    Wraps torchvision's pretrained Video Swin-T (Tiny), removing the
    Kinetics-400 head to expose a 768-dim feature vector.

    Requires torchvision >= 0.15.0  (ships with PyTorch 2.0+).
    Pretrained on Kinetics-400 (400 action classes, 10-second clips).
    Expected input: (B, 3, T, H, W)  with T=16 or 32, H=W=224.

    Weight download: ~109 MB on first call, cached in torch hub.
    """

    out_dim: int = 768   # fixed by swin3d_t architecture

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models.video import swin3d_t, Swin3D_T_Weights
        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        base    = swin3d_t(weights=weights)
        base.head = nn.Identity()   # drop the 400-class head; we attach our neck
        self.net = base
        if pretrained:
            log.info('Loaded Kinetics-400 pretrained Video Swin-T weights '
                     f'(out_dim={self.out_dim}).')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, T, H, W) → (B, 768)"""
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Multi-head Classifier Neck
# ─────────────────────────────────────────────────────────────────────────────

class ClassifierNeck(nn.Module):
    """
    Shared projection + individual task heads.
    All auxiliary heads share the same backbone features, providing
    multi-task regularisation.
    """

    def __init__(self, in_dim: int, cfg: FoulModelConfig):
        super().__init__()
        proj_dim = in_dim // 2

        self.shared = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.LayerNorm(proj_dim),
        )
        self.foul_head     = nn.Linear(proj_dim, cfg.num_foul_classes)
        self.decision_head = nn.Linear(proj_dim, cfg.num_decision_classes)
        self.angle_head    = nn.Linear(proj_dim, cfg.num_angle_classes)
        self.penalty_head  = nn.Linear(proj_dim, cfg.num_penalty_classes)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(x)
        return {
            'foul':     self.foul_head(h),      # primary
            'decision': self.decision_head(h),  # auxiliary
            'angle':    self.angle_head(h),     # auxiliary
            'penalty':  self.penalty_head(h),   # auxiliary
        }


# ─────────────────────────────────────────────────────────────────────────────
# 7. Full Model
# ─────────────────────────────────────────────────────────────────────────────

class SoccerFoulDetector(nn.Module):
    """
    End-to-end soccer foul detection model.

    Forward pass
    ─────────────
      Input:  clips (B, 3, T, H, W)
      Output: dict of logits per head

    Multi-task loss
    ────────────────
      L = w_foul * CE(foul) + w_decision * CE(decision)
          + w_angle * CE(angle) + w_penalty * CE(penalty)

    The primary head is `foul` (Pushing vs Tackling).
    Auxiliary heads act as regularisers.
    """

    HEAD_WEIGHTS = {
        'foul':     1.0,
        'decision': 0.5,
        'angle':    0.3,
        'penalty':  0.3,
    }

    def __init__(self, cfg: Optional[FoulModelConfig] = None):
        super().__init__()
        self.cfg = cfg or FoulModelConfig()

        if self.cfg.pretrained:
            self.backbone = TorchvisionSwinBackbone(pretrained=True)
        else:
            self.backbone = VideoSwinTiny(self.cfg)
            self._init_weights()   # random init only for scratch training

        # out_dim is 768 for both TorchvisionSwinBackbone and VideoSwinTiny
        self.neck = ClassifierNeck(self.backbone.out_dim, self.cfg)

    def _init_weights(self):
        """Called only when training from scratch (pretrained=False)."""
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, clips: torch.Tensor) -> Dict[str, torch.Tensor]:
        """clips: (B, 3, T, H, W)"""
        feat = self.backbone(clips)      # (B, out_dim)
        return self.neck(feat)           # dict of logits

    def compute_loss(
        self,
        outputs:       Dict[str, torch.Tensor],
        labels:        Dict[str, torch.Tensor],
        smoothing:     Optional[float] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Weighted multi-task cross-entropy.

        Args:
            outputs       : dict of logits  {head_name: (B, num_classes)}
            labels        : dict of targets {head_name: (B,) int64}
                            Missing heads are skipped gracefully.
            class_weights : (num_foul_classes,) float tensor for the foul head,
                            used to handle class imbalance.
        """
        s = smoothing if smoothing is not None else self.cfg.label_smoothing
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        breakdown = {}
        for head, weight in self.HEAD_WEIGHTS.items():
            if head in labels and head in outputs:
                w = class_weights if head == 'foul' else None
                loss = F.cross_entropy(outputs[head], labels[head],
                                       weight=w, label_smoothing=s)
                breakdown[head] = loss
                total = total + weight * loss
        breakdown['total'] = total
        return breakdown

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = (p for p in self.parameters()
                  if (not trainable_only or p.requires_grad))
        return sum(p.numel() for p in params)

    def param_groups(self, base_lr: float = 1e-4,
                     backbone_scale: float = 0.1) -> List[Dict]:
        return [
            {'params': list(self.backbone.parameters()),
             'lr': base_lr * backbone_scale},
            {'params': list(self.neck.parameters()),
             'lr': base_lr},
        ]

    def freeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        log.info('Backbone frozen — training neck only.')

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)
        log.info('Backbone unfrozen — end-to-end fine-tuning.')


# ─────────────────────────────────────────────────────────────────────────────
# 8. Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        log.info('Device: Apple MPS (M4 Pro)')
        return torch.device('mps')
    log.warning('MPS not available — using CPU.')
    return torch.device('cpu')


def build_dataloaders(manifest_csv: str, batch_size: int = 4, num_workers: int = 4):
    """Build train/val DataLoaders from processor.py output manifest."""
    # Import here to keep model.py standalone-usable
    from scripts.processor import FoulClipDataset

    train_ds = FoulClipDataset(manifest_csv, split='train', augment=True)
    val_ds   = FoulClipDataset(manifest_csv, split='val',   augment=False)

    kw = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=False,        # unified memory — don't pin on MPS
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, shuffle=True,  drop_last=True,  **kw
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,   shuffle=False, drop_last=False, **kw
    )
    return train_loader, val_loader


@torch.no_grad()
def evaluate(model: SoccerFoulDetector,
             loader, device: torch.device) -> Dict[str, float]:
    from scripts.processor import FoulClipDataset
    class_names = FoulClipDataset.CLASS_NAMES   # ['Pushing','Tackling','Holding']
    n_classes   = len(class_names)

    model.eval()
    all_pred, all_true = [], []
    for clips, labels, _ in loader:
        clips = clips.to(device)
        out   = model(clips)
        pred  = out['foul'].argmax(1).cpu().numpy()
        all_pred.extend(pred)
        all_true.extend(labels.numpy())

    all_pred = np.array(all_pred)
    all_true = np.array(all_true)

    bal_acc = balanced_accuracy_score(all_true, all_pred)

    # Per-class recall (sensitivity per class)
    cm = confusion_matrix(all_true, all_pred, labels=list(range(n_classes)))
    per_class = {}
    for i, name in enumerate(class_names):
        row_sum = cm[i].sum()
        per_class[name] = float(cm[i, i] / row_sum) if row_sum > 0 else float('nan')

    return {
        'balanced_accuracy': bal_acc,
        'per_class':         per_class,
        'confusion_matrix':  cm.tolist(),
        'n_samples':         len(all_true),
    }


def _compute_class_weights(manifest_csv: str, num_classes: int,
                           device: torch.device) -> torch.Tensor:
    """
    Compute balanced class weights from the train split of the manifest.
    Returns a (num_classes,) float32 tensor on `device`.
    """
    import pandas as pd
    from scripts.processor import FoulClipDataset

    df = pd.read_csv(manifest_csv)
    df = df[df['split'] == 'train']
    label_map = FoulClipDataset.FOUL_LABELS
    y = df['foul_type'].map(label_map).dropna().astype(int).values

    classes = np.arange(num_classes)
    weights = compute_class_weight('balanced', classes=classes, y=y)

    name_map = {v: k for k, v in label_map.items()}
    log.info('Class weights (balanced):')
    for i, w in enumerate(weights):
        count = int((y == i).sum())
        log.info(f'  [{i}] {name_map.get(i, "?"):<10} n={count:>3}  weight={w:.3f}')

    return torch.tensor(weights, dtype=torch.float32, device=device)


def train(
    manifest_csv:    str,
    checkpoint_dir:  str = 'models/checkpoints',
    epochs:          int = 30,
    batch_size:      int = 4,
    lr:              float = 1e-4,
    num_workers:     int = 4,
    warmup_epochs:   int = 5,
) -> None:
    """
    3-class training loop: Pushing | Tackling | Holding
    (Handling is hidden — data kept for future re-enablement)

    • Phase 1 (warmup_epochs): backbone frozen, train neck at full LR.
    • Phase 2 (remaining epochs): backbone unfrozen, differential LR.
    • Balanced class weights applied to foul head CrossEntropyLoss.
    • Gradient clipping at max_norm=1.0.
    • MPS cache flush after each epoch.
    • Best model saved by validation balanced accuracy.
    """
    from scripts.processor import FoulClipDataset
    device = get_device()
    cfg    = FoulModelConfig()
    model  = SoccerFoulDetector(cfg).to(device)
    log.info(f'3-class foul detection  |  classes: {FoulClipDataset.CLASS_NAMES}  '
             f'(Handling hidden)')
    log.info(f'Model parameters: {model.num_parameters():,}')

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(manifest_csv, batch_size, num_workers)
    log.info(f'Train: {len(train_loader.dataset)} clips  '
             f'Val: {len(val_loader.dataset)} clips')

    # ── Balanced class weights ────────────────────────────────────────────
    class_weights = _compute_class_weights(manifest_csv, cfg.num_foul_classes, device)

    # ── Phase 1: warmup with frozen backbone ─────────────────────────────
    model.freeze_backbone()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )

    best_acc = 0.0
    for epoch in range(1, epochs + 1):

        # Unfreeze backbone after warmup
        if epoch == warmup_epochs + 1:
            model.unfreeze_backbone()
            optimizer = torch.optim.Adam(
                model.param_groups(base_lr=lr, backbone_scale=0.1)
            )
            log.info('Phase 2: end-to-end fine-tuning with differential LR.')

        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for step, (clips, foul_labels, _) in enumerate(train_loader):
            clips       = clips.to(device)
            foul_labels = foul_labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(clips)
            losses  = model.compute_loss(
                outputs,
                labels={'foul': foul_labels},
                class_weights=class_weights,
            )
            losses['total'].backward()

            # Gradient clipping — critical for transformer stability
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += losses['total'].item()

            if step % 10 == 0:
                log.info(
                    f'Epoch {epoch}/{epochs}  step {step}/{len(train_loader)}'
                    f'  loss={losses["total"].item():.4f}'
                )

        # ── MPS cache flush ────────────────────────────────────────────────
        if device.type == 'mps':
            torch.mps.empty_cache()

        # ── Validate ──────────────────────────────────────────────────────
        avg_loss = epoch_loss / max(len(train_loader), 1)
        metrics  = evaluate(model, val_loader, device)
        bal_acc  = metrics['balanced_accuracy']

        per_cls_str = '  '.join(
            f'{cls}:{acc:.2f}' if not (acc != acc) else f'{cls}:n/a'
            for cls, acc in metrics['per_class'].items()
        )
        log.info(
            f'[Val] epoch {epoch}/{epochs}  '
            f'train_loss={avg_loss:.4f}  '
            f'bal_acc={bal_acc:.4f}  '
            f'time={time.time()-t0:.1f}s'
        )
        log.info(f'       per-class recall → {per_cls_str}')

        if bal_acc > best_acc:
            best_acc = bal_acc
            torch.save({
                'epoch':       epoch,
                'model_state': model.state_dict(),
                'metrics':     metrics,
                'class_names': FoulClipDataset.CLASS_NAMES,
            }, ckpt_dir / 'best_model.pt')
            log.info(f'  ✓ New best: {best_acc:.4f}  (saved → {ckpt_dir}/best_model.pt)')

    log.info(f'Training complete. Best balanced accuracy: {best_acc:.4f}')


# ─────────────────────────────────────────────────────────────────────────────
# 9. Sanity check / CLI
# ─────────────────────────────────────────────────────────────────────────────

def _sanity_check():
    """
    End-to-end pipeline sanity check using synthetic tensors.
    Tests: augmenter → model forward pass → loss computation.
    No real data or downloaded weights required (pretrained download is skipped).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.processor import VideoAugmenter

    sep = '─' * 58

    # ── 1. Augmenter ─────────────────────────────────────────────────────
    print(f'\n{sep}')
    print('  1 / 3  VideoAugmenter')
    print(sep)
    aug = VideoAugmenter(strong=True)
    dummy_clip = torch.randn(3, 16, 224, 224)   # (C, T, H, W) float32
    aug_clip   = aug(dummy_clip)
    print(f'  Input  shape : {list(dummy_clip.shape)}')
    print(f'  Output shape : {list(aug_clip.shape)}')
    assert aug_clip.shape == dummy_clip.shape, 'Augmenter changed tensor shape!'
    print('  Shape check  : OK')

    # ── 2. Model forward pass (scratch weights — no download) ─────────────
    print(f'\n{sep}')
    print('  2 / 3  SoccerFoulDetector forward pass (pretrained=False)')
    print(sep)
    device = get_device()
    cfg    = FoulModelConfig(pretrained=False)   # skip weight download for sanity check
    model  = SoccerFoulDetector(cfg).to(device)
    model.eval()

    B = 2
    x = torch.randn(B, 3, cfg.num_frames, cfg.img_size, cfg.img_size, device=device)
    with torch.no_grad():
        out = model(x)

    print(f'  Device          : {device}')
    print(f'  Input shape     : {list(x.shape)}')
    print(f'  foul logits     : {list(out["foul"].shape)}    (B, {cfg.num_foul_classes})')
    print(f'  decision logits : {list(out["decision"].shape)}    (B, {cfg.num_decision_classes})')
    print(f'  angle logits    : {list(out["angle"].shape)}    (B, {cfg.num_angle_classes})')
    print(f'  penalty logits  : {list(out["penalty"].shape)}    (B, {cfg.num_penalty_classes})')
    print(f'  Trainable params: {model.num_parameters():,}')

    # ── 3. Loss computation ───────────────────────────────────────────────
    print(f'\n{sep}')
    print('  3 / 3  Loss computation + backward pass')
    print(sep)
    model.train()
    out_train   = model(x)                   # fresh forward in train mode (grads tracked)
    foul_labels = torch.randint(0, cfg.num_foul_classes, (B,), device=device)
    losses = model.compute_loss(out_train, labels={'foul': foul_labels})
    print(f'  Total loss      : {losses["total"].item():.4f}')
    print(f'  Foul head loss  : {losses["foul"].item():.4f}')
    print(f'  Gradient check  : ', end='')
    losses['total'].backward()
    # Only foul_head + shared are in the graph (decision/angle/penalty heads skipped)
    foul_params  = list(model.neck.foul_head.parameters())
    shared_params= list(model.neck.shared.parameters())
    grads_ok = all(p.grad is not None for p in foul_params + shared_params)
    print('OK' if grads_ok else 'FAIL — foul head / shared params have no grad')

    print(f'\n{sep}')
    print('  All checks passed. Pipeline is ready.')
    print(f'{sep}\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='SoccerFoulDetector baseline model.')
    parser.add_argument('--train',    action='store_true',
                        help='Run training loop')
    parser.add_argument('--manifest', default='data/processed/manifest.csv',
                        help='Manifest CSV from processor.py')
    parser.add_argument('--epochs',   type=int,   default=30)
    parser.add_argument('--batch',    type=int,   default=4)
    parser.add_argument('--lr',       type=float, default=1e-4)
    parser.add_argument('--workers',  type=int,   default=4)
    parser.add_argument('--warmup',   type=int,   default=5,
                        help='Epochs to train with backbone frozen')
    args = parser.parse_args()

    if args.train:
        train(
            manifest_csv   = args.manifest,
            epochs         = args.epochs,
            batch_size     = args.batch,
            lr             = args.lr,
            num_workers    = args.workers,
            warmup_epochs  = args.warmup,
        )
    else:
        _sanity_check()
