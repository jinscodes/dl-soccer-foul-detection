"""
MVFoul Multi-View Foul Recognition Model
=========================================
Architecture: VARS-inspired Video Swin Transformer (Tiny) backbone
              with Cross-View Attention Aggregation and dual classification heads.

Targets:
  - Foul type   : 8 classes  (Pushing, Tackling, Standing tackling, ...)
  - Severity    : 4 classes  (No offence, No card, Yellow, Red)

Hardware: MacBook M4 Pro — runs on torch.device('mps') with float32.

Usage:
    from models.mvfoul_model import MVFoulModel, MVFoulConfig
    cfg   = MVFoulConfig()
    model = MVFoulModel(cfg).to(torch.device('mps'))
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


# ---------------------------------------------------------------------------
# 1.  CONFIG
# ---------------------------------------------------------------------------

@dataclass
class MVFoulConfig:
    # ── video clip settings ──────────────────────────────────────────────
    num_frames: int       = 16          # frames sampled per clip (T)
    img_size:   int       = 224         # spatial resolution (H = W)
    in_channels: int      = 3

    # ── backbone (Video Swin-T equivalent via 3-D patch embedding + blocks)
    patch_size:  Tuple[int, int, int] = (2, 4, 4)   # (T, H, W)
    embed_dim:   int      = 96          # C_0
    depths:      List[int] = field(default_factory=lambda: [2, 2, 6, 2])
    num_heads:   List[int] = field(default_factory=lambda: [3, 6, 12, 24])
    window_size: Tuple[int, int, int] = (8, 7, 7)   # (T, H, W)
    mlp_ratio:   float    = 4.0
    drop_rate:   float    = 0.0
    attn_drop:   float    = 0.0
    drop_path_rate: float = 0.2

    # ── multi-view aggregation ───────────────────────────────────────────
    max_views:   int      = 4           # dataset has up to 4 views
    agg_heads:   int      = 8
    agg_layers:  int      = 2

    # ── classification heads ─────────────────────────────────────────────
    num_foul_classes:     int = 8       # foul type
    num_severity_classes: int = 4       # offence + severity

    # ── memory / compute ────────────────────────────────────────────────
    # Gradient checkpointing halves activation memory at ~20 % speed cost.
    use_grad_checkpoint: bool = True
    # MPS does not support bfloat16; keep float32 on Apple Silicon.
    dtype: torch.dtype = torch.float32


# ---------------------------------------------------------------------------
# 2.  PRIMITIVE BUILDING BLOCKS
# ---------------------------------------------------------------------------

class DropPath(nn.Module):
    """Stochastic depth (per-sample drop during training)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        noise = torch.rand(shape, dtype=x.dtype, device=x.device).floor_(keep).div_(keep)
        return x * noise


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: Optional[int] = None,
                 out_features: Optional[int] = None, drop: float = 0.0):
        super().__init__()
        hidden = hidden_features or in_features
        out    = out_features    or in_features
        self.fc1  = nn.Linear(in_features, hidden)
        self.act  = nn.GELU()
        self.fc2  = nn.Linear(hidden, out)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


# ---------------------------------------------------------------------------
# 3.  3-D PATCH EMBEDDING  (temporal + spatial)
# ---------------------------------------------------------------------------

class PatchEmbed3D(nn.Module):
    """
    Embeds a video tensor (B, C, T, H, W) into tokens (B, T', H', W', D).
    patch_size = (p_t, p_h, p_w)
    """

    def __init__(self, img_size: int = 224, num_frames: int = 16,
                 patch_size: Tuple[int, int, int] = (2, 4, 4),
                 in_chans: int = 3, embed_dim: int = 96):
        super().__init__()
        self.proj = nn.Conv3d(
            in_chans, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.Tp = num_frames  // patch_size[0]
        self.Hp = img_size    // patch_size[1]
        self.Wp = img_size    // patch_size[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        x = self.proj(x)                          # (B, D, Tp, Hp, Wp)
        x = rearrange(x, 'b d t h w -> b t h w d')
        x = self.norm(x)
        return x                                   # (B, Tp, Hp, Wp, D)


# ---------------------------------------------------------------------------
# 4.  WINDOW ATTENTION  (simplified — no shift for MPS compatibility)
# ---------------------------------------------------------------------------

class WindowAttention3D(nn.Module):
    """
    Local 3-D window multi-head self-attention.
    Window shifting is omitted here for simplicity and MPS stability;
    you can add it back once your baseline is solid.
    """

    def __init__(self, dim: int, window_size: Tuple[int, int, int],
                 num_heads: int, attn_drop: float = 0.0,
                 proj_drop: float = 0.0):
        super().__init__()
        self.dim         = dim
        self.window_size = window_size   # (Wt, Wh, Ww)
        self.num_heads   = num_heads
        head_dim         = dim // num_heads
        self.scale       = head_dim ** -0.5

        self.qkv  = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (num_windows*B, window_vol, C)
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


# ---------------------------------------------------------------------------
# 5.  SWIN TRANSFORMER BLOCK (3-D)
# ---------------------------------------------------------------------------

def window_partition(x: torch.Tensor, ws: Tuple[int, int, int]) -> torch.Tensor:
    """x: (B, T, H, W, C) → (num_windows*B, wt*wh*ww, C)"""
    B, T, H, W, C = x.shape
    wt, wh, ww = ws
    x = x.view(B, T // wt, wt, H // wh, wh, W // ww, ww, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    return windows.view(-1, wt * wh * ww, C)


def window_reverse(windows: torch.Tensor, ws: Tuple[int, int, int],
                   T: int, H: int, W: int) -> torch.Tensor:
    wt, wh, ww = ws
    B = windows.shape[0] // ((T // wt) * (H // wh) * (W // ww))
    x = windows.view(B, T // wt, H // wh, W // ww, wt, wh, ww, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    return x.view(B, T, H, W, -1)


class SwinTransformerBlock3D(nn.Module):
    def __init__(self, dim: int, num_heads: int,
                 window_size: Tuple[int, int, int] = (8, 7, 7),
                 mlp_ratio: float = 4.0,
                 drop: float = 0.0, attn_drop: float = 0.0,
                 drop_path: float = 0.0):
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = WindowAttention3D(dim, window_size, num_heads,
                                       attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = Mlp(dim, int(dim * mlp_ratio), drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H, W, C)
        B, T, H, W, C = x.shape
        shortcut = x
        x = self.norm1(x)
        windows = window_partition(x, self.window_size)
        windows = self.attn(windows)
        x = window_reverse(windows, self.window_size, T, H, W)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# 6.  PATCH MERGING  (downsample between stages)
# ---------------------------------------------------------------------------

class PatchMerging3D(nn.Module):
    """Halves H and W, doubles channels."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm     = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H, W, C)
        B, T, H, W, C = x.shape
        x0 = x[:, :, 0::2, 0::2, :]
        x1 = x[:, :, 1::2, 0::2, :]
        x2 = x[:, :, 0::2, 1::2, :]
        x3 = x[:, :, 1::2, 1::2, :]
        x  = torch.cat([x0, x1, x2, x3], dim=-1)   # (B, T, H/2, W/2, 4C)
        return self.reduction(self.norm(x))


# ---------------------------------------------------------------------------
# 7.  VIDEO SWIN-T BACKBONE
# ---------------------------------------------------------------------------

class VideoSwinBackbone(nn.Module):
    """
    Lightweight Video Swin Transformer (Tiny config by default).
    Outputs a flattened feature vector of size 8 * embed_dim per view.
    """

    def __init__(self, cfg: MVFoulConfig):
        super().__init__()
        self.cfg       = cfg
        self.embed_dim = cfg.embed_dim

        self.patch_embed = PatchEmbed3D(
            img_size=cfg.img_size, num_frames=cfg.num_frames,
            patch_size=cfg.patch_size, in_chans=cfg.in_channels,
            embed_dim=cfg.embed_dim,
        )
        self.pos_drop = nn.Dropout(p=cfg.drop_rate)

        # Stochastic depth schedule
        total_depth  = sum(cfg.depths)
        dpr          = [x.item() for x in torch.linspace(0, cfg.drop_path_rate, total_depth)]
        cur          = 0

        self.stages = nn.ModuleList()
        dims        = [cfg.embed_dim * (2 ** i) for i in range(len(cfg.depths))]

        for stage_idx, (depth, heads) in enumerate(zip(cfg.depths, cfg.num_heads)):
            dim = dims[stage_idx]
            blocks = nn.Sequential(*[
                SwinTransformerBlock3D(
                    dim=dim, num_heads=heads,
                    window_size=cfg.window_size,
                    mlp_ratio=cfg.mlp_ratio,
                    drop=cfg.drop_rate,
                    attn_drop=cfg.attn_drop,
                    drop_path=dpr[cur + i],
                )
                for i in range(depth)
            ])
            self.stages.append(blocks)
            cur += depth

            # Add patch merging after every stage except the last
            if stage_idx < len(cfg.depths) - 1:
                self.stages.append(PatchMerging3D(dim))

        self.out_dim = dims[-1]
        self.norm    = nn.LayerNorm(self.out_dim)
        self.pool    = nn.AdaptiveAvgPool3d(1)

        # Gradient checkpointing flag
        self.use_grad_ckpt = cfg.use_grad_checkpoint

    def _ckpt_forward(self, module, x):
        """Wrap a module call with gradient checkpointing when training."""
        if self.use_grad_ckpt and self.training:
            return torch.utils.checkpoint.checkpoint(module, x, use_reentrant=False)
        return module(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T, H, W)
        Returns:
            feat: (B, out_dim)
        """
        x = self.patch_embed(x)   # (B, Tp, Hp, Wp, D)
        x = self.pos_drop(x)

        for layer in self.stages:
            x = self._ckpt_forward(layer, x)

        x = self.norm(x)                                        # (B, T', H', W', D_out)
        x = rearrange(x, 'b t h w c -> b c t h w')
        x = self.pool(x).flatten(1)                            # (B, D_out)
        return x


# ---------------------------------------------------------------------------
# 8.  CROSS-VIEW ATTENTION AGGREGATOR
# ---------------------------------------------------------------------------

class CrossViewAggregator(nn.Module):
    """
    Treats each view feature as a token and applies stacked Transformer
    encoder layers for cross-view reasoning.

    Input:  (B, V, D)   — V views, each a D-dimensional vector
    Output: (B, D)      — pooled representation
    """

    def __init__(self, embed_dim: int, num_heads: int, num_layers: int,
                 max_views: int = 4, dropout: float = 0.1):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, max_views + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True,
            norm_first=True,          # pre-norm for training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, view_feats: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            view_feats:   (B, V, D) — variable V ≤ max_views
            padding_mask: (B, V) bool, True = position is padding (missing view)
        Returns:
            (B, D) aggregated representation
        """
        B, V, D = view_feats.shape
        cls = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x   = torch.cat([cls, view_feats], dim=1)             # (B, V+1, D)
        x   = x + self.pos_embed[:, :V + 1, :]

        # Build key_padding_mask for Transformer (True = ignore)
        if padding_mask is not None:
            # prepend False for CLS token
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
            key_mask = torch.cat([cls_mask, padding_mask], dim=1)
        else:
            key_mask = None

        x = self.transformer(x, src_key_padding_mask=key_mask)
        return self.norm(x[:, 0])                              # CLS output


# ---------------------------------------------------------------------------
# 9.  CLASSIFICATION HEADS
# ---------------------------------------------------------------------------

class FoulClassifierHead(nn.Module):
    """Shared MLP trunk → two output projections."""

    def __init__(self, in_dim: int, hidden_dim: int,
                 num_foul: int, num_severity: int, dropout: float = 0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.foul_head     = nn.Linear(hidden_dim, num_foul)
        self.severity_head = nn.Linear(hidden_dim, num_severity)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        return self.foul_head(h), self.severity_head(h)


# ---------------------------------------------------------------------------
# 10.  MAIN MODEL
# ---------------------------------------------------------------------------

class MVFoulModel(nn.Module):
    """
    Full MVFoul pipeline:

        [B, V, C, T, H, W]
             │  per-view
             ▼
        VideoSwinBackbone  ──► (B, V, D)
             │
             ▼
        CrossViewAggregator ──► (B, D)
             │
             ▼
        FoulClassifierHead
             │
             ├──► logits_foul     (B, num_foul_classes)
             └──► logits_severity (B, num_severity_classes)

    Args:
        cfg: MVFoulConfig dataclass.
    """

    def __init__(self, cfg: Optional[MVFoulConfig] = None):
        super().__init__()
        self.cfg = cfg or MVFoulConfig()
        cfg = self.cfg

        # ── A. Per-view encoder ──────────────────────────────────────────
        self.backbone = VideoSwinBackbone(cfg)
        feat_dim = self.backbone.out_dim

        # ── B. Cross-view aggregator ─────────────────────────────────────
        self.aggregator = CrossViewAggregator(
            embed_dim=feat_dim,
            num_heads=cfg.agg_heads,
            num_layers=cfg.agg_layers,
            max_views=cfg.max_views,
        )

        # ── C. Dual classification heads ─────────────────────────────────
        self.classifier = FoulClassifierHead(
            in_dim=feat_dim,
            hidden_dim=feat_dim // 2,
            num_foul=cfg.num_foul_classes,
            num_severity=cfg.num_severity_classes,
        )

        self._init_weights()

    # ── weight initialisation ────────────────────────────────────────────

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # ── forward pass ─────────────────────────────────────────────────────

    def forward(
        self,
        clips: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            clips:        (B, V, C, T, H, W) — padded to max_views with zeros
            padding_mask: (B, V) bool — True where a view slot is padding

        Returns:
            dict with keys 'foul_logits' and 'severity_logits'
        """
        B, V, C, T, H, W = clips.shape

        # Encode each view independently (share weights across views)
        # Flatten batch and view dims for one-shot forward through backbone
        clips_flat = rearrange(clips, 'b v c t h w -> (b v) c t h w')
        feats_flat = self.backbone(clips_flat)              # (B*V, D)
        feats      = rearrange(feats_flat, '(b v) d -> b v d', b=B, v=V)

        # Aggregate across views
        agg = self.aggregator(feats, padding_mask=padding_mask)   # (B, D)

        # Classify
        foul_logits, severity_logits = self.classifier(agg)

        return {
            'foul_logits':     foul_logits,      # (B, 8)
            'severity_logits': severity_logits,  # (B, 4)
        }

    # ── loss computation ─────────────────────────────────────────────────

    @staticmethod
    def compute_loss(
        outputs: Dict[str, torch.Tensor],
        foul_labels: torch.Tensor,
        severity_labels: torch.Tensor,
        foul_weight:     float = 1.0,
        severity_weight: float = 1.0,
        class_weights_foul:     Optional[torch.Tensor] = None,
        class_weights_severity: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Weighted cross-entropy for both heads.
        Pass class_weights to address MVFoul's severe class imbalance.
        """
        loss_foul = F.cross_entropy(
            outputs['foul_logits'], foul_labels,
            weight=class_weights_foul,
        )
        loss_sev = F.cross_entropy(
            outputs['severity_logits'], severity_labels,
            weight=class_weights_severity,
        )
        total = foul_weight * loss_foul + severity_weight * loss_sev
        return {'total': total, 'foul': loss_foul, 'severity': loss_sev}

    # ── parameter groups for differential LR ─────────────────────────────

    def param_groups(self, base_lr: float = 1e-4, backbone_lr_scale: float = 0.1):
        """
        Lower LR for the backbone (fine-tuning pretrained weights),
        full LR for the new aggregator and classifier.
        """
        backbone_params  = list(self.backbone.parameters())
        head_params      = (list(self.aggregator.parameters()) +
                            list(self.classifier.parameters()))
        return [
            {'params': backbone_params, 'lr': base_lr * backbone_lr_scale},
            {'params': head_params,     'lr': base_lr},
        ]

    # ── helpers ───────────────────────────────────────────────────────────

    def freeze_backbone(self):
        """Call this to fine-tune only the head layers."""
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def unfreeze_backbone(self):
        for p in self.backbone.parameters():
            p.requires_grad_(True)

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (
            p for p in self.parameters() if p.requires_grad
        )
        return sum(p.numel() for p in params)


# ---------------------------------------------------------------------------
# 11.  QUICK SANITY CHECK
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    device = (
        torch.device('mps')
        if torch.backends.mps.is_available()
        else torch.device('cpu')
    )
    print(f'Using device: {device}')

    cfg   = MVFoulConfig(num_frames=16, img_size=224)
    model = MVFoulModel(cfg).to(device)
    model.eval()

    B, V = 2, 3   # batch of 2, up to 3 views (4th is padding)
    clips        = torch.randn(B, V, 3, cfg.num_frames, cfg.img_size, cfg.img_size, device=device)
    padding_mask = torch.zeros(B, V, dtype=torch.bool, device=device)  # no padding here

    with torch.no_grad():
        out = model(clips, padding_mask)

    print(f'foul_logits:     {out["foul_logits"].shape}')     # (2, 8)
    print(f'severity_logits: {out["severity_logits"].shape}') # (2, 4)
    print(f'Trainable params: {model.num_parameters():,}')
