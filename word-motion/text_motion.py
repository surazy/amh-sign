"""AfroXLM-R to SMPL-X/HaMeR motion models (Temporal Transformer + Cosine Basis)."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class TextMotionCosine(nn.Module):
    """Pooled AfroXLM-R encoder -> residual MLP -> cosine basis trajectories."""

    def __init__(self, backbone, channels, phases, rank=72, revision=None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone, revision=revision)
        self.encoder.requires_grad_(False)
        for layer in self.encoder.encoder.layer[-8:]:
            layer.requires_grad_(True)
        width = self.encoder.config.hidden_size
        self.attn = nn.Linear(width, 1)
        self.in_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1024), nn.GELU())
        self.res1 = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024))
        self.res2 = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024))
        self.coefficients = nn.Linear(1024, rank * channels)
        self.duration = nn.Linear(1024, 1)
        t = (torch.arange(phases) + 0.5) / phases
        basis = torch.cos(math.pi * t[:, None] * torch.arange(rank))
        self.register_buffer("basis", basis)
        self.channels = channels
        nn.init.normal_(self.coefficients.weight, std=0.001)
        nn.init.zeros_(self.coefficients.bias)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        for layer in self.encoder.encoder.layer[-8:]:
            layer.train(mode)
        return self

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        mean_pool = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        scores = self.attn(hidden).masked_fill(~mask.bool(), -1e4)
        attn_pool = (hidden * torch.softmax(scores, dim=1)).sum(1)
        pooled = 0.5 * mean_pool + 0.5 * attn_pool
        h = self.in_proj(pooled)
        h = F.gelu(h + self.res1(h))
        z = F.gelu(h + self.res2(h))
        coeff = self.coefficients(z).reshape(len(z), -1, self.channels)
        return self.basis @ coeff, self.duration(z).squeeze(-1)


class TextMotionTemporal(nn.Module):
    """Decodes frame-by-frame motion via cross-attention over AfroXLM-R token states."""

    def __init__(self, backbone: str, channels: int, phases: int, d_model: int = 512,
                 nhead: int = 8, num_layers: int = 4, revision: str | None = None):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone, revision=revision)
        self.encoder.requires_grad_(False)
        for layer in self.encoder.encoder.layer[-8:]:
            layer.requires_grad_(True)
        enc_width = self.encoder.config.hidden_size
        self.mem_proj = nn.Sequential(nn.LayerNorm(enc_width), nn.Linear(enc_width, d_model))

        pos = torch.arange(phases, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(phases, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("phase_pe", pe.unsqueeze(0))

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.motion_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, channels))
        self.dur_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.phases = phases
        self.channels = channels

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        for layer in self.encoder.encoder.layer[-8:]:
            layer.train(mode)
        return self

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        memory = self.mem_proj(hidden)
        pad_mask = ~attention_mask.bool()
        queries = self.phase_pe.expand(len(input_ids), -1, -1)
        decoded = self.decoder(tgt=queries, memory=memory, memory_key_padding_mask=pad_mask)
        motion = self.motion_head(decoded)
        mask = attention_mask.unsqueeze(-1)
        pooled = (memory * mask).sum(1) / mask.sum(1).clamp_min(1)
        log_dur = self.dur_head(pooled).squeeze(-1)
        return motion, log_dur


TextMotion = TextMotionTemporal


def masked_mean(values, mask):
    return (values * mask).sum() / mask.expand_as(values).sum().clamp_min(1)


def objective(pred, log_duration, target, valid, duration, mean, scale, beta: float = 0.15):
    groups = [(0, 51, 1.0), (51, 114, 1.35), (114, 177, 1.35), (177, 237, 1.25), (237, 297, 1.25), (297, pred.shape[-1], 0.8)]
    position = sum(
        w * masked_mean(F.smooth_l1_loss(pred[:, :, a:b], target[:, :, a:b], reduction="none", beta=beta), valid[:, :, a:b])
        for a, b, w in groups
    ) / sum(w for _, _, w in groups)
    velocity = masked_mean((pred.diff(dim=1) - target.diff(dim=1)).abs(), valid[:, 1:] & valid[:, :-1])

    def quats(x):
        return F.normalize((x[:, :, 177:297] * scale[177:297] + mean[177:297]).reshape(*x.shape[:2], 30, 4), dim=-1)

    dot = (quats(pred) * quats(target)).sum(-1).abs().clamp(max=1)
    rotation = masked_mean(1 - dot, valid[:, :, 177:297:4])
    return position + 0.25 * velocity + 0.75 * rotation + 0.15 * F.smooth_l1_loss(log_duration, duration, beta=beta)


def to_motion(phase, frames, fps, aspect, face_ids):
    t = np.linspace(0, len(phase) - 1, frames)
    i = t.astype(int)
    w = (t - i)[:, None]
    x = ((1 - w) * phase[i] + w * phase[np.minimum(i + 1, len(phase) - 1)]).astype("float32")
    body, left, right, lq, rq, face = np.split(x, [51, 114, 177, 237, 297], axis=1)

    def axis_angle(a):
        q = a.reshape(frames, 15, 4)
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
        q = np.where(q[:, :, :1] < 0, -q, q)
        v = q[:, :, 1:]
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v * 2 * np.arctan2(n, q[:, :, :1]) / np.maximum(n, 1e-8)

    return dict(
        pose3d=body.reshape(frames, 17, 3),
        left_hand3d=left.reshape(frames, 21, 3),
        right_hand3d=right.reshape(frames, 21, 3),
        left_mano_aa=axis_angle(lq),
        right_mano_aa=axis_angle(rq),
        face_xyz=face.reshape(frames, len(face_ids), 3),
        face_ids=np.array(face_ids),
        fps=np.asarray(fps),
        aspect=np.asarray(aspect),
    )
