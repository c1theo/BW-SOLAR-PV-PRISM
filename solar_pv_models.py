"""RTX 4060 PyTorch Multi-Scale Causal 1D-CNN + Physics-FiLM Architecture (`SolarPhysicsFiLMNet`)
for BW-SOLAR-PV-PRISM.

100% commercial-permissive PyTorch architecture.
Fuses multi-scale temporal convolution (k=3, 5, 7) over the strictly causal 24-hour radiative &
thermodynamic trajectory with Feature-wise Linear Modulation (FiLM) conditioned on deterministic
target-time solar geometry and diurnal clear-sky index context.
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn


class SolarPhysicsFiLMNet(nn.Module):
    """Multi-Scale 1D-CNN over 24h causal trajectory + Physics-FiLM solar-geometry conditioning."""

    def __init__(self, seq_channels: int = 10, cond_dim: int = 12, hidden: int = 64):
        super().__init__()
        # Multi-scale parallel 1D conv stem (k=3, 5, 7) with strict padding keeping length 24
        c_branch = hidden // 2
        self.b3 = nn.Sequential(
            nn.Conv1d(seq_channels, c_branch, kernel_size=3, padding=1),
            nn.BatchNorm1d(c_branch),
            nn.GELU(),
        )
        self.b5 = nn.Sequential(
            nn.Conv1d(seq_channels, c_branch, kernel_size=5, padding=2),
            nn.BatchNorm1d(c_branch),
            nn.GELU(),
        )
        self.b7 = nn.Sequential(
            nn.Conv1d(seq_channels, c_branch, kernel_size=7, padding=3),
            nn.BatchNorm1d(c_branch),
            nn.GELU(),
        )
        fused_c = c_branch * 3
        self.proj = nn.Sequential(
            nn.Conv1d(fused_c, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        # Second temporal residual block
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )
        self.act = nn.GELU()

        # Physics-FiLM generator from deterministic target-time solar geometry + diurnal kt context
        self.cond_enc = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.film_gamma = nn.Linear(hidden, hidden)
        self.film_beta = nn.Linear(hidden, hidden)

        # Dual pooling (last timestep t + global average) + condition skip -> clear-sky index k_t*
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )

    def forward(self, seq_x: torch.Tensor, cond_x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b3(seq_x), self.b5(seq_x), self.b7(seq_x)], dim=1)
        h = self.proj(h)
        h = self.act(h + self.conv2(h))

        c_emb = self.cond_enc(cond_x)
        gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(c_emb)).unsqueeze(-1)
        beta = 0.25 * self.film_beta(c_emb).unsqueeze(-1)
        h_mod = h * gamma + beta

        h_last = h_mod[:, :, -1]
        h_mean = h_mod.mean(dim=-1)
        feat = torch.cat([h_last, h_mean, c_emb], dim=1)
        # Output clear-sky index bounded smoothly into physical [0, 1.35] range
        out = 1.35 * torch.sigmoid(self.head(feat).squeeze(-1))
        return out


def fit_predict_film_cnn(
    seq_tr: np.ndarray,
    cond_tr: np.ndarray,
    y_kt_tr: np.ndarray,
    g_cs_tr: np.ndarray,
    seq_eval_list: list[np.ndarray],
    cond_eval_list: list[np.ndarray],
    epochs: int = 18,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> list[np.ndarray]:
    """Train SolarPhysicsFiLMNet on RTX 4060 GPU (with CPU fallback) using G_cs^2-weighted
    irradiance loss so gradients directly optimize physical W/m^2 MSE.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Strictly inside-train standardization
    s_mu = seq_tr.mean(axis=(0, 2), keepdims=True)
    s_sd = np.where(seq_tr.std(axis=(0, 2), keepdims=True) > 1e-6, seq_tr.std(axis=(0, 2), keepdims=True), 1.0)
    c_mu = cond_tr.mean(axis=0, keepdims=True)
    c_sd = np.where(cond_tr.std(axis=0, keepdims=True) > 1e-6, cond_tr.std(axis=0, keepdims=True), 1.0)

    def _norm_s(x: np.ndarray) -> np.ndarray:
        return np.clip((x - s_mu) / s_sd, -6.0, 6.0).astype(np.float32)

    def _norm_c(x: np.ndarray) -> np.ndarray:
        return np.clip((x - c_mu) / c_sd, -6.0, 6.0).astype(np.float32)

    # Physical clear-sky MSE weight (normalized to mean 1.0)
    w_tr = (g_cs_tr.astype(np.float32) / 1000.0) ** 2
    w_tr = w_tr / max(float(w_tr.mean()), 1e-6)

    # Pin full training tensors directly in GPU VRAM (~40 MB) to avoid Windows DataLoader overhead
    x_seq_gpu = torch.from_numpy(_norm_s(seq_tr)).to(device)
    x_cond_gpu = torch.from_numpy(_norm_c(cond_tr)).to(device)
    y_gpu = torch.from_numpy(y_kt_tr.astype(np.float32)).to(device)
    w_gpu = torch.from_numpy(w_tr.astype(np.float32)).to(device)
    n_samples = len(seq_tr)

    model = SolarPhysicsFiLMNet(
        seq_channels=seq_tr.shape[1],
        cond_dim=cond_tr.shape[1],
        hidden=64,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples, generator=gen, device=device)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(x_seq_gpu[idx], x_cond_gpu[idx])
            loss = torch.mean(w_gpu[idx] * (pred - y_gpu[idx]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for sx, cx in zip(seq_eval_list, cond_eval_list):
            sx_t = torch.from_numpy(_norm_s(sx))
            cx_t = torch.from_numpy(_norm_c(cx))
            out_chunks = []
            for start in range(0, len(sx), 2048):
                b_s = sx_t[start : start + 2048].to(device, non_blocking=True)
                b_c = cx_t[start : start + 2048].to(device, non_blocking=True)
                out_chunks.append(model(b_s, b_c).cpu().numpy())
            preds.append(np.concatenate(out_chunks).astype(np.float64))
    return preds
