from __future__ import annotations
import math, pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def betas_schedule(T: int, mode: str = "cosine", b0: float = 1e-4, b1: float = 0.02) -> np.ndarray:
    if mode == "linear":
        return np.linspace(b0, b1, T, dtype=np.float32)
    s = 0.008
    t = np.linspace(0, T, T + 1, dtype=np.float64) / T
    alphas_cum = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    alphas_cum = alphas_cum / alphas_cum[0]
    betas = 1 - (alphas_cum[1:] / alphas_cum[:-1])
    return np.clip(betas, 1e-6, 0.999).astype(np.float32)


class DiffusionSchedule:
    def __init__(self, T, mode, b0, b1, device: torch.device):
        betas = betas_schedule(T, mode, b0, b1)
        alphas = 1.0 - betas
        acp = np.cumprod(alphas, 0)

        self.T = T
        self.betas = torch.from_numpy(betas).to(device)
        self.alphas = torch.from_numpy(alphas).to(device)
        self.alphas_cumprod = torch.from_numpy(acp).to(device)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), self.alphas_cumprod[:-1]])

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.fc = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t: torch.Tensor, T_steps: int):
        half = self.dim // 2
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(10000.0), half, device=t.device))
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0) * (2 * math.pi / float(T_steps))
        emb = torch.cat([torch.sin(args), torch.cos(args)], 1)
        if emb.shape[1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[1]))
        return self.fc(emb)


class EpsMLP(nn.Module):
    def __init__(self, z_dim: int, hidden, t_dim: int, T_steps: int):
        super().__init__()
        self.T_steps = T_steps
        self.t_emb = TimeEmbedding(t_dim)
        in_dim = z_dim + t_dim
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.SiLU()]
            prev = h
        layers += [nn.Linear(prev, z_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor):
        tb = self.t_emb(t, self.T_steps)
        h = torch.cat([x_t, tb], 1)
        return self.net(h)


def compute_whitening_stats(Z: np.ndarray) -> Dict[str, np.ndarray]:
    mu = Z.mean(0, keepdims=True).astype(np.float32)
    sd = Z.std(0, keepdims=True).astype(np.float32) + 1e-8
    return {"mu": mu, "sd": sd}

def undo_whiten(Zw: np.ndarray, stats: Dict[str, np.ndarray]) -> np.ndarray:
    return Zw * stats["sd"] + stats["mu"]


class LatentDataset(torch.utils.data.Dataset):
    def __init__(self, Z_mu: np.ndarray, Z_lv: np.ndarray, T: int, whiten: Optional[Dict[str, np.ndarray]]):
        self.mu = torch.from_numpy(Z_mu.astype(np.float32))
        self.lv = torch.from_numpy(Z_lv.astype(np.float32))
        self.T = T
        self.w_mu = torch.from_numpy(whiten["mu"]).squeeze(0) if whiten else None
        self.w_sd = torch.from_numpy(whiten["sd"]).squeeze(0) if whiten else None

    def __len__(self):
        return self.mu.shape[0]

    def __getitem__(self, i):
        mu = self.mu[i]
        std = torch.exp(0.5 * self.lv[i])
        z0 = mu + std * torch.randn_like(std)
        if self.w_mu is not None:
            z0 = (z0 - self.w_mu) / (self.w_sd + 1e-8)
        t = torch.randint(low=0, high=self.T, size=(1,)).item()
        return z0, t


def train_diffusion(cfg: dict, out_dir: Path, device: torch.device):
    Z_mu = np.load(out_dir / "Z_mu.npy")
    Z_lv = np.load(out_dir / "Z_logvar.npy")

    # posterior-augmented for whitening
    rng = np.random.default_rng(cfg["SEED"])
    aug = []
    for _ in range(4):
        eps = rng.standard_normal(size=Z_lv.shape).astype(np.float32)
        aug.append(Z_mu + np.exp(0.5 * Z_lv) * eps)
    Z_post = np.concatenate(aug, 0)

    wz = None
    if cfg["WHITEN"]:
        wz = compute_whitening_stats(Z_post)
        with open(out_dir / cfg["WHITEN_STATS"], "wb") as f:
            pickle.dump(wz, f)
        print("[DDPM] whitening stats saved ->", out_dir / cfg["WHITEN_STATS"])

    model = EpsMLP(cfg["Z_DIM"], cfg["HIDDEN"], cfg["TIME_EMB_DIM"], cfg["T_STEPS"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])

    ds = LatentDataset(Z_mu, Z_lv, cfg["T_STEPS"], wz)
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg["BATCH_SIZE"], shuffle=True, drop_last=False)

    sched = DiffusionSchedule(cfg["T_STEPS"], cfg["BETA_SCHED"], cfg["BETA_START"], cfg["BETA_END"], device)

    for ep in range(1, cfg["EPOCHS"] + 1):
        run = 0.0
        n = 0
        for z0, t in dl:
            z0 = z0.to(device)
            t = torch.as_tensor(t, device=device, dtype=torch.long)

            eps = torch.randn_like(z0)
            x_t = sched.sqrt_alphas_cumprod[t].unsqueeze(1) * z0 + \
                  sched.sqrt_one_minus_alphas_cumprod[t].unsqueeze(1) * eps

            eps_hat = model(x_t, t)
            loss = F.mse_loss(eps_hat, eps, reduction="mean")

            opt.zero_grad()
            loss.backward()
            opt.step()

            run += loss.item() * z0.size(0)
            n += z0.size(0)

        if ep == 1 or ep % cfg["PRINT_EVERY"] == 0:
            print(f"[DDPM] ep {ep:04d} | loss {run/max(1,n):.6e}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "cfg": cfg,
            "schedule": {"T": cfg["T_STEPS"], "mode": cfg["BETA_SCHED"], "b0": cfg["BETA_START"], "b1": cfg["BETA_END"]},
        },
        out_dir / "latent_ddpm_uncond.pt",
    )
    print("[DDPM] model saved ->", out_dir / "latent_ddpm_uncond.pt")


@torch.no_grad()
def ddpm_sample_z(n: int, out_dir: Path, device: torch.device, nfe: int | None = None) -> np.ndarray:
    obj = torch.load(out_dir / "latent_ddpm_uncond.pt", map_location=device)
    dcfg = obj["cfg"]
    sch = obj["schedule"]

    sched = DiffusionSchedule(sch["T"], sch["mode"], sch["b0"], sch["b1"], device)
    model = EpsMLP(dcfg["Z_DIM"], dcfg["HIDDEN"], dcfg["TIME_EMB_DIM"], dcfg["T_STEPS"]).to(device)
    model.load_state_dict(obj["state_dict"])
    model.eval()

    z = torch.randn(n, dcfg["Z_DIM"], device=device) * float(dcfg.get("SAMPLE_INIT_TEMP", 1.0))
    T = int(dcfg["T_STEPS"])
    steps = min(int(nfe or T), T)

    # FIXED: correct integer timestep schedule (no linspace->long duplicates)
    stride = max(1, T // steps)
    ts = torch.arange(T - 1, -1, -stride, device=device, dtype=torch.long)

    alpha_bar = sched.alphas_cumprod
    alpha_bar_prev = sched.alphas_cumprod_prev
    eta = float(dcfg.get("ETA", 0.0))

    for ti in ts:
        t = ti.repeat(n)
        beta_t = sched.betas[t]
        alpha_t = 1.0 - beta_t
        alpha_bar_t = alpha_bar[t]
        alpha_bar_prev_t = alpha_bar_prev[t]

        sqrt_one_minus_ab = torch.sqrt(1 - alpha_bar_t)
        eps_hat = model(z, t)

        mean = (1 / torch.sqrt(alpha_t)).unsqueeze(1) * (z - (beta_t / sqrt_one_minus_ab).unsqueeze(1) * eps_hat)

        posterior_var = beta_t * (1 - alpha_bar_prev_t) / (1 - alpha_bar_t + 1e-12)
        posterior_std = torch.sqrt(torch.clamp(posterior_var, min=1e-20))

        if ti > 0:
            noise = torch.randn_like(z) * eta
            z = mean + posterior_std.unsqueeze(1) * noise
        else:
            z = mean

    return z.detach().cpu().numpy().astype(np.float32)
