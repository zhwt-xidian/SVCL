"""Continuity-guided spectral representation learning."""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CONFIG = dict(
    steps=3000,
    batch=2048,
    lr=1e-3,
    weight_decay=1e-4,
    temperature=0.2,
    illumination=(0.7, 1.4),
    mix_radius=3,
    mix_max=0.4,
    noise_max=0.5,
    recon_weight=0.5,
    bridge_weight=0.5,
    bridge_min_step=2,
    bridge_radius=7,
    bridge_candidates=8,
    edge_percentile=75.0,
    pool=200000,
    seed=31337,
)

class SpectralEncoder(nn.Module):
    """Spectral trunk with a training-time projector and reconstruction decoder."""
    def __init__(self, bands, hidden=256, embed=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(bands, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, embed),
        )
        self.projector = nn.Sequential(nn.Linear(embed, hidden), nn.GELU(), nn.Linear(hidden, embed))
        self.decoder = nn.Sequential(nn.Linear(embed, hidden), nn.GELU(), nn.Linear(hidden, bands))

    def forward(self, x):
        return self.encoder(x)


def noise_and_edge_stats(cube, rng, edge_percentile=75.0, count=40000):
    """Estimate per-band noise sigma and non-degenerate 1-pixel spectral-angle edge threshold."""
    h, w, _ = cube.shape
    y = rng.integers(0, h, count)
    x = rng.integers(0, w - 1, count)
    a = np.nan_to_num(cube[y, x].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.nan_to_num(cube[y, x + 1].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    sigma = (1.4826 * np.median(np.abs(b - a), axis=0) / np.sqrt(2.0)).astype(np.float32)

    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    valid = (na[:, 0] > 1e-8) & (nb[:, 0] > 1e-8)
    if valid.any():
        cos = np.clip(np.sum((a[valid] / na[valid]) * (b[valid] / nb[valid]), axis=1), -1.0, 1.0)
        angles = np.arccos(cos)
        nonzero = angles[angles > 1e-6]
        if len(nonzero) >= 100:
            edge_thresh = float(np.percentile(nonzero, edge_percentile))
        else:
            edge_thresh = float(max(np.percentile(angles, edge_percentile), 0.05))
    else:
        edge_thresh = 0.05
    return sigma, edge_thresh


class Augmenter:
    """Physical variation in sensor units; optionally includes sub-pixel neighbor mixing."""
    def __init__(self, cube, mean, scale, device, cfg):
        h, w, b = cube.shape
        self.h, self.w, self.cfg = h, w, cfg
        flat = np.nan_to_num(cube.reshape(-1, b), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        self.flat = torch.as_tensor(flat, dtype=torch.float32, device=device)
        self.unit_flat = F.normalize(self.flat, dim=1, eps=1e-8)
        self.valid_mask = (self.flat.norm(dim=1) > 1e-8)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.scale = torch.as_tensor(scale, dtype=torch.float32, device=device)
        sigma, self.continuity_threshold = noise_and_edge_stats(
            cube, np.random.default_rng(cfg['seed']), edge_percentile=cfg['edge_percentile']
        )
        self.sigma = torch.as_tensor(sigma, dtype=torch.float32, device=device)

    def standardise(self, x):
        return (x - self.mean) / self.scale

    def __call__(self, ids, generator):
        n = len(ids)
        dev = ids.device
        x = self.flat[ids]
        r = self.cfg['mix_radius']
        dy = torch.randint(-r, r + 1, (n,), device=dev, generator=generator)
        dx = torch.randint(-r, r + 1, (n,), device=dev, generator=generator)
        yy = (ids // self.w + dy).clamp(0, self.h - 1)
        xx = (ids % self.w + dx).clamp(0, self.w - 1)
        beta = torch.rand(n, 1, device=dev, generator=generator) * self.cfg['mix_max']
        x = (1.0 - beta) * x + beta * self.flat[yy * self.w + xx]
        lo, hi = np.log(self.cfg['illumination'][0]), np.log(self.cfg['illumination'][1])
        a = torch.exp(lo + (hi - lo) * torch.rand(n, 1, device=dev, generator=generator))
        x = a * x
        level = torch.rand(n, 1, device=dev, generator=generator) * self.cfg['noise_max']
        x = x + level * self.sigma * torch.randn(x.shape, device=dev, generator=generator)
        return self.standardise(x)


@torch.no_grad()
def draw_local_candidates(ids, h, w, valid_mask, unit_flat, context_unit, cfg, generator):
    """Draw the 8 local candidates and compute exact geometric & DINOv3 quantities."""
    n = len(ids)
    k = cfg['bridge_candidates']
    r = cfg['bridge_radius']
    min_step = cfg['bridge_min_step']
    dev = ids.device

    y0 = ids // w
    x0 = ids % w
    dy = torch.randint(-r, r + 1, (n, k), device=dev, generator=generator)
    dx = torch.randint(-r, r + 1, (n, k), device=dev, generator=generator)

    too_close = torch.maximum(dy.abs(), dx.abs()) < min_step
    sign_x = torch.where(dx >= 0, torch.ones_like(dx), -torch.ones_like(dx))
    dx = torch.where(too_close, sign_x * min_step, dx)

    yj = (y0[:, None] + dy).clamp(0, h - 1)
    xj = (x0[:, None] + dx).clamp(0, w - 1)
    j_ids = yj * w + xj

    ym = ((y0[:, None] + yj) // 2).clamp(0, h - 1)
    xm = ((x0[:, None] + xj) // 2).clamp(0, w - 1)
    m_ids = ym * w + xm

    ci = context_unit[ids].float()[:, None, :]
    cj = context_unit[j_ids].float()
    sim_dino = (ci * cj).sum(dim=-1)

    si = unit_flat[ids][:, None, :]
    sj = unit_flat[j_ids]
    sm = unit_flat[m_ids]
    ang_ij = torch.arccos((si * sj).sum(dim=-1).clamp(-1.0, 1.0))
    ang_im = torch.arccos((si * sm).sum(dim=-1).clamp(-1.0, 1.0))
    ang_mj = torch.arccos((sm * sj).sum(dim=-1).clamp(-1.0, 1.0))
    h_max = torch.maximum(ang_im, ang_mj)

    base_valid = (
        valid_mask[j_ids]
        & valid_mask[m_ids]
        & (j_ids != ids[:, None])
        & (m_ids != ids[:, None])
        & (m_ids != j_ids)
    )
    return j_ids, sim_dino, ang_ij, h_max, base_valid


@torch.no_grad()
def select_bridge_partners(j_ids, sim_dino, ang_ij, h_max, base_valid, t75):
    et = torch.tensor(t75, device=j_ids.device)
    mid_ok = h_max <= torch.maximum(ang_ij, et) + 1e-4
    valid = base_valid & mid_ok & (sim_dino > 0.0)
    score = sim_dino.masked_fill(~valid, -1e9)
    best_score, best_idx = score.max(dim=1)
    has_p = best_score > -1e8
    p_ids = j_ids.gather(1, best_idx[:, None]).squeeze(1)
    return p_ids, has_p


def train_spectral_encoder(cube, mean, scale, pool, context_unit, device, cfg):
    """Train on same-pixel pairs, cross-location pairs, and spectral reconstruction."""
    torch.manual_seed(cfg['seed'])
    generator = torch.Generator(device=device).manual_seed(cfg['seed'])
    aug = Augmenter(cube, mean, scale, device, cfg)
    t75 = aug.continuity_threshold

    model = SpectralEncoder(cube.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    pool_t = torch.as_tensor(pool, device=device)

    cov_hist = []
    t0 = time.perf_counter()
    for step in range(cfg['steps']):
        ids = pool_t[torch.randint(len(pool_t), (cfg['batch'],), device=device, generator=generator)]
        v1 = aug(ids, generator)
        v2 = aug(ids, generator)
        j_ids, sim_dino, ang_ij, h_max, base_valid = draw_local_candidates(
            ids, aug.h, aug.w, aug.valid_mask, aug.unit_flat, context_unit, cfg, generator
        )
        p_ids, has_p = select_bridge_partners(j_ids, sim_dino, ang_ij, h_max, base_valid, t75)

        z1, z2 = model(v1), model(v2)
        p1 = F.normalize(model.projector(z1), dim=1)
        p2 = F.normalize(model.projector(z2), dim=1)
        logits = (p1 @ p2.T) / cfg['temperature']
        labels = torch.arange(len(ids), device=device)
        contrast = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

        if has_p.any():
            vp = aug(p_ids[has_p], generator)
            pp = F.normalize(model.projector(model(vp)), dim=1)
            blogits = (p1[has_p] @ pp.T) / cfg['temperature']
            blabels = torch.arange(pp.shape[0], device=device)
            bridge_loss = 0.5 * (F.cross_entropy(blogits, blabels) + F.cross_entropy(blogits.T, blabels))
        else:
            bridge_loss = torch.zeros((), device=device)
        loss = contrast + cfg['bridge_weight'] * bridge_loss

        clean = aug.standardise(aug.flat[ids])
        recon = F.mse_loss(model.decoder(model(clean)), clean)
        loss = loss + cfg['recon_weight'] * recon

        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite encoder loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        cov_hist.append(float(has_p.float().mean().item()))

    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    model.eval()
    return model, dict(
        t75_rad=round(t75, 4),
        parameters=sum(p.numel() for p in model.parameters()),
        partner_cov_pct=round(100.0 * float(np.mean(cov_hist)), 2),
        train_sec=round(time.perf_counter() - t0, 2),
    )


@torch.no_grad()
def embed(model, standardised, device, batch=65536):
    out = []
    for start in range(0, len(standardised), batch):
        out.append(model(torch.as_tensor(standardised[start:start + batch], device=device)).float().cpu().numpy())
    return np.concatenate(out)
