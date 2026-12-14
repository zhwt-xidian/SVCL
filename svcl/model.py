"""Reference calibration, mutual graph construction, and joint training."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


CONFIG = dict(steps=1500, lr=1e-3, wd=1e-2, hidden=128, dropout=0.3, view_drop=0.2, C=1.0)


class ViewEncoder(nn.Module):
    def __init__(self, d, h, K, p):
        super().__init__()
        self.f = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, h), nn.Dropout(p))
        self.head = nn.Linear(h, K)                       # auxiliary per-view classifier

    def forward(self, x):
        z = self.f(x)
        return z, self.head(z)


class _Backbone(nn.Module):
    def __init__(self, dims, K, h, p):
        super().__init__()
        self.names = list(dims)
        self.enc = nn.ModuleDict({k.replace(".", "_"): ViewEncoder(d, h, K, p) for k, d in dims.items()})
        self.fuse_in = h * len(dims)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(self.fuse_in, K))   # known-class head g

    def forward(self, xs, view_drop=0.0):
        zs, logits = [], {}
        for k in self.names:
            z, logit = self.enc[k.replace(".", "_")](xs[k])
            zs.append(z)
            logits[k] = logit
        Z = torch.stack(zs, 1)
        if self.training and view_drop > 0 and len(self.names) > 1:          # drop whole views at random
            keep = (torch.rand(Z.shape[0], Z.shape[1], device=Z.device) > view_drop).float()
            keep[keep.sum(1) == 0, 0] = 1.0
            Z = Z * keep[:, :, None]
        fused = Z.flatten(1)
        return self.head(fused), logits, fused


class FusionNetwork(nn.Module):
    """forward -> (known-class logits, per-view logits, membership logits f (n, K))."""

    def __init__(self, dims, K, h=128, p=0.3):
        super().__init__()
        self.m = _Backbone(dims, K, h, p)
        self.f = nn.Linear(self.m.fuse_in, K)

    def forward(self, xs, view_drop=0.0):
        lf, lv, fused = self.m(xs, view_drop)
        return lf, lv, self.f(fused)


def membership_risk(fl, yl, fu, W, K):
    oh = F.one_hot(yl, K).float()
    pos = ((-F.logsigmoid(fl)) * oh).sum(0) / oh.sum(0).clamp(min=1)
    neg = (W * F.softplus(fu)).mean(0)
    return .5 * (pos + neg).sum()


def train_reference(X, tr, yl, K, seed, device, cfg):
    torch.manual_seed(seed)
    net = FusionNetwork({k: v.shape[1] for k, v in X.items()}, K, cfg['hidden'], cfg['dropout']).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    tr, yl = torch.tensor(tr, device=device), torch.tensor(yl, device=device)
    l2 = .5 / (cfg['C'] * len(tr))
    for _ in range(cfg['steps']):
        net.train()
        lf, lv, fl = net({k: v[tr] for k, v in X.items()}, cfg['view_drop'])
        loss = F.cross_entropy(lf, yl) + .5 * sum(F.cross_entropy(l, yl) for l in lv.values()) \
            + l2 * sum((m.weight ** 2).sum() for m in net.modules() if isinstance(m, nn.Linear))
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, X, idx, device, batch=65536):
    P, S = [], []
    for start in range(0, len(idx), batch):
        b = torch.tensor(idx[start:start + batch], device=device)
        lf, _, f = net({k: v[b] for k, v in X.items()})
        P.append(torch.softmax(lf, 1).cpu().numpy())
        S.append(torch.sigmoid(f).cpu().numpy())
    return np.concatenate(P), np.concatenate(S)


def cross_fit(X, tr, yl, K, folds, seed, device, cfg):
    q = np.full(len(tr), np.nan, dtype=np.float64)
    for f in range(5):
        held = folds == f
        if not held.any():
            continue
        keep = ~held
        if set(np.unique(yl[keep])) != set(range(K)):
            raise ValueError('A fold leaves a class without training references')
        print(f'    OOF fold {f}: train={keep.sum()}, held={held.sum()}', flush=True)
        net = train_reference(X, tr[keep], yl[keep], K, seed + 100 + f, device, cfg)
        P, _ = predict(net, X, tr[held], device)
        q[held] = P[np.arange(held.sum()), yl[held]]
        del net
    if not np.isfinite(q).all():
        raise RuntimeError('Incomplete OOF probabilities')
    return q


def certification(P, t):
    """W=1 retains a negative term; W=0 exempts it only under unique support."""
    P = np.asarray(P)
    if P.ndim != 2 or not len(P) or not np.isfinite(P).all():
        raise ValueError("Expected a finite, nonempty probability matrix")
    t = np.asarray(t) if not np.isscalar(t) else float(t)
    if not np.isscalar(t) and t.shape != (P.shape[1],):
        raise ValueError("Class thresholds must match the number of classes")
    supported = P >= t
    count = supported.sum(1)
    exempt = supported & (count[:, None] == 1)
    return (~exempt).astype(np.float32), count


@torch.no_grad()
def build_svcl_graph(vis_t, spec_t, k=10):
    """Squared joint similarity graph: s_ij = [cos_vis]_+ * [cos_spec]_+, A_ij = s_ij^2 (no tau_sim)."""
    v = F.normalize(vis_t.float(), dim=1, eps=1e-8)
    s = F.normalize(spec_t.float(), dim=1, eps=1e-8)
    n = v.shape[0]
    dev = v.device

    sim = (v @ v.T).clamp(0.0, 1.0) * (s @ s.T).clamp(0.0, 1.0)
    sim.fill_diagonal_(-1.0)
    kk = min(k, n - 1)
    top_val, top_idx = torch.topk(sim, kk, dim=1)

    directed = torch.zeros((n, n), dtype=torch.bool, device=dev)
    rows = torch.arange(n, device=dev)[:, None].expand_as(top_idx)
    directed[rows, top_idx] = (top_val > 1e-6)
    adj = directed & directed.T

    A = torch.where(adj, sim.pow(2), torch.zeros_like(sim))
    upper = torch.triu(adj, diagonal=1)
    src, dst = torch.nonzero(upper, as_tuple=True)
    ew = A[src, dst]
    deg = adj.sum(dim=1).float()
    g_diag = dict(
        n_edges=int(len(src)),
        isolated_frac=float((deg == 0).float().mean().item()),
        mean_degree=float(deg.mean().item()),
        mean_edge_sim=float(sim[src, dst].mean().item()) if len(src) > 0 else 0.0,
    )
    return src, dst, ew, g_diag


def train_graph_model(X, tr, yl, K, seed, device, cfg, unl, W, src, dst, ew):
    """Jointly optimize known-class classification and graph-coupled membership."""
    torch.manual_seed(seed)
    net = FusionNetwork({k: v.shape[1] for k, v in X.items()}, K, cfg['hidden'], cfg['dropout']).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])

    tr_t = torch.as_tensor(tr, device=device)
    yl_t = torch.as_tensor(yl, device=device)
    unl_t = torch.as_tensor(unl, device=device)
    nodes_t = torch.cat([tr_t, unl_t], dim=0)
    n_tr = len(tr)
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    ew_norm = ew / ew.sum().clamp(min=1e-8)

    l2 = 0.5 / (cfg['C'] * len(tr))

    for step in range(cfg['steps']):
        net.train()
        if len(src) > 0:
            lf_all, lv_all, f_all = net({k: v[nodes_t] for k, v in X.items()}, cfg['view_drop'])
            lf, fl = lf_all[:n_tr], f_all[:n_tr]
            fu = f_all[n_tr:]
            lv = {k: v[:n_tr] for k, v in lv_all.items()}
        else:
            lf, lv, fl = net({k: v[tr_t] for k, v in X.items()}, cfg['view_drop'])
            _, _, fu = net({k: v[unl_t] for k, v in X.items()}, cfg['view_drop'])

        loss = (
            F.cross_entropy(lf, yl_t)
            + 0.5 * sum(F.cross_entropy(l, yl_t) for l in lv.values())
            + l2 * sum((m.weight ** 2).sum() for m in net.modules() if isinstance(m, nn.Linear))
            + membership_risk(fl, yl_t, fu, W_t, K)
        )

        if len(src) > 0:
            s_all = torch.sigmoid(f_all)
            diff = (s_all[src] - s_all[dst]).pow(2).sum(dim=1)
            loss = loss + 2.0 * (ew_norm * diff).sum()


        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite training loss at step {step}')
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.eval()
    return net
