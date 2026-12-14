"""Frozen DINOv3 feature extraction and token alignment."""
import json

import numpy as np


def load_fm(path, dev):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(path, local_files_only=True).to(dev).eval()
    cfg = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))
    mean = np.array(cfg.get("image_mean", [0.485, 0.456, 0.406]), np.float32)
    std = np.array(cfg.get("image_std", [0.229, 0.224, 0.225]), np.float32)
    return m, mean, std


def _origins(L, T, s):
    if L <= T:
        return [0]
    o = list(range(0, L - T + 1, s))
    if o[-1] != L - T:
        o.append(L - T)
    return o


def extract_grid(rgb, model, mean, std, device):
    import torch
    from sklearn.decomposition import PCA

    h, w = rgb.shape[:2]
    p = model.config.patch_size
    if p != 16:
        raise ValueError('Expected a DINOv3 ViT-L/16 checkpoint')
    hs, ws = int(round(h * 4 / p)) * p, int(round(w * 4 / p)) * p
    if (hs // p) * (ws // p) < 64:
        raise ValueError('The resized image must yield at least 64 patch tokens for PCA')
    img = torch.tensor(((rgb - mean) / std).transpose(2, 0, 1)[None], dtype=torch.float32)
    img = torch.nn.functional.interpolate(img, size=(hs, ws), mode='bicubic', align_corners=False)
    th, tw = min(896, hs), min(896, ws)
    hidden = model.config.hidden_size
    first = 1 + int(getattr(model.config, 'num_register_tokens', 0))
    acc = torch.zeros(hidden, hs // p, ws // p)
    count = torch.zeros(1, hs // p, ws // p)
    with torch.inference_mode():
        for y in _origins(hs, th, 672):
            for x in _origins(ws, tw, 672):
                tile = img[:, :, y:y+th, x:x+tw].to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    features = model(pixel_values=tile).last_hidden_state[:, first:]
                patch = features.float()[0].T.reshape(hidden, th // p, tw // p).cpu()
                rr, cc = slice(y//p, (y+th)//p), slice(x//p, (x+tw)//p)
                acc[:, rr, cc] += patch
                count[:, rr, cc] += 1
        if not torch.all(count > 0):
            raise RuntimeError('DINOv3 extraction left uncovered tokens')
        grid = (acc / count).reshape(hidden, -1).T.numpy()
    grid /= np.linalg.norm(grid, axis=1, keepdims=True) + 1e-8
    sample = np.random.default_rng(0).choice(len(grid), min(50000, len(grid)), replace=False)
    return PCA(64, random_state=0).fit(grid[sample]).transform(grid).reshape(hs // p, ws // p, 64).astype(np.float32)
