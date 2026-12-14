"""Run the complete two-stage SVCL method."""
import numpy as np
import torch
from torch.nn import functional as F

from . import evaluation, model, spectral
from .data import spatial_folds


def align_grid(grid, shape):
    """Interpolate a PCA token grid to the original pixel centers."""
    tensor = torch.from_numpy(np.ascontiguousarray(grid.transpose(2, 0, 1)))[None]
    dense = F.interpolate(tensor, size=shape, mode="bilinear", align_corners=False)
    return dense[0].permute(1, 2, 0).reshape(-1, grid.shape[-1]).numpy()


def prepare_scene(cube, grids, fit_ids, device, spectral_cfg):
    """Fit scene-level normalization and train the spectral encoder once per scene."""
    from sklearn.preprocessing import StandardScaler

    flat = cube.reshape(-1, cube.shape[-1])
    scaler = StandardScaler()
    for start in range(0, len(flat), 65536):
        scaler.partial_fit(flat[start:start + 65536])

    visual = {}
    context = np.empty((len(flat), 128), dtype=np.float32)
    for i, view in enumerate(("lvd", "sat")):
        dense = align_grid(grids[view], cube.shape[:2])
        standardizer = StandardScaler().fit(dense)
        for start in range(0, len(dense), 65536):
            end = start + 65536
            context[start:end, i * 64:(i + 1) * 64] = standardizer.transform(dense[start:end])
        visual[view] = context[:, i * 64:(i + 1) * 64]
        del dense, standardizer

    unit_context = torch.empty(context.shape, dtype=torch.float16, device=device)
    for start in range(0, len(context), 65536):
        block = torch.as_tensor(context[start:start + 65536], device=device)
        unit_context[start:start + len(block)] = F.normalize(block, dim=1, eps=1e-8)
    del block
    valid = np.flatnonzero(np.any(flat != 0, axis=1))
    if not len(valid):
        raise ValueError("The scene has no nonzero spectra")
    rng = np.random.default_rng(spectral_cfg["seed"])
    pool = np.sort(rng.choice(valid, min(spectral_cfg["pool"], len(valid)), replace=False))
    encoder, diagnostics = spectral.train_spectral_encoder(
        cube, scaler.mean_, scaler.scale_, pool, unit_context, device, spectral_cfg
    )
    del unit_context
    encoder.requires_grad_(False)
    standard = scaler.transform(flat[fit_ids]).astype(np.float32)
    embedded = spectral.embed(encoder, standard, device)
    embedding_scaler = StandardScaler().fit(embedded)
    views = {
        "s": standard,
        "e": embedding_scaler.transform(embedded).astype(np.float32),
        "lvd": visual["lvd"][fit_ids],
        "sat": visual["sat"][fit_ids],
    }
    return views, (scaler, encoder, embedding_scaler, visual), diagnostics


def fit_discriminant(views, ids, split, width, seed, device, cfg):
    """Calibrate support from held-out references and train the dual-head model."""
    tensors = {name: torch.as_tensor(view, device=device) for name, view in views.items()}
    tr = np.searchsorted(ids, split.references)
    unl = np.searchsorted(ids, split.unlabeled)
    yl = split.reference_labels
    classes = len(split.class_ids)

    reference = model.train_reference(tensors, tr, yl, classes, seed, device, cfg)
    probabilities, _ = model.predict(reference, tensors, unl, device)
    del reference
    folds = spatial_folds(split.references, yl, classes, width, seed)
    held_out = model.cross_fit(tensors, tr, yl, classes, folds, seed, device, cfg)
    threshold = float(np.quantile(held_out, 0.10))
    weights, _ = model.certification(probabilities, threshold)

    nodes = np.r_[tr, unl]
    visual = torch.cat([F.normalize(tensors[key][nodes], dim=1, eps=1e-8)
                        for key in ("lvd", "sat")], dim=1)
    spectra = torch.cat([F.normalize(tensors[key][nodes], dim=1, eps=1e-8)
                         for key in ("s", "e")], dim=1)
    src, dst, edge_weights, graph = model.build_svcl_graph(visual, spectra)
    net = model.train_graph_model(
        tensors, tr, yl, classes, seed, device, cfg, unl, weights, src, dst, edge_weights
    )
    return net, tensors, {"reference_support_threshold": threshold, **graph}


def evaluate(cube, split, predicted, score):
    """Compute paper metrics on the full spatial test split."""
    labels = split.known_labels
    stats = evaluation.metrics(predicted, score, labels)
    distance = np.empty(len(labels))
    for k in range(len(split.class_ids)):
        selected = labels == k
        distance[selected] = evaluation.spectral_angle(
            cube, split.evaluation[:len(labels)][selected],
            split.references[split.reference_labels == k],
        )
    far = evaluation.rank_bins(distance) == 4
    acceptance, _ = evaluation.exact_fpr_acceptance(score, len(labels), 0.10)
    correct = predicted[:len(labels)] == labels
    stats["far_ca_at_10pct_fpr"] = float((acceptance[far] * correct[far]).mean())
    return {"known_test_pixels": len(labels), "outside_test_pixels": len(score) - len(labels),
            **stats}


@torch.inference_mode()
def predict_scene(cube, state, net, class_ids, device, batch=16384):
    """Return the proposed class ID and acceptance score for every image pixel."""
    scaler, encoder, embedding_scaler, visual = state
    flat = cube.reshape(-1, cube.shape[-1])
    classes = np.empty(len(flat), dtype=np.int32)
    scores = np.empty(len(flat), dtype=np.float32)
    for start in range(0, len(flat), batch):
        end = min(start + batch, len(flat))
        std = scaler.transform(flat[start:end]).astype(np.float32)
        embedded = spectral.embed(encoder, std, device)
        views = {
            "s": std,
            "e": embedding_scaler.transform(embedded).astype(np.float32),
            "lvd": visual["lvd"][start:end],
            "sat": visual["sat"][start:end],
        }
        p, mu = model.predict(net, {k: torch.as_tensor(v, device=device) for k, v in views.items()},
                              np.arange(end - start), device)
        classes[start:end] = class_ids[p.argmax(axis=1)]
        scores[start:end] = mu.max(axis=1)
    return classes.reshape(cube.shape[:2]), scores.reshape(cube.shape[:2])
