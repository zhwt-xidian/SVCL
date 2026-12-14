"""Command-line entry points for feature extraction, training, and mapping."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .data import PAPER_SEEDS, SCENES, paper_split, read_scene, scene_rgb


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def extract(args, device):
    from .vision import extract_grid, load_fm

    for view, checkpoint in (("lvd", args.lvd), ("sat", args.sat)):
        net, mean, std = load_fm(checkpoint, device)
        for scene in dict.fromkeys(args.scenes):
            print(f"Extracting {view} features for {scene}", flush=True)
            cube, _ = read_scene(args.data_root, scene)
            grid = extract_grid(scene_rgb(cube, scene), net, mean, std, device)
            write_npz(args.token_root / scene / f"{view}.npz", grid=grid)
        del net


def load_grids(path):
    views = {}
    for view in ("lvd", "sat"):
        with np.load(path / f"{view}.npz", allow_pickle=False) as file:
            grid = file["grid"]
        if grid.ndim != 3 or min(grid.shape[:2]) < 1 or grid.shape[2] != 64 or not np.isfinite(grid).all():
            raise ValueError(f"Invalid 64-dimensional token grid: {path / (view + '.npz')}")
        views[view] = grid.astype(np.float32)
    return views


def run(args, device):
    from . import model, spectral
    from .pipeline import evaluate, fit_discriminant, predict_scene, prepare_scene

    spectral_cfg = dict(spectral.CONFIG)
    training_cfg = dict(model.CONFIG)
    if args.stage1_steps is not None:
        spectral_cfg["steps"] = args.stage1_steps
    if args.stage1_batch is not None:
        spectral_cfg["batch"] = args.stage1_batch
    if args.stage2_steps is not None:
        training_cfg["steps"] = args.stage2_steps

    scenes = list(dict.fromkeys(args.scenes))
    seeds = list(dict.fromkeys(args.seeds))
    metric_keys = ("known_oa", "auroc", "oscr", "far_ca_at_10pct_fpr")
    per_scene = {}
    for scene in scenes:
        print(f"Training spectral encoder for {scene}", flush=True)
        cube, labels = read_scene(args.data_root, scene)
        # Keep normalization identical when evaluating a subset of the paper seeds.
        splits = {seed: paper_split(labels, scene, seed) for seed in PAPER_SEEDS}
        ids = np.unique(np.concatenate([
            values for split in splits.values()
            for values in (split.references, split.unlabeled, split.evaluation)
        ]))
        views, state, spectral_info = prepare_scene(
            cube, load_grids(args.token_root / scene), ids, device, spectral_cfg
        )
        rows = []
        for seed in seeds:
            print(f"Training dual heads for {scene}, seed {seed}", flush=True)
            split = splits[seed]
            net, tensors, fit_info = fit_discriminant(
                views, ids, split, labels.shape[1], seed, device, training_cfg
            )
            p, mu = model.predict(net, tensors, np.searchsorted(ids, split.evaluation), device)
            predicted, score = p.argmax(axis=1), mu.max(axis=1)
            row = evaluate(cube, split, predicted, score)
            prefix = args.out / scene / f"seed_{seed}"
            write_npz(
                prefix.with_name(prefix.name + "_evaluation.npz"),
                indices=split.evaluation, candidate_class=split.class_ids[predicted],
                acceptance_score=score, known_labels=split.class_ids[split.known_labels],
                reference_indices=split.references,
                reference_classes=split.class_ids[split.reference_labels],
                outside_classes=split.outside_ids,
            )
            if args.save_scene_scores:
                candidates, scores = predict_scene(cube, state, net, split.class_ids, device)
                write_npz(prefix.with_name(prefix.name + "_scene_scores.npz"),
                          candidate_class=candidates, acceptance_score=scores)
            write_json(prefix.with_suffix(".json"),
                       {"seed": seed, **row, "spectral": spectral_info, "discriminant": fit_info})
            rows.append(row)
            del net, tensors
        per_scene[scene] = {key: float(np.mean([row[key] for row in rows])) for key in metric_keys}
        del cube, labels, views, state

    summary = {key: float(np.mean([row[key] for row in per_scene.values()])) for key in metric_keys}
    write_json(args.out / "summary.json", {"seeds": seeds, "spectral_config": spectral_cfg,
                                          "training_config": training_cfg, "mean": summary,
                                          "scenes": per_scene})
    print(json.dumps(summary, indent=2))


def render_map(args):
    with np.load(args.scores, allow_pickle=False) as file:
        candidates = file["candidate_class"]
        scores = file["acceptance_score"]
    if candidates.ndim != 2 or candidates.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected aligned 2D candidate classes and finite acceptance scores")
    labels = np.where(scores >= args.threshold, candidates, 0).astype(np.int32)
    write_npz(args.out, labels=labels, acceptance_score=scores, threshold=np.float64(args.threshold))


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return result


def probability(value):
    result = float(value)
    if not 0 <= result <= 1:
        raise argparse.ArgumentTypeError("Expected a value in [0, 1]")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("extract", "extract frozen visual token grids"),
                            ("run", "train and evaluate the full SVCL method")):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--data-root", type=Path, required=True)
        cmd.add_argument("--token-root", type=Path, required=True)
        cmd.add_argument("--scenes", nargs="+", choices=tuple(SCENES), default=list(SCENES))
        cmd.add_argument("--device", default="cuda", help="PyTorch device, e.g. cuda, cuda:1, or cpu")
        if name == "extract":
            cmd.add_argument("--lvd", type=Path, required=True, help="local DINOv3 ViT-L/16 LVD checkpoint")
            cmd.add_argument("--sat", type=Path, required=True, help="local DINOv3 ViT-L/16 SAT checkpoint")
        else:
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--seeds", nargs="+", choices=PAPER_SEEDS, type=int, default=list(PAPER_SEEDS))
            cmd.add_argument("--save-scene-scores", action="store_true")
            cmd.add_argument("--stage1-steps", type=positive_int, help="override 3000 steps for a smoke test")
            cmd.add_argument("--stage1-batch", type=positive_int, help="override batch size 2048 for a smoke test")
            cmd.add_argument("--stage2-steps", type=positive_int, help="override 1500 steps for a smoke test")

    cmd = commands.add_parser("map", help="apply an acceptance threshold to whole-scene scores")
    cmd.add_argument("--scores", type=Path, required=True)
    cmd.add_argument("--threshold", type=probability, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "map":
        render_map(args)
        return

    import torch

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Install a CUDA-enabled PyTorch build or use --device cpu.")
    if args.command == "extract":
        extract(args, device)
    else:
        run(args, device)


if __name__ == "__main__":
    main()
