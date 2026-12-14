"""MATLAB dataset inputs and the paper's spatially disjoint protocol."""
from dataclasses import dataclass
import zlib

import numpy as np
from scipy import io as sio
from scipy.ndimage import distance_transform_edt


PAPER_SEEDS = (0, 1, 2)
SCENES = {
    'PaviaU': ('PaviaU.mat', 'PaviaU_gt.mat', 430, 860),
    'Houston2013': ('Houston2013.mat', 'Houston2013_gt.mat', 380, 1050),
    'LongKou': ('WHU_Hi_LongKou.mat', 'WHU_Hi_LongKou_gt.mat', 400, 1000),
    'HanChuan': ('WHU_Hi_HanChuan.mat', 'WHU_Hi_HanChuan_gt.mat', 400, 1000),
    'HongHu': ('WHU_Hi_HongHu.mat', 'WHU_Hi_HongHu_gt.mat', 400, 1000),
    'PaviaC': ('Pavia.mat', 'Pavia_gt.mat', 430, 860),
    'Houston2018': ('houstonU2018.mat', 'houstonU2018.mat', 380, 1050),
    'KSC': ('KSC.mat', 'KSC_gt.mat', 400, 2500),
    'Botswana': ('Botswana.mat', 'Botswana_gt.mat', 400, 2500),
    'Loukia': ('Loukia.mat', 'Loukia_gt.mat', 400, 2500),
    'Salinas': ('Salinas_corrected.mat', 'Salinas_gt.mat', 400, 2500),
    'IndianPines': ('Indian_pines_corrected.mat', 'Indian_pines_gt.mat', 400, 2500),
    'Dioni': ('Dioni.mat', 'Dioni_gt.mat', 400, 2500),
    'Chikusei': ('HyperspecVNIR_Chikusei_20140729.mat', 'HyperspecVNIR_Chikusei_20140729_Ground_Truth.mat', 363, 1018),
    'MUUFL': ('muufl_gulfport_campus_1_hsi_220_label.mat', 'muufl_gulfport_campus_1_hsi_220_label.mat', 405.8, 1005.3),
}


RGB_BANDS = {
    "Botswana": (19, 10, 2), "Dioni": (21, 12, 4), "Loukia": (21, 12, 4),
    "IndianPines": (24, 15, 7), "Salinas": (27, 18, 10), "KSC": (24, 15, 7),
}


@dataclass
class Split:
    references: np.ndarray
    reference_labels: np.ndarray
    unlabeled: np.ndarray
    evaluation: np.ndarray
    known_labels: np.ndarray
    class_ids: np.ndarray
    outside_ids: np.ndarray


def paper_split(labels, scene, seed):
    """Draw ten references per known class and evaluate all eligible test pixels."""
    flat = labels.ravel()
    classes = np.unique(flat[flat > 0])
    if len(classes) < 3:
        raise ValueError(f"{scene}: at least three labeled classes are required")
    rng = np.random.default_rng(777 + zlib.crc32(scene.encode()) % 1000)
    outside_ids = np.sort(rng.choice(classes, max(1, round(0.3 * len(classes))), replace=False))

    height, width = labels.shape
    bh, bw = (height + 3) // 4, (width + 3) // 4
    row, col = np.ogrid[:height, :width]
    reference_side = (row // bh + col // bw) % 2 == 0
    eval_side = (~reference_side & (distance_transform_edt(~reference_side) >= 7)).ravel()
    reference_side = reference_side.ravel()
    pool, test = flat[reference_side], flat[eval_side]
    class_ids = np.array([
        k for k in np.setdiff1d(classes, outside_ids) if (pool == k).sum() >= 10 and (test == k).any()
    ])
    if len(class_ids) < 2:
        raise ValueError(f"{scene}: fewer than two eligible known classes")

    rng = np.random.default_rng(10000 + seed)
    references = np.concatenate([
        rng.choice(np.flatnonzero(reference_side & (flat == k)), 10, replace=False) for k in class_ids
    ])
    known = np.flatnonzero(eval_side & np.isin(flat, class_ids))
    outside = np.flatnonzero(eval_side & np.isin(flat, outside_ids))
    if not len(outside) or len(known) < 5:
        raise ValueError(f"{scene}: missing eligible known or out-of-legend test pixels")
    available = np.setdiff1d(np.arange(len(flat)), references)
    rng = np.random.default_rng(seed + 4242)
    unlabeled = np.sort(rng.choice(available, min(4000, len(available)), replace=False))
    return Split(
        references, np.searchsorted(class_ids, flat[references]), unlabeled,
        np.r_[known, outside], np.searchsorted(class_ids, flat[known]), class_ids, outside_ids,
    )


def read_scene(data_root, scene):
    cube_name, label_name, _, _ = SCENES[scene]
    cube, labels = load_scene(data_root / cube_name, data_root / label_name)
    np.nan_to_num(cube, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if cube.shape[1] < 2:
        raise ValueError(f"{scene}: at least two image columns are required")
    return cube, labels


def scene_rgb(cube, scene):
    if scene in RGB_BANDS:
        bands = RGB_BANDS[scene]
    else:
        _, _, low, high = SCENES[scene]
        wavelengths = np.linspace(low, high, cube.shape[-1])
        bands = [int(np.argmin(np.abs(wavelengths - target))) for target in (640, 550, 470)]
    if max(bands) >= cube.shape[-1]:
        raise ValueError(f"{scene}: too few bands for the published RGB projection")
    rgb = cube[:, :, list(bands)].astype(np.float32)
    for channel in range(3):
        low, high = np.percentile(rgb[:, :, channel], [2, 98])
        rgb[:, :, channel] = np.clip((rgb[:, :, channel] - low) / (high - low + 1e-12), 0, 1)
    return rgb


def _flatten_cells(v, prefix, out):
    """Flatten nested MATLAB structs to named numeric arrays."""
    if isinstance(v, dict):
        for k, x in v.items():
            _flatten_cells(x, f"{prefix}/{k}", out)
    elif isinstance(v, np.ndarray) and v.dtype != object and v.dtype.names is None and np.issubdtype(v.dtype, np.number):
        out[prefix] = v


def _load_mat(path):
    try:
        d = sio.loadmat(path)
        out = {k: v for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray)
               and v.dtype != object and v.dtype.names is None}
        nested = [k for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray)
                  and (v.dtype == object or v.dtype.names is not None)]
        if nested:
            dc = sio.loadmat(path, simplify_cells=True)
            for k in nested:
                _flatten_cells(dc[k], k, out)
        return out
    except (NotImplementedError, ValueError):
        try:
            import h5py
        except ImportError:
            raise ValueError(f"Install h5py to load {path}")
        out = {}
        with h5py.File(path, "r") as f:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset) and obj.ndim >= 2:
                    out[name] = np.array(obj).T
            f.visititems(visit)
        return out


def load_scene(data_path, gt_path, data_key=None, gt_key=None):
    d = _load_mat(data_path)
    g = d if data_path == gt_path else _load_mat(gt_path)
    if data_key:
        cube = d[data_key]
    else:
        cands = [v for v in d.values() if v.ndim == 3]
        if not cands:
            raise ValueError(f"No 3D cube in {data_path}. Available keys: {list(d)}")
        cube = max(cands, key=lambda a: a.size)
    if gt_key:
        gt = g[gt_key]
    else:
        cands = [(k, v) for k, v in g.items() if v.ndim == 2]
        if not cands:
            raise ValueError(f"No 2D labels in {gt_path}. Available keys: {list(g)}")
        big = max(v.size for _, v in cands)
        top = [(k, v) for k, v in cands if v.size == big]
        named = [(k, v) for k, v in top if "label" in k.lower() or "gt" in k.lower()]
        gt = (named or top)[0][1]
    cube = np.asarray(cube, dtype=np.float32)
    gt = np.asarray(gt).astype(np.int64)
    gt[gt < 0] = 0
    if cube.shape[:2] != gt.shape:
        if cube.shape[1:] == gt.shape:
            cube = np.moveaxis(cube, 0, -1)
        else:
            raise ValueError(f"Cube shape {cube.shape} does not match label shape {gt.shape}")
    return cube, gt


def spatial_folds(tr, yl, K, width, seed):
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed + 77)
    fold = np.empty(len(tr), dtype=int)
    for k in range(K):
        ix = np.flatnonzero(yl == k)
        xy = np.stack(np.divmod(tr[ix], width), 1).astype(float)
        lab = KMeans(min(5, len(ix)), n_init=5, random_state=seed).fit_predict(xy)
        fold[ix] = rng.permutation(5)[:min(5, len(ix))][lab]
    return fold
