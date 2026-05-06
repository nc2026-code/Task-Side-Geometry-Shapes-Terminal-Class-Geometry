# Auto-generated from synthetic.ipynb
from __future__ import annotations


# ===== Cell 0 =====
# ============================================================
# Synthetic posterior families + pre-LN ResNet backbone
# Single-cell Colab script
# Modified version:
#   (1) hard CE training; pure vs temperature calibration vs true eta(x)
#   (2) cross-run scatter: ground-truth B* geometry vs penult G_T (hard CE)
#   (3) function-space / covariance-weighted span alignment
# ============================================================

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import argparse
import datetime as _dt
import json
import math
import random
import shutil
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm


# ============================================================
# Config
# ============================================================

@dataclass
class Config:
    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------
    outdir: str = ""
    auto_download_zip_in_colab: bool = False

    # --------------------------------------------------------
    # Run control
    # --------------------------------------------------------
    seeds: tuple = (0,)
    num_tasks: int = 100
    task_pool_size: int = 10000
    task_seed: int = 12345
    task_selection_bins: int = 10
    task_selection_mc_per_class: int = 4
    num_classes: int = 10
    train_objectives: tuple = ("hard_ce",)
    report_settings: tuple = ("hard_ce", "hard_ce_calibrated_bhat")
    # optional task filter: None | "task_x" | ["task_x", "task_y"]
    target_task_names: tuple | str | None = None

    smoke_test: bool = False

    # --------------------------------------------------------
    # Synthetic data
    # --------------------------------------------------------
    image_size: int = 16
    train_per_class: int = 450
    val_per_class: int = 50
    test_per_class: int = 100
    bstar_mc_per_class: int = 1000

    # --------------------------------------------------------
    # Bhat / calibration
    # --------------------------------------------------------
    bhat_split: str = "test"  # train | val | test

    # --------------------------------------------------------
    # Optimization
    # --------------------------------------------------------
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 2e-4
    max_epochs: int = 100
    # stop mode: terminal | fixed_epoch | train_err | val_acc
    stop_mode: str = "fixed_epoch"
    stop_train_err_threshold: float = 0.01
    stop_val_acc_threshold: float = 0.95
    min_epochs_before_stop: int = 25
    terminal_patience: int = 8
    terminal_window_for_rho: int = 10
    stability_tol: float = 0.08
    use_amp: bool = True
    num_workers: int = 0

    # --------------------------------------------------------
    # Geometry / projection
    # --------------------------------------------------------
    rho_max: float = 10.0
    rho_grid_points: int = 401
    rank_tol: float = 1e-3

    # --------------------------------------------------------
    # Terminal-phase stopping thresholds
    # --------------------------------------------------------
    nc1_proxy_thresh: float = 0.18
    calerr_thresh: float = 0.06
    span_thresh: float = 0.12
    trans_thresh: float = 0.15
    stat_thresh: float = 0.010

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    plot_dpi: int = 180

CFG = Config()

RESULTS_ROOT = Path("./results")


def _default_run_name(model: str, dataset: str) -> str:
    date = _dt.date.today().strftime("%Y%m%d")
    # 요청 포맷: date_model_dataset_model
    return f"{date}_{model}_{dataset}_{model}"


def parse_args(cfg: Config, cli_args=None) -> Config:
    p = argparse.ArgumentParser(
        description="Synthetic posterior families + pre-LN ResNet backbone (local runnable)"
    )
    p.add_argument("--outdir", type=str, default=None)
    p.add_argument("--num-tasks", type=int, default=cfg.num_tasks)
    p.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(x) for x in cfg.seeds),
        help="Comma-separated seeds, e.g. 0 or 0,1,2",
    )
    p.add_argument("--max-epochs", type=int, default=cfg.max_epochs)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--num-workers", type=int, default=cfg.num_workers)
    p.add_argument("--no-amp", action="store_true")

    if cli_args is None:
        args, _ = p.parse_known_args()
    else:
        args = p.parse_args(cli_args)

    model_name = "resnet18"  # PreLNResNetBackbone 기본값
    dataset = "synthetic"

    if args.outdir:
        cfg.outdir = str(Path(args.outdir))
    else:
        cfg.outdir = str(RESULTS_ROOT / _default_run_name(model=model_name, dataset=dataset))

    cfg.num_tasks = int(args.num_tasks)
    seed_str = str(args.seeds).strip()
    if seed_str:
        cfg.seeds = tuple(int(s.strip()) for s in seed_str.split(",") if s.strip())
    cfg.max_epochs = int(args.max_epochs)
    cfg.batch_size = int(args.batch_size)
    cfg.num_workers = int(args.num_workers)
    cfg.use_amp = bool(cfg.use_amp and (not args.no_amp))
    return cfg

if CFG.smoke_test:
    CFG.num_tasks = 1
    CFG.task_pool_size = max(16, CFG.num_tasks)
    CFG.task_selection_bins = 4
    CFG.task_selection_mc_per_class = 2
    CFG.train_per_class = 128
    CFG.val_per_class = 64
    CFG.test_per_class = 64
    CFG.bstar_mc_per_class = 256
    CFG.max_epochs = 8
    CFG.min_epochs_before_stop = 4
    CFG.terminal_patience = 3
    CFG.terminal_window_for_rho = 3
    CFG.auto_download_zip_in_colab = False

if CFG.stop_mode not in {"terminal", "fixed_epoch", "train_err", "val_acc"}:
    raise ValueError("CFG.stop_mode must be one of: terminal, fixed_epoch, train_err, val_acc")




# ============================================================
# Device / seed
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()
print("Torch:", torch.__version__)
print("device:", DEVICE)


# ============================================================
# Linear algebra helpers
# ============================================================

def centered_projector(K: int) -> np.ndarray:
    I = np.eye(K, dtype=np.float64)
    return I - np.ones((K, K), dtype=np.float64) / K

def centered_basis(K: int) -> np.ndarray:
    P = centered_projector(K)
    vals, vecs = np.linalg.eigh(P)
    keep = vals > 0.5
    U = vecs[:, keep]
    return U  # K x (K-1)

def simplex_vertices(K: int) -> np.ndarray:
    P = centered_projector(K)
    U = centered_basis(K)
    verts = np.sqrt(K / (K - 1.0)) * (P @ U)
    return verts  # K x (K-1)

def random_orthonormal(d_out: int, d_in: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.normal(size=(d_out, d_in))
    Q, _ = np.linalg.qr(A)
    return Q[:, :d_in]

def spectrum_desc(M: np.ndarray) -> np.ndarray:
    vals = np.linalg.eigvalsh(0.5 * (M + M.T))
    vals = np.maximum(vals, 0.0)
    vals = np.sort(vals)[::-1]
    return vals

def effective_rank_from_vals(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    s = vals.sum()
    if s <= 1e-12:
        return 0.0
    p = vals / s
    p = p[p > 1e-12]
    return float(np.exp(-(p * np.log(p)).sum()))


def topk_mass_from_vals(vals: np.ndarray, k: int = 5) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    s = vals.sum()
    if s <= 1e-12:
        return 0.0
    p = vals / s
    kk = max(1, min(int(k), p.size))
    return float(np.sum(p[:kk]))


def spectral_entropy_from_vals(vals: np.ndarray, normalized: bool = True) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    s = vals.sum()
    if s <= 1e-12:
        return 0.0
    p = vals / s
    p = p[p > 1e-12]
    if p.size == 0:
        return 0.0
    ent = float(-(p * np.log(p)).sum())
    if not normalized:
        return ent
    if vals.size <= 1:
        return 0.0
    return float(ent / np.log(vals.size))

def stable_rank_from_singulars(s: np.ndarray) -> float:
    s = np.asarray(s, dtype=np.float64)
    if len(s) == 0 or s[0] <= 1e-12:
        return 0.0
    return float((s**2).sum() / (s[0]**2 + 1e-12))

def hard_rank_from_singulars(s: np.ndarray, rel_tol: float) -> int:
    s = np.asarray(s, dtype=np.float64)
    if len(s) == 0 or s[0] <= 1e-12:
        return 0
    thresh = rel_tol * s[0]
    return int((s >= thresh).sum())

def normalized_centered_gram(M_centered_rows: np.ndarray) -> np.ndarray:
    G = M_centered_rows @ M_centered_rows.T
    tr = float(np.trace(G))
    if tr <= 1e-12:
        return np.zeros_like(G, dtype=np.float64)
    G = G / tr
    P = centered_projector(G.shape[0])
    G = P @ G @ P
    G = 0.5 * (G + G.T)
    return G

def etf_target_gram(K: int) -> np.ndarray:
    return centered_projector(K) / max(K - 1, 1)

def project_vector_to_simplex(v: np.ndarray, z: float = 1.0) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    if len(v) == 0:
        return v
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - z
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    if not np.any(cond):
        theta = cssv[-1] / len(v)
    else:
        rho = ind[cond][-1]
        theta = cssv[rho - 1] / rho
    return np.maximum(v - theta, 0.0)

def project_to_centered_spectrahedron(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    K = A.shape[0]
    P = centered_projector(K)
    A = 0.5 * (A + A.T)
    A = P @ A @ P
    U = centered_basis(K)
    A_red = U.T @ A @ U
    lam, V = np.linalg.eigh(0.5 * (A_red + A_red.T))
    idx = np.argsort(lam)[::-1]
    lam = lam[idx]
    V = V[:, idx]
    g = project_vector_to_simplex(lam, z=1.0)
    G_red = V @ np.diag(g) @ V.T
    G = U @ G_red @ U.T
    G = 0.5 * (G + G.T)
    return G

def fit_best_rho(G: np.ndarray, Bstar: np.ndarray, rho_max: float, rho_grid_points: int):
    best = None
    for rho in np.linspace(0.0, rho_max, rho_grid_points):
        Gproj = project_to_centered_spectrahedron(rho * Bstar)
        dist = float(np.linalg.norm(G - Gproj, ord="fro"))
        if best is None or dist < best["dist"]:
            best = {
                "rho": float(rho),
                "dist": dist,
                "Gproj": Gproj,
            }
    eigs = spectrum_desc(best["Gproj"])
    best["Gproj_eigvals"] = eigs
    best["Gproj_effective_rank"] = effective_rank_from_vals(eigs)
    return best

def fit_terminal_window_rho(history, Bstar, window_size: int, rho_max: float, rho_grid_points: int):
    W = history[-min(window_size, len(history)):]
    best = None
    for rho in np.linspace(0.0, rho_max, rho_grid_points):
        dists = []
        for ep in W:
            G = ep["layers"]["penult"]["G"]
            Gproj = project_to_centered_spectrahedron(rho * Bstar)
            dists.append(np.linalg.norm(G - Gproj, ord="fro"))
        mean_dist = float(np.mean(dists))
        if best is None or mean_dist < best["mean_dist"]:
            best = {"rho": float(rho), "mean_dist": mean_dist}
    return best


# ============================================================
# Synthetic Gaussian posterior families
# Exact eta(x) known by Bayes rule under balanced Gaussian classes
# ============================================================

class SyntheticGaussianTask:
    def __init__(self, name: str, family: str, K: int, image_size: int, sigma: float,
                 means_flat: np.ndarray, meta: dict):
        self.name = name
        self.family = family
        self.K = int(K)
        self.image_size = int(image_size)
        self.D = int(image_size * image_size)
        self.sigma = float(sigma)
        self.var = self.sigma ** 2
        self.means = np.asarray(means_flat, dtype=np.float64).reshape(self.K, self.D)
        self.meta = meta

    def posterior(self, x_flat: np.ndarray) -> np.ndarray:
        x = np.asarray(x_flat, dtype=np.float64).reshape(-1, self.D)
        d2 = ((x[:, None, :] - self.means[None, :, :]) ** 2).sum(axis=2)
        logits = -0.5 * d2 / self.var
        logits = logits - logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / ex.sum(axis=1, keepdims=True)
        return probs

    def sample(self, per_class: int, seed: int):
        rng = np.random.default_rng(seed)
        Xs, ys, etas = [], [], []
        for k in range(self.K):
            xk = self.means[k] + self.sigma * rng.normal(size=(per_class, self.D))
            etak = self.posterior(xk)
            yk = np.full(per_class, k, dtype=np.int64)
            Xs.append(xk)
            ys.append(yk)
            etas.append(etak)
        X = np.concatenate(Xs, axis=0)
        y = np.concatenate(ys, axis=0)
        eta = np.concatenate(etas, axis=0)

        perm = rng.permutation(len(y))
        X, y, eta = X[perm], y[perm], eta[perm]

        X_img = X.reshape(-1, 1, self.image_size, self.image_size).astype(np.float32)
        return X_img, y.astype(np.int64), eta.astype(np.float32)

    def estimate_true_bstar(self, per_class: int, seed: int):
        _, _, eta = self.sample(per_class=per_class, seed=seed)
        P = centered_projector(self.K)
        centered = eta - eta.mean(axis=0, keepdims=True)
        B = centered.T @ centered / max(len(eta) - 1, 1)
        B = P @ B @ P
        B = 0.5 * (B + B.T)
        return B

def build_task_candidates(image_size: int, num_classes: int, num_candidates: int, seed: int):
    rng = np.random.default_rng(seed)
    D = image_size * image_size
    candidates = []
    K = int(num_classes)
    families = ["isotropic", "latent_factor", "hierarchical"]

    for t in range(int(num_candidates)):
        fam = families[t % len(families)]
        if fam == "isotropic":
            latent = simplex_vertices(K)
            embed = random_orthonormal(D, latent.shape[1], rng)
            scale = float(rng.uniform(2.2, 3.2))
            means = scale * (latent @ embed.T)
            sigma = float(rng.uniform(0.95, 1.35))
            meta = {
                "description": "Simplex-like class means spanning centered class subspace",
                "latent_dim": int(latent.shape[1]),
                "scale": scale,
            }
        elif fam == "latent_factor":
            r = int(min(max(3, K // 3), K - 1))
            latent_codes = rng.normal(size=(K, r))
            latent_codes = latent_codes - latent_codes.mean(axis=0, keepdims=True)
            latent_codes = latent_codes / (
                np.linalg.norm(latent_codes, axis=1, keepdims=True) + 1e-12
            )
            embed = random_orthonormal(D, r, rng)
            scale = float(rng.uniform(2.0, 3.0))
            means = scale * (latent_codes @ embed.T)
            sigma = float(rng.uniform(1.05, 1.45))
            meta = {
                "description": "Class means lie in a low-rank latent subspace",
                "latent_rank": r,
                "scale": scale,
            }
        else:
            G = int(rng.integers(2, min(6, K) + 1))
            group_ids = np.array([i % G for i in range(K)], dtype=np.int64)
            rng.shuffle(group_ids)
            coarse = simplex_vertices(G)
            coarse_embed = random_orthonormal(D, coarse.shape[1], rng)
            fine_dim = int(min(max(2, K // 4), K - 1))
            fine_basis = random_orthonormal(D, fine_dim, rng)
            fine_codes = rng.normal(size=(K, fine_dim))
            fine_codes = fine_codes - fine_codes.mean(axis=0, keepdims=True)
            means = []
            for k in range(K):
                g = int(group_ids[k])
                mu = 2.8 * (coarse[g] @ coarse_embed.T) + 0.9 * (fine_codes[k] @ fine_basis.T)
                means.append(mu)
            means = np.stack(means, axis=0)
            sigma = float(rng.uniform(1.05, 1.40))
            meta = {
                "description": "Hierarchical block-structured Gaussian task",
                "groups": int(G),
                "fine_dim": fine_dim,
            }

        name = f"candidate_{t+1:05d}_{fam}_k{K}"
        candidates.append(
            SyntheticGaussianTask(
                name=name,
                family=fam,
                K=K,
                image_size=image_size,
                sigma=sigma,
                means_flat=means,
                meta=meta,
            )
        )
    return candidates


def estimate_bstar_metrics_for_selection(task: SyntheticGaussianTask, per_class: int, seed: int):
    # Lightweight MC estimate only for candidate selection (final training/eval still uses CFG.bstar_mc_per_class).
    Bstar = task.estimate_true_bstar(per_class=per_class, seed=seed)

    tr = float(np.trace(Bstar))
    if tr <= 1e-12:
        Bnorm = Bstar.copy()
    else:
        Bnorm = Bstar / tr

    vals = np.linalg.eigvalsh(Bnorm)
    vals = np.flip(np.maximum(vals, 0.0))
    mass = float(vals.sum())
    if mass <= 1e-12:
        eff_rank = 0.0
    else:
        probs = vals / mass
        entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
        eff_rank = float(np.exp(entropy))

    etf_defect = float(np.linalg.norm(Bnorm - etf_target_gram(task.K), ord="fro"))
    etf_similarity = float(1.0 / (1.0 + etf_defect))
    return etf_similarity, eff_rank


def grid_quota_select_indices(metrics: np.ndarray, num_select: int, bins: int, seed: int):
    if metrics.shape[1] != 2:
        raise ValueError("grid_quota_select_indices expects 2 metrics")

    rng = np.random.default_rng(seed)
    x = metrics[:, 0]
    y = metrics[:, 1]

    x_edges = np.linspace(float(x.min()), float(x.max()), bins + 1)
    y_edges = np.linspace(float(y.min()), float(y.max()), bins + 1)

    x_idx = np.searchsorted(x_edges, x, side="right") - 1
    y_idx = np.searchsorted(y_edges, y, side="right") - 1
    x_idx = np.clip(x_idx, 0, bins - 1)
    y_idx = np.clip(y_idx, 0, bins - 1)

    cell_to_indices = {(i, j): [] for i in range(bins) for j in range(bins)}
    for idx, (i, j) in enumerate(zip(x_idx, y_idx)):
        cell_to_indices[(int(i), int(j))].append(int(idx))

    n_bins = bins * bins
    base_quota = int(num_select // n_bins)
    remainder = int(num_select % n_bins)

    all_cells = list(cell_to_indices.keys())
    rng.shuffle(all_cells)
    extra_cells = set(all_cells[:remainder])

    selected = []
    leftovers = []

    for cell in all_cells:
        quota = base_quota + (1 if cell in extra_cells else 0)
        pool = np.array(cell_to_indices[cell], dtype=np.int64)
        if len(pool) == 0:
            continue
        rng.shuffle(pool)
        take = min(quota, len(pool))
        if take > 0:
            selected.extend(pool[:take].tolist())
        if take < len(pool):
            leftovers.extend(pool[take:].tolist())

    if len(selected) < num_select and len(leftovers) > 0:
        short = num_select - len(selected)
        leftovers = np.array(leftovers, dtype=np.int64)
        rng.shuffle(leftovers)
        selected.extend(leftovers[:short].tolist())

    selected = np.array(selected[:num_select], dtype=np.int64)

    cand_occ = np.zeros((bins, bins), dtype=np.int64)
    sel_occ = np.zeros((bins, bins), dtype=np.int64)
    for i, j in zip(x_idx, y_idx):
        cand_occ[int(i), int(j)] += 1
    for idx in selected:
        sel_occ[int(x_idx[idx]), int(y_idx[idx])] += 1

    meta = {
        "x_edges": x_edges,
        "y_edges": y_edges,
        "candidate_nonempty_bins": int((cand_occ > 0).sum()),
        "selected_nonempty_bins": int((sel_occ > 0).sum()),
        "selected_bin_count_min": int(sel_occ.min()),
        "selected_bin_count_max": int(sel_occ.max()),
        "selected_bin_count_mean": float(sel_occ.mean()),
        "selected_bin_count_std": float(sel_occ.std()),
    }
    return selected, meta


def build_task_library(
    image_size: int,
    num_classes: int,
    num_tasks: int,
    task_pool_size: int,
    seed: int,
    selection_bins: int,
    selection_mc_per_class: int,
):
    num_candidates = int(max(task_pool_size, num_tasks))
    candidates = build_task_candidates(
        image_size=image_size,
        num_classes=num_classes,
        num_candidates=num_candidates,
        seed=seed,
    )

    metrics = []
    for i, task in enumerate(candidates):
        etf_sim, eff_rank = estimate_bstar_metrics_for_selection(
            task,
            per_class=max(1, int(selection_mc_per_class)),
            seed=seed + 100000 + i,
        )
        metrics.append((etf_sim, eff_rank))
    metrics = np.asarray(metrics, dtype=np.float64)

    selected_idx, meta = grid_quota_select_indices(
        metrics=metrics,
        num_select=int(num_tasks),
        bins=int(selection_bins),
        seed=seed + 4242,
    )

    tasks = {}
    for rank, idx in enumerate(selected_idx, start=1):
        base = candidates[int(idx)]
        name = f"task_{rank:03d}_{base.family}_k{base.K}"
        metric_meta = {
            "selection_metric_etf_similarity": float(metrics[int(idx), 0]),
            "selection_metric_effective_rank": float(metrics[int(idx), 1]),
            "selection_candidate_idx": int(idx),
        }
        merged_meta = dict(base.meta)
        merged_meta.update(metric_meta)
        tasks[name] = SyntheticGaussianTask(
            name=name,
            family=base.family,
            K=base.K,
            image_size=base.image_size,
            sigma=base.sigma,
            means_flat=base.means,
            meta=merged_meta,
        )

    print(
        "[Task selection]",
        f"pool={num_candidates}",
        f"selected={len(tasks)}",
        f"bins={selection_bins}x{selection_bins}",
        f"candidate_nonempty_bins={meta['candidate_nonempty_bins']}/{selection_bins*selection_bins}",
        f"selected_nonempty_bins={meta['selected_nonempty_bins']}/{selection_bins*selection_bins}",
    )

    return tasks


TASKS = build_task_library(
    image_size=CFG.image_size,
    num_classes=CFG.num_classes,
    num_tasks=CFG.num_tasks,
    task_pool_size=CFG.task_pool_size,
    seed=CFG.task_seed,
    selection_bins=CFG.task_selection_bins,
    selection_mc_per_class=CFG.task_selection_mc_per_class,
)



# ============================================================
# Dataset / loader
# ============================================================

class SyntheticImageDataset(Dataset):
    def __init__(self, X, y, eta):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
        self.eta = torch.from_numpy(eta).float()

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.eta[idx]

def make_loader(dataset, shuffle: bool, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=CFG.batch_size,
        shuffle=shuffle,
        num_workers=CFG.num_workers,
        pin_memory=(DEVICE == "cuda"),
        generator=g,
    )


# ============================================================
# pre-LN ResNet backbone
# ============================================================

def _conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

def _conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class PreLNBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, in_hw, stride=1):
        super().__init__()
        out_hw = (math.ceil(in_hw[0] / stride), math.ceil(in_hw[1] / stride))

        self.ln1 = nn.LayerNorm([in_ch, in_hw[0], in_hw[1]])
        self.conv1 = _conv3x3(in_ch, out_ch, stride=stride)

        self.ln2 = nn.LayerNorm([out_ch, out_hw[0], out_hw[1]])
        self.conv2 = _conv3x3(out_ch, out_ch, stride=1)

        self.proj = None
        if stride != 1 or in_ch != out_ch:
            self.proj = _conv1x1(in_ch, out_ch, stride=stride)

        self.out_hw = out_hw

    def forward(self, x):
        identity = x
        out = F.relu(self.ln1(x), inplace=True)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.ln2(out), inplace=True))
        if self.proj is not None:
            identity = self.proj(identity)
        out = out + identity
        return out

class PreLNResNetBackbone(nn.Module):
    def __init__(self, in_channels=1, image_size=16):
        super().__init__()

        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        hw = (image_size, image_size)

        self.layer1, hw = self._make_layer(64, 64, num_blocks=2, in_hw=hw, first_stride=1)
        self.layer2, hw = self._make_layer(64, 128, num_blocks=2, in_hw=hw, first_stride=2)
        self.layer3, hw = self._make_layer(128, 256, num_blocks=2, in_hw=hw, first_stride=2)
        self.layer4, hw = self._make_layer(256, 512, num_blocks=2, in_hw=hw, first_stride=2)

        self.residual_layers = [self.layer1, self.layer2, self.layer3, self.layer4]
        self.num_residual_blocks = int(sum(len(layer) for layer in self.residual_layers))
        self.transdef_depth_L = self.num_residual_blocks
        self.residual_block_names = [
            f"resblock_{idx + 1}" for idx in range(self.num_residual_blocks)
        ]
        self.final_ln = nn.LayerNorm([512, hw[0], hw[1]])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = 512

    def _make_layer(self, in_ch, out_ch, num_blocks, in_hw, first_stride):
        blocks = []
        first = PreLNBasicBlock(in_ch, out_ch, in_hw=in_hw, stride=first_stride)
        blocks.append(first)
        hw = first.out_hw

        for _ in range(1, num_blocks):
            blk = PreLNBasicBlock(out_ch, out_ch, in_hw=hw, stride=1)
            blocks.append(blk)
            hw = blk.out_hw

        return nn.Sequential(*blocks), hw

    def pool_vec(self, x):
        return torch.flatten(self.avgpool(x), 1)

    def forward(self, x, return_feature_dict=False, return_block_features=False):
        feats = {}
        block_feats = []

        x = self.stem(x)
        if return_feature_dict:
            feats["stem"] = self.pool_vec(x)

        for stage_idx, stage in enumerate(self.residual_layers, start=1):
            for block in stage:
                x = block(x)
                if return_block_features:
                    block_feats.append(self.pool_vec(x))
            if return_feature_dict:
                feats[f"layer{stage_idx}"] = self.pool_vec(x)

        x = F.relu(self.final_ln(x), inplace=True)
        penult = self.pool_vec(x)

        if return_feature_dict:
            feats["penult"] = penult

        if return_feature_dict and return_block_features:
            return penult, feats, block_feats
        if return_feature_dict:
            return penult, feats
        if return_block_features:
            return penult, block_feats
        return penult

LAYER_NAMES = ["stem", "layer1", "layer2", "layer3", "layer4", "penult"]

class ResNet18Feature(nn.Module):
    def __init__(self, num_classes: int, image_size: int):
        super().__init__()
        self.backbone = PreLNResNetBackbone(in_channels=1, image_size=image_size)
        self.classifier = nn.Linear(self.backbone.out_dim, num_classes)
        self.layer_names = list(LAYER_NAMES)
        self.num_residual_blocks = int(self.backbone.num_residual_blocks)
        self.residual_block_names = list(self.backbone.residual_block_names)
        self.transdef_depth_L = int(self.backbone.transdef_depth_L)

    def forward(self, x, return_feature_dict=False, return_block_features=False):
        if return_feature_dict and return_block_features:
            penult, feat_dict, block_feats = self.backbone(
                x, return_feature_dict=True, return_block_features=True
            )
            logits = self.classifier(penult)
            return logits, feat_dict, block_feats
        if return_feature_dict:
            penult, feat_dict = self.backbone(
                x, return_feature_dict=True, return_block_features=False
            )
            logits = self.classifier(penult)
            return logits, feat_dict
        if return_block_features:
            penult, block_feats = self.backbone(
                x, return_feature_dict=False, return_block_features=True
            )
            logits = self.classifier(penult)
            return logits, block_feats
        penult = self.backbone(x, return_feature_dict=False, return_block_features=False)
        logits = self.classifier(penult)
        return logits


# ============================================================
# Losses / metrics
# ============================================================

def accuracy_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == labels))

def logits_to_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True) + 1e-12)
    return float(-np.mean(log_probs[np.arange(len(labels)), labels]))

def posterior_cross_entropy_exact(probs: np.ndarray, eta_true: np.ndarray) -> float:
    return float(-np.mean(np.sum(eta_true * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)))

def posterior_kl_exact(probs: np.ndarray, eta_true: np.ndarray) -> float:
    eta = np.clip(eta_true, 1e-12, 1.0)
    p = np.clip(probs, 1e-12, 1.0)
    return float(np.mean(np.sum(eta * (np.log(eta) - np.log(p)), axis=1)))

def calibration_error_vs_eta(probs: np.ndarray, eta_true: np.ndarray) -> dict:
    """Several scalar calibration errors vs ground-truth eta(x) on the same points."""
    probs = np.asarray(probs, dtype=np.float64)
    eta = np.asarray(eta_true, dtype=np.float64)
    diff = probs - eta
    l1sum = float(np.mean(np.abs(diff).sum(axis=1)))
    l2 = float(np.mean(np.linalg.norm(diff, axis=1)))
    maxabs = float(np.mean(np.max(np.abs(diff), axis=1)))
    mse_mean = float(np.mean(np.mean(diff ** 2, axis=1)))
    eta_clip = np.clip(eta, 1e-12, 1.0)
    p_clip = np.clip(probs, 1e-12, 1.0)
    kl = float(
        np.mean(np.sum(eta_clip * (np.log(eta_clip) - np.log(p_clip)), axis=1))
    )
    return {
        "l1sum": l1sum,
        "l2": l2,
        "maxabs": maxabs,
        "mse_mean": mse_mean,
        "kl_eta_p": kl,
    }


def calibration_error_exact(probs: np.ndarray, eta_true: np.ndarray) -> float:
    return float(calibration_error_vs_eta(probs, eta_true)["l1sum"])


def probs_from_logits_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    T = max(float(temperature), 1e-6)
    scaled = logits / T
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    expv = np.exp(scaled)
    return expv / (expv.sum(axis=1, keepdims=True) + 1e-12)


def fit_temperature_on_validation(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    if len(val_labels) == 0:
        return 1.0
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_T = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_T], lr=0.2, max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        T = torch.exp(log_T).clamp(1e-3, 100.0)
        loss = F.cross_entropy(logits_t / T, labels_t)
        loss.backward()
        return loss

    try:
        opt.step(closure)
    except Exception:
        return 1.0
    return float(torch.exp(log_T.detach()).clamp(1e-3, 100.0).item())


def empirical_Bhat_from_probs(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    K = probs.shape[1]
    P = centered_projector(K)
    centered = probs - probs.mean(axis=0, keepdims=True)
    Bhat = (centered.T @ centered) / max(probs.shape[0] - 1, 1)
    Bhat = P @ Bhat @ P
    Bhat = 0.5 * (Bhat + Bhat.T)
    return Bhat


def trace_normalize_centered_matrix(A: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    A = 0.5 * (A + A.T)
    tr = float(np.trace(A))
    if tr <= 1e-12:
        return np.zeros_like(A, dtype=np.float64)
    return A / tr


def compute_empirical_bhat_metrics(probs: np.ndarray, penult_G: np.ndarray):
    Bhat = empirical_Bhat_from_probs(probs)
    Bhat_trace_norm = trace_normalize_centered_matrix(Bhat)
    fit = fit_best_rho(
        G=penult_G,
        Bstar=Bhat,
        rho_max=CFG.rho_max,
        rho_grid_points=CFG.rho_grid_points,
    )
    Bhat_eigs = spectrum_desc(Bhat_trace_norm)
    return {
        "Bhat": Bhat,
        "Bhat_trace_norm": Bhat_trace_norm,
        "Bhat_eigvals": Bhat_eigs,
        "Bhat_effective_rank": effective_rank_from_vals(Bhat_eigs),
        "Bhat_top5_mass": topk_mass_from_vals(Bhat_eigs, k=5),
        "Bhat_spectral_entropy": spectral_entropy_from_vals(Bhat_eigs, normalized=True),
        "Bhat_etf_defect": float(np.linalg.norm(Bhat_trace_norm - etf_target_gram(Bhat.shape[0]), ord="fro")),
        "Bhat_trace": float(np.trace(Bhat)),
        "rho": fit["rho"],
        "proj_rho_Bhat": fit["Gproj"],
        "bayes_defect": fit["dist"],
    }


def true_bstar_geometry_metrics(Bstar: np.ndarray) -> dict:
    """Trace-normalized B* spectrum geometry (same four summaries as G / Bhat plots)."""
    Bn = trace_normalize_centered_matrix(Bstar)
    K = int(Bn.shape[0])
    eigs = spectrum_desc(Bn)
    return {
        "bstar_effective_rank": float(effective_rank_from_vals(eigs)),
        "bstar_etf_defect": float(
            np.linalg.norm(Bn - etf_target_gram(K), ord="fro")
        ),
        "bstar_top5_mass": float(topk_mass_from_vals(eigs, k=5)),
        "bstar_spectral_entropy": float(
            spectral_entropy_from_vals(eigs, normalized=True)
        ),
    }


def centered_class_means(features: np.ndarray, labels: np.ndarray, K: int):
    d = features.shape[1]
    means = np.zeros((K, d), dtype=np.float64)
    for k in range(K):
        mask = labels == k
        if np.any(mask):
            means[k] = features[mask].mean(axis=0)
    global_mean = means.mean(axis=0, keepdims=True)
    centered = means - global_mean
    return means, global_mean, centered

def compute_geometry_metrics(features: np.ndarray, labels: np.ndarray, K: int):
    class_means, global_mean, M_centered = centered_class_means(features, labels, K)

    residuals = features - class_means[labels]
    within_class_spread = float(np.mean(np.sum(residuals ** 2, axis=1)))

    between_class_trace = float(np.mean(np.sum(M_centered ** 2, axis=1)))
    nc1_proxy = float(within_class_spread / (between_class_trace + 1e-12))

    G = normalized_centered_gram(M_centered)
    gram_eigvals = spectrum_desc(G)

    singular_values = np.linalg.svd(M_centered, compute_uv=False)
    effective_rank = effective_rank_from_vals(gram_eigvals)
    stable_rank = stable_rank_from_singulars(singular_values)
    hard_rank = hard_rank_from_singulars(singular_values, rel_tol=CFG.rank_tol)

    etf_defect = float(np.linalg.norm(G - etf_target_gram(K), ord="fro"))

    return {
        "class_means": class_means,
        "global_mean": global_mean,
        "centered_class_means": M_centered,
        "within_class_spread": within_class_spread,
        "wc_raw": within_class_spread,
        "s_b": between_class_trace,
        "wc_ratio": nc1_proxy,
        "wc_relative": nc1_proxy,
        "wc_t": within_class_spread,
        "between_class_trace": between_class_trace,
        "nc1_proxy": nc1_proxy,
        "G": G,
        "gram_eigvals": gram_eigvals,
        "mean_singular_values": singular_values,
        "effective_rank": effective_rank,
        "top5_mass": topk_mass_from_vals(gram_eigvals, k=5),
        "spectral_entropy": spectral_entropy_from_vals(gram_eigvals, normalized=True),
        "stable_rank": stable_rank,
        "hard_rank": hard_rank,
        "etf_defect": etf_defect,
    }

def compute_nc3_and_span_defect(
    penult_features: np.ndarray,
    penult_centered_means: np.ndarray,
    classifier_weight: np.ndarray,
):
    """
    span defect variants:
      - raw parameter-space defect
      - covariance-weighted function-space defect  (default / main)
      - logits-energy defect on data
    """
    H = np.asarray(penult_features, dtype=np.float64)          # N x d
    M = np.asarray(penult_centered_means, dtype=np.float64)    # K x d
    W = np.asarray(classifier_weight, dtype=np.float64)        # K x d

    Wc = W - W.mean(axis=0, keepdims=True)

    # NC3
    cosines = []
    for k in range(M.shape[0]):
        mk = M[k]
        wk = Wc[k]
        nm = np.linalg.norm(mk)
        nw = np.linalg.norm(wk)
        if nm <= 1e-12 or nw <= 1e-12:
            cosines.append(0.0)
        else:
            cosines.append(float(np.dot(mk, wk) / (nm * nw)))
    mean_cos = float(np.mean(cosines))
    nc3_defect = float(1.0 - mean_cos)

    if np.linalg.norm(M) <= 1e-12:
        return {
            "mean_cos_alignment": mean_cos,
            "nc3_defect": nc3_defect,
            "span_defect": 1.0,
            "span_defect_cov": 1.0,
            "span_defect_raw": 1.0,
            "span_defect_logits": 1.0,
        }

    # basis of class-mean span in feature space
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    r = hard_rank_from_singulars(S, rel_tol=CFG.rank_tol)
    if r <= 0:
        return {
            "mean_cos_alignment": mean_cos,
            "nc3_defect": nc3_defect,
            "span_defect": 1.0,
            "span_defect_cov": 1.0,
            "span_defect_raw": 1.0,
            "span_defect_logits": 1.0,
        }

    V = Vt[:r].T                      # d x r
    Pi = V @ V.T                      # d x d
    I = np.eye(Pi.shape[0], dtype=np.float64)

    W_off = Wc @ (I - Pi)

    # raw parameter-space span defect
    span_defect_raw = float(
        np.linalg.norm(W_off, ord="fro") / (np.linalg.norm(Wc, ord="fro") + 1e-12)
    )

    # covariance-weighted function-space span defect
    Hc = H - H.mean(axis=0, keepdims=True)
    Sigma = (Hc.T @ Hc) / max(Hc.shape[0], 1)   # d x d

    off_energy = float(np.trace(W_off @ Sigma @ W_off.T))
    total_energy = float(np.trace(Wc @ Sigma @ Wc.T))
    span_defect_cov = float(np.sqrt(max(off_energy, 0.0) / (max(total_energy, 0.0) + 1e-12)))

    # direct logits-energy defect on actual data
    logits_total = Hc @ Wc.T
    logits_off = Hc @ W_off.T
    span_defect_logits = float(
        np.linalg.norm(logits_off, ord="fro") / (np.linalg.norm(logits_total, ord="fro") + 1e-12)
    )

    return {
        "mean_cos_alignment": mean_cos,
        "nc3_defect": nc3_defect,
        "span_defect": span_defect_cov,      # main metric used downstream
        "span_defect_cov": span_defect_cov,
        "span_defect_raw": span_defect_raw,
        "span_defect_logits": span_defect_logits,
    }

def _transdef_from_pair(
    centered_prev: np.ndarray,
    centered_cur: np.ndarray,
    eps: float = 1e-12,
):
    M_prev = np.asarray(centered_prev, dtype=np.float64).T
    M_cur = np.asarray(centered_cur, dtype=np.float64).T
    # Stage transitions in ResNet can change width; skip incompatible pairs.
    if M_prev.shape != M_cur.shape:
        return float("nan"), float("nan")

    K = M_prev.shape[1]
    if K <= 1:
        return float("nan"), float("nan")

    U = centered_basis(K)  # K x (K-1), orthonormal basis of 1^perp
    Z_prev = M_prev @ U
    Z_cur = M_cur @ U

    if np.linalg.norm(Z_prev) <= eps or np.linalg.norm(Z_cur) <= eps:
        return 1.0, 0.0

    try:
        _, svals, Vt = np.linalg.svd(Z_prev, full_matrices=False)
    except Exception:
        return float("nan"), float("nan")
    if svals.size == 0 or svals[0] <= eps:
        return 1.0, 0.0

    rank_tol = float(getattr(CFG, "rank_tol", 1e-3))
    r = int(np.sum(svals >= rank_tol * svals[0]))
    r = max(1, min(r, Vt.shape[0]))

    R = Vt.T  # (K-1) x m
    R_r = R[:, :r]  # (K-1) x r

    C_prev = Z_prev @ R_r  # d x r
    C_cur = Z_cur @ R_r    # d x r

    A_r = np.linalg.pinv(C_prev) @ C_cur  # r x r
    S_r = 0.5 * (A_r + A_r.T)

    gamma_r = float(np.trace(S_r) / max(r, 1))
    I_r = np.eye(r, dtype=np.float64)
    transdef_l = float(
        np.linalg.norm(S_r - gamma_r * I_r, ord="fro")
        / (np.linalg.norm(S_r, ord="fro") + eps)
    )
    return transdef_l, gamma_r


def compute_depthwise_transdef(
    centered_means_by_block,
    eps: float = 1e-12,
    L_total: int = None,
):
    L_obs = int(len(centered_means_by_block))
    L = int(L_total) if L_total is not None else L_obs
    if L_obs < 2:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "late_mean": float("nan"),
            "late_max": float("nan"),
            "late_values": [],
            "late_gammas": [],
            "late_pair_indices": [],
            "n_late": 0,
            "L": L,
            "L_observed": int(L_obs),
        }

    n_late = int(math.ceil(0.3 * L))
    late_step_count = min(int(n_late), max(L_obs - 1, 0))
    late_target_indices = list(range(max(L_obs - late_step_count, 0), L_obs))

    late_values = []
    late_gammas = []
    late_pair_indices = []

    for tgt_idx in late_target_indices:
        if tgt_idx <= 0:
            continue
        v, gamma = _transdef_from_pair(
            centered_means_by_block[tgt_idx - 1],
            centered_means_by_block[tgt_idx],
            eps=eps,
        )
        late_values.append(float(v))
        late_gammas.append(float(gamma))
        late_pair_indices.append((int(tgt_idx), int(tgt_idx + 1)))

    valid_vals = [v for v in late_values if np.isfinite(v)]
    late_median = float(np.median(valid_vals)) if len(valid_vals) > 0 else float("nan")
    late_mean = float(np.mean(valid_vals)) if len(valid_vals) > 0 else float("nan")
    late_max = float(np.max(valid_vals)) if len(valid_vals) > 0 else float("nan")

    return {
        "mean": late_median,
        "median": late_median,
        "late_mean": late_mean,
        "late_max": late_max,
        "late_values": late_values,
        "late_gammas": late_gammas,
        "late_pair_indices": late_pair_indices,
        "n_late": int(n_late),
        "L": int(L),
        "L_observed": int(L_obs),
    }


@torch.no_grad()
def collect_residual_block_centered_means(model, loader, num_classes: int, device=None):
    if device is None:
        device = DEVICE
    model.eval()
    class_counts = np.zeros((num_classes,), dtype=np.int64)
    block_sums = None
    for xb, yb, _ in loader:
        xb = xb.to(device)
        y_np = yb.detach().cpu().numpy()
        _, _, block_feats = model(
            xb, return_feature_dict=True, return_block_features=True
        )
        block_feats_np = [
            bf.detach().cpu().numpy().astype(np.float64, copy=False)
            for bf in block_feats
        ]
        if block_sums is None:
            block_sums = [
                np.zeros((num_classes, bf.shape[1]), dtype=np.float64)
                for bf in block_feats_np
            ]
        for cls in np.unique(y_np):
            cls_int = int(cls)
            cls_mask = y_np == cls_int
            cls_count = int(np.sum(cls_mask))
            if cls_count <= 0:
                continue
            class_counts[cls_int] += cls_count
            for block_idx, bf in enumerate(block_feats_np):
                block_sums[block_idx][cls_int] += bf[cls_mask].sum(axis=0)
    centered_means_by_block = []
    if block_sums is not None:
        for sums in block_sums:
            means = np.zeros_like(sums)
            valid = class_counts > 0
            means[valid] = sums[valid] / class_counts[valid, None]
            centered_means_by_block.append(means - means.mean(axis=0, keepdims=True))
    return {
        "centered_means_by_block": centered_means_by_block,
        "class_counts": class_counts,
        "block_names": list(getattr(model, "residual_block_names", [])),
    }


@torch.no_grad()
def collect_outputs(model, loader):
    model.eval()

    logits_list = []
    probs_list = []
    labels_list = []
    eta_true_list = []
    feats_by_layer = {name: [] for name in model.layer_names}

    for xb, yb, etab in loader:
        xb = xb.to(DEVICE)
        logits, feat_dict = model(xb, return_feature_dict=True)
        probs = torch.softmax(logits, dim=1)

        logits_list.append(logits.cpu())
        probs_list.append(probs.cpu())
        labels_list.append(yb.cpu())
        eta_true_list.append(etab.cpu())

        for name in model.layer_names:
            feats_by_layer[name].append(feat_dict[name].cpu())

    logits = torch.cat(logits_list, dim=0).numpy()
    probs = torch.cat(probs_list, dim=0).numpy()
    labels = torch.cat(labels_list, dim=0).numpy()
    eta_true = torch.cat(eta_true_list, dim=0).numpy()
    feats = {name: torch.cat(feats_by_layer[name], dim=0).numpy() for name in model.layer_names}

    return {
        "logits": logits,
        "probs": probs,
        "labels": labels,
        "eta_true": eta_true,
        "features": feats,
    }

@torch.no_grad()
def compute_readout_stationarity(model, loader, objective_name: str, weight_decay: float):
    """Gradient wrt empirical one-hot CE + wd (hard CE training objective)."""
    model.eval()
    W = model.classifier.weight.detach()
    b = model.classifier.bias.detach() if model.classifier.bias is not None else None

    gradW = torch.zeros_like(W)
    gradb = torch.zeros_like(b) if b is not None else None
    total = 0

    for xb, yb, etab in loader:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        etab = etab.to(DEVICE)

        penult = model.backbone(xb)
        logits = model.classifier(penult)
        probs = torch.softmax(logits, dim=1)

        if objective_name != "hard_ce":
            raise ValueError(f"Unsupported objective for stationarity: {objective_name}")
        target = F.one_hot(yb, num_classes=logits.shape[1]).float()

        delta = (probs - target)
        gradW = gradW + delta.T @ penult
        if gradb is not None:
            gradb = gradb + delta.sum(dim=0)
        total += yb.numel()

    gradW = gradW / max(total, 1) + weight_decay * W
    stat = torch.linalg.norm(gradW).item() / (torch.linalg.norm(W).item() + 1e-12)

    bias_stat = 0.0
    if gradb is not None:
        gradb = gradb / max(total, 1)
        bias_stat = torch.linalg.norm(gradb).item() / (torch.linalg.norm(b).item() + 1e-12)

    return {
        "readout_stationarity": float(stat),
        "bias_stationarity": float(bias_stat),
    }

def evaluate_epoch_metrics(
    model,
    objective_name: str,
    train_eval_loader,
    val_loader,
    test_loader,
    true_bstar,
):
    train_out = collect_outputs(model, train_eval_loader)
    val_out = collect_outputs(model, val_loader)
    test_out = collect_outputs(model, test_loader)

    K = model.classifier.out_features

    train_acc = accuracy_from_logits(train_out["logits"], train_out["labels"])
    val_acc = accuracy_from_logits(val_out["logits"], val_out["labels"])
    test_acc = accuracy_from_logits(test_out["logits"], test_out["labels"])

    train_nll = logits_to_nll(train_out["logits"], train_out["labels"])
    val_nll = logits_to_nll(val_out["logits"], val_out["labels"])
    test_nll = logits_to_nll(test_out["logits"], test_out["labels"])

    tr_cal = calibration_error_vs_eta(train_out["probs"], train_out["eta_true"])
    va_cal = calibration_error_vs_eta(val_out["probs"], val_out["eta_true"])
    te_cal = calibration_error_vs_eta(test_out["probs"], test_out["eta_true"])
    cal_err = float(tr_cal["l1sum"])
    val_cal_err = float(va_cal["l1sum"])
    test_cal_err = float(te_cal["l1sum"])

    eta_ce_train = posterior_cross_entropy_exact(train_out["probs"], train_out["eta_true"])
    eta_ce_test = posterior_cross_entropy_exact(test_out["probs"], test_out["eta_true"])
    eta_kl_train = posterior_kl_exact(train_out["probs"], train_out["eta_true"])
    eta_kl_test = posterior_kl_exact(test_out["probs"], test_out["eta_true"])

    layers = {}
    for layer_name in model.layer_names:
        metrics = compute_geometry_metrics(train_out["features"][layer_name], train_out["labels"], K)
        fit = fit_best_rho(metrics["G"], true_bstar, CFG.rho_max, CFG.rho_grid_points)
        metrics["bayes_rho"] = fit["rho"]
        metrics["bayes_defect"] = fit["dist"]
        metrics["bayes_target_G"] = fit["Gproj"]
        metrics["bayes_target_eigvals"] = fit["Gproj_eigvals"]
        metrics["bayes_target_effective_rank"] = fit["Gproj_effective_rank"]
        layers[layer_name] = metrics

    W = model.classifier.weight.detach().cpu().numpy()
    penult_readout = compute_nc3_and_span_defect(
        penult_features=train_out["features"]["penult"],
        penult_centered_means=layers["penult"]["centered_class_means"],
        classifier_weight=W,
    )

    block_means = collect_residual_block_centered_means(
        model=model,
        loader=train_eval_loader,
        num_classes=K,
        device=DEVICE,
    )
    transdef = compute_depthwise_transdef(
        block_means["centered_means_by_block"],
        L_total=getattr(model, "transdef_depth_L", None),
    )

    stationarity = compute_readout_stationarity(
        model=model,
        loader=train_eval_loader,
        objective_name=objective_name,
        weight_decay=CFG.weight_decay,
    )

    temperature = fit_temperature_on_validation(val_out["logits"], val_out["labels"])
    split_to_out = {"train": train_out, "val": val_out, "test": test_out}
    bhat_source = split_to_out[CFG.bhat_split]
    probs_noncal = bhat_source["probs"]
    probs_cal = probs_from_logits_with_temperature(bhat_source["logits"], temperature)
    empirical_Bhat_noncal = compute_empirical_bhat_metrics(probs_noncal, layers["penult"]["G"])
    empirical_Bhat_calibrated = compute_empirical_bhat_metrics(probs_cal, layers["penult"]["G"])

    train_probs_cal = probs_from_logits_with_temperature(train_out["logits"], temperature)
    val_probs_cal = probs_from_logits_with_temperature(val_out["logits"], temperature)
    test_probs_cal = probs_from_logits_with_temperature(test_out["logits"], temperature)
    tr_cal_T = calibration_error_vs_eta(train_probs_cal, train_out["eta_true"])
    va_cal_T = calibration_error_vs_eta(val_probs_cal, val_out["eta_true"])
    te_cal_T = calibration_error_vs_eta(test_probs_cal, test_out["eta_true"])
    cal_err_calibrated = float(tr_cal_T["l1sum"])
    val_cal_err_calibrated = float(va_cal_T["l1sum"])
    test_cal_err_calibrated = float(te_cal_T["l1sum"])

    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_nll": train_nll,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "cal_err": cal_err,
        "val_cal_err": val_cal_err,
        "test_cal_err": test_cal_err,
        "cal_err_calibrated": cal_err_calibrated,
        "val_cal_err_calibrated": val_cal_err_calibrated,
        "test_cal_err_calibrated": test_cal_err_calibrated,
        "cal_l2_train": float(tr_cal["l2"]),
        "cal_l2_train_calibrated": float(tr_cal_T["l2"]),
        "cal_maxabs_train": float(tr_cal["maxabs"]),
        "cal_maxabs_train_calibrated": float(tr_cal_T["maxabs"]),
        "cal_mse_train": float(tr_cal["mse_mean"]),
        "cal_mse_train_calibrated": float(tr_cal_T["mse_mean"]),
        "cal_kl_eta_p_train": float(tr_cal["kl_eta_p"]),
        "cal_kl_eta_p_train_calibrated": float(tr_cal_T["kl_eta_p"]),
        "cal_l2_val": float(va_cal["l2"]),
        "cal_l2_val_calibrated": float(va_cal_T["l2"]),
        "cal_l2_test": float(te_cal["l2"]),
        "cal_l2_test_calibrated": float(te_cal_T["l2"]),
        "eta_ce_train": eta_ce_train,
        "eta_ce_test": eta_ce_test,
        "eta_kl_train": eta_kl_train,
        "eta_kl_test": eta_kl_test,
        "temperature": float(temperature),
        "bhat_split": CFG.bhat_split,
        "bhat_source_nll_noncal": logits_to_nll(bhat_source["logits"], bhat_source["labels"]),
        "bhat_source_nll_calibrated": logits_to_nll(
            bhat_source["logits"] / max(float(temperature), 1e-6), bhat_source["labels"]
        ),
        "layers": layers,
        "penult_readout": penult_readout,
        "transdef": transdef,
        "stationarity": stationarity,
        "empirical_Bhat_noncal": empirical_Bhat_noncal,
        "empirical_Bhat_calibrated": empirical_Bhat_calibrated,
    }


# ============================================================
# Serialization
# ============================================================

def to_serializable(obj):
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_serializable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float16, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int8, np.int16, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def compact_epoch_metrics(ep: dict) -> dict:
    trans_val = ep["transdef"]["mean"]
    if not np.isfinite(trans_val):
        trans_val = float("nan")
    return {
        "epoch": int(ep["epoch"]),
        "train_acc": float(ep["train_acc"]),
        "val_acc": float(ep["val_acc"]),
        "test_acc": float(ep["test_acc"]),
        "train_nll": float(ep["train_nll"]),
        "val_nll": float(ep["val_nll"]),
        "test_nll": float(ep["test_nll"]),
        "cal_err": float(ep["cal_err"]),
        "val_cal_err": float(ep["val_cal_err"]),
        "test_cal_err": float(ep["test_cal_err"]),
        "cal_l2_train": float(ep.get("cal_l2_train", np.nan)),
        "cal_maxabs_train": float(ep.get("cal_maxabs_train", np.nan)),
        "cal_mse_train": float(ep.get("cal_mse_train", np.nan)),
        "cal_kl_eta_p_train": float(ep.get("cal_kl_eta_p_train", np.nan)),
        "cal_l2_val": float(ep.get("cal_l2_val", np.nan)),
        "cal_l2_test": float(ep.get("cal_l2_test", np.nan)),
        "eta_ce_train": float(ep["eta_ce_train"]),
        "eta_ce_test": float(ep["eta_ce_test"]),
        "eta_kl_train": float(ep["eta_kl_train"]),
        "eta_kl_test": float(ep["eta_kl_test"]),
        "temperature": float(ep["temperature"]),
        "bhat_split": str(ep.get("bhat_split", CFG.bhat_split)),
        "bhat_mode": str(ep.get("bhat_mode", "noncalibrated")),
        "bhat_source_nll": float(ep.get("bhat_source_nll", np.nan)),
        "train_loss_running": float(ep.get("train_loss_running", np.nan)),
        "train_acc_running": float(ep.get("train_acc_running", np.nan)),
        "penult_wc_raw": float(ep["layers"]["penult"]["wc_raw"]),
        "penult_s_b": float(ep["layers"]["penult"]["s_b"]),
        "penult_wc_ratio": float(ep["layers"]["penult"]["wc_ratio"]),
        "penult_wc_relative": float(ep["layers"]["penult"]["wc_relative"]),
        "penult_wc_t": float(ep["layers"]["penult"]["wc_t"]),
        "penult_nc1_proxy": float(ep["layers"]["penult"]["nc1_proxy"]),
        "penult_etf_defect": float(ep["layers"]["penult"]["etf_defect"]),
        "penult_effective_rank": float(ep["layers"]["penult"]["effective_rank"]),
        "penult_top5_mass": float(ep["layers"]["penult"]["top5_mass"]),
        "penult_spectral_entropy": float(ep["layers"]["penult"]["spectral_entropy"]),
        "penult_bayes_defect": float(ep["layers"]["penult"].get("bayes_defect", np.nan)),
        "penult_bayes_rho": float(ep["layers"]["penult"].get("bayes_rho", np.nan)),
        "span_defect": float(ep["penult_readout"]["span_defect"]),
        "span_defect_raw": float(ep["penult_readout"]["span_defect_raw"]),
        "span_defect_logits": float(ep["penult_readout"]["span_defect_logits"]),
        "nc3_defect": float(ep["penult_readout"]["nc3_defect"]),
        "transdef_mean": float(trans_val),
        "transdef_late_mean": float(ep["transdef"].get("late_mean", np.nan)),
        "transdef_late_max": float(ep["transdef"].get("late_max", np.nan)),
        "readout_stationarity": float(ep["stationarity"]["readout_stationarity"]),
        "bias_stationarity": float(ep["stationarity"]["bias_stationarity"]),
        "empirical_bhat_bayes_defect": float(ep["empirical_Bhat"]["bayes_defect"]),
        "empirical_bhat_rho": float(ep["empirical_Bhat"]["rho"]),
        "empirical_bhat_effective_rank": float(ep["empirical_Bhat"]["Bhat_effective_rank"]),
        "empirical_bhat_top5_mass": float(ep["empirical_Bhat"]["Bhat_top5_mass"]),
        "empirical_bhat_spectral_entropy": float(ep["empirical_Bhat"]["Bhat_spectral_entropy"]),
        "empirical_bhat_etf_defect": float(ep["empirical_Bhat"]["Bhat_etf_defect"]),
        "oracle_bayes_defect": float(ep.get("oracle_bayes_defect", np.nan)),
        "empirical_bayes_defect": float(ep.get("empirical_bayes_defect", np.nan)),
        "Bhat_fro_error": float(ep.get("Bhat_fro_error", np.nan)),
        "proj_target_error": float(ep.get("proj_target_error", np.nan)),
        "oracle_empirical_gap": float(ep.get("oracle_empirical_gap", np.nan)),
        "rho_star": float(ep.get("rho_star", np.nan)),
        "rho_hat": float(ep.get("rho_hat", np.nan)),
    }


def compact_history(history):
    return [compact_epoch_metrics(ep) for ep in history]


# ============================================================
# Plotting
# ============================================================

def plot_curves(history, title_prefix: str, outdir: Path):
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(2, 5, figsize=(24, 9))
    axes = axes.ravel()

    plots = [
        ("train acc", [h["train_acc"] for h in history], None),
        ("test acc", [h["test_acc"] for h in history], None),
        ("train nll", [h["train_nll"] for h in history], None),
        ("CalErr", [h["cal_err"] for h in history], CFG.calerr_thresh),
        ("eta KL(train)", [h["eta_kl_train"] for h in history], None),
        ("penult WC_raw", [h["layers"]["penult"]["wc_raw"] for h in history], None),
        ("SpanDef(func)", [h["penult_readout"]["span_defect"] for h in history], CFG.span_thresh),
        ("SpanDef(raw)", [h["penult_readout"]["span_defect_raw"] for h in history], None),
        ("TransDef", [
            h["transdef"]["mean"] if np.isfinite(h["transdef"]["mean"]) else np.nan
            for h in history
        ], CFG.trans_thresh),
        ("Readout stat", [h["stationarity"]["readout_stationarity"] for h in history], CFG.stat_thresh),
    ]

    for ax, (title, vals, thresh) in zip(axes, plots):
        ax.plot(epochs, vals, marker="o", linewidth=2)
        if thresh is not None:
            ax.axhline(thresh, linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)

    plt.suptitle(title_prefix)
    plt.tight_layout()
    p = outdir / f"{title_prefix}_curves_main.png"
    plt.savefig(p, dpi=CFG.plot_dpi, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(epochs, [h["layers"]["penult"]["etf_defect"] for h in history], marker="o", label="ETFDef")
    axes[0].plot(epochs, [h["layers"]["penult"]["bayes_defect"] for h in history], marker="x", linestyle="--", label="BayesDef")
    axes[0].set_title("penult geometry defects")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [h["layers"]["penult"]["effective_rank"] for h in history], marker="o")
    axes[1].set_title("penult effective rank")
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, [h["layers"]["penult"]["bayes_rho"] for h in history], marker="o")
    axes[2].set_title("fitted rho")
    axes[2].grid(alpha=0.3)

    axes[3].plot(epochs, [h["penult_readout"]["span_defect_logits"] for h in history], marker="o")
    axes[3].set_title("SpanDef(logits)")
    axes[3].grid(alpha=0.3)

    for ax in axes:
        ax.set_xlabel("epoch")

    plt.suptitle(title_prefix)
    plt.tight_layout()
    p = outdir / f"{title_prefix}_curves_geometry.png"
    plt.savefig(p, dpi=CFG.plot_dpi, bbox_inches="tight")
    plt.close(fig)

def plot_final_heatmaps(history, title_prefix: str, true_bstar: np.ndarray, outdir: Path):
    final = history[-1]
    G = final["layers"]["penult"]["G"]
    rho = final["layers"]["penult"]["bayes_rho"]
    Gproj = final["layers"]["penult"]["bayes_target_G"]
    GETF = etf_target_gram(G.shape[0])
    Bnorm = true_bstar / (np.trace(true_bstar) + 1e-12)
    BhatN = final["empirical_Bhat"]["Bhat_trace_norm"]

    mats = [G, Gproj, GETF, Bnorm, BhatN]
    titles = [
        "Observed G",
        f"Proj_GK(rho B*)\n(rho={rho:.2f})",
        "ETF target",
        "B* / tr(B*)",
        f"Bhat / tr(Bhat) ({final['bhat_mode']})",
    ]

    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    for ax, M, t in zip(axes, mats, titles):
        im = ax.imshow(M, cmap="viridis")
        ax.set_title(t)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle(f"{title_prefix}: penult geometry heatmaps")
    plt.tight_layout()
    p = outdir / f"{title_prefix}_heatmaps.png"
    plt.savefig(p, dpi=CFG.plot_dpi, bbox_inches="tight")
    plt.close(fig)

def plot_spectra(history, title_prefix: str, true_bstar: np.ndarray, outdir: Path):
    final = history[-1]
    G_eigs = final["layers"]["penult"]["gram_eigvals"]
    T_eigs = final["layers"]["penult"]["bayes_target_eigvals"]
    B_eigs = spectrum_desc(true_bstar / (np.trace(true_bstar) + 1e-12))
    Bhat_eigs = final["empirical_Bhat"]["Bhat_eigvals"]

    x = np.arange(1, len(G_eigs) + 1)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, G_eigs, marker="o", label="eig(G)")
    ax.plot(x, T_eigs, marker="x", linestyle="--", label="eig(Proj_GK(rho B*))")
    ax.plot(x, B_eigs, marker="s", linestyle=":", label="eig(B* / tr)")
    ax.plot(x, Bhat_eigs, marker="^", linestyle="-.", label=f"eig(Bhat / tr) ({final['bhat_mode']})")
    ax.set_title(f"{title_prefix}: penult spectra")
    ax.set_xlabel("index")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    p = outdir / f"{title_prefix}_spectra.png"
    plt.savefig(p, dpi=CFG.plot_dpi, bbox_inches="tight")
    plt.close(fig)


def plot_error_terms_epochwise(history, title_prefix: str, outdir: Path):
    """Save each defect/error term as its own epoch curve."""
    epochs = [h["epoch"] for h in history]
    term_specs = [
        ("wc_raw", [h["layers"]["penult"]["wc_raw"] for h in history], "WC_raw: mean ||h-mu_y||^2", f"{title_prefix}_error_term_wc_raw_vs_epoch.png"),
        ("s_b", [h["layers"]["penult"]["s_b"] for h in history], "S_B: between-class trace", f"{title_prefix}_error_term_s_b_vs_epoch.png"),
        ("wc_ratio", [h["layers"]["penult"]["wc_ratio"] for h in history], "WC_ratio = WC_raw / S_B", f"{title_prefix}_error_term_wc_ratio_vs_epoch.png"),
        ("span_defect", [h["penult_readout"]["span_defect"] for h in history], "SpanDefSigma proxy", f"{title_prefix}_error_term_span_defect_vs_epoch.png"),
        ("transdef", [h["transdef"]["mean"] for h in history], "TransDef", f"{title_prefix}_error_term_transdef_vs_epoch.png"),
        ("readout_stationarity", [h["stationarity"]["readout_stationarity"] for h in history], "Readout stationarity defect", f"{title_prefix}_error_term_stationarity_vs_epoch.png"),
        ("proj_gap_oracle", [h.get("oracle_bayes_defect", np.nan) for h in history], "||Proj(rho B*)-G_t||_F", f"{title_prefix}_proj_gap_oracle_bayesdef_vs_epoch.png"),
        ("proj_gap_empirical", [h.get("empirical_bayes_defect", np.nan) for h in history], "||Proj(rho Bhat)-G_t||_F", f"{title_prefix}_proj_gap_empirical_bayesdef_vs_epoch.png"),
        ("etf_defect", [h["layers"]["penult"]["etf_defect"] for h in history], "||G_t-GETF||_F", f"{title_prefix}_proj_gap_etfdef_vs_epoch.png"),
    ]
    for title, vals, ylab, fname in term_specs:
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.8))
        ax.plot(epochs, vals, marker="o", linewidth=2)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylab)
        ax.set_title(f"{title_prefix}: {title}")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(outdir / fname, dpi=CFG.plot_dpi, bbox_inches="tight")
        plt.close(fig)

# ============================================================
# Terminal stopping
# ============================================================

def terminal_condition_record(epoch_metrics):
    return {
        "wc_raw": float(epoch_metrics["layers"]["penult"]["wc_raw"]),
        "wc_relative": float(epoch_metrics["layers"]["penult"]["wc_relative"]),
        "wc_t": float(epoch_metrics["layers"]["penult"]["wc_t"]),
        "nc1_proxy": float(epoch_metrics["layers"]["penult"]["nc1_proxy"]),
        "cal_err": float(epoch_metrics["cal_err"]),
        "span_def": float(epoch_metrics["penult_readout"]["span_defect"]),
        "trans_def": float(epoch_metrics["transdef"]["mean"])
            if np.isfinite(epoch_metrics["transdef"]["mean"]) else np.inf,
        "stat_def": float(epoch_metrics["stationarity"]["readout_stationarity"]),
    }

def below_thresholds(r):
    # Match cifar100_mixclass terminal stop for hard-CE.
    return (
        r["span_def"] <= CFG.span_thresh and
        r["trans_def"] <= CFG.trans_thresh and
        r["stat_def"] <= CFG.stat_thresh
    )



def clone_epoch_metrics_with_bhat_mode(epoch_metrics, use_calibrated_bhat: bool):
    em = deepcopy(epoch_metrics)
    cal_pairs = [
        ("cal_err", "cal_err_calibrated"),
        ("val_cal_err", "val_cal_err_calibrated"),
        ("test_cal_err", "test_cal_err_calibrated"),
        ("cal_l2_train", "cal_l2_train_calibrated"),
        ("cal_maxabs_train", "cal_maxabs_train_calibrated"),
        ("cal_mse_train", "cal_mse_train_calibrated"),
        ("cal_kl_eta_p_train", "cal_kl_eta_p_train_calibrated"),
        ("cal_l2_val", "cal_l2_val_calibrated"),
        ("cal_l2_test", "cal_l2_test_calibrated"),
    ]
    if use_calibrated_bhat:
        em["bhat_mode"] = "calibrated"
        em["bhat_source_nll"] = float(em["bhat_source_nll_calibrated"])
        em["empirical_Bhat"] = em["empirical_Bhat_calibrated"]
        for k, kc in cal_pairs:
            em[k] = float(em.get(kc, em[k]))
    else:
        em["bhat_mode"] = "noncalibrated"
        em["bhat_source_nll"] = float(em["bhat_source_nll_noncal"])
        em["empirical_Bhat"] = em["empirical_Bhat_noncal"]
    return em


def attach_oracle_empirical_metrics(epoch_metrics, true_bstar: np.ndarray):
    em = deepcopy(epoch_metrics)
    G = em["layers"]["penult"]["G"]
    B_star_tn = trace_normalize_centered_matrix(true_bstar)
    oracle_proj = em["layers"]["penult"]["bayes_target_G"]
    oracle_rho = float(em["layers"]["penult"]["bayes_rho"])
    oracle_bayes_defect = float(np.linalg.norm(G - oracle_proj, ord="fro"))

    Bhat_tn = em["empirical_Bhat"]["Bhat_trace_norm"]
    empirical_proj = em["empirical_Bhat"]["proj_rho_Bhat"]
    rho_hat = float(em["empirical_Bhat"]["rho"])
    empirical_bayes_defect = float(np.linalg.norm(G - empirical_proj, ord="fro"))

    Bhat_fro_error = float(np.linalg.norm(Bhat_tn - B_star_tn, ord="fro"))
    proj_target_error = float(np.linalg.norm(empirical_proj - oracle_proj, ord="fro"))
    oracle_empirical_gap = float(empirical_bayes_defect - oracle_bayes_defect)

    em["oracle_bayes_defect"] = oracle_bayes_defect
    em["empirical_bayes_defect"] = empirical_bayes_defect
    em["Bhat_fro_error"] = Bhat_fro_error
    em["proj_target_error"] = proj_target_error
    em["oracle_empirical_gap"] = oracle_empirical_gap
    em["rho_star"] = oracle_rho
    em["rho_hat"] = rho_hat
    return em


def to_report_run(seed_result, report_setting: str):
    if report_setting == "hard_ce":
        use_cal = False
        base_obj = "hard_ce"
    elif report_setting == "hard_ce_calibrated_bhat":
        use_cal = True
        base_obj = "hard_ce"
    else:
        raise ValueError(report_setting)
    if seed_result["objective_name"] != base_obj:
        raise ValueError(
            f"Report setting {report_setting} expects objective {base_obj}, got {seed_result['objective_name']}"
        )
    history = [
        attach_oracle_empirical_metrics(
            clone_epoch_metrics_with_bhat_mode(ep, use_cal),
            seed_result["true_bstar"],
        )
        for ep in seed_result["history"]
    ]
    return {
        "task_name": seed_result["task_name"],
        "task_family": seed_result["task_family"],
        "seed": seed_result["seed"],
        "objective_name": seed_result["objective_name"],
        "report_setting": report_setting,
        "true_bstar": seed_result["true_bstar"],
        "history": history,
        "final_metrics": history[-1],
        "final_epoch": int(history[-1]["epoch"]),
    }


def build_summary_row(task: SyntheticGaussianTask, report_run: dict):
    final_ep = report_run["final_metrics"]
    bstar_geom = true_bstar_geometry_metrics(
        np.asarray(report_run["true_bstar"], dtype=np.float64)
    )

    proj_eigs = np.asarray(final_ep["layers"]["penult"]["bayes_target_eigvals"], dtype=np.float64)
    proj_mat = np.asarray(final_ep["layers"]["penult"]["bayes_target_G"], dtype=np.float64)
    etf_mat = etf_target_gram(int(task.K))

    return {
        "task_name": task.name,
        "family": task.family,
        "run_seed": int(report_run["seed"]),
        "objective_name": report_run["objective_name"],
        "report_setting": report_run["report_setting"],
        "setting": report_run["report_setting"],
        "K": int(task.K),
        "final_epoch": int(report_run["final_epoch"]),
        "bstar_effective_rank": bstar_geom["bstar_effective_rank"],
        "bstar_etf_defect": bstar_geom["bstar_etf_defect"],
        "bstar_top5_mass": bstar_geom["bstar_top5_mass"],
        "bstar_spectral_entropy": bstar_geom["bstar_spectral_entropy"],
        "proj_bstar_effective_rank": float(effective_rank_from_vals(proj_eigs)),
        "proj_bstar_etf_defect": float(np.linalg.norm(proj_mat - etf_mat, ord="fro")),
        "proj_bstar_top5_mass": float(topk_mass_from_vals(proj_eigs, k=5)),
        "proj_bstar_spectral_entropy": float(spectral_entropy_from_vals(proj_eigs, normalized=True)),
        "cal_err": float(final_ep["cal_err"]),
        "oracle_bayes_defect": float(final_ep.get("oracle_bayes_defect", np.nan)),
        "empirical_bayes_defect": float(final_ep.get("empirical_bayes_defect", np.nan)),
        "Bhat_fro_error": float(final_ep.get("Bhat_fro_error", np.nan)),
        "proj_target_error": float(final_ep.get("proj_target_error", np.nan)),
        "oracle_empirical_gap": float(final_ep.get("oracle_empirical_gap", np.nan)),
        "penult_effective_rank": float(final_ep["layers"]["penult"]["effective_rank"]),
        "penult_etf_defect": float(final_ep["layers"]["penult"]["etf_defect"]),
        "final_train_acc": final_ep["train_acc"],
        "final_val_acc": final_ep["val_acc"],
        "final_test_acc": final_ep["test_acc"],
        "final_train_nll": final_ep["train_nll"],
        "final_val_nll": final_ep["val_nll"],
        "final_test_nll": final_ep["test_nll"],
        "final_cal_err_train": final_ep["cal_err"],
        "final_cal_err_test": final_ep["test_cal_err"],
        "final_cal_l2_train": float(final_ep.get("cal_l2_train", np.nan)),
        "final_cal_maxabs_train": float(final_ep.get("cal_maxabs_train", np.nan)),
        "final_cal_mse_train": float(final_ep.get("cal_mse_train", np.nan)),
        "final_cal_kl_eta_p_train": float(final_ep.get("cal_kl_eta_p_train", np.nan)),
        "final_cal_l2_val": float(final_ep.get("cal_l2_val", np.nan)),
        "final_cal_l2_test": float(final_ep.get("cal_l2_test", np.nan)),
        "final_eta_kl_train": final_ep["eta_kl_train"],
        "final_penult_wc_raw": final_ep["layers"]["penult"]["wc_raw"],
        "final_penult_s_b": final_ep["layers"]["penult"]["s_b"],
        "final_penult_wc_ratio": final_ep["layers"]["penult"]["wc_ratio"],
        "final_penult_wc_relative": final_ep["layers"]["penult"]["wc_relative"],
        "final_penult_wc_t": final_ep["layers"]["penult"]["wc_t"],
        "final_penult_nc1_proxy": final_ep["layers"]["penult"]["nc1_proxy"],
        "final_penult_etf_defect": final_ep["layers"]["penult"]["etf_defect"],
        "final_penult_effective_rank": final_ep["layers"]["penult"]["effective_rank"],
        "final_penult_top5_mass": final_ep["layers"]["penult"]["top5_mass"],
        "final_penult_spectral_entropy": final_ep["layers"]["penult"]["spectral_entropy"],
        "final_span_defect": final_ep["penult_readout"]["span_defect"],
        "final_trans_defect": final_ep["transdef"]["mean"],
        "final_readout_stationarity": final_ep["stationarity"]["readout_stationarity"],
        "bhat_split": final_ep["bhat_split"],
        "bhat_mode": final_ep["bhat_mode"],
        "temperature": final_ep["temperature"],
        "bhat_source_nll": final_ep["bhat_source_nll"],
        "final_penult_empirical_bayes_defect": final_ep["empirical_Bhat"]["bayes_defect"],
        "final_penult_fitted_rho": final_ep["empirical_Bhat"]["rho"],
        "final_empirical_Bhat_effective_rank": final_ep["empirical_Bhat"]["Bhat_effective_rank"],
        "final_empirical_Bhat_top5_mass": final_ep["empirical_Bhat"]["Bhat_top5_mass"],
        "final_empirical_Bhat_spectral_entropy": final_ep["empirical_Bhat"]["Bhat_spectral_entropy"],
        "final_empirical_Bhat_etf_defect": final_ep["empirical_Bhat"]["Bhat_etf_defect"],
    }


# ============================================================
# Training
# ============================================================

def train_one_seed(task: SyntheticGaussianTask, objective_name: str, seed: int, outdir: Path):
    set_seed(seed)

    Xtr, ytr, etatr = task.sample(CFG.train_per_class, seed + 100)
    Xva, yva, etava = task.sample(CFG.val_per_class, seed + 150)
    Xte, yte, etate = task.sample(CFG.test_per_class, seed + 200)
    true_bstar = task.estimate_true_bstar(CFG.bstar_mc_per_class, seed + 300)

    train_ds = SyntheticImageDataset(Xtr, ytr, etatr)
    val_ds = SyntheticImageDataset(Xva, yva, etava)
    test_ds = SyntheticImageDataset(Xte, yte, etate)

    train_loader = make_loader(train_ds, shuffle=True, seed=seed + 400)
    train_eval_loader = make_loader(train_ds, shuffle=False, seed=seed + 500)
    val_loader = make_loader(val_ds, shuffle=False, seed=seed + 550)
    test_loader = make_loader(test_ds, shuffle=False, seed=seed + 600)

    model = ResNet18Feature(num_classes=task.K, image_size=task.image_size).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.lr,
        weight_decay=CFG.weight_decay,
    )
    hard_criterion = nn.CrossEntropyLoss()

    amp_enabled = bool(CFG.use_amp and DEVICE == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history = []
    terminal_window = deque(maxlen=CFG.terminal_patience)

    pbar = tqdm(range(1, CFG.max_epochs + 1), desc=f"{task.name} | {objective_name} | seed {seed}", leave=True)
    for epoch in pbar:
        model.train()
        running_loss_sum = 0.0
        running_correct = 0
        running_total = 0

        for xb, yb, etab in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            etab = etab.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if amp_enabled:
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    logits = model(xb)
                    if objective_name == "hard_ce":
                        loss = hard_criterion(logits, yb)
                    else:
                        raise ValueError(objective_name)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                if objective_name == "hard_ce":
                    loss = hard_criterion(logits, yb)
                else:
                    raise ValueError(objective_name)
                loss.backward()
                optimizer.step()

            bs = yb.size(0)
            running_loss_sum += float(loss.detach().item()) * bs
            preds = logits.detach().argmax(dim=1)
            running_correct += int((preds == yb).sum().item())
            running_total += int(bs)

        epoch_metrics = evaluate_epoch_metrics(
            model=model,
            objective_name=objective_name,
            train_eval_loader=train_eval_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            true_bstar=true_bstar,
        )
        epoch_metrics["epoch"] = epoch
        epoch_metrics["train_loss_running"] = running_loss_sum / max(running_total, 1)
        epoch_metrics["train_acc_running"] = running_correct / max(running_total, 1)

        history.append(epoch_metrics)

        term = terminal_condition_record(epoch_metrics)
        terminal_window.append(term)

        pbar.set_postfix({
            "tr_acc": f"{epoch_metrics['train_acc']:.3f}",
            "va_acc": f"{epoch_metrics['val_acc']:.3f}",
            "te_acc": f"{epoch_metrics['test_acc']:.3f}",
            "cal": f"{term['cal_err']:.3f}",
            "etaKL": f"{epoch_metrics['eta_kl_train']:.3f}",
            "span": f"{term['span_def']:.3f}",
            "bdef": f"{epoch_metrics['empirical_Bhat_noncal']['bayes_defect']:.3f}",
        })

        if CFG.stop_mode == "terminal":
            if epoch >= CFG.min_epochs_before_stop:
                if all(below_thresholds(w) for w in terminal_window):
                    print(f"[Early stop: terminal] {task.name} | {objective_name} | seed={seed} | epoch={epoch}")
                    break
        elif CFG.stop_mode == "fixed_epoch":
            pass
        elif CFG.stop_mode == "train_err":
            if epoch >= CFG.min_epochs_before_stop:
                train_err = 1.0 - float(epoch_metrics["train_acc"])
                if train_err <= float(CFG.stop_train_err_threshold):
                    print(
                        f"[Early stop: train_err <= {CFG.stop_train_err_threshold}] {task.name} | {objective_name} | seed={seed} | epoch={epoch}"
                    )
                    break
        elif CFG.stop_mode == "val_acc":
            if epoch >= CFG.min_epochs_before_stop:
                val_acc = float(epoch_metrics["val_acc"])
                if val_acc >= float(CFG.stop_val_acc_threshold):
                    print(
                        f"[Early stop: val_acc >= {CFG.stop_val_acc_threshold}] {task.name} | {objective_name} | seed={seed} | epoch={epoch}"
                    )
                    break
        else:
            raise ValueError(f"Unsupported stop_mode: {CFG.stop_mode}")

    terminal_rho = fit_terminal_window_rho(
        history=history,
        Bstar=true_bstar,
        window_size=CFG.terminal_window_for_rho,
        rho_max=CFG.rho_max,
        rho_grid_points=CFG.rho_grid_points,
    )

    return {
        "task_name": task.name,
        "task_family": task.family,
        "objective_name": objective_name,
        "seed": seed,
        "config": asdict(CFG),
        "task_meta": task.meta,
        "true_bstar": true_bstar,
        "terminal_window_rho_fit": terminal_rho,
        "history": history,
    }


# ============================================================
# Summary helpers
# ============================================================

def final_epoch_metric(seed_runs, getter):
    vals = []
    for run in seed_runs:
        vals.append(getter(run["history"][-1]))
    vals = np.array(vals, dtype=np.float64)
    return float(vals.mean()), float(vals.std())

def summarize_task_seed_runs(task: SyntheticGaussianTask, objective_name: str, seed_runs):
    def g(key):
        return lambda ep: ep[key]
    def gp(key):
        return lambda ep: ep["layers"]["penult"][key]
    def gr(key):
        return lambda ep: ep["penult_readout"][key]
    def gt(key):
        return lambda ep: ep["transdef"][key]
    def gs(key):
        return lambda ep: ep["stationarity"][key]

    summary = {
        "task_name": task.name,
        "family": task.family,
        "objective_name": objective_name,
        "K": task.K,
        "train_acc_mean": final_epoch_metric(seed_runs, g("train_acc"))[0],
        "test_acc_mean": final_epoch_metric(seed_runs, g("test_acc"))[0],
        "cal_err_mean": final_epoch_metric(seed_runs, g("cal_err"))[0],
        "eta_ce_train_mean": final_epoch_metric(seed_runs, g("eta_ce_train"))[0],
        "eta_kl_train_mean": final_epoch_metric(seed_runs, g("eta_kl_train"))[0],
        "penult_wc_raw_mean": final_epoch_metric(seed_runs, gp("wc_raw"))[0],
        "penult_s_b_mean": final_epoch_metric(seed_runs, gp("s_b"))[0],
        "penult_wc_ratio_mean": final_epoch_metric(seed_runs, gp("wc_ratio"))[0],
        "penult_wc_relative_mean": final_epoch_metric(seed_runs, gp("wc_relative"))[0],
        "penult_wc_t_mean": final_epoch_metric(seed_runs, gp("wc_t"))[0],
        "penult_nc1_proxy_mean": final_epoch_metric(seed_runs, gp("nc1_proxy"))[0],
        "penult_etf_defect_mean": final_epoch_metric(seed_runs, gp("etf_defect"))[0],
        "penult_bayes_defect_mean": final_epoch_metric(seed_runs, gp("bayes_defect"))[0],
        "penult_effective_rank_mean": final_epoch_metric(seed_runs, gp("effective_rank"))[0],
        "span_defect_mean": final_epoch_metric(seed_runs, gr("span_defect"))[0],
        "span_defect_raw_mean": final_epoch_metric(seed_runs, gr("span_defect_raw"))[0],
        "span_defect_logits_mean": final_epoch_metric(seed_runs, gr("span_defect_logits"))[0],
        "nc3_defect_mean": final_epoch_metric(seed_runs, gr("nc3_defect"))[0],
        "trans_defect_mean": final_epoch_metric(seed_runs, gt("mean"))[0],
        "readout_stationarity_mean": final_epoch_metric(seed_runs, gs("readout_stationarity"))[0],
        "bayes_rho_mean": final_epoch_metric(seed_runs, gp("bayes_rho"))[0],
        "terminal_window_rho_mean": float(np.mean([r["terminal_window_rho_fit"]["rho"] for r in seed_runs])),
    }
    return summary


def _scatter_with_fit(
    x_vals,
    y_vals,
    title: str,
    x_label: str,
    y_label: str,
    out_path: Path,
):
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.8))
    if x.size > 0:
        ax.scatter(x, y, s=38, alpha=0.85)
        if x.size >= 2 and np.std(x) > 1e-12:
            coef = np.polyfit(x, y, deg=1)
            xs = np.linspace(float(x.min()), float(x.max()), 100)
            ys = coef[0] * xs + coef[1]
            ax.plot(xs, ys, linestyle="--", linewidth=1.5)
        corr = float(np.corrcoef(x, y)[0, 1]) if x.size >= 2 else float("nan")
        ax.set_title(f"{title}\nN={x.size}, corr={corr:.3f}")
    else:
        ax.set_title(f"{title}\nN=0")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=CFG.plot_dpi, bbox_inches="tight")
    plt.close(fig)


def plot_cross_run_scatter(summary_df: pd.DataFrame, outdir: Path):
    """Produce both single scatters and 2x2 grids for B* and Proj(rho B*)."""
    sdf = summary_df[summary_df["report_setting"] == "hard_ce"].copy()
    if len(sdf) == 0:
        sdf = summary_df.copy()

    def _plot_grid(scatter_specs, panel_title: str, out_name: str):
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        for ax, (title, x_vals, y_vals, x_label, y_label) in zip(axes.ravel(), scatter_specs):
            x = np.asarray(x_vals, dtype=np.float64)
            y = np.asarray(y_vals, dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            x = x[mask]
            y = y[mask]
            if x.size > 0:
                ax.scatter(x, y, s=32, alpha=0.85)
                if x.size >= 2 and np.std(x) > 1e-12:
                    coef = np.polyfit(x, y, deg=1)
                    xs = np.linspace(float(x.min()), float(x.max()), 100)
                    ax.plot(xs, coef[0] * xs + coef[1], linestyle="--", linewidth=1.2)
                corr = float(np.corrcoef(x, y)[0, 1]) if x.size >= 2 else float("nan")
                ax.set_title(f"{title}\nN={x.size}, corr={corr:.3f}")
            else:
                ax.set_title(f"{title}\nN=0")
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(alpha=0.3)
        plt.suptitle(panel_title)
        plt.tight_layout()
        plt.savefig(outdir / out_name, dpi=CFG.plot_dpi, bbox_inches="tight")
        plt.close(fig)

    bstar_specs = [
        (
            "B* eff. rank vs G_T eff. rank",
            sdf["bstar_effective_rank"].values,
            sdf["final_penult_effective_rank"].values,
            "B* effective rank",
            "G_T effective rank (penult)",
            "cross_run_scatter_bstar_vs_gt_rank.png",
        ),
        (
            "B* ETF defect vs G_T ETF defect",
            sdf["bstar_etf_defect"].values,
            sdf["final_penult_etf_defect"].values,
            "B* ETF defect",
            "G_T ETF defect (penult)",
            "cross_run_scatter_bstar_vs_gt_etfdef.png",
        ),
        (
            "B* top-5 mass vs G_T top-5 mass",
            sdf["bstar_top5_mass"].values,
            sdf["final_penult_top5_mass"].values,
            "B* top-5 mass",
            "G_T top-5 mass (penult)",
            "cross_run_scatter_bstar_vs_gt_top5_mass.png",
        ),
        (
            "B* spectral entropy vs G_T spectral entropy",
            sdf["bstar_spectral_entropy"].values,
            sdf["final_penult_spectral_entropy"].values,
            "B* spectral entropy",
            "G_T spectral entropy (penult)",
            "cross_run_scatter_bstar_vs_gt_entropy.png",
        ),
    ]

    proj_bstar_specs = [
        (
            "Proj(rho B*) eff. rank vs G_T eff. rank",
            sdf["proj_bstar_effective_rank"].values,
            sdf["final_penult_effective_rank"].values,
            "Proj(rho B*) effective rank",
            "G_T effective rank (penult)",
            "cross_run_scatter_proj_bstar_vs_gt_rank.png",
        ),
        (
            "Proj(rho B*) ETF defect vs G_T ETF defect",
            sdf["proj_bstar_etf_defect"].values,
            sdf["final_penult_etf_defect"].values,
            "Proj(rho B*) ETF defect",
            "G_T ETF defect (penult)",
            "cross_run_scatter_proj_bstar_vs_gt_etfdef.png",
        ),
        (
            "Proj(rho B*) top-5 mass vs G_T top-5 mass",
            sdf["proj_bstar_top5_mass"].values,
            sdf["final_penult_top5_mass"].values,
            "Proj(rho B*) top-5 mass",
            "G_T top-5 mass (penult)",
            "cross_run_scatter_proj_bstar_vs_gt_top5_mass.png",
        ),
        (
            "Proj(rho B*) spectral entropy vs G_T spectral entropy",
            sdf["proj_bstar_spectral_entropy"].values,
            sdf["final_penult_spectral_entropy"].values,
            "Proj(rho B*) spectral entropy",
            "G_T spectral entropy (penult)",
            "cross_run_scatter_proj_bstar_vs_gt_entropy.png",
        ),
    ]

    for title, x, y, xlab, ylab, fname in bstar_specs:
        _scatter_with_fit(x, y, title=title, x_label=xlab, y_label=ylab, out_path=outdir / fname)
    for title, x, y, xlab, ylab, fname in proj_bstar_specs:
        _scatter_with_fit(x, y, title=title, x_label=xlab, y_label=ylab, out_path=outdir / fname)

    _plot_grid(
        [(t, x, y, xl, yl) for (t, x, y, xl, yl, _) in bstar_specs],
        panel_title="Cross-run geometry scatter: B* vs G_T",
        out_name="cross_run_scatter_bstar_vs_gt_panel_2x2.png",
    )
    _plot_grid(
        [(t, x, y, xl, yl) for (t, x, y, xl, yl, _) in proj_bstar_specs],
        panel_title="Cross-run geometry scatter: Proj(rho B*) vs G_T",
        out_name="cross_run_scatter_proj_bstar_vs_gt_panel_2x2.png",
    )




def build_paired_differences(summary_df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["task_name", "run_seed"]
    keep = [
        "cal_err",
        "final_cal_l2_train",
        "final_cal_maxabs_train",
        "final_cal_mse_train",
        "final_cal_kl_eta_p_train",
        "empirical_bayes_defect",
        "Bhat_fro_error",
        "oracle_bayes_defect",
        "proj_target_error",
        "oracle_empirical_gap",
    ]
    piv = summary_df[key_cols + ["setting"] + keep].pivot_table(
        index=key_cols, columns="setting", values=keep, aggfunc="mean"
    )

    def get_col(metric, setting):
        if (metric, setting) in piv.columns:
            return piv[(metric, setting)].to_numpy()
        return np.full(len(piv), np.nan, dtype=float)

    out = piv.index.to_frame(index=False)
    out["delta_cal_hardcal_vs_hard"] = get_col("cal_err", "hard_ce") - get_col(
        "cal_err", "hard_ce_calibrated_bhat"
    )
    out["delta_cal_l2_hardcal_vs_hard"] = get_col("final_cal_l2_train", "hard_ce") - get_col(
        "final_cal_l2_train", "hard_ce_calibrated_bhat"
    )
    out["delta_cal_maxabs_hardcal_vs_hard"] = get_col("final_cal_maxabs_train", "hard_ce") - get_col(
        "final_cal_maxabs_train", "hard_ce_calibrated_bhat"
    )
    out["delta_cal_mse_hardcal_vs_hard"] = get_col("final_cal_mse_train", "hard_ce") - get_col(
        "final_cal_mse_train", "hard_ce_calibrated_bhat"
    )
    out["delta_cal_kl_hardcal_vs_hard"] = get_col("final_cal_kl_eta_p_train", "hard_ce") - get_col(
        "final_cal_kl_eta_p_train", "hard_ce_calibrated_bhat"
    )
    out["delta_empirical_bayes_hardcal_vs_hard"] = get_col("empirical_bayes_defect", "hard_ce") - get_col(
        "empirical_bayes_defect", "hard_ce_calibrated_bhat"
    )
    out["delta_bhat_error_hardcal_vs_hard"] = get_col("Bhat_fro_error", "hard_ce") - get_col(
        "Bhat_fro_error", "hard_ce_calibrated_bhat"
    )
    return out


def plot_setting_distributions(summary_df: pd.DataFrame, outdir: Path):
    metrics = [
        "cal_err",
        "final_cal_l2_train",
        "final_cal_maxabs_train",
        "final_cal_mse_train",
        "final_cal_kl_eta_p_train",
        "empirical_bayes_defect",
        "oracle_bayes_defect",
        "Bhat_fro_error",
        "proj_target_error",
    ]
    settings = ["hard_ce", "hard_ce_calibrated_bhat"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.6))
    if len(metrics) == 1:
        axes = [axes]
    for ax, m in zip(axes, metrics):
        vals = [summary_df.loc[summary_df["setting"] == st, m].dropna().values for st in settings]
        ax.boxplot(vals, tick_labels=settings, showfliers=True)
        ax.set_title(m)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(outdir / "setting_boxplots_main_metrics.png", dpi=CFG.plot_dpi, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_pure_vs_temp_boxplots(summary_df: pd.DataFrame, outdir: Path):
    """Boxplots: pure CE vs temperature scaling, several calibration distances to eta(x)."""
    settings = ["hard_ce", "hard_ce_calibrated_bhat"]
    metric_specs = [
        ("cal_err", "L1 sum train E|p-eta|"),
        ("final_cal_l2_train", "Mean L2 ||p-eta|| train"),
        ("final_cal_maxabs_train", "Mean max |p-eta| train"),
        ("final_cal_mse_train", "Mean MSE(p, eta) train"),
        ("final_cal_kl_eta_p_train", "KL(eta || p) train"),
    ]
    n = len(metric_specs)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 4.8))
    if n == 1:
        axes = [axes]
    for ax, (col, title) in zip(axes, metric_specs):
        vals = [
            summary_df.loc[summary_df["setting"] == st, col].dropna().values
            for st in settings
        ]
        ax.boxplot(vals, tick_labels=settings, showfliers=True)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(alpha=0.3, axis="y")
    plt.suptitle("Calibration vs true eta(x): pure CE vs temperature calibration")
    plt.tight_layout()
    plt.savefig(
        outdir / "calibration_pure_vs_temp_boxplots.png",
        dpi=CFG.plot_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_paired_lines(summary_df: pd.DataFrame, outdir: Path):
    keys = ["task_name", "run_seed"]
    keep = [
        "cal_err",
        "final_cal_l2_train",
        "final_cal_maxabs_train",
        "final_cal_mse_train",
        "final_cal_kl_eta_p_train",
        "empirical_bayes_defect",
        "Bhat_fro_error",
    ]
    piv = summary_df[keys + ["setting"] + keep].pivot_table(
        index=keys, columns="setting", values=keep, aggfunc="mean"
    )

    comparisons = [
        ("hard_ce_calibrated_bhat", "hard_vs_hardcal"),
    ]
    for comp_setting, suffix in comparisons:
        fig, axes = plt.subplots(1, len(keep), figsize=(5.0 * len(keep), 4.8))
        if len(keep) == 1:
            axes = [axes]
        for ax, m in zip(axes, keep):
            if (m, "hard_ce") not in piv.columns or (m, comp_setting) not in piv.columns:
                ax.set_title(f"{m} (missing)")
                continue
            a = piv[(m, "hard_ce")]
            b = piv[(m, comp_setting)]
            mask = np.isfinite(a.values) & np.isfinite(b.values)
            a = a.values[mask]
            b = b.values[mask]
            for i in range(len(a)):
                ax.plot([0, 1], [a[i], b[i]], color="gray", alpha=0.35, linewidth=0.8)
            ax.scatter(np.zeros_like(a), a, s=12, alpha=0.8, label="hard_ce")
            ax.scatter(np.ones_like(b), b, s=12, alpha=0.8, label=comp_setting)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["hard_ce", comp_setting], rotation=15)
            ax.set_title(m)
            ax.grid(alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(outdir / f"paired_lines_{suffix}.png", dpi=CFG.plot_dpi, bbox_inches="tight")
        plt.close(fig)


def plot_paired_delta_scatters(paired_df: pd.DataFrame, outdir: Path):
    specs = [
        (
            "delta_cal_hardcal_vs_hard",
            "delta_empirical_bayes_hardcal_vs_hard",
            "delta_cal_vs_delta_emp_bayes_hardcal",
            "Delta calibration (L1): hard_ce - hard_ce_calibrated_bhat",
            "Delta geometry gap: hard_ce - hard_ce_calibrated_bhat",
            "Calibration improvement vs geometry improvement",
        ),
        (
            "delta_cal_l2_hardcal_vs_hard",
            "delta_empirical_bayes_hardcal_vs_hard",
            "delta_cal_l2_vs_delta_emp_bayes_hardcal",
            "Delta calibration (L2): hard_ce - hard_ce_calibrated_bhat",
            "Delta geometry gap: hard_ce - hard_ce_calibrated_bhat",
            "Calibration L2 improvement vs geometry improvement",
        ),
        (
            "delta_bhat_error_hardcal_vs_hard",
            "delta_empirical_bayes_hardcal_vs_hard",
            "delta_bhaterr_vs_delta_emp_bayes_hardcal",
            "Delta ||Bhat - B*||_F: hard_ce - hard_ce_calibrated_bhat",
            "Delta geometry gap: hard_ce - hard_ce_calibrated_bhat",
            "Posterior-kernel error reduction vs geometry improvement",
        ),
        (
            "delta_cal_kl_hardcal_vs_hard",
            "delta_empirical_bayes_hardcal_vs_hard",
            "delta_cal_kl_vs_delta_emp_bayes_hardcal",
            "Delta KL(eta||p): hard_ce - hard_ce_calibrated_bhat",
            "Delta geometry gap: hard_ce - hard_ce_calibrated_bhat",
            "Calibration KL improvement vs geometry improvement",
        ),
    ]
    for xcol, ycol, stem, xlab, ylab, title in specs:
        _scatter_with_fit(
            paired_df[xcol].values,
            paired_df[ycol].values,
            title=title,
            x_label=xlab,
            y_label=ylab,
            out_path=outdir / f"{stem}.png",
        )


def write_text_summary(summary_df: pd.DataFrame, paired_df: pd.DataFrame, outdir: Path):
    def corr(a, b):
        x = np.asarray(a, dtype=np.float64)
        y = np.asarray(b, dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 2:
            return float("nan")
        return float(np.corrcoef(x[mask], y[mask])[0, 1])

    hardcal_improve_cal = float(np.nanmean(paired_df["delta_cal_hardcal_vs_hard"].values))
    hardcal_improve_l2 = float(np.nanmean(paired_df["delta_cal_l2_hardcal_vs_hard"].values))
    hardcal_improve_kl = float(np.nanmean(paired_df["delta_cal_kl_hardcal_vs_hard"].values))
    hardcal_improve_emp = float(np.nanmean(paired_df["delta_empirical_bayes_hardcal_vs_hard"].values))

    corr_hardcal_cal_emp = corr(
        paired_df["delta_cal_hardcal_vs_hard"].values,
        paired_df["delta_empirical_bayes_hardcal_vs_hard"].values,
    )
    corr_hardcal_bhat_emp = corr(
        paired_df["delta_bhat_error_hardcal_vs_hard"].values,
        paired_df["delta_empirical_bayes_hardcal_vs_hard"].values,
    )

    lines = [
        "Synthetic summary: pure CE vs temperature calibration (vs true eta)",
        f"Mean delta cal_err (hard_ce - hard_ce_calibrated_bhat), + => temp helps: {hardcal_improve_cal:.6f}",
        f"Mean delta cal L2 train (hard - hardcal), + => temp helps: {hardcal_improve_l2:.6f}",
        f"Mean delta KL(eta||p) train (hard - hardcal), + => temp helps: {hardcal_improve_kl:.6f}",
        f"Mean delta empirical Bayes defect (hard - hardcal), + => temp helps: {hardcal_improve_emp:.6f}",
        f"corr(delta_cal_hardcal_vs_hard, delta_empirical_bayes_hardcal_vs_hard): {corr_hardcal_cal_emp:.6f}",
        f"corr(delta_bhat_error_hardcal_vs_hard, delta_empirical_bayes_hardcal_vs_hard): {corr_hardcal_bhat_emp:.6f}",
    ]
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(outdir / "setting_comparison_summary.txt", "w") as f:
        f.write(txt + "\n")



def plot_aggregate_error_term_curves(base_outdir: Path, summary_df: pd.DataFrame):
    """Aggregate mean±std curves for each defect term across synthetic task-runs."""
    metric_specs = [
        ("wc_raw", lambda h: float(h["penult_wc_raw"]), "WC_raw: mean ||h-mu_y||^2", "aggregate_error_wc_raw_vs_epoch.png"),
        ("s_b", lambda h: float(h["penult_s_b"]), "S_B: between-class trace", "aggregate_error_s_b_vs_epoch.png"),
        ("wc_ratio", lambda h: float(h["penult_wc_ratio"]), "WC_ratio = WC_raw / S_B", "aggregate_error_wc_ratio_vs_epoch.png"),
        ("span_defect", lambda h: float(h["span_defect"]), "SpanDefSigma proxy", "aggregate_error_span_defect_vs_epoch.png"),
        ("transdef", lambda h: float(h["transdef_mean"]), "TransDef", "aggregate_error_transdef_vs_epoch.png"),
        ("readout_stationarity", lambda h: float(h["readout_stationarity"]), "Readout stationarity defect", "aggregate_error_stationarity_vs_epoch.png"),
        ("proj_gap_oracle", lambda h: float(h["oracle_bayes_defect"]), "||Proj(rho B*)-G_t||_F", "aggregate_proj_gap_oracle_bayesdef_vs_epoch.png"),
        ("proj_gap_empirical", lambda h: float(h["empirical_bayes_defect"]), "||Proj(rho Bhat)-G_t||_F", "aggregate_proj_gap_empirical_bayesdef_vs_epoch.png"),
        ("etf_defect", lambda h: float(h["penult_etf_defect"]), "||G_t-GETF||_F", "aggregate_proj_gap_etfdef_vs_epoch.png"),
    ]

    payload = {"num_runs_used": 0, "metrics": {}}

    for metric_name, getter, y_label, fig_name in metric_specs:
        series_by_run = []
        for _, row in summary_df.iterrows():
            task_name = row.get("task_name")
            setting = row.get("setting")
            seed = int(row.get("run_seed"))
            if not isinstance(task_name, str) or not isinstance(setting, str):
                continue
            hist_path = base_outdir / task_name / setting / f"seed_{seed:03d}" / "hard_ce_history.json"
            if not hist_path.is_file():
                continue
            with open(hist_path, "r") as f:
                hist = json.load(f)
            ep_to_v = {}
            for h in hist:
                try:
                    ep_to_v[int(h["epoch"])] = float(getter(h))
                except Exception:
                    continue
            if ep_to_v:
                series_by_run.append(ep_to_v)

        if not series_by_run:
            continue

        payload["num_runs_used"] = max(int(payload["num_runs_used"]), int(len(series_by_run)))
        max_epoch = max(max(d) for d in series_by_run)
        epochs = list(range(1, max_epoch + 1))
        means, stds = [], []
        for e in epochs:
            vals = [d[e] for d in series_by_run if e in d]
            if not vals:
                means.append(float("nan"))
                stds.append(float("nan"))
            else:
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals)))

        means_arr = np.asarray(means, dtype=np.float64)
        stds_arr = np.asarray(stds, dtype=np.float64)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(epochs, means_arr, marker="o", linewidth=2, label="mean across task-runs")
        ax.fill_between(epochs, means_arr - stds_arr, means_arr + stds_arr, alpha=0.25, label="±1 std")
        ax.set_xlabel("epoch")
        ax.set_ylabel(y_label)
        ax.set_title(f"Aggregate {metric_name} vs epoch")
        ax.grid(alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(base_outdir / fig_name, dpi=CFG.plot_dpi, bbox_inches="tight")
        plt.close(fig)

        payload["metrics"][metric_name] = {
            "epochs": epochs,
            "mean": [float(x) for x in means_arr],
            "std": [float(x) for x in stds_arr],
            "num_runs_used": int(len(series_by_run)),
        }

    with open(base_outdir / "aggregate_error_terms_by_epoch.json", "w") as f:
        json.dump(payload, f, indent=2)


def organize_root_outputs(base_outdir: Path) -> dict:
    """Keep task-level folders untouched; group only root-level files by function."""
    explicit_group = {
        "config.json": "configs",
        "all_results.json": "stats",
        "cross_run_stats.json": "stats",
        "aggregate_error_terms_by_epoch.json": "stats",
        "setting_comparison_summary.txt": "reports",
    }
    moved = {}
    for p in sorted(base_outdir.iterdir()):
        if not p.is_file():
            continue
        name = p.name
        suffix = p.suffix.lower()
        group = explicit_group.get(name)
        if group is None:
            if suffix in {".png", ".pdf", ".jpg", ".jpeg", ".svg"}:
                stem = p.stem
                if (
                    stem.startswith("cross_run_scatter_bstar_vs_gt")
                    or stem.startswith("cross_run_scatter_proj_bstar_vs_gt")
                ):
                    group = "plots/geometry"
                elif stem.startswith("aggregate_error_") or stem.startswith("aggregate_proj_gap_"):
                    group = "plots/aggregate"
                elif stem.startswith("calibration_") or stem.startswith("setting_boxplots"):
                    group = "plots/calibration"
                elif stem.startswith("paired_lines") or stem.startswith("delta_") or stem.startswith("delta"):
                    group = "plots/delta"
                elif stem.startswith("hard_ce"):
                    group = "plots/per_run"
                else:
                    group = "plots/overview"
            elif suffix == ".csv":
                group = "tables"
            elif suffix == ".json":
                group = "stats"
            elif suffix in {".txt", ".md"}:
                group = "reports"
            else:
                group = "artifacts"
        dst_dir = base_outdir / group
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / name
        if dst.exists():
            dst.unlink()
        p.replace(dst)
        moved[name] = dst
    return moved

# ============================================================
# Main
# ============================================================

def main(cli_args=None):
    global CFG
    CFG = parse_args(CFG, cli_args=cli_args)

    base_outdir = Path(CFG.outdir)
    base_outdir.mkdir(parents=True, exist_ok=True)

    with open(base_outdir / "config.json", "w") as f:
        json.dump(asdict(CFG), f, indent=2)

    print("dataset: synthetic")
    print("num_tasks:", CFG.num_tasks)
    print("num_classes:", CFG.num_classes)
    print("train_objectives:", CFG.train_objectives)
    print("report_settings:", CFG.report_settings)
    print("bhat_split:", CFG.bhat_split)
    print("stop_mode:", CFG.stop_mode)
    print("stop_train_err_threshold:", CFG.stop_train_err_threshold)
    print("stop_val_acc_threshold:", CFG.stop_val_acc_threshold)

    summary_rows = []
    all_results = {}

    def _normalize_target_task_names(v):
        if v is None:
            return None
        if isinstance(v, str):
            vv = v.strip()
            if not vv:
                return None
            return {vv}
        out = []
        for x in v:
            sx = str(x).strip()
            if sx:
                out.append(sx)
        return set(out) if out else None

    target_task_set = _normalize_target_task_names(CFG.target_task_names)
    task_items = list(TASKS.items())
    if target_task_set is not None:
        missing = sorted([t for t in target_task_set if t not in TASKS])
        if missing:
            raise ValueError(f"Unknown target task names: {missing}")
        task_items = [(k, v) for (k, v) in task_items if k in target_task_set]

    print(
        "target_task_names:",
        None if target_task_set is None else sorted(target_task_set),
    )

    task_bar = tqdm(task_items, total=len(task_items), desc="tasks", leave=True)
    for task_name, task in task_bar:
        task_bar.set_postfix_str(task_name)
        task_outdir = base_outdir / task_name
        task_outdir.mkdir(parents=True, exist_ok=True)
        all_results[task_name] = {}

        trained_by_objective = {}
        for objective_name in CFG.train_objectives:
            objective_outdir = task_outdir / objective_name
            objective_outdir.mkdir(parents=True, exist_ok=True)
            trained_by_objective[objective_name] = []
            for seed in CFG.seeds:
                run = train_one_seed(
                    task,
                    objective_name=objective_name,
                    seed=seed,
                    outdir=objective_outdir,
                )
                trained_by_objective[objective_name].append(run)

        for report_setting in CFG.report_settings:
            setting_outdir = task_outdir / report_setting
            setting_outdir.mkdir(parents=True, exist_ok=True)
            all_results[task_name][report_setting] = []

            source_runs = trained_by_objective["hard_ce"]
            for run in source_runs:
                report_run = to_report_run(run, report_setting)
                seed = int(report_run["seed"])
                seed_outdir = setting_outdir / f"seed_{seed:03d}"
                seed_outdir.mkdir(parents=True, exist_ok=True)

                title_prefix = f"{task_name}_{report_setting}_seed{seed}"
                plot_curves(
                    report_run["history"], title_prefix=title_prefix, outdir=seed_outdir
                )
                plot_final_heatmaps(
                    history=report_run["history"],
                    title_prefix=title_prefix,
                    true_bstar=report_run["true_bstar"],
                    outdir=seed_outdir,
                )
                plot_spectra(
                    history=report_run["history"],
                    title_prefix=title_prefix,
                    true_bstar=report_run["true_bstar"],
                    outdir=seed_outdir,
                )
                plot_error_terms_epochwise(
                    history=report_run["history"],
                    title_prefix=title_prefix,
                    outdir=seed_outdir,
                )

                compact_hist = compact_history(report_run["history"])
                compact_final = compact_epoch_metrics(report_run["final_metrics"])
                with open(seed_outdir / "hard_ce_history.json", "w") as f:
                    json.dump(to_serializable(compact_hist), f, indent=2)
                with open(seed_outdir / "hard_ce_final_metrics.json", "w") as f:
                    json.dump(to_serializable(compact_final), f, indent=2)

                row = build_summary_row(task, report_run)
                summary_rows.append(row)
                all_results[task_name][report_setting].append(to_serializable(row))

    with open(base_outdir / "all_results.json", "w") as f:
        json.dump(to_serializable(all_results), f, indent=2)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = base_outdir / "summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    plot_cross_run_scatter(summary_df, base_outdir)
    plot_setting_distributions(summary_df, base_outdir)
    plot_calibration_pure_vs_temp_boxplots(summary_df, base_outdir)
    plot_paired_lines(summary_df, base_outdir)

    paired_df = build_paired_differences(summary_df)
    paired_csv_path = base_outdir / "paired_differences.csv"
    paired_df.to_csv(paired_csv_path, index=False)
    plot_paired_delta_scatters(paired_df, base_outdir)
    plot_aggregate_error_term_curves(base_outdir, summary_df)
    write_text_summary(summary_df, paired_df, base_outdir)

    numeric_cols = [
        "final_train_acc",
        "final_val_acc",
        "final_test_acc",
        "final_train_nll",
        "final_val_nll",
        "final_test_nll",
        "bstar_effective_rank",
        "bstar_etf_defect",
        "bstar_top5_mass",
        "bstar_spectral_entropy",
        "final_penult_effective_rank",
        "final_penult_top5_mass",
        "final_penult_spectral_entropy",
        "final_penult_etf_defect",
        "final_empirical_Bhat_effective_rank",
        "final_empirical_Bhat_top5_mass",
        "final_empirical_Bhat_spectral_entropy",
        "final_empirical_Bhat_etf_defect",
        "final_penult_empirical_bayes_defect",
        "final_penult_wc_raw",
        "final_penult_s_b",
        "final_penult_wc_ratio",
        "cal_err",
        "final_cal_l2_train",
        "final_cal_maxabs_train",
        "final_cal_mse_train",
        "final_cal_kl_eta_p_train",
        "oracle_bayes_defect",
        "empirical_bayes_defect",
        "Bhat_fro_error",
        "proj_target_error",
        "oracle_empirical_gap",
        "penult_effective_rank",
        "penult_etf_defect",
        "final_epoch",
    ]
    aggregate_stats = (
        summary_df[numeric_cols].agg(["mean", "std", "min", "max"]).to_dict()
        if len(summary_df) > 0
        else {}
    )
    cross_run_stats_path = base_outdir / "cross_run_stats.json"
    with open(cross_run_stats_path, "w") as f:
        json.dump(
            {"num_runs": int(len(summary_df)), "aggregate": to_serializable(aggregate_stats)},
            f,
            indent=2,
        )

    moved_paths = organize_root_outputs(base_outdir)
    summary_csv_path = moved_paths.get("summary.csv", summary_csv_path)
    paired_csv_path = moved_paths.get("paired_differences.csv", paired_csv_path)
    cross_run_stats_path = moved_paths.get("cross_run_stats.json", cross_run_stats_path)

    print("\n========== FINAL SUMMARY ==========")
    print(summary_df)

    zip_path = shutil.make_archive(str(base_outdir), "zip", root_dir=base_outdir)
    print(f"\nSaved outputs to: {base_outdir}")
    print(f"Summary CSV: {summary_csv_path}")
    print(f"Paired differences CSV: {paired_csv_path}")
    print(f"Cross-run stats JSON: {cross_run_stats_path}")
    print(f"Zipped results: {zip_path}")
    return zip_path


if __name__ == "__main__":
    main()




