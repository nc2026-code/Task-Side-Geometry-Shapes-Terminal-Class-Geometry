# Auto-generated from cifar100.ipynb
from __future__ import annotations


# ===== Cell 0 =====
# %%
from dataclasses import dataclass, asdict, field
from pathlib import Path
from collections import deque
import argparse
import datetime as _dt
import json
import math
import random
import shutil
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CIFAR100


# ============================================================
# Config
# ============================================================
@dataclass
class Config:
    # ------------------------------------------------------------
    # User-editable settings
    # ------------------------------------------------------------
    outdir: str = ""
    auto_download_zip_in_colab: bool = False
    seed: int = 0
    smoke_test: bool = False
    # selectable
    model_name: str = "resnet18"  # resnet18 | resnet34 | resnet50
    num_runs: int = 100
    superclass_sampling_seed: int = 2026
    classes_per_run: int = 10
    superclass_count_mix: dict[int, float] = field(
        default_factory=lambda: {
            2: 0.20,
            3: 0.10,
            4: 0.10,
            5: 0.10,
            6: 0.10,
            7: 0.10,
            8: 0.10,
            9: 0.10,
            10: 0.10,
        }
    )
    # optional single-run replay controls
    target_run_name: str | None = None
    target_run_seed: int | None = None
    target_superclasses: list[str] | None = None
    target_fine_classes: list[str] | None = None
    bhat_split: str = "test"  # train | val | test
    use_bhat_calibration: bool = True
    # data
    data_root: str = "./data"
    val_per_class: int = 50
    train_geom_per_class: int = 450
    # train
    batch_size: int = 128
    num_workers: int = 2
    use_amp: bool = True
    max_epochs: int = 100
    lr: float = 2e-3
    weight_decay: float = 2e-4
    # stop mode: terminal | fixed_epoch | train_err | val_acc
    stop_mode: str = "fixed_epoch"
    stop_train_err_threshold: float = 0.01
    stop_val_acc_threshold: float = 0.95
    # terminal stop (eta-free)
    min_epochs_before_stop: int = 25
    terminal_patience: int = 8
    # geometry / terminal thresholds
    rank_tol: float = 1e-3
    span_thresh: float = 0.12
    trans_thresh: float = 0.15
    stat_thresh: float = 0.010
    # empirical B-hat projection
    rho_grid_max: float = 10.0
    rho_grid_points: int = 401
    # plot
    plot_dpi: int = 180
    # ------------------------------------------------------------
    # Auto-resolved runtime fields (do not edit manually)
    # ------------------------------------------------------------
    image_size: int | None = None
    in_channels: int | None = None
    num_classes: int | None = None


CFG = Config()

RESULTS_ROOT = Path("./results")


def _default_run_name(model: str, dataset: str) -> str:
    date = _dt.date.today().strftime("%Y%m%d")
    # 요청 포맷: date_model_dataset_model
    return f"{date}_{model}_{dataset}_{model}"


def apply_dataset_runtime_config(cfg: Config, ds_pack: dict):
    cfg.image_size = int(ds_pack["image_size"])
    cfg.in_channels = int(ds_pack["in_channels"])
    cfg.num_classes = int(ds_pack["num_classes"])


# ============================================================
# Args
# ============================================================
def parse_args(cfg: Config, cli_args=None) -> Config:
    p = argparse.ArgumentParser(
        description="Pre-LN ResNet family on CIFAR100 mixed-superclass sweeps"
    )
    p.add_argument(
        "--model",
        dest="model_name",
        choices=["resnet18", "resnet34", "resnet50"],
        default=cfg.model_name,
    )
    p.add_argument("--num-runs", "--num-superclass-pairs", dest="num_runs", type=int, default=cfg.num_runs)
    p.add_argument(
        "--superclass-sampling-seed",
        "--superclass-pair-seed",
        dest="superclass_sampling_seed",
        type=int,
        default=cfg.superclass_sampling_seed,
    )
    p.add_argument("--classes-per-run", type=int, default=cfg.classes_per_run)
    p.add_argument(
        "--superclass-count-mix",
        type=str,
        default=None,
        help="Optional override. Format: 2:20,3:10,...,10:10 (percent or ratio).",
    )
    p.add_argument(
        "--bhat-split", choices=["train", "val", "test"], default=cfg.bhat_split
    )
    p.add_argument(
        "--use-bhat-calibration",
        dest="use_bhat_calibration",
        action="store_true",
        default=cfg.use_bhat_calibration,
    )
    p.add_argument(
        "--no-bhat-calibration",
        dest="use_bhat_calibration",
        action="store_false",
    )
    p.add_argument("--outdir", type=str, default=None)
    p.add_argument("--data-root", type=str, default=cfg.data_root)
    p.add_argument("--seed", type=int, default=cfg.seed)
    p.add_argument("--batch-size", type=int, default=cfg.batch_size)
    p.add_argument("--num-workers", type=int, default=cfg.num_workers)
    p.add_argument("--max-epochs", type=int, default=cfg.max_epochs)
    p.add_argument("--lr", type=float, default=cfg.lr)
    p.add_argument("--weight-decay", type=float, default=cfg.weight_decay)
    p.add_argument("--val-per-class", type=int, default=cfg.val_per_class)
    p.add_argument("--train-geom-per-class", type=int, default=cfg.train_geom_per_class)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    if cli_args is None:
        args, _ = p.parse_known_args()
    else:
        args = p.parse_args(cli_args)
    cfg.model_name = args.model_name
    cfg.num_runs = int(args.num_runs)
    cfg.superclass_sampling_seed = int(args.superclass_sampling_seed)
    cfg.classes_per_run = int(args.classes_per_run)
    if args.superclass_count_mix is not None:
        cfg.superclass_count_mix = _parse_superclass_count_mix(args.superclass_count_mix)
    else:
        cfg.superclass_count_mix = _parse_superclass_count_mix(cfg.superclass_count_mix)
    cfg.bhat_split = str(args.bhat_split).lower()
    cfg.use_bhat_calibration = bool(args.use_bhat_calibration)
    if args.outdir:
        cfg.outdir = str(Path(args.outdir))
    else:
        cfg.outdir = str(
            RESULTS_ROOT / _default_run_name(model=str(args.model_name).lower(), dataset="cifar100")
        )
    cfg.data_root = args.data_root
    cfg.seed = args.seed
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.max_epochs = args.max_epochs
    cfg.lr = args.lr
    cfg.weight_decay = args.weight_decay
    cfg.val_per_class = args.val_per_class
    cfg.train_geom_per_class = args.train_geom_per_class
    cfg.smoke_test = bool(args.smoke_test)
    if args.no_amp:
        cfg.use_amp = False
    if cfg.smoke_test:
        cfg.max_epochs = min(cfg.max_epochs, 3)
        cfg.min_epochs_before_stop = 2
        cfg.terminal_patience = 3
        cfg.train_geom_per_class = min(cfg.train_geom_per_class, 200)
        cfg.auto_download_zip_in_colab = False
    cfg.model_name = cfg.model_name.lower()
    if cfg.num_runs <= 0:
        raise ValueError("--num-runs must be >= 1")
    if cfg.classes_per_run <= 0:
        raise ValueError("--classes-per-run must be >= 1")
    if cfg.stop_mode not in {"terminal", "fixed_epoch", "train_err", "val_acc"}:
        raise ValueError("--stop-mode must be one of: terminal, fixed_epoch, train_err, val_acc")
    if cfg.classes_per_run != 10:
        raise ValueError("This notebook expects --classes-per-run=10 (fixed 10-way setup)")
    mix = _parse_superclass_count_mix(cfg.superclass_count_mix)
    if max(mix.keys()) > cfg.classes_per_run:
        raise ValueError(
            f"Superclass count in --superclass-count-mix cannot exceed classes_per_run={cfg.classes_per_run}"
        )
    return cfg




# ============================================================
# Seed / device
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
    if (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


# ============================================================
# Helpers
# ============================================================
def centered_projector(K: int) -> np.ndarray:
    I = np.eye(K, dtype=np.float64)
    return I - np.ones((K, K), dtype=np.float64) / K


def symmetric_part(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)

### 1-1, 1-2, 1-3
# def spectrum_desc(M: np.ndarray) -> np.ndarray:
#     vals = np.linalg.eigvalsh(symmetric_part(M))
#     vals = np.maximum(vals, 0.0)
#     vals = np.sort(vals)[::-1]
#     return vals

### 1-4 1차 방법
# def spectrum_desc(M: np.ndarray) -> np.ndarray:
#     A = np.asarray(symmetric_part(M), dtype=np.float64)

#     # NaN / Inf 방어
#     if not np.all(np.isfinite(A)):
#         A = np.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)

#     # 수치 오차로 인한 비대칭성 재보정
#     A = 0.5 * (A + A.T)

#     # 아주 작은 jitter 추가
#     eps = 1e-10
#     A = A + np.eye(A.shape[0], dtype=np.float64) * eps

#     try:
#         vals = np.linalg.eigvalsh(A)
#     except np.linalg.LinAlgError:
#         # fallback: SVD 기반 대체
#         try:
#             vals = np.linalg.svd(A, compute_uv=False)
#         except np.linalg.LinAlgError:
#             # 최후 fallback: zero spectrum
#             vals = np.zeros(A.shape[0], dtype=np.float64)

#     vals = np.maximum(vals, 0.0)
#     vals = np.sort(vals)[::-1]
#     return vals

### 1-4 3차 방법
def spectrum_desc(M: np.ndarray) -> np.ndarray:
    A = np.asarray(symmetric_part(M), dtype=np.float64)

    if not np.all(np.isfinite(A)):
        A = np.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)

    A = 0.5 * (A + A.T)

    eps = 1e-10
    A = A + np.eye(A.shape[0], dtype=np.float64) * eps

    try:
        vals = np.linalg.eigvalsh(A)
    except np.linalg.LinAlgError:
        try:
            vals = np.linalg.svd(A, compute_uv=False)
        except np.linalg.LinAlgError:
            vals = np.zeros(A.shape[0], dtype=np.float64)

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


def stable_rank_from_singulars(svals: np.ndarray) -> float:
    svals = np.asarray(svals, dtype=np.float64)
    if svals.size == 0 or svals[0] <= 1e-12:
        return 0.0
    return float((svals**2).sum() / (svals[0] ** 2 + 1e-12))


def hard_rank_from_singulars(svals: np.ndarray, rel_tol: float) -> int:
    svals = np.asarray(svals, dtype=np.float64)
    if svals.size == 0 or svals[0] <= 1e-12:
        return 0
    return int(np.sum(svals / (svals[0] + 1e-12) > rel_tol))

### 1-1, 1-2, 1-3
# def normalized_centered_gram(M_centered: np.ndarray) -> np.ndarray:
#     G = M_centered @ M_centered.T
#     tr = float(np.trace(G))
#     if tr <= 1e-12:
#         K = M_centered.shape[0]
#         return np.zeros((K, K), dtype=np.float64)
#     return G / tr

### 1-4 1차 방법
# def normalized_centered_gram(M_centered: np.ndarray) -> np.ndarray:
#     X = np.asarray(M_centered, dtype=np.float64)

#     # NaN / Inf 방어
#     if not np.all(np.isfinite(X)):
#         X = np.nan_to_num(X, nan=0.0, posinf=1e12, neginf=-1e12)

#     G = X @ X.T

#     # 수치 오차로 인한 비대칭성 보정
#     G = 0.5 * (G + G.T)

#     tr = float(np.trace(G))

#     # trace가 비정상적이거나 너무 작으면 zero Gram 반환
#     if (not np.isfinite(tr)) or tr <= 1e-12:
#         K = X.shape[0]
#         return np.zeros((K, K), dtype=np.float64)

#     G = G / tr

#     # 정규화 후에도 다시 대칭 보정
#     G = 0.5 * (G + G.T)

#     return G

### 1-4 2차 방법
def normalized_centered_gram(M_centered: np.ndarray) -> np.ndarray:
    X = np.asarray(M_centered, dtype=np.float64)

    if not np.all(np.isfinite(X)):
        X = np.nan_to_num(X, nan=0.0, posinf=1e12, neginf=-1e12)

    G = X @ X.T
    G = 0.5 * (G + G.T)

    tr = float(np.trace(G))
    if (not np.isfinite(tr)) or tr <= 1e-12:
        K = X.shape[0]
        return np.zeros((K, K), dtype=np.float64)

    G = G / tr
    G = 0.5 * (G + G.T)
    return G


def etf_target_gram(K: int) -> np.ndarray:
    return centered_projector(K) / max(K - 1, 1)


def one_hot(y: torch.Tensor, K: int) -> torch.Tensor:
    return F.one_hot(y, num_classes=K).float()


def accuracy_from_logits(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == labels))


def logits_to_nll(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = logits - logits.max(axis=1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True) + 1e-12)
    return float(-np.mean(log_probs[np.arange(len(labels)), labels]))


def probs_from_logits_with_temperature(
    logits: np.ndarray, temperature: float
) -> np.ndarray:
    T = max(float(temperature), 1e-6)
    scaled = logits / T
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    expv = np.exp(scaled)
    return expv / (expv.sum(axis=1, keepdims=True) + 1e-12)


def fit_temperature_on_validation(
    val_logits: np.ndarray, val_labels: np.ndarray
) -> float:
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


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(labels)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (
            (conf >= lo) & (conf < hi)
            if i < n_bins - 1
            else (conf >= lo) & (conf <= hi)
        )
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / N) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho = np.nonzero(u - (cssv - 1.0) / (np.arange(n) + 1) > 0)[0]
    if len(rho) == 0:
        theta = 0.0
    else:
        rho = rho[-1]
        theta = (cssv[rho] - 1.0) / float(rho + 1)
    w = np.maximum(v - theta, 0.0)
    return w


def centered_orthonormal_basis(K: int) -> np.ndarray:
    A = np.zeros((K, K - 1), dtype=np.float64)
    for i in range(K - 1):
        A[i, i] = 1.0
        A[-1, i] = -1.0
    Q, _ = np.linalg.qr(A)
    return Q[:, : K - 1]


def project_centered_spectrahedron(A: np.ndarray) -> np.ndarray:
    # A = symmetric_part(np.asarray(A, dtype=np.float64))

    ### 1-4 5차 방법
    A = np.asarray(A, dtype=np.float64)
    # NaN/Inf 및 폭주 방어 (rho * Bhat에서 드물게 발생)
    if not np.all(np.isfinite(A)):
        A = np.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)
    A = np.clip(A, -1e6, 1e6)
    A = symmetric_part(A)

    ###

    K = A.shape[0]
    Q = centered_orthonormal_basis(K)
    Ared = symmetric_part(Q.T @ A @ Q)

    ### 1-4 1, 2, 3, 4차 방법
    # vals, vecs = np.linalg.eigh(Ared)

    ### 1-4 5차 방법
    # 고유분해 수렴 실패 방어: jitter로 재시도, 최후 SVD fallback
    eps = 1e-10
    try:
        vals, vecs = np.linalg.eigh(Ared)
    except np.linalg.LinAlgError:
        try:
            vals, vecs = np.linalg.eigh(Ared + eps * np.eye(Ared.shape[0], dtype=np.float64))
        except np.linalg.LinAlgError:
            # SVD 기반 fallback (Ared가 대칭이면 singular values ~ |eigs|)
            try:
                U, s, _ = np.linalg.svd(Ared, full_matrices=False)
                vals = s
                vecs = U
            except np.linalg.LinAlgError:
                # 최후: zero projection
                return project_centered_spectrahedron(np.zeros_like(A))

    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    vals_proj = project_to_simplex(vals)
    Gred = vecs @ np.diag(vals_proj) @ vecs.T
    G = Q @ Gred @ Q.T
    G = symmetric_part(G)
    G = centered_projector(K) @ G @ centered_projector(K)
    tr = float(np.trace(G))
    if tr > 1e-12:
        G = G / tr
    return symmetric_part(G)


def trace_normalize_centered_matrix(A: np.ndarray) -> np.ndarray:
    A = symmetric_part(np.asarray(A, dtype=np.float64))
    A = centered_projector(A.shape[0]) @ A @ centered_projector(A.shape[0])
    tr = float(np.trace(A))
    if tr <= 1e-12:
        return np.zeros_like(A)
    return A / tr


def empirical_Bhat_from_probs(probs: np.ndarray) -> np.ndarray:
    P = np.asarray(probs, dtype=np.float64)
    mu = P.mean(axis=0, keepdims=True)
    C = (P - mu).T @ (P - mu) / max(P.shape[0], 1)
    C = symmetric_part(C)
    C = centered_projector(C.shape[0]) @ C @ centered_projector(C.shape[0])
    return symmetric_part(C)


def fit_rho_and_project(
    G: np.ndarray, Bhat: np.ndarray, rho_max: float, rho_points: int
):
    rhos = np.linspace(0.0, rho_max, rho_points, dtype=np.float64)
    best = None
    best_rho = 0.0
    best_proj = project_centered_spectrahedron(np.zeros_like(Bhat))
    for rho in rhos:
        ### 1-4 1, 2, 3, 4차 방법
        # P = project_centered_spectrahedron(rho * Bhat)
        try:
            P = project_centered_spectrahedron(rho * Bhat)
        except np.linalg.LinAlgError:
            continue
        d = float(np.linalg.norm(G - P, ord="fro"))
        if best is None or d < best:
            best = d
            best_rho = float(rho)
            best_proj = P
    return {
        "rho": best_rho,
        "proj": best_proj,
        "defect": float(best),
    }


# ============================================================
# Dataset
# ============================================================
CIFAR100_STATS = {"mean": (0.5071, 0.4867, 0.4408), "std": (0.2675, 0.2565, 0.2761)}
CIFAR100_SUPERCLASS_TO_FINE = {
    "aquatic_mammals": ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish": ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers": ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food_containers": ["bottle", "bowl", "can", "cup", "plate"],
    "fruit_and_vegetables": ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household_electrical_devices": [
        "clock",
        "keyboard",
        "lamp",
        "telephone",
        "television",
    ],
    "household_furniture": ["bed", "chair", "couch", "table", "wardrobe"],
    "insects": ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large_carnivores": ["bear", "leopard", "lion", "tiger", "wolf"],
    "large_manmade_outdoor_things": ["bridge", "castle", "house", "road", "skyscraper"],
    "large_natural_outdoor_scenes": ["cloud", "forest", "mountain", "plain", "sea"],
    "large_omnivores_and_herbivores": [
        "camel",
        "cattle",
        "chimpanzee",
        "elephant",
        "kangaroo",
    ],
    "medium_mammals": ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non_insect_invertebrates": ["crab", "lobster", "snail", "spider", "worm"],
    "people": ["baby", "boy", "girl", "man", "woman"],
    "reptiles": ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small_mammals": ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees": ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles1": ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles2": ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}


def _normalize_tensor_image(x: torch.Tensor, mean, std):
    mean_t = torch.tensor(mean, dtype=x.dtype).view(-1, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(-1, 1, 1)
    return (x - mean_t) / std_t


def _parse_superclasses(value):
    out = []
    if isinstance(value, str):
        raw = value.split(",")
    else:
        raw = list(value)
    for t in raw:
        name = str(t).strip().lower()
        if name:
            out.append(name)
    if not out:
        raise ValueError("No CIFAR100 superclasses provided.")
    return out


def _parse_superclass_count_mix(spec) -> dict[int, float]:
    out = {}
    if isinstance(spec, dict):
        items = spec.items()
        for k_raw, v_raw in items:
            k = int(k_raw)
            v = float(v_raw)
            if v <= 0:
                continue
            out[k] = out.get(k, 0.0) + v
    else:
        for token in str(spec).split(","):
            tok = token.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise ValueError(
                    f"Invalid --superclass-count-mix token '{tok}'. Expected format k:pct"
                )
            k_str, v_str = tok.split(":", 1)
            k = int(k_str.strip())
            v = float(v_str.strip())
            if v <= 0:
                continue
            ratio = v / 100.0 if v > 1.0 else v
            out[k] = out.get(k, 0.0) + float(ratio)
    if not out:
        raise ValueError("--superclass-count-mix must contain at least one positive ratio")
    keys = list(CIFAR100_SUPERCLASS_TO_FINE.keys())
    max_superclasses = len(keys)
    for k in out.keys():
        if k < 2 or k > max_superclasses:
            raise ValueError(
                f"Invalid superclass count k={k}. Must satisfy 2 <= k <= {max_superclasses}"
            )
    total = sum(out.values())
    if total <= 0:
        raise ValueError("--superclass-count-mix ratios must sum to a positive value")
    return {k: v / total for k, v in sorted(out.items())}


def _allocate_run_counts_by_ratio(n_runs: int, ratio_by_k: dict[int, float]) -> dict[int, int]:
    raw = {k: n_runs * ratio_by_k[k] for k in ratio_by_k}
    counts = {k: int(np.floor(v)) for k, v in raw.items()}
    remain = int(n_runs - sum(counts.values()))
    if remain > 0:
        order = sorted(
            ratio_by_k.keys(),
            key=lambda k: (raw[k] - counts[k], ratio_by_k[k], -k),
            reverse=True,
        )
        for i in range(remain):
            k = order[i % len(order)]
            counts[k] += 1
    return counts


def sample_superclass_sets_by_mix(n_runs: int, seed: int, mix_spec):
    keys = list(CIFAR100_SUPERCLASS_TO_FINE.keys())
    ratio_by_k = _parse_superclass_count_mix(mix_spec)
    counts_by_k = _allocate_run_counts_by_ratio(n_runs, ratio_by_k)
    rng = np.random.default_rng(seed)
    sampled_sets = []
    for k, n_k in sorted(counts_by_k.items()):
        for _ in range(int(n_k)):
            picked = rng.choice(keys, size=int(k), replace=False).tolist()
            sampled_sets.append(sorted(picked))
    if len(sampled_sets) != n_runs:
        raise RuntimeError(
            f"Internal error: sampled run count mismatch ({len(sampled_sets)} vs {n_runs})"
        )
    rng.shuffle(sampled_sets)
    return sampled_sets, counts_by_k


def sample_fine_classes_from_superclasses(
    superclasses, total_classes: int, seed: int
):
    superclasses = _parse_superclasses(superclasses)
    bad = [s for s in superclasses if s not in CIFAR100_SUPERCLASS_TO_FINE]
    if bad:
        raise ValueError(
            f"Unsupported CIFAR100 superclasses: {bad}. Supported: {sorted(CIFAR100_SUPERCLASS_TO_FINE.keys())}"
        )
    k = len(superclasses)
    if total_classes < k:
        raise ValueError(
            f"Need at least one class per superclass: total_classes={total_classes}, num_superclasses={k}"
        )
    max_classes = sum(len(CIFAR100_SUPERCLASS_TO_FINE[s]) for s in superclasses)
    if total_classes > max_classes:
        raise ValueError(
            f"Requested total_classes={total_classes} exceeds available {max_classes} across selected superclasses"
        )
    rng = np.random.default_rng(seed)
    class_counts = {s: 1 for s in superclasses}
    remaining = total_classes - k
    while remaining > 0:
        candidates = [
            s
            for s in superclasses
            if class_counts[s] < len(CIFAR100_SUPERCLASS_TO_FINE[s])
        ]
        s = str(rng.choice(candidates))
        class_counts[s] += 1
        remaining -= 1
    selected_fine_names = []
    for s in superclasses:
        take = int(class_counts[s])
        picked = rng.choice(CIFAR100_SUPERCLASS_TO_FINE[s], size=take, replace=False).tolist()
        selected_fine_names.extend([str(x) for x in picked])
    rng.shuffle(selected_fine_names)
    return selected_fine_names, class_counts


def _load_cifar100_subset_tensors(root: str, superclasses, selected_fine_names=None):
    superclasses = _parse_superclasses(superclasses)
    bad = [s for s in superclasses if s not in CIFAR100_SUPERCLASS_TO_FINE]
    if bad:
        raise ValueError(
            f"Unsupported CIFAR100 superclasses: {bad}. Supported: {sorted(CIFAR100_SUPERCLASS_TO_FINE.keys())}"
        )
    allowed_fine = []
    for s in superclasses:
        allowed_fine.extend(CIFAR100_SUPERCLASS_TO_FINE[s])
    allowed_fine = list(dict.fromkeys(allowed_fine))
    allowed_fine_set = set(allowed_fine)
    if selected_fine_names is None:
        selected_fine_names = allowed_fine
    else:
        selected_fine_names = [str(x).strip() for x in selected_fine_names if str(x).strip()]
        selected_fine_names = list(dict.fromkeys(selected_fine_names))
        outside = [n for n in selected_fine_names if n not in allowed_fine_set]
        if outside:
            raise ValueError(
                f"Selected fine classes must belong to chosen superclasses. Invalid: {outside}"
            )
    train_ds = CIFAR100(root=root, train=True, download=True)
    test_ds = CIFAR100(root=root, train=False, download=True)
    fine_names = train_ds.classes
    fine_to_idx = {n: i for i, n in enumerate(fine_names)}
    selected_fine_ids = [fine_to_idx[n] for n in selected_fine_names]
    old_to_new = {old: i for i, old in enumerate(selected_fine_ids)}
    Xtr_all = torch.from_numpy(train_ds.data).permute(0, 3, 1, 2).float() / 255.0
    ytr_all = np.array(train_ds.targets, dtype=np.int64)
    tr_mask = np.isin(ytr_all, np.array(selected_fine_ids, dtype=np.int64))
    Xte_all = torch.from_numpy(test_ds.data).permute(0, 3, 1, 2).float() / 255.0
    yte_all = np.array(test_ds.targets, dtype=np.int64)
    te_mask = np.isin(yte_all, np.array(selected_fine_ids, dtype=np.int64))
    Xtr = Xtr_all[tr_mask]
    ytr = torch.tensor(
        [old_to_new[int(v)] for v in ytr_all[tr_mask].tolist()], dtype=torch.long
    )
    Xte = Xte_all[te_mask]
    yte = torch.tensor(
        [old_to_new[int(v)] for v in yte_all[te_mask].tolist()], dtype=torch.long
    )
    stats = CIFAR100_STATS
    Xtr = _normalize_tensor_image(Xtr, stats["mean"], stats["std"])
    Xte = _normalize_tensor_image(Xte, stats["mean"], stats["std"])
    return {
        "Xtr": Xtr,
        "ytr": ytr,
        "Xte": Xte,
        "yte": yte,
        "image_size": 32,
        "in_channels": 3,
        "num_classes": len(selected_fine_ids),
        "class_names": selected_fine_names,
        "selected_superclasses": superclasses,
    }


def load_dataset_tensors(root: str, cifar100_superclasses, selected_fine_names=None):
    return _load_cifar100_subset_tensors(
        root=root,
        superclasses=cifar100_superclasses,
        selected_fine_names=selected_fine_names,
    )


def stratified_split_indices(y: torch.Tensor, val_per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    y_np = y.cpu().numpy()
    train_idx, val_idx = [], []
    K = int(y.max().item()) + 1
    for k in range(K):
        idx = np.where(y_np == k)[0]
        rng.shuffle(idx)
        n_val = min(val_per_class, max(len(idx) - 1, 0))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.array(train_idx), np.array(val_idx)


def stratified_subset_indices(y: torch.Tensor, per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    y_np = y.cpu().numpy()
    idx_out = []
    K = int(y.max().item()) + 1
    for k in range(K):
        idx = np.where(y_np == k)[0]
        rng.shuffle(idx)
        take = min(per_class, len(idx))
        idx_out.extend(idx[:take].tolist())
    return np.array(idx_out)


class TensorImageDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X.contiguous()
        self.y = y.contiguous()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_loader(dataset, batch_size, shuffle, seed, num_workers, device):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        generator=g,
    )


# ============================================================
# pre-LN ResNet family
# ============================================================
def _conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )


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
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = _conv1x1(in_ch, out_ch, stride=stride)
        self.out_hw = out_hw

    def forward(self, x):
        identity = x
        out = F.relu(self.ln1(x), inplace=False)
        out = self.conv1(out)
        out = F.relu(self.ln2(out), inplace=False)
        out = self.conv2(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        out = out + identity
        return out


class PreLNBottleneckBlock(nn.Module):
    expansion = 4

    def __init__(self, in_ch, planes, in_hw, stride=1):
        super().__init__()
        out_ch = planes * self.expansion
        out_hw = (math.ceil(in_hw[0] / stride), math.ceil(in_hw[1] / stride))
        self.ln1 = nn.LayerNorm([in_ch, in_hw[0], in_hw[1]])
        self.conv1 = _conv1x1(in_ch, planes, stride=1)
        self.ln2 = nn.LayerNorm([planes, in_hw[0], in_hw[1]])
        self.conv2 = _conv3x3(planes, planes, stride=stride)
        self.ln3 = nn.LayerNorm([planes, out_hw[0], out_hw[1]])
        self.conv3 = _conv1x1(planes, out_ch, stride=1)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = _conv1x1(in_ch, out_ch, stride=stride)
        self.out_hw = out_hw
        self.out_ch = out_ch

    def forward(self, x):
        identity = x
        out = F.relu(self.ln1(x), inplace=False)
        out = self.conv1(out)
        out = F.relu(self.ln2(out), inplace=False)
        out = self.conv2(out)
        out = F.relu(self.ln3(out), inplace=False)
        out = self.conv3(out)
        if self.downsample is not None:
            identity = self.downsample(identity)
        out = out + identity
        return out


class PreLNResNetBackbone(nn.Module):
    def __init__(self, model_name="resnet18", in_channels=1, image_size=28):
        super().__init__()
        model_key = model_name.lower()
        if model_key == "resnet18":
            block = PreLNBasicBlock
            layers = [2, 2, 2, 2]
        elif model_key == "resnet34":
            block = PreLNBasicBlock
            layers = [3, 4, 6, 3]
        elif model_key == "resnet50":
            block = PreLNBottleneckBlock
            layers = [3, 4, 6, 3]
        else:
            raise ValueError(f"Unsupported model: {model_name}")
        self.model_name = model_key
        self.transdef_depth_L = {"resnet18": 18, "resnet34": 34, "resnet50": 50}.get(model_key, 18)
        self.stem = nn.Conv2d(
            in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        hw = (image_size, image_size)
        in_ch = 64
        self.layer1, in_ch, hw = self._make_layer(
            block,
            in_ch=in_ch,
            planes=64,
            num_blocks=layers[0],
            in_hw=hw,
            first_stride=1,
        )
        self.layer2, in_ch, hw = self._make_layer(
            block,
            in_ch=in_ch,
            planes=128,
            num_blocks=layers[1],
            in_hw=hw,
            first_stride=2,
        )
        self.layer3, in_ch, hw = self._make_layer(
            block,
            in_ch=in_ch,
            planes=256,
            num_blocks=layers[2],
            in_hw=hw,
            first_stride=2,
        )
        self.layer4, in_ch, hw = self._make_layer(
            block,
            in_ch=in_ch,
            planes=512,
            num_blocks=layers[3],
            in_hw=hw,
            first_stride=2,
        )
        self.residual_layers = [self.layer1, self.layer2, self.layer3, self.layer4]
        self.num_residual_blocks = int(sum(len(layer) for layer in self.residual_layers))
        self.residual_block_names = [
            f"resblock_{idx + 1}" for idx in range(self.num_residual_blocks)
        ]
        self.final_ln = nn.LayerNorm([in_ch, hw[0], hw[1]])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.out_dim = in_ch

    def _make_layer(self, block, in_ch, planes, num_blocks, in_hw, first_stride):
        blocks = []
        cur_in_ch = in_ch
        cur_hw = in_hw
        stride = first_stride
        for _ in range(num_blocks):
            if block is PreLNBottleneckBlock:
                blk = block(cur_in_ch, planes, in_hw=cur_hw, stride=stride)
                cur_in_ch = blk.out_ch
            else:
                blk = block(cur_in_ch, planes, in_hw=cur_hw, stride=stride)
                cur_in_ch = planes
            blocks.append(blk)
            cur_hw = blk.out_hw
            stride = 1
        return nn.Sequential(*blocks), cur_in_ch, cur_hw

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


class ResNetFeature(nn.Module):
    def __init__(
        self, num_classes: int, image_size: int, model_name: str, in_channels: int
    ):
        super().__init__()
        self.backbone = PreLNResNetBackbone(
            model_name=model_name, in_channels=in_channels, image_size=image_size
        )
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
# Geometry metrics / diagnostics
# ============================================================

### 1-4 2차 방법
def safe_svdvals(M: np.ndarray) -> np.ndarray:
    A = np.asarray(M, dtype=np.float64)

    # NaN / Inf 방어
    if not np.all(np.isfinite(A)):
        A = np.nan_to_num(A, nan=0.0, posinf=1e12, neginf=-1e12)

    # 수치 폭주 방지
    A = np.clip(A, -1e6, 1e6)

    try:
        s = np.linalg.svd(A, compute_uv=False)
    except np.linalg.LinAlgError:
        try:
            # 아주 작은 jitter로 재시도
            noise = 1e-10 * np.random.randn(*A.shape)
            s = np.linalg.svd(A + noise, compute_uv=False)
        except np.linalg.LinAlgError:
            # 최후 fallback
            s = np.zeros(min(A.shape), dtype=np.float64)

    s = np.maximum(s, 0.0)
    return s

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

### 1-4 1차 방법
# def compute_geometry_metrics(features: np.ndarray, labels: np.ndarray, K: int):
#     class_means, global_mean, M_centered = centered_class_means(features, labels, K)
#     residuals = features - class_means[labels]
#     within_class_spread = float(np.mean(np.sum(residuals**2, axis=1)))
#     between_class_trace = float(np.mean(np.sum(M_centered**2, axis=1)))
#     nc1_proxy = float(within_class_spread / (between_class_trace + 1e-12))
#     G = normalized_centered_gram(M_centered)
#     gram_eigvals = spectrum_desc(G)
#     singular_values = np.linalg.svd(M_centered, compute_uv=False)
#     return {
#         "class_means": class_means,
#         "global_mean": global_mean,
#         "centered_class_means": M_centered,
#         "within_class_spread": within_class_spread,
#         "wc_raw": within_class_spread,
#         "s_b": between_class_trace,
#         "wc_ratio": nc1_proxy,
#         "wc_relative": nc1_proxy,
#         "wc_t": within_class_spread,
#         "between_class_trace": between_class_trace,
#         "nc1_proxy": nc1_proxy,
#         "G": G,
#         "gram_eigvals": gram_eigvals,
#         "mean_singular_values": singular_values,
#         "effective_rank": effective_rank_from_vals(gram_eigvals),
#         "top5_mass": topk_mass_from_vals(gram_eigvals, k=5),
#         "spectral_entropy": spectral_entropy_from_vals(gram_eigvals, normalized=True),
#         "stable_rank": stable_rank_from_singulars(singular_values),
#         "hard_rank": hard_rank_from_singulars(singular_values, rel_tol=CFG.rank_tol),
#         "etf_defect": float(np.linalg.norm(G - etf_target_gram(K), ord="fro")),
#     }

### 1-4 2차 방법
def compute_geometry_metrics(features: np.ndarray, labels: np.ndarray, K: int):
    class_means, global_mean, M_centered = centered_class_means(features, labels, K)

    class_means = np.asarray(class_means, dtype=np.float64)
    global_mean = np.asarray(global_mean, dtype=np.float64)
    M_centered = np.asarray(M_centered, dtype=np.float64)

    # NaN / Inf 방어
    if not np.all(np.isfinite(class_means)):
        class_means = np.nan_to_num(class_means, nan=0.0, posinf=1e12, neginf=-1e12)
    if not np.all(np.isfinite(global_mean)):
        global_mean = np.nan_to_num(global_mean, nan=0.0, posinf=1e12, neginf=-1e12)
    if not np.all(np.isfinite(M_centered)):
        M_centered = np.nan_to_num(M_centered, nan=0.0, posinf=1e12, neginf=-1e12)

    # 수치 폭주 방지
    class_means = np.clip(class_means, -1e6, 1e6)
    global_mean = np.clip(global_mean, -1e6, 1e6)
    M_centered = np.clip(M_centered, -1e6, 1e6)

    residuals = np.asarray(features, dtype=np.float64) - class_means[labels]
    if not np.all(np.isfinite(residuals)):
        residuals = np.nan_to_num(residuals, nan=0.0, posinf=1e12, neginf=-1e12)
    residuals = np.clip(residuals, -1e6, 1e6)

    within_class_spread = float(np.mean(np.sum(residuals**2, axis=1)))
    between_class_trace = float(np.mean(np.sum(M_centered**2, axis=1)))
    nc1_proxy = float(within_class_spread / (between_class_trace + 1e-12))

    G = normalized_centered_gram(M_centered)
    gram_eigvals = spectrum_desc(G)
    singular_values = safe_svdvals(M_centered)

    # ETF defect도 수치 안정성 보강
    try:
        etf_defect = float(np.linalg.norm(G - etf_target_gram(K), ord="fro"))
    except np.linalg.LinAlgError:
        etf_defect = float("nan")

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
        "effective_rank": effective_rank_from_vals(gram_eigvals),
        "top5_mass": topk_mass_from_vals(gram_eigvals, k=5),
        "spectral_entropy": spectral_entropy_from_vals(gram_eigvals, normalized=True),
        "stable_rank": stable_rank_from_singulars(singular_values),
        "hard_rank": hard_rank_from_singulars(singular_values, rel_tol=CFG.rank_tol),
        "etf_defect": etf_defect,
    }


def compute_nc3_and_span_defect(
    penult_features: np.ndarray,
    penult_centered_means: np.ndarray,
    classifier_weight: np.ndarray,
):
    H = np.asarray(penult_features, dtype=np.float64)
    M = np.asarray(penult_centered_means, dtype=np.float64)
    W = np.asarray(classifier_weight, dtype=np.float64)

    # # NaN / Inf 방어 (장기 학습에서 드물게 발생 가능) - 1_4 4차 방법
    # if not np.all(np.isfinite(H)):
    #     H = np.nan_to_num(H, nan=0.0, posinf=1e12, neginf=-1e12)
    # if not np.all(np.isfinite(M)):
    #     M = np.nan_to_num(M, nan=0.0, posinf=1e12, neginf=-1e12)
    # if not np.all(np.isfinite(W)):
    #     W = np.nan_to_num(W, nan=0.0, posinf=1e12, neginf=-1e12)

    # 수치 폭주 방지
    H = np.clip(H, -1e6, 1e6)
    M = np.clip(M, -1e6, 1e6)
    W = np.clip(W, -1e6, 1e6)

    Wc = W - W.mean(axis=0, keepdims=True)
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
    # 1_4 4차 방법
    mean_cos = float(np.nan_to_num(np.mean(cosines), nan=0.0, posinf=0.0, neginf=0.0))
    # 1_4 1, 2, 3차 방법
    # mean_cos = float(np.mean(cosines))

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
    ### 1_4 1, 2, 3차 방법
    # _, S, Vt = np.linalg.svd(M, full_matrices=False)
    ### 1_4 4차 방법
    try:
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        return {
            "mean_cos_alignment": mean_cos,
            "nc3_defect": nc3_defect,
            "span_defect": 1.0,
            "span_defect_cov": 1.0,
            "span_defect_raw": 1.0,
            "span_defect_logits": 1.0,
        }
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
    V = Vt[:r].T
    Pi = V @ V.T
    I = np.eye(Pi.shape[0], dtype=np.float64)
    W_off = Wc @ (I - Pi)
    span_defect_raw = float(
        np.linalg.norm(W_off, ord="fro") / (np.linalg.norm(Wc, ord="fro") + 1e-12)
    )
    Hc = H - H.mean(axis=0, keepdims=True)
    Sigma = (Hc.T @ Hc) / max(Hc.shape[0], 1)
    
    ### 1_4 4차 방법
    if not np.all(np.isfinite(Sigma)):
        Sigma = np.nan_to_num(Sigma, nan=0.0, posinf=1e12, neginf=-1e12)
    
    off_energy = float(np.trace(W_off @ Sigma @ W_off.T))
    total_energy = float(np.trace(Wc @ Sigma @ Wc.T))
    span_defect_cov = float(
        np.sqrt(max(off_energy, 0.0) / (max(total_energy, 0.0) + 1e-12))
    )
    logits_total = Hc @ Wc.T
    logits_off = Hc @ W_off.T
    span_defect_logits = float(
        np.linalg.norm(logits_off, ord="fro")
        / (np.linalg.norm(logits_total, ord="fro") + 1e-12)
    )
    return {
        "mean_cos_alignment": mean_cos,
        "nc3_defect": nc3_defect,
        "span_defect": span_defect_cov,
        "span_defect_cov": span_defect_cov,
        "span_defect_raw": span_defect_raw,
        "span_defect_logits": span_defect_logits,
    }


def _transdef_from_pair(
    centered_prev: np.ndarray, centered_cur: np.ndarray, eps: float = 1e-12
):
    M_prev = np.asarray(centered_prev, dtype=np.float64).T
    M_cur = np.asarray(centered_cur, dtype=np.float64).T
    # Stage transitions in ResNet can change width; skip incompatible pairs.
    if M_prev.shape != M_cur.shape:
        return float("nan"), float("nan")

    K = M_prev.shape[1]
    if K <= 1:
        return float("nan"), float("nan")

    Pk = centered_projector(K)
    vals, vecs = np.linalg.eigh(Pk)
    U = vecs[:, vals > 0.5]  # K x (K-1), orthonormal basis of 1^perp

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
        v, g = _transdef_from_pair(
            centered_means_by_block[tgt_idx - 1],
            centered_means_by_block[tgt_idx],
            eps=eps,
        )
        late_values.append(float(v))
        late_gammas.append(float(g))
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
def collect_residual_block_centered_means(model, loader, device, num_classes: int):
    model.eval()
    class_counts = np.zeros((num_classes,), dtype=np.int64)
    block_sums = None
    for xb, yb in loader:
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


# ============================================================
# Inference helpers
# ============================================================
@torch.no_grad()
def collect_outputs(model, loader, device):
    model.eval()
    logits_list, probs_list, labels_list = [], [], []
    feats_by_layer = {name: [] for name in model.layer_names}
    for xb, yb in loader:
        xb = xb.to(device)
        logits, feat_dict = model(xb, return_feature_dict=True)
        probs = torch.softmax(logits, dim=1)
        logits_list.append(logits.cpu())
        probs_list.append(probs.cpu())
        labels_list.append(yb.cpu())
        for name in model.layer_names:
            feats_by_layer[name].append(feat_dict[name].cpu())
    logits = torch.cat(logits_list, dim=0).numpy()
    probs = torch.cat(probs_list, dim=0).numpy()
    labels = torch.cat(labels_list, dim=0).numpy()
    feats = {
        name: torch.cat(feats_by_layer[name], dim=0).numpy()
        for name in model.layer_names
    }
    return {"logits": logits, "probs": probs, "labels": labels, "features": feats}

@torch.no_grad()
def compute_readout_stationarity(model, loader, weight_decay: float, device):
    model.eval()
    W = model.classifier.weight.detach()
    b = model.classifier.bias.detach() if model.classifier.bias is not None else None
    gradW = torch.zeros_like(W)
    gradb = torch.zeros_like(b) if b is not None else None
    total = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        penult = model.backbone(xb)
        logits = model.classifier(penult)
        probs = torch.softmax(logits, dim=1)
        target = one_hot(yb, logits.shape[1]).to(device)
        delta = probs - target
        gradW = gradW + delta.T @ penult
        if gradb is not None:
            gradb = gradb + delta.sum(dim=0)
        total += yb.numel()
    gradW = gradW / max(total, 1) + weight_decay * W
    stat = torch.linalg.norm(gradW).item() / (torch.linalg.norm(W).item() + 1e-12)
    bias_stat = 0.0
    if gradb is not None:
        gradb = gradb / max(total, 1)
        bias_stat = torch.linalg.norm(gradb).item() / (
            torch.linalg.norm(b).item() + 1e-12
        )
    return {"readout_stationarity": float(stat), "bias_stationarity": float(bias_stat)}


def compute_empirical_bhat_metrics(probs: np.ndarray, penult_G: np.ndarray):
    Bhat = empirical_Bhat_from_probs(probs)
    Bhat_trace_norm = trace_normalize_centered_matrix(Bhat)
    penult_fit = fit_rho_and_project(
        G=penult_G,
        Bhat=Bhat,
        rho_max=CFG.rho_grid_max,
        rho_points=CFG.rho_grid_points,
    )
    Bhat_eigs = spectrum_desc(Bhat_trace_norm)
    return {
        "Bhat": Bhat,
        "Bhat_trace_norm": Bhat_trace_norm,
        "Bhat_eigvals": Bhat_eigs,
        "Bhat_effective_rank": effective_rank_from_vals(Bhat_eigs),
        "Bhat_top5_mass": topk_mass_from_vals(Bhat_eigs, k=5),
        "Bhat_spectral_entropy": spectral_entropy_from_vals(Bhat_eigs, normalized=True),
        "Bhat_etf_defect": float(
            np.linalg.norm(
                Bhat_trace_norm - etf_target_gram(CFG.num_classes), ord="fro"
            )
        ),
        "Bhat_trace": float(np.trace(Bhat)),
        "rho": penult_fit["rho"],
        "proj_rho_Bhat": penult_fit["proj"],
        "bayes_defect": penult_fit["defect"],
    }


# ============================================================
# Metric compression for history JSON
# ============================================================
def compress_epoch_metrics_for_history(epoch_metrics):
    out = {
        "epoch": int(epoch_metrics["epoch"]),
        "train_acc": float(epoch_metrics["train_acc"]),
        "val_acc": float(epoch_metrics["val_acc"]),
        "test_acc": float(epoch_metrics["test_acc"]),
        "train_nll": float(epoch_metrics["train_nll"]),
        "val_nll": float(epoch_metrics["val_nll"]),
        "test_nll": float(epoch_metrics["test_nll"]),
        "ece_train": float(epoch_metrics["ece_train"]),
        "ece_val": float(epoch_metrics["ece_val"]),
        "ece_test": float(epoch_metrics["ece_test"]),
        "train_loss_running": float(epoch_metrics["train_loss_running"]),
        "train_acc_running": float(epoch_metrics["train_acc_running"]),
        "selection_score": float(epoch_metrics["selection_score"]),
        "temperature": float(epoch_metrics["temperature"]),
        "bhat_split": str(epoch_metrics["bhat_split"]),
        "bhat_mode": str(epoch_metrics["bhat_mode"]),
        "bhat_source_nll": float(epoch_metrics["bhat_source_nll"]),
        "layers": {},
        "penult_readout": {
            "mean_cos_alignment": float(
                epoch_metrics["penult_readout"]["mean_cos_alignment"]
            ),
            "nc3_defect": float(epoch_metrics["penult_readout"]["nc3_defect"]),
            "span_defect": float(epoch_metrics["penult_readout"]["span_defect"]),
            "span_defect_raw": float(
                epoch_metrics["penult_readout"]["span_defect_raw"]
            ),
            "span_defect_logits": float(
                epoch_metrics["penult_readout"]["span_defect_logits"]
            ),
        },
        "transdef": {
            "mean": (
                float(epoch_metrics["transdef"]["mean"])
                if np.isfinite(epoch_metrics["transdef"]["mean"])
                else float("nan")
            ),
            "late_values": [float(v) for v in epoch_metrics["transdef"]["late_values"]],
            "late_gammas": [float(v) for v in epoch_metrics["transdef"]["late_gammas"]],
            "late_pair_indices": [
                [int(p[0]), int(p[1])] for p in epoch_metrics["transdef"]["late_pair_indices"]
            ],
            "n_late": int(epoch_metrics["transdef"]["n_late"]),
            "L": int(epoch_metrics["transdef"]["L"]),
            "L_observed": int(epoch_metrics["transdef"]["L_observed"]),
        },
        "stationarity": {
            "readout_stationarity": float(
                epoch_metrics["stationarity"]["readout_stationarity"]
            ),
            "bias_stationarity": float(
                epoch_metrics["stationarity"]["bias_stationarity"]
            ),
        },
        "empirical_Bhat": {
            "rho": float(epoch_metrics["empirical_Bhat"]["rho"]),
            "bayes_defect": float(epoch_metrics["empirical_Bhat"]["bayes_defect"]),
            "Bhat_effective_rank": float(
                epoch_metrics["empirical_Bhat"]["Bhat_effective_rank"]
            ),
            "Bhat_etf_defect": float(epoch_metrics["empirical_Bhat"]["Bhat_etf_defect"]),
            "Bhat_trace": float(epoch_metrics["empirical_Bhat"]["Bhat_trace"]),
        },
    }
    for name in LAYER_NAMES:
        Lm = epoch_metrics["layers"][name]
        out["layers"][name] = {
            "wc_raw": float(Lm["wc_raw"]),
            "s_b": float(Lm["s_b"]),
            "wc_ratio": float(Lm["wc_ratio"]),
            "wc_relative": float(Lm["wc_relative"]),
            "wc_t": float(Lm["wc_t"]),
            "nc1_proxy": float(Lm["nc1_proxy"]),
            "within_class_spread": float(Lm["within_class_spread"]),
            "between_class_trace": float(Lm["between_class_trace"]),
            "effective_rank": float(Lm["effective_rank"]),
            "stable_rank": float(Lm["stable_rank"]),
            "hard_rank": int(Lm["hard_rank"]),
            "etf_defect": float(Lm["etf_defect"]),
        }
    return out


# ============================================================
# Evaluation
# ============================================================
def evaluate_epoch_metrics(
    model,
    train_geom_loader,
    val_loader,
    test_loader,
    device,
):
    train_out = collect_outputs(model, train_geom_loader, device)
    val_out = collect_outputs(model, val_loader, device)
    test_out = collect_outputs(model, test_loader, device)
    train_acc = accuracy_from_logits(train_out["logits"], train_out["labels"])
    val_acc = accuracy_from_logits(val_out["logits"], val_out["labels"])
    test_acc = accuracy_from_logits(test_out["logits"], test_out["labels"])
    train_nll = logits_to_nll(train_out["logits"], train_out["labels"])
    val_nll = logits_to_nll(val_out["logits"], val_out["labels"])
    test_nll = logits_to_nll(test_out["logits"], test_out["labels"])
    ece_train = expected_calibration_error(train_out["probs"], train_out["labels"])
    ece_val = expected_calibration_error(val_out["probs"], val_out["labels"])
    ece_test = expected_calibration_error(test_out["probs"], test_out["labels"])
    layers = {}
    for layer_name in model.layer_names:
        layers[layer_name] = compute_geometry_metrics(
            train_out["features"][layer_name], train_out["labels"], CFG.num_classes
        )
    W = model.classifier.weight.detach().cpu().numpy()
    penult_readout = compute_nc3_and_span_defect(
        penult_features=train_out["features"]["penult"],
        penult_centered_means=layers["penult"]["centered_class_means"],
        classifier_weight=W,
    )
    block_means = collect_residual_block_centered_means(
        model=model,
        loader=train_geom_loader,
        device=device,
        num_classes=CFG.num_classes,
    )
    transdef = compute_depthwise_transdef(
        block_means["centered_means_by_block"],
        L_total=getattr(model, "transdef_depth_L", None),
    )
    stationarity = compute_readout_stationarity(
        model, train_geom_loader, CFG.weight_decay, device
    )
    temperature = fit_temperature_on_validation(val_out["logits"], val_out["labels"])
    split_to_out = {
        "train": train_out,
        "val": val_out,
        "test": test_out,
    }
    bhat_source = split_to_out[CFG.bhat_split]
    bhat_mode = "calibrated" if CFG.use_bhat_calibration else "noncalibrated"
    if CFG.use_bhat_calibration:
        probs_for_bhat = probs_from_logits_with_temperature(
            bhat_source["logits"], temperature
        )
        bhat_source_nll = logits_to_nll(
            bhat_source["logits"] / max(float(temperature), 1e-6), bhat_source["labels"]
        )
    else:
        probs_for_bhat = bhat_source["probs"]
        bhat_source_nll = logits_to_nll(bhat_source["logits"], bhat_source["labels"])
    empirical_Bhat = compute_empirical_bhat_metrics(probs_for_bhat, layers["penult"]["G"])
    trans_val = transdef["mean"]
    if not np.isfinite(trans_val):
        trans_val = 1.0
    selection_score = (
        layers["penult"]["wc_ratio"]
        + penult_readout["span_defect"]
        + trans_val
        + stationarity["readout_stationarity"]
    )
    return {
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_nll": train_nll,
        "val_nll": val_nll,
        "test_nll": test_nll,
        "ece_train": ece_train,
        "ece_val": ece_val,
        "ece_test": ece_test,
        "temperature": float(temperature),
        "bhat_split": CFG.bhat_split,
        "bhat_mode": bhat_mode,
        "bhat_source_nll": float(bhat_source_nll),
        "layers": layers,
        "penult_readout": penult_readout,
        "transdef": transdef,
        "stationarity": stationarity,
        "empirical_Bhat": empirical_Bhat,
        "selection_score": float(selection_score),
    }


# ============================================================
# Terminal stop helpers
# ============================================================
def terminal_condition_record(epoch_metrics):
    trans_def = epoch_metrics["transdef"]["mean"]
    if not np.isfinite(trans_def):
        trans_def = np.inf
    return {
        "wc_ratio": float(epoch_metrics["layers"]["penult"]["wc_ratio"]),
        "span_def": float(epoch_metrics["penult_readout"]["span_defect"]),
        "trans_def": float(trans_def),
        "stat_def": float(epoch_metrics["stationarity"]["readout_stationarity"]),
    }


def below_thresholds(r):
    return (
        r["span_def"] <= CFG.span_thresh
        and r["trans_def"] <= CFG.trans_thresh
        and r["stat_def"] <= CFG.stat_thresh
    )


# ============================================================
# Plotting
# ============================================================
def plot_curves(history, final_epoch: int, outdir: Path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(2, 6, figsize=(28, 9))
    axes = axes.ravel()
    plots = [
        ("train acc (geom subset)", [h["train_acc"] for h in history]),
        ("val acc", [h["val_acc"] for h in history]),
        ("test acc", [h["test_acc"] for h in history]),
        ("train NLL", [h["train_nll"] for h in history]),
        ("val NLL", [h["val_nll"] for h in history]),
        ("test NLL", [h["test_nll"] for h in history]),
        ("ECE train", [h["ece_train"] for h in history]),
        ("ECE val", [h["ece_val"] for h in history]),
        ("ECE test", [h["ece_test"] for h in history]),
        ("penult WC_raw", [h["layers"]["penult"]["wc_raw"] for h in history]),
        ("SpanDef(func)", [h["penult_readout"]["span_defect"] for h in history]),
        ("Readout stat", [h["stationarity"]["readout_stationarity"] for h in history]),
    ]
    for ax, (title, vals) in zip(axes, plots):
        ax.plot(epochs, vals, marker="o", linewidth=2)
        ax.axvline(final_epoch, linestyle="--", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    plt.suptitle("hard CE curves")
    plt.tight_layout()
    plt.savefig(
        outdir / "hard_ce_curves_main.png", dpi=CFG.plot_dpi, bbox_inches="tight"
    )
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(22, 8))
    axes = axes.ravel()
    axes[0].plot(
        epochs, [h["layers"]["penult"]["etf_defect"] for h in history], marker="o"
    )
    axes[0].axvline(final_epoch, linestyle="--", linewidth=1)
    axes[0].set_title("penult ETF defect")
    axes[0].grid(alpha=0.3)
    axes[1].plot(
        epochs,
        [h["empirical_Bhat"]["bayes_defect"] for h in history],
        marker="o",
        label=f"Bhat ({history[-1]['bhat_mode']})",
    )
    axes[1].axvline(final_epoch, linestyle="--", linewidth=1)
    axes[1].set_title("penult empirical Bayes defect")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axes[2].plot(
        epochs,
        [h["empirical_Bhat"]["rho"] for h in history],
        marker="o",
        label=f"Bhat ({history[-1]['bhat_mode']})",
    )
    axes[2].axvline(final_epoch, linestyle="--", linewidth=1)
    axes[2].set_title("fitted rho")
    axes[2].grid(alpha=0.3)
    axes[2].legend()
    axes[3].plot(
        epochs,
        [h["layers"]["penult"]["effective_rank"] for h in history],
        marker="o",
        label="eig(G)",
    )
    axes[3].plot(
        epochs,
        [h["empirical_Bhat"]["Bhat_effective_rank"] for h in history],
        marker="o",
        label=f"eig(Bhat {history[-1]['bhat_mode']})",
    )
    axes[3].axvline(final_epoch, linestyle="--", linewidth=1)
    axes[3].set_title("effective rank")
    axes[3].grid(alpha=0.3)
    axes[3].legend()
    axes[4].plot(epochs, [h["selection_score"] for h in history], marker="o")
    axes[4].axvline(final_epoch, linestyle="--", linewidth=1)
    axes[4].set_title("selection score")
    axes[4].grid(alpha=0.3)
    axes[5].set_visible(False)
    plt.suptitle(
        f"hard CE geometry diagnostics | bhat_split={history[-1]['bhat_split']} | bhat_mode={history[-1]['bhat_mode']}"
    )
    plt.tight_layout()
    plt.savefig(
        outdir / "hard_ce_curves_geometry.png", dpi=CFG.plot_dpi, bbox_inches="tight"
    )
    plt.close(fig)


def plot_penult_error_term_curve(history, final_epoch: int, outdir: Path):
    """Epoch vs raw within-class spread WC(t) on the geometry subset."""
    epochs = [h["epoch"] for h in history]
    vals = [h["layers"]["penult"]["within_class_spread"] for h in history]
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.8))
    ax.plot(epochs, vals, marker="o", linewidth=2)
    ax.axvline(final_epoch, linestyle="--", linewidth=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("mean ||h - mu_y||^2 (penult, geom subset)")
    ax.set_title("Penult error-term magnitude vs epoch")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        outdir / "hard_ce_curve_penult_error_term.png",
        dpi=CFG.plot_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)


def plot_error_terms_epochwise(history, final_epoch: int, outdir: Path):
    """Save each defect/error term as its own epoch curve."""
    epochs = [h["epoch"] for h in history]
    term_specs = [
        ("wc_raw", [h["layers"]["penult"]["wc_raw"] for h in history], "WC_raw: mean ||h - mu_y||^2", "error_term_wc_raw_vs_epoch.png"),
        ("s_b", [h["layers"]["penult"]["s_b"] for h in history], "S_B: between-class trace", "error_term_s_b_vs_epoch.png"),
        ("wc_ratio", [h["layers"]["penult"]["wc_ratio"] for h in history], "WC_ratio = WC_raw / S_B", "error_term_wc_ratio_vs_epoch.png"),
        ("span_defect", [h["penult_readout"]["span_defect"] for h in history], "SpanDefSigma proxy", "error_term_span_defect_vs_epoch.png"),
        ("transdef", [h["transdef"]["mean"] for h in history], "TransDef", "error_term_transdef_vs_epoch.png"),
        ("readout_stationarity", [h["stationarity"]["readout_stationarity"] for h in history], "Readout stationarity defect", "error_term_stationarity_vs_epoch.png"),
        ("proj_gap_bayesdef", [h["empirical_Bhat"]["bayes_defect"] for h in history], "||Proj(rho Bhat)-G_t||_F", "proj_gap_bayesdef_vs_epoch.png"),
        ("etf_defect", [h["layers"]["penult"]["etf_defect"] for h in history], "||G_t-GETF||_F", "proj_gap_etfdef_vs_epoch.png"),
    ]
    for title, vals, ylab, fname in term_specs:
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.8))
        ax.plot(epochs, vals, marker="o", linewidth=2)
        ax.axvline(final_epoch, linestyle="--", linewidth=1)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(outdir / fname, dpi=CFG.plot_dpi, bbox_inches="tight")
        plt.close(fig)


def plot_final_heatmaps(ep, outdir: Path):
    GETF = etf_target_gram(CFG.num_classes)
    G_penult = ep["layers"]["penult"]["G"]
    Pproj = ep["empirical_Bhat"]["proj_rho_Bhat"]
    BhatN = ep["empirical_Bhat"]["Bhat_trace_norm"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    mats = [
        (G_penult, "Observed G | penult"),
        (
            Pproj,
            f"Proj_GK(rho Bhat {ep['bhat_mode']})\\nrho={ep['empirical_Bhat']['rho']:.3f}",
        ),
        (GETF, "ETF target"),
        (
            BhatN,
            f"trace-normalized Bhat {ep['bhat_mode']}\\nr_eff={ep['empirical_Bhat']['Bhat_effective_rank']:.2f}",
        ),
    ]
    for ax, (M, title) in zip(axes, mats):
        im = ax.imshow(M, cmap="viridis")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle(
        f"penult heatmaps | epoch={ep['epoch']} | split={ep['bhat_split']} | mode={ep['bhat_mode']} | T={ep['temperature']:.3f}"
    )
    plt.tight_layout()
    plt.savefig(
        outdir / "hard_ce_final_heatmaps.png", dpi=CFG.plot_dpi, bbox_inches="tight"
    )
    plt.close(fig)


def plot_spectra(ep, outdir: Path):
    x = np.arange(1, CFG.num_classes + 1)
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(
        x, ep["layers"]["penult"]["gram_eigvals"], marker="o", label="eig(G penult)"
    )
    ax.plot(
        x,
        spectrum_desc(ep["empirical_Bhat"]["proj_rho_Bhat"]),
        marker="o",
        label=f"eig(Proj(rho Bhat {ep['bhat_mode']}))",
    )
    ax.plot(
        x,
        spectrum_desc(etf_target_gram(CFG.num_classes)),
        marker="x",
        linestyle="--",
        label="eig(ETF)",
    )
    ax.plot(
        x,
        ep["empirical_Bhat"]["Bhat_eigvals"],
        marker="o",
        label=f"eig(Bhat {ep['bhat_mode']}/tr)",
    )
    ax.set_title("penult spectra comparison")
    ax.set_xlabel("index")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.suptitle(
        f"spectra | epoch={ep['epoch']} | split={ep['bhat_split']} | mode={ep['bhat_mode']} | T={ep['temperature']:.3f}"
    )
    plt.tight_layout()
    plt.savefig(
        outdir / "hard_ce_final_spectra.png", dpi=CFG.plot_dpi, bbox_inches="tight"
    )
    plt.close(fig)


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
    mode_label = "calibrated" if bool(CFG.use_bhat_calibration) else "noncalibrated"

    def _plot_grid(scatter_specs, panel_title: str, out_name: str):
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        for ax, (title, x_vals, y_vals, x_label, y_label) in zip(
            axes.ravel(), scatter_specs
        ):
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

    bhat_specs = [
        (
            f"Bhat rank vs G rank ({mode_label})",
            summary_df["final_empirical_Bhat_effective_rank"].values,
            summary_df["final_penult_effective_rank"].values,
            f"Bhat effective rank ({mode_label})",
            "G effective rank (penult)",
            "cross_run_scatter_bhat_vs_gt_rank.png",
        ),
        (
            f"Bhat ETFDef vs G ETFDef ({mode_label})",
            summary_df["final_empirical_Bhat_etf_defect"].values,
            summary_df["final_penult_etf_defect"].values,
            f"Bhat ETF defect ({mode_label})",
            "G ETF defect (penult)",
            "cross_run_scatter_bhat_vs_gt_etfdef.png",
        ),
        (
            f"Bhat Top-5 Mass vs G Top-5 Mass ({mode_label})",
            summary_df["final_empirical_Bhat_top5_mass"].values,
            summary_df["final_penult_top5_mass"].values,
            f"Bhat top-5 mass ({mode_label})",
            "G top-5 mass (penult)",
            "cross_run_scatter_bhat_vs_gt_top5_mass.png",
        ),
        (
            f"Bhat Spectral Entropy vs G Spectral Entropy ({mode_label})",
            summary_df["final_empirical_Bhat_spectral_entropy"].values,
            summary_df["final_penult_spectral_entropy"].values,
            f"Bhat spectral entropy ({mode_label})",
            "G spectral entropy (penult)",
            "cross_run_scatter_bhat_vs_gt_entropy.png",
        ),
    ]

    proj_bhat_specs = [
        (
            f"Proj(rho Bhat) rank vs G rank ({mode_label})",
            summary_df["final_proj_Bhat_effective_rank"].values,
            summary_df["final_penult_effective_rank"].values,
            f"Proj(rho Bhat) effective rank ({mode_label})",
            "G effective rank (penult)",
            "cross_run_scatter_proj_bhat_vs_gt_rank.png",
        ),
        (
            f"Proj(rho Bhat) ETFDef vs G ETFDef ({mode_label})",
            summary_df["final_proj_Bhat_etf_defect"].values,
            summary_df["final_penult_etf_defect"].values,
            f"Proj(rho Bhat) ETF defect ({mode_label})",
            "G ETF defect (penult)",
            "cross_run_scatter_proj_bhat_vs_gt_etfdef.png",
        ),
        (
            f"Proj(rho Bhat) Top-5 Mass vs G Top-5 Mass ({mode_label})",
            summary_df["final_proj_Bhat_top5_mass"].values,
            summary_df["final_penult_top5_mass"].values,
            f"Proj(rho Bhat) top-5 mass ({mode_label})",
            "G top-5 mass (penult)",
            "cross_run_scatter_proj_bhat_vs_gt_top5_mass.png",
        ),
        (
            f"Proj(rho Bhat) Spectral Entropy vs G Spectral Entropy ({mode_label})",
            summary_df["final_proj_Bhat_spectral_entropy"].values,
            summary_df["final_penult_spectral_entropy"].values,
            f"Proj(rho Bhat) spectral entropy ({mode_label})",
            "G spectral entropy (penult)",
            "cross_run_scatter_proj_bhat_vs_gt_entropy.png",
        ),
    ]

    for title, x, y, xlab, ylab, fname in bhat_specs:
        _scatter_with_fit(x, y, title=title, x_label=xlab, y_label=ylab, out_path=outdir / fname)
    for title, x, y, xlab, ylab, fname in proj_bhat_specs:
        _scatter_with_fit(x, y, title=title, x_label=xlab, y_label=ylab, out_path=outdir / fname)

    _plot_grid(
        [(t, x, y, xl, yl) for (t, x, y, xl, yl, _) in bhat_specs],
        panel_title=f"Cross-run geometry scatter: Bhat vs G_T ({mode_label})",
        out_name="cross_run_scatter_bhat_vs_gt_panel_2x2.png",
    )
    _plot_grid(
        [(t, x, y, xl, yl) for (t, x, y, xl, yl, _) in proj_bhat_specs],
        panel_title=f"Cross-run geometry scatter: Proj(rho Bhat) vs G_T ({mode_label})",
        out_name="cross_run_scatter_proj_bhat_vs_gt_panel_2x2.png",
    )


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


# ============================================================
# Training
# ============================================================
def train_one_run(
    train_loader, train_geom_loader, val_loader, test_loader, outdir: Path, device: str
):
    model = ResNetFeature(
        num_classes=CFG.num_classes,
        image_size=CFG.image_size,
        model_name=CFG.model_name,
        in_channels=CFG.in_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(CFG.use_amp and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history_full = []
    history_compact = []
    terminal_window = deque(maxlen=CFG.terminal_patience)
    epoch_bar = tqdm(
        range(1, CFG.max_epochs + 1),
        desc=f"cifar100:{CFG.model_name} hard_ce",
        leave=True,
    )
    for epoch in epoch_bar:
        model.train()
        running_loss_sum = 0.0
        running_correct = 0
        running_total = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            bs = yb.size(0)
            running_loss_sum += float(loss.detach().item()) * bs
            running_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
            running_total += int(bs)
        epoch_metrics = evaluate_epoch_metrics(
            model=model,
            train_geom_loader=train_geom_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
        )
        epoch_metrics["epoch"] = epoch
        epoch_metrics["train_loss_running"] = running_loss_sum / max(running_total, 1)
        epoch_metrics["train_acc_running"] = running_correct / max(running_total, 1)
        history_full.append(epoch_metrics)
        history_compact.append(compress_epoch_metrics_for_history(epoch_metrics))
        term = terminal_condition_record(epoch_metrics)
        terminal_window.append(term)
        epoch_bar.set_postfix(
            {
                "tr": f"{epoch_metrics['train_acc']:.3f}",
                "va": f"{epoch_metrics['val_acc']:.3f}",
                "te": f"{epoch_metrics['test_acc']:.3f}",
                "wc_ratio": f"{term['wc_ratio']:.3f}",
                "span": f"{term['span_def']:.3f}",
                "trans": (
                    f"{term['trans_def']:.3f}"
                    if np.isfinite(term["trans_def"])
                    else "nan"
                ),
                "stat": f"{term['stat_def']:.4f}",
                "T": f"{epoch_metrics['temperature']:.3f}",
                "bdef": f"{epoch_metrics['empirical_Bhat']['bayes_defect']:.3f}",
                "rho": f"{epoch_metrics['empirical_Bhat']['rho']:.2f}",
                "bmode": epoch_metrics["bhat_mode"],
            }
        )
        if CFG.stop_mode == "terminal":
            if epoch >= CFG.min_epochs_before_stop:
                if all(below_thresholds(w) for w in terminal_window):
                    tqdm.write(f"[Early stop: terminal convergence] epoch={epoch}")
                    break
        elif CFG.stop_mode == "fixed_epoch":
            pass
        elif CFG.stop_mode == "train_err":
            if epoch >= CFG.min_epochs_before_stop:
                train_err = 1.0 - float(epoch_metrics["train_acc"])
                if train_err <= float(CFG.stop_train_err_threshold):
                    tqdm.write(
                        f"[Early stop: train_err <= {CFG.stop_train_err_threshold}] epoch={epoch}, train_err={train_err:.6f}"
                    )
                    break
        elif CFG.stop_mode == "val_acc":
            if epoch >= CFG.min_epochs_before_stop:
                val_acc = float(epoch_metrics["val_acc"])
                if val_acc >= float(CFG.stop_val_acc_threshold):
                    tqdm.write(
                        f"[Early stop: val_acc >= {CFG.stop_val_acc_threshold}] epoch={epoch}, val_acc={val_acc:.6f}"
                    )
                    break
        else:
            raise ValueError(f"Unsupported stop_mode: {CFG.stop_mode}")
    final_epoch = history_full[-1]["epoch"]
    final_metrics = history_full[-1]
    run = {
        "history_full": history_full,
        "history_compact": history_compact,
        "final_epoch": final_epoch,
        "final_metrics": final_metrics,
    }
    final_metrics_compact = compress_epoch_metrics_for_history(final_metrics)
    with open(outdir / "hard_ce_history.json", "w") as f:
        json.dump(to_serializable(history_compact), f, indent=2)
    with open(outdir / "hard_ce_final_metrics.json", "w") as f:
        json.dump(to_serializable(final_metrics_compact), f, indent=2)
    plot_curves(history_compact, final_epoch, outdir)
    plot_penult_error_term_curve(history_compact, final_epoch, outdir)
    plot_error_terms_epochwise(history_compact, final_epoch, outdir)
    plot_final_heatmaps(final_metrics, outdir)
    plot_spectra(final_metrics, outdir)
    return run


# ============================================================
# Main
# ============================================================
def plot_aggregate_penult_error_curves(base_outdir: Path, summary_df: pd.DataFrame):
    """Aggregate mean±std curves for each error/defect term across runs."""
    metric_specs = [
        ("wc_raw", lambda h: float(h["layers"]["penult"]["wc_raw"]), "WC_raw: mean ||h - mu_y||^2", "aggregate_error_wc_raw_vs_epoch.png"),
        ("s_b", lambda h: float(h["layers"]["penult"]["s_b"]), "S_B: between-class trace", "aggregate_error_s_b_vs_epoch.png"),
        ("wc_ratio", lambda h: float(h["layers"]["penult"]["wc_ratio"]), "WC_ratio = WC_raw / S_B", "aggregate_error_wc_ratio_vs_epoch.png"),
        ("span_defect", lambda h: float(h["penult_readout"]["span_defect"]), "SpanDefSigma proxy", "aggregate_error_span_defect_vs_epoch.png"),
        ("transdef", lambda h: float(h["transdef"]["mean"]), "TransDef", "aggregate_error_transdef_vs_epoch.png"),
        ("readout_stationarity", lambda h: float(h["stationarity"]["readout_stationarity"]), "Readout stationarity defect", "aggregate_error_stationarity_vs_epoch.png"),
        ("proj_gap_bayesdef", lambda h: float(h["empirical_Bhat"]["bayes_defect"]), "||Proj(rho Bhat)-G_t||_F", "aggregate_proj_gap_bayesdef_vs_epoch.png"),
        ("etf_defect", lambda h: float(h["layers"]["penult"]["etf_defect"]), "||G_t-GETF||_F", "aggregate_proj_gap_etfdef_vs_epoch.png"),
    ]

    aggregate_payload = {"num_runs_used": 0, "metrics": {}}

    for metric_name, getter, y_label, fig_name in metric_specs:
        series_by_run = []
        for _, row in summary_df.iterrows():
            run_name = row.get("run_name")
            if not isinstance(run_name, str) or not run_name:
                continue
            hist_path = base_outdir / run_name / "hard_ce_history.json"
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

        aggregate_payload["num_runs_used"] = max(
            int(aggregate_payload["num_runs_used"]), int(len(series_by_run))
        )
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
        ax.plot(epochs, means_arr, marker="o", linewidth=2, label="mean across runs")
        ax.fill_between(epochs, means_arr - stds_arr, means_arr + stds_arr, alpha=0.25, label="±1 std")
        ax.set_xlabel("epoch")
        ax.set_ylabel(y_label)
        ax.set_title(f"Aggregate {metric_name} vs epoch")
        ax.grid(alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(base_outdir / fig_name, dpi=CFG.plot_dpi, bbox_inches="tight")
        plt.close(fig)

        aggregate_payload["metrics"][metric_name] = {
            "epochs": epochs,
            "mean": [float(x) for x in means_arr],
            "std": [float(x) for x in stds_arr],
            "num_runs_used": int(len(series_by_run)),
        }

    with open(base_outdir / "aggregate_error_terms_by_epoch.json", "w") as f:
        json.dump(aggregate_payload, f, indent=2)


def build_summary_row(run_idx: int, superclasses, selected_fine_names, run_seed: int, run: dict):
    final_ep = run["final_metrics"]

    proj_mat = np.asarray(final_ep["empirical_Bhat"]["proj_rho_Bhat"], dtype=np.float64)
    proj_eigs = spectrum_desc(proj_mat)
    etf_mat = etf_target_gram(CFG.num_classes)

    return {
        "run_idx": run_idx,
        "superclass_count": int(len(superclasses)),
        "superclasses": "|".join(superclasses),
        "selected_fine_classes": "|".join(selected_fine_names),
        "run_seed": run_seed,
        "dataset_name": "cifar100",
        "model_name": CFG.model_name,
        "objective_name": "hard_ce",
        "final_epoch": run["final_epoch"],
        "final_train_acc": final_ep["train_acc"],
        "final_val_acc": final_ep["val_acc"],
        "final_test_acc": final_ep["test_acc"],
        "final_train_nll": final_ep["train_nll"],
        "final_val_nll": final_ep["val_nll"],
        "final_test_nll": final_ep["test_nll"],
        "final_ece_train": final_ep["ece_train"],
        "final_ece_val": final_ep["ece_val"],
        "final_ece_test": final_ep["ece_test"],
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
        "final_penult_stable_rank": final_ep["layers"]["penult"]["stable_rank"],
        "final_penult_hard_rank": final_ep["layers"]["penult"]["hard_rank"],
        "bhat_split": final_ep["bhat_split"],
        "temperature": final_ep["temperature"],
        "bhat_mode": final_ep["bhat_mode"],
        "bhat_source_nll": final_ep["bhat_source_nll"],
        "final_penult_empirical_bayes_defect": final_ep["empirical_Bhat"]["bayes_defect"],
        "final_penult_fitted_rho": final_ep["empirical_Bhat"]["rho"],
        "final_empirical_Bhat_effective_rank": final_ep["empirical_Bhat"][
            "Bhat_effective_rank"
        ],
        "final_empirical_Bhat_top5_mass": final_ep["empirical_Bhat"]["Bhat_top5_mass"],
        "final_empirical_Bhat_spectral_entropy": final_ep["empirical_Bhat"][
            "Bhat_spectral_entropy"
        ],
        "final_empirical_Bhat_etf_defect": final_ep["empirical_Bhat"][
            "Bhat_etf_defect"
        ],
        "final_proj_Bhat_effective_rank": float(effective_rank_from_vals(proj_eigs)),
        "final_proj_Bhat_top5_mass": float(topk_mass_from_vals(proj_eigs, k=5)),
        "final_proj_Bhat_spectral_entropy": float(
            spectral_entropy_from_vals(proj_eigs, normalized=True)
        ),
        "final_proj_Bhat_etf_defect": float(np.linalg.norm(proj_mat - etf_mat, ord="fro")),
        "final_span_defect": final_ep["penult_readout"]["span_defect"],
        "final_span_defect_raw": final_ep["penult_readout"]["span_defect_raw"],
        "final_span_defect_logits": final_ep["penult_readout"]["span_defect_logits"],
        "final_nc3_defect": final_ep["penult_readout"]["nc3_defect"],
        "final_trans_defect": final_ep["transdef"]["mean"],
        "final_readout_stationarity": final_ep["stationarity"]["readout_stationarity"],
        "acc_gap_train_minus_test": final_ep["train_acc"] - final_ep["test_acc"],
        "acc_gap_val_minus_test": final_ep["val_acc"] - final_ep["test_acc"],
        "nll_gap_test_minus_train": final_ep["test_nll"] - final_ep["train_nll"],
    }


def organize_root_outputs(base_outdir: Path) -> dict:
    """Keep per-run folders intact; organize root-level artifacts by function."""
    explicit_group = {
        "config.json": "configs",
        "sampled_superclass_sets.json": "configs",
        "cross_run_stats.json": "stats",
        "aggregate_error_terms_by_epoch.json": "stats",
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
                if stem.startswith("cross_run_scatter_bhat") or stem.startswith("cross_run_scatter_proj_bhat"):
                    group = "plots/geometry"
                elif stem.startswith("aggregate_error_") or stem.startswith("aggregate_proj_gap_"):
                    group = "plots/aggregate"
                elif stem.startswith("error_term_") or stem.startswith("proj_gap_"):
                    group = "plots/error_terms"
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


def main():
    global CFG
    CFG = parse_args(CFG)
    set_seed(CFG.seed)
    device = get_device()
    print("Torch:", torch.__version__)
    print("device:", device)
    print("dataset: cifar100")
    print("model:", CFG.model_name)
    print("data_root:", str(Path(CFG.data_root).resolve()))
    print("bhat_split:", CFG.bhat_split)
    print("use_bhat_calibration:", CFG.use_bhat_calibration)
    print("stop_mode:", CFG.stop_mode)
    print("stop_train_err_threshold:", CFG.stop_train_err_threshold)
    print("stop_val_acc_threshold:", CFG.stop_val_acc_threshold)
    print("num_runs:", CFG.num_runs)
    print("superclass_sampling_seed:", CFG.superclass_sampling_seed)
    print("classes_per_run:", CFG.classes_per_run)
    print("superclass_count_mix:", CFG.superclass_count_mix)
    print("note: image_size/in_channels/num_classes are auto-resolved from dataset")
    base_outdir = Path(CFG.outdir)
    base_outdir.mkdir(parents=True, exist_ok=True)
    with open(base_outdir / "config.json", "w") as f:
        json.dump(asdict(CFG), f, indent=2)
    sampled_superclass_sets, run_count_by_superclass = sample_superclass_sets_by_mix(
        CFG.num_runs,
        CFG.superclass_sampling_seed,
        CFG.superclass_count_mix,
    )
    with open(base_outdir / "sampled_superclass_sets.json", "w") as f:
        json.dump(
            {
                "mix_spec": CFG.superclass_count_mix,
                "run_count_by_superclass": run_count_by_superclass,
                "sampled_superclass_sets": sampled_superclass_sets,
            },
            f,
            indent=2,
        )

    target_run_items = None
    if CFG.target_run_name:
        run_cfg_path = base_outdir / CFG.target_run_name / "run_config.json"
        if not run_cfg_path.is_file():
            raise FileNotFoundError(f"target_run_name not found: {run_cfg_path}")
        with open(run_cfg_path, "r") as f:
            rcfg = json.load(f)
        superclasses = list(rcfg.get("cifar100_superclasses", []))
        selected_fine_names = list(rcfg.get("class_names", []))
        run_seed = int(rcfg.get("run_seed", CFG.seed))
        if len(superclasses) == 0 or len(selected_fine_names) == 0:
            raise ValueError("run_config.json missing superclass/fine-class info")
        run_name = str(CFG.target_run_name)
        target_run_items = [(1, superclasses, selected_fine_names, run_seed, run_name)]
    elif CFG.target_superclasses is not None:
        if CFG.target_run_seed is None:
            raise ValueError("target_run_seed must be set with target_superclasses")
        superclasses = list(CFG.target_superclasses)
        selected_fine_names = list(CFG.target_fine_classes) if CFG.target_fine_classes is not None else None
        run_seed = int(CFG.target_run_seed)
        run_name = f"run_target_seed{run_seed}_sc{len(superclasses)}"
        target_run_items = [(1, superclasses, selected_fine_names, run_seed, run_name)]

    summaries = []
    if target_run_items is None:
        run_items = []
        for run_idx, superclasses in enumerate(sampled_superclass_sets, start=1):
            run_seed = CFG.seed + run_idx * 1000
            selected_fine_names, _ = sample_fine_classes_from_superclasses(
                superclasses,
                total_classes=CFG.classes_per_run,
                seed=run_seed + 7,
            )
            run_name = f"run_{run_idx:03d}_sc{len(superclasses)}"
            run_items.append((run_idx, superclasses, selected_fine_names, run_seed, run_name))
    else:
        run_items = target_run_items

    run_bar = tqdm(run_items, total=len(run_items), desc="runs", leave=True)
    for run_idx, superclasses, selected_fine_names, run_seed, run_name in run_bar:
        run_bar.set_postfix_str(run_name)
        if selected_fine_names is None:
            selected_fine_names, _ = sample_fine_classes_from_superclasses(
                superclasses,
                total_classes=CFG.classes_per_run,
                seed=run_seed + 7,
            )
        per_superclass_class_count = {}
        if isinstance(selected_fine_names, list):
            fine_set = set(str(x) for x in selected_fine_names)
            for sc in superclasses:
                sc_fines = CIFAR100_SUPERCLASS_TO_FINE.get(sc, [])
                per_superclass_class_count[sc] = int(sum(1 for nm in sc_fines if nm in fine_set))
        run_outdir = base_outdir / run_name
        run_outdir.mkdir(parents=True, exist_ok=True)
        print(f"\n========== RUN {run_idx}/{len(run_items)} ==========")
        print("cifar100 superclasses:", list(superclasses))
        print("selected class-count per superclass:", per_superclass_class_count)
        ds_pack = load_dataset_tensors(
            CFG.data_root,
            list(superclasses),
            selected_fine_names=selected_fine_names,
        )
        Xtr_all, ytr_all, Xte, yte = (
            ds_pack["Xtr"],
            ds_pack["ytr"],
            ds_pack["Xte"],
            ds_pack["yte"],
        )
        apply_dataset_runtime_config(CFG, ds_pack)
        print(
            f"resolved input spec: C={CFG.in_channels}, H=W={CFG.image_size}, num_classes={CFG.num_classes}"
        )
        print("selected fine classes:", ds_pack["class_names"])
        train_idx, val_idx = stratified_split_indices(
            ytr_all, CFG.val_per_class, run_seed
        )
        geom_idx = stratified_subset_indices(
            ytr_all[train_idx], CFG.train_geom_per_class, run_seed + 1
        )
        X_train = Xtr_all[train_idx]
        y_train = ytr_all[train_idx]
        X_val = Xtr_all[val_idx]
        y_val = ytr_all[val_idx]
        X_train_geom = X_train[geom_idx]
        y_train_geom = y_train[geom_idx]
        print("train:", tuple(X_train.shape), tuple(y_train.shape))
        print("val  :", tuple(X_val.shape), tuple(y_val.shape))
        print("test :", tuple(Xte.shape), tuple(yte.shape))
        print(
            "train-geom subset:", tuple(X_train_geom.shape), tuple(y_train_geom.shape)
        )
        train_ds = TensorImageDataset(X_train, y_train)
        val_ds = TensorImageDataset(X_val, y_val)
        test_ds = TensorImageDataset(Xte, yte)
        train_geom_ds = TensorImageDataset(X_train_geom, y_train_geom)
        train_loader = make_loader(
            train_ds, CFG.batch_size, True, run_seed + 10, CFG.num_workers, device
        )
        val_loader = make_loader(
            val_ds, CFG.batch_size, False, run_seed + 20, CFG.num_workers, device
        )
        test_loader = make_loader(
            test_ds, CFG.batch_size, False, run_seed + 30, CFG.num_workers, device
        )
        train_geom_loader = make_loader(
            train_geom_ds, CFG.batch_size, False, run_seed + 40, CFG.num_workers, device
        )
        with open(run_outdir / "run_config.json", "w") as f:
            json.dump(
                {
                    **asdict(CFG),
                    "dataset_name": "cifar100",
                    "run_idx": run_idx,
                    "run_seed": run_seed,
                    "cifar100_superclasses": list(superclasses),
                    "class_names": ds_pack["class_names"],
                    "superclass_count": int(len(superclasses)),
                    "classes_per_superclass": per_superclass_class_count,
                },
                f,
                indent=2,
            )
        run_t0 = time.perf_counter()
        run = train_one_run(
            train_loader, train_geom_loader, val_loader, test_loader, run_outdir, device
        )
        run_elapsed_sec = float(time.perf_counter() - run_t0)
        summary = build_summary_row(
            run_idx,
            superclasses,
            selected_fine_names,
            run_seed,
            run,
        )
        summary["run_name"] = run_name
        summary["run_elapsed_sec"] = run_elapsed_sec
        summaries.append(summary)
    summary_df = pd.DataFrame(summaries)
    summary_csv_path = base_outdir / "summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)
    plot_cross_run_scatter(summary_df, base_outdir)
    plot_aggregate_penult_error_curves(base_outdir, summary_df)
    numeric_cols = [
        "final_train_acc",
        "final_val_acc",
        "final_test_acc",
        "final_train_nll",
        "final_val_nll",
        "final_test_nll",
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
        "acc_gap_train_minus_test",
        "acc_gap_val_minus_test",
        "nll_gap_test_minus_train",
        "run_elapsed_sec",
        "final_epoch",
    ]
    aggregate_stats = (
        summary_df[numeric_cols].agg(["mean", "std", "min", "max"]).to_dict()
    )
    best_test_row = summary_df.loc[summary_df["final_test_acc"].idxmax()]
    worst_test_row = summary_df.loc[summary_df["final_test_acc"].idxmin()]
    cross_run_stats_path = base_outdir / "cross_run_stats.json"
    with open(cross_run_stats_path, "w") as f:
        json.dump(
            {
                "num_runs": int(len(summary_df)),
                "aggregate": to_serializable(aggregate_stats),
                "best_test_acc_run": to_serializable(best_test_row.to_dict()),
                "worst_test_acc_run": to_serializable(worst_test_row.to_dict()),
            },
            f,
            indent=2,
        )
    moved_paths = organize_root_outputs(base_outdir)
    summary_csv_path = moved_paths.get("summary.csv", summary_csv_path)
    cross_run_stats_path = moved_paths.get("cross_run_stats.json", cross_run_stats_path)
    sampled_sets_path = moved_paths.get("sampled_superclass_sets.json", base_outdir / "sampled_superclass_sets.json")

    print("\n========== FINAL SUMMARY ==========")
    print(summary_df)
    zip_path = shutil.make_archive(str(base_outdir), "zip", root_dir=base_outdir)
    print(f"\nSaved outputs to: {base_outdir}")
    print(f"Summary CSV: {summary_csv_path}")
    print(f"Sampled superclass sets JSON: {sampled_sets_path}")
    print(f"Cross-run stats JSON: {cross_run_stats_path}")
    print(f"Zipped results: {zip_path}")
    if CFG.auto_download_zip_in_colab:
        try:
            from google.colab import files

            files.download(zip_path)
        except Exception as e:
            print(f"[INFO] Colab auto-download skipped: {e}")


if __name__ == "__main__":
    main()
