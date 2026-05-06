# Auto-generated from wos.ipynb
from __future__ import annotations


# ===== Cell 0 =====
from dataclasses import dataclass, asdict, field
from pathlib import Path
import argparse
import datetime as _dt
import json
import math
import os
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
from transformers import AutoTokenizer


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
    # selectable
    model_name: str = "large"  # small | medium | large
    transformer_depth_options: dict[str, int] = field(
        default_factory=lambda: {
            "small": 3,
            "medium": 6,
            "large": 9,
        }
    )
    num_runs: int = 100
    bhat_split: str = "test"  # train | val | test
    use_bhat_calibration: bool = True
    # data
    data_dir: str = "./data"
    wos_folder_name: str = "WOS46985"
    tokenizer_name: str = "distilbert-base-uncased"
    max_seq_len: int = 128
    target_num_classes: int = 50
    min_total_per_class: int = 150
    train_per_class: int = 100
    val_per_class: int = 20
    test_per_class: int = 30
    train_geom_per_class: int = 60
    # train
    batch_size: int = 64
    num_workers: int = 2
    use_amp: bool = True
    max_epochs: int = 50
    lr: float = 2e-4
    weight_decay: float = 1e-2
    # geometry rank threshold
    rank_tol: float = 1e-3
    # empirical B-hat projection
    rho_grid_max: float = 10.0
    rho_grid_points: int = 401
    # model dims
    d_model: int = 256
    nhead: int = 8
    mlp_ratio: int = 4
    dropout: float = 0.1
    # plot
    plot_dpi: int = 180
    # ------------------------------------------------------------
    # Auto-resolved runtime fields (do not edit manually)
    # ------------------------------------------------------------
    seq_len: int | None = None
    vocab_size: int | None = None
    num_classes: int | None = None


CFG = Config()

RESULTS_ROOT = Path("./results")


def _default_run_name(model: str, dataset: str) -> str:
    date = _dt.date.today().strftime("%Y%m%d")
    # 요청 포맷: date_model_dataset_model
    return f"{date}_{model}_{dataset}_{model}"


def parse_args(cfg: Config, cli_args=None) -> Config:
    p = argparse.ArgumentParser(description="WOS46985 Transformer sweeps (local txt)")
    p.add_argument(
        "--model-name",
        choices=["small", "medium", "large"],
        default=cfg.model_name,
        help="Transformer size preset. (요청 실험: small/medium/large만 바꿔가며 실행)",
    )
    p.add_argument(
        "--data-dir",
        type=str,
        default=cfg.data_dir,
        help="WOS46985 폴더의 '상위' 경로. data_dir/WOS46985/X.txt 형태로 로드합니다.",
    )
    p.add_argument("--outdir", type=str, default=None)

    if cli_args is None:
        args, _ = p.parse_known_args()
    else:
        args = p.parse_args(cli_args)

    cfg.model_name = str(args.model_name).lower()
    cfg.data_dir = str(Path(args.data_dir))
    if args.outdir:
        cfg.outdir = str(Path(args.outdir))
    else:
        cfg.outdir = str(RESULTS_ROOT / _default_run_name(model=cfg.model_name, dataset="wos"))

    return cfg


def apply_dataset_runtime_config(cfg: Config, ds_pack: dict):
    cfg.seq_len = int(ds_pack["seq_len"])
    cfg.vocab_size = int(ds_pack["vocab_size"])
    cfg.num_classes = int(ds_pack["num_classes"])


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


def spectrum_desc(M: np.ndarray) -> np.ndarray:
    vals = np.linalg.eigvalsh(symmetric_part(M))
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


def normalized_centered_gram(M_centered: np.ndarray) -> np.ndarray:
    G = M_centered @ M_centered.T
    tr = float(np.trace(G))
    if tr <= 1e-12:
        K = M_centered.shape[0]
        return np.zeros((K, K), dtype=np.float64)
    return G / tr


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
    A = symmetric_part(np.asarray(A, dtype=np.float64))
    K = A.shape[0]
    Q = centered_orthonormal_basis(K)
    Ared = symmetric_part(Q.T @ A @ Q)
    vals, vecs = np.linalg.eigh(Ared)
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
        P = project_centered_spectrahedron(rho * Bhat)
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
_NEWS_CACHE = None
_TOKENIZER_CACHE = {}


def _read_txt_lines(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return [line.rstrip("\n") for line in f]


def _sort_label_key(x: str):
    s = str(x).strip()
    if s.isdigit():
        return (0, int(s))
    return (1, s)


def _get_tokenizer(name: str):
    tok = _TOKENIZER_CACHE.get(name)
    if tok is None:
        tok = AutoTokenizer.from_pretrained(name)
        _TOKENIZER_CACHE[name] = tok
    return tok


def _encode_texts(tokenizer, texts, max_len: int):
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def _load_news_cache(data_dir: str):
    global _NEWS_CACHE
    if _NEWS_CACHE is not None:
        return _NEWS_CACHE

    wos_dir = os.path.join(data_dir, CFG.wos_folder_name)
    x_path = os.path.join(wos_dir, "X.txt")
    y_path = os.path.join(wos_dir, "Y.txt")
    yl1_path = os.path.join(wos_dir, "YL1.txt")
    yl2_path = os.path.join(wos_dir, "YL2.txt")
    for p in [x_path, y_path, yl1_path, yl2_path]:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"WOS file not found: {p}")

    x_lines = _read_txt_lines(x_path)
    y_lines = _read_txt_lines(y_path)
    yl1_lines = _read_txt_lines(yl1_path)
    yl2_lines = _read_txt_lines(yl2_path)
    n = len(x_lines)
    if not (len(y_lines) == len(yl1_lines) == len(yl2_lines) == n):
        raise ValueError(
            f"WOS txt length mismatch: X={n}, Y={len(y_lines)}, YL1={len(yl1_lines)}, YL2={len(yl2_lines)}"
        )

    fine_names = sorted(set([str(v).strip() for v in y_lines]), key=_sort_label_key)
    super_names = sorted(set([str(v).strip() for v in yl1_lines]), key=_sort_label_key)
    fine_to_idx = {name: i for i, name in enumerate(fine_names)}
    super_to_idx = {name: i for i, name in enumerate(super_names)}
    y_fine = np.asarray([fine_to_idx[str(v).strip()] for v in y_lines], dtype=np.int64)
    y_super = np.asarray([super_to_idx[str(v).strip()] for v in yl1_lines], dtype=np.int64)

    fine_total_counts = {
        fine_names[i]: int(v)
        for i, v in enumerate(np.bincount(y_fine, minlength=len(fine_names)).tolist())
    }
    super_total_counts = {
        super_names[i]: int(v)
        for i, v in enumerate(np.bincount(y_super, minlength=len(super_names)).tolist())
    }

    global_eligible_fine_classes = sorted(
        [name for name, c in fine_total_counts.items() if int(c) >= int(CFG.min_total_per_class)],
        key=_sort_label_key,
    )
    global_excluded_fine_classes = sorted(
        [name for name, c in fine_total_counts.items() if int(c) < int(CFG.min_total_per_class)],
        key=_sort_label_key,
    )
    global_eligible_fine_ids = np.asarray(
        [fine_to_idx[name] for name in global_eligible_fine_classes],
        dtype=np.int64,
    )
    global_row_mask = np.isin(y_fine, global_eligible_fine_ids)
    global_indices = np.where(global_row_mask)[0].tolist()
    global_texts = [x_lines[i] for i in global_indices]
    global_y_fine = y_fine[global_row_mask]
    global_y_super = y_super[global_row_mask]
    global_y_l2 = [str(yl2_lines[i]).strip() for i in global_indices]
    global_super_to_valid_fine_classes = {}
    global_superclass_surviving_fine_counts = {}
    for s_name in super_names:
        s_id = super_to_idx[s_name]
        s_mask = global_y_super == s_id
        f_ids = np.unique(global_y_fine[s_mask]).tolist()
        f_names = sorted([fine_names[int(i)] for i in f_ids], key=_sort_label_key)
        global_super_to_valid_fine_classes[s_name] = f_names
        global_superclass_surviving_fine_counts[s_name] = int(len(f_names))
    global_valid_superclasses = sorted(
        [s for s, c in global_superclass_surviving_fine_counts.items() if int(c) >= 1],
        key=_sort_label_key,
    )
    global_excluded_superclasses = sorted(
        [s for s, c in global_superclass_surviving_fine_counts.items() if int(c) == 0],
        key=_sort_label_key,
    )

    _NEWS_CACHE = {
        "all_texts": x_lines,
        "y_fine": y_fine,
        "y_super": y_super,
        "y_l2_raw": [str(v).strip() for v in yl2_lines],
        "global_texts": global_texts,
        "global_y_fine": global_y_fine,
        "global_y_super": global_y_super,
        "global_y_l2_raw": global_y_l2,
        "fine_names": fine_names,
        "super_names": super_names,
        "fine_to_idx": fine_to_idx,
        "super_to_idx": super_to_idx,
        "fine_total_counts": fine_total_counts,
        "super_total_counts": super_total_counts,
        "global_fine_counts": fine_total_counts,
        "global_eligible_fine_classes": global_eligible_fine_classes,
        "global_excluded_fine_classes": global_excluded_fine_classes,
        "global_super_to_valid_fine_classes": global_super_to_valid_fine_classes,
        "global_superclass_surviving_fine_counts": global_superclass_surviving_fine_counts,
        "global_valid_superclasses": global_valid_superclasses,
        "global_excluded_superclasses": global_excluded_superclasses,
        "split_names": ["all"],
        "split_sizes": {"all": int(n)},
        "label_col": "Y.txt (fine)",
    }
    return _NEWS_CACHE


def candidate_fine_classes_in_superclasses(cache: dict, selected_superclasses):
    selected_superclasses = [str(x) for x in selected_superclasses]
    valid_super_set = set(cache["global_valid_superclasses"])
    bad = [c for c in selected_superclasses if c not in valid_super_set]
    if bad:
        raise ValueError(
            f"Invalid/empty superclasses (not in global_valid_superclasses): {bad}"
        )
    selected_super_ids = np.asarray(
        [cache["super_to_idx"][c] for c in selected_superclasses], dtype=np.int64
    )
    super_mask = np.isin(cache["global_y_super"], selected_super_ids)
    cand_ids = np.unique(cache["global_y_fine"][super_mask]).tolist()
    return sorted([cache["fine_names"][int(i)] for i in cand_ids], key=_sort_label_key)


def load_dataset_tensors(
    data_dir: str,
    selected_superclasses,
    selected_fine_classes_final,
):
    cache = _load_news_cache(data_dir)
    super_to_idx = cache["super_to_idx"]
    valid_super_set = set(cache["global_valid_superclasses"])
    bad = [c for c in selected_superclasses if c not in valid_super_set]
    if bad:
        raise ValueError(
            f"Invalid/empty superclasses (not in global_valid_superclasses): {bad}"
        )

    selected_superclasses = [str(x) for x in selected_superclasses]
    selected_fine_classes_final = [str(x) for x in selected_fine_classes_final]
    bad_fine = [c for c in selected_fine_classes_final if c not in cache["fine_to_idx"]]
    if bad_fine:
        raise ValueError(f"Unknown fine class names: {bad_fine}")
    selected_super_ids = [int(super_to_idx[c]) for c in selected_superclasses]
    selected_fine_ids_old = [int(cache["fine_to_idx"][c]) for c in selected_fine_classes_final]
    old_to_new = {old: i for i, old in enumerate(selected_fine_ids_old)}

    super_mask = np.isin(cache["global_y_super"], np.asarray(selected_super_ids, dtype=np.int64))
    fine_mask = np.isin(cache["global_y_fine"], np.asarray(selected_fine_ids_old, dtype=np.int64))
    row_mask = super_mask & fine_mask
    row_idx = np.where(row_mask)[0].tolist()
    all_texts = [cache["global_texts"][i] for i in row_idx]
    y_fine_old = cache["global_y_fine"][row_mask]
    yall = torch.tensor([old_to_new[int(v)] for v in y_fine_old.tolist()], dtype=torch.long)

    per_fine_counts = np.bincount(yall.numpy(), minlength=len(selected_fine_classes_final)).tolist()
    required_total = int(CFG.train_per_class + CFG.val_per_class + CFG.test_per_class)
    shortage = []
    for i, c in enumerate(per_fine_counts):
        if int(c) < required_total:
            shortage.append((selected_fine_classes_final[i], int(c), required_total))
    if shortage:
        details = ", ".join([f"{n}: have={h}, need={need}" for n, h, need in shortage])
        raise ValueError(f"Selected fine classes do not satisfy split requirement: {details}")

    tokenizer = _get_tokenizer(CFG.tokenizer_name)

    return {
        "all_texts": all_texts,
        "yall": yall,
        "seq_len": int(CFG.max_seq_len),
        "vocab_size": int(tokenizer.vocab_size),
        "num_classes": int(len(selected_fine_classes_final)),
        "class_names": selected_fine_classes_final,
        "selected_superclasses": selected_superclasses,
        "subset_fine_counts": {
            selected_fine_classes_final[i]: int(per_fine_counts[i])
            for i in range(len(selected_fine_classes_final))
        },
    }


def stratified_fixed_split_indices(
    y: torch.Tensor,
    train_per_class: int,
    val_per_class: int,
    test_per_class: int,
    seed: int,
    class_names=None,
):
    rng = np.random.default_rng(seed)
    y_np = y.cpu().numpy()
    train_idx, val_idx, test_idx = [], [], []
    K = int(y.max().item()) + 1
    shortages = []
    for k in range(K):
        idx = np.where(y_np == k)[0]
        need = int(train_per_class + val_per_class + test_per_class)
        have = int(len(idx))
        if have < need:
            cname = (
                str(class_names[k])
                if class_names is not None and 0 <= k < len(class_names)
                else f"class_{k}"
            )
            shortages.append((int(k), cname, have, need))
            continue
        rng.shuffle(idx)
        val_idx.extend(idx[:val_per_class].tolist())
        train_idx.extend(idx[val_per_class : val_per_class + train_per_class].tolist())
        test_idx.extend(
            idx[
                val_per_class + train_per_class : val_per_class + train_per_class + test_per_class
            ].tolist()
        )
    if shortages:
        details = ", ".join(
            f"{name}(id={k}): have={have}, need={need}"
            for k, name, have, need in shortages
        )
        raise ValueError(
            "Insufficient samples for fixed train/val/test split per class: " + details
        )
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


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


class TensorTextDataset(Dataset):
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, y: torch.Tensor):
        self.input_ids = input_ids.contiguous()
        self.attention_mask = attention_mask.contiguous()
        self.y = y.contiguous()

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        return self.input_ids[idx], self.attention_mask[idx], self.y[idx]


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
# pooled pre-LN Transformer
# ============================================================

class PreLNTransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        h = self.ln1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class PreLNTransformerBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        depth: int,
        d_model: int,
        nhead: int,
        mlp_ratio: int,
        dropout: float,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.embed_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                PreLNTransformerBlock(
                    d_model=d_model,
                    nhead=nhead,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.out_dim = d_model
        self.num_residual_blocks = int(depth)
        self.residual_block_names = [f"block_{i + 1}" for i in range(depth)]
        self.transdef_depth_L = int(depth)
        self.max_seq_len = int(max_seq_len)

    @staticmethod
    def masked_mean(x, attention_mask):
        m = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        s = (x * m).sum(dim=1)
        n = m.sum(dim=1).clamp(min=1.0)
        return s / n

    def forward(self, input_ids, attention_mask, return_feature_dict=False, return_block_features=False):
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        x = self.token_embed(input_ids) + self.pos_embed(pos)
        x = self.embed_drop(x)

        feats = {}
        block_feats = []
        if return_feature_dict:
            feats["stem"] = self.masked_mean(x, attention_mask)

        key_padding_mask = attention_mask == 0
        pooled_by_block = []
        for blk in self.blocks:
            x = blk(x, key_padding_mask=key_padding_mask)
            pooled = self.masked_mean(x, attention_mask)
            pooled_by_block.append(pooled)
            if return_block_features:
                block_feats.append(pooled)

        if len(pooled_by_block) == 0:
            pooled_by_block = [self.masked_mean(x, attention_mask)]

        stage_pos = [0.0, 0.33, 0.66, 1.0]
        stage_idx = [min(int(round((len(pooled_by_block) - 1) * p)), len(pooled_by_block) - 1) for p in stage_pos]

        if return_feature_dict:
            feats["layer1"] = pooled_by_block[stage_idx[0]]
            feats["layer2"] = pooled_by_block[stage_idx[1]]
            feats["layer3"] = pooled_by_block[stage_idx[2]]
            feats["layer4"] = pooled_by_block[stage_idx[3]]

        x = self.final_ln(x)
        penult = self.masked_mean(x, attention_mask)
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
        self,
        num_classes: int,
        vocab_size: int,
        max_seq_len: int,
        model_name: str,
    ):
        super().__init__()
        depth = int(CFG.transformer_depth_options[model_name])
        self.backbone = PreLNTransformerBackbone(
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            depth=depth,
            d_model=CFG.d_model,
            nhead=CFG.nhead,
            mlp_ratio=CFG.mlp_ratio,
            dropout=CFG.dropout,
        )
        self.classifier = nn.Linear(self.backbone.out_dim, num_classes)
        self.layer_names = list(LAYER_NAMES)
        self.num_residual_blocks = int(self.backbone.num_residual_blocks)
        self.residual_block_names = list(self.backbone.residual_block_names)
        self.transdef_depth_L = int(self.backbone.transdef_depth_L)

    def forward(self, input_ids, attention_mask, return_feature_dict=False, return_block_features=False):
        if return_feature_dict and return_block_features:
            penult, feat_dict, block_feats = self.backbone(
                input_ids,
                attention_mask,
                return_feature_dict=True,
                return_block_features=True,
            )
            logits = self.classifier(penult)
            return logits, feat_dict, block_feats
        if return_feature_dict:
            penult, feat_dict = self.backbone(
                input_ids,
                attention_mask,
                return_feature_dict=True,
                return_block_features=False,
            )
            logits = self.classifier(penult)
            return logits, feat_dict
        if return_block_features:
            penult, block_feats = self.backbone(
                input_ids,
                attention_mask,
                return_feature_dict=False,
                return_block_features=True,
            )
            logits = self.classifier(penult)
            return logits, block_feats
        penult = self.backbone(
            input_ids,
            attention_mask,
            return_feature_dict=False,
            return_block_features=False,
        )
        logits = self.classifier(penult)
        return logits


# ============================================================
# Geometry metrics / diagnostics
# ============================================================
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
    within_class_spread = float(np.mean(np.sum(residuals**2, axis=1)))
    between_class_trace = float(np.mean(np.sum(M_centered**2, axis=1)))
    nc1_proxy = float(within_class_spread / (between_class_trace + 1e-12))
    G = normalized_centered_gram(M_centered)
    gram_eigvals = spectrum_desc(G)
    singular_values = np.linalg.svd(M_centered, compute_uv=False)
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
        "etf_defect": float(np.linalg.norm(G - etf_target_gram(K), ord="fro")),
    }


def compute_nc3_and_span_defect(
    penult_features: np.ndarray,
    penult_centered_means: np.ndarray,
    classifier_weight: np.ndarray,
):
    H = np.asarray(penult_features, dtype=np.float64)
    M = np.asarray(penult_centered_means, dtype=np.float64)
    W = np.asarray(classifier_weight, dtype=np.float64)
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
    V = Vt[:r].T
    Pi = V @ V.T
    I = np.eye(Pi.shape[0], dtype=np.float64)
    W_off = Wc @ (I - Pi)
    span_defect_raw = float(
        np.linalg.norm(W_off, ord="fro") / (np.linalg.norm(Wc, ord="fro") + 1e-12)
    )
    Hc = H - H.mean(axis=0, keepdims=True)
    Sigma = (Hc.T @ Hc) / max(Hc.shape[0], 1)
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
    for input_ids, attention_mask, yb in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        y_np = yb.detach().cpu().numpy()
        _, _, block_feats = model(
            input_ids,
            attention_mask,
            return_feature_dict=True,
            return_block_features=True,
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
    for input_ids, attention_mask, yb in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        logits, feat_dict = model(input_ids, attention_mask, return_feature_dict=True)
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
    for input_ids, attention_mask, yb in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        yb = yb.to(device)
        penult = model.backbone(input_ids, attention_mask)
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
        vocab_size=CFG.vocab_size,
        max_seq_len=CFG.seq_len,
        model_name=CFG.model_name,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(CFG.use_amp and device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history_full = []
    history_compact = []
    epoch_bar = tqdm(
        range(1, CFG.max_epochs + 1),
        desc=f"wos:{CFG.model_name} hard_ce",
        leave=True,
    )
    for epoch in epoch_bar:
        model.train()
        running_loss_sum = 0.0
        running_correct = 0
        running_total = 0
        for input_ids, attention_mask, yb in train_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                with torch.amp.autocast(device_type="cuda", enabled=True):
                    logits = model(input_ids, attention_mask)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(input_ids, attention_mask)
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
        term_wc_ratio = float(epoch_metrics["layers"]["penult"]["wc_ratio"])
        term_span_def = float(epoch_metrics["penult_readout"]["span_defect"])
        term_trans_def = float(epoch_metrics["transdef"]["mean"])
        term_stat_def = float(epoch_metrics["stationarity"]["readout_stationarity"])
        epoch_bar.set_postfix(
            {
                "tr": f"{epoch_metrics['train_acc']:.3f}",
                "va": f"{epoch_metrics['val_acc']:.3f}",
                "te": f"{epoch_metrics['test_acc']:.3f}",
                "wc_ratio": f"{term_wc_ratio:.3f}",
                "span": f"{term_span_def:.3f}",
                "trans": (
                    f"{term_trans_def:.3f}"
                    if np.isfinite(term_trans_def)
                    else "nan"
                ),
                "stat": f"{term_stat_def:.4f}",
                "T": f"{epoch_metrics['temperature']:.3f}",
                "bdef": f"{epoch_metrics['empirical_Bhat']['bayes_defect']:.3f}",
                "rho": f"{epoch_metrics['empirical_Bhat']['rho']:.2f}",
                "bmode": epoch_metrics["bhat_mode"],
            }
        )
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



def build_summary_row(
    run_idx: int,
    selected_superclasses,
    active_fine_classes,
    run_seed: int,
    run: dict,
):
    final_ep = run["final_metrics"]

    proj_mat = np.asarray(final_ep["empirical_Bhat"]["proj_rho_Bhat"], dtype=np.float64)
    proj_eigs = spectrum_desc(proj_mat)
    etf_mat = etf_target_gram(CFG.num_classes)

    return {
        "run_idx": run_idx,
        "superclass_count": int(len(selected_superclasses)),
        "selected_superclasses": "|".join([str(x) for x in selected_superclasses]),
        "class_count": int(len(active_fine_classes)),
        "active_fine_classes": "|".join([str(x) for x in active_fine_classes]),
        "run_seed": run_seed,
        "dataset_name": CFG.wos_folder_name.lower(),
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


def build_run_items_with_resampling(cache: dict, cfg: Config):
    eligible_fine_pool = sorted(list(cache["global_eligible_fine_classes"]), key=_sort_label_key)
    if len(eligible_fine_pool) < int(cfg.target_num_classes):
        raise ValueError(
            f"target_num_classes={cfg.target_num_classes} exceeds eligible fine-class pool "
            f"size={len(eligible_fine_pool)} after global cutoff."
        )
    rng = np.random.default_rng(cfg.seed)
    required_total = int(cfg.train_per_class + cfg.val_per_class + cfg.test_per_class)
    run_specs = []
    attempts_by_run = {}

    fine_to_super = {}
    for fine_id, super_id in zip(cache["y_fine"].tolist(), cache["y_super"].tolist()):
        fine_name = cache["fine_names"][int(fine_id)]
        super_name = cache["super_names"][int(super_id)]
        fine_to_super.setdefault(fine_name, super_name)

    for run_idx in range(int(cfg.num_runs)):
        attempts = 0
        max_attempts = 5000
        accepted = False
        while not accepted:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(
                    f"Failed to sample a valid class set for run={run_idx + 1}. "
                    f"target_num_classes={cfg.target_num_classes}, min_total_per_class={cfg.min_total_per_class}"
                )
            selected_fine = sorted(
                rng.choice(
                    eligible_fine_pool, size=int(cfg.target_num_classes), replace=False
                ).tolist(),
                key=_sort_label_key,
            )
            selected_fine_ids = np.asarray(
                [cache["fine_to_idx"][c] for c in selected_fine], dtype=np.int64
            )
            row_mask = np.isin(cache["global_y_fine"], selected_fine_ids)
            ys = cache["global_y_fine"][row_mask]
            local_counts = {
                name: int(np.sum(ys == cache["fine_to_idx"][name])) for name in selected_fine
            }
            if any(v < required_total for v in local_counts.values()):
                continue
            selected_superclasses = sorted(
                list({fine_to_super[name] for name in selected_fine}),
                key=_sort_label_key,
            )
            candidate_fine = candidate_fine_classes_in_superclasses(cache, selected_superclasses)
            run_specs.append(
                {
                    "superclass_count": int(len(selected_superclasses)),
                    "selected_superclasses": selected_superclasses,
                    "candidate_fine_classes_in_selected_superclasses": candidate_fine,
                    "selected_fine_classes_final": selected_fine,
                    "local_fine_counts_for_selected": local_counts,
                }
            )
            accepted = True
        attempts_by_run[str(run_idx + 1)] = int(attempts)

    run_count_by_superclass = {}
    for spec in run_specs:
        sc = int(spec["superclass_count"])
        run_count_by_superclass[sc] = int(run_count_by_superclass.get(sc, 0) + 1)
    return run_specs, run_count_by_superclass, attempts_by_run



def main(cli_args=None):
    global CFG
    CFG = parse_args(CFG, cli_args=cli_args)
    set_seed(CFG.seed)
    device = get_device()
    print("Torch:", torch.__version__)
    print("device:", device)
    print("dataset:", CFG.wos_folder_name, "(local txt)")
    print("model:", CFG.model_name)
    print("data_dir:", CFG.data_dir)
    print("wos_folder_name:", CFG.wos_folder_name)
    print("tokenizer:", CFG.tokenizer_name)
    print("max_seq_len:", CFG.max_seq_len)
    print("target_num_classes:", CFG.target_num_classes)
    print("min_total_per_class:", CFG.min_total_per_class)
    print("train_per_class:", CFG.train_per_class)
    print("val_per_class:", CFG.val_per_class)
    print("test_per_class:", CFG.test_per_class)
    print("bhat_split:", CFG.bhat_split)
    print("use_bhat_calibration:", CFG.use_bhat_calibration)
    print("num_runs:", CFG.num_runs)
    print("note: seq_len/vocab_size/num_classes are auto-resolved from dataset")

    base_outdir = Path(CFG.outdir)
    base_outdir.mkdir(parents=True, exist_ok=True)
    with open(base_outdir / "config.json", "w") as f:
        json.dump(asdict(CFG), f, indent=2)

    cache = _load_news_cache(CFG.data_dir)
    print("dataset_splits:", cache["split_names"])
    print("dataset_split_sizes:", cache["split_sizes"])
    print("label_column (primary):", cache["label_col"])
    print("num_superclasses (YL1 raw):", len(cache["super_names"]))
    print("num_fine_classes (Y):", len(cache["fine_names"]))
    required_total = int(CFG.train_per_class + CFG.val_per_class + CFG.test_per_class)
    fine_total_counts = dict(cache["global_fine_counts"])
    global_excluded_fine_classes = list(cache["global_excluded_fine_classes"])
    global_eligible_fine_classes = list(cache["global_eligible_fine_classes"])
    raw_superclasses = sorted(list(cache["super_names"]), key=_sort_label_key)
    global_valid_superclasses = list(cache["global_valid_superclasses"])
    global_excluded_superclasses = list(cache["global_excluded_superclasses"])
    global_superclass_surviving_fine_counts = dict(
        cache["global_superclass_surviving_fine_counts"]
    )
    print(f"global fine-class cutoff: count >= {CFG.min_total_per_class}")
    print(f"global excluded fine classes: {global_excluded_fine_classes}")
    print(f"global eligible fine classes: {len(global_eligible_fine_classes)}")
    print(f"raw superclass candidates (YL1): {raw_superclasses}")
    print(f"global valid superclasses: {global_valid_superclasses}")
    print(f"global excluded superclasses (empty after cutoff): {global_excluded_superclasses}")
    print(
        "global superclass surviving fine counts:",
        global_superclass_surviving_fine_counts,
    )

    run_specs, run_count_by_superclass, attempts_by_run = build_run_items_with_resampling(
        cache, CFG
    )
    print("run_count_by_superclass (observed):", run_count_by_superclass)
    print("sampling attempts by run:", attempts_by_run)
    with open(base_outdir / "sampled_superclass_sets.json", "w") as f:
        json.dump(
            {
                "sampling_mode": "random_fine_class_sets",
                "run_count_by_superclass": {
                    str(k): int(v) for k, v in run_count_by_superclass.items()
                },
                "sampling_attempts_by_run": {
                    str(k): int(v) for k, v in attempts_by_run.items()
                },
                "target_num_classes": int(CFG.target_num_classes),
                "cutoff_min_total_per_class": int(CFG.min_total_per_class),
                "required_per_class": {
                    "train_per_class": int(CFG.train_per_class),
                    "val_per_class": int(CFG.val_per_class),
                    "test_per_class": int(CFG.test_per_class),
                },
                "wos_label_files": {
                    "text": "X.txt",
                    "fine": "Y.txt",
                    "superclass": "YL1.txt",
                    "yl2_loaded_for_reference": "YL2.txt",
                },
                "raw_superclass_candidates": raw_superclasses,
                "global_valid_superclasses": global_valid_superclasses,
                "global_excluded_superclasses": global_excluded_superclasses,
                "global_super_to_valid_fine_classes": cache["global_super_to_valid_fine_classes"],
                "global_superclass_surviving_fine_counts": global_superclass_surviving_fine_counts,
                "superclass_total_counts": cache["super_total_counts"],
                "global_fine_counts": fine_total_counts,
                "global_excluded_fine_classes": global_excluded_fine_classes,
                "global_eligible_fine_classes": global_eligible_fine_classes,
                "sampled_superclass_sets": [
                    r["selected_superclasses"] for r in run_specs
                ],
                "sampled_run_specs": run_specs,
            },
            f,
            indent=2,
        )

    summaries = []
    run_items = []
    for run_idx, spec in enumerate(run_specs, start=1):
        run_seed = CFG.seed + run_idx * 1000
        run_name = f"run_{run_idx:03d}_sc{int(spec['superclass_count'])}"
        run_items.append(
            {
                "run_idx": int(run_idx),
                "run_seed": int(run_seed),
                "run_name": run_name,
                "superclass_count": int(spec["superclass_count"]),
                "selected_superclasses": list(spec["selected_superclasses"]),
                "candidate_fine_classes_in_selected_superclasses": list(
                    spec["candidate_fine_classes_in_selected_superclasses"]
                ),
                "selected_fine_classes_final": list(spec["selected_fine_classes_final"]),
            }
        )

    run_bar = tqdm(run_items, total=len(run_items), desc="runs", leave=True)
    for item in run_bar:
        run_idx = int(item["run_idx"])
        run_seed = int(item["run_seed"])
        run_name = str(item["run_name"])
        selected_superclasses = list(item["selected_superclasses"])
        candidate_fine_classes = list(item["candidate_fine_classes_in_selected_superclasses"])
        selected_fine_classes_final = list(item["selected_fine_classes_final"])
        run_bar.set_postfix_str(run_name)
        run_outdir = base_outdir / run_name
        run_outdir.mkdir(parents=True, exist_ok=True)
        print(f"\n========== RUN {run_idx}/{len(run_items)} ==========")
        print("selected superclasses (YL1):", list(selected_superclasses))
        print("candidate fine classes in selected superclasses:", candidate_fine_classes)
        print("selected fine classes final:", selected_fine_classes_final)

        ds_pack = load_dataset_tensors(
            CFG.data_dir,
            list(selected_superclasses),
            list(selected_fine_classes_final),
        )
        all_texts, yall = (ds_pack["all_texts"], ds_pack["yall"])

        apply_dataset_runtime_config(CFG, ds_pack)
        if int(CFG.num_classes) != int(CFG.target_num_classes):
            raise RuntimeError(
                f"final_num_classes must be {CFG.target_num_classes}, got {CFG.num_classes}"
            )
        print(
            f"resolved input spec: seq_len={CFG.seq_len}, vocab_size={CFG.vocab_size}, num_classes={CFG.num_classes}"
        )
        print("active fine classes (Y):", ds_pack["class_names"])

        train_idx, val_idx, test_idx = stratified_fixed_split_indices(
            yall,
            CFG.train_per_class,
            CFG.val_per_class,
            CFG.test_per_class,
            run_seed,
            class_names=ds_pack["class_names"],
        )
        train_texts = [all_texts[int(i)] for i in train_idx.tolist()]
        val_texts = [all_texts[int(i)] for i in val_idx.tolist()]
        test_texts = [all_texts[int(i)] for i in test_idx.tolist()]
        tokenizer = _get_tokenizer(CFG.tokenizer_name)
        X_train_ids, X_train_mask = _encode_texts(tokenizer, train_texts, CFG.max_seq_len)
        X_val_ids, X_val_mask = _encode_texts(tokenizer, val_texts, CFG.max_seq_len)
        Xte_ids, Xte_mask = _encode_texts(tokenizer, test_texts, CFG.max_seq_len)
        geom_idx = stratified_subset_indices(yall[train_idx], CFG.train_geom_per_class, run_seed + 1)

        y_train = yall[train_idx]
        y_val = yall[val_idx]
        yte = yall[test_idx]

        X_train_geom_ids = X_train_ids[geom_idx]
        X_train_geom_mask = X_train_mask[geom_idx]
        y_train_geom = y_train[geom_idx]

        print("train:", tuple(X_train_ids.shape), tuple(y_train.shape))
        print("val  :", tuple(X_val_ids.shape), tuple(y_val.shape))
        print("test :", tuple(Xte_ids.shape), tuple(yte.shape))
        print("train-geom subset:", tuple(X_train_geom_ids.shape), tuple(y_train_geom.shape))
        train_counts = np.bincount(y_train.cpu().numpy(), minlength=CFG.num_classes).tolist()
        val_counts = np.bincount(y_val.cpu().numpy(), minlength=CFG.num_classes).tolist()
        test_counts = np.bincount(yte.cpu().numpy(), minlength=CFG.num_classes).tolist()
        print("per-class train counts:", train_counts)
        print("per-class val counts  :", val_counts)
        print("per-class test counts :", test_counts)

        train_ds = TensorTextDataset(X_train_ids, X_train_mask, y_train)
        val_ds = TensorTextDataset(X_val_ids, X_val_mask, y_val)
        test_ds = TensorTextDataset(Xte_ids, Xte_mask, yte)
        train_geom_ds = TensorTextDataset(X_train_geom_ids, X_train_geom_mask, y_train_geom)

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
                    "dataset_name": CFG.wos_folder_name.lower(),
                    "run_idx": run_idx,
                    "run_seed": run_seed,
                    "raw_superclass_candidates": raw_superclasses,
                    "global_valid_superclasses": global_valid_superclasses,
                    "global_excluded_superclasses": global_excluded_superclasses,
                    "global_superclass_surviving_fine_counts": global_superclass_surviving_fine_counts,
                    "global_fine_counts": cache["global_fine_counts"],
                    "global_excluded_fine_classes": global_excluded_fine_classes,
                    "global_eligible_fine_classes": global_eligible_fine_classes,
                    "selected_superclasses": list(selected_superclasses),
                    "superclass_count": int(len(selected_superclasses)),
                    "candidate_fine_classes_in_selected_superclasses": candidate_fine_classes,
                    "selected_fine_classes_final": selected_fine_classes_final,
                    "selected_fine_class_count": int(len(selected_fine_classes_final)),
                    "final_num_classes": int(CFG.num_classes),
                    "active_fine_classes": ds_pack["class_names"],
                    "active_fine_class_count": int(len(ds_pack["class_names"])),
                    "subset_fine_counts_selected": ds_pack["subset_fine_counts"],
                    "split_counts_per_class": {
                        "train_per_class": int(CFG.train_per_class),
                        "val_per_class": int(CFG.val_per_class),
                        "test_per_class": int(CFG.test_per_class),
                    },
                    "realized_per_class_counts": {
                        "train": [int(v) for v in train_counts],
                        "val": [int(v) for v in val_counts],
                        "test": [int(v) for v in test_counts],
                    },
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
            selected_superclasses,
            ds_pack["class_names"],
            run_seed,
            run,
        )
        summary["global_fine_counts"] = json.dumps(cache["global_fine_counts"], ensure_ascii=False)
        summary["global_excluded_fine_classes"] = "|".join(global_excluded_fine_classes)
        summary["global_eligible_fine_classes"] = "|".join(global_eligible_fine_classes)
        summary["selected_superclasses"] = "|".join(selected_superclasses)
        summary["candidate_fine_classes_in_selected_superclasses"] = "|".join(candidate_fine_classes)
        summary["selected_fine_classes_final"] = "|".join(selected_fine_classes_final)
        summary["selected_fine_class_count"] = int(len(selected_fine_classes_final))
        summary["final_num_classes"] = int(CFG.num_classes)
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
    print(f"Sampled class sets JSON: {sampled_sets_path}")
    print(f"Cross-run stats JSON: {cross_run_stats_path}")
    print(f"Zipped results: {zip_path}")
    return zip_path


if __name__ == "__main__":
    main()
