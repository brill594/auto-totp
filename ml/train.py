"""Train, compare, and export lightweight offline OTP candidate classifiers.

Trains and compares three ML models + Phase 1 Heuristic baseline on the
template-family-split multilingual dataset:
  1. heuristic_baseline (CandidateScorer.kt mirror)
  2. logistic_regression (L2-regularized Newton-Raphson / IRLS)
  3. gbdt (2nd-order CART Gradient Boosted Decision Trees, binary log-loss)
  4. tiny_mlp (24 -> 16 -> 1 ReLU/Sigmoid MLP with Adam + L2)

Exports:
  - ml/artifacts/otp_scorer_model.json (< 200 KB, pure-Kotlin-ready JSON)
  - ml/artifacts/eval_report.json (comprehensive metrics + per-category FPR + latency)

Pure Python 3 standard library (zero external dependencies).
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from dataset_gen import DatasetRecord, generate_dataset, summarize_dataset
from featurizer import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    CandidateGenerator,
    HeuristicCandidateScorer,
    OtpCandidate,
    extract_otp,
    score_exported_model,
    sigmoid,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_OUT_PATH = ARTIFACTS_DIR / "otp_scorer_model.json"
REPORT_OUT_PATH = ARTIFACTS_DIR / "eval_report.json"

NUM_FEATURES = len(FEATURE_NAMES)


@dataclass
class CandidateRow:
    record_index: int
    features: List[float]
    label: int  # 1 if exact target OTP, 0 otherwise
    code: str


def build_split_data(
    records: Sequence[DatasetRecord],
    gen: CandidateGenerator,
) -> Tuple[List[List[float]], List[int], List[List[OtpCandidate]]]:
    """Generate Stage-1 candidates for every record and build candidate-level X, y."""
    X: List[List[float]] = []
    y: List[int] = []
    per_record_cands: List[List[OtpCandidate]] = []

    for rec in records:
        cands = gen.generate(rec.message)
        per_record_cands.append(cands)
        for cand in cands:
            label = 1 if (rec.is_positive and cand.code == rec.expected_code) else 0
            X.append(cand.features.to_float_list())
            y.append(label)

    return X, y, per_record_cands


# ---------------------------------------------------------------------------
# Feature standardization helpers
# ---------------------------------------------------------------------------

def fit_standardizer(X: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    n = len(X)
    d = len(X[0])
    means = [0.0] * d
    for row in X:
        for j in range(d):
            means[j] += row[j]
    means = [m / n for m in means]

    stds = [0.0] * d
    for row in X:
        for j in range(d):
            diff = row[j] - means[j]
            stds[j] += diff * diff
    stds = [max(math.sqrt(s / n), 1e-6) for s in stds]
    return means, stds


def apply_standardizer(
    X: Sequence[Sequence[float]],
    means: Sequence[float],
    stds: Sequence[float],
) -> List[List[float]]:
    d = len(means)
    return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]


# ---------------------------------------------------------------------------
# Model 1: L2-Regularized Logistic Regression (Exact Newton-Raphson / IRLS)
# ---------------------------------------------------------------------------

def _solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Gaussian elimination with partial pivoting for small dense systems (<= 30x30)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[pivot] = M[pivot], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            diag = 1e-12
        inv_diag = 1.0 / diag
        for j in range(col, n + 1):
            M[col][j] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                M[r][j] -= factor * M[col][j]
    return [M[i][n] for i in range(n)]


def train_logistic_regression(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    l2: float = 2.0,
    max_iter: int = 25,
) -> Dict[str, object]:
    means, stds = fit_standardizer(X_train)
    Xn = apply_standardizer(X_train, means, stds)
    n = len(Xn)
    d = len(means)
    # Parameter vector theta = [w_0, ..., w_{d-1}, bias]
    p_dim = d + 1
    theta = [0.0] * p_dim

    for _ in range(max_iter):
        grad = [0.0] * p_dim
        H = [[0.0] * p_dim for _ in range(p_dim)]

        for i in range(n):
            row = Xn[i]
            z = theta[d]
            for j in range(d):
                z += theta[j] * row[j]
            prob = sigmoid(z)
            err = prob - y_train[i]
            w = max(prob * (1.0 - prob), 1e-6)

            for j in range(d):
                rj = row[j]
                grad[j] += err * rj
                wrj = w * rj
                Hj = H[j]
                for k in range(j, d):
                    Hj[k] += wrj * row[k]
                Hj[d] += wrj
            grad[d] += err
            H[d][d] += w

        # Symmetrize Hessian & add L2 penalty (weights only, not bias)
        for j in range(d):
            grad[j] += l2 * theta[j]
            H[j][j] += l2
            for k in range(j + 1, p_dim):
                H[k][j] = H[j][k]
        H[d][d] += 1e-6

        step = _solve_linear_system(H, grad)
        max_delta = 0.0
        for j in range(p_dim):
            theta[j] -= step[j]
            if abs(step[j]) > max_delta:
                max_delta = abs(step[j])
        if max_delta < 1e-6:
            break

    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "model_type": "logistic_regression",
        "threshold": 0.5,
        "l2": l2,
        "mean": [round(m, 6) for m in means],
        "std": [round(s, 6) for s in stds],
        "weights": [round(w, 6) for w in theta[:d]],
        "bias": round(theta[d], 6),
    }


# ---------------------------------------------------------------------------
# Model 2: 2nd-Order Gradient Boosted Decision Trees (Binary Log-Loss)
# ---------------------------------------------------------------------------

def _precompute_feature_bins(
    X: Sequence[Sequence[float]],
    max_bins: int = 32,
) -> List[List[float]]:
    """Compute candidate split thresholds per feature."""
    d = len(X[0])
    bins: List[List[float]] = []
    for j in range(d):
        vals = sorted({row[j] for row in X})
        if len(vals) <= 1:
            bins.append([])
        elif len(vals) <= max_bins:
            bins.append([(vals[k] + vals[k + 1]) * 0.5 for k in range(len(vals) - 1)])
        else:
            step = (len(vals) - 1) / float(max_bins)
            selected = [vals[int(round(k * step))] for k in range(max_bins + 1)]
            uniq = sorted(set(selected))
            bins.append([(uniq[k] + uniq[k + 1]) * 0.5 for k in range(len(uniq) - 1)])
    return bins


def _fit_cart_tree(
    X_cols: Sequence[Sequence[float]],
    grad: Sequence[float],
    hess: Sequence[float],
    bins: Sequence[Sequence[float]],
    indices: List[int],
    feature_subset: Sequence[int],
    max_depth: int,
    reg_lambda: float,
    min_child_hess: float,
    min_gain: float,
) -> Dict[str, List[object]]:
    """Fit a single exact 2nd-order CART tree and pack it as compact flat arrays."""
    feat_arr: List[int] = []
    thresh_arr: List[float] = []
    left_arr: List[int] = []
    right_arr: List[int] = []
    val_arr: List[float] = []

    def build(node_indices: List[int], depth: int) -> int:
        node_id = len(feat_arr)
        G = sum(grad[i] for i in node_indices)
        H = sum(hess[i] for i in node_indices)
        leaf_val = -G / (H + reg_lambda)

        feat_arr.append(-1)
        thresh_arr.append(0.0)
        left_arr.append(-1)
        right_arr.append(-1)
        val_arr.append(round(leaf_val, 5))

        if depth >= max_depth or len(node_indices) < 4 or H < 2.0 * min_child_hess:
            return node_id

        parent_score = (G * G) / (H + reg_lambda)
        best_gain = min_gain
        best_feat = -1
        best_thresh = 0.0

        for j in feature_subset:
            thresholds = bins[j]
            if not thresholds:
                continue
            col = X_cols[j]
            if len(thresholds) == 1:
                # Fast path for binary features (21 of 24 features!)
                thr = thresholds[0]
                g_l = 0.0
                h_l = 0.0
                for idx in node_indices:
                    if col[idx] <= thr:
                        g_l += grad[idx]
                        h_l += hess[idx]
                h_r = H - h_l
                if h_l >= min_child_hess and h_r >= min_child_hess:
                    g_r = G - g_l
                    gain = 0.5 * (
                        (g_l * g_l) / (h_l + reg_lambda)
                        + (g_r * g_r) / (h_r + reg_lambda)
                        - parent_score
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = j
                        best_thresh = thr
            else:
                # Histogram bucket pass for continuous/ordinal features
                nb = len(thresholds) + 1
                g_bins = [0.0] * nb
                h_bins = [0.0] * nb
                # Binary search bucket for each index
                for idx in node_indices:
                    v = col[idx]
                    lo, hi = 0, len(thresholds)
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if v <= thresholds[mid]:
                            hi = mid
                        else:
                            lo = mid + 1
                    g_bins[lo] += grad[idx]
                    h_bins[lo] += hess[idx]
                g_l = 0.0
                h_l = 0.0
                for b_idx, thr in enumerate(thresholds):
                    g_l += g_bins[b_idx]
                    h_l += h_bins[b_idx]
                    h_r = H - h_l
                    if h_l < min_child_hess or h_r < min_child_hess:
                        continue
                    g_r = G - g_l
                    gain = 0.5 * (
                        (g_l * g_l) / (h_l + reg_lambda)
                        + (g_r * g_r) / (h_r + reg_lambda)
                        - parent_score
                    )
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = j
                        best_thresh = thr

        if best_feat < 0:
            return node_id

        col = X_cols[best_feat]
        left_idx = [idx for idx in node_indices if col[idx] <= best_thresh]
        right_idx = [idx for idx in node_indices if col[idx] > best_thresh]
        if not left_idx or not right_idx:
            return node_id

        feat_arr[node_id] = best_feat
        thresh_arr[node_id] = round(best_thresh, 5)
        left_id = build(left_idx, depth + 1)
        right_id = build(right_idx, depth + 1)
        left_arr[node_id] = left_id
        right_arr[node_id] = right_id
        return node_id

    build(indices, 0)
    return {
        "feature": feat_arr,
        "threshold": thresh_arr,
        "left": left_arr,
        "right": right_arr,
        "value": val_arr,
    }


def _predict_tree(tree: Dict[str, List[object]], row: Sequence[float]) -> float:
    feat = tree["feature"]
    thresh = tree["threshold"]
    left = tree["left"]
    right = tree["right"]
    val = tree["value"]
    node = 0
    while feat[node] >= 0:  # type: ignore[operator]
        if row[feat[node]] <= thresh[node]:  # type: ignore[index,operator]
            node = left[node]  # type: ignore[assignment]
        else:
            node = right[node]  # type: ignore[assignment]
    return float(val[node])  # type: ignore[arg-type]


def train_gbdt(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    n_trees: int = 50,
    max_depth: int = 4,
    learning_rate: float = 0.14,
    reg_lambda: float = 2.0,
    min_child_hess: float = 1.5,
    min_gain: float = 0.05,
    subsample: float = 0.85,
    colsample_bytree: float = 0.70,
    seed: int = 42,
) -> Dict[str, object]:
    rng = random.Random(seed)
    n = len(X_train)
    d = len(X_train[0])
    X_cols = [[X_train[i][j] for i in range(n)] for j in range(d)]
    bins = _precompute_feature_bins(X_train)

    pos_rate = sum(y_train) / float(max(n, 1))
    pos_rate = min(max(pos_rate, 1e-4), 1.0 - 1e-4)
    base_score = math.log(pos_rate / (1.0 - pos_rate))

    raw_preds = [base_score] * n
    all_indices = list(range(n))
    all_features = list(range(d))
    col_k = max(4, int(round(d * colsample_bytree)))
    trees: List[Dict[str, List[object]]] = []

    for _ in range(n_trees):
        grad = [0.0] * n
        hess = [0.0] * n
        for i in range(n):
            p = sigmoid(raw_preds[i])
            grad[i] = p - y_train[i]
            hess[i] = max(p * (1.0 - p), 1e-5)

        if subsample < 1.0:
            sub_n = max(64, int(n * subsample))
            step_idx = rng.sample(all_indices, sub_n)
        else:
            step_idx = all_indices

        feat_sub = rng.sample(all_features, col_k) if col_k < d else all_features

        tree = _fit_cart_tree(
            X_cols=X_cols,
            grad=grad,
            hess=hess,
            bins=bins,
            indices=step_idx,
            feature_subset=feat_sub,
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            min_child_hess=min_child_hess,
            min_gain=min_gain,
        )
        # Stop early if tree did not split at all (single leaf with negligible gain)
        if len(tree["feature"]) == 1 and abs(float(tree["value"][0])) < 1e-4:  # type: ignore[arg-type]
            break
        trees.append(tree)
        for i in range(n):
            raw_preds[i] += learning_rate * _predict_tree(tree, X_train[i])

    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "model_type": "gbdt",
        "threshold": 0.5,
        "base_score": round(base_score, 6),
        "learning_rate": round(learning_rate, 5),
        "max_depth": max_depth,
        "n_trees": len(trees),
        "trees": trees,
    }


# ---------------------------------------------------------------------------
# Model 3: Tiny MLP (24 -> 16 -> 1, ReLU + Sigmoid, Adam + L2)
# ---------------------------------------------------------------------------

def train_tiny_mlp(
    X_train: Sequence[Sequence[float]],
    y_train: Sequence[int],
    X_val: Sequence[Sequence[float]],
    y_val: Sequence[int],
    hidden_dim: int = 16,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 0.015,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    rng = random.Random(seed)
    means, stds = fit_standardizer(X_train)
    Xn = apply_standardizer(X_train, means, stds)
    Xv = apply_standardizer(X_val, means, stds)

    n = len(Xn)
    d = len(means)
    h = hidden_dim

    scale1 = math.sqrt(2.0 / d)
    scale2 = math.sqrt(1.0 / h)
    w1 = [[rng.gauss(0.0, scale1) for _ in range(d)] for _ in range(h)]
    b1 = [0.0] * h
    w2 = [rng.gauss(0.0, scale2) for _ in range(h)]
    b2 = 0.0

    # Adam state
    m_w1 = [[0.0] * d for _ in range(h)]
    v_w1 = [[0.0] * d for _ in range(h)]
    m_b1 = [0.0] * h
    v_b1 = [0.0] * h
    m_w2 = [0.0] * h
    v_w2 = [0.0] * h
    m_b2 = 0.0
    v_b2 = 0.0

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    order = list(range(n))

    best_val_loss = float("inf")
    best_weights = ([row[:] for row in w1], b1[:], w2[:], b2)

    for epoch in range(epochs):
        rng.shuffle(order)
        cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * epoch / epochs)))
        cur_lr = max(cur_lr, 1e-4)

        for start in range(0, n, batch_size):
            batch_idx = order[start : start + batch_size]
            bsz = float(len(batch_idx))
            gw1 = [[0.0] * d for _ in range(h)]
            gb1 = [0.0] * h
            gw2 = [0.0] * h
            gb2 = 0.0

            for idx in batch_idx:
                row = Xn[idx]
                hid = [0.0] * h
                logit = b2
                for j in range(h):
                    s = b1[j]
                    wj = w1[j]
                    for k in range(d):
                        s += wj[k] * row[k]
                    if s > 0.0:
                        hid[j] = s
                        logit += s * w2[j]
                pred = sigmoid(logit)
                dl = pred - y_train[idx]
                gb2 += dl
                for j in range(h):
                    if hid[j] > 0.0:
                        gw2[j] += dl * hid[j]
                        dh = dl * w2[j]
                        gb1[j] += dh
                        gw1j = gw1[j]
                        for k in range(d):
                            gw1j[k] += dh * row[k]

            step += 1
            b1_corr = 1.0 - beta1**step
            b2_corr = 1.0 - beta2**step
            inv_bsz = 1.0 / bsz

            # Update output layer
            g = gb2 * inv_bsz
            m_b2 = beta1 * m_b2 + (1.0 - beta1) * g
            v_b2 = beta2 * v_b2 + (1.0 - beta2) * (g * g)
            b2 -= cur_lr * (m_b2 / b1_corr) / (math.sqrt(v_b2 / b2_corr) + eps)

            for j in range(h):
                g = gw2[j] * inv_bsz + weight_decay * w2[j]
                m_w2[j] = beta1 * m_w2[j] + (1.0 - beta1) * g
                v_w2[j] = beta2 * v_w2[j] + (1.0 - beta2) * (g * g)
                w2[j] -= cur_lr * (m_w2[j] / b1_corr) / (math.sqrt(v_w2[j] / b2_corr) + eps)

                g = gb1[j] * inv_bsz
                m_b1[j] = beta1 * m_b1[j] + (1.0 - beta1) * g
                v_b1[j] = beta2 * v_b1[j] + (1.0 - beta2) * (g * g)
                b1[j] -= cur_lr * (m_b1[j] / b1_corr) / (math.sqrt(v_b1[j] / b2_corr) + eps)

                wj = w1[j]
                gw1j = gw1[j]
                mw1j = m_w1[j]
                vw1j = v_w1[j]
                for k in range(d):
                    g = gw1j[k] * inv_bsz + weight_decay * wj[k]
                    mw1j[k] = beta1 * mw1j[k] + (1.0 - beta1) * g
                    vw1j[k] = beta2 * vw1j[k] + (1.0 - beta2) * (g * g)
                    wj[k] -= cur_lr * (mw1j[k] / b1_corr) / (math.sqrt(vw1j[k] / b2_corr) + eps)

        # Validation log-loss check
        val_loss = 0.0
        for idx, row in enumerate(Xv):
            logit = b2
            for j in range(h):
                s = b1[j]
                wj = w1[j]
                for k in range(d):
                    s += wj[k] * row[k]
                if s > 0.0:
                    logit += s * w2[j]
            p = min(max(sigmoid(logit), 1e-7), 1.0 - 1e-7)
            yi = y_val[idx]
            val_loss -= yi * math.log(p) + (1 - yi) * math.log(1.0 - p)
        val_loss /= max(len(Xv), 1)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = ([row[:] for row in w1], b1[:], w2[:], b2)

    bw1, bb1, bw2, bb2 = best_weights
    return {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "model_type": "mlp",
        "threshold": 0.5,
        "hidden_dim": h,
        "mean": [round(m, 6) for m in means],
        "std": [round(s, 6) for s in stds],
        "w1": [[round(v, 5) for v in row] for row in bw1],
        "b1": [round(v, 5) for v in bb1],
        "w2": [round(v, 5) for v in bw2],
        "b2": round(bb2, 5),
    }


# ---------------------------------------------------------------------------
# Evaluation & Threshold Calibration
# ---------------------------------------------------------------------------

def compute_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    pairs = sorted(zip(y_score, y_true), key=lambda t: t[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)


def evaluate_model(
    records: Sequence[DatasetRecord],
    per_record_cands: Sequence[Sequence[OtpCandidate]],
    score_fn,
    threshold: float,
) -> Dict[str, object]:
    # Message-level metrics
    msg_tp = msg_fp = msg_fn = msg_tn = 0
    stage1_pos_total = 0
    stage1_pos_recalled = 0

    cat_neg_total: Dict[str, int] = {}
    cat_neg_fp: Dict[str, int] = {}
    cat_pos_total: Dict[str, int] = {}
    cat_pos_tp: Dict[str, int] = {}

    # Candidate-level metrics
    cand_tp = cand_fp = cand_fn = cand_tn = 0
    cand_labels: List[int] = []
    cand_scores: List[float] = []
    cand_logloss = 0.0

    for rec, cands in zip(records, per_record_cands):
        best_code: Optional[str] = None
        best_score = -1.0

        if rec.is_positive:
            stage1_pos_total += 1
            cat_pos_total[rec.category] = cat_pos_total.get(rec.category, 0) + 1
            if any(c.code == rec.expected_code for c in cands):
                stage1_pos_recalled += 1
        else:
            cat_neg_total[rec.category] = cat_neg_total.get(rec.category, 0) + 1

        for cand in cands:
            s = float(score_fn(rec.message, cand))
            lbl = 1 if (rec.is_positive and cand.code == rec.expected_code) else 0
            cand_labels.append(lbl)
            cand_scores.append(s)
            ps = min(max(s, 1e-7), 1.0 - 1e-7)
            cand_logloss -= lbl * math.log(ps) + (1 - lbl) * math.log(1.0 - ps)

            pred = 1 if s >= threshold else 0
            if pred == 1 and lbl == 1:
                cand_tp += 1
            elif pred == 1 and lbl == 0:
                cand_fp += 1
            elif pred == 0 and lbl == 1:
                cand_fn += 1
            else:
                cand_tn += 1

            if s > best_score:
                best_score = s
                best_code = cand.code

        extracted = best_code if (best_code is not None and best_score >= threshold) else None
        if rec.is_positive:
            if extracted == rec.expected_code:
                msg_tp += 1
                cat_pos_tp[rec.category] = cat_pos_tp.get(rec.category, 0) + 1
            else:
                msg_fn += 1
                if extracted is not None:
                    msg_fp += 1
        else:
            if extracted is not None:
                msg_fp += 1
                cat_neg_fp[rec.category] = cat_neg_fp.get(rec.category, 0) + 1
            else:
                msg_tn += 1

    msg_prec = msg_tp / float(msg_tp + msg_fp) if (msg_tp + msg_fp) else 0.0
    msg_rec = msg_tp / float(msg_tp + msg_fn) if (msg_tp + msg_fn) else 0.0
    msg_f1 = (2.0 * msg_prec * msg_rec / (msg_prec + msg_rec)) if (msg_prec + msg_rec) else 0.0
    msg_acc = (msg_tp + msg_tn) / float(len(records)) if records else 0.0

    cand_prec = cand_tp / float(cand_tp + cand_fp) if (cand_tp + cand_fp) else 0.0
    cand_rec = cand_tp / float(cand_tp + cand_fn) if (cand_tp + cand_fn) else 0.0
    cand_f1 = (2.0 * cand_prec * cand_rec / (cand_prec + cand_rec)) if (cand_prec + cand_rec) else 0.0
    cand_logloss /= float(max(len(cand_labels), 1))
    cand_auc = compute_roc_auc(cand_labels, cand_scores)

    hard_neg_fpr: Dict[str, Dict[str, object]] = {}
    for cat in sorted(cat_neg_total):
        tot = cat_neg_total[cat]
        fps = cat_neg_fp.get(cat, 0)
        hard_neg_fpr[cat] = {
            "total": tot,
            "false_positives": fps,
            "fpr": round(fps / float(tot), 6) if tot else 0.0,
        }

    pos_recall_by_cat: Dict[str, Dict[str, object]] = {}
    for cat in sorted(cat_pos_total):
        tot = cat_pos_total[cat]
        tps = cat_pos_tp.get(cat, 0)
        pos_recall_by_cat[cat] = {
            "total": tot,
            "extracted_exact": tps,
            "recall": round(tps / float(tot), 6) if tot else 0.0,
        }

    total_negs = sum(cat_neg_total.values())
    total_neg_fps = sum(cat_neg_fp.values())

    return {
        "threshold": round(threshold, 4),
        "message_level": {
            "tp": msg_tp,
            "fp": msg_fp,
            "fn": msg_fn,
            "tn": msg_tn,
            "precision": round(msg_prec, 6),
            "recall": round(msg_rec, 6),
            "f1": round(msg_f1, 6),
            "accuracy": round(msg_acc, 6),
            "stage1_recall": round(stage1_pos_recalled / float(max(stage1_pos_total, 1)), 6),
            "overall_hard_negative_fpr": round(total_neg_fps / float(max(total_negs, 1)), 6),
        },
        "candidate_level": {
            "tp": cand_tp,
            "fp": cand_fp,
            "fn": cand_fn,
            "tn": cand_tn,
            "precision": round(cand_prec, 6),
            "recall": round(cand_rec, 6),
            "f1": round(cand_f1, 6),
            "log_loss": round(cand_logloss, 6),
            "roc_auc": round(cand_auc, 6),
        },
        "hard_negative_fpr_by_category": hard_neg_fpr,
        "positive_recall_by_category": pos_recall_by_cat,
    }


def tune_threshold(
    val_records: Sequence[DatasetRecord],
    val_cands: Sequence[Sequence[OtpCandidate]],
    score_fn,
) -> float:
    """Select the decision threshold strictly on the validation set."""
    # Precompute candidate scores once for fast sweep
    precomputed: List[Tuple[DatasetRecord, List[Tuple[str, float]]]] = []
    for rec, cands in zip(val_records, val_cands):
        scored = [(c.code, float(score_fn(rec.message, c))) for c in cands]
        precomputed.append((rec, scored))

    best_key = (-1.0, -1.0, -1.0)
    best_thr = 0.50
    for step in range(25, 91):
        thr = step / 100.0
        tp = fp = fn = 0
        for rec, scored in precomputed:
            best_code = None
            best_s = -1.0
            for code, s in scored:
                if s > best_s:
                    best_s = s
                    best_code = code
            extracted = best_code if (best_code is not None and best_s >= thr) else None
            if rec.is_positive:
                if extracted == rec.expected_code:
                    tp += 1
                else:
                    fn += 1
                    if extracted is not None:
                        fp += 1
            else:
                if extracted is not None:
                    fp += 1
        prec = tp / float(tp + fp) if (tp + fp) else 0.0
        rec_s = tp / float(tp + fn) if (tp + fn) else 0.0
        f1 = (2.0 * prec * rec_s / (prec + rec_s)) if (prec + rec_s) else 0.0
        # Prefer max F1, then max precision, then threshold closest to 0.55 for clean margin
        key = (round(f1, 6), round(prec, 6), -abs(thr - 0.55))
        if key > best_key:
            best_key = key
            best_thr = thr
    return best_thr


def benchmark_latency_us(
    model_dict: Dict[str, object],
    sample_vectors: Sequence[Sequence[float]],
    iterations: int = 2000,
) -> Dict[str, float]:
    n = len(sample_vectors)
    t0 = time.perf_counter()
    for i in range(iterations):
        score_exported_model(model_dict, sample_vectors[i % n])
    elapsed_us = (time.perf_counter() - t0) * 1e6
    per_cand_us = elapsed_us / float(iterations)
    return {
        "python_us_per_candidate": round(per_cand_us, 3),
        "python_ms_per_candidate": round(per_cand_us / 1000.0, 6),
        "benchmark_iterations": iterations,
    }


def main() -> None:
    t_start = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating stratified, template-family-split dataset...")
    records = generate_dataset(seed=42)
    summary = summarize_dataset(records)
    assert summary["template_family_leakage"]["zero_leakage"], "Template leakage detected!"  # type: ignore[index]

    train_recs = [r for r in records if r.split == "train"]
    val_recs = [r for r in records if r.split == "val"]
    test_recs = [r for r in records if r.split == "test"]

    gen = CandidateGenerator()
    X_train, y_train, _ = build_split_data(train_recs, gen)
    X_val, y_val, val_cands = build_split_data(val_recs, gen)
    X_test, y_test, test_cands = build_split_data(test_recs, gen)

    print(
        f"Candidates: train={len(X_train)} (pos={sum(y_train)}), "
        f"val={len(X_val)} (pos={sum(y_val)}), "
        f"test={len(X_test)} (pos={sum(y_test)})"
    )

    # ------------------------------------------------------------------
    # 0. Phase 1 Heuristic Baseline
    # ------------------------------------------------------------------
    heur = HeuristicCandidateScorer(threshold=0.62)
    heur_val = evaluate_model(val_recs, val_cands, heur.score, heur.threshold)
    heur_test = evaluate_model(test_recs, test_cands, heur.score, heur.threshold)
    print(
        f"[heuristic_baseline] val F1={heur_val['message_level']['f1']:.4f} | "  # type: ignore[index]
        f"test Prec={heur_test['message_level']['precision']:.4f} "  # type: ignore[index]
        f"Rec={heur_test['message_level']['recall']:.4f} "  # type: ignore[index]
        f"F1={heur_test['message_level']['f1']:.4f}"  # type: ignore[index]
    )

    candidates_models: Dict[str, Tuple[Dict[str, object], Dict[str, object], Dict[str, object], int]] = {}

    # ------------------------------------------------------------------
    # 1. Logistic Regression (tune L2 on val)
    # ------------------------------------------------------------------
    best_lr_bundle = None
    for l2 in (0.5, 2.0, 8.0):
        m = train_logistic_regression(X_train, y_train, l2=l2)
        sfn = lambda _msg, c, md=m: score_exported_model(md, c.features.to_float_list())
        thr = tune_threshold(val_recs, val_cands, sfn)
        m["threshold"] = round(thr, 4)
        ev = evaluate_model(val_recs, val_cands, sfn, thr)
        key = (
            ev["message_level"]["f1"],  # type: ignore[index]
            ev["message_level"]["precision"],  # type: ignore[index]
            -ev["candidate_level"]["log_loss"],  # type: ignore[index]
        )
        if best_lr_bundle is None or key > best_lr_bundle[0]:
            best_lr_bundle = (key, m, ev)

    assert best_lr_bundle is not None
    _, lr_model, lr_val = best_lr_bundle
    lr_sfn = lambda _msg, c: score_exported_model(lr_model, c.features.to_float_list())
    lr_test = evaluate_model(test_recs, test_cands, lr_sfn, float(lr_model["threshold"]))
    lr_size = len(json.dumps(lr_model, separators=(",", ":")).encode("utf-8"))
    candidates_models["logistic_regression"] = (lr_model, lr_val, lr_test, lr_size)
    print(
        f"[logistic_regression] size={lr_size/1024:.1f}KB | val F1={lr_val['message_level']['f1']:.4f} | "  # type: ignore[index]
        f"test Prec={lr_test['message_level']['precision']:.4f} "  # type: ignore[index]
        f"Rec={lr_test['message_level']['recall']:.4f} "  # type: ignore[index]
        f"F1={lr_test['message_level']['f1']:.4f}"  # type: ignore[index]
    )

    # ------------------------------------------------------------------
    # 2. GBDT (tune depth, n_trees, colsample on val)
    # ------------------------------------------------------------------
    best_gbdt_bundle = None
    for max_depth, n_trees, lr_rate, colsample in (
        (3, 60, 0.14, 0.55),
        (4, 65, 0.12, 0.55),
        (4, 80, 0.11, 0.50),
    ):
        m = train_gbdt(
            X_train,
            y_train,
            n_trees=n_trees,
            max_depth=max_depth,
            learning_rate=lr_rate,
            reg_lambda=2.0,
            min_child_hess=1.5,
            min_gain=0.02,
            subsample=0.85,
            colsample_bytree=colsample,
            seed=42,
        )
        sfn = lambda _msg, c, md=m: score_exported_model(md, c.features.to_float_list())
        thr = tune_threshold(val_recs, val_cands, sfn)
        m["threshold"] = round(thr, 4)
        ev = evaluate_model(val_recs, val_cands, sfn, thr)
        key = (
            ev["message_level"]["f1"],  # type: ignore[index]
            ev["message_level"]["precision"],  # type: ignore[index]
            -ev["candidate_level"]["log_loss"],  # type: ignore[index]
        )
        if best_gbdt_bundle is None or key > best_gbdt_bundle[0]:
            best_gbdt_bundle = (key, m, ev)

    assert best_gbdt_bundle is not None
    _, gbdt_model, gbdt_val = best_gbdt_bundle
    gbdt_sfn = lambda _msg, c: score_exported_model(gbdt_model, c.features.to_float_list())
    gbdt_test = evaluate_model(test_recs, test_cands, gbdt_sfn, float(gbdt_model["threshold"]))
    gbdt_size = len(json.dumps(gbdt_model, separators=(",", ":")).encode("utf-8"))
    candidates_models["gbdt"] = (gbdt_model, gbdt_val, gbdt_test, gbdt_size)
    print(
        f"[gbdt]               size={gbdt_size/1024:.1f}KB | val F1={gbdt_val['message_level']['f1']:.4f} "  # type: ignore[index]
        f"logloss={gbdt_val['candidate_level']['log_loss']:.4f} | "  # type: ignore[index]
        f"test Prec={gbdt_test['message_level']['precision']:.4f} "  # type: ignore[index]
        f"Rec={gbdt_test['message_level']['recall']:.4f} "  # type: ignore[index]
        f"F1={gbdt_test['message_level']['f1']:.4f}"  # type: ignore[index]
    )

    # ------------------------------------------------------------------
    # 3. Tiny MLP (24 -> H -> 1, tune H & weight_decay strictly on val)
    # ------------------------------------------------------------------
    best_mlp_bundle = None
    for hidden_dim, wd in ((16, 5e-4), (24, 1e-3)):
        m = train_tiny_mlp(
            X_train,
            y_train,
            X_val,
            y_val,
            hidden_dim=hidden_dim,
            epochs=40,
            batch_size=128,
            lr=0.018,
            weight_decay=wd,
            seed=42,
        )
        sfn = lambda _msg, c, md=m: score_exported_model(md, c.features.to_float_list())
        thr = tune_threshold(val_recs, val_cands, sfn)
        m["threshold"] = round(thr, 4)
        ev = evaluate_model(val_recs, val_cands, sfn, thr)
        key = (
            ev["message_level"]["f1"],  # type: ignore[index]
            ev["message_level"]["precision"],  # type: ignore[index]
            -ev["candidate_level"]["log_loss"],  # type: ignore[index]
        )
        if best_mlp_bundle is None or key > best_mlp_bundle[0]:
            best_mlp_bundle = (key, m, ev)

    assert best_mlp_bundle is not None
    _, mlp_model, mlp_val = best_mlp_bundle
    mlp_sfn = lambda _msg, c: score_exported_model(mlp_model, c.features.to_float_list())
    mlp_test = evaluate_model(test_recs, test_cands, mlp_sfn, float(mlp_model["threshold"]))
    mlp_size = len(json.dumps(mlp_model, separators=(",", ":")).encode("utf-8"))
    candidates_models["tiny_mlp"] = (mlp_model, mlp_val, mlp_test, mlp_size)
    print(
        f"[tiny_mlp]           size={mlp_size/1024:.1f}KB | val F1={mlp_val['message_level']['f1']:.4f} "  # type: ignore[index]
        f"logloss={mlp_val['candidate_level']['log_loss']:.4f} | "  # type: ignore[index]
        f"test Prec={mlp_test['message_level']['precision']:.4f} "  # type: ignore[index]
        f"Rec={mlp_test['message_level']['recall']:.4f} "  # type: ignore[index]
        f"F1={mlp_test['message_level']['f1']:.4f}"  # type: ignore[index]
    )

    # ------------------------------------------------------------------
    # Select best ML model strictly by validation performance (& size < 200 KB)
    # ------------------------------------------------------------------
    best_name = max(
        (name for name, (_, _, _, sz) in candidates_models.items() if sz < 200 * 1024),
        key=lambda name: (
            candidates_models[name][1]["message_level"]["f1"],  # type: ignore[index]
            candidates_models[name][1]["message_level"]["precision"],  # type: ignore[index]
            -candidates_models[name][1]["candidate_level"]["log_loss"],  # type: ignore[index]
        ),
    )
    best_model, best_val, best_test, best_size = candidates_models[best_name]
    latency_info = benchmark_latency_us(best_model, X_test[:256], iterations=2000)

    # Export best model JSON (compact yet cleanly structured)
    model_json_str = json.dumps(best_model, separators=(",", ":"), ensure_ascii=False)
    MODEL_OUT_PATH.write_text(model_json_str, encoding="utf-8")
    actual_bytes = MODEL_OUT_PATH.stat().st_size

    # Export comprehensive evaluation report
    report = {
        "schema_version": FEATURE_SCHEMA_VERSION,
        "feature_count": NUM_FEATURES,
        "feature_names": list(FEATURE_NAMES),
        "dataset": summary,
        "candidate_counts": {
            "train": {"total": len(X_train), "positive": sum(y_train), "negative": len(X_train) - sum(y_train)},
            "val": {"total": len(X_val), "positive": sum(y_val), "negative": len(X_val) - sum(y_val)},
            "test": {"total": len(X_test), "positive": sum(y_test), "negative": len(X_test) - sum(y_test)},
        },
        "selected_model": best_name,
        "exported_model_path": str(MODEL_OUT_PATH),
        "exported_model_size_bytes": actual_bytes,
        "exported_model_size_kb": round(actual_bytes / 1024.0, 2),
        "latency": latency_info,
        "training_wall_time_sec": round(time.perf_counter() - t_start, 2),
        "models": {
            "heuristic_baseline": {
                "model_type": "heuristic",
                "val": heur_val,
                "test": heur_test,
            },
            **{
                name: {
                    "model_type": m["model_type"],
                    "size_bytes": sz,
                    "size_kb": round(sz / 1024.0, 2),
                    "latency": benchmark_latency_us(m, X_test[:256], iterations=1000),
                    "val": ev_val,
                    "test": ev_test,
                }
                for name, (m, ev_val, ev_test, sz) in candidates_models.items()
            },
        },
    }
    REPORT_OUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"\nSelected best model: {best_name} "
        f"({actual_bytes} bytes = {actual_bytes/1024:.2f} KB, "
        f"{latency_info['python_us_per_candidate']:.2f} us/candidate)"
    )
    print(f"Exported model -> {MODEL_OUT_PATH}")
    print(f"Exported report -> {REPORT_OUT_PATH}")


if __name__ == "__main__":
    main()
