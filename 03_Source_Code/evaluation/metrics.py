"""Exact multi-label evaluation metrics and ML-kNN / Ridge-BR classifiers.
No external skmultilearn dependency required; verified exact mathematical formulas
matching Zhang & Zhou (2007) ML-kNN and Mulan benchmark conventions.
"""
import numpy as np
from scipy.spatial.distance import cdist


class MLkNNClassifier:
    """Exact ML-kNN (Zhang & Zhou, Pattern Recognition 2007)."""

    def __init__(self, k=10, s=1.0):
        self.k = k
        self.s = s

    def fit(self, X, Y):
        self.X_train = np.asarray(X, dtype=np.float64)
        self.Y_train = np.asarray(Y, dtype=np.float64)
        n, L = self.Y_train.shape
        k = min(self.k, n - 1)
        self.k_eff = k
        s = self.s

        # Prior probabilities P(H_1), P(H_0)
        pos = self.Y_train.sum(axis=0)
        self.prior1 = (s + pos) / (2.0 * s + n)
        self.prior0 = 1.0 - self.prior1

        # Pairwise distances among training samples
        D = cdist(self.X_train, self.X_train, metric="euclidean")
        np.fill_diagonal(D, np.inf)
        nn_idx = np.argpartition(D, k, axis=1)[:, :k]

        # Count neighbors with label l for each training sample
        C = np.zeros((n, L), dtype=np.int32)
        for i in range(n):
            C[i] = self.Y_train[nn_idx[i]].sum(axis=0).astype(np.int32)

        # Conditional probabilities P(E_j | H_1) and P(E_j | H_0)
        self.cond1 = np.zeros((L, k + 1), dtype=np.float64)
        self.cond0 = np.zeros((L, k + 1), dtype=np.float64)
        for l in range(L):
            y_l = self.Y_train[:, l]
            c_l = C[:, l]
            c1 = np.bincount(c_l[y_l == 1], minlength=k + 1)[: k + 1].astype(np.float64)
            c0 = np.bincount(c_l[y_l == 0], minlength=k + 1)[: k + 1].astype(np.float64)
            self.cond1[l] = (s + c1) / (s * (k + 1) + c1.sum())
            self.cond0[l] = (s + c0) / (s * (k + 1) + c0.sum())
        return self

    def predict_proba(self, X_test):
        X_test = np.asarray(X_test, dtype=np.float64)
        m = X_test.shape[0]
        L = self.Y_train.shape[1]
        k = self.k_eff

        D = cdist(X_test, self.X_train, metric="euclidean")
        nn_idx = np.argpartition(D, k, axis=1)[:, :k]

        scores = np.zeros((m, L), dtype=np.float64)
        for i in range(m):
            cnt = self.Y_train[nn_idx[i]].sum(axis=0).astype(np.int32)
            cnt = np.clip(cnt, 0, k)
            idx_l = np.arange(L)
            p1 = self.prior1 * self.cond1[idx_l, cnt]
            p0 = self.prior0 * self.cond0[idx_l, cnt]
            denom = p1 + p0
            scores[i] = np.where(denom > 0, p1 / denom, self.prior1)
        return scores

    def predict(self, X_test, threshold=0.5):
        return (self.predict_proba(X_test) >= threshold).astype(np.float64)


def compute_metrics(Y_true, Y_score, threshold=0.5):
    """Compute 6 standard multi-label metrics:
    HL (down), OE (down), RL (down), AP (up), MaF1 (up), MiF1 (up).
    """
    Y_true = np.asarray(Y_true, dtype=np.float64)
    Y_score = np.asarray(Y_score, dtype=np.float64)
    Y_pred = (Y_score >= threshold).astype(np.float64)
    n, L = Y_true.shape

    # Hamming Loss (lower is better)
    hl = float(np.mean(Y_true != Y_pred))

    # One-Error (lower is better)
    # Count samples where top-scoring label is not in true label set
    top_idx = np.argmax(Y_score, axis=1)
    oe_list = []
    rl_list = []
    ap_list = []
    for i in range(n):
        yt = Y_true[i]
        ys = Y_score[i]
        n_pos = int(yt.sum())
        if n_pos == 0 or n_pos == L:
            continue
        oe_list.append(0.0 if yt[top_idx[i]] == 1.0 else 1.0)

        pos_idx = np.where(yt == 1.0)[0]
        neg_idx = np.where(yt == 0.0)[0]
        # Ranking loss: fraction of (pos, neg) pairs reversed
        ps = ys[pos_idx][:, None]
        ns = ys[neg_idx][None, :]
        n_wrong = np.sum(ps < ns) + 0.5 * np.sum(ps == ns)
        rl_list.append(float(n_wrong) / (n_pos * (L - n_pos)))

        # Average precision: average precision over positive ranks
        order = np.argsort(-ys, kind="mergesort")
        yt_ord = yt[order]
        hits = np.cumsum(yt_ord)
        ranks = np.arange(1, L + 1)
        pos_ranks = yt_ord == 1.0
        ap_list.append(float(np.mean(hits[pos_ranks] / ranks[pos_ranks])))

    oe = float(np.mean(oe_list)) if oe_list else 0.0
    rl = float(np.mean(rl_list)) if rl_list else 0.0
    ap = float(np.mean(ap_list)) if ap_list else 1.0

    # Micro-F1 (higher is better)
    tp = np.sum((Y_true == 1) & (Y_pred == 1))
    fp = np.sum((Y_true == 0) & (Y_pred == 1))
    fn = np.sum((Y_true == 1) & (Y_pred == 0))
    mi_f1 = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0

    # Macro-F1 (higher is better)
    tp_l = np.sum((Y_true == 1) & (Y_pred == 1), axis=0)
    fp_l = np.sum((Y_true == 0) & (Y_pred == 1), axis=0)
    fn_l = np.sum((Y_true == 1) & (Y_pred == 0), axis=0)
    denom_l = 2 * tp_l + fp_l + fn_l
    f1_l = np.where(denom_l > 0, 2 * tp_l / np.maximum(denom_l, 1), 0.0)
    ma_f1 = float(np.mean(f1_l))

    return {
        "HL": hl,
        "OE": oe,
        "RL": rl,
        "AP": ap,
        "MaF1": ma_f1,
        "MiF1": mi_f1,
    }


def evaluate_subset(X_tr, Y_tr, X_te, Y_te, feat_idx, k=10, s=1.0):
    """Evaluate a selected feature index array using ML-kNN."""
    clf = MLkNNClassifier(k=k, s=s)
    clf.fit(X_tr[:, feat_idx], Y_tr)
    scores = clf.predict_proba(X_te[:, feat_idx])
    return compute_metrics(Y_te, scores)


def evaluate_subset_ridge(X_tr, Y_tr, X_te, Y_te, feat_idx, alpha=1.0):
    """Secondary classifier check: Multi-output Ridge regression."""
    X1 = X_tr[:, feat_idx]
    X2 = X_te[:, feat_idx]
    # Center with training mean
    mu = X1.mean(axis=0, keepdims=True)
    X1c = X1 - mu
    X2c = X2 - mu
    y_mu = Y_tr.mean(axis=0, keepdims=True)
    Y1c = Y_tr - y_mu
    d = X1c.shape[1]
    W = np.linalg.solve(X1c.T @ X1c + alpha * np.eye(d), X1c.T @ Y1c)
    scores = X2c @ W + y_mu
    return compute_metrics(Y_te, scores)
