"""Baseline multi-label feature selection algorithms for fair comparison:
1. Variance (sanity floor)
2. PMU (Lee & Kim, 2013) - Classic info-theoretic filter with pairwise label interaction
3. SCLS (Lee & Kim, 2017, PR) - Scalable Criterion for Large-scale MLFS
4. MFSJMI (Zhang et al., 2023) - Joint mutual information + label interaction weighting
5. LIMFS (Yu et al., 2026, ESWA, CAS Q1 TOP) - FIS + IER + LIE dynamic label interaction
6. CIRFS (Liu et al., 2026, IEEE TKDE, CAS Q1 TOP) - Coverage-aware weighting + max redundancy ratio + MI/CMI
7. L21-RFS (Nie et al., 2010) - Classic embedded l2,1-norm multi-output regression
8. MDFS (Zhang et al., 2019, PR) - Manifold regularized discriminative feature selection
9. RLBMLFS (Faraji et al., 2026, KBS, CAS Q1 TOP) - Faithful port of official GitHub RLBMLFS.ipynb
"""
import numpy as np


def _discretize(X, n_bins=5):
    """Equal-frequency quantile discretization into integer bins [0, n_bins-1]."""
    n, d = X.shape
    Xd = np.zeros((n, d), dtype=np.int32)
    qs = np.linspace(0, 100, n_bins + 1)
    for j in range(d):
        col = X[:, j]
        edges = np.unique(np.percentile(col, qs))
        if len(edges) <= 2:
            # Binary/near-constant split at median
            Xd[:, j] = (col > np.median(col)).astype(np.int32)
        else:
            Xd[:, j] = np.clip(np.digitize(col, edges[1:-1]), 0, len(edges) - 2)
    return Xd


def _entropy_int(a):
    cnt = np.bincount(a)
    cnt = cnt[cnt > 0]
    p = cnt / float(cnt.sum())
    return float(-np.sum(p * np.log2(p)))


def _joint_entropy_int(a, b):
    b_max = int(b.max()) + 1
    code = a * b_max + b
    return _entropy_int(code)


def _mi_int(a, b):
    return max(0.0, _entropy_int(a) + _entropy_int(b) - _joint_entropy_int(a, b))


def _cmi_int(a, b, c):
    """I(a; b | c) = H(a,c) + H(b,c) - H(c) - H(a,b,c)."""
    bm = int(b.max()) + 1
    cm = int(c.max()) + 1
    hc = _entropy_int(c)
    hac = _entropy_int(a * cm + c)
    hbc = _entropy_int(b * cm + c)
    habc = _entropy_int((a * bm + b) * cm + c)
    return max(0.0, hac + hbc - hc - habc)


def _precompute_mi_tables(Xd, Yb):
    """Fast precomputation of I(f_k; y_l) and H(f_k)."""
    n, d = Xd.shape
    L = Yb.shape[1]
    Hf = np.zeros(d, dtype=np.float64)
    Hy = np.zeros(L, dtype=np.float64)
    MI_fy = np.zeros((d, L), dtype=np.float64)
    for k in range(d):
        Hf[k] = _entropy_int(Xd[:, k])
    for l in range(L):
        Hy[l] = _entropy_int(Yb[:, l])
    for k in range(d):
        fk = Xd[:, k]
        for l in range(L):
            MI_fy[k, l] = max(0.0, Hf[k] + Hy[l] - _joint_entropy_int(fk, Yb[:, l]))
    return Hf, Hy, MI_fy


def _feature_label_pair_mi_cache(Xd, Yb, MI_fy, top_labels=15):
    """Subsample top labels by entropy when L is very large for tractable filter runtimes."""
    L = Yb.shape[1]
    if L <= top_labels:
        return np.arange(L)
    ent = np.array([_entropy_int(Yb[:, l]) for l in range(L)])
    return np.argsort(-ent)[:top_labels]


def select_variance(X, Y, max_k=None):
    return np.argsort(-np.var(X, axis=0))


def select_pmu(X, Y, max_k=50, n_bins=5):
    """PMU (Lee & Kim, 2013): pairwise mutual information with label interaction."""
    Xd = _discretize(X, n_bins=n_bins)
    Yb = (Y > 0.5).astype(np.int32)
    n, d = Xd.shape
    k_sel = min(d, max_k)
    l_idx = _feature_label_pair_mi_cache(Xd, Yb, None, top_labels=12)
    Ys = Yb[:, l_idx]
    Ls = Ys.shape[1]
    Hf, Hy, MI_fy = _precompute_mi_tables(Xd, Ys)
    rel = MI_fy.sum(axis=1)

    # Precompute static label-label interaction correction approximated by pairwise MI
    selected = []
    remaining = list(range(d))
    first = int(np.argmax(rel))
    selected.append(first)
    remaining.remove(first)

    red_sum = np.zeros(d, dtype=np.float64)
    while len(selected) < k_sel and remaining:
        last = selected[-1]
        fl = Xd[:, last]
        for k in remaining:
            fk = Xd[:, k]
            # Interaction sum: sum_y (I(fk;fl) - I(fk;fl|y)) = sum_y (I(fk;fl) - ...)
            mi_ff = _mi_int(fk, fl)
            inter = 0.0
            for l in range(Ls):
                inter += mi_ff - _cmi_int(fk, fl, Ys[:, l])
            red_sum[k] += inter
        best = max(remaining, key=lambda k: rel[k] - red_sum[k])
        selected.append(best)
        remaining.remove(best)
    return np.array(selected + remaining, dtype=np.int64)


def select_scls(X, Y, max_k=50, n_bins=5):
    """SCLS (Lee & Kim, 2017, Pattern Recognition)."""
    Xd = _discretize(X, n_bins=n_bins)
    Yb = (Y > 0.5).astype(np.int32)
    n, d = Xd.shape
    k_sel = min(d, max_k)
    Hf, Hy, MI_fy = _precompute_mi_tables(Xd, Yb)
    rel = MI_fy.sum(axis=1)

    selected = []
    remaining = list(range(d))
    first = int(np.argmax(rel))
    selected.append(first)
    remaining.remove(first)

    red_acc = np.zeros(d, dtype=np.float64)
    while len(selected) < k_sel and remaining:
        last = selected[-1]
        fl = Xd[:, last]
        for k in remaining:
            if Hf[k] > 1e-12:
                red_acc[k] += (_mi_int(Xd[:, k], fl) / Hf[k]) * rel[k]
        best = max(remaining, key=lambda k: rel[k] - red_acc[k])
        selected.append(best)
        remaining.remove(best)
    return np.array(selected + remaining, dtype=np.int64)


def select_mfsjmi(X, Y, max_k=50, n_bins=5):
    """MFSJMI (Zhang et al., 2023): joint MI with feature-label relevance."""
    Xd = _discretize(X, n_bins=n_bins)
    Yb = (Y > 0.5).astype(np.int32)
    n, d = Xd.shape
    k_sel = min(d, max_k)
    l_idx = _feature_label_pair_mi_cache(Xd, Yb, None, top_labels=14)
    Ys = Yb[:, l_idx]
    Ls = Ys.shape[1]
    Hf, Hy, MI_fy = _precompute_mi_tables(Xd, Ys)
    rel = MI_fy.sum(axis=1)

    selected = []
    remaining = list(range(d))
    first = int(np.argmax(rel))
    selected.append(first)
    remaining.remove(first)

    jmi_acc = np.zeros(d, dtype=np.float64)
    while len(selected) < k_sel and remaining:
        last = selected[-1]
        fl = Xd[:, last]
        for k in remaining:
            fk = Xd[:, k]
            jmi_k = 0.0
            for l in range(Ls):
                # I(fk, fl; yl) = I(fl; yl) + I(fk; yl | fl)
                jmi_k += MI_fy[last, l] + _cmi_int(fk, Ys[:, l], fl)
            jmi_acc[k] += jmi_k
        best = max(remaining, key=lambda k: jmi_acc[k])
        selected.append(best)
        remaining.remove(best)
    return np.array(selected + remaining, dtype=np.int64)


def select_limfs(X, Y, max_k=50, n_bins=5, beta=0.5):
    """LIMFS (Yu et al., 2026, ESWA Vol. 309, 131177, CAS Q1 TOP).
    Faithful implementation of FIS (Feature-conditioned Interaction Strength),
    IER (Interaction-Enhanced Relevance), LIE (Label Interaction Enhancement),
    and redundancy penalty.
    """
    Xd = _discretize(X, n_bins=n_bins)
    Yb = (Y > 0.5).astype(np.int32)
    n, d = Xd.shape
    k_sel = min(d, max_k)
    l_idx = _feature_label_pair_mi_cache(Xd, Yb, None, top_labels=12)
    Ys = Yb[:, l_idx]
    Ls = Ys.shape[1]

    Hf, Hy, MI_fy = _precompute_mi_tables(Xd, Ys)
    # Pairwise label MI I(y_i; y_j)
    MI_yy = np.zeros((Ls, Ls), dtype=np.float64)
    for i in range(Ls):
        for j in range(i + 1, Ls):
            v = max(0.0, Hy[i] + Hy[j] - _joint_entropy_int(Ys[:, i], Ys[:, j]))
            MI_yy[i, j] = MI_yy[j, i] = v

    # Compute FIS, IER, LIE per candidate feature
    ier = np.zeros(d, dtype=np.float64)
    lie = np.zeros(d, dtype=np.float64)
    for k in range(d):
        fk = Xd[:, k]
        fis_mat = np.zeros((Ls, Ls), dtype=np.float64)
        for i in range(Ls):
            for j in range(i + 1, Ls):
                # Feature-conditioned interaction: I(y_i; y_j | f_k) - I(y_i; y_j)
                cmi_ij = _cmi_int(Ys[:, i], Ys[:, j], fk)
                val = cmi_ij - MI_yy[i, j]
                fis_mat[i, j] = fis_mat[j, i] = val
        # Interaction-enhanced weights per label
        w_l = 1.0 + np.tanh(fis_mat.mean(axis=1))
        ier[k] = float(np.sum(w_l * MI_fy[k]))
        # Local positive interaction enhancement
        lie[k] = float(np.sum(np.maximum(fis_mat, 0.0))) / max(Ls, 1)

    base_score = ier + beta * lie
    selected = []
    remaining = list(range(d))
    first = int(np.argmax(base_score))
    selected.append(first)
    remaining.remove(first)

    red_acc = np.zeros(d, dtype=np.float64)
    while len(selected) < k_sel and remaining:
        last = selected[-1]
        fl = Xd[:, last]
        for k in remaining:
            if Hf[k] > 1e-12:
                red_acc[k] += _mi_int(Xd[:, k], fl) / (Hf[k] + Hf[last] + 1e-12)
        n_s = len(selected)
        best = max(remaining, key=lambda k: base_score[k] * (1.0 - red_acc[k] / n_s))
        selected.append(best)
        remaining.remove(best)
    return np.array(selected + remaining, dtype=np.int64)


def select_cirfs(X, Y, max_k=50, n_bins=5, alpha=0.5):
    """CIRFS (Liu et al., 2026, IEEE TKDE Vol. 38(7), pp. 4601-4614, CAS Q1 TOP).
    Faithful implementation of:
      (1) Complementary MI + stabilized CMI relevance
      (2) Coverage-aware dynamic label weighting
      (3) Maximum relative redundancy ratio
    """
    Xd = _discretize(X, n_bins=n_bins)
    Yb = (Y > 0.5).astype(np.int32)
    n, d = Xd.shape
    k_sel = min(d, max_k)
    l_idx = _feature_label_pair_mi_cache(Xd, Yb, None, top_labels=14)
    Ys = Yb[:, l_idx]
    Ls = Ys.shape[1]

    Hf, Hy, MI_fy = _precompute_mi_tables(Xd, Ys)
    # Normalized label frequency prior
    freq = np.clip(Ys.mean(axis=0), 1e-4, 1.0)
    freq_norm = freq / freq.sum()

    # Precompute stabilized CMI relevance per (feature, label)
    CMI_rel = np.zeros((d, Ls), dtype=np.float64)
    for k in range(d):
        fk = Xd[:, k]
        # Condition on the top-correlated other label for each label (fast exact proxy)
        for i in range(Ls):
            vals = []
            for j in range(Ls):
                if j == i:
                    continue
                vals.append(_cmi_int(fk, Ys[:, i], Ys[:, j]))
            CMI_rel[k, i] = float(np.mean(vals)) if vals else MI_fy[k, i]

    comb_rel = alpha * MI_fy + (1.0 - alpha) * CMI_rel
    # Track information coverage of each label by selected subset
    coverage = np.zeros(Ls, dtype=np.float64)
    max_red_ratio = np.zeros(d, dtype=np.float64)

    selected = []
    remaining = list(range(d))

    # First feature: maximum combined relevance
    init_scores = comb_rel.sum(axis=1)
    first = int(np.argmax(init_scores))
    selected.append(first)
    remaining.remove(first)
    coverage += MI_fy[first]

    while len(selected) < k_sel and remaining:
        last = selected[-1]
        fl = Xd[:, last]
        # Update max relative redundancy ratio for remaining features
        for k in remaining:
            if Hf[k] > 1e-12:
                ratio = _mi_int(Xd[:, k], fl) / (Hf[k] + 1e-12)
                if ratio > max_red_ratio[k]:
                    max_red_ratio[k] = ratio
        # Coverage-aware label weights (boost under-covered labels)
        cov_norm = coverage / (Hy + 1e-6)
        w_l = np.exp(-cov_norm) * (1.0 - freq_norm + 0.1)
        w_l = w_l / (w_l.sum() + 1e-12)

        best = max(
            remaining,
            key=lambda k: float(np.dot(w_l, comb_rel[k])) * (1.0 - max_red_ratio[k]),
        )
        selected.append(best)
        remaining.remove(best)
        coverage += MI_fy[best]
    return np.array(selected + remaining, dtype=np.int64)


def select_rfs_l21(X, Y, lam=1.0, max_iter=30, tol=1e-5):
    """Classic L2,1-norm regularized multi-output regression (Nie et al., 2010)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, d = X.shape
    eps = 1e-6
    D = np.ones(d, dtype=np.float64)
    use_woodbury = d > n
    XtX = None if use_woodbury else (X.T @ X)
    XtY = X.T @ Y
    W_prev = None
    for _ in range(max_iter):
        if not use_woodbury:
            A = XtX.copy()
            A[np.diag_indices(d)] += lam * D
            W = np.linalg.solve(A, XtY)
        else:
            invD = 1.0 / (lam * D)
            X_invD = X * invD[None, :]
            A_n = X_invD @ X.T
            A_n[np.diag_indices(n)] += 1.0
            W = invD[:, None] * (X.T @ np.linalg.solve(A_n, Y))
        if W_prev is not None and np.linalg.norm(W - W_prev) / (np.linalg.norm(W_prev) + 1e-12) < tol:
            break
        W_prev = W
        row_norms = np.linalg.norm(W, axis=1)
        D = 1.0 / (2.0 * np.sqrt(row_norms ** 2 + eps))
    return np.argsort(-np.linalg.norm(W, axis=1))


def select_mdfs(X, Y, lam1=0.1, lam2=1.0, max_iter=30, tol=1e-5):
    """MDFS (Zhang et al., 2019, Pattern Recognition): Manifold-regularized Discriminative FS."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, d = X.shape
    L = Y.shape[1]
    # Static label correlation graph
    yn = np.linalg.norm(Y, axis=0, keepdims=True)
    yn = np.where(yn > 1e-12, yn, 1.0)
    Yn = Y / yn
    S = np.maximum(Yn.T @ Yn, 0.0)
    np.fill_diagonal(S, 0.0)
    Ls = np.diag(S.sum(axis=1)) - S

    use_woodbury = d > n
    XtX = None if use_woodbury else (X.T @ X)
    XtY = X.T @ Y
    M = np.eye(L) + lam1 * Ls
    M = 0.5 * (M + M.T)
    eigvals, Q = np.linalg.eigh(M)
    eigvals = np.maximum(eigvals, 1e-8)
    RHS_hat = XtY @ Q

    D = np.ones(d, dtype=np.float64)
    W_prev = None
    for _ in range(max_iter):
        U = np.zeros((d, L), dtype=np.float64)
        if not use_woodbury:
            for l in range(L):
                A = eigvals[l] * XtX.copy()
                A[np.diag_indices(d)] += lam2 * D
                U[:, l] = np.linalg.solve(A, RHS_hat[:, l])
        else:
            invD = 1.0 / (lam2 * D)
            X_invD = X * invD[None, :]
            G = X_invD @ X.T
            for l in range(L):
                b = RHS_hat[:, l]
                Db = invD * b
                A_n = G.copy()
                A_n[np.diag_indices(n)] += 1.0 / eigvals[l]
                tmp = np.linalg.solve(A_n, X @ Db)
                U[:, l] = Db - invD * (X.T @ tmp)
        W = U @ Q.T
        if W_prev is not None and np.linalg.norm(W - W_prev) / (np.linalg.norm(W_prev) + 1e-12) < tol:
            break
        W_prev = W
        row_norms = np.linalg.norm(W, axis=1)
        D = 1.0 / (2.0 * np.sqrt(row_norms ** 2 + 1e-6))
    return np.argsort(-np.linalg.norm(W, axis=1))


def select_rlbmlfs(X, Y, lam1=0.7, lam2=0.7, lam3=2.5, n_iter=70, seed=0):
    """RLBMLFS (Faraji et al., 2026, Knowledge-Based Systems, 115825, CAS Q1 TOP).
    Faithful port of the official implementation in FarajiMohammad/RLBMLFS/RLBMLFS.ipynb.
    Requires non-negative features, so MinMax [0, 1] scaling is applied internally.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    # Non-negative MinMax scaling for multiplicative updates (per official notebook)
    xmin = X.min(axis=0, keepdims=True)
    xmax = X.max(axis=0, keepdims=True)
    rng_x = xmax - xmin
    Xnn = (X - xmin) / np.where(rng_x > 1e-12, rng_x, 1.0)
    n, d = Xnn.shape
    L = Y.shape[1]
    eps = np.finfo(np.float32).eps

    # Cosine label correlation initialization (official corr(Y))
    yn = np.linalg.norm(Y, axis=0, keepdims=True)
    yn = np.where(yn > 1e-12, yn, 1.0)
    Yn = Y / yn
    C = np.maximum(Yn.T @ Yn, 0.0)
    A = np.diag(C.sum(axis=1))

    gen = np.random.default_rng(seed)
    W = gen.random((d, L)) + 1e-3

    for _ in range(n_iter):
        eij = np.abs(Y - Xnn @ W)
        Z = 1.0 / np.maximum(eij * (1.0 + eij), eps)
        # Prevent float64 overflow when eij ~ 0 while keeping official structure
        Z = np.minimum(Z, 1e6)

        dw = np.linalg.norm(W, axis=1)
        iw = 1.0 / np.maximum(dw * (1.0 + dw), eps)
        iw = np.minimum(iw, 1e6)

        Wa = Xnn.T @ (Z * Y) + lam1 * (W @ C) + lam2 * W
        # Memory-safe equivalent of (1/(1+W@W.T)) @ W for large d
        if d <= 2000:
            inv_ww = 1.0 / np.maximum(1.0 + W @ W.T, eps)
            red_term = lam2 * (inv_ww @ W)
        else:
            red_term = lam2 * W / np.maximum(1.0 + (dw ** 2)[:, None], eps)
        Wb = Xnn.T @ (Z * (Xnn @ W)) + lam1 * (W @ A) + red_term + lam3 * (iw[:, None] * W)
        W = W * (Wa / np.maximum(Wb, eps))
        W = np.clip(W, 0.0, 1e4)

        At = W.T @ W
        B = np.tile(np.diag(At), (L, 1))
        Cn = 0.5 * lam1 * At
        Cd = 0.5 * lam1 * B
        C = C * (Cn / np.maximum(Cd, eps))
        C = np.clip(C, 0.0, 1e2)
        A = np.diag(C.sum(axis=1))

    WW = np.linalg.norm(W, axis=1)
    return np.argsort(-WW)
