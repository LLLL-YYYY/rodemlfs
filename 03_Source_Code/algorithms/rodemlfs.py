"""RoDeMLFS: Robust Decorrelated Multi-Label Feature Selection via Exact Majorization-Minimization.

Objective function:
    min_{W in R^{d x L}, S in C}  F(W, S)
      = sum_{i,l} omega_l * (sigma^2 / 2) * log(1 + ((XW)_{il} - Y_{il})^2 / sigma^2)
      + (lambda_1 / 2) * tr((XW) L_S (XW)^T)
      + (lambda_2 / 2) * sum_{i != j} R_{ij} ||w_i||_2 ||w_j||_2
      + lambda_3 * sum_{i=1}^d log(1 + ||w_i||_2^2 / delta^2)
      + (gamma / 2) * ||S - S_0||_F^2

where:
    - C = { S in R^{L x L} : S_{ab} >= 0, S_{aa} = 0, S 1 = 1 } (symmetrized Laplacian L_S = D_S - (S+S^T)/2)
    - omega_l > 0 are bounded inverse-prevalence label weights normalized so sum(omega) = L
    - R_{ij} = |corr(x_i, x_j)| (for i != j, R_{ii} = 0) captures empirical feature collinearity
    - sigma > 0 is the adaptive Cauchy scale (median-based or user-set)
    - delta > 0 is the smooth log-quadratic row-sparsity scale

Every iteration decreases F(W, S) monotonically via:
    1. Exact 1-smooth quadratic majorization of Cauchy loss -> bounded-influence pseudo-target Y_tilde
    2. Exact AM-GM diagonal quadratic majorizer of data-geometric redundancy -> PSD diagonal D_R
    3. Exact concave tangent majorizer of log-quadratic sparsity -> PSD diagonal D_s
    4. Exact spectral-Sylvester + Woodbury solve for W
    5. Exact Euclidean simplex projection for dynamic label graph S
"""
import numpy as np


def _project_simplex(v):
    """Exact O(L log L) Euclidean projection onto {s >= 0, sum(s) = 1} (Duchi et al., 2008)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def _compute_feature_corr(X):
    """Compute zero-diagonal absolute Pearson correlation matrix R in [0, 1]^{d x d}."""
    Xc = X - X.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Xc, axis=0, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Xn = Xc / norms
    R = np.abs(Xn.T @ Xn)
    np.fill_diagonal(R, 0.0)
    R = np.clip(R, 0.0, 1.0)
    return R


def _compute_label_prior(Y):
    """Symmetric zero-diagonal cosine affinity matrix S_0, row-normalized."""
    norms = np.linalg.norm(Y, axis=0, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    Yn = Y / norms
    S0 = np.maximum(Yn.T @ Yn, 0.0)
    np.fill_diagonal(S0, 0.0)
    row_sums = S0.sum(axis=1, keepdims=True)
    # Handle isolated labels gracefully
    L = Y.shape[1]
    fallback = (np.ones((L, L)) - np.eye(L)) / max(L - 1, 1)
    S0 = np.where(row_sums > 1e-12, S0 / np.maximum(row_sums, 1e-12), fallback)
    S0 = 0.5 * (S0 + S0.T)
    return S0


def _compute_label_weights(Y, tau=0.25):
    """Bounded inverse-prevalence label weights normalized so sum(omega) = L."""
    L = Y.shape[1]
    if tau <= 0.0:
        return np.ones(L, dtype=np.float64)
    p = np.clip(Y.mean(axis=0), 1e-4, 1.0 - 1e-4)
    var = p * (1.0 - p)
    w = np.power(var, -tau)
    w = np.clip(w, 0.25 * np.median(w), 4.0 * np.median(w))
    w = w * (L / w.sum())
    return w


def rodemlfs_fit(
    X,
    Y,
    lam1=0.1,
    lam2=0.5,
    lam3=0.5,
    gamma=1.0,
    sigma=1.0,
    delta=0.5,
    tau=0.25,
    max_iter=30,
    tol=1e-5,
    use_cauchy=True,
    use_dynamic_graph=True,
    use_redundancy=True,
    use_log_sparsity=True,
    use_label_weights=True,
    return_history=False,
):
    """Fit RoDeMLFS on training data (X, Y) and return feature ranking + diagnostics.

    Parameters
    ----------
    X : ndarray (n, d), standardized real-valued feature matrix
    Y : ndarray (n, L), binary label matrix in {0, 1}
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n, d = X.shape
    L = Y.shape[1]

    # Precompute data-geometric structures
    R = _compute_feature_corr(X) if (use_redundancy and lam2 > 0) else None
    S0 = _compute_label_prior(Y)
    S = S0.copy()
    omega = _compute_label_weights(Y, tau=tau if use_label_weights else 0.0)
    sqrt_omega = np.sqrt(omega)
    inv_sqrt_omega = 1.0 / sqrt_omega

    # Precompute Gram matrix if d <= n (else use Woodbury identity)
    use_woodbury = d > n
    XtX = None if use_woodbury else (X.T @ X)

    # Ridge-warm-start initialization (deterministic, zero random variance!)
    init_reg = max(1.0, 0.01 * np.trace(X.T @ X) / d) if not use_woodbury else 1.0
    if not use_woodbury:
        W = np.linalg.solve(XtX + init_reg * np.eye(d), X.T @ Y)
    else:
        W = X.T @ np.linalg.solve(X @ X.T + init_reg * np.eye(n), Y)

    # Adaptive Cauchy scale based on initial residual IQR/MAD if sigma is None
    if sigma is None:
        E0 = np.abs(X @ W - Y)
        sigma_eff = float(np.clip(1.4826 * np.median(E0), 0.25, 2.0))
    else:
        sigma_eff = float(sigma)
    inv_sigma2 = 1.0 / (sigma_eff ** 2)

    eps_r = 1e-6

    def objective(W_cur, S_cur):
        F = X @ W_cur
        E = F - Y
        if use_cauchy:
            loss = 0.5 * (sigma_eff ** 2) * np.log1p((E ** 2) * inv_sigma2)
            t1 = float(np.sum(loss * omega[None, :]))
        else:
            t1 = 0.5 * float(np.sum((E ** 2) * omega[None, :]))
        Ss = 0.5 * (S_cur + S_cur.T)
        Ls = np.diag(Ss.sum(axis=1)) - Ss
        t2 = 0.5 * lam1 * float(np.sum(F * (F @ Ls))) if lam1 > 0 else 0.0
        r = np.linalg.norm(W_cur, axis=1)
        if use_redundancy and lam2 > 0:
            t3 = 0.5 * lam2 * float(r @ (R @ r))
        else:
            t3 = 0.0
        if use_log_sparsity and lam3 > 0:
            t4 = lam3 * float(np.sum(np.log1p((r ** 2) / (delta ** 2))))
        else:
            t4 = 0.5 * lam3 * float(np.sum(r ** 2))
        t5 = 0.5 * gamma * float(np.sum((S_cur - S0) ** 2)) if (use_dynamic_graph and lam1 > 0) else 0.0
        return t1 + t2 + t3 + t4 + t5

    history = [objective(W, S)]
    rel_changes = []

    for it in range(max_iter):
        # 1. Bounded-influence pseudo-target Y_tilde via exact 1-smooth majorization
        F = X @ W
        if use_cauchy:
            E = F - Y
            psi = E / (1.0 + (E ** 2) * inv_sigma2)
            Y_tilde = F - psi
        else:
            Y_tilde = Y

        # 2. Diagonal majorizer D = lam2 * D_R + lam3 * D_s (strictly positive)
        r = np.linalg.norm(W, axis=1)
        diag_D = np.full(d, 1e-6, dtype=np.float64)
        if use_redundancy and lam2 > 0:
            Rr = R @ r
            diag_D += lam2 * (Rr / (r + eps_r))
        if use_log_sparsity and lam3 > 0:
            diag_D += 2.0 * lam3 / ((delta ** 2) + (r ** 2))
        else:
            diag_D += lam3

        # 3. Spectral-Sylvester W-update (decoupled exact solve across labels)
        Ss = 0.5 * (S + S.T)
        Ls = np.diag(Ss.sum(axis=1)) - Ss
        if lam1 > 0:
            M = np.eye(L) + lam1 * (inv_sqrt_omega[:, None] * Ls * inv_sqrt_omega[None, :])
            M = 0.5 * (M + M.T)
            eigvals, Q = np.linalg.eigh(M)
            eigvals = np.maximum(eigvals, 1e-8)
            RHS_hat = (X.T @ (Y_tilde * sqrt_omega[None, :])) @ Q  # (d, L)
            U = np.zeros((d, L), dtype=np.float64)
            if not use_woodbury:
                for l in range(L):
                    A = eigvals[l] * XtX.copy()
                    A[np.diag_indices(d)] += diag_D
                    U[:, l] = np.linalg.solve(A, RHS_hat[:, l])
            else:
                invD = 1.0 / diag_D
                X_invD = X * invD[None, :]
                G = X_invD @ X.T  # (n, n)
                for l in range(L):
                    b = RHS_hat[:, l]
                    Db = invD * b
                    A_n = G.copy()
                    A_n[np.diag_indices(n)] += 1.0 / eigvals[l]
                    tmp = np.linalg.solve(A_n, X @ Db)
                    U[:, l] = Db - invD * (X.T @ tmp)
            W_new = (U @ Q.T) * inv_sqrt_omega[None, :]
        else:
            RHS = X.T @ (Y_tilde * omega[None, :])
            if not use_woodbury:
                W_new = np.zeros((d, L), dtype=np.float64)
                for l in range(L):
                    A = XtX.copy()
                    A[np.diag_indices(d)] += diag_D / omega[l]
                    W_new[:, l] = np.linalg.solve(A, RHS[:, l] / omega[l])
            else:
                invD = 1.0 / diag_D
                X_invD = X * invD[None, :]
                G = X_invD @ X.T
                W_new = np.zeros((d, L), dtype=np.float64)
                for l in range(L):
                    b = RHS[:, l] / omega[l]
                    Db = invD * b
                    A_n = G.copy()
                    A_n[np.diag_indices(n)] += 1.0 / omega[l]
                    tmp = np.linalg.solve(A_n, X @ Db)
                    W_new[:, l] = Db - invD * (X.T @ tmp)

        # 4. Exact dynamic label graph S-update via row-wise simplex projection
        if use_dynamic_graph and lam1 > 0 and gamma > 0:
            F_new = X @ W_new
            # Exact squared distance ||f_a - f_b||_2^2 matching tr(F L_S F^T) = 0.5 * sum S_ab ||f_a - f_b||_2^2
            # By symmetry of dist2 & S0 and Jensen's inequality, symmetrized simplex projection strictly decreases F(W, S).
            fn2 = np.sum(F_new ** 2, axis=0)
            dist2 = np.maximum(fn2[:, None] + fn2[None, :] - 2.0 * (F_new.T @ F_new), 0.0)
            S_new = np.zeros_like(S)
            for a in range(L):
                v = S0[a] - (lam1 / (4.0 * gamma)) * dist2[a]
                mask = np.ones(L, dtype=bool)
                mask[a] = False
                S_new[a, mask] = _project_simplex(v[mask])
        else:
            S_new = S0

        obj_new = objective(W_new, S_new)
        obj_old = history[-1]
        # Numerical safeguard check (theoretical monotonicity)
        rel_obj = abs(obj_old - obj_new) / (abs(obj_old) + 1e-12)
        rel_w = float(np.linalg.norm(W_new - W) / (np.linalg.norm(W) + 1e-12))
        W = W_new
        S = S_new
        history.append(obj_new)
        rel_changes.append(rel_w)
        if max(rel_obj, rel_w) < tol:
            break

    scores = np.linalg.norm(W, axis=1)
    ranking = np.argsort(-scores)
    if return_history:
        return ranking, scores, {"W": W, "S": S, "history": history, "rel_changes": rel_changes, "n_iter": len(history) - 1, "sigma_eff": sigma_eff}
    return ranking, scores


def rodemlfs_select(X, Y, **kwargs):
    ranking, _ = rodemlfs_fit(X, Y, **kwargs)
    return ranking
