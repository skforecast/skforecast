"""
Prototype of hierarchical reconciliation with numpy + scipy only.

Not skforecast code: a throwaway prototype for the study in
dev/hierarchical_forecasting/ESTUDIO.md.

Conventions
-----------
- Nodes are ordered [aggregated nodes; bottom nodes], as in hierarchicalforecast.
- S is a scipy.sparse CSR matrix of shape (n, m): n nodes, m bottom series.
- y_hat has shape (n, h): one row per node, one column per forecast step.
- residuals has shape (T, n): one row per time point, aligned across nodes.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve


def build_hierarchy(
    bottom: pd.DataFrame, spec: list[list[str]], sep: str = "/"
) -> tuple[sp.csr_matrix, np.ndarray, dict[str, np.ndarray]]:
    """
    Build the summing matrix from the attributes of the bottom series.

    bottom: one row per bottom series, one column per attribute.
    spec: list of levels, each one a list of columns. The last one must
    identify the bottom series. `[]` is not used: the total is declared
    with a constant column.

    Returns S (n, m), the names of the n nodes and `tags`
    ({level name: node names}), with the naming rule of
    hierarchicalforecast.utils.aggregate (values joined with "/").
    """
    m = len(bottom)
    blocks, names, tags = [], [], {}
    for cols in spec:
        key = bottom[cols].astype(str).agg(sep.join, axis=1).to_numpy()
        codes, uniques = pd.factorize(key, sort=True)
        block = sp.csr_matrix(
            (np.ones(m), (codes, np.arange(m))), shape=(len(uniques), m)
        )
        blocks.append(block)
        names.append(np.asarray(uniques, dtype=object))
        tags[sep.join(cols)] = np.asarray(uniques, dtype=object)
    # The bottom block must be a permutation of the identity: reorder columns
    # so that it is exactly the identity.
    last = blocks[-1].tocoo()
    if last.shape[0] != m:
        raise ValueError("The last level of `spec` must identify the bottom series.")
    order = np.empty(m, dtype=int)
    order[last.row] = last.col
    S = sp.vstack(blocks, format="csr")[:, order]
    return S, np.concatenate(names), tags, order


def shrunk_covariance(residuals: np.ndarray, ridge: float = 2e-8) -> np.ndarray:
    """
    Schafer-Strimmer (2005) shrinkage of the covariance towards its diagonal,
    with the shrinkage intensity estimated on the correlation matrix.
    """
    T, n = residuals.shape
    X = residuals - residuals.mean(axis=0)
    cov = (X.T @ X) / (T - 1)
    sd = np.sqrt(np.diag(cov))
    Xs = X / (sd + ridge)
    Xs2 = Xs**2
    corr = (Xs.T @ Xs) / (T - 1)
    # Unbiased estimate of the variance of each correlation coefficient
    var_corr = (T / (T - 1) ** 3) * (Xs2.T @ Xs2 - (Xs.T @ Xs) ** 2 / T)
    np.fill_diagonal(var_corr, 0.0)
    corr_off = corr.copy()
    np.fill_diagonal(corr_off, 0.0)
    lam = var_corr.sum() / ((corr_off**2).sum() + ridge)
    lam = float(np.clip(lam, 0.0, 1.0))
    W = (1.0 - lam) * cov
    W[np.diag_indices(n)] = np.maximum(np.diag(cov), ridge)
    return W, lam


def top_down_proportions(y_bottom_hist: np.ndarray, y_total_hist: np.ndarray,
                         method: str = "average_proportions") -> np.ndarray:
    """Historical proportions of each bottom series (Gross and Sohl, 1990)."""
    if method == "average_proportions":
        return np.nanmean(y_bottom_hist / y_total_hist[:, None], axis=0)
    if method == "proportion_averages":
        return np.nanmean(y_bottom_hist, axis=0) / np.nanmean(y_total_hist)
    raise ValueError(method)


def reconcile(
    y_hat: np.ndarray,
    S: sp.csr_matrix,
    method: str = "wls_struct",
    residuals: np.ndarray | None = None,
    proportions: np.ndarray | None = None,
    ridge: float = 2e-8,
    return_info: bool = False,
):
    """
    Reconcile base forecasts.

    method: 'bottom_up', 'top_down', 'ols', 'wls_struct', 'wls_var',
    'mint_cov', 'mint_shrink'.

    The trace minimization methods use the constraint form
        y_tilde = y_hat - W C' (C W C')^-1 C y_hat,   C = [I, -A]
    where A is the aggregation block of S. Only a system of size
    n_agg x n_agg is solved (never m x m or n x n), which is the cheap form
    when there are many more bottom series than aggregated nodes.
    """
    n, m = S.shape
    na = n - m
    A = S[:na]
    y_hat = np.asarray(y_hat, dtype=float)
    squeeze = y_hat.ndim == 1
    if squeeze:
        y_hat = y_hat[:, None]
    info = {}

    if method == "bottom_up":
        out = S @ y_hat[na:]
    elif method == "top_down":
        # Only the forecast of the total (first row) is used.
        out = S @ (proportions[:, None] * y_hat[0][None, :])
    elif method in ("ols", "wls_struct", "wls_var"):
        if method == "ols":
            w = np.ones(n)
        elif method == "wls_struct":
            w = np.asarray(S.sum(axis=1)).ravel()
        else:
            # Same definition as hierarchicalforecast.MinTrace: mean of the
            # squared residuals (not centered) plus a small ridge.
            w = np.nansum(residuals**2, axis=0) / residuals.shape[0] + ridge
        wa, wb = w[:na], w[na:]
        AD = A.multiply(wb[None, :]).tocsr()            # A diag(wb)
        CWCt = (AD @ A.T).toarray()
        CWCt[np.diag_indices(na)] += wa
        r = y_hat[:na] - A @ y_hat[na:]                 # incoherence of the base
        z = cho_solve(cho_factor(CWCt, overwrite_a=True, check_finite=False), r)
        out = y_hat.copy()
        out[:na] -= wa[:, None] * z
        out[na:] += wb[:, None] * (A.T @ z)
    elif method in ("mint_cov", "mint_shrink"):
        if method == "mint_cov":
            W = np.cov(residuals.T)
        else:
            W, lam = shrunk_covariance(residuals, ridge=ridge)
            info["lambda"] = lam
        Ad = A  # sparse
        # C W = [W_aa - A W_ba, W_ab - A W_bb]   (na x n)
        CW = W[:na, :] - Ad @ W[na:, :]
        CWCt = CW[:, :na] - (Ad @ CW[:, na:].T).T
        r = y_hat[:na] - A @ y_hat[na:]
        z = np.linalg.solve(CWCt, r)
        out = y_hat - CW.T @ z
    else:
        raise ValueError(f"Unknown method {method}")

    if squeeze:
        out = out[:, 0]
    return (out, info) if return_info else out


def projection_matrix(S: sp.csr_matrix, w: np.ndarray) -> np.ndarray:
    """Dense SP (n x n) for a diagonal W: used to reconcile many samples at once."""
    n, m = S.shape
    na = n - m
    A = S[:na]
    wa, wb = w[:na], w[na:]
    CWCt = (A.multiply(wb[None, :]).tocsr() @ A.T).toarray()
    CWCt[np.diag_indices(na)] += wa
    C = sp.hstack([sp.identity(na), -A]).toarray()
    WCt = (C * w[None, :]).T
    return np.eye(n) - WCt @ np.linalg.solve(CWCt, C)


def shrinkage_intensity_lowrank(residuals: np.ndarray, ridge: float = 2e-8):
    """
    Same shrinkage intensity as `shrunk_covariance`, computed with T x T Gram
    matrices: no n x n matrix is created. Cost O(n T^2).
    """
    T, n = residuals.shape
    X = residuals - residuals.mean(axis=0)
    var = (X**2).sum(axis=0) / (T - 1)
    Xs = X / (np.sqrt(var) + ridge)
    G = Xs @ Xs.T                                    # (T, T)
    s2 = (Xs**2).sum(axis=0)                         # diag of Xs'Xs
    s4 = (Xs**4).sum(axis=0)                         # diag of Xs2'Xs2
    sum_sq_all = (G**2).sum()                        # sum_ij (Xs'Xs)_ij^2
    sum_xs2_all = ((Xs**2).sum(axis=1) ** 2).sum()   # sum_ij (Xs2'Xs2)_ij
    num = (T / (T - 1) ** 3) * ((sum_xs2_all - s4.sum()) - (sum_sq_all - (s2**2).sum()) / T)
    den = (sum_sq_all - (s2**2).sum()) / (T - 1) ** 2 + ridge
    return float(np.clip(num / den, 0.0, 1.0)), X, var


def reconcile_mint_shrink_lowrank(y_hat, S, residuals, ridge: float = 2e-8,
                                  return_info: bool = False):
    """
    MinT with the shrunk covariance W = lam * diag(var) + (1 - lam) * X'X / (T - 1),
    without creating W (n x n). Only C W C' (n_agg x n_agg) is created.
    """
    n, m = S.shape
    na = n - m
    A = S[:na]
    T = residuals.shape[0]
    lam, X, var = shrinkage_intensity_lowrank(residuals, ridge)
    k = (1.0 - lam) / (T - 1)
    # W = k X'X + diag(d): off-diagonal (1 - lam) cov, diagonal max(var, ridge).
    # The floor keeps the system solvable when a node has zero variance
    # (for example, a product without sales in the whole window).
    d = np.maximum(var, ridge) - (1.0 - lam) * var
    da, db = d[:na], d[na:]
    XCt = X[:, :na] - (A @ X[:, na:].T).T            # X C'  (T, na)
    CWCt = (A.multiply(db[None, :]).tocsr() @ A.T).toarray()
    CWCt[np.diag_indices(na)] += da
    CWCt += k * (XCt.T @ XCt)
    r = y_hat[:na] - A @ y_hat[na:]
    # Diagonal scaling: the variances of the nodes span many orders of magnitude.
    sc = 1.0 / np.sqrt(np.diag(CWCt))
    CWCt *= sc[:, None]
    CWCt *= sc[None, :]
    z = sc[:, None] * cho_solve(
        cho_factor(CWCt, overwrite_a=True, check_finite=False), sc[:, None] * r)
    out = y_hat - k * (X.T @ (XCt @ z))
    out[:na] -= da[:, None] * z
    out[na:] += db[:, None] * (A.T @ z)
    return (out, {"lambda": lam}) if return_info else out
