"""One-step system GMM (Blundell and Bond) with collapsed instruments, as section 3 of the paper describes.

Equation (2): p_it on p_i,t-1 and the regressors, firm effect mu_i. Two equations per firm:
  difference rows (year t): dp_t on dX_t (time-invariant dummies difference out, the constant drops);
  level rows (year t):      p_t on X_t, the dummies and a constant.
GMM-style instruments, collapsed (one column per variable and lag):
  difference rows: level of v at t-k for k in diff_lags;
  level rows:      difference of v at t-level_lag.
For the lagged dependent variable v is p itself, so lag k means p_t-k.
IV-style instruments: the dummies and the constant, in the level rows (dummies_eq = "level") or in both
("both": differenced in the difference rows, as xtabond2's iv() default).
One-step weight from the xtabond2 h(3) matrix; robust (firm-clustered) one-step variance; Hansen J at one-step residuals.
"""
import numpy as np
import pandas as pd


def lagged(df, col, k):
    """col of the same firm k years earlier (NaN when that year is absent)."""
    s = df[["bvd_id", "year", col]].copy()
    s["year"] += k
    return df[["bvd_id", "year"]].merge(s, on=["bvd_id", "year"], how="left")[col].to_numpy()


def estimate(panel, regs, inst_vars, s):
    """panel: one row per firm-year with p and the regressors (regs excludes the lagged dependent variable)."""
    d = panel.sort_values(["bvd_id", "year"]).reset_index(drop=True)
    names = ["p_l1"] + list(regs)
    d["p_l1"] = lagged(d, "p", 1)
    # dummies (level values); one category of each dropped, as with a constant
    dums = []
    for c in s["dummies"]:
        dd = pd.get_dummies(d[c].astype(str), prefix=c, dtype=float)
        dd = dd.iloc[:, 1:]
        dums.append(dd)
    D = pd.concat(dums, axis=1) if dums else pd.DataFrame(index=d.index)
    D = D.loc[:, D.std() > 0]
    dnames = list(D.columns)
    for c in dnames:
        d[c] = D[c].to_numpy()

    X = d[names].to_numpy(float)
    Xl1 = np.column_stack([lagged(d, c, 1) for c in names])
    y = d["p"].to_numpy(float)
    yl1 = d["p_l1"].to_numpy(float)
    Dm = d[dnames].to_numpy(float) if dnames else np.zeros((len(d), 0))
    Dml1 = np.column_stack([lagged(d, c, 1) for c in dnames]) if dnames else np.zeros((len(d), 0))

    a, b = s["diff_lags"]
    L = s["level_lag"]
    zd = np.column_stack([np.nan_to_num(lagged(d, v, k)) for v in inst_vars for k in range(a, b + 1)])
    zl = np.column_stack([np.nan_to_num(lagged(d, v, L) - lagged(d, v, L + 1)) for v in inst_vars])

    ok_d = np.isfinite(y) & np.isfinite(yl1) & np.isfinite(X).all(1) & np.isfinite(Xl1).all(1)
    if s["dummies_eq"] == "both":
        ok_d &= np.isfinite(Dml1).all(1)
    ok_l = np.isfinite(y) & np.isfinite(X).all(1)

    k_d, k_l = zd.shape[1], zl.shape[1]
    n_iv = len(dnames) + (1 if s["constant"] else 0)
    # columns of Z: [gmm diff | gmm level | iv]
    nz = k_d + k_l + n_iv
    nx = len(names) + len(dnames) + (1 if s["constant"] else 0)

    rows_X, rows_y, rows_Z, rows_id, rows_t, rows_eq = [], [], [], [], [], []
    # difference rows
    i = np.where(ok_d)[0]
    Xd = np.column_stack([X[i] - Xl1[i], Dm[i] - Dml1[i] if dnames else np.zeros((len(i), 0))]
                         + ([np.zeros(len(i))] if s["constant"] else []))
    Zd = np.zeros((len(i), nz))
    Zd[:, :k_d] = zd[i]
    if s["dummies_eq"] == "both" and dnames:
        Zd[:, k_d + k_l:k_d + k_l + len(dnames)] = Dm[i] - Dml1[i]
    rows_X.append(Xd); rows_y.append(y[i] - yl1[i]); rows_Z.append(Zd)
    rows_id.append(d.bvd_id.to_numpy()[i]); rows_t.append(d.year.to_numpy()[i]); rows_eq.append(np.zeros(len(i), int))
    # level rows
    j = np.where(ok_l)[0]
    Xl = np.column_stack([X[j], Dm[j]] + ([np.ones(len(j))] if s["constant"] else []))
    Zl = np.zeros((len(j), nz))
    Zl[:, k_d:k_d + k_l] = zl[j]
    Zl[:, k_d + k_l:k_d + k_l + len(dnames)] = Dm[j]
    if s["constant"]:
        Zl[:, -1] = 1.0
    rows_X.append(Xl); rows_y.append(y[j]); rows_Z.append(Zl)
    rows_id.append(d.bvd_id.to_numpy()[j]); rows_t.append(d.year.to_numpy()[j]); rows_eq.append(np.ones(len(j), int))

    Xs, ys, Zs = np.vstack(rows_X), np.concatenate(rows_y), np.vstack(rows_Z)
    ids, ts, eq = np.concatenate(rows_id), np.concatenate(rows_t), np.concatenate(rows_eq)
    # drop instrument columns that are all zero, and regressor columns that are all zero (e.g. a dummy with no row)
    zkeep = np.abs(Zs).sum(0) > 0
    Zs = Zs[:, zkeep]
    xnames = names + dnames + (["_cons"] if s["constant"] else [])
    xkeep = np.abs(Xs).sum(0) > 0
    Xs = Xs[:, xkeep]
    xnames = [n for n, k in zip(xnames, xkeep) if k]

    order = np.lexsort((ts, eq, ids))
    Xs, ys, Zs, ids, ts, eq = Xs[order], ys[order], Zs[order], ids[order], ts[order], eq[order]
    _, start = np.unique(ids, return_index=True)
    bounds = list(start) + [len(ids)]

    ZHZ = np.zeros((Zs.shape[1], Zs.shape[1]))
    for g0, g1 in zip(bounds[:-1], bounds[1:]):
        t, e = ts[g0:g1], eq[g0:g1]
        H = np.zeros((g1 - g0, g1 - g0))
        C = np.zeros_like(H)
        dd = (e[:, None] == 0) & (e[None, :] == 0)
        ll = (e[:, None] == 1) & (e[None, :] == 1)
        dl = (e[:, None] == 0) & (e[None, :] == 1)
        lag = t[:, None] - t[None, :]
        H[dd & (lag == 0)] = 2
        H[dd & (np.abs(lag) == 1)] = -1
        H[ll & (lag == 0)] = 1
        C[dl & (lag == 0)] = 1      # cov(de_t, e_t)
        C[dl & (lag == 1)] = -1     # cov(de_t, e_t-1)
        H = H + C + C.T
        Zi = Zs[g0:g1]
        ZHZ += Zi.T @ H @ Zi
    W = np.linalg.pinv(ZHZ)
    ZX, Zy = Zs.T @ Xs, Zs.T @ ys
    A = ZX.T @ W @ ZX
    Ainv = np.linalg.pinv(A)
    beta = Ainv @ ZX.T @ W @ Zy
    u = ys - Xs @ beta
    gi = np.zeros((len(bounds) - 1, Zs.shape[1]))
    for n, (g0, g1) in enumerate(zip(bounds[:-1], bounds[1:])):
        gi[n] = Zs[g0:g1].T @ u[g0:g1]
    S = gi.T @ gi
    V = Ainv @ ZX.T @ W @ S @ W @ ZX @ Ainv
    se = np.sqrt(np.diag(V))
    gbar = gi.sum(0)
    Sinv = np.linalg.pinv(S)
    hansen = float(gbar @ Sinv @ gbar)
    n_inst = int(np.linalg.matrix_rank(Zs))
    # degrees of freedom of the Hansen test from the rank of the regressors: a year dummy for every year of the sample
    # plus the constant are collinear (second check, 28 December 2026); pinv leaves the other coefficients unchanged
    res = pd.DataFrame({"coef": beta, "se": se}, index=xnames)
    info = {"obs": int((eq == 1).sum()), "firms": len(bounds) - 1, "instruments": n_inst,
            "hansen": hansen, "hansen_df": n_inst - int(np.linalg.matrix_rank(Xs)), "diff_rows": int((eq == 0).sum())}
    return res, info
