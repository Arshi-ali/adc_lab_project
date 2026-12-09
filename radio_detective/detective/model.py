"""Logistic regression written from scratch with numpy (same maths as the MATLAB version).

P(speech | x) = 1 / (1 + exp(-(b0 + beta . z)))   where z = standardised features.
Training minimises   sum_i w_i * logloss_i + lambda/2 * ||beta||^2
with Newton's method. w_i gives speech and music the same total weight.
"""
import numpy as np


def fit(X, y, lam):
    y = np.asarray(y, float)
    if y.min() == y.max():
        raise ValueError("training data needs both speech and music clips")
    mu = X.mean(0)
    sd = X.std(0, ddof=1); sd[sd == 0] = 1
    A = np.c_[np.ones(len(X)), (X - mu) / sd]
    n, d = A.shape
    sw = np.where(y == 1, n / (2 * (y == 1).sum()), n / (2 * (y == 0).sum()))
    R = lam * np.eye(d); R[0, 0] = 0                 # intercept not penalised
    b = np.zeros(d)
    for _ in range(100):
        p = 1 / (1 + np.exp(-A @ b))
        g = A.T @ (sw * (p - y)) + R @ b
        H = A.T @ (A * (sw * p * (1 - p))[:, None]) + R
        step = np.linalg.solve(H, g)
        b -= step
        if np.linalg.norm(step) < 1e-10:
            break
    return dict(mu=mu, sd=sd, b=b, lam=lam)


def predict_proba(m, X):
    Z = (np.atleast_2d(X) - m["mu"]) / m["sd"]
    return 1 / (1 + np.exp(-(m["b"][0] + Z @ m["b"][1:])))


def predict(m, X):
    return (predict_proba(m, X) >= 0.5).astype(int)


def fit_aug(X, XA, y, lam):
    """Train on clean clips + their noisy copies (XA: n x K x d, K may be 0)."""
    if XA is None or XA.shape[1] == 0:
        return fit(X, y, lam)
    K = XA.shape[1]
    return fit(np.vstack([X] + [XA[:, k] for k in range(K)]), np.tile(y, K + 1), lam)


def metrics(y, yhat):
    y = np.asarray(y); yhat = np.asarray(yhat)
    C = np.array([[np.sum((y == t) & (yhat == q)) for q in (0, 1)] for t in (0, 1)])
    f1 = []
    for c in (0, 1):
        tp = C[c, c]; fp = C[:, c].sum() - tp; fn = C[c, :].sum() - tp
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    present = [c for c in (0, 1) if C[c, :].sum() > 0]
    # macro-F1 only makes sense when the test set has both classes
    macro = float(np.mean(f1)) if len(present) == 2 else float("nan")
    return dict(acc=np.trace(C) / C.sum(), macroF1=macro, f1_music=f1[0], f1_speech=f1[1],
                C=C, n=int(C.sum()), one_class=len(present) < 2)


def choose_lambda(X, y, groups, grid, XA=None):
    """Leave-one-session-out on the TRAINING data only. Ties -> bigger lambda (simpler)."""
    groups = np.asarray(groups)
    # a session can only be held out if the rest still has both speech and music
    folds = [s for s in np.unique(groups) if len(set(y[groups != s])) == 2]
    used = np.isin(groups, folds)
    if len(folds) < 2 or len(set(y[used])) < 2:
        mid = grid[len(grid) // 2]          # too few sessions to compare: take the middle value
        return mid, np.full(len(grid), np.nan)
    scores = []
    for lam in grid:
        yhat = np.zeros(len(y), int)
        for s in folds:
            te = groups == s
            m = fit_aug(X[~te], None if XA is None else XA[~te], y[~te], lam)
            yhat[te] = predict(m, X[te])
        scores.append(metrics(y[used], yhat[used])["macroF1"])
    scores = np.array(scores)
    best = max(i for i in range(len(grid)) if scores[i] >= scores.max() - 1e-12)
    return grid[best], scores
