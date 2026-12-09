"""The three tests. Whole sessions are held out, never random clips, because
neighbouring clips share the same song or programme.

E1  our friend's split: TRAIN folders -> TEST folders (skipped when no TEST clips are left)
E2  every station held out: all sessions of one station frequency are the test set, in turn
E3  leave-one-session-out: every session is the test set once
"""
import numpy as np

from . import config
from .model import choose_lambda, fit_aug, predict, predict_proba, metrics


def _one(X, XA, y, sessions, tr, te):
    lam, cv = choose_lambda(X[tr], y[tr], sessions[tr], config.LAMBDA_GRID,
                            None if XA is None else XA[tr])
    m = fit_aug(X[tr], None if XA is None else XA[tr], y[tr], lam)
    p = predict_proba(m, X[te])
    yhat = (p >= 0.5).astype(int)
    train_acc = float(np.mean(predict(m, X[tr]) == y[tr]))
    return dict(lam=lam, cv_scores=cv, model=m, test_idx=np.where(te)[0], p=p, yhat=yhat,
                train_acc=train_acc, train_sessions=sorted(set(sessions[tr])),
                test_sessions=sorted(set(sessions[te])), **metrics(y[te], yhat))


def run_all(X, y, clips, XA=None, label=""):
    sessions = np.array([c.session for c in clips])
    split = np.array([c.split for c in clips])
    freq = np.array([c.freq or c.station for c in clips])
    out = {}
    print(f"\n[{label}]")
    tr, te = split == "TRAIN", split == "TEST"
    out["E1"] = _one(X, XA, y, sessions, tr, te) if te.any() and len(set(y[tr])) == 2 else None
    # E2: hold out every session of one station (frequency) at a time
    p2 = np.zeros(len(y)); per2 = {}
    for f in sorted(set(freq)):
        te = freq == f
        if len(set(y[~te])) < 2:
            p2[te] = np.nan; continue
        r = _one(X, XA, y, sessions, ~te, te)
        p2[te] = r["p"]
        per2[f] = dict(acc=r["acc"], n=int(te.sum()), sessions=sorted(set(sessions[te])),
                       speech=int(y[te].sum()), music=int((1 - y[te]).sum()))
    ok = ~np.isnan(p2)
    y2 = (p2[ok] >= 0.5).astype(int)
    out["E2"] = dict(p=p2[ok], test_idx=np.where(ok)[0], per_station=per2, **metrics(y[ok], y2))
    for k in ("E1", "E2"):
        r = out[k]
        if r is None:
            print(f"  {k}: skipped (no test clips left)"); continue
        f1 = "n/a (one class)" if r["one_class"] else f"{r['macroF1']:.3f}"
        print(f"  {k}: test accuracy {r['acc']:.3f}  macro-F1 {f1}")
    # E3: leave one session out
    p = np.zeros(len(y)); per = {}; fold_models = {}
    for s in sorted(set(sessions)):
        te = sessions == s
        r = _one(X, XA, y, sessions, ~te, te)
        p[te] = r["p"]; fold_models[s] = r["model"]
        per[s] = dict(acc=r["acc"], lam=r["lam"], n=int(te.sum()),
                      speech=int(y[te].sum()), music=int((1 - y[te]).sum()))
    yhat = (p >= 0.5).astype(int)
    out["E3"] = dict(p=p, yhat=yhat, per_session=per, fold_models=fold_models, **metrics(y, yhat))
    a = freq == "89.0"          # 89.0 MHz (folder A), the proposal's target station
    out["E3"]["station89"] = metrics(y[a], yhat[a])
    # simplest possible baseline: always guess the class that is more common in the training sessions
    maj = np.zeros(len(y), int)
    for s in sorted(set(sessions)):
        te = sessions == s
        maj[te] = int(y[~te].mean() >= 0.5)
    out["E3"]["majority"] = metrics(y, maj)
    print(f"  E3: all sessions {out['E3']['acc']:.3f} (macro-F1 {out['E3']['macroF1']:.3f})"
          f" | 89.0 MHz sessions {out['E3']['station89']['acc']:.3f}")
    # final model on everything (for the demo)
    lam, cv = choose_lambda(X, y, sessions, config.LAMBDA_GRID, XA)
    out["final"] = fit_aug(X, XA, y, lam)
    out["final_cv"] = cv
    out["n_train_rows"] = len(y) * (1 + (0 if XA is None else XA.shape[1]))
    return out


def noise_test(result, clips, y, noisy_feats):
    """E3 models (each never saw its test session) judge noisy copies of their test clips."""
    sessions = np.array([c.session for c in clips])
    out = {"clean": result["E3"]["acc"]}
    for snr, F in noisy_feats.items():
        yhat = np.zeros(len(y), int)
        for s, m in result["E3"]["fold_models"].items():
            te = sessions == s
            yhat[te] = predict(m, F[te])
        out[snr] = float(np.mean(yhat == y))
    return out
