"""UNSURE answer: when P(speech) is close to 0.5 the model says UNSURE instead of guessing.

The model answers SPEECH if P > 0.5 + d, MUSIC if P < 0.5 - d, and UNSURE in between.
d (the half-width of the band) is picked from config.UNSURE_GRID using TRAINING
sessions only: leave-one-session-out inside the training data gives held-out
probabilities, and we take the smallest d whose answered clips reach
config.UNSURE_TARGET accuracy while still answering at least config.UNSURE_MIN_ANSWERED
of the clips. If no d manages both, we take the widest d that still answers enough.

nested_test() repeats that inside every E3 fold, so each test session is judged with a
band that was chosen without it (same idea as lambda).
"""
import numpy as np

from . import config
from .model import fit_aug, predict_proba


def decide(p, d):
    """1 = SPEECH, 0 = MUSIC, -1 = UNSURE."""
    p = np.asarray(p, float)
    out = np.where(p >= 0.5, 1, 0)
    out[np.abs(p - 0.5) <= d] = -1
    return out


def label(p, d):
    return {1: "SPEECH", 0: "MUSIC", -1: "UNSURE"}[int(decide([p], d)[0])]


def curve(p, y, grid=None):
    """For each d: share of clips answered, accuracy on the answered ones, and how many
    of the UNSURE clips would have been wrong anyway."""
    grid = config.UNSURE_GRID if grid is None else grid
    p = np.asarray(p, float); y = np.asarray(y)
    right = (p >= 0.5).astype(int) == y
    rows = []
    for d in grid:
        ans = np.abs(p - 0.5) > d
        rows.append(dict(d=float(d), answered=float(ans.mean()),
                         acc=float(right[ans].mean()) if ans.any() else float("nan"),
                         n_unsure=int((~ans).sum()), unsure_wrong=int((~ans & ~right).sum())))
    return rows


def pick(p, y, grid=None):
    rows = curve(p, y, grid)
    ok = [r for r in rows if r["answered"] >= config.UNSURE_MIN_ANSWERED]
    hit = [r for r in ok if r["acc"] >= config.UNSURE_TARGET]
    if hit:
        return hit[0]["d"], rows
    return (ok[-1]["d"] if ok else 0.0), rows


def held_out_probs(X, XA, y, groups, lam):
    """Leave-one-session-out probabilities with a fixed lambda (training data only)."""
    groups = np.asarray(groups)
    p = np.zeros(len(y))
    for s in np.unique(groups):
        te = groups == s
        tr = ~te
        if y[tr].min() == y[tr].max():      # a fold with one class can't be trained; skip it
            p[te] = np.nan
            continue
        m = fit_aug(X[tr], None if XA is None else XA[tr], y[tr], lam)
        p[te] = predict_proba(m, X[te])
    return p


def choose_band(X, XA, y, groups, lam):
    p = held_out_probs(X, XA, y, groups, lam)
    ok = ~np.isnan(p)
    d, rows = pick(p[ok], y[ok])
    return d, rows


def nested_test(X, XA, y, clips, e3):
    """e3 = result["E3"] from experiments.run_all (gives the outer probabilities and lambdas)."""
    sessions = np.array([c.session for c in clips])
    p = e3["p"]
    dec = np.zeros(len(y), int)
    per = {}
    for s in sorted(set(sessions)):
        te = sessions == s
        tr = ~te
        lam = e3["per_session"][s]["lam"]
        d, _ = choose_band(X[tr], None if XA is None else XA[tr], y[tr], sessions[tr], lam)
        dec[te] = decide(p[te], d)
        ans = dec[te] >= 0
        per[s] = dict(d=d, n=int(te.sum()), answered=int(ans.sum()),
                      acc=float((dec[te][ans] == y[te][ans]).mean()) if ans.any() else float("nan"))
    ans = dec >= 0
    right = (p >= 0.5).astype(int) == y
    return dict(decision=dec, per_session=per,
                answered=float(ans.mean()), n_answered=int(ans.sum()), n=len(y),
                acc_answered=float((dec[ans] == y[ans]).mean()),
                acc_all_forced=float(right.mean()),
                n_unsure=int((~ans).sum()), unsure_wrong=int((~ans & ~right).sum()),
                wrong_answered=int((ans & (dec != y)).sum()))


def unclear_embeddings(clips):
    """VGGish embeddings of the clips Arshi labelled EXCLUDED (mixed / unclear), cached.
    Falls back to the precomputed file if VGGish can't run on this computer."""
    from .data import read_clip
    cache = config.CACHE_DIR / "unclear.npz"
    pre = config.ROOT / "precomputed" / "unclear_emb.npz"
    names = [c.file for c in clips]
    for f in (cache, pre):
        if f.exists():
            z = np.load(f, allow_pickle=True)
            idx = {n: i for i, n in enumerate(z["files"])}
            if all(n in idx for n in names):
                return z["E"][[idx[n] for n in names]]
    from . import features, vggish          # needs torch, so only when there's no saved copy
    net = features._vggish_net()
    E = np.array([vggish.clip_embedding(net, read_clip(c.path)) for c in clips])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, E=E, files=np.array(names, dtype=object))
    return E


def unclear_check(clips, E, e3, nested, final_model, final_d):
    """What the model says on the unclear clips. 'fold' = the E3 model that never saw the
    clip's session, with that fold's band; 'final' = the demo model with its band."""
    rows = []
    for c, e in zip(clips, E):
        if c.session not in e3["fold_models"]:
            continue
        pf = float(predict_proba(e3["fold_models"][c.session], e)[0])
        pd = float(predict_proba(final_model, e)[0])
        rows.append(dict(file=c.file, session=c.session,
                         p_fold=pf, fold=label(pf, nested["per_session"][c.session]["d"]),
                         p_final=pd, final=label(pd, final_d)))
    return rows
