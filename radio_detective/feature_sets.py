"""Proposal check: feature sets A vs B vs C, the Random Forest, and permutation importance.

  A = audio features (our 41 hand-made features from the 3 s clip)
  B = MPX feature: rho = energy of the L-R stereo band (23-53 kHz) / energy of L+R (0-15 kHz),
      in dB, per clip, from Arshi's receiver log (mpx_ratio_db). It only exists for the
      89.0 MHz sessions (A_S01, A_S02), so A/B/C is compared there: the proposal's Station A test.
  C = A and B together

Each set is trained on one session and tested on the other (both ways), with:
  majority baseline, logistic regression, and the proposal's Random Forest.
Permutation importance (on the held-out session) shows which features the forest actually uses.

Part 2: Random Forest vs logistic regression on ALL used sessions (every session held out
once, like E3), on the hand-made features and on VGGish.

    python3 feature_sets.py        (needs run_all.py to have run once; about 1 minute)
Results: outputs/feature_sets/summary.json and feature_sets.png
"""
import csv, json, glob
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance

from detective import config, data
from detective.handmade import FEATURE_NAMES

OUT = config.OUTPUT_DIR / "feature_sets"
SEED = 0


def rho_values():
    """clip file -> mpx_ratio_db from any csv in data/ that has it."""
    out = {}
    for f in sorted(glob.glob(str(config.DATA_DIR / "**" / "*.csv"), recursive=True)):
        with open(f, newline="", encoding="utf-8-sig") as fh:
            r = csv.DictReader(fh)
            if not r.fieldnames or "mpx_ratio_db" not in r.fieldnames:
                continue
            for row in r:
                try:
                    out[row["clip_id"] + ".wav"] = float(row["mpx_ratio_db"])
                except (KeyError, ValueError):
                    pass
    return out


def models():
    return {
        "majority baseline": None,
        "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
        # the proposal's main model; settings fixed in advance (only 2 sessions here, so no tuning)
        "Random Forest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                        random_state=SEED, n_jobs=1),
    }


def scores(y, pred):
    acc = float(np.mean(pred == y))
    f1 = []
    for k in (0, 1):
        tp = np.sum((pred == k) & (y == k)); fp = np.sum((pred == k) & (y != k)); fn = np.sum((pred != k) & (y == k))
        f1.append(2 * tp / max(1, 2 * tp + fp + fn))
    return dict(acc=round(acc, 4), f1=round(float(np.mean(f1)), 4), speech_acc=round(float(np.mean(pred[y == 1] == 1)), 4) if (y == 1).any() else None,
                music_acc=round(float(np.mean(pred[y == 0] == 0)), 4) if (y == 0).any() else None, n=int(len(y)))


def loso(X, y, groups, make):
    """Every session held out once; returns pooled predictions and per-session scores."""
    pred = np.zeros_like(y)
    per = {}
    for g in sorted(set(groups)):
        te = groups == g; tr = ~te
        if make is None:
            pred[te] = int(np.mean(y[tr]) >= 0.5)
        else:
            m = make().fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        per[g] = scores(y[te], pred[te])
    return pred, per


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = data.list_clips()                       # used sessions, SPEECH/MUSIC only
    hm = np.load(config.CACHE_DIR / "handmade.npz", allow_pickle=True)
    vg = np.load(config.CACHE_DIR / "vggish.npz", allow_pickle=True)
    hi = {f: i for i, f in enumerate(hm["files"])}; vi = {f: i for i, f in enumerate(vg["files"])}
    rho = rho_values()
    res = dict(rho_sessions=sorted({c.session for c in clips if c.file in rho}))

    # ---------- part 1: A vs B vs C on the clips that have rho
    sel = [c for c in clips if c.file in rho]
    y = np.array([c.label == "SPEECH" for c in sel], int)
    g = np.array([c.session for c in sel])
    A = np.array([hm["X"][hi[c.file]] for c in sel])
    B = np.array([[rho[c.file]] for c in sel])
    sets = {"A: audio (41 features)": A, "B: MPX stereo ratio rho": B, "C: audio + rho": np.hstack([A, B])}
    names_C = list(FEATURE_NAMES) + ["rho (MPX L-R / L+R)"]
    table = []
    for sname, X in sets.items():
        for mname, make in models().items():
            pred, per = loso(X, y, g, make)
            table.append(dict(features=sname, model=mname, **scores(y, pred), per_session=per))
    res["abc"] = dict(n=len(sel), speech=int(y.sum()), music=int((1 - y).sum()), sessions=sorted(set(g)), table=table)
    # rho by class and session
    res["rho"] = {s: {lab: dict(median=round(float(np.median([rho[c.file] for c in sel if c.session == s and c.label == lab])), 2),
                               n=sum(1 for c in sel if c.session == s and c.label == lab))
                      for lab in ("SPEECH", "MUSIC")} for s in sorted(set(g))}
    res["rho_points"] = [[c.session, c.label, round(rho[c.file], 2)] for c in sel]

    # permutation importance: forest on C, measured on the held-out session, averaged over both folds
    imp = np.zeros(len(names_C))
    XC = sets["C: audio + rho"]
    for s in sorted(set(g)):
        te = g == s
        m = models()["Random Forest"]().fit(XC[~te], y[~te])
        pi = permutation_importance(m, XC[te], y[te], n_repeats=20, random_state=SEED, scoring="balanced_accuracy")
        imp += pi.importances_mean / len(set(g))
    order = np.argsort(-imp)
    res["importance"] = [[names_C[i], round(float(imp[i]), 4)] for i in order[:12]]
    res["rho_rank"] = int(np.where(order == len(names_C) - 1)[0][0]) + 1
    res["rho_importance"] = round(float(imp[-1]), 4)

    # ---------- part 2: RF vs LR on every used session
    y2 = np.array([c.label == "SPEECH" for c in clips], int)
    g2 = np.array([c.session for c in clips])
    H = np.array([hm["X"][hi[c.file]] for c in clips]); V = np.array([vg["E"][vi[c.file]] for c in clips])
    t2 = []
    for fname, X in [("hand-made audio (41)", H), ("VGGish (128)", V)]:
        for mname, make in models().items():
            if make is None and fname.startswith("VGGish"):
                continue
            pred, per = loso(X, y2, g2, make)
            t2.append(dict(features=fname, model=mname, **scores(y2, pred), per_session={k: v["acc"] for k, v in per.items()}))
    res["all"] = dict(n=len(clips), speech=int(y2.sum()), music=int((1 - y2).sum()), sessions=sorted(set(g2)), table=t2,
                      note="logistic regression here is sklearn's with fixed C=1 and no noisy copies; "
                           "the dashboard's main model (version 2) also picks lambda by LOSO and adds noisy training copies")
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    plot(res, OUT / "feature_sets.png")

    print(f"A vs B vs C on {res['abc']['n']} clips from {', '.join(res['abc']['sessions'])} "
          f"({res['abc']['speech']} speech, {res['abc']['music']} music), one session held out at a time:")
    for r in table:
        print(f"  {r['features']:26s} {r['model']:20s} acc {100 * r['acc']:5.1f}%  macro-F1 {r['f1']:.3f}  "
              f"speech {100 * (r['speech_acc'] or 0):5.1f}%  music {100 * (r['music_acc'] or 0):5.1f}%")
    print("rho medians:", res["rho"])
    print(f"permutation importance (forest on C): rho ranks {res['rho_rank']} of {len(names_C)}; top:",
          ", ".join(f"{n} {v:.3f}" for n, v in res["importance"][:5]))
    print(f"\nAll {res['all']['n']} clips, every session held out:")
    for r in t2:
        print(f"  {r['features']:22s} {r['model']:20s} acc {100 * r['acc']:5.1f}%  macro-F1 {r['f1']:.3f}")


def plot(res, png):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    T = [r for r in res["abc"]["table"] if r["model"] != "majority baseline"]
    labs = ["A", "B", "C"]
    for k, (mname, col) in enumerate([("logistic regression", "#a7b0c2"), ("Random Forest", "#4a8df6")]):
        v = [next(r["f1"] for r in T if r["model"] == mname and r["features"].startswith(l)) for l in labs]
        ax[0].bar(np.arange(3) + (k - .5) * .38, v, .36, color=col, label=mname)
    base = next(r["f1"] for r in res["abc"]["table"] if r["model"] == "majority baseline")
    ax[0].axhline(base, color="#8d97ad", ls="--", lw=1.2, label="majority baseline")
    ax[0].axhline(.9, color="#ef5b5b", ls=":", lw=1.5, label="0.90 target")
    ax[0].set(xticks=range(3), xticklabels=["A: audio", "B: MPX rho", "C: both"], ylim=(0, 1), ylabel="macro-F1",
              xlabel="feature set", title=f"89.0 MHz, one session held out ({res['abc']['n']} clips)")
    ax[0].legend(fontsize=8)
    for i, (s, lab) in enumerate([(s, l) for s in res["abc"]["sessions"] for l in ("SPEECH", "MUSIC")]):
        v = [p[2] for p in res["rho_points"] if p[0] == s and p[1] == lab]
        ax[1].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.15, .15, len(v)), v, s=12,
                      color="#4a8df6" if lab == "SPEECH" else "#f5a524", alpha=.7)
    ax[1].set(xticks=range(4), xticklabels=[f"{s}\n{l.lower()}" for s in res["abc"]["sessions"] for l in ("SPEECH", "MUSIC")],
              ylabel="rho (dB)", xlabel="session and class", title="MPX stereo ratio rho per clip")
    imp = res["importance"][:10][::-1]
    ax[2].barh([n for n, _ in imp], [v for _, v in imp], color=["#ef5b5b" if n.startswith("rho") else "#4a8df6" for n, _ in imp])
    ax[2].set(xlabel="drop in balanced accuracy when shuffled", ylabel="feature",
              title=f"Permutation importance (forest on C); rho ranks {res['rho_rank']}")
    for a in ax:
        a.grid(alpha=.3, axis="y" if a is not ax[2] else "x")
    fig.tight_layout(); fig.savefig(png, dpi=115); plt.close(fig)


if __name__ == "__main__":
    main()
