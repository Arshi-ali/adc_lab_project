"""CNR sweep on our labelled clips (speech AND music), by broadcasting them again in software.

Our clips are audio only, so they can't have noise added to the radio signal directly.
Each clip is sent through a software FM transmitter (detective/fmtx.py: pre-emphasis,
19 kHz pilot, 75 kHz deviation, +250 kHz offset, 2 MS/s, 8-bit I/Q like the HackRF),
then white noise is added to the I/Q at a set CNR, then OUR receiver turns it back into
audio and the model that never trained on that clip's session labels it.

    python3 cnr_rebroadcast.py              (about 30-40 min with VGGish; results in outputs/cnr_rebroadcast/)
    python3 cnr_rebroadcast.py --quick      (6 clips, to check it runs)

The real-capture version (noise added to actual HackRF recordings) is cnr_sweep.py.
"""
import argparse, csv, time, zlib
from multiprocessing import Pool
import numpy as np

from detective import config, data, fmtx, cnr, receiver

OUT = config.OUTPUT_DIR / "cnr_rebroadcast"
CNRS = [20, 15, 12, 10, 8, 6, 4, 2, 0, -3, -6]
SEEDS = [0, 1, 2]                      # the proposal: 3 noise seeds per level
PER = {"SPEECH": 10, "MUSIC": 15}      # clips per session per class (C_S01 is the only all-music session: 20)
EXAMPLE_CNRS = [None, 10, 6, 2, 0, -3, -6]


def pick_clips(quick=False):
    """A spread of clips from every used session: every k-th clip, so all recordings are covered."""
    out = []
    by = {}
    for c in data.list_clips():
        by.setdefault((c.session, c.label), []).append(c)
    for (s, lab), cs in sorted(by.items()):
        n = 20 if s == "C_S01" else PER[lab]
        if quick:
            n = 1
        idx = np.linspace(0, len(cs) - 1, min(n, len(cs))).round().astype(int)
        out += [cs[i] for i in sorted(set(idx))]
    return out


def noise_at(iq, target_db, name, seed, C):
    """iq + complex white noise so that CNR (station power C in 200 kHz / noise in 200 kHz) = target.
    Same formula as cnr.add_noise; the clean signal's own noise is ~47 dB down, so it's ignored."""
    n0 = C / (cnr.B_CHANNEL * 10 ** (target_db / 10))
    sigma = np.float32(np.sqrt(n0 * receiver.FS_IQ / 2))
    rng = np.random.default_rng(zlib.crc32(f"{name}|{target_db}|{seed}".encode()))
    w = rng.standard_normal(2 * iq.size, dtype=np.float32) * sigma
    return iq + (w[0::2] + 1j * w[1::2]).astype(np.complex64)


_NET = _FOLDS = None


def _init():
    global _NET, _FOLDS
    import torch
    torch.set_num_threads(1)
    from detective import vggish
    _NET = vggish.load()
    z = np.load(config.OUTPUT_DIR / "vggish_fold_models.npz")
    _FOLDS = {s: dict(mu=z[f"{s}__mu"], sd=z[f"{s}__sd"], b=z[f"{s}__b"]) for s in {k.split("__")[0] for k in z.files}}


def run_clip(args):
    """All CNRs and seeds for one clip. Returns result rows (+ example audio for a few clips)."""
    c, want_examples, levels, clean = args
    from scipy import signal
    from detective import vggish
    from detective.model import predict_proba
    model = _FOLDS[c.session]
    x = data.read_clip(c.path)
    pad = 4000                                         # 0.25 s of mirrored audio each side
    xp = np.r_[x[pad:0:-1], x, x[-2:-pad - 2:-1]]
    iq = fmtx.transmit(xp)                             # sent once, noise added many times
    m0 = cnr.measure(iq)
    y = int(c.label == "SPEECH")
    p_orig = float(predict_proba(model, vggish.clip_embedding(_NET, x)[None])[0])
    rows, ex = [], {}
    for target in levels:
        for seed in ([0] if target is None else SEEDS):
            z = iq if target is None else noise_at(iq, target, c.file, seed, m0["C"])
            mpx, a48 = receiver.demodulate(z)
            a16 = signal.resample_poly(a48, 1, 3)[pad:pad + x.size]
            p = float(predict_proba(model, vggish.clip_embedding(_NET, a16)[None])[0])
            pred = int(p >= 0.5)
            if target is None:
                clean = pred
            meas = cnr.measure(z)["cnr_db"] if seed == 0 else ""
            rows.append(dict(file=c.file, session=c.session, freq=c.freq, label=c.label,
                             target="clean" if target is None else f"{target:g} dB", target_db="" if target is None else target,
                             seed=seed, cnr_db=round(meas, 2) if meas != "" else "", pilot_db=round(receiver.pilot_db(mpx)[0], 2),
                             p_original=round(p_orig, 4), p_speech=round(p, 4), predicted=["MUSIC", "SPEECH"][pred],
                             correct=int(pred == y), same_as_clean=int(pred == clean)))
            if want_examples and seed == 0 and target in EXAMPLE_CNRS:
                ex[target] = a16.astype(np.float32)
    return rows, (c.file, c.label, ex) if want_examples else None


def summarise(rows):
    out = []
    for tag in ["clean"] + [f"{t:g} dB" for t in CNRS]:
        R = [r for r in rows if r["target"] == tag]
        if not R:
            continue
        def acc(rs): return float(np.mean([r["correct"] for r in rs])) if rs else float("nan")
        sp = [r for r in R if r["label"] == "SPEECH"]; mu = [r for r in R if r["label"] == "MUSIC"]
        per_seed = [acc([r for r in R if r["seed"] == s]) for s in sorted({r["seed"] for r in R})]
        # macro-F1 over everything at this level
        tp = sum(r["correct"] for r in sp); fn = len(sp) - tp; tn = sum(r["correct"] for r in mu); fp = len(mu) - tn
        f1s = 2 * tp / max(1, 2 * tp + fp + fn); f1m = 2 * tn / max(1, 2 * tn + fn + fp)
        meas = [r["cnr_db"] for r in R if r["cnr_db"] != ""]
        out.append(dict(target=tag, cnr_db=round(float(np.median(meas)), 2), n_clips=len({r["file"] for r in R}), n_runs=len(R),
                        accuracy=round(acc(R), 4), acc_seed_min=round(min(per_seed), 4), acc_seed_max=round(max(per_seed), 4),
                        speech_acc=round(acc(sp), 4), music_acc=round(acc(mu), 4), macro_f1=round((f1s + f1m) / 2, 4),
                        same_as_clean=round(float(np.mean([r["same_as_clean"] for r in R])), 4),
                        pilot_db=round(float(np.median([r["pilot_db"] for r in R])), 2)))
    return out


def plot(summ, png):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = [s for s in summ if s["target"] != "clean"]
    x = [s["cnr_db"] for s in S]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax[0].plot(x, [100 * s["speech_acc"] for s in S], "o-", color="#4a8df6", lw=2.5, label="speech clips")
    ax[0].plot(x, [100 * s["music_acc"] for s in S], "s-", color="#f5a524", lw=2.5, label="music clips")
    ax[0].plot(x, [100 * s["accuracy"] for s in S], "-", color="#26324a", lw=1.5, label="all clips")
    ax[0].fill_between(x, [100 * s["acc_seed_min"] for s in S], [100 * s["acc_seed_max"] for s in S], color="#26324a", alpha=.12,
                       label="all clips, range over 3 noise seeds")
    ax[0].axhline(90, color="#ef5b5b", ls=":", lw=1.5, label="90 % goal")
    ax[0].axvspan(8, 12, color="#8d97ad", alpha=.12, label="FM threshold (~10 dB)")
    ax[0].set(xlabel="CNR (dB)  (left = good reception, right = bad)", ylabel="accuracy (%)", ylim=(0, 102),
              title="Model accuracy vs reception quality")
    ax[1].plot(x, [s["pilot_db"] for s in S], "o-", color="#26324a", lw=2.5)
    ax[1].axhline(10, color="#ef5b5b", ls=":", lw=1.5, label="10 dB ('clear station' check)")
    ax[1].set(xlabel="CNR (dB)", ylabel="19 kHz pilot (dB)", title="Pilot vs reception quality")
    for a in ax:
        a.invert_xaxis(); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(f"CNR sweep on our clips, re-broadcast in software: {S[0]['n_clips']} clips x 3 noise seeds per level, "
                 "judged by the model that never trained on their session", fontsize=10)
    fig.tight_layout(); fig.savefig(png, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--add", type=float, nargs="+", help="only run these extra CNR levels and add them to the saved results")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    clips = pick_clips(a.quick)
    ex_files = {next(c.file for c in clips if c.label == "SPEECH"), next(c.file for c in clips if c.label == "MUSIC")}
    print(f"{len(clips)} clips ({sum(c.label == 'SPEECH' for c in clips)} speech, {sum(c.label == 'MUSIC' for c in clips)} music), "
          f"CNR {CNRS} dB x {len(SEEDS)} seeds")
    t0 = time.time(); rows, examples = [], []
    levels = [None] + CNRS
    clean_of = {}
    if a.add:
        old = list(csv.DictReader(open(OUT / "results.csv")))
        for r in old:
            for k in ("target_db", "seed", "cnr_db", "pilot_db", "p_original", "p_speech", "correct", "same_as_clean"):
                r[k] = r[k] if r[k] == "" else (float(r[k]) if k in ("target_db", "cnr_db", "pilot_db", "p_original", "p_speech") else int(r[k]))
        add = [int(v) if v == int(v) else v for v in a.add]
        rows = [r for r in old if r["target"] not in {f"{v:g} dB" for v in add}]
        clean_of = {r["file"]: int(r["predicted"] == "SPEECH") for r in old if r["target"] == "clean"}
        levels = add
        clips = [c for c in clips if c.file in clean_of]
    with Pool(a.workers, initializer=_init) as pool:
        for i, (r, ex) in enumerate(pool.imap(run_clip, [(c, c.file in ex_files, levels, clean_of.get(c.file)) for c in clips]), 1):
            rows += r
            if ex:
                examples.append(ex)
            if i % 5 == 0 or i == len(clips):
                el = time.time() - t0
                print(f"  {i}/{len(clips)} clips, {el / 60:.1f} min, about {el / i * (len(clips) - i) / 60:.0f} min left", flush=True)
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summ = summarise(rows)
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    from detective import wavio
    (OUT / "examples").mkdir(exist_ok=True)
    for name, lab, ex in (examples if not a.add else [e for e in examples]):
        for t, a16 in ex.items():
            wavio.write(OUT / "examples" / f"{lab.lower()}_{'clean' if t is None else f'{t}dB'}_{name}", a16 / (np.max(np.abs(a16)) + 1e-9) * 0.9, 16_000)
    plot(summ, OUT / "cnr_rebroadcast.png")
    print(f"\n{'level':>8s} {'CNR':>6s} {'all':>6s} {'speech':>7s} {'music':>6s} {'F1':>6s} {'pilot':>6s}")
    for s in summ:
        print(f"{s['target']:>8s} {s['cnr_db']:6.1f} {100 * s['accuracy']:5.1f}% {100 * s['speech_acc']:6.1f}% "
              f"{100 * s['music_acc']:5.1f}% {s['macro_f1']:6.3f} {s['pilot_db']:6.1f}")
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Results in {OUT}/")


if __name__ == "__main__":
    main()
