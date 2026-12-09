"""CNR sweep: how bad can reception get before the model stops working?

Takes raw HackRF recordings (.bin), adds noise to the I/Q at a set carrier-to-noise
ratio (CNR), runs our FM receiver, cuts 3 s clips and classifies them. This is the
real version of the noise test (the dashboard's Noise page adds hiss to the audio instead).

    python3 cnr_sweep.py outputs/live/*.bin --labels MUSIC
    python3 cnr_sweep.py rehearsal.bin --labels SPEECH,MUSIC          (one label per 3 s piece)
    python3 cnr_sweep.py path/to/A_S01_*.bin                          (Arshi's files: labels found automatically)

    python3 cnr_sweep.py --receiver-check                             (no recordings: FM threshold of our receiver)
    python3 cnr_sweep.py outputs/live/*.bin --bandwidth               (station width vs Carson's rule)

Options: --cnr 25 20 15 12 10 8 6 4 2   --offset 250 (kHz)   --no-plot
Labels: a recording named like A_S01_001.bin gets its labels from the dataset, and is judged
by the model that never trained on its session (needs run_all.py to have been run once).
Anything else (e.g. today's live captures) uses --labels, or none (then only "same answer
as with no added noise" is reported). Results go to outputs/cnr_sweep/.
"""
import argparse, csv, re, subprocess, sys
from pathlib import Path
import numpy as np
from detective import wavio as sf
from scipy import signal

from detective import config, receiver, cnr, data, vggish
from detective.model import predict_proba

OUT = config.OUTPUT_DIR / "cnr_sweep"
LAB = {"S": 1, "SPEECH": 1, "M": 0, "MUSIC": 0}


def load_models():
    z = np.load(config.OUTPUT_DIR / "vggish_model.npz")
    final = dict(mu=z["mu"], sd=z["sd"], b=z["b"])
    folds = {}
    f = config.OUTPUT_DIR / "vggish_fold_models.npz"
    if f.exists():
        zf = np.load(f)
        for s in {k.split("__")[0] for k in zf.files}:
            folds[s] = dict(mu=zf[f"{s}__mu"], sd=zf[f"{s}__sd"], b=zf[f"{s}__b"])
    return final, folds


def dataset_labels():
    """'A_S01_001' -> {clip number: 1/0/None}  (None = labelled EXCLUDED)."""
    out = {}
    for c in data.list_clips(include_excluded=True, apply_session_exclusions=False):
        m = re.match(r"^[A-Z]_([A-Z]_S\d+_\d+)_c(\d+)\.wav$", c.file)
        if m:
            out.setdefault(m.group(1), {})[int(m.group(2))] = None if c.label == "EXCLUDED" else int(c.label == "SPEECH")
    return out


def clips_from_audio(audio48):
    a16 = signal.resample_poly(audio48, 1, 3)
    L = config.FS * config.CLIP_SECONDS
    return [a16[i:i + L] for i in range(0, len(a16) - L + 1, L)]


def show(png):
    """Open a saved plot (Mac: Preview, Windows: default viewer)."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(png)])
        elif sys.platform.startswith("win"):
            import os; os.startfile(str(png))
        else:
            subprocess.Popen(["xdg-open", str(png)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def receiver_check(no_plot=False, open_plot=True):
    print("Receiver check: FM carrier with a 1 kHz tone (75 kHz deviation) + noise at each CNR")
    res = cnr.fm_threshold()
    with open(OUT / "receiver_check.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cnr_db", "audio_snr_db"])
        for c, s in res:
            w.writerow([round(c, 2), round(s, 2)]); print(f"  CNR {c:5.1f} dB -> audio SNR {s:5.1f} dB  (gain {s - c:4.1f} dB)")
    if not no_plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        c, s = np.array(res).T
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(c, s, "o-", color="#4a8df6", lw=2.5, label="our receiver")
        top = c >= 12
        k = np.mean(s[top] - c[top])
        ax.plot(c, c + k, ":", color="#8d97ad", label=f"1 dB for 1 dB (gain {k:.0f} dB)")
        ax.set(xlabel="CNR (dB)", ylabel="audio SNR (dB)", title="FM threshold of our receiver")
        ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "receiver_check.png", dpi=120)
        plt.close(fig)
        print(f"Plot: {OUT / 'receiver_check.png'}")
        if open_plot:
            show(OUT / "receiver_check.png")


CARSON = {"mono (audio up to 15 kHz)": 2 * (75 + 15), "stereo (MPX up to 53 kHz)": 2 * (75 + 53)}


def bandwidth(files, offset, no_plot=False, open_plot=True):
    """How wide each station looks (3 dB over the noise floor) vs Carson's rule B = 2 (peak deviation + top modulating frequency)."""
    print("Carson's rule, 75 kHz peak deviation: " + ", ".join(f"{k} = {v} kHz" for k, v in CARSON.items()))
    rows, best = [], None
    for f in files:
        iq, level, rail = receiver.load_bin(f)
        m = cnr.measure(iq, offset)
        vw = cnr.visible_width(iq, offset)
        pdb = receiver.pilot_db(receiver.demodulate(iq, offset)[0])[0]
        trust = rail <= 0.5 and m["cnr_db"] >= 15
        rows.append(dict(file=Path(f).name, cnr_db=round(m["cnr_db"], 1), pilot_db=round(pdb, 1), clipping_pct=round(rail, 3),
                         width_khz=round(vw["width"] / 1e3, 1), peak_above_floor_db=round(vw["peak_db"], 1), trust=int(trust)))
        note = "" if trust else ("   (clipped)" if rail > 0.5 else "   (CNR under 15 dB: outer sidebands hidden, may merge with a neighbour)")
        print(f"  {Path(f).name:28s} CNR {m['cnr_db']:5.1f} dB  pilot {pdb:5.1f} dB  visible width {vw['width'] / 1e3:5.0f} kHz{note}")
        if rail <= 0.5 and (best is None or m["cnr_db"] > best[0]):
            best = (m["cnr_db"], Path(f).name, vw)
    with open(OUT / "bandwidth.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if not no_plot and best:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        _, name, vw = best
        fr, p = vw["f"], vw["p"]
        k = np.abs(fr - offset) <= 400e3
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot((fr[k] - offset) / 1e3, 10 * np.log10(p[k]), color="#26324a", lw=0.8)
        ax.axhline(10 * np.log10(vw["N0"]), color="#8d97ad", ls=":", lw=1, label="noise floor")
        ax.axvspan(vw["lo"] / 1e3, vw["hi"] / 1e3, color="#4a8df6", alpha=.15,
                   label=f"station above the noise: {vw['width'] / 1e3:.0f} kHz")
        for (lab, v), c in zip(CARSON.items(), ("#36b37e", "#ef5b5b")):
            ax.axvline(-v / 2, color=c, ls="--", lw=1.4, label=f"Carson, {lab}: {v} kHz"); ax.axvline(v / 2, color=c, ls="--", lw=1.4)
        ax.set(xlabel="frequency from the station's centre (kHz)", ylabel="power density (dB/Hz)",
               title=f"Station width vs Carson's rule ({name}, CNR {best[0]:.0f} dB)")
        ax.grid(alpha=.3); ax.legend(fontsize=8, loc="lower center")
        fig.tight_layout(); fig.savefig(OUT / "bandwidth.png", dpi=120); plt.close(fig)
        print(f"Plot: {OUT / 'bandwidth.png'}")
        if open_plot:
            show(OUT / "bandwidth.png")
    print(f"Table: {OUT / 'bandwidth.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--bandwidth", action="store_true",
                    help="measure how wide each station looks and compare with Carson's rule")
    ap.add_argument("--receiver-check", action="store_true",
                    help="no recordings needed: test our receiver's FM threshold with a known 1 kHz tone")
    ap.add_argument("--labels", help="SPEECH or MUSIC for every piece, or a comma list, one per 3 s piece")
    ap.add_argument("--cnr", type=float, nargs="+", default=[25, 20, 15, 12, 10, 8, 6, 4, 2])
    ap.add_argument("--offset", type=float, default=250, help="kHz between station and HackRF centre")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-show", action="store_true", help="save the plot but don't open it")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.receiver_check:
        receiver_check(a.no_plot, not a.no_show); return
    if not a.files:
        print(__doc__); return
    if a.bandwidth:
        bandwidth(a.files, a.offset * 1e3, a.no_plot, not a.no_show); return

    final, folds = load_models()
    known = dataset_labels()
    net = vggish.load()
    (OUT / "examples").mkdir(exist_ok=True)
    rows = []
    for fi, path in enumerate(a.files):
        path = Path(path); stem = path.stem
        iq, level, rail = receiver.load_bin(path)
        m0 = cnr.measure(iq, a.offset * 1e3)
        rec = re.match(r"^([A-Z]_S\d+)_(\d+)$", stem)
        if rec and stem in known:
            session = rec.group(1)
            model, who = (folds[session], f"model that never saw {session}") if session in folds else (final, "final model")
            labels = known[stem]
        else:
            session, model, who = "live", final, "final model (never trained on this recording)"
            labels = None
            if a.labels:
                L = [LAB[t.strip().upper()] for t in a.labels.split(",")]
                labels = {k + 1: (L[0] if len(L) == 1 else (L[k] if k < len(L) else None)) for k in range(100)}
        print(f"\n[{fi + 1}/{len(a.files)}] {path.name}: CNR as recorded {m0['cnr_db']:.1f} dB, level {level:.1f}, "
              f"clipping {rail:.3f} %  -> judged by the {who}")
        clean_pred = {}
        for target in [None] + sorted(a.cnr, reverse=True):
            if target is None:
                x, meas, tag = iq, m0["cnr_db"], "as recorded"
            else:
                x, meas = cnr.add_noise(iq, target, stem, a.offset * 1e3, m0)
                if x is None:
                    continue                      # already noisier than this target
                tag = f"{target:g} dB"
            mpx, audio = receiver.demodulate(x, a.offset * 1e3)
            pdb = receiver.pilot_db(mpx)[0]
            if fi == 0:
                sf.write(str(OUT / "examples" / f"{stem}_{tag.replace(' ', '')}.wav"), audio, receiver.FS_AUDIO)
            line = []
            for k, c in enumerate(clips_from_audio(audio), start=1):
                p = float(predict_proba(model, vggish.clip_embedding(net, c)[None, :])[0])
                pred = int(p >= 0.5)
                if target is None:
                    clean_pred[k] = pred
                y = None if labels is None else labels.get(k)
                rows.append(dict(file=path.name, session=session, target=tag, target_db=target, cnr_db=round(meas, 2),
                                 pilot_db=round(pdb, 2), clip=k, label="" if y is None else ["MUSIC", "SPEECH"][y],
                                 p_speech=round(p, 4), predicted=["MUSIC", "SPEECH"][pred],
                                 correct="" if y is None else int(pred == y), same_as_clean=int(pred == clean_pred.get(k, pred))))
                line.append(f"{'MS'[pred]}{'' if y is None else ('✓' if pred == y else '✗')}")
            print(f"  {tag:>12s}: measured CNR {meas:5.1f} dB, pilot {pdb:5.1f} dB  " + " ".join(line))

    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # summary per target CNR
    order = ["as recorded"] + [f"{t:g} dB" for t in sorted(a.cnr, reverse=True)]
    summ = []
    for tag in order:
        R = [r for r in rows if r["target"] == tag]
        if not R:
            continue
        lab = [r for r in R if r["correct"] != ""]
        summ.append(dict(target=tag, n_clips=len(R), n_files=len({r["file"] for r in R}),
                         cnr_db=round(float(np.median([r["cnr_db"] for r in R])), 2),
                         pilot_db=round(float(np.median([r["pilot_db"] for r in R])), 2),
                         accuracy="" if not lab else round(float(np.mean([r["correct"] for r in lab])), 4),
                         n_labelled=len(lab), same_as_clean=round(float(np.mean([r["same_as_clean"] for r in R])), 4)))
    with open(OUT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    print("\nSummary (median over files)")
    print(f"  {'target':>12s} {'CNR':>6s} {'pilot':>6s} {'accuracy':>9s} {'same as clean':>14s}")
    for s in summ:
        acc = "n/a" if s["accuracy"] == "" else f"{100 * s['accuracy']:.0f}%"
        print(f"  {s['target']:>12s} {s['cnr_db']:6.1f} {s['pilot_db']:6.1f} {acc:>9s} {100 * s['same_as_clean']:13.0f}%")

    if not a.no_plot:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        S = [s for s in summ if s["target"] != "as recorded"]
        x = [s["cnr_db"] for s in S]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        if any(s["accuracy"] != "" for s in S):
            ax[0].plot(x, [100 * s["accuracy"] for s in S], "o-", color="#4a8df6", lw=2.5, label="accuracy")
        ax[0].plot(x, [100 * s["same_as_clean"] for s in S], "s--", color="#f5a524", lw=2, label="same answer as clean")
        for s_ in S:   # how many clips each point is based on
            ax[0].annotate(f"n={s_['n_clips']}", (s_["cnr_db"], 3), ha="center", fontsize=7, color="#8d97ad")
        ax[0].axhline(90, color="#ef5b5b", ls=":", lw=1.5, label="90 % goal")
        ax[0].set(xlabel="CNR (dB)", ylabel="%", ylim=(0, 102), title="Model vs reception quality")
        ax[1].plot(x, [s["pilot_db"] for s in S], "o-", color="#26324a", lw=2.5)
        ax[1].axhline(10, color="#ef5b5b", ls=":", lw=1.5, label="10 dB (our 'clear station' check)")
        ax[1].set(xlabel="CNR (dB)", ylabel="pilot (dB)", title="19 kHz pilot vs reception quality")
        for a_ in ax:
            a_.invert_xaxis(); a_.grid(alpha=.3); a_.legend(fontsize=8)
        fig.suptitle(f"CNR sweep: noise added to the raw I/Q, {summ[0]['n_files']} recording(s), {summ[0]['n_clips']} clips "
                     f"(n = clips at each level)  (left = good reception, right = bad)", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / "cnr_sweep.png", dpi=120)
        print(f"\nPlot: {OUT / 'cnr_sweep.png'}")
        if not a.no_show:
            show(OUT / "cnr_sweep.png")
    print(f"Tables: {OUT / 'summary.csv'}, {OUT / 'results.csv'}; listen: {OUT / 'examples'}/")


if __name__ == "__main__":
    main()
