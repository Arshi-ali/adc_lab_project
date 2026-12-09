"""Our FM receiver vs GNU Radio's, on the same HackRF recordings.

First run GNU Radio's receiver (needs radioconda's Python, see gnuradio/wbfm_reference.py):

    ~/radioconda/bin/python gnuradio/wbfm_reference.py outputs/live/live_106.2MHz_130215.bin outputs/live/live_89.0MHz_121537.bin

then this (any Python with numpy/scipy):

    python3 compare_gnuradio.py            (finds the recordings from outputs/gnuradio/gnuradio_meta.json)
    python3 compare_gnuradio.py file.bin   (or name them; add --no-model to skip the classifier check)
    options: --play (play our audio, then GNU Radio's)   --no-show (no pop-up window, just save the pictures)
    python3 run_all.py                     (puts the result on the dashboard's FM Receiver page)

For each recording it measures:
  - audio match: our audio vs GNU Radio's FM Demod (50 us, like ours) and WBFM Receive (75 us).
    Lined up in time, matched in level, then: correlation and "difference SNR"
    = 10 log10(our audio power / power of what's left after subtracting GNU Radio's audio)
  - de-emphasis: the measured spectrum ratio GNU(75 us)/ours against the theory
    20 log10 |1 + j w 50us| / |1 + j w 75us|
  - MPX: our discriminator vs GNU Radio's Quadrature Demod, and the 19 kHz pilot from each
  - model: does the classifier give the same answer on GNU Radio's audio? (needs torch for VGGish)
Results: outputs/gnuradio/compare.json, compare_<recording>.png, and WAVs to listen to.
"""
import os
# On macOS, PyTorch and numpy/scipy can each bring their own copy of the OpenMP library;
# loading both aborts the program ("OMP: Error #15"). This tells OpenMP to allow it.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import json, sys
from pathlib import Path
import numpy as np
from scipy import signal

from detective import config, receiver, cnr, wavio

OUT = config.OUTPUT_DIR / "gnuradio"
FS_GR_AUDIO = 50_000
FS_MPX = receiver.FS_MPX


def align(ref, x, fs, max_lag_s=0.1, win_s=3.0):
    """Lag (samples) so that x[t + lag] lines up with ref[t], from cross-correlation of a middle window."""
    n = min(ref.size, x.size)
    c = n // 2; w = int(win_s * fs) // 2; L = int(max_lag_s * fs)
    a = ref[c - w:c + w] - ref[c - w:c + w].mean()
    b = x[c - w - L:c + w + L] - x[c - w - L:c + w + L].mean()
    xc = signal.correlate(b, a, mode="valid", method="fft")          # length 2L+1
    return int(np.argmax(np.abs(xc))) - L


def match(ref, x, fs, edge_s=0.3, max_lag_s=0.1):
    """Line up x with ref, match its level (least squares), return (ref part, scaled x part, lag)."""
    lag = align(ref, x, fs, max_lag_s)
    e = int(edge_s * fs)
    i0 = max(e, -lag + e); i1 = min(ref.size - e, x.size - lag - e)
    r = ref[i0:i1] - ref[i0:i1].mean()
    y = x[i0 + lag:i1 + lag] - x[i0 + lag:i1 + lag].mean()
    g = float(np.dot(r, y) / (np.dot(y, y) + 1e-20))
    return r, g * y, lag


def stats(r, y):
    d = r - y
    return dict(corr=round(float(np.corrcoef(r, y)[0, 1]), 5),
                diff_snr_db=round(float(10 * np.log10(np.sum(r ** 2) / (np.sum(d ** 2) + 1e-20))), 2))


def band(x, fs, lo, hi):
    return signal.sosfiltfilt(signal.butter(6, [lo, hi], btype="band", fs=fs, output="sos"), x)


def psd(x, fs):
    return signal.welch(x, fs=fs, nperseg=4096)


def deemph_ratio_db(f, tau_a=50e-6, tau_b=75e-6):
    """How much more a tau_b de-emphasis cuts than tau_a, in dB (GNU WBFM 75 us vs our 50 us)."""
    w = 2 * np.pi * f
    return 20 * np.log10(np.abs(1 + 1j * w * tau_a) / np.abs(1 + 1j * w * tau_b))


def model_answers(clips16):
    """P(speech) per 3 s clip with the final model; None if VGGish/torch can't run here."""
    try:
        from detective import vggish
        from detective.model import predict_proba
        net = vggish.load()
    except Exception as err:
        print(f"  (skipping the model check: {err})")
        return None
    z = np.load(config.OUTPUT_DIR / "vggish_model.npz")
    m = dict(mu=z["mu"], sd=z["sd"], b=z["b"])
    return {k: [round(float(predict_proba(m, vggish.clip_embedding(net, c)[None])[0]), 4) for c in v] for k, v in clips16.items()}


def cut16(a, fs_in):
    up, down = (1, 3) if fs_in == 48_000 else (8, 25)
    x = signal.resample_poly(a, up, down)
    L = config.FS * config.CLIP_SECONDS
    return [x[i:i + L] for i in range(0, x.size - L + 1, L)]


def step(n, msg):
    print(f"  [{n}/5] {msg:<58}", end="", flush=True)


def done(msg=""):
    print(f"{G}OK{X} {msg}")


def compare(bin_path, stem):
    step(1, "reading the HackRF recording (raw 8-bit I/Q)")
    iq, level, rail = receiver.load_bin(bin_path)
    m = cnr.measure(iq)
    done(f"{iq.size / receiver.FS_IQ:.1f} s, CNR {m['cnr_db']:.1f} dB")
    step(2, "running OUR receiver (shift, filter, demod, de-emph)")
    mpx_o, a48 = receiver.demodulate(iq)
    done()
    step(3, "loading GNU Radio's outputs (Quad Demod, FM Demod, WBFM)")
    gr = {k: np.fromfile(OUT / f"{stem}_gr_{k}.f32", dtype=np.float32).astype(float) for k in ("mpx", "wbfm75", "fm50")}
    done()
    step(4, "lining them up and comparing")
    ours50k = signal.resample_poly(a48, 25, 24)                       # our audio at 50 kHz, same rate as GNU Radio's
    res = dict(file=Path(bin_path).name, stem=stem, seconds=round(iq.size / receiver.FS_IQ, 2), cnr_db=round(m["cnr_db"], 1),
               level=round(level, 1), clipping_pct=round(rail, 3))
    curves = {}
    for k in ("fm50", "wbfm75"):
        r, y, lag = match(ours50k, gr[k], FS_GR_AUDIO)
        res[k] = dict(**stats(r, y), lag_ms=round(1000 * lag / FS_GR_AUDIO, 2),
                      speech_band=stats(band(r, FS_GR_AUDIO, 100, 1500), band(y, FS_GR_AUDIO, 100, 1500)))
        f, po = psd(r, FS_GR_AUDIO); _, pg = psd(y, FS_GR_AUDIO)
        curves[k] = (f, po, pg, r, y)
    # de-emphasis: measured ratio vs theory, 300 Hz - 12 kHz, both lined up at 1 kHz
    f, po, pg, _, _ = curves["wbfm75"]
    sel = (f > 300) & (f < 12_000)
    meas = 10 * np.log10(pg[sel] / po[sel]); th = deemph_ratio_db(f[sel])
    k1 = np.argmin(np.abs(f[sel] - 1000)); meas = meas - meas[k1] + th[k1]
    lo = f[sel] < 4000                       # above ~4 kHz a digital de-emphasis at 50 kHz bends away from the analog formula
    res["deemph"] = dict(at_3k_meas=round(float(np.interp(3000, f[sel], meas)), 2), at_3k_theory=round(float(deemph_ratio_db(3000)), 2),
                         rms_err_db=round(float(np.sqrt(np.mean((meas[lo] - th[lo]) ** 2))), 2))
    # MPX and pilot
    r, y, lag = match(mpx_o, gr["mpx"], FS_MPX, max_lag_s=0.01)
    res["mpx"] = dict(**stats(r, y), pilot_ours=round(receiver.pilot_db(mpx_o)[0], 1), pilot_gr=round(receiver.pilot_db(gr["mpx"])[0], 1))
    fm_o, pm_o = signal.welch(r, fs=FS_MPX, nperseg=8192); _, pm_g = signal.welch(y, fs=FS_MPX, nperseg=8192)
    done(f"corr {res['fm50']['corr']:.4f}")
    step(5, "model check: same answer on GNU Radio's audio?")
    # the model on all three audios
    clips = dict(ours=cut16(a48, 48_000), gr_fm50=cut16(gr["fm50"], FS_GR_AUDIO), gr_wbfm75=cut16(gr["wbfm75"], FS_GR_AUDIO))
    n = min(len(v) for v in clips.values()); clips = {k: v[:n] for k, v in clips.items()}
    P = model_answers(clips)
    if P:
        lab = {k: ["SPEECH" if p >= .5 else "MUSIC" for p in v] for k, v in P.items()}
        res["model"] = dict(p=P, labels=lab, agree_fm50=sum(a == b for a, b in zip(lab["ours"], lab["gr_fm50"])),
                            agree_wbfm75=sum(a == b for a, b in zip(lab["ours"], lab["gr_wbfm75"])), n=n)
        done(f"{res['model']['agree_fm50']}/{n} clips")
    else:
        print(f"{Y}skipped{X}")
    # listening copies (first 6 s, same level)
    for k, a, fs in (("ours", a48, 48_000), ("gr_fm50", gr["fm50"], FS_GR_AUDIO), ("gr_wbfm75", gr["wbfm75"], FS_GR_AUDIO)):
        x = a[: 6 * fs]; wavio.write(OUT / f"{stem}_listen_{k}.wav", x / (np.max(np.abs(x)) + 1e-12) * 0.9, fs)
    plot(res, curves, (fm_o, pm_o, pm_g), f[sel], meas, th, OUT / f"compare_{stem}.png")
    fig = summary_figure(res, curves, (fm_o, pm_o, pm_g), f[sel], meas, th)
    fig.savefig(OUT / f"compare_{stem}_summary.png", dpi=130)
    return res, fig


def plot(res, curves, mpxs, fsel, meas, th, png):
    from matplotlib.figure import Figure             # draws straight to a file, so the pop-up window still works
    fig = Figure(figsize=(12, 7.5)); ax = fig.subplots(2, 2)
    f, po, pg50, r, y50 = curves["fm50"]; _, _, pg75, _, y75 = curves["wbfm75"]
    t0 = r.size // 2; n = int(0.03 * FS_GR_AUDIO); t = np.arange(n) / FS_GR_AUDIO * 1000
    ax[0, 0].plot(t, r[t0:t0 + n], color="#26324a", lw=2, label="ours (50 us)")
    ax[0, 0].plot(t, y50[t0:t0 + n], color="#4a8df6", lw=1.2, ls="--", label="GNU Radio FM Demod (50 us)")
    ax[0, 0].plot(t, curves["wbfm75"][4][t0:t0 + n], color="#f5a524", lw=1, alpha=.8, label="GNU Radio WBFM Receive (75 us)")
    ax[0, 0].set(xlabel="time (ms), 30 ms from the middle", ylabel="audio (level-matched)",
                 title=f"Audio: correlation {res['fm50']['corr']:.3f} (50 us), {res['wbfm75']['corr']:.3f} (75 us)")
    ax[0, 1].semilogy(f / 1000, po, color="#26324a", lw=2, label="ours")
    ax[0, 1].semilogy(f / 1000, pg50, color="#4a8df6", lw=1.2, ls="--", label="GNU FM Demod 50 us")
    ax[0, 1].semilogy(f / 1000, pg75, color="#f5a524", lw=1.2, label="GNU WBFM 75 us")
    ax[0, 1].set(xlabel="audio frequency (kHz)", ylabel="power spectral density", xlim=(0, 20), title="Audio spectrum")
    ax[1, 0].plot(fsel / 1000, meas, color="#f5a524", lw=1.5, label="measured: GNU WBFM / ours")
    ax[1, 0].plot(fsel / 1000, th, color="#ef5b5b", ls=":", lw=2, label="theory: 75 us vs 50 us de-emphasis")
    ax[1, 0].set(xlabel="audio frequency (kHz)", ylabel="level difference (dB)", title="Why WBFM Receive sounds duller: de-emphasis")
    fm, pmo, pmg = mpxs
    ax[1, 1].semilogy(fm / 1000, pmo, color="#26324a", lw=2, label=f"ours (pilot {res['mpx']['pilot_ours']} dB)")
    ax[1, 1].semilogy(fm / 1000, pmg, color="#4a8df6", lw=1, ls="--", label=f"GNU Quadrature Demod (pilot {res['mpx']['pilot_gr']} dB)")
    ax[1, 1].axvline(19, color="#ef5b5b", ls=":", lw=1.2)
    ax[1, 1].set(xlabel="MPX frequency (kHz); red line = 19 kHz pilot", ylabel="power spectral density", xlim=(0, 100),
                 title=f"MPX: correlation {res['mpx']['corr']:.3f}")
    for a in ax.flat:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.suptitle(f"{res['file']} (CNR {res['cnr_db']} dB): our receiver vs GNU Radio", fontsize=11)
    fig.tight_layout(); fig.savefig(png, dpi=110)


# ---------- the visual bits: colours in Terminal, a scorecard, and a pop-up window ----------
G, R, Y, B, X = "\033[32m", "\033[31m", "\033[33m", "\033[1m", "\033[0m"   # green, red, yellow, bold, reset
GOOD, BAD, GREY = "#2e9d5b", "#d9534f", "#8a8f98"


def checks(res):
    """The five things we check, each as (title, big value, small text, passed?). passed=None means not run."""
    a, w, d, m = res["fm50"], res["wbfm75"], res["deemph"], res["mpx"]
    out = [("Audio vs GNU FM Demod", f"{a['corr']:.4f}", f"same 50 us de-emphasis\ndifference SNR {a['diff_snr_db']:.1f} dB", a["corr"] > 0.99),
           ("Audio vs GNU WBFM", f"{w['corr']:.4f}", f"WBFM is fixed at 75 us\ndifference SNR {w['diff_snr_db']:.1f} dB", w["corr"] > 0.99),
           ("De-emphasis at 3 kHz", f"{d['at_3k_meas']:+.2f} dB", f"theory {d['at_3k_theory']:+.2f} dB\n(75 us vs 50 us)",
            abs(d["at_3k_meas"] - d["at_3k_theory"]) < 0.5),
           ("MPX + 19 kHz pilot", f"{m['corr']:.4f}", f"pilot: ours {m['pilot_ours']} dB\nGNU {m['pilot_gr']} dB",
            m["corr"] > 0.95 and abs(m["pilot_ours"] - m["pilot_gr"]) < 1.5)]
    if "model" in res:
        M = res["model"]
        out.append(("Model's answer", f"{M['agree_fm50']}/{M['n']} same", f"on GNU Radio's audio\n({M['agree_wbfm75']}/{M['n']} with WBFM)",
                    M["agree_fm50"] == M["n"]))
    else:
        out.append(("Model's answer", "skipped", "run without --no-model\nto check it", None))
    return out


def scorecard(res):
    """Prints the results as a small box in Terminal."""
    rows = checks(res)
    print(f"\n  {B}{res['file']}{X}   CNR {res['cnr_db']} dB   (our receiver vs GNU Radio, same recording)")
    print("  " + "-" * 74)
    for title, big, small, ok in rows:
        mark = f"{G}PASS{X}" if ok else (f"{Y}--  {X}" if ok is None else f"{R}CHECK{X}")
        print(f"  {mark}  {title:<24}{B}{big:<14}{X}{small.replace(chr(10), ', ')}")
    print("  " + "-" * 74)
    n_ok = sum(1 for r in rows if r[3]); n_run = sum(1 for r in rows if r[3] is not None)
    print(f"  {G if n_ok == n_run else Y}{B}{n_ok}/{n_run} checks passed{X}\n")


def receiver_strip(ax):
    """Two rows of blocks: our receiver and GNU Radio's, fed by the same .bin file."""
    ax.set_xlim(0, 100); ax.set_ylim(-1.2, 11.2); ax.axis("off")
    def box(x, y, text, col):
        ax.text(x, y, text, ha="center", va="center", fontsize=8, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.4", fc=col, ec="none"))
    def arrow(x0, y0, x1, y1, col="#888"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    box(6, 5, "same HackRF\n.bin file\n(2 MS/s I/Q)", "#555b66")
    ours = ["shift\n-250 kHz", "130 kHz LPF\n+ divide by 4", "discriminator\n(phase diff.)", "50 us\nde-emphasis", "our\naudio"]
    gnu = ["Freq. Xlating FIR\n(shift + LPF + /4)", "Quadrature\nDemod", "FM Demod (50 us)\nWBFM Rx (75 us)", "GNU\naudio"]
    xo = [25, 41, 57, 73, 91]; xg = [29, 51, 71, 91]
    for x, t in zip(xo, ours):
        box(x, 8, t, "#26324a")
    for x, t in zip(xg, gnu):
        box(x, 2, t, "#3d7ae0")
    arrow(12, 6.3, 20, 7.7); arrow(12, 3.7, 21.5, 2.3)
    for x0, x1 in zip(xo[:-1], xo[1:]):
        arrow(x0 + 5.5, 8, x1 - 5.5, 8)
    for x0, x1 in zip(xg[:-1], xg[1:]):
        arrow(x0 + 7.5, 2, x1 - 6, 2)
    ax.annotate("", xy=(91, 3.4), xytext=(91, 6.6), arrowprops=dict(arrowstyle="<->", color="#e0524f", lw=1.6))
    ax.text(93, 5, "compare", ha="left", va="center", fontsize=8.5, color="#e0524f", fontweight="bold")
    ax.text(19.5, 10.7, "OURS  (Python, detective/receiver.py)", fontsize=8, color="#26324a", fontweight="bold", va="center")
    ax.text(19.5, -0.7, "GNU RADIO  (gnuradio/wbfm_reference.grc)", fontsize=8, color="#3d7ae0", fontweight="bold", va="center")


def tidy(a, title, xlabel, ylabel):
    a.set_title(title, fontsize=9.5, loc="left", fontweight="bold", color="#26324a")
    a.set_xlabel(xlabel, fontsize=8); a.set_ylabel(ylabel, fontsize=8)
    a.tick_params(labelsize=7.5)
    a.grid(alpha=.25)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)


def summary_figure(res, curves, mpxs, fsel, meas, th):
    """One window, sized to fit a laptop screen: the two receivers, a PASS tile per test, and four plots."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 7.9), dpi=100, facecolor="white")   # 1300 x 790 points: fits a 13-14 inch MacBook screen
    try:
        fig.canvas.manager.set_window_title(f"Our receiver vs GNU Radio - {res['file']}")
    except Exception:
        pass
    fig.text(0.5, 0.975, f"Our FM receiver vs GNU Radio   |   {res['file']}   |   CNR {res['cnr_db']} dB",
             ha="center", va="center", fontsize=12, fontweight="bold", color="#26324a")
    receiver_strip(fig.add_axes([0.02, 0.775, 0.96, 0.17]))
    # one tile per check
    rows = checks(res); w, gap, x0 = 0.176, 0.0165, 0.035
    for k, (title, big, small, ok) in enumerate(rows):
        a = fig.add_axes([x0 + k * (w + gap), 0.625, w, 0.13]); a.set_xticks([]); a.set_yticks([])
        col = GREY if ok is None else (GOOD if ok else BAD)
        for sp in a.spines.values():
            sp.set_color(col); sp.set_linewidth(2)
        a.set_facecolor(col + "14")
        tag = "not run" if ok is None else ("PASS" if ok else "CHECK")
        a.text(0.05, 0.84, title, ha="left", va="center", fontsize=8.5, color="#333", transform=a.transAxes)
        a.text(0.95, 0.84, tag, ha="right", va="center", fontsize=7.5, fontweight="bold", color="white", transform=a.transAxes,
               bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"))
        a.text(0.05, 0.52, big, ha="left", va="center", fontsize=15, fontweight="bold", color=col, transform=a.transAxes)
        a.text(0.05, 0.19, small, ha="left", va="center", fontsize=6.8, color="#555", transform=a.transAxes, linespacing=1.25)
    # the four plots
    f, po, pg50, r, y50 = curves["fm50"]; _, _, pg75, _, y75 = curves["wbfm75"]
    t0 = r.size // 2; n = int(0.03 * FS_GR_AUDIO); t = np.arange(n) / FS_GR_AUDIO * 1000
    a1 = fig.add_axes([0.06, 0.36, 0.52, 0.2])
    a1.plot(t, r[t0:t0 + n], color="#26324a", lw=2.4, label="ours (50 us)")
    a1.plot(t, y50[t0:t0 + n], color="#4a8df6", lw=1.2, ls="--", label="GNU FM Demod (50 us)")
    a1.plot(t, y75[t0:t0 + n], color="#f5a524", lw=1, alpha=.9, label="GNU WBFM (75 us)")
    tidy(a1, "1. The audio waveforms lie on top of each other", "time (ms), 30 ms from the middle", "audio")
    a1.legend(fontsize=7, loc="lower right", ncol=3, frameon=False)
    a2 = fig.add_axes([0.65, 0.36, 0.33, 0.2])
    a2.semilogy(f / 1000, po, color="#26324a", lw=2, label="ours")
    a2.semilogy(f / 1000, pg50, color="#4a8df6", lw=1.2, ls="--", label="GNU FM Demod")
    a2.semilogy(f / 1000, pg75, color="#f5a524", lw=1.2, label="GNU WBFM")
    a2.set_xlim(0, 20); a2.set_ylim(po.max() * 1e-13, po.max() * 5)
    tidy(a2, "2. Same audio spectrum", "audio frequency (kHz)", "power")
    a2.legend(fontsize=7, loc="lower left", frameon=False)
    a3 = fig.add_axes([0.06, 0.055, 0.33, 0.21])
    a3.plot(fsel / 1000, meas, color="#f5a524", lw=1.8, label="measured: GNU WBFM / ours")
    a3.plot(fsel / 1000, th, color="#e0524f", ls=":", lw=2.2, label="theory: 75 us vs 50 us")
    tidy(a3, "3. WBFM sounds duller only because of 75 us", "audio frequency (kHz)", "difference (dB)")
    a3.legend(fontsize=7, loc="upper right", frameon=False)
    a3.text(0.03, 0.06, "above ~4 kHz GNU's digital filter bends away from the formula", transform=a3.transAxes,
            fontsize=6.5, color="#888")
    fm, pmo, pmg = mpxs
    a4 = fig.add_axes([0.46, 0.055, 0.52, 0.21])
    a4.semilogy(fm / 1000, pmo, color="#26324a", lw=2, label=f"ours (pilot {res['mpx']['pilot_ours']} dB)")
    a4.semilogy(fm / 1000, pmg, color="#4a8df6", lw=1, ls="--", label=f"GNU Quadrature Demod (pilot {res['mpx']['pilot_gr']} dB)")
    a4.axvline(19, color="#e0524f", ls=":", lw=1.2)
    a4.text(19.8, 0.62, "19 kHz pilot", color="#e0524f", fontsize=7.5, va="top", transform=a4.get_xaxis_transform())
    for x, lab in ((7.5, "mono (L+R)"), (38, "stereo (L-R)"), (57, "RDS")):
        a4.text(x, 0.97, lab, ha="center", va="top", fontsize=7, color="#888", transform=a4.get_xaxis_transform())
    a4.set_xlim(0, 100)
    tidy(a4, "4. Same MPX (before the audio filter)", "MPX frequency (kHz)", "power")
    a4.legend(fontsize=7, loc="lower right", frameon=False)
    return fig


def play(stem):
    """Plays 6 s of our audio, then the same 6 s from GNU Radio (macOS afplay)."""
    import shutil, subprocess
    player = shutil.which("afplay") or shutil.which("aplay")
    if not player:
        print("  (no audio player found, open the WAVs in outputs/gnuradio/ instead)"); return
    for k, name in (("ours", "OUR receiver"), ("gr_fm50", "GNU Radio FM Demod"), ("gr_wbfm75", "GNU Radio WBFM (75 us, a bit duller)")):
        print(f"  playing: {name} ...", flush=True)
        subprocess.run([player, str(OUT / f"{stem}_listen_{k}.wav")])


def main():
    global model_answers
    if "--no-model" in sys.argv:                     # skip the classifier check
        model_answers = lambda clips: None
    show = "--no-show" not in sys.argv
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    args = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        meta = OUT / "gnuradio_meta.json"
        if not meta.exists():
            sys.exit("No GNU Radio outputs yet. Run gnuradio/wbfm_reference.py first (see the top of this file).")
        args = [Path(f["bin"]) for f in json.loads(meta.read_text())["files"]]
    print(f"\n{B}Our FM receiver vs GNU Radio's, on the same HackRF recording{X}\n")
    results, stems = [], []
    for b in args:
        if not b.is_absolute() and not b.exists():
            b = config.ROOT / b
        stem = b.stem
        if not (OUT / f"{stem}_gr_fm50.f32").exists():
            print(f"{b.name}: no GNU Radio output for it in {OUT}, skipping"); continue
        print(f"{B}{b.name}{X}")
        r, fig = compare(b, stem); results.append(r); stems.append(stem)
        scorecard(r)
    if not results:
        return
    # keep the results of recordings not run this time, so the dashboard still shows both
    old = OUT / "compare.json"
    if old.exists():
        try:
            keep = [x for x in json.loads(old.read_text()).get("results", []) if x["stem"] not in stems]
            results = keep + results
        except Exception:
            pass
    meta = OUT / "gnuradio_meta.json"
    out = dict(results=results, gnuradio=json.loads(meta.read_text()) if meta.exists() else None)
    (OUT / "compare.json").write_text(json.dumps(out, indent=1))
    print(f"Saved {OUT / 'compare.json'} and the pictures (compare_<recording>_summary.png).")
    if "--play" in sys.argv:
        for st in stems:
            play(st)
    if show:
        import matplotlib.pyplot as plt
        print("Close the window(s) to finish.")
        plt.show()


if __name__ == "__main__":
    main()
