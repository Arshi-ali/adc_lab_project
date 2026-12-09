"""LIVE DEMO: capture FM with the HackRF and run the whole pipeline on it.

    python3 live_demo.py --freq 89.0                 # live: records 6 s from 89.0 MHz
    python3 live_demo.py --freq 89.0 --seconds 9     # longer capture
    python3 live_demo.py --bin some_file.bin --freq 89.0    # no HackRF: process a saved recording

What it shows, in order:
  1. capture   - hackrf_transfer records raw I/Q (centre = station - 250 kHz, 2 MS/s)
  2. check     - signal level and clipping (is the gain right?)
  3. receiver  - our FM receiver: RF spectrum -> discriminator -> MPX (19 kHz pilot) -> audio
  4. features  - a few hand-made features of this audio vs typical speech / music
  5. model     - VGGish + our logistic regression says SPEECH or MUSIC for every 3 s
Plots open in one window and are saved in outputs/live/. The audio plays on the speakers.
Run run_all.py at least once before (it saves the trained model and the feature reference).
"""
import argparse, datetime, json, os, shutil, subprocess, sys, time
import numpy as np
from detective import wavio as sf
from scipy import signal

from detective import config, receiver, handmade, unsure

OUT = config.OUTPUT_DIR / "live"


def say(n, title, text=""):
    print(f"\n[{n}/5] {title}")
    if text:
        print("      " + text)


def capture(freq_mhz, seconds, lna, vga, amp, offset_hz):
    exe = shutil.which("hackrf_transfer")
    if not exe:
        sys.exit("hackrf_transfer not found. On a Mac: brew install hackrf")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"live_{freq_mhz:.1f}MHz_{datetime.datetime.now():%H%M%S}.bin"
    centre = int(round(freq_mhz * 1e6 - offset_hz))
    cmd = [exe, "-r", str(path), "-f", str(centre), "-s", str(receiver.FS_IQ),
           "-n", str(int(seconds * receiver.FS_IQ)), "-l", str(lna), "-g", str(vga), "-a", str(amp)]
    print("      " + " ".join(cmd))
    t = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not path.exists() or path.stat().st_size == 0:
        print(r.stderr[-800:])
        sys.exit("Capture failed. Is the HackRF plugged in? Close Gqrx and try again.")
    print(f"      saved {path.name}: {path.stat().st_size / 1e6:.0f} MB in {time.time() - t:.1f} s")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", type=float, required=True, help="station frequency in MHz, e.g. 89.0")
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--lna", type=int, default=32, help="LNA gain 0-40 dB (steps of 8)")
    ap.add_argument("--vga", type=int, default=40, help="VGA gain 0-62 dB (steps of 2)")
    ap.add_argument("--amp", type=int, default=0, help="RF amp 0 or 1")
    ap.add_argument("--offset", type=float, default=250, help="kHz between station and HackRF centre")
    ap.add_argument("--bin", help="process this saved .bin instead of capturing")
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    ap.add_argument("--no-unsure", action="store_true", help="always answer SPEECH or MUSIC (no UNSURE band)")
    a = ap.parse_args()
    offset = a.offset * 1e3
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. capture
    if a.bin:
        say(1, "Using a saved recording", a.bin)
        path = a.bin
    else:
        say(1, f"Capturing {a.seconds:g} s of {a.freq} MHz with the HackRF",
            f"HackRF centre = {a.freq} MHz - {a.offset:g} kHz (keeps the station away from the HackRF's centre spike)")
        path = capture(a.freq, a.seconds, a.lna, a.vga, a.amp, offset)

    # 2. check
    iq, level, rail = receiver.load_bin(path)
    verdict = "OK" if 8 <= level and rail < 0.5 else ("CLIPPING - lower --vga or --lna" if rail >= 0.5 else "WEAK - raise --vga")
    say(2, "Signal check", f"level {level:.1f} of 127 | at ADC limit {rail:.3f} % | {iq.size / receiver.FS_IQ:.1f} s  ->  {verdict}")

    # 3. receiver
    mpx, audio = receiver.demodulate(iq, offset)
    pdb, fm, pm = receiver.pilot_db(mpx)
    say(3, "Our FM receiver", f"shift -> channel filter -> 1 in 4 -> discriminator -> MPX -> 16 kHz low-pass -> de-emphasis")
    print(f"      19 kHz pilot: {pdb:.1f} dB  ->  " + ("stereo station received" if pdb >= 10 else "pilot weak/absent: check tuning or antenna"))
    stamp = f"{a.freq:.1f}MHz_{datetime.datetime.now():%H%M%S}"
    wav = OUT / f"live_{stamp}.wav"
    sf.write(str(wav), audio, receiver.FS_AUDIO)
    print(f"      audio saved: outputs/live/{wav.name}")

    # 4. features (hand-made, the interpretable ones)
    a16 = signal.resample_poly(audio, 1, 3)                       # 48 kHz -> 16 kHz, same as the dataset clips
    L = config.FS * config.CLIP_SECONDS
    chunks = [a16[i:i + L] for i in range(0, len(a16) - L + 1, L)] or [a16]
    ref_path = config.OUTPUT_DIR / "feature_reference.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else None
    names = [f["name"] for f in ref["features"]] if ref else ["logE_std", "zcr_std", "cent_mean", "cent_std"]
    idx = [handmade.FEATURE_NAMES.index(n) for n in names]
    F = np.array([handmade.clip_features(c) for c in chunks])[:, idx]
    say(4, "Features of this audio (first 3 s) vs our training data")
    if ref:
        for f, v in zip(ref["features"], F[0]):
            closer = "speech" if abs(v - f["speech"]) < abs(v - f["music"]) else "music"
            print(f"      {f['short']:<18} {v:9.3g}   (speech ~{f['speech']:.3g}, music ~{f['music']:.3g})  -> looks like {closer}")

    # 5. model
    say(5, "Model: VGGish + logistic regression, one answer per 3 s")
    probs = []
    try:
        from detective import vggish
        from detective.model import predict_proba
        z = np.load(config.OUTPUT_DIR / "vggish_model.npz")
        m = dict(mu=z["mu"], sd=z["sd"], b=z["b"])
        band = 0.0 if (a.no_unsure or "unsure_d" not in z) else float(z["unsure_d"])
        if band:
            print(f"      UNSURE when P(speech) is between {0.5 - band:.2f} and {0.5 + band:.2f}")
        net = vggish.load()
        for k, c in enumerate(chunks):
            p = float(predict_proba(m, vggish.clip_embedding(net, c)[None, :])[0]); probs.append(p)
            print(f"      {3 * k:4.0f}-{3 * k + 3:<3.0f}s : {unsure.label(p, band):6s} (P(speech) = {p:.2f})")
    except Exception as err:
        print(f"      model not available ({err}). Run run_all.py first, with torch installed.")

    # plots
    import matplotlib
    if a.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr, pr = receiver.rf_spectrum(iq)
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(f"Live capture {a.freq} MHz  |  level {level:.1f}/127, clipping {rail:.3f} %  |  pilot {pdb:.1f} dB", fontsize=13)
    ax[0, 0].plot(fr / 1e3, 10 * np.log10(pr + 1e-20), lw=0.6)
    ax[0, 0].axvline(offset / 1e3, color="r", ls="--", label="our station")
    ax[0, 0].set(title="1. RF spectrum (what the HackRF recorded)", xlabel="kHz from HackRF centre", ylabel="dB/Hz", xlim=(-700, 700)); ax[0, 0].legend()
    ax[0, 1].plot(fm / 1e3, 10 * np.log10(pm + 1e-20), lw=0.7)
    ax[0, 1].axvline(19, color="r", ls="--", label="19 kHz pilot"); ax[0, 1].axvline(38, color="g", ls=":", label="38 kHz")
    ax[0, 1].set(title=f"2. MPX after discriminator (pilot {pdb:.1f} dB)", xlabel="kHz", ylabel="dB/Hz", xlim=(0, 60)); ax[0, 1].legend()
    t = np.arange(min(len(audio), 3 * receiver.FS_AUDIO)) / receiver.FS_AUDIO
    ax[0, 2].plot(t, audio[: len(t)], lw=0.4)
    ax[0, 2].set(title="3. Recovered audio (first 3 s)", xlabel="seconds", ylabel="amplitude")
    f_, t_, S = signal.spectrogram(a16, config.FS, nperseg=512, noverlap=384)
    ax[1, 0].pcolormesh(t_, f_ / 1e3, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma")
    ax[1, 0].set(title="4. Spectrogram of the audio", xlabel="seconds", ylabel="kHz")
    if ref:
        x = np.arange(len(names)); w = 0.27
        sp = np.array([f["speech"] for f in ref["features"]]); mu = np.array([f["music"] for f in ref["features"]])
        scale = np.maximum(np.abs(sp), np.abs(mu))
        ax[1, 1].bar(x - w, sp / scale, w, label="typical speech", color="#4a8df6")
        ax[1, 1].bar(x, mu / scale, w, label="typical music", color="#f5a524")
        ax[1, 1].bar(x + w, F[0] / scale, w, label="this live clip", color="#26324a")
        ax[1, 1].set_xticks(x, [f["short"] for f in ref["features"]])
        ax[1, 1].set(title="5. Features: live clip vs training data", ylabel="relative value"); ax[1, 1].legend(fontsize=8)
    if probs:
        k = np.arange(len(probs))
        # bar height = how sure the model is of its answer (so a MUSIC answer is a tall bar too)
        conf = [p if p >= 0.5 else 1 - p for p in probs]
        ans = [unsure.label(p, band) for p in probs]
        colour = {"SPEECH": "#4a8df6", "MUSIC": "#f5a524", "UNSURE": "#9aa3b5"}
        if band:   # answers below this line are UNSURE
            ax[1, 2].axhspan(0.5, 0.5 + band, color="#eceff4", zorder=0)
        ax[1, 2].bar(k, conf, color=[colour[x] for x in ans], zorder=2)
        for i, p, c, x in zip(k, probs, conf, ans):
            txt = f"UNSURE\nP(speech) = {p:.2f}" if x == "UNSURE" else f"{x}\n{100 * c:.0f}% sure"
            ax[1, 2].text(i, 0.78 * c, txt, ha="center", va="center", fontsize=12, fontweight="bold", color="white", zorder=3)
        ax[1, 2].axhline(0.5, color="k", ls="--", lw=1)
        ax[1, 2].set_xticks(k, [f"{3 * i}-{3 * i + 3} s" for i in k])
        ax[1, 2].set(title="6. Model decision per 3 s (bar = how sure" + (", grey zone = UNSURE)" if band else ")"),
                     ylabel="confidence", ylim=(0, 1))
    for a_ in ax.flat:
        a_.grid(alpha=0.3)
    fig.tight_layout()
    png = OUT / f"live_{stamp}.png"
    fig.savefig(png, dpi=110)
    print(f"\nSaved: {png.name}, {wav.name} in outputs/live/")
    # play the audio now, when the window is on screen (before, it played during the model step and was easy to miss)
    if not a.no_play:
        if sys.platform == "darwin" and shutil.which("afplay"):
            print(f"Playing the audio ({len(audio) / receiver.FS_AUDIO:.0f} s) ...  replay: afplay outputs/live/{wav.name}")
            subprocess.Popen(["afplay", str(wav)])
        elif os.name == "nt":
            import winsound
            winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
