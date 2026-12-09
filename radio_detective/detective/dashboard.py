"""Builds the dashboard: one self-contained HTML file (charts, tables and audio are all inside).

Python collects every number into one JSON object; small JavaScript functions at
the bottom of the page draw the charts as SVG, with hover tooltips.
Spectrograms are drawn with matplotlib.
"""
import base64, datetime, html, io, json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from . import wavio as sf

from . import config, augment
from .data import read_clip, list_clips
from .features import noisy_test_clip
from .handmade import FEATURE_NAMES

BG, PANEL, LINE, TXT, MUTED = "#fbfaf7", "#ffffff", "#cfcac0", "#1d1d1b", "#6b6860"

# ---- things you can edit -------------------------------------------------
GREETING = "Tehniyat & Arshi"                      # "Hello, ..." at the top
COURSE = "EE-322L · ADC Lab · Fall 2026"

# project to-do list on the dashboard: (task, done?)
TODO = [
    ("Record 227 recordings at 7 FM frequencies", True),
    ("Label every 3 s clip by listening", True),
    ("Our own FM receiver + 19 kHz pilot check", True),
    ("Train and test the model (whole sessions held out)", True),
    ("Noise test on the audio", True),
    ("Dashboard + live HackRF demo", True),
    ("Mid evaluation (live capture demo)", True),
    ("UNSURE answer (see the Testing page)", True),
    ("CNR sweep code + FM threshold check (see the Noise page)", True),
    ("Fix loopholes from Arshi's logs: stations by frequency, B_S04 rule, metadata", True),
    ("CNR sweep on speech and music clips (software re-broadcast, 3 seeds)", True),
    ("Feature sets A vs B vs C, Random Forest, permutation importance (proposal)", True),
    ("Leave-out rule by audio hiss (mono stations send no pilot)", True),
    ("Second tilawat session (D_S01, 173 clips)", True),
    ("New station: 105.0 MHz talk show (E_S01, E_S03, 67 clips)", True),
    ("Music at a new station: 107.4 MHz, E_S04 + E_S05, 166 clips (classes now balanced)", True),
    ("Capture logs (frequency, gains, pilot) for D_S01, E_S01, E_S03", True),
    ("Compare with GNU Radio: audio correlation 1.0000 (106.2) and 0.9995 (89.0)", True),
    ("GNU Radio Lab 12 views (gnuradio/lab12_views.grc): no clipping (|IQ| < 0.5), station at +250 kHz, ~20 dB above the noise floor", True),
    ("PyTorch fixed on the Mac ('radio' environment); model gives the same answer on GNU Radio audio (4/4 clips)", True),
    ("Antenna positions for A_P1-A_P3 (horizontal on the floor / 50 degrees / vertical)", True),
    ("Write the final report (IEEE format, report/ folder)", True),
    ("GNU Radio comparison made visual: progress, PASS scorecard, pop-up window, --play", True),
]

# dates marked on the little calendar: "YYYY-MM-DD": "what happened"
EVENTS = {
    "2026-11-13": "Mid-project milestone",
    "2026-11-14": "Recorded the 89.0 MHz sessions (A_S01, A_S02)",
    "2026-11-15": "Model trained, 90.6 %",
    "2026-11-16": "Mid evaluation; UNSURE, CNR sweep; loopholes fixed from Arshi's logs",
    "2026-11-20": "Target: 70-80 % done",
    "2026-11-22": "Added D_S01 tilawat + 105.0 MHz talk show; CNR sweep on all clips; feature sets A/B/C",
    "2026-11-23": "GNU Radio comparison: our receiver matches (correlation 1.0000); same model answers",
    "2026-11-29": "Added 107.4 MHz music (166 clips): 855 clips, E3 98.1 %",
    "2026-12-07": "Final report (IEEE) done; GNU Radio comparison made visual; demo rehearsal",
}

# font for the whole dashboard: "chewy" (bold, rounded, playful; free Google font,
# the closest free match to Canva's Boldoa) or None for the normal rounded system font
DASH_FONT = "chewy"
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------- small helpers
def _wav(x):
    x = np.asarray(x, float)
    buf = io.BytesIO()
    sf.write(buf, x / max(1e-9, np.max(np.abs(x))) * 0.9, config.FS, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def _spec_png(items, height=2.5):
    """items = [(audio, title)] -> dark spectrogram strip as a data URL."""
    fig, axs = plt.subplots(1, len(items), figsize=(3.3 * len(items), height), sharey=True, facecolor=PANEL)
    axs = np.atleast_1d(axs)
    for ax, (x, title) in zip(axs, items):
        f, t, S = spectrogram(x, config.FS, nperseg=512, noverlap=384)
        L = 10 * np.log10(S + 1e-12)
        ax.pcolormesh(t, f / 1000, L, shading="auto", cmap="magma", vmin=np.percentile(L, 5), vmax=np.percentile(L, 99.5))
        ax.set_title(title, fontsize=9, color=TXT, loc="left")
        ax.set_facecolor(PANEL); ax.tick_params(colors=MUTED, labelsize=8)
        for s in ax.spines.values():
            s.set_color(LINE)
        ax.set_xlabel("seconds", color=MUTED, fontsize=8)
    axs[0].set_ylabel("kHz", color=MUTED, fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110, facecolor=PANEL); plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _f(v, nd=3):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), nd)


def _conf(r):
    return [[int(v) for v in row] for row in r["C"]]


# ---------------------------------------------------------------- collect everything
def collect(R):
    clips, y, clips_all, y_all = R["clips"], R["y"], R["clips_all"], R["y_all"]
    r_old, r_new, r_inc = R["r_old"], R["r_new"], R["r_inc"]
    r_st = R.get("r_strict"); hiss = R.get("hiss") or {}
    from .data import inventory, session_pilots, session_freq
    inv = inventory(); pil = session_pilots()
    E3, E3o = r_new["E3"], r_old["E3"]
    sessions = np.array([c.session for c in clips])
    flat_all = R["X_all"][:, FEATURE_NAMES.index("flat_mean")]
    sess_all = np.array([c.session for c in clips_all])
    excl_label = [c for c in list_clips(include_excluded=True, apply_session_exclusions=False) if c.label == "EXCLUDED"]

    # sessions table (all 8)
    table = []
    for s in sorted(set(sess_all)):
        m = sess_all == s
        c0 = next(c for c in clips_all if c.session == s)
        used = s not in config.EXCLUDE_SESSIONS
        n_rec_log = sum(1 for r in inv if r["session"] == s)
        notes = sorted({r.get("logged_content_note", "") for r in inv if r["session"] == s} - {""})
        table.append(dict(session=s, station=c0.station, freq=c0.freq, split=c0.split,
                          expected=5 * n_rec_log if n_rec_log else None, logged_note=", ".join(notes),
                          pilot_med=_f(np.median(pil[s]), 1) if s in pil else None,
                          no_pilot=sum(1 for r in inv if r["session"] == s and r.get("capture_check") == "NO_PILOT"),
                          clipped=sum(1 for r in inv if r["session"] == s and float(r.get("rail_pct") or 0) >= 0.1),
                          acc_strict=_f(r_st["E3"]["per_session"][s]["acc"]) if r_st and s in r_st["E3"]["per_session"] else None,
                          recordings=len({c.recording for c in clips_all if c.session == s}),
                          speech=int(y_all[m].sum()), music=int((1 - y_all[m]).sum()),
                          excluded_clips=sum(1 for c in excl_label if c.session == s),
                          noise=_f(hiss.get(s), 1), used=used,
                          acc_v2=_f(E3["per_session"][s]["acc"]) if used else None,
                          acc_v1=_f(E3o["per_session"][s]["acc"]) if used else None,
                          acc_inc=_f(r_inc["E3"]["per_session"][s]["acc"])))

    e2, e2o = r_new["E2"], r_old["E2"]
    tests = [
        dict(name="Every session held out (E3)", note=f"{E3['n']} clips, {len(E3['per_session'])} sessions",
             v1=_f(E3o["acc"]), v2=_f(E3["acc"]), f1_v1=_f(E3o["macroF1"]), f1_v2=_f(E3["macroF1"])),
        dict(name="Held-out 89.0 MHz sessions", note=f"{E3['station89']['n']} clips, A_S01 and A_S02 (proposal's target station)",
             v1=_f(E3o["station89"]["acc"]), v2=_f(E3["station89"]["acc"]),
             f1_v1=_f(E3o["station89"]["macroF1"]), f1_v2=_f(E3["station89"]["macroF1"])),
        dict(name="Every station held out (E2)", note="all sessions of one frequency left out at a time: " +
             ", ".join(f"{f} MHz ({v['n']} clips)" for f, v in e2["per_station"].items()),
             v1=_f(e2o["acc"]), v2=_f(e2["acc"]), f1_v1=_f(e2o["macroF1"]), f1_v2=_f(e2["macroF1"])),
    ]

    # capture logs (one row per recording)
    rec = {}
    for row in R["logs"]:
        if row.get("session") in (None, ""):
            continue
        key = row.get("source_bin") or row["clip_id"].rsplit("_", 1)[0]
        if key not in rec:
            try:
                rec[key] = dict(session=row["session"], station=row.get("station", ""),
                                rec=row["clip_id"].split("_")[3] if row["clip_id"].count("_") >= 4 else row["clip_id"],
                                pilot=float(row["pilot_db"]), rail=float(row.get("rail_pct") or 0),
                                rms=float(row.get("raw_rms_lsb") or 0), check=row.get("signal_check", ""),
                                time=row.get("capture_time", ""))
            except ValueError:
                continue
    recs = sorted(rec.values(), key=lambda r: (r["session"], r["rec"]))
    logged_sessions = sorted({r["session"] for r in recs})
    cap = dict(n=len(recs), sessions=logged_sessions,
               pilot_med=_f(np.median([r["pilot"] for r in recs]), 1) if recs else None,
               pilot_min=_f(min(r["pilot"] for r in recs), 1) if recs else None,
               rail_max=_f(max(r["rail"] for r in recs), 4) if recs else None,
               rms_med=_f(np.median([r["rms"] for r in recs]), 1) if recs else None,
               ok=sum(r["check"] == "OK" for r in recs),
               series={s: [[r["rec"], _f(r["pilot"], 2)] for r in recs if r["session"] == s] for s in logged_sessions},
               missing=sorted({c.session for c in clips_all} - set(logged_sessions)))

    if inv:
        used_inv = [r for r in inv if r["session"] in set(sessions)]
        cap.update(inv_n=len(inv), inv_used=len(used_inv),
                   inv_pilot_med=_f(np.median([float(r["pilot_db"]) for r in used_inv]), 1) if used_inv else None,
                   inv_under=sum(1 for r in used_inv if float(r["pilot_db"]) < config.PILOT_MIN_DB),
                   inv_rail_max=_f(max(float(r.get("rail_pct") or 0) for r in used_inv), 3) if used_inv else None,
                   per_session=[dict(session=k, med=_f(np.median(v), 1), lo=_f(min(v), 1), hi=_f(max(v), 1), n=len(v),
                                     used=k in set(sessions), antenna=k.startswith("A_P"))
                                for k, v in sorted(pil.items())])
    worst = min(E3["per_session"].items(), key=lambda kv: kv[1]["acc"])
    w = r_old["final"]["b"][1:]; order = np.argsort(-np.abs(w))[:10]
    snrs = ["clean"] + [f"{s} dB" for s in config.NOISE_TEST_SNR_DB]
    keys = ["clean"] + list(config.NOISE_TEST_SNR_DB)

    D = dict(
        generated=datetime.datetime.now().strftime("%d %b %Y, %H:%M"), runtime=round(R["runtime"]),
        emb_source=R["emb_source"], excluded=config.EXCLUDE_SESSIONS, exclude_reason=config.EXCLUDE_REASON,
        n_clips=len(y), n_speech=int(y.sum()), n_music=int((1 - y).sum()),
        n_clips_all=len(y_all), n_excl_label=len(excl_label),
        n_excl_sessions=int(np.isin(sess_all, config.EXCLUDE_SESSIONS).sum()),
        n_recordings=len({c.recording for c in clips_all}), n_sessions_used=len(E3["per_session"]),
        n_sessions_all=len(set(sess_all)), n_stations=len({c.freq or c.station for c in clips_all}),
        freqs=sorted({c.freq for c in clips_all if c.freq}, key=float),
        e3=dict(acc=_f(E3["acc"]), f1=_f(E3["macroF1"]), n=E3["n"], C=_conf(E3), C_v1=_conf(E3o),
                acc_v1=_f(E3o["acc"]), f1_v1=_f(E3o["macroF1"])),
        stationA=dict(acc=_f(E3["station89"]["acc"]), f1=_f(E3["station89"]["macroF1"]), n=E3["station89"]["n"]),
        fq=session_freq(), antpos=getattr(config, "ANTENNA_POSITIONS", {}),
        e2=dict(acc=_f(e2["acc"]), f1=_f(e2["macroF1"]), n=e2["n"],
                per=[dict(freq=f, acc=_f(v["acc"]), n=v["n"], sessions=v["sessions"]) for f, v in e2["per_station"].items()]),
        inc=dict(acc=_f(r_inc["E3"]["acc"]), f1=_f(r_inc["E3"]["macroF1"]), n=r_inc["E3"]["n"],
                 unseen=_f(r_inc["E2"]["acc"]), unseen_f1=_f(r_inc["E2"]["macroF1"])),
        b4=None if not r_st else dict(acc=_f(r_st["E3"]["acc"]), f1=_f(r_st["E3"]["macroF1"]), n=r_st["E3"]["n"],
                 sessions=config.STRICT_EXCLUDE_SESSIONS), hiss_max=config.HISS_MAX_DB,
        sessions=table, tests=tests, capture=cap, pilot_min=config.PILOT_MIN_DB,
        worst=dict(session=worst[0], acc=_f(worst[1]["acc"])),
        lam=dict(grid=config.LAMBDA_GRID, cv=[_f(v) for v in r_new["final_cv"]], chosen=r_new["final"]["lam"],
                 cv_v1=[_f(v) for v in r_old["final_cv"]], chosen_v1=r_old["final"]["lam"]),
        n_train_rows=r_new["n_train_rows"], n_copies=config.N_NOISY_COPIES, snr_range=list(config.SNR_RANGE_DB),
        weights=[[FEATURE_NAMES[i], _f(w[i], 4)] for i in order],
        noise=dict(labels=snrs, v1=[_f(R["noise"]["v1"][k]) for k in keys], v2=[_f(R["noise"]["v2"][k]) for k in keys]),
        target=0.90,
    )
    cs = config.OUTPUT_DIR / "cnr_sweep"
    if (cs / "summary.csv").exists():
        import csv as _csv
        S = list(_csv.DictReader(open(cs / "summary.csv")))
        Rr = list(_csv.DictReader(open(cs / "results.csv"))) if (cs / "results.csv").exists() else []
        D["cnr"] = dict(rows=[dict(target=r["target"], cnr=float(r["cnr_db"]), pilot=float(r["pilot_db"]),
                                   acc=None if r["accuracy"] == "" else float(r["accuracy"]), n=int(r["n_clips"]),
                                   same=float(r["same_as_clean"])) for r in S],
                        files=sorted({r["file"] for r in Rr}), n_files=int(S[0]["n_files"]),
                        clean={c: sum(1 for r in Rr if r["target"] == "as recorded" and r["predicted"] == c) for c in ("SPEECH", "MUSIC")})
    if (cs / "bandwidth.csv").exists():
        import csv as _csv
        B = list(_csv.DictReader(open(cs / "bandwidth.csv")))
        png = cs / "bandwidth.png"
        D["bw"] = dict(rows=[dict(file=r["file"], cnr=float(r["cnr_db"]), pilot=float(r["pilot_db"]), clip=float(r["clipping_pct"]),
                                  width=float(r["width_khz"]), trust=r["trust"] == "1") for r in B],
                       img=("data:image/png;base64," + base64.b64encode(png.read_bytes()).decode()) if png.exists() else None)
    if (cs / "receiver_check.csv").exists():
        import csv as _csv
        D["rxcheck"] = [[float(r["cnr_db"]), float(r["audio_snr_db"])] for r in _csv.DictReader(open(cs / "receiver_check.csv"))]
    grd = config.OUTPUT_DIR / "gnuradio"
    if (grd / "compare.json").exists():
        import json as _json
        G = _json.loads((grd / "compare.json").read_text())
        b64 = lambda f: base64.b64encode(f.read_bytes()).decode() if f.exists() else None
        for r in G["results"]:
            png = b64(grd / f"compare_{r['stem']}.png")
            r["img"] = "data:image/png;base64," + png if png else None
            r["wav"] = {k: ("data:audio/wav;base64," + v) for k in ("ours", "gr_fm50", "gr_wbfm75")
                        if (v := b64(grd / f"{r['stem']}_listen_{k}.wav"))}
        D["gr"] = G
    rb = config.OUTPUT_DIR / "cnr_rebroadcast"
    if (rb / "summary.csv").exists():
        import csv as _csv
        S = list(_csv.DictReader(open(rb / "summary.csv")))
        Rr = list(_csv.DictReader(open(rb / "results.csv")))
        ex = []
        for f in sorted((rb / "examples").glob("*.wav")):
            lab, lvl = f.name.split("_")[:2]
            ex.append(dict(label=lab, level=lvl, src="data:audio/wav;base64," + base64.b64encode(f.read_bytes()).decode()))
        D["rb"] = dict(rows=[dict(target=r["target"], cnr=float(r["cnr_db"]), acc=float(r["accuracy"]), lo=float(r["acc_seed_min"]),
                                  hi=float(r["acc_seed_max"]), sp=float(r["speech_acc"]), mu=float(r["music_acc"]), f1=float(r["macro_f1"]),
                                  same=float(r["same_as_clean"]), pilot=float(r["pilot_db"]), n=int(r["n_clips"]), runs=int(r["n_runs"])) for r in S],
                       n=int(S[0]["n_clips"]), speech=len({r["file"] for r in Rr if r["label"] == "SPEECH"}),
                       music=len({r["file"] for r in Rr if r["label"] == "MUSIC"}),
                       sessions=sorted({r["session"] for r in Rr}), seeds=len({r["seed"] for r in Rr if r["target"] != "clean"}),
                       loop=float(np.mean([(float(r["p_speech"]) >= .5) == (float(r["p_original"]) >= .5) for r in Rr if r["target"] == "clean"])),
                       examples=ex)
    fsj = config.OUTPUT_DIR / "feature_sets" / "summary.json"
    if fsj.exists():
        import json as _json
        D["fs"] = _json.loads(fsj.read_text())
    if R.get("unsure"):
        U = R["unsure"]; N = U["nested"]
        D["unsure"] = dict(
            nested=dict(answered=_f(N["answered"]), acc_answered=_f(N["acc_answered"]), acc_forced=_f(N["acc_all_forced"]),
                        n=N["n"], n_unsure=N["n_unsure"], unsure_wrong=N["unsure_wrong"], wrong_answered=N["wrong_answered"],
                        per=[dict(session=str(k), d=v["d"], n=v["n"], answered=v["answered"], acc=_f(v["acc"]))
                             for k, v in N["per_session"].items()]),
            curve=[dict(d=r["d"], answered=_f(r["answered"]), acc=_f(r["acc"])) for r in U["curve"]],
            final_d=U["final_d"], target=U["rule"]["target"], min_answered=U["rule"]["min_answered"],
            unclear=[dict(file=r["file"], session=str(r["session"]), p_fold=_f(r["p_fold"], 2), fold=r["fold"],
                          p_final=_f(r["p_final"], 2), final=r["final"]) for r in U["unclear"]])

    # ---- media
    def first(pred):
        return next((i for i, c in enumerate(clips_all) if pred(c, y_all[i])), None)
    exA = first(lambda c, l: c.freq == "89.0" and l == 1); exM = first(lambda c, l: c.freq == "89.0" and l == 0)
    exHS = first(lambda c, l: c.session in config.EXCLUDE_SESSIONS and l == 1)
    exHM = first(lambda c, l: c.session in config.EXCLUDE_SESSIONS and l == 0)
    items = [(read_clip(clips_all[i].path), f"{t}, {clips_all[i].freq} MHz\n{clips_all[i].file}") for i, t in
             [(exA, "speech, clear"), (exM, "music, clear"), (exHS, "speech, excluded (hiss)"), (exHM, "music, excluded (hiss)")]
             if i is not None]
    D["spec_examples"] = _spec_png(items)

    x = read_clip(clips_all[exA].path)
    noisy = augment.noisy_copies(x, np.random.default_rng(1), 1, (5, 5))[0]
    D["aug"] = dict(img=_spec_png([(x, "original training clip"), (noisy, "noisy copy: FM-shaped hiss, 5 dB SNR")], 2.3),
                    a=_wav(x), b=_wav(noisy), file=clips_all[exA].file)
    D["noise_demo"] = [dict(label="clean", src=_wav(x))] + [
        dict(label=f"{s} dB", src=_wav(noisy_test_clip(x, s, clips_all[exA].file))) for s in (10, 0, -5)]

    # listen table: predictions from E3 (each clip judged by a model that never saw its session)
    p3, yh3 = E3["p"], E3["yhat"]
    rng = np.random.default_rng(3); rows = []
    for group, cond in [("Correct", yh3 == y), ("Mistake", yh3 != y)]:
        idx = np.where(cond)[0]
        for cls in (1, 0):
            sub = idx[y[idx] == cls]
            for i in rng.choice(sub, min(3 if group == "Correct" else 2, len(sub)), replace=False) if len(sub) else []:
                rows.append(dict(group=group, file=clips[i].file, session=clips[i].session,
                                 true=["MUSIC", "SPEECH"][y[i]], pred=["MUSIC", "SPEECH"][yh3[i]],
                                 p=_f(p3[i], 2), src=_wav(read_clip(clips[i].path))))
    for i in [exHS, exHM]:
        if i is not None:
            rows.append(dict(group="Excluded", file=clips_all[i].file, session=clips_all[i].session,
                             true=["MUSIC", "SPEECH"][y_all[i]], pred="not used", p=None,
                             src=_wav(read_clip(clips_all[i].path))))
    D["listen"] = rows

    # ---- feature plots (hand-made, easy to explain) + VGGish map
    X_used = R["X_all"][R["keep"]]
    FT = {
        "logE_std": ("How much the loudness goes up and down within the clip.",
                     "Speech stops and starts with every word, so its loudness jumps more than music's."),
        "zcr_std": ("How often the wave crosses zero, and how much that changes.",
                    "Speech switches between hissy sounds (s, sh) and smooth ones (a, o); music is more even."),
        "cent_mean": ("The 'centre of gravity' of the spectrum: is the sound bright or bassy?",
                      "On these stations the music is bass-heavy, while voices sit higher."),
        "cent_std": ("How much that brightness changes over the clip.",
                     "Each new syllable changes the brightness; a song keeps a steadier colour."),
    }
    feats = []
    for name, label, short in config.SHOWN_FEATURES:
        j = FEATURE_NAMES.index(name)
        sv, mv = X_used[y == 1, j], X_used[y == 0, j]
        feats.append(dict(name=name, label=label, short=short, what=FT.get(name, ("", ""))[0], why=FT.get(name, ("", ""))[1],
                          speech=[_f(v, 4) for v in sv], music=[_f(v, 4) for v in mv],
                          sm=_f(np.median(sv), 4), mm=_f(np.median(mv), 4)))
    D["feats"] = feats
    E = R["E_all"][R["keep"]]
    Z = (E - E.mean(0)) / (E.std(0) + 1e-9)
    U, Sv, Vt = np.linalg.svd(Z, full_matrices=False)
    P2 = Z @ Vt[:2].T
    var = (Sv[:2] ** 2) / (Sv ** 2).sum()
    D["pca"] = dict(x=[_f(v, 3) for v in P2[:, 0]], y=[_f(v, 3) for v in P2[:, 1]], lab=[int(v) for v in y],
                    ses=[c.session for c in clips], var=[_f(v, 3) for v in var])
    D["e3"]["maj_acc"] = _f(E3["majority"]["acc"]); D["e3"]["maj_f1"] = _f(E3["majority"]["macroF1"])

    # ---- recording metadata per session
    meta = R.get("meta") or {}
    times = {}
    for row in R["logs"]:
        if row.get("capture_time"):
            times.setdefault(row.get("session"), []).append(row["capture_time"])
    D["meta"] = [dict(session=s["session"], station=s["station"], freq=(meta.get(s["session"]) or {}).get("freq"),
                      gains=(meta.get(s["session"]) or {}).get("gains"), antenna=(meta.get(s["session"]) or {}).get("antenna"),
                      start=(meta.get(s["session"]) or {}).get("start") or (min(times[s["session"]]) if s["session"] in times else None),
                      end=(meta.get(s["session"]) or {}).get("end") or (max(times[s["session"]]) if s["session"] in times else None),
                      speech=s["speech"], music=s["music"], unclear=s["excluded_clips"], used=s["used"])
                 for s in D["sessions"]]

    # receiver (FM demodulator) outputs
    rx = R.get("receiver") or {"plots": {}, "pilots": {}, "checks": {}}
    def png(p):
        return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()
    from .data import session_pilots
    for k, v in session_pilots().items():
        rx["pilots"][k] = (float(np.median(v)), f"capture log, median of {len(v)} recordings")
    rx["checks"] = {}       # Arshi's receiver_checks.csv is not used: its Carson/bandwidth values don't hold up
    rx_sessions = sorted(set(rx["plots"]) | set(rx["pilots"]) | set(rx["checks"]))
    used_s = {s["session"]: s["used"] for s in D["sessions"]}
    D["rx"] = dict(
        sessions=[dict(session=s,
                       pilot=_f(rx["pilots"][s][0], 1) if s in rx["pilots"] else
                       (_f(rx["checks"][s]["pilot"], 1) if s in rx["checks"] and rx["checks"][s]["pilot"] is not None else None),
                       pilot_src=rx["pilots"][s][1] if s in rx["pilots"] else ("receiver_checks.csv" if s in rx["checks"] else ""),
                       cnr=_f((rx["checks"].get(s) or {}).get("cnr"), 1), obw=_f((rx["checks"].get(s) or {}).get("obw"), 1),
                       carson=_f((rx["checks"].get(s) or {}).get("carson"), 1),
                       use=("antenna test" if s.startswith("A_P") else ("used" if used_s.get(s) else ("excluded" if s in used_s else "not in dataset"))),
                       plots={k: png(v) for k, v in rx["plots"].get(s, {}).items()})
                  for s in rx_sessions],
        has_checks=bool(rx["checks"]))
    return D


# ---------------------------------------------------------------- page
def _font_css():
    """The font file is stored inside this .py (below), so the dashboard works offline
    and you only need this one file."""
    return ("@font-face{font-family:'DashFont';src:url(data:font/ttf;base64,%s) format('truetype')}" % CHEWY_TTF_B64) + """
body,button,svg text,table,input,b,strong,h1,h2{font-family:'DashFont',ui-rounded,system-ui,sans-serif!important;font-weight:400!important}
body{font-size:16px;letter-spacing:.2px}
.logo{font-size:21px}.hello h1{font-size:36px}.hello p{font-size:18px}
.nav button{font-size:16px}.nav .sub{font-size:13px}
h2{font-size:22px}.big{font-size:32px}.big small{font-size:15px}
.k{font-size:15px}p{font-size:16px;line-height:1.55}.note,.sub2,.todo-date{font-size:14px!important}
th{font-size:13.5px}td{font-size:16px}.pill{font-size:13px}
.trio b{font-size:24px}.todo li{font-size:15px}.cal span{font-size:14px}
.steps li{font-size:16px}.notes li{font-size:15.5px}.conf div{font-size:20px}
svg text{font-size:13px!important}
"""


# Chewy by Sideshow, Apache License 2.0 (free to use and share), from Google Fonts
CHEWY_TTF_B64 = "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ALz/4QA2AND/9gA2ANH/9gA2ANL/9gA2ANP/9gA2ANT/9gA2ANX/9gA5AD7/9gA5AE//7AA5AMz/9gA5AM3/9gA5AM7/9gA5AM//9gA6AET/9gA6AEj/9gA6AEr/7AA6AHn/9gA6ALH/9gA6ALL/9gA6AND/9gA6ANH/9gA6ANL/9gA6ANP/7AA6ANT/7AA6ANX/7AA7ACH/wwA7ACP/wwA7ADb/9gA7AHT/9gA7AHX/9gA7AKD/9gA7AK//9gA7ALD/9gA7AMf/9gA7AMn/9gA8AD7/9gA8AEj/9gA8AEn/9gA8AE//7AA8AMz/9gA8AM3/9gA8AM7/9gA8AM//9gA9ADb/9gA9AHT/9gA9AHX/9gA9AKD/9gA9AK//9gA9ALD/9gA9AMf/9gA9AMn/9gA/AE//9gBAAET/9gBAAEb/9gBAAEr/7ABAAHn/9gBAALH/9gBAALL/9gBAAND/9gBAANH/9gBAANL/9gBAANP/7ABAANT/7ABAANX/7ABBAEn/uABBAEr/1wBBAEv/zQBBAEz/7ABBAE7/1wBBAGn/7ABBAGv/4QBBAGz/9gBBAG7/9gBBALv/9gBBALz/1wBBANP/1wBBANT/1wBBANX/1wBEADb/9gBEAE7/9gBEAHT/9gBEAHX/9gBEAKD/9gBEAK//9gBEALD/9gBEALz/9gBEAMf/9gBEAMn/9gBFACH/pABFACP/pABFADb/7ABFAD//9gBFAHT/7ABFAHX/7ABFAKD/7ABFAK//7ABFALD/7ABFAMf/7ABFAMn/7ABHAFz/7ABHAGb/7ABIADb/9gBIAHT/9gBIAHX/9gBIAKD/9gBIAK//9gBIALD/9gBIAMf/9gBIAMn/9gBJADb/9gBJAFj/7ABJAFr/7ABJAFz/1wBJAGT/7ABJAGX/7ABJAGb/4QBJAGr/7ABJAG7/9gBJAHT/9gBJAHX/9gBJAIH/7ABJAIL/7ABJAIP/7ABJAIT/7ABJAIX/7ABJAIv/7ABJAIz/7ABJAI3/7ABJAI7/7ABJAI//7ABJAJD/7ABJAJH/7ABJAJL/7ABJAJP/7ABJAKD/9gBJAK//9gBJALD/9gBJALP/7ABJALv/9gBJAMf/9gBJAMn/9gBKADb/8QBKAD7/9gBKAHT/8QBKAHX/8QBKAKD/8QBKAK//8QBKALD/8QBKAMf/8QBKAMn/8QBKAMz/9gBKAM3/9gBKAM7/9gBKAM//9gBLACH/rgBLACP/rgBLAC//7ABLADD/7ABLAFz/7ABLAGT/9gBLAGb/9gBLAIv/9gBLAIz/9gBLAI3/9gBLAI7/9gBLAI//9gBLALP/9gBMACH/4QBMACP/4QBMADb/9gBMAFz/9gBMAHT/9gBMAHX/9gBMAKD/9gBMAK//9gBMALD/9gBMAMf/9gBMAMn/9gBNAFz/9gBNAGT/9gBNAGb/9gBNAGr/9gBNAGv/9gBNAG7/9gBNAIv/9gBNAIz/9gBNAI3/9gBNAI7/9gBNAI//9gBNAJD/9gBNAJH/9gBNAJL/9gBNAJP/9gBNALP/9gBNALv/9gBOACH/rgBOACP/rgBOADb/9gBOAFj/9gBOAFz/4QBOAGT/9gBOAGb/9gBOAHT/9gBOAHX/9gBOAIH/9gBOAIv/9gBOAIz/9gBOAI3/9gBOAI7/9gBOAI//9gBOAKD/9gBOAK//9gBOALD/9gBOALP/9gBOAMf/9gBOAMn/9gBPAFr/9gBPAFz/9gBPAIL/9gBPAIP/9gBPAIT/9gBPAIX/9gBgAFj/+wBgAFr/+wBgAFz/+wBgAGT/9gBgAGb/9gBgAGr/+wBgAIH/+wBgAIL/+wBgAIP/+wBgAIT/+wBgAIX/+wBgAIv/9gBgAIz/9gBgAI3/9gBgAI7/9gBgAI//9gBgAJD/+wBgAJH/+wBgAJL/+wBgAJP/+wBgALP/9gBkAG3/9gBlAG3/9gBqAGz/9gBqAG3/9gBrACH/uABrACP/uABsACH/wwBsACP/wwBsAFr/+wBsAF7/+wBsAGT/9gBsAGb/9gBsAGr/9gBsAG3/9gBsAIL/+wBsAIP/+wBsAIT/+wBsAIX/+wBsAIb/+wBsAIf/+wBsAIj/+wBsAIn/+wBsAIv/9gBsAIz/9gBsAI3/9gBsAI7/9gBsAI//9gBsAJD/9gBsAJH/9gBsAJL/9gBsAJP/9gBsALP/9gBsANb/+wBtAFr/9gBtAFz/8QBtAGT/9gBtAGb/9gBtAGr/9gBtAIL/9gBtAIP/9gBtAIT/9gBtAIX/9gBtAIv/9gBtAIz/9gBtAI3/9gBtAI7/9gBtAI//9gBtAJD/9gBtAJH/9gBtAJL/9gBtAJP/9gBtALP/9gB0AD8AFAB0AET/9gB0AEj/9gB0AEn/9gB0AEr/9gB0AE7/4QB0AE//9gB1AD8AFAB1AET/9gB1AEj/9gB1AEn/9gB1AEr/9gB1AE7/4QB1AE//9gB3AET/9gB3AEj/9gB3AEr/7AB5ADb/9gB5AE7/9gCLAG3/9gCMAG3/9gCNAG3/9gCOAG3/9gCPAG3/9gCQAGz/9gCQAG3/9gCRAGz/9gCRAG3/9gCSAGz/9gCSAG3/9gCTAGz/9gCTAG3/9gCgAET/9gCgAEj/9gCgAEr/7ACvAD8AFACvAET/9gCvAEj/9gCvAEn/9gCvAEr/9gCvAE7/4QCvAE//9gCwAD8AFACwAET/9gCwAEj/9gCwAEn/9gCwAEr/9gCwAE7/4QCwAE//9gCxADb/9gCxAE7/9gCyAET/9gCyAEj/9gCyAEr/7AC8ADb/9gC8AFj/9gC8AFz/4QC8AGT/9gC8AGb/9gDHAD8AFADHAET/9gDHAEj/9gDHAEn/9gDHAEr/9gDHAE7/4QDHAE//9gDIAET/9gDIAEj/9gDIAEr/7ADJAD8AFADJAET/9gDJAEj/9gDJAEn/9gDJAEr/9gDJAE7/4QDJAE//9gDKAET/9gDKAEj/9gDKAEr/7ADLAET/9gDLAEj/9gDLAEr/7ADQADb/9gDQAE7/9gDRADb/9gDRAE7/9gDSADb/9gDSAE7/9gDTADb/8QDTAD7/9gDUADb/8QDUAD7/9gDVADb/8QDVAD7/9gAAABwBVgABAAAAAAAAAEgAAAABAAAAAAABAAUASAABAAAAAAACAAcATQABAAAAAAADABgAVAABAAAAAAAEAA0AbAABAAAAAAAFAA0AeQABAAAAAAAGAA0AhgABAAAAAAAHADUAkwABAAAAAAAIABwAyAABAAAAAAAJAAUA5AABAAAAAAALACQA6QABAAAAAAAMABcBDQABAAAAAAANAC4BJAABAAAAAAAOACoBUgADAAEECQAAAJABfAADAAEECQABAAoCDAADAAEECQACAA4CFgADAAEECQADADACJAADAAEECQAEABoCVAADAAEECQAFABoCbgADAAEECQAGABoCiAADAAEECQAHAGoCogADAAEECQAIADgDDAADAAEECQAJAAoDRAADAAEECQALAEgDTgADAAEECQAMAC4DlgADAAEECQANAFwDxAADAAEECQAOAFQEIENvcHlyaWdodCAoYykgMjAxMCBieSBGb250IERpbmVyLCBJbmMgREJBIFNpZGVzaG93LiBBbGwgcmlnaHRzIHJlc2VydmVkLkNoZXd5UmVndWxhcjEuMDAxO0RJTlI7Q2hld3ktUmVndWxhckNoZXd5IFJlZ3VsYXJWZXJzaW9uIDEuMDAxQ2hld3ktUmVndWxhckNoZXd5IGlzIGEgdHJhZGVtYXJrIG9mIEZvbnQgRGluZXIsIEluYyBEQkEgU2lkZXNob3cuRm9udCBEaW5lciwgSW5jIERCQSBTaWRlc2hvd1NxdWlkaHR0cDovL3d3dy5mb250YnJvcy5jb20vc2lkZXNob3cucGhwaHR0cDovL3d3dy5zcXVpZGFydC5jb21MaWNlbnNlZCB1bmRlciB0aGUgQXBhY2hlIExpY2Vuc2UsIFZlcnNpb24gMi4waHR0cDovL3d3dy5hcGFjaGUub3JnL2xpY2Vuc2VzL0xJQ0VOU0UtMi4wAEMAbwBwAHkAcgBpAGcAaAB0ACAAKABjACkAIAAyADAAMQAwACAAYgB5ACAARgBvAG4AdAAgAEQAaQBuAGUAcgAsACAASQBuAGMAIABEAEIAQQAgAFMAaQBkAGUAcwBoAG8AdwAuACAAQQBsAGwAIAByAGkAZwBoAHQAcwAgAHIAZQBzAGUAcgB2AGUAZAAuAEMAaABlAHcAeQBSAGUAZwB1AGwAYQByADEALgAwADAAMQA7AEQASQBOAFIAOwBDAGgAZQB3AHkALQBSAGUAZwB1AGwAYQByAEMAaABlAHcAeQAgAFIAZQBnAHUAbABhAHIAVgBlAHIAcwBpAG8AbgAgADEALgAwADAAMQBDAGgAZQB3AHkALQBSAGUAZwB1AGwAYQByAEMAaABlAHcAeQAgAGkAcwAgAGEAIAB0AHIAYQBkAGUAbQBhAHIAawAgAG8AZgAgAEYAbwBuAHQAIABEAGkAbgBlAHIALAAgAEkAbgBjACAARABCAEEAIABTAGkAZABlAHMAaABvAHcALgBGAG8AbgB0ACAARABpAG4AZQByACwAIABJAG4AYwAgAEQAQgBBACAAUwBpAGQAZQBzAGgAbwB3AFMAcQB1AGkAZABoAHQAdABwADoALwAvAHcAdwB3AC4AZgBvAG4AdABiAHIAbwBzAC4AYwBvAG0ALwBzAGkAZABlAHMAaABvAHcALgBwAGgAcABoAHQAdABwADoALwAvAHcAdwB3AC4AcwBxAHUAaQBkAGEAcgB0AC4AYwBvAG0ATABpAGMAZQBuAHMAZQBkACAAdQBuAGQAZQByACAAdABoAGUAIABBAHAAYQBjAGgAZQAgAEwAaQBjAGUAbgBzAGUALAAgAFYAZQByAHMAaQBvAG4AIAAyAC4AMABoAHQAdABwADoALwAvAHcAdwB3AC4AYQBwAGEAYwBoAGUALgBvAHIAZwAvAGwAaQBjAGUAbgBzAGUAcwAvAEwASQBDAEUATgBTAEUALQAyAC4AMAAAAAIAAAAAAAD/swAzAAAAAAAAAAAAAAAAAAAAAAAAAAAA5QAAAOoA4gDjAOQA5QDrAOwA7QDuAOYA5wD0APUA8QD2APMA8gDoAO8A8AADAAQABQAGAAcACAAJAAoACwAMAA0ADgAPABAAEQASABMAFAAVABYAFwAYABkAGgAbABwAHQAeAB8AIAAhACIAIwAkACUAJgAnACgAKQAqACsALAAtAC4ALwAwADEAMgAzADQANQA2ADcAOAA5ADoAOwA8AD0APgA/AEAAQQBCAEMARABFAEYARwBIAEkASgBLAEwATQBOAE8AUABRAFIAUwBUAFUAVgBXAFgAWQBaAFsAXABdAF4AXwBgAGEAYgBjAGQAZQBmAGcAaABpAGoAawBsAG0AbgBvAHAAcQByAHMAdAB1AHYAdwB4AHkAegB7AHwAfQB+AH8AgACBAIMAhACFAIYAhwCIAIkAigCLAIwAjQCOAJAAkQCWAJcAnQCeAKAAoQCiAKMApACpAKoAqwECAK0ArgCvALAAsQCyALMAtAC1ALYAtwC4ALoAuwC8AQMAvgC/AMAAwQDDAMQAxQDGAMcAyADJAMoAywDMAM0AzgDPANAA0QDTANQA1QDWANcA2ADZANoA2wDcAN0A3gDfAOEBBAC9AOkAkwDgB3VuaTAwQTAERXVybwlzZnRoeXBoZW4AAAAAAwAIAAIAEAAB//8AAw=="


def build(R, out_path):
    from .data import receiver_info
    R.setdefault("receiver", receiver_info())
    D = collect(R)
    D["todo"] = [[t, bool(d)] for t, d in TODO]
    D["events"] = EVENTS
    D["greeting"] = GREETING
    D["course"] = COURSE
    D["today"] = datetime.date.today().isoformat()
    page = TEMPLATE.replace("/*DATA*/", json.dumps(D)).replace("{{GENERATED}}", html.escape(D["generated"]))
    page = page.replace("/*FONT*/", _font_css() if DASH_FONT else "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


TEMPLATE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Radio Detective</title>
<style>
:root{--ink:#26324a;--ink2:#5b6782;--mute:#8d97ad;--line:#e6ecf5;--card:rgba(255,255,255,.92);
--blue:#4a8df6;--blue2:#a9cbfb;--sky:#dcecfd;--red:#ef5b5b;--red2:#f9c9c9;--green:#36b37e;--amber:#f5a524;--v1:#c3cad8}
*{box-sizing:border-box}
html,body{margin:0;min-height:100%}
body{font-family:ui-rounded,"SF Pro Rounded","Nunito","Quicksand","Segoe UI",system-ui,-apple-system,sans-serif;color:var(--ink);font-size:14px;
background:linear-gradient(180deg,#bcdcfb 0%,#d9ebfd 38%,#eef6ff 100%);background-attachment:fixed}
.scene{position:fixed;left:0;right:0;bottom:0;height:300px;z-index:0;pointer-events:none}
.scene svg{width:100%;height:100%;display:block}
.clouds{position:fixed;top:0;left:0;right:0;height:260px;z-index:0;pointer-events:none}
.app{position:relative;z-index:1;display:grid;grid-template-columns:230px 1fr;gap:22px;max-width:1380px;margin:0 auto;padding:22px}
.card{background:var(--card);border-radius:18px;box-shadow:0 6px 24px rgba(60,100,160,.10);padding:18px 20px;min-width:0}
aside{position:sticky;top:22px;height:calc(100vh - 44px);display:flex;flex-direction:column;padding:18px 14px}
.logo{display:flex;align-items:center;gap:10px;font-weight:800;font-size:18px;padding:2px 8px 18px}
.logo i{width:34px;height:34px;border-radius:10px;background:var(--blue);display:grid;place-items:center}
.nav button{display:flex;align-items:center;gap:11px;width:100%;border:0;background:none;color:var(--ink2);font:inherit;font-size:14.5px;
padding:10px 12px;border-radius:11px;cursor:pointer;text-align:left;margin-bottom:2px}
.nav button svg{width:18px;height:18px;stroke:currentColor;fill:none;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round}
.nav button:hover{background:#f1f6fe}
.nav button.on{background:#e3eefe;color:var(--blue);font-weight:700}
.nav .sub{font-size:12px;color:var(--mute);padding:14px 12px 6px;font-weight:700}
.side-foot{margin-top:auto;border-top:1px solid var(--line);padding-top:12px}
.side-foot button{border:0;background:none;color:var(--ink2);font:inherit;cursor:pointer;padding:8px 12px;display:flex;gap:10px;align-items:center}
.user{display:flex;gap:10px;align-items:center;padding:10px 8px 2px}
.user i{width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#ffd27a,#ff9c8a);display:grid;place-items:center;font-style:normal;font-weight:800;color:#fff}
.user b{display:block;font-size:13.5px}.user span{font-size:12px;color:var(--mute)}
main{min-width:0}
.hello{background:linear-gradient(120deg,#5b9bf8,#7fb3fb);color:#fff;border-radius:18px;padding:22px 26px;position:relative;overflow:hidden;margin-bottom:20px}
.hello h1{margin:0;font-size:26px;font-weight:800}.hello p{margin:6px 0 0;color:#fff;opacity:.92}
.hello svg{position:absolute;right:24px;top:50%;transform:translateY(-50%);opacity:.9}
.page{display:none}.page.on{display:block}
.cols{display:grid;grid-template-columns:1fr 330px;gap:20px}
.row{display:grid;gap:20px;margin-bottom:20px}
.r3{grid-template-columns:repeat(3,1fr)}.r2{grid-template-columns:1fr 1fr}.r4{grid-template-columns:repeat(4,1fr)}
@media(max-width:1180px){.cols{grid-template-columns:1fr}.r3,.r4{grid-template-columns:1fr 1fr}}
@media(max-width:800px){.app{grid-template-columns:1fr}aside{position:static;height:auto}.r2,.r3,.r4{grid-template-columns:1fr}}
.k{font-size:12.5px;color:var(--ink2);display:flex;align-items:center;gap:7px;font-weight:600}
.k .ic{width:22px;height:22px;border-radius:7px;display:grid;place-items:center;font-size:12px}
.big{font-size:26px;font-weight:800;margin:6px 0 2px;letter-spacing:-.3px}.big small{font-size:13px;color:var(--mute);font-weight:600;margin-left:4px}
.sub2{font-size:12px;color:var(--mute)}
.pbar{height:9px;background:#edf2f9;border-radius:9px;margin-top:10px;position:relative;overflow:hidden}
.pbar i{position:absolute;left:0;top:0;bottom:0;border-radius:9px}
.dots{display:flex;gap:7px;margin-top:12px;flex-wrap:wrap}
.dots span{width:24px;height:24px;border-radius:50%;display:grid;place-items:center;font-size:9px;font-weight:700}
.dots .u{background:var(--blue);color:#fff}.dots .x{background:#fff;border:2px solid var(--red2);color:var(--red)}
h2{font-size:16px;margin:0 0 4px;font-weight:800}
.head{display:flex;justify-content:space-between;align-items:baseline;gap:10px;margin-bottom:6px}
.head small{color:var(--mute);font-size:12px}
.pill{font-size:11.5px;padding:3px 9px;border-radius:20px;font-weight:700;background:#eef4fe;color:var(--blue)}
.pill.red{background:#fdeeee;color:var(--red)}.pill.green{background:#e7f6ef;color:var(--green)}.pill.amber{background:#fdf3e1;color:#c27c00}
.trio{display:flex;gap:28px;margin:6px 0 4px;flex-wrap:wrap}.trio b{font-size:20px;display:block}.trio span{font-size:12px;color:var(--mute)}
.up{color:var(--green)}.down{color:var(--red)}
p{line-height:1.6;color:var(--ink2);margin:8px 0}.note{font-size:12.5px;color:var(--mute)!important}
table{width:100%;border-collapse:collapse;margin-top:6px}
th{text-align:left;font-size:12px;color:var(--mute);font-weight:700;padding:8px 8px;border-bottom:1px solid var(--line)}
td{padding:9px 8px;border-bottom:1px solid var(--line);font-size:13.5px}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
tr:last-child td{border-bottom:0}
.todo-date{font-size:12px;color:var(--mute);margin-top:-2px}
.cal{display:grid;grid-template-columns:repeat(7,1fr);gap:4px;margin:12px 0 6px;text-align:center}
.cal b{font-size:11px;color:var(--mute);font-weight:700;padding:4px 0}
.cal span{font-size:12.5px;padding:6px 0;border-radius:50%;position:relative;cursor:default}
.cal span.ev{border:1.8px solid var(--red2);color:var(--red);font-weight:700}
.cal span.today{background:var(--blue);color:#fff;font-weight:800;border-color:var(--blue)}
.todo{list-style:none;padding:0;margin:8px 0 0}
.todo li{display:flex;gap:10px;align-items:flex-start;padding:9px 10px;border:1px solid var(--line);border-radius:11px;margin-bottom:7px;font-size:13px;background:#fff}
.todo li i{width:18px;height:18px;border-radius:5px;border:2px solid #c9d3e3;flex:none;margin-top:1px;display:grid;place-items:center}
.todo li.done i{background:var(--blue);border-color:var(--blue)}
.todo li.done span{color:var(--mute);text-decoration:line-through}
.steps{counter-reset:s;list-style:none;padding:0;margin:8px 0}
.steps li{counter-increment:s;padding:8px 0 8px 40px;position:relative;border-bottom:1px dashed var(--line);color:var(--ink2)}
.steps li:before{content:counter(s);position:absolute;left:0;top:7px;width:26px;height:26px;border-radius:50%;background:#e3eefe;color:var(--blue);font-weight:800;display:grid;place-items:center;font-size:12.5px}
.steps li b{color:var(--ink)}
.tabs{display:flex;gap:6px;flex-wrap:wrap;margin:8px 0 12px}
.tabs button{border:0;background:#eef3fb;color:var(--ink2);border-radius:20px;padding:6px 13px;cursor:pointer;font:inherit;font-size:13px}
.tabs button.on{background:var(--blue);color:#fff;font-weight:700}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:14px}@media(max-width:1100px){.plots{grid-template-columns:1fr}}
img{max-width:100%;display:block;border-radius:10px}
.conf{display:grid;grid-template-columns:64px 1fr 1fr;gap:5px;max-width:300px;margin:8px 0 14px}
.conf div{padding:12px 4px;text-align:center;border-radius:10px;font-weight:800;font-size:16px}
.conf .l{font-size:11.5px;color:var(--mute);font-weight:600;display:flex;align-items:center;justify-content:center;padding:0}
.notes{list-style:none;padding:0;margin:6px 0 0}
.notes li{padding:10px 12px;border-radius:12px;margin-bottom:8px;font-size:13px;line-height:1.5;color:var(--ink2)}
.notes li b{color:var(--ink)}
.notes .y{background:#fff7e6}.notes .g{background:#eaf7f0}.notes .b{background:#edf4ff}
audio{height:32px;width:220px}
svg text{fill:var(--mute);font-size:12px;font-family:inherit}
#tip{position:fixed;pointer-events:none;background:#fff;color:var(--ink);padding:7px 11px;border-radius:10px;font-size:12.5px;display:none;z-index:9;white-space:nowrap;box-shadow:0 6px 20px rgba(40,70,120,.18)}
footer{font-size:12px;color:var(--ink2);margin:18px 4px 230px;opacity:.8}
/*FONT*/
@media print{aside,.scene,.clouds{display:none}.app{display:block}.page{display:block!important;break-after:page}body{background:#fff}}
</style></head><body>

<svg class="clouds" viewBox="0 0 1400 260" preserveAspectRatio="xMidYMin slice"><g fill="#fff" opacity=".85">
<g transform="translate(1040,70)"><ellipse cx="0" cy="18" rx="62" ry="20"/><circle cx="-22" cy="6" r="22"/><circle cx="12" cy="-2" r="28"/><circle cx="40" cy="12" r="18"/></g>
<g transform="translate(1260,150) scale(.7)"><ellipse cx="0" cy="18" rx="62" ry="20"/><circle cx="-22" cy="6" r="22"/><circle cx="12" cy="-2" r="28"/><circle cx="40" cy="12" r="18"/></g>
<g transform="translate(330,40) scale(.55)"><ellipse cx="0" cy="18" rx="62" ry="20"/><circle cx="-22" cy="6" r="22"/><circle cx="12" cy="-2" r="28"/><circle cx="40" cy="12" r="18"/></g></g></svg>

<div class="scene"><svg viewBox="0 0 1400 300" preserveAspectRatio="xMidYMax slice">
 <path d="M0 210 C160 150 300 170 430 195 S700 150 820 175 S1100 120 1400 170 L1400 300 L0 300Z" fill="#cde8c0"/>
 <path d="M0 240 C200 200 360 230 520 236 S820 200 980 222 S1250 205 1400 225 L1400 300 L0 300Z" fill="#a8d68f"/>
 <path d="M0 270 C260 250 520 268 760 262 S1180 248 1400 262 L1400 300 L0 300Z" fill="#8cc777"/>
 <g transform="translate(1110,92)" stroke="#7a8496" stroke-width="3" fill="none" stroke-linecap="round">
  <path d="M0 80 L18 0 L36 80 M6 52 L30 52 M10 34 L26 34 M14 16 L22 16"/>
  <circle cx="18" cy="-4" r="3.5" fill="#ef5b5b" stroke="none"/>
  <path d="M30 -16 a20 20 0 0 1 0 24 M38 -24 a32 32 0 0 1 0 40" stroke="#ef5b5b" stroke-width="2.4" opacity=".75"/>
  <path d="M6 -16 a20 20 0 0 0 0 24 M-2 -24 a32 32 0 0 0 0 40" stroke="#ef5b5b" stroke-width="2.4" opacity=".75"/></g>
 <g fill="#5fae5a"><g transform="translate(250,178)"><rect x="-3" y="10" width="6" height="22" fill="#9a7b5b"/><circle r="18"/><circle cx="-12" cy="8" r="12"/><circle cx="12" cy="8" r="12"/></g>
 <g transform="translate(286,190) scale(.7)"><rect x="-3" y="10" width="6" height="22" fill="#9a7b5b"/><circle r="18" fill="#7cc36e"/></g>
 <g transform="translate(940,200) scale(.9)"><rect x="-3" y="10" width="6" height="22" fill="#9a7b5b"/><circle r="18" fill="#f2b84b"/><circle cx="-11" cy="9" r="11" fill="#f2b84b"/></g>
 <g transform="translate(1320,188)"><rect x="-3" y="10" width="6" height="24" fill="#9a7b5b"/><circle r="20" fill="#f08a5d"/><circle cx="12" cy="8" r="12" fill="#f08a5d"/></g>
 <g transform="translate(660,206) scale(.8)"><rect x="-3" y="10" width="6" height="22" fill="#9a7b5b"/><circle r="18"/></g></g>
</svg></div>

<div class="app">
<aside class="card">
 <div class="logo"><i><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round"><path d="M12 13v8M9 21h6M8.5 9.5a5 5 0 0 0 0 7M15.5 9.5a5 5 0 0 1 0 7"/><circle cx="12" cy="13" r="1.6" fill="#fff"/></svg></i>Radio Detective</div>
 <nav class="nav" id="nav"></nav>
 <div class="side-foot">
  <button onclick="window.print()"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"><path d="M6 9V3h12v6M6 18H4v-7h16v7h-2M8 14h8v7H8z"/></svg>Print / save PDF</button>
  <div class="user"><i id="ini"></i><div><b id="uname"></b><span id="ucourse"></span></div></div>
 </div>
</aside>
<main>
 <div class="hello"><h1 id="hi"></h1><p id="hisub"></p>
  <svg width="120" height="70" viewBox="0 0 120 70" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" opacity=".85"><path d="M4 40 C14 10 24 10 34 40 S54 70 64 40 S84 10 94 40 S110 60 116 46"/><path d="M4 52 C14 36 24 36 34 52 S54 68 64 52 S84 36 94 52" opacity=".5"/></svg></div>
 <section class="page on" id="p-dash"></section>
 <section class="page" id="p-receiver"></section>
 <section class="page" id="p-data"></section>
 <section class="page" id="p-features"></section>
 <section class="page" id="p-training"></section>
 <section class="page" id="p-testing"></section>
 <section class="page" id="p-noise"></section>
 <section class="page" id="p-listen"></section>
 <footer>Made by run_all.py on {{GENERATED}} · whole recording sessions are always held out for testing · <span id="foot"></span></footer>
</main></div>
<div id="tip"></div>
<script>
const D=/*DATA*/;
const C={blue:'#4a8df6',blue2:'#a9cbfb',red:'#ef5b5b',red2:'#f9c9c9',green:'#36b37e',amber:'#f5a524',v1:'#c3cad8',line:'#e6ecf5',mute:'#8d97ad',ink:'#26324a'};
const $=id=>document.getElementById(id);
const pct=(v,d=1)=>v==null?'n/a':(100*v).toFixed(d)+'%';
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const tip=$('tip');
function hov(el,h){el.addEventListener('mousemove',e=>{tip.style.display='block';tip.innerHTML=h;tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+12)+'px'});el.addEventListener('mouseleave',()=>tip.style.display='none');el.style.cursor='pointer'}
function S(t,a,p){const e=document.createElementNS('http://www.w3.org/2000/svg',t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
let GID=0;
function svg(el,w,h){el.innerHTML='';const s=S('svg',{viewBox:`0 0 ${w} ${h}`,width:'100%',style:'display:block'},el),k=++GID;
 const d=S('defs',{},s);[['gb','#7fb0fa','#d6e7fe'],['gr','#f27b7b','#fbd3d3'],['gg','#d3d9e4','#eef1f6']].forEach(([id,a,b])=>{const g=S('linearGradient',{id:id+k,x1:0,y1:0,x2:0,y2:1},d);S('stop',{offset:0,'stop-color':a},g);S('stop',{offset:1,'stop-color':b},g)});
 s.grad=n=>`url(#${n}${k})`;return s}
const delta=(a,b)=>{if(a==null||b==null)return '';const d=100*(b-a);return `<span class="${d>=0?'up':'down'}">${d>=0?'+':''}${d.toFixed(1)} pp</span>`};

// session name with its station frequency: "B_S02 · 93.0 MHz"
const SL=s=>D.fq&&D.fq[s]?`${s} · ${D.fq[s]} MHz`:s, FQ=s=>D.fq&&D.fq[s]?D.fq[s]+' MHz':'', FN=s=>D.fq&&D.fq[s]?D.fq[s]:'';
// axis titles: o.xl under the chart, o.yl turned sideways on the left
function axt(s,o,l,t,W,H,h){const st='fill:#26324a;font-weight:700;font-size:12px';
 if(o.xl)S('text',{x:l+W/2,y:h-4,'text-anchor':'middle',style:st},s).textContent=o.xl;
 if(o.yl){const cy=t+H/2;S('text',{x:12,y:cy,'text-anchor':'middle',transform:`rotate(-90 12 ${cy})`,style:st},s).textContent=o.yl}}
// vertical bars (gradient), optional thin comparison bar and target line
function vbars(el,items,o={}){const sb=items.some(d=>d.sub)?13:0,xb=(o.xl?18:0)+sb,w=o.w||620,h=(o.h||240)+xb,l=40+(o.yl?18:0),b=34+xb,t=26,s=svg(el,w,h),W=w-l-8,H=h-t-b,lo=o.min??0,hi=o.max??1,y=v=>t+H-H*(v-lo)/(hi-lo);
 (o.ticks||[0,.25,.5,.75,1]).forEach(v=>{S('line',{x1:l,x2:w-8,y1:y(v),y2:y(v),stroke:C.line,'stroke-dasharray':'3 4'},s);S('text',{x:l-8,y:y(v)+4,'text-anchor':'end'},s).textContent=o.fmt?o.fmt(v):v});
 const n=items.length,slot=W/n,bw=Math.min(o.bw||34,slot*.5);
 items.forEach((d,i)=>{const cx=l+slot*(i+.5);
  if(d.v2!=null){S('rect',{x:cx-bw/2-9,y:y(d.v2),width:6,height:Math.max(0,y(lo)-y(d.v2)),rx:3,fill:C.v1},s)}
  const r=S('rect',{x:cx-bw/2,y:y(d.v),width:bw,height:Math.max(0,y(lo)-y(d.v)),rx:8,fill:s.grad(d.g||'gb')},s);
  if(o.labels!==false)S('text',{x:cx,y:y(d.v)-7,'text-anchor':'middle',style:'fill:#26324a;font-weight:700;font-size:12px'},s).textContent=o.fmt?o.fmt(d.v):d.v;
  S('text',{x:cx,y:h-12-xb,'text-anchor':'middle',style:'fill:#5b6782'},s).textContent=d.label;
  if(d.sub)S('text',{x:cx,y:h-12-xb+sb,'text-anchor':'middle',style:'fill:#8d97ad;font-size:10px'},s).textContent=d.sub;hov(r,d.tip||d.label)});
 axt(s,o,l,t,W,H,h);
 if(o.target!=null){S('line',{x1:l,x2:w-8,y1:y(o.target),y2:y(o.target),stroke:C.red,'stroke-dasharray':'6 5','stroke-width':1.5},s);
  S('text',{x:w-10,y:y(o.target)-6,'text-anchor':'end',style:'fill:#ef5b5b;font-weight:700;font-size:11px'},s).textContent=o.targetLabel||'target'}}

// line chart
function lines(el,labels,series,o={}){const xb=o.xl?18:0,w=o.w||620,h=(o.h||250)+xb,l=46+(o.yl?18:0),r=14,t=16,b=32+xb,s=svg(el,w,h),W=w-l-r,H=h-t-b,lo=o.min??0,hi=o.max??1,
 xs=i=>l+W*(labels.length==1?.5:i/(labels.length-1)),ys=v=>t+H-H*(v-lo)/(hi-lo);
 (o.ticks||[lo,(lo+hi)/2,hi]).forEach(v=>{S('line',{x1:l,x2:w-r,y1:ys(v),y2:ys(v),stroke:C.line,'stroke-dasharray':'3 4'},s);S('text',{x:l-8,y:ys(v)+4,'text-anchor':'end'},s).textContent=o.fmt?o.fmt(v):v});
 labels.forEach((lb,i)=>S('text',{x:xs(i),y:h-10-xb,'text-anchor':'middle',style:'fill:#5b6782'},s).textContent=lb);
 axt(s,o,l,t,W,H,h);
 if(o.target!=null)S('line',{x1:l,x2:w-r,y1:ys(o.target),y2:ys(o.target),stroke:C.red,'stroke-dasharray':'6 5','stroke-width':1.5},s);
 series.forEach(se=>{const pts=se.v.map((v,i)=>v==null?null:[xs(i),ys(v)]).filter(Boolean);
  if(se.area)S('path',{d:`M${pts[0][0]} ${t+H} `+pts.map(p=>`L${p[0]} ${p[1]}`).join(' ')+` L${pts[pts.length-1][0]} ${t+H}Z`,fill:se.c,opacity:.12},s);
  S('path',{d:'M'+pts.map(p=>p.join(' ')).join(' L'),stroke:se.c,'stroke-width':2.6,fill:'none','stroke-dasharray':se.dash||'','stroke-linejoin':'round'},s);
  se.v.forEach((v,i)=>{if(v==null)return;const c=S('circle',{cx:xs(i),cy:ys(v),r:5,fill:'#fff',stroke:se.c,'stroke-width':2.6},s);hov(c,`<b>${esc(se.name)}</b><br>${esc(labels[i])}: ${o.fmt?o.fmt(v):v}`)})});
 if(o.mark)S('circle',{cx:xs(o.mark.i),cy:ys(o.mark.v),r:10,fill:'none',stroke:o.mark.c,'stroke-width':2},s)}

// stacked speech/music columns
function stacks(el,rows,o={}){const xb=(o.xl?18:0)+13,w=Math.max(620,rows.length*60),h=250+xb,l=36+(o.yl?18:0),b=40+xb,t=12,s=svg(el,w,h),W=w-l-8,H=h-t-b,max=Math.max(...rows.map(r=>r.a+r.b)),step=max>100?50:20,top=Math.ceil(max/step)*step,sc=v=>H*v/top,slot=W/rows.length,bw=Math.min(30,slot*.5);
 for(let v=0;v<=top;v+=step){const y=t+H-sc(v);S('line',{x1:l,x2:w-8,y1:y,y2:y,stroke:C.line,'stroke-dasharray':'3 4'},s);S('text',{x:l-8,y:y+4,'text-anchor':'end'},s).textContent=v}
 rows.forEach((r,i)=>{const x=l+slot*(i+.5)-bw/2,op=r.used?1:.35,h1=sc(r.a),h2=sc(r.b);
  const g1=S('rect',{x,y:t+H-h1,width:bw,height:h1,rx:4,fill:C.blue,opacity:op},s),g2=S('rect',{x,y:t+H-h1-h2,width:bw,height:Math.max(0,h2-2),rx:4,fill:C.amber,opacity:op},s);
  [g1,g2].forEach(g=>hov(g,`<b>${r.label}</b>${r.used?'':' (excluded)'}<br>speech ${r.a} · music ${r.b}`));
  S('text',{x:x+bw/2,y:h-22-xb,'text-anchor':'middle',style:`fill:${r.used?'#5b6782':'#ef5b5b'};font-size:11px`},s).textContent=r.label;
  if(r.sub)S('text',{x:x+bw/2,y:h-22-xb+13,'text-anchor':'middle',style:'fill:#8d97ad;font-size:10px'},s).textContent=r.sub;
  if(!r.used)S('text',{x:x+bw/2,y:h-8-xb+13,'text-anchor':'middle',style:'fill:#ef5b5b;font-size:9.5px'},s).textContent='left out'});
 axt(s,o,l,t,W,H,h)}

// signed horizontal bars (feature weights)
function wbars(el,items,o={}){const xb=o.xl?22:0,w=560,rh=26,l=140,h=items.length*rh+10+xb,s=svg(el,w,h),m=Math.max(...items.map(d=>Math.abs(d[1]))),W=(w-l-14)/2,x0=l+W;
 S('line',{x1:x0,x2:x0,y1:0,y2:h,stroke:'#c9d3e3'},s);
 items.forEach((d,i)=>{const y=i*rh+5,len=W*Math.abs(d[1])/m;S('text',{x:l-10,y:y+12,'text-anchor':'end',style:'fill:#5b6782'},s).textContent=d[0];
  hov(S('rect',{x:d[1]>0?x0:x0-len,y,width:len,height:15,rx:7,fill:d[1]>0?C.blue:C.amber},s),`<b>${d[0]}</b><br>weight ${d[1]}`)});
 axt(s,o,l,0,w-l-14,h-xb,h)}

function conf(M,title){const mx=Math.max(...M.flat()),cell=(v,ok)=>`<div style="background:${ok?`rgba(74,141,246,${.15+.7*v/mx})`:`rgba(239,91,91,${.10+.5*v/mx})`};color:${ok&&v/mx>.5?'#fff':'#26324a'}">${v}</div>`;
 return `<div class="note">${title}</div><div class="conf"><div class="l" style="font-size:10px">truth ↓ · model →</div><div class="l">said music</div><div class="l">said speech</div>
 <div class="l">really music</div>${cell(M[0][0],1)}${cell(M[0][1],0)}<div class="l">really speech</div>${cell(M[1][0],0)}${cell(M[1][1],1)}</div>`}

const used=D.sessions.filter(s=>s.used),met=D.e3.f1>=D.target;

// ---------- sidebar + hello
const pages=[['dash','Dashboard','<rect x="3" y="3" width="7" height="9" rx="2"/><rect x="14" y="3" width="7" height="5" rx="2"/><rect x="14" y="12" width="7" height="9" rx="2"/><rect x="3" y="16" width="7" height="5" rx="2"/>'],
['receiver','FM Receiver','<path d="M12 13v8M9 21h6"/><circle cx="12" cy="11" r="1.5"/><path d="M8.5 7.5a5 5 0 0 0 0 7M15.5 7.5a5 5 0 0 1 0 7M5.6 4.6a9 9 0 0 0 0 12.8M18.4 4.6a9 9 0 0 1 0 12.8"/>'],
['data','Data & Capture','<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>'],
['features','Features','<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/>'],
['training','Training','<path d="M4 19V5M4 19h16M8 15l4-4 3 3 5-6"/>'],
['testing','Testing','<path d="M9 11l3 3 8-8"/><path d="M20 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/>'],
['noise','Noise Test','<path d="M3 12h3l2-6 3 12 3-9 2 5 2-2h3"/>'],
['listen','Listen','<path d="M11 5L6 9H3v6h3l5 4z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/>']];
$('nav').innerHTML='<div class="sub">Overview</div>'+pages.map(([id,n,ic],i)=>(i==1?'<div class="sub">Project</div>':'')+`<button data-p="${id}" class="${i?'':'on'}"><svg viewBox="0 0 24 24">${ic}</svg>${n}</button>`).join('');
$('nav').onclick=e=>{const b=e.target.closest('button');if(!b)return;document.querySelectorAll('.nav button').forEach(x=>x.classList.toggle('on',x===b));
 document.querySelectorAll('.page').forEach(p=>p.classList.toggle('on',p.id==='p-'+b.dataset.p));window.scrollTo(0,0)};
$('hi').textContent='Hello, '+D.greeting;
$('hisub').textContent=`Our radio detective is right ${pct(D.e3.acc)} of the time on recording sessions it has never heard.`;
$('ini').textContent=D.greeting.split(/[ &]+/).filter(Boolean).map(w=>w[0]).join('').slice(0,2).toUpperCase();
$('uname').textContent=D.greeting;$('ucourse').textContent=D.course;
$('foot').textContent=`run time ${D.runtime} s · embeddings: ${D.emb_source}`;

// ---------- calendar + to-do
function calendar(){const t=new Date(D.today+'T00:00:00'),y=t.getFullYear(),m=t.getMonth(),first=(new Date(y,m,1).getDay()+6)%7,days=new Date(y,m+1,0).getDate();
 let h=['Mo','Tu','We','Th','Fr','Sa','Su'].map(d=>`<b>${d}</b>`).join('')+'<span></span>'.repeat(first);
 for(let d=1;d<=days;d++){const key=`${y}-${String(m+1).padStart(2,'0')}-${String(d).padStart(2,'0')}`,ev=D.events[key];
  h+=`<span class="${key==D.today?'today':''} ${ev?'ev':''}" ${ev?`data-ev="${esc(ev)}"`:''}>${d}</span>`}
 return h}
const done=D.todo.filter(t=>t[1]).length;

// ---------- DASHBOARD
$('p-dash').innerHTML=`<div class="cols"><div>
<div class="row r3">
 <div class="card"><div class="k"><span class="ic" style="background:#e7f6ef;color:#36b37e">✓</span>Accuracy</div>
  <div class="big">${pct(D.e3.acc)}<small>/ 90% goal</small></div><div class="sub2">every session held out once</div>
  <div class="pbar"><i style="width:${100*D.e3.acc}%;background:${C.green}"></i><i style="left:90%;width:2px;background:${C.ink}"></i></div></div>
 <div class="card"><div class="k"><span class="ic" style="background:#fdeeee;color:#ef5b5b">●</span>Sessions used</div>
  <div class="big">${D.n_sessions_used}<small>of ${D.n_sessions_all}</small></div><div class="sub2">${D.excluded.length} had no clear station</div>
  <div class="dots">${D.sessions.map(s=>`<span class="${s.used?'u':'x'}" title="${SL(s.session)}">${s.session.replace('_S','')}</span>`).join('')}</div></div>
 <div class="card"><div class="k"><span class="ic" style="background:#eef4fe;color:#4a8df6">≈</span>Macro-F1</div>
  <div class="big">${D.e3.f1.toFixed(3)}<small>/ ${D.target.toFixed(2)} target</small></div><div class="sub2">${met?'target reached':'just '+(D.target-D.e3.f1).toFixed(3)+' short'}</div>
  <div class="pbar"><i style="width:${100*D.e3.f1}%;background:${C.blue}"></i><i style="left:${100*D.target}%;width:2px;background:${C.ink}"></i></div></div>
</div>
<div class="card" style="margin-bottom:20px"><div class="head"><h2>Accuracy per session</h2><span class="pill">each one held out</span></div>
 <div class="trio"><div><b class="up">+${(100*(D.e3.acc-D.e3.acc_v1)).toFixed(1)} pp</b><span>vs our first model</span></div><div><b>${D.e3.n}</b><span>clips tested</span></div><div><b>${pct(D.stationA.acc)}</b><span>on the 89.0 MHz sessions</span></div><div><b>${pct(D.e2.acc)}</b><span>every station held out</span></div></div>
 <div id="d-sess"></div><p class="note">Thin grey bar = version 1 (hand-made features). Red dashed line = 90 % goal.</p></div>
<div class="row r2">
 <div class="card"><div class="head"><h2>Version 1 vs 2</h2><small>accuracy</small></div>
  <table><thead><tr><th>Test</th><th class="n">v1</th><th class="n">v2</th><th class="n"></th></tr></thead><tbody>
  ${D.tests.map(t=>`<tr><td>${esc(t.name)}<div class="note">${esc(t.note)}</div></td><td class="n">${pct(t.v1)}</td><td class="n"><b>${pct(t.v2)}</b></td><td class="n">${delta(t.v1,t.v2)}</td></tr>`).join('')}</tbody></table></div>
 <div class="card"><div class="head"><h2>Noise test</h2><span class="pill red">hiss added</span></div><div id="d-noise"></div>
  <p class="note">Red = version 2, grey = version 1. Accuracy as the test clips get noisier.</p></div>
</div>
<div class="card"><div class="head"><h2>Notes</h2></div><ul class="notes">
 <li class="y"><b>Excluded ${D.excluded.join(', ')}:</b> ${esc(D.exclude_reason)}. With all of them put back: ${pct(D.inc.acc)}.${D.b4?` With the strict pilot rule we used until 22 Nov (${D.b4.sessions.join(', ')} left out): ${pct(D.b4.acc)}, macro-F1 ${D.b4.f1.toFixed(3)}.`:''}</li>
 <li class="g"><b>Receiver works on real stations:</b> 19 kHz pilot found in ${D.rx.sessions.filter(r=>r.pilot!=null&&r.pilot>=10).map(r=>SL(r.session)).join(', ')}.</li>
 <li class="b"><b>Hardest session:</b> ${SL(D.worst.session)} at ${pct(D.worst.acc)}. More recordings of that kind should help.</li>
 ${(()=>{const w=D.e2.per.reduce((a,b)=>a.acc<b.acc?a:b);return `<li class="y"><b>Hardest station held out:</b> ${w.freq} MHz at ${pct(w.acc)} (${w.sessions.join(', ')} left out together). When every session of a kind of audio is left out, the model has never heard it, so this is the honest worst case.</li>`})()}
 <li class="b"><b>Stations are frequencies:</b> the folder letters hide ${D.freqs.length} different frequencies (${D.freqs.map(f=>f+' MHz').join(', ')}), so tests are grouped by frequency.</li></ul></div>
</div>
<div><div class="card" style="position:sticky;top:22px">
 <div class="head"><h2>Project to-do</h2><span class="pill green">${done}/${D.todo.length} done</span></div>
 <div class="todo-date">${new Date(D.today+'T00:00:00').toLocaleDateString('en-GB',{weekday:'long',day:'numeric',month:'long',year:'numeric'})}</div>
 <div class="cal" id="cal">${calendar()}</div>
 <div class="note" id="calnote" style="min-height:18px">Circled days are milestones; hover one.</div>
 <ul class="todo">${D.todo.map(([t,d])=>`<li class="${d?'done':''}"><i>${d?'<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round"><path d="M5 12l5 5 9-10"/></svg>':''}</i><span>${esc(t)}</span></li>`).join('')}</ul>
</div></div></div>`;
document.querySelectorAll('#cal span[data-ev]').forEach(s=>s.addEventListener('mouseenter',()=>$('calnote').textContent=s.textContent+': '+s.dataset.ev));
vbars($('d-sess'),used.map(s=>({label:s.session,sub:FQ(s.session),v:s.acc_v2,v2:s.acc_v1,g:s.acc_v2>=.9?'gb':'gr',tip:`<b>${SL(s.session)}</b><br>version 2: ${pct(s.acc_v2)}<br>version 1: ${pct(s.acc_v1)}<br>${s.speech} speech · ${s.music} music`})),{target:.9,targetLabel:'90% goal',fmt:v=>Math.round(v*100)+'%',h:250,xl:'held-out session (thin grey bar = version 1)',yl:'accuracy'});
vbars($('d-noise'),D.noise.labels.map((l,i)=>({label:l,v:D.noise.v2[i],v2:D.noise.v1[i],g:'gr',tip:`<b>${l}</b><br>version 2: ${pct(D.noise.v2[i])}<br>version 1: ${pct(D.noise.v1[i])}`})),{min:.4,ticks:[.4,.6,.8,1],fmt:v=>Math.round(v*100)+'%',w:460,h:230,bw:22,xl:'hiss added to the audio (SNR)',yl:'accuracy'});

// ---------- RECEIVER
const RX=D.rx,rxP=RX.sessions.filter(r=>r.pilot!=null);
$('p-receiver').innerHTML=`<div class="row r2">
<div class="card"><div class="head"><h2>How our FM receiver works</h2><small>receiver/ADC_FM_Process_Label_Commented.py</small></div><ol class="steps">
 <li><b>Raw I/Q</b> from the HackRF: 8-bit samples at 2 MS/s, 15 s per recording.</li>
 <li><b>Shift</b> the station from +250 kHz down to 0 Hz by multiplying with e<sup>−j2πf<sub>off</sub>n/f<sub>s</sub></sup>.</li>
 <li><b>Channel filter</b>: 255-tap Kaiser FIR at 130 kHz, then keep every 4th sample (500 kS/s).</li>
 <li><b>Discriminator</b>: angle of x[n]·x*[n−1] gives the instantaneous frequency, which is the MPX signal.</li>
 <li><b>Mono audio</b>: 16 kHz low-pass for L+R, then 50 µs de-emphasis.</li>
 <li><b>Resample</b> to 48 kHz and cut into 3 s clips at 16 kHz for the model.</li></ol></div>
<div class="card"><div class="head"><h2>19 kHz pilot per session</h2><span class="pill">above 10 dB = verified</span></div><div id="rx-bars"></div>
 <p class="note">Median 19 kHz pilot of each session in Arshi's capture log. The pilot proves we received a real stereo station. None of the four B sessions (88.6 and 93.0 MHz) shows one (0 to 1 dB), so all four are left out.</p></div></div>
<div class="card" style="margin-bottom:20px"><div class="head"><h2>Receiver checks</h2></div>
 <table><thead><tr><th>Session</th><th class="n">Pilot</th>${RX.has_checks?'<th class="n">CNR est.</th><th class="n">99% BW</th><th class="n">Carson</th>':''}<th>Status</th></tr></thead><tbody>
 ${RX.sessions.map(r=>`<tr><td><b>${SL(r.session)}</b></td><td class="n">${r.pilot==null?'–':r.pilot.toFixed(1)+' dB'}</td>${RX.has_checks?`<td class="n">${r.cnr??'–'} dB</td><td class="n">${r.obw??'–'} kHz</td><td class="n">${r.carson??'–'} kHz</td>`:''}
 <td>${r.use=='used'?'<span class="pill green">used</span>':r.use=='excluded'?'<span class="pill red">excluded</span>':'<span class="pill amber">'+r.use+'</span>'}</td></tr>`).join('')}</tbody></table>
 <p class="note">Pilot = median over the session's recordings in Arshi's capture log. Her receiver_checks.csv also has CNR, bandwidth and Carson columns, but we don't use them: its "Carson" values (480 to 520 kHz) are about twice the theory, and its 99% bandwidth is about 239 kHz for nearly every recording, so it's measuring the filter, not the station. See "Station width vs Carson's rule" below.</p></div>
<div class="card"><div class="head"><h2>Receiver plots</h2><small>pick a session</small></div><div class="tabs" id="rx-tabs"></div><div class="plots" id="rx-plots"></div></div>`;
vbars($('rx-bars'),rxP.map(r=>({label:r.session.replace('_',' '),sub:FN(r.session),v:Math.max(r.pilot,0),g:r.pilot>=10?'gb':'gr',tip:`<b>${SL(r.session)}</b> (${r.use})<br>pilot ${r.pilot.toFixed(1)} dB<br>${esc(r.pilot_src)}`})),{min:0,max:30,ticks:[0,10,20,30],fmt:v=>Math.round(v)+' dB',target:10,targetLabel:'10 dB',w:520,h:240,bw:24,xl:'session (station frequency in MHz underneath)',yl:'19 kHz pilot'});
const wp=RX.sessions.filter(r=>Object.keys(r.plots).length);
function showRx(i){const r=wp[i];document.querySelectorAll('#rx-tabs button').forEach((b,j)=>b.classList.toggle('on',i==j));
 $('rx-plots').innerHTML=['RF','MPX','Audio'].filter(k=>r.plots[k]).map(k=>`<div><div class="note" style="margin:4px 0">${{RF:'RF spectrum (station at the red line)',MPX:'MPX after the discriminator (19 kHz pilot at the red line)',Audio:'recovered mono audio, first second'}[k]}</div><img src="${r.plots[k]}"></div>`).join('')}
$('rx-tabs').innerHTML=wp.map((r,i)=>`<button onclick="showRx(${i})">${SL(r.session)}</button>`).join('');
if(wp.length)showRx(Math.max(0,wp.findIndex(r=>r.session=='C_S02')));else $('rx-plots').innerHTML='<p class="note">No receiver plots found in data/plots.</p>';
{const A=(D.capture.per_session||[]).filter(r=>r.antenna);
if(A.length){$('p-receiver').insertAdjacentHTML('beforeend',`<div class="row r2" style="margin-top:20px">
<div class="card"><div class="head"><h2>Antenna position test</h2><small>89.0 MHz, A_P1 to A_P3</small></div><div id="rx-ant"></div>
 <p class="note">Arshi recorded the same station (89.0 MHz, same gains) with the antenna in three positions, ${A.map(r=>r.n).join(' / ')} recordings each. Bar = median pilot, hover for the range.</p></div>
<div class="card"><div class="head"><h2>What it shows</h2></div>
 <p>Moving the antenna from position 1 to position 3 raised the pilot from about <b>${A[0].med} dB</b> to <b>${A[A.length-1].med} dB</b>, that is ${(A[A.length-1].med-A[0].med).toFixed(1)} dB more signal with the same station and gains. Position 1 even had one recording under ${D.pilot_min} dB.</p>
 <p>${A.map(r=>`<b>${r.session.replace('A_','')}</b>: ${esc(D.antpos[r.session]||'not logged')}`).join(' &middot; ')}. Standing the antenna up is worth about ${(A[A.length-1].med-A[0].med).toFixed(0)} dB: it lines up with the polarisation of the station's transmitting antenna, which for FM broadcast is usually vertical or mixed. P1 was also lower down (on the floor), closer to the ground and to the laptop's electrical noise, so part of its loss may come from height rather than angle.</p>
 <p class="note">These recordings are music only and are not part of the labelled dataset, so they show reception quality, not model accuracy.</p></div></div>`);
vbars($('rx-ant'),A.map(r=>({label:r.session.replace('A_',''),sub:(D.antpos[r.session]||'').replace('horizontal, lying on the floor','horizontal').replace('tilted about 50 degrees','50\u00b0 tilt'),v:r.med,g:'gb',tip:`<b>${SL(r.session)}</b><br>${esc(D.antpos[r.session]||'')}<br>median ${r.med} dB<br>lowest ${r.lo}, highest ${r.hi}`})),{min:0,max:30,ticks:[0,10,20,30],fmt:v=>Math.round(v)+' dB',target:D.pilot_min,targetLabel:D.pilot_min+' dB',w:520,h:230,bw:40,xl:'antenna position (orientation underneath)',yl:'median 19 kHz pilot'})}}
if(D.bw){const B=D.bw,t=B.rows.filter(r=>r.trust);
$('p-receiver').insertAdjacentHTML('beforeend',`<div class="row r2" style="margin-top:20px">
<div class="card"><div class="head"><h2>Station width vs Carson's rule</h2><small>today's live captures</small></div>
 <p>Carson's rule says an FM station needs about <b>2 × (peak deviation + top audio frequency)</b>. With 75 kHz deviation: <b>180 kHz</b> for mono audio (up to 15 kHz), <b>256 kHz</b> for the full stereo MPX (up to 53 kHz).</p>
 <table><thead><tr><th>Capture</th><th class="n">CNR</th><th class="n">Pilot</th><th class="n">Width above the noise</th></tr></thead><tbody>
 ${B.rows.map(r=>`<tr><td>${esc(r.file.replace('live_','').replace('.bin',''))}${r.trust?'':' <span class="pill" style="background:#eceff4;color:#5b6782">low CNR</span>'}</td><td class="n">${r.cnr.toFixed(1)} dB</td><td class="n">${r.pilot.toFixed(1)} dB</td><td class="n"><b>${Math.round(r.width)} kHz</b></td></tr>`).join('')}</tbody></table>
 <p class="note"><b>What we can and can't say:</b> only the part of the station above the noise floor can be measured. ${t.length?`In our cleanest capture (CNR ${t[0].cnr.toFixed(0)} dB) that's about ${Math.round(t[0].width)} kHz.`:''} The outer sidebands that Carson's rule counts are weaker than the noise here, and neighbouring stations sit about 100 kHz away, so these captures can't confirm the full Carson width. A stronger capture is needed for that (Arshi's receiver_checks.csv can't settle it either: its Carson and bandwidth columns don't hold up).</p></div>
${B.img?`<div class="card"><div class="head"><h2>Spectrum of the cleanest capture</h2><small>blue = above the noise, dashed = Carson</small></div><img src="${B.img}" style="width:100%;border-radius:12px"></div>`:''}</div>`)}

{const G=D.gr;
if(!G)$('p-receiver').insertAdjacentHTML('beforeend',`<div class="card" style="margin-top:20px"><div class="head"><h2>Our receiver vs GNU Radio</h2><span class="pill">not run yet</span></div>
 <p>Runs the same HackRF recording through GNU Radio's own FM blocks and compares the audio, the MPX and the pilot with ours. On the Mac:</p>
 <p><code>~/radioconda/bin/python gnuradio/wbfm_reference.py outputs/live/live_106.2MHz_130215.bin outputs/live/live_89.0MHz_121537.bin</code><br><code>python3 compare_gnuradio.py</code><br><code>python3 run_all.py</code></p></div>`);
else{const R=G.results,v=G.gnuradio?G.gnuradio.gnuradio_version:'?';
$('p-receiver').insertAdjacentHTML('beforeend',`<div class="row r2" style="margin-top:20px">
<div class="card"><div class="head"><h2>Our receiver vs GNU Radio</h2><small>GNU Radio ${esc(v)}</small></div>
 <p>The same HackRF recording goes through our receiver and through GNU Radio's own blocks: <b>FM Demod</b> with 50 &micro;s de-emphasis (like ours, the standard in Pakistan) and the standard <b>WBFM Receive</b> block (fixed at 75 &micro;s, the US value). The audio is lined up in time and matched in level, then compared.</p>
 <table><thead><tr><th>Recording</th><th class="n">CNR</th><th class="n">vs FM Demod 50 &micro;s</th><th class="n">vs WBFM 75 &micro;s</th><th class="n">Pilot ours / GNU</th></tr></thead><tbody>
 ${R.map(r=>`<tr><td>${esc(r.file.replace('live_','').replace('.bin',''))}</td><td class="n">${r.cnr_db} dB</td><td class="n"><b>${r.fm50.corr.toFixed(4)}</b><div class="note">${r.fm50.diff_snr_db} dB</div></td><td class="n">${r.wbfm75.corr.toFixed(4)}<div class="note">${r.wbfm75.diff_snr_db} dB</div></td><td class="n">${r.mpx.pilot_ours} / ${r.mpx.pilot_gr} dB</td></tr>`).join('')}</tbody></table>
 <p class="note">Top number = correlation of the two audio signals (1 = identical). Under it, the difference SNR: our audio power over the power of what is left after subtracting GNU Radio's audio. Higher = closer.</p>
 ${R.some(r=>r.model)?`<p><b>Classifier:</b> ${R.map(r=>r.model?`${esc(r.file.replace('live_','').replace('.bin',''))}: same answer on ${r.model.agree_fm50}/${r.model.n} clips with FM Demod audio, ${r.model.agree_wbfm75}/${r.model.n} with WBFM audio`:'').filter(Boolean).join('; ')}.</p>`:''}
 <p><b>De-emphasis:</b> at 3 kHz, WBFM Receive's audio is ${Math.abs(R[0].deemph.at_3k_meas).toFixed(1)} dB quieter than ours; the 75 vs 50 &micro;s formula says ${Math.abs(R[0].deemph.at_3k_theory).toFixed(1)} dB. That is the only real design difference, and it is why WBFM Receive sounds slightly duller here.</p>
 <div class="note" style="margin-top:6px">Listen (${esc(R[0].file.replace('live_','').replace('.bin',''))}, 6 s):</div>
 <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px">${[['ours','ours'],['gr_fm50','GNU FM Demod 50 µs'],['gr_wbfm75','GNU WBFM 75 µs']].map(([k,l])=>R[0].wav[k]?`<div><div class="note">${l}</div><audio controls preload="none" src="${R[0].wav[k]}" style="width:100%"></audio></div>`:'').join('')}</div></div>
<div class="card"><div class="head"><h2>Side by side</h2><small>${esc(R[0].file)}</small></div>${R[0].img?`<img src="${R[0].img}" style="width:100%">`:''}
 <p class="note">Top left: 30 ms of audio from all three. Top right: audio spectra. Bottom left: the de-emphasis difference, measured against the formula. Bottom right: the MPX from our discriminator and GNU Radio's Quadrature Demod, with the 19 kHz pilot.</p></div></div>`);}}

// ---------- DATA
const cap=D.capture;
$('p-data').innerHTML=`<div class="row r4">
 <div class="card"><div class="k">Recordings</div><div class="big">${D.n_recordings}</div><div class="sub2">15 s each, ${D.n_stations} station frequencies</div></div>
 <div class="card"><div class="k">Labelled clips</div><div class="big">${D.n_clips_all+D.n_excl_label}</div><div class="sub2">${D.n_excl_label} mixed/unclear set aside</div></div>
 <div class="card"><div class="k">Pilot (used sessions)</div><div class="big">${cap.inv_pilot_med??cap.pilot_med??'n/a'}<small>dB</small></div><div class="sub2">median; ${cap.inv_under??'?'} of ${cap.inv_used??'?'} recordings under ${D.pilot_min} dB</div></div>
 <div class="card"><div class="k">ADC clipping</div><div class="big">${cap.inv_rail_max??cap.rail_max??'n/a'}<small>%</small></div><div class="sub2">worst recording used</div></div></div>
<div class="row r2">
 <div class="card"><div class="head"><h2>Sessions</h2></div><table><thead><tr><th>Session</th><th class="n">MHz</th><th class="n">Clips found</th><th class="n">Speech</th><th class="n">Music</th><th class="n">Unclear</th><th class="n">Hiss floor</th><th></th></tr></thead><tbody>
 ${D.sessions.map(s=>{const f=s.speech+s.music+s.excluded_clips;return `<tr><td><b>${s.session}</b></td><td class="n">${s.freq||'–'}</td><td class="n">${f}${s.expected?' / '+s.expected:''}${s.expected&&f<s.expected?' <span class="pill amber">'+(s.expected-f)+' missing</span>':''}</td><td class="n">${s.speech}</td><td class="n">${s.music}</td><td class="n">${s.excluded_clips}</td><td class="n">${s.noise==null?'–':s.noise+' dB'}</td><td>${s.used?'<span class="pill green">used</span>':'<span class="pill red">excluded</span>'}</td></tr>`}).join('')}
 </tbody></table><p class="note">Clips found / expected: each 15 s recording in Arshi's log should give five 3 s clips. Noise = spectral flatness of the audio (about 0.07 clean, about 0.56 pure hiss).</p></div>
 <div class="card"><div class="head"><h2>Clips per session</h2><small><span style="color:${C.blue}">●</span> speech <span style="color:${C.amber}">●</span> music</small></div><div id="dt-stack"></div></div></div>
<div class="row r2"><div class="card"><div class="head"><h2>Pilot strength per session</h2><small>Arshi's capture log</small></div><div id="dt-cap"></div>
 <p class="note">Bar = median 19 kHz pilot of the session's recordings (hover for lowest and highest). Under ${D.pilot_min} dB means no clear stereo station: that's our rule for leaving a session out. ${cap.inv_n?cap.inv_n+' recordings logged.':'No capture inventory found in data/.'}</p></div>
 <div class="card"><div class="head"><h2>Checks against Arshi's logs</h2><small>things to know</small></div><ul class="notes">
 ${D.sessions.filter(s=>s.logged_note&&s.speech+s.music>0&&((s.logged_note.startsWith('speech')&&s.music>s.speech)||(s.logged_note.startsWith('music')&&s.speech>s.music))).map(s=>`<li class="y"><b>${SL(s.session)}:</b> logged as "${esc(s.logged_note)}" while recording, but most clips were labelled the other way by listening (${s.speech} speech, ${s.music} music).</li>`).join('')}
 ${D.sessions.filter(s=>s.used&&s.no_pilot).map(s=>`<li class="y"><b>${SL(s.session)}:</b> ${s.no_pilot} recording(s) under ${D.pilot_min} dB pilot at capture time, ${s.pilot_med!=null&&s.pilot_med<D.pilot_min?`, ${D.sessions.some(o=>o.session!==s.session&&D.fq[o.session]&&D.fq[o.session]===D.fq[s.session]&&o.pilot_med!=null&&o.pilot_med>=D.pilot_min)?`a weak pilot on a stereo station (another session at ${FQ(s.session)} has one above ${D.pilot_min} dB).`:`with no pilot in any of them: a mono station (no 19 kHz pilot is sent).`} Kept because its audio is clean (hiss floor ${s.noise} dB; the left-out sessions are above ${D.hiss_max} dB).`:` kept because the session median is ${s.pilot_med} dB.`}</li>`).join('')}
 ${D.sessions.filter(s=>s.used&&s.clipped).map(s=>`<li class="b"><b>${SL(s.session)}:</b> ${s.clipped} recording(s) with mild ADC clipping (0.1 to 0.5% of samples).</li>`).join('')}
 ${D.sessions.filter(s=>s.expected&&s.speech+s.music+s.excluded_clips<s.expected).map(s=>`<li class="b"><b>${SL(s.session)}:</b> ${s.expected-(s.speech+s.music+s.excluded_clips)} of ${s.expected} clips missing from the labelled set.</li>`).join('')}
 </ul></div></div>
<div class="card" style="margin-bottom:20px"><div class="head"><h2>Recording metadata</h2><small>outputs/dataset_metadata.csv has one row per clip</small></div>
 <table><thead><tr><th>Session</th><th>Station</th><th class="n">Frequency</th><th class="n">Sample rate</th><th>Gains</th><th>Antenna</th><th>Recorded</th><th class="n">Speech</th><th class="n">Music</th><th class="n">Unclear</th></tr></thead><tbody>
 ${D.meta.map(m=>`<tr><td><b>${SL(m.session)}</b></td><td>${m.station}</td><td class="n">${m.freq?(+m.freq).toFixed(1)+' MHz':'<span class="note">log needed</span>'}</td><td class="n">2 MS/s</td><td>${m.gains?esc(m.gains):'<span class="note">log needed</span>'}</td><td>${m.antenna?esc(m.antenna):'<span class="note">not varied</span>'}</td><td>${m.start?esc(m.start.slice(0,16))+(m.end&&m.end!=m.start?' → '+esc(m.end.slice(11,16)):''):'<span class="note">log needed</span>'}</td><td class="n">${m.speech}</td><td class="n">${m.music}</td><td class="n">${m.unclear}</td></tr>`).join('')}
 </tbody></table><p class="note">Every recording: 15 s, 2 MS/s, HackRF centre = station − 250 kHz. Frequency, gains and times come from Arshi's capture inventory (data/capture_inventory.csv). The folder letter is not a station: B covers 88.6 and 93.0 MHz, and C covers 106.2 and 93.4 MHz. Antenna position was only varied in the A_P1–A_P3 test (FM Receiver page).</p></div>
<div class="card"><div class="head"><h2>What the clips look like</h2><small>spectrograms</small></div>
 <p>Speech comes in syllables with gaps. Music has steady horizontal lines, which are the notes. In the excluded sessions, hiss covers everything.</p><img src="${D.spec_examples}"></div>`;
stacks($('dt-stack'),D.sessions.map(s=>({label:s.session,sub:FN(s.session),a:s.speech,b:s.music,used:s.used})),{xl:'session, with station frequency (MHz) underneath; red = left out',yl:'number of 3 s clips'});
if(cap.per_session){const P=cap.per_session.filter(r=>!r.antenna);
 vbars($('dt-cap'),P.map(r=>({label:r.session.replace('_',' '),sub:FN(r.session),v:Math.max(r.med,0),g:r.med>=D.pilot_min?'gb':'gr',tip:`<b>${SL(r.session)}</b> ${r.used?'(used)':'(excluded)'}<br>median ${r.med} dB, lowest ${r.lo}, highest ${r.hi}<br>${r.n} recordings`})),{min:0,max:30,ticks:[0,10,20,30],fmt:v=>Math.round(v)+' dB',target:D.pilot_min,targetLabel:D.pilot_min+' dB',w:520,h:240,bw:26,xl:'session (station frequency in MHz underneath)',yl:'median 19 kHz pilot'})}
else $('dt-cap').innerHTML='<p class="note">No capture inventory found in data/.</p>';

// ---------- TRAINING
$('p-training').innerHTML=`<div class="row r2">
<div class="card"><div class="head"><h2>How the model learns</h2></div><ol class="steps">
 <li><b>VGGish</b>, a network Google trained on millions of YouTube sounds, turns each 3 s clip into 128 numbers. We don't retrain it; it acts as a very experienced ear.</li>
 <li><b>Noisy copies</b>: every training clip gets ${D.n_copies} extra copies with radio hiss (${D.snr_range[0]}–${D.snr_range[1]} dB SNR), so hiss stops being a clue.</li>
 <li><b>Logistic regression</b>, written from scratch in numpy, learns one weight per number and outputs P(speech).</li>
 <li><b>λ</b> (how simple the model is) is picked by hiding one training session at a time. The test set is never used to tune anything.</li></ol>
 <div class="trio"><div><b>${D.n_clips}</b><span>training clips</span></div><div><b>${D.n_train_rows.toLocaleString()}</b><span>rows with noisy copies</span></div><div><b>128</b><span>numbers per clip</span></div><div><b>${D.lam.chosen}</b><span>λ chosen</span></div></div></div>
<div class="card"><div class="head"><h2>Choosing λ</h2><small>circle = chosen</small></div><div id="tr-lam"></div>
 <p class="note">Blue = version 2, grey dashed = version 1. Score = macro-F1 on the hidden training session.</p></div></div>
<div class="row r2">
<div class="card"><div class="head"><h2>What version 1 leaned on</h2></div><div id="tr-w"></div>
 <p class="note">Blue pushes towards speech, orange towards music. VGGish numbers have no names, so there's no such chart for version 2.</p></div>
<div class="card"><div class="head"><h2>A noisy training copy</h2><small>${esc(D.aug.file)}</small></div><img src="${D.aug.img}">
 <p>Original <audio controls preload="none" src="${D.aug.a}"></audio><br>Noisy copy <audio controls preload="none" src="${D.aug.b}"></audio></p>
 <p class="note">FM noise rises with frequency after the discriminator (PSD ∝ f²); de-emphasis flattens the top. The copies use that shape.</p></div></div>`;
const li=D.lam.grid.indexOf(D.lam.chosen),allcv=D.lam.cv.concat(D.lam.cv_v1);
lines($('tr-lam'),D.lam.grid.map(String),[{name:'version 2',v:D.lam.cv,c:C.blue},{name:'version 1',v:D.lam.cv_v1,c:'#a7b0c2',dash:'5 4'}],{min:Math.floor(Math.min(...allcv)*10)/10,max:1,fmt:v=>v.toFixed(2),mark:{i:li,v:D.lam.cv[li],c:C.blue},w:520,h:240,xl:'λ (how strongly big weights are punished)',yl:'macro-F1 (held-out training sessions)'});
wbars($('tr-w'),D.weights,{xl:'weight: blue pushes towards speech, amber towards music'});

// ---------- TESTING
$('p-testing').innerHTML=`<div class="row r2">
<div class="card"><div class="head"><h2>Baseline first, then our model</h2><small>every session held out once</small></div>
 <table><thead><tr><th>Method</th><th class="n">Accuracy</th><th class="n">Macro-F1</th></tr></thead><tbody>
 <tr><td>Always guess the more common class<div class="note">no learning at all</div></td><td class="n">${pct(D.e3.maj_acc)}</td><td class="n">${D.e3.maj_f1.toFixed(3)}</td></tr>
 <tr><td>Baseline: 41 hand-made features + logistic regression</td><td class="n">${pct(D.e3.acc_v1)}</td><td class="n">${D.e3.f1_v1.toFixed(3)}</td></tr>
 <tr><td><b>Our model: VGGish + noisy copies + logistic regression</b></td><td class="n"><b>${pct(D.e3.acc)}</b></td><td class="n"><b>${D.e3.f1.toFixed(3)}</b></td></tr></tbody></table>
 <p class="note"><b>Data the model never saw:</b> in every test the whole session being scored is left out of training (and out of choosing λ). Noisy copies are added to training clips only.</p></div>
<div class="card"><div class="head"><h2>Results on recordings it never heard</h2></div>
 <p>We always hold out <b>whole sessions</b>, never random clips. Neighbouring clips share the same song or show, so mixing them would make the score look better than it is.</p>
 <table><thead><tr><th>Test</th><th class="n">v1</th><th class="n">v2</th><th class="n">v2 F1</th></tr></thead><tbody>
 ${D.tests.map(t=>`<tr><td><b>${esc(t.name)}</b><div class="note">${esc(t.note)}</div></td><td class="n">${pct(t.v1)}</td><td class="n"><b>${pct(t.v2)}</b></td><td class="n">${t.f1_v2==null?'n/a':t.f1_v2.toFixed(3)}</td></tr>`).join('')}
 ${D.b4?`<tr><td><b>Strict pilot rule (our setup 16 to 22 Nov)</b><div class="note">${D.b4.n} clips; every session without a pilot left out (${D.b4.sessions.join(", ")})</div></td><td class="n"></td><td class="n">${pct(D.b4.acc)}</td><td class="n">${D.b4.f1.toFixed(3)}</td></tr>`:''}
 <tr><td><b>All excluded sessions put back</b><div class="note">${D.inc.n} clips, for comparison</div></td><td class="n"></td><td class="n">${pct(D.inc.acc)}</td><td class="n">${D.inc.f1.toFixed(3)}</td></tr></tbody></table>
 <p class="note">Macro-F1 averages how well speech and music are each recognised. Our friend's original split (E1) has no test clips left: its test set was the four B sessions, which have no clear station.</p></div>
<div class="card"><div class="head"><h2>Confusion matrices</h2><small>every session held out</small></div>${conf(D.e3.C,'Version 2 (VGGish)')}${conf(D.e3.C_v1,'Version 1 (hand-made)')}
 <p class="note">Blue = right, red = wrong.</p></div></div>
<div class="card"><div class="head"><h2>Per session</h2><small>each one held out once</small></div><table><thead><tr><th>Session</th><th class="n">Clips</th><th class="n">Speech</th><th class="n">Music</th><th class="n">v1</th><th class="n">v2</th><th class="n">v2, all sessions</th></tr></thead><tbody>
 ${D.sessions.map(s=>`<tr><td><b>${SL(s.session)}</b> ${s.used?'':'<span class="pill red">excluded</span>'}</td><td class="n">${s.speech+s.music}</td><td class="n">${s.speech}</td><td class="n">${s.music}</td><td class="n">${s.used?pct(s.acc_v1):'–'}</td><td class="n"><b>${s.used?pct(s.acc_v2):'–'}</b></td><td class="n">${pct(s.acc_inc)}</td></tr>`).join('')}
 </tbody></table><p class="note">Last column = the run with every excluded session put back.</p></div><div id="uns-wrap"></div>`;
// ---------- UNSURE (bottom of the Testing page)
if(D.unsure){const U=D.unsure,N=U.nested,tw=N.per.find(r=>r.session=='C_S02'),
 tag=a=>`<span class="pill" style="${a=='UNSURE'?'background:#eceff4;color:#5b6782':''}">${a}</span>`,
 nf=U.unclear.filter(r=>r.fold=='UNSURE').length,nd=U.unclear.filter(r=>r.final=='UNSURE').length;
$('uns-wrap').innerHTML=`<div class="row r2" style="margin-top:20px">
<div class="card"><div class="head"><h2>New: an UNSURE answer</h2><small>every session held out once</small></div>
 <p>If P(speech) is close to 0.5, the model now says <b>UNSURE</b> instead of guessing. How close counts as unsure is picked on the <b>training sessions only</b>, inside every test, the same way λ is: the narrowest band that gets ${Math.round(100*U.target)}% right on the clips it answers while still answering at least ${Math.round(100*U.min_answered)}% of them.</p>
 <table><thead><tr><th></th><th class="n">Always answers</th><th class="n">With UNSURE</th></tr></thead><tbody>
 <tr><td>Clips answered</td><td class="n">100%</td><td class="n"><b>${pct(N.answered)}</b></td></tr>
 <tr><td>Accuracy on the clips answered</td><td class="n">${pct(N.acc_forced)}</td><td class="n"><b>${pct(N.acc_answered)}</b></td></tr>
 <tr><td>Wrong answers given</td><td class="n">${N.n-Math.round(N.acc_forced*N.n)}</td><td class="n"><b>${N.wrong_answered}</b></td></tr></tbody></table>
 <p class="note">${N.n_unsure} clips came out UNSURE; ${N.unsure_wrong} of them would have been wrong.${N.n_unsure==0?' With the new sessions the model already reaches the 95% target without a band, so the rule picks no band (0.5 ± 0).':''}</p>
 <table><thead><tr><th>Held-out session</th><th class="n">Band (P within)</th><th class="n">Answered</th><th class="n">Accuracy</th></tr></thead><tbody>
 ${N.per.map(r=>`<tr><td><b>${SL(r.session)}</b></td><td class="n">0.5 ± ${r.d.toFixed(2)}</td><td class="n">${r.answered}/${r.n}</td><td class="n">${pct(r.acc)}</td></tr>`).join('')}</tbody></table>
 ${tw&&tw.acc<0.9?`<p class="note"><b>Tilawat (C_S02):</b> the band picked without C_S02 was 0.5 ± ${tw.d.toFixed(2)}, so its mistakes were still answered as MUSIC. No training session had any recitation, so nothing warned the model. An UNSURE band can't fix a kind of audio the model has never heard; a second recitation session can.</p>`:''}</div>
<div class="card"><div class="head"><h2>Wider band, fewer answers</h2><small>all held-out clips</small></div><div id="uns-curve"></div>
 <p class="note">Each point is one band width. Blue = accuracy on the clips still answered, amber = share of clips answered. This curve is for explanation only: the band used in each test was picked without that test session.</p>
 <p><b>Demo model</b> (live_demo.py): UNSURE when P(speech) is between ${(0.5-U.final_d).toFixed(2)} and ${(0.5+U.final_d).toFixed(2)}.</p></div></div>
${U.unclear.length?`<div class="card"><div class="head"><h2>The ${U.unclear.length} clips we labelled "unclear"</h2><small>mixed or hard to call, never used for training</small></div>
 <p>A good UNSURE answer should catch these. The model that never heard the clip's session called <b>${nf} of ${U.unclear.length}</b> UNSURE; the demo model, with its wider band, called <b>${nd} of ${U.unclear.length}</b> UNSURE.</p>
 <table><thead><tr><th>Clip</th><th>Station</th><th class="n">Held-out model P</th><th>Answer</th><th class="n">Demo model P</th><th>Answer</th></tr></thead><tbody>
 ${U.unclear.map(r=>`<tr><td>${esc(r.file)}</td><td>${FQ(r.session)}</td><td class="n">${r.p_fold.toFixed(2)}</td><td>${tag(r.fold)}</td><td class="n">${r.p_final.toFixed(2)}</td><td>${tag(r.final)}</td></tr>`).join('')}</tbody></table>
 <p class="note">The demo model was trained on these clips' sessions (not on the clips themselves), so its column is a friendlier test than the first.</p></div>`:''}`;
lines($('uns-curve'),U.curve.map(r=>'±'+r.d.toFixed(2)),[{name:'accuracy on answered',v:U.curve.map(r=>r.acc),c:C.blue,area:true},{name:'share answered',v:U.curve.map(r=>r.answered),c:C.amber,dash:'5 4'}],{min:.4,max:1,ticks:[.4,.6,.8,1],fmt:v=>Math.round(v*100)+'%',w:560,h:260,xl:'UNSURE band: P(speech) within 0.5 ± this',yl:'share of clips'});}

if(D.fs){const F=D.fs,T=F.abc.table,g=(f,m)=>T.find(r=>r.features.startsWith(f)&&r.model==m),base=g('A','majority baseline'),
 A2=F.all.table,fr=(f,m)=>A2.find(r=>r.features.startsWith(f)&&r.model==m);
$('p-testing').insertAdjacentHTML('beforeend',`<div class="row r2" style="margin-top:20px">
<div class="card"><div class="head"><h2>Proposal check: feature sets A, B and C</h2><small>89.0 MHz, one session held out</small></div>
 <p><b>A</b> = audio features (41), <b>B</b> = the MPX stereo ratio &rho; (energy of the L&minus;R band 23&ndash;53 kHz over L+R 0&ndash;15 kHz, from Arshi's receiver log), <b>C</b> = both. &rho; is only logged for ${F.rho_sessions.join(' and ')}, so this is the proposal's Station A test: ${F.abc.n} clips (${F.abc.speech} speech, ${F.abc.music} music), trained on one session and tested on the other.</p>
 <div id="fs-bars"></div>
 <table><thead><tr><th>Features</th><th class="n">Logistic regr.</th><th class="n">Random Forest</th></tr></thead><tbody>
 ${['A','B','C'].map(f=>`<tr><td>${esc(g(f,'Random Forest').features)}</td><td class="n">${g(f,'logistic regression').f1.toFixed(3)}</td><td class="n"><b>${g(f,'Random Forest').f1.toFixed(3)}</b></td></tr>`).join('')}
 <tr><td>Always guess music (baseline)</td><td class="n" colspan="2">${base.f1.toFixed(3)}</td></tr></tbody></table>
 <p class="note">Numbers are macro-F1 (accuracy is misleading here: 88% of these clips are music).</p>
 <p><b>Result: the stereo ratio doesn't help.</b> On its own (B) it is below the always-music baseline, and adding it to the audio features (C) doesn't beat A. In the forest's permutation importance &rho; ranks ${F.rho_rank} of 42. &rho; moves more between the two sessions (median ${F.rho.A_S01.MUSIC.median} vs ${F.rho.A_S02.MUSIC.median} dB for music) than between speech and music in the same session (A_S02: ${F.rho.A_S02.SPEECH.median} vs ${F.rho.A_S02.MUSIC.median} dB), so it tracks the reception and the station's stereo mixing, not the content. The proposal expected this could happen and said we'd report it. Two of our stations (93.0 and 105.0 MHz) are mono, where &rho; can't exist at all.</p></div>
<div class="card"><div class="head"><h2>Random Forest (the proposal's model) vs logistic regression</h2><small>all ${F.all.n} clips, every session held out</small></div>
 <table><thead><tr><th>Features</th><th class="n">Logistic regr.</th><th class="n">Random Forest</th></tr></thead><tbody>
 <tr><td>Hand-made audio (41)</td><td class="n">${pct(fr('hand','logistic regression').acc)}</td><td class="n">${pct(fr('hand','Random Forest').acc)}</td></tr>
 <tr><td>VGGish (128)</td><td class="n">${pct(fr('VGG','logistic regression').acc)}</td><td class="n"><b>${pct(fr('VGG','Random Forest').acc)}</b></td></tr></tbody></table>
 <p class="note">Accuracy; macro-F1: forest on VGGish ${fr('VGG','Random Forest').f1.toFixed(3)}, logistic regression ${fr('VGG','logistic regression').f1.toFixed(3)}. Both use the same held-out sessions. The bigger jump is from the features (hand-made to VGGish), not from the model.</p>
 <div id="fs-imp"></div><p class="note">Permutation importance: how much balanced accuracy drops on the held-out session when one feature is shuffled (forest on set C). Red = &rho;.</p></div></div>`);
vbars($('fs-bars'),['A','B','C'].map(f=>({label:f=='A'?'A: audio':f=='B'?'B: MPX ρ':'C: both',v:g(f,'Random Forest').f1,v2:g(f,'logistic regression').f1,g:g(f,'Random Forest').f1>=base.f1?'gb':'gr',tip:`<b>${esc(g(f,'Random Forest').features)}</b><br>Random Forest ${g(f,'Random Forest').f1.toFixed(3)}<br>logistic regression ${g(f,'logistic regression').f1.toFixed(3)}`})),{min:0,max:1,ticks:[0,.25,.5,.75,1],fmt:v=>v.toFixed(2),target:base.f1,targetLabel:'baseline',w:460,h:220,bw:40,xl:'feature set (thin grey bar = logistic regression)',yl:'macro-F1 (Random Forest)'});
const IM=F.importance.slice(0,8),mx=Math.max(...IM.map(r=>r[1]),F.rho_importance,0.001);
vbars($('fs-imp'),IM.concat(IM.some(r=>r[0].startsWith('rho'))?[]:[['rho',F.rho_importance]]).map(r=>({label:r[0].startsWith('rho')?'ρ':r[0].replace('_mean','').replace('_std',' sd'),v:Math.max(r[1],0),g:r[0].startsWith('rho')?'gr':'gb',tip:`<b>${esc(r[0])}</b><br>${r[1].toFixed(3)}`})),{min:0,max:mx*1.1,ticks:[0,mx/2,mx].map(v=>+v.toFixed(3)),fmt:v=>v.toFixed(3),w:560,h:220,bw:24,xl:'feature (sd = spread over the clip); red = ρ, rank '+F.rho_rank+' of 42',yl:'importance'});}

// ---------- NOISE
$('p-noise').innerHTML=`<div class="row r2">
<div class="card"><div class="head"><h2>Accuracy as hiss is added</h2><span class="pill red">red dashed = 90%</span></div><div id="nz"></div>
 <p class="note">Blue = version 2 (VGGish + noisy training copies), grey = version 1.</p></div>
<div class="card"><div class="head"><h2>What this test does</h2></div>
 <p>Each test clip gets FM-shaped hiss at a set signal-to-noise ratio. It's then judged by the model that never trained on its session. Lower SNR means worse reception.</p>
 <table><thead><tr><th>SNR</th><th class="n">v1</th><th class="n">v2</th></tr></thead><tbody>${D.noise.labels.map((l,i)=>`<tr><td>${l}</td><td class="n">${pct(D.noise.v1[i])}</td><td class="n"><b>${pct(D.noise.v2[i])}</b></td></tr>`).join('')}</tbody></table>
 <p class="note">This is an audio stand-in for the CNR experiment. The full version adds noise to the raw I/Q before demodulation.</p></div></div>
<div class="card"><div class="head"><h2>Hear it</h2><small>the same clip at each noise level</small></div><div style="display:flex;gap:20px;flex-wrap:wrap">
 ${D.noise_demo.map(a=>`<div><div class="note" style="margin-bottom:4px">${a.label}</div><audio controls preload="none" src="${a.src}"></audio></div>`).join('')}</div></div><div id="cnr-wrap"></div>`;
if(!D.cnr)$('cnr-wrap').insertAdjacentHTML('beforebegin',`<div class="card" style="margin-top:20px"><div class="head"><h2>Next: noise added to the raw I/Q (CNR sweep)</h2><span class="pill">not run yet</span></div>
 <p>The test above adds hiss to the finished audio. The real version adds noise to the radio signal before our receiver. Run it on a recording, then run run_all.py again and the results appear here:</p>
 <p><code>python3 cnr_sweep.py outputs/live/&lt;your file&gt;.bin --labels MUSIC</code></p></div>`);
if(D.cnr||D.rxcheck){const K=D.cnr,sw=K?K.rows.filter(r=>r.target!='as recorded'):[],rec=K?K.rows.find(r=>r.target=='as recorded'):null,
 val=r=>r.acc??r.same,keep=th=>{let x=null;for(const r of sw){if(val(r)>=th)x=r;else break}return x},l90=keep(.9),l85=keep(.85),
 rx=D.rxcheck,thr=rx?rx.filter(r=>r[0]>=12):[],gain=thr.length?thr.reduce((a,r)=>a+r[1]-r[0],0)/thr.length:null;
$('cnr-wrap').innerHTML=`<div class="row r2" style="margin-top:20px">
${K?`<div class="card"><div class="head"><h2>The real version: noise added to the raw I/Q</h2><small>cnr_sweep.py</small></div>
 <p>Here the noise goes into the radio signal <b>before</b> our receiver (CNR = carrier-to-noise ratio in a 200 kHz channel), so it also shows how the FM demodulator copes.
 ${K.n_files} recording(s), ${rec?rec.n:''} clips${rec?`, recorded at a median CNR of ${rec.cnr.toFixed(1)} dB`:''}.</p><div id="cnr-acc"></div>
 <table><thead><tr><th>CNR</th><th class="n">Clips</th><th class="n">Pilot</th><th class="n">Accuracy</th><th class="n">Same answer as clean</th></tr></thead><tbody>
 ${K.rows.map(r=>`<tr><td>${r.target=='as recorded'?'<b>as recorded</b> (median '+r.cnr.toFixed(1)+' dB)':r.cnr.toFixed(1)+' dB'}</td><td class="n">${r.n}</td><td class="n">${r.pilot.toFixed(1)} dB</td><td class="n">${r.acc==null?'n/a':pct(r.acc,0)}</td><td class="n">${pct(r.same,0)}</td></tr>`).join('')}</tbody></table>
 ${K.clean&&(!K.clean.SPEECH||!K.clean.MUSIC)?`<p class="note"><b>Limit:</b> every clip came out as ${K.clean.SPEECH?'SPEECH':'MUSIC'} before noise was added, so this only shows whether ${K.clean.SPEECH?'speech':'music'} stays ${K.clean.SPEECH?'speech':'music'}. A recording can only be made noisier, so each one starts at its own CNR, and fewer clips are left at the high-CNR rows.</p>`:''}
 <p class="note">${l90?`At least 90% down to a CNR of <b>${l90.cnr.toFixed(0)} dB</b>${l85&&l85!==l90?`, and at least 85% down to <b>${l85.cnr.toFixed(0)} dB</b>`:''}. `:''}Recordings: ${K.files.map(esc).join(', ')}. "Same answer as clean" works without labels: does the answer change when noise is added?</p></div>`:''}
${rx?`<div class="card"><div class="head"><h2>FM threshold of our receiver</h2><small>known 1 kHz test tone</small></div><div id="rx-thr"></div>
 <p class="note">Above about 12 dB CNR the audio SNR follows the CNR 1 dB for 1 dB, ${gain==null?'':gain.toFixed(0)+' dB higher'} (the FM improvement, with de-emphasis). Below about 10 dB it drops fast: that's the FM threshold from the theory.</p></div>`:''}</div>`;
if(K)lines($('cnr-acc'),sw.map(r=>r.cnr.toFixed(0)+' dB'),[...(sw.some(r=>r.acc!=null)?[{name:'accuracy',v:sw.map(r=>r.acc),c:C.blue,area:true}]:[]),{name:'same answer as clean',v:sw.map(r=>r.same),c:C.amber,dash:'5 4'}],{min:0,max:1,ticks:[0,.5,.9,1],fmt:v=>Math.round(v*100)+'%',target:.9,w:560,h:230,xl:'CNR: carrier-to-noise ratio (lower = worse reception)',yl:'share of clips'});
if(rx)lines($('rx-thr'),rx.map(r=>r[0].toFixed(0)+' dB'),[{name:'audio SNR',v:rx.map(r=>r[1]),c:C.blue,area:true},{name:'1 dB for 1 dB',v:rx.map(r=>r[0]+gain),c:'#a7b0c2',dash:'5 4'}],{min:0,max:70,ticks:[0,20,40,60],fmt:v=>Math.round(v)+' dB',w:560,h:250,xl:'CNR: carrier-to-noise ratio of the radio signal',yl:'audio SNR after our receiver'});}
lines($('nz'),D.noise.labels,[{name:'version 2',v:D.noise.v2,c:C.blue,area:true},{name:'version 1',v:D.noise.v1,c:'#a7b0c2',dash:'5 4'}],{min:.4,max:1,ticks:[.4,.6,.8,1],fmt:v=>Math.round(v*100)+'%',target:.9,w:560,h:260,xl:'hiss added to the audio (SNR, lower = noisier)',yl:'accuracy'});

if(D.rb){const Q=D.rb,sw=Q.rows.filter(r=>r.target!='clean'),cl=Q.rows.find(r=>r.target=='clean'),
 keep=(k,th)=>{let x=null;for(const r of sw){if(r[k]>=th)x=r;else break}return x},a90=keep('acc',.9),s90=keep('sp',.9),m90=keep('mu',.9),
 lv=['clean','10dB','0dB','-3dB','-6dB'],last=sw[sw.length-1],spMin=Math.min(...sw.map(r=>r.sp)),spMax=Math.max(...sw.map(r=>r.sp)),
 pil10=sw.find(r=>r.pilot<10),mb=sw.find(r=>r.mu<.9);
$('p-noise').insertAdjacentHTML('beforeend',`<div class="row r2" style="margin-top:20px">
<div class="card"><div class="head"><h2>CNR sweep on our labelled clips</h2><small>cnr_rebroadcast.py</small></div>
 <p>Our clips are audio, so each one is <b>broadcast again in software</b> (pre-emphasis, 19 kHz pilot, 75 kHz deviation, 2 MS/s 8-bit I/Q like the HackRF). Noise is added to that radio signal at a set CNR, then <b>our receiver</b> turns it back into audio and the model that never trained on the clip's session labels it. ${Q.n} clips (${Q.speech} speech, ${Q.music} music) from ${Q.sessions.length} sessions, ${Q.seeds} noise seeds per level.</p>
 <div id="rb-acc"></div>
 <table><thead><tr><th>CNR</th><th class="n">All</th><th class="n">Speech</th><th class="n">Music</th><th class="n">Macro-F1</th><th class="n">Pilot</th></tr></thead><tbody>
 ${Q.rows.map(r=>`<tr><td>${r.target=='clean'?'<b>no noise</b> ('+r.cnr.toFixed(0)+' dB)':r.cnr.toFixed(1)+' dB'}</td><td class="n"><b>${pct(r.acc,1)}</b>${r.target=='clean'?'':` <span class="note">(${pct(r.lo,0)}&ndash;${pct(r.hi,0)})</span>`}</td><td class="n">${pct(r.sp,1)}</td><td class="n">${pct(r.mu,1)}</td><td class="n">${r.f1.toFixed(3)}</td><td class="n">${r.pilot.toFixed(1)} dB</td></tr>`).join('')}</tbody></table>
 <p class="note">Brackets = lowest and highest of the ${Q.seeds} noise seeds. Loop-back check: with no noise, ${pct(Q.loop,0)} of clips get the same answer as their original audio, so the transmitter itself doesn't change the answers. These clips are ${pct(cl.acc,0)} right before any noise because the sample leans on the hardest sessions (25 clips from A_S02).</p></div>
<div class="card"><div class="head"><h2>What it shows</h2></div><ul class="notes">
 <li class="g"><b>At least 90% right down to a CNR of about ${a90?a90.cnr.toFixed(0):'&ndash;'} dB</b>, about 10 dB below the FM threshold. Version 2 was trained with noisy copies, so it copes with audio that is already clicking and hissing.</li>
 <li class="b"><b>FM breaks first, the model later:</b> our receiver's FM threshold is about 10 dB (card above). Measured on one clip, clicks start at 10 dB CNR and the audio SNR falls from 54 dB (20 dB CNR) to about 3 dB (0 dB CNR).</li>
 <li class="y"><b>Then music fails, not speech:</b> ${mb?`music drops to ${pct(mb.mu,0)} at ${mb.cnr.toFixed(0)} dB and ${pct(last.mu,0)} at ${last.cnr.toFixed(0)} dB,`:''} while speech stays at ${pct(spMin,0)}&ndash;${pct(spMax,0)} at every level. Deep below the threshold the model calls everything speech: heavy clicks and hiss have no steady notes or beat, so they look more like speech than music to it.</li>
 <li class="b"><b>Pilot:</b> it only drops under our 10 dB "clear station" check at ${pil10?pil10.cnr.toFixed(1)+' dB':'&ndash;'} CNR, well after the audio starts clicking. A pilot above 10 dB doesn't promise clean audio, which is one reason the dataset rule uses the audio hiss floor.</li>
 ${D.cnr?`<li class="b"><b>Same as the real recordings:</b> on actual HackRF captures (card above, music only) the answers also start changing around 0&ndash;2 dB CNR.</li>`:''}
 <li class="y"><b>Limits:</b> the noise is real radio noise, but the signal is our clips re-broadcast in mono, not the original stations. The real-capture sweep above uses actual HackRF recordings (music only).</li></ul>
 <div class="note" style="margin-top:8px">Listen (seed 0):</div>
 <div style="display:grid;grid-template-columns:repeat(2,1fr);gap:8px">${['speech','music'].map(c=>lv.map(l=>{const e=Q.examples.find(x=>x.label==c&&x.level==l);return e?`<div><div class="note">${c}, ${l=='clean'?'no noise':l.replace('dB',' dB')}</div><audio controls preload="none" src="${e.src}" style="width:100%"></audio></div>`:''}).join('')).join('')}</div></div></div>`);
lines($('rb-acc'),sw.map(r=>r.cnr.toFixed(0)+' dB'),[{name:'all clips',v:sw.map(r=>r.acc),c:'#26324a',area:true},{name:'speech clips',v:sw.map(r=>r.sp),c:C.blue},{name:'music clips',v:sw.map(r=>r.mu),c:C.amber,dash:'5 4'}],{min:0,max:1,ticks:[0,.5,.9,1],fmt:v=>Math.round(v*100)+'%',target:.9,w:560,h:240,xl:'CNR of the radio signal (lower = worse reception)',yl:'accuracy'});}

// ---------- FEATURES
function strip(el,f,o={}){const xb=o.xl?18:0,w=520,h=170+xb,l=70,r=14,t=10,b=30+xb,s=svg(el,w,h),all=f.speech.concat(f.music),lo=Math.min(...all),hi=Math.max(...all),pad=(hi-lo)*.05,
 xs=v=>l+(w-l-r)*(v-lo+pad)/(hi-lo+2*pad),rows=[['speech',f.speech,C.blue,45],['music',f.music,C.amber,105]];
 rows.forEach(([n,vals,c,yc])=>{S('text',{x:l-10,y:yc+4,'text-anchor':'end',style:'fill:#5b6782'},s).textContent=n;
  vals.forEach((v,i)=>S('circle',{cx:xs(v),cy:yc+((i*37)%29-14),r:2.6,fill:c,opacity:.45},s));
  const med=n=='speech'?f.sm:f.mm;S('line',{x1:xs(med),x2:xs(med),y1:yc-22,y2:yc+22,stroke:'#26324a','stroke-width':2.5},s);
  hov(S('rect',{x:xs(med)-6,y:yc-22,width:12,height:44,fill:'transparent'},s),`<b>${n}</b> median: ${med}`)});
 [lo,(lo+hi)/2,hi].forEach(v=>S('text',{x:xs(v),y:h-8-xb,'text-anchor':'middle'},s).textContent=Math.abs(v)>=100?Math.round(v):v.toFixed(3));
 axt(s,o,l,t,w-l-r,h-t-b,h)}
function scatter(el,P){const w=560,h=380,l=34,r=10,t=10,b=30,s=svg(el,w,h),xmin=Math.min(...P.x),xmax=Math.max(...P.x),ymin=Math.min(...P.y),ymax=Math.max(...P.y),
 X=v=>l+(w-l-r)*(v-xmin)/(xmax-xmin),Y=v=>t+(h-t-b)*(1-(v-ymin)/(ymax-ymin));
 axt(s,{xl:'PCA direction 1 (of VGGish\'s 128 numbers)',yl:'PCA direction 2'},l,t,w-l-r,h-t-b,h);
 P.x.forEach((x,i)=>hov(S('circle',{cx:X(x),cy:Y(P.y[i]),r:3.4,fill:P.lab[i]?C.blue:C.amber,opacity:.6},s),`${P.lab[i]?'speech':'music'} · ${P.ses[i]}`))}
$('p-features').innerHTML=`<div class="card" style="margin-bottom:20px"><div class="head"><h2>What our features measure</h2><span class="pill">${D.n_clips} clips, noisy sessions left out</span></div>
 <p>Each dot is one 3 s clip; the dark line is the middle value (median). Where the blue (speech) and orange (music) clouds sit apart, that feature helps tell them apart. These are 4 of the 41 hand-made features of our baseline model.</p></div>
<div class="row r2">${D.feats.map((f,i)=>`<div class="card"><div class="head"><h2>${esc(f.label)}</h2></div><div id="ft${i}"></div>
 <p><b>Measures:</b> ${esc(f.what)}<br><b>Why:</b> ${esc(f.why)}</p><p class="note">median: speech ${(+f.sm).toPrecision(3)}, music ${(+f.mm).toPrecision(3)}</p></div>`).join('')}</div>
<div class="row r2"><div class="card"><div class="head"><h2>VGGish's 128 numbers, squeezed to 2-D</h2><small>blue = speech, orange = music</small></div><div id="ft-pca"></div>
 <p class="note">We squeeze the 128 numbers per clip onto the two directions that vary most (PCA, ${Math.round(100*(D.pca.var[0]+D.pca.var[1]))}% of the variation). Speech and music fall into separate clouds, which is why a simple classifier on top works well.</p></div>
<div class="card"><div class="head"><h2>Why two kinds of features?</h2></div><ol class="steps">
 <li><b>Hand-made features</b> (baseline): easy to explain, but they also pick up each station's sound and the hiss, so they did not carry over to new sessions (${pct(D.e3.acc_v1)}).</li>
 <li><b>VGGish features</b> (our model): learned from millions of sounds, so they describe what the sound is (voice vs instruments) rather than which station it came from (${pct(D.e3.acc)}).</li>
 <li>Both are computed on the same 3 s, 16 kHz clips from our receiver.</li></ol></div></div>`;
D.feats.forEach((f,i)=>strip($('ft'+i),f,{xl:f.label+' (one dot per clip)'}));
scatter($('ft-pca'),D.pca);

// ---------- LISTEN
$('p-listen').innerHTML=`<div class="card"><div class="head"><h2>Play clips and see what the model said</h2></div>
<p>Each prediction comes from a model that never trained on that clip's session. The number is how sure it is that the clip is speech.</p>
<table><thead><tr><th></th><th>Clip</th><th>Station</th><th>True</th><th>Model said</th><th class="n">P(speech)</th><th>Play</th></tr></thead><tbody>
${D.listen.map(r=>`<tr><td>${r.group=='Correct'?'<span class="pill green">right</span>':r.group=='Mistake'?'<span class="pill red">wrong</span>':'<span class="pill amber">excluded</span>'}</td>
<td>${esc(r.file)}</td><td>${FQ(r.session)}</td><td>${r.true.toLowerCase()}</td><td><b>${r.pred.toLowerCase()}</b></td><td class="n">${r.p==null?'–':r.p.toFixed(2)}</td><td><audio controls preload="none" src="${r.src}"></audio></td></tr>`).join('')}
</tbody></table><p class="note">All predictions are in outputs/predictions_vggish_E3.csv.</p></div>`;
</script></body></html>"""
