"""Finds the labelled clips and reads them."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from . import wavio as sf

from . import config


@dataclass
class Clip:
    path: Path
    file: str       # A_A_S01_006_c03.wav
    label: str      # SPEECH / MUSIC / EXCLUDED
    split: str      # TRAIN / TEST (how our friend split it)
    station: str    # A
    session: str    # A_S01
    recording: str  # A_S01_006
    freq: str = ""  # station frequency in MHz, e.g. "89.0" (the real station; the letter is just a folder name)


def find_data_root(start=None):
    """The folder that directly contains SPEECH and MUSIC (handles an extra unzip level)."""
    start = Path(start or config.DATA_DIR)
    for p in [start] + sorted(start.rglob("*")):
        if p.is_dir() and (p / "SPEECH").is_dir() and (p / "MUSIC").is_dir():
            return p
    raise FileNotFoundError(
        f"Couldn't find SPEECH/ and MUSIC/ folders under {start}. "
        "Unzip ML_training___testing_data.zip into the data/ folder.")


def list_clips(include_excluded=False, apply_session_exclusions=True):
    root = find_data_root()
    clips = []
    for f in sorted(root.glob("*/*/*.wav")):
        label, split = f.parent.parent.name, f.parent.name
        if label == "EXCLUDED" and not include_excluded:
            continue
        st, _, ses, fid, _clip = f.stem.split("_")
        clips.append(Clip(f, f.name, label, split, st, f"{st}_{ses}", f"{st}_{ses}_{fid}",
                          session_freq().get(f"{st}_{ses}", "")))
    if apply_session_exclusions and config.EXCLUDE_SESSIONS:
        clips = [c for c in clips if c.session not in config.EXCLUDE_SESSIONS]
    return clips


_INV = None


def inventory():
    """Arshi's capture inventory: one row per raw recording (frequency, gains, time, capture-time
    pilot check). Any csv in data/ with capture_check + station_MHz columns."""
    global _INV
    if _INV is None:
        import csv, os
        _INV = []
        for r, _, fs in os.walk(config.DATA_DIR, followlinks=True):
            for n in sorted(fs):
                if n.lower().endswith(".csv"):
                    with open(Path(r) / n, newline="", encoding="utf-8-sig") as fh:
                        rd = csv.DictReader(fh)
                        if {"capture_check", "station_MHz", "session"} <= set(rd.fieldnames or []):
                            _INV += list(rd)
    return _INV


def session_freq():
    out = dict(config.SESSION_MHZ)
    for row in inventory():
        out[row["session"]] = f"{float(row['station_MHz']):.1f}"
    return out


def session_pilots():
    """{session: [capture-time pilot dB per recording]} from the inventory."""
    out = {}
    for row in inventory():
        try:
            out.setdefault(row["session"], []).append(float(row["pilot_db"]))
        except (KeyError, ValueError):
            pass
    return out


def read_clip(path):
    x, fs = sf.read(str(path))
    if x.ndim > 1:
        x = x.mean(axis=1)
    if fs != config.FS:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(fs, config.FS)
        x = resample_poly(x, config.FS // g, fs // g)
    return x.astype(float)


def capture_logs():
    """Per-clip capture logs exported by the MATLAB scripts (pilot dB, clipping, level).
    Any csv in data/ with a pilot_db column is used. Returns a list of dict rows."""
    import csv, os
    rows, seen = [], set()
    files = sorted(Path(r) / n for r, _, fs in os.walk(config.DATA_DIR, followlinks=True)
                   for n in fs if n.lower().endswith(".csv"))
    for f in files:
        with open(f, newline="", encoding="utf-8-sig") as fh:
            r = csv.DictReader(fh)
            if not r.fieldnames or "pilot_db" not in r.fieldnames:
                continue
            for row in r:
                if row.get("clip_id") and row["clip_id"] not in seen:
                    seen.add(row["clip_id"]); rows.append(row)
    return rows


def receiver_info():
    """What the FM receiver produced: per-session plots (RF / MPX / Audio png),
    pilot strength, and, if receiver_checks.csv is present, CNR / bandwidth estimates."""
    import csv, os
    from collections import defaultdict
    plots = defaultdict(dict)
    pilots, checks = {}, defaultdict(list)
    for r, _, fs in os.walk(config.DATA_DIR, followlinks=True):
        for n in fs:
            p = Path(r) / n
            if n.lower().endswith(".png"):
                for kind in ("RF", "MPX", "Audio"):
                    if n.endswith(f"_{kind}.png"):
                        plots[n[: -len(kind) - 5]][kind] = p
            elif n.lower().endswith(".csv"):
                with open(p, newline="", encoding="utf-8-sig") as fh:
                    rd = csv.DictReader(fh)
                    cols = rd.fieldnames or []
                    if n == "receiver_summary.csv":
                        for row in rd:
                            pilots[row["session"]] = (float(row["pilot_db"]), row.get("source", ""))
                    elif "cnr_est_db" in cols:          # receiver_checks.csv from the receiver script
                        for row in rd:
                            checks[row["session"]].append(row)
    summary = {}
    for s, rows in checks.items():
        def med(k):
            v = [float(x[k]) for x in rows if x.get(k) not in (None, "", "nan")]
            return float(np.median(v)) if v else None
        summary[s] = dict(n=len(rows), pilot=med("pilot_db"), cnr=med("cnr_est_db"),
                          obw=med("obw99_khz"), carson=med("carson_est_khz"), rail=med("rail_pct"))
    return dict(plots=dict(plots), pilots=pilots, checks=summary)


def session_metadata():
    """Per-session recording settings from capture.m's session logs (any csv in data/ that
    has a station_MHz column). Returns {session: {freq, centre, gains, antenna, start, end, n}}."""
    import csv, os
    out = {}
    for r, _, fs in os.walk(config.DATA_DIR, followlinks=True):
        for n in fs:
            if not n.lower().endswith(".csv"):
                continue
            with open(Path(r) / n, newline="", encoding="utf-8-sig") as fh:
                rd = csv.DictReader(fh)
                cols = rd.fieldnames or []
                if "station_MHz" not in cols:
                    continue
                for row in rd:
                    ses = row.get("session") or (row.get("file", "")[:5] if row.get("file") else n.split("_log")[0])
                    if not ses:
                        continue
                    m = out.setdefault(ses, dict(n=0, times=[]))
                    m["n"] += 1
                    m["freq"] = row.get("station_MHz")
                    m["centre"] = row.get("center_Hz")
                    g = [f"{k} {row[k]}" for k in cols if any(t in k.lower() for t in ("lna", "vga", "amp")) and row.get(k) not in (None, "")]
                    if g:
                        m["gains"] = ", ".join(g)
                    ant = [row[k] for k in cols if any(t in k.lower() for t in ("antenna", "position", "orient")) and row.get(k)]
                    if ant:
                        m["antenna"] = " / ".join(ant)
                    for k in ("start_time", "time", "recorded_at", "capture_time"):
                        if row.get(k):
                            m["times"].append(row[k]); break
    for m in out.values():
        t = sorted(m.pop("times"))
        m["start"], m["end"] = (t[0], t[-1]) if t else ("", "")
    return out


def clip_hiss_db(x):
    """Hiss level of one clip: 4-7 kHz energy in its quietest 10 % of 32 ms frames, relative to
    the clip's typical (median) frame energy, in dB. Hiss is always there, so it shows in the
    pauses; on a clean station the pauses are nearly silent."""
    x = np.asarray(x, float)
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-9)
    n = x.size // 512 * 512
    fr = x[:n].reshape(-1, 512) * np.hanning(512)
    S = np.abs(np.fft.rfft(fr)) ** 2
    f = np.fft.rfftfreq(512, 1 / config.FS)
    hf = S[:, (f > 4000) & (f < 7000)].mean(1)
    tot = S[:, (f > 100) & (f < 7000)].mean(1)
    q = np.argsort(tot)[: max(1, len(tot) // 10)]
    return float(10 * np.log10(hf[q].mean() / np.median(tot) + 1e-12))


def session_hiss(clips):
    """{session: median hiss floor (dB)} over its clips, cached in outputs/cache/hiss.json."""
    import json
    cache = config.CACHE_DIR / "hiss.json"
    per = {}
    if cache.exists():
        per = json.loads(cache.read_text())
    todo = [c for c in clips if c.file not in per]
    for c in todo:
        per[c.file] = clip_hiss_db(read_clip(c.path))
    if todo:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(per))
    out = {}
    for c in clips:
        out.setdefault(c.session, []).append(per[c.file])
    return {s: float(np.median(v)) for s, v in out.items()}
