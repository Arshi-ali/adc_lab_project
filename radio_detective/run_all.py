"""Run this one file. It does everything and opens the dashboard in your browser.

    python run_all.py

1. finds the labelled clips in data/ (and the capture-log csv files, if they are there)
2. turns every clip into numbers (hand-made features and VGGish embeddings)
3. trains and tests both models (E1, E2, E3), runs the noise test and the UNSURE check
4. saves predictions, the final model and dashboard.html in outputs/, then opens it
"""
import csv, json, sys, time, webbrowser
import numpy as np

from detective import config, data, features, experiments, dashboard, unsure


def save_predictions(path, clips, y, p, idx=None):
    idx = range(len(clips)) if idx is None else idx
    lab = ["MUSIC", "SPEECH"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "session", "station_MHz", "true", "predicted", "p_speech", "correct"])
        for j, i in enumerate(idx):
            pred = int(p[j] >= 0.5)
            w.writerow([clips[i].file, clips[i].session, clips[i].freq, lab[y[i]], lab[pred], f"{p[j]:.4f}", int(pred == y[i])])


def main():
    t0 = time.time()
    print("1/5 finding clips")
    clips_all = data.list_clips(apply_session_exclusions=False)
    y_all = np.array([c.label == "SPEECH" for c in clips_all], int)
    keep = np.array([c.session not in config.EXCLUDE_SESSIONS for c in clips_all])
    clips = [c for c, k in zip(clips_all, keep) if k]
    y = y_all[keep]
    pil = data.session_pilots()
    hiss = data.session_hiss(data.list_clips(include_excluded=True, apply_session_exclusions=False))
    rule = sorted(s for s, h in hiss.items() if h > config.HISS_MAX_DB)
    print("  session  hiss floor  pilot (median of capture log)")
    for s in sorted(hiss):
        pm = np.median(pil[s]) if s in pil else None
        fq = data.session_freq()
        stereo_station = any(np.median(v) >= config.PILOT_MIN_DB for k, v in pil.items() if fq.get(k) and fq.get(k) == fq.get(s))
        kind = "no log" if pm is None else ("stereo" if pm >= config.PILOT_MIN_DB else
                                            ("weak pilot (stereo station)" if stereo_station else "no pilot (mono station)"))
        print(f"  {s:7s} {hiss[s]:7.1f} dB   {'' if pm is None else f'{pm:5.1f} dB'}  {kind}"
              f"{'  <- too much hiss, left out' if hiss[s] > config.HISS_MAX_DB else ''}")
    if rule != sorted(config.EXCLUDE_SESSIONS):
        print(f"  NOTE: by the hiss rule (> {config.HISS_MAX_DB:g} dB) the excluded sessions would be {rule}, "
              f"but config.EXCLUDE_SESSIONS is {config.EXCLUDE_SESSIONS}")
    print(f"  {len(clips_all)} labelled clips; using {len(clips)} "
          f"({y.sum()} speech, {len(y) - y.sum()} music) after excluding {config.EXCLUDE_SESSIONS}")

    print("2/5 features (cached after the first run)")
    X_all = features.handmade_features(clips_all)
    E_all, EA_all, source = features.vggish_features(clips_all)
    Hn, Vn, _ = features.noise_test_features(clips_all)

    print("3/5 training and testing")
    r_old = experiments.run_all(X_all[keep], y, clips, None, "version 1: hand-made features")
    r_new = experiments.run_all(E_all[keep], y, clips, EA_all[keep], "version 2: VGGish + noisy copies")
    r_inc = experiments.run_all(E_all, y_all, clips_all, EA_all, "version 2 with the excluded sessions put back")
    keep_st = np.array([c.session not in config.STRICT_EXCLUDE_SESSIONS for c in clips_all])
    r_strict = experiments.run_all(E_all[keep_st], y_all[keep_st], [c for c, k in zip(clips_all, keep_st) if k],
                                   EA_all[keep_st], "version 2, strict pilot rule (every no-pilot session left out)")

    print("4/5 noise test (hiss added to test clips)")
    noise = {"v1": experiments.noise_test(r_old, clips, y, {s: Hn[s][keep] for s in Hn}),
             "v2": experiments.noise_test(r_new, clips, y, {s: Vn[s][keep] for s in Vn})}
    for k, v in noise.items():
        print(f"  {k}: " + "  ".join(f"{s}: {100 * a:.0f}%" for s, a in v.items()))

    if not (config.OUTPUT_DIR / "cnr_sweep" / "receiver_check.csv").exists():
        print("   receiver check: FM threshold with a known test tone (once, about 20 s)")
        import cnr_sweep
        cnr_sweep.OUT.mkdir(parents=True, exist_ok=True)
        cnr_sweep.receiver_check(open_plot=False)

    print("   UNSURE answer (band around 0.5 chosen on training sessions only)")
    Xv, XAv = E_all[keep], EA_all[keep]
    ses = np.array([c.session for c in clips])
    u = unsure.nested_test(Xv, XAv, y, clips, r_new["E3"])
    u_d, u_rows = unsure.choose_band(Xv, XAv, y, ses, r_new["final"]["lam"])
    unclear = [c for c in data.list_clips(include_excluded=True, apply_session_exclusions=False) if c.label == "EXCLUDED"]
    try:
        u_unclear = unsure.unclear_check(unclear, unsure.unclear_embeddings(unclear), r_new["E3"], u, r_new["final"], u_d)
    except Exception as err:
        print(f"  couldn't check the unclear clips ({err})"); u_unclear = []
    U = dict(nested={k: v for k, v in u.items() if k != "decision"}, curve=unsure.curve(r_new["E3"]["p"], y),
             final_d=u_d, final_rows=u_rows, unclear=u_unclear,
             rule=dict(target=config.UNSURE_TARGET, min_answered=config.UNSURE_MIN_ANSWERED, grid=config.UNSURE_GRID))
    print(f"  answers {100 * u['answered']:.1f}% of clips; accuracy on those {100 * u['acc_answered']:.1f}% "
          f"(always answering: {100 * u['acc_all_forced']:.1f}%). {u['n_unsure']} UNSURE, {u['unsure_wrong']} of them would have been wrong.")
    print(f"  demo model: UNSURE when P(speech) is within {u_d:.2f} of 0.5")

    out = config.OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    (out / "unsure_report.json").write_text(json.dumps(U, indent=1, default=str))
    # typical values of 4 easy-to-explain features, used by the dashboard and live_demo.py
    from detective.handmade import FEATURE_NAMES
    Xk = X_all[keep]
    ref = []
    for name, label, short in config.SHOWN_FEATURES:
        j = FEATURE_NAMES.index(name)
        ref.append(dict(name=name, label=label, short=short,
                        speech=float(np.median(Xk[y == 1, j])), music=float(np.median(Xk[y == 0, j]))))
    (out / "feature_reference.json").write_text(json.dumps({"features": ref}, indent=1))
    for name, r in [("handmade", r_old), ("vggish", r_new)]:
        for k in ("E1", "E2"):
            if r[k] is not None:
                save_predictions(out / f"predictions_{name}_{k}.csv", clips, y, r[k]["p"], r[k]["test_idx"])
        save_predictions(out / f"predictions_{name}_E3.csv", clips, y, r["E3"]["p"])
    m = r_new["final"]
    np.savez(out / "vggish_model.npz", mu=m["mu"], sd=m["sd"], b=m["b"], lam=m["lam"], unsure_d=u_d)
    # the E3 models (each one never saw its own session), so cnr_sweep.py can judge Arshi's recordings fairly
    fm = {}
    for sname, fmod in r_new["E3"]["fold_models"].items():
        fm.update({f"{sname}__mu": fmod["mu"], f"{sname}__sd": fmod["sd"], f"{sname}__b": fmod["b"]})
    np.savez(out / "vggish_fold_models.npz", **fm)

    print("5/5 building the dashboard")
    # one metadata row per clip (the "metadata file" for the demo)
    meta = data.session_metadata()
    logs = {r["clip_id"]: r for r in data.capture_logs()}
    inv = {r["file"][:-4]: r for r in data.inventory()}      # capture log per raw recording
    with open(out / "dataset_metadata.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "station_folder", "session", "label", "friend_split", "used_in_model", "start_s",
                    "station_MHz", "sample_rate_Hz", "gains", "antenna", "capture_time", "pilot_db", "clipping_pct",
                    "capture_check", "pilot_db_capture_log", "logged_content_note"])
        for c in data.list_clips(include_excluded=True, apply_session_exclusions=False):
            lab = c.label
            m = meta.get(c.session, {}); lg = logs.get(c.file[:-4], {})
            w.writerow([c.file, c.station, c.session, lab, c.split,
                        "yes" if (c.session not in config.EXCLUDE_SESSIONS and lab != "EXCLUDED") else "no",
                        (int(c.file[-6:-4]) - 1) * config.CLIP_SECONDS, m.get("freq", ""), 2_000_000,
                        m.get("gains", ""), m.get("antenna", ""), lg.get("capture_time", "") or inv.get(c.recording, {}).get("capture_time", ""),
                        lg.get("pilot_db", ""), lg.get("rail_pct", "") or inv.get(c.recording, {}).get("rail_pct", ""),
                        inv.get(c.recording, {}).get("capture_check", ""), inv.get(c.recording, {}).get("pilot_db", ""),
                        inv.get(c.recording, {}).get("logged_content_note", "")])

    path = dashboard.build(dict(clips=clips, y=y, clips_all=clips_all, y_all=y_all, X_all=X_all, keep=keep, E_all=E_all, meta=meta,
                                r_old=r_old, r_new=r_new, r_inc=r_inc, r_strict=r_strict, hiss=hiss, noise=noise, emb_source=source, unsure=U,
                                logs=data.capture_logs(), runtime=time.time() - t0),
                           out / "dashboard.html")
    print(f"\nDone in {time.time() - t0:.0f} s. Dashboard: {path}")
    if "--no-browser" not in sys.argv:
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
