# AI Radio Content Detective (Python)

Speech vs music classifier for FM radio clips recorded with a HackRF One.

## Quick start

1. Unzip `ML_training___testing_data.zip` into `data/`, so that `data/ML_training___testing_data/SPEECH` exists.
   Also put the capture-log csv files (`dataset_index.csv` etc.) in `data/`. The dashboard reads the pilot and clipping values from them.
2. Install the libraries. On a Mac with radioconda, make a separate environment once (PyTorch crashes in radioconda's base, "OMP Error #15"):
   `conda create -y -n radio -c conda-forge python=3.12 pytorch numpy scipy matplotlib scikit-learn pysoundfile`
   then `conda activate radio` in every new Terminal before running the project. Elsewhere: `pip install -r requirements.txt`.
   GNU Radio stays in radioconda's base: `conda activate base`, then `gnuradio-companion`.
3. Run `python run_all.py`. It trains, tests, builds the dashboard and opens it in your browser. The dashboard is also saved as `outputs/dashboard.html`, a single file you can email.
4. For the demo, run `python classify_clip.py some_file.wav`, or capture live with the HackRF: `python live_demo.py --freq 106.2 --lna 16 --vga 20`.
5. GNU Radio (Lab 12), in `conda activate base`:
   - `gnuradio-companion gnuradio/lab12_views.grc`, then F6: plays a recording with six views (raw I/Q over time for the clipping check, sample-level histogram for the gain check, spectrum with the station at +250 kHz and the noise floor, the channel after offset tuning, the MPX with the 19 kHz pilot, and the demodulated audio over time).
   - `gnuradio-companion gnuradio/wbfm_reference.grc`, then F6: GNU Radio's own receiver writes its outputs, then `python compare_gnuradio.py <the .bin files>` (in `conda activate radio`) compares them with ours.

The first run downloads VGGish (about 280 MB) and takes 4 to 5 minutes. Later runs use the cache and take about 10 s.
Without `torch`, the run uses the files in `precomputed/` and gives the same numbers, but the demo needs `torch`.

Sessions are left out by how noisy their **audio** is, the same way for every session (`detective/config.py`: `HISS_MAX_DB`, `EXCLUDE_SESSIONS`). The hiss floor is the 4-7 kHz energy in the quietest 10 % of moments of each clip, relative to the clip's typical level (median over the session). Good sessions are -11 to -35 dB; B_S01, B_S02 and B_S03 (which sounded like hiss) are -6 to -7 dB, so they are left out (limit -10 dB). `run_all.py` prints every session's hiss floor and pilot and warns if the rule and the list disagree.

The 19 kHz pilot only checks **stereo** stations: a mono station never sends one. 93.0 MHz and 105.0 MHz have no pilot in any recording but clean audio (B_S04 -14 dB, E_S01 -18 dB, E_S03 -16 dB), so they are mono stations, not bad reception (a weak stereo station hisses long before its pilot goes: at CNR 10 dB the pilot is still about 30 dB). From 16 to 22 Nov we left out every no-pilot session; that stricter rule is still run for comparison (`STRICT_EXCLUDE_SESSIONS`). The folder letters are not stations: the tests group sessions by frequency. Names keep Arshi's IDs (so they match her raw files) and the dashboard always shows the frequency next to them:

| Folder | Frequency | Sessions |
|---|---|---|
| A | 89.0 MHz | A_P1, A_P2, A_P3 (antenna test), A_S01, A_S02 |
| B | 88.6 MHz | B_S01 |
| B | 93.0 MHz | B_S02, B_S03, B_S04 |
| C | 106.2 MHz | C_S01 |
| C | 93.4 MHz | C_S02 (Quran recitation) |
| D | 93.4 MHz | D_S01 (Quran recitation, added 22 Nov; pilot 29-43 dB) |
| E | 105.0 MHz | E_S01, E_S03 (talk show, added 22 Nov) |

Arshi's capture logs for D_S01, E_S01 and E_S03 are in `data/capture_inventory.csv` (E_S01_001 was logged twice; the later retake is kept). E_S03 has 10 recordings but only 4 labelled clips. The 44 clips missing from the older sessions were left out by Arshi because they were too noisy.

Receiver plot folders are named `<session>_<frequency>MHz` (e.g. `data/plots/B_S02_93.0MHz`).

## Files

| File | What it does |
|---|---|
| `run_all.py` | Runs everything: features, training, testing and the dashboard |
| `live_demo.py` | LIVE: records with the HackRF and shows RF spectrum, MPX/pilot, audio, features and the model's answer. `python3 live_demo.py --freq 89.0` (or `--bin file.bin` without a HackRF) |
| `classify_clip.py` | Demo: labels any WAV in 3 s pieces |
| `cnr_sweep.py` | CNR sweep: adds noise to raw .bin I/Q at set CNRs, runs our receiver and the model, and reports accuracy and pilot vs CNR (`outputs/cnr_sweep/`). `--receiver-check` tests the FM threshold with a known tone (no recordings needed). Results also show on the dashboard's Noise page after the next `run_all.py` |
| `receiver/ADC_FM_Process_Label_Commented.py` | Our FM receiver: .bin I/Q → MPX → audio clips, pilot/CNR checks and RF/MPX/audio plots (run on the PC with the recordings) |
| `data/plots/`, `data/receiver_summary.csv` | Receiver plots and pilot levels shown on the dashboard's FM Receiver page. Add `receiver_checks.csv` to `data/` to show the CNR and bandwidth estimates too |
| `detective/config.py` | All settings: paths, lambda grid, noisy copies, sessions to exclude |
| `detective/data.py` | Finds the clips and reads the WAVs |
| `detective/handmade.py` | Version 1: 41 hand-made features |
| `detective/vggish.py` | Version 2: Google's VGGish network turns a clip into 128 numbers |
| `detective/augment.py` | Noisy copies with FM-shaped hiss, for training only |
| `detective/model.py` | Logistic regression from scratch in numpy |
| `detective/experiments.py` | Tests E1, E2 and E3, always holding out whole sessions |
| `detective/cnr.py` | Measures CNR on raw I/Q and adds noise to it |
| `detective/unsure.py` | UNSURE answer: says UNSURE when P(speech) is close to 0.5. The band is picked on training sessions only. Results in `outputs/unsure_report.json` and at the bottom of the Testing page |
| `cnr_rebroadcast.py` | CNR sweep on our labelled clips (speech and music): each clip is broadcast again in software, noise is added to the I/Q, our receiver demodulates it and the held-out model labels it (`outputs/cnr_rebroadcast/`) |
| `feature_sets.py` | Proposal check: feature sets A (audio) vs B (MPX stereo ratio) vs C (both), Random Forest vs logistic regression, permutation importance (`outputs/feature_sets/`) |
| `detective/fmtx.py` | Software FM transmitter (mirror of the receiver), used by `cnr_rebroadcast.py` |
| `detective/wavio.py` | Reads/writes WAV files with soundfile, or scipy if soundfile isn't installed |
| `detective/dashboard.py` | Builds the HTML dashboard: Overview, Data & Capture, Training, Testing, Noise Test, Listen |

## Expected numbers (29 Nov: B_S01-B_S03 left out, 855 clips: 414 speech, 441 music, 10 sessions, 6 frequencies)

- Version 2, every session held out (E3): 98.1 % (macro-F1 0.981); version 1: 86.4 % (0.863)
- Per session (E3): A_S01 100, A_S02 94.0, B_S04 100, C_S01 100, C_S02 99.2, D_S01 100, E_S01 92.1, E_S03 100, E_S04 97.6, E_S05 100 %
- Every station (frequency) held out (E2): 90.8 % (macro-F1 0.906). Per station: 89.0 MHz 95.6, 93.0 100, 93.4 79.4 (C_S02 56.9 % when both tilawat sessions are left out together), 105.0 92.5, 106.2 100, 107.4 98.2 %
- Noise test (hiss added to the audio), version 2: clean 98 %, 0 dB 97 %, -5 dB 95 %
- Strict pilot rule (every no-pilot session left out): 97.8 %; every session put back: 96.0 %
- UNSURE answer: 0 UNSURE (the model already reaches the 95 % target)
- E_S04/E_S05 are music at 107.4 MHz (Arshi's logs; the zip was named 105 MHz). E_S04 has a stereo pilot (median 11.1 dB); E_S05's is weak (9.1 dB) but its audio is clean (hiss -12.8 dB), so it stays in.
- Earlier: 22 Nov (689 clips) E3 97.8 %, E2 91.9 %; before 22 Nov (425 clips) E3 89.6 %.
- The CNR sweep results (cnr_rebroadcast.py) were made with the 22 Nov model; rerun it to include the 107.4 MHz music.

## Proposal check: feature sets A vs B vs C, and the Random Forest

```
python3 feature_sets.py      # about 1 minute; results in outputs/feature_sets/ and on the Testing page
```

- A = our 41 audio features, B = the MPX stereo ratio rho (L-R band 23-53 kHz over L+R 0-15 kHz, `mpx_ratio_db` in Arshi's log), C = both. rho is only logged for A_S01 and A_S02, so A/B/C is the proposal's Station A test: 228 clips (27 speech, 201 music), one session held out at a time.
- Macro-F1, Random Forest / logistic regression: A 0.591 / 0.596, B 0.448 / 0.421, C 0.568 / 0.589; always-guess-music 0.469.
- So rho doesn't help: alone it is below the baseline, and it adds nothing to A. In the forest's permutation importance it ranks 18 of 42. rho moves more between sessions (music: A_S01 -9.0 dB, A_S02 -5.0 dB) than between speech and music (A_S02: -5.0 vs -5.0 dB). 93.0 and 105.0 MHz are mono, so rho doesn't exist there at all.
- Random Forest vs logistic regression on all 855 clips, every session held out: hand-made features 84.0 % vs 83.7 %; VGGish 96.3 % vs 96.4 %. The features matter much more than the model.

## CNR sweep on our labelled clips (software re-broadcast)

```
python3 cnr_rebroadcast.py   # about 45 minutes with VGGish (needs torch); results in outputs/cnr_rebroadcast/
python3 run_all.py           # puts them on the Noise page
```

- Our clips are audio, so `detective/fmtx.py` broadcasts each one again in software, the mirror image of our receiver: 50 us pre-emphasis, 15 kHz low-pass, soft limiter, 10 % 19 kHz pilot, 75 kHz deviation, carrier at +250 kHz, 2 MS/s, 8-bit I/Q like the HackRF. Then complex white noise is added at each CNR (same definition as below), our receiver demodulates it, and the model that never trained on the clip's session labels it.
- Loop-back check (no noise): the audio comes back with correlation 0.99 and the model gives the same P(speech).
- 114 clips (64 speech, 50 music) from every used session, CNR 20 dB down to -6 dB, 3 noise seeds per level (as in the proposal). The extra -3 and -6 dB levels were added with `--add -3 -6`.
- Results (measured CNR: all / speech / music): no noise 93.0 / 89.1 / 98.0 %; 10 dB 93.0 %; 4 dB 94.2 %; 0.5 dB 92.4 / 94.3 / 90.0 %; -2.3 dB 68.7 / 94.3 / 36.0 %; -4.8 dB 55.9 / 99.5 / 0.0 %. The 3 seeds never differ by more than 4 points.
- So: at least 90 % right down to about 0 dB CNR, about 10 dB below our receiver's FM threshold (clicks start at 10 dB; at 0 dB the audio SNR is about 3 dB). Below that, music fails and the model calls everything speech. The pilot only falls under 10 dB at about 0.5 dB CNR.
- These 114 clips are 93.9 % right on their original audio (the sample leans on the hardest sessions), and the loop-back gives the same answer on 99 % of them.

## CNR sweep on real recordings (noise added to the raw I/Q)

```
python3 cnr_sweep.py --receiver-check                          # FM threshold of our receiver, no files needed
python3 cnr_sweep.py outputs/live/live_89.0MHz_121547.bin --labels MUSIC
python3 cnr_sweep.py path/to/Station_A_89Mhz/A_S01/*.bin            # Arshi's recordings: labels and the right held-out model are found automatically
python3 run_all.py                                             # puts the results on the Noise page
```

- CNR = station power in a 200 kHz channel / noise power in the same 200 kHz. The noise floor is the 10th percentile of the 2 MHz spectrum (checked on a known signal: within 0.5 dB).
- Each recording is first measured as recorded; only lower CNRs can be simulated.
- Recordings named like `A_S01_001.bin` are judged by the model that never trained on their session (`outputs/vggish_fold_models.npz`, written by `run_all.py`). Anything else uses the final model and `--labels`.
- Receiver check result: above about 12 dB CNR the audio SNR is the CNR + 36 dB; below about 10 dB it falls fast (the FM threshold).
