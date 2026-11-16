"""FM demodulator and speech/music dataset preparation for EE-322L.

This is an OFFLINE receiver: it reads .bin recordings already captured with
hackrf_transfer. It does not control the HackRF or tune Gqrx.

For each 15-second recording:
    raw IQ -> frequency shift -> channel FIR -> /4 decimation -> FM discriminator
    -> multiplex (MPX) -> mono audio filter -> 50 us de-emphasis -> WAV
    -> five 3-second WAV clips -> YOUR speech/music/excluded labels.

Labels and clip filenames are saved so that a later run can continue.

EDIT ONLY ROOT, MODE and SESSIONS for normal use (see section 1).
Install once: py -m pip install numpy scipy matplotlib
Run:          py ADC_FM_Process_Label_Commented.py

Input: Station_A/A_S01/*.bin, Station_C/C_S01/*.bin, and session _log.csv files.
Output: processed_3s/ML_Dataset_By_Label/MUSIC/TRAIN, SPEECH/TRAIN, etc.
Additional processing metadata and plots: python_processing/.
"""

# This allows type hints to be interpreted without requiring forward declarations.
from __future__ import annotations

# csv: read HackRF capture logs and save labels in a format Excel/Python can open.
# os: detect Windows so we can play audio with winsound.
# shutil: COPY a WAV into its class folder; never move/delete the raw recording.
# Counter: count music/speech/excluded samples at the end.
# Path: build Windows paths without manually joining backslashes.
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

# Agg saves PNG plots to disk without displaying a new graph for every BIN.
# This keeps batch processing fast. Open the saved PNGs when preparing the report.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# numpy handles the complex IQ numbers. scipy.signal provides the actual
# channel filter, resampling, spectrum (Welch PSD), and digital demodulation.
import numpy as np
from scipy import signal
from scipy.io import wavfile


# =============================================================
# 1. SETTINGS -- THESE ARE THE LINES YOU WILL USUALLY CHANGE
# =============================================================

# Folder where collection.mlx saves your Station_A, Station_B, Station_C and TEST
# folders. The r before the quote makes Windows backslashes work as expected.
ROOT = Path(r"D:\5th SEMESTER\ADC LAB\Final project\sample collection")

# Pick what happens when you press Run:
#   "all"     -> decode missing BIN files and then play UNLABELED clips to label
#   "process" -> ONLY decode, make 3-second WAVs and plots; no listening
#   "label"   -> ONLY play unlabelled clips and save your label choices
#   "summary" -> print current counts; does not process or play anything
MODE = "all"

# Sessions to process or label. Spelling must be EXACT: C_S01 = letter S + ZERO 1.
# Examples:
#   ["C_S01"]                -> ONLY C_S01
#   ["C_S02"]                -> ONLY C_S02
#   ["C_S01", "C_S02"]       -> both C sessions
#   ["A_S03"]                -> another Station A training session
#   ["A_S05"]                -> Station A HELDOUT test; automatically kept in TEST
#   ["B_S01"]                -> unseen Station B test; automatically kept in TEST
#   []                       -> ALL recorded sessions you have not processed yet
# You do NOT need to change MHz or gain here. Frequencies come from capture logs.
SESSIONS = ["B_S04"]

# If MATLAB already labelled A_S01/A_S02, reuse those labels automatically.
# False = ignore MATLAB labels and ask for labels on Python's new clips.
IMPORT_MATLAB_LABELS = True

# =============================================================
# 2. RECEIVER PARAMETERS -- KEEP THESE FOR YOUR PROJECT
# =============================================================

# HackRF captured 2 million *complex* samples per second: I and Q int8 values.
# IQ is filtered and downsampled by 4 => 500,000 MPX samples per second.
FS_IQ = 2_000_000
FS_MPX = 500_000

# We save the full recovered recording at 48 kHz (good for listening).
# We export the small ML WAV clips at 16 kHz (less storage, enough for MFCCs).
FS_WAV = 48_000
FS_CLIP = 16_000

# Each capture.m BIN is 15 s. Five consecutive 3-second clips come from one BIN.
CLIP_SECONDS = 3

# =============================================================
# 3. OUTPUT FOLDERS / CSV COLUMNS -- USUALLY DO NOT CHANGE
# =============================================================

# Python's intermediate files are separate from the earlier MATLAB processing.
# Saved plots: python_processing/plots/C_S01/...
# 15-second audio: python_processing/full_audio_48k/C_S01/...
# Clip copies before labelling: python_processing/clips_16k/C_S01/...
OUT = ROOT / "python_processing"

# This is YOUR EXISTING dataset folder from the MATLAB export screenshots.
# The code ADDS labelled WAVs; it does not rebuild or erase this folder.
# Example: processed_3s/ML_Dataset_By_Label/SPEECH/TRAIN/C_C_S01_001_c01.wav
CLASS_OUT = ROOT / "processed_3s" / "ML_Dataset_By_Label"

# dataset.csv links each exported clip to its original BIN, session, split,
# and radio measurements. receiver_checks.csv holds per-BIN quality checks.
DATASET_CSV = OUT / "dataset.csv"
CHECKS_CSV = OUT / "receiver_checks.csv"
CHECK_FIELDS = ["source_bin", "session", "split", "pilot_db", "rail_pct",
                "cnr_est_db", "obw99_khz", "carson_est_khz"]
# The first file is the previous MATLAB labelling sheet (only read; not changed).
MATLAB_CSV = ROOT / "processed_3s" / "clips_manifest.csv"

# These are the column names written in the Python dataset.csv.
# test_type distinguishes A_S05 (HELDOUT) from B_S01 (UNSEEN), even though
# BOTH appear in a TEST folder; the model must never train on these clips.
FIELDS = [
    "clip_id", "station", "session", "split", "test_type", "label",
    "wav_path", "source_bin", "start_s", "station_MHz", "center_Hz",
    "pilot_db", "rail_pct", "mpx_ratio_db", "recorded_at",
]
# Keyboard shortcuts used ONLY during manual labelling.
# MUSIC = song / music (singing counts); SPEECH = talking without music;
# EXCLUDED = speech over music, transitions, unclear ads, or noisy recording.
LABELS = {"m": "MUSIC", "s": "SPEECH", "e": "EXCLUDED"}


# =============================================================
# 4. SMALL FILE / METADATA HELPERS
# =============================================================

def read_csv(path):
    """Return a CSV file as a list of dictionaries; [] if it does not exist.

    Each dictionary is one row, e.g. {"file": "C_S01_001.bin", "center_Hz": ...}.
    """
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save_csv(rows):
    """Save all clip labels and metadata safely into python_processing/dataset.csv.

    Write to a temporary file first, then replace dataset.csv only after a
    successful write. This protects labels if Python closes unexpectedly.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = DATASET_CSV.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
    tmp.replace(DATASET_CSV)


def get_split(session):
    """Decide which ML split a session belongs to from its session NAME.

    A_S01 through A_S04 and C_S01/C_S02 are TRAIN.
    A_S05 and A_S06 are TEST/HELDOUT (station seen during training).
    B_S01 and B_S02 are TEST/UNSEEN (different station never used to train).
    A_P1, A_P2, A_P3 are QUALITY-only antenna experiments, not ML samples.

    IMPORTANT: this function is where to edit the plan IF your instructor
    approves a different session/split arrangement. Do not randomly mix clips
    from the same session between train and test.
    """
    if session.startswith("A_P"):
        return "QUALITY", ""
    if session in {"A_S05", "A_S06"}:
        return "TEST", "HELDOUT"
    if session.startswith("B_S"):
        return "TEST", "UNSEEN"
    if session.startswith("A_S") or session.startswith("C_S"):
        return "TRAIN", ""
    return None, None


def capture_info(folder, name, session):
    """Read the REAL tuning frequency saved by capture.m for a particular BIN.

    Example: C_S01 log says station 99.000 MHz, center 98.750 MHz.
    offset = station - center = +250,000 Hz. We shift by -offset below.

    Never guess this offset from the WAV or from Gqrx's display: Gqrx's
    internal hardware center can differ from the station it is playing.
    """
    log = folder / f"{session}_log.csv"
    for row in reversed(read_csv(log)):
        if row.get("file") == name:
            mhz = float(row["station_MHz"])
            center = float(row["center_Hz"])
            offset = mhz * 1e6 - center
            if not (0 < abs(offset) < 650_000):
                raise ValueError(f"Check station frequency and centre in {log}")
            return mhz, center, offset, row.get("start_time", "")
    raise ValueError(f"{name} is missing from its capture log: {log}")


# =============================================================
# 5. YOUR FM RECEIVER -- RAW IQ -> DEMODULATED MONO WAV
# =============================================================

def demodulate(bin_path, offset):
    """Decode one complete raw HackRF BIN and return audio and MPX.

    A) Read interleaved signed int8 [I0, Q0, I1, Q1, ...] from HackRF.
    B) Shift the wanted station from +250 kHz (or its logged offset) to 0.
    C) Low-pass filter the RF channel, then decimate 2 MS/s -> 500 kS/s.
    D) FM discriminator: angle(x[n] * conj(x[n-1])) gives phase change.
    E) The discriminator output is the baseband FM MULTIPLEX (MPX).
       It contains L+R (0-15 kHz), optional 19 kHz pilot, and stereo bands.
    F) Low-pass MPX below 16 kHz to recover mono L+R audio.
    G) Apply 50 microsecond FM de-emphasis and resample to 48 kHz.

    The file is processed in 1-second blocks to keep RAM usage moderate.
    A missing stereo pilot does not prevent mono audio decoding.
    """
    # 255-tap Kaiser FIR: preserve the desired 130-kHz RF channel, reject
    # nearby stations/noise before dropping samples (avoids aliasing).
    rf_taps = signal.firwin(255, 130_000, fs=FS_IQ, window=("kaiser", 8)).astype(np.float32)
    # Keep the previous filter samples so block boundaries don't cut the FIR.
    tail = np.zeros(len(rf_taps) - 1, dtype=np.complex64)
    previous = None       # Final decimated IQ sample from the previous block.
    blocks = []           # Decoded 500 kS/s MPX blocks, concatenated afterward.
    preview = None        # A short raw IQ excerpt, used only for the RF plot.
    total = 0             # Number of complex IQ samples already processed.
    rail = 0              # Number of raw I/Q values at the ADC limit.
    n_raw = 0             # Total raw I/Q values, for clipping percentage.
    n_per_block = FS_IQ   # One-second blocks; divisible by decimation factor 4.

    with bin_path.open("rb") as f:
        while True:
            # Capture format: 2 bytes per complex sample (one I, then one Q).
            raw = np.fromfile(f, dtype=np.int8, count=2 * n_per_block)
            if raw.size == 0:
                break
            if raw.size % 2:
                raise ValueError("Incomplete I/Q pair")
            n = raw.size // 2
            # We count +/-127 or beyond as clipping. Cast first because abs(-128)
            # cannot be represented by int8 itself.
            rail += np.count_nonzero(np.abs(raw.astype(np.int16)) >= 127)
            n_raw += raw.size
            # Even byte indices are I, odd indices are Q.
            # Divide by 128 to put the signed 8-bit ADC values near [-1, 1].
            iq = (raw[::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 128.0
            if preview is None:
                preview = iq[:min(n, 200_000)].copy()

            # Multiply by exp(-j*2*pi*offset*n/Fs): a DIGITAL frequency shift.
            # This moves the station from its +250 kHz offset to baseband (0).
            # 'total' keeps the oscillator phase continuous across blocks.
            t = total + np.arange(n, dtype=np.float64)
            osc = np.exp((-2j * np.pi * offset / FS_IQ) * t).astype(np.complex64)
            shifted = iq * osc
            # Apply RF FIR using FFT-based convolution; keep exactly n valid
            # output samples. tail makes this equivalent to streaming FIR.
            previous_block = np.concatenate((tail, shifted))
            filtered = signal.fftconvolve(previous_block, rf_taps, mode="full")
            filtered = filtered[len(tail):len(tail) + n]
            tail = previous_block[-(len(rf_taps) - 1):].copy()
            # Blocks are all multiples of four, so decimation stays aligned.
            # Keep one in every four samples: 2 MS/s -> 500 kS/s.
            # RF low-pass above is essential before doing this.
            down = filtered[::4]

            # A frequency-modulated signal stores audio in its INSTANTANEOUS
            # FREQUENCY, i.e. how fast its complex phase changes.
            # angle(x[n]*conj(x[n-1])) is the phase-difference discriminator.
            if previous is None:
                step = np.empty(len(down), dtype=np.float32)
                step[0] = 0
                step[1:] = np.angle(down[1:] * np.conj(down[:-1]))
            else:
                step = np.angle(down * np.conj(np.concatenate(([previous], down[:-1]))))
            previous = down[-1]
            # Convert phase step (radians/sample) into normalized deviation.
            # A 75-kHz deviation corresponds approximately to normalized +/-1.
            # This full-band baseband signal is the MPX used for stereo features.
            blocks.append((FS_MPX / (2 * np.pi * 75_000) * step).astype(np.float32))
            total += n

    if not blocks:
        raise ValueError("Empty IQ file")
    mpx = np.concatenate(blocks)

    # The MPX may contain a 19-kHz pilot and 23-53 kHz L-R stereo band.
    # The 16-kHz mono low-pass deliberately keeps the 0-15 kHz L+R audio only.
    mono_taps = signal.firwin(601, 16_000, fs=FS_MPX, window=("kaiser", 8))
    mono = signal.fftconvolve(mpx, mono_taps, mode="full")
    # 601-tap symmetric FIR has (601 - 1)/2 = 300 samples of group delay.
    mono = mono[300:300 + len(mpx)]

    # FM broadcasters pre-emphasize high audio frequencies to improve SNR.
    # Our one-pole 50-us de-emphasis filter reverses that spectral tilt.
    alpha = np.exp(-1 / (FS_MPX * 50e-6))
    mono = signal.lfilter([1 - alpha], [1, -alpha], mono)
    # Sample-rate conversion: 500,000 * 12/125 = 48,000 audio samples/s.
    # resample_poly includes its own anti-aliasing filter.
    audio48 = signal.resample_poly(mono, 12, 125).astype(np.float32)
    target_length = int(round((total / FS_IQ) * FS_WAV))
    if audio48.size < target_length:
        audio48 = np.pad(audio48, (0, target_length - audio48.size))
    audio48 = audio48[:target_length]
    peak = float(np.max(np.abs(audio48)))
    if peak < 1e-8:
        raise ValueError("Recovered audio is silent")
    # Set the peak to 90% of full-scale audio to avoid a distorted WAV.
    # Keep a COMMON level for all 5 clips from the same BIN.
    audio48 *= 0.9 / peak

    rail_pct = 100 * rail / n_raw
    return audio48, mpx, preview, rail_pct


# =============================================================
# 6. RECEPTION CHECKS AND MPX FEATURE
# =============================================================

def mpx_spectrum(mpx):
    """Use the Welch PSD to look for the 19-kHz FM stereo pilot.

    pilot_db is peak spectral power near 19 kHz divided by nearby noise.
    A low value means pilot NOT VERIFIED, not necessarily bad speech audio.
    """
    f, p = signal.welch(mpx[:FS_MPX * 2], fs=FS_MPX, nperseg=8192)
    pilot = (f >= 18_900) & (f <= 19_100)
    side = ((f >= 16_000) & (f <= 18_500)) | ((f >= 19_500) & (f <= 22_000))
    pilot_db = 10 * np.log10((np.max(p[pilot]) + 1e-30) / (np.median(p[side]) + 1e-30))
    return f, p, float(pilot_db)


def rf_metrics(preview, offset, mpx):
    """Estimate RF CNR, occupied bandwidth and Carson-rule bandwidth.

    These are RECEIVER DIAGNOSTICS, not calibrated measurements. The off-channel
    noise estimate is affected by nearby FM stations. Use the results as
    exploratory figures and verify them for your milestone report.
    """
    # The Welch PSD estimates power at each RF frequency (relative to center).
    f, p = signal.welch(preview, fs=FS_IQ, nperseg=16384,
                        return_onesided=False)
    # Express frequencies relative to the actual station frequency.
    relative_f = f - offset
    # Approximate channel power inside +/-150 kHz.
    # Approximate background noise from farther away, 300-450 kHz off-channel.
    channel = np.abs(relative_f) <= 150_000
    noise_region = (np.abs(relative_f) >= 300_000) & (np.abs(relative_f) <= 450_000)
    if not np.any(noise_region):
        return float("nan"), float("nan"), float("nan")
    floor = float(np.median(p[noise_region]))
    sig_power = np.maximum(p[channel] - floor, 0)
    signal_est = float(np.sum(sig_power))
    noise_est = floor * np.count_nonzero(channel)
    cnr = 10 * np.log10((signal_est + 1e-30) / (noise_est + 1e-30))
    # Sort spectral bins by frequency to estimate the 99% occupied bandwidth
    # between the 0.5% and 99.5% cumulative-power points.
    order = np.argsort(relative_f[channel])
    cumulative = np.cumsum(sig_power[order])
    if cumulative.size and cumulative[-1] > 0:
        f_sorted = relative_f[channel][order]
        lo = f_sorted[np.searchsorted(cumulative, 0.005 * cumulative[-1])]
        hi = f_sorted[min(len(f_sorted) - 1, np.searchsorted(cumulative, 0.995 * cumulative[-1]))]
        bandwidth = (hi - lo) / 1000
    else:
        bandwidth = float("nan")
    # Carson's approximation: B ~ 2 * (peak frequency deviation + audio BW).
    # Here deviation is an estimate based on the MPX phase-difference signal.
    # It is not a calibrated peak deviation measurement.
    deviation = float(np.percentile(np.abs(mpx), 99.9) * 75_000)
    carson = 2 * (deviation + 15_000) / 1000  # Rough, measured deviation estimate.
    return float(cnr), float(bandwidth), float(carson)


def save_check(row):
    """Write one quality-check row per source BIN into receiver_checks.csv.

    Dictionary keys use the BIN pathname, so processing it twice updates its
    existing check rather than duplicating that file in the CSV.
    """
    checks = {r["source_bin"]: r for r in read_csv(CHECKS_CSV)}
    checks[row["source_bin"]] = row
    CHECKS_CSV.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKS_CSV.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECK_FIELDS)
        writer.writeheader()
        for r in checks.values():
            writer.writerow({k: r.get(k, "") for k in CHECK_FIELDS})
    tmp.replace(CHECKS_CSV)


def band_ratio(mpx):
    """Calculate the MPX band-energy ratio for a THREE-SECOND clip.

    rho = 10 log10(E_23-53kHz / E_0-15kHz).
    It roughly compares stereo difference-band energy to mono sum-band energy.
    Do not interpret it as real L-R stereo content if the 19-kHz pilot is absent.
    """
    f, p = signal.welch(mpx, fs=FS_MPX, nperseg=8192)
    e_mono = np.sum(p[(f >= 0) & (f <= 15_000)])
    e_stereo = np.sum(p[(f >= 23_000) & (f <= 53_000)])
    return float(10 * np.log10((e_stereo + 1e-30) / (e_mono + 1e-30)))


# =============================================================
# 7. MILESTONE PLOTS -- ONLY ONE SET OF PNGs PER SESSION
# =============================================================

def save_plots(session, preview, mpx, audio, offset, pilot_db):
    """Save RF spectrum, demodulated MPX spectrum and mono audio waveform.

    Files go to python_processing/plots/C_S01/ or the current session.
    Only the FIRST processed recording of each session generates these plots.
    No plot windows pop up while the program decodes dozens of BIN files.
    """
    folder = OUT / "plots" / session
    folder.mkdir(parents=True, exist_ok=True)
    rf_path = folder / f"{session}_RF.png"
    # If plots already exist for this session, don't replot every BIN.
    # Exception: regenerate the missing plots if a previous run was interrupted.
    plot_names = [rf_path, folder / f"{session}_MPX.png", folder / f"{session}_Audio.png"]
    if all(path.exists() for path in plot_names):
        return

    # FIGURE 1: RF PSD before station shift -- station appears at logged offset.
    f, p = signal.welch(preview, fs=FS_IQ, nperseg=16384, return_onesided=False)
    ind = np.argsort(f)
    plt.figure(figsize=(9, 4))
    plt.plot(f[ind] / 1000, 10 * np.log10(p[ind] + 1e-30), lw=0.8)
    plt.axvline(offset / 1000, color="red", ls="--", label="Tuned station")
    plt.xlim(-700, 700)
    plt.xlabel("Offset from HackRF centre (kHz)")
    plt.ylabel("PSD (dB/Hz)")
    plt.title(f"{session} - RF spectrum")
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig(rf_path, dpi=150); plt.close()

    # FIGURE 2: FM multiplex after discriminator. Expected: mono 0-15 kHz,
    # optional 19-kHz pilot, and energy in stereo L-R bands if broadcast.
    fm, pm, _ = mpx_spectrum(mpx)
    plt.figure(figsize=(9, 4))
    plt.plot(fm / 1000, 10 * np.log10(pm + 1e-30), lw=0.8)
    plt.axvline(19, color="red", ls="--", label="19 kHz pilot")
    plt.axvline(38, color="green", ls=":", label="38 kHz stereo subcarrier")
    plt.xlim(0, 80)
    plt.xlabel("MPX frequency (kHz)")
    plt.ylabel("PSD (dB/Hz)")
    plt.title(f"{session} - MPX spectrum (pilot {pilot_db:.1f} dB)")
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig(folder / f"{session}_MPX.png", dpi=150); plt.close()

    # FIGURE 3: One second of recovered mono WAV audio in time domain.
    sec = min(1.0, len(audio) / FS_WAV)
    count = int(sec * FS_WAV)
    plt.figure(figsize=(9, 3))
    plt.plot(np.arange(count) / FS_WAV, audio[:count], lw=0.6)
    plt.xlabel("Time (s)")
    plt.ylabel("Audio amplitude")
    plt.title(f"{session} - recovered mono audio")
    plt.grid(True); plt.tight_layout()
    plt.savefig(folder / f"{session}_Audio.png", dpi=150); plt.close()


# =============================================================
# 8. WRITE WAVs TO YOUR EXISTING CLASS FOLDERS (NO OVERWRITES)
# =============================================================

def pcm16(audio):
    """Convert floating-point audio [-1, 1] to signed 16-bit WAV samples."""
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


def class_path(row, label):
    """Build a destination name in the EXACT folders you already use.

    Examples:
      MUSIC/TRAIN/A_A_S01_001_c01.wav
      SPEECH/TRAIN/C_C_S01_001_c01.wav
      SPEECH/TEST/B_B_S01_001_c01.wav

    The seemingly doubled A_A or C_C is intentional: clip ID starts with
    station letter + original BIN stem, matching MATLAB's naming convention.
    """
    return CLASS_OUT / label / row["split"] / f"{row['clip_id']}.wav"


def save_labeled_wav(source, row, label):
    """COPY a labelled clip to the correct class + split folder.

    It refuses to silently overwrite files you exported earlier from MATLAB.
    It also warns if the SAME clip ID is already under a different class.
    If you need to CORRECT an existing label, update it deliberately rather
    than keeping two contradictory copies under MUSIC and SPEECH.
    """
    dest = class_path(row, label)
    for other in ("MUSIC", "SPEECH", "EXCLUDED"):
        other_file = class_path(row, other)
        if other != label and other_file.exists():
            raise ValueError(
                f"{row['clip_id']} already exists under {other}. "
                "Review that clip's label before exporting it again."
            )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(source, dest)
    return dest


# =============================================================
# 9. REUSE MATLAB LABELS AND FIND THE BIN FILES TO DECODE
# =============================================================

def existing_labels():
    """Import manually assigned labels instead of asking you again.

    Example: you labelled A_S01 clips in MATLAB, so this Python receiver can
    decode A_S01 again but reuse those MUSIC/SPEECH/EXCLUDED choices.
    MATLAB's CSV is READ ONLY; this Python program will not modify it.
    """
    if not IMPORT_MATLAB_LABELS:
        return {}
    found = {}
    # Existing MATLAB labels take priority over labels in an older Python run.
    for row in read_csv(ROOT / "python_dataset" / "dataset.csv"):
        label = row.get("label", "").strip().upper()
        if label in {"MUSIC", "SPEECH", "EXCLUDED"}:
            found[row["clip_id"]] = label
    for row in read_csv(MATLAB_CSV):
        label = row.get("label", "").strip().upper()
        if label in {"MUSIC", "SPEECH", "EXCLUDED"}:
            found[row["clip_id"]] = label
    return found


def record_sessions(rows):
    """Find selected sessions and turn all missing BINs into labelled WAVs.

    Steps for each 15-second file:
      (1) Check expected HackRF file size and load its capture metadata.
      (2) Run OUR Python receiver and calculate signal-quality measurements.
      (3) Save full 15-second mono 48-kHz WAV and one set of session plots.
      (4) Cut five 3-second segments and resample each to 16 kHz.
      (5) Copy prelabelled clips to class folders; put other clips in _unlabelled.
      (6) Update dataset.csv so interrupted work can be resumed.

    Already processed BINs are skipped if both WAVs and metadata still exist.
    """
    known = {row["clip_id"]: row for row in rows}
    matlab = existing_labels()
    # Folder layout from capture.m is Station_C/C_S01/C_S01_001.bin.
    # Search EVERY station; the SESSIONS setting decides which ones we use.
    all_bins = sorted(ROOT.glob("Station_*/*/*.bin"))
    candidates = []
    for p in all_bins:
        sess = p.parent.name
        split, test_type = get_split(sess)
        if split is None or (SESSIONS and sess not in SESSIONS):
            continue
        candidates.append((p, sess, split, test_type))

    print(f"Found {len(candidates)} recording(s) for the chosen sessions.")
    for i, (p, sess, split, test_type) in enumerate(candidates, 1):
        # 15 seconds * 2,000,000 IQ pairs/s * 2 signed bytes/pair = 60 MB.
        # Incomplete recordings should not become training clips.
        if p.stat().st_size != 60_000_000:
            print(f"SKIP: {p.name} has an unexpected size")
            continue
        station = p.parent.parent.name.removeprefix("Station_")
        # Every full 15-second BIN yields five non-overlapping 3-second clips.
        # Names remember the station, session and original capture number.
        ids = [f"{station}_{p.stem}_c{j:02d}" for j in range(1, 6)]
        full_audio = OUT / "full_audio_48k" / sess / f"{p.stem}.wav"
        # Resume support: do not demodulate the same complete BIN again.
        if full_audio.exists() and all(
            key in known and known[key].get("wav_path") and Path(known[key]["wav_path"]).exists()
            for key in ids
        ):
            print(f"[{i}/{len(candidates)}] Already processed: {p.name}")
            continue

        try:
            mhz, center, offset, recorded_at = capture_info(p.parent, p.name, sess)
            print(f"[{i}/{len(candidates)}] Decoding {p.name} ({mhz:.3f} MHz)")
            # This is the actual RF -> MPX -> 48-kHz mono demodulator above.
            audio, mpx, preview, rail_pct = demodulate(p, offset)
            _, _, pilot_db = mpx_spectrum(mpx)
            cnr, obw, carson = rf_metrics(preview, offset, mpx)
            save_check({"source_bin": str(p), "session": sess, "split": split,
                        "pilot_db": f"{pilot_db:.2f}", "rail_pct": f"{rail_pct:.4f}",
                        "cnr_est_db": f"{cnr:.2f}", "obw99_khz": f"{obw:.1f}",
                        "carson_est_khz": f"{carson:.1f}"})
            print(f"    clipping {rail_pct:.3f}% | pilot {pilot_db:.1f} dB | estimated CNR {cnr:.1f} dB")
            if rail_pct > 0.5:
                print("    WARNING: clipped IQ; review recovered audio carefully")
            # NO_PILOT is not an automatic rejection for *audio-only* speech.
            # But do not present these clips as verified stereo-MPX material.
            if pilot_db < 10:
                print("    WARNING: stereo pilot not verified; MPX stereo features need review")

            full_audio.parent.mkdir(parents=True, exist_ok=True)
            # Save the COMPLETE decoded 15-second recording to listen/inspect.
            wavfile.write(full_audio, FS_WAV, pcm16(audio))
            save_plots(sess, preview, mpx, audio, offset, pilot_db)

            if split == "QUALITY":
                continue  # Antenna test is not a speech/music training sample.
            # Cut into five clips with boundaries 0-3, 3-6, ..., 12-15 s.
            for j, key in enumerate(ids, 1):
                start = (j - 1) * CLIP_SECONDS
                end = j * CLIP_SECONDS
                snippet = audio[start * FS_WAV:end * FS_WAV]
                if len(snippet) != CLIP_SECONDS * FS_WAV:
                    continue
                # Convert 48 kHz -> 16 kHz while preserving the same audio.
                # Only 16-kHz files are exported into MUSIC/SPEECH/EXCLUDED.
                clip16 = signal.resample_poly(snippet, 1, 3)
                # If you already labelled this clip (Python or MATLAB), reuse it.
                # Otherwise it goes to _unlabelled until you choose a class.
                label = known.get(key, {}).get("label", "") or matlab.get(key, "UNLABELED")
                if label not in {"MUSIC", "SPEECH", "EXCLUDED"}:
                    label = "UNLABELED"
                # One CSV row per clip: remember its source IQ and stereo ratio.
                # These fields let Tehniyat match audio features with MPX features.
                row = {
                    "clip_id": key, "station": station, "session": sess,
                    "split": split, "test_type": test_type, "label": label,
                    "source_bin": str(p), "start_s": str(start),
                    "station_MHz": f"{mhz:.3f}", "center_Hz": f"{center:.0f}",
                    "pilot_db": f"{pilot_db:.2f}", "rail_pct": f"{rail_pct:.4f}",
                    "mpx_ratio_db": f"{band_ratio(mpx[start*FS_MPX:end*FS_MPX]):.2f}",
                    "recorded_at": recorded_at,
                }
                # Always keep the Python-decoded clip before exporting a copy.
                # Keep a Python-generated 16-kHz original, even after export.
                python_clip = OUT / "clips_16k" / sess / f"{key}.wav"
                python_clip.parent.mkdir(parents=True, exist_ok=True)
                wavfile.write(python_clip, FS_CLIP, pcm16(clip16))
                # MUSIC/SPEECH/EXCLUDED: copy directly into your EXISTING folder.
                # Unlabelled: keep separately until manual labelling below.
                if label != "UNLABELED":
                    destination = save_labeled_wav(python_clip, row, label)
                else:
                    destination = OUT / "_unlabelled" / f"{key}.wav"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(python_clip, destination)
                row["wav_path"] = str(destination)
                known[key] = row
            rows = list(known.values())
            save_csv(rows)  # Save after each BIN, not only at the very end.
        except Exception as exc:
            print(f"    ERROR on {p.name}: {exc}")
            continue
    return rows


# =============================================================
# 10. MANUAL LABELLING -- YOUR DECISIONS ARE THE GROUND TRUTH
# =============================================================

def label_clips(rows):
    """Play each UNLABELED three-second WAV and ask you which class it is.

    Keys:
       m MUSIC    music or a song (including a singer)
       s SPEECH   talking without music underneath
       e EXCLUDED speech+music mixed; crossfade, ambiguous advert, or noise
       r replay   listen again
       k skip     leave clip unlabelled for later
       q quit     stop; every completed label has already been saved

    Python cannot infer the correct label merely from a station or filename.
    """
    # Restrict the labelling queue to the chosen SESSIONS, just like processing.
    allowed = set(SESSIONS)
    candidates = [r for r in rows if r["label"] == "UNLABELED"
                  and (not allowed or r["session"] in allowed)]
    print(f"\n{len(candidates)} clip(s) still need labels.")
    if not candidates:
        return rows
    # winsound plays a .wav file synchronously on Windows. No extra pip package.
    if os.name == "nt":
        import winsound
    else:
        print("Audio playback is configured for Windows. Open the printed WAV file manually.")
    for i, row in enumerate(candidates, 1):
        path = Path(row["wav_path"])
        if not path.exists():
            print(f"Missing: {path}")
            continue
        while True:
            print(f"\n[{i}/{len(candidates)}] {row['session']} | {row['clip_id']}")
            try:
                if os.name == "nt":
                    winsound.PlaySound(str(path), winsound.SND_FILENAME)
                else:
                    print(path)
            except Exception as exc:
                print(f"Could not play automatically: {exc}\nOpen: {path}")
            answer = input("m=music, s=speech, e=excluded, r=replay, k=skip, q=save/quit: ").strip().lower()
            if answer == "r":
                continue
            if answer == "q":
                print("Saved. Run again later to continue.")
                return rows
            if answer == "k" or answer not in LABELS:
                break
            label = LABELS[answer]
            try:
                destination = save_labeled_wav(path, row, label)
            except ValueError as exc:
                print(f"EXPORT CONFLICT: {exc}")
                print("This clip was not relabelled. Check the existing class folders.")
                break
            # The class label and exported file path are BOTH saved immediately.
            row["label"] = label
            row["wav_path"] = str(destination)
            save_csv(rows)
            break
    return rows


# =============================================================
# 11. PROGRESS TABLE -- COUNTS BY TRAIN / TEST
# =============================================================

def summary(rows):
    """Print counts without using test samples to increase training totals.

    TEST/HELDOUT = new broadcasts from Station A.
    TEST/UNSEEN = Station B, not used to train the classifier.
    QUALITY antenna recordings are not labelled for machine learning.
    """
    print("\nSplit     Test type   MUSIC  SPEECH  EXCLUDED  UNLABELED")
    for split, test_type in [("TRAIN", ""), ("TEST", "HELDOUT"), ("TEST", "UNSEEN")]:
        data = [r for r in rows if r["split"] == split and r["test_type"] == test_type]
        c = Counter(r["label"] for r in data)
        print(f"{split:9} {test_type:10} {c['MUSIC']:5} {c['SPEECH']:7} {c['EXCLUDED']:9} {c['UNLABELED']:11}")
    checks = read_csv(CHECKS_CSV)
    for sess in ("A_P1", "A_P2", "A_P3"):
        values = [float(r["cnr_est_db"]) for r in checks
                  if r.get("session") == sess and r.get("cnr_est_db")]
        if values:
            print(f"Antenna {sess}: estimated CNR {np.mean(values):.1f} dB ({len(values)} files)")
    print(f"\nSaved WAVs: {CLASS_OUT}")
    print(f"Receiver plots and CSV: {OUT}")
    print("Train from MUSIC/TRAIN and SPEECH/TRAIN; do not train on TEST or EXCLUDED.")
    print("Held-out and unseen tests are distinguished in python_processing/dataset.csv.")


# =============================================================
# 12. RUN ORDER -- YOU NORMALLY DO NOT NEED TO EDIT BELOW THIS
# =============================================================

def main():
    """Check paths; then run the requested MODE, followed by a count summary."""
    if not ROOT.exists():
        raise FileNotFoundError(f"Recording folder does not exist: {ROOT}")
    for label in ["MUSIC", "SPEECH", "EXCLUDED"]:
        for split in ["TRAIN", "TEST"]:
            (CLASS_OUT / label / split).mkdir(parents=True, exist_ok=True)
    # Load earlier Python labels so rerunning the file does not erase them.
    rows = read_csv(DATASET_CSV)
    if MODE in ("all", "process"):
        rows = record_sessions(rows)
    if MODE in ("all", "label"):
        rows = label_clips(rows)
    if MODE not in ("all", "process", "label", "summary"):
        raise ValueError("MODE must be all, process, label or summary")
    summary(rows)


# Only start processing when this file is run directly with Python.
if __name__ == "__main__":
    main()
