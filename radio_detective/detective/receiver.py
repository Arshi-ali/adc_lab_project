"""Our FM receiver: raw HackRF I/Q (.bin) -> MPX -> mono audio.

Same chain and settings as receiver/ADC_FM_Process_Label_Commented.py, written
compactly so the live demo can use it:
  shift station to 0 Hz -> 255-tap channel filter (130 kHz) -> keep 1 in 4 (500 kS/s)
  -> discriminator angle(x[n] x*[n-1]) = MPX -> 16 kHz low-pass -> 50 us de-emphasis -> 48 kHz
"""
import numpy as np
from scipy import signal

FS_IQ = 2_000_000
FS_MPX = 500_000
FS_AUDIO = 48_000


def load_bin(path):
    """HackRF file: signed 8-bit I, Q, I, Q, ... -> complex numbers near [-1, 1]."""
    raw = np.fromfile(path, dtype=np.int8)
    raw = raw[: raw.size // 2 * 2]
    rail_pct = 100 * np.mean(np.abs(raw.astype(np.int16)) >= 127)      # samples stuck at the ADC limit
    level = float(np.sqrt(np.mean(raw.astype(np.float32) ** 2)))         # RMS in ADC steps (max 127)
    iq = (raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)) / 128.0
    return iq.astype(np.complex64), level, rail_pct


def demodulate(iq, offset_hz=250_000):
    """Returns (mpx at 500 kS/s, mono audio at 48 kHz)."""
    n = np.arange(iq.size)
    shifted = iq * np.exp(-2j * np.pi * offset_hz / FS_IQ * n).astype(np.complex64)   # 1. station -> 0 Hz
    taps = signal.firwin(255, 130_000, fs=FS_IQ, window=("kaiser", 8))
    chan = signal.fftconvolve(shifted, taps, mode="same")[::4]                        # 2. filter, then 1 in 4
    mpx = np.angle(chan[1:] * np.conj(chan[:-1]))                                     # 3. discriminator
    mpx = np.r_[0.0, mpx] * FS_MPX / (2 * np.pi * 75_000)                             #    (75 kHz deviation = 1)
    lp = signal.firwin(601, 16_000, fs=FS_MPX, window=("kaiser", 8))
    mono = signal.fftconvolve(mpx, lp, mode="same")                                   # 4a. keep 0-15 kHz
    a = np.exp(-1 / (FS_MPX * 50e-6))
    mono = signal.lfilter([1 - a], [1, -a], mono)                                     # 4b. 50 us de-emphasis
    audio = signal.resample_poly(mono, 12, 125)                                       # 5. 500 k -> 48 k
    audio = audio / (np.max(np.abs(audio)) + 1e-12) * 0.9
    return mpx.astype(np.float32), audio.astype(np.float32)


def pilot_db(mpx):
    """19 kHz pilot peak vs the noise beside it (16-18.5 and 19.5-22 kHz), from the first 2 s."""
    f, p = signal.welch(mpx[: FS_MPX * 2], fs=FS_MPX, nperseg=8192)
    peak = np.max(p[(f >= 18_900) & (f <= 19_100)])
    side = np.median(p[((f >= 16_000) & (f <= 18_500)) | ((f >= 19_500) & (f <= 22_000))])
    return float(10 * np.log10(peak / side)), f, p


def rf_spectrum(iq):
    f, p = signal.welch(iq[: FS_IQ], fs=FS_IQ, nperseg=16384, return_onesided=False)
    i = np.argsort(f)
    return f[i], p[i]
