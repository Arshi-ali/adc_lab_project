"""A software FM transmitter: the mirror image of receiver.py.

We only have the 3 s clips as audio, not as radio signals, so to put them through
the CNR test we broadcast them again in software, the way an FM station does:

  audio (16 kHz) -> 500 kS/s -> 50 us PRE-emphasis (exact inverse of the receiver's de-emphasis)
  -> keep 0-15 kHz -> limit the peaks -> MPX = 90 % audio + 10 % 19 kHz pilot
  -> 2 MS/s -> FM: frequency = 75 kHz x MPX -> carrier at +250 kHz (where a real station
     sits in our HackRF captures) -> 8-bit I/Q like the HackRF

Then cnr.add_noise() makes the reception as bad as we want and receiver.demodulate()
takes it back to audio. Mono only: the clips are mono, and our receiver only uses the
0-15 kHz (L+R) part anyway.
"""
import numpy as np
from scipy import signal

from .receiver import FS_IQ, FS_MPX

DEV_HZ = 75_000          # peak deviation of broadcast FM
PILOT = 0.10             # pilot = 10 % of the deviation (standard: 8-10 %)
AUDIO = 0.90             # audio peaks = 90 % (the rest is the pilot)


def mpx(audio16):
    """16 kHz mono audio -> MPX at 500 kS/s, peak about 1 (= 75 kHz deviation)."""
    x = np.asarray(audio16, float)
    x = signal.resample_poly(x, 125, 4)                               # 16 k -> 500 k
    a = np.exp(-1 / (FS_MPX * 50e-6))
    x = signal.lfilter([1, -a], [1 - a], x)                           # pre-emphasis (inverse of de-emphasis)
    x = signal.fftconvolve(x, signal.firwin(601, 15_000, fs=FS_MPX, window=("kaiser", 8)), mode="same")
    x = x / (np.percentile(np.abs(x), 99.9) + 1e-12)                  # loud parts at full deviation
    x = np.tanh(1.5 * x) / np.tanh(1.5)                               # soft limiter, like a station's processor
    t = np.arange(x.size) / FS_MPX
    return AUDIO * x + PILOT * np.sin(2 * np.pi * 19_000 * t)


def transmit(audio16, offset_hz=250_000, level=0.3, seed=0):
    """16 kHz audio -> complex I/Q at 2 MS/s, quantised to 8 bits like a HackRF capture."""
    m = signal.resample_poly(mpx(audio16), 4, 1)                      # 500 k -> 2 M
    n = np.arange(m.size)
    phase = 2 * np.pi * (offset_hz * n / FS_IQ + DEV_HZ * np.cumsum(m) / FS_IQ)
    iq = level * np.exp(1j * phase)
    # HackRF stores 8-bit I and Q: round to the nearest step (the tiny rounding noise is
    # far below the noise we add, so the clean CNR is about 60 dB)
    q = lambda v: np.round(v * 128) / 128
    rng = np.random.default_rng(seed)
    dither = (rng.random(iq.size) - 0.5 + 1j * (rng.random(iq.size) - 0.5)) / 128
    return (q(iq.real + dither.real) + 1j * q(iq.imag + dither.imag)).astype(np.complex64)


def loopback(audio16, pad_s=0.5, offset_hz=250_000, noise_fn=None):
    """Clip -> transmitter -> (optional noise) -> our receiver -> 16 kHz clip of the same length.
    The clip is padded with mirrored audio on both sides so filter edges don't touch it.
    Returns (audio16 out, mpx, iq)."""
    from .receiver import demodulate
    x = np.asarray(audio16, float)
    p = int(16_000 * pad_s)
    xp = np.r_[x[p:0:-1], x, x[-2:-p - 2:-1]]
    iq = transmit(xp, offset_hz)
    if noise_fn is not None:
        iq = noise_fn(iq)
    m, a48 = demodulate(iq, offset_hz)
    a16 = signal.resample_poly(a48, 1, 3)
    return a16[p:p + x.size], m, iq
