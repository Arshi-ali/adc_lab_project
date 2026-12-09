"""Carrier-to-noise ratio (CNR) on raw I/Q, and adding noise to the I/Q before demodulation.

CNR here = power of our station inside a 200 kHz channel / noise power in the same 200 kHz.
  - noise floor N0 (power per Hz) = 10th percentile of the whole recorded spectrum
    (most of the 2 MHz slice is empty, so the low values are just noise)
  - station power C = everything above N0 inside offset +- 100 kHz
  CNR = C / (N0 * 200 kHz)

To pretend reception is worse, we add complex white Gaussian noise to the I/Q so that
the total noise (what was already there + what we add) gives the target CNR. The noise
is the same every run (seeded by file name + target).
"""
import zlib
import numpy as np
from scipy import signal

from .receiver import FS_IQ

B_CHANNEL = 200_000


def psd(iq, seconds=2.0):
    n = min(iq.size, int(FS_IQ * seconds))
    f, p = signal.welch(iq[:n], fs=FS_IQ, nperseg=16384, return_onesided=False, detrend=False)
    i = np.argsort(f)
    return f[i], p[i]


def measure(iq, offset_hz=250_000):
    """Returns dict(cnr_db, C, N0) for the station at offset_hz."""
    f, p = psd(iq)
    df = f[1] - f[0]
    N0 = float(np.percentile(p, 10))
    band = np.abs(f - offset_hz) <= B_CHANNEL / 2
    C = float(np.sum(np.clip(p[band] - N0, 0, None)) * df)
    return dict(cnr_db=float(10 * np.log10(C / (N0 * B_CHANNEL) + 1e-30)), C=C, N0=N0)


def add_noise(iq, target_db, name, offset_hz=250_000, m=None):
    """Noisy copy of iq at target CNR (dB). Returns (noisy iq, measured CNR after) or (None, ...)
    when the recording is already noisier than the target."""
    m = measure(iq, offset_hz) if m is None else m
    n0_total = m["C"] / (B_CHANNEL * 10 ** (target_db / 10))
    n0_add = n0_total - m["N0"]
    if n0_add <= 0:
        return None, m["cnr_db"]
    rng = np.random.default_rng(zlib.crc32(f"{name}|{target_db}".encode()))
    sigma = np.sqrt(n0_add * FS_IQ / 2)                       # per real/imag part; white over FS_IQ
    noise = (rng.standard_normal(iq.size) + 1j * rng.standard_normal(iq.size)) * sigma
    out = (iq + noise.astype(np.complex64)).astype(np.complex64)
    return out, measure(out, offset_hz)["cnr_db"]


def fm_threshold(cnrs=(30, 25, 20, 15, 12, 10, 8, 6, 4, 2), seconds=2.0, seed=0):
    """Receiver check with a known signal: FM carrier at +250 kHz, 75 kHz deviation by a
    1 kHz tone, plus noise at each CNR. Returns [(measured CNR, audio SNR of the tone)].
    Above the FM threshold the audio SNR follows the CNR 1 dB for 1 dB; below it, it falls fast."""
    from .receiver import demodulate
    n = int(FS_IQ * seconds); t = np.arange(n) / FS_IQ
    rng = np.random.default_rng(seed)
    x = 0.3 * np.exp(1j * (2 * np.pi * 250e3 * t + 75.0 * np.sin(2 * np.pi * 1e3 * t)))
    C = 0.09
    out = []
    for target in cnrs:
        s = np.sqrt(C / (B_CHANNEL * 10 ** (target / 10)) * FS_IQ / 2)
        y = (x + s * (rng.standard_normal(n) + 1j * rng.standard_normal(n))).astype(np.complex64)
        _, a = demodulate(y)
        f, p = signal.welch(a[4800:], fs=48_000, nperseg=8192)
        tone = p[(f > 950) & (f < 1050)].sum()
        noise = p[((f > 200) & (f < 900)) | ((f > 1100) & (f < 15_000))].sum()
        out.append((measure(y)["cnr_db"], float(10 * np.log10(tone / noise))))
    return out



def visible_width(iq, offset_hz=250_000, above_db=3.0):
    """How wide the station looks: the stretch around its centre where the (5 kHz smoothed)
    spectrum stays above_db over the noise floor. A 99 % power bandwidth isn't usable on our
    captures: neighbouring stations and the HackRF's spur comb sit inside any wide window.
    The weak outer sidebands hide under the noise, so this reads narrower at low CNR.
    FM is symmetric, so the narrower side is doubled: a station next door can only stretch one side."""
    f, p = psd(iq, seconds=iq.size / FS_IQ)
    N0 = float(np.percentile(p, 10))
    k = max(1, int(round(5e3 / (f[1] - f[0]))))
    ps = np.convolve(p, np.ones(k) / k, mode="same")
    th = N0 * 10 ** (above_db / 10)
    c = int(np.argmin(np.abs(f - offset_hz)))
    lo = c
    while lo > 0 and ps[lo] > th:
        lo -= 1
    hi = c
    while hi < len(ps) - 1 and ps[hi] > th:
        hi += 1
    half = min(f[c] - f[lo], f[hi] - f[c])     # FM is symmetric: use the side that a neighbour didn't stretch
    return dict(width=float(2 * half), lo=float(-half), hi=float(half), raw_lo=float(f[lo] - offset_hz), raw_hi=float(f[hi] - offset_hz),
                peak_db=float(10 * np.log10(ps[c] / N0)), f=f, p=p, N0=N0)
