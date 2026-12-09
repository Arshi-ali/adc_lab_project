"""Noisy copies of training clips, so the model learns that hiss is not a clue.

FM receiver noise after the discriminator has a PSD that grows like f^2.
The 50 us de-emphasis filter (f0 = 1/(2*pi*50e-6) = 3183 Hz) then flattens the top,
so the noise amplitude shape is |H(f)| = f / sqrt(1 + (f/f0)^2).
"""
import numpy as np


def fm_noise(n, rng, fs=16000):
    W = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    H = f / np.sqrt(1 + (f / 3183.1) ** 2)
    H[0] = 0
    return np.fft.irfft(W * H, n)


def noisy_copies(x, rng, n_copies=2, snr_range=(0, 20)):
    """First copy gets FM-shaped hiss, the second white noise, at a random SNR in dB."""
    x = np.asarray(x, float).ravel()
    x = x / np.sqrt(np.mean(x ** 2)) * 0.1
    out = []
    for k in range(n_copies):
        snr = rng.uniform(*snr_range)
        nz = fm_noise(len(x), rng) if k % 2 == 0 else rng.standard_normal(len(x))
        nz = nz / np.sqrt(np.mean(nz ** 2)) * 0.1 * 10 ** (-snr / 20)
        y = x + nz
        if np.max(np.abs(y)) > 0.99:
            y = y / np.max(np.abs(y)) * 0.9
        out.append(y)
    return out
