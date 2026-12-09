"""41 hand-made features per 3 s clip (version 1 of the model).

Speech is talk-pause-talk: energy goes up and down about 4 times a second, there
are lots of quiet frames, and the zero crossing rate jumps between voiced and
unvoiced sounds. Music is more continuous and steady. The features measure that,
plus 13 MFCCs (a compact description of the spectrum shape) as mean and spread.
"""
import numpy as np

FS = 16000
N = 512        # 32 ms frame
HOP = 256      # 16 ms hop
NMEL = 26
NMFCC = 13

FEATURE_NAMES = (  # order of the 41 outputs
    ['zcr_mean', 'zcr_std', 'cent_mean', 'cent_std', 'roll_mean', 'roll_std',
     'flux_mean', 'flux_std', 'flat_mean', 'flat_std', 'logE_std',
     'low_energy_ratio', 'high_zcr_ratio', 'mod4hz', 'pause_ratio']
    + ['mfcc%d_mean' % i for i in range(1, NMFCC + 1)]
    + ['mfcc%d_std' % i for i in range(1, NMFCC + 1)]
)
N_BASIC = 15


def mel_filterbank():
    nb = N // 2 + 1
    f = np.arange(nb) * FS / N
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = imel(np.linspace(mel(0), mel(FS / 2), NMEL + 2))
    H = np.zeros((NMEL, nb))
    for m in range(NMEL):
        lo, c, hi = edges[m], edges[m + 1], edges[m + 2]
        up = (f - lo) / (c - lo)
        dn = (hi - f) / (hi - c)
        H[m] = np.maximum(0, np.minimum(up, dn))
    return H


def dct_matrix():
    k = np.arange(NMFCC)[:, None]
    n = np.arange(NMEL)[None, :]
    return np.cos(np.pi * k * (n + 0.5) / NMEL)


MELFB = mel_filterbank()
DCT = dct_matrix()


def clip_features(x):
    """x = 3 s of 16 kHz audio -> 41 numbers."""
    x = np.asarray(x, float).ravel()
    x = x - x.mean()
    x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12)          # same loudness for every clip (the 93.0 MHz sessions are quieter)
    nf = 1 + (len(x) - N) // HOP
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)  # periodic Hann
    idx = np.arange(N)[:, None] + HOP * np.arange(nf)[None, :]
    F = x[idx]                                            # N x nf frames
    # time-domain frame features
    E = np.mean(F ** 2, axis=0)                           # frame energy
    s = np.sign(F); s[s == 0] = 1
    zcr = np.mean(np.abs(np.diff(s, axis=0)) / 2, axis=0)
    # spectrum
    S = np.abs(np.fft.fft(F * w[:, None], axis=0))[:N // 2 + 1]  # magnitude, 257 x nf
    P = S ** 2 + 1e-12
    f = np.arange(N // 2 + 1) * FS / N
    cent = (f @ P) / P.sum(0)
    cP = np.cumsum(P, axis=0) / P.sum(0)
    roll = f[np.argmax(cP >= 0.85, axis=0)]
    Sn = S / (S.sum(0) + 1e-12)
    flux = np.r_[0, np.sum(np.diff(Sn, axis=1) ** 2, axis=0)]
    flat = np.exp(np.mean(np.log(P), axis=0)) / np.mean(P, axis=0)
    logE = 10 * np.log10(E + 1e-12)
    # Scheirer-Slaney style rhythm/pause features
    low_energy_ratio = np.mean(E < 0.5 * E.mean())
    high_zcr_ratio = np.mean(zcr > 1.5 * zcr.mean())
    env = E - E.mean()
    M = np.abs(np.fft.fft(env)) ** 2
    fm = np.arange(nf) * (FS / HOP) / nf
    band = (fm >= 2) & (fm <= 8)
    tot = (fm > 0) & (fm <= 20)
    mod4hz = M[band].sum() / (M[tot].sum() + 1e-12)
    pause_ratio = np.mean(logE < np.percentile(logE, 95) - 20)
    # MFCC
    mfcc = DCT @ np.log(MELFB @ P + 1e-10)                # 13 x nf
    basic = [zcr.mean(), zcr.std(ddof=1), cent.mean(), cent.std(ddof=1),
             roll.mean(), roll.std(ddof=1), flux.mean(), flux.std(ddof=1),
             flat.mean(), flat.std(ddof=1), logE.std(ddof=1),
             low_energy_ratio, high_zcr_ratio, mod4hz, pause_ratio]
    return np.r_[basic, mfcc.mean(1), mfcc.std(1, ddof=1)]
