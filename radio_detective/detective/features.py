"""Turns every clip into numbers once and caches them in outputs/cache/."""
import time, zlib
import numpy as np

from . import config, handmade, augment
from .data import read_clip

_NET = None


def _vggish_net():
    global _NET
    if _NET is None:
        from . import vggish
        _NET = vggish.load()
    return _NET


def handmade_features(clips):
    cache = config.CACHE_DIR / "handmade.npz"
    names = [c.file for c in clips]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["files"]) == names:
            return z["X"]
    t = time.time()
    X = np.array([handmade.clip_features(read_clip(c.path)) for c in clips])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, files=np.array(names, dtype=object))
    print(f"  hand-made features: {X.shape[0]} clips x {X.shape[1]} in {time.time() - t:.0f} s")
    return X


def vggish_features(clips):
    """Returns (clean embeddings n x 128, noisy copies n x K x 128, where they came from)."""
    cache = config.CACHE_DIR / "vggish.npz"
    names = [c.file for c in clips]
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["files"]) == names:
            return z["E"], z["EA"], str(z["source"])
    try:
        from . import vggish
        model = _vggish_net()
        t = time.time()
        rng = np.random.default_rng(config.RANDOM_SEED)
        E, EA = [], []
        for i, c in enumerate(clips):
            x = read_clip(c.path)
            E.append(vggish.clip_embedding(model, x))
            copies = augment.noisy_copies(x, rng, config.N_NOISY_COPIES, config.SNR_RANGE_DB)
            EA.append([vggish.clip_embedding(model, y, normalize=False) for y in copies])
            if (i + 1) % 100 == 0:
                print(f"  VGGish: {i + 1}/{len(clips)} clips")
        E, EA, source = np.array(E), np.array(EA), "computed with VGGish on this computer"
        print(f"  VGGish embeddings done in {time.time() - t:.0f} s")
    except Exception as err:   # no torch / no internet: use the file that came with the zip
        print(f"  couldn't run VGGish here ({err}); using the precomputed embeddings instead")
        z = np.load(config.PRECOMPUTED_EMB, allow_pickle=True)
        idx = {f: i for i, f in enumerate(z["files"])}
        missing = [n for n in names if n not in idx]
        if missing:
            raise RuntimeError(f"{len(missing)} clips are not in the precomputed file (new data?). "
                               "Install torch so VGGish can run.") from err
        sel = [idx[n] for n in names]
        E, EA, source = z["E"][sel], z["EA"][sel], "precomputed file (VGGish could not run here)"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, E=E, EA=EA, files=np.array(names, dtype=object), source=source)
    return E, EA, source


def noisy_test_clip(x, snr_db, name):
    """Test clip + FM-shaped hiss at a given SNR. The noise depends only on the clip
    name and the SNR, so every run (and every computer) gets the same noisy clip."""
    rng = np.random.default_rng(zlib.crc32(f"{name}|{snr_db}".encode()))
    x = np.asarray(x, float).ravel()
    x = x / np.sqrt(np.mean(x ** 2)) * 0.1
    nz = augment.fm_noise(len(x), rng)
    y = x + nz / np.sqrt(np.mean(nz ** 2)) * 0.1 * 10 ** (-snr_db / 20)
    return y / np.max(np.abs(y)) * 0.9 if np.max(np.abs(y)) > 0.99 else y


def noise_test_features(clips):
    """For every SNR in config.NOISE_TEST_SNR_DB: hand-made features and VGGish
    embeddings of the noisy clips. Returns (H, V, source): dicts snr -> n x d array."""
    cache = config.CACHE_DIR / "noise_test.npz"
    names = [c.file for c in clips]
    snrs = list(config.NOISE_TEST_SNR_DB)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["files"]) == names and list(z["snrs"]) == snrs:
            return ({s: z["H"][i] for i, s in enumerate(snrs)}, {s: z["V"][i] for i, s in enumerate(snrs)},
                    str(z["source"]))
    t = time.time()
    H = np.zeros((len(snrs), len(clips), len(handmade.FEATURE_NAMES)))
    V = np.zeros((len(snrs), len(clips), 128))
    try:
        from . import vggish
        net = _vggish_net(); source = "computed with VGGish on this computer"
    except Exception as err:
        net = None
        print(f"  couldn't run VGGish for the noise test ({err}); using precomputed embeddings")
        z = np.load(config.PRECOMPUTED_NOISE, allow_pickle=True)
        idx = {f: i for i, f in enumerate(z["files"])}
        zs = [list(z["snrs"]).index(s) for s in snrs]
        sel = [idx[n] for n in names]
        V = z["V"][zs][:, sel]; source = "precomputed file"
    for j, c in enumerate(clips):
        x = read_clip(c.path)
        for i, s in enumerate(snrs):
            y = noisy_test_clip(x, s, c.file)
            H[i, j] = handmade.clip_features(y)
            if net is not None:
                V[i, j] = vggish.clip_embedding(net, y, normalize=False)
        if (j + 1) % 100 == 0:
            print(f"  noise test: {j + 1}/{len(clips)} clips")
    print(f"  noise test features done in {time.time() - t:.0f} s")
    np.savez(cache, H=H, V=V, files=np.array(names, dtype=object), snrs=np.array(snrs), source=source)
    return {s: H[i] for i, s in enumerate(snrs)}, {s: V[i] for i, s in enumerate(snrs)}, source
