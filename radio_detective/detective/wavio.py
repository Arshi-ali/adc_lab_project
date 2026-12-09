"""Reads and writes WAV files. Uses soundfile if it's installed, otherwise scipy
(so the project still runs on a computer where pip can't download soundfile)."""
import numpy as np

try:
    import soundfile as _sf
except ImportError:          # no soundfile: fall back to scipy, which reads/writes plain PCM WAVs
    _sf = None


def read(path):
    """Returns (samples as float in -1..1, sample rate), like soundfile.read."""
    if _sf is not None:
        return _sf.read(str(path))
    from scipy.io import wavfile
    fs, x = wavfile.read(str(path))
    if x.dtype.kind == "i":
        x = x / float(np.iinfo(x.dtype).max + 1)
    elif x.dtype.kind == "u":            # 8-bit WAVs are unsigned
        x = (x.astype(float) - 128) / 128
    return x.astype(float), fs


def write(file, x, fs, **kw):
    """Writes 16-bit PCM. file can be a path or a BytesIO buffer."""
    if _sf is not None:
        kw.setdefault("subtype", "PCM_16")
        if not isinstance(file, (str, bytes)) and not hasattr(file, "__fspath__"):
            kw.setdefault("format", "WAV")
        return _sf.write(file, x, fs, **kw)
    from scipy.io import wavfile
    y = np.clip(np.asarray(x, float), -1, 1)
    wavfile.write(file if not hasattr(file, "__fspath__") else str(file), int(fs), (y * 32767).astype(np.int16))
