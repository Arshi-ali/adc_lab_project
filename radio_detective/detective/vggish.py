"""VGGish: a network Google trained on millions of YouTube sounds (AudioSet).

We don't train it. We only use it to turn each 0.96 s of audio into 128 numbers
(an "embedding") that already capture what the sound is like. Our own small model
(logistic regression) is then trained on these numbers. This is transfer learning.

Preprocessing follows Google's mel_features.py / vggish_input.py exactly:
25 ms Hann frames every 10 ms, 64 mel bands (125-7500 Hz), log(mel + 0.01),
96 frames (0.96 s) per patch.
"""
import urllib.request
import numpy as np, torch, torch.nn as nn
from . import config

def _hz2mel(f): return 1127.0 * np.log(1.0 + f / 700.0)

def _mel_matrix(nmel=64, nbins=257, fs=16000, lo=125.0, hi=7500.0):
    bins_mel = _hz2mel(np.linspace(0.0, fs / 2, nbins))
    edges = np.linspace(_hz2mel(lo), _hz2mel(hi), nmel + 2)
    W = np.empty((nbins, nmel))
    for i in range(nmel):
        l, c, u = edges[i:i + 3]
        W[:, i] = np.maximum(0.0, np.minimum((bins_mel - l) / (c - l), (u - bins_mel) / (u - c)))
    W[0, :] = 0.0
    return W

MEL = _mel_matrix()

def log_mel(x):
    x = np.asarray(x, float).ravel()
    win, hop, nfft = 400, 160, 512
    nf = 1 + (len(x) - win) // hop
    fr = x[np.arange(win)[None, :] + hop * np.arange(nf)[:, None]]
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    spec = np.abs(np.fft.rfft(fr * w, nfft))
    return np.log(spec @ MEL + 0.01)                      # nf x 64

def examples(x):
    lm = log_mel(x)
    n = 1 + (lm.shape[0] - 96) // 96
    return np.stack([lm[i * 96:(i + 1) * 96] for i in range(n)])   # n x 96 x 64

class VGGish(nn.Module):
    def __init__(self):
        super().__init__()
        L = []; c_in = 1
        for v in [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M']:
            if v == 'M': L.append(nn.MaxPool2d(2, 2))
            else: L += [nn.Conv2d(c_in, v, 3, padding=1), nn.ReLU(True)]; c_in = v
        self.features = nn.Sequential(*L)
        self.embeddings = nn.Sequential(nn.Linear(512 * 4 * 6, 4096), nn.ReLU(True),
                                        nn.Linear(4096, 4096), nn.ReLU(True), nn.Linear(4096, 128))
    def forward(self, x):
        x = self.features(x)
        x = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), -1)   # TF (NHWC) flatten order
        return self.embeddings(x)

def download_weights():
    path = config.VGGISH_FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading VGGish weights (about 280 MB) to {path} ...")
        urllib.request.urlretrieve(config.VGGISH_URL, str(path))
    return path


def load(path=None):
    path = path or download_weights()
    m = VGGish(); sd = torch.load(str(path), map_location='cpu', weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.startswith('pproc')}
    m.load_state_dict(sd); m.eval(); return m

@torch.no_grad()
def embed(model, x):
    e = torch.from_numpy(examples(x)).float()[:, None]
    return model(e).numpy()                                # n x 128


def clip_embedding(model, x, normalize=True):
    """3 s clip -> 128 numbers: same loudness, VGGish on each 0.96 s patch, ReLU, average."""
    x = np.asarray(x, float).ravel()
    if normalize:
        x = x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 0.1
    return np.maximum(embed(model, x), 0).mean(axis=0)
