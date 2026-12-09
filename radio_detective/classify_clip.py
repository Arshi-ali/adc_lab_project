"""Demo: label any WAV file in 3 s pieces with the trained VGGish model.

    python classify_clip.py path/to/file.wav            (add --no-unsure to always answer)

Needs outputs/vggish_model.npz (made by run_all.py) and torch (for VGGish).
"""
import sys
import numpy as np

from detective import config, vggish, unsure
from detective.data import read_clip
from detective.model import predict_proba


def main():
    if len(sys.argv) < 2:
        print(__doc__); return
    z = np.load(config.OUTPUT_DIR / "vggish_model.npz")
    m = dict(mu=z["mu"], sd=z["sd"], b=z["b"])
    band = float(z["unsure_d"]) if "unsure_d" in z and "--no-unsure" not in sys.argv else 0.0
    net = vggish.load()
    x = read_clip(sys.argv[1])
    if band:
        print(f"UNSURE when P(speech) is between {0.5 - band:.2f} and {0.5 + band:.2f}")
    L = config.FS * config.CLIP_SECONDS
    n = max(1, len(x) // L)                      # a leftover bit shorter than 3 s is skipped
    print(sys.argv[1])
    for k in range(n):
        seg = x[k * L:(k + 1) * L]
        p = float(predict_proba(m, vggish.clip_embedding(net, seg)[None, :])[0])
        print(f"  {3 * k:5.1f} - {3 * k + len(seg) / config.FS:5.1f} s : {unsure.label(p, band):6s}  (P(speech) = {p:.2f})")


if __name__ == "__main__":
    main()
