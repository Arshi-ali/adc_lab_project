"""All settings in one place. Change things here, not inside the other files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# folder that has SPEECH/, MUSIC/ and EXCLUDED/ inside it (found automatically under data/)
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = OUTPUT_DIR / "cache"
MODEL_DIR = ROOT / "models"

FS = 16000              # every clip is 16 kHz mono
CLIP_SECONDS = 3

# logistic regression: strength of the L2 penalty, picked from this list by
# leave-one-session-out on the training data only
LAMBDA_GRID = [0.1, 1, 10, 100, 1000]

# noisy copies added to every TRAINING clip (never to test clips)
N_NOISY_COPIES = 2
SNR_RANGE_DB = (0, 20)
RANDOM_SEED = 0

# Which sessions are left out: judged by how noisy the AUDIO is, the same way for every session.
# HISS_MAX_DB: hiss level in the quietest 10 % of moments of each clip (4-7 kHz energy vs the
# clip's typical level, median over the session). Good sessions are -11 to -35 dB; the three
# that sounded like hiss on 15 Nov (B_S01-B_S03) are -6 to -7 dB. Rule set from that gap.
# The 19 kHz pilot (PILOT_MIN_DB) is only a check for STEREO stations: a mono station never sends
# a pilot, so "no pilot" with clean audio means a mono station (93.0 and 105.0 MHz), not bad reception.
# (A weak stereo station hisses long before its pilot goes: at CNR 10 dB the pilot is still ~30 dB.)
HISS_MAX_DB = -10.0
PILOT_MIN_DB = 10.0
EXCLUDE_SESSIONS = ["B_S01", "B_S02", "B_S03"]
EXCLUDE_REASON = ("too much hiss: their audio hiss floor is -6 to -7 dB (good sessions are -11 dB or lower), "
                  "and they sounded like hiss when we listened")
# the stricter rule we used from 16 to 22 Nov (leave out every session without a pilot), kept for comparison
STRICT_EXCLUDE_SESSIONS = ["B_S01", "B_S02", "B_S03", "B_S04", "E_S01", "E_S03"]
# station frequency per session, from Arshi's capture log (used if data/capture_inventory.csv is missing)
# antenna position test (A_P1-A_P3, 89.0 MHz, same gains), as Arshi described them on 23 Nov
ANTENNA_POSITIONS = {"A_P1": "horizontal, lying on the floor",
                     "A_P2": "tilted about 50 degrees",
                     "A_P3": "vertical"}

SESSION_MHZ = {"A_S01": "89.0", "A_S02": "89.0", "A_P1": "89.0", "A_P2": "89.0", "A_P3": "89.0",
               "B_S01": "88.6", "B_S02": "93.0", "B_S03": "93.0", "B_S04": "93.0",
               "C_S01": "106.2", "C_S02": "93.4",
               # 22 Nov: D_S01 = Quran tilawat (assumed the same 93.4 MHz Quran station as C_S02, confirm with Arshi),
               # E_S01 / E_S03 = talk show at 105.0 MHz. No capture log yet for these.
               "D_S01": "93.4", "E_S01": "105.0", "E_S03": "105.0",
               # 23 Nov: music at 107.4 MHz (Arshi's logs; the zip name said 105 MHz)
               "E_S04": "107.4", "E_S05": "107.4"}

# noise test: FM-shaped hiss added to the TEST clips at these SNRs (dB)
NOISE_TEST_SNR_DB = [20, 10, 5, 0, -5]

VGGISH_URL = "https://github.com/harritaylor/torchvggish/releases/download/v0.1/vggish-10086976.pth"
VGGISH_FILE = MODEL_DIR / "vggish-10086976.pth"
PRECOMPUTED_EMB = ROOT / "precomputed" / "vggish_embeddings_precomputed.npz"
PRECOMPUTED_NOISE = ROOT / "precomputed" / "vggish_noise_test_precomputed.npz"

# hand-made features shown on the dashboard's Features page and in live_demo.py
# (name in handmade.py, what it measures, short label)
SHOWN_FEATURES = [
    ("logE_std", "Loudness variation (dB)", "loudness change"),
    ("zcr_std", "Zero-crossing variation", "ZCR change"),
    ("cent_mean", "Brightness, spectral centroid (Hz)", "brightness"),
    ("cent_std", "Brightness variation (Hz)", "brightness change"),
]

# UNSURE answer (detective/unsure.py). Set before looking at any results:
# aim for 95 % accuracy on the clips the model does answer, but always answer at least 80 %.
UNSURE_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
UNSURE_TARGET = 0.95
UNSURE_MIN_ANSWERED = 0.80
