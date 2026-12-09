"""GNU Radio reference receiver: the same HackRF .bin through GNU Radio's own FM blocks.

Run it with the Python that has GNU Radio (radioconda on the Mac):

    ~/radioconda/bin/python gnuradio/wbfm_reference.py outputs/live/live_106.2MHz_130215.bin outputs/live/live_89.0MHz_121537.bin

Then compare with our receiver (any Python):

    python3 compare_gnuradio.py

Flowgraph (the same blocks you place in GNU Radio Companion):

  File Source (byte) -> IChar To Complex -> Frequency Xlating FIR Filter (centre +250 kHz, low-pass, decimate 4)
     2 MS/s 8-bit I/Q      (scale 128)           -> 500 kS/s complex baseband, station at 0 Hz
        |-> Quadrature Demod (gain 500e3 / (2 pi 75e3))           -> MPX (500 kS/s)      -> <stem>_gr_mpx.f32
        |-> WBFM Receive (quad 500e3, audio decimation 10)        -> audio 50 kHz, 75 us -> <stem>_gr_wbfm75.f32
        |-> FM Demod (500e3, /10, dev 75e3, 15/16 kHz, tau 50 us) -> audio 50 kHz, 50 us -> <stem>_gr_fm50.f32

WBFM Receive has its de-emphasis fixed at 75 us (the US standard); Pakistan uses 50 us like
our receiver, so FM Demod with tau = 50 us is the like-for-like reference.
Outputs go to outputs/gnuradio/ (raw float32 files, plus WAVs to listen to).
"""
import json, math, sys, time, wave
from pathlib import Path

import numpy as np

try:
    from gnuradio import gr, blocks, analog, filter
    from gnuradio.filter import firdes
except ImportError:
    sys.exit("GNU Radio isn't available in this Python. Run it with radioconda's Python, e.g.\n"
             "  ~/radioconda/bin/python gnuradio/wbfm_reference.py <file.bin>")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "gnuradio"

FS_IQ = 2_000_000       # HackRF sample rate
OFFSET = 250_000        # station sits 250 kHz above the HackRF centre (centre = station - 250 kHz)
DECIM = 4               # 2 MS/s -> 500 kS/s
QUAD = FS_IQ // DECIM   # 500 kS/s
AUDIO_DECIM = 10        # 500 kS/s -> 50 kHz audio
DEV = 75_000            # broadcast FM peak deviation
CHAN_CUTOFF = 120_000   # channel filter (GNU Radio's usual WBFM design: Hamming low-pass)
CHAN_TW = 20_000


class Reference(gr.top_block):
    def __init__(self, path, stem):
        gr.top_block.__init__(self, "wbfm_reference")
        src = blocks.file_source(gr.sizeof_char, str(path), False)
        to_c = blocks.interleaved_char_to_complex(False, 128.0)
        taps = firdes.low_pass(1.0, FS_IQ, CHAN_CUTOFF, CHAN_TW)
        self.ntaps = len(taps)
        xlate = filter.freq_xlating_fir_filter_ccf(DECIM, taps, OFFSET, FS_IQ)
        quad = analog.quadrature_demod_cf(QUAD / (2 * math.pi * DEV))
        wbfm = analog.wfm_rcv(quad_rate=QUAD, audio_decimation=AUDIO_DECIM)
        fm50 = analog.fm_demod_cf(channel_rate=QUAD, audio_decim=AUDIO_DECIM, deviation=DEV,
                                  audio_pass=15_000, audio_stop=16_000, gain=1.0, tau=50e-6)
        sinks = {}
        for name in ("mpx", "wbfm75", "fm50"):
            sinks[name] = blocks.file_sink(gr.sizeof_float, str(OUT / f"{stem}_gr_{name}.f32"), False)
            sinks[name].set_unbuffered(False)
        self.connect(src, to_c, xlate)
        self.connect(xlate, quad, sinks["mpx"])
        self.connect(xlate, wbfm, sinks["wbfm75"])
        self.connect(xlate, fm50, sinks["fm50"])


def to_wav(f32, wav, fs):
    x = np.fromfile(f32, dtype=np.float32)
    x = x / (np.max(np.abs(x)) + 1e-12) * 0.9
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(int(fs))
        w.writeframes((x * 32767).astype("<i2").tobytes())


def main():
    files = [Path(a) for a in sys.argv[1:]]
    if not files:
        sys.exit(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(gnuradio_version=gr.version(), fs_iq=FS_IQ, offset_hz=OFFSET, quad_rate=QUAD, audio_rate=QUAD // AUDIO_DECIM,
                deviation_hz=DEV, channel_filter=f"Hamming low-pass, cut-off {CHAN_CUTOFF // 1000} kHz, transition {CHAN_TW // 1000} kHz",
                files=[])
    print(f"GNU Radio {gr.version()}")
    for f in files:
        if not f.exists():
            print(f"  not found: {f}"); continue
        stem = f.stem
        t = time.time()
        tb = Reference(f, stem)
        tb.run()                                   # stops by itself at the end of the file
        n = {k: (OUT / f"{stem}_gr_{k}.f32").stat().st_size // 4 for k in ("mpx", "wbfm75", "fm50")}
        for k in ("wbfm75", "fm50"):
            to_wav(OUT / f"{stem}_gr_{k}.f32", OUT / f"{stem}_gr_{k}.wav", QUAD / AUDIO_DECIM)
        print(f"  {f.name}: {tb.ntaps}-tap channel filter, {n['mpx'] / QUAD:.2f} s of MPX, "
              f"{n['wbfm75'] / (QUAD / AUDIO_DECIM):.2f} s of audio  ({time.time() - t:.1f} s)")
        meta["files"].append(dict(bin=str(f), stem=stem, channel_taps=tb.ntaps, samples=n))
    (OUT / "gnuradio_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Done. Outputs in {OUT}. Next: python3 compare_gnuradio.py")


if __name__ == "__main__":
    main()
