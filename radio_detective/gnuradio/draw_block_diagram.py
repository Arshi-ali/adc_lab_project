import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(15, 7.6))
ax.set_xlim(0, 150); ax.set_ylim(0, 76); ax.axis("off")
INK = "#26324a"; BLUE = "#4a8df6"; AMBER = "#f5a524"; GREY = "#8d97ad"; RED = "#ef5b5b"


def box(x, y, w, h, title, sub="", fc="#ffffff", ec=INK, tc=INK, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2 + (1.4 if sub else 0), title, ha="center", va="center", fontsize=fs, color=tc, weight="bold")
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=7.6, color=tc)


def arrow(x1, y1, x2, y2, c=INK, label="", lx=0, ly=1.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color=c, lw=1.4,
                                 connectionstyle="arc3,rad=0"))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", fontsize=7, color=GREY)


# source
box(2, 33, 15, 10, "HackRF .bin", "2 MS/s, 8-bit I/Q\nstation at +250 kHz", fc="#f3f5f9")
# lanes
ax.text(22, 72, "OUR RECEIVER (Python, detective/receiver.py)", fontsize=10.5, color=INK, weight="bold")
ax.text(22, 45.5, "GNU RADIO REFERENCE (gnuradio/wbfm_reference.py, same blocks as in GNU Radio Companion)", fontsize=10.5, color=BLUE, weight="bold")

Y1 = 58; H = 10; W = 16
ours = [("Shift to 0 Hz", "x e^(-j2π·250k·t)"), ("Channel filter", "255-tap Kaiser,\n130 kHz, ÷4"), ("Discriminator", "angle(x[n]x*[n-1])\n→ MPX 500 kS/s"),
        ("Audio low-pass", "16 kHz"), ("De-emphasis", "50 µs"), ("Resample", "500k → 48 kHz")]
x = 22
for i, (t, s) in enumerate(ours):
    box(x, Y1, W, H, t, s)
    if i:
        arrow(x - 3, Y1 + H / 2, x - 0.4, Y1 + H / 2)
    x += W + 3
arrow(17.4, 41, 21.6, Y1 + 3)
box(x, Y1, 13, H, "our audio", "48 kHz", fc="#eef4fe")
arrow(x - 3, Y1 + H / 2, x - 0.4, Y1 + H / 2)
our_audio_x = x + 6.5

Y2 = 20
gr_ = [("File Source", "type: byte"), ("IChar To Complex", "scale 128"), ("Freq Xlating FIR", "centre +250 kHz\nHamming 120 kHz, ÷4")]
x = 22
for i, (t, s) in enumerate(gr_):
    box(x, Y2, W, H, t, s, ec=BLUE, tc=INK)
    if i:
        arrow(x - 3, Y2 + H / 2, x - 0.4, Y2 + H / 2, c=BLUE)
    x += W + 3
arrow(17.4, 35, 21.6, Y2 + 6, c=BLUE)
xs = x
# three branches from the xlating filter
branches = [(33, "Quadrature Demod", "gain = 500k/(2π·75k)\n→ MPX", "MPX"), (20, "FM Demod", "dev 75 kHz, 15/16 kHz\nτ = 50 µs, ÷10", "50 µs"),
            (7, "WBFM Receive", "quad 500k, ÷10\n(τ fixed at 75 µs)", "75 µs")]
for yb, t, s, out in branches:
    box(xs + 3, yb, 18, 9, t, s, ec=BLUE)
    arrow(xs - 0.4, Y2 + H / 2, xs + 2.6, yb + 4.5, c=BLUE)
    box(xs + 28, yb + 1, 11, 7, "File Sink", "float32", ec=BLUE, fs=8.5)
    arrow(xs + 21.4, yb + 4.5, xs + 27.6, yb + 4.5, c=BLUE, label=out, ly=1.0)
# compare
cx = 128
box(cx, 18, 20, 30, "", fc="#fff7e8", ec=AMBER)
ax.text(cx + 10, 45, "compare_gnuradio.py", ha="center", fontsize=9.5, weight="bold", color=INK)
ax.text(cx + 10, 32, "line up in time,\nmatch the level, then:\n\n• audio correlation\n• difference SNR\n• de-emphasis vs theory\n• MPX + 19 kHz pilot\n• same model answer?", ha="center", va="center", fontsize=7.8, color=INK)
arrow(our_audio_x, Y1 - 0.4, cx + 8, 48.4, c=INK)
for yb in (33, 20, 7):
    arrow(xs + 39.4, yb + 4.5, cx - 0.4, yb + 4.5 if yb > 10 else 20, c=BLUE)
ax.text(cx + 10, 14.5, "→ dashboard, FM Receiver page", ha="center", fontsize=8, color=GREY)
ax.text(75, 0.2, "Same file in, two independent receivers out. FM Demod (50 µs) is the like-for-like reference; WBFM Receive shows GNU Radio's default (US 75 µs).",
        ha="center", fontsize=8.5, color=GREY)
fig.savefig("/home/claude/py_project/radio_detective/gnuradio/block_diagram.png", dpi=140, bbox_inches="tight", facecolor="white")
print("saved")
