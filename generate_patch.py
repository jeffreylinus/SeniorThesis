"""
Generates a printable PDF: a full US-Letter page of solid magenta.
Cut a ~120 mm diameter circle from this sheet, glue it to rigid
cardboard, and mount it on the ball.

A thin black radial line + centre dot serve as a visual rotation
reference for manual ground-truth annotation.

Usage:  python generate_patch.py
Output: ball_disc_cover.pdf   (print at 100 % scale, no margins)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages

PATCH_RGB = (255 / 255, 0 / 255, 255 / 255)  # magenta

MARKER_RGB = (0, 0, 0)  # black angle line

OUTPUT_PDF = "ball_disc_cover.pdf"

PAGE_W_IN = 8.5
PAGE_H_IN = 11.0

MARKER_LINE_LEN = 0.6
MARKER_DOT_RADIUS = 0.06
MARKER_LW = 3.0


def generate():
    fig, ax = plt.subplots(figsize=(PAGE_W_IN, PAGE_H_IN), dpi=300)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    ax.set_xlim(0, PAGE_W_IN)
    ax.set_ylim(0, PAGE_H_IN)
    ax.set_aspect("equal")
    ax.axis("off")

    ax.add_patch(mpatches.Rectangle(
        (0, 0), PAGE_W_IN, PAGE_H_IN,
        facecolor=PATCH_RGB, edgecolor="none", zorder=0,
    ))

    cx = PAGE_W_IN / 2
    cy = PAGE_H_IN / 2

    ax.annotate(
        "",
        xy=(cx, cy + MARKER_LINE_LEN),
        xytext=(cx, cy),
        arrowprops=dict(
            arrowstyle="->,head_length=0.18,head_width=0.12",
            color=MARKER_RGB, lw=MARKER_LW, shrinkA=0, shrinkB=0,
        ),
        zorder=2,
    )

    tick = MARKER_LINE_LEN * 0.30
    ax.plot(
        [cx, cx + tick], [cy, cy],
        color=MARKER_RGB, lw=MARKER_LW * 0.8,
        solid_capstyle="round", zorder=2,
    )

    ax.add_patch(mpatches.Circle(
        (cx, cy), MARKER_DOT_RADIUS,
        facecolor=MARKER_RGB, edgecolor="none", zorder=3,
    ))

    with PdfPages(OUTPUT_PDF) as pdf:
        pdf.savefig(fig, facecolor=PATCH_RGB, pad_inches=0)
    plt.close(fig)

    print(f"Saved {OUTPUT_PDF}")


if __name__ == "__main__":
    generate()
