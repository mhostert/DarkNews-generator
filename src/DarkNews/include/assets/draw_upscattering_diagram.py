#!/usr/bin/env python3
"""Draw the process DarkNews simulates: nu A -> N A through a Z', followed by N -> nu e+ e- downstream.

Run from any directory:

    python draw_upscattering_diagram.py

It writes upscattering_diagram.svg and upscattering_diagram.png next to this script. It needs numpy and
matplotlib, and uses LaTeX for the labels if it is installed.
"""

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

# colors of the DarkNews logo
SM = "#555555"  # Standard Model fermions
HNL = "#eb539f"  # heavy neutral lepton
MEDIATOR = "#479ec1"  # Z'
NUCLEUS = "#888888"

LW = 2.0


def line(ax, start, end, color=SM, lw=LW, double=False, gap=0.05):
    """A straight line, or two parallel lines separated by gap."""
    (x0, y0), (x1, y1) = start, end
    if not double:
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round")
        return
    length = np.hypot(x1 - x0, y1 - y0)
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length
    for s in (-1, 1):
        ax.plot([x0 + s * gap * nx, x1 + s * gap * nx], [y0 + s * gap * ny, y1 + s * gap * ny], color=color, lw=lw, solid_capstyle="butt")


def boson(ax, start, end, color=MEDIATOR, lw=LW, waves=5, amplitude=0.09):
    """A wavy vector-boson line."""
    (x0, y0), (x1, y1) = start, end
    length = np.hypot(x1 - x0, y1 - y0)
    s = np.linspace(0, 1, 400)
    wiggle = amplitude * np.sin(2 * np.pi * waves * s)
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length
    ax.plot(x0 + s * (x1 - x0) + wiggle * nx, y0 + s * (y1 - y0) + wiggle * ny, color=color, lw=lw)


def blob(ax, xy, radius=0.16):
    """An effective vertex: a hatched circle."""
    ax.add_patch(Circle(xy, radius, fc="white", ec="k", lw=1.4, hatch="//////", zorder=5))


def main():
    # LaTeX for the labels, if it is installed. Otherwise matplotlib's mathtext renders the same strings.
    if shutil.which("latex"):
        plt.rcParams.update({"text.usetex": True, "font.family": "serif", "hatch.linewidth": 1.0})
    fig, ax = plt.subplots(figsize=(7.2, 3.4))

    # coordinates of the vertices
    production, recoil = (2.0, 2.0), (2.0, 0.4)
    decay, pair = (6.6, 2.0), (7.3, 0.9)

    # production: nu A -> N A
    line(ax, (0.3, 2.75), production)
    line(ax, (0.2, 0.4), (3.8, 0.4), color=NUCLEUS, double=True)
    boson(ax, production, recoil, waves=4)

    # propagation of N
    line(ax, production, decay, color=HNL, lw=LW * 1.4)

    # decay: N -> nu e+ e-
    line(ax, decay, (8.3, 2.75))
    boson(ax, decay, pair, waves=3)
    line(ax, pair, (8.9, 1.35))  # e-
    line(ax, pair, (8.9, 0.15))  # e+

    blob(ax, recoil)

    # labels
    fs = 17
    ax.text(0.15, 2.75, r"$\nu_\mu$", fontsize=fs, ha="right", va="center", color=SM)
    ax.text(0.1, 0.4, r"$A$", fontsize=fs, ha="right", va="center", color=NUCLEUS)
    ax.text(3.9, 0.4, r"$A$", fontsize=fs, ha="left", va="center", color=NUCLEUS)
    ax.text(4.3, 2.12, r"$N$", fontsize=fs + 1, ha="center", va="bottom", color=HNL)
    ax.text(8.4, 2.75, r"$\nu$", fontsize=fs, ha="left", va="center", color=SM)
    ax.text(1.72, 1.2, r"$Z^\prime$", fontsize=fs, ha="right", va="center", color=MEDIATOR)
    ax.text(6.72, 1.3, r"$Z^\prime$", fontsize=fs, ha="right", va="center", color=MEDIATOR)
    ax.text(9.0, 1.35, r"$e^-$", fontsize=fs, ha="left", va="center", color=SM)
    ax.text(9.0, 0.15, r"$e^+$", fontsize=fs, ha="left", va="center", color=SM)

    ax.set_xlim(-0.4, 9.6)
    ax.set_ylim(-0.1, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")

    here = Path(__file__).resolve().parent
    for ext in ("svg", "png"):
        fig.savefig(here / f"upscattering_diagram.{ext}", bbox_inches="tight", dpi=200, transparent=False, facecolor="white")
    print(f"wrote {here / 'upscattering_diagram.svg'} and .png")


if __name__ == "__main__":
    main()
