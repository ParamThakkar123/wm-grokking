"""Overview figure for the paper: the context, the habitual step and the two
kinds of swaps, drawn from the exact push-world rule.

    python -m wm_grokking.overview_figure [--out results/paper]

Writes fig_overview.pdf and fig_overview.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from wm_grokking.envs import pushworld as P

LEVEL = [
    "#######",
    "# .   #",
    "# $   #",
    "#@    #",
    "#   # #",
    "#######",
]
HABIT = "#d6604d"


def draw(ax, grid, title, trail=(), habit_at=None, arrow=None):
    h, w = grid.shape
    for r in range(h):
        for c in range(w):
            v = grid[r, c]
            face = "#4d4d4d" if v == P.WALL else "white"
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=face, edgecolor="#d9d9d9", lw=0.5))
            if v in (P.TARGET, P.BOX_T, P.AGENT_T):
                ax.add_patch(Rectangle((c + 0.12, r + 0.12), 0.76, 0.76, fill=False, edgecolor="#1b7837", lw=1.5))
            if v in (P.BOX, P.BOX_T):
                ax.add_patch(Rectangle((c + 0.2, r + 0.2), 0.6, 0.6, facecolor="#e08214", edgecolor="none"))
    for i, (r, c) in enumerate(trail):
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.3, facecolor="#2166ac", alpha=0.15 + 0.15 * i, edgecolor="none"))
    ar, ac = (int(x[0]) for x in P.agent_positions(grid[None]))
    ax.add_patch(Circle((ac + 0.5, ar + 0.5), 0.32, facecolor="#2166ac", edgecolor="none"))
    if habit_at is not None:
        r, c = habit_at
        ax.add_patch(Circle((c + 0.5, r + 0.5), 0.36, fill=False, edgecolor=HABIT, lw=1.8, ls="--"))
    if arrow is not None:
        (r0, c0), (r1, c1) = arrow
        ax.add_patch(Circle((c0 + 0.5, r0 + 0.5), 0.3, facecolor="#2166ac", alpha=0.25, edgecolor="none"))
        ax.add_patch(FancyArrowPatch((c0 + 0.5, r0 + 0.5), (c1 + 0.5, r1 + 0.5), arrowstyle="-|>",
                                     mutation_scale=10, color="black", lw=1.4, shrinkA=0, shrinkB=9))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.5)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/paper")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    frames = [P.parse_level(LEVEL)]
    for _ in range(3):
        frames.append(P.transition(frames[-1], P.RIGHT))
    now = frames[-1]
    trail = [tuple(int(x[0]) for x in P.agent_positions(f[None])) for f in frames[:-1]]
    pos = tuple(int(x[0]) for x in P.agent_positions(now[None]))
    habit = P.transition(now, P.RIGHT)
    up = P.transition(now, P.UP)
    down = P.transition(now, P.DOWN)
    habit_pos = tuple(int(x[0]) for x in P.agent_positions(habit[None]))
    up_pos = tuple(int(x[0]) for x in P.agent_positions(up[None]))
    assert (down == now).all(), "the down move must be blocked"
    assert habit_pos != pos and up_pos != pos

    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.0))
    draw(axes[0], now, "context: last $K=4$ frames\n(agent heading right)", trail=trail)
    draw(axes[1], habit, "habitual step: $a_t=$ right\n(held-out data)", arrow=(pos, habit_pos))
    draw(axes[2], up, "moving swap: $a'=$ up\ntruth vs. habit (dashed)", habit_at=habit_pos,
         arrow=(pos, up_pos))
    draw(axes[3], down, "blocked swap: $a'=$ down\ntruth: nothing moves", habit_at=habit_pos)
    fig.tight_layout(w_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_overview.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'fig_overview.pdf'}")


if __name__ == "__main__":
    main()
