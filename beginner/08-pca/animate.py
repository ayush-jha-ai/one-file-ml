import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from pca import centre_data, find_best_direction, project

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same children as pca.py)
    x_train = np.array([[1.30, 1.28], [1.38, 1.40], [1.42, 1.39], [1.50, 1.53], [1.25, 1.22],
                        [1.45, 1.48]])   #features
    x_centred, mean = centre_data(x_train)
    best_angle, best_direction, spread_history = find_best_direction(x_centred, 180)

    # Show the line sweeping round, two degrees per frame
    angles = list(range(0, 180, 2))

    ps.apply()
    fig, (ax, ax_spread) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})
    ax.scatter(x_centred[:, 0], x_centred[:, 1], s=110, color=ps.INK, zorder=3)
    (line,) = ax.plot([], [], color=ps.BLUE, lw=3)
    shadows = [ax.plot([], [], color=ps.ORANGE, lw=1.5)[0] for _ in range(6)]
    ax.set(xlim=(-0.2, 0.2), ylim=(-0.2, 0.2), aspect="equal", xlabel="height (centred)",
           ylabel="arm span (centred)")
    ax.set_title("project onto a line", loc="left")

    ax_spread.plot(range(180), spread_history, color=ps.BLUE, lw=1, alpha=0.25)
    (spread_line,) = ax_spread.plot([], [], color=ps.BLUE, lw=3)
    ax_spread.axvline(best_angle, color=ps.INK_2, ls="--", lw=1)
    ax_spread.text(best_angle + 3, max(spread_history) * 0.95, f"best: {best_angle} degrees", fontsize=12)
    ax_spread.set(xlim=(0, 180), ylim=(0, max(spread_history) * 1.1), xticks=range(0, 181, 45),
                  xlabel="angle of the line (degrees)", ylabel="spread along the line")
    ax_spread.set_title("the widest spread wins", loc="left")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        angle = angles[frame]
        radians = np.radians(angle)
        direction = np.array([np.cos(radians), np.sin(radians)])
        line.set_data([-0.3 * direction[0], 0.3 * direction[0]], [-0.3 * direction[1], 0.3 * direction[1]])
        positions = project(x_centred, direction)
        for i in range(6):
            foot = positions[i] * direction
            shadows[i].set_data([x_centred[i, 0], foot[0]], [x_centred[i, 1], foot[1]])
        spread_line.set_data(range(angle + 1), spread_history[: angle + 1])
        caption.set_text(f"angle {angle:>3} degrees    spread {spread_history[angle]:.4f}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(angles))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(angles))


if __name__ == "__main__":
    main()
