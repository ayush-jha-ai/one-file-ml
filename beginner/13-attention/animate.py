import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from attention import attention
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same snacks as attention.py)
    keys = np.array([[0.6, 0.9], [1.0, 0.1], [0.1, 1.0], [0.1, 0.0]])
    values = np.array([52.0, 535.0, 536.0, 40.0])
    names = ["apple", "chocolate", "crisps", "soup"]

    # The query turns slowly from "crunchy" to "sweet", and gets stronger as it goes
    n_frames = 90
    queries = []
    for f in range(n_frames):
        angle = np.radians(90 - 90 * f / (n_frames - 1))
        strength = 1 + 2 * f / (n_frames - 1)
        queries.append(strength * np.array([np.cos(angle), np.sin(angle)]))

    ps.apply()
    fig, (ax, ax_bar) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})
    ax.scatter(keys[:, 0], keys[:, 1], s=140, color=ps.INK_2, zorder=3)
    for i in range(4):
        ax.annotate(names[i], keys[i], xytext=(8, 6), textcoords="offset points", fontsize=12)
    arrow = ax.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops={"arrowstyle": "-|>", "color": ps.BLUE, "lw": 3})
    ax.set(xlim=(-0.1, 1.4), ylim=(-0.1, 1.4), aspect="equal", xlabel="how sweet", ylabel="how crunchy")
    ax.set_title("the query (what we want)", loc="left")

    bars = ax_bar.bar(names, np.zeros(4), color=ps.INK_2)
    ax_bar.set(ylim=(0, 1), ylabel="share of attention")
    ax_bar.set_axisbelow(True)
    ax_bar.set_title("shares (they add up to 1)", loc="left")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        query = queries[frame]
        output, weights, scores = attention(query, keys, values)
        tip = query / 3.2
        arrow.xy = (tip[0], tip[1])
        arrow.xyann = (0, 0)
        best = int(np.argmax(weights))
        for i in range(4):
            bars[i].set_height(weights[i])
            bars[i].set_color(ps.BLUE if i == best else ps.INK_2)
        caption.set_text(f"blended answer: {output:5.1f} calories    (mostly {names[best]})")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.82)
    animation = FuncAnimation(fig, draw_frame, frames=n_frames)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), n_frames)


if __name__ == "__main__":
    main()
