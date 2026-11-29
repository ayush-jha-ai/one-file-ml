import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from knn import knn_predict
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same fruits as knn.py)
    x_train = np.array([[7.0, 7.0], [7.5, 7.2], [6.8, 6.5], [5.5, 8.5], [6.0, 9.0], [5.0, 8.1]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = apple, 1 = lemon
    x_new = np.array([6.2, 7.9])
    names = ["apple", "lemon"]
    colours = [ps.ORANGE, ps.BLUE]

    # Show k = 1, 2, ... 6, each for a little while
    k_values = [1, 2, 3, 4, 5, 6]
    frames_each = 14

    ps.apply()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for label in (0, 1):
        ax.scatter(x_train[y_train == label, 0], x_train[y_train == label, 1], s=160,
                   color=colours[label], zorder=3, label=names[label])
    new_dot = ax.scatter([x_new[0]], [x_new[1]], s=260, marker="*", color=ps.INK, zorder=4,
                         label="new fruit")
    lines = [ax.plot([], [], color=ps.INK_2, lw=2)[0] for _ in range(6)]
    ax.set(xlim=(4.5, 8), ylim=(6, 9.5), xlabel="width (cm)", ylabel="height (cm)", aspect="equal")
    ax.legend(loc="upper right", fontsize=12)
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        k = k_values[frame // frames_each]
        prediction, nearest, distances = knn_predict(x_train, y_train, x_new, k)
        for j in range(6):
            if j < k:
                i = nearest[j]
                lines[j].set_data([x_new[0], x_train[i, 0]], [x_new[1], x_train[i, 1]])
            else:
                lines[j].set_data([], [])
        new_dot.set_color(colours[prediction])
        caption.set_text(f"k = {k}: the {k} closest fruit{'s' if k > 1 else ''} vote  ->  {names[prediction]}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.85)
    n_frames = len(k_values) * frames_each
    animation = FuncAnimation(fig, draw_frame, frames=n_frames)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), n_frames)


if __name__ == "__main__":
    main()
