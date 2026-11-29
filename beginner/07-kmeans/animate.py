import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from kmeans import assign_clusters, move_centroids
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same sweets as kmeans.py)
    x_train = np.array([[1.0, 1.0], [1.5, 2.0], [1.0, 1.5], [5.0, 6.0], [5.5, 5.0], [6.0, 6.0]])   #features
    centroids = np.array([[1.0, 1.0], [1.5, 2.0]])

    # Record each half-step: first colour the sweets, then move the centroids
    stages = [(centroids.copy(), None, "start: two guesses for the middles")]
    for round_number in range(1, 4):
        idx = assign_clusters(x_train, centroids)
        stages.append((centroids.copy(), idx, f"round {round_number}: give each sweet to its closest middle"))
        centroids = move_centroids(x_train, idx, 2)
        stages.append((centroids.copy(), idx, f"round {round_number}: move each middle to the centre of its group"))
    frames_each = 12

    ps.apply()
    colours = [ps.BLUE, ps.ORANGE]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    dots = ax.scatter(x_train[:, 0], x_train[:, 1], s=160, color=ps.INK_2, zorder=3)
    middles = ax.scatter([], [], s=420, marker="X", edgecolor=ps.INK, linewidth=1.5, zorder=4)
    ax.set(xlim=(0, 7), ylim=(0, 7), xlabel="width (cm)", ylabel="length (cm)", aspect="equal")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        centroids, idx, text = stages[frame // frames_each]
        if idx is None:
            dots.set_color(ps.INK_2)
        else:
            point_colours = []
            for i in range(x_train.shape[0]):
                point_colours.append(colours[idx[i]])
            dots.set_color(point_colours)
        middles.set_offsets(centroids)
        middles.set_facecolor(colours)
        caption.set_text(text)

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.85)
    n_frames = len(stages) * frames_each
    animation = FuncAnimation(fig, draw_frame, frames=n_frames)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), n_frames)


if __name__ == "__main__":
    main()
