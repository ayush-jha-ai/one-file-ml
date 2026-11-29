import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from random_forest import build_forest, predict

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same animals as random_forest.py)
    x_train = np.array([[4.0, 5.0], [6.0, 9.0], [7.0, 10.0], [5.0, 13.0], [33.0, 7.0], [25.0, 8.0]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = cat, 1 = dog
    x_new = np.array([6.0, 12.0])

    # Build the same forest as random_forest.py, but with more trees to watch
    number_of_trees = 30
    forest = build_forest(x_train, y_train, number_of_trees, 2, np.random.default_rng(0))

    # Work out every tree's answer everywhere on the picture
    weights = np.linspace(0, 36, 120)
    ears = np.linspace(3, 15, 80)
    tree_maps = []
    for tree in forest:
        answers = np.zeros((ears.shape[0], weights.shape[0]))
        for r in range(ears.shape[0]):
            for c in range(weights.shape[0]):
                answers[r, c] = predict(tree, np.array([weights[c], ears[r]]))
        tree_maps.append(answers)

    ps.apply()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    image = ax.imshow(tree_maps[0], extent=(0, 36, 3, 15), origin="lower", aspect="auto",
                      cmap="RdBu_r", vmin=-0.2, vmax=1.2)
    ax.scatter(x_train[y_train == 0, 0], x_train[y_train == 0, 1], s=160, color=ps.BLUE,
               edgecolor=ps.SURFACE, zorder=3, label="cat")
    ax.scatter(x_train[y_train == 1, 0], x_train[y_train == 1, 1], s=160, color=ps.ORANGE,
               edgecolor=ps.SURFACE, zorder=3, label="dog")
    ax.scatter([x_new[0]], [x_new[1]], s=300, marker="*", color=ps.INK, zorder=4, label="new animal")
    ax.set(xlabel="weight (kg)", ylabel="ear length (cm)")
    ax.legend(loc="upper right", fontsize=12)
    ax.grid(False)
    caption = fig.text(0.02, 0.94, "", fontsize=16)
    frames_each = 3

    def draw_frame(frame):
        t = frame // frames_each + 1
        share = np.zeros_like(tree_maps[0])
        for i in range(t):
            share += tree_maps[i]
        share *= 1/t
        image.set_data(share)
        dog_votes = 0
        for i in range(t):
            dog_votes += predict(forest[i], x_new)
        caption.set_text(f"{t:>2} tree{'s' if t > 1 else ' '} (redder = more trees say dog)    "
                         f"new animal: {dog_votes} dog, {t - dog_votes} cat")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.85)
    n_frames = number_of_trees * frames_each
    animation = FuncAnimation(fig, draw_frame, frames=n_frames)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), n_frames)


if __name__ == "__main__":
    main()
