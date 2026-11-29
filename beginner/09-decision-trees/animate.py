import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from decision_tree import build_tree, predict
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same animals as decision_tree.py)
    x_train = np.array([[4.0, 5.0], [6.0, 9.0], [7.0, 10.0], [5.0, 13.0], [33.0, 7.0], [25.0, 8.0]])   #features
    y_train = np.array([0, 0, 0, 1, 1, 1])   #target value: 0 = cat, 1 = dog

    # Trees allowed 0, 1 and 2 questions
    depths = [0, 1, 2]
    texts = ["0 questions: guess the same for everyone",
             "1 question: is it heavier than 16 kg?",
             "2 questions: ...and are its ears longer than 11.5 cm?"]
    frames_each = 28

    # Work out each tree's answer everywhere on the picture
    weights = np.linspace(0, 36, 180)
    ears = np.linspace(3, 15, 120)
    maps = []
    for depth in depths:
        tree = build_tree(x_train, y_train, 0, depth)
        answers = np.zeros((ears.shape[0], weights.shape[0]))
        for r in range(ears.shape[0]):
            for c in range(weights.shape[0]):
                answers[r, c] = predict(tree, np.array([weights[c], ears[r]]))
        maps.append(answers)

    ps.apply()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    image = ax.imshow(maps[0], extent=(0, 36, 3, 15), origin="lower", aspect="auto",
                      cmap=ListedColormap(["#b9d2f2", "#f8cdb9"]), vmin=0, vmax=1)
    ax.scatter(x_train[y_train == 0, 0], x_train[y_train == 0, 1], s=160, color=ps.BLUE, zorder=3, label="cat")
    ax.scatter(x_train[y_train == 1, 0], x_train[y_train == 1, 1], s=160, color=ps.ORANGE, zorder=3, label="dog")
    ax.set(xlabel="weight (kg)", ylabel="ear length (cm)")
    ax.legend(loc="upper right", fontsize=12)
    ax.grid(False)
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        i = frame // frames_each
        image.set_data(maps[i])
        caption.set_text(texts[i])

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.85)
    n_frames = len(depths) * frames_each
    animation = FuncAnimation(fig, draw_frame, frames=n_frames)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), n_frames)


if __name__ == "__main__":
    main()
