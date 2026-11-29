import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from neural_network import forward, gradient_function

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same switches as neural_network.py)
    x_train = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])   #features
    y_train = np.array([0, 1, 1, 0])   #target value

    # The same starting weights as neural_network.py
    rng = np.random.default_rng(1)
    W1 = rng.normal(0, 1, (2, 3))
    b1 = np.zeros(3)
    W2 = rng.normal(0, 1, 3)
    b2 = 0

    # Train, saving the weights at the steps we want to show
    iterations = 10000
    show_at = []
    for k in range(80):
        show_at.append(int(iterations ** (k / 79)) - 1)
    saved = {}
    for i in range(iterations):
        if i in show_at:
            saved[i] = (W1.copy(), b1.copy(), W2.copy(), b2)
        dj_dW1, dj_db1, dj_dW2, dj_db2 = gradient_function(x_train, y_train, W1, b1, W2, b2)
        W1 = W1 - 1.0 * dj_dW1
        b1 = b1 - 1.0 * dj_db1
        W2 = W2 - 1.0 * dj_dW2
        b2 = b2 - 1.0 * dj_db2

    ps.apply()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    grid = np.linspace(-0.25, 1.25, 60)
    image = ax.imshow(np.zeros((60, 60)), extent=(-0.25, 1.25, -0.25, 1.25), origin="lower",
                      cmap="RdBu_r", vmin=0, vmax=1)
    for i in range(4):
        colour = ps.ORANGE if y_train[i] == 1 else ps.BLUE
        ax.scatter([x_train[i, 0]], [x_train[i, 1]], s=260, color=colour, edgecolor=ps.SURFACE,
                   linewidth=2, zorder=3)
    ax.set(xlabel="switch A", ylabel="switch B", aspect="equal", xticks=[0, 1], yticks=[0, 1])
    ax.grid(False)
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        step = show_at[frame]
        W1, b1, W2, b2 = saved[step]
        answers = np.zeros((60, 60))
        for r in range(60):
            for c in range(60):
                a1, f_wb = forward(np.array([grid[c], grid[r]]), W1, b1, W2, b2)
                answers[r, c] = f_wb
        image.set_data(answers)
        caption.set_text(f"step {step + 1:>5}    red = network says 1, blue = network says 0")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.85)
    animation = FuncAnimation(fig, draw_frame, frames=len(show_at))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(show_at))


if __name__ == "__main__":
    main()
