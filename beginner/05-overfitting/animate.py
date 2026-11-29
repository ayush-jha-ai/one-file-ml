import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from overfitting import gradient_descent, make_polynomial_features, predict

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same days as overfitting.py)
    x_train = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])   #features
    y_train = np.array([0.2, -0.6, 0.4, 0.0, 1.3])   #target value
    x_test = np.array([-0.75, -0.25, 0.25, 0.75])
    y_test = np.array([-0.25, 0.05, 0.35, 0.65])
    x_poly = make_polynomial_features(x_train, 4)

    # run gradient descent twice: no penalty, and lambda_ = 0.1
    iterations = 5000
    w0, b0, cost0, history0 = gradient_descent(x_poly, y_train, np.zeros(4), 0, 5.0e-1, iterations, 0.0)
    w1, b1, cost1, history1 = gradient_descent(x_poly, y_train, np.zeros(4), 0, 5.0e-1, iterations, 0.1)

    # Show every early step, then fewer and fewer
    steps = []
    for k in range(84):
        steps.append(int(iterations ** (k / 83)) - 1)

    ps.apply()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    grid = np.linspace(-1.05, 1.05, 200)
    grid_poly = make_polynomial_features(grid, 4)
    curves = []
    titles = ["lambda_ = 0 (no penalty)", "lambda_ = 0.1 (keep weights small)"]
    for ax, title, colour in zip(axes, titles, (ps.ORANGE, ps.BLUE), strict=True):
        ax.scatter(x_train, y_train, s=110, color=ps.INK, zorder=3, label="training days")
        ax.scatter(x_test, y_test, s=110, facecolor="none", edgecolor=ps.INK, lw=2, zorder=3,
                   label="new days")
        (curve,) = ax.plot([], [], color=colour, lw=3)
        curves.append(curve)
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.2, 1.8), xlabel="warmer than usual")
        ax.set_title(title, loc="left", fontsize=14)
    axes[0].set_ylabel("extra ice creams (100s)")
    axes[0].legend(loc="upper left", fontsize=12)
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        step = steps[frame]
        for curve, history in zip(curves, (history0, history1), strict=True):
            w, b = history[step]
            values = []
            for i in range(grid.shape[0]):
                values.append(predict(grid_poly[i], w, b))
            curve.set_data(grid, values)
        caption.set_text(f"gradient descent, step {step + 1:>4}")

    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
