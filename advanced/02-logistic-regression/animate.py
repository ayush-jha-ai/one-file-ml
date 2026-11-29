import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
from model import cost_function, gradient_descent, newtons_method, predict_probability

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set: two overlapping clouds of points, away from (0, 0)
    # so the boundary line has to travel to reach its place
    rng = np.random.default_rng(0)
    x_train = np.vstack([rng.normal([0.5, 1.0], 0.9, (60, 2)), rng.normal([2.5, 2.8], 0.9, (60, 2))])
    y_train = np.r_[np.zeros(60), np.ones(60)]

    # initialize parameters
    w_init = np.zeros(2)
    b_init = 0

    # some training settings
    iterations = 400
    alpha = 3.0e-1

    # run both methods, and put the starting point at the front of each history
    w_gd, b_gd, cost_gd, history_gd = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations, 0.0)
    w_nt, b_nt, cost_nt, history_nt = newtons_method(x_train, y_train, w_init, b_init, iterations, 0.0)
    start_cost = cost_function(x_train, y_train, w_init, b_init, 0.0)
    cost_gd = [start_cost] + cost_gd
    cost_nt = [start_cost] + cost_nt
    history_gd = [[w_init, b_init]] + history_gd

    # Show early steps one by one, later steps more sparsely: 84 frames = 7 s
    steps = np.unique(np.round(np.geomspace(1, iterations + 1, 70)).astype(int) - 1)
    steps = np.concatenate([steps, np.full(84 - len(steps), steps[-1])])

    draw_animation(x_train, y_train, cost_gd, cost_nt, history_gd, steps, iterations)


def draw_animation(x, y, cost_gd, cost_nt, history_gd, steps, iterations):
    ps.apply()
    gx, gy = np.meshgrid(np.linspace(-2, 5, 140), np.linspace(-1.5, 5.5, 140))
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    # Class 0 blue, class 1 orange, neutral grey where the chance is 0.5
    cmap = LinearSegmentedColormap.from_list("chance", ["#c9dcf3", "#efefec", "#f9d4c3"])

    fig, (ax, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.28})

    # Left: the chance of class 1 everywhere, and the line where it is exactly 0.5
    field = ax.imshow(np.zeros_like(gx), extent=(-2, 5, -1.5, 5.5), origin="lower",
                      cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.scatter(*x[y == 0].T, s=26, color=ps.BLUE, edgecolor=ps.SURFACE, linewidth=0.8)
    ax.scatter(*x[y == 1].T, s=26, color=ps.ORANGE, edgecolor=ps.SURFACE, linewidth=0.8)
    (boundary,) = ax.plot([], [], color=ps.INK, lw=2.5)
    ax.set(xlim=(-2, 5), ylim=(-1.5, 5.5), xlabel="$x_1$", ylabel="$x_2$")
    ax.set_title("chance of class 1, and the 0.5 line", loc="left")
    ax.grid(False)

    # Right: the cost for both methods
    ax_cost.plot(np.arange(iterations + 1), cost_nt, color=ps.AQUA, lw=2)
    ax_cost.text(1.3, cost_nt[-1] - 0.045, "Newton's method: exact by step 6", fontsize=13)
    (gd_curve,) = ax_cost.plot([], [], color=ps.BLUE, lw=2.5)
    ax_cost.text(14, 0.6, "gradient descent", color=ps.INK, fontsize=13)
    ax_cost.set(xscale="symlog", xlim=(0, iterations), ylim=(0.2, 0.72), xlabel="step (log scale)",
                ylabel="cross-entropy cost")
    ax_cost.set_title("cost", loc="left")
    caption = fig.text(0.02, 0.95, "", fontsize=16)

    def draw_frame(frame):
        k = steps[frame]
        w, b = history_gd[k]
        field.set_data(predict_probability(grid, w, b).reshape(gx.shape))
        xs = np.array([-2.0, 5.0])
        if abs(w[1]) > 1e-9:                     # the boundary: w1 x1 + w2 x2 + b = 0
            boundary.set_data(xs, -(w[0] * xs + b) / w[1])
        gd_curve.set_data(np.arange(k + 1), cost_gd[: k + 1])
        caption.set_text(f"logistic regression, gradient descent   step {k:>3}   cost {cost_gd[k]:.3f}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
