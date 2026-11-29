import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from model import cost_function, gradient_descent, max_stable_learning_rate, normal_equation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set: a noisy line. x is not centred on 0, so the cost
    # valley is tilted and narrow, which makes the zig-zag easy to see.
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 4, 40)
    y = 1.5 * x + 2 + rng.normal(0, 0.6, 40)
    x_train = x[:, None]   # one feature, as a column

    # initialize parameters away from the answer, so the path is long
    w_init = np.array([-1.5])
    b_init = -1.0

    # some gradient descent settings: 90% of the largest safe step, so it zig-zags
    alpha = 0.9 * max_stable_learning_rate(x_train)
    iterations = 300

    # run gradient descent, and put the starting point at the front of the history
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y, w_init, b_init, alpha, iterations)
    parameters_history = [[w_init, b_init]] + parameters_history
    cost_history = [cost_function(x_train, y, w_init, b_init)] + cost_history
    w_best, b_best = normal_equation(x_train, y)

    # Show early steps one by one, later steps more sparsely: 72 frames = 6 s at 12 fps
    steps = np.unique(np.round(np.geomspace(1, iterations + 1, 66)).astype(int) - 1)
    steps = np.concatenate([steps, np.full(72 - len(steps), steps[-1])])

    draw_animation(x, y, x_train, parameters_history, cost_history, steps, w_best, b_best)


def draw_animation(x, y, x_train, parameters_history, cost_history, steps, w_best, b_best):
    ps.apply()

    # The cost for every (w, b) on a grid, to draw the bowl as contour lines
    W, B = np.meshgrid(np.linspace(-2.2, 4.0, 160), np.linspace(-2.2, 5.5, 160))
    Z = np.mean((W[..., None] * x + B[..., None] - y) ** 2, axis=-1) / 2

    fig, (ax_data, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})

    # Left: the data and the line being fitted
    ax_data.scatter(x, y, s=28, color=ps.INK_2, alpha=0.7, linewidths=0)
    grid_x = np.array([-0.2, 4.2])
    (fit_line,) = ax_data.plot([], [], color=ps.BLUE, lw=3)
    ax_data.set(xlim=(-0.2, 4.2), ylim=(-6, 10), xlabel="x", ylabel="y")
    ax_data.set_title("the line being fitted", loc="left")

    # Right: the cost bowl seen from above, the best point (star), and the path taken
    levels = np.quantile(Z, np.linspace(0.002, 0.9, 14))
    ax_cost.contour(W, B, Z, levels=levels, colors=ps.INK_2, linewidths=0.7, alpha=0.45)
    ax_cost.plot(w_best, b_best, "*", ms=20, color=ps.INK, mec=ps.SURFACE, mew=1.5, zorder=5)
    (path_line,) = ax_cost.plot([], [], color=ps.ORANGE, lw=2)
    (point,) = ax_cost.plot([], [], "o", ms=8, color=ps.ORANGE, mec=ps.SURFACE, mew=1.5, zorder=4)
    ax_cost.set(xlabel="slope w", ylabel="intercept b")
    ax_cost.set_title("cost surface: path of (w, b)", loc="left")
    ax_cost.grid(False)
    caption = fig.text(0.02, 0.95, "", fontsize=16, color=ps.INK, ha="left")
    best_cost = cost_function(x_train, y, w_best, b_best)

    def draw_frame(frame):
        k = steps[frame]
        path = np.array([[w[0], b] for w, b in parameters_history[: k + 1]])
        w, b = parameters_history[k]
        fit_line.set_data(grid_x, w[0] * grid_x + b)
        path_line.set_data(path[:, 0], path[:, 1])
        point.set_data([w[0]], [b])
        caption.set_text(f"gradient descent   step {k:>3}   cost {cost_history[k]:6.2f}   (best {best_cost:.2f})")

    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
