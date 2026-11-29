import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from logistic_regression import gradient_descent, sigmoid
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same tumours as logistic_regression.py)
    x_train = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])   #features
    y_train = np.array([0, 0, 1, 0, 1, 1])   #target value

    # run gradient descent, keeping the history of every step
    iterations = 10000
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, 0, 0, 1.0e-1, iterations)

    # Show every early step, then fewer and fewer
    steps = []
    for k in range(84):
        steps.append(int(iterations ** (k / 83)) - 1)

    ps.apply()
    fig, (ax, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})
    sizes = np.linspace(0, 3.5, 200)

    # Left: the tumours at 0 (harmless) and 1 (harmful), and the S-shaped curve
    ax.scatter(x_train[y_train == 0], np.zeros(3), s=120, color=ps.BLUE, zorder=3, label="harmless")
    ax.scatter(x_train[y_train == 1], np.ones(3), s=120, color=ps.ORANGE, zorder=3, label="harmful")
    ax.axhline(0.5, color=ps.INK_2, ls=":", lw=1)
    (curve,) = ax.plot([], [], color=ps.INK, lw=3)
    ax.set(xlim=(0, 3.5), ylim=(-0.08, 1.08), xlabel="tumour size (cm)", ylabel="chance it is harmful")
    ax.legend(loc="upper left", fontsize=12)
    ax.set_title("the S-shaped guess", loc="left")

    # Right: the cost after each step
    ax_cost.plot(range(1, iterations + 1), cost_history, color=ps.ORANGE, lw=1, alpha=0.25)
    (cost_line,) = ax_cost.plot([], [], color=ps.ORANGE, lw=3)
    ax_cost.set(xscale="log", xlim=(1, iterations), ylim=(0.38, 0.72), xlabel="step", ylabel="cost")
    ax_cost.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax_cost.minorticks_off()
    ax_cost.set_title("the cost goes down", loc="left")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        step = steps[frame]
        w, b = parameters_history[step]
        curve.set_data(sizes, sigmoid(w * sizes + b))
        cost_line.set_data(range(1, step + 2), cost_history[: step + 1])
        caption.set_text(f"step {step + 1:>5}    w = {w:5.2f}    b = {b:5.2f}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
