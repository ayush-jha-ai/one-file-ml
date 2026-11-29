import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from multiple_features import gradient_descent, predict

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same houses as multiple_features.py)
    x_train = np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 3.0], [1.5, 1.0]])   #features
    y_train = np.array([300.0, 500.0, 650.0, 325.0])   #target value

    # run gradient descent, keeping the history of every step
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, np.zeros(2), 0, 5.0e-2, 2000)

    # Show every early step, then fewer and fewer
    steps = []
    for k in range(80):
        steps.append(int(2000 ** (k / 79)) - 1)

    ps.apply()
    fig, (ax, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})

    # Left: real price across, guessed price up. A perfect guess sits on the dashed line.
    ax.plot([0, 750], [0, 750], color=ps.INK_2, ls="--", lw=1)
    dots = ax.scatter(y_train, np.zeros(4), s=120, color=ps.BLUE, zorder=3)
    ax.set(xlim=(0, 750), ylim=(0, 750), xlabel="real price (£1000s)", ylabel="our guess (£1000s)")
    ax.set_title("each dot is one house", loc="left")

    # Right: the cost after each step
    ax_cost.plot(range(1, 2001), cost_history, color=ps.ORANGE, lw=1, alpha=0.25)
    (cost_line,) = ax_cost.plot([], [], color=ps.ORANGE, lw=3)
    ax_cost.set(xscale="log", yscale="log", xlim=(1, 2000), ylim=(1e-8, 1e6), xlabel="step",
                ylabel="cost (how wrong)")
    ax_cost.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax_cost.set_yticks([1e5, 1e2, 0.1, 1e-4, 1e-7], ["100,000", "100", "0.1", "0.0001", "0.0000001"])
    ax_cost.minorticks_off()
    ax_cost.set_title("the cost goes down", loc="left")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        step = steps[frame]
        w, b = parameters_history[step]
        guesses = []
        for i in range(4):
            guesses.append(predict(x_train[i], w, b))
        dots.set_offsets(np.column_stack([y_train, guesses]))
        cost_line.set_data(range(1, step + 2), cost_history[: step + 1])
        caption.set_text(f"step {step + 1:>4}    w = [{w[0]:5.1f}, {w[1]:5.1f}]    b = {b:5.1f}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
