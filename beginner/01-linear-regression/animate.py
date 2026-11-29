import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from linear_regression import gradient_descent
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same houses as linear_regression.py)
    x_train = np.array([1.0, 2.0, 3.0])   #features: size in 1000s of square feet
    y_train = np.array([300.0, 500.0, 700.0])   #target value: price in £1000s

    # initialize parameters
    w_init = 0
    b_init = 0

    # some gradient descent settings
    iterations = 6000
    alpha = 1.0e-2

    # run gradient descent, keeping the history of every step
    w_final, b_final, cost_history, parameters_history = gradient_descent(x_train, y_train, w_init, b_init, alpha, iterations)

    # Choose which steps to show: every early step, then fewer and fewer
    steps = choose_steps(iterations, 80)

    # Draw the animation and save it next to this file
    draw_animation(x_train, y_train, cost_history, parameters_history, steps)


def choose_steps(iterations, number_of_frames):
    # Early steps change a lot, later steps change a little,
    # so pick step numbers that are close together at the start
    steps = []
    for k in range(number_of_frames):
        step = int(iterations ** (k / (number_of_frames - 1))) - 1
        steps.append(step)
    return steps


def draw_animation(x, y, cost_history, parameters_history, steps):
    ps.apply()
    fig, (ax_houses, ax_cost) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})

    # Left: the houses, and the line we are fitting
    ax_houses.scatter(x, y, s=120, color=ps.INK, zorder=3)
    (line,) = ax_houses.plot([], [], color=ps.BLUE, lw=3)
    ax_houses.set(xlim=(0, 3.5), ylim=(0, 900), xlabel="size (1000s of square feet)",
                  ylabel="price (£1000s)")
    ax_houses.set_title("our guess for every size", loc="left")

    # Right: the cost (how wrong we are) after each step
    ax_cost.plot(range(1, len(cost_history) + 1), cost_history, color=ps.ORANGE, lw=1, alpha=0.25)
    (cost_line,) = ax_cost.plot([], [], color=ps.ORANGE, lw=3)
    # Both axes are stretched (each mark is 10 or 100 times the last) so we can see
    # the big early drop and the tiny late changes in one picture
    ax_cost.set(xscale="log", yscale="log", xlim=(1, len(cost_history)), ylim=(1e-5, 1e6),
                xlabel="step", ylabel="cost (how wrong)")
    ax_cost.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax_cost.set_yticks([1e5, 1e3, 10, 0.1, 0.001, 0.00001],
                       ["100,000", "1,000", "10", "0.1", "0.001", "0.00001"])
    ax_cost.minorticks_off()
    ax_cost.set_title("the cost goes down", loc="left")

    caption = fig.text(0.02, 0.94, "", fontsize=16)
    sizes = np.array([0.0, 3.5])

    def draw_frame(frame):
        step = steps[frame]
        w, b = parameters_history[step]
        line.set_data(sizes, w * sizes + b)
        cost_line.set_data(range(1, step + 2), cost_history[: step + 1])
        caption.set_text(f"step {step + 1:>4}    w = {w:6.1f}    b = {b:6.1f}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
