import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from feature_scaling import gradient_descent, zscore_normalize_features
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same houses as feature_scaling.py)
    x_train = np.array([[1000.0, 2.0], [2000.0, 3.0], [3000.0, 3.0], [1500.0, 1.0]])   #features
    y_train = np.array([300.0, 500.0, 650.0, 325.0])   #target value
    x_norm, mu, sigma = zscore_normalize_features(x_train)

    # run gradient descent twice: raw features and scaled features
    iterations = 1000
    w_raw, b_raw, cost_raw, history_raw = gradient_descent(x_train, y_train, np.zeros(2), 0, 1.0e-7, iterations)
    w_final, b_final, cost_scaled, history_scaled = gradient_descent(x_norm, y_train, np.zeros(2), 0, 1.0e-1, iterations)

    # Show every early step, then fewer and fewer
    steps = []
    for k in range(84):
        steps.append(int(iterations ** (k / 83)) - 1)

    ps.apply()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(range(1, iterations + 1), cost_raw, color=ps.ORANGE, lw=1, alpha=0.25)
    ax.plot(range(1, iterations + 1), cost_scaled, color=ps.BLUE, lw=1, alpha=0.25)
    (raw_line,) = ax.plot([], [], color=ps.ORANGE, lw=3, label="raw features (size in square feet)")
    (scaled_line,) = ax.plot([], [], color=ps.BLUE, lw=3, label="scaled features")
    ax.set(xscale="log", yscale="log", xlim=(1, iterations), ylim=(1e-4, 1e6), xlabel="step",
           ylabel="cost (how wrong)")
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_yticks([1e5, 1e3, 10, 0.1, 0.001], ["100,000", "1,000", "10", "0.1", "0.001"])
    ax.minorticks_off()
    ax.legend(loc="lower left", fontsize=13)
    ax.set_title("same houses, same number of steps", loc="left")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        step = steps[frame]
        raw_line.set_data(range(1, step + 2), cost_raw[: step + 1])
        scaled_line.set_data(range(1, step + 2), cost_scaled[: step + 1])
        caption.set_text(f"step {step + 1:>4}    cost raw: {cost_raw[step]:9.1f}    "
                         f"cost scaled: {cost_scaled[step]:9.4f}")

    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.15, top=0.8)
    animation = FuncAnimation(fig, draw_frame, frames=len(steps))
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), len(steps))


if __name__ == "__main__":
    main()
