import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from gradient_boosting import gradient_boosting, predict, stump_predict
from matplotlib.animation import FuncAnimation

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402


def main():
    # Load our data set (the same students as gradient_boosting.py)
    x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])   #features
    y_train = np.array([20.0, 35.0, 60.0, 70.0, 75.0, 78.0])   #target value
    alpha = 3.0e-1
    f_0, stumps, cost_history, predictions_history = gradient_boosting(x_train, y_train, alpha, 50)

    # Show trees 1 to 12 slowly, then jump ahead
    shown = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50]
    frames_each = 6
    hours = np.linspace(0.5, 6.5, 300)

    ps.apply()
    fig, (ax, ax_left) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"wspace": 0.3})
    ax.scatter(x_train, y_train, s=110, color=ps.INK, zorder=3)
    (fit,) = ax.plot([], [], color=ps.BLUE, lw=3, drawstyle="steps-mid")
    ax.set(xlim=(0.5, 6.5), ylim=(0, 90), xlabel="hours of practice", ylabel="test score")
    ax.set_title("our guess so far", loc="left")

    ax_left.axhline(0, color=ps.INK_2, lw=1)
    leftovers = ax_left.scatter(x_train, np.zeros(6), s=110, color=ps.INK, zorder=3)
    (stump_line,) = ax_left.plot([], [], color=ps.ORANGE, lw=3, drawstyle="steps-mid")
    ax_left.set(xlim=(0.5, 6.5), ylim=(-40, 40), xlabel="hours of practice", ylabel="still wrong by")
    ax_left.set_title("leftovers, and the next small tree", loc="left")
    caption = fig.text(0.02, 0.94, "", fontsize=16)

    def draw_frame(frame):
        t = shown[frame // frames_each]
        guesses = []
        for h in hours:
            guesses.append(predict(f_0, stumps[:t], alpha, h))
        fit.set_data(hours, guesses)
        before = predictions_history[t - 2] if t > 1 else np.full(6, f_0)
        leftovers.set_offsets(np.column_stack([x_train, y_train - before]))
        answers = []
        for h in hours:
            answers.append(stump_predict(stumps[t - 1], h))
        stump_line.set_data(hours, answers)
        caption.set_text(f"after {t:>2} small tree{'s' if t > 1 else ' '}    cost {cost_history[t - 1]:8.3f}")

    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.8)
    n_frames = len(shown) * frames_each
    animation = FuncAnimation(fig, draw_frame, frames=n_frames)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), n_frames)


if __name__ == "__main__":
    main()
