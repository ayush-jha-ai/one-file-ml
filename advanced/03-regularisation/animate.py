import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
from model import centre_data, lasso_lambda_max, regularisation_path
from sklearn.datasets import load_diabetes

# The shared colours and fonts live in plotstyle.py, two folders up
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import plotstyle as ps  # noqa: E402

N_FRAMES = 84                                                   # 7 s at 12 fps
# How big the allowed "ball" of weights is in each frame: 100% of the unpenalised size, down to 5%
BUDGET = np.r_[np.linspace(1.0, 0.05, 67), np.full(N_FRAMES - 67, 0.05)]


def main():
    # Load our data set for the left panel: two correlated, standardised features,
    # so the weights (w1, w2) can be drawn as a point on a flat picture
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=200)
    x2 = 0.5 * x1 + np.sqrt(0.75) * rng.normal(size=200)
    x_two = np.column_stack([x1, x2])
    x_two = (x_two - x_two.mean(0)) / x_two.std(0)
    y_two = x_two @ np.array([2.0, 0.6]) + rng.normal(0, 0.5, 200)

    # ...and for the right panel: the ten features of scikit-learn's diabetes data
    x_diabetes, y_diabetes = load_diabetes(return_X_y=True)

    # run ridge and lasso at matching ball sizes (see weights_by_budget)
    ridge_two, lasso_two = weights_by_budget(x_two, y_two, "l2"), weights_by_budget(x_two, y_two, "l1")
    ridge_d, lasso_d = weights_by_budget(x_diabetes, y_diabetes, "l2"), weights_by_budget(x_diabetes, y_diabetes, "l1")

    draw_animation(x_two, y_two, ridge_two, lasso_two, ridge_d, lasso_d)


def weights_by_budget(x, y, penalty):
    # Equal lambda_ is not a fair comparison: the two penalties are on different scales.
    # Instead, find the weights whose size (L2 length for ridge, L1 length for lasso) is
    # BUDGET times the unpenalised size. Work out a dense path of lambda_ values first,
    # then read off the lambda_ for each budget.
    order = 2 if penalty == "l2" else 1
    dense = np.geomspace(1e-9, 1e3, 600) * lasso_lambda_max(x, y)   # 1e-9 x: no penalty at all
    sizes = np.linalg.norm(regularisation_path(x, y, dense, penalty), ord=order, axis=1)
    ratio = sizes / sizes[0]                        # falls from 1 towards 0 as lambda_ grows
    log_lambda = np.interp(BUDGET, ratio[::-1], np.log(dense)[::-1])  # interp needs increasing x
    return regularisation_path(x, y, np.exp(log_lambda), penalty)


def draw_animation(x_two, y_two, ridge_two, lasso_two, ridge_d, lasso_d):
    ps.apply()
    names = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]
    fig, (ax, ax_bar) = plt.subplots(1, 2, figsize=(10.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})

    # Left: contour lines of the data cost over (w1, w2), the circle (L2) and diamond (L1)
    xc, yc, _, _ = centre_data(x_two, y_two)
    W1, W2 = np.meshgrid(np.linspace(-0.6, 2.6, 160), np.linspace(-1.2, 2.0, 160))
    grid = np.stack([W1.ravel(), W2.ravel()], 1)
    Z = (((yc[None, :] - grid @ xc.T) ** 2).mean(1) / 2).reshape(W1.shape)
    ax.contour(W1, W2, Z, levels=np.quantile(Z, np.linspace(0.01, 0.7, 10)),
               colors=ps.INK_2, linewidths=0.7, alpha=0.4)
    ax.axhline(0, color=ps.INK_2, lw=0.8)
    ax.axvline(0, color=ps.INK_2, lw=0.8)
    ax.plot(*ridge_two[0], "*", ms=16, color=ps.INK, zorder=5)
    ax.annotate("unpenalised", ridge_two[0], xytext=(4, 8), textcoords="offset points", fontsize=12)
    circle = ax.add_patch(Circle((0, 0), 1, fill=False, ec=ps.BLUE, lw=2))
    diamond = ax.add_patch(Polygon(np.zeros((4, 2)), closed=True, fill=False, ec=ps.ORANGE, lw=2))
    (dot_l2,) = ax.plot([], [], "o", ms=9, color=ps.BLUE, mec=ps.SURFACE, mew=1.5, zorder=6)
    (dot_l1,) = ax.plot([], [], "o", ms=9, color=ps.ORANGE, mec=ps.SURFACE, mew=1.5, zorder=6)
    ax.set(xlim=(-0.6, 2.6), ylim=(-1.2, 2.0), xlabel="$w_1$", ylabel="$w_2$", aspect="equal")
    ax.set_title("solution = where contours meet the ball", loc="left", fontsize=14)
    ax.grid(False)

    # Right: the ten diabetes weights, ridge and lasso side by side
    positions = np.arange(len(names))
    bars_l2 = ax_bar.bar(positions - 0.2, ridge_d[0], width=0.38, color=ps.BLUE, label="L2 (ridge)")
    bars_l1 = ax_bar.bar(positions + 0.2, lasso_d[0], width=0.38, color=ps.ORANGE, label="L1 (lasso)")
    ax_bar.axhline(0, color=ps.INK_2, lw=0.8)
    ax_bar.set_xticks(positions, names, fontsize=12)
    ax_bar.set(ylim=(-900, 900), ylabel="weight")
    ax_bar.legend(loc="upper left", ncol=2, fontsize=13)
    ax_bar.set_title("diabetes data: 10 weights", loc="left", fontsize=14)
    ax_bar.grid(axis="x", visible=False)
    caption = fig.text(0.02, 0.95, "", fontsize=16)

    def draw_frame(k):
        w_l2, w_l1 = ridge_two[k], lasso_two[k]
        circle.set_radius(np.linalg.norm(w_l2))              # the circle that just reaches the L2 answer
        t = np.sum(np.abs(w_l1))
        diamond.set_xy([(t, 0), (0, t), (-t, 0), (0, -t)])   # the diamond through the L1 answer
        dot_l2.set_data([w_l2[0]], [w_l2[1]])
        dot_l1.set_data([w_l1[0]], [w_l1[1]])
        for bar, height in zip(bars_l2, ridge_d[k], strict=True):
            bar.set_height(height)
        for bar, height in zip(bars_l1, lasso_d[k], strict=True):
            bar.set_height(height)
        zeros_l1 = int(np.sum(lasso_d[k] == 0))
        zeros_l2 = int(np.sum(ridge_d[k] == 0))
        caption.set_text(f"ball size {BUDGET[k]:4.0%} of unpenalised   weights at exactly 0:   "
                         f"lasso {zeros_l1}/10   ridge {zeros_l2}/10")

    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.12, top=0.82, wspace=0.25)
    animation = FuncAnimation(fig, draw_frame, frames=N_FRAMES)
    ps.save_gif(animation, str(Path(__file__).with_name("demo.gif")), N_FRAMES)


if __name__ == "__main__":
    main()
