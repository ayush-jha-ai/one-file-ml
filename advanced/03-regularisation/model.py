import numpy as np


def main():
    # Load our data set
    # each row is one house: [size, bedrooms, distance to the sea]; the third
    # feature does not affect the price at all
    x_train = np.array([[2.1, 3.0, 4.0],
                        [1.4, 2.0, 1.0],
                        [3.0, 4.0, 3.0],
                        [1.9, 3.0, 5.0],
                        [2.6, 3.0, 2.0],
                        [1.2, 1.0, 6.0]])   #features
    y_train = np.array([470.0, 290.0, 650.0, 400.0, 500.0, 230.0])   #target value: price in £1000s

    # some regularisation settings
    # lambda_ is how strongly big weights are penalised (here it is NOT the learning rate).
    # The two penalties are on different scales, so the same number does not mean the
    # same strength (see README); each gets its own.
    lambda_ridge = 0.5
    lambda_lasso = 6.0

    # run ridge (L2 penalty, exact answer) and lasso (L1 penalty, coordinate descent)
    w_ridge, b_ridge = ridge(x_train, y_train, lambda_ridge)
    w_lasso, b_lasso = lasso(x_train, y_train, lambda_lasso)

    print(f"ridge (lambda_ = {lambda_ridge}): w = {np.round(w_ridge, 4)}, b = {b_ridge:8.4f}")
    print(f"lasso (lambda_ = {lambda_lasso}): w = {np.round(w_lasso, 4)}, b = {b_lasso:8.4f}")
    print(f"lambda_ at which lasso sets every weight to 0: {lasso_lambda_max(x_train, y_train):.4f}")


def centre_data(x, y):
    # Take the average away from every feature and from y. The intercept b then
    # drops out of the problem, and we get it back at the end as b = mean(y) - mean(x) . w
    x_mean = np.mean(x, axis=0)          # axis=0: one average per column (feature)
    y_mean = np.mean(y)
    return x - x_mean, y - y_mean, x_mean, y_mean


def cost_function(x, y, w, b, lambda_, penalty):
    # The same data term for both: (1/2m) * sum of squared errors, as in lesson 01
    m = x.shape[0]
    cost = 1/(2*m) * np.sum((x @ w + b - y) ** 2)

    # ...plus a different penalty: lambda_ * sum |w_j| (L1), or lambda_/2 * sum w_j^2 (L2)
    if penalty == "l1":
        return cost + lambda_ * np.sum(np.abs(w))
    return cost + lambda_/2 * np.sum(w ** 2)


def ridge(x, y, lambda_):
    # Ridge has an exact answer: set every slope to 0 and solve
    # ((1/m) Xc^T Xc + lambda_ I) w = (1/m) Xc^T yc, where Xc, yc are the centred data
    xc, yc, x_mean, y_mean = centre_data(x, y)
    m = xc.shape[0]
    n = xc.shape[1]
    w = np.linalg.solve(1/m * xc.T @ xc + lambda_ * np.eye(n), 1/m * xc.T @ yc)
    b = y_mean - x_mean @ w

    return w, b


def soft_threshold(rho, lambda_):
    # S(rho, lambda_): move rho towards 0 by lambda_, and stop at 0 rather than cross it.
    # e.g. S(3, 1) = 2,  S(-3, 1) = -2,  S(0.5, 1) = 0
    return np.sign(rho) * np.maximum(np.abs(rho) - lambda_, 0.0)


def lasso(x, y, lambda_, num_sweeps=10000, tol=1e-12, w_initial=None):
    # Lasso has no exact formula, but the best value for ONE weight, with the others
    # held still, has one (see README). Coordinate descent updates each weight in turn
    # with that formula, and sweeps over all the weights again and again.
    xc, yc, x_mean, y_mean = centre_data(x, y)
    m = xc.shape[0]
    n = xc.shape[1]

    # z[j] = (1/m) * sum of x_j squared: how much feature j varies
    z = 1/m * np.sum(xc ** 2, axis=0)
    w = np.zeros(n) if w_initial is None else np.array(w_initial, dtype=float)
    r = yc - xc @ w                            # the leftover (residual) for every example

    for sweep in range(num_sweeps):
        largest_change = 0.0
        for j in range(n):
            if z[j] == 0:                      # a constant feature carries no information
                continue
            # rho = how well feature j matches what is left over, if w[j] were 0
            # (add up first, then divide by m, in the same order as lasso_lambda_max,
            # so that exactly at lambda_max the rounding agrees and the weight stays 0)
            rho = (xc[:, j] @ r) / m + z[j] * w[j]
            w_new = soft_threshold(rho, lambda_) / z[j]

            # Update the leftovers for the change in w[j], without recomputing xc @ w
            r -= xc[:, j] * (w_new - w[j])
            largest_change = max(largest_change, abs(w_new - w[j]))
            w[j] = w_new

        # Stop when a whole sweep hardly changed anything
        if largest_change < tol:
            break

    b = y_mean - x_mean @ w
    return w, b


def lasso_lambda_max(x, y):
    # With every weight at 0, weight j becomes non-zero only if |rho_j| > lambda_,
    # where rho_j = (1/m) x_j . y. So the smallest lambda_ that keeps them all at 0 is:
    xc, yc, x_mean, y_mean = centre_data(x, y)
    m = xc.shape[0]
    return np.max(np.abs(xc.T @ yc)) / m


def regularisation_path(x, y, lambdas, penalty):
    # The weights for each lambda_ in turn. Lasso starts each fit from the previous
    # answer ("warm start"), which is much faster than starting from 0 every time.
    weights_history = []
    w = None
    for lambda_ in lambdas:
        if penalty == "l1":
            w, b = lasso(x, y, lambda_, w_initial=w)
        else:
            w, b = ridge(x, y, lambda_)
        weights_history.append(w.copy())

    return np.array(weights_history)   # one row of weights per lambda_


if __name__ == "__main__":
    main()
