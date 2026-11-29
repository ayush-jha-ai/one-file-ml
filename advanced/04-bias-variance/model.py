import numpy as np


def main():
    # Load our data set: 20 evenly spaced inputs. We know the true pattern, a sine
    # wave, so we can measure exactly how far each model is from it.
    m = 20
    x_train = (np.arange(m) + 0.5) / m        #features: 0.025, 0.075, ..., 0.975
    x_test = np.linspace(0, 1, 400)           # where we check the models

    # some experiment settings
    # noise is how much random wobble each measurement has (its standard deviation)
    noise = 0.3
    degrees = [1, 3, 9]

    # run the exact bias-variance calculation for each polynomial degree
    print(f"noise^2 (no model can beat this): {noise ** 2:.4f}")
    for degree in degrees:
        bias_sq, variance = exact_bias_variance(x_train, x_test, degree, noise, 0.0)
        total = np.mean(bias_sq) + np.mean(variance) + noise ** 2
        print(f"degree {degree}: bias^2 {np.mean(bias_sq):.4f}   variance {np.mean(variance):.4f}   total {total:.4f}")


def true_function(x):
    # The real pattern the data comes from (in real life we never know this)
    return np.sin(2 * np.pi * x)


def sample_dataset(rng, m, noise, x=None):
    # m examples: x random between 0 and 1 (or the given fixed x), and y = f(x) + noise
    if x is None:
        x = rng.uniform(0, 1, m)
    y = true_function(x) + rng.normal(0, noise, x.shape[0])
    return x, y


def polynomial_features(x, degree):
    # Columns 1, x, x^2, ... let a straight-line model bend (beginner lesson 05). Plain
    # powers of x look almost the same as each other for high powers, which makes the
    # maths inaccurate. Legendre polynomials P_0 ... P_degree of (2x - 1) can make
    # exactly the same curves but stay distinct, so we use them instead.
    return np.polynomial.legendre.legvander(2 * np.asarray(x) - 1, degree)


def fit(x, y, degree, lambda_):
    # The weights w (one per polynomial; P_0 = 1 plays the part of b) that minimise
    # the squared error, plus (lambda_/2) * sum of w^2 if lambda_ > 0
    X = polynomial_features(x, degree)
    m = X.shape[0]
    n = X.shape[1]
    if lambda_ == 0:
        # lstsq solves least squares directly. With more weights than examples, many w fit
        # the points exactly, and lstsq returns the one with the smallest size.
        return np.linalg.lstsq(X, y, rcond=None)[0]

    # Ridge: set the slopes to zero and solve ((1/m) X^T X + lambda_ I) w = (1/m) X^T y
    return np.linalg.solve(1/m * X.T @ X + lambda_ * np.eye(n), 1/m * X.T @ y)


def predict(w, x):
    # f_wb for every x: the polynomial features times the weights
    degree = w.shape[0] - 1
    return polynomial_features(x, degree) @ w


def simulate(degree, m, noise, x_test, n_datasets=500, lambda_=0.0, seed=0, x_fixed=None):
    # Pretend we could collect the training set again and again. Fit one model to each
    # new training set, and record its predictions at the test points.
    rng = np.random.default_rng(seed)
    predictions = np.zeros((n_datasets, x_test.shape[0]))
    for k in range(n_datasets):
        x, y = sample_dataset(rng, m, noise, x_fixed)
        predictions[k] = predict(fit(x, y, degree, lambda_), x_test)

    return predictions   # one row of predictions per training set


def decompose(predictions, x_test, noise):
    # Average over the test points of: bias^2 = (average prediction - truth)^2,
    # variance = how much the predictions spread around their own average
    f = true_function(x_test)
    average_prediction = np.mean(predictions, axis=0)     # axis=0: average over training sets
    bias_sq = np.mean((average_prediction - f) ** 2)
    variance = np.mean(np.var(predictions, axis=0))       # np.var: average squared spread
    return {"bias_sq": bias_sq, "variance": variance, "noise": noise ** 2,
            "total": bias_sq + variance + noise ** 2}


def smoother_matrix(x_train, x_test, degree, lambda_):
    # For a fixed x_train, every prediction is a fixed weighted sum of the training y's:
    # predictions = H @ y. Row i of H says how much each training y counts at x_test[i].
    X = polynomial_features(x_train, degree)
    m = X.shape[0]
    n = X.shape[1]
    if lambda_ == 0:
        M = np.linalg.pinv(X)                   # w = pinv(X) @ y, the lstsq answer as a matrix
    else:
        M = np.linalg.solve(1/m * X.T @ X + lambda_ * np.eye(n), 1/m * X.T)
    return polynomial_features(x_test, degree) @ M


def exact_bias_variance(x_train, x_test, degree, noise, lambda_):
    # With y = f + noise and predictions = H y, averages can be done exactly, no simulation:
    #   average prediction = H f           ->  bias^2   = (H f - f_test)^2
    #   spread of the predictions          ->  variance = noise^2 * (sum of squares of each row of H)
    H = smoother_matrix(x_train, x_test, degree, lambda_)
    bias_sq = (H @ true_function(x_train) - true_function(x_test)) ** 2
    variance = noise ** 2 * np.sum(H ** 2, axis=1)

    return bias_sq, variance   # one value per test point


if __name__ == "__main__":
    main()
