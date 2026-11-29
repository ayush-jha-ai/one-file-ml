import numpy as np


def main():
    # Load our data set (the children from beginner lesson 08)
    # each row is one child: [height in m, arm span in m]
    x_train = np.array([[1.30, 1.28],
                        [1.38, 1.40],
                        [1.42, 1.39],
                        [1.50, 1.53],
                        [1.25, 1.22],
                        [1.45, 1.48]])   #features

    # some PCA settings: keep one number per child
    n_components = 1

    # run PCA exactly, with the SVD (no angle-by-angle search this time)
    mean, components, variances, ratios = run_pca(x_train, n_components)

    angle = np.degrees(np.arctan2(components[0, 1], components[0, 0]))
    print(f"first principal component: {np.round(components[0], 4)}, at {angle:.2f} degrees")
    print(f"share of the spread it keeps: {ratios[0]:.4f}")
    print(f"each child as one number: {np.round(project(x_train, mean, components)[:, 0], 3)}")


def fix_signs(components):
    # A direction and its exact opposite (u and -u) describe the same line, so the maths
    # cannot choose between them. To get the same answer every time, flip each component
    # so that its biggest entry is positive.
    biggest = np.argmax(np.abs(components), axis=1)
    signs = np.sign(components[np.arange(components.shape[0]), biggest])
    return components * signs[:, None]


def run_pca(x, n_components=None):
    m = x.shape[0]
    n = x.shape[1]
    if n_components is None:
        n_components = min(m, n)

    # Centre the data: take the average example away from every example (lesson 08)
    mean = np.mean(x, axis=0)
    x_centred = x - mean

    # The SVD splits x_centred into U @ diag(S) @ Vt. The rows of Vt are the directions
    # of greatest spread, best first, and S says how much spread lies along each.
    # (Lesson 08 found the first direction by trying 180 angles; the SVD finds them all exactly.)
    U, S, Vt = np.linalg.svd(x_centred, full_matrices=False)
    components = fix_signs(Vt[:n_components])

    # The spread (variance) along each direction is S^2 / (m - 1)
    variances = S ** 2 / (m - 1)
    ratios = variances / np.sum(variances)           # the share of the total spread

    return mean, components, variances[:n_components], ratios[:n_components]


def project(x, mean, components):
    # Each example's position along each component: z = (x - mean) . component
    # (lesson 08's dot product, for every example and every component at once)
    return (x - mean) @ components.T


def reconstruct(z, mean, components):
    # Go back from the short description z to the original features: mean + z @ components
    return z @ components + mean


def reconstruction_error(x, mean, components):
    # Total squared distance from each example to its reconstruction: the information lost
    x_back = reconstruct(project(x, mean, components), mean, components)
    return np.sum((x - x_back) ** 2)


def pca_by_covariance(x, n_components):
    # The same answer a second way, to check the SVD: the components are the
    # eigenvectors of the covariance matrix C = x_centred^T x_centred / (m - 1)
    m = x.shape[0]
    x_centred = x - np.mean(x, axis=0)
    C = x_centred.T @ x_centred / (m - 1)

    # eigh: eigenvalues and eigenvectors of a symmetric matrix, smallest first
    eigenvalues, eigenvectors = np.linalg.eigh(C)
    order = np.argsort(eigenvalues)[::-1][:n_components]     # biggest first
    return fix_signs(eigenvectors[:, order].T), eigenvalues[order]


def variance_along(x, direction):
    # Spread of the examples along one direction u (made one unit long): u . C u
    u = direction / np.linalg.norm(direction)
    z = (x - np.mean(x, axis=0)) @ u
    m = x.shape[0]
    return np.sum(z ** 2) / (m - 1)


if __name__ == "__main__":
    main()
