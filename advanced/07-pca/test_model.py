"""Tests for advanced/07-pca. Reference: scikit-learn PCA(svd_solver="full"), plus algebraic
identities.

The wine features have variances up to about 1e5, so absolute tolerances are set
relative to that scale.

Tolerances:
  - components vs scikit-learn (same sign convention):         1e-10 absolute (unit vectors)
  - explained variance vs scikit-learn:                         1e-10 relative
  - project / reconstruct vs scikit-learn:                      1e-9 absolute
  - SVD route vs covariance-eigendecomposition route:           1e-9 absolute
  - reconstruction error = (m - 1) * sum of dropped variances:  1e-9 relative
"""

import numpy as np
import pytest
from model import (
    pca_by_covariance,
    project,
    reconstruct,
    reconstruction_error,
    run_pca,
    variance_along,
)
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA


@pytest.fixture
def x():
    return load_wine(return_X_y=True)[0]


@pytest.mark.parametrize("k", [1, 2, 5, 13])
def test_matches_sklearn(x, k):
    ref = PCA(k, svd_solver="full").fit(x)
    mean, components, variances, ratios = run_pca(x, k)
    np.testing.assert_allclose(components, ref.components_, rtol=0, atol=1e-10)
    np.testing.assert_allclose(variances, ref.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(ratios, ref.explained_variance_ratio_, rtol=1e-10)
    z = project(x, mean, components)
    np.testing.assert_allclose(z, ref.transform(x), rtol=0, atol=1e-9)
    np.testing.assert_allclose(reconstruct(z, mean, components), ref.inverse_transform(z),
                               rtol=0, atol=1e-9)


@pytest.mark.parametrize("standardise", [False, True])
def test_svd_and_covariance_routes_agree(x, standardise):
    if standardise:
        x = (x - x.mean(0)) / x.std(0)
    V, variances = pca_by_covariance(x, 5)
    _, components, variances_svd, _ = run_pca(x, 5)
    np.testing.assert_allclose(V, components, rtol=0, atol=1e-9)
    np.testing.assert_allclose(variances, variances_svd, rtol=1e-9)


def test_components_are_orthonormal(x):
    V = run_pca(x, 6)[1]
    np.testing.assert_allclose(V @ V.T, np.eye(6), rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 3, 8])
def test_reconstruction_error_equals_dropped_variance(x, k):
    all_variances = run_pca(x)[2]
    dropped = all_variances[k:].sum()
    mean, components, _, _ = run_pca(x, k)
    assert reconstruction_error(x, mean, components) == pytest.approx((len(x) - 1) * dropped,
                                                                      rel=1e-9)


def test_first_component_maximises_variance():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3)) @ np.array([[3.0, 0, 0], [1.0, 1.0, 0], [0, 0.5, 0.2]])
    _, components, variances, _ = run_pca(x, 1)
    best = variance_along(x, components[0])
    assert best == pytest.approx(variances[0], rel=1e-12)
    for u in rng.normal(size=(2000, 3)):                     # no random direction does better
        assert variance_along(x, u) <= best + 1e-9


def test_readme_examples_run(run_readme):
    assert run_readme(__file__) >= 4
