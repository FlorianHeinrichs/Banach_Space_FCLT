#
# bootstrap.py
#
# Project: Functional Central Limit Theorem in Banach Spaces
# Date: 2026-10-15
# Author: Florian Heinrichs
#
# Implementation of the block multiplier bootstrap (Section "Bootstrap
# Approximation") and of the bootstrap CUSUM test based on continuous seminorms
# (Corollary "cor:bootstrap_test").

from typing import Callable

import numpy as np


def default_tuning(n_time: int) -> tuple:
    """
    Default choices of the block length r_n and the bandwidth m_n of the local
    mean estimator, satisfying r_n = o(m_n) and m_n = o(sqrt(n)).

    :param n_time: Length of time series.
    :return: Tuple (r_n, m_n).
    """
    r_n = int(np.ceil(n_time ** 0.25))
    m_n = int(np.ceil(n_time ** 0.45))

    return r_n, m_n


def sup_norm(C: np.ndarray) -> np.ndarray:
    """
    Supremum norm on the grid, applied to the last axis.
    """
    return np.max(np.abs(C), axis=-1)


def l2_norm(C: np.ndarray) -> np.ndarray:
    """
    L^2([0, 1])-norm, approximated on an equidistant grid, applied to the last
    axis.
    """
    return np.sqrt(np.mean(C ** 2, axis=-1))


def projection(b: np.ndarray) -> Callable:
    """
    Seminorm |b(.)| for a "functional" b, given as weights on the grid (as in
    self_normalization_test).

    :param b: NumPy array with shape (n_space,).
    :return: Seminorm, applied to the last axis.
    """
    def seminorm(C: np.ndarray) -> np.ndarray:
        return np.abs(C @ b)

    return seminorm


def local_mean(X: np.ndarray, m_n: int) -> np.ndarray:
    """
    Local mean estimator hat{mu}_{j,n}, i.e., the average of X_{j+h,n} over
    h in B_j = {h: -m_n v (1-j) <= h <= m_n ^ (n-j)}.

    :param X: Functional time series with shape (n_time, n_space).
    :param m_n: Bandwidth.
    :return: Local means with shape (n_time, n_space).
    """
    n_time = X.shape[0]
    cs = np.concatenate([np.zeros((1,) + X.shape[1:]), np.cumsum(X, axis=0)])
    idx = np.arange(n_time)
    lo = np.maximum(idx - m_n, 0)
    hi = np.minimum(idx + m_n, n_time - 1)

    return (cs[hi + 1] - cs[lo]) / (hi - lo + 1)[:, None]


def block_sums(Y: np.ndarray, r_n: int) -> np.ndarray:
    """
    Normalized block sums hat{Z}_{i,n} = r_n^{-1/2} sum_{j=i}^{(i+r_n-1) ^ n} Y_j.

    :param Y: Centered functional time series with shape (n_time, n_space).
    :param r_n: Block length.
    :return: Block sums with shape (n_time, n_space).
    """
    n_time = Y.shape[0]
    cs = np.concatenate([np.zeros((1,) + Y.shape[1:]), np.cumsum(Y, axis=0)])
    idx = np.arange(n_time)
    hi = np.minimum(idx + r_n, n_time)

    return (cs[hi] - cs[idx]) / np.sqrt(r_n)


def cusum_process(X: np.ndarray) -> np.ndarray:
    """
    CUSUM process sqrt(n) (S_n(j/n) - j/n S_n(1)) = n^{-1/2} sum_{i<=j}
    (X_i - bar{X}_n), for j = 1, ..., n.

    :param X: Functional time series with shape (n_time, n_space).
    :return: CUSUM process with shape (n_time, n_space).
    """
    n_time = X.shape[0]

    return np.cumsum(X - X.mean(axis=0), axis=0) / np.sqrt(n_time)


def bootstrap_replicates(X: np.ndarray, seminorms: dict = None,
                         r_n: int = None, m_n: int = None,
                         n_bootstrap: int = 200, correction: bool = True,
                         rng=None, max_bytes: float = 2e8) -> tuple:
    """
    CUSUM statistics sup_t zeta(...) of a single functional time series and
    the corresponding bootstrap replicates, for several seminorms zeta.

    :param X: Functional time series with shape (n_time, n_space).
    :param seminorms: Dictionary of seminorms (name -> callable acting on the
        last axis). Defaults to the sup- and L^2-norm.
    :param r_n: Block length. Defaults to default_tuning(n_time)[0].
    :param m_n: Bandwidth of local mean estimator. Defaults to
        default_tuning(n_time)[1].
    :param n_bootstrap: Number of bootstrap replicates.
    :param correction: If True, the block sums are multiplied with the
        finite-sample factor (1 - r_n / (2 m_n + 1))^{-1/2}, which converges
        to 1. It compensates the variance reduction caused by the local
        centering (exact to first order for independent data). In pilot runs
        without the factor, the tests were clearly oversized (about 19% for
        n = 100 and 10% for n = 200 under (BM), instead of 5%).
    :param rng: Seed or NumPy random generator.
    :param max_bytes: Approximate memory budget for one chunk of replicates.
    :return: Tuple (statistics, replicates, cusum), where statistics and
        replicates are dictionaries with the seminorms' names as keys, and
        cusum is the CUSUM process with shape (n_time, n_space).
    """
    if seminorms is None:
        seminorms = {'sup': sup_norm, 'L2': l2_norm}
    rng = np.random.default_rng(rng)

    n_time, n_space = X.shape
    r_default, m_default = default_tuning(n_time)
    r_n = r_default if r_n is None else r_n
    m_n = m_default if m_n is None else m_n

    cusum = cusum_process(X)
    statistics = {name: np.max(f(cusum)) for name, f in seminorms.items()}

    Z = block_sums(X - local_mean(X, m_n), r_n)
    if correction:
        Z = Z / np.sqrt(1 - r_n / (2 * m_n + 1))

    weights = np.arange(1, n_time + 1)[None, :, None] / n_time
    chunk = max(1, int(max_bytes // (24 * n_time * n_space)))
    replicates = {name: [] for name in seminorms}

    for start in range(0, n_bootstrap, chunk):
        n_chunk = min(chunk, n_bootstrap - start)
        R = rng.standard_normal((n_chunk, n_time))
        G = R[..., None] * Z[None, ...]
        np.cumsum(G, axis=1, out=G)
        G /= np.sqrt(n_time)
        G -= weights * G[:, -1:, :].copy()
        for name, f in seminorms.items():
            replicates[name].append(np.max(f(G), axis=1))

    replicates = {name: np.concatenate(values)
                  for name, values in replicates.items()}

    return statistics, replicates, cusum


def bootstrap_test(X: np.ndarray, alpha: float = 0.05,
                   seminorms: dict = None, r_n: int = None, m_n: int = None,
                   n_bootstrap: int = 200, correction: bool = True,
                   return_p_value: bool = False, rng=None) -> dict:
    """
    Bootstrap CUSUM test for a constant mean function, based on the block
    multiplier bootstrap. H_0 is rejected if the bootstrap p-value
    #{k: hat{C}_n^{(k)} > C_n} / K is at most alpha.

    :param X: Functional observations, given as NumPy array with shape
        (n_time, n_space). If multiple time series are provided simultaneously,
        the shape is (n_ts, n_time, n_space).
    :param alpha: Level of the test.
    :param seminorms: Dictionary of seminorms (name -> callable acting on the
        last axis). Defaults to the sup- and L^2-norm.
    :param r_n: Block length (default: see default_tuning).
    :param m_n: Bandwidth of local mean estimator (default: see
        default_tuning).
    :param n_bootstrap: Number of bootstrap replicates K.
    :param correction: See bootstrap_replicates.
    :param return_p_value: Whether to return p-values or not.
    :param rng: Seed or NumPy random generator.
    :return: Dictionary with the seminorms' names as keys and the test
        decisions (and p-values) as values.
    """
    if seminorms is None:
        seminorms = {'sup': sup_norm, 'L2': l2_norm}
    rng = np.random.default_rng(rng)

    expand_dims = len(X.shape) == 2
    if expand_dims:
        X = X[None, ...]

    p_values = {name: np.zeros(X.shape[0]) for name in seminorms}
    for i, X_i in enumerate(X):
        statistics, replicates, _ = bootstrap_replicates(
            X_i, seminorms=seminorms, r_n=r_n, m_n=m_n,
            n_bootstrap=n_bootstrap, correction=correction, rng=rng)
        for name in seminorms:
            p_values[name][i] = np.mean(replicates[name] > statistics[name])

    results = {}
    for name, p_value in p_values.items():
        decision = p_value <= alpha
        if expand_dims:
            decision, p_value = decision[0], p_value[0]
        results[name] = (decision, p_value) if return_p_value else decision

    return results
