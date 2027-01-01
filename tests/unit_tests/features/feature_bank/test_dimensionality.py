import numpy as np
import pytest

from eegdash.features.feature_bank.dimensionality import (
    dimensionality_higuchi_fractal_dim,
    dimensionality_katz_fractal_dim,
    dimensionality_petrosian_fractal_dim,
)
from eegdash.features.feature_bank.signal import signal_zero_crossings


@pytest.mark.parametrize(
    "metric,max_sine,min_noise",
    [
        (dimensionality_higuchi_fractal_dim, 1.1, 1.8),
        (dimensionality_petrosian_fractal_dim, 1.05, 1.0),
        (dimensionality_katz_fractal_dim, np.inf, 1.0),
    ],
)
def test_fractal_dimensions_relative(signals, metric, max_sine, min_noise):
    smooth, noise = metric(signals["sine"]), metric(signals["white"])
    assert smooth.shape == noise.shape == (1,)
    assert smooth[0] < max_sine and noise[0] > min_noise
    assert noise[0] > smooth[0]


@pytest.mark.parametrize("samples", [5, 100])
def test_higuchi_python_and_numba_agree(samples):
    x = np.random.default_rng(42).normal(size=(1, samples))
    higuchi = dimensionality_higuchi_fractal_dim
    reference = getattr(higuchi, "py_func", higuchi)(x, k_max=5)
    assert np.isfinite(reference).all()
    np.testing.assert_allclose(higuchi(x, k_max=5), reference)


def test_dimensionality_features(signal_2d):
    # Higuchi
    hfd = dimensionality_higuchi_fractal_dim(signal_2d, k_max=5)
    assert hfd.shape == (2,)

    # Petrosian
    pfd = dimensionality_petrosian_fractal_dim(signal_2d)
    assert pfd.shape == (2,)

    # Katz
    kfd = dimensionality_katz_fractal_dim(signal_2d)
    assert kfd.shape == (2,)


def test_petrosian_fractal_dim_formula(signals):
    for name in ("sine", "white"):
        sig = signals[name]
        n = sig.shape[-1]
        nd = signal_zero_crossings(np.diff(sig, axis=-1))
        expected = np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * nd)))
        pfd = dimensionality_petrosian_fractal_dim(sig)
        np.testing.assert_allclose(pfd, expected)
        assert 1.0 <= pfd[0] <= 2.0

    # Monotonic signal has no derivative sign changes (nd == 0) -> PFD == 1.0
    ramp = np.linspace(0.0, 1.0, 200)[None, :]
    pfd_ramp = dimensionality_petrosian_fractal_dim(ramp)
    np.testing.assert_allclose(pfd_ramp, [1.0])


@pytest.mark.parametrize(
    "x, sign_changes",
    [
        ([0, 1, 1, 2, 2, 3], 0),  # only goes up, with flat steps
        ([0, 1, 1, 0, 0, 1], 2),  # turns on flat steps
        ([1, 1, 0, 1, 1], 1),  # flat at both ends
        ([1, 1, 1, 1, 1], 0),
    ],
)
def test_petrosian_fractal_dim_flat_steps(x, sign_changes):
    n = len(x)
    expected = np.log10(n) / (np.log10(n) + np.log10(n / (n + 0.4 * sign_changes)))
    pfd = dimensionality_petrosian_fractal_dim(np.array([x, x], dtype=float))
    np.testing.assert_allclose(pfd, [expected, expected])


def test_petrosian_fractal_dim_does_not_depend_on_unit(signals):
    # MEG is stored in tesla, where a femtotesla is 1e-15
    brown = signals["brown"]
    np.testing.assert_allclose(
        dimensionality_petrosian_fractal_dim(brown * 1e-15),
        dimensionality_petrosian_fractal_dim(brown),
    )
