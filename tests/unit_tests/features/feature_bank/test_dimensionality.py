import numpy as np
import pytest

from eegdash.features.feature_bank.dimensionality import (
    dimensionality_higuchi_fractal_dim,
    dimensionality_katz_fractal_dim,
    dimensionality_petrosian_fractal_dim,
)
from eegdash.features.feature_bank.signal import signal_zero_crossings


@pytest.fixture
def signals():
    np.random.seed(42)
    n = 2000  # Enough samples for stable estimation
    t = np.linspace(0, 10, n)

    # Sine wave (smooth, low complexity)
    sine = np.sin(2 * np.pi * 5 * t)

    # White noise (high complexity, H~0.5 for R/S, alpha~0.5 for DFA)
    white = np.random.randn(n)

    # Brownian noise (random walk, alpha~1.5 for DFA)
    brown = np.cumsum(white)

    # Pre-shape (1, n)
    return {"sine": sine[None, :], "white": white[None, :], "brown": brown[None, :]}


def test_fractal_dimensions_relative(signals):
    # Higuchi, Petrosian, Katz should generally be higher for noise than sine wave
    sine = signals["sine"]
    white = signals["white"]

    # Higuchi
    higuchi_sine = dimensionality_higuchi_fractal_dim(sine)
    higuchi_white = dimensionality_higuchi_fractal_dim(white)
    # Check execution
    assert higuchi_sine.shape == (1,)
    assert higuchi_white.shape == (1,)

    # Petrosian
    petrosian_sine = dimensionality_petrosian_fractal_dim(sine)
    dimensionality_petrosian_fractal_dim(white)
    assert petrosian_sine.shape == (1,)

    # Katz
    katz_sine = dimensionality_katz_fractal_dim(sine)
    dimensionality_katz_fractal_dim(white)
    assert katz_sine.shape == (1,)


def test_fractal_dimensions_correctness(signals):
    # Verify expected relative values
    sine = signals["sine"]
    white = signals["white"]

    # 1. Higuchi
    # Sine wave is smooth (D ~ 1)
    # White noise is rough (D ~ 2)
    h_sine = dimensionality_higuchi_fractal_dim(sine)[0]
    h_white = dimensionality_higuchi_fractal_dim(white)[0]
    assert h_sine < 1.1  # Close to 1
    assert h_white > 1.8  # Close to 2
    assert h_white > h_sine

    # 2. Petrosian
    # Sine has few sign changes in diff
    # White noise has many
    p_sine = dimensionality_petrosian_fractal_dim(sine)[0]
    p_white = dimensionality_petrosian_fractal_dim(white)[0]
    assert p_sine < 1.05
    assert p_white > p_sine

    # 3. Katz
    k_sine = dimensionality_katz_fractal_dim(sine)[0]
    k_white = dimensionality_katz_fractal_dim(white)[0]
    # Katz is sensitive to length/diameter ratio.
    # We mainly check that noise > sine
    assert k_white > k_sine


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


def test_dimensionality_gaps():
    from eegdash.features.feature_bank.dimensionality import (
        dimensionality_higuchi_fractal_dim,
    )

    x = np.random.randn(1, 100)
    dimensionality_higuchi_fractal_dim(x, k_max=5)

    # Higuchi edge case: short signal to trigger loop skipping (lines 38-40)
    x_short = np.random.randn(1, 5)
    dimensionality_higuchi_fractal_dim(x_short, k_max=5)

    # Petrosian (missing)
    from eegdash.features.feature_bank.dimensionality import (
        dimensionality_petrosian_fractal_dim,
    )

    dimensionality_petrosian_fractal_dim(x)

    # Katz (missing)
    from eegdash.features.feature_bank.dimensionality import (
        dimensionality_katz_fractal_dim,
    )

    dimensionality_katz_fractal_dim(x)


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
