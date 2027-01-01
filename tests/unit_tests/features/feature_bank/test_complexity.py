import numpy as np
import pytest

from eegdash.features.feature_bank.complexity import (
    complexity_approx_entropy,
    complexity_detrended_fluctuation_analysis,
    complexity_entropy_preprocessor,
    complexity_hurst_exp,
    complexity_lempel_ziv,
    complexity_multiscale_entropy,
    complexity_sample_entropy,
    complexity_svd_entropy,
)


@pytest.fixture
def sine_wave():
    t = np.linspace(0, 10, 100)
    return np.sin(2 * np.pi * t)


@pytest.fixture
def random_noise():
    return np.random.RandomState(42).random_sample(100)


@pytest.mark.parametrize(
    "entropy", [complexity_approx_entropy, complexity_sample_entropy]
)
def test_entropy_lower_for_sine_than_noise(sine_wave, random_noise, entropy):
    sine = complexity_entropy_preprocessor(sine_wave[None, :])
    noise = complexity_entropy_preprocessor(random_noise[None, :])
    assert entropy(*sine) < entropy(*noise)


def test_complexity_svd_entropy(sine_wave, random_noise):
    svd_en_sin = complexity_svd_entropy(sine_wave[None, :])
    svd_en_noise = complexity_svd_entropy(random_noise[None, :])

    # SVD entropy should be lower for sine wave than random noise
    assert svd_en_sin < svd_en_noise


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_complexity_lagged_embedding(random_noise, lag):
    # Embedding vectors of m consecutive samples, one every `lag` samples
    def embed(m):
        starts = range(0, len(random_noise) - m + 1, lag)
        return np.array([random_noise[i : i + m] for i in starts])

    r = 0.2 * random_noise.std()
    counts = complexity_entropy_preprocessor(random_noise[None, :], m=2, r=0.2, l=lag)
    for m, count in zip((2, 3), counts):
        emb = embed(m)
        dist = np.abs(emb[:, None] - emb[None]).max(axis=-1)
        np.testing.assert_array_equal(count[0], (dist <= r).sum(axis=-1))

    s = np.linalg.svd(embed(10), compute_uv=False)
    s /= s.sum()
    np.testing.assert_allclose(
        complexity_svd_entropy(random_noise[None, :], m=10, tau=lag),
        -np.sum(s * np.log(s)),
    )


def test_complexity_multiscale_entropy(signals):
    mse_sin = complexity_multiscale_entropy(signals["sine"])
    mse_noise = complexity_multiscale_entropy(signals["white"])
    assert mse_sin.shape == (1,)
    assert 0 < mse_sin < mse_noise


def test_complexity_lempel_ziv(sine_wave, random_noise):
    # Constant signal
    constant = np.ones(100)
    lz_const = complexity_lempel_ziv(constant[None, :])
    # Should be close to 0
    assert lz_const[0] < 0.2

    # Sine wave vs Random
    lz_sin = complexity_lempel_ziv(sine_wave[None, :])
    lz_noise = complexity_lempel_ziv(random_noise[None, :])

    assert lz_sin < lz_noise


def test_complexity_lempel_ziv_correctness():
    # Test specific patterns

    # 1. Constant signal
    # Binary: all 0s (or all 1s if >=thresh). LZC should be low.
    x_const = np.zeros((1, 100))
    lzc_const = complexity_lempel_ziv(x_const, threshold=0.1, normalize=True)
    # Normalized LZC approaches 0 for constant/periodic
    assert lzc_const < 0.15

    # 2. Alternating 0 1 0 1 ...
    x_alt = np.tile([0, 1], 50).reshape(1, -1).astype(float)
    lzc_alt = complexity_lempel_ziv(x_alt, threshold=0.5, normalize=True)
    # Simple periodic pattern, low complexity
    assert lzc_alt < 0.2

    # 3. Random noise
    np.random.seed(42)
    x_rand = np.random.randn(1, 100)
    lzc_rand = complexity_lempel_ziv(x_rand, normalize=True)
    # Random sequence should have high LZC
    assert lzc_rand > lzc_alt
    assert lzc_rand > 0.8  # Normalized LZC for random seq -> 1.0 asymptotically


def test_complexity_features(signal_2d):
    # Test entropy preprocessor
    counts_m, counts_mp1 = complexity_entropy_preprocessor(signal_2d, m=2, r=0.2, l=1)
    assert counts_m.shape == (2, 99)
    assert counts_mp1.shape == (2, 98)

    # Test approx entropy
    ae = complexity_approx_entropy(counts_m, counts_mp1)
    assert ae.shape == (2,)

    # Test sample entropy
    se = complexity_sample_entropy(counts_m, counts_mp1)
    assert se.shape == (2,)

    # Test SVD entropy
    svde = complexity_svd_entropy(signal_2d, m=10, tau=1)
    assert svde.shape == (2,)

    # Test Lempel-Ziv
    lz = complexity_lempel_ziv(signal_2d, normalize=True)
    assert lz.shape == (2,)

    # Test Lempel-Ziv with threshold
    lz_t = complexity_lempel_ziv(signal_2d, threshold=0.5, normalize=False)
    assert lz_t.shape == (2,)

    # Hurst
    he = complexity_hurst_exp(signal_2d)
    assert he.shape == (2,)

    # DFA
    dfa = complexity_detrended_fluctuation_analysis(signal_2d)
    assert dfa.shape == (2,)


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("normalize", [False, True])
def test_lempel_ziv_python_and_numba_agree(threshold, normalize):
    x = np.vstack([np.tile([0, 1], 32), np.random.default_rng(42).random(64)])
    lz = complexity_lempel_ziv
    result = lz(x, threshold=threshold, normalize=normalize)
    reference = getattr(lz, "py_func", lz)(x, threshold=threshold, normalize=normalize)
    np.testing.assert_allclose(result, reference)
    assert result[0] == pytest.approx(3 * (6 / 64 if normalize else 1))
    assert result[1] > result[0]


@pytest.mark.parametrize(
    "feature", [complexity_hurst_exp, complexity_detrended_fluctuation_analysis]
)
def test_scaling_exponents_match_python(monkeypatch, feature, signals):
    from eegdash.features.feature_bank import complexity

    x = np.vstack([signals["white"], signals["brown"]])
    expected = feature(x)
    kernel = complexity._hurst_exp
    monkeypatch.setattr(complexity, "_hurst_exp", getattr(kernel, "py_func", kernel))
    actual = getattr(feature, "py_func", feature)(x)
    np.testing.assert_allclose(actual, expected)
    assert actual[1] > actual[0]


def test_hurst_exp(signals):
    white = signals["white"]
    h_white = complexity_hurst_exp(white)
    assert h_white.shape == (1,)


def test_dimensionality_hurst_edge_cases():
    # Signal with zero variance
    sig = np.zeros((1, 100))
    he = complexity_hurst_exp(sig)
    assert np.isnan(he).all()


@pytest.mark.parametrize(
    "signal,limits", [("white", (0.4, 0.6)), ("brown", (1.3, 1.7))]
)
def test_dfa_correctness(signals, signal, limits):
    alpha = complexity_detrended_fluctuation_analysis(signals[signal])
    assert alpha.shape == (1,)
    assert limits[0] < alpha[0] < limits[1]


def test_dfa_float32(signals):
    # braindecode windows are float32; float64 results must not change.
    x = np.concatenate([signals["white"], signals["brown"]])
    dfa = complexity_detrended_fluctuation_analysis
    np.testing.assert_allclose(dfa(x), [0.5283269766554846, 1.533227807512942])
    x32 = x.astype(np.float32)
    np.testing.assert_allclose(dfa(x32), dfa(x32.astype(np.float64)))


def test_short_signal_entropies():
    x = np.random.default_rng(42).normal(size=(1, 50))
    counts = complexity_entropy_preprocessor(x)
    for entropy in (complexity_approx_entropy, complexity_sample_entropy):
        assert entropy(*counts).shape == (1,)
    assert 0 < complexity_svd_entropy(x, m=2, tau=1)[0] <= np.log(2)
