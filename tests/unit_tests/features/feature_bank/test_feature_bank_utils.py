import numpy as np
import pytest


def test_slice_freq_band_f_min_only():
    """Test slice_freq_band with only f_min."""
    from eegdash.features.feature_bank.utils import slice_freq_band

    f = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    f_out, p_out = slice_freq_band(f, p, f_min=5)
    assert len(f_out) == 6
    assert f_out[0] == 5


def test_slice_freq_band_f_max_only():
    """Test slice_freq_band with only f_max."""
    from eegdash.features.feature_bank.utils import slice_freq_band

    f = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    f_out, p_out = slice_freq_band(f, p, f_max=5)
    assert len(f_out) == 5
    assert f_out[-1] == 5


def test_slice_freq_band_with_multiple_arrays():
    """Test slice_freq_band with multiple data arrays."""
    from eegdash.features.feature_bank.utils import slice_freq_band

    f = np.array([1, 2, 3, 4, 5])
    p1 = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    p2 = np.array([1.1, 1.2, 1.3, 1.4, 1.5])

    f_out, p1_out, p2_out = slice_freq_band(f, p1, p2, f_min=2, f_max=4)
    assert len(f_out) == 3
    assert len(p1_out) == 3
    assert len(p2_out) == 3


def test_get_valid_freq_band_assertions():
    """Test validation failures in get_valid_freq_band (lines 23, 27)."""
    import pytest

    from eegdash.features.feature_bank.utils import get_valid_freq_band

    fs, n = 256, 512
    # f0 = 2 * fs / n = 1.0, f1 = fs / 2 = 128

    # f_min below f0 should raise
    with pytest.raises(ValueError, match="below the minimum resolvable frequency"):
        get_valid_freq_band(fs, n, f_min=0.5)

    # f_max above f1 should raise
    with pytest.raises(ValueError, match="exceeds the Nyquist frequency"):
        get_valid_freq_band(fs, n, f_max=150)


def test_slice_freq_band_none_limits():
    """Test slice_freq_band with None limits (line 35)."""
    import numpy as np

    from eegdash.features.feature_bank.utils import slice_freq_band

    f = np.array([1, 2, 3, 4, 5])
    x = np.array([10, 20, 30, 40, 50])

    # Both None - should return unchanged
    result = slice_freq_band(f, x)
    assert len(result) == 2
    np.testing.assert_array_equal(result[0], f)
    np.testing.assert_array_equal(result[1], x)


def test_reduce_freq_bands():
    """Test reduce_freq_bands function."""
    import numpy as np

    from eegdash.features.feature_bank.utils import reduce_freq_bands

    f = np.array([1, 2, 3, 5, 6, 10, 15, 25])
    x = np.ones_like(f, dtype=float)
    bands = {"low": (1, 6), "high": (10, 25)}  # Within f range

    result = reduce_freq_bands(f, x, bands)
    assert "low" in result
    assert "high" in result


@pytest.mark.parametrize(
    ("kwargs", "info", "expected"),
    [
        (
            {},
            {"sfreq": 100.0},
            (None, None, {"fs": 100.0, "nperseg": 400, "noverlap": 200}),
        ),
        (
            {"fs": None, "window_size_in_sec": 3},
            {"sfreq": 100.0, "highpass": 1.0, "lowpass": 40.0},
            (1.0, 40.0, {"fs": 100.0, "nperseg": 300, "noverlap": 150}),
        ),
        (
            {"f_min": 2.0, "f_max": None, "fs": 50.0, "overlap_in_sec": 1},
            {"sfreq": 100.0, "highpass": 1.0},
            (2.0, None, {"fs": 50.0, "nperseg": 200, "noverlap": 50}),
        ),
        (  # an explicit nperseg leaves the *_in_sec keys untouched
            {"nperseg": 64, "window_size_in_sec": 3},
            {"sfreq": 100.0},
            (None, None, {"nperseg": 64, "window_size_in_sec": 3, "fs": 100.0}),
        ),
        (
            {"noverlap": 10},
            {"sfreq": 100.0},
            (None, None, {"noverlap": 10, "fs": 100.0, "nperseg": 400}),
        ),
    ],
)
def test_set_spectral_default_kwargs(kwargs, info, expected):
    from eegdash.features.feature_bank.utils import set_spectral_default_kwargs

    f_min, f_max, out = set_spectral_default_kwargs(dict(kwargs), {"info": info})
    assert (f_min, f_max) == expected[:2]
    assert out == {**expected[2], "axis": -1}


def test_slice_freq_band_both_limits_multidim():
    from eegdash.features.feature_bank.utils import slice_freq_band

    f = np.linspace(0, 50, 101)
    x = np.arange(2 * 3 * 101, dtype=float).reshape(2, 3, 101)
    f_out, x1, x2 = slice_freq_band(f, x, -x, f_min=2, f_max=30)
    keep = (f >= 2) & (f <= 30)
    np.testing.assert_array_equal(f_out, f[keep])
    np.testing.assert_array_equal(x1, x[..., keep])
    np.testing.assert_array_equal(x2, -x[..., keep])
