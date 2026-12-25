import numpy as np
import pytest


@pytest.fixture
def signals():
    """Keep the legacy white noise sequence used by the float64 DFA regression."""
    t = np.linspace(0, 10, 2000)
    white = np.random.RandomState(42).standard_normal((1, t.size))
    return {
        "sine": np.sin(2 * np.pi * 5 * t)[None, :],
        "white": white,
        "brown": white.cumsum(axis=1),
    }
