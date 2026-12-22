r"""Feature bank public API exports.

This module consolidates and re-exports the feature extractors and
feature functions so users can import them directly from
:mod:`eegdash.features.feature_bank`. Each family module's ``__all__`` is
the single list of its public names.
"""

from . import (
    avalanches,
    complexity,
    connectivity,
    csp,
    dimensionality,
    pick,
    signal,
    spectral,
)
from .avalanches import *
from .complexity import *
from .connectivity import *
from .csp import *
from .dimensionality import *
from .pick import *
from .signal import *
from .spectral import *
from .utils import preprocessor_as_feature

__all__ = [
    *avalanches.__all__,
    *complexity.__all__,
    *connectivity.__all__,
    *csp.__all__,
    *dimensionality.__all__,
    *pick.__all__,
    *signal.__all__,
    *spectral.__all__,
    "preprocessor_as_feature",
]
