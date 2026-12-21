r"""Feature Extraction Module.

This module provides tools for feature extraction from :mode:`braindecode`
datasets, as well as a bank of predefined features. It re-exports the public
names of its submodules; each submodule's ``__all__`` is the single list of
those names.

"""

from . import (
    datasets,
    decorators,
    extractors,
    feature_bank,
    inspect,
    kinds,
    output_types,
    serialization,
    trainable,
    utils,
)
from .base_utils import BivariateIterator
from .datasets import *
from .decorators import *
from .extractors import *
from .feature_bank import *
from .inspect import *
from .kinds import *
from .output_types import *
from .serialization import *
from .trainable import *
from .utils import *

__all__ = [
    "BivariateIterator",
    *datasets.__all__,
    *decorators.__all__,
    *extractors.__all__,
    *inspect.__all__,
    *kinds.__all__,
    *output_types.__all__,
    *serialization.__all__,
    *trainable.__all__,
    *utils.__all__,
    *feature_bank.__all__,
]
