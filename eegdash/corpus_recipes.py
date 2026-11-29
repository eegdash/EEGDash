# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Corpus recipes, serialized in each part. Print with ``python -m eegdash.corpus_recipes``.

Bump the recipe version when its signal or electrode-placement rules change.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def dataset_aliases(dataset_id: str) -> set[str]:
    """The dataset id and its OpenNeuro/NEMAR twin, if applicable."""
    if re.fullmatch(r"(ds|on)\d+", dataset_id):
        return {"ds" + dataset_id[2:], "on" + dataset_id[2:]}
    return {dataset_id}


@dataclass(frozen=True)
class Recipe:
    """The preprocessing a part was converted with; written into every part.

    Parameters
    ----------
    name, version : str, int
        What a store is checked against before parts are merged into it.
    sfreq : int
        Sampling rate of the samples, Hz. A slower recording is skipped.
    l_freq, h_freq : float
        Band-pass edges, Hz.
    h_freq_max_ratio : float
        The upper edge is lowered to this fraction of a recording's own rate
        when that is below ``h_freq``.
    resample_method : str
        The ``method`` of ``mne.io.Raw.resample``.
    window : int
        Timesteps per sample. A recording of *window* timesteps or fewer after
        resampling is skipped.
    min_channels : int
        A recording with fewer channels of known position is skipped.
    units : str
        Unit of the stored signal.
    refused : frozenset of str
        Dataset ids never converted: the benchmark's own sources.

    """

    name: str
    version: int
    sfreq: int
    l_freq: float
    h_freq: float
    h_freq_max_ratio: float
    resample_method: str
    window: int
    min_channels: int
    units: str
    refused: frozenset[str]

    def refuses(self, dataset_id: str) -> bool:
        """Whether *dataset_id*, or the same dataset under its other archive id, is refused."""
        return bool(dataset_aliases(dataset_id) & self.refused)

    def to_dict(self) -> dict[str, Any]:
        """The recipe as JSON-ready values."""
        return {**asdict(self), "refused": sorted(self.refused)}


# The REVE paper's recipe and OpenEEGBench exclusions for the v0 release.
_recipe = json.loads(
    Path(__file__).with_name("corpora").joinpath("reve-v1.json").read_text()
)
HELD_OUT = frozenset(_recipe.pop("refused"))
REVE = Recipe(**_recipe, refused=HELD_OUT)
RECIPES: dict[str, Recipe] = {REVE.name: REVE}


def get_recipe(recipe: str | Recipe) -> Recipe:
    """A :class:`Recipe`, by name or as given."""
    if isinstance(recipe, Recipe):
        return recipe
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe!r}: {sorted(RECIPES)}")
    return RECIPES[recipe]


def main() -> int:
    """Print every recipe as JSON."""
    print(json.dumps({n: r.to_dict() for n, r in RECIPES.items()}, indent=1))
    return 0


__all__ = ["HELD_OUT", "REVE", "RECIPES", "Recipe", "get_recipe", "main"]

if __name__ == "__main__":
    sys.exit(main())
