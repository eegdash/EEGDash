r"""Feature Extraction Utilities.

This module provides the primary entry points for applying feature extraction
pipelines to windowed datasets.

The module provides the following functions:

- :func:`extract_features` — The main interface for computing features
  across an entire concatenated dataset.
- :func:`fit_feature_extractors` — Fits trainable features using a
  representative dataset.

"""

import inspect
from collections.abc import Callable
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from torch.utils.data import DataLoader
from tqdm import tqdm

from braindecode.datasets.base import (
    BaseConcatDataset,
    EEGWindowsDataset,
    WindowsDataset,
)

from .datasets import FeaturesConcatDataset, FeaturesDataset
from .extractors import FeatureExtractor
from .output_types import AsInputOutputType, SignalOutputType

__all__ = [
    "extract_features",
    "fit_feature_extractors",
]


def _get_feature_extractor_from_parameter(
    features: FeatureExtractor | Dict[Any, Callable] | List[Callable],
) -> FeatureExtractor:
    r"""Get a :class:`FeatureExtractor` instance from :class:`FeatureExtractor` | dict | list input.

    Also validate that the resulting :class:`FeatureExtractor` instance
    can operate on raw signals (its parent type is a :class:`SignalOutpuType`).

    Parameters
    ----------
    features : ~eegdash.features.extractors.FeatureExtractor or dict or list
        The feature extractor(s) to apply. Can be a
        :class:`~eegdash.features.extractors.FeatureExtractor` instance,
        a dictionary of named feature functions, or a list of feature
        functions.

    Returns
    -------
    ~eegdash.features.extractors.FeatureExtractor
        A valid :class:`FeatureExtractor` instance.

    """
    if isinstance(features, list):
        features = dict(enumerate(features))
    if not isinstance(features, FeatureExtractor):
        features = FeatureExtractor(features)
    parent_types = getattr(features, "parent_extractor_type", None)
    if parent_types is None:
        # the preprocessor declares no input: check the children accept raw EEG
        try:
            features._validate_execution_tree(parent_type=SignalOutputType)
        except TypeError as e:
            raise TypeError(
                f"extract_features requires a FeatureExtractor whose top-level input "
                f"is raw EEG (SignalOutputType). The validation failed because: {e}. "
                f"Wrap your extractor in another FeatureExtractor without a "
                f"preprocessor, or verify @feature_predecessor annotations."
            ) from e
        return features
    # raw EEG is a SignalOutputType, so a parent type it subclasses accepts it
    # (None is the raw signal); an as-input preprocessor outputs its raw input
    if any(
        pt is None
        or (
            inspect.isclass(pt)
            and (issubclass(SignalOutputType, pt) or issubclass(pt, AsInputOutputType))
        )
        for pt in parent_types
    ):
        return features
    expected = [getattr(pt, "__name__", repr(pt)) for pt in parent_types]
    raise TypeError(
        f"extract_features requires a FeatureExtractor whose top-level input is raw "
        f"EEG (SignalOutputType), but its preprocessor expects the output of one of "
        f"{expected}. Nest it in a FeatureExtractor whose preprocessor produces that "
        f"input."
    )


def _batches(win_ds: EEGWindowsDataset | WindowsDataset, batch_size: int):
    """Yield ``(X, y, crop_inds, _metadata)`` for consecutive window batches.

    ``X`` is a NumPy array; ``_metadata`` holds the recording ``info`` and
    ``description`` and the batch's ``batch_size`` and ``crop_inds``.
    """
    batch_metadata = {"info": win_ds.raw.info, "description": win_ds.description}
    for X, y, crop_inds in DataLoader(win_ds, batch_size=batch_size, shuffle=False):
        batch_metadata.update(batch_size=X.shape[0], crop_inds=crop_inds)
        yield X.numpy(), y, crop_inds, batch_metadata


def _extract_features_from_windowsdataset(
    win_ds: EEGWindowsDataset | WindowsDataset,
    feature_extractor: FeatureExtractor,
    batch_size: int = 512,
) -> FeaturesDataset:
    r"""Extract features from a single recording windowed dataset.

    This helper function iterates through a :class:`WindowsDataset` in
    batches, applies a :class:`FeatureExtractor`, and packages the
    resulting feature vectors into a :class:`FeaturesDataset` instance.

    Parameters
    ----------
    win_ds : EEGWindowsDataset or WindowsDataset
        The windowed dataset containing raw EEG data to extract features from.
    feature_extractor : ~eegdash.features.extractors.FeatureExtractor
        The configured feature extractor pipeline to apply to the windows.
    batch_size : int, default 512
        The number of windows to process in each batch via the DataLoader.

    Returns
    -------
    ~eegdash.features.datasets.FeaturesDataset
        A recording-level dataset containing the extracted feature table
        and associated recording metadata.

    Notes
    -----
    If the input dataset does not have targets pre-loaded in metadata,
    this function will automatically extract them during the iteration
    and update the returned metadata accordingly.

    """
    metadata = win_ds.metadata
    if not win_ds.targets_from == "metadata":
        # a new frame: the targets written below must not reach win_ds.metadata
        metadata = metadata.set_index(
            ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"],
            drop=False,
        )
        # braindecode's target column is int64; pandas 3 refuses float y in it
        metadata["target"] = metadata["target"].astype(object)
    features_dict = dict()
    for X, y, crop_inds, batch_metadata in _batches(win_ds, batch_size):
        if hasattr(y, "tolist"):
            y = y.tolist()
        win_dict = feature_extractor(X, _metadata=batch_metadata)
        if not win_ds.targets_from == "metadata":
            # Convert transposed crop_inds from DataLoader to list of tuples for MultiIndex
            crop_inds_tuples = list(zip(*[idx.tolist() for idx in crop_inds]))
            metadata.loc[crop_inds_tuples, "target"] = y
        for k, v in win_dict.items():
            features_dict.setdefault(k, []).extend(v)
    features_df = pd.DataFrame(features_dict)
    if not win_ds.targets_from == "metadata":
        metadata = metadata.reset_index(drop=True)
        metadata["target"] = metadata["target"].infer_objects()

    return FeaturesDataset(
        features_df,
        metadata=metadata,
        description=win_ds.description,
        raw_info=win_ds.raw.info,
        raw_preproc_kwargs=getattr(win_ds, "raw_preproc_kwargs", None),
        window_kwargs=getattr(win_ds, "window_kwargs", None),
        features_kwargs=feature_extractor.features_kwargs,
    )


def extract_features(
    concat_dataset: BaseConcatDataset,
    features: FeatureExtractor | Dict[Any, Callable] | List[Callable],
    *,
    batch_size: int = 512,
    n_jobs: int = 1,
) -> FeaturesConcatDataset:
    r"""Extract features from a collection of windowed recordings.

    This function applies a feature extraction pipeline to every
    individual recording in a :class:`BaseConcatDataset`.

    Parameters
    ----------
    concat_dataset : BaseConcatDataset
        A concatenated dataset of :class:`WindowsDataset` or
        :class:`EEGWindowsDataset` instances.
    features : ~eegdash.features.extractors.FeatureExtractor or dict or list
        The feature extractor(s) to apply. Can be a
        :class:`~eegdash.features.extractors.FeatureExtractor` instance,
        a dictionary of named feature functions, or a list of feature
        functions.
    batch_size : int, default 512
        The size of batches used for feature extraction within each recording.
    n_jobs : int, default 1
        The number of parallel jobs to use for processing different
        recordings simultaneously.

    Returns
    -------
    ~eegdash.features.datasets.FeaturesConcatDataset
        A unified collection of feature datasets corresponding to the
        input recordings.

    """
    features = _get_feature_extractor_from_parameter(features)
    feature_ds_list = list(
        tqdm(
            Parallel(n_jobs=n_jobs, return_as="generator")(
                delayed(_extract_features_from_windowsdataset)(
                    win_ds, features, batch_size
                )
                for win_ds in concat_dataset.datasets
            ),
            total=len(concat_dataset.datasets),
            desc="Extracting features",
        )
    )
    return FeaturesConcatDataset(feature_ds_list)


def fit_feature_extractors(
    concat_dataset: BaseConcatDataset,
    features: FeatureExtractor | Dict[Any, Callable] | List[Callable],
    batch_size: int = 8192,
) -> FeatureExtractor:
    r"""Fit trainable feature extractors on a concatenated dataset.

    Scans the provided feature pipeline for components that require training
    (subclasses of :class:`~eegdash.features.extractors.TrainableFeature`).
    If found, the function iterates through the dataset in batches to
    perform partial fitting before finalization.

    Parameters
    ----------
    concat_dataset : BaseConcatDataset
        The dataset used to train the feature extractors.
    features : ~eegdash.features.extractors.FeatureExtractor or dict or list
        The feature extractor pipeline(s) to fit.
    batch_size : int, default 8192
        The batch size to use when streaming data through the
        :meth:`partial_fit` phase.

    Returns
    -------
    ~eegdash.features.extractors.FeatureExtractor
        The fitted feature extractor instance, ready for feature extraction.

    Notes
    -----
    If the provided extractors are not trainable, the function returns
    the original input without modification.

    """
    features = _get_feature_extractor_from_parameter(features)
    if not features._is_trainable:
        return features
    features.clear()
    for win_ds in tqdm(
        concat_dataset.datasets,
        total=len(concat_dataset.datasets),
        desc="Fitting feature extractors",
    ):
        for X, y, _, batch_metadata in _batches(win_ds, batch_size):
            features.partial_fit(X, y=np.array(y), _metadata=batch_metadata)
    features.fit()
    return features
