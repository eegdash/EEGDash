r"""Datasets for Feature Management.

This module defines the core data structures for storing, manipulating, and
serializing extracted features.

Provides the base classes:

- :class:`FeaturesDataset` — Represents features from a single recording.
- :class:`FeaturesConcatDataset` — Manages multiple :class:`FeaturesDataset`
  objects as a unified dataset.

"""

from __future__ import annotations

import json
import os
import shutil
import warnings
from collections.abc import Callable
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from safetensors.numpy import save_file as _save_safetensors

from braindecode.datasets.base import (
    BaseConcatDataset,
    RecordDataset,
    _build_windowed_repr,
)

__all__ = [
    "FeaturesDataset",
    "FeaturesConcatDataset",
]


class FeaturesDataset(RecordDataset):
    r"""A dataset of features extracted from a single recording.

    This class holds features in a :class:`pandas.DataFrame` and provides an interface
    compatible with braindecode's dataset structure. A single object corresponds
    to one recording.

    Parameters
    ----------
    features : pandas.DataFrame
        A DataFrame where each row is a sample (e.g, EEG window)
        and each column is a feature.
    metadata : pandas.DataFrame, optional
        A DataFrame containing metadata for each sample, indexed consistently
        with `features`. Must include columns 'i_window_in_trial',
        'i_start_in_trial', 'i_stop_in_trial', and 'target'.
    description : dict or pandas.Series, optional
        Additional high-level information about the dataset.
    transform : callable, optional
        A function or transform to apply to the feature data.
    raw_info : dict, optional
        Information about the original raw recording (e.g., sampling rate,
        montage, channel names).
    raw_preproc_kwargs : dict, optional
        Keyword arguments used for preprocessing the raw data.
    window_kwargs : dict, optional
        Keyword arguments used for windowing the data.
    window_preproc_kwargs : dict, optional
        Keyword arguments used for preprocessing the windowed data.
    features_kwargs : dict, optional
        Keyword arguments used for feature extraction.

    Attributes
    ----------
    features : pandas.DataFrame
        Table of extracted features.
    n_features : int
        Number of feature columns in the dataset.
    metadata : pandas.DataFrame
        Metadata describing each window.
    transform : callable or None
        The transform applied to each sample.
    raw_info : dict or None
        Information about the raw recording.
    raw_preproc_kwargs : dict or None
        Parameters used during raw data preprocessing.
    window_kwargs : dict or None
        Parameters used during window segmentation.
    window_preproc_kwargs : dict or None
        Parameters used during window-level preprocessing.
    features_kwargs : dict or None
        Parameters used during feature extraction.
    crop_inds : numpy.ndarray of shape (n_samples, 3)
        Indices specifying window position within each trial:
        (i_window_in_trial, i_start_in_trial, i_stop_in_trial).
    y : list of int
        Target labels corresponding to each window.

    """

    def __init__(
        self,
        features: pd.DataFrame,
        metadata: pd.DataFrame | None = None,
        description: dict | pd.Series | None = None,
        transform: Callable | None = None,
        raw_info: Dict | None = None,
        raw_preproc_kwargs: Dict | None = None,
        window_kwargs: Dict | None = None,
        window_preproc_kwargs: Dict | None = None,
        features_kwargs: Dict | None = None,
    ):
        super().__init__(description, transform)
        self.features = features
        self.n_features = features.columns.size
        self.metadata = metadata
        self.raw_info = raw_info
        self.raw_preproc_kwargs = raw_preproc_kwargs
        self.window_kwargs = window_kwargs
        self.window_preproc_kwargs = window_preproc_kwargs
        self.features_kwargs = features_kwargs

        self.crop_inds = metadata.loc[
            :, ["i_window_in_trial", "i_start_in_trial", "i_stop_in_trial"]
        ].to_numpy()
        self.y = metadata.loc[:, "target"].to_list()

    def __getitem__(self, index: int) -> tuple[np.ndarray, int, list]:
        r"""Return the feature vector ``X``, target ``y`` and ``crop_inds`` of a window.

        ``X`` has shape ``(n_features,)`` and dtype float32; the ``transform``
        given at initialization, if any, is applied to it. Complex features
        raise ``TypeError``.
        """
        crop_inds = self.crop_inds[index].tolist()
        X = self.features.iloc[index].to_numpy()
        if np.iscomplexobj(X):  # float32 would silently drop the imaginary part
            raise TypeError(
                f"Window {index} has complex features; FeaturesDataset returns "
                f"real float32 vectors. Keep np.abs, np.real or np.angle of them."
            )
        X = X.astype("float32")  # a copy: transforms may edit X in place
        if self.transform is not None:
            X = self.transform(X)
        y = self.y[index]
        return X, y, crop_inds

    def __len__(self) -> int:
        return len(self.features.index)

    def _build_repr(self):
        b = _build_windowed_repr(
            type(self).__name__,
            len(self),
            self.raw_info,
            self.crop_inds,
            self.description,
            self.metadata,
        )
        b.add_row("features", ", ".join(map(str, self.features.columns)))
        return b


def _feature_stats(ds: FeaturesDataset, numeric_only: bool) -> tuple:
    """Count, mean and variance (``ddof=0``) of each feature column of ``ds``."""
    f = ds.features
    return (
        f.count(numeric_only=numeric_only),
        f.mean(numeric_only=numeric_only),
        f.var(ddof=0, numeric_only=numeric_only),
    )


def _pooled_var(
    counts: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    ddof: int,
    ddof_in: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compute the pooled variance across multiple datasets.

    This function combines per-dataset statistics (sample counts, means,
    and variances) into a single set of pooled statistics.

    Parameters
    ----------
    counts : ndarray of shape (n_datasets, n_features)
        Number of samples per feature in each dataset.
    means : ndarray of shape (n_datasets, n_features)
        Mean value of each feature per dataset.
    variances : ndarray of shape (n_datasets, n_features)
        Variance of each feature per dataset.
    ddof : int
        Delta degrees of freedom for the pooled variance (typically 1).
    ddof_in : int or None, optional
        Delta degrees of freedom used in the input variances. If None,
        it defaults to the same value as ``ddof``.

    Returns
    -------
    count : ndarray of shape (n_features,)
        Total number of samples across datasets, per feature.
    mean : ndarray of shape (n_features,)
        Pooled mean across all datasets.
    var : ndarray of shape (n_features,)
        Pooled variance across all datasets.

    """
    if ddof_in is None:
        ddof_in = ddof
    count = counts.sum(axis=0)
    mean = np.sum((counts / count) * means, axis=0)
    var = np.sum(((counts - ddof_in) / (count - ddof)) * variances, axis=0)
    var[:] += np.sum((counts / (count - ddof)) * (means**2), axis=0)
    var[:] -= (count / (count - ddof)) * (mean**2)
    var[:] = var.clip(min=0)
    return count, mean, var


def _features_inplace(method: str) -> Callable:
    """Make a method replacing every dataset's features by the result of
    ``pandas.DataFrame.<method>``; ``inplace=False`` raises ``ValueError``.

    pandas 3.1 deprecates ``inplace=`` (PDEP-8), so it is never passed on: the
    frame is replaced, and a reference to the old frame does not see the change.
    ``n_features`` is recomputed. When rows are dropped, each dataset's
    ``metadata``, ``y`` and ``crop_inds`` keep the surviving rows and the
    concat's cumulative sizes are recomputed.
    """

    def apply(self, *args, **kwargs) -> None:
        if kwargs.pop("inplace", True) is False:
            raise ValueError(
                f"{method}() operates in-place and does not support inplace=False. "
                f"Remove the inplace argument or set it to True."
            )
        for ds in self.datasets:
            features = getattr(ds.features, method)(*args, **kwargs)
            if not features.index.equals(ds.features.index):
                # rows were dropped: keep each window's metadata, target and crop
                rows = ds.features.index.get_indexer(features.index)
                ds.metadata = ds.metadata.iloc[rows]
                ds.y = [ds.y[i] for i in rows]
                ds.crop_inds = ds.crop_inds[rows]
            ds.features = features
            ds.n_features = features.columns.size
        self.cumulative_sizes = self.cumsum(self.datasets)

    apply.__name__ = method
    apply.__qualname__ = f"FeaturesConcatDataset.{method}"
    apply.__doc__ = (
        f"Apply :meth:`pandas.DataFrame.{method}` to the features of every "
        f"dataset and replace each dataset's ``features`` frame by the result "
        f"(``inplace=False`` is not supported)."
    )
    return apply


class FeaturesConcatDataset(BaseConcatDataset):
    r"""A concatenated dataset composed of multiple :class:`FeaturesDataset` objects.

    A :class:`braindecode.datasets.BaseConcatDataset` (same constructor
    arguments) that adds DataFrame-like operations across all contained
    datasets: statistics, z-scoring, in-place pandas methods, joining and
    conversion to a single table. Nested concat datasets are flattened.

    """

    def split(
        self,
        by: str | list[int] | list[list[int]] | dict[str, list[int]],
    ) -> dict[str, FeaturesConcatDataset]:
        r"""Split the dataset as :meth:`braindecode.datasets.BaseConcatDataset.split`.

        ``by`` is a description column name, a (list of) list of dataset
        indices, or a dict mapping split names to lists of dataset indices.
        Splitting by a column raises ``ValueError`` if a dataset has no value
        in it. Each split is a :class:`FeaturesConcatDataset` that keeps
        ``target_transform``.

        Examples
        --------
        >>> splits = concat_ds.split(by="subject_id")
        >>> splits = concat_ds.split(by={"train": [0, 1, 2], "test": [3, 4]})

        """
        return {
            name: FeaturesConcatDataset(
                split.datasets, target_transform=self.target_transform
            )
            for name, split in super().split(by).items()
        }

    def get_metadata(self) -> pd.DataFrame:
        r"""Return the window metadata of all datasets in one DataFrame.

        Each dataset's description entries are added as columns (overriding
        window metadata columns of the same name).

        Raises
        ------
        TypeError
            If one or more contained datasets are not instances
            of :class:`FeaturesDataset`.

        """
        non_conforming = [
            (i, type(ds).__name__)
            for i, ds in enumerate(self.datasets)
            if not isinstance(ds, FeaturesDataset)
        ]
        if non_conforming:
            raise TypeError(
                f"All datasets must be FeaturesDataset to access .metadata. "
                f"Non-conforming datasets: {non_conforming}."
            )
        return pd.concat([ds.metadata.assign(**ds.description) for ds in self.datasets])

    def save(self, path: str, overwrite: bool = False, offset: int = 0) -> None:
        r"""Save the concatenated dataset to a directory.

        Same layout and arguments as
        :meth:`braindecode.datasets.BaseConcatDataset.save`: one numbered
        subdirectory per dataset, with ``{i}-feat.safetensors`` (the features)
        and, if available, ``raw-info.fif`` in place of the signal FIF, and
        ``features_kwargs.json`` next to the other ``*_kwargs.json`` files.
        Reload with :func:`~eegdash.features.serialization.load_features_concat_dataset`.

        Parameters
        ----------
        path : str
            Parent directory, created if it does not exist.
        overwrite : bool, default=False
            If True, replace existing subdirectories that conflict with the new
            ones; otherwise raise ``FileExistsError``.
        offset : int, default=0
            Integer added to subdirectory names, to save a large dataset in
            chunks.

        """
        if len(self.datasets) == 0:
            raise ValueError(
                "FeaturesConcatDataset.save: cannot save an empty dataset "
                "(self.datasets is empty). Make sure feature extraction was "
                "produced for at least one recording."
            )
        os.makedirs(path, exist_ok=True)
        # as braindecode: with an offset the caller fills the directory piecewise
        path_contents = os.listdir(path) if offset == 0 else []
        n_sub_dirs = sum(os.path.isdir(os.path.join(path, e)) for e in path_contents)
        for i_ds, ds in enumerate(self.datasets, start=offset):
            if str(i_ds) in path_contents:
                path_contents.remove(str(i_ds))
            sub_dir = os.path.join(path, str(i_ds))
            if os.path.exists(sub_dir):
                if not overwrite:
                    raise FileExistsError(
                        f"Subdirectory '{sub_dir}' (dataset index {i_ds}) "
                        f"already exists. To overwrite, pass overwrite=True. To save "
                        f"elsewhere, change the path argument. To resume a partial "
                        f"save, use the offset parameter."
                    )
                shutil.rmtree(sub_dir)
            os.makedirs(sub_dir)
            _save_safetensors(
                {col: ds.features[col].values for col in ds.features.columns},
                os.path.join(sub_dir, f"{i_ds}-feat.safetensors"),
            )
            if ds.raw_info is not None:
                ds.raw_info.save(os.path.join(sub_dir, "raw-info.fif"), overwrite=True)
            self._save_metadata(sub_dir, ds)
            self._save_description(sub_dir, ds.description)
            self._save_kwargs(sub_dir, ds)
        if overwrite and i_ds + 1 < n_sub_dirs:
            warnings.warn(
                f"overwrite=True saved {i_ds + 1} dataset(s), but {n_sub_dirs} "
                f"subdirectories existed before. Subdirectories "
                f"{list(range(i_ds + 1, n_sub_dirs))} were not overwritten and "
                f"may contain stale data."
            )
        if path_contents:
            warnings.warn(
                f"Directory '{path}' contains other subdirectories or files not "
                f"written by this save: {path_contents}."
            )

    @staticmethod
    def _save_kwargs(sub_dir: str, ds: FeaturesDataset):
        """Save braindecode's ``*_kwargs.json`` files and ``features_kwargs.json``."""
        BaseConcatDataset._save_kwargs(sub_dir, ds)
        if ds.features_kwargs is not None:
            with open(os.path.join(sub_dir, "features_kwargs.json"), "w") as f:
                json.dump(ds.features_kwargs, f, indent=2)

    def to_dataframe(
        self,
        include_metadata: bool | str | List[str] = False,
        include_target: bool = False,
        include_crop_inds: bool = False,
    ) -> pd.DataFrame:
        r"""Convert the concatenated dataset into a single unified pandas DataFrame.

        This method flattens the collection of individual recording datasets into
        one table, allowing for the selective inclusion of metadata, target
        labels, and window-cropping indices alongside features.

        Parameters
        ----------
        include_metadata : bool, str, or list of str, default=False
            Controls the inclusion of window-level metadata:

            - If **True** — includes all metadata columns available in the
               underlying datasets, and ``i_dataset``.
            - If **str** or **list of str** — includes only the specified
               metadata column(s).
            - If **False** — excludes metadata (unless overridden by other
               flags).
        include_target : bool, default=False
            If True, ensures the 'target' column is included in the resulting
            DataFrame.
        include_crop_inds : bool, default=False
            If True, includes the internal windowing indices: 'i_dataset',
            'i_window_in_trial', 'i_start_in_trial', and 'i_stop_in_trial'.

        Returns
        -------
        pd.DataFrame
            A concatenated DataFrame where each row represents a sample (window)
            and columns contain features and requested metadata.

        Notes
        -----
        When metadata columns and feature columns share the same name, the
        metadata columns are suffixed with ``_metadata`` to avoid name
        collisions. Requested metadata columns come before the features,
        except with ``include_target`` alone, where ``target`` comes last.

        Examples
        --------
        >>> df = concat_ds.to_dataframe()
        >>> df = concat_ds.to_dataframe(include_metadata=["subject_id"], include_target=True)

        """
        # merge on the index, as DataFrame.join does: join's lsuffix/rsuffix
        # are deprecated in pandas 3.1 and its replacement needs pandas 3.1
        if include_metadata is False and not include_crop_inds:
            dataframes = [
                ds.features.merge(
                    ds.metadata[["target"]],
                    how="left",
                    left_index=True,
                    right_index=True,
                    suffixes=("", "_metadata"),
                )
                if include_target
                else ds.features
                for ds in self.datasets
            ]
            return pd.concat(dataframes, axis=0, ignore_index=True)
        if include_metadata is True:
            cols = self.datasets[0].metadata.columns.tolist()
            include_dataset = True
        else:
            cols = (
                [include_metadata]
                if isinstance(include_metadata, str)
                else list(include_metadata or [])
            )
            if include_crop_inds:
                cols += [
                    "i_dataset",
                    "i_window_in_trial",
                    "i_start_in_trial",
                    "i_stop_in_trial",
                ]
            if include_target:
                cols.append("target")
            cols = list(dict.fromkeys(cols))
            include_dataset = "i_dataset" in cols
            if include_dataset:
                cols.remove("i_dataset")
        dataframes = [
            ds.metadata[cols].merge(
                ds.features,
                how="right",
                left_index=True,
                right_index=True,
                suffixes=("_metadata", ""),
            )
            for ds in self.datasets
        ]
        if include_dataset:
            for i, df in enumerate(dataframes):
                df.insert(loc=0, column="i_dataset", value=i)
        return pd.concat(dataframes, axis=0, ignore_index=True)

    def _numeric_columns(self) -> pd.Index:
        """Numeric feature columns (all datasets share the first one's columns)."""
        return self.datasets[0].features.select_dtypes(include=np.number).columns

    def _dataset_stats(self, numeric_only: bool, n_jobs: int) -> tuple:
        """Count, mean and variance (``ddof=0``) arrays, one row per dataset."""
        stats = Parallel(n_jobs)(
            delayed(_feature_stats)(ds, numeric_only) for ds in self.datasets
        )
        return tuple(map(np.array, zip(*stats)))

    def count(self, numeric_only: bool = False, n_jobs: int = 1) -> pd.Series:
        r"""Count non-NA cells of each feature column across all datasets.

        ``numeric_only`` is passed to pandas; ``n_jobs`` datasets are processed
        in parallel.
        """
        count = self._dataset_stats(numeric_only, n_jobs)[0].sum(axis=0)
        return pd.Series(count, index=self._numeric_columns())

    def mean(self, numeric_only: bool = False, n_jobs: int = 1) -> pd.Series:
        r"""Mean of each feature column across all datasets.

        The per-dataset means are averaged, weighted by their sample counts.
        ``numeric_only`` is passed to pandas; ``n_jobs`` datasets are processed
        in parallel.
        """
        counts, means, _ = self._dataset_stats(numeric_only, n_jobs)
        mean = np.sum((counts / counts.sum(axis=0, keepdims=True)) * means, axis=0)
        return pd.Series(mean, index=self._numeric_columns())

    def var(
        self, ddof: int = 1, numeric_only: bool = False, n_jobs: int = 1
    ) -> pd.Series:
        r"""Variance of each feature column across all datasets.

        Pooled from the within-dataset variances and the between-dataset mean
        differences, with ``ddof`` delta degrees of freedom. ``numeric_only``
        is passed to pandas; ``n_jobs`` datasets are processed in parallel.
        """
        _, _, var = _pooled_var(*self._dataset_stats(numeric_only, n_jobs), ddof, 0)
        return pd.Series(var, index=self._numeric_columns())

    def std(
        self, ddof: int = 1, numeric_only: bool = False, eps: float = 0, n_jobs: int = 1
    ) -> pd.Series:
        r"""Standard deviation ``sqrt(var + eps)`` of each feature column.

        See :meth:`var` for ``ddof``, ``numeric_only`` and ``n_jobs``.
        """
        return np.sqrt(
            self.var(ddof=ddof, numeric_only=numeric_only, n_jobs=n_jobs) + eps
        )

    def zscore(
        self, ddof: int = 1, numeric_only: bool = False, eps: float = 0, n_jobs: int = 1
    ) -> None:
        r"""Z-score the numeric feature columns in place with pooled statistics.

        Each column becomes ``(x - mean) / sqrt(var + eps)``, with the mean and
        variance of :meth:`mean` and :meth:`var`.
        """
        _, mean, var = _pooled_var(*self._dataset_stats(numeric_only, n_jobs), ddof, 0)
        std = np.sqrt(var + eps)
        for ds in self.datasets:
            cols = self._numeric_columns()
            # Whole-column replacement, not ``.loc[:, cols] =``: pandas 2.2+
            # refuses to silently downcast a float result into an int64
            # column and raises TypeError; replacing the columns wholesale
            # adopts the float dtype of the right-hand side.
            ds.features[cols] = (ds.features[cols] - mean) / std

    fillna = _features_inplace("fillna")
    replace = _features_inplace("replace")
    interpolate = _features_inplace("interpolate")
    dropna = _features_inplace("dropna")
    drop = _features_inplace("drop")

    def join(self, concat_dataset: FeaturesConcatDataset, **kwargs) -> None:
        r"""Join columns with another FeaturesConcatDataset in-place.

        Both collections must contain the same number of datasets, and
        corresponding datasets must have matching lengths. ``kwargs`` are
        passed to :meth:`pandas.DataFrame.join`.

        Raises
        ------
        AssertionError
            If the number of datasets or the lengths of corresponding
            datasets do not match.

        """
        assert len(self.datasets) == len(concat_dataset.datasets)
        for ds1, ds2 in zip(self.datasets, concat_dataset.datasets):
            assert len(ds1) == len(ds2)
            ds1.features = ds1.features.join(ds2.features, **kwargs)
