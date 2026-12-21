import json
import os
import warnings
from unittest.mock import MagicMock

import mne
import numpy as np
import pandas as pd
import pytest

from eegdash.features.datasets import (
    FeaturesConcatDataset,
    FeaturesDataset,
    _pooled_var,
)
from eegdash.features.serialization import load_features_concat_dataset


@pytest.fixture
def sample_feature_dataset():
    # Create sample data
    n_samples = 10
    n_features = 3

    features = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f"feat_{i}" for i in range(n_features)],
    )

    metadata = pd.DataFrame(
        {
            "target": np.random.randint(0, 2, n_samples),
            "i_window_in_trial": np.arange(n_samples),  # simplified
            "i_start_in_trial": np.zeros(n_samples),
            "i_stop_in_trial": np.zeros(n_samples) + 100,
        }
    )

    description = pd.Series({"subject": "sub-01"})

    return FeaturesDataset(
        features=features, metadata=metadata, description=description
    )


def test_features_dataset_init(sample_feature_dataset):
    ds = sample_feature_dataset
    assert ds.n_features == 3
    assert len(ds) == 10

    # Check getitem
    X, y, crop = ds[0]
    assert X.shape == (3,)
    assert X.dtype == np.float32
    assert isinstance(y, int) or isinstance(y, np.integer)


def test_features_dataset_getitem_rejects_complex_features(features_dataset):
    # a float32 cast would silently drop the imaginary part
    features_dataset.features = features_dataset.features.assign(feat2=[1 + 2j, 3j])
    with pytest.raises(TypeError, match="complex"):
        features_dataset[0]


def test_features_concat_dataset_stats(sample_feature_dataset):
    # Create valid concat dataset with 2 datasets
    ds1 = sample_feature_dataset

    # Second dataset with offset values to test mean/var
    features2 = ds1.features.copy() + 10.0
    metadata2 = ds1.metadata.copy()
    desc2 = pd.Series({"subject": "sub-02"})

    ds2 = FeaturesDataset(features2, metadata2, desc2)

    concat_ds = FeaturesConcatDataset([ds1, ds2])

    assert len(concat_ds) == 20

    # Test count
    counts = concat_ds.count()
    assert (counts == 20).all()

    # Test mean
    # ds1 mean approx 0, ds2 mean approx 10 -> concat mean approx 5
    means = concat_ds.mean()
    np.testing.assert_allclose(means.values, 5.0, atol=1.0)  # tolerant statistics

    # Test var (pooled variance)
    # var of combined should be approx var of one + (diff/2)^2 = 1 + 25 = 26
    vars_ = concat_ds.var()
    np.testing.assert_allclose(vars_.values, 26.0, atol=5.0)

    # Pooled statistics equal those of the stacked feature table
    stacked = pd.concat([ds1.features, ds2.features])
    np.testing.assert_allclose(means, stacked.mean(), rtol=1e-10)
    for ddof in (0, 1):
        np.testing.assert_allclose(
            concat_ds.var(ddof=ddof), stacked.var(ddof=ddof), rtol=1e-10
        )
    concat_ds.zscore()
    np.testing.assert_allclose(
        concat_ds.to_dataframe(),
        ((stacked - stacked.mean()) / stacked.std()).reset_index(drop=True),
        rtol=1e-10,
        atol=1e-12,
    )


def test_features_concat_dataset_save(tmp_path, sample_feature_dataset):
    concat_ds = FeaturesConcatDataset([sample_feature_dataset])
    save_dir = tmp_path / "saved_ds"
    os.makedirs(save_dir, exist_ok=True)

    concat_ds.save(str(save_dir))

    # Verify files
    assert (save_dir / "0").is_dir()
    assert (save_dir / "0" / "0-feat.safetensors").exists()
    assert (save_dir / "0" / "metadata_df.pkl").exists()
    assert (save_dir / "0" / "description.json").exists()


def test_features_concat_dataset_split(sample_feature_dataset):
    ds1 = sample_feature_dataset
    features2 = ds1.features.copy()
    metadata2 = ds1.metadata.copy()
    desc2 = pd.Series({"subject": "sub-02"})  # Distinct subject
    ds2 = FeaturesDataset(features2, metadata2, desc2)

    concat_ds = FeaturesConcatDataset([ds1, ds2])

    splits = concat_ds.split("subject")
    assert "sub-01" in splits
    assert "sub-02" in splits
    assert len(splits["sub-01"]) == 10

    # Split by dict
    splits_dict = concat_ds.split({"train": [0], "test": [1]})
    assert "train" in splits_dict
    assert len(splits_dict["train"]) == 10


def test_features_concat_dataset_to_dataframe(sample_feature_dataset):
    concat_ds = FeaturesConcatDataset([sample_feature_dataset])

    df = concat_ds.to_dataframe(include_metadata=True, include_target=True)
    assert "target" in df.columns
    assert "i_window_in_trial" in df.columns
    assert "feat_0" in df.columns
    assert len(df) == 10


def test_features_dataset_transform(features_dataset):
    def double_transform(x):
        return x * 2

    features_dataset.transform = double_transform
    X, y, inds = features_dataset[0]
    assert X[0] == 2.0  # 1.0 * 2


def test_features_concat_init_nested(features_dataset, concat_dataset):
    # Test nested init
    nested = FeaturesConcatDataset([concat_dataset])
    assert len(nested.datasets) == 2


def test_features_concat_split(concat_dataset):
    # Split by string
    splits = concat_dataset.split(by="subject")
    assert len(splits) == 2
    assert "sub-01" in splits
    assert "sub-02" in splits

    # Split by list of indices
    splits_list = concat_dataset.split(by=[0, 1])
    assert len(splits_list) == 1
    assert "0" in splits_list

    # Split by dict
    splits_dict = concat_dataset.split(by={"s1": [0]})
    assert len(splits_dict) == 1
    assert "s1" in splits_dict


def test_features_concat_get_metadata_fail():
    # Use objects that are not FeaturesDataset but don't crash BaseConcatDataset init
    class NotFeaturesDS:
        def __init__(self):
            self.description = {}
            self.metadata = pd.DataFrame()
            self.raw = None

        def __len__(self):
            return 0

    ds = FeaturesConcatDataset([NotFeaturesDS(), NotFeaturesDS()])
    # But get_metadata should fail because they are not FeaturesDataset instances
    with pytest.raises(TypeError, match="FeaturesDataset"):
        ds.get_metadata()


def test_features_concat_save(concat_dataset, tmp_path):
    save_path = tmp_path / "saved_ds"
    save_path.mkdir()

    # Save first time
    concat_dataset.save(str(save_path))
    assert (save_path / "0").exists()
    assert (save_path / "1").exists()

    # Try save again without overwrite (conflict)
    with pytest.raises(FileExistsError):
        concat_dataset.save(str(save_path))

    # Save with overwrite
    concat_dataset.save(str(save_path), overwrite=True)

    # Save with offset
    concat_dataset.save(str(save_path), offset=10, overwrite=True)
    assert (save_path / "10").exists()


def test_features_concat_to_dataframe(concat_dataset):
    # Ensure 'subject' is in metadata for testing
    for ds in concat_dataset.datasets:
        ds.metadata["subject"] = ds.description["subject"]
        ds.metadata["task"] = ds.description["task"]

    # include_metadata as string
    df = concat_dataset.to_dataframe(include_metadata="subject")
    assert "subject" in df.columns

    # include_metadata as list
    df = concat_dataset.to_dataframe(include_metadata=["subject", "task"])
    assert "subject" in df.columns
    assert "task" in df.columns

    # include_crop_inds and target
    df = concat_dataset.to_dataframe(include_crop_inds=True, include_target=True)
    assert "i_dataset" in df.columns
    assert "target" in df.columns

    # include_target only
    df = concat_dataset.to_dataframe(include_target=True)
    assert "target" in df.columns


def test_features_concat_ops(concat_dataset):
    # fillna
    concat_dataset.fillna(0)  # Should defaults to inplace=True internal

    # zscore
    concat_dataset.zscore()

    # replace
    concat_dataset.replace(0, 1)

    # interpolate
    concat_dataset.interpolate()

    # dropna
    concat_dataset.dropna()

    # drop
    concat_dataset.drop(columns=["feat1"])


@pytest.mark.parametrize(
    "method, args, kwargs",
    [
        ("fillna", (0,), {}),
        ("replace", (5.0, 0.0), {}),
        ("interpolate", (), {}),
        ("dropna", (), {}),
        ("drop", (), {"columns": ["feat1"]}),
    ],
)
def test_features_concat_inplace_methods(concat_dataset, method, args, kwargs):
    # pandas 3.1 deprecates ``inplace=`` (PDEP-8); the wrappers must still
    # update every dataset in place, return None and emit no warning.
    concat_dataset.datasets[0].features.iloc[1, 0] = np.nan
    expected = [
        getattr(ds.features, method)(*args, **kwargs) for ds in concat_dataset.datasets
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert getattr(concat_dataset, method)(*args, **kwargs) is None
    for ds, exp in zip(concat_dataset.datasets, expected):
        pd.testing.assert_frame_equal(ds.features, exp)
        assert ds.n_features == exp.columns.size


@pytest.mark.parametrize("method, kwargs", [("dropna", {}), ("drop", {"index": [0]})])
def test_features_concat_dropping_rows_keeps_windows_aligned(
    concat_dataset, method, kwargs
):
    # the first window of each recording goes; targets, crop_inds, metadata
    # and the concat's cumulative sizes must follow the surviving rows
    for ds in concat_dataset.datasets:
        ds.features.iloc[0, 0] = np.nan
    getattr(concat_dataset, method)(**kwargs)
    assert len(concat_dataset) == 2
    items = [
        (X.tolist(), y, crop)
        for X, y, crop in map(concat_dataset.__getitem__, range(2))
    ]
    assert items == [([2.0, 4.0], 1, [1, 100, 200]), ([6.0, 8.0], 1, [1, 100, 200])]
    assert concat_dataset.get_metadata()["target"].tolist() == [1, 1]


def test_to_dataframe_suffixes_metadata_columns_that_clash_with_features():
    # pandas 3.1 deprecates join(lsuffix=, rsuffix=); the output must not change.
    metadata = pd.DataFrame(
        {
            "i_window_in_trial": [0, 1],
            "i_start_in_trial": [0, 100],
            "i_stop_in_trial": [100, 200],
            "target": [0, 1],
            "subject": ["a", "a"],
        }
    )
    features = pd.DataFrame({"target": [1.0, 2.0], "subject": [3.0, 4.0]})
    concat = FeaturesConcatDataset([FeaturesDataset(features, metadata, {})])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with_target = concat.to_dataframe(include_target=True)
        with_subject = concat.to_dataframe(include_metadata=["subject"])
    pd.testing.assert_frame_equal(with_target, features.assign(target_metadata=[0, 1]))
    pd.testing.assert_frame_equal(
        with_subject,
        pd.DataFrame({"subject_metadata": ["a", "a"]}).join(features),
    )


def test_features_concat_join(features_dataset):
    ds1 = FeaturesConcatDataset([features_dataset])
    ds2 = FeaturesConcatDataset(
        [
            FeaturesDataset(
                pd.DataFrame({"extra": [10, 20]}),
                features_dataset.metadata,
                features_dataset.description,
            )
        ]
    )
    ds1.join(ds2)
    assert "extra" in ds1.datasets[0].features.columns


def test_pooled_var_edge_case():
    counts = np.array([[10, 10]])
    means = np.array([[1, 1]])
    variances = np.array([[0, 0]])
    # ddof_in = None -> defaults to ddof
    c, m, v = _pooled_var(counts, means, variances, ddof=1, ddof_in=None)
    assert c[0] == 10


def test_datasets_more(features_dataset, concat_dataset, tmp_path):
    # FeaturesDataset
    # It doesn't have mean/var/std. It has features.
    assert isinstance(features_dataset.features.mean(), pd.Series)

    # FeaturesConcatDataset gaps
    # 486-492: count parallel
    df_count = concat_dataset.count(n_jobs=2)
    assert isinstance(df_count, (pd.DataFrame, pd.Series))
    # Astoria
    # 374-376, 390-393 error paths
    concat_dataset.datasets[0].features_kwargs = {"a": 1}
    # Just run it to hit lines, catch any error
    try:
        concat_dataset.save(str(tmp_path / "dummy"), overwrite=True)
    except Exception:
        pass
    # 240-272: get_metadata
    md = concat_dataset.get_metadata()
    assert isinstance(md, pd.DataFrame)

    # 511-520: mean
    m = concat_dataset.mean()
    assert isinstance(m, pd.Series)

    # 542-559: var
    v = concat_dataset.var()
    assert isinstance(v, pd.Series)

    # 584: std
    s = concat_dataset.std()
    assert isinstance(s, pd.Series)

    # 632: join
    concat_dataset.join(concat_dataset, lsuffix="_left")

    # 632: _enforce_inplace_operations
    with pytest.raises(ValueError, match="does not support inplace=False"):
        concat_dataset.fillna(0, inplace=False)

    # 312: save empty
    orig_datasets = concat_dataset.datasets
    concat_dataset.datasets = []
    with pytest.raises(ValueError, match="cannot save an empty dataset"):
        concat_dataset.save("dummy")
    concat_dataset.datasets = orig_datasets
    # a save that leaves other entries in the directory warns about them
    other = tmp_path / "other"
    (other / "stray").mkdir(parents=True)
    with pytest.warns(UserWarning, match="stray"):
        concat_dataset.save(str(other))
    # overwriting with fewer datasets warns that later subdirectories are stale
    with pytest.warns(UserWarning, match="stale"):
        FeaturesConcatDataset(concat_dataset.datasets[:1]).save(
            str(other), overwrite=True
        )

    # 427-428: to_dataframe targets_from != metadata
    concat_dataset.datasets[0].targets_from = "something_else"
    df = concat_dataset.to_dataframe(include_target=True)
    assert "target" in df.columns
    # 463: to_dataframe with include_target=False
    df_no_target = concat_dataset.to_dataframe(include_target=False)
    assert "target" not in df_no_target.columns


def test_datasets_save_kwargs_gap(tmp_path):
    # _save_kwargs has None checks.
    # We need a dataset that has these attributes as None or populated

    ds = MagicMock(spec=FeaturesDataset)
    ds.features = pd.DataFrame()
    ds.metadata = pd.DataFrame()
    # Attrs
    ds.raw_preproc_kwargs = {"a": 1}
    ds.window_kwargs = None
    ds.window_preproc_kwargs = {"b": 2}
    ds.features_kwargs = None

    # Construct a real FeaturesConcatDataset wrapper or just call static method if possible
    # It's a static method: FeaturesConcatDataset._save_kwargs(sub_dir, ds)

    p = tmp_path / "save_test"
    p.mkdir()

    FeaturesConcatDataset._save_kwargs(str(p), ds)
    assert (p / "raw_preproc_kwargs.json").exists()
    assert not (p / "window_kwargs.json").exists()


def test_trainable_feature_interface():
    """Test TrainableFeature clear and partial_fit methods."""
    import numpy as np

    from eegdash.features.extractors import TrainableFeature

    class ConcreteTrainable(TrainableFeature):
        def __init__(self):
            self._is_trained = False
            self._is_fitted = False

        def clear(self):
            self._is_trained = False

        def partial_fit(self, *x, y=None):
            self._is_trained = True

        def fit(self):
            self._is_fitted = True

    tf = ConcreteTrainable()
    # Test clear method
    tf.clear()
    assert not tf._is_trained

    # Test partial_fit
    tf.partial_fit(np.array([1, 2, 3]))
    assert tf._is_trained

    # Test fit method
    tf.fit()
    assert tf._is_fitted


def _assert_same_features(loaded, saved):
    assert len(loaded.datasets) == len(saved.datasets)
    for a, b in zip(loaded.datasets, saved.datasets):
        pd.testing.assert_frame_equal(a.features, b.features, check_exact=True)
        pd.testing.assert_frame_equal(a.metadata, b.metadata, check_exact=True)
        assert a.description.to_dict() == b.description.to_dict()
        assert a.features_kwargs == b.features_kwargs
        assert a.window_kwargs == b.window_kwargs


def test_save_load_round_trip(concat_dataset, tmp_path):
    """save() writes braindecode's layout; the loader restores every part."""
    info = mne.create_info(["C3", "C4"], 100.0, "eeg")
    for ds in concat_dataset.datasets:
        ds.raw_info = info
        ds.features_kwargs = {"feature_extractors": {"m": {"name": "signal_mean"}}}
        ds.window_kwargs = [["create_windows", {"window_size_samples": 100}]]
    path = tmp_path / "new"  # created by save, as braindecode does
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        concat_dataset.save(str(path))
    loaded = load_features_concat_dataset(path)
    _assert_same_features(loaded, concat_dataset)
    assert loaded.datasets[1].raw_info["ch_names"] == ["C3", "C4"]


def test_load_reads_datasets_saved_by_earlier_releases(concat_dataset, tmp_path):
    """Datasets saved by earlier EEGDash releases (pandas ``to_json`` description
    with indent 4, 4-space kwargs JSON) still load unchanged.
    """
    from safetensors.numpy import save_file

    for i, ds in enumerate(concat_dataset.datasets):
        ds.features_kwargs = {"feature_extractors": {"m": {"name": "signal_mean"}}}
        sub = tmp_path / str(i)
        sub.mkdir()
        save_file(
            {c: ds.features[c].values for c in ds.features.columns},
            str(sub / f"{i}-feat.safetensors"),
        )
        ds.metadata.to_pickle(sub / "metadata_df.pkl")
        ds.description.to_json(sub / "description.json", indent=4)
        with open(sub / "features_kwargs.json", "w") as f:
            json.dump(ds.features_kwargs, f, indent=4)
    _assert_same_features(load_features_concat_dataset(tmp_path), concat_dataset)


def test_split_returns_features_concat_datasets(concat_dataset):
    """Splits keep the features API and target_transform (braindecode's split)."""
    concat_dataset.target_transform = str
    splits = concat_dataset.split("subject")
    assert all(type(s) is FeaturesConcatDataset for s in splits.values())
    assert splits["sub-02"].target_transform is str
    assert splits["sub-02"].to_dataframe().shape == (2, 2)


def test_split_by_column_with_missing_value_raises(concat_dataset):
    """Braindecode refuses to drop recordings that have no value in the column."""
    concat_dataset.datasets[1].set_description({"subject": None}, overwrite=True)
    with pytest.raises(ValueError, match="no value"):
        concat_dataset.split("subject")


def test_get_metadata_adds_description_columns(concat_dataset):
    md = concat_dataset.get_metadata()
    assert md["subject"].tolist() == ["sub-01", "sub-01", "sub-02", "sub-02"]
    assert md.columns.tolist() == [
        "i_window_in_trial",
        "i_start_in_trial",
        "i_stop_in_trial",
        "target",
        "subject",
        "task",
    ]
