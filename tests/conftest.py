import sys
from pathlib import Path

import pytest
from requests import ConnectionError
from requests.adapters import HTTPAdapter

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eegdash.http_api_client import DEFAULT_API_URL
from eegdash.paths import get_default_cache_dir


@pytest.fixture(autouse=True)
def _offline_catalogue(request, monkeypatch):
    """Keep optional catalogue lookups local during the default test suite."""
    if request.node.get_closest_marker("network"):
        return
    send = HTTPAdapter.send

    def send_offline(self, prepared, *args, **kwargs):
        if prepared.url.startswith(f"{DEFAULT_API_URL}/"):
            raise ConnectionError(
                "Live EEGDash catalogue tests require the network marker"
            )
        return send(self, prepared, *args, **kwargs)

    monkeypatch.setattr(HTTPAdapter, "send", send_offline)


@pytest.fixture(scope="session")
def cache_dir():
    """Provide a shared cache directory for tests that need to cache datasets.

    This fixture ensures all tests use the same cache directory (via
    get_default_cache_dir()) to avoid redundant downloads across test runs.
    The directory is created if it doesn't exist.

    Returns
    -------
    Path
        The shared cache directory path.

    """
    cache_dir = Path(get_default_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Using cache directory: {cache_dir}")
    return cache_dir


@pytest.fixture(autouse=True)
def _reset_dataset_snapshot_cache(tmp_path_factory):
    """Isolate the snapshot module's in-memory and on-disk caches per test.

    Mirrors the autouse fixture in ``tests/unit_tests/dataset/conftest.py``
    so tests at the ``tests/`` root (``test_nemar_client.py``, etc.) get
    the same isolation. Without this,
    CI environments where ``get_default_cache_dir()`` resolves to a
    read-only or test-run-shared path produce flaky failures: the
    "primed → fetch fails → expect source=='cached'" tests instead see
    the package-CSV fallback because the disk write was lost.
    """
    import eegdash.dataset.snapshot as snapshot_mod

    tmp_cache = tmp_path_factory.mktemp("snapshot_cache")
    original_get_cache = snapshot_mod.get_default_cache_dir
    snapshot_mod.get_default_cache_dir = lambda: tmp_cache

    snapshot_mod._INSTANCE_CACHE.clear()
    try:
        yield
    finally:
        snapshot_mod._INSTANCE_CACHE.clear()
        snapshot_mod.get_default_cache_dir = original_get_cache


@pytest.fixture(scope="session")
def bids_mini_dataset_path(cache_dir: Path):
    """Get the path to the mini BIDS dataset for benchmark tests.

    This fixture provides a consistent path to the ds005509-bdf-mini dataset
    used in performance/benchmark tests. If the dataset doesn't exist,
    the test will be skipped.

    Parameters
    ----------
    cache_dir : Path
        The shared cache directory from the cache_dir fixture.

    Returns
    -------
    Path
        Path to the mini BIDS dataset.

    """
    path = cache_dir / "ds005509-bdf-mini"
    if not path.exists():
        pytest.skip(f"BIDS dataset not found at {path}")
    return path


import numpy as np
import pandas as pd

from eegdash.features.datasets import FeaturesConcatDataset, FeaturesDataset


@pytest.fixture
def features_dataset():
    df = pd.DataFrame({"feat1": [1.0, 2.0], "feat2": [3.0, 4.0]})
    metadata = pd.DataFrame(
        {
            "i_window_in_trial": [0, 1],
            "i_start_in_trial": [0, 100],
            "i_stop_in_trial": [100, 200],
            "target": [0, 1],
        }
    )
    description = {"subject": "sub-01", "task": "rest"}
    return FeaturesDataset(df, metadata, description)


@pytest.fixture
def concat_dataset(features_dataset):
    ds2 = FeaturesDataset(
        pd.DataFrame({"feat1": [5.0, 6.0], "feat2": [7.0, 8.0]}),
        pd.DataFrame(
            {
                "i_window_in_trial": [0, 1],
                "i_start_in_trial": [0, 100],
                "i_stop_in_trial": [100, 200],
                "target": [0, 1],
            }
        ),
        {"subject": "sub-02", "task": "task"},
    )
    return FeaturesConcatDataset([features_dataset, ds2])


@pytest.fixture
def signal_2d():
    return np.random.randn(2, 100)


import shutil

from braindecode.datautil import load_concat_dataset
from braindecode.preprocessing import (
    Preprocessor,
    create_windows_from_events,
    preprocess,
)
from eegdash import EEGDashDataset
from eegdash.hbn.preprocessing import hbn_ec_ec_reannotation
from eegdash.logging import logger


@pytest.fixture(scope="session")
def eeg_dash_dataset(cache_dir: Path):
    """Fixture to create an instance of EEGDashDataset."""
    try:
        return EEGDashDataset(
            query={
                "dataset": "ds005514",
                "task": "RestingState",
                "subject": "NDARDB033FW5",
            },
            cache_dir=cache_dir,
        )
    except OSError as e:
        if "Incomplete download" in str(e) or "download" in str(e).lower():
            pytest.skip(f"S3 download failed (flaky network): {e}")
        raise


@pytest.fixture(scope="session")
def preprocess_instance(eeg_dash_dataset, cache_dir: Path):
    """Fixture to create an instance of EEGDashDataset with preprocessing."""
    selected_channels = [
        "E22",
        "E9",
        "E33",
        "E24",
        "E11",
        "E124",
        "E122",
        "E29",
        "E6",
        "E111",
        "E45",
        "E36",
        "E104",
        "E108",
        "E42",
        "E55",
        "E93",
        "E58",
        "E52",
        "E62",
        "E92",
        "E96",
        "E70",
        "Cz",
    ]
    pre_processed_dir = cache_dir / "preprocessed"
    pre_processed_dir.mkdir(parents=True, exist_ok=True)
    loaded_ds = None
    if pre_processed_dir.exists() and any(pre_processed_dir.iterdir()):
        try:
            loaded_ds = load_concat_dataset(
                pre_processed_dir,
                preload=True,
            )
        except Exception as e:
            logger.warning(f"Failed to load dataset, recreating: {e}")

    if loaded_ds is not None:
        return loaded_ds

    if pre_processed_dir.exists():
        # folder with issue or empty, erasing and creating again
        shutil.rmtree(pre_processed_dir)
    pre_processed_dir.mkdir(parents=True, exist_ok=True)

    preprocessors = [
        hbn_ec_ec_reannotation(),
        Preprocessor(
            "pick_channels",
            ch_names=selected_channels,
        ),
        Preprocessor("resample", sfreq=128),
        Preprocessor("filter", l_freq=1, h_freq=55),
    ]

    try:
        eeg_dash_dataset = preprocess(
            eeg_dash_dataset, preprocessors, n_jobs=-1, save_dir=pre_processed_dir
        )
    except OSError as e:
        if "Incomplete download" in str(e) or "download" in str(e).lower():
            pytest.skip(f"S3 download failed (flaky network): {e}")
        raise

    return eeg_dash_dataset


@pytest.fixture(scope="session")
def windows_ds(preprocess_instance):
    """Fixture to create windows from the preprocessed EEG dataset."""
    windows = create_windows_from_events(
        preprocess_instance,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=256,
        preload=True,
    )
    return windows
