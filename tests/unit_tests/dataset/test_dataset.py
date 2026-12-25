import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from joblib import Parallel

from eegdash.api import EEGDash
from eegdash.dataset import EEGChallengeDataset, EEGDashDataset
from eegdash.dataset.base import EEGDashRaw
from eegdash.schemas import create_record

# These tests hit the live metadata API and S3 and can be slow/flaky on
# constrained networks. By default, run a small smoke subset; opt into the full
# matrix with `EEGDASH_TEST_ALL_RELEASES=1` or `EEGDASH_TEST_RELEASES=R1,R5,...`.
_ALL_RELEASE_FILES = {
    "R1": 1342,
    "R2": 1405,
    "R3": 1812,
    "R4": 3342,
    "R5": 3326,
    "R6": 1227,
    "R7": 3100,
    "R8": 2320,
    "R9": 2885,
    "R10": 2516,
    "R11": 3397,
}

_env_releases = os.getenv("EEGDASH_TEST_RELEASES", "").strip()
if _env_releases:
    RELEASES = [r.strip() for r in _env_releases.split(",") if r.strip()]
elif os.getenv("EEGDASH_TEST_ALL_RELEASES", "").strip() == "1":
    RELEASES = list(_ALL_RELEASE_FILES.keys())
else:
    RELEASES = ["R5"]

RELEASE_FILES = [(r, _ALL_RELEASE_FILES[r]) for r in RELEASES]


def _load_release(release, cache_dir: Path):
    ds = EEGChallengeDataset(release=release, mini=False, cache_dir=cache_dir)
    getattr(ds, "description", None)
    return ds


@pytest.mark.network
def test_eeg_challenge_dataset_initialization(cache_dir: Path):
    """Test the initialization of EEGChallengeDataset."""
    dataset = EEGChallengeDataset(release="R5", mini=False, cache_dir=cache_dir)

    release = "R5"
    expected_bucket_prefix = f"s3://nmdatasets/NeurIPS25/{release}_L100_bdf"
    assert dataset.s3_bucket == expected_bucket_prefix, (
        f"Unexpected s3_bucket: {dataset.s3_bucket} (expected {expected_bucket_prefix})"
    )

    first_file = dataset.datasets[0].s3file
    assert first_file.startswith(f"{dataset.s3_bucket}/"), (
        "Mismatch in first dataset s3 file prefix.\n"
        f"Got     : {first_file}\n"
        f"Expected: {dataset.s3_bucket}/..."
    )
    assert first_file.endswith("_eeg.bdf"), (
        f"Mismatch in first dataset s3 file suffix.\nGot     : {first_file}"
    )


@pytest.mark.parametrize("release, number_files", RELEASE_FILES)
@pytest.mark.network
def test_eeg_challenge_dataset_amount_files(release, number_files, cache_dir: Path):
    dataset = EEGChallengeDataset(release=release, mini=False, cache_dir=cache_dir)
    assert len(dataset.datasets) == number_files


@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.skipif(
    os.getenv("EEGDASH_TEST_BENCHMARKS", "").strip() != "1",
    reason="Set EEGDASH_TEST_BENCHMARKS=1 to run live API benchmarks.",
)
@pytest.mark.network
def test_mongodb_load_benchmark(benchmark, release, cache_dir: Path):
    # Group makes the report nicer when comparing releases
    benchmark.group = "EEGChallengeDataset.load"

    result = benchmark.pedantic(
        _load_release,
        args=(release, cache_dir),
        iterations=1,  # I/O-bound → 1 iteration per round
        rounds=5,  # take min/median across several cold-ish runs
        warmup_rounds=1,  # do one warmup round
    )

    assert result is not None


@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.network
def test_mongodb_load_under_sometime(release, cache_dir: Path):
    start_time = time.perf_counter()
    _ = EEGChallengeDataset(release=release, cache_dir=cache_dir)
    duration = time.perf_counter() - start_time
    assert duration < 300, f"{release} took {duration:.2f}s"


@pytest.mark.parametrize("mini", [True, False])
@pytest.mark.parametrize("release", RELEASES)
@pytest.mark.network
def test_consuming_one_raw(release, mini, cache_dir: Path):
    print(f"Testing release {release} mini={mini} with cache dir {cache_dir}")
    dataset_obj = EEGChallengeDataset(
        release=release,
        task="RestingState",
        cache_dir=cache_dir,
        mini=mini,
    )
    raw = dataset_obj.datasets[0].raw
    assert raw is not None


@pytest.mark.parametrize("eeg_dash_instance", [None, EEGDash()])
@pytest.mark.network
def test_eeg_dash_integration(
    eeg_dash_instance, cache_dir: Path, release="R5", mini=True
):
    dataset_obj = EEGChallengeDataset(
        release=release,
        task="RestingState",
        cache_dir=cache_dir,
        mini=mini,
        eeg_dash_instance=eeg_dash_instance,
    )
    raw = dataset_obj.datasets[0].raw
    assert raw is not None


def test_search_validates_records_and_merges_participants(tmp_path):
    api = MagicMock()
    api.find.return_value = [{"data_name": "bad_rec"}]
    with pytest.raises(ValueError, match="v2 format.*missing: storage.*bad_rec"):
        EEGDashDataset(cache_dir=tmp_path, dataset="ds001", eeg_dash_instance=api)
    record = create_record(
        dataset="ds001",
        bids_relpath="sub-01/eeg/sub-01_eeg.edf",
        storage_base="s3://bucket",
    )
    api.find.return_value = [record | {"participant_tsv": {"Age": 25}}]
    ds = EEGDashDataset(
        cache_dir=tmp_path,
        dataset="ds001",
        eeg_dash_instance=api,
        description_fields=["age"],
    )
    assert ds.query == {"dataset": "ds001"}
    assert ds.datasets[0].description["age"] == 25


def test_offline_missing_participant_does_not_drop_recordings(tmp_path):
    root = tmp_path / "ds001"
    root.mkdir()
    records = [
        create_record(
            dataset=root.name,
            bids_relpath=f"sub-{i}/eeg/sub-{i}_eeg.edf",
            storage_backend="local",
            storage_base=str(root),
            subject=i,
        )
        for i in ("01", "02")
    ]
    with (
        patch(
            "eegdash.dataset.dataset.discover_local_bids_records", return_value=records
        ),
        patch("eegdash.dataset.dataset.EEGBIDSDataset") as bids,
    ):
        lookup = bids.return_value.subject_participant_tsv
        lookup.side_effect = [OSError("bad sidecar"), {"age": 25}]
        ds = EEGDashDataset(
            cache_dir=tmp_path,
            dataset=root.name,
            download=False,
            description_fields=["subject", "age"],
        )
    assert [r.description["subject"] for r in ds.datasets] == ["01", "02"]
    assert ds.datasets[1].description["age"] == 25
    assert lookup.call_count == 2


@pytest.mark.parametrize("default", [True, False])
def test_cache_created_before_offline_error(tmp_path, default):
    cache = tmp_path / "cache"
    assert not cache.exists()
    with patch("eegdash.dataset.dataset.get_default_cache_dir", return_value=cache):
        with pytest.raises(
            ValueError, match="Offline mode is enabled, but local data_dir"
        ):
            EEGDashDataset(
                dataset="missing", cache_dir=None if default else cache, download=False
            )
    assert cache.is_dir()


def test_iterate_local_with_participants_exception(tmp_path):
    """Test that exception in merge_participants_fields is handled."""
    from eegdash.bids_metadata import merge_participants_fields

    # Test merge_participants_fields with None participants_row
    result = merge_participants_fields(
        description={"key": "value"},
        participants_row=None,
        description_fields=["key"],
    )
    assert result == {"key": "value"}


def test_dataset_find_key_nested(tmp_path):
    """Test find_key_in_nested_dict recursion."""
    from eegdash.bids_metadata import find_key_in_nested_dict

    data = {"a": 1, "b": {"c": 2, "d": [{"e": 3}, {"f": 4}]}}
    assert find_key_in_nested_dict(data, "a") == 1
    assert find_key_in_nested_dict(data, "c") == 2
    assert find_key_in_nested_dict(data, "e") == 3
    assert find_key_in_nested_dict(data, "z") is None


@pytest.mark.parametrize("key", ["bids_relpath", "bidspath", "data_name"])
def test_deduplication_keeps_last_and_preserves_order(tmp_path, key):
    records = [
        {key: "dup.vhdr", "ver": 1},
        {"bidspath": "other.vhdr"},
        {key: "dup.vhdr", "ver": 2},
        {"ver": 3},
        {"ver": 4},
    ]
    with patch("eegdash.dataset.dataset.EEGDashRaw"):
        ds = EEGDashDataset(
            cache_dir=tmp_path,
            dataset="ds",
            records=records,
            download=False,
            _dedupe_records=True,
        )
    assert ds.records == records[1:]


def test_normalize_records_filters_invalid_extensions(tmp_path):
    extensions = [".set", ".tsv", ".edf", ".EDF", "", None, ".vhdr", ".json", ".eeg"]
    records = [
        dict(
            dataset="ds1",
            bids_relpath=f"f{i}{ext or ''}",
            storage={"base": str(tmp_path), "backend": "local"},
        )
        for i, ext in enumerate(extensions)
    ]
    for record, ext in zip(records, extensions):
        if ext is not None:
            record["extension"] = ext
    ds = EEGDashDataset(cache_dir=tmp_path, records=records, download=False)
    assert [r.get("extension") for r in ds.records] == [
        ".set",
        ".edf",
        ".EDF",
        "",
        None,
        ".vhdr",
        ".eeg",
    ]


@pytest.mark.parametrize("bucket", [None, "s3://custom"])
def test_bucket_override_preserves_records(tmp_path, bucket):
    record = create_record(
        dataset="ds1", bids_relpath="test.edf", storage_base="s3://original"
    )
    ds = EEGDashDataset(
        cache_dir=tmp_path, records=[record], s3_bucket=bucket, download=False
    )
    assert isinstance(ds.records, list) and ds.records == [record]
    assert ds.datasets[0].s3file == f"{bucket or 's3://original'}/test.edf"
    if bucket:
        assert ds._normalize_records([{"file": "f1"}])[0]["storage"] == {
            "base": bucket,
            "backend": "s3",
        }


def test_dataset_download_all_offline(tmp_path):
    record = dict(
        dataset="ds1",
        bids_relpath="f.edf",
        storage={"base": "s3://bucket", "backend": "s3", "raw_key": "f.edf"},
    )
    ds = EEGDashDataset(cache_dir=tmp_path, records=[record], download=False)
    with (
        patch.object(ds.datasets[0], "_download_required_files") as fetch,
        patch.object(ds, "_download_dataset_files") as metadata,
    ):
        ds.download_all()
    fetch.assert_not_called()
    metadata.assert_not_called()


@pytest.mark.parametrize("provided", [True, False])
def test_empty_search_fails_with_query(tmp_path, provided):
    with patch("eegdash.api.EEGDash") as factory:
        api = MagicMock() if provided else factory.return_value
        api.find.return_value = []
        with pytest.raises(
            ValueError, match="No datasets found matching the query.*ds_empty"
        ):
            EEGDashDataset(
                cache_dir=tmp_path,
                database="mydb",
                auth_token="mytoken",
                dataset="ds_empty",
                eeg_dash_instance=api if provided else None,
            )
        api.find.assert_called_once()
        if provided:
            factory.assert_not_called()
        else:
            factory.assert_called_once_with(database="mydb", auth_token="mytoken")


def test_dataset_save(tmp_path):
    """Test save method delegation."""
    d = tmp_path / "ds999"
    d.mkdir()

    valid_record = {
        "dataset": "ds999",
        "data_name": "sub-01_task-rest_eeg.set",
        "bidspath": "ds999/sub-01/eeg/sub-01_task-rest_eeg.set",
        "bids_relpath": "sub-01/eeg/sub-01_task-rest_eeg.set",
        "subject": "01",
        "task": "rest",
        "storage": {"base": str(d), "backend": "local"},
    }

    with patch("eegdash.dataset.dataset.discover_local_bids_records") as mock_discover:
        mock_discover.return_value = [valid_record]
        ds = EEGDashDataset(cache_dir=str(tmp_path), dataset="ds999", download=False)

    # Mock super().save
    with patch("braindecode.datasets.BaseConcatDataset.save") as mock_save:
        ds.save("some_path", overwrite=True)
        mock_save.assert_called_with("some_path", overwrite=True)


def test_challenge_dataset_errors():
    """Test EEGChallengeDataset error conditions."""
    with pytest.raises(ValueError, match="Unknown release"):
        EEGChallengeDataset(release="R999", cache_dir="/tmp")

    with pytest.raises(ValueError, match="Query using the parameters "):
        EEGChallengeDataset(release="R1", cache_dir="/tmp", query={"dataset": "ds123"})


@pytest.mark.network
def test_challenge_dataset_defaults():
    """Test EEGChallengeDataset defaults."""
    ds = EEGChallengeDataset(release="R1", cache_dir="/tmp", mini=True)
    assert ds.query["subject"]  # Should be populated with mini subjects
    assert ds.s3_bucket.startswith("s3://nmdatasets/NeurIPS25/R1_mini")

    ds_full = EEGChallengeDataset(release="R1", cache_dir="/tmp", mini=False)
    assert ds_full.s3_bucket.startswith("s3://nmdatasets/NeurIPS25/R1_L100")


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"subjects": ["s1"]}, {"$in": ["s1"]}),
        ({"subject": "s2"}, "s2"),
        ({"query": {"subject": "s1"}}, "s1"),
        ({"query": {"subject": ["s1"]}}, {"$in": ["s1"]}),
        ({"query": {"subject": ("s1",)}}, {"$in": ["s1"]}),
        ({"query": {"subject": {"$in": ["s2"]}}}, {"$in": ["s2"]}),
        ({"query": {"subject": None}}, {"$in": ["s1", "s2"]}),
    ],
)
def test_challenge_dataset_subjects_logic(tmp_path, options, expected):
    with (
        patch.dict(
            "eegdash.dataset.dataset.SUBJECT_MINI_RELEASE_MAP", {"R1": ["s1", "s2"]}
        ),
        patch("eegdash.api.get_client") as get,
    ):
        client = get.return_value
        client.find.return_value = [
            {
                "dataset": "EEG2025R1mini",
                "bids_relpath": "f.set",
                "storage": {"base": "s3://bucket", "backend": "s3"},
            }
        ]
        ds = EEGChallengeDataset(
            release="R1", cache_dir=tmp_path, s3_bucket="s3://custom", **options
        )
        assert client.find.call_args.args[0]["subject"] == expected
        assert ds.s3_bucket == "s3://custom"


@pytest.mark.parametrize("workers", [None, 1, 2])
def test_download_all_selects_only_missing_files(tmp_path, workers):
    records = [
        create_record(
            dataset="ds1",
            bids_relpath=f"{i}.edf",
            storage_base="s3://bucket",
            dep_keys=[f"{i}.json"],
        )
        for i in range(3)
    ]
    ds = EEGDashDataset(cache_dir=tmp_path, records=records, n_jobs=1, download=True)
    missing, partial, cached = ds.datasets
    partial.filecache.touch()
    cached.filecache.touch()
    (ds.data_dir / "2.json").touch()
    with (
        patch.object(EEGDashRaw, "_download_required_files", autospec=True) as fetch,
        patch.object(ds, "_download_dataset_files") as metadata,
        patch("eegdash.dataset.dataset.Parallel", wraps=Parallel) as pool,
    ):
        ds.download_all(n_jobs=workers)
    assert sorted(c.args[0].filecache for c in fetch.call_args_list) == [
        missing.filecache,
        partial.filecache,
    ]
    metadata.assert_called_once()
    assert pool.call_count == int(workers == 2)


def test_dataset_download_all_includes_nemar(tmp_path):
    """download_all must fetch NEMAR recordings.

    Regression: NEMAR records carry ``_raw_uri = None`` until it is resolved
    lazily inside ``_download_required_files`` (the BIDS-named path is a
    git-annex symlink, not a fetchable object), so they were wrongly skipped
    by the ``_raw_uri is None`` guard and ``download_all`` never fetched them.
    """
    record = {
        "dataset": "nm000999",
        "data_name": "nm000999_sub-01_task-x_eeg.edf",
        "bidspath": "nm000999/sub-01/eeg/sub-01_task-x_eeg.edf",
        "bids_relpath": "sub-01/eeg/sub-01_task-x_eeg.edf",
        "storage": {
            "base": "s3://nemar/nm000999",
            "backend": "nemar",
            "raw_key": "sub-01/eeg/sub-01_task-x_eeg.edf",
            "annex_keys": {"sub-01/eeg/sub-01_task-x_eeg.edf": "MD5E-s1--abc.edf"},
        },
    }

    ds = EEGDashDataset(cache_dir=str(tmp_path), records=[record], download=True)
    # Precondition: NEMAR raw URI is unset until resolution.
    assert ds.datasets[0]._raw_uri is None
    assert ds.datasets[0]._storage_backend == "nemar"

    with (
        patch.object(EEGDashRaw, "_download_required_files") as mock_dl,
        patch.object(ds.datasets[0], "_fetch_nemar_companion") as companion,
    ):
        ds.download_all(n_jobs=1)
        mock_dl.assert_called_once()
        companion.assert_called_once()


def test_dataset_offline_enrichment(tmp_path):
    # Coverage for lines 284-298 in dataset.py (Offline mode enrichment)

    d = tmp_path / "ds_offline"
    d.mkdir()
    subj_dir = d / "sub-01" / "eeg"
    subj_dir.mkdir(parents=True)
    f = subj_dir / "sub-01_task-rest_eeg.set"
    f.touch()

    # participants.tsv
    (d / "participants.tsv").write_text("participant_id\tage\nsub-01\t25")
    (d / "dataset_description.json").write_text('{"Name": "DS"}')

    # Mock discover_local_bids_records with valid v2 record
    record = {
        "dataset": "ds_offline",
        "data_name": "ds_offline_sub-01_task-rest_eeg.set",
        "bidspath": "ds_offline/sub-01/eeg/sub-01_task-rest_eeg.set",
        "bids_relpath": "sub-01/eeg/sub-01_task-rest_eeg.set",
        "subject": "01",
        "storage": {"base": str(d), "backend": "local"},
    }

    with patch(
        "eegdash.dataset.dataset.discover_local_bids_records", return_value=[record]
    ):
        ds = EEGDashDataset(
            cache_dir=str(tmp_path), dataset="ds_offline", download=False
        )
        # Verify enrichment
        assert ds.datasets[0].description["age"] == "25"


@pytest.mark.parametrize(
    "kwargs", [{}, {"download": False}, {"records": [{"bidspath": "p"}]}]
)
def test_missing_dataset_argument(tmp_path, kwargs):
    with pytest.raises(ValueError, match="You must provide a 'dataset' argument"):
        EEGDashDataset(cache_dir=tmp_path, **kwargs)


def test_dataset_warning_fallback(tmp_path):
    # dataset.py 247-250 (Console fallback)

    from rich.console import Console

    data_dir = tmp_path / "ds000001"
    data_dir.mkdir()

    with patch.object(Console, "print", side_effect=Exception("Rich fail")):
        with patch("eegdash.dataset.dataset.logger.warning") as mock_log:
            with patch(
                "eegdash.dataset.dataset.RELEASE_TO_OPENNEURO_DATASET_MAP",
                {"R1": "ds000001"},
            ):
                # This will raise ValueError: No datasets found... but we check the log first
                with pytest.raises(ValueError):
                    EEGDashDataset(
                        dataset="ds000001", download=False, cache_dir=str(tmp_path)
                    )
                assert mock_log.called


def test_dataset_recursive_search(tmp_path):
    # dataset.py 446

    data = {"a": {"b_c": 1}}

    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    (ds_dir / "dataset_description.json").touch()
    (ds_dir / "sub-01" / "eeg").mkdir(parents=True)
    (ds_dir / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set").touch()

    # In download=False mode, it calls discover_local_bids_records
    EEGDashDataset(
        dataset="ds",
        download=False,
        _suppress_comp_warning=True,
        cache_dir=str(tmp_path),
    )
    from eegdash.bids_metadata import find_key_in_nested_dict

    assert find_key_in_nested_dict(data, "b-c") == 1
    assert find_key_in_nested_dict([{"x": 2}], "x") == 2


def test_metadata_failure_propagates_even_with_no_remote_recordings(tmp_path):
    ds = _dataset_with_global_files(tmp_path, None)
    with patch.object(
        ds,
        "_download_dataset_files",
        side_effect=OSError("global metadata unavailable"),
    ):
        with pytest.raises(OSError, match="global metadata unavailable"):
            ds.download_all()


def test_challenge_notice_falls_back_to_logging(tmp_path):
    with (
        patch("rich.console.Console.print", side_effect=RuntimeError("no console")),
        patch("eegdash.api.get_client") as get,
        patch("eegdash.dataset.dataset.logger.warning") as warn,
    ):
        get.return_value.find.return_value = [
            {
                "dataset": "EEG2025R2mini",
                "bids_relpath": "f.set",
                "storage": {"base": "s3://bucket", "backend": "s3"},
            }
        ]
        EEGChallengeDataset(release="R2", cache_dir=tmp_path)
        assert any("EEG Challenge" in c.args[0] for c in warn.call_args_list)


def test_dataset_init_infer_from_records(tmp_path):
    """Test inferring dataset from records."""
    # Must provide valid v2 record to pass validation
    records = [
        {
            "dataset": "ds_inferred",
            "bids_relpath": "sub-01/eeg.vhdr",
            "bidspath": "ds_inferred/sub-01/eeg.vhdr",
            "storage": {"base": "/tmp", "backend": "local", "raw_key": "k"},
        }
    ]
    ds = EEGDashDataset(cache_dir=str(tmp_path), records=records, download=False)
    assert ds.query["dataset"] == "ds_inferred"


@pytest.mark.parametrize(
    "backend,task,expected",
    [
        ("s3", "Unknown", []),
        ("s3", "Rest", ["Rest"]),
        ("https", ["Rest", "Motor"], ["Rest", "Motor"]),
        ("https", None, ["Rest", "Motor", "Other"]),
    ],
)
def test_download_dataset_files(tmp_path, backend, task, expected):
    base = f"{backend}://bucket"
    raw = "dataset_description.json"
    keys = [f"task-{t}_events.json" for t in ("Rest", "Motor", "Other")]
    storage = dict(base=base, backend=backend, raw_key=raw, dep_keys=["README", *keys])
    ds = _dataset_with_global_files(tmp_path, storage, task)
    with patch("eegdash.downloader.download_files") as download:
        ds.download_all()
    download.assert_called_once()
    pairs = download.call_args.args[0]
    names = [raw, "README", *(f"task-{t}_events.json" for t in expected)]
    assert sorted(pairs) == sorted(
        (f"{base}/{key}", tmp_path / "ds1" / key) for key in names
    )
    assert download.call_args.kwargs["skip_existing"]


def _dataset_with_global_files(tmp_path, storage, task=None):
    api = MagicMock()
    api.get_dataset.return_value = {"storage": storage} if storage else None
    api.find.return_value = [
        {
            "dataset": "ds1",
            "bids_relpath": "sub-01/eeg/sub-01_eeg.edf",
            "storage": {"base": str(tmp_path / "ds1"), "backend": "local"},
        }
    ]
    return EEGDashDataset(
        cache_dir=tmp_path,
        dataset="ds1",
        query={"task": task} if task else {},
        eeg_dash_instance=api,
    )


@pytest.mark.parametrize(
    "storage",
    [
        None,
        {"base": "local://path", "backend": "local", "raw_key": "raw_file"},
        {"base": "s3://bucket", "backend": "s3"},
        {
            "base": "s3://bucket",
            "backend": "s3",
            "raw_key": "raw_file",
            "dep_keys": ["dep.json"],
        },
    ],
    ids=["no-document", "local", "no-keys", "cached"],
)
def test_no_dataset_download(tmp_path, storage):
    ds = _dataset_with_global_files(tmp_path, storage)
    ds.data_dir.mkdir(exist_ok=True)
    if storage and storage["backend"] == "s3":
        for key in ["raw_file", "dep.json"]:
            (ds.data_dir / key).write_text("cached")
    with patch("eegdash.downloader.download_files") as download:
        ds.download_all()
    download.assert_not_called()


def test_challenge_dataset_invalid_subject_in_mini(tmp_path):
    """Test EEGChallengeDataset raises for invalid subject in mini mode."""
    with pytest.raises(ValueError, match="not part of the mini release"):
        EEGChallengeDataset(
            release="R1", cache_dir=str(tmp_path), mini=True, subject="INVALID_SUBJECT"
        )


def test_dataset_get_dataset_exception(tmp_path):
    """Test dataset_doc is None when get_dataset raises."""
    mock_api = MagicMock()
    valid_record = {
        "dataset": "ds1",
        "bids_relpath": "f.vhdr",
        "bidspath": "ds1/f.vhdr",
        "storage": {"base": "s3://b", "backend": "s3", "raw_key": "k"},
    }
    mock_api.find.return_value = [valid_record]
    mock_api.get_dataset.side_effect = Exception("API Error")

    with patch("eegdash.dataset.dataset.EEGDashRaw"):
        ds = EEGDashDataset(
            cache_dir=tmp_path, dataset="ds1", eeg_dash_instance=mock_api
        )
        # dataset_doc should be None due to exception
        assert ds.dataset_doc is None


def test_cumulative_sizes_recomputes_after_length_change(tmp_path):
    """Test that cumulative_sizes dynamically recomputes when dataset lengths change.

    This covers the fix for stale cumulative_sizes: before lazy raw loading,
    EEGDashRaw.__len__ returns the estimated ntimes from JSON metadata.  After
    loading, it returns the actual n_times from the raw file, which often
    differs.  cumulative_sizes must reflect the updated lengths so that
    __getitem__ routes to the correct sub-dataset at boundaries.
    """
    valid_record = {
        "dataset": "ds1",
        "bids_relpath": "f.vhdr",
        "bidspath": "ds1/f.vhdr",
        "storage": {"base": str(tmp_path / "ds1"), "backend": "local"},
    }

    mock_api = MagicMock()
    mock_api.find.return_value = [valid_record]
    mock_api.get_dataset.return_value = None

    # Create two mock datasets whose lengths will change (simulating lazy load)
    mock_ds1 = MagicMock()
    mock_ds2 = MagicMock()
    mock_ds3 = MagicMock()

    # Initial lengths: estimated from JSON metadata (ntimes = sfreq * duration)
    mock_ds1.__len__ = MagicMock(return_value=100_000)
    mock_ds2.__len__ = MagicMock(return_value=84_000)
    mock_ds3.__len__ = MagicMock(return_value=670_000)

    with patch("eegdash.dataset.dataset.EEGDashRaw", return_value=mock_ds1):
        ds = EEGDashDataset(
            cache_dir=tmp_path, dataset="ds1", eeg_dash_instance=mock_api
        )

    # Replace with our 3 mock datasets
    ds.datasets = [mock_ds1, mock_ds2, mock_ds3]

    # Verify initial cumulative sizes
    assert ds.cumulative_sizes == [100_000, 184_000, 854_000]
    assert len(ds) == 854_000

    # Simulate raw loading: actual n_times differ from estimates
    mock_ds1.__len__ = MagicMock(return_value=99_500)
    mock_ds2.__len__ = MagicMock(return_value=83_317)
    mock_ds3.__len__ = MagicMock(return_value=669_600)

    # cumulative_sizes must reflect the NEW lengths without any manual refresh
    assert ds.cumulative_sizes == [99_500, 182_817, 852_417]
    assert len(ds) == 852_417


# ── on_error tests ──


def test_dataset_on_error_passed_to_raw(tmp_path):
    """on_error parameter flows from EEGDashDataset to each EEGDashRaw."""
    record = {
        "dataset": "ds_test",
        "data_name": "sub-01_task-rest_eeg.edf",
        "bids_relpath": "sub-01/eeg/sub-01_task-rest_eeg.edf",
        "storage": {
            "backend": "local",
            "base": str(tmp_path / "ds_test"),
            "raw_key": "sub-01/eeg/sub-01_task-rest_eeg.edf",
        },
        "entities": {"subject": "01", "task": "rest"},
        "entities_mne": {"subject": "01", "task": "rest"},
    }

    (tmp_path / "ds_test" / "sub-01" / "eeg").mkdir(parents=True)
    (tmp_path / "ds_test" / "sub-01" / "eeg" / "sub-01_task-rest_eeg.edf").touch()

    with patch("eegdash.dataset.base.validate_record", return_value=None):
        ds = EEGDashDataset(
            cache_dir=tmp_path,
            records=[record],
            dataset="ds_test",
            on_error="warn",
            _suppress_comp_warning=True,
        )

    assert ds._on_error == "warn"
    assert ds.datasets[0]._on_error == "warn"
