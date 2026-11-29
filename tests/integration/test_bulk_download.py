import hashlib
from unittest.mock import patch

import pytest

import eegdash.dataset.dataset as dataset_mod
from eegdash.dataset.dataset import EEGDashDataset
from eegdash.downloader import annex_key_info
from eegdash.schemas import create_record

OPENNEURO_DATASET = "ds000248"


@pytest.fixture(scope="session")
def ds000248_records():
    sidecar = "task-test_eeg.json"
    records = []
    for subject in ("01", "02"):
        raw = f"sub-{subject}/eeg/sub-{subject}_task-test_eeg.set"
        records.append(
            create_record(
                dataset=OPENNEURO_DATASET,
                storage_base=f"s3://openneuro.org/{OPENNEURO_DATASET}",
                bids_relpath=raw,
                subject=subject,
                task="test",
                dep_keys=[sidecar],
                annex_keys={raw: f"SHA256E-s1--{'0' * 64}.set"},
            )
        )
    return records


def _build_dataset(tmp_path, records, *, download=True):
    return EEGDashDataset(cache_dir=tmp_path, records=records, download=download)


def test_download_all_skips_when_disabled(tmp_path, ds000248_records):
    dataset = _build_dataset(tmp_path, [ds000248_records[0]], download=False)

    with patch.object(
        dataset_mod.EEGDashRaw, "_download_required_files", autospec=True
    ) as download_mock:
        dataset.download_all(n_jobs=2)

    download_mock.assert_not_called()


def test_download_all_only_missing_files(tmp_path, ds000248_records):
    records = ds000248_records[:2]
    dataset = _build_dataset(tmp_path, records)

    ds0 = dataset.datasets[0]
    ds1 = dataset.datasets[1]

    # Ensure dataset[1] files are missing FIRST, before caching ds0.
    # Both datasets share the same bids_root, so dep_paths can overlap
    # (e.g. shared sidecar files). Removing ds1 after caching ds0 could
    # accidentally delete a file ds0 also depends on.
    all_paths_1 = [ds1.filecache] + list(ds1._dep_paths)
    for p in all_paths_1:
        p.unlink(missing_ok=True)

    # Cache ALL files for dataset[0]: main file + every dependency. A cached
    # file counts as complete only when it matches the record's git-annex key:
    # a short file is refetched (2026-10-22), and the raw file of an on* NEMAR
    # record is also hash-checked, so equal-size wrong bytes are refetched too.
    # Each keyed placeholder therefore gets real bytes and the record names
    # their own key; a file without a key only has to exist.
    all_paths_0 = [ds0.filecache] + list(ds0._dep_paths)
    keys = (ds0.record.get("storage") or {}).get("annex_keys") or {}
    for p in all_paths_0:
        p.parent.mkdir(parents=True, exist_ok=True)
        key = ds0._annex_key_for(p)
        if not annex_key_info(key or "")[0]:
            p.write_text("cached")
            continue
        payload = f"cached {p.name}".encode()
        p.write_bytes(payload)
        own_key = (
            f"SHA256E-s{len(payload)}--{hashlib.sha256(payload).hexdigest()}"
            f"{''.join(p.suffixes)}"
        )
        for relpath, value in list(keys.items()):
            if value == key:
                keys[relpath] = own_key
        assert ds0._annex_key_for(p) == own_key

    with patch.object(
        dataset_mod.EEGDashRaw, "_download_required_files", autospec=True
    ) as download_mock:
        dataset.download_all(n_jobs=1)

    # dataset[0] is fully cached -> should NOT be in download calls
    called_datasets = {call.args[0] for call in download_mock.call_args_list}
    assert ds0 not in called_datasets, (
        f"ds0 should be skipped (cached). "
        f"filecache={ds0.filecache.exists()}, "
        f"deps={[p.exists() for p in ds0._dep_paths]}"
    )
    assert ds1 in called_datasets, "ds1 should have been downloaded"


def test_download_all_uses_parallel(tmp_path, monkeypatch, ds000248_records):
    records = ds000248_records[:2]
    dataset = _build_dataset(tmp_path, records)

    for ds in dataset.datasets:
        ds.filecache.unlink(missing_ok=True)
        for dep_path in getattr(ds, "_dep_paths", []):
            dep_path.unlink(missing_ok=True)

    parallel_calls = []

    class ParallelSpy:
        def __init__(self, n_jobs=None, prefer=None):
            self.n_jobs = n_jobs
            self.prefer = prefer
            self.tasks = []
            parallel_calls.append(self)

        def __call__(self, tasks):
            self.tasks = list(tasks)
            results = []
            for task in self.tasks:
                if callable(task):
                    results.append(task())
                else:
                    func, args, kwargs = task
                    results.append(func(*args, **kwargs))
            return results

    monkeypatch.setattr(dataset_mod, "Parallel", ParallelSpy)

    with patch.object(
        dataset_mod.EEGDashRaw, "_download_required_files", autospec=True
    ) as download_mock:
        dataset.download_all(n_jobs=2)

    assert len(parallel_calls) == 1
    assert parallel_calls[0].n_jobs == 2
    assert parallel_calls[0].prefer == "threads"
    assert download_mock.call_count == len(dataset.datasets)
