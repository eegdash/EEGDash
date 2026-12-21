from types import SimpleNamespace

import pytest

from eegdash.local_bids import (
    _get_file_metadata,
    _normalize_modalities,
    discover_local_bids_records,
)


@pytest.mark.parametrize(
    "modality_filter,expected",
    [
        (None, ["eeg", "meg", "ieeg", "nirs", "fnirs", "emg"]),
        ("fnirs", ["nirs"]),
        ([" eeg ", "fnirs"], ["eeg", "nirs"]),
        ([], ["eeg", "meg", "ieeg", "nirs", "fnirs", "emg"]),
    ],
)
def test_normalize_modalities(modality_filter, expected):
    assert _normalize_modalities(modality_filter) == expected


class _Helper:
    def __init__(self, *, fail_attr=False, fail_channels=False):
        self.fail_attr = fail_attr
        self.fail_channels = fail_channels

    def get_bids_file_attribute(self, name, _path):
        if self.fail_attr:
            raise RuntimeError("attr fail")
        return {"sfreq": 128.0, "nchans": 64, "ntimes": 1024}[name]

    def channel_labels(self, _path):
        if self.fail_channels:
            raise RuntimeError("ch fail")
        return ["C3", "C4"]


@pytest.mark.parametrize(
    "helper,expected",
    [
        (
            None,
            {
                "sampling_frequency": None,
                "nchans": None,
                "ntimes": None,
                "ch_names": None,
            },
        ),
        (
            _Helper(),
            {
                "sampling_frequency": 128.0,
                "nchans": 64,
                "ntimes": 1024,
                "ch_names": ["C3", "C4"],
            },
        ),
        (
            _Helper(fail_channels=True),
            {
                "sampling_frequency": 128.0,
                "nchans": 64,
                "ntimes": 1024,
                "ch_names": None,
            },
        ),
        (
            _Helper(fail_attr=True),
            {
                "sampling_frequency": None,
                "nchans": None,
                "ntimes": None,
                "ch_names": None,
            },
        ),
    ],
)
def test_get_file_metadata(helper, expected):
    assert _get_file_metadata(helper, "dummy-file") == expected


def test_discover_builds_matching_args(monkeypatch, tmp_path):
    captured = {}

    def fake_find_matching_paths(**kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        "eegdash.local_bids.find_matching_paths", fake_find_matching_paths
    )
    records = discover_local_bids_records(
        tmp_path,
        {
            "dataset": "ds1",
            "modality": "eeg",
            "subject": ["01", "02"],
            "session": "01",
            "run": [],
        },
    )

    assert records == []
    assert captured["subjects"] == ["01", "02"]
    assert captured["sessions"] == ["01"]
    assert "runs" not in captured
    assert captured["ignore_json"] is True


def test_discover_relpath_falls_back_to_basename(monkeypatch, tmp_path):
    root = tmp_path / "ds1"
    valid = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.vhdr"
    valid.parent.mkdir(parents=True)
    valid.touch()

    outside = tmp_path / "outside_task-rest_eeg.vhdr"
    outside.touch()

    paths = [
        SimpleNamespace(
            fpath=str(valid),
            datatype="eeg",
            suffix="eeg",
            subject="01",
            session=None,
            task="rest",
            run=None,
            acquisition=None,
        ),
        SimpleNamespace(
            fpath=str(outside),
            datatype="eeg",
            suffix="eeg",
            subject="09",
            session=None,
            task="rest",
            run=None,
            acquisition=None,
        ),
    ]

    monkeypatch.setattr("eegdash.local_bids.find_matching_paths", lambda **_: paths)
    monkeypatch.setattr(
        "eegdash.local_bids.EEGBIDSDataset", lambda **_: None, raising=False
    )

    records = discover_local_bids_records(root, {"dataset": "ds1", "modality": "eeg"})

    assert len(records) == 2
    assert {record["entities"]["subject"] for record in records} == {"01", "09"}
    # outside path cannot be made relative, so fallback is basename-only
    outside_record = [r for r in records if r["entities"]["subject"] == "09"][0]
    assert outside_record["bids_relpath"] == "outside_task-rest_eeg.vhdr"


def test_discover_non_numeric_run(tmp_path):
    """MNE-BIDS lists a non-numeric run (run-5H) instead of raising."""
    root = tmp_path / "ds1"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (eeg_dir / "sub-01_task-rest_run-5H_eeg.vhdr").touch()
    (eeg_dir / "sub-01_task-rest_eeg.json").touch()

    records = discover_local_bids_records(root, {"dataset": "ds1", "modality": "eeg"})

    assert len(records) == 1
    assert records[0]["entities"]["subject"] == "01"
    assert records[0]["entities"]["run"] == "5H"
    assert records[0]["storage"]["backend"] == "local"


_EDF = "sub-01/ieeg/sub-01_task-rest_run-01_ieeg.edf"
_MEFD1 = "sub-01/ieeg/sub-01_task-rest_run-02_ieeg.mefd"
_MEFD2 = "sub-02/ieeg/sub-02_task-rest_run-01_ieeg.mefd"
_DS = "sub-01/meg/sub-01_task-rest_run-01_meg.ds"


@pytest.mark.parametrize(
    "filters,expected",
    [
        # folders next to file recordings are kept
        ({"modality": "ieeg"}, {_EDF, _MEFD1, _MEFD2}),
        ({"modality": "meg"}, {_DS}),
        # subject / run filters apply to folders too
        ({"modality": "ieeg", "subject": "02"}, {_MEFD2}),
        ({"modality": "ieeg", "subject": "01", "run": "02"}, {_MEFD1}),
        ({"modality": "ieeg", "task": "other"}, set()),
        # and the modality filter
        ({"modality": "eeg"}, set()),
    ],
)
def test_discover_directory_recordings(tmp_path, filters, expected):
    root = tmp_path / "ds1"
    for relpath in (_MEFD1, _MEFD2, _DS, "derivatives/x/" + _MEFD2):
        (root / relpath).mkdir(parents=True)
    (root / _EDF).touch()

    records = discover_local_bids_records(root, {"dataset": "ds1", **filters})

    assert sorted(r["bids_relpath"] for r in records) == sorted(expected)
    for record in records:
        assert record["datatype"] == record["suffix"] == filters["modality"]
        # a local folder is never an S3 prefix
        assert record["storage"]["backend"] == "local"
        assert record["storage"]["base"] == str(root)
        assert record["storage"]["raw_key"] == record["bids_relpath"]


def test_discover_keeps_sourcedata_drops_derivatives(tmp_path):
    """ds004802 lists sourcedata/ recordings; derivatives/ ones are skipped."""
    root = tmp_path / "ds1"
    kept = "sourcedata/sub-1/eeg/sub-1_task-a_eeg.bdf"
    for rel in (kept, "derivatives/sub-1/eeg/sub-1_task-a_eeg.bdf"):
        (root / rel).parent.mkdir(parents=True)
        (root / rel).touch()

    records = discover_local_bids_records(root, {"dataset": "ds1", "modality": "eeg"})
    assert [r["bids_relpath"] for r in records] == [kept]


def test_discover_matches_extensions_ignoring_case(tmp_path):
    """*_eeg.EDF is a recording; the _eeg.json and channels.tsv sidecars are not."""
    root = tmp_path / "ds1"
    eeg = root / "sub-1" / "eeg"
    eeg.mkdir(parents=True)
    for name in (
        "sub-1_task-a_eeg.EDF",
        "sub-1_task-a_eeg.json",
        "sub-1_task-a_channels.tsv",
    ):
        (eeg / name).touch()

    records = discover_local_bids_records(root, {"dataset": "ds1", "modality": "eeg"})
    assert [r["bids_relpath"] for r in records] == ["sub-1/eeg/sub-1_task-a_eeg.EDF"]
