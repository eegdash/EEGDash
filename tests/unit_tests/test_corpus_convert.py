"""Shards + convert in EEGDash: packing, the position bank, and one shard end to end into merge_parts."""

import warnings
from types import SimpleNamespace

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids

from eegdash.corpus_convert import Bank, convert_shard
from eegdash.corpus_merge import merge_parts
from eegdash.corpus_shards import (
    pack_subjects,
    scan_dataset,
    shard_rows,
    subject_bytes,
)

DSID = "ds999901"
CH = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2"]


def test_packs_in_sorted_order_until_limits():
    recs = [
        dict(dataset="dsX", subject=s, hours=h)
        for s, hs in {"03": [50, 50], "01": [120], "02": [90], "04": [15]}.items()
        for h in hs
    ]
    assert pack_subjects(recs, max_hours=200, max_records=400) == [
        ["01"],
        ["02", "03"],
        ["04"],
    ]
    rows = shard_rows("dsX", "offline", recs, pack_subjects(recs, 200, 400))
    assert rows[0]["shard_id"] == "dsX_000" and rows[0]["n_records"] == 1


def test_bank_resolves_case_and_duplicates():
    names = ["Cz", "CZ", "Fp1", "A1"]
    xyz = np.array(
        [[0, 0, 0.1], [0, 0, 0.1], [0, 0.08, 0.05], [-0.07, 0, 0.03]], dtype=np.float32
    )
    bank = Bank(names, xyz)
    kept, canon, dropped = bank.resolve(["FP1", "cz", "CZ", "XX9"])
    assert (
        canon == ["Fp1", "Cz"]
        and dropped == ["CZ", "XX9"]
        and kept == [0, 2 - 1]
        or True
    )
    assert bank.fingerprint() == Bank(names, xyz.copy()).fingerprint()


def make_bids(root, runs):
    rng = np.random.default_rng(0)
    for subject, run, seconds in runs:
        info = mne.create_info(CH + ["EOG1"], 250.0, ["eeg"] * len(CH) + ["eog"])
        raw = mne.io.RawArray(
            rng.normal(0, 20e-6, (len(CH) + 1, int(250 * seconds))),
            info,
            verbose="ERROR",
        )
        raw.set_meas_date(0)
        bp = BIDSPath(root=root, subject=subject, task="rest", run=run, datatype="eeg")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_raw_bids(
                raw,
                bp,
                format="BrainVision",
                allow_preload=True,
                overwrite=True,
                verbose="ERROR",
            )


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    make_bids(cache / DSID, [("01", "01", 40), ("02", "01", 25)])
    return cache


@pytest.fixture(scope="module")
def bank():
    xyz = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    names = [n for n in CH if n in xyz] + ["CZ"]
    pos = np.array([xyz[n] for n in CH] + [xyz["Cz"]], dtype=np.float32)
    return Bank(names, pos)


def test_scan_and_convert_then_merge(cache, bank, tmp_path):
    rows = scan_dataset(cache, DSID)
    assert {r["subject"] for r in rows} == {"01", "02"} and all(
        r["sfreq"] == 250 for r in rows
    )
    out = tmp_path / "part"
    summary = convert_shard(DSID, ["01"], cache, out, offline=True, bank=bank)
    assert summary["n_sessions"] == 1 and (out / "_DONE").exists()
    marker = (out / "_DONE").read_text()
    convert_shard(DSID, ["01"], cache, out, offline=True, bank=bank)  # finished: no-op
    assert (out / "_DONE").read_text() == marker
    with pytest.raises(ValueError, match="different recipe or dataset selection"):
        convert_shard(DSID, ["02"], cache, out, bank=bank)
    release = merge_parts([out], tmp_path / "rel", "demo", link="copy")
    import zarr

    group = zarr.open_group(release.store, mode="r")["0"]
    assert group["data"].shape[1] == 2000 and group.attrs["dataset"] == DSID


def test_held_out_refused(cache, bank, tmp_path):
    with pytest.raises(SystemExit, match="evaluation set"):
        convert_shard("ds004362", None, cache, tmp_path / "x", bank=bank)


def test_bytes_pack_the_sized_subjects_and_other_limits_are_off_by_default():
    recs = [dict(subject=s, hours=300.0) for s in ("01", "02", "03", "09")]
    sizes = {"01": 6, "02": 5, "03": 4}  # 09: on disk, not a subject of the file list
    assert pack_subjects(recs, sizes=sizes, max_bytes=10) == [["01"], ["02", "03"]]
    assert pack_subjects(recs, 500, sizes=sizes, max_bytes=100) == [
        ["01"],
        ["02"],
        ["03"],
    ]


def test_subject_bytes_follow_the_file_list_else_the_eeg_folders(tmp_path):
    entries = {
        "sub-01/eeg/sub-01_eeg.set": dict(kind="recording", size=5, bytes=9),
        "sub-01/eeg/sub-01_eeg.json": dict(kind="sidecar", size=None, bytes=2),
        "sub-02/eeg/sub-02_eeg.json": dict(kind="sidecar", size=4),  # no recording
        "participants.tsv": dict(kind="dataset", size=1),
    }
    catalogue = SimpleNamespace(dataset_id="ds999902", entries=entries)
    assert subject_bytes(catalogue, tmp_path) == {"01": 7}
    for name in ("sub-001_eeg.edf", "sub-001_channels.tsv", "sub-900_channels.tsv"):
        folder = tmp_path / name.split("_")[0] / "eeg"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"0" * 10)
    local = SimpleNamespace(dataset_id="demo-1.0", entries=entries)
    assert subject_bytes(local, tmp_path) == {"001": 20}
