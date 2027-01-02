"""scripts/audit_bids_repair.py, run as its users run it."""

import csv
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids
from tests_support.edf import write_edf

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "audit_bids_repair.py"
N_TIMES = 25_000  # more than two read chunks
SUBJECTS = [f"sub-0{i}" for i in range(1, 9)]


def _write_bids(root):
    """sub-01 is clean, sub-02 has a stale DataFile=, sub-03 has an unfetched .eeg.

    sub-04 is a FIF file cut inside its data; sub-05 is that file beside a
    channels.tsv that native MNE-BIDS refuses. sub-06 is an EDF file cut in half.
    sub-07 is a split FIF that lost its second part; sub-08 is a FIF file cut
    between two data buffers, which reads to the end of what is left.
    """
    pytest.importorskip("pybv")
    info = mne.create_info(["C3", "C4"], 100.0, "eeg")
    data = np.random.default_rng(0).standard_normal((2, N_TIMES)) * 1e-5
    for subject in ("01", "02", "03"):
        path = BIDSPath(subject=subject, task="rest", datatype="eeg", root=root)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_raw_bids(
                mne.io.RawArray(data, info, verbose="ERROR"),
                path,
                format="BrainVision",
                allow_preload=True,
                verbose="ERROR",
            )
    stale = root / "sub-02" / "eeg" / "sub-02_task-rest_eeg.vhdr"
    stale.write_text(re.sub("DataFile=.*", "DataFile=OLD.eeg", stale.read_text()))
    pointer = root / "sub-03" / "eeg" / "sub-03_task-rest_eeg.eeg"
    pointer.write_text("/annex/objects/MD5E-s200000--0.eeg\n")  # not the samples
    cut = root / "sub-04" / "eeg" / "sub-04_task-rest_eeg.fif"
    cut.parent.mkdir(parents=True)
    mne.io.RawArray(data, info, verbose="ERROR").save(
        cut, buffer_size_sec=10.0, verbose="ERROR"
    )
    os.truncate(cut, cut.stat().st_size - 100_000)
    wrong = root / "sub-05" / "eeg" / "sub-05_task-rest_eeg.fif"
    wrong.parent.mkdir(parents=True)
    shutil.copy(cut, wrong)
    wrong.with_name("sub-05_task-rest_channels.tsv").write_text(
        "name\ttype\tunits\nX1\tEEG\tV\nX2\tEEG\tV\n"
    )
    short = write_edf(
        root / "sub-06" / "eeg" / "sub-06_task-rest_eeg.edf",
        ["C3", "C4"],
        sfreq=100,
        seconds=N_TIMES // 100,
    )
    os.truncate(short, short.stat().st_size // 2)
    split = root / "sub-07" / "eeg" / "sub-07_task-rest_eeg.fif"
    split.parent.mkdir(parents=True)
    mne.io.RawArray(data, info, verbose="ERROR").save(
        split,
        buffer_size_sec=10.0,
        split_size="1.15MB",  # MNE keeps 1 MiB back: two parts,
        split_naming="bids",
        verbose="ERROR",
    )
    split.with_name("sub-07_task-rest_split-02_eeg.fif").unlink()
    short_fif = root / "sub-08" / "eeg" / "sub-08_task-rest_eeg.fif"
    short_fif.parent.mkdir(parents=True)
    mne.io.RawArray(data, info, verbose="ERROR").save(
        short_fif, buffer_size_sec=10.0, verbose="ERROR"
    )
    # The file directory gives where each tag starts; end before the 14th.
    tags = mne.io.read_raw_fif(short_fif, verbose="ERROR")._raw_extras[0]["ent"]
    os.truncate(short_fif, tags[13].pos)


def _files(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _audit(root, output, *options):
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(root), "--output", str(output), *options],
        env=os.environ | {"MNE_LOGGING_LEVEL": "ERROR"},  # must not hide a cut
        timeout=300,
    )


def test_native_and_eegdash_read_the_same_recordings(tmp_path):
    root = tmp_path / "ds-audit"
    _write_bids(root)
    before = _files(root)
    output = tmp_path / "audit.csv"

    _audit(root, output).check_returncode()

    with output.open(newline="") as f:
        rows = {(r["recording"][:6], r["path"]): r for r in csv.DictReader(f)}
    # The defect is recovered by EEGDash's compatibility layer, which only the
    # EEGDash path has; no error policy makes native MNE-BIDS read it. The lost
    # data file stays unread on both paths.
    assert {key: row["outcome"] for key, row in rows.items()} == {
        ("sub-01", "native"): "ok",
        ("sub-02", "native"): "error",
        ("sub-03", "native"): "error",
        ("sub-01", "eegdash"): "ok",
        ("sub-02", "eegdash"): "ok",
        ("sub-03", "eegdash"): "error",
        ("sub-04", "native"): "incomplete",
        ("sub-04", "eegdash"): "incomplete",  # it crops, then reads without error
        ("sub-05", "native"): "error",
        ("sub-05", "eegdash"): "incomplete",  # no native count to compare with
        ("sub-06", "native"): "incomplete",
        ("sub-06", "eegdash"): "incomplete",  # only native MNE says it is cut
        ("sub-07", "native"): "incomplete",
        ("sub-07", "eegdash"): "incomplete",
        ("sub-08", "native"): "incomplete",
        ("sub-08", "eegdash"): "incomplete",
    }
    assert str(Path(tempfile.gettempdir()).resolve()) not in output.read_text()
    assert "OLD.eeg" in rows["sub-02", "native"]["first_error"]
    assert rows["sub-03", "eegdash"]["warnings"]  # EEGDash only logs these
    assert rows["sub-02", "eegdash"]["samples_read"] == str(N_TIMES)
    assert rows["sub-04", "eegdash"]["inputs_changed"] == "True"  # EEGDash writes
    hashes = []
    for subject in SUBJECTS:
        native, eegdash = rows[subject, "native"], rows[subject, "eegdash"]
        assert native["input_sha256"] == eegdash["input_sha256"] != ""
        hashes.append(native["input_sha256"])
    assert len(set(hashes)) == len(SUBJECTS)
    assert _files(root) == before
    frozen = output.with_suffix(".recordings.txt").read_text().split()
    assert [name[:6] for name in frozen] == SUBJECTS


def test_recordings_that_a_reader_cannot_audit_get_their_own_outcome(tmp_path):
    root = tmp_path / "ds-audit"
    derived = "derivatives/clean/sub-01/eeg/sub-01_task-rest_eeg.edf"
    missing = "sub-02/eeg/sub-02_task-rest_eeg.edf"
    write_edf(root / derived, ["C3", "C4"])
    listing = tmp_path / "list.txt"
    listing.write_text(f"{derived}\n{missing}\n")
    output = tmp_path / "audit.csv"

    result = _audit(root, output, "--recordings", str(listing))

    with output.open(newline="") as f:
        outcomes = {
            (r["recording"], r["path"]): r["outcome"] for r in csv.DictReader(f)
        }
    assert outcomes == {
        (derived, "native"): "ok",
        (derived, "eegdash"): "not_listed",
        (missing, "native"): "not_run",
        (missing, "eegdash"): "not_run",
    }
    assert result.returncode == 1
