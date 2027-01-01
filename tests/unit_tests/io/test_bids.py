"""eegdash.io.bids: sidecars broken the way NEMAR deposits break them, read under tolerant().

One BrainVision iEEG file per case; only ieeg.json / events.tsv / participants.tsv
are broken. The epoched case still needs EEGDash's fix; the others MNE-BIDS 0.21
reads itself (EEGDash patched them in 0.20), kept as regression tests.
"""

import json
import warnings
from datetime import UTC, datetime
from unittest.mock import patch

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, read_raw_bids, write_raw_bids

from eegdash.dataset.base import EEGDashRaw
from eegdash.io import tolerant
from eegdash.io.bids import events_column, events_in_ms

SFREQ = 100.0
CH_TYPES = ["seeg", "seeg", "ecog"]
RELPATH = "sub-01/ieeg/sub-01_task-trials_ieeg.vhdr"


def _write(root, *, sidecar=None, events=None, meas_date=None):
    info = mne.create_info(["LA1", "LA2", "G1"], SFREQ, CH_TYPES)
    data = np.random.default_rng(0).standard_normal((3, int(10 * SFREQ))) * 1e-5
    raw = mne.io.RawArray(data, info)
    raw.set_meas_date(meas_date)
    raw.info["bads"] = ["LA2"]
    bp = BIDSPath(
        subject="01", task="trials", datatype="ieeg", suffix="ieeg", root=root
    )
    with warnings.catch_warnings():  # no electrodes.tsv / iEEGReference
        warnings.simplefilter("ignore")
        write_raw_bids(
            raw, bp, format="BrainVision", allow_preload=True, verbose="ERROR"
        )
    ieeg = root / "sub-01" / "ieeg"
    meta_path = ieeg / "sub-01_task-trials_ieeg.json"
    meta_path.write_text(
        json.dumps({**json.loads(meta_path.read_text()), **(sidecar or {})})
    )
    if events:
        (ieeg / "sub-01_task-trials_events.tsv").write_text(events)
    return bp.update(extension=".vhdr")


# nm000403/485/487-style: a stimulus row at every trial start, no EpochLength,
# and one trial past the end. read_epochs_bids fails on each of these.
EPOCHED_EVENTS = (
    "onset\tduration\ttrial_type\tvalue\tsample\n"
    "1.0\t2.0\ttrial\t1\t100\n"
    "1.0\t0.0\tstim\tS  3\t100\n"
    "4.0\t2.0\ttrial\t1\t400\n"
    "9.5\t2.0\ttrial\t1\t950\n"
)


def test_epoched_continuous_container_reads_as_raw(tmp_path):
    bp = _write(
        tmp_path / "ds", sidecar={"RecordingType": "epoched"}, events=EPOCHED_EVENTS
    )
    with pytest.raises(RuntimeError, match='RecordingType is "epoched"'):
        read_raw_bids(bp, verbose="ERROR")

    with tolerant():
        raw = read_raw_bids(bp, verbose="ERROR")

    assert raw.n_times == int(10 * SFREQ)  # the whole file, not epochs
    assert raw.get_channel_types() == CH_TYPES  # channels.tsv applied
    assert raw.info["bads"] == ["LA2"]
    assert sorted(set(raw.annotations.description)) == ["stim", "trial"]


def test_only_set_is_read_as_epochs():
    """A continuous .fif (or .vhdr, .edf) flagged epoched is read as Raw; MNE-BIDS 0.21 lists .fif too."""
    from mne_bids import read as mne_bids_read

    with tolerant():
        assert mne_bids_read._EPOCHED_EXTS == {".set"}


def test_reserved_events_column_is_renamed(tmp_path):
    events = "onset\tduration\ttrial_type\tdescription\n1.0\t0.5\tgo\tleft hand\n"
    bp = _write(tmp_path / "ds", events=events)  # nm000536
    with tolerant():
        raw = read_raw_bids(bp, verbose="ERROR")

    assert raw.annotations.extras[0]["events_description"] == "left hand"


def test_negative_duration_becomes_zero(tmp_path):
    events = "onset\tduration\ttrial_type\n2.0\t0.5\tgo\n9.0\t-1.0\tphoneme\n"
    bp = _write(tmp_path / "ds", events=events)  # on004703
    with tolerant():
        raw = read_raw_bids(bp, verbose="ERROR")

    assert list(raw.annotations.duration) == [0.5, 0.0]


@pytest.mark.parametrize(
    ("onsets", "duration", "units", "in_ms", "expected", "seconds"),
    [  # ds004444, ds004446, ds004447: onsets declared in ms, durations in s
        ([1500, 4000], 2, "ms", False, [1.5, 4.0], 2.0),
        ([0, 3999, 5999], 4000.0, None, True, [0.0, 3.999, 5.999], 4.0),  # ds004196
        ([1, 4, 10.5], 2, "s", True, [1.0, 4.0], 2.0),  # declared s wins; 10.5 s late
        ([1, 4, 10.5], 2, None, False, [1.0, 4.0], 2.0),  # not named: left as is
    ],
)
def test_millisecond_events_are_read_as_seconds(
    tmp_path, onsets, duration, units, in_ms, expected, seconds
):
    rows = "".join(f"{onset}\t{duration}\tgo\n" for onset in onsets)
    bp = _write(tmp_path / "ds", events="onset\tduration\tvalue\n" + rows)
    if units:
        sidecar = {"onset": {"Units": units}, "duration": {"Units": "s"}}
        (tmp_path / "ds" / "task-trials_events.json").write_text(json.dumps(sidecar))
    with tolerant(), events_in_ms(in_ms):
        raw = read_raw_bids(bp, verbose="ERROR")

    np.testing.assert_allclose(raw.annotations.onset, expected)
    assert set(raw.annotations.duration) == {seconds}


def test_events_column_describes_the_events(tmp_path):
    events = "onset\tduration\tvalue\tinstruction\n1.0\t0\t1\trest\n4.0\t0\t3\ttask\n"
    bp = _write(tmp_path / "ds", events=events)  # ds004447
    with tolerant(), events_column("instruction"):
        raw = read_raw_bids(bp, verbose="ERROR")
    with tolerant(), events_column("absent"):
        default = read_raw_bids(bp, verbose="ERROR")

    assert list(raw.annotations.description) == ["rest", "task"]
    assert list(default.annotations.description) == ["1", "3"]


def test_age_that_is_a_year_leaves_birthday_unset(tmp_path):
    meas_date = datetime(2019, 1, 1, tzinfo=UTC)
    bp = _write(tmp_path / "ds", meas_date=meas_date)
    participants = tmp_path / "ds" / "participants.tsv"
    participants.write_text(  # nm000149: the age column holds the year 2018
        "participant_id\tage\tsex\thand\nsub-01\t2018\tF\tR\n"
    )
    with tolerant():
        raw = read_raw_bids(bp, verbose="ERROR")

    assert raw.info["meas_date"] == meas_date
    assert "birthday" not in raw.info["subject_info"]  # never a made-up date
    assert raw.info["subject_info"]["sex"] == 2  # the rest of the row is kept
    assert raw.info["subject_info"]["hand"] == 1


def _cp1252_events(n_ascii_rows):
    """events.tsv whose only non-UTF-8 bytes (cp1252 en dash) follow ``n_ascii_rows``."""
    rows = "".join("0.5\t0.0\tgo\n" for _ in range(n_ascii_rows))
    text = "onset\tduration\ttrial_type\n" + rows + "3.0\t0.0\tgo \u2013 stop\n"
    return text.encode("cp1252")


@pytest.mark.parametrize("n_ascii_rows", [0, 8000], ids=["first_64k", "after_64k"])
def test_cp1252_events_read_in_place(tmp_path, n_ascii_rows):
    """on004588 sub-S37: a cp1252 events.tsv is read as it is, never rewritten."""
    bp = _write(tmp_path / "ds")
    events = tmp_path / "ds" / "sub-01" / "ieeg" / "sub-01_task-trials_events.tsv"
    events.write_bytes(_cp1252_events(n_ascii_rows))
    before = events.read_bytes()
    assert (len(before) > 65536) == bool(n_ascii_rows)  # the dash past the first 64 KiB
    with tolerant():
        raw = read_raw_bids(bp, verbose="ERROR")

    assert "go \u2013 stop" in raw.annotations.description
    assert events.read_bytes() == before


def test_eegdashraw_loads_epoched_recording(tmp_path):
    root = tmp_path / "ds-epoched"
    _write(root, sidecar={"RecordingType": "epoched"}, events=EPOCHED_EVENTS)
    record = {
        "dataset": "ds-epoched",
        "bids_relpath": RELPATH,
        "datatype": "ieeg",
        "suffix": "ieeg",
        "extension": ".vhdr",
        "storage": {"backend": "local", "base": str(root), "raw_key": RELPATH},
        "entities": {"subject": "01", "task": "trials"},
        "entities_mne": {"subject": "01", "task": "trials"},
    }
    with patch("eegdash.dataset.base.validate_record", return_value=None):
        raw = EEGDashRaw(record, cache_dir=str(tmp_path)).raw

    assert raw.n_times == int(10 * SFREQ)
    assert raw.get_channel_types() == CH_TYPES
    assert "trial" in raw.annotations.description


@pytest.mark.parametrize(
    ("data", "encoding"),
    [
        (b"\xef\xbb\xbfname\n", "utf-8-sig"),
        ("name\nµV\n".encode(), "utf-8"),
        (_cp1252_events(8000), "cp1252"),  # the dash past the first 64 KiB
        (b"name\n\x81\x8d\n", "latin-1"),
    ],
)
def test_tsv_encoding_checks_the_whole_file(tmp_path, data, encoding):
    """EEGDash reads TSVs with MNE-BIDS's detection over the whole file (chunk_size=None)."""
    from mne_bids.tsv_handler import _detect_file_encoding

    path = tmp_path / "channels.tsv"
    path.write_bytes(data)
    assert _detect_file_encoding(path, chunk_size=None) == encoding
