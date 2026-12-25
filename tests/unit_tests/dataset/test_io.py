import json
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import mne
import numpy as np
import pytest
from scipy.io import savemat
from scipy.io.matlab import MatWriteWarning

from eegdash.dataset.io import (
    _convert_time_with_numeric_dash,
    _eeglab_ch_names_from_eeg,
    _eeglab_fdt_path,
    _eeglab_get_first_eeg,
    _eeglab_load_first_eeg,
    _fix_negative_annotation_durations,
    _generate_coordsystem_json,
    _generate_vhdr_from_metadata,
    _generate_vhdr_from_sibling,
    _load_raw_eeglab_alleeg,
    _load_raw_from_eeglab_epochs,
    _read_bids_channels_tsv,
    _repair_channels_tsv,
    _repair_participants_tsv_ids,
    _warn_no_coordsystem,
)


def _savemat_without_matwritewarning(path: Path, data: dict) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MatWriteWarning)
        savemat(str(path), data, do_compression=False)


@pytest.mark.parametrize(
    "date,time,expected",
    [
        ("14-10-1925", "12:00:00", "14/10/1925"),
        ("10-14-1925", "00:00:00", "14/10/1925"),
        ("1925-10-14", "01:00:00", "14/10/1925"),
        ("not-a-date", "12:00:00", "not-a-date"),
        ("14-Okt-1925", "12:00:00", "14/10/1925"),
        ("14-Ott-1925", "12:00:00", "14/10/1925"),
        ("05-Mär-2000", "09:00:00", "05/03/2000"),
        ("14-Oct-1925", "12:00:00", "14/10/1925"),
        ("  14-10-1925  ", "00:00:00", "14/10/1925"),
    ],
)
def test_convert_time_with_numeric_dash(date, time, expected):
    orig = MagicMock(return_value=12345.0)
    assert _convert_time_with_numeric_dash(date, time, orig=orig) == orig.return_value
    orig.assert_called_once_with(expected, time)


def test_warn_no_coordsystem_uses_the_subject_level_one(tmp_path):
    """A subject-level coordsystem.json applies as is: no link, no generated file."""
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (eeg_dir / "sub-01_task-rest_electrodes.tsv").write_text(_ELECTRODES)
    (tmp_path / "sub-01" / "sub-01_coordsystem.json").write_text(
        json.dumps({"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m"})
    )

    _warn_no_coordsystem(_bp(tmp_path, "eeg"), "ds1")

    assert sorted(p.name for p in eeg_dir.iterdir()) == [
        "sub-01_task-rest_electrodes.tsv"
    ]


def test_io_error_handling(tmp_path):
    """Test error handling branches in IO module."""
    # warn_no_coordsystem on a missing dataset or without electrodes: no raise
    _warn_no_coordsystem(_bp(tmp_path / "missing_dir", "eeg"), "ds1")
    assert not (tmp_path / "missing_dir").exists()


@pytest.mark.parametrize(
    "rows,expected",
    [
        ("Fz\tEEG\tuV\nEOG1\tEOG\tuV\n", (["Fz", "EOG1"], ["eeg", "eog"])),
        ("A1\tXYZ\tuV\nA2\t\t\n", (["A1", "A2"], ["eeg", "eeg"])),
        (" \tEEG\tuV\n", None),
        ("Fz\tEEG\nEOG1\tEOG\tuV\tx\n", (["Fz", "EOG1"], ["eeg", "eog"])),
    ],
    ids=[
        "known_types",
        "unknown_or_empty_type_fallback",
        "blank_names_dropped",
        "ragged_rows_read",
    ],
)
def test_read_bids_channels_tsv_parametrized(tmp_path, rows, expected):
    """BIDS channel parsing maps types and drops empty-name rows."""
    channels_tsv = tmp_path / "sub-01_task-rest_channels.tsv"
    channels_tsv.write_text("name\ttype\tunits\n" + rows)

    assert _read_bids_channels_tsv(tmp_path) == expected


# Tests for VHDR/VMRK generation from metadata


def test_generate_vhdr_from_metadata_success(tmp_path):
    """Test successful VHDR generation from complete metadata."""
    vhdr_path = tmp_path / "sub-01_task-rest_eeg.vhdr"
    record = {
        "ch_names": ["Fp1", "Fp2", "F3", "F4"],
        "sampling_frequency": 500,
        "nchans": 4,
    }

    assert _generate_vhdr_from_metadata(vhdr_path, record) is True

    content = vhdr_path.read_text()
    assert "NumberOfChannels=4" in content
    assert "SamplingInterval=2000" in content  # 1_000_000 / 500
    assert "Ch1=Fp1,,0.1,µV" in content
    # no stub .vmrk: MNE 1.14 reads a missing marker file as no annotations
    assert not (tmp_path / "sub-01_task-rest_eeg.vmrk").exists()


@pytest.mark.parametrize(
    "record,reason",
    [
        ({"sampling_frequency": 500, "nchans": 4}, "missing ch_names"),
        ({"ch_names": ["Fp1"], "nchans": 1}, "missing sampling_frequency"),
        ({"ch_names": ["Fp1"], "sampling_frequency": 500}, "missing nchans"),
        (
            {"ch_names": ["Fp1"], "sampling_frequency": 500, "nchans": 4},
            "ch_names/nchans mismatch",
        ),
    ],
    ids=["no_ch_names", "no_sfreq", "no_nchans", "mismatch"],
)
def test_generate_vhdr_invalid_metadata(tmp_path, record, reason):
    """Test VHDR generation fails gracefully with invalid metadata."""
    vhdr_path = tmp_path / "test.vhdr"
    assert _generate_vhdr_from_metadata(vhdr_path, record) is False, reason
    assert not vhdr_path.exists()


def test_generate_vhdr_creates_parent_dirs(tmp_path):
    """Test VHDR generation creates parent directories if needed."""
    vhdr_path = tmp_path / "sub-01" / "eeg" / "test.vhdr"
    record = {"ch_names": ["Fp1", "Fp2"], "sampling_frequency": 256, "nchans": 2}

    assert _generate_vhdr_from_metadata(vhdr_path, record) is True
    assert vhdr_path.exists()


def test_generate_vhdr_does_not_overwrite_vmrk(tmp_path):
    """Test VHDR generation doesn't overwrite existing VMRK file."""
    vmrk_path = tmp_path / "test.vmrk"
    vmrk_path.write_text("Custom VMRK content")

    record = {"ch_names": ["Fp1"], "sampling_frequency": 500, "nchans": 1}
    _generate_vhdr_from_metadata(tmp_path / "test.vhdr", record)

    assert vmrk_path.read_text() == "Custom VMRK content"


# Tests for coordsystem.json generation with datatype-specific keys


@pytest.mark.parametrize(
    "datatype,expected_prefix",
    [("eeg", "EEG"), ("ieeg", "iEEG"), ("meg", "MEG"), ("emg", "EMG")],
    ids=["eeg", "ieeg", "meg", "emg"],
)
def test_generate_coordsystem_json_datatype_keys(tmp_path, datatype, expected_prefix):
    """Generated coordsystem.json uses correct keys per BIDS datatype."""
    electrodes = tmp_path / "sub-01_space-MNI_electrodes.tsv"
    electrodes.write_text("name\tx\ty\tz\nCh1\t0\t0\t0\n")

    assert _generate_coordsystem_json(electrodes, datatype=datatype) is True

    coordsystem = tmp_path / "sub-01_space-MNI_coordsystem.json"
    assert coordsystem.exists()
    data = json.loads(coordsystem.read_text())
    assert f"{expected_prefix}CoordinateSystem" in data
    assert data[f"{expected_prefix}CoordinateSystem"] == "MNI"
    assert f"{expected_prefix}CoordinateUnits" in data
    assert data[f"{expected_prefix}CoordinateUnits"] == "n/a"


def test_generate_coordsystem_json_no_space_entity(tmp_path):
    """Coordsystem defaults to 'Other' when electrodes filename has no space entity."""
    electrodes = tmp_path / "sub-01_electrodes.tsv"
    electrodes.write_text("name\tx\ty\tz\nCh1\t0\t0\t0\n")

    assert _generate_coordsystem_json(electrodes, datatype="ieeg") is True

    coordsystem = tmp_path / "sub-01_coordsystem.json"
    data = json.loads(coordsystem.read_text())
    assert data["iEEGCoordinateSystem"] == "Other"


def test_generate_coordsystem_json_default_datatype(tmp_path):
    """Default datatype is 'eeg' when not specified."""
    electrodes = tmp_path / "sub-01_electrodes.tsv"
    electrodes.write_text("name\tx\ty\tz\nCh1\t0\t0\t0\n")

    assert _generate_coordsystem_json(electrodes) is True

    coordsystem = tmp_path / "sub-01_coordsystem.json"
    data = json.loads(coordsystem.read_text())
    assert "EEGCoordinateSystem" in data


_ELECTRODES = "name\tx\ty\tz\nCh1\t40.0\t-12.5\t102.0\nCh2\tn/a\tn/a\tn/a\n"


def _bp(root, datatype):
    from mne_bids import BIDSPath

    return BIDSPath(
        root=root,
        subject="01",
        task="rest",
        datatype=datatype,
        suffix=datatype,
        extension=".vhdr",
        check=False,
    )


def test_warn_no_coordsystem_writes_nothing(tmp_path):
    """No coordsystem.json anywhere: nothing written, one warning."""
    ieeg_dir = tmp_path / "sub-01" / "ieeg"
    ieeg_dir.mkdir(parents=True)
    (ieeg_dir / "sub-01_electrodes.tsv").write_text(_ELECTRODES)

    with patch("eegdash.dataset.io.logger") as log:
        _warn_no_coordsystem(_bp(tmp_path, "ieeg"), "ds1")

    assert [p.name for p in ieeg_dir.iterdir()] == ["sub-01_electrodes.tsv"]
    assert log.warning.call_args.args[1:] == ("ds1", "sub-01_task-rest_ieeg.vhdr")


@pytest.mark.parametrize(
    "rows", ["Ch1\tn/a\tn/a\tn/a\n", "Ch1\t0\t0\t0\n", ""], ids=["n/a", "zeros", "none"]
)
def test_warn_no_coordsystem_silent_without_positions(tmp_path, rows):
    """ds004944, on004819: electrodes.tsv without positions has nothing to skip."""
    ieeg_dir = tmp_path / "sub-01" / "ieeg"
    ieeg_dir.mkdir(parents=True)
    (ieeg_dir / "sub-01_electrodes.tsv").write_text("name\tx\ty\tz\n" + rows)

    with patch("eegdash.dataset.io.logger") as log:
        _warn_no_coordsystem(_bp(tmp_path, "ieeg"), "ds1")

    log.warning.assert_not_called()


def test_warn_no_coordsystem_keeps_correct_keys_ieeg(tmp_path):
    """coordsystem.json with correct iEEG keys in ieeg dir is left unchanged."""
    ieeg_dir = tmp_path / "sub-01" / "ieeg"
    ieeg_dir.mkdir(parents=True)

    (ieeg_dir / "sub-01_electrodes.tsv").write_text(_ELECTRODES)
    coordsystem = ieeg_dir / "sub-01_coordsystem.json"
    original_content = json.dumps(
        {"iEEGCoordinateSystem": "MNI305", "iEEGCoordinateUnits": "mm"}
    )
    coordsystem.write_text(original_content)

    _warn_no_coordsystem(_bp(tmp_path, "ieeg"), "ds1")

    assert coordsystem.read_text() == original_content
    assert len(list(ieeg_dir.iterdir())) == 2


# ---------- _repair_channels_tsv ----------


@pytest.mark.parametrize("content", ["", "   \n\n  \t  \n", "\ufeff"])
def test_repair_channels_tsv_removes_empty_files(tmp_path, content):
    path = tmp_path / "sub-01_channels.tsv"
    path.write_text(content, encoding="utf-8")
    assert _repair_channels_tsv(tmp_path) is True
    assert not path.exists()


@pytest.mark.parametrize("header", ["name", "foo"])
@pytest.mark.parametrize(
    "rows", ["", "EEG1\teeg\tuV\n", "EEG1\teeg\tuV\nEEG2\teeg\tuV\n"]
)
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_repair_channels_tsv_preserves_rows(tmp_path, header, rows, encoding):
    path = tmp_path / "sub-01_channels.tsv"
    content = f"{header}\ttype\tunits\n{rows}"
    path.write_text(content, encoding=encoding)
    assert _repair_channels_tsv(tmp_path) is (header != "name")
    assert path.read_text(encoding="utf-8-sig") == f"name\ttype\tunits\n{rows}"
    if header == "name":
        assert path.read_bytes() == content.encode(encoding)


def test_repair_channels_tsv_nonexistent_dir(tmp_path):
    """Returns False for nonexistent directory."""
    assert _repair_channels_tsv(tmp_path / "missing") is False


def test_repair_channels_tsv_no_channels_files(tmp_path):
    """Returns False when no *_channels.tsv files exist."""
    (tmp_path / "sub-01_events.tsv").write_text("onset\tduration\n")
    assert _repair_channels_tsv(tmp_path) is False


def test_repair_channels_tsv_multiple_files(tmp_path):
    """Only bad files are repaired; good files are unchanged."""
    good = "name\ttype\tunits\nEEG1\teeg\tuV\n"
    (tmp_path / "sub-01_channels.tsv").write_text(good)
    (tmp_path / "sub-02_channels.tsv").write_text("")
    assert _repair_channels_tsv(tmp_path) is True
    assert (tmp_path / "sub-01_channels.tsv").read_text() == good
    assert not (tmp_path / "sub-02_channels.tsv").exists()


# ── EEGLAB helpers ──


def test_eeglab_get_first_eeg_flat():
    """Flat dict with nbchan/pnts returns the same dict."""
    mat = {"nbchan": 2, "pnts": 100, "srate": 250.0}
    out = _eeglab_get_first_eeg(mat)
    assert out is mat


def test_eeglab_get_first_eeg_eeg_key():
    """Dict with EEG key returns nested struct as dict."""
    inner = {"nbchan": 2, "pnts": 50}
    mat = {"EEG": inner}
    out = _eeglab_get_first_eeg(mat)
    assert out == inner


def test_eeglab_get_first_eeg_no_eeg_returns_none():
    """Dict without EEG/ALLEEG/nbchan returns None."""
    assert _eeglab_get_first_eeg({}) is None
    assert _eeglab_get_first_eeg({"other": 1}) is None


def test_eeglab_fdt_path_external(tmp_path):
    """External data string resolves to .fdt path."""
    set_path = tmp_path / "sub-01_task-rest_eeg.set"
    (tmp_path / "sub-01_task-rest_eeg.fdt").touch()
    eeg = {"data": "sub-01_task-rest_eeg.fdt"}
    out = _eeglab_fdt_path(set_path, eeg)
    assert out is not None
    assert out.name == "sub-01_task-rest_eeg.fdt"


def test_eeglab_fdt_path_fallback_suffix(tmp_path):
    """When data ref file missing, fallback to .set.with_suffix(.fdt)."""
    set_path = tmp_path / "file.set"
    fdt_path = tmp_path / "file.fdt"
    fdt_path.touch()
    eeg = {"data": "missing.fdt"}
    out = _eeglab_fdt_path(set_path, eeg)
    assert out == fdt_path


def test_eeglab_fdt_path_prefers_own_fdt(tmp_path):
    """on004348: EEG.data names another recording's .fdt that exists; take the own one."""
    set_path = tmp_path / "sub-01_task-wake_eeg.set"
    (tmp_path / "sub-01_task-wake_eeg.fdt").touch()
    (tmp_path / "sub-01_task-sleep_eeg.fdt").touch()
    out = _eeglab_fdt_path(set_path, {"data": "sub-01_task-sleep_eeg.fdt"})
    assert out == tmp_path / "sub-01_task-wake_eeg.fdt"


def test_eeglab_fdt_path_inline_returns_none():
    """Inline data (non-string) returns None."""
    set_path = Path("/tmp/file.set")
    eeg = {"data": [1.0, 2.0]}
    assert _eeglab_fdt_path(set_path, eeg) is None


def test_eeglab_ch_names_from_eeg_fallback():
    """No chanlocs yields CH1, CH2, ..."""
    eeg = {}
    assert _eeglab_ch_names_from_eeg(eeg, 3) == ["CH1", "CH2", "CH3"]


def test_eeglab_ch_names_from_eeg_labels():
    """Chanlocs with labels yield those names."""
    eeg = {"chanlocs": [{"labels": "Fp1"}, {"labels": "Fp2"}]}
    assert _eeglab_ch_names_from_eeg(eeg, 2) == ["Fp1", "Fp2"]


def test_eeglab_get_first_eeg_alleeg():
    """Dict with ALLEEG key returns first element as dict."""
    first_eeg = {"nbchan": 1, "pnts": 10}
    mat = {"ALLEEG": [first_eeg]}
    out = _eeglab_get_first_eeg(mat)
    assert out == first_eeg


def test_eeglab_get_first_eeg_alleeg_empty_returns_none():
    """ALLEEG empty array returns None."""
    mat = {"ALLEEG": np.array([], dtype=object)}
    out = _eeglab_get_first_eeg(mat)
    assert out is None


def test_eeglab_load_first_eeg_returns_eeg_when_valid_set(tmp_path):
    """Valid .set file returns first EEG dict."""
    pytest.importorskip("scipy")

    set_path = tmp_path / "valid.set"
    eeg = {"nbchan": 2, "pnts": 10, "srate": 250.0, "data": "valid.fdt"}
    _savemat_without_matwritewarning(set_path, eeg)
    out = _eeglab_load_first_eeg(set_path)
    assert out is not None
    assert int(out["nbchan"]) == 2 and int(out["pnts"]) == 10


def test_eeglab_load_first_eeg_nonexistent_returns_none(tmp_path):
    """Nonexistent .set returns None."""
    assert _eeglab_load_first_eeg(tmp_path / "missing.set") is None


def test_load_raw_eeglab_alleeg_no_eeg_raises(tmp_path):
    """Nonexistent or invalid .set raises ValueError."""
    with pytest.raises(ValueError, match="No EEG or ALLEEG"):
        _load_raw_eeglab_alleeg(tmp_path / "missing.set")


@pytest.mark.parametrize(
    "layout",
    [8, 7, 1, "inline", "flat", "padded"],
    ids=["full-fdt", "partial-fdt", "short-fdt", "inline", "flat", "padded"],
)
def test_alleeg_sample_order(tmp_path, layout):
    path = tmp_path / "raw.set"
    samples = np.arange(8, dtype="<f4")
    expected = samples.reshape(2, 4, order="F")
    if isinstance(layout, int):
        samples[:layout].tofile(path.with_suffix(".fdt"))
        data = "raw.fdt"
        expected = expected[:, : layout // 2]
    elif layout == "padded":
        data = np.pad(expected, ((0, 0), (0, 1)))
    elif layout == "flat":
        data = samples
    else:
        data = expected
    _savemat_without_matwritewarning(
        path,
        dict(
            nbchan=2,
            pnts=4,
            srate=250.0,
            data=data,
            chanlocs=[{"labels": "A"}, {"labels": "B"}],
        ),
    )
    if not expected.size:
        with pytest.raises(ValueError, match="no complete sample"):
            _load_raw_eeglab_alleeg(path)
        return
    raw = _load_raw_eeglab_alleeg(path)
    np.testing.assert_allclose(raw.get_data() * 1e6, expected)


# ── _load_raw_from_eeglab_epochs ──────────────────────────────────────


def test_load_raw_from_eeglab_epochs_concatenates(tmp_path):
    """Epoched EEGLAB data is concatenated into continuous RawArray with annotations."""
    import mne

    n_epochs, n_channels, n_times = 3, 2, 200
    sfreq = 256.0
    data = np.random.randn(n_epochs, n_channels, n_times) * 1e-6
    tmin = -0.2  # 0.2s before trigger

    info = mne.create_info(ch_names=["Fz", "Cz"], sfreq=sfreq, ch_types="eeg")
    # Simulate original-timeline latencies (far beyond concatenated data)
    events = np.array([[10000, 0, 1], [50000, 0, 2], [90000, 0, 1]])
    event_id = {"target": 1, "standard": 2}
    epochs = mne.EpochsArray(data, info, events=events, tmin=tmin, event_id=event_id)

    set_path = tmp_path / "epoched.set"

    with patch("mne.io.read_epochs_eeglab", return_value=epochs) as mock_read:
        raw = _load_raw_from_eeglab_epochs(set_path)

    mock_read.assert_called_once_with(str(set_path), verbose="ERROR")
    assert raw.info["nchan"] == n_channels
    assert raw.n_times == n_epochs * n_times
    assert "3 epochs" in raw.info["description"]
    assert raw.ch_names == ["Fz", "Cz"]
    # epoch after epoch, per channel
    continuous = data.transpose(1, 0, 2).reshape(n_channels, -1)
    np.testing.assert_array_equal(raw.get_data(), continuous)

    # Verify annotations are recalculated for concatenated timeline
    assert len(raw.annotations) == n_epochs
    descriptions = list(raw.annotations.description)
    assert descriptions == ["target", "standard", "target"]

    # Annotations must be within the raw's time range
    offset = int(round(-tmin * sfreq))  # 51 samples
    expected_onsets = (np.arange(n_epochs) * n_times + offset) / sfreq
    np.testing.assert_allclose(raw.annotations.onset, expected_onsets, atol=1e-6)

    # Verify all annotations fall within the raw duration
    raw_duration = raw.n_times / sfreq
    assert all(onset < raw_duration for onset in raw.annotations.onset)


def test_read_raw_mef_has_pymef(tmp_path):
    """MEF3 (.mefd) needs pymef, which mne does not install (on004774)."""
    # Without pymef this is RuntimeError("... pymef module is needed").
    with pytest.raises(FileNotFoundError):
        mne.io.read_raw_mef(tmp_path / "missing.mefd")


def test_fix_negative_annotation_durations_clamps():
    """on006923: the patched crop must bind ``self`` (was "'int' has no len()")."""
    annot = mne.Annotations([0.0, 1.0], [1.0, -0.5], ["a", "b"])
    orig = mne.Annotations.crop
    with pytest.raises(AssertionError):
        annot.copy().crop(0, 10)
    with _fix_negative_annotation_durations():
        cropped = annot.crop(0, 10)
    assert list(cropped.description) == ["a", "b"]
    np.testing.assert_array_equal(cropped.duration, [1.0, 0.0])
    assert mne.Annotations.crop is orig  # restored


@pytest.mark.parametrize(
    "nested,sidecar", [(True, True), (True, False), (False, False)]
)
@pytest.mark.parametrize("external", [True, False], ids=["fdt", "inline"])
def test_epoch_fallback_preserves_channel_order_and_units(
    tmp_path, nested, external, sidecar
):
    path = tmp_path / "epochs.set"
    data = np.arange(400, dtype=np.float32).reshape(2, 100, 2)
    eeg = dict(nbchan=2, pnts=100, trials=2, srate=100, data=data)
    if external:
        eeg["data"] = "epochs.fdt"
        data.ravel(order="F").tofile(path.with_suffix(".fdt"))
    if sidecar:
        (tmp_path / "sub-01_channels.tsv").write_text(
            "name\ttype\nFz\tEEG\nVEOG\tEOG\n"
        )
    if nested:
        eeg["chanlocs"] = [{"labels": "Pz"}, {"labels": "Cz"}]
    _savemat_without_matwritewarning(path, {"EEG": eeg} if nested else eeg)
    with patch("mne.io.read_epochs_eeglab", side_effect=KeyError("eventtype")):
        raw = _load_raw_from_eeglab_epochs(path)
    if sidecar:
        assert raw.ch_names == ["Fz", "VEOG"]
        assert raw.get_channel_types() == ["eeg", "eog"]
    else:
        assert raw.ch_names == (["Pz", "Cz"] if nested else ["EEG001", "EEG002"])
    assert raw.info["sfreq"] == 100
    np.testing.assert_allclose(
        raw.get_data(), np.hstack([data[:, :, 0], data[:, :, 1]]) * 1e-6
    )


@pytest.mark.parametrize(
    "fields,message",
    [
        ({"trials": 0}, "Invalid dimensions"),
        ({"data": "missing.fdt"}, "No .fdt file"),
        ({"data": "short.fdt"}, "FDT size mismatch"),
        ({"data": [0, 1]}, "Data element count mismatch"),
        ({"data": np.zeros(400), "srate": 101}, "too short"),
        ({}, "No data source"),
    ],
)
def test_epoch_fallback_rejects_invalid_data(tmp_path, fields, message):
    path = tmp_path / "epochs.set"
    (tmp_path / "short.fdt").touch()
    _savemat_without_matwritewarning(
        path, dict(nbchan=2, pnts=100, trials=2, srate=100) | fields
    )
    with (
        patch("mne.io.read_epochs_eeglab", side_effect=IndexError),
        pytest.raises(ValueError, match=message),
    ):
        _load_raw_from_eeglab_epochs(path)


@pytest.mark.parametrize("layout", ["record", "nested", "dict", "invalid"])
def test_eeglab_matlab_records(layout):
    record = np.array([(2, 4)], dtype=[("nbchan", "i4"), ("pnts", "i4")])[0]
    fields = {"nbchan": 2, "pnts": 4}
    if layout in ("nested", "dict"):
        record = np.array(
            [(record if layout == "nested" else fields,)], dtype=[("EEG", object)]
        )[0]
    if layout == "invalid":
        record = 42
    assert _eeglab_get_first_eeg({"EEG": record}) == (
        None if layout == "invalid" else fields
    )


@pytest.mark.parametrize(
    "channels,size,ok",
    [(2, None, True), (2, 8, True), (2, 7, False), ("?", 8, False), (None, 8, False)],
)
def test_vhdr_sibling_repair(tmp_path, channels, size, ok):
    target = tmp_path / "sub-01/eeg/new.vhdr"
    target.parent.mkdir(parents=True)
    sibling = tmp_path / "old.vhdr"
    header = (
        f"[Common Infos]\nNumberOfChannels={channels}\nDataFile=old.eeg\nMarkerFile=old.vmrk\n"
        if channels
        else "broken"
    )
    sibling.write_text(header)
    if size is not None:
        target.with_suffix(".eeg").write_bytes(bytes(size))
    assert _generate_vhdr_from_sibling(target) is ok
    assert sibling.read_text() == header
    assert target.exists() is ok
    if ok:
        assert target.read_text() == header.replace("old.", "new.")
        sibling.unlink()
        assert not _generate_vhdr_from_sibling(target)  # Cannot borrow from itself.


@pytest.mark.parametrize("writable", [True, False])
def test_vhdr_repair_preserves_annex_target(tmp_path, writable):
    target = tmp_path / "sub-01/eeg/new.vhdr"
    target.parent.mkdir(parents=True)
    original = tmp_path / "object"
    original.write_text("original")
    target.symlink_to(original)
    with patch("eegdash.dataset.io.os.access", return_value=writable):
        assert (
            _generate_vhdr_from_metadata(
                target, dict(nchans=2, sampling_frequency=250, ch_names=["Fz", "Cz"])
            )
            is writable
        )
    assert target.is_symlink() is not writable
    assert original.read_text() == "original"


@pytest.mark.parametrize(
    "folder,content,changed",
    [
        (False, "participant_id\n", False),
        (True, "", False),
        (True, "age\tparticipant_id\n23\n", True),
    ],
)
def test_incomplete_participant_rows(tmp_path, folder, content, changed):
    path = tmp_path / "participants.tsv"
    path.write_text(content)
    if folder:
        (tmp_path / "sub-01").mkdir()
    assert _repair_participants_tsv_ids(tmp_path) is changed
    assert path.read_text() == content + ("n/a\tsub-01\n" if changed else "")
