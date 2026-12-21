"""eegdash.to_bids.icare: the BDSP layout, merged groups, channel types, lossless EDF, resume.

The source is a fake I-CARE 2.0 release of hand-written WFDB records (``_wfdb.py``): two
patients in two splits, a few hour segments with EEG, ECG, REF and OTHER records, no
network. The tests that write data need ``wfdb``, which the adapter reads records with.
"""

from __future__ import annotations

import csv
import json
import os
import socket
import sys
from fractions import Fraction
from pathlib import Path

import mne
import numpy as np
import pytest
from _wfdb import write_patient, write_record

import eegdash.api
import eegdash.corpus as corpus_mod
from eegdash.to_bids import ADAPTERS, get_adapter, icare, to_bids
from eegdash.to_bids.adapter import Header
from eegdash.to_bids.icare import ICARE

DSID = "icare-2.0"
MISS = -32768  # WFDB format 16: a missing sample
COMMENTS = ["Utility frequency: 60", "Start time: 3:12:40", "End time: 3:58:31"]
# f001, hour 3, segment 1: EEG channels and their (gain, baseline)
EEG_F001 = {
    "Fp1": (2.0, 0),  # exact, and the full int16 range is used (saturated codes)
    "Fp2": (23.456789012, 3),  # no exact 8-character range: rounded
    "T3": (3.0, 0),  # exact on a range that encloses the codes
    "Cz": (10.0, -5),
    "Pz": (2.0, 0),  # three missing samples
    "Fpz": (2.0, 0),
}
EEG_F002 = ["Fp1", "F3", "C3", "O1"]
IN_TREE = [
    "sub-f001/eeg/sub-f001_task-icu_acq-h003_run-001_eeg.edf",
    "sub-f001/eeg/sub-f001_task-icu_acq-h005_run-002_eeg.edf",
    "sub-f001/eeg/sub-f001_task-icu_acq-h005_run-003_eeg.edf",
    "sub-f002/eeg/sub-f002_task-icu_acq-h010_run-001_eeg.edf",
    "sub-f002/eeg/sub-f002_task-icu_acq-h011_run-002_eeg.edf",
]
CHANNELS_F001_H003 = [
    ("Fp1", "EEG"),
    ("Fp2", "EEG"),
    ("T3", "EEG"),
    ("Cz", "EEG"),
    ("Pz", "EEG"),
    ("Fpz", "EEG"),
    ("ECG", "ECG"),
    ("SpO2", "MISC"),
    ("LOC", "EOG"),
]


def _refuse(*args, **kwargs):
    raise AssertionError("the network was used")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(eegdash.api, "EEGDash", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)


def _codes(n_times, n_signals, seed):
    return np.random.default_rng(seed).integers(-2000, 2000, (n_times, n_signals))


def _segment_f001_h003(folder):
    n = 12 * 256
    eeg = _codes(n, len(EEG_F001), 1)
    eeg[:2, 0] = [32767, -32767]  # saturated codes in Fp1
    eeg[[5, 6, 100], 4] = icare.MISSING  # Pz
    gains, baselines = zip(*EEG_F001.values())
    kw = dict(sfreq=256, comments=COMMENTS)
    write_record(folder, "f001_001_003_EEG", list(EEG_F001), eeg, gains=gains, baselines=baselines, **kw)  # fmt: skip
    write_record(folder, "f001_001_003_ECG", ["ECG"], _codes(n, 1, 2), gains=[10.0], baselines=[0], **kw)  # fmt: skip
    other = np.column_stack([np.full(n, 97), _codes(n, 1, 3)[:, 0]])
    write_record(folder, "f001_001_003_OTHER", ["SpO2", "LOC"], other, gains=[0.001, 2.0], baselines=[0, 0], **kw)  # fmt: skip


@pytest.fixture
def src(tmp_path):
    root = tmp_path / "bdsp-icare" / "2.0"
    root.mkdir(parents=True)
    (root / "bdsp_subject_crosswalk.csv").write_text("icare_patient_id,site\n")
    p = root / "training" / "f001"
    write_patient(
        p,
        "f001",
        {
            "Hospital": "C",
            "Age": "47",
            "Sex": "Female",
            "ROSC": "nan",
            "OHCA": "False",
            "Shockable Rhythm": "False",
            "TTM": "32",
            "Outcome": "Good",
            "CPC": "2",
        },
    )
    _segment_f001_h003(p)
    n, eeg = 12 * 256, list(EEG_F001)
    two = dict(gains=[2.0] * len(eeg), baselines=[0] * len(eeg), sfreq=256)
    write_record(p, "f001_002_005_EEG", eeg, _codes(n, len(eeg), 4), **two)
    write_record(p, "f001_003_005_EEG", eeg, _codes(n, len(eeg), 5), **two)
    short = dict(gains=[2.0], baselines=[0], sfreq=256)
    write_record(p, "f001_003_005_ECG", ["ECG"], _codes(n - 256, 1, 6), **short)
    write_record(p, "f001_004_006_ECG", ["ECG"], _codes(n, 1, 7), **short)  # no EEG
    (p / "f001_005_007_EKG.hea").write_text("f001_005_007_EKG 0 256 0\n")
    q = root / "test" / "f002"
    write_patient(
        q,
        "f002",
        {
            "Age": "58",
            "Sex": "Male",
            "ROSC": "21",
            "OHCA": "True",
            "VFib": "True",
            "TTM": "33",
            "Outcome": "Poor",
            "CPC": "4",
            "Foo Bar": "x",
        },
    )
    four = dict(gains=[4.0] * 4, baselines=[0] * 4, sfreq=250)
    n = 3125  # 12.5 s: EDF data records of 2.5 s
    write_record(q, "f002_001_010_EEG", EEG_F002, _codes(n, 4, 8), units=None, **four)
    write_record(q, "f002_001_010_REF", ["A1", "M1"], _codes(n, 2, 9), gains=[4.0] * 2, baselines=[0] * 2, sfreq=250)  # fmt: skip
    write_record(q, "f002_002_011_EEG", EEG_F002, _codes(3000, 4, 10), units="uV", **four)  # fmt: skip
    return root


def _run(src, cache, **kwargs):
    return to_bids(DSID, src, cache_dir=cache, **kwargs)


def _tsv(path, delimiter="\t"):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def _files(root):
    return sorted(p.relative_to(root).as_posix() for p in root.glob("sub-*/**/*.edf"))


def _snapshot(root):
    """Name -> (size, mtime) of every file under *root* but ``.eegdash/``."""
    out = {}
    for dirpath, _, filenames in os.walk(root):
        for f in filenames:
            p = Path(dirpath, f)
            rel = p.relative_to(root).as_posix()
            if not rel.startswith(".eegdash/"):
                out[rel] = (p.stat().st_size, p.stat().st_mtime_ns)
    return out


def _edf_codes(path):
    """The int16 samples of a plain EDF file, samples x signals, read from its bytes."""
    raw = Path(path).read_bytes()
    n_records, ns = int(raw[236:244]), int(raw[252:256])
    spr_at = 256 + ns * (
        16 + 80 + 8 * 5 + 80
    )  # label, transducer, unit, ranges, filter
    spr = {int(raw[spr_at + 8 * k : spr_at + 8 * k + 8]) for k in range(ns)}
    assert len(spr) == 1
    spr = spr.pop()
    data = np.frombuffer(raw[256 * (ns + 1) :], dtype="<i2")
    assert data.size == n_records * ns * spr
    return data.reshape(n_records, ns, spr).transpose(0, 2, 1).reshape(-1, ns)


def _wfdb_segment(folder, key, groups):
    """WFDB's codes (missing ones interpolated), physical values and gains of a segment."""
    wfdb = pytest.importorskip("wfdb")
    codes, phys, gains = [], [], []
    for group in groups:
        d = wfdb.rdrecord(str(folder / f"{key}_{group}"), physical=False)
        p = wfdb.rdrecord(str(folder / f"{key}_{group}"))
        c = d.d_signal.astype(np.int64)
        for k in range(c.shape[1]):
            gap = c[:, k] == icare.MISSING
            if gap.any():  # linear between the nearest valid codes, rounded
                ok = np.flatnonzero(~gap)
                c[gap, k] = np.rint(np.interp(np.flatnonzero(gap), ok, c[ok, k]))
        codes.append(c)
        phys.append(p.p_signal)
        gains += d.adc_gain
    return np.column_stack(codes), np.column_stack(phys), np.array(gains)


# ---------------------------------------------------------------- the layout


def test_the_adapter_is_registered():
    assert ADAPTERS["icare"] == "eegdash.to_bids.icare:ICARE"
    assert get_adapter("icare") is ICARE
    assert ICARE.versions == ("2.0",) and not ICARE.linkable
    assert ICARE.extension == ".edf"


def test_parse_name():
    assert icare.parse_name("f001_001_003_EEG.hea", "f001") == ("001", "003", "EEG")
    assert icare.parse_name("f001_012_072_OTHER.hea", "f001") == ("012", "072", "OTHER")
    for wrong in ("f003_001_003_EEG.hea", "f001_001_EEG.hea", "f001_001_003_EEG.mat"):
        assert "not f001_<segment>_<hour>_<group>.hea" in icare.parse_name(
            wrong, "f001"
        )


def test_segments_give_the_entities_and_the_groups(src):
    adapter = ICARE(src, "2.0")
    recs = list(adapter.recordings())
    assert [(r.subject, r.task, r.acquisition, r.run, r.key) for r in recs] == [
        ("f001", "icu", "h003", "001", "f001_001_003"),
        ("f001", "icu", "h005", "002", "f001_002_005"),
        ("f001", "icu", "h005", "003", "f001_003_005"),
        ("f002", "icu", "h010", "001", "f002_001_010"),
        ("f002", "icu", "h011", "002", "f002_002_011"),
    ]
    assert recs[0].source == Path("training/f001/f001_001_003_EEG.hea")
    assert [r.extra["groups"] for r in recs] == [
        "EEG,ECG,OTHER",
        "EEG",
        "EEG,ECG",
        "EEG,REF",
        "EEG",
    ]
    assert adapter.splits == {"f001": "training", "f002": "test"}
    assert "training/: 1 segment(s) without an EEG record; left out" in adapter.warnings
    assert any("f001_005_007_EKG.hea: group 'EKG'" in w for w in adapter.warnings)


def test_a_folder_that_is_not_the_release_is_refused(src, tmp_path):
    other = tmp_path / "other"
    (other / "f001").mkdir(parents=True)
    with pytest.raises(ValueError, match="has no training/, validation/, test/"):
        _run(other, tmp_path / "cache")
    with pytest.raises(ValueError, match="unknown to the icare adapter"):
        to_bids("icare-2.1", src, cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


# ---------------------------------------------------------------- channels


def test_the_channel_table():
    table = ICARE(Path(), "2.0").channel_table
    eeg = "Fp1 Fp2 F7 F8 F3 F4 T3 T4 C3 C4 T5 T6 P3 P4 O1 O2 Fz Cz Pz Fpz Oz F9"
    for name in eeg.split():
        assert table.lookup(f"EEG {name}") == (name, "EEG", True), name
    for name in "ECG ECG1 ECG2 ECGL ECGR".split():
        assert table.lookup(f"ECG {name}") == (name, "ECG", True), name
    ref = "RAT1 RAT2 REF C2 A1 A2 BIP1 BIP2 BIP3 BIP4 Cb2 M1 M2 In1-Ref2 In1-Ref3"
    for name in ref.split():  # positions some are, but reference channels: not EEG
        assert table.lookup(f"REF {name}") == (name, "MISC", True), name
    other = {"SpO2": "MISC", "EMG1": "EMG", "EMG3": "EMG", "LAT1": "EMG"}
    other |= {"LEG2": "EMG", "LOC": "EOG", "ROC": "EOG"}
    for name, kind in other.items():
        assert table.lookup(f"OTHER {name}") == (name, kind, True), name
    assert table.lookup("EEG Fp1-F7") == ("Fp1-F7", "MISC", True)  # a bipolar pair
    assert table.lookup("OTHER XYZ") == ("OTHER XYZ", "MISC", False)  # counted


def test_the_adapter_types_a_header_it_is_given(tmp_path):
    labels = ("EEG Fp1", "EEG T3", "ECG ECG", "REF A1", "OTHER LOC")
    header = Header(labels, ("uV",) * 5, 256.0, 2560, None)
    channels = ICARE(tmp_path, "2.0").channels(None, header)
    assert [(c.name, c.type, c.description) for c in channels] == [
        ("Fp1", "EEG", "EEG Fp1"),
        ("T3", "EEG", "EEG T3"),
        ("ECG", "ECG", "ECG ECG"),
        ("A1", "MISC", "REF A1"),
        ("LOC", "EOG", "OTHER LOC"),
    ]


# ----------------------------------------------------- the EDF number fields


def test_the_physical_range_is_exact_when_8_characters_hold_it():
    full = icare.physical_range(2.0, 0, -1000, 1000)
    assert full == dict(
        unit="uV", dmin=-32768, dmax=32767, pmin="-16384", pmax="16383.5", exact=True
    )
    # 1/3 has no decimal: a range on every third code that encloses the codes
    third = icare.physical_range(3.0, 0, -1000, 1001)
    assert third == dict(
        unit="uV", dmin=-1002, dmax=1002, pmin="-334", pmax="334", exact=True
    )
    shifted = icare.physical_range(10.0, -5, -100, 100)
    assert (shifted["pmin"], shifted["pmax"], shifted["exact"]) == (
        "-3276.3",
        "3277.2",
        True,
    )
    for f in (full, third, shifted):  # the line through the two ends is WFDB's
        assert Fraction(f["pmax"]) - Fraction(f["pmin"]) > 0
    # no exact range: the full int16 range, each end rounded to its last decimal place
    gain, base = 23.456789012, 3
    r = icare.physical_range(gain, base, -3000, 3000)
    assert r["exact"] is False and (r["dmin"], r["dmax"]) == (-32768, 32767)
    assert (r["pmin"], r["pmax"]) == ("-1397.08", "1396.781")
    g = Fraction(repr(gain))
    for d, p in ((r["dmin"], r["pmin"]), (r["dmax"], r["pmax"])):
        half = Fraction(1, 2 * 10 ** len(p.split(".")[1]))
        assert len(p) <= 8 and abs(Fraction(p) - (d - base) / g) <= half


def test_a_range_too_wide_for_microvolts_is_written_in_millivolts():
    r = icare.physical_range(0.001, 0, -32768, 32767)  # 32,768,000 uV: 9 characters
    assert r == dict(
        unit="mV", dmin=-32768, dmax=32767, pmin="-32768", pmax="32767", exact=True
    )
    assert icare.physical_range(2.0, 0, 0, 1, "mV")["unit"] == "mV"  # declared
    assert icare.physical_range(2.0, 0, 0, 1, "nu")["unit"] == "uV"
    assert icare.physical_range(1.0, 0, 0, 1, "%")["unit"] == "%"  # not a voltage
    with pytest.raises(ValueError, match="not a calibrated channel"):
        icare.physical_range(0.0, 0, 0, 1)


def test_the_record_layout_keeps_every_sample_when_it_can():
    assert icare.record_layout(3072, 256) == (256, 12, "1", 0)
    assert icare.record_layout(3125, 250) == (625, 5, "2.5", 0)
    # 3001 is prime and 1/256 s has no 8-character decimal: the part second is dropped
    assert icare.record_layout(3001, 256) == (256, 11, "1", 185)
    assert icare.record_layout(798, 199.5) == (798, 1, "4", 0)
    with pytest.raises(ValueError, match="no EDF data record fits"):
        icare.record_layout(100, 199.5)


# ------------------------------------------------------------- the tree


def test_the_tree_paths_channels_and_sidecars(src, tmp_path):
    pytest.importorskip("wfdb")
    report = _run(src, tmp_path / "cache")
    assert report.ok, report.problems
    root = tmp_path / "cache" / DSID
    assert _files(root) == IN_TREE
    assert all(not (root / p).is_symlink() for p in IN_TREE)
    eeg = root / "sub-f001" / "eeg"
    rows = _tsv(eeg / "sub-f001_task-icu_acq-h003_run-001_channels.tsv")
    assert [(r["name"], r["type"]) for r in rows] == CHANNELS_F001_H003
    assert rows[0]["description"] == "EEG Fp1" and rows[6]["description"] == "ECG ECG"
    side = json.loads((eeg / "sub-f001_task-icu_acq-h003_run-001_eeg.json").read_text())
    assert side["TaskName"] == "icu" and side["PowerLineFrequency"] == 60
    assert side["SamplingFrequency"] == 256 and side["RecordingDuration"] == 12
    assert side["HourAfterArrest"] == 3 and side["SegmentIndex"] == 1
    assert side["StartTimeAfterArrest"] == "3:12:40"
    assert side["EndTimeAfterArrest"] == "3:58:31"
    assert side["SourceRecords"] == [
        "f001_001_003_EEG",
        "f001_001_003_ECG",
        "f001_001_003_OTHER",
    ]
    assert side["MissingSamples"] == {"Pz": 3}
    assert side["PhysicalRangeRounded"] == ["Fp2"]
    assert "'nu'" in side["UnitsNote"]
    counts = {k: side[k] for k in side if k.endswith("ChannelCount")}
    assert counts == {
        "EEGChannelCount": 6,
        "EOGChannelCount": 1,
        "ECGChannelCount": 1,
        "EMGChannelCount": 0,
        "MiscChannelCount": 1,
        "TriggerChannelCount": 0,
    }
    # the ECG record of another length is left out of its run, with a warning
    rows = _tsv(eeg / "sub-f001_task-icu_acq-h005_run-003_channels.tsv")
    assert [r["type"] for r in rows] == ["EEG"] * 6
    assert any("f001_003_005_ECG: 256 Hz, 2816 samples" in w for w in report.warnings)
    # the REF record's A1 and M1 are MISC; no unit declared: microvolts (as MNE reads uV)
    rows = _tsv(root / "sub-f002/eeg/sub-f002_task-icu_acq-h010_run-001_channels.tsv")
    assert [(r["name"], r["type"], r["units"]) for r in rows][-2:] == [
        ("A1", "MISC", "µV"),
        ("M1", "MISC", "µV"),
    ]
    side = json.loads(
        (root / "sub-f002/eeg/sub-f002_task-icu_acq-h011_run-002_eeg.json").read_text()
    )
    assert "UnitsNote" not in side and "MissingSamples" not in side
    assert side["PowerLineFrequency"] == "n/a" and side["RecordingDuration"] == 12
    assert not list(root.glob("sub-*/**/*_events.tsv"))


def test_participants_from_the_clinical_files(src, tmp_path):
    pytest.importorskip("wfdb")
    _run(src, tmp_path / "cache")
    root = tmp_path / "cache" / DSID
    rows = _tsv(root / "participants.tsv")
    assert list(rows[0]) == [
        "participant_id",
        "split",
        "hospital",
        "age",
        "sex",
        "rosc",
        "ohca",
        "shockable_rhythm",
        "ttm",
        "outcome",
        "cpc",
        "foo_bar",
    ]
    assert [list(r.values()) for r in rows] == [
        [
            "sub-f001",
            "training",
            "C",
            "47",
            "F",
            "n/a",
            "False",
            "False",
            "32",
            "Good",
            "2",
            "n/a",
        ],  # fmt: skip
        [
            "sub-f002",
            "test",
            "n/a",
            "58",
            "M",
            "21",
            "True",
            "True",
            "33",
            "Poor",
            "4",
            "x",
        ],  # fmt: skip
    ]
    described = json.loads((root / "participants.json").read_text())
    assert list(described) == list(rows[0])[1:]
    assert described["age"]["Units"] == "year"
    assert "VFib" in described["shockable_rhythm"]["Description"]
    assert described["foo_bar"] == {
        "Description": "The release's patient file field `Foo Bar`."
    }


def test_the_dataset_files(src, tmp_path):
    pytest.importorskip("wfdb")
    _run(src, tmp_path / "cache")
    root = tmp_path / "cache" / DSID
    desc = json.loads((root / "dataset_description.json").read_text())
    assert desc["Name"].startswith("I-CARE: International Cardiac Arrest")
    assert desc["SourceDatasets"][0]["URL"] == "https://bdsp.io/content/bdsp-icare/2.0/"
    assert "Not redistributable" in desc["License"]
    assert desc["GeneratedBy"] == [{"Name": "eegdash.to_bids", "Version": "icare/2"}]
    readme = (root / "README.md").read_text()
    assert readme.startswith("# I-CARE 2.0 (BDSP)")
    assert "5 recordings of 2 patients (test 1, training 1)" in readme
    assert "250 Hz (2), 256 Hz (3)" in readme
    assert "without an EEG record" in readme and "none in this tree" in readme


# ------------------------------------------------------------ lossless data


def test_the_edf_holds_wfdbs_codes_and_physical_values(src, tmp_path):
    pytest.importorskip("wfdb")
    _run(src, tmp_path / "cache")
    folder = src / "training" / "f001"
    codes, phys, gains = _wfdb_segment(folder, "f001_001_003", ["EEG", "ECG", "OTHER"])
    edf = tmp_path / "cache" / DSID / IN_TREE[0]
    assert np.array_equal(_edf_codes(edf), codes)  # every 16-bit code kept
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
    got = raw.get_data().T  # volts
    names = [n for n, _ in CHANNELS_F001_H003]
    missing = np.isnan(phys)
    pz = names.index("Pz")  # gain 2, baseline 0: rows 5 and 6 between 4 and 7, 100
    assert missing.sum() == 3 and missing[[5, 6, 100], pz].all()
    assert np.allclose(
        got[missing] * 1e6, codes[missing] / gains[pz], rtol=1e-12, atol=0
    )
    exact = [k for k, n in enumerate(names) if n != "Fp2"]
    # Fp1 (gain 2): MNE's arithmetic gives WFDB's values to the last bit
    assert np.array_equal(got[:, 0], phys[:, 0] * 1e-6)
    ok = ~missing[:, exact]
    assert np.allclose(got[:, exact][ok] * 1e6, phys[:, exact][ok], rtol=1e-12, atol=0)
    # Fp2 (gain 23.45...): rounded ends (0.005 uV): within a tenth of a step of WFDB's
    k = names.index("Fp2")
    assert np.abs(got[:, k] * 1e6 - phys[:, k]).max() * gains[k] < 0.1
    # f002: 12.5 s in 2.5-s data records, no sample dropped; no unit declared: uV
    folder = src / "test" / "f002"
    codes, phys, _ = _wfdb_segment(folder, "f002_001_010", ["EEG", "REF"])
    edf = tmp_path / "cache" / DSID / IN_TREE[3]
    assert np.array_equal(_edf_codes(edf), codes)
    got = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR").get_data().T
    assert got.shape == (3125, 6) and np.array_equal(got, phys * 1e-6)


@pytest.mark.parametrize(
    ("codes", "baseline", "want"),
    [
        # between neighbours
        ([10, MISS, MISS, 40, MISS, 0], 0, [10, 20, 30, 40, 20, 0]),
        ([MISS, MISS, 5, 7, MISS], 0, [5, 5, 5, 7, 7]),  # an end: the nearest code
        ([100, MISS, 104], -90000, [100, 102, 104]),  # baseline below int16: not used
        ([MISS, MISS], -90000, [-32767, -32767]),  # none valid: the baseline, clipped
        ([MISS], 3, [3]),
        ([1, 2, 3], 0, [1, 2, 3]),  # nothing missing: unchanged
    ],
)
def test_missing_samples_are_interpolated(codes, baseline, want):
    col = np.array(codes, dtype=np.int16)
    n = icare.fill_missing(col, baseline)
    assert n == codes.count(MISS) and col.tolist() == want
    assert col.dtype == np.int16 and not (col == icare.MISSING).any()


def test_a_missing_sample_with_a_baseline_below_int16_is_no_spike(src, tmp_path):
    """BDSP's 2.0 has channels with a baseline below int16; revision 1 wrote such a missing sample as code -32768, a spike."""
    pytest.importorskip("wfdb")
    p, eeg, n = src / "training" / "f001", list(EEG_F001), 12 * 256
    gains, base = [450.0] * len(eeg), [-90000] * len(eeg)
    codes = _codes(n, len(eeg), 15) - 30000  # about -32000 to -28000, as in the record
    codes[1000, 3] = icare.MISSING
    write_record(p, "f001_009_011_EEG", eeg, codes, gains=gains, baselines=base, sfreq=256)  # fmt: skip
    _run(src, tmp_path / "cache")
    edf = tmp_path / "cache" / DSID / "sub-f001" / "eeg"
    edf = edf / "sub-f001_task-icu_acq-h011_run-009_eeg.edf"
    got = _edf_codes(edf)
    want = codes.copy()
    want[1000, 3] = round((codes[999, 3] + codes[1001, 3]) / 2)
    assert np.abs(got[1000, 3] - want[1000, 3]) <= 1 and got.min() > icare.MISSING
    got[1000, 3] = want[1000, 3]
    assert np.array_equal(got, want)  # every other code kept
    side = json.loads(edf.with_suffix(".json").read_text())
    assert side["MissingSamples"] == {eeg[3]: 1}
    assert "interpolation" in side["MissingSamplesNote"]


def test_a_flat_channel_without_a_positive_gain_is_written_flat(src, tmp_path):
    """A constant channel with a negative gain, as some of BDSP's 2.0 headers give."""
    pytest.importorskip("wfdb")
    p, eeg, n = src / "training" / "f001", list(EEG_F001), 12 * 256
    gains, base = [2.0] * len(eeg), [0] * len(eeg)
    gains[1] = -0.0512345678
    codes = _codes(n, len(eeg), 11)
    codes[:, 1] = 1  # flat: written, read as 0
    write_record(p, "f001_006_008_EEG", eeg, codes, gains=gains, baselines=base, sfreq=256)  # fmt: skip
    varying = _codes(n, len(eeg), 12)  # not flat: no gain to read it with
    write_record(p, "f001_007_009_EEG", eeg, varying, gains=gains, baselines=base, sfreq=256)  # fmt: skip
    report = _run(src, tmp_path / "cache")
    eeg_dir = tmp_path / "cache" / DSID / "sub-f001" / "eeg"
    edf = eeg_dir / "sub-f001_task-icu_acq-h008_run-006_eeg.edf"
    assert np.array_equal(_edf_codes(edf), codes)  # the codes kept
    got = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR").get_data()
    assert (got[1] == 0).all() and got[0].std() > 0
    side = json.loads(edf.with_suffix(".json").read_text())
    assert side["FlatChannels"] == [eeg[1]] and "FlatChannelsNote" in side
    assert not (eeg_dir / "sub-f001_task-icu_acq-h009_run-007_eeg.edf").exists()
    assert any(
        "acq-h009_run-007" in t and "not a calibrated channel" in t
        for t in report.problems
    )


def test_an_extra_record_without_its_sample_file_is_left_out(src, tmp_path):
    """BDSP's 2.0 serves some ECG headers without their .mat: the EEG is kept."""
    pytest.importorskip("wfdb")
    p, eeg, n = src / "training" / "f001", list(EEG_F001), 12 * 256
    two = dict(gains=[2.0] * len(eeg), baselines=[0] * len(eeg), sfreq=256)
    codes = _codes(n, len(eeg), 13)
    write_record(p, "f001_008_010_EEG", eeg, codes, **two)
    write_record(p, "f001_008_010_ECG", ["ECG"], _codes(n, 1, 14), gains=[2.0], baselines=[0], sfreq=256)  # fmt: skip
    (p / "f001_008_010_ECG.mat").unlink()
    report = _run(src, tmp_path / "cache")
    edf = tmp_path / "cache" / DSID / "sub-f001" / "eeg"
    edf = edf / "sub-f001_task-icu_acq-h010_run-008_eeg.edf"
    assert np.array_equal(_edf_codes(edf), codes)  # the EEG record alone
    assert any(
        "f001_008_010_ECG: a header without its sample file" in w
        for w in report.warnings
    )
    assert not any("run-008" in t for t in report.problems)


# ------------------------------------------------- resume, dry run, wfdb


def test_a_second_run_writes_nothing_and_a_new_segment_is_added(src, tmp_path):
    pytest.importorskip("wfdb")
    first = _run(src, tmp_path / "cache")
    root = tmp_path / "cache" / DSID
    before = _snapshot(root)
    second = _run(src, tmp_path / "cache")
    assert second.ok and second.counts["kept"] == first.counts["written"] == 5
    assert second.counts["written"] == 0 and _snapshot(root) == before
    folder = src / "test" / "f002"
    write_record(folder, "f002_003_012_EEG", EEG_F002, _codes(3000, 4, 11), gains=[4.0] * 4, baselines=[0] * 4, sfreq=250)  # fmt: skip
    third = _run(src, tmp_path / "cache")
    assert third.ok and third.counts["kept"] == 5 and third.counts["written"] == 1
    assert len(_files(root)) == 6


def test_a_cut_run_resumes_without_reading_the_finished_subjects_again(
    src, tmp_path, monkeypatch
):
    pytest.importorskip("wfdb")
    import eegdash.to_bids.core as core  # noqa: PLC0415

    real_convert, real_read = core.convert_recording, core.read_header

    def cut_at_f002(ctx, rec, prior=None):
        if rec.subject == "f002":
            raise KeyboardInterrupt("job cut")
        return real_convert(ctx, rec, prior)

    monkeypatch.setattr(core, "convert_recording", cut_at_f002)
    with pytest.raises(KeyboardInterrupt):
        _run(src, tmp_path / "cache")
    monkeypatch.setattr(core, "convert_recording", real_convert)
    read = []
    monkeypatch.setattr(core, "read_header", lambda p: read.append(p) or real_read(p))
    report = _run(src, tmp_path / "cache")
    assert report.ok and report.counts["kept"] == 3 and report.counts["written"] == 2
    assert all("f002" in p.name for p in read) and len(read) == 2


def test_a_dry_run_writes_nothing_but_its_report(src, tmp_path, capsys):
    pytest.importorskip("wfdb")
    cache = tmp_path / "cache"
    out = tmp_path / "reports" / "dry.json"
    args = ["bids", DSID, "--src", str(src), "--cache-dir", str(cache), "--dry-run"]
    assert corpus_mod.main([*args, "--json", str(out)]) == 0
    assert "(dry run, nothing written)" in capsys.readouterr().out
    assert not cache.exists()
    assert json.loads(out.read_text())["counts"]["planned"] == 5


def test_without_wfdb_every_recording_fails_with_the_reason(src, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "wfdb", None)
    report = _run(src, tmp_path / "cache")
    assert not report.ok and report.counts["failed"] == 5
    assert all("pip install wfdb" in r["reason"] for r in report.rows)


# ------------------------------------------------------------------ chain


def test_bids_then_files_verify_shards_convert(src, tmp_path, capsys):
    pytest.importorskip("wfdb")
    zarr = pytest.importorskip("zarr")
    cache = tmp_path / "cache"
    pos = mne.channels.make_standard_montage("colin27_1020").get_positions()["ch_pos"]
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({k: list(map(float, v)) for k, v in pos.items()}))
    base = [DSID, "--cache-dir", str(cache)]
    assert corpus_mod.main(["bids", *base, "--src", str(src)]) == 0
    listing = cache / f"{DSID}.files.csv"
    assert corpus_mod.main(["files", *base, "--out", str(listing)]) == 0
    assert corpus_mod.main(["verify", *base, "--level", "hash"]) == 0
    out = tmp_path / "out"
    assert corpus_mod.main(["shards", *base, "--out", str(out / "plan")]) == 0
    args = ["convert", *base, "--out", str(out), "--positions", str(bank)]
    assert corpus_mod.main(args) == 0
    part = out / f"{DSID}_000"
    summary = json.loads((part / "summary.json").read_text())
    assert summary["skipped_by_reason"] == {} and summary["n_sessions"] == 5
    store = zarr.open_group(part / "samples.zarr", mode="r")
    channels = sorted(tuple(store[k].attrs["channels"]) for k in store.group_keys())
    # EEG-typed channels only: no ECG, A1 or M1 of the REF record, LOC or SpO2
    assert channels == [
        ("C3", "F3", "Fp1", "O1"),
        ("Cz", "Fp1", "Fp2", "Fpz", "Pz", "T3"),
    ]
    for k in store.group_keys():
        assert np.isfinite(store[k]["data"][:]).all()
