"""Preservation, tolerance, and machine-readable trace tests for Issue #584.

Verifies every instrumented preflight and reader-level repair rule across three
regimes:

1. Clean input: ``outcome == "unchanged"``, zero applied repairs, bit-exact
   parity against an independent MNE reference read.
2. Deliberately damaged recoverable input: ``applied=True``, original recording
   file SHA-256 strictly unchanged (for non-rewriting read-time rules), and
   sample values (V), sampling rate, length, channel order, 3D positions, and
   event labels/timing verified against an independent clean reference within
   documented format tolerances.
3. Irrecoverable input: ``attempted=True``, ``applied=False``,
   ``outcome == "failed"`` recorded cleanly on ``ds.repair_trace`` with
   original file bytes untouched.
"""

from __future__ import annotations

import json
import warnings
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import h5py
import mne
import mne_bids.read as mne_bids_read
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids
from scipy import io

from eegdash.dataset.base import EEGDashRaw
from eegdash.dataset.exceptions import DataIntegrityError
from eegdash.dataset.repair_trace import (
    RecordingRepairTrace,
    RepairOutcome,
    RepairRuleRecord,
    _file_stat_signature,
    get_active_trace,
    record_active_repair,
    run_traced_repair,
    sha256_file,
    summarize_repair_traces,
    trace_context,
    write_trace_collection_json,
)
from eegdash.io import eeglab as eeglab_io

SFREQ = 100.0
EEGLAB_SFREQ = 128.0
CH_NAMES = ["Fz", "Cz", "Pz"]
N_TIMES = 200
EEGLAB_N_TIMES = 24
MEAS_DATE = datetime(2020, 1, 1, 10, 0, 0, tzinfo=UTC)
ANNEX_EEG = "SHA256E-s9999--" + "ab" * 32 + ".eeg"

# Format tolerances (volts, sampling rate Hz, event onset seconds, positions m)
BV_RTOL, BV_ATOL = 1e-5, 1e-11
EEGLAB_RTOL, EEGLAB_ATOL = 1e-6, 1e-12
EVENT_TIME_ATOL = 1e-6
POS_RTOL, POS_ATOL = 1e-5, 1e-5

CH_POS_M = {
    "Fz": np.array([0.0, 0.06, 0.06]),
    "Cz": np.array([0.0, 0.0, 0.085]),
    "Pz": np.array([0.0, -0.06, 0.06]),
}


def _make_eegdashraw(
    root: Path,
    cache_dir: Path,
    relpath: str,
    entities: dict,
    *,
    extra_record: dict | None = None,
) -> EEGDashRaw:
    suffix = Path(relpath).suffix
    record = {
        "dataset": root.name,
        "bids_relpath": relpath,
        "datatype": "eeg",
        "suffix": "eeg",
        "extension": suffix,
        "storage": {"backend": "local", "base": str(root), "raw_key": relpath},
        "entities": dict(entities),
        "entities_mne": dict(entities),
    }
    if extra_record:
        record.update(extra_record)
    with patch("eegdash.dataset.base.validate_record", return_value=None):
        return EEGDashRaw(record, cache_dir=str(cache_dir))


def _write_clean_brainvision_bids(
    root: Path, *, task: str = "rest", with_montage: bool = True
) -> tuple[Path, mne.io.BaseRaw]:
    pytest.importorskip("pybv")
    rng = np.random.default_rng(584)
    data = rng.standard_normal((len(CH_NAMES), N_TIMES)) * 1e-5
    info = mne.create_info(CH_NAMES, SFREQ, "eeg")
    raw = mne.io.RawArray(data, info)
    raw.set_meas_date(MEAS_DATE)
    if with_montage:
        montage = mne.channels.make_dig_montage(ch_pos=CH_POS_M, coord_frame="head")
        raw.set_montage(montage)
    raw.set_annotations(mne.Annotations([0.5, 1.25], [0.0, 0.1], ["go", "stop"]))
    bp = BIDSPath(subject="01", task=task, datatype="eeg", root=root)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_raw_bids(
            raw, bp, format="BrainVision", allow_preload=True, verbose="ERROR"
        )
    vhdr = root / "sub-01" / "eeg" / f"sub-01_task-{task}_eeg.vhdr"
    return vhdr, raw


def _write_eeglab_v5(
    set_path: Path,
    data_uv: np.ndarray,
    *,
    external_fdt: bool = False,
    dataname: str | None = None,
    events=None,
    with_positions: bool = True,
    srate: float = EEGLAB_SFREQ,
) -> Path:
    if external_fdt:
        data_uv.T.astype("<f4").tofile(set_path.with_suffix(".fdt"))
        data_field = dataname or set_path.with_suffix(".fdt").name
    else:
        data_field = data_uv.astype("<f4")
    if with_positions:
        chanlocs = np.array(
            [
                (
                    name.encode(),
                    float(CH_POS_M[name][1] * 1000.0),
                    float(-CH_POS_M[name][0] * 1000.0),
                    float(CH_POS_M[name][2] * 1000.0),
                )
                for name in CH_NAMES
            ],
            dtype=[("labels", "S10"), ("X", "f8"), ("Y", "f8"), ("Z", "f8")],
        )
    else:
        chanlocs = np.array(
            [(name.encode(),) for name in CH_NAMES], dtype=[("labels", "S10")]
        )
    eeg = dict(
        nbchan=len(CH_NAMES),
        pnts=int(data_uv.shape[1]),
        trials=1,
        srate=float(srate),
        xmin=0.0,
        data=data_field,
        chanlocs=chanlocs,
        event=[] if events is None else events,
        epoch=[],
    )
    io.savemat(set_path, {"EEG": eeg}, appendmat=False, oned_as="row")
    return set_path


def _write_eeglab_bids_tree(
    root: Path,
    data_uv: np.ndarray,
    *,
    task: str = "rest",
    external_fdt: bool = False,
    dataname: str | None = None,
    events=None,
    with_positions: bool = True,
    srate: float = EEGLAB_SFREQ,
) -> Path:
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": root.name, "BIDSVersion": "1.9.0"})
    )
    stem = f"sub-01_task-{task}_eeg"
    set_path = _write_eeglab_v5(
        eeg_dir / f"{stem}.set",
        data_uv,
        external_fdt=external_fdt,
        dataname=dataname,
        events=events,
        with_positions=with_positions,
        srate=srate,
    )
    (eeg_dir / f"{stem}.json").write_text(
        json.dumps(
            {
                "TaskName": task,
                "SamplingFrequency": float(srate),
                "EEGReference": "Cz",
            }
        )
    )
    (eeg_dir / f"sub-01_task-{task}_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{ch}\tEEG\tuV\n" for ch in CH_NAMES)
    )
    return set_path


def _write_eeglab_v73_empty_chanlocs(
    set_path: Path, data_uv: np.ndarray, *, srate: float = EEGLAB_SFREQ
) -> Path:
    data_uv.T.astype("<f4").tofile(set_path.with_suffix(".fdt"))

    with h5py.File(set_path, "w", userblock_size=512) as fid:
        for key, value in dict(
            nbchan=len(CH_NAMES),
            pnts=data_uv.shape[1],
            trials=1,
            srate=srate,
            xmin=0.0,
        ).items():
            d = fid.create_dataset(key, data=np.array([[value]], float))
            d.attrs["MATLAB_class"] = np.bytes_("double")
        d_data = fid.create_dataset(
            "data",
            data=np.array([[ord(c)] for c in set_path.with_suffix(".fdt").name], "u2"),
        )
        d_data.attrs["MATLAB_class"] = np.bytes_("char")
        refs = fid.create_group("#refs#")
        chanlocs = fid.create_group("chanlocs")
        chanlocs.attrs["MATLAB_class"] = np.bytes_("struct")
        fields = {
            "labels": CH_NAMES,
            "X": [float(CH_POS_M[c][1] * 1000.0) for c in CH_NAMES],
            "Y": [float(-CH_POS_M[c][0] * 1000.0) for c in CH_NAMES],
            "Z": [float(CH_POS_M[c][2] * 1000.0) for c in CH_NAMES],
        }
        for field, values in fields.items():
            for idx, val in enumerate(values):
                if field == "labels":
                    ds = refs.create_dataset(
                        f"{field}{idx}", data=np.array([[ord(c)] for c in val], "u2")
                    )
                    ds.attrs["MATLAB_class"] = np.bytes_("char")
                else:
                    ds = refs.create_dataset(
                        f"{field}{idx}", data=np.array([[val]], float)
                    )
                    ds.attrs["MATLAB_class"] = np.bytes_("double")
            ds = chanlocs.create_dataset(
                field,
                data=[[refs[f"{field}{i}"].ref] for i in range(len(values))],
                dtype=h5py.ref_dtype,
            )
            ds.attrs["MATLAB_class"] = np.bytes_("cell")
        for empty_field in ("type", "ref"):
            ds = chanlocs.create_dataset(empty_field, data=np.zeros(2, "u8"))
            ds.attrs["MATLAB_class"] = np.bytes_("double")
            ds.attrs["MATLAB_empty"] = 1
    with open(set_path, "r+b") as fid:
        fid.write(b"MATLAB 7.3 MAT-file".ljust(116) + bytes(8) + b"\x00\x02IM")
    return set_path


def _struct_events(*items) -> np.ndarray:
    arr = np.zeros(len(items), dtype=[("type", "O"), ("latency", "O")])
    for idx, item in enumerate(items):
        arr[idx] = (np.array([]), np.array([])) if item is None else item
    return arr


def _assert_preserves_reference(
    actual: mne.io.BaseRaw,
    ref: mne.io.BaseRaw,
    *,
    rtol: float,
    atol: float,
    expected_n_times: int | None = None,
    check_positions: bool = False,
    check_events: bool = True,
    expected_descriptions: list[str] | None = None,
    expected_onsets: list[float] | None = None,
    exact_samples: bool = False,
) -> None:
    """Compare a loaded Raw against an independent clean reference."""
    assert actual.info["sfreq"] == pytest.approx(ref.info["sfreq"], abs=0.0)
    target_n = ref.n_times if expected_n_times is None else expected_n_times
    assert actual.n_times == target_n
    assert actual.ch_names == ref.ch_names

    actual_v = actual.get_data()
    ref_v = ref.get_data()[:, :target_n]
    if exact_samples:
        np.testing.assert_array_equal(actual_v, ref_v)
    else:
        np.testing.assert_allclose(actual_v, ref_v, rtol=rtol, atol=atol)

    if check_positions:
        actual_locs = np.array([ch["loc"][:3] for ch in actual.info["chs"]])
        ref_locs = np.array([ch["loc"][:3] for ch in ref.info["chs"]])
        assert np.any(np.abs(actual_locs) > 0)
        np.testing.assert_allclose(actual_locs, ref_locs, rtol=POS_RTOL, atol=POS_ATOL)

    if check_events:
        descs = list(actual.annotations.description)
        onsets = actual.annotations.onset
        if expected_descriptions is not None:
            assert descs == expected_descriptions
        else:
            assert descs == list(ref.annotations.description)
        if expected_onsets is not None:
            np.testing.assert_allclose(onsets, expected_onsets, atol=EVENT_TIME_ATOL)
        else:
            np.testing.assert_allclose(
                onsets, ref.annotations.onset, atol=EVENT_TIME_ATOL
            )


def _write_edf_bids_tree(root: Path, *, task: str = "rest") -> Path:
    """Write a minimal valid 2-channel EDF BIDS recording."""
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": root.name, "BIDSVersion": "1.9.0"})
    )
    labels = ["Cz", "Pz"]
    n_records, n_samples = 2, 100
    ns, nbytes = len(labels), 2
    dmax = 2 ** (8 * nbytes - 1) - 1
    header = b"".join(
        [
            "0".ljust(8).encode("latin-1"),
            "X X X X".ljust(80).encode("latin-1"),
            "X".ljust(80).encode("latin-1"),
            "29.10.24".ljust(8).encode("latin-1"),
            "10.47.59".ljust(8).encode("latin-1"),
            str(256 * (ns + 1)).ljust(8).encode("latin-1"),
            "".ljust(44).encode("latin-1"),
            str(n_records).ljust(8).encode("latin-1"),
            "1".ljust(8).encode("latin-1"),
            str(ns).ljust(4).encode("latin-1"),
        ]
    )
    header += b"".join(lbl.ljust(16).encode("latin-1") for lbl in labels)
    for width, value in (
        (80, ""),
        (8, "uV"),
        (8, -3200),
        (8, 3200),
        (8, -dmax - 1),
        (8, dmax),
        (80, ""),
        (8, n_samples),
        (32, ""),
    ):
        header += str(value).ljust(width).encode("latin-1") * ns
    samples = np.random.default_rng(5842).integers(
        -1000, 1000, (n_records, ns, n_samples)
    )
    body = samples.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :nbytes].tobytes()
    stem = f"sub-01_task-{task}_eeg"
    edf_path = eeg_dir / f"{stem}.edf"
    edf_path.write_bytes(header + body)
    (eeg_dir / f"{stem}.json").write_text(
        json.dumps(
            {
                "TaskName": task,
                "SamplingFrequency": float(n_samples),
                "EEGReference": "Cz",
            }
        )
    )
    (eeg_dir / f"sub-01_task-{task}_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{ch}\tEEG\tuV\n" for ch in labels)
    )
    return edf_path


def _sample_eeglab_uv() -> np.ndarray:
    rng = np.random.default_rng(5841)
    return (rng.standard_normal((len(CH_NAMES), EEGLAB_N_TIMES)) * 25.0).astype("<f4")


# ---------------------------------------------------------------------------
# 1. Core trace schema, serialization, integrity, and rollup unit tests
# ---------------------------------------------------------------------------


def test_repair_trace_serialization_roundtrip_and_rollup(tmp_path):
    sample = tmp_path / "rec.set"
    sample.write_bytes(b"original-bytes-payload")
    trace_clean = RecordingRepairTrace.for_path(sample, recording_id="ds1:clean.set")
    assert trace_clean.verify_original_integrity() is True
    assert trace_clean.outcome is RepairOutcome.UNCHANGED
    assert trace_clean.applied_rules == []

    trace_ok = RecordingRepairTrace.for_path(sample, recording_id="ds1:recovered.set")
    trace_ok.record_rule(
        "eeglab_own_fdt_override",
        trigger="eeglab_mismatched_fdt_pointer",
        attempted=True,
        applied=True,
        outcome=RepairOutcome.FULL_RECOVERY,
        before_summary={"declared_data_file": "other.fdt"},
        after_summary={"resolved_data_file": "rec.fdt"},
        warnings=["read own fdt"],
        reference_verified=True,
    )
    trace_ok.record_rule(
        "eeglab_drop_invalid_events",
        trigger="eeglab_event_invalid_latency",
        attempted=True,
        applied=True,
        outcome="partial_recovery",
        reference_verified=None,
    )
    assert trace_ok.verify_original_integrity() is True
    assert trace_ok.outcome is RepairOutcome.PARTIAL_RECOVERY

    trace_fail = RecordingRepairTrace.for_path(sample, recording_id="ds1:broken.set")
    trace_fail.record_rule(
        "eeglab_truncated_salvage",
        trigger="exception:ValueError",
        attempted=True,
        applied=False,
        outcome=RepairOutcome.FAILED,
    )
    assert trace_fail.outcome is RepairOutcome.FAILED
    trace_fail.error = "DataIntegrityError: unreadable"
    assert trace_fail.outcome is RepairOutcome.FAILED

    # JSON round-trip & atomic write
    out_file = tmp_path / "nested" / "trace.json"
    written = trace_ok.write_trace_json(out_file)
    assert written == out_file
    reloaded = RecordingRepairTrace.from_json(out_file.read_text(encoding="utf-8"))
    assert reloaded.to_dict() == trace_ok.to_dict()
    assert reloaded.input_sha256 == sha256_file(sample)
    assert reloaded.original_file_intact is True

    # Rollup totals + collection export
    trace_unverified_fail = RecordingRepairTrace(
        recording_id="ds1:bad_ref.set", recording_path=str(sample)
    )
    trace_unverified_fail.record_rule(
        "eeglab_own_fdt_override",
        attempted=True,
        applied=True,
        outcome=RepairOutcome.FULL_RECOVERY,
        reference_verified=False,
    )
    trace_unverified_fail.record_rule(
        "eeglab_own_fdt_override",
        attempted=False,
        applied=False,
        outcome=RepairOutcome.UNCHANGED,
    )
    rollup = summarize_repair_traces(
        [trace_clean, trace_ok, trace_fail, trace_unverified_fail]
    )
    assert rollup["eeglab_own_fdt_override"] == {
        "attempted": 2,
        "applied": 2,
        "unchanged": 1,
        "full_recovery": 2,
        "partial_recovery": 0,
        "truncated": 0,
        "partial_selection": 0,
        "failed": 0,
        "verified_preservation": 1,
        "unavailable_reference": 0,
    }
    assert rollup["eeglab_drop_invalid_events"]["partial_recovery"] == 1
    assert rollup["eeglab_drop_invalid_events"]["unavailable_reference"] == 1
    assert rollup["eeglab_truncated_salvage"]["failed"] == 1
    assert rollup["eeglab_truncated_salvage"]["unavailable_reference"] == 0

    col_path = write_trace_collection_json(
        [trace_clean, trace_ok, trace_fail], tmp_path / "collection.json"
    )
    col_data = json.loads(col_path.read_text(encoding="utf-8"))
    assert col_data["schema_version"] == "1.0"
    assert len(col_data["traces"]) == 3
    assert "eeglab_own_fdt_override" in col_data["rule_rollup"]


def test_clean_read_avoids_sha256_and_computes_lazily(tmp_path):
    """Hot-path clean reads must perform 0 sha256_file calls; hashing is lazy."""
    clean_root = tmp_path / "bv-lazy"
    vhdr_clean, _ = _write_clean_brainvision_bids(clean_root)
    expected_sha = sha256_file(vhdr_clean)

    ds = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with patch(
        "eegdash.dataset.repair_trace.sha256_file", wraps=sha256_file
    ) as spy_hash:
        raw = ds.raw
        assert raw.n_times == N_TIMES
        assert spy_hash.call_count == 0
        trace = ds.repair_trace
        assert trace is not None
        assert trace.outcome is RepairOutcome.UNCHANGED
        assert trace.original_file_intact is True
        assert trace.input_sha256 is None

        # Serialization lazily computes and caches SHA-256 exactly once
        payload = trace.to_dict()
        assert spy_hash.call_count == 1
        assert payload["input_sha256"] == expected_sha
        assert payload["post_read_sha256"] == expected_sha
        assert payload["original_file_intact"] is True

        # Subsequent serialization reuses cached digest (0 extra hashes)
        assert trace.to_dict()["input_sha256"] == expected_sha
        assert spy_hash.call_count == 1

        # Post-read disk mutation is detected on explicit integrity verification
        vhdr_clean.write_bytes(vhdr_clean.read_bytes() + b"\n; mutated\n")
        assert trace.verify_original_integrity() is False
        assert trace.original_file_intact is False
        assert trace.post_read_sha256 != expected_sha

    # Clean read followed by disk mutation BEFORE to_dict() must NOT fabricate
    # input_sha256 from the mutated post-read bytes.
    mut_root = tmp_path / "bv-lazy-mut"
    vhdr_mut, _ = _write_clean_brainvision_bids(mut_root)
    ds_mut = _make_eegdashraw(
        mut_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    _ = ds_mut.raw
    assert ds_mut.repair_trace is not None
    assert ds_mut.repair_trace.input_sha256 is None
    assert ds_mut.repair_trace.original_file_intact is True
    vhdr_mut.write_bytes(vhdr_mut.read_bytes() + b"\n; mutated-before-to-dict\n")
    mut_sha = sha256_file(vhdr_mut)
    mut_payload = ds_mut.repair_trace.to_dict()
    assert mut_payload["input_sha256"] is None
    assert mut_payload["post_read_sha256"] == mut_sha
    assert mut_payload["original_file_intact"] is False


def test_repair_trace_edge_cases_and_atomic_write_failure(tmp_path, monkeypatch):
    assert sha256_file(None) is None
    assert sha256_file(tmp_path) is None
    assert sha256_file(tmp_path / "does_not_exist.set") is None
    assert _file_stat_signature(None) is None
    assert _file_stat_signature(tmp_path) is None

    unreadable = tmp_path / "unreadable.set"
    unreadable.write_bytes(b"abc")
    with patch.object(Path, "open", side_effect=OSError("permission denied")):
        assert sha256_file(unreadable) is None

    missing_trace = RecordingRepairTrace.for_path(tmp_path / "missing.vhdr")
    assert missing_trace.input_sha256 is None
    assert missing_trace.snapshot_post_read_stat() is None
    assert missing_trace.verify_original_integrity() is None

    # Cover stat-based mutation, deletion, and eager-hash branches
    mut_file = tmp_path / "mut.bin"
    mut_file.write_bytes(b"v1")
    stat_trace = RecordingRepairTrace.for_path(mut_file)
    mut_file.write_bytes(b"v2-longer")
    assert stat_trace.snapshot_post_read_stat() is False
    assert stat_trace.compute_input_sha256() is None
    assert stat_trace.to_dict()["input_sha256"] is None
    assert stat_trace.verify_original_integrity() is False

    del_file = tmp_path / "del.bin"
    del_file.write_bytes(b"temp")
    del_trace = RecordingRepairTrace.for_path(del_file)
    del_file.unlink()
    assert del_trace.snapshot_post_read_stat() is False
    assert del_trace.post_read_sha256 is None

    eager_file = tmp_path / "eager.bin"
    eager_file.write_bytes(b"abc")
    eager_trace = RecordingRepairTrace.for_path(eager_file, eager_hash=True)
    assert eager_trace.input_sha256 == sha256_file(eager_file)
    assert eager_trace.compute_input_sha256() == eager_trace.input_sha256
    assert eager_trace.verify_original_integrity() is True
    eager_file.unlink()
    assert eager_trace.verify_original_integrity() is False

    # Inactive context is a clean no-op (does not invoke after_summary_fn)
    assert get_active_trace() is None
    assert record_active_repair("noop_rule", applied=True) is None
    assert (
        run_traced_repair(
            "noop_rule",
            lambda: "ok",
            trigger="inactive",
            success_outcome=RepairOutcome.FULL_RECOVERY,
            after_summary_fn=lambda _: (_ for _ in ()).throw(AssertionError("called")),
        )
        == "ok"
    )

    # Atomic write error leaves existing file intact and removes temp file
    target = tmp_path / "keep.json"
    target.write_text("prior-good-state", encoding="utf-8")
    monkeypatch.setattr(
        "eegdash.dataset.repair_trace.os.replace",
        lambda src, dst: (_ for _ in ()).throw(OSError("disk full")),
    )
    with pytest.raises(OSError, match="disk full"):
        missing_trace.write_trace_json(target)
    assert target.read_text(encoding="utf-8") == "prior-good-state"
    assert not list(tmp_path.glob("*.tmp"))

    # run_traced_repair records failure and re-raises
    err_trace = RecordingRepairTrace(recording_id="r", recording_path="p")
    with trace_context(err_trace):
        assert get_active_trace() is err_trace
        with pytest.raises(RuntimeError, match="boom"):
            run_traced_repair(
                "synthetic_rule",
                lambda: (_ for _ in ()).throw(RuntimeError("boom")),
                trigger="test",
                success_outcome=RepairOutcome.FULL_RECOVERY,
            )
    assert len(err_trace.rules) == 1
    assert err_trace.rules[0].attempted is True
    assert err_trace.rules[0].applied is False
    assert err_trace.rules[0].outcome is RepairOutcome.FAILED
    assert isinstance(
        RepairRuleRecord.from_dict(err_trace.rules[0].to_dict()), RepairRuleRecord
    )


# ---------------------------------------------------------------------------
# 2. BrainVision pointer override (clean / damaged recoverable / irrecoverable)
# ---------------------------------------------------------------------------


def test_brainvision_pointer_override_three_cases(tmp_path):
    # Case 1: Clean input
    clean_root = tmp_path / "bv-clean"
    vhdr_clean, _ = _write_clean_brainvision_bids(clean_root)
    ref_raw = mne.io.read_raw_brainvision(vhdr_clean, preload=True, verbose="ERROR")
    clean_sha = sha256_file(vhdr_clean)

    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_clean = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_clean.repair_trace.applied_rules == []
    assert ds_clean.repair_trace.original_file_intact is True
    assert ds_clean.repair_trace.verify_original_integrity() is True
    assert ds_clean.repair_trace.input_sha256 == clean_sha
    _assert_preserves_reference(
        raw_clean,
        ref_raw,
        rtol=0.0,
        atol=0.0,
        exact_samples=True,
        check_events=False,
    )
    assert list(raw_clean.annotations.description) == ["go", "stop"]
    np.testing.assert_allclose(
        raw_clean.annotations.onset, [0.5, 1.25], atol=EVENT_TIME_ATOL
    )

    # Case 2: Deliberately damaged recoverable input (stale DataFile + dropped MarkerFile)
    dmg_root = tmp_path / "bv-dmg"
    vhdr_dmg, _ = _write_clean_brainvision_bids(dmg_root)
    lines = []
    for line in vhdr_dmg.read_text(encoding="utf-8").splitlines():
        if line.startswith("DataFile="):
            line = f"DataFile={ANNEX_EEG}"
        if line.startswith("MarkerFile="):
            continue
        lines.append(line)
    vhdr_dmg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dmg_sha = sha256_file(vhdr_dmg)

    ds_dmg = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_dmg = ds_dmg.raw
    trace = ds_dmg.repair_trace
    assert trace is not None
    assert trace.outcome is RepairOutcome.FULL_RECOVERY
    assert trace.original_file_intact is True
    assert trace.verify_original_integrity() is True
    assert trace.input_sha256 == dmg_sha
    assert trace.post_read_sha256 == dmg_sha
    assert [r.rule_id for r in trace.applied_rules] == ["brainvision_pointer_override"]
    _assert_preserves_reference(
        raw_dmg,
        raw_clean,
        rtol=BV_RTOL,
        atol=BV_ATOL,
        check_positions=True,
        check_events=True,
    )

    # Case 3: Irrecoverable input (stale DataFile and missing .eeg binary)
    bad_root = tmp_path / "bv-bad"
    vhdr_bad, _ = _write_clean_brainvision_bids(bad_root)
    vhdr_bad.write_text(
        vhdr_bad.read_text(encoding="utf-8").replace(
            "DataFile=sub-01_task-rest_eeg.eeg", f"DataFile={ANNEX_EEG}"
        ),
        encoding="utf-8",
    )
    vhdr_bad.with_suffix(".eeg").unlink()
    bad_sha = sha256_file(vhdr_bad)

    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with pytest.raises(DataIntegrityError):
        _ = ds_bad.raw
    bad_trace = ds_bad.repair_trace
    assert bad_trace is not None
    assert bad_trace.outcome is RepairOutcome.FAILED
    assert bad_trace.original_file_intact is True
    assert bad_trace.verify_original_integrity() is True
    assert bad_trace.input_sha256 == bad_sha
    bv_rules = [
        r for r in bad_trace.rules if r.rule_id == "brainvision_pointer_override"
    ]
    assert len(bv_rules) == 1
    assert bv_rules[0].attempted is True
    assert bv_rules[0].applied is False
    assert bv_rules[0].outcome is RepairOutcome.FAILED


# ---------------------------------------------------------------------------
# 3. EEGLAB own .fdt override (clean / damaged recoverable / irrecoverable)
# ---------------------------------------------------------------------------


def test_eeglab_own_fdt_override_three_cases(tmp_path):
    data_uv = _sample_eeglab_uv()
    events = _struct_events(("go", 5.0), ("stop", 13.0))

    # Case 1: Clean input
    clean_root = tmp_path / "set-clean"
    set_clean = _write_eeglab_bids_tree(
        clean_root, data_uv, task="wake", external_fdt=True, events=events
    )
    ref_raw = mne.io.read_raw_eeglab(set_clean, preload=True, verbose="ERROR")
    clean_sha = sha256_file(set_clean)

    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-wake_eeg.set",
        {"subject": "01", "task": "wake"},
    )
    raw_clean = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_clean.repair_trace.applied_rules == []
    assert ds_clean.repair_trace.original_file_intact is True
    assert ds_clean.repair_trace.verify_original_integrity() is True
    assert ds_clean.repair_trace.input_sha256 == clean_sha
    _assert_preserves_reference(
        raw_clean,
        ref_raw,
        rtol=0.0,
        atol=0.0,
        exact_samples=True,
        check_positions=True,
        check_events=True,
    )

    # Case 2: Damaged recoverable (wake.set points at sleep.fdt while wake.fdt exists)
    dmg_root = tmp_path / "set-dmg"
    _write_eeglab_bids_tree(
        dmg_root, data_uv + 500.0, task="sleep", external_fdt=True, events=events
    )
    set_wake = _write_eeglab_bids_tree(
        dmg_root,
        data_uv,
        task="wake",
        external_fdt=True,
        dataname="sub-01_task-sleep_eeg.fdt",
        events=events,
    )
    dmg_sha = sha256_file(set_wake)

    ds_dmg = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-wake_eeg.set",
        {"subject": "01", "task": "wake"},
    )
    raw_dmg = ds_dmg.raw
    trace = ds_dmg.repair_trace
    assert trace is not None
    assert trace.outcome is RepairOutcome.FULL_RECOVERY
    assert trace.original_file_intact is True
    assert trace.verify_original_integrity() is True
    assert trace.input_sha256 == dmg_sha
    assert [r.rule_id for r in trace.applied_rules] == ["eeglab_own_fdt_override"]
    assert trace.applied_rules[0].warnings
    _assert_preserves_reference(
        raw_dmg,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        check_positions=True,
        check_events=True,
    )

    # Case 2b: Damaged recoverable when declared .fdt does NOT exist (stale name)
    stale_root = tmp_path / "set-stale"
    set_stale = _write_eeglab_bids_tree(
        stale_root,
        data_uv,
        task="wake",
        external_fdt=True,
        dataname="old_prebids_name.fdt",
        events=events,
    )
    ds_stale = _make_eegdashraw(
        stale_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-wake_eeg.set",
        {"subject": "01", "task": "wake"},
    )
    raw_stale = ds_stale.raw
    assert ds_stale.repair_trace is not None
    assert ds_stale.repair_trace.outcome is RepairOutcome.FULL_RECOVERY
    assert ds_stale.repair_trace.original_file_intact is True
    assert ds_stale.repair_trace.applied_rules[0].warnings == []
    _assert_preserves_reference(
        raw_stale,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        check_positions=True,
        check_events=True,
    )
    # Also verify no-recorder callback path in eeglab_io leaves read intact
    orig_recorder = eeglab_io._repair_recorder
    try:
        eeglab_io.set_repair_recorder(None)
        raw_norec = eeglab_io.read_raw_eeglab(set_stale, preload=True, verbose="ERROR")
        np.testing.assert_allclose(
            raw_norec.get_data(), ref_raw.get_data(), rtol=EEGLAB_RTOL, atol=EEGLAB_ATOL
        )
    finally:
        eeglab_io.set_repair_recorder(orig_recorder)

    # Case 3: Irrecoverable (missing .fdt for both declared and own names)
    bad_root = tmp_path / "set-bad"
    set_bad = _write_eeglab_bids_tree(
        bad_root,
        data_uv,
        task="wake",
        external_fdt=True,
        dataname="nonexistent.fdt",
        events=events,
    )
    set_bad.with_suffix(".fdt").unlink()
    bad_sha = sha256_file(set_bad)

    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-wake_eeg.set",
        {"subject": "01", "task": "wake"},
    )
    with pytest.raises(DataIntegrityError):
        _ = ds_bad.raw
    assert ds_bad.repair_trace is not None
    assert ds_bad.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_bad.repair_trace.original_file_intact is True
    assert ds_bad.repair_trace.verify_original_integrity() is True
    assert ds_bad.repair_trace.input_sha256 == bad_sha


# ---------------------------------------------------------------------------
# 4. EEGLAB empty chanlocs fields (v7.3), missing event type, invalid events
# ---------------------------------------------------------------------------


def test_eeglab_empty_chanlocs_fields_three_cases(tmp_path):
    data_uv = _sample_eeglab_uv()

    # Case 1: Clean v5 reference
    clean_path = _write_eeglab_v5(
        tmp_path / "clean.set", data_uv, external_fdt=True, with_positions=True
    )
    ref_raw = mne.io.read_raw_eeglab(clean_path, preload=True, verbose="ERROR")
    clean_trace = RecordingRepairTrace.for_path(clean_path)
    with trace_context(clean_trace):
        raw_clean = eeglab_io.read_raw_eeglab(clean_path, preload=True, verbose="ERROR")
    assert clean_trace.verify_original_integrity() is True
    assert clean_trace.outcome is RepairOutcome.UNCHANGED
    assert clean_trace.applied_rules == []
    _assert_preserves_reference(
        raw_clean, ref_raw, rtol=0.0, atol=0.0, exact_samples=True, check_positions=True
    )

    # Case 2: Damaged recoverable v7.3 with empty chanlocs.type & chanlocs.ref
    dmg_path = _write_eeglab_v73_empty_chanlocs(tmp_path / "v73_empty.set", data_uv)
    dmg_trace = RecordingRepairTrace.for_path(dmg_path)
    with trace_context(dmg_trace):
        raw_dmg = eeglab_io.read_raw_eeglab(dmg_path, preload=True, verbose="ERROR")
    assert dmg_trace.verify_original_integrity() is True
    assert dmg_trace.outcome is RepairOutcome.FULL_RECOVERY
    assert [r.rule_id for r in dmg_trace.applied_rules] == [
        "eeglab_empty_chanlocs_fields"
    ]
    assert dmg_trace.applied_rules[0].before_summary["empty_fields"] == ["ref", "type"]
    _assert_preserves_reference(
        raw_dmg,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        check_positions=True,
        check_events=False,
    )

    # Case 3: Irrecoverable corrupt v7.3 file
    corrupt_path = tmp_path / "v73_corrupt.set"
    corrupt_path.write_bytes(b"MATLAB 7.3 MAT-file".ljust(128) + b"\x00" * 16)
    bad_trace = RecordingRepairTrace.for_path(corrupt_path)
    with trace_context(bad_trace), pytest.raises(Exception):
        eeglab_io.read_raw_eeglab(corrupt_path, preload=True, verbose="ERROR")
    assert bad_trace.verify_original_integrity() is True
    assert bad_trace.outcome is RepairOutcome.FAILED
    assert any(
        r.attempted and not r.applied and r.outcome is RepairOutcome.FAILED
        for r in bad_trace.rules
    )


def test_eeglab_event_missing_type_three_cases(tmp_path):
    data_uv = _sample_eeglab_uv()

    # Case 1: Clean typed event
    clean_path = _write_eeglab_v5(
        tmp_path / "typed.set", data_uv, events={"latency": [5.0], "type": ["go"]}
    )
    ref_raw = mne.io.read_raw_eeglab(clean_path, preload=True, verbose="ERROR")
    clean_trace = RecordingRepairTrace.for_path(clean_path)
    with trace_context(clean_trace):
        raw_clean = eeglab_io.read_raw_eeglab(clean_path, preload=True, verbose="ERROR")
    assert clean_trace.verify_original_integrity() is True
    assert clean_trace.outcome is RepairOutcome.UNCHANGED
    _assert_preserves_reference(
        raw_clean, ref_raw, rtol=0.0, atol=0.0, exact_samples=True, check_events=True
    )

    # Case 2: Damaged recoverable (latency only, missing type)
    dmg_path = _write_eeglab_v5(
        tmp_path / "notype.set", data_uv, events={"latency": 5.0}
    )
    dmg_trace = RecordingRepairTrace.for_path(dmg_path)
    with trace_context(dmg_trace):
        raw_dmg = eeglab_io.read_raw_eeglab(dmg_path, preload=True, verbose="ERROR")
    assert dmg_trace.verify_original_integrity() is True
    assert dmg_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert [r.rule_id for r in dmg_trace.applied_rules] == ["eeglab_event_missing_type"]
    _assert_preserves_reference(
        raw_dmg,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        check_positions=True,
        check_events=True,
        expected_descriptions=["n/a"],
        expected_onsets=[4.0 / EEGLAB_SFREQ],
    )

    # Case 3: Irrecoverable (missing type + missing external fdt)
    bad_path = _write_eeglab_v5(
        tmp_path / "notype_bad.set",
        data_uv,
        external_fdt=True,
        events={"latency": 5.0},
    )
    bad_path.with_suffix(".fdt").unlink()
    bad_trace = RecordingRepairTrace.for_path(bad_path)
    with trace_context(bad_trace), pytest.raises(Exception):
        eeglab_io.read_raw_eeglab(bad_path, preload=True, verbose="ERROR")
    assert bad_trace.verify_original_integrity() is True
    assert any(
        r.rule_id == "eeglab_truncated_salvage" and r.outcome is RepairOutcome.FAILED
        for r in bad_trace.rules
    )


@pytest.mark.parametrize("damage", ["empty_latency", "negative_latency"])
def test_eeglab_drop_invalid_events_three_cases(tmp_path, damage):
    data_uv = _sample_eeglab_uv()
    good_events = _struct_events(("go", 5.0), ("stop", 13.0))

    # Case 1: Clean input
    clean_path = _write_eeglab_v5(tmp_path / "good_ev.set", data_uv, events=good_events)
    ref_raw = mne.io.read_raw_eeglab(clean_path, preload=True, verbose="ERROR")
    clean_trace = RecordingRepairTrace.for_path(clean_path)
    with trace_context(clean_trace):
        raw_clean = eeglab_io.read_raw_eeglab(clean_path, preload=True, verbose="ERROR")
    assert clean_trace.verify_original_integrity() is True
    assert clean_trace.outcome is RepairOutcome.UNCHANGED
    _assert_preserves_reference(
        raw_clean, ref_raw, rtol=0.0, atol=0.0, exact_samples=True, check_events=True
    )

    # Case 2: Damaged recoverable input
    if damage == "empty_latency":
        bad_events = _struct_events(("go", 5.0), ("stop", 13.0), None)
    else:
        bad_events = _struct_events(("bad", -999.0), ("go", 5.0), ("stop", 13.0))
    dmg_path = _write_eeglab_v5(tmp_path / f"{damage}.set", data_uv, events=bad_events)
    dmg_trace = RecordingRepairTrace.for_path(dmg_path)
    with (
        trace_context(dmg_trace),
        pytest.warns(RuntimeWarning, match="1 EEGLAB event"),
    ):
        raw_dmg = eeglab_io.read_raw_eeglab(dmg_path, preload=True)
    assert dmg_trace.verify_original_integrity() is True
    assert dmg_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert [r.rule_id for r in dmg_trace.applied_rules] == [
        "eeglab_drop_invalid_events"
    ]
    assert dmg_trace.applied_rules[0].after_summary["dropped_events"] == 1
    _assert_preserves_reference(
        raw_dmg,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        check_positions=True,
        check_events=True,
    )

    # Case 3: Irrecoverable (truncated past 128-byte MAT header with invalid events)
    irrec_path = tmp_path / f"{damage}_irrec.set"
    irrec_path.write_bytes(dmg_path.read_bytes()[:140])
    irrec_trace = RecordingRepairTrace.for_path(irrec_path)
    with trace_context(irrec_trace), pytest.raises(Exception):
        eeglab_io.read_raw_eeglab(irrec_path, preload=True, verbose="ERROR")
    assert irrec_trace.verify_original_integrity() is True
    assert irrec_trace.outcome is RepairOutcome.FAILED
    assert any(
        r.rule_id == "eeglab_truncated_salvage" and r.attempted and not r.applied
        for r in irrec_trace.rules
    )


# ---------------------------------------------------------------------------
# 5. EEGLAB truncated MAT-v5 salvage & tail crop unreadable samples
# ---------------------------------------------------------------------------


def test_eeglab_truncated_salvage_three_cases(tmp_path):
    data_uv = _sample_eeglab_uv()
    keep = 12

    # Case 1: Clean embedded MAT-v5 .set
    clean_root = tmp_path / "salvage-clean"
    set_clean = _write_eeglab_bids_tree(clean_root, data_uv, external_fdt=False)
    ref_raw = mne.io.read_raw_eeglab(set_clean, preload=True, verbose="ERROR")
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    raw_clean = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_clean.repair_trace.original_file_intact is True
    _assert_preserves_reference(
        raw_clean, ref_raw, rtol=0.0, atol=0.0, exact_samples=True, check_events=False
    )

    # Case 2: Deliberately truncated MAT-v5 .set (recoverable via deposited sidecars)
    dmg_root = tmp_path / "salvage-dmg"
    set_dmg = _write_eeglab_bids_tree(dmg_root, data_uv, external_fdt=False)
    blob = set_dmg.read_bytes()
    start = blob.index(data_uv.tobytes(order="F"))
    set_dmg.write_bytes(blob[: start + keep * len(CH_NAMES) * data_uv.itemsize + 1])
    dmg_sha = sha256_file(set_dmg)

    ds_dmg = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with pytest.warns(RuntimeWarning, match="DataIntegrity"):
        raw_dmg = ds_dmg.raw
    trace = ds_dmg.repair_trace
    assert trace is not None
    assert trace.outcome is RepairOutcome.TRUNCATED
    assert trace.original_file_intact is True
    assert trace.verify_original_integrity() is True
    assert trace.input_sha256 == dmg_sha
    assert [r.rule_id for r in trace.applied_rules] == [
        "eeglab_truncated_salvage",
        "direct_reader_fallback",
    ]
    salvage_rule = next(
        r for r in trace.applied_rules if r.rule_id == "eeglab_truncated_salvage"
    )
    assert salvage_rule.after_summary["kept_samples"] == keep
    _assert_preserves_reference(
        raw_dmg,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        expected_n_times=keep,
        check_events=False,
    )

    # Case 3a: Irrecoverable (cut before any complete sample)
    bad_root = tmp_path / "salvage-bad"
    set_bad = _write_eeglab_bids_tree(bad_root, data_uv, external_fdt=False)
    blob_bad = set_bad.read_bytes()
    start_bad = blob_bad.index(data_uv.tobytes(order="F"))
    set_bad.write_bytes(blob_bad[: start_bad + 2])
    bad_sha = sha256_file(set_bad)

    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with pytest.raises(DataIntegrityError):
        _ = ds_bad.raw
    assert ds_bad.repair_trace is not None
    assert ds_bad.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_bad.repair_trace.original_file_intact is True
    assert ds_bad.repair_trace.verify_original_integrity() is True
    assert ds_bad.repair_trace.input_sha256 == bad_sha
    assert any(
        r.rule_id == "eeglab_truncated_salvage"
        and r.attempted
        and not r.applied
        and r.outcome is RepairOutcome.FAILED
        for r in ds_bad.repair_trace.rules
    )

    # Case 3b: Irrecoverable via custom eog= kwarg refusal
    eog_trace = RecordingRepairTrace.for_path(set_dmg)
    with trace_context(eog_trace), pytest.raises(Exception):
        eeglab_io.read_raw_eeglab(set_dmg, eog=["Fz"], verbose="ERROR")
    assert eog_trace.verify_original_integrity() is True
    assert eog_trace.outcome is RepairOutcome.FAILED
    assert eog_trace.rules[0].after_summary["refusal_reason"] == (
        "custom eog argument unsupported"
    )


def test_tail_crop_unreadable_samples_three_cases(tmp_path):
    data_uv = _sample_eeglab_uv()
    keep = 15

    # Case 1: Clean .set + .fdt
    clean_root = tmp_path / "fdt-clean"
    set_clean = _write_eeglab_bids_tree(clean_root, data_uv, external_fdt=True)
    ref_raw = mne.io.read_raw_eeglab(set_clean, preload=True, verbose="ERROR")
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    assert ds_clean.raw.n_times == EEGLAB_N_TIMES
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_clean.repair_trace.original_file_intact is True

    # Case 2: Deliberately truncated .fdt (cut mid-sample after keep=15)
    dmg_root = tmp_path / "fdt-dmg"
    set_dmg = _write_eeglab_bids_tree(dmg_root, data_uv, external_fdt=True)
    fdt_dmg = set_dmg.with_suffix(".fdt")
    fdt_dmg.write_bytes(data_uv.T.tobytes()[: keep * len(CH_NAMES) * 4 + 6])
    set_sha = sha256_file(set_dmg)
    fdt_sha = sha256_file(fdt_dmg)

    ds_dmg = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with pytest.warns(RuntimeWarning, match="runs past the end of the file"):
        raw_dmg = ds_dmg.raw
    trace = ds_dmg.repair_trace
    assert trace is not None
    assert trace.outcome is RepairOutcome.TRUNCATED
    assert trace.original_file_intact is True
    assert trace.verify_original_integrity() is True
    assert trace.input_sha256 == set_sha
    assert sha256_file(fdt_dmg) == fdt_sha
    assert [r.rule_id for r in trace.applied_rules] == ["tail_crop_unreadable_samples"]
    assert trace.applied_rules[0].after_summary["kept_samples"] == keep
    _assert_preserves_reference(
        raw_dmg,
        ref_raw,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        expected_n_times=keep,
        check_events=False,
    )

    # Case 3: Irrecoverable (.fdt has 0 complete samples)
    bad_root = tmp_path / "fdt-bad"
    set_bad = _write_eeglab_bids_tree(bad_root, data_uv, external_fdt=True)
    fdt_bad = set_bad.with_suffix(".fdt")
    fdt_bad.write_bytes(b"\x00\x01")
    bad_sha = sha256_file(set_bad)

    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with pytest.raises(DataIntegrityError, match="Data file unreadable"):
        _ = ds_bad.raw
    bad_trace = ds_bad.repair_trace
    assert bad_trace is not None
    assert bad_trace.outcome is RepairOutcome.FAILED
    assert bad_trace.original_file_intact is True
    assert bad_trace.verify_original_integrity() is True
    assert bad_trace.input_sha256 == bad_sha
    tail_rules = [
        r for r in bad_trace.rules if r.rule_id == "tail_crop_unreadable_samples"
    ]
    assert len(tail_rules) == 1
    assert tail_rules[0].attempted is True
    assert tail_rules[0].applied is False
    assert tail_rules[0].outcome is RepairOutcome.FAILED


# ---------------------------------------------------------------------------
# 6. Preflight BIDS repairs (participants.tsv, channels.tsv, VHDR regenerate)
# ---------------------------------------------------------------------------


def test_preflight_participants_and_channels_tsv_repairs_three_cases(tmp_path):
    # Clean reference
    clean_root = tmp_path / "bids-clean"
    vhdr_clean, _ = _write_clean_brainvision_bids(clean_root)
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_clean = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_clean.repair_trace.applied_rules == []

    # Damaged recoverable: unpadded participants.tsv + wrong channels.tsv header
    dmg_root = tmp_path / "bids-dmg"
    vhdr_dmg, _ = _write_clean_brainvision_bids(dmg_root)
    (dmg_root / "participants.tsv").write_text("participant_id\tage\nsub-1\t30\n")
    ch_tsv = dmg_root / "sub-01" / "eeg" / "sub-01_task-rest_channels.tsv"
    ch_tsv.write_text(ch_tsv.read_text().replace("name\t", "channel\t", 1))
    vhdr_sha = sha256_file(vhdr_dmg)

    ds_dmg = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_dmg = ds_dmg.raw
    trace = ds_dmg.repair_trace
    assert trace is not None
    assert trace.outcome is RepairOutcome.FULL_RECOVERY
    assert trace.original_file_intact is True
    assert trace.verify_original_integrity() is True
    assert trace.input_sha256 == vhdr_sha
    assert {r.rule_id for r in trace.applied_rules} == {
        "participants_tsv_id_repair",
        "channels_tsv_repair",
    }
    _assert_preserves_reference(
        raw_dmg,
        raw_clean,
        rtol=BV_RTOL,
        atol=BV_ATOL,
        check_positions=True,
        check_events=True,
    )

    # Irrecoverable: annex-key protected malformed participants.tsv (missing
    # required participant_id column) and ragged channels.tsv cannot be repaired
    bad_root = tmp_path / "bids-bad"
    vhdr_bad, _ = _write_clean_brainvision_bids(bad_root)
    bad_part = bad_root / "participants.tsv"
    bad_part_bytes = b"wrong_col\tage\nsub-01\t30\n"
    bad_part.write_bytes(bad_part_bytes)
    bad_ch = bad_root / "sub-01" / "eeg" / "sub-01_task-rest_channels.tsv"
    bad_ch_bytes = b"channel\ttype\tunits\nFz\tEEG\tuV\tEXTRA\n"
    bad_ch.write_bytes(bad_ch_bytes)
    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
        extra_record={
            "storage": {
                "backend": "local",
                "base": str(bad_root),
                "raw_key": "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
                "annex_keys": {
                    "participants.tsv": "WORM-s25--participants.tsv",
                    "sub-01/eeg/sub-01_task-rest_channels.tsv": "WORM-s35--ch.tsv",
                },
            }
        },
    )
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        _ = ds_bad.raw
    assert bad_part.read_bytes() == bad_part_bytes
    assert bad_ch.read_bytes() == bad_ch_bytes
    assert ds_bad.repair_trace is not None
    assert ds_bad.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_bad.repair_trace.original_file_intact is True


def test_vhdr_header_regenerate_three_cases(tmp_path):
    # Clean reference
    clean_root = tmp_path / "vhdr-clean"
    vhdr_clean, _ = _write_clean_brainvision_bids(clean_root)
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_clean = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED

    # Damaged recoverable: corrupted .vhdr regenerated from sibling .vhdr
    dmg_root = tmp_path / "vhdr-dmg"
    vhdr_dmg, _ = _write_clean_brainvision_bids(dmg_root, task="rest")
    sibling_vhdr, _ = _write_clean_brainvision_bids(dmg_root, task="other")
    # _generate_vhdr_from_sibling parses the sibling with ConfigParser (which
    # allows leading ';' comments) while MNE checks line 1 for the BV banner.
    sibling_text = sibling_vhdr.read_text(encoding="utf-8")
    sibling_vhdr.write_text(
        "; Brain Vision Data Exchange Header File Version 1.0\n"
        + sibling_text[sibling_text.index("[Common Infos]") :],
        encoding="utf-8",
    )
    vhdr_dmg.write_text("CORRUPTED HEADER BYTES\n", encoding="utf-8")
    corrupt_sha = sha256_file(vhdr_dmg)

    ds_dmg = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_dmg = ds_dmg.raw
    trace = ds_dmg.repair_trace
    assert trace is not None
    assert trace.outcome is RepairOutcome.FULL_RECOVERY
    regenerated_sha = sha256_file(vhdr_dmg)
    assert regenerated_sha != corrupt_sha
    assert trace.original_file_intact is False
    assert trace.input_sha256 == corrupt_sha
    assert trace.post_read_sha256 == regenerated_sha
    regen = [r for r in trace.applied_rules if r.rule_id == "vhdr_header_regenerate"]
    assert len(regen) == 1
    assert regen[0].after_summary["source"] == "sibling"
    _assert_preserves_reference(
        raw_dmg,
        raw_clean,
        rtol=BV_RTOL,
        atol=BV_ATOL,
        check_positions=True,
        check_events=True,
    )

    # Damaged recoverable: missing .vhdr regenerated from metadata
    meta_root = tmp_path / "vhdr-meta"
    vhdr_meta, _ = _write_clean_brainvision_bids(meta_root, task="rest")
    vhdr_meta.unlink()
    ds_meta = _make_eegdashraw(
        meta_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
        extra_record={
            "ch_names": list(CH_NAMES),
            "nchans": len(CH_NAMES),
            "sampling_frequency": SFREQ,
        },
    )
    raw_meta = ds_meta.raw
    assert raw_meta.ch_names == CH_NAMES
    assert ds_meta.repair_trace is not None
    assert ds_meta.repair_trace.applied_rules[0].rule_id == "vhdr_header_regenerate"
    assert ds_meta.repair_trace.applied_rules[0].after_summary["source"] == "metadata"
    meta_payload = ds_meta.repair_trace.to_dict()
    assert meta_payload["input_sha256"] is None
    assert meta_payload["post_read_sha256"] == sha256_file(vhdr_meta)
    assert meta_payload["original_file_intact"] is False
    assert ds_meta.repair_trace.verify_original_integrity() is False

    # Irrecoverable 1: git-annex placeholder .eeg
    ph_root = tmp_path / "vhdr-placeholder"
    vhdr_ph = ph_root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.vhdr"
    vhdr_ph.parent.mkdir(parents=True)
    vhdr_ph.with_suffix(".eeg").write_bytes(b"--corrupted--")
    ds_ph = _make_eegdashraw(
        ph_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with pytest.raises(DataIntegrityError, match="git-annex placeholder"):
        _ = ds_ph.raw
    assert ds_ph.repair_trace is not None
    assert ds_ph.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_ph.repair_trace.rules[0].rule_id == "vhdr_header_regenerate"
    assert ds_ph.repair_trace.rules[0].applied is False

    # Irrecoverable 2: corrupted .vhdr with neither metadata nor valid sibling
    noref_root = tmp_path / "vhdr-noref"
    vhdr_noref, _ = _write_clean_brainvision_bids(noref_root, task="rest")
    vhdr_noref.write_text("CORRUPTED WITHOUT SECTIONS\n", encoding="utf-8")
    ds_noref = _make_eegdashraw(
        noref_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with pytest.raises((DataIntegrityError, RuntimeError)):
        _ = ds_noref.raw
    assert ds_noref.repair_trace is not None
    assert ds_noref.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_noref.repair_trace.rules[0].rule_id == "vhdr_header_regenerate"
    assert ds_noref.repair_trace.rules[0].applied is False


# ---------------------------------------------------------------------------
# 7. Post-load & fallback rules (full 3-case coverage + centralized call sites)
# ---------------------------------------------------------------------------


def test_clamp_negative_annotation_durations_three_cases(tmp_path):
    """End-to-end EEGLAB .set negative event duration + post-load clamping."""
    data_uv = _sample_eeglab_uv()
    clean_events = np.zeros(
        2, dtype=[("type", "O"), ("latency", "O"), ("duration", "O")]
    )
    clean_events[0] = ("go", 8.0, 0.0)
    clean_events[1] = ("stop", 13.0, 4.0)

    # Case 1: Clean EEGLAB .set with non-negative event durations
    clean_root = tmp_path / "neg-clean"
    _write_eeglab_bids_tree(
        clean_root, data_uv, external_fdt=False, events=clean_events
    )
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    raw_clean = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_clean.repair_trace.applied_rules == []

    # Case 2a: Real end-to-end EEGLAB .set with negative event duration (NO mocks!)
    dmg_events = np.zeros(2, dtype=[("type", "O"), ("latency", "O"), ("duration", "O")])
    dmg_events[0] = ("go", 8.0, -3.0)
    dmg_events[1] = ("stop", 13.0, 4.0)
    dmg_root = tmp_path / "neg-e2e"
    set_dmg = _write_eeglab_bids_tree(
        dmg_root, data_uv, external_fdt=False, events=dmg_events
    )
    set_sha = sha256_file(set_dmg)
    ds_e2e = _make_eegdashraw(
        dmg_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    raw_e2e = ds_e2e.raw
    trace_e2e = ds_e2e.repair_trace
    assert trace_e2e is not None
    assert trace_e2e.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert trace_e2e.original_file_intact is True
    assert trace_e2e.verify_original_integrity() is True
    assert trace_e2e.input_sha256 == set_sha
    assert [r.rule_id for r in trace_e2e.applied_rules] == [
        "clamp_negative_annotation_durations"
    ]
    assert trace_e2e.applied_rules[0].trigger == "exception:AssertionError"
    assert np.all(raw_e2e.annotations.duration >= 0.0)
    np.testing.assert_allclose(
        raw_e2e.annotations.duration, [0.0, 4.0 / EEGLAB_SFREQ], atol=1e-6
    )
    _assert_preserves_reference(
        raw_e2e,
        raw_clean,
        rtol=EEGLAB_RTOL,
        atol=EEGLAB_ATOL,
        check_positions=True,
        check_events=True,
    )

    # Case 2b: Post-load negative duration clamping (bypassing crop)
    bv_root = tmp_path / "neg-post"
    vhdr_post, _ = _write_clean_brainvision_bids(bv_root)
    ref_raw = mne.io.read_raw_brainvision(vhdr_post, preload=True, verbose="ERROR")
    ds_post = _make_eegdashraw(
        bv_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_with_neg = ref_raw.copy()
    raw_with_neg._annotations = mne.Annotations([0.5], [-0.25], ["bad_dur"])
    with patch.object(ds_post, "_load_raw", return_value=raw_with_neg):
        out = ds_post.raw
    assert np.all(out.annotations.duration >= 0.0)
    assert ds_post.repair_trace is not None
    assert ds_post.repair_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert [r.rule_id for r in ds_post.repair_trace.applied_rules] == [
        "clamp_negative_annotation_durations"
    ]

    # Case 3: Irrecoverable (AssertionError persists and no events.tsv to hide)
    bad_root = tmp_path / "neg-bad"
    _write_clean_brainvision_bids(bad_root)
    (bad_root / "sub-01" / "eeg" / "sub-01_task-rest_events.tsv").unlink()
    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(ds_bad, "_read_raw_bids", side_effect=AssertionError("bad state")),
        pytest.raises(AssertionError, match="bad state"),
    ):
        _ = ds_bad.raw
    assert ds_bad.repair_trace is not None
    assert ds_bad.repair_trace.outcome is RepairOutcome.FAILED
    assert any(
        r.rule_id == "clamp_negative_annotation_durations"
        and r.attempted
        and not r.applied
        and r.outcome is RepairOutcome.FAILED
        for r in ds_bad.repair_trace.rules
    )


def test_retry_without_events_tsv_three_cases(tmp_path):
    # Case 1: Clean
    clean_root = tmp_path / "noev-clean"
    vhdr_clean, _ = _write_clean_brainvision_bids(clean_root)
    ref_raw = mne.io.read_raw_brainvision(vhdr_clean, preload=True, verbose="ERROR")
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    _ = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED

    # Case 2: Damaged recoverable (malformed events.tsv skipped in memory)
    ev_root = tmp_path / "noev-dmg"
    _write_clean_brainvision_bids(ev_root)
    ds_noev = _make_eegdashraw(
        ev_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with patch.object(
        mne_bids_read,
        "_handle_events_reading",
        side_effect=AssertionError("malformed events"),
    ):
        raw_noev = ds_noev.raw
    assert ds_noev.repair_trace is not None
    assert ds_noev.repair_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert ds_noev.repair_trace.original_file_intact is True
    assert [r.rule_id for r in ds_noev.repair_trace.applied_rules] == [
        "retry_without_events_tsv"
    ]
    _assert_preserves_reference(
        raw_noev, ref_raw, rtol=BV_RTOL, atol=BV_ATOL, check_events=False
    )

    # Case 3: Irrecoverable (retry without events.tsv also fails)
    bad_root = tmp_path / "noev-bad"
    _write_clean_brainvision_bids(bad_root)
    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_bad, "_read_raw_bids", side_effect=AssertionError("unrecoverable")
        ),
        pytest.raises(AssertionError, match="unrecoverable"),
    ):
        _ = ds_bad.raw
    assert ds_bad.repair_trace is not None
    assert ds_bad.repair_trace.outcome is RepairOutcome.FAILED
    assert any(
        r.rule_id == "retry_without_events_tsv" and r.attempted and not r.applied
        for r in ds_bad.repair_trace.rules
    )


def test_direct_reader_fallback_and_retry_sites_three_cases(tmp_path):
    # Case 1: Clean BIDS read (no fallback)
    clean_root = tmp_path / "dir-clean"
    vhdr_clean, _ = _write_clean_brainvision_bids(clean_root)
    ref_raw = mne.io.read_raw_brainvision(vhdr_clean, preload=True, verbose="ERROR")
    ds_clean = _make_eegdashraw(
        clean_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    _ = ds_clean.raw
    assert ds_clean.repair_trace is not None
    assert ds_clean.repair_trace.outcome is RepairOutcome.UNCHANGED

    # Case 2a: Unsupported BIDS entities -> direct_reader_fallback
    direct_root = tmp_path / "dir-unsup"
    _write_clean_brainvision_bids(direct_root)
    ds_direct = _make_eegdashraw(
        direct_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    ds_direct._unsupported_bids_entities = {"part": "mag"}
    raw_direct = ds_direct.raw
    assert ds_direct.repair_trace is not None
    assert ds_direct.repair_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert ds_direct.repair_trace.original_file_intact is True
    assert [r.rule_id for r in ds_direct.repair_trace.applied_rules] == [
        "direct_reader_fallback"
    ]
    _assert_preserves_reference(
        raw_direct, ref_raw, rtol=BV_RTOL, atol=BV_ATOL, check_events=False
    )

    # Case 2b: Centralized direct-reader fallback sites inside _load_raw
    for trigger_err, expected_trigger in (
        (
            ValueError("PosixPath('sub-01_task-rest_eeg.vhdr') is not in list"),
            "scans_tsv_path_mismatch",
        ),
        (FileNotFoundError("missing sidecar"), "missing_sidecar_or_file"),
        (ValueError("Unallowed character in entity"), "unallowed_bids_entity"),
        (IndexError("empty scans list"), "exception:IndexError"),
        (RuntimeError('RecordingType is "epoched"'), "recording_type_epoched"),
        (KeyError("FIFFV_COIL_NONE"), "fiffv_coil_none"),
    ):
        ds_site = _make_eegdashraw(
            direct_root,
            tmp_path,
            "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
            {"subject": "01", "task": "rest"},
        )
        with patch.object(ds_site, "_read_raw_bids", side_effect=trigger_err):
            raw_site = ds_site.raw
        assert ds_site.repair_trace is not None
        assert ds_site.repair_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
        assert [r.rule_id for r in ds_site.repair_trace.applied_rules] == [
            "direct_reader_fallback"
        ]
        assert ds_site.repair_trace.applied_rules[0].trigger == expected_trigger
        _assert_preserves_reference(
            raw_site, ref_raw, rtol=BV_RTOL, atol=BV_ATOL, check_events=False
        )

    # Case 2c: Centralized retry sites for channels_tsv_repair & participants_tsv_id_repair
    retry_root = tmp_path / "retry-tsvs"
    _write_clean_brainvision_bids(retry_root)
    ds_ch_retry = _make_eegdashraw(
        retry_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_ch_retry,
            "_read_raw_bids",
            side_effect=[KeyError("name"), ref_raw.copy()],
        ),
        patch(
            "eegdash.dataset.base._repair_channels_tsv",
            side_effect=[False, True],
        ),
    ):
        _ = ds_ch_retry.raw
    assert ds_ch_retry.repair_trace is not None
    assert [r.rule_id for r in ds_ch_retry.repair_trace.applied_rules] == [
        "channels_tsv_repair"
    ]
    assert ds_ch_retry.repair_trace.applied_rules[0].trigger == "exception:KeyError"

    ds_part_retry = _make_eegdashraw(
        retry_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_part_retry,
            "_read_raw_bids",
            side_effect=[ValueError("'sub-01' is not in list"), ref_raw.copy()],
        ),
        patch(
            "eegdash.dataset.base._repair_participants_tsv_ids",
            side_effect=[False, True],
        ),
    ):
        _ = ds_part_retry.raw
    assert ds_part_retry.repair_trace is not None
    assert [r.rule_id for r in ds_part_retry.repair_trace.applied_rules] == [
        "participants_tsv_id_repair"
    ]
    assert (
        ds_part_retry.repair_trace.applied_rules[0].trigger == "retry_participants_tsv"
    )

    # Case 2d: _retry_without_projectors routes through _load_raw_direct_traced
    # and traces stripped projectors cleanly.
    ds_proj = _make_eegdashraw(
        direct_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    raw_with_proj = ref_raw.copy()
    raw_with_proj.set_eeg_reference(projection=True, verbose="ERROR")
    assert len(raw_with_proj.info["projs"]) == 1
    with (
        patch.object(
            ds_proj,
            "_read_raw_bids",
            side_effect=ValueError("projector channels not found in data"),
        ),
        patch(
            "eegdash.dataset.base._load_raw_direct",
            return_value=raw_with_proj,
        ),
    ):
        raw_proj = ds_proj.raw
    assert raw_proj.info["projs"] == []
    assert ds_proj.repair_trace is not None
    assert ds_proj.repair_trace.outcome is RepairOutcome.PARTIAL_RECOVERY
    assert [r.rule_id for r in ds_proj.repair_trace.applied_rules] == [
        "direct_reader_fallback",
        "strip_conflicting_projectors",
    ]
    assert ds_proj.repair_trace.applied_rules[0].trigger == "projector_channel_mismatch"
    assert ds_proj.repair_trace.applied_rules[1].before_summary["n_projs"] == 1
    assert ds_proj.repair_trace.applied_rules[1].after_summary["n_projs"] == 0

    # Case 3: Irrecoverable direct_reader_fallback (missing binary .eeg)
    bad_root = tmp_path / "dir-bad"
    vhdr_bad, _ = _write_clean_brainvision_bids(bad_root)
    vhdr_bad.with_suffix(".eeg").unlink()
    ds_bad = _make_eegdashraw(
        bad_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        {"subject": "01", "task": "rest"},
    )
    ds_bad._unsupported_bids_entities = {"part": "mag"}
    with pytest.raises(FileNotFoundError):
        _ = ds_bad.raw
    assert ds_bad.repair_trace is not None
    assert ds_bad.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_bad.repair_trace.rules[0].rule_id == "direct_reader_fallback"
    assert ds_bad.repair_trace.rules[0].applied is False


def test_codec_and_alleeg_fallbacks_three_cases(tmp_path):
    # --- eeglab_latin1_codec: Clean / Damaged Recoverable / Irrecoverable ---
    codec_root = tmp_path / "set-codec"
    set_path = _write_eeglab_bids_tree(
        codec_root, _sample_eeglab_uv(), external_fdt=False
    )
    set_ref = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")

    ds_set_clean = _make_eegdashraw(
        codec_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    _ = ds_set_clean.raw
    assert ds_set_clean.repair_trace is not None
    assert ds_set_clean.repair_trace.outcome is RepairOutcome.UNCHANGED

    ds_codec = _make_eegdashraw(
        codec_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    orig_read = ds_codec._read_raw_bids
    calls = {"n": 0}

    def _flaky_codec(extra_params=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TypeError("buffer is too small for requested array")
        assert extra_params == {"uint16_codec": "latin-1"}
        return orig_read(extra_params=extra_params)

    with patch.object(ds_codec, "_read_raw_bids", side_effect=_flaky_codec):
        raw_codec = ds_codec.raw
    assert ds_codec.repair_trace is not None
    assert ds_codec.repair_trace.outcome is RepairOutcome.FULL_RECOVERY
    assert ds_codec.repair_trace.original_file_intact is True
    assert [r.rule_id for r in ds_codec.repair_trace.applied_rules] == [
        "eeglab_latin1_codec"
    ]
    _assert_preserves_reference(
        raw_codec, set_ref, rtol=EEGLAB_RTOL, atol=EEGLAB_ATOL, check_events=False
    )

    ds_codec_fail = _make_eegdashraw(
        codec_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_codec_fail,
            "_read_raw_bids",
            side_effect=TypeError("buffer is too small for requested array"),
        ),
        pytest.raises(TypeError, match="buffer is too small"),
    ):
        _ = ds_codec_fail.raw
    assert ds_codec_fail.repair_trace is not None
    assert ds_codec_fail.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_codec_fail.repair_trace.rules[0].rule_id == "eeglab_latin1_codec"
    assert ds_codec_fail.repair_trace.rules[0].applied is False

    # --- edf_latin1_encoding (real EDF BIDS fixture): Clean / Damaged / Irrecoverable ---
    edf_root = tmp_path / "edf-codec"
    edf_path = _write_edf_bids_tree(edf_root)
    edf_ref = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")

    ds_edf_clean = _make_eegdashraw(
        edf_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.edf",
        {"subject": "01", "task": "rest"},
    )
    raw_edf_clean = ds_edf_clean.raw
    assert ds_edf_clean.repair_trace is not None
    assert ds_edf_clean.repair_trace.outcome is RepairOutcome.UNCHANGED
    assert ds_edf_clean.repair_trace.original_file_intact is True
    _assert_preserves_reference(
        raw_edf_clean,
        edf_ref,
        rtol=0.0,
        atol=0.0,
        exact_samples=True,
        check_events=False,
    )

    ds_edf = _make_eegdashraw(
        edf_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.edf",
        {"subject": "01", "task": "rest"},
    )
    orig_edf_read = ds_edf._read_raw_bids
    edf_calls = {"n": 0}

    def _flaky_edf(extra_params=None):
        edf_calls["n"] += 1
        if edf_calls["n"] == 1:
            raise Exception("try encoding='latin1'")
        assert extra_params == {"encoding": "latin1"}
        return orig_edf_read(extra_params=extra_params)

    with patch.object(ds_edf, "_read_raw_bids", side_effect=_flaky_edf):
        raw_edf_dmg = ds_edf.raw
    assert ds_edf.repair_trace is not None
    assert ds_edf.repair_trace.outcome is RepairOutcome.FULL_RECOVERY
    assert ds_edf.repair_trace.original_file_intact is True
    assert [r.rule_id for r in ds_edf.repair_trace.applied_rules] == [
        "edf_latin1_encoding"
    ]
    _assert_preserves_reference(
        raw_edf_dmg, edf_ref, rtol=BV_RTOL, atol=BV_ATOL, check_events=False
    )

    ds_edf_fail = _make_eegdashraw(
        edf_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.edf",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_edf_fail,
            "_read_raw_bids",
            side_effect=Exception("try encoding='latin1'"),
        ),
        pytest.raises(Exception, match="encoding='latin1'"),
    ):
        _ = ds_edf_fail.raw
    assert ds_edf_fail.repair_trace is not None
    assert ds_edf_fail.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_edf_fail.repair_trace.rules[0].rule_id == "edf_latin1_encoding"
    assert ds_edf_fail.repair_trace.rules[0].applied is False

    # --- eeglab_alleeg_first_dataset: Clean / Damaged / Irrecoverable ---
    ds_alleeg = _make_eegdashraw(
        codec_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_alleeg, "_read_raw_bids", side_effect=NotImplementedError("ALLEEG array")
        ),
        patch(
            "eegdash.dataset.base._load_raw_eeglab_alleeg",
            return_value=set_ref.copy(),
        ),
    ):
        raw_alleeg = ds_alleeg.raw
    assert ds_alleeg.repair_trace is not None
    assert ds_alleeg.repair_trace.outcome is RepairOutcome.PARTIAL_SELECTION
    assert [r.rule_id for r in ds_alleeg.repair_trace.applied_rules] == [
        "eeglab_alleeg_first_dataset"
    ]
    _assert_preserves_reference(
        raw_alleeg, set_ref, rtol=EEGLAB_RTOL, atol=EEGLAB_ATOL, check_events=False
    )

    ds_alleeg_fail = _make_eegdashraw(
        codec_root,
        tmp_path,
        "sub-01/eeg/sub-01_task-rest_eeg.set",
        {"subject": "01", "task": "rest"},
    )
    with (
        patch.object(
            ds_alleeg_fail,
            "_read_raw_bids",
            side_effect=NotImplementedError("ALLEEG array"),
        ),
        patch(
            "eegdash.dataset.base._load_raw_eeglab_alleeg",
            side_effect=ValueError("corrupt ALLEEG"),
        ),
        pytest.raises(ValueError, match="corrupt ALLEEG"),
    ):
        _ = ds_alleeg_fail.raw
    assert ds_alleeg_fail.repair_trace is not None
    assert ds_alleeg_fail.repair_trace.outcome is RepairOutcome.FAILED
    assert ds_alleeg_fail.repair_trace.rules[0].attempted is True
    assert ds_alleeg_fail.repair_trace.rules[0].applied is False
