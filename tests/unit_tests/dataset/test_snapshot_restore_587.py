"""Tests for Issue #587: offline restore verification & catalog parity."""

from __future__ import annotations

import hashlib
import json
import socket
import urllib.request
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import requests
from mne_bids import BIDSPath, write_raw_bids

from eegdash import EEGDashDataset
from eegdash.dataset.snapshot import (
    DEFAULT_RESTORE_MANIFEST,
    OfflineRestoreSnapshot,
    compare_catalog_parity,
)


def _annex_sha256_key(path: Path) -> str:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    return f"SHA256E-s{len(data)}--{digest}{path.suffix}"


def _flip_same_size(path: Path, old: bytes, new: bytes) -> None:
    """Replace *old* with same-length *new* in *path* without changing file size."""
    assert len(old) == len(new) and old != new
    raw = path.read_bytes()
    assert old in raw, f"{old!r} not found in {path}"
    updated = raw.replace(old, new, 1)
    assert len(updated) == len(raw)
    path.write_bytes(updated)


def _create_staged_bids_dataset(
    cache_dir: Path,
    *,
    dataset_id: str = "ds999587",
    include_inherited_electrodes: bool = True,
) -> tuple[Path, list[dict], dict]:
    """Create a realistic local BIDS EEG dataset (BrainVision + sidecars)."""
    bids_root = cache_dir / dataset_id
    bids_root.mkdir(parents=True, exist_ok=True)

    sfreq = 100.0
    n_times = 500
    rng = np.random.default_rng(587)
    data = rng.standard_normal((3, n_times)) * 1e-6
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(data, info, verbose=False)
    raw.set_annotations(
        mne.Annotations(
            onset=[0.5, 1.5, 2.5],
            duration=[0.2, 0.2, 0.2],
            description=["left", "right", "left"],
        )
    )

    bp = BIDSPath(
        subject="01",
        session="01",
        task="imagery",
        run="1",
        datatype="eeg",
        root=bids_root,
    )
    write_raw_bids(
        raw,
        bp,
        format="BrainVision",
        allow_preload=True,
        overwrite=True,
        verbose=False,
    )

    eeg_dir = bids_root / "sub-01" / "ses-01" / "eeg"
    vhdr_path = next(eeg_dir.glob("*_eeg.vhdr"))
    eeg_path = vhdr_path.with_suffix(".eeg")
    vmrk_path = vhdr_path.with_suffix(".vmrk")
    channels_path = next(eeg_dir.glob("*_channels.tsv"))
    events_path = next(eeg_dir.glob("*_events.tsv"))
    json_path = next(eeg_dir.glob("*_eeg.json"))

    # Add an inherited dataset-root eeg.json and session-level position sidecars.
    (bids_root / "task-imagery_eeg.json").write_text(
        json.dumps({"TaskName": "imagery", "PowerLineFrequency": 50}) + "\n",
        encoding="utf-8",
    )
    if include_inherited_electrodes:
        (eeg_dir / "sub-01_ses-01_space-CapTrak_electrodes.tsv").write_text(
            "name\tx\ty\tz\nFz\t0.010\t0.080\t0.050\nCz\t0.000\t0.000\t0.095\nPz\t-0.010\t-0.075\t0.055\n",
            encoding="utf-8",
        )
        (eeg_dir / "sub-01_ses-01_space-CapTrak_coordsystem.json").write_text(
            json.dumps(
                {
                    "EEGCoordinateSystem": "CapTrak",
                    "EEGCoordinateUnits": "m",
                }
            )
            + "\n",
            encoding="utf-8",
        )

    rel_vhdr = vhdr_path.relative_to(bids_root).as_posix()
    rel_eeg = eeg_path.relative_to(bids_root).as_posix()
    rel_vmrk = vmrk_path.relative_to(bids_root).as_posix()
    rel_ch = channels_path.relative_to(bids_root).as_posix()
    rel_ev = events_path.relative_to(bids_root).as_posix()
    rel_json = json_path.relative_to(bids_root).as_posix()
    absent_dep = "sub-01/ses-01/eeg/sub-01_ses-01_task-imagery_run-1_events.json"
    (bids_root / absent_dep).unlink(missing_ok=True)

    record = {
        "dataset": dataset_id,
        "data_name": f"{dataset_id}_{vhdr_path.name}",
        "bidspath": f"{dataset_id}/{rel_vhdr}",
        "bids_relpath": rel_vhdr,
        "subject": "01",
        "session": "01",
        "task": "imagery",
        "run": "1",
        "extension": ".vhdr",
        "storage": {
            "backend": "s3",
            "base": f"s3://openneuro.org/{dataset_id}",
            "raw_key": rel_vhdr,
            # Deliberately leave sidecars and companions keyless, plus one absent optional dep.
            "dep_keys": [rel_ch, rel_ev, rel_json, absent_dep, rel_eeg, rel_vmrk],
            "annex_keys": {
                rel_vhdr: _annex_sha256_key(vhdr_path),
            },
        },
    }
    dataset_doc = {
        "dataset_id": dataset_id,
        "storage": {
            "backend": "s3",
            "raw_key": "dataset_description.json",
            "dep_keys": ["participants.tsv", "README"],
            "annex_keys": {},
        },
    }
    return bids_root, [record], dataset_doc


def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail immediately on any socket, urllib, or requests network attempt."""

    def _deny(*args, **kwargs):
        raise RuntimeError("Network access is forbidden during offline restore")

    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(urllib.request, "urlopen", _deny)
    monkeypatch.setattr(requests.Session, "request", _deny)


# ---------------------------------------------------------------------------
# 1. End-to-end offline restore with networking blocked
# ---------------------------------------------------------------------------


def test_clean_offline_restore_blocks_network_and_preserves_ids_events_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clean offline restore reproduces recording IDs, events, and signal slices."""
    bids_root, records, dataset_doc = _create_staged_bids_dataset(
        tmp_path, include_inherited_electrodes=False
    )

    # Staging phase: inspect reference signal & events and export manifest.
    staged_ds = EEGDashDataset(
        cache_dir=tmp_path,
        dataset="ds999587",
        subject="01",
        session="01",
        task="imagery",
        run="1",
        download=False,
        n_jobs=1,
    )
    raw_ref = staged_ds.datasets[0].raw
    events_ref, event_id_ref = mne.events_from_annotations(raw_ref, verbose=False)
    slice_ref = raw_ref.get_data(start=0, stop=120)

    OfflineRestoreSnapshot.plan(
        bids_root,
        records=records,
        dataset_doc=dataset_doc,
        query={"dataset": "ds999587", "subject": "01", "task": "imagery"},
        catalog_revision="20261230T002000Z-8895416528",
    )
    manifest_file = bids_root / DEFAULT_RESTORE_MANIFEST
    assert manifest_file.is_file()

    # Now disable ALL network access and restore from manifest alone.
    _block_network(monkeypatch)

    restored = OfflineRestoreSnapshot.from_manifest(manifest_file)
    report = restored.verify(level="hash")
    assert report.ok
    assert report.counts["archive_verified"] == 1
    assert report.counts["local_recorded"] >= 7
    # electrodes.tsv, coordsystem.json, and absent events.json are optional_absent.
    assert report.counts["optional_absent"] >= 3
    assert report.counts["missing_required"] == 0
    assert report.counts["hash_mismatch"] == 0

    status = restored.status()
    assert status["dataset"] == "ds999587"
    assert status["catalog_revision"] == "20261230T002000Z-8895416528"
    assert status["recording_count"] == 1
    assert status["last_verification"]["ok"] is True
    assert len(restored.records()) == 1

    # Reopen via EEGDashDataset(..., download=False) and verify IDs, events, signals.
    offline_ds = EEGDashDataset(
        cache_dir=tmp_path,
        dataset="ds999587",
        subject="01",
        session="01",
        task="imagery",
        run="1",
        download=False,
        n_jobs=1,
    )
    parity = restored.verify_records(offline_ds.records)
    assert parity.exact_match
    assert parity.parquet_distinct == parity.rest_distinct == 1

    raw_off = offline_ds.datasets[0].raw
    events_off, event_id_off = mne.events_from_annotations(raw_off, verbose=False)
    slice_off = raw_off.get_data(start=0, stop=120)

    assert event_id_off == event_id_ref
    np.testing.assert_array_equal(events_off, events_ref)
    np.testing.assert_allclose(slice_off, slice_ref, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# 2. Same-size byte tampering on keyless inherited sidecars & companions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target_glob", "old_bytes", "new_bytes"),
    [
        # Inherited session-level electrodes.tsv (NOT in dep_keys, keyless)
        ("sub-01/ses-01/eeg/*_electrodes.tsv", b"0.080", b"0.089"),
        # Inherited dataset-root eeg.json (NOT in dep_keys, keyless)
        ("task-imagery_eeg.json", b"50", b"60"),
        # Keyless BrainVision companion .vmrk
        ("sub-01/ses-01/eeg/*_eeg.vmrk", b"S  1", b"S  9"),
        # Keyless BrainVision binary companion .eeg
        ("sub-01/ses-01/eeg/*_eeg.eeg", None, None),
    ],
    ids=[
        "inherited-electrodes-tsv",
        "inherited-root-eeg-json",
        "companion-vmrk",
        "companion-eeg-binary",
    ],
)
def test_same_size_edit_to_sidecar_or_companion_detected_by_hash_verify(
    tmp_path: Path,
    target_glob: str,
    old_bytes: bytes | None,
    new_bytes: bytes | None,
) -> None:
    """Same-size byte edits to keyless inherited sidecars or companions fail hash verify."""
    bids_root, records, dataset_doc = _create_staged_bids_dataset(
        tmp_path, include_inherited_electrodes=True
    )
    snap = OfflineRestoreSnapshot.plan(
        bids_root, records=records, dataset_doc=dataset_doc
    )
    assert snap.verify(level="hash").ok

    target = next(bids_root.glob(target_glob))
    if old_bytes is None:
        # Flip one byte in the binary .eeg companion without changing size.
        buf = bytearray(target.read_bytes())
        buf[0] ^= 0xFF
        target.write_bytes(bytes(buf))
    else:
        _flip_same_size(target, old_bytes, new_bytes)

    # Size-only check misses same-size edits, proving why level="hash" is required.
    size_report = snap.verify(level="size")
    assert size_report.ok

    hash_report = snap.verify(level="hash")
    assert not hash_report.ok
    assert hash_report.counts["hash_mismatch"] == 1
    assert len(hash_report.corrupted) == 1
    corrupted = hash_report.corrupted[0]
    assert corrupted.path == target.relative_to(bids_root).as_posix()
    assert corrupted.digest_source == "local"
    assert corrupted.expected_size == corrupted.actual_size
    assert corrupted.expected_digest != corrupted.actual_digest


def test_same_size_edit_to_eeglab_fdt_and_directory_recording_members(
    tmp_path: Path,
) -> None:
    """Keyless EEGLAB .fdt companions and directory recording members (.ds/.mefd) are hashed."""
    bids_root = tmp_path / "ds_mixed"
    eeg_dir = bids_root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    meg_ds = bids_root / "sub-01" / "meg" / "sub-01_task-rest_meg.ds"
    meg_ds.mkdir(parents=True)

    set_file = eeg_dir / "sub-01_task-rest_eeg.set"
    fdt_file = eeg_dir / "sub-01_task-rest_eeg.fdt"
    set_file.write_bytes(b"EEGLAB_HEADER_BYTES_01")
    fdt_file.write_bytes(b"FDT_SIGNAL_PAYLOAD_123")
    meg4_file = meg_ds / "sub-01_task-rest_meg.meg4"
    res4_file = meg_ds / "sub-01_task-rest_meg.res4"
    meg4_file.write_bytes(b"MEG4_BINARY_DATA_0001")
    res4_file.write_bytes(b"RES4_HEADER_DATA_0001")

    records = [
        {
            "dataset": "ds_mixed",
            "data_name": "ds_mixed_set",
            "bids_relpath": "sub-01/eeg/sub-01_task-rest_eeg.set",
            "storage": {
                "raw_key": "sub-01/eeg/sub-01_task-rest_eeg.set",
                "dep_keys": [],
                "annex_keys": {
                    "sub-01/eeg/sub-01_task-rest_eeg.set": _annex_sha256_key(set_file)
                },
            },
        },
        {
            "dataset": "ds_mixed",
            "data_name": "ds_mixed_ctf",
            "bids_relpath": "sub-01/meg/sub-01_task-rest_meg.ds",
            "storage": {
                "raw_key": "sub-01/meg/sub-01_task-rest_meg.ds",
                "dep_keys": [],
                "annex_keys": {},
            },
        },
    ]
    snap = OfflineRestoreSnapshot.plan(
        bids_root,
        records=records,
        archive_digests={
            "sub-01/meg/sub-01_task-rest_meg.ds/sub-01_task-rest_meg.res4": hashlib.sha256(
                res4_file.read_bytes()
            ).digest(),
        },
    )
    clean = snap.verify(level="hash")
    assert clean.ok
    assert clean.counts["archive_verified"] == 2  # .set annex key + .res4 bytes digest
    assert clean.counts["local_recorded"] == 2  # .fdt companion + .meg4 member

    # Apply same-size byte edits to keyless .fdt and .meg4 directory member.
    _flip_same_size(fdt_file, b"123", b"999")
    _flip_same_size(meg4_file, b"0001", b"0002")

    tampered = snap.verify(level="hash")
    assert not tampered.ok
    corrupted_paths = {r.path for r in tampered.corrupted}
    assert corrupted_paths == {
        "sub-01/eeg/sub-01_task-rest_eeg.fdt",
        "sub-01/meg/sub-01_task-rest_meg.ds/sub-01_task-rest_meg.meg4",
    }


# ---------------------------------------------------------------------------
# 3. Explicit five-way status distinction & error handling
# ---------------------------------------------------------------------------


def test_verification_distinguishes_all_five_statuses(tmp_path: Path) -> None:
    """One report cleanly separates archive_verified, local_recorded, optional_absent, missing_required, hash_mismatch."""
    bids_root, records, dataset_doc = _create_staged_bids_dataset(
        tmp_path, include_inherited_electrodes=False
    )
    snap = OfflineRestoreSnapshot.plan(
        bids_root, records=records, dataset_doc=dataset_doc
    )

    # Delete a required companion (.eeg) -> missing_required.
    eeg_file = next((bids_root / "sub-01" / "ses-01" / "eeg").glob("*_eeg.eeg"))
    eeg_file.unlink()
    # Tamper size of channels.tsv -> hash_mismatch (size mismatch path).
    ch_file = next((bids_root / "sub-01" / "ses-01" / "eeg").glob("*_channels.tsv"))
    ch_file.write_bytes(ch_file.read_bytes() + b"extra")
    # Leave optional absent sidecars (electrodes.tsv, coordsystem.json, events.json) absent.
    # Inject a previously absent optional sidecar -> hash_mismatch (unexpected_present).
    unexpected = (
        bids_root
        / "sub-01"
        / "ses-01"
        / "eeg"
        / "sub-01_ses-01_task-imagery_run-1_events.json"
    )
    unexpected.write_text('{"injected": true}\n', encoding="utf-8")

    report = snap.verify(level="hash")
    assert not report.ok
    assert len(report.archive_verified) == 1
    assert len(report.local_recorded) >= 5
    assert len(report.optional_absent) >= 2
    assert [r.path for r in report.missing_required] == [
        eeg_file.relative_to(bids_root).as_posix()
    ]
    assert {r.path for r in report.corrupted} == {
        ch_file.relative_to(bids_root).as_posix(),
        unexpected.relative_to(bids_root).as_posix(),
    }
    as_dict = report.to_dict()
    assert as_dict["ok"] is False
    assert as_dict["counts"]["missing_required"] == 1
    assert as_dict["counts"]["hash_mismatch"] == 2


def test_offline_restore_validation_and_edge_cases(tmp_path: Path) -> None:
    """Exercise guard clauses: invalid root, empty records, path escape, bad level, dataset arg."""
    with pytest.raises(ValueError, match="does not exist"):
        OfflineRestoreSnapshot.plan(
            tmp_path / "missing", records=[{"bids_relpath": "a"}]
        )

    root = tmp_path / "ds_edge"
    root.mkdir()
    with pytest.raises(ValueError, match="at least one record"):
        OfflineRestoreSnapshot.plan(root, records=[])

    with pytest.raises(ValueError, match="missing both"):
        OfflineRestoreSnapshot.plan(root, records=[{"dataset": "ds_edge"}])

    with pytest.raises(ValueError, match="escapes dataset root"):
        OfflineRestoreSnapshot.plan(
            root, records=[{"dataset": "ds_edge", "bids_relpath": "../escape.edf"}]
        )

    # Empty directory recording + custom manifest path + explicit dataset_root on load.
    empty_dir = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.mefd"
    empty_dir.mkdir(parents=True)
    custom_manifest = tmp_path / "exported_manifest.json"
    snap = OfflineRestoreSnapshot.plan(
        root,
        records=[
            {
                "dataset": "ds_edge",
                "data_name": "ds_edge_empty",
                "bids_relpath": "sub-01/eeg/sub-01_task-rest_eeg.mefd",
                "storage": {"raw_key": "sub-01/eeg/sub-01_task-rest_eeg.mefd"},
            }
        ],
        manifest_path=custom_manifest,
        archive_digests={"sub-01/eeg/sub-01_task-rest_eeg.mefd": ""},
    )
    loaded = OfflineRestoreSnapshot.from_manifest(custom_manifest, dataset_root=root)
    assert loaded.dataset_root == root
    # Explicit manifest outside .eegdash infers parent when dataset_root omitted.
    inferred = OfflineRestoreSnapshot.from_manifest(custom_manifest)
    assert inferred.dataset_root == custom_manifest.parent
    # Empty directory recording is not a regular file -> missing_required.
    rep = loaded.verify(level="hash")
    assert not rep.ok
    assert rep.counts["missing_required"] == 1
    assert snap.status()["total_files"] >= 1

    with pytest.raises(ValueError, match="level must be"):
        loaded.verify(level="bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Catalog parity (>1,000 records): Parquet vs paginated REST
# ---------------------------------------------------------------------------


def test_catalog_parity_over_1000_records_exact_and_drift() -> None:
    """Parquet vs paginated REST parity scales past 1,000 records and catches drift."""
    n_records = 1_405
    pq_df = pd.DataFrame(
        {
            "data_name": [f"on005506_sub-{i:04d}_eeg.set" for i in range(n_records)],
            "dataset": ["on005506"] * n_records,
        }
    )
    # Simulate two REST pages (1,000 + 405) combined by EEGDashAPIClient._paged.
    rest_records = [
        {"data_name": f"on005506_sub-{i:04d}_eeg.set", "dataset": "on005506"}
        for i in range(n_records)
    ]

    exact = compare_catalog_parity(
        pq_df,
        rest_records,
        id_field="data_name",
        query={"dataset": "ds005506"},
        catalog_revision="20261230T002000Z-8895416528",
        parquet_sha256="887807039db93209",
        lock_sha256="887807039db93209",
    )
    assert exact.exact_match
    assert exact.checksum_match is True
    assert exact.parquet_distinct == exact.rest_distinct == n_records
    assert exact.parquet_id_sha256 == exact.rest_id_sha256
    assert exact.to_dict()["exact_match"] is True

    # Drop 2 records from REST (simulating truncated pagination) & add 1 extra + 1 excluded.
    excluded_id = "on005506_sub-0000_eeg.set"
    drifted_rest = [r["data_name"] for r in rest_records[1:-2]] + [
        "on005506_sub-9999_eeg.set"
    ]
    drift = compare_catalog_parity(
        pq_df,
        drifted_rest,
        id_field="data_name",
        exclude_ids=[excluded_id],
    )
    assert not drift.exact_match
    assert drift.checksum_match is None
    assert drift.excluded_ids == (excluded_id,)
    assert drift.only_in_parquet == (
        "on005506_sub-1403_eeg.set",
        "on005506_sub-1404_eeg.set",
    )
    assert drift.only_in_rest == ("on005506_sub-9999_eeg.set",)

    with pytest.raises(KeyError, match="not found in DataFrame"):
        compare_catalog_parity(pq_df, rest_records, id_field="nonexistent_col")


# ---------------------------------------------------------------------------
# 5. Regression tests for adversarial review findings (#1 - #5)
# ---------------------------------------------------------------------------


def test_verify_rejects_missing_digest_or_size_and_worm_key_size_precedence(
    tmp_path: Path,
) -> None:
    """Finding 1: never false-pass missing digest/size; prefer archive key_size; label size verify accurately."""
    root = tmp_path / "ds_f1"
    root.mkdir()
    sample = root / "sample.bin"
    sample.write_bytes(b"0123456789")
    sample_sha = hashlib.sha256(sample.read_bytes()).hexdigest()

    worm_full = root / "worm_full.bin"
    worm_full.write_bytes(b"x" * 999)

    def _snap(files: list[dict]) -> OfflineRestoreSnapshot:
        mpath = root / ".eegdash" / "restore_manifest.json"
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(
            json.dumps({"schema_version": 1, "dataset": "ds_f1", "files": files}),
            encoding="utf-8",
        )
        return OfflineRestoreSnapshot.from_manifest(mpath, dataset_root=root)

    # 1a. level="hash" with no expected digest MUST fail (never return local_recorded/ok=True).
    snap_nodigest = _snap(
        [
            {
                "path": "sample.bin",
                "kind": "sidecar",
                "required": True,
                "staged_present": True,
                "size_bytes": 10,
                "archive_key": None,
                "archive_sha256": None,
                "local_sha256": None,
            }
        ]
    )
    rep_hash = snap_nodigest.verify(level="hash")
    assert not rep_hash.ok
    assert rep_hash.counts["hash_mismatch"] == 1
    assert (
        rep_hash.corrupted[0].detail
        == "no expected digest recorded for hash verification"
    )

    # 1b. level="size" with archive_sha256 ONLY (no key_size):
    # - when size_bytes is None -> must fail hash_mismatch.
    # - when size_bytes matches -> must report local_recorded (NOT archive_verified),
    #   whereas level="hash" verifies archive_sha256 -> archive_verified.
    snap_nosize = _snap(
        [
            {
                "path": "sample.bin",
                "kind": "recording",
                "required": True,
                "staged_present": True,
                "size_bytes": None,
                "archive_key": None,
                "archive_sha256": sample_sha,
                "local_sha256": None,
            }
        ]
    )
    rep_nosize = snap_nosize.verify(level="size")
    assert not rep_nosize.ok
    assert rep_nosize.counts["hash_mismatch"] == 1
    assert (
        rep_nosize.corrupted[0].detail
        == "no expected size recorded for size verification"
    )

    snap_sha_only = _snap(
        [
            {
                "path": "sample.bin",
                "kind": "recording",
                "required": True,
                "staged_present": True,
                "size_bytes": 10,
                "archive_key": None,
                "archive_sha256": sample_sha,
                "local_sha256": sample_sha,
            }
        ]
    )
    rep_size_sha = snap_sha_only.verify(level="size")
    assert rep_size_sha.ok
    assert rep_size_sha.counts["archive_verified"] == 0
    assert rep_size_sha.counts["local_recorded"] == 1
    rep_hash_sha = snap_sha_only.verify(level="hash")
    assert rep_hash_sha.ok
    assert rep_hash_sha.counts["archive_verified"] == 1

    # 1c. Hashless WORM key size (999) beats local size_bytes (10).
    snap_worm_short = _snap(
        [
            {
                "path": "sample.bin",
                "kind": "recording",
                "required": True,
                "staged_present": True,
                "size_bytes": 10,
                "archive_key": "WORM-s999--sample.bin",
                "archive_sha256": None,
                "local_sha256": sample_sha,
            }
        ]
    )
    assert not snap_worm_short.verify(level="size").ok
    assert not snap_worm_short.verify(level="hash").ok

    # Matching 999-byte WORM file: size check verifies upstream key_size (archive_verified),
    # while hash check without local_sha256 rejects (no digest to verify).
    snap_worm_ok = _snap(
        [
            {
                "path": "worm_full.bin",
                "kind": "recording",
                "required": True,
                "staged_present": True,
                "size_bytes": 999,
                "archive_key": "WORM-s999--worm_full.bin",
                "archive_sha256": None,
                "local_sha256": None,
            }
        ]
    )
    rep_worm_size = snap_worm_ok.verify(level="size")
    assert rep_worm_size.ok
    assert rep_worm_size.counts["archive_verified"] == 1
    rep_worm_hash = snap_worm_ok.verify(level="hash")
    assert not rep_worm_hash.ok
    assert rep_worm_hash.counts["hash_mismatch"] == 1


def test_brainvision_pre_bids_header_pointers_fall_back_to_existing_bids_companions(
    tmp_path: Path,
) -> None:
    """Finding 2: pre-BIDS DataFile=/MarkerFile= pointers resolve to existing BIDS companions and reject '.'/'..'."""
    bids_root, records, dataset_doc = _create_staged_bids_dataset(
        tmp_path, include_inherited_electrodes=False
    )
    eeg_dir = bids_root / "sub-01" / "ses-01" / "eeg"
    vhdr_path = next(eeg_dir.glob("*_eeg.vhdr"))
    eeg_path = vhdr_path.with_suffix(".eeg")
    vmrk_path = vhdr_path.with_suffix(".vmrk")

    # Rewrite header pointers to stale pre-BIDS filenames that do NOT exist on disk.
    vhdr_text = (
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "[Common Infos]\n"
        "DataFile=old_subject1.eeg\n"
        "MarkerFile=old_subject1.vmrk\n"
    )
    vhdr_path.write_text(vhdr_text, encoding="utf-8")
    rel_vhdr = vhdr_path.relative_to(bids_root).as_posix()
    records[0]["storage"]["dep_keys"] = []
    records[0]["storage"]["annex_keys"] = {rel_vhdr: _annex_sha256_key(vhdr_path)}

    snap = OfflineRestoreSnapshot.plan(
        bids_root, records=records, dataset_doc=dataset_doc
    )
    tracked_paths = {f["path"] for f in snap.manifest["files"]}
    rel_eeg = eeg_path.relative_to(bids_root).as_posix()
    rel_vmrk = vmrk_path.relative_to(bids_root).as_posix()
    assert rel_eeg in tracked_paths
    assert rel_vmrk in tracked_paths
    assert "sub-01/ses-01/eeg/old_subject1.eeg" not in tracked_paths
    assert "sub-01/ses-01/eeg/old_subject1.vmrk" not in tracked_paths
    assert snap.verify(level="hash").ok

    # Same-size byte flip on the resolved BIDS .eeg companion is detected.
    buf = bytearray(eeg_path.read_bytes())
    buf[0] ^= 0xFF
    eeg_path.write_bytes(bytes(buf))
    tampered = snap.verify(level="hash")
    assert not tampered.ok
    assert [r.path for r in tampered.corrupted] == [rel_eeg]

    # Header with traversal/dot pointers (DataFile=.. / MarkerFile=.) never escapes or crashes.
    vhdr_path.write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "[Common Infos]\nDataFile=..\nMarkerFile=.\n",
        encoding="utf-8",
    )
    records[0]["storage"]["annex_keys"] = {rel_vhdr: _annex_sha256_key(vhdr_path)}
    snap_dots = OfflineRestoreSnapshot.plan(
        bids_root, records=records, dataset_doc=dataset_doc
    )
    assert snap_dots.verify(level="hash").ok


def test_register_entry_upgrades_required_and_size_bytes_on_duplicate_paths(
    tmp_path: Path,
) -> None:
    """Finding 3: duplicate registration upgrades required=True and backfills size_bytes from archive_key."""
    root = tmp_path / "ds_dup"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    raw1 = eeg_dir / "sub-01_task-a_eeg.edf"
    raw2 = eeg_dir / "sub-01_task-b_eeg.edf"
    raw1.write_bytes(b"RAW1")
    raw2.write_bytes(b"RAW2")

    shared_absent_key = "SHA256E-s42--" + ("a" * 64) + ".tsv"
    shared_sha = "b" * 64
    records = [
        {
            "dataset": "ds_dup",
            "data_name": "rec1",
            "bids_relpath": "sub-01/eeg/sub-01_task-a_eeg.edf",
            "storage": {
                "raw_key": "sub-01/eeg/sub-01_task-a_eeg.edf",
                # Registered first WITHOUT key -> required=False, size_bytes=None.
                "dep_keys": ["shared_keyed.tsv", "shared_sha.tsv"],
                "annex_keys": {},
            },
        },
        {
            "dataset": "ds_dup",
            "data_name": "rec2",
            "bids_relpath": "sub-01/eeg/sub-01_task-b_eeg.edf",
            "storage": {
                "raw_key": "sub-01/eeg/sub-01_task-b_eeg.edf",
                # Registered second WITH archive key / archive_sha256 -> must upgrade!
                "dep_keys": ["shared_keyed.tsv", "shared_sha.tsv"],
                "annex_keys": {"shared_keyed.tsv": shared_absent_key},
            },
        },
    ]
    snap = OfflineRestoreSnapshot.plan(
        root,
        records=records,
        archive_digests={"shared_sha.tsv": shared_sha},
    )
    by_path = {f["path"]: f for f in snap.manifest["files"]}
    assert by_path["shared_keyed.tsv"]["required"] is True
    assert by_path["shared_keyed.tsv"]["archive_key"] == shared_absent_key
    assert by_path["shared_keyed.tsv"]["size_bytes"] == 42
    assert by_path["shared_sha.tsv"]["required"] is True
    assert by_path["shared_sha.tsv"]["archive_sha256"] == shared_sha

    # Both upgraded absent files must now be reported as missing_required, not optional_absent.
    rep = snap.verify(level="hash")
    assert not rep.ok
    assert {r.path for r in rep.missing_required} == {
        "shared_keyed.tsv",
        "shared_sha.tsv",
    }


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        (["not", "a", "dict"], "expected JSON object"),
        ({"schema_version": 999, "files": []}, "expected schema_version=1"),
        ({"schema_version": 1, "files": {}}, "'files' must be a list"),
        ({"schema_version": 1, "files": ["bad"]}, "files\\[0\\] must be an object"),
        ({"schema_version": 1, "files": [{}]}, "files\\[0\\] must be an object"),
        (
            {"schema_version": 1, "files": [{"path": "   "}]},
            "files\\[0\\] must be an object",
        ),
    ],
    ids=[
        "non-dict-json",
        "bad-schema-version",
        "non-list-files",
        "non-dict-file-entry",
        "missing-path",
        "blank-path",
    ],
)
def test_from_manifest_rejects_invalid_schema(
    tmp_path: Path, payload: object, match: str
) -> None:
    """Finding 4: from_manifest validates JSON structure, schema_version, and files entries."""
    bad_manifest = tmp_path / "bad_manifest.json"
    bad_manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        OfflineRestoreSnapshot.from_manifest(bad_manifest)


@pytest.mark.parametrize(
    "bad_path",
    ["", "   ", ".", "./", "../escape.edf", "/abs/path.edf"],
    ids=["empty", "whitespace", "dot", "dot-slash", "parent-escape", "absolute"],
)
def test_validate_relpath_rejects_empty_dot_and_escaping_paths(
    tmp_path: Path, bad_path: str
) -> None:
    """Finding 5: empty, dot, absolute, and escaping manifest paths raise ValueError."""
    root = tmp_path / "ds_rel"
    root.mkdir()
    raw = root / "ok.edf"
    raw.write_bytes(b"OK")
    with pytest.raises(ValueError, match="Manifest path"):
        OfflineRestoreSnapshot.plan(
            root,
            records=[
                {
                    "dataset": "ds_rel",
                    "data_name": "ok",
                    "bids_relpath": "ok.edf",
                    "storage": {"raw_key": "ok.edf", "dep_keys": [bad_path]},
                }
            ],
        )
