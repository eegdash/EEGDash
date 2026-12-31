"""Offline unit tests for Issue #571 ICLR 2027 Hall of Fame audit artifacts."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "scripts" / "iclr_2027"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import verify_571_hall_of_fame as audit  # noqa: E402

AUDIT_JSON_PATH = REPO_ROOT / "docs/iclr_2027/issue_571_hall_of_fame_audit.json"
AUDIT_MD_PATH = REPO_ROOT / "docs/iclr_2027/issue_571_hall_of_fame_audit.md"


@pytest.fixture(scope="module")
def audit_payload() -> dict:
    """Load the committed Issue #571 JSON audit artifact."""
    assert AUDIT_JSON_PATH.exists(), f"Missing audit JSON: {AUDIT_JSON_PATH}"
    return json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))


def test_committed_audit_schema_all_eight_issues(audit_payload: dict) -> None:
    """Committed JSON satisfies schema and covers issues #563-#570 under #571."""
    errors = audit.validate_audit_schema(audit_payload)
    assert errors == []
    assert audit_payload["tracker_issue"] == 571
    assert audit_payload["summary"]["total_curated_papers"] == 8
    issue_numbers = [item["issue_number"] for item in audit_payload["issues"]]
    assert issue_numbers == list(range(563, 571))

    by_num = {item["issue_number"]: item for item in audit_payload["issues"]}

    # Verify STRUM (#564) recorded live NEMAR & real signal probe results
    strum = by_num[564]
    assert strum["strum_nemar_audit"]["dataset_id"] == "nm000284"
    assert strum["strum_nemar_audit"]["subjects_count"] == 66
    assert strum["strum_nemar_audit"]["records_json_count"] >= 1000
    assert strum["strum_signal_probe"]["ok"] is True
    assert strum["strum_signal_probe"]["all_finite"] is True
    assert strum["strum_signal_probe"]["sfreq_hz"] == 512.0

    # Verify IESSEEG (#563) covers both HF datasets and all 3 MIT repos
    iesseeg = by_num[563]
    hf_ids = [d["repo_id"] for d in iesseeg["iesseeg_hf_datasets"]]
    assert "roychowdhuryresearch/IESSEEG" in hf_ids
    assert "Capur/IESSEEG" in hf_ids
    assert len(iesseeg["repositories"]) == 3
    assert all(r["license"] == "MIT" and r["head_sha"] for r in iesseeg["repositories"])

    # Verify PhysioTRACE (#566), Beyond Accuracy (#568), NWB-Boredom (#570)
    for num in (566, 568, 570):
        item = by_num[num]
        assert item["readiness"]["status"] == "protocol_interop_ready"
        assert item["repositories"] and item["repositories"][0]["license"] == "MIT"
        assert item["repositories"][0]["head_sha"]


def test_markdown_rendering_is_deterministic_and_synced(
    audit_payload: dict, tmp_path: Path
) -> None:
    """Markdown rendering is deterministic and matches the committed file."""
    first = audit.render_markdown_report(audit_payload)
    second = audit.render_markdown_report(audit_payload)
    assert first == second
    assert AUDIT_MD_PATH.exists(), f"Missing audit Markdown: {AUDIT_MD_PATH}"
    committed_md = AUDIT_MD_PATH.read_text(encoding="utf-8")
    assert committed_md == first

    # CLI --render-only reproduces identical Markdown offline
    out_md = tmp_path / "rendered.md"
    rc = audit.main(
        [
            "--render-only",
            str(AUDIT_JSON_PATH),
            "--write",
            "--md-out",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_md.read_text(encoding="utf-8") == committed_md


@pytest.mark.parametrize(
    ("mutator_name", "expected_fragment"),
    [
        ("drop_issues_key", "Missing top-level key: issues"),
        ("wrong_tracker", "Expected tracker_issue=571"),
        ("drop_one_issue", "Expected sorted issues"),
        ("invalid_status", "invalid readiness status"),
        ("drop_strum_probe", "Issue #564 missing 'strum_signal_probe'"),
        ("drop_iesseeg_hf", "Issue #563 missing 'iesseeg_hf_datasets'"),
    ],
)
def test_validate_audit_schema_rejects_broken_payloads(
    audit_payload: dict, mutator_name: str, expected_fragment: str
) -> None:
    """Schema validator catches structural regressions."""
    broken = copy.deepcopy(audit_payload)
    if mutator_name == "drop_issues_key":
        del broken["issues"]
    elif mutator_name == "wrong_tracker":
        broken["tracker_issue"] = 999
    elif mutator_name == "drop_one_issue":
        broken["issues"] = [i for i in broken["issues"] if i["issue_number"] != 565]
    elif mutator_name == "invalid_status":
        broken["issues"][0]["readiness"]["status"] = "bogus_status"
    elif mutator_name == "drop_strum_probe":
        for item in broken["issues"]:
            if item["issue_number"] == 564:
                del item["strum_signal_probe"]
    elif mutator_name == "drop_iesseeg_hf":
        for item in broken["issues"]:
            if item["issue_number"] == 563:
                del item["iesseeg_hf_datasets"]

    errors = audit.validate_audit_schema(broken)
    assert any(expected_fragment in err for err in errors)


@pytest.mark.parametrize(
    ("kwargs", "expected_status"),
    [
        (
            {
                "category": "open_eeg_dataset",
                "has_public_data": True,
                "has_public_code": False,
                "gated": False,
                "license_spdx": "CC-BY-4.0",
                "has_bids_description": True,
                "bids_version": "1.9.0",
                "has_eeg_files": True,
                "has_eegdash_fetcher": True,
                "catalog_indexed": True,
            },
            "indexed",
        ),
        (
            {
                "category": "open_eeg_dataset",
                "has_public_data": True,
                "has_public_code": False,
                "gated": False,
                "license_spdx": "CC BY-SA 4.0",
                "has_bids_description": True,
                "bids_version": "1.10.0",
                "has_eeg_files": True,
                "has_eegdash_fetcher": True,
                "catalog_indexed": False,
            },
            "ready_for_ingestion",
        ),
        (
            {
                "category": "open_eeg_dataset",
                "has_public_data": True,
                "has_public_code": True,
                "gated": False,
                "license_spdx": "CC-BY-4.0",
                "has_bids_description": True,
                "bids_version": "1.9.0",
                "has_eeg_files": True,
                "has_eegdash_fetcher": False,
                "catalog_indexed": False,
            },
            "needs_fetcher_adapter",
        ),
        (
            {
                "category": "open_eeg_dataset",
                "has_public_data": True,
                "has_public_code": False,
                "gated": True,
                "license_spdx": "CC-BY-4.0",
                "has_bids_description": True,
                "bids_version": "1.9.0",
                "has_eeg_files": True,
                "has_eegdash_fetcher": True,
                "catalog_indexed": False,
            },
            "blocked_access_or_format",
        ),
        (
            {
                "category": "open_eeg_dataset",
                "has_public_data": False,
                "has_public_code": False,
                "gated": False,
                "license_spdx": None,
                "has_bids_description": False,
                "bids_version": None,
                "has_eeg_files": False,
                "has_eegdash_fetcher": False,
                "catalog_indexed": False,
            },
            "blocked_awaiting_release",
        ),
        (
            {
                "category": "auditing_evaluation_benchmark",
                "has_public_data": False,
                "has_public_code": True,
                "gated": False,
                "license_spdx": "MIT",
                "has_bids_description": False,
                "bids_version": None,
                "has_eeg_files": False,
                "has_eegdash_fetcher": True,
                "catalog_indexed": False,
            },
            "protocol_interop_ready",
        ),
        (
            {
                "category": "auditing_evaluation_benchmark",
                "has_public_data": False,
                "has_public_code": False,
                "gated": False,
                "license_spdx": None,
                "has_bids_description": False,
                "bids_version": None,
                "has_eeg_files": False,
                "has_eegdash_fetcher": False,
                "catalog_indexed": False,
            },
            "blocked_awaiting_release",
        ),
        (
            {
                "category": "auditing_evaluation_benchmark",
                "has_public_data": False,
                "has_public_code": True,
                "gated": False,
                "license_spdx": "Proprietary",
                "has_bids_description": False,
                "bids_version": None,
                "has_eeg_files": False,
                "has_eegdash_fetcher": False,
                "catalog_indexed": False,
            },
            "blocked_access_or_format",
        ),
    ],
)
def test_classify_bids_readiness(kwargs: dict, expected_status: str) -> None:
    """BIDS readiness classifier maps dataset and benchmark states accurately."""
    result = audit.classify_bids_readiness(**kwargs)
    assert result["status"] == expected_status
    assert 0 <= result["readiness_score"] <= 100
    assert result["required_actions"]


def test_parse_strum_nemar_metadata_detects_schema_and_catalog_gaps() -> None:
    """STRUM parser summarizes recordings and flags neuroschema 0.6.2 & catalog gaps."""
    meta = {
        "dataset_id": "nm000284",
        "name": "STRUM",
        "schema_version": "0.6.2",
        "license": "CC BY-SA 4.0",
        "anonymous": True,
        "recording_modality": ["EEG", "EMG"],
        "datatypes": ["eeg", "emg"],
        "tasks": ["blockA", "lull"],
        "sessions_count": 33,
        "demographics": {"subjects_count": 66},
        "data_summary": {
            "total_files": 14922,
            "size_bytes": 550239019072,
            "size_human": "512 GB",
            "recording_count": 1166,
            "recordings_unavailable": 1094,
        },
        "signal_defaults": {"sampling_frequency": 512, "channel_system": "biosemi"},
        "provenance": {"latest_snapshot": "v1.0.1", "publish_date": "2026-09-28"},
        "external_links": {"dataset_doi": None},
        "extensions": {"nemar": {"recordings_measured": 72}},
    }
    records = [
        {
            "modality": "EEG",
            "datatype": "eeg",
            "file_extension": ".bdf",
            "entities": {"subject": "001", "task": "blockA"},
            "signal_summary": {"nchans": 238, "recording_duration": 1800.0},
            "signal_properties": {"sampling_frequency": 512.0},
        },
        {
            "modality": "EMG",
            "datatype": "emg",
            "file_extension": ".bdf",
            "entities": {"subject": "002", "task": "lull"},
            "signal_summary": {"nchans": 43, "recording_duration": 1800.0},
            "signal_properties": {"sampling_frequency": 2048.0},
        },
    ]
    probe = {
        "in_package_csv": False,
        "in_live_snapshot": False,
        "eegdash_find_count": 0,
    }
    parsed = audit.parse_strum_nemar_metadata(meta, records, probe)
    assert parsed["license"] == "CC-BY-SA-4.0"
    assert parsed["nemar_backend_compatible"] is False
    assert parsed["records_by_datatype"] == {"eeg": 1, "emg": 1}
    assert parsed["sampling_frequencies_hz"] == {"2048.0": 1, "512.0": 1}
    assert parsed["channel_counts_by_datatype"] == {"eeg:238": 1, "emg:43": 1}
    assert parsed["total_records_duration_hours"] == 1.0
    assert any("0.6.2" in g for g in parsed["catalog_gaps"])
    assert any("dataset_summary.csv" in g for g in parsed["catalog_gaps"])

    # Compatible 0.4.x neuroschema should flip nemar_backend_compatible to True
    meta_v4 = {**meta, "schema_version": "0.4.3", "anonymous": False}
    parsed_v4 = audit.parse_strum_nemar_metadata(
        meta_v4,
        records,
        {"in_package_csv": True, "in_live_snapshot": True, "eegdash_find_count": 2},
    )
    assert parsed_v4["nemar_backend_compatible"] is True


def test_parse_iesseeg_hf_metadata_v1_bom_and_v1_1_subsets() -> None:
    """IESSEEG parser handles UTF-8 BOM v1.0 TSVs and v1.1 recordings/validator files."""
    api_meta = {
        "sha": "abc123def456",
        "lastModified": "2026-09-27T07:54:49.000Z",
        "private": False,
        "gated": False,
        "downloads": 5872,
        "siblings": [
            {"rfilename": "dataset_description.json"},
            {"rfilename": "derivatives/splits/case_control/train_A.txt"},
            {"rfilename": "sub-000/ses-01/eeg/sub-000_ses-01_task-awake_run-1_eeg.edf"},
            {
                "rfilename": "sub-000/ses-01/eeg/sub-000_ses-01_task-awake_run-1_eeg.json"
            },
            {
                "rfilename": "sub-000/ses-01/eeg/sub-000_ses-01_task-awake_run-1_channels.tsv"
            },
        ],
    }
    desc = {
        "BIDSVersion": "1.9.0",
        "License": "CC-BY-4.0",
        "DatasetVersion": "1.1",
        "DatasetDOI": "To be updated",
    }
    participants_tsv = "\ufeffparticipant_id\tgroup\nsub-000\tcase\nsub-001\tcontrol\n"
    channels_tsv = "\ufeffname\ttype\nFp1\tEEG\nFp2\tEEG\nECG1\tECG\n"
    recordings_tsv = (
        "recording_id\tparticipant_id\tsubset\tvisit\tduration_seconds\n"
        "r1\tsub-000\toriginal_long\tPRE\t3600.0\n"
        "r2\tsub-001\tclinician_selected\tCONTROL\t1800.0\n"
    )
    bids_val = {"validator": "bids-validator 3.0.2", "errors": 0, "warnings": 12}

    parsed = audit.parse_iesseeg_hf_metadata(
        repo_id="Capur/IESSEEG",
        api_meta=api_meta,
        dataset_description=desc,
        participants_tsv=participants_tsv,
        sample_eeg_json={"SamplingFrequency": 200.0, "EEGChannelCount": 21},
        sample_channels_tsv=channels_tsv,
        recordings_tsv=recordings_tsv,
        bids_validation=bids_val,
    )
    assert parsed["total_files"] == 5
    assert parsed["edf_files"] == 1
    assert parsed["participants_tsv_count"] == 2
    assert parsed["has_utf8_bom_tsv"] is True
    assert parsed["sample_channel_types"] == {"ECG": 1, "EEG": 2}
    assert parsed["recording_subsets"] == {"clinician_selected": 1, "original_long": 1}
    assert parsed["original_long_duration_hours"] == 1.0
    assert parsed["total_duration_hours"] == 1.5
    assert parsed["bids_validator"]["errors"] == 0
    assert any("UTF-8 BOM" in n for n in parsed["ingestion_notes"])
    assert any("DatasetDOI" in n for n in parsed["ingestion_notes"])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("MIT License\nPermission is hereby granted, free of charge", "MIT"),
        ("Apache License\nVersion 2.0, January 2004", "Apache-2.0"),
        ("Creative Commons Attribution 4.0 International", "CC-BY-4.0"),
        ("Creative Commons Attribution-ShareAlike 4.0", "CC-BY-SA-4.0"),
        ("", "Unknown"),
    ],
)
def test_detect_license_from_text(text: str, expected: str) -> None:
    """License text classifier normalizes common SPDX licenses."""
    assert audit.detect_license_from_text(text) == expected


def test_match_catalog_overlap_finds_and_sorts_matches() -> None:
    """Catalog overlap matcher reports matched and unmatched benchmarks."""
    catalog = [
        {
            "dataset": "on004362",
            "dataset_title": "EEG Motor Movement/Imagery Dataset",
            "source": "nemar",
            "n_subjects": 109,
            "n_records": 1526,
        },
        {
            "dataset": "nm000181",
            "dataset_title": "NMT: Neurodiagnostic Montage Template Scalp EEG",
            "source": "nemar",
            "n_subjects": 2417,
            "n_records": 2417,
        },
    ]
    specs = [
        {"benchmark": "EEGMMIDB", "keywords": ("on004362",), "modality": "eeg"},
        {"benchmark": "MissingECG", "keywords": ("ptb-xl",), "modality": "ecg"},
    ]
    overlap = audit.match_catalog_overlap(specs, catalog)
    assert overlap[0]["matched"] is True
    assert overlap[0]["eegdash_matches"][0]["dataset"] == "on004362"
    assert overlap[1]["matched"] is False
    assert overlap[1]["eegdash_matches"] == []
