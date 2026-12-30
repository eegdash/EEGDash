"""Offline unit tests for Issue #600 work-saved benchmark and provenance export."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

_BENCH_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "replication_2026"
    / "bench_600_work_saved.py"
)


def _load_bench_module():
    spec = importlib.util.spec_from_file_location("bench_600_work_saved", _BENCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench_module()


def test_alternating_schedule_and_validation():
    assert bench.build_alternating_schedule(0) == []
    assert bench.build_alternating_schedule(3) == [
        ("moabb_upstream", "eegdash"),
        ("eegdash", "moabb_upstream"),
        ("moabb_upstream", "eegdash"),
    ]
    assert bench.build_alternating_schedule(4)[3] == ("eegdash", "moabb_upstream")
    with pytest.raises(ValueError, match="non-negative"):
        bench.build_alternating_schedule(-1)


def test_aggregate_trial_metrics_cold_and_warm():
    trials = [
        {
            "route": "moabb_upstream",
            "cache_mode": "cold",
            "trial_index": 1,
            "order_position": 1,
            "discovery_s": 0.01,
            "download_s": 6.0,
            "preparation_s": 2.0,
            "evaluation_s": 0.30,
            "total_s": 8.31,
            "bytes_downloaded": 86_578_599,
            "bytes_read_on_disk": 86_578_599,
            "failures": 0,
            "unshimmed_failures": 1,
            "effective_trial_coverage": 1.0,
            "accuracy": 0.684028,
            "balanced_accuracy": 0.684028,
        },
        {
            "route": "moabb_upstream",
            "cache_mode": "cold",
            "trial_index": 2,
            "order_position": 2,
            "discovery_s": 0.03,
            "download_s": 8.0,
            "preparation_s": 2.2,
            "evaluation_s": 0.32,
            "total_s": 10.55,
            "bytes_downloaded": 86_578_599,
            "bytes_read_on_disk": 86_578_599,
            "failures": 0,
            "unshimmed_failures": 0,
            "effective_trial_coverage": 1.0,
            "accuracy": 0.684028,
            "balanced_accuracy": 0.684028,
        },
        {
            "route": "eegdash",
            "cache_mode": "warm",
            "trial_index": 1,
            "order_position": 2,
            "discovery_s": 0.15,
            "download_s": 0.01,
            "preparation_s": 1.1,
            "evaluation_s": 0.31,
            "total_s": 1.57,
            "bytes_downloaded": 0,
            "bytes_read_on_disk": 76_866_912,
            "failures": 0,
            "unshimmed_failures": 0,
            "effective_trial_coverage": 1.0,
            "accuracy": 0.684028,
            "balanced_accuracy": 0.684028,
        },
    ]

    agg = bench.aggregate_trial_metrics(trials)
    mb_cold = agg["cold"]["moabb_upstream"]
    assert mb_cold["n_trials"] == 2
    assert mb_cold["order_positions"] == [1, 2]
    assert mb_cold["stages"]["download_s"]["mean"] == pytest.approx(7.0)
    assert mb_cold["stages"]["download_s"]["std"] == pytest.approx(1.414214, rel=1e-4)
    assert mb_cold["unshimmed_failures_total"] == 1
    assert mb_cold["failures_total"] == 0
    assert mb_cold["bytes_downloaded"]["mean"] == pytest.approx(86_578_599)

    ed_warm = agg["warm"]["eegdash"]
    assert ed_warm["n_trials"] == 1
    assert ed_warm["stages"]["total_s"]["std"] == 0.0
    assert ed_warm["bytes_downloaded"]["mean"] == 0.0
    assert ed_warm["bytes_read_on_disk"]["mean"] == pytest.approx(76_866_912)


def test_sloc_counter_and_glue_code_comparison():
    sample = '''"""Module docstring should not count."""

# Leading comment
import os

x = 1  # inline comment
y = (
    x + 2
)
'''
    assert bench.count_python_sloc(sample) == 5

    comp = bench.compute_glue_code_comparison()
    assert comp["eegdash_sloc"] > 0
    assert comp["moabb_upstream_sloc"] > comp["eegdash_sloc"]
    assert comp["sloc_saved"] == comp["moabb_upstream_sloc"] - comp["eegdash_sloc"]
    assert comp["sloc_reduction_pct"] > 0.0
    assert comp["eegdash_manual_steps"] < comp["moabb_upstream_manual_steps"]
    assert (
        comp["manual_steps_saved"]
        == comp["moabb_upstream_manual_steps"] - comp["eegdash_manual_steps"]
    )
    assert len(comp["eegdash_step_list"]) == comp["eegdash_manual_steps"]
    assert len(comp["moabb_upstream_step_list"]) == comp["moabb_upstream_manual_steps"]


@pytest.mark.parametrize(
    ("overrides", "expected_statuses"),
    [
        (
            {},
            {
                "Channels in loaded Raw": "matched_after_eeg_pick",
                "Samples per run (250 Hz)": "bdf_record_padding",
                "Matched-signal correlation & amplitude parity": "exact_within_bdf_quantization",
                "Labelled trials (0train + 1test)": "exact_match",
                "Legacy .mat artifact flags (excluded cases)": "metadata_asymmetry",
                "MNE >= 1.14 compatibility": "upstream_shim_required",
            },
        ),
        (
            {
                "eeg_channels_exact_order": False,
                "max_abs_signal_diff_v": 1e-5,
                "max_event_sample_shift": 2,
                "moabb_requires_montage_shim": False,
            },
            {
                "Channels in loaded Raw": "mismatch",
                "Matched-signal correlation & amplitude parity": "divergent",
                "Labelled trials (0train + 1test)": "mismatch",
                "MNE >= 1.14 compatibility": "compatible",
            },
        ),
    ],
)
def test_build_discrepancy_table(overrides, expected_statuses):
    base_stats = {
        "expected_trials": 576,
        "eegdash_trials": 576,
        "moabb_trials": 576,
        "eegdash_n_channels": 22,
        "moabb_n_channels": 26,
        "eeg_channels_exact_order": True,
        "eegdash_samples_per_run": 96750,
        "moabb_samples_per_run": 96735,
        "padding_samples_per_run": 15,
        "min_signal_corr": 0.99999999,
        "max_abs_signal_diff_v": 5.96e-12,
        "mean_rms_signal_diff_v": 2.5e-12,
        "max_event_sample_shift": 0,
        "labels_exact_match": True,
        "artifact_flagged_train": 15,
        "artifact_flagged_test": 7,
        "moabb_requires_montage_shim": True,
    }
    base_stats.update(overrides)
    rows = bench.build_discrepancy_table(base_stats)
    by_check = {row["check"]: row for row in rows}
    assert len(rows) == 6
    for check_name, expected_status in expected_statuses.items():
        assert by_check[check_name]["status"] == expected_status
    assert "96.18%" in by_check["Legacy .mat artifact flags (excluded cases)"]["detail"]


@pytest.mark.parametrize(
    ("model_type", "pretraining_datasets", "expected_status", "expected_overlaps"),
    [
        ("from_scratch", None, "none", []),
        ("pretrained", None, "unknown", []),
        ("pretrained", ["ds002718", "TUH-EEG", "Sleep-EDF"], "verified_disjoint", []),
        (
            "pretrained",
            ["TUH-EEG", "BNCI2014-001"],
            "overlap_detected",
            ["BNCI2014-001"],
        ),
        (
            "pretrained",
            ["BCI-IV-2a", "nm000139"],
            "overlap_detected",
            ["BCI-IV-2a", "nm000139"],
        ),
    ],
)
def test_assess_pretraining_overlap(
    model_type, pretraining_datasets, expected_status, expected_overlaps
):
    result = bench.assess_pretraining_overlap(
        "nm000139",
        model_type=model_type,
        pretraining_datasets=pretraining_datasets,
    )
    assert result["status"] == expected_status
    assert result["overlapping_datasets"] == expected_overlaps
    assert result["target_dataset_id"] == "nm000139"


def test_assess_pretraining_overlap_invalid_model_type():
    with pytest.raises(ValueError, match="model_type"):
        bench.assess_pretraining_overlap("nm000139", model_type="hybrid")


def test_input_file_hashes_and_provenance_schema(tmp_path: Path):
    f1 = tmp_path / "nm000139" / "sub-1_ses-0train_run-0_eeg.bdf"
    f1.parent.mkdir(parents=True)
    payload = b"synthetic-eeg-bytes-for-hash-test"
    f1.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()

    hashes = bench.collect_input_file_hashes([f1], root=tmp_path)
    assert hashes == [
        {
            "path": "nm000139/sub-1_ses-0train_run-0_eeg.bdf",
            "bytes": len(payload),
            "sha256": expected_sha,
        }
    ]

    card = bench.build_provenance_card(
        dataset_id="nm000139",
        record_query={"dataset": "nm000139", "subject": "1"},
        record_ids=[
            "nm000139/sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_eeg.bdf"
        ],
        split_ids={
            "train": ["sub-1_ses-0train_run-0"],
            "test": ["sub-1_ses-1test_run-0"],
        },
        input_files={"eegdash_nm000139": hashes, "moabb_bnci2014_001": []},
        evaluation_metrics={"matched_set": {"eegdash_accuracy": 0.684028}},
        compute_summary={"estimated_cost_usd": 0.0, "n_cold_trials_per_route": 3},
        glue_comparison=bench.compute_glue_code_comparison(),
        discrepancy_table=[],
        random_seeds={"numpy_seed": 42, "sklearn_logistic_regression_random_state": 42},
        retrieved_at="2026-12-30T00:00:00+00:00",
    )

    assert card["schema"] == "bci-evaluation-card/0.1"
    assert card["backend"] == "eegdash"
    assert card["dataset_id"] == "nm000139"
    assert card["source"] == "nemar"
    assert card["selected"]["n_records"] == 1
    assert card["selected"]["n_sessions"] == 2
    assert card["selected"]["subjects"] == ["1"]
    assert card["selected"]["split_ids"]["train"] == ["sub-1_ses-0train_run-0"]
    assert card["input_files"]["eegdash_nm000139"][0]["sha256"] == expected_sha
    assert card["pretraining_overlap"]["evaluated_baseline"]["status"] == "none"
    assert (
        card["pretraining_overlap"]["opaque_foundation_model_policy"]["status"]
        == "unknown"
    )
    assert card["random_seeds"]["numpy_seed"] == 42
    assert card["compute"]["estimated_cost_usd"] == 0.0
    assert card["environment"]["python"]
    assert card["hardware"]["accelerator"] == "cpu"

    tool_names = {tool["name"] for tool in card["credits"]["tools"]}
    assert {"EEGDash", "MNE-Python", "MNE-BIDS", "MOABB", "Braindecode"} <= tool_names
    assert card["credits"]["dataset"]["eegdash_dataset_id"] == "nm000139"
    assert card["credits"]["dataset"]["moabb_dataset_class"] == "BNCI2014_001"
