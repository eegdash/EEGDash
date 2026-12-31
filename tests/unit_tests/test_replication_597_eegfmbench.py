"""Offline unit and regression tests for Issue #597 (EEG-FM-Bench BCI IV-2a)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.replication_2026.repro_icml_597_eegfmbench import (
    AvgPoolClassificationHead,
    assign_subject_split,
    audit_block_trial_counts,
    compare_indexing_offset,
    compute_cue_timing,
    compute_waveform_parity,
    evaluate_equivalence,
    parse_args,
    resolve_cache_dirs,
    select_cohort_mask,
    write_json_atomic,
)


@pytest.mark.parametrize(
    ("block_counts", "expected_total", "expected_range3", "expected_dropped"),
    [
        # Standard BNCI 2014-001 file (17 of 18 files): 3 EOG + 6 MI blocks.
        ([0, 0, 0, 48, 48, 48, 48, 48, 48], 288, 288, 0),
        # A04T.mat: only 1 EOG block + 6 MI blocks -> blocks 1 & 2 dropped.
        ([0, 48, 48, 48, 48, 48, 48], 288, 192, 96),
        # Edge case: no EOG prefix at all.
        ([48, 48, 48, 48], 192, 48, 144),
    ],
)
def test_audit_block_trial_counts_detects_a04t_drop(
    block_counts: list[int],
    expected_total: int,
    expected_range3: int,
    expected_dropped: int,
) -> None:
    """Verify hardcoded ``range(3, num)`` drops 96 trials on A04T's 7-block layout."""
    res = audit_block_trial_counts(block_counts, skip_prefix=3)
    assert res["total_trials"] == expected_total
    assert res["range_skip_trials"] == expected_range3
    assert res["dropped_trials"] == expected_dropped
    if expected_dropped == 96:
        assert res["dropped_block_indices"] == [1, 2]
        assert res["kept_block_indices"] == [3, 4, 5, 6]


def test_full_18_file_cohort_reproduces_5184_vs_5088_split_totals() -> None:
    """Reproduce exact 2,880 -> 2,784 train drop while val/test stay 1,152/1,152."""
    split_full = {"train": 0, "valid": 0, "test": 0}
    split_range3 = {"train": 0, "valid": 0, "test": 0}

    for subject in range(1, 10):
        split = assign_subject_split(subject)
        for session_code in ("T", "E"):
            if subject == 4 and session_code == "T":
                counts = [0, 48, 48, 48, 48, 48, 48]
            else:
                counts = [0, 0, 0, 48, 48, 48, 48, 48, 48]
            audit = audit_block_trial_counts(counts, skip_prefix=3)
            split_full[split] += audit["total_trials"]
            split_range3[split] += audit["range_skip_trials"]

    assert split_full == {"train": 2880, "valid": 1152, "test": 1152}
    assert split_range3 == {"train": 2784, "valid": 1152, "test": 1152}
    assert sum(split_full.values()) == 5184
    assert sum(split_range3.values()) == 5088


def test_select_cohort_mask_drops_exact_sub4_train_runs_0_and_1() -> None:
    """Verify matched_5088 mask removes exactly sub-4 ses-0train run-0 and run-1."""
    subjects = []
    sessions = []
    runs = []
    splits = []
    labels = []
    for sub in range(1, 10):
        split = assign_subject_split(sub)
        for ses in ("0train", "1test"):
            for run in range(6):
                for cls in range(4):
                    for _ in range(12):
                        subjects.append(sub)
                        sessions.append(ses)
                        runs.append(run)
                        splits.append(split)
                        labels.append(cls)

    subjects_arr = np.array(subjects)
    sessions_arr = np.array(sessions, dtype=object)
    runs_arr = np.array(runs)
    splits_arr = np.array(splits, dtype=object)
    labels_arr = np.array(labels)

    full_mask = select_cohort_mask(subjects_arr, sessions_arr, runs_arr, cohort="full")
    matched_mask = select_cohort_mask(
        subjects_arr, sessions_arr, runs_arr, cohort="matched_5088"
    )

    assert int(full_mask.sum()) == 5184
    assert int(matched_mask.sum()) == 5088

    dropped = ~matched_mask
    assert int(dropped.sum()) == 96
    assert set(subjects_arr[dropped].tolist()) == {4}
    assert set(sessions_arr[dropped].tolist()) == {"0train"}
    assert set(runs_arr[dropped].tolist()) == {0, 1}
    # Balanced across all 4 classes: 24 trials dropped per class (12/class per run).
    assert np.bincount(labels_arr[dropped], minlength=4).tolist() == [24, 24, 24, 24]
    # Train drops from 2,880 to 2,784; val and test are completely unchanged.
    assert int(np.sum(splits_arr[matched_mask] == "train")) == 2784
    assert int(np.sum(splits_arr[matched_mask] == "valid")) == 1152
    assert int(np.sum(splits_arr[matched_mask] == "test")) == 1152


def test_compute_cue_timing_and_1based_vs_0based_offset() -> None:
    """Check 0-based cue timing and the +1 sample (+4 ms) 1-based offset."""
    mat_trials_1based = np.array([251, 2254, 4172, 6124, 8132], dtype=np.int64)

    t0 = compute_cue_timing(mat_trials_1based, sfreq=250.0, zero_based=True)
    t1 = compute_cue_timing(mat_trials_1based, sfreq=250.0, zero_based=False)

    np.testing.assert_array_equal(
        t0["trial_start_samples"], np.array([250, 2253, 4171, 6123, 8131])
    )
    np.testing.assert_array_equal(
        t0["cue_samples"], np.array([750, 2753, 4671, 6623, 8631])
    )
    np.testing.assert_allclose(
        t0["cue_onset_sec"], np.array([3.0, 11.012, 18.684, 26.492, 34.524])
    )
    np.testing.assert_array_equal(t1["cue_samples"] - t0["cue_samples"], 1)

    offset = compare_indexing_offset(mat_trials_1based)
    assert offset["raw_sample_diff_min"] == 1
    assert offset["raw_sample_diff_max"] == 1
    assert offset["time_diff_ms"] == pytest.approx(4.0)
    assert (
        1 <= offset["resampled_pts_diff_min"] <= offset["resampled_pts_diff_max"] <= 2
    )


@pytest.mark.parametrize(
    ("subject", "expected"),
    [(1, "train"), (5, "train"), (6, "valid"), (7, "valid"), (8, "test"), (9, "test")],
)
def test_assign_subject_split_valid(subject: int, expected: str) -> None:
    """Verify EEG-FM-Bench subject split boundaries."""
    assert assign_subject_split(subject) == expected


@pytest.mark.parametrize("bad_subject", [0, 10, -1])
def test_assign_subject_split_invalid_raises(bad_subject: int) -> None:
    """Verify out-of-range subject IDs raise ValueError."""
    with pytest.raises(ValueError, match="Subject must be in 1..9"):
        assign_subject_split(bad_subject)


def test_evaluate_equivalence_pass_and_fail_cases() -> None:
    """Verify paired equivalence statistics, sample std (ddof=1), and tolerance gate."""
    a = [44.0, 45.0, 43.0, 46.0, 42.0]
    b_close = [44.2, 44.8, 43.3, 45.9, 42.1]
    b_shifted = [x + 3.5 for x in a]

    eq_pass = evaluate_equivalence(a, b_close, tolerance_pp=2.0)
    assert eq_pass["within_mean_tolerance"] is True
    assert eq_pass["mean_a"] == pytest.approx(44.0)
    assert eq_pass["std_a"] == pytest.approx(np.std(a, ddof=1))
    assert eq_pass["max_abs_seed_diff"] == pytest.approx(0.3)

    eq_fail = evaluate_equivalence(a, b_shifted, tolerance_pp=2.0)
    assert eq_fail["within_mean_tolerance"] is False
    assert eq_fail["mean_diff_b_minus_a"] == pytest.approx(3.5)
    assert eq_fail["std_diff"] == pytest.approx(0.0)
    assert eq_fail["paired_p_value"] == pytest.approx(0.0)


def test_avg_pool_classification_head_output_shape() -> None:
    """Verify EEG-FM-Bench AvgPoolClassificationHead maps (B, 31, 4, 512) -> (B, 4)."""
    head = AvgPoolClassificationHead(
        embed_dim=512, hidden_dims=(128,), n_class=4, dropout=0.3
    )
    tokens = torch.randn(3, 31, 4, 512)
    logits = head(tokens)
    assert logits.shape == (3, 4)


def test_compute_waveform_parity_matches_exact_and_shifted_signals() -> None:
    """Verify chunked 3D waveform parity agrees with exact correlation and RMS."""
    rng = np.random.default_rng(123)
    sig_a = rng.standard_normal((10, 4, 64)).astype(np.float32)
    sig_b = sig_a + np.float32(1e-5)

    same = compute_waveform_parity(sig_a, sig_b, chunk_size=3)
    assert same["corr"] == pytest.approx(1.0, abs=1e-7)
    assert same["rms_diff_uv"] == pytest.approx(1e-5, rel=1e-2)
    assert same["max_abs_diff_uv"] == pytest.approx(1e-5, rel=1e-2)

    shifted = np.roll(sig_a, shift=-1, axis=-1)
    diff = compute_waveform_parity(sig_a, shifted, chunk_size=3)
    assert diff["corr"] < 0.2
    assert diff["rms_diff_uv"] > 1.0


def test_parse_args_uses_portable_none_cache_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify CLI cache defaults are portable None and respect env overrides."""
    args = parse_args([])
    assert args.eegdash_cache_dir is None
    assert args.mne_data_dir is None

    eegdash_dir = tmp_path / "eegdash_cache"
    mne_dir = tmp_path / "mne_cache"
    monkeypatch.setenv("EEGDASH_CACHE_DIR", str(eegdash_dir))
    monkeypatch.setenv("MNE_DATA", str(mne_dir))
    resolved_eegdash, resolved_mne = resolve_cache_dirs(
        args.eegdash_cache_dir, args.mne_data_dir
    )
    assert resolved_eegdash == eegdash_dir.resolve()
    assert resolved_mne == mne_dir


def test_write_json_atomic_writes_and_preserves_prior_on_error(tmp_path: Path) -> None:
    """Verify atomic JSON writes leave no temp files and protect prior state."""
    target = tmp_path / "nested" / "results.json"
    write_json_atomic(target, {"ok": True, "count": 5088})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "ok": True,
        "count": 5088,
    }
    assert list(target.parent.glob("*.tmp")) == []

    # Serialization failure must not corrupt or overwrite the prior readable file.
    with pytest.raises(TypeError):
        write_json_atomic(target, {"bad": object()})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "ok": True,
        "count": 5088,
    }
    assert list(target.parent.glob("*.tmp")) == []
