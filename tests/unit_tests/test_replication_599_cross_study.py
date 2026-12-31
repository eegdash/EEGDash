"""Offline unit and regression tests for Issue #599 cross-study transfer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import torch

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "replication_2026"
    / "repro_599_cross_study_transfer.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "repro_599_cross_study_transfer", _SCRIPT_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
repro599 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = repro599
_SPEC.loader.exec_module(repro599)


def _make_synthetic_raw(
    ch_names: list[str],
    sfreq: float,
    data: np.ndarray,
) -> mne.io.RawArray:
    """Build a synthetic MNE RawArray with EEG channels in volts."""
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    return mne.io.RawArray(data, info, verbose=False)


def test_channel_alignment_and_unit_verification():
    """Channels are reordered to exact BCI IV-2a order and non-volt units fail."""
    rng = np.random.default_rng(0)
    extra = ["Fp1", "AF7", "O1", "O2"]
    shuffled = list(reversed(repro599.CANONICAL_CHANNELS)) + extra
    data = rng.normal(0.0, 5e-6, size=(len(shuffled), 512))
    raw = _make_synthetic_raw(shuffled, sfreq=256.0, data=data)

    aligned = repro599.align_raw_channels_and_verify_units(raw)
    assert list(aligned.ch_names) == list(repro599.CANONICAL_CHANNELS)
    # Verify data followed the channel reordering rather than staying positional.
    fz_orig_idx = shuffled.index("Fz")
    np.testing.assert_allclose(aligned.get_data()[0], data[fz_orig_idx])

    # Missing canonical channel must fail loudly.
    raw_missing = raw.copy().drop_channels(["POz"])
    with pytest.raises(ValueError, match="missing required canonical channels"):
        repro599.align_raw_channels_and_verify_units(raw_missing)

    # Non-volt unit must fail loudly.
    raw_bad_unit = aligned.copy()
    raw_bad_unit.info["chs"][0]["unit"] = 999
    with pytest.raises(ValueError, match="not stored in volts"):
        repro599.align_raw_channels_and_verify_units(raw_bad_unit)


def test_opposite_hand_label_canonicalization():
    """Local numeric code 2 maps to left_hand in nm000139 and right_hand in nm000245."""
    ev_bci = pd.DataFrame(
        {
            "onset": [1.0, 9.0, 17.0, 25.0],
            "duration": [4.0, 4.0, 4.0, 4.0],
            "trial_type": ["feet", "left_hand", "right_hand", "tongue"],
            "value": [1, 2, 3, 4],
        }
    )
    ev_cho = pd.DataFrame(
        {
            "onset": [2.0, 9.0],
            "duration": [3.0, 3.0],
            "trial_type": ["left_hand", "right_hand"],
            "value": [1, 2],
        }
    )

    canon_bci = repro599.canonicalize_events_table(ev_bci, repro599.DATASET_BCI2A)
    canon_cho = repro599.canonicalize_events_table(ev_cho, repro599.DATASET_CHO2017)

    # Code 2 is left_hand (target=0) in nm000139, right_hand (target=1) in nm000245.
    assert list(canon_bci["trial_type"]) == ["left_hand", "right_hand"]
    assert list(canon_bci["value"]) == [2, 3]
    assert list(canon_bci["target"]) == [0, 1]

    assert list(canon_cho["trial_type"]) == ["left_hand", "right_hand"]
    assert list(canon_cho["value"]) == [1, 2]
    assert list(canon_cho["target"]) == [0, 1]

    # Contradictory (value, trial_type) swap must raise immediately.
    swapped = ev_cho.copy()
    swapped.loc[0, "value"] = 2
    with pytest.raises(ValueError, match="unexpected"):
        repro599.canonicalize_events_table(swapped, repro599.DATASET_CHO2017)


def test_discontinuity_guard_prevents_ringing_and_rejects_corrupted_trial():
    """Cho2017 zero-padding & step jumps are segmented before filtering; interior jumps drop the trial."""
    rng = np.random.default_rng(7)
    sfreq = 512.0
    n_ch = len(repro599.CANONICAL_CHANNELS)
    trial_samples = int(7.0 * sfreq)  # 3584 samples per 7s trial
    pad_samples = 500

    # Build 2 left_hand trials (+5 mV DC offset) + 500-sample flat zero pad
    # + 2 right_hand trials (+20 mV DC offset), mimicking Cho2017 (moabb#1340).
    left_block = rng.normal(0.0, 5e-6, size=(n_ch, 2 * trial_samples)) + 5e-3
    zero_pad = np.full((n_ch, pad_samples), -2.38e-9)
    right_block = rng.normal(0.0, 5e-6, size=(n_ch, 2 * trial_samples)) + 20e-3

    # Inject a huge interior step jump inside trial 3 (right_hand #2) right at
    # cue + 2.0 s (inside the [1, 3) s epoch window).
    corrupt_offset = trial_samples + int(4.0 * sfreq)  # 2s cue + 2s = 4s into trial
    right_block[:, corrupt_offset:] += 10e-3

    full_data = np.hstack([left_block, zero_pad, right_block])
    raw = _make_synthetic_raw(
        list(repro599.CANONICAL_CHANNELS), sfreq=sfreq, data=full_data
    )

    onsets = [
        2.0,
        9.0,
        (2 * trial_samples + pad_samples) / sfreq + 2.0,
        (3 * trial_samples + pad_samples) / sfreq + 2.0,
    ]
    events_df = pd.DataFrame(
        {
            "onset": onsets,
            "duration": [3.0, 3.0, 3.0, 3.0],
            "trial_type": ["left_hand", "left_hand", "right_hand", "right_hand"],
            "value": [1, 1, 2, 2],
        }
    )

    X, y, meta, audit = repro599.preprocess_recording_to_epochs(
        raw=raw,
        events_df=events_df,
        dataset_id=repro599.DATASET_CHO2017,
        subject="1",
        session="0",
        run="0",
        bidspath="nm000245/sub-1/ses-0/eeg/sub-1_ses-0_task-imagery_run-0_eeg.bdf",
    )

    assert audit.n_flat_spans == 1
    assert audit.flat_samples_total == pad_samples
    assert audit.concatenated_trials_detected is True
    assert audit.eligible_lr_events == 4
    # Trials 0, 1, 2 survive cleanly; trial 3 is excluded due to interior step jump.
    assert audit.retained_epochs == 3
    assert audit.excluded_epochs == 1
    assert (
        audit.exclusion_reasons.get("discontinuity_or_padding_within_filter_guard", 0)
        == 1
    )
    assert X.shape == (3, 22, 256)
    assert list(y) == [0, 0, 1]
    assert list(meta.index) == [0, 1, 2]
    # Average reference invariant: mean across 22 channels at every timepoint is ~0.
    np.testing.assert_allclose(X.mean(axis=1), 0.0, atol=1e-6)
    # No giant ringing from the 20 mV jump across the zero pad (< 50 uV max).
    assert float(np.max(np.abs(X)) * 1e6) < 50.0


def test_bci2a_continuous_run_with_bad_acq_skip_annotation():
    """Continuous 250 Hz BCI IV-2a run drops non-hand events and BAD_ACQ_SKIP-overlapped trials."""
    rng = np.random.default_rng(11)
    sfreq = 250.0
    n_ch = len(repro599.CANONICAL_CHANNELS)
    n_times = int(40.0 * sfreq)
    data = rng.normal(0.0, 4e-6, size=(n_ch, n_times))
    raw = _make_synthetic_raw(list(repro599.CANONICAL_CHANNELS), sfreq=sfreq, data=data)
    raw.set_annotations(
        mne.Annotations(onset=[35.5], duration=[1.0], description=["BAD_ACQ_SKIP"])
    )

    events_df = pd.DataFrame(
        {
            "onset": [2.0, 10.0, 18.0, 26.0, 33.0],
            "duration": [4.0, 4.0, 4.0, 4.0, 4.0],
            "trial_type": ["feet", "left_hand", "right_hand", "tongue", "left_hand"],
            "value": [1, 2, 3, 4, 2],
        }
    )

    X, y, meta, audit = repro599.preprocess_recording_to_epochs(
        raw=raw,
        events_df=events_df,
        dataset_id=repro599.DATASET_BCI2A,
        subject="1",
        session="0train",
        run="0",
        bidspath="nm000139/sub-1/ses-0train/eeg/sub-1_ses-0train_task-imagery_run-0_eeg.bdf",
    )

    assert audit.concatenated_trials_detected is False
    assert audit.n_bad_spans == 1
    assert audit.eligible_lr_events == 3
    # Event at 33.0 s has guard [33.15, 36.85] overlapping BAD_ACQ_SKIP [35.5, 36.5].
    assert audit.retained_epochs == 2
    assert audit.excluded_epochs == 1
    assert X.shape == (2, 22, 256)
    assert list(y) == [0, 1]
    assert list(meta["raw_value"]) == [2, 3]


def test_zero_source_target_leakage_manifest_check():
    """Disjoint manifests pass (even with shared numeric sub IDs) and overlaps fail."""
    train_meta = pd.DataFrame(
        {
            "dataset": ["nm000139", "nm000139"],
            "subject": ["1", "2"],
            "participant_key": ["nm000139:1", "nm000139:2"],
            "bidspath": ["nm000139/sub-1.bdf", "nm000139/sub-2.bdf"],
        }
    )
    val_meta = pd.DataFrame(
        {
            "dataset": ["nm000139"],
            "subject": ["3"],
            "participant_key": ["nm000139:3"],
            "bidspath": ["nm000139/sub-3.bdf"],
        }
    )
    test_meta = pd.DataFrame(
        {
            "dataset": ["nm000245", "nm000245"],
            "subject": ["1", "2"],
            "participant_key": ["nm000245:1", "nm000245:2"],
            "bidspath": ["nm000245/sub-1.bdf", "nm000245/sub-2.bdf"],
        }
    )

    summary = repro599.verify_disjoint_manifests(
        train_meta=train_meta,
        val_meta=val_meta,
        test_meta=test_meta,
        require_cross_dataset=True,
    )
    assert summary["participant_overlap"] == 0
    assert summary["record_overlap"] == 0

    # Participant overlap must fail.
    leaked_test = pd.concat([test_meta, train_meta.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Participant overlap"):
        repro599.verify_disjoint_manifests(
            train_meta=train_meta,
            test_meta=leaked_test,
            require_cross_dataset=True,
        )

    # Validation leaking target dataset must fail cross-dataset check.
    leaked_val = pd.DataFrame(
        {
            "dataset": ["nm000245"],
            "subject": ["99"],
            "participant_key": ["nm000245:99"],
            "bidspath": ["nm000245/sub-99.bdf"],
        }
    )
    with pytest.raises(ValueError, match="Validation split leaks target dataset"):
        repro599.verify_disjoint_manifests(
            train_meta=train_meta,
            val_meta=leaked_val,
            test_meta=test_meta,
            require_cross_dataset=True,
        )


def test_log_power_feature_extraction_and_gain_invariance():
    """Mu (8-12 Hz) and beta (13-30 Hz) log-power separate tones and centered mode is gain-invariant."""
    sfreq = 128.0
    n_times = 256
    t = np.arange(n_times) / sfreq
    n_ch = len(repro599.CANONICAL_CHANNELS)
    c3_idx = repro599.CANONICAL_CHANNELS.index("C3")
    c4_idx = repro599.CANONICAL_CHANNELS.index("C4")

    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1e-6, size=(4, n_ch, n_times))
    X[:, c3_idx, :] += 20e-6 * np.sin(2.0 * np.pi * 10.0 * t)  # 10 Hz mu on C3
    X[:, c4_idx, :] += 20e-6 * np.sin(2.0 * np.pi * 20.0 * t)  # 20 Hz beta on C4

    feat_raw = repro599.extract_mu_beta_log_power(
        X, sfreq=sfreq, channel_centered=False
    )
    assert feat_raw.shape == (4, 2 * n_ch)
    # C3 mu power > C4 mu power; C4 beta power > C3 beta power.
    assert np.all(feat_raw[:, c3_idx] > feat_raw[:, c4_idx] + 2.0)
    assert np.all(feat_raw[:, n_ch + c4_idx] > feat_raw[:, n_ch + c3_idx] + 2.0)

    # Channel-centered log-power must be invariant to a 30x dataset gain mismatch.
    feat_c1 = repro599.extract_mu_beta_log_power(X, sfreq=sfreq, channel_centered=True)
    feat_c30 = repro599.extract_mu_beta_log_power(
        X * 30.0, sfreq=sfreq, channel_centered=True
    )
    np.testing.assert_allclose(feat_c1, feat_c30, atol=1e-10)


def _make_separable_mi_cohort(
    dataset_id: str,
    n_subjects: int,
    trials_per_subject: int,
    gain_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Generate synthetic mu-lateralized left/right MI epochs for transfer tests."""
    rng = np.random.default_rng(seed)
    n_ch = len(repro599.CANONICAL_CHANNELS)
    n_times = 256
    t = np.arange(n_times) / 128.0
    c3_idx = repro599.CANONICAL_CHANNELS.index("C3")
    c4_idx = repro599.CANONICAL_CHANNELS.index("C4")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    rows: list[dict[str, object]] = []
    for s_idx in range(1, n_subjects + 1):
        sub = str(s_idx)
        for tr in range(trials_per_subject):
            label = tr % 2
            epoch = rng.normal(0.0, 2e-6, size=(n_ch, n_times))
            # ERD-like lateralization: left_hand suppresses C4 mu, right_hand suppresses C3 mu.
            if label == 0:
                epoch[c3_idx] += 8e-6 * np.sin(
                    2.0 * np.pi * 10.0 * t + rng.uniform(0, 6.28)
                )
            else:
                epoch[c4_idx] += 8e-6 * np.sin(
                    2.0 * np.pi * 10.0 * t + rng.uniform(0, 6.28)
                )
            epoch *= gain_scale
            xs.append(epoch.astype(np.float32))
            ys.append(label)
            rows.append(
                {
                    "dataset": dataset_id,
                    "subject": sub,
                    "participant_key": f"{dataset_id}:{sub}",
                    "session": "0",
                    "run": "0",
                    "bidspath": f"{dataset_id}/sub-{sub}_run-0.bdf",
                    "target": label,
                }
            )
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), pd.DataFrame(rows)


def test_shuffled_label_control_and_transfer_pipeline():
    """Real labels transfer cleanly under gain shift; within-session shuffled labels collapse to ~50%."""
    X_src, y_src, meta_src = _make_separable_mi_cohort(
        repro599.DATASET_BCI2A,
        n_subjects=6,
        trials_per_subject=40,
        gain_scale=1.0,
        seed=1,
    )
    X_tgt, y_tgt, meta_tgt = _make_separable_mi_cohort(
        repro599.DATASET_CHO2017,
        n_subjects=6,
        trials_per_subject=40,
        gain_scale=30.0,
        seed=2,
    )

    # Shuffling preserves exact class counts within every (participant_key, session).
    y_src_shuf = repro599.shuffle_labels_within_session(y_src, meta_src, seed=77)
    y_tgt_shuf = repro599.shuffle_labels_within_session(y_tgt, meta_tgt, seed=77)
    for _, grp_idx in meta_src.groupby(["participant_key", "session"]).indices.items():
        assert int(y_src_shuf[grp_idx].sum()) == int(y_src[grp_idx].sum())

    # Centered log-power transfers strongly despite 30x gain mismatch.
    real_res = repro599.run_log_power_lr_transfer(
        X_src, y_src, meta_src, X_tgt, y_tgt, meta_tgt, channel_centered=True
    )
    shuf_res = repro599.run_log_power_lr_transfer(
        X_src, y_src_shuf, meta_src, X_tgt, y_tgt_shuf, meta_tgt, channel_centered=True
    )
    assert real_res["summary"]["mean"] > 0.90
    assert 0.35 <= shuf_res["summary"]["mean"] <= 0.65

    # Fast 2-epoch CPU smoke test for multi-seed EEGNet transfer.
    eegnet_res = repro599.run_eegnet_transfer(
        X_src,
        y_src,
        meta_src,
        X_tgt,
        y_tgt,
        meta_tgt,
        scaling_mode="per_trial_channel",
        seeds=[42, 43],
        device=torch.device("cpu"),
        max_epochs=2,
        patience=2,
        batch_size=32,
    )
    assert eegnet_res["summary"]["n_participants"] == 6
    assert set(eegnet_res["per_seed_mean_bacc"].keys()) == {"42", "43"}
