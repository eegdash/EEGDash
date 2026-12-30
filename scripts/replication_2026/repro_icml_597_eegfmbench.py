#!/usr/bin/env python3
"""Issue #597: Audit and reproduce EEG-FM-Bench on BCI Competition IV-2a.

This script reproduces and resolves the 96-trial discrepancy between EEGDash
(``nm000139``) / upstream BNCI Horizon 2020 (``BNCI2014_001``) and Table 1 of
*EEG-FM-Bench* (ICML 2026, arXiv:2508.17742v3, ``xw1216/EEG-FM-Bench`` commit
``325398d7d057ecc1216fb3510d70c16eb60337cc``).

Two root causes are audited and measured end to end:

1. **96-trial drop on A04T**: 17 of 18 BNCI MAT files contain 3 EOG calibration
   blocks followed by 6 motor-imagery blocks (9 blocks total), whereas
   ``A04T.mat`` contains only 1 EOG block followed by 6 motor-imagery blocks
   (7 blocks total). Hardcoding ``for j in range(3, num)`` drops blocks 1 and 2
   of ``A04T.mat`` (48 + 48 = 96 trials, 12/class per run), corresponding
   exactly to ``nm000139`` ``sub-4_ses-0train`` ``run-0`` and ``run-1``. This
   reduces the subjects 1-5 training split from 2,880 to 2,784 trials (5,184 to
   5,088 total) while leaving validation (subjects 6-7, 1,152 trials) and test
   (subjects 8-9, 1,152 trials) unchanged.
2. **1-based MATLAB trial indexing (+4 ms offset)**: Using raw 1-based MATLAB
   ``trial`` sample indices without subtracting 1 shifts every cue onset by
   +1 sample (+4.0 ms at 250 Hz, ~1.024 samples at 256 Hz) relative to 0-based
   Python/MOABB/BIDS indexing.

In addition to the 18-file block/event/signal parity audit, this script runs
paired 5-seed GPU benchmarks matching ``EEG-FM-Bench`` preprocessing (0.5-45 Hz
bandpass, 50/100 Hz notch, 256 Hz resampling, 4 s = 1,024-sample cue-locked
windows, 22 EEG channels, subjects 1-5 / 6-7 / 8-9 split) for both pretrained
EEGPT (``braindecode/eegpt-pretrained`` with ``AvgPoolClassificationHead``) and
Braindecode ``EEGNet`` across:

- Upstream BNCI MAT vs EEGDash ``nm000139``
- Matched 5,088-trial cohort (``range(3, num)``) vs full 5,184-trial cohort
- Plus a 1-based (+4 ms) timing sensitivity check on the matched upstream cohort
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import mne
import moabb
import numpy as np
import pandas as pd
import scipy.io
import scipy.stats
import sklearn
import torch
from huggingface_hub import HfApi, hf_hub_download
from moabb.datasets import BNCI2014_001
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from torch import Tensor, nn

import braindecode
import eegdash
from braindecode.models import EEGPT, EEGNet
from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

BCIC2A_EEG_CHANNELS: tuple[str, ...] = (
    "Fz",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "P1",
    "Pz",
    "P2",
    "POz",
)

CLASS_NAMES: tuple[str, ...] = ("left_hand", "right_hand", "feet", "tongue")
LABEL_TO_INDEX: dict[str, int] = {
    "left_hand": 0,
    "left hand": 0,
    "left": 0,
    "right_hand": 1,
    "right hand": 1,
    "right": 1,
    "feet": 2,
    "foot": 2,
    "tongue": 3,
}

TRAIN_SUBJECTS: tuple[int, ...] = (1, 2, 3, 4, 5)
VAL_SUBJECTS: tuple[int, ...] = (6, 7)
TEST_SUBJECTS: tuple[int, ...] = (8, 9)

SFREQ_RAW: float = 250.0
SFREQ_TARGET: float = 256.0
CUE_OFFSET_SEC: float = 2.0
WINDOW_SEC: float = 4.0
N_TIMES_TARGET: int = int(SFREQ_TARGET * WINDOW_SEC)
BANDPASS_LOW_HZ: float = 0.5
BANDPASS_HIGH_HZ: float = 45.0
NOTCH_BASE_HZ: float = 50.0

EEGPT_HF_REPO: str = "braindecode/eegpt-pretrained"
EEG_FM_BENCH_COMMIT: str = "325398d7d057ecc1216fb3510d70c16eb60337cc"

# Published EEG-FM-Bench Table 2 (arXiv:2508.17742v3) single-task full-parameter
# fine-tuning with average pooling classification head on BCIC-2a (percentages).
PUBLISHED_EEGPT_TABLE2: dict[str, float] = {
    "balanced_acc": 44.07,
    "balanced_acc_std": 3.27,
    "f1_weighted": 38.61,
    "f1_weighted_std": 4.23,
    "cohen_kappa": 25.42,
    "cohen_kappa_std": 4.36,
}


@dataclass(frozen=True)
class RunRecord:
    """Metadata and raw/event payloads for a single 48-trial BCIC-2a run."""

    subject: int
    session: str
    run: int
    split: str
    n_samples_raw: int
    trial_starts_0based: np.ndarray
    labels: np.ndarray
    raw_uv: np.ndarray
    bdf_annotation_offset_sec: float | None = None


@dataclass(frozen=True)
class EpochBundle:
    """Preprocessed 256 Hz epochs in microvolts and per-trial metadata."""

    source: str
    zero_based: bool
    epochs_uv: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    sessions: np.ndarray
    runs: np.ndarray
    splits: np.ndarray


def assign_subject_split(subject: int) -> str:
    """Map a BCI IV-2a subject id (1..9) to its EEG-FM-Bench finetune split.

    Parameters
    ----------
    subject : int
        Subject number in ``1..9``.

    Returns
    -------
    str
        One of ``"train"`` (subjects 1-5), ``"valid"`` (6-7), or ``"test"`` (8-9).

    Raises
    ------
    ValueError
        If ``subject`` is outside ``1..9``.

    """
    if subject in TRAIN_SUBJECTS:
        return "train"
    if subject in VAL_SUBJECTS:
        return "valid"
    if subject in TEST_SUBJECTS:
        return "test"
    raise ValueError(f"Subject must be in 1..9, got {subject!r}")


def audit_block_trial_counts(
    block_counts: Sequence[int], skip_prefix: int = 3
) -> dict[str, Any]:
    """Compare all non-empty blocks against hardcoded ``range(skip_prefix, num)``.

    Parameters
    ----------
    block_counts : Sequence of int
        Number of trials in each MATLAB ``data`` struct block for one MAT file.
    skip_prefix : int, default=3
        Hardcoded starting block index used by the EEG-FM-Bench converter.

    Returns
    -------
    dict
        Counts of blocks, total trials, trials kept under ``range(skip_prefix, num)``,
        and any non-empty blocks/trials dropped by the hardcoded slice.

    """
    counts = [int(c) for c in block_counts]
    if any(c < 0 for c in counts):
        raise ValueError(f"Block trial counts must be non-negative, got {counts}")
    if skip_prefix < 0:
        raise ValueError(f"skip_prefix must be non-negative, got {skip_prefix}")

    non_empty_indices = [idx for idx, count in enumerate(counts) if count > 0]
    kept_indices = [idx for idx in non_empty_indices if idx >= skip_prefix]
    dropped_indices = [idx for idx in non_empty_indices if idx < skip_prefix]

    total_trials = sum(counts)
    range_skip_trials = sum(counts[skip_prefix:])
    dropped_trials = sum(counts[idx] for idx in dropped_indices)

    return {
        "n_blocks": len(counts),
        "block_counts": counts,
        "non_empty_block_indices": non_empty_indices,
        "kept_block_indices": kept_indices,
        "dropped_block_indices": dropped_indices,
        "total_trials": total_trials,
        "range_skip_trials": range_skip_trials,
        "dropped_trials": dropped_trials,
    }


def compute_cue_timing(
    mat_trials_1based: Sequence[int] | np.ndarray,
    sfreq: float = SFREQ_RAW,
    cue_offset_sec: float = CUE_OFFSET_SEC,
    target_sfreq: float = SFREQ_TARGET,
    zero_based: bool = True,
) -> dict[str, np.ndarray]:
    """Compute trial-start and cue-locked sample indices from 1-based MATLAB trials.

    Parameters
    ----------
    mat_trials_1based : array-like of int
        1-based MATLAB sample indices marking trial start (fixation cross, t = 0 s).
    sfreq : float, default=250.0
        Original recording sampling rate in Hz.
    cue_offset_sec : float, default=2.0
        Offset in seconds from trial start to motor-imagery cue onset.
    target_sfreq : float, default=256.0
        Resampled frequency in Hz used by EEG-FM-Bench.
    zero_based : bool, default=True
        If True, subtract 1 to convert MATLAB 1-based indices to 0-based Python
        indices. If False, replicate the raw 1-based offset (+1 sample = +4 ms at
        250 Hz).

    Returns
    -------
    dict of str to np.ndarray
        ``trial_start_samples``, ``cue_samples``, ``cue_onset_sec``, and
        ``resampled_start_pts`` (matching ``BCIC2ABuilder`` millisecond rounding
        followed by ``math.floor(ms * target_sfreq / 1000)``).

    """
    trials = np.asarray(mat_trials_1based, dtype=np.int64)
    if trials.ndim != 1:
        raise ValueError(f"Expected 1D trial index array, got shape {trials.shape}")
    if trials.size > 0 and int(trials.min()) < 1:
        raise ValueError("1-based MATLAB trial indices must be >= 1")

    trial_start_samples = trials - 1 if zero_based else trials.copy()
    cue_offset_samples = int(round(cue_offset_sec * sfreq))
    cue_samples = trial_start_samples + cue_offset_samples
    cue_onset_sec = cue_samples.astype(np.float64) / float(sfreq)
    start_ms = np.rint(cue_onset_sec * 1000.0).astype(np.int64)
    resampled_start_pts = np.floor(start_ms * float(target_sfreq) / 1000.0).astype(
        np.int64
    )
    return {
        "trial_start_samples": trial_start_samples,
        "cue_samples": cue_samples,
        "cue_onset_sec": cue_onset_sec,
        "resampled_start_pts": resampled_start_pts,
    }


def compare_indexing_offset(
    mat_trials_1based: Sequence[int] | np.ndarray,
    sfreq: float = SFREQ_RAW,
    cue_offset_sec: float = CUE_OFFSET_SEC,
    target_sfreq: float = SFREQ_TARGET,
) -> dict[str, float]:
    """Quantify the exact timing shift between 1-based and 0-based cue extraction."""
    t0 = compute_cue_timing(
        mat_trials_1based,
        sfreq=sfreq,
        cue_offset_sec=cue_offset_sec,
        target_sfreq=target_sfreq,
        zero_based=True,
    )
    t1 = compute_cue_timing(
        mat_trials_1based,
        sfreq=sfreq,
        cue_offset_sec=cue_offset_sec,
        target_sfreq=target_sfreq,
        zero_based=False,
    )
    raw_sample_diff = t1["cue_samples"] - t0["cue_samples"]
    time_diff_ms = (t1["cue_onset_sec"] - t0["cue_onset_sec"]) * 1000.0
    resampled_diff = t1["resampled_start_pts"] - t0["resampled_start_pts"]
    return {
        "n_trials": int(len(raw_sample_diff)),
        "raw_sample_diff_min": int(raw_sample_diff.min()),
        "raw_sample_diff_max": int(raw_sample_diff.max()),
        "time_diff_ms": float(np.mean(time_diff_ms)),
        "resampled_pts_diff_min": int(resampled_diff.min()),
        "resampled_pts_diff_max": int(resampled_diff.max()),
        "resampled_pts_diff_mean": float(np.mean(resampled_diff)),
    }


def select_cohort_mask(
    subjects: Sequence[int] | np.ndarray,
    sessions: Sequence[str] | np.ndarray,
    runs: Sequence[int] | np.ndarray,
    cohort: str = "full",
) -> np.ndarray:
    """Return boolean mask selecting either the full 5,184 or matched 5,088 cohort.

    Parameters
    ----------
    subjects : sequence of int
        Subject IDs in ``1..9``.
    sessions : sequence of str
        Session identifiers (``"0train"`` or ``"1test"``).
    runs : sequence of int
        0-indexed run numbers within each session (``0..5``).
    cohort : {"full", "matched_5088"}, default="full"
        ``"full"`` retains all trials; ``"matched_5088"`` drops ``sub-4``,
        ``ses-0train``, ``run-0`` and ``run-1`` (96 trials) to reproduce the
        ``range(3, num)`` converter behavior on ``A04T.mat``.

    Returns
    -------
    np.ndarray of bool
        Boolean selection mask with length equal to ``subjects``.

    """
    sub_arr = np.asarray(subjects, dtype=np.int64)
    ses_arr = np.asarray(sessions, dtype=object)
    run_arr = np.asarray(runs, dtype=np.int64)
    if not (len(sub_arr) == len(ses_arr) == len(run_arr)):
        raise ValueError("subjects, sessions, and runs must have equal length")

    if cohort == "full":
        return np.ones(len(sub_arr), dtype=bool)
    if cohort == "matched_5088":
        dropped = (sub_arr == 4) & (ses_arr == "0train") & np.isin(run_arr, [0, 1])
        return ~dropped
    raise ValueError(f"Unknown cohort {cohort!r}; expected 'full' or 'matched_5088'")


def evaluate_equivalence(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    tolerance_pp: float = 2.0,
) -> dict[str, Any]:
    """Evaluate paired multi-seed equivalence between two benchmark paths.

    Parameters
    ----------
    scores_a : sequence of float
        Per-seed metric values (in percentage points, 0-100) for path A.
    scores_b : sequence of float
        Per-seed metric values (in percentage points, 0-100) for path B, aligned
        by seed with ``scores_a``.
    tolerance_pp : float, default=2.0
        Maximum acceptable absolute mean difference in percentage points.

    Returns
    -------
    dict
        Summary statistics (mean, sample std with ``ddof=1``, paired difference
        mean/std/max, 95% t-interval, paired t-test p-value, and boolean
        ``within_mean_tolerance`` flag).

    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError("scores_a and scores_b must be 1D sequences of equal length")
    if len(a) < 2:
        raise ValueError("At least 2 paired seeds are required for equivalence stats")

    diffs = b - a
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    max_abs_diff = float(np.max(np.abs(diffs)))
    se_diff = std_diff / math.sqrt(n)
    t_crit = float(scipy.stats.t.ppf(0.975, df=n - 1))
    ci_low = mean_diff - t_crit * se_diff
    ci_high = mean_diff + t_crit * se_diff

    if std_diff == 0.0:
        t_stat = 0.0 if mean_diff == 0.0 else math.copysign(math.inf, mean_diff)
        p_value = 1.0 if mean_diff == 0.0 else 0.0
    else:
        t_res = scipy.stats.ttest_rel(b, a)
        t_stat = float(t_res.statistic)
        p_value = float(t_res.pvalue)

    return {
        "n_seeds": n,
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)),
        "mean_diff_b_minus_a": mean_diff,
        "std_diff": std_diff,
        "max_abs_seed_diff": max_abs_diff,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "paired_t_stat": t_stat,
        "paired_p_value": p_value,
        "tolerance_pp": float(tolerance_pp),
        "within_mean_tolerance": abs(mean_diff) <= tolerance_pp,
    }


def sha256_file(path: Path) -> str:
    """Return hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_block_trials(block: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract 1D 1-based trial indices and 0-based labels from a MAT block."""
    raw_trial = getattr(block, "trial", None)
    if raw_trial is None:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    trials = np.atleast_1d(np.asarray(raw_trial, dtype=np.int64)).ravel()
    if trials.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    raw_y = getattr(block, "y", None)
    labels = np.atleast_1d(np.asarray(raw_y, dtype=np.int64)).ravel() - 1
    return trials, labels


def audit_mat_file(
    mat_path: Path, subject: int, session_code: str
) -> tuple[dict[str, Any], list[RunRecord]]:
    """Audit one BNCI 2014-001 MAT file and return block stats plus RunRecords."""
    session = "0train" if session_code == "T" else "1test"
    split = assign_subject_split(subject)
    mat = scipy.io.loadmat(str(mat_path), struct_as_record=False, squeeze_me=True)
    raw_blocks = mat["data"]
    blocks = list(raw_blocks) if isinstance(raw_blocks, np.ndarray) else [raw_blocks]

    block_counts: list[int] = []
    block_class_counts: list[list[int]] = []
    run_records: list[RunRecord] = []
    run_idx = 0

    for block in blocks:
        trials_1based, labels = _extract_block_trials(block)
        n_trials = int(trials_1based.size)
        block_counts.append(n_trials)
        if n_trials == 0:
            block_class_counts.append([0, 0, 0, 0])
            continue

        class_counts = np.bincount(labels, minlength=4).astype(int).tolist()
        block_class_counts.append(class_counts)
        raw_uv = np.asarray(block.X[:, : len(BCIC2A_EEG_CHANNELS)], dtype=np.float64).T
        run_records.append(
            RunRecord(
                subject=subject,
                session=session,
                run=run_idx,
                split=split,
                n_samples_raw=int(raw_uv.shape[1]),
                trial_starts_0based=trials_1based - 1,
                labels=labels.astype(np.int64),
                raw_uv=raw_uv,
            )
        )
        run_idx += 1

    block_audit = audit_block_trial_counts(block_counts, skip_prefix=3)
    block_audit.update(
        {
            "file": mat_path.name,
            "path": str(mat_path),
            "bytes": mat_path.stat().st_size,
            "sha256": sha256_file(mat_path),
            "subject": subject,
            "session_code": session_code,
            "session": session,
            "split": split,
            "block_class_counts": block_class_counts,
        }
    )
    return block_audit, run_records


def preprocess_raw_eegfmbench(
    raw: mne.io.BaseRaw, target_sfreq: float = SFREQ_TARGET
) -> mne.io.BaseRaw:
    """Apply EEG-FM-Bench BCIC-2a filtering and resampling to an MNE Raw object.

    Matches ``BCIC2AConfig`` and ``EEGDatasetBuilder._resample_and_filter``:
    selects the 22 canonical EEG channels, applies 0.5-45 Hz FIR bandpass and
    50 Hz (+ harmonics < Nyquist) notch filters, then resamples to 256 Hz.
    """
    proc = raw.copy().pick(list(BCIC2A_EEG_CHANNELS))
    orig_fs = float(proc.info["sfreq"])
    proc.filter(l_freq=BANDPASS_LOW_HZ, h_freq=BANDPASS_HIGH_HZ, verbose=False)
    notch_freqs = np.arange(NOTCH_BASE_HZ, orig_fs / 2.0, NOTCH_BASE_HZ).tolist()
    if notch_freqs:
        proc.notch_filter(
            freqs=notch_freqs,
            notch_widths=np.asarray(notch_freqs) / 200.0,
            verbose=False,
        )
    if orig_fs != target_sfreq:
        proc.resample(sfreq=target_sfreq, verbose=False)
    return proc


def extract_windows_uv(
    raw_256: mne.io.BaseRaw,
    cue_onsets_sec: Sequence[float] | np.ndarray,
    window_sec: float = WINDOW_SEC,
) -> np.ndarray:
    """Slice fixed-length cue-locked windows in microvolts at 256 Hz.

    Uses the exact millisecond rounding and floor conversion of
    ``BCIC2ABuilder._resolve_exp_events`` and ``EEGDatasetBuilder._milli_sec_to_pts``.
    """
    sfreq = float(raw_256.info["sfreq"])
    wnd_len = int(round(sfreq * window_sec))
    signal_uv = raw_256.get_data(units="uV").astype(np.float32)
    n_chans, n_times = signal_uv.shape

    epochs = np.empty((len(cue_onsets_sec), n_chans, wnd_len), dtype=np.float32)
    for idx, onset_sec in enumerate(cue_onsets_sec):
        start_ms = round(float(onset_sec) * 1000.0)
        start_pts = math.floor(start_ms * sfreq / 1000.0)
        end_pts = start_pts + wnd_len
        if start_pts < 0 or end_pts > n_times:
            raise ValueError(
                f"Window [{start_pts}, {end_pts}) out of bounds for signal length {n_times}"
            )
        epochs[idx] = signal_uv[:, start_pts:end_pts]
    return epochs


def build_raw_from_uv(raw_uv: np.ndarray, sfreq: float = SFREQ_RAW) -> mne.io.RawArray:
    """Create an MNE ``RawArray`` in Volts from microvolt data ``(22, T)``."""
    info = mne.create_info(
        ch_names=list(BCIC2A_EEG_CHANNELS),
        sfreq=sfreq,
        ch_types=["eeg"] * len(BCIC2A_EEG_CHANNELS),
    )
    return mne.io.RawArray(raw_uv * 1e-6, info, verbose=False)


def load_upstream_bnci(
    mne_data_dir: Path | None,
) -> tuple[
    list[dict[str, Any]],
    dict[tuple[int, str, int], RunRecord],
    EpochBundle,
    EpochBundle,
]:
    """Load all 18 upstream BNCI MAT files via MOABB ``BNCI2014_001``.

    Returns the 18-file audit table, per-run raw records, 0-based preprocessed
    epochs (5,184 trials), and 1-based (+4 ms) preprocessed epochs (5,184 trials).
    """
    bnci = BNCI2014_001()
    file_audits: list[dict[str, Any]] = []
    run_map: dict[tuple[int, str, int], RunRecord] = {}

    epochs_0_list: list[np.ndarray] = []
    epochs_1_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    subjects_list: list[np.ndarray] = []
    sessions_list: list[np.ndarray] = []
    runs_list: list[np.ndarray] = []
    splits_list: list[np.ndarray] = []

    path_arg = str(mne_data_dir) if mne_data_dir is not None else None
    for subject in range(1, 10):
        paths = bnci.data_path(subject, path=path_arg)
        by_code = {Path(p).stem[-1]: Path(p) for p in paths}
        for session_code in ("T", "E"):
            mat_path = by_code[session_code]
            audit_row, run_records = audit_mat_file(mat_path, subject, session_code)
            file_audits.append(audit_row)

            for rec in run_records:
                run_map[(rec.subject, rec.session, rec.run)] = rec
                raw = build_raw_from_uv(rec.raw_uv, sfreq=SFREQ_RAW)
                raw_256 = preprocess_raw_eegfmbench(raw, target_sfreq=SFREQ_TARGET)

                trials_1based = rec.trial_starts_0based + 1
                timing_0 = compute_cue_timing(trials_1based, zero_based=True)
                timing_1 = compute_cue_timing(trials_1based, zero_based=False)

                ep0 = extract_windows_uv(raw_256, timing_0["cue_onset_sec"])
                ep1 = extract_windows_uv(raw_256, timing_1["cue_onset_sec"])
                n_tr = len(rec.labels)

                epochs_0_list.append(ep0)
                epochs_1_list.append(ep1)
                labels_list.append(rec.labels)
                subjects_list.append(np.full(n_tr, rec.subject, dtype=np.int64))
                sessions_list.append(np.full(n_tr, rec.session, dtype=object))
                runs_list.append(np.full(n_tr, rec.run, dtype=np.int64))
                splits_list.append(np.full(n_tr, rec.split, dtype=object))

    common = {
        "labels": np.concatenate(labels_list),
        "subjects": np.concatenate(subjects_list),
        "sessions": np.concatenate(sessions_list),
        "runs": np.concatenate(runs_list),
        "splits": np.concatenate(splits_list),
    }
    bundle_0 = EpochBundle(
        source="upstream_bnci",
        zero_based=True,
        epochs_uv=np.concatenate(epochs_0_list, axis=0),
        **common,
    )
    bundle_1 = EpochBundle(
        source="upstream_bnci_1based",
        zero_based=False,
        epochs_uv=np.concatenate(epochs_1_list, axis=0),
        **common,
    )
    return file_audits, run_map, bundle_0, bundle_1


def load_eegdash_nm000139(
    cache_dir: Path,
    download: bool = False,
) -> tuple[dict[tuple[int, str, int], RunRecord], EpochBundle]:
    """Load all 108 EEGDash ``nm000139`` recordings through ``EEGDashDataset``."""
    dataset = EEGDashDataset(
        cache_dir=str(cache_dir), dataset="nm000139", download=download
    )
    ordered_recs = sorted(
        dataset.datasets,
        key=lambda d: (
            int(d.description["subject"]),
            str(d.description["session"]),
            int(d.description["run"]),
        ),
    )

    run_map: dict[tuple[int, str, int], RunRecord] = {}
    epochs_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    subjects_list: list[np.ndarray] = []
    sessions_list: list[np.ndarray] = []
    runs_list: list[np.ndarray] = []
    splits_list: list[np.ndarray] = []

    for rec_ds in ordered_recs:
        subject = int(rec_ds.description["subject"])
        session = str(rec_ds.description["session"])
        run = int(rec_ds.description["run"])
        split = assign_subject_split(subject)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw = rec_ds.raw
            raw.load_data()

        valid_pairs = [
            (float(onset), LABEL_TO_INDEX[str(desc)])
            for onset, desc in zip(raw.annotations.onset, raw.annotations.description)
            if str(desc) in LABEL_TO_INDEX
        ]
        trial_onsets_sec = np.array([p[0] for p in valid_pairs], dtype=np.float64)
        trial_starts_0based = np.rint(trial_onsets_sec * SFREQ_RAW).astype(np.int64)
        labels = np.array([p[1] for p in valid_pairs], dtype=np.int64)

        # Check embedded BDF annotation offset vs BIDS events.tsv annotation offset.
        bdf_offset_sec: float | None = None
        bdf_path = Path(cache_dir) / str(rec_ds.record["bidspath"])
        if bdf_path.exists():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                raw_bdf_only = mne.io.read_raw_bdf(
                    str(bdf_path), preload=False, verbose=False
                )
            bdf_onsets = np.array(
                [
                    float(onset)
                    for onset, desc in zip(
                        raw_bdf_only.annotations.onset,
                        raw_bdf_only.annotations.description,
                    )
                    if str(desc) in LABEL_TO_INDEX
                ],
                dtype=np.float64,
            )
            if len(bdf_onsets) == len(trial_onsets_sec) and len(bdf_onsets) > 0:
                bdf_offset_sec = float(np.mean(bdf_onsets - trial_onsets_sec))

        raw_eeg = raw.copy().pick(list(BCIC2A_EEG_CHANNELS))
        raw_uv = raw_eeg.get_data(units="uV").astype(np.float64)

        run_map[(subject, session, run)] = RunRecord(
            subject=subject,
            session=session,
            run=run,
            split=split,
            n_samples_raw=int(raw_uv.shape[1]),
            trial_starts_0based=trial_starts_0based,
            labels=labels,
            raw_uv=raw_uv,
            bdf_annotation_offset_sec=bdf_offset_sec,
        )

        raw_256 = preprocess_raw_eegfmbench(raw_eeg, target_sfreq=SFREQ_TARGET)
        cue_onsets_sec = trial_onsets_sec + CUE_OFFSET_SEC
        ep = extract_windows_uv(raw_256, cue_onsets_sec)
        n_tr = len(labels)

        epochs_list.append(ep)
        labels_list.append(labels)
        subjects_list.append(np.full(n_tr, subject, dtype=np.int64))
        sessions_list.append(np.full(n_tr, session, dtype=object))
        runs_list.append(np.full(n_tr, run, dtype=np.int64))
        splits_list.append(np.full(n_tr, split, dtype=object))

    bundle = EpochBundle(
        source="eegdash_nm000139",
        zero_based=True,
        epochs_uv=np.concatenate(epochs_list, axis=0),
        labels=np.concatenate(labels_list),
        subjects=np.concatenate(subjects_list),
        sessions=np.concatenate(sessions_list),
        runs=np.concatenate(runs_list),
        splits=np.concatenate(splits_list),
    )
    return run_map, bundle


def compute_waveform_parity(
    arr_a: np.ndarray, arr_b: np.ndarray, chunk_size: int = 256
) -> dict[str, float]:
    """Compute Pearson correlation, max abs diff, and RMS diff without huge copies."""
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    if arr_a.ndim == 2:
        a = arr_a.astype(np.float64, copy=False)
        b = arr_b.astype(np.float64, copy=False)
        diff = b - a
        n = float(a.size)
        mean_a = float(np.mean(a))
        mean_b = float(np.mean(b))
        da = a - mean_a
        db = b - mean_b
        denom = math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db)))
        corr = float(np.sum(da * db) / denom) if denom > 0.0 else 1.0
        return {
            "corr": corr,
            "max_abs_diff_uv": float(np.max(np.abs(diff))),
            "rms_diff_uv": float(math.sqrt(float(np.sum(diff * diff)) / n)),
        }

    # Chunked 3D (N, C, T) computation keeps peak RAM small.
    n_total = 0.0
    sum_a = 0.0
    sum_b = 0.0
    sum_sq_diff = 0.0
    max_abs = 0.0
    for start in range(0, arr_a.shape[0], chunk_size):
        ca = arr_a[start : start + chunk_size].astype(np.float64, copy=False)
        cb = arr_b[start : start + chunk_size].astype(np.float64, copy=False)
        diff = cb - ca
        n_total += float(ca.size)
        sum_a += float(np.sum(ca))
        sum_b += float(np.sum(cb))
        sum_sq_diff += float(np.sum(diff * diff))
        max_abs = max(max_abs, float(np.max(np.abs(diff))))

    mean_a = sum_a / n_total
    mean_b = sum_b / n_total
    cov = 0.0
    var_a = 0.0
    var_b = 0.0
    for start in range(0, arr_a.shape[0], chunk_size):
        da = arr_a[start : start + chunk_size].astype(np.float64, copy=False) - mean_a
        db = arr_b[start : start + chunk_size].astype(np.float64, copy=False) - mean_b
        cov += float(np.sum(da * db))
        var_a += float(np.sum(da * da))
        var_b += float(np.sum(db * db))

    denom = math.sqrt(var_a * var_b)
    corr = cov / denom if denom > 0.0 else 1.0
    return {
        "corr": float(corr),
        "max_abs_diff_uv": float(max_abs),
        "rms_diff_uv": float(math.sqrt(sum_sq_diff / n_total)),
    }


def audit_bad_acq_skip_crop_parity(
    upstream_rec: RunRecord, eegdash_rec: RunRecord
) -> dict[str, Any]:
    """Compare 256 Hz epoch parity before and after stripping BDF tail padding."""
    raw_u = build_raw_from_uv(upstream_rec.raw_uv, sfreq=SFREQ_RAW)
    raw_e_uncropped = build_raw_from_uv(eegdash_rec.raw_uv, sfreq=SFREQ_RAW)
    n_keep = min(upstream_rec.n_samples_raw, eegdash_rec.n_samples_raw)
    raw_e_cropped = build_raw_from_uv(eegdash_rec.raw_uv[:, :n_keep], sfreq=SFREQ_RAW)

    raw_u_256 = preprocess_raw_eegfmbench(raw_u, target_sfreq=SFREQ_TARGET)
    raw_e_unc_256 = preprocess_raw_eegfmbench(
        raw_e_uncropped, target_sfreq=SFREQ_TARGET
    )
    raw_e_crp_256 = preprocess_raw_eegfmbench(raw_e_cropped, target_sfreq=SFREQ_TARGET)

    cue_onsets = (
        upstream_rec.trial_starts_0based.astype(np.float64) / SFREQ_RAW + CUE_OFFSET_SEC
    )
    ep_u = extract_windows_uv(raw_u_256, cue_onsets)
    ep_unc = extract_windows_uv(raw_e_unc_256, cue_onsets)
    ep_crp = extract_windows_uv(raw_e_crp_256, cue_onsets)

    unc_parity = compute_waveform_parity(ep_u, ep_unc)
    crp_parity = compute_waveform_parity(ep_u, ep_crp)
    return {
        "run_key": (
            f"sub-{upstream_rec.subject}_ses-{upstream_rec.session}_run-{upstream_rec.run}"
        ),
        "upstream_n_times_250": upstream_rec.n_samples_raw,
        "eegdash_uncropped_n_times_250": eegdash_rec.n_samples_raw,
        "upstream_n_times_256": int(raw_u_256.n_times),
        "eegdash_uncropped_n_times_256": int(raw_e_unc_256.n_times),
        "eegdash_cropped_n_times_256": int(raw_e_crp_256.n_times),
        "uncropped_256hz_parity": unc_parity,
        "cropped_256hz_parity": crp_parity,
    }


def run_parity_audit(
    file_audits: list[dict[str, Any]],
    upstream_runs: dict[tuple[int, str, int], RunRecord],
    eegdash_runs: dict[tuple[int, str, int], RunRecord],
    upstream_0: EpochBundle,
    upstream_1: EpochBundle,
    eegdash_0: EpochBundle,
) -> dict[str, Any]:
    """Compute block, event, A04T alignment, and waveform parity metrics."""
    keys = sorted(upstream_runs.keys())
    if keys != sorted(eegdash_runs.keys()):
        raise RuntimeError("Run key mismatch between upstream BNCI and nm000139")

    raw_corrs: list[float] = []
    raw_max_abs_uv: list[float] = []
    raw_rms_uv: list[float] = []
    bdf_pad_samples: list[int] = []
    bdf_ann_offsets: list[float] = []
    event_sample_exact_matches = 0
    label_exact_matches = 0
    total_trials = 0

    for key in keys:
        u_rec = upstream_runs[key]
        e_rec = eegdash_runs[key]
        total_trials += int(len(u_rec.labels))
        if np.array_equal(u_rec.trial_starts_0based, e_rec.trial_starts_0based):
            event_sample_exact_matches += int(len(u_rec.labels))
        if np.array_equal(u_rec.labels, e_rec.labels):
            label_exact_matches += int(len(u_rec.labels))

        n_min = min(u_rec.raw_uv.shape[1], e_rec.raw_uv.shape[1])
        bdf_pad_samples.append(int(e_rec.raw_uv.shape[1] - u_rec.raw_uv.shape[1]))
        if e_rec.bdf_annotation_offset_sec is not None:
            bdf_ann_offsets.append(e_rec.bdf_annotation_offset_sec)

        u_sig = u_rec.raw_uv[:, :n_min]
        e_sig = e_rec.raw_uv[:, :n_min]
        diff = e_sig - u_sig
        raw_max_abs_uv.append(float(np.max(np.abs(diff))))
        raw_rms_uv.append(float(np.sqrt(np.mean(diff**2))))
        raw_corrs.append(float(np.corrcoef(u_sig.ravel(), e_sig.ravel())[0, 1]))

    # Preprocessed 256 Hz epoch waveform parity (0-based upstream vs 0-based EEGDash).
    parity_0 = compute_waveform_parity(upstream_0.epochs_uv, eegdash_0.epochs_uv)

    # Preprocessed 256 Hz epoch waveform shift from 1-based (+4 ms) indexing.
    parity_1based = compute_waveform_parity(upstream_0.epochs_uv, upstream_1.epochs_uv)

    # Split summary for full (5,184) vs range(3, num) (5,088).
    split_counts_full = {
        split: int(sum(r["total_trials"] for r in file_audits if r["split"] == split))
        for split in ("train", "valid", "test")
    }
    split_counts_range3 = {
        split: int(
            sum(r["range_skip_trials"] for r in file_audits if r["split"] == split)
        )
        for split in ("train", "valid", "test")
    }

    # Exact A04T sub-4_ses-0train run-0 & run-1 alignment check.
    a04t_dropped_runs: list[dict[str, Any]] = []
    for run_id in (0, 1):
        u_r = upstream_runs[(4, "0train", run_id)]
        e_r = eegdash_runs[(4, "0train", run_id)]
        n_min = min(u_r.raw_uv.shape[1], e_r.raw_uv.shape[1])
        diff_r = e_r.raw_uv[:, :n_min] - u_r.raw_uv[:, :n_min]
        a04t_dropped_runs.append(
            {
                "mat_block_index": run_id + 1,
                "nm000139_run": f"sub-4_ses-0train_task-imagery_run-{run_id}",
                "n_trials": int(len(u_r.labels)),
                "class_counts": {
                    CLASS_NAMES[c]: int(np.sum(u_r.labels == c)) for c in range(4)
                },
                "labels_exact_match": bool(np.array_equal(u_r.labels, e_r.labels)),
                "trial_starts_exact_match": bool(
                    np.array_equal(u_r.trial_starts_0based, e_r.trial_starts_0based)
                ),
                "raw_corr": float(
                    np.corrcoef(
                        u_r.raw_uv[:, :n_min].ravel(), e_r.raw_uv[:, :n_min].ravel()
                    )[0, 1]
                ),
                "raw_max_abs_diff_uv": float(np.max(np.abs(diff_r))),
                "raw_rms_diff_uv": float(np.sqrt(np.mean(diff_r**2))),
            }
        )

    # Aggregate 1-based vs 0-based timing stats across all 5,184 trials.
    all_1based_trials = np.concatenate(
        [upstream_runs[k].trial_starts_0based + 1 for k in keys]
    )
    timing_offset = compare_indexing_offset(all_1based_trials)

    # Diagnostic check: identify worst uncropped 256 Hz trial's run and verify
    # parity after stripping the 15-sample BDF BAD_ACQ_SKIP tail padding.
    per_trial_rms = np.sqrt(
        np.mean(
            (
                eegdash_0.epochs_uv.astype(np.float64)
                - upstream_0.epochs_uv.astype(np.float64)
            )
            ** 2,
            axis=(1, 2),
        )
    )
    worst_idx = int(np.argmax(per_trial_rms))
    worst_key = (
        int(upstream_0.subjects[worst_idx]),
        str(upstream_0.sessions[worst_idx]),
        int(upstream_0.runs[worst_idx]),
    )
    crop_diag = audit_bad_acq_skip_crop_parity(
        upstream_runs[worst_key], eegdash_runs[worst_key]
    )

    return {
        "n_mat_files": len(file_audits),
        "n_runs": len(keys),
        "total_trials": total_trials,
        "split_counts_full": split_counts_full,
        "split_counts_range3": split_counts_range3,
        "total_dropped_by_range3": int(sum(r["dropped_trials"] for r in file_audits)),
        "event_sample_exact_matches": event_sample_exact_matches,
        "label_exact_matches": label_exact_matches,
        "a04t_dropped_runs": a04t_dropped_runs,
        "timing_1based_vs_0based": timing_offset,
        "raw_250hz_parity": {
            "min_corr": float(min(raw_corrs)),
            "mean_corr": float(np.mean(raw_corrs)),
            "max_abs_diff_uv": float(max(raw_max_abs_uv)),
            "mean_rms_diff_uv": float(np.mean(raw_rms_uv)),
            "bdf_padding_samples_min": int(min(bdf_pad_samples)),
            "bdf_padding_samples_max": int(max(bdf_pad_samples)),
            "bdf_embedded_annotation_offset_sec_mean": (
                float(np.mean(bdf_ann_offsets)) if bdf_ann_offsets else None
            ),
        },
        "epochs_256hz_parity_0based": {
            "n_trials": int(upstream_0.epochs_uv.shape[0]),
            "shape": list(upstream_0.epochs_uv.shape),
            "corr": parity_0["corr"],
            "max_abs_diff_uv": parity_0["max_abs_diff_uv"],
            "rms_diff_uv": parity_0["rms_diff_uv"],
            "labels_exact_match": bool(
                np.array_equal(upstream_0.labels, eegdash_0.labels)
            ),
        },
        "epochs_256hz_shift_1based_vs_0based": {
            "corr": parity_1based["corr"],
            "max_abs_diff_uv": parity_1based["max_abs_diff_uv"],
            "rms_diff_uv": parity_1based["rms_diff_uv"],
        },
        "bad_acq_skip_crop_diagnostic": crop_diag,
        "file_audits": file_audits,
    }


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


class AvgPoolClassificationHead(nn.Module):
    """EEG-FM-Bench ``AvgPoolClassificationHead`` (``baseline/abstract/classifier.py``).

    Pools 4D encoder token tensors ``(B, T, C, D)`` across ``T * C`` via global
    average pooling and classifies with an ELU MLP ``D -> hidden_dims -> n_class``.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dims: Sequence[int] = (128,),
        n_class: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        layers: list[nn.Module] = []
        in_dim = embed_dim
        for h_dim in hidden_dims:
            layers.extend(
                [nn.Linear(in_dim, int(h_dim)), nn.ELU(), nn.Dropout(dropout)]
            )
            in_dim = int(h_dim)
        layers.append(nn.Linear(in_dim, n_class))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass from ``(B, T, C, D)`` tokens to ``(B, n_class)`` logits."""
        b, _t, _c, d = x.shape
        pooled = self.global_pool(x.reshape(b, -1, d).transpose(1, 2)).squeeze(-1)
        return self.mlp(pooled)


class EEGPTBenchModel(nn.Module):
    """Pretrained Braindecode EEGPT encoder paired with EEG-FM-Bench AvgPool head."""

    def __init__(self, backbone: EEGPT, head: AvgPoolClassificationHead) -> None:
        super().__init__()
        self.encoder = backbone
        self.classifier = head

    def forward(self, x: Tensor) -> Tensor:
        """Encode ``(B, 22, 1024)`` mV EEG tensors and return 4-class logits."""
        features = self.encoder(x, return_features=True)
        tokens = features["tokens"]
        return self.classifier(tokens)


def inspect_eegpt_checkpoint() -> dict[str, Any]:
    """Inspect Hugging Face metadata and local SHA-256 digest of EEGPT weights."""
    api = HfApi()
    info = api.model_info(EEGPT_HF_REPO)
    safetensors_path = Path(hf_hub_download(EEGPT_HF_REPO, "model.safetensors"))
    return {
        "repo_id": info.id,
        "commit_sha": info.sha,
        "gated": bool(info.gated),
        "license": info.card_data.license if info.card_data else None,
        "weights_file": "model.safetensors",
        "weights_bytes": safetensors_path.stat().st_size,
        "weights_sha256": sha256_file(safetensors_path),
    }


def load_pretrained_eegpt_template() -> EEGPT:
    """Load the pretrained Braindecode EEGPT backbone once for 22 BCIC-2a channels."""
    info = mne.create_info(
        ch_names=list(BCIC2A_EEG_CHANNELS),
        sfreq=SFREQ_TARGET,
        ch_types=["eeg"] * len(BCIC2A_EEG_CHANNELS),
    )
    return EEGPT.from_pretrained(
        EEGPT_HF_REPO,
        n_outputs=len(CLASS_NAMES),
        n_chans=len(BCIC2A_EEG_CHANNELS),
        n_times=N_TIMES_TARGET,
        chs_info=info["chs"],
        sfreq=SFREQ_TARGET,
        chan_proj_type="none",
        drop_prob=0.1,
        attn_drop_rate=0.1,
        drop_path_rate=0.1,
    )


def build_model_for_seed(
    model_name: str,
    seed: int,
    eegpt_template: EEGPT | None = None,
    deterministic: bool = True,
) -> nn.Module:
    """Construct a freshly seeded EEGPT or EEGNet model."""
    seed_everything(seed, deterministic=deterministic)
    if model_name == "eegpt":
        if eegpt_template is None:
            backbone = load_pretrained_eegpt_template()
        else:
            backbone = copy.deepcopy(eegpt_template)
        head = AvgPoolClassificationHead(
            embed_dim=512, hidden_dims=(128,), n_class=len(CLASS_NAMES), dropout=0.3
        )
        return EEGPTBenchModel(backbone=backbone, head=head)
    if model_name == "eegnet":
        return EEGNet(
            n_chans=len(BCIC2A_EEG_CHANNELS),
            n_outputs=len(CLASS_NAMES),
            n_times=N_TIMES_TARGET,
            sfreq=SFREQ_TARGET,
        )
    raise ValueError(f"Unsupported model {model_name!r}; expected 'eegpt' or 'eegnet'")


def extract_eegpt_pooled_embeddings(
    backbone: EEGPT,
    epochs_uv: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Extract frozen EEGPT avg-pooled 512-d embeddings for ``(N, 22, 1024)`` uV epochs."""
    model = backbone.to(device)
    model.eval()
    n_samples = int(epochs_uv.shape[0])
    out = np.empty((n_samples, 512), dtype=np.float32)
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            x_mv = torch.from_numpy(
                np.ascontiguousarray(epochs_uv[start : start + batch_size] * 0.001)
            ).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                tokens = model(x_mv, return_features=True)["tokens"]  # (B, 31, 4, 512)
            pooled = tokens.float().mean(dim=(1, 2)).cpu().numpy()
            out[start : start + batch_size] = pooled
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def train_frozen_eegpt_seed(
    embeddings: np.ndarray,
    bundle: EpochBundle,
    cohort: str,
    seed: int,
    device: torch.device,
    max_epochs_override: int | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Train EEG-FM-Bench AvgPool MLP head on frozen pretrained EEGPT embeddings."""
    t0 = time.perf_counter()
    mask = select_cohort_mask(
        bundle.subjects, bundle.sessions, bundle.runs, cohort=cohort
    )
    x_all = embeddings[mask]
    y_all = bundle.labels[mask]
    s_all = bundle.splits[mask]

    train_idx = s_all == "train"
    val_idx = s_all == "valid"
    test_idx = s_all == "test"

    batch_size = 32
    max_epochs = max_epochs_override or 50
    max_lr = 5e-4
    weight_decay = 0.01
    max_grad_norm = 3.0

    seed_everything(seed, deterministic=deterministic)
    train_gen = torch.Generator(device="cpu").manual_seed(seed)

    x_train = torch.from_numpy(np.ascontiguousarray(x_all[train_idx])).to(device)
    y_train = torch.from_numpy(np.ascontiguousarray(y_all[train_idx])).to(device)
    x_val = torch.from_numpy(np.ascontiguousarray(x_all[val_idx])).to(device)
    y_val = torch.from_numpy(np.ascontiguousarray(y_all[val_idx]))
    x_test = torch.from_numpy(np.ascontiguousarray(x_all[test_idx])).to(device)
    y_test = torch.from_numpy(np.ascontiguousarray(y_all[test_idx]))

    head = AvgPoolClassificationHead(
        embed_dim=512, hidden_dims=(128,), n_class=len(CLASS_NAMES), dropout=0.3
    ).mlp.to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=max_lr, weight_decay=weight_decay
    )
    n_train = int(x_train.shape[0])
    total_steps = math.ceil(n_train / batch_size) * max_epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, total_steps=total_steps, pct_start=0.2
    )
    loss_fn = nn.CrossEntropyLoss()

    best_val_bacc = -1.0
    best_epoch = -1
    best_test_metrics: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}
    last_test_metrics: dict[str, float] = {}

    for epoch in range(max_epochs):
        head.train()
        perm = torch.randperm(n_train, generator=train_gen).to(device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = head(x_train[idx])
            loss = loss_fn(logits, y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

        val_metrics = evaluate_model(head, x_val, y_val, 256, device, use_amp=False)
        if val_metrics["balanced_acc"] > best_val_bacc:
            best_val_bacc = val_metrics["balanced_acc"]
            best_epoch = epoch + 1
            best_test_metrics = evaluate_model(
                head, x_test, y_test, 256, device, use_amp=False
            )
        if epoch == max_epochs - 1:
            last_val_metrics = val_metrics
            last_test_metrics = evaluate_model(
                head, x_test, y_test, 256, device, use_amp=False
            )

    elapsed_sec = time.perf_counter() - t0
    return {
        "model": "eegpt_frozen",
        "source": bundle.source,
        "cohort": cohort,
        "seed": seed,
        "train_trials": int(np.sum(train_idx)),
        "val_trials": int(np.sum(val_idx)),
        "test_trials": int(np.sum(test_idx)),
        "best_epoch": best_epoch,
        "best_val_balanced_acc": best_val_bacc,
        "test_at_best_val": best_test_metrics,
        "last_val": last_val_metrics,
        "test_at_last_epoch": last_test_metrics,
        "elapsed_sec": float(elapsed_sec),
    }


def evaluate_model(
    model: nn.Module,
    x_data: Tensor,
    y_data: Tensor,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """Compute balanced accuracy, accuracy, weighted F1, and Cohen's kappa (%)."""
    model.eval()
    all_preds: list[np.ndarray] = []
    n_samples = int(x_data.shape[0])
    with torch.no_grad():
        for start in range(0, n_samples, batch_size):
            x_batch = x_data[start : start + batch_size]
            if x_batch.device != device:
                x_batch = x_batch.to(device, non_blocking=True)
            with torch.amp.autocast(
                "cuda", enabled=use_amp and device.type == "cuda", dtype=torch.bfloat16
            ):
                logits = model(x_batch)
            preds = torch.argmax(logits.float(), dim=-1).cpu().numpy()
            all_preds.append(preds)

    y_pred = np.concatenate(all_preds)
    y_true = y_data.detach().cpu().numpy()
    return {
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred) * 100.0),
        "acc": float(np.mean(y_pred == y_true) * 100.0),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted") * 100.0),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred) * 100.0),
    }


def train_single_seed(
    model_name: str,
    bundle: EpochBundle,
    cohort: str,
    seed: int,
    device: torch.device,
    eegpt_template: EEGPT | None = None,
    max_epochs_override: int | None = None,
    deterministic: bool = True,
) -> dict[str, Any]:
    """Train and evaluate one seed matching EEG-FM-Bench YAML hyperparameters."""
    t0 = time.perf_counter()
    mask = select_cohort_mask(
        bundle.subjects, bundle.sessions, bundle.runs, cohort=cohort
    )
    scale = 0.001 if model_name == "eegpt" else 1.0  # EEGPT uses mV; EEGNet uses uV.

    x_all = bundle.epochs_uv[mask] * np.float32(scale)
    y_all = bundle.labels[mask]
    s_all = bundle.splits[mask]

    train_idx = s_all == "train"
    val_idx = s_all == "valid"
    test_idx = s_all == "test"

    if model_name == "eegpt":
        batch_size = 32
        max_epochs = max_epochs_override or 50
        max_lr = 5e-4
        encoder_lr_scale = 0.1
        weight_decay = 0.01
        max_grad_norm = 3.0
        use_amp = device.type == "cuda"
    elif model_name == "eegnet":
        batch_size = 1024
        max_epochs = max_epochs_override or 200
        max_lr = 5e-3
        encoder_lr_scale = 1.0
        weight_decay = 0.01
        max_grad_norm = 3.0
        use_amp = False
    else:
        raise ValueError(f"Unsupported model: {model_name!r}")

    seed_everything(seed, deterministic=deterministic)
    train_gen = torch.Generator(device="cpu").manual_seed(seed)

    # Keep the ~450 MB dataset resident on GPU (when available) to avoid per-epoch
    # PCIe transfers and DataLoader overhead while preserving exact mini-batching.
    x_train = torch.from_numpy(np.ascontiguousarray(x_all[train_idx])).to(device)
    y_train = torch.from_numpy(np.ascontiguousarray(y_all[train_idx])).to(device)
    x_val = torch.from_numpy(np.ascontiguousarray(x_all[val_idx])).to(device)
    y_val = torch.from_numpy(np.ascontiguousarray(y_all[val_idx]))
    x_test = torch.from_numpy(np.ascontiguousarray(x_all[test_idx])).to(device)
    y_test = torch.from_numpy(np.ascontiguousarray(y_all[test_idx]))

    n_train = int(x_train.shape[0])
    steps_per_epoch = math.ceil(n_train / batch_size)
    eval_batch_size = max(batch_size, 128)

    model = build_model_for_seed(
        model_name,
        seed=seed,
        eegpt_template=eegpt_template,
        deterministic=deterministic,
    )
    model = model.to(device)

    if model_name == "eegpt":
        head_params = []
        encoder_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "classifier" in name:
                head_params.append(param)
            else:
                encoder_params.append(param)
        param_groups = [
            {"params": head_params, "lr": max_lr},
            {"params": encoder_params, "lr": max_lr * encoder_lr_scale},
        ]
    else:
        param_groups = [{"params": list(model.parameters()), "lr": max_lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    total_steps = steps_per_epoch * max_epochs
    if model_name == "eegpt":
        scheduler: torch.optim.lr_scheduler.LRScheduler = (
            torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=[g["lr"] for g in param_groups],
                total_steps=total_steps,
                pct_start=0.2,
            )
        )
    else:
        warmup_steps = max(1, steps_per_epoch * min(5, max_epochs - 1))
        warm = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=5e-4
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warm, cos], milestones=[warmup_steps]
        )

    loss_fn = nn.CrossEntropyLoss()

    best_val_bacc = -1.0
    best_epoch = -1
    best_test_metrics: dict[str, float] = {}
    last_val_metrics: dict[str, float] = {}
    last_test_metrics: dict[str, float] = {}

    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n_train, generator=train_gen).to(device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            x_batch = x_train[idx]
            y_batch = y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16):
                logits = model(x_batch)
                loss = loss_fn(logits.float(), y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

        val_metrics = evaluate_model(
            model, x_val, y_val, eval_batch_size, device, use_amp=use_amp
        )
        if val_metrics["balanced_acc"] > best_val_bacc:
            best_val_bacc = val_metrics["balanced_acc"]
            best_epoch = epoch + 1
            best_test_metrics = evaluate_model(
                model, x_test, y_test, eval_batch_size, device, use_amp=use_amp
            )
        if epoch == max_epochs - 1:
            last_val_metrics = val_metrics
            last_test_metrics = evaluate_model(
                model, x_test, y_test, eval_batch_size, device, use_amp=use_amp
            )
        if model_name == "eegpt" and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(
                f"  [{model_name} | {bundle.source}:{cohort} | seed={seed}] "
                f"ep {epoch + 1}/{max_epochs}: val_bacc={val_metrics['balanced_acc']:.2f}% "
                f"best_val={best_val_bacc:.2f}% (ep {best_epoch}) "
                f"[{time.perf_counter() - t0:.1f}s]",
                flush=True,
            )

    elapsed_sec = time.perf_counter() - t0
    del x_train, y_train, x_val, x_test, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "model": model_name,
        "source": bundle.source,
        "cohort": cohort,
        "seed": seed,
        "train_trials": int(np.sum(train_idx)),
        "val_trials": int(np.sum(val_idx)),
        "test_trials": int(np.sum(test_idx)),
        "best_epoch": best_epoch,
        "best_val_balanced_acc": best_val_bacc,
        "test_at_best_val": best_test_metrics,
        "last_val": last_val_metrics,
        "test_at_last_epoch": last_test_metrics,
        "elapsed_sec": float(elapsed_sec),
    }


def summarize_condition(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed metrics into mean and sample std (ddof=1)."""
    bacc = [r["test_at_best_val"]["balanced_acc"] for r in seed_runs]
    f1w = [r["test_at_best_val"]["f1_weighted"] for r in seed_runs]
    kappa = [r["test_at_best_val"]["cohen_kappa"] for r in seed_runs]
    bacc_last = [r["test_at_last_epoch"]["balanced_acc"] for r in seed_runs]
    runtimes = [r["elapsed_sec"] for r in seed_runs]
    ddof = 1 if len(seed_runs) > 1 else 0
    return {
        "n_seeds": len(seed_runs),
        "train_trials": seed_runs[0]["train_trials"],
        "val_trials": seed_runs[0]["val_trials"],
        "test_trials": seed_runs[0]["test_trials"],
        "per_seed_balanced_acc": bacc,
        "balanced_acc_mean": float(np.mean(bacc)),
        "balanced_acc_std": float(np.std(bacc, ddof=ddof)),
        "f1_weighted_mean": float(np.mean(f1w)),
        "f1_weighted_std": float(np.std(f1w, ddof=ddof)),
        "cohen_kappa_mean": float(np.mean(kappa)),
        "cohen_kappa_std": float(np.std(kappa, ddof=ddof)),
        "last_epoch_balanced_acc_mean": float(np.mean(bacc_last)),
        "last_epoch_balanced_acc_std": float(np.std(bacc_last, ddof=ddof)),
        "total_runtime_sec": float(np.sum(runtimes)),
        "mean_seed_runtime_sec": float(np.mean(runtimes)),
        "runs": seed_runs,
    }


def collect_environment_info() -> dict[str, Any]:
    """Record software and hardware versions for provenance."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "mne": mne.__version__,
        "braindecode": braindecode.__version__,
        "moabb": moabb.__version__,
        "eegdash": eegdash.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "eeg_fm_bench_commit": EEG_FM_BENCH_COMMIT,
    }


def save_epoch_bundles_npz(
    path: Path,
    upstream_0: EpochBundle,
    upstream_1: EpochBundle,
    eegdash_0: EpochBundle,
) -> None:
    """Persist preprocessed 256 Hz epoch bundles for fast GPU benchmark reuse."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        u0_epochs=upstream_0.epochs_uv,
        u1_epochs=upstream_1.epochs_uv,
        e0_epochs=eegdash_0.epochs_uv,
        u_labels=upstream_0.labels,
        u_subjects=upstream_0.subjects,
        u_sessions=upstream_0.sessions.astype(str),
        u_runs=upstream_0.runs,
        u_splits=upstream_0.splits.astype(str),
        e_labels=eegdash_0.labels,
        e_subjects=eegdash_0.subjects,
        e_sessions=eegdash_0.sessions.astype(str),
        e_runs=eegdash_0.runs,
        e_splits=eegdash_0.splits.astype(str),
    )


def load_epoch_bundles_npz(
    path: Path,
) -> tuple[EpochBundle, EpochBundle, EpochBundle]:
    """Load cached 256 Hz epoch bundles saved by ``save_epoch_bundles_npz``."""
    with np.load(path, allow_pickle=False) as data:
        u_common = {
            "labels": data["u_labels"],
            "subjects": data["u_subjects"],
            "sessions": data["u_sessions"].astype(object),
            "runs": data["u_runs"],
            "splits": data["u_splits"].astype(object),
        }
        e_common = {
            "labels": data["e_labels"],
            "subjects": data["e_subjects"],
            "sessions": data["e_sessions"].astype(object),
            "runs": data["e_runs"],
            "splits": data["e_splits"].astype(object),
        }
        upstream_0 = EpochBundle(
            source="upstream_bnci",
            zero_based=True,
            epochs_uv=data["u0_epochs"],
            **u_common,
        )
        upstream_1 = EpochBundle(
            source="upstream_bnci_1based",
            zero_based=False,
            epochs_uv=data["u1_epochs"],
            **u_common,
        )
        eegdash_0 = EpochBundle(
            source="eegdash_nm000139",
            zero_based=True,
            epochs_uv=data["e0_epochs"],
            **e_common,
        )
    return upstream_0, upstream_1, eegdash_0


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via a sibling temporary file and atomic ``os.replace``.

    Ensures an interrupted ``--resume`` run never leaves a truncated JSON file
    on disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, default=asdict)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def resolve_cache_dirs(
    eegdash_cache_dir: Path | None, mne_data_dir: Path | None
) -> tuple[Path, Path | None]:
    """Resolve portable EEGDash and MNE/MOABB cache directories."""
    resolved_eegdash = (
        eegdash_cache_dir.expanduser()
        if eegdash_cache_dir is not None
        else Path(get_default_cache_dir())
    )
    if mne_data_dir is not None:
        resolved_mne: Path | None = mne_data_dir.expanduser()
    else:
        env_mne = os.environ.get("MNE_DATA") or mne.get_config("MNE_DATA")
        resolved_mne = Path(env_mne).expanduser() if env_mne else None
    return resolved_eegdash, resolved_mne


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Audit the 96-trial BCI IV-2a discrepancy (Issue #597) and run paired "
            "EEG-FM-Bench benchmarks on upstream BNCI vs EEGDash nm000139."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("audit", "benchmark", "all"),
        default="all",
        help="Execution stage (default: all).",
    )
    parser.add_argument(
        "--eegdash-cache-dir",
        type=Path,
        default=None,
        help=(
            "Cache directory for EEGDash nm000139 "
            "(defaults to eegdash.paths.get_default_cache_dir())."
        ),
    )
    parser.add_argument(
        "--mne-data-dir",
        type=Path,
        default=None,
        help=(
            "Cache directory for MOABB/MNE BNCI 2014-001 MAT files "
            "(defaults to MNE_DATA / MNE config)."
        ),
    )
    parser.add_argument(
        "--models",
        type=str,
        default="eegpt_frozen,eegnet",
        help="Comma-separated models to benchmark (eegpt, eegpt_frozen, eegnet).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2,3,4",
        help="Comma-separated random seeds (default: 0,1,2,3,4).",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Optional comma-separated subset of condition keys to run.",
    )
    parser.add_argument(
        "--include-1based-ablation",
        action="store_true",
        help="Also run upstream matched_5088 with 1-based (+4 ms) cue indexing.",
    )
    parser.add_argument(
        "--max-epochs-override",
        type=int,
        default=None,
        help="Optional epoch cap for quick smoke checks.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow EEGDashDataset to query/download missing nm000139 files.",
    )
    parser.add_argument(
        "--epochs-cache",
        type=Path,
        default=None,
        help="Optional .npz cache for preprocessed 256 Hz epochs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed (model, condition, seed) runs already in --output-json.",
    )
    parser.add_argument(
        "--fast-cudnn",
        action="store_true",
        help="Enable cuDNN benchmark mode instead of deterministic conv fallback.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full JSON results.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run audit and/or paired GPU benchmarks for Issue #597."""
    args = parse_args(argv)
    results: dict[str, Any] = {
        "environment": collect_environment_info(),
        "published_eegpt_table2": PUBLISHED_EEGPT_TABLE2,
    }

    if (
        args.stage == "benchmark"
        and args.epochs_cache is not None
        and args.epochs_cache.exists()
    ):
        print(f"Loading cached 256 Hz epochs from {args.epochs_cache}...")
        upstream_0, upstream_1, eegdash_0 = load_epoch_bundles_npz(args.epochs_cache)
    else:
        eegdash_cache_dir, mne_data_dir = resolve_cache_dirs(
            args.eegdash_cache_dir, args.mne_data_dir
        )
        print("Loading upstream BNCI2014_001 (18 MAT files)...")
        file_audits, upstream_runs, upstream_0, upstream_1 = load_upstream_bnci(
            mne_data_dir
        )
        print("Loading EEGDash nm000139 (108 BIDS recordings)...")
        eegdash_runs, eegdash_0 = load_eegdash_nm000139(
            eegdash_cache_dir, download=args.download
        )

        print("Running block, event, and signal parity audit...")
        audit = run_parity_audit(
            file_audits=file_audits,
            upstream_runs=upstream_runs,
            eegdash_runs=eegdash_runs,
            upstream_0=upstream_0,
            upstream_1=upstream_1,
            eegdash_0=eegdash_0,
        )
        results["audit"] = audit
        print(
            f"Audit complete: full={audit['split_counts_full']}, "
            f"range(3,num)={audit['split_counts_range3']}, "
            f"dropped={audit['total_dropped_by_range3']}, "
            f"raw_min_corr={audit['raw_250hz_parity']['min_corr']:.12f}, "
            f"epochs_256hz_corr={audit['epochs_256hz_parity_0based']['corr']:.12f}"
        )
        if args.epochs_cache is not None:
            save_epoch_bundles_npz(args.epochs_cache, upstream_0, upstream_1, eegdash_0)
            print(f"Saved preprocessed 256 Hz epochs cache to {args.epochs_cache}")

    if args.stage in ("benchmark", "all"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

        eegpt_template: EEGPT | None = None
        frozen_embeddings: dict[str, np.ndarray] = {}
        if "eegpt" in models or "eegpt_frozen" in models:
            results["eegpt_checkpoint"] = inspect_eegpt_checkpoint()
            print(
                f"Loaded EEGPT checkpoint metadata: "
                f"{results['eegpt_checkpoint']['repo_id']}@"
                f"{results['eegpt_checkpoint']['commit_sha'][:12]}"
            )
            eegpt_template = load_pretrained_eegpt_template()
        if "eegpt_frozen" in models and eegpt_template is not None:
            print("Extracting frozen pretrained EEGPT 512-d embeddings...")
            t_emb = time.perf_counter()
            frozen_embeddings["upstream_bnci"] = extract_eegpt_pooled_embeddings(
                eegpt_template, upstream_0.epochs_uv, device
            )
            frozen_embeddings["eegdash_nm000139"] = extract_eegpt_pooled_embeddings(
                eegpt_template, eegdash_0.epochs_uv, device
            )
            if args.include_1based_ablation:
                frozen_embeddings["upstream_bnci_1based"] = (
                    extract_eegpt_pooled_embeddings(
                        eegpt_template, upstream_1.epochs_uv, device
                    )
                )
            u_emb = frozen_embeddings["upstream_bnci"].astype(np.float64)
            e_emb = frozen_embeddings["eegdash_nm000139"].astype(np.float64)
            cos_0 = np.sum(u_emb * e_emb, axis=1) / (
                np.linalg.norm(u_emb, axis=1) * np.linalg.norm(e_emb, axis=1) + 1e-12
            )
            emb_parity: dict[str, Any] = {
                "extraction_sec": float(time.perf_counter() - t_emb),
                "upstream_vs_eegdash_cosine_mean": float(np.mean(cos_0)),
                "upstream_vs_eegdash_cosine_min": float(np.min(cos_0)),
                "upstream_vs_eegdash_l2_mean": float(
                    np.mean(np.linalg.norm(e_emb - u_emb, axis=1))
                ),
            }
            if "upstream_bnci_1based" in frozen_embeddings:
                u1_emb = frozen_embeddings["upstream_bnci_1based"].astype(np.float64)
                cos_1 = np.sum(u_emb * u1_emb, axis=1) / (
                    np.linalg.norm(u_emb, axis=1) * np.linalg.norm(u1_emb, axis=1)
                    + 1e-12
                )
                emb_parity["upstream_0based_vs_1based_4ms_cosine_mean"] = float(
                    np.mean(cos_1)
                )
                emb_parity["upstream_0based_vs_1based_4ms_cosine_min"] = float(
                    np.min(cos_1)
                )
            results["eegpt_embedding_parity"] = emb_parity
            print(f"EEGPT frozen embedding parity: {json.dumps(emb_parity, indent=2)}")

        conditions: list[tuple[str, EpochBundle, str]] = [
            ("upstream_matched_5088", upstream_0, "matched_5088"),
            ("eegdash_matched_5088", eegdash_0, "matched_5088"),
            ("upstream_full_5184", upstream_0, "full"),
            ("eegdash_full_5184", eegdash_0, "full"),
        ]
        if args.include_1based_ablation:
            conditions.append(
                ("upstream_matched_5088_1based_4ms", upstream_1, "matched_5088")
            )
        if args.conditions:
            wanted = {c.strip() for c in args.conditions.split(",") if c.strip()}
            conditions = [c for c in conditions if c[0] in wanted]
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")

        existing_benchmarks: dict[str, Any] = {}
        if args.resume and args.output_json is not None and args.output_json.exists():
            prior = json.loads(args.output_json.read_text(encoding="utf-8"))
            existing_benchmarks = prior.get("benchmarks", {})

        benchmark_results: dict[str, Any] = copy.deepcopy(existing_benchmarks)
        deterministic = not args.fast_cudnn
        for model_name in models:
            model_dict: dict[str, Any] = benchmark_results.setdefault(
                model_name, {"conditions": {}, "equivalence": {}}
            )
            for cond_key, bundle, cohort in conditions:
                prior_runs = {
                    int(r["seed"]): r
                    for r in model_dict["conditions"].get(cond_key, {}).get("runs", [])
                }
                seed_runs: list[dict[str, Any]] = []
                for seed in seeds:
                    if seed in prior_runs:
                        rec = prior_runs[seed]
                        seed_runs.append(rec)
                        print(
                            f"[{model_name} | {cond_key} | seed={seed}] "
                            f"(resumed) test_bacc={rec['test_at_best_val']['balanced_acc']:.2f}%"
                        )
                        continue
                    if model_name == "eegpt_frozen":
                        rec = train_frozen_eegpt_seed(
                            embeddings=frozen_embeddings[bundle.source],
                            bundle=bundle,
                            cohort=cohort,
                            seed=seed,
                            device=device,
                            max_epochs_override=args.max_epochs_override,
                            deterministic=deterministic,
                        )
                    else:
                        rec = train_single_seed(
                            model_name=model_name,
                            bundle=bundle,
                            cohort=cohort,
                            seed=seed,
                            device=device,
                            eegpt_template=eegpt_template,
                            max_epochs_override=args.max_epochs_override,
                            deterministic=deterministic,
                        )
                    seed_runs.append(rec)
                    print(
                        f"[{model_name} | {cond_key} | seed={seed}] "
                        f"best_ep={rec['best_epoch']} "
                        f"val_bacc={rec['best_val_balanced_acc']:.2f}% "
                        f"test_bacc={rec['test_at_best_val']['balanced_acc']:.2f}% "
                        f"({rec['elapsed_sec']:.1f}s)"
                    )
                    model_dict["conditions"][cond_key] = summarize_condition(seed_runs)
                    results["benchmarks"] = benchmark_results
                    if args.output_json is not None:
                        write_json_atomic(args.output_json, results)
                summary = summarize_condition(seed_runs)
                model_dict["conditions"][cond_key] = summary
                print(
                    f"==> {model_name} | {cond_key}: "
                    f"B-Acc={summary['balanced_acc_mean']:.2f} +/- "
                    f"{summary['balanced_acc_std']:.2f}%, "
                    f"F1={summary['f1_weighted_mean']:.2f} +/- "
                    f"{summary['f1_weighted_std']:.2f}%, "
                    f"Kappa={summary['cohen_kappa_mean']:.2f} +/- "
                    f"{summary['cohen_kappa_std']:.2f}%"
                )

            if len(seeds) >= 2:
                conds = model_dict["conditions"]
                if "upstream_matched_5088" in conds and "eegdash_matched_5088" in conds:
                    model_dict["equivalence"]["matched_5088_upstream_vs_eegdash"] = (
                        evaluate_equivalence(
                            conds["upstream_matched_5088"]["per_seed_balanced_acc"],
                            conds["eegdash_matched_5088"]["per_seed_balanced_acc"],
                        )
                    )
                if "upstream_full_5184" in conds and "eegdash_full_5184" in conds:
                    model_dict["equivalence"]["full_5184_upstream_vs_eegdash"] = (
                        evaluate_equivalence(
                            conds["upstream_full_5184"]["per_seed_balanced_acc"],
                            conds["eegdash_full_5184"]["per_seed_balanced_acc"],
                        )
                    )
                if "eegdash_matched_5088" in conds and "eegdash_full_5184" in conds:
                    model_dict["equivalence"]["eegdash_matched_5088_vs_full_5184"] = (
                        evaluate_equivalence(
                            conds["eegdash_matched_5088"]["per_seed_balanced_acc"],
                            conds["eegdash_full_5184"]["per_seed_balanced_acc"],
                        )
                    )
                if (
                    "upstream_matched_5088" in conds
                    and "upstream_matched_5088_1based_4ms" in conds
                ):
                    model_dict["equivalence"]["upstream_0based_vs_1based_4ms"] = (
                        evaluate_equivalence(
                            conds["upstream_matched_5088"]["per_seed_balanced_acc"],
                            conds["upstream_matched_5088_1based_4ms"][
                                "per_seed_balanced_acc"
                            ],
                        )
                    )
            benchmark_results[model_name] = model_dict

        results["benchmarks"] = benchmark_results

    if args.output_json is not None:
        write_json_atomic(args.output_json, results)
        print(f"Wrote results JSON to {args.output_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
