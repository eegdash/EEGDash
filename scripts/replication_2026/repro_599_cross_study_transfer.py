#!/usr/bin/env python3
"""Issue #599 replication: bidirectional cross-study MI transfer (BCI IV-2a <-> Cho2017).

Evaluates left-hand vs right-hand motor-imagery classification across
``nm000139`` (BCI Competition IV-2a, 9 participants, 22 EEG channels, 250 Hz)
and ``nm000245`` (Cho2017, 52 participants, 64 EEG channels, 512 Hz) using one
shared EEGDash selection, discontinuity-guarded preprocessing, and evaluation
pipeline.

Key invariants enforced by this module
--------------------------------------
1. **Verified 22-channel alignment & units**: every recording is aligned to the
   canonical 22-channel BCI IV-2a order and verified to report volts
   (``FIFF_UNIT_V``).
2. **Explicit label canonicalization**: local numeric trigger value ``2`` denotes
   ``left_hand`` in ``nm000139`` and ``right_hand`` in ``nm000245``. Every
   ``events.tsv`` table is validated against dataset-specific ``(value,
   trial_type)`` expectations before mapping to ``{"left_hand": 0,
   "right_hand": 1}``.
3. **Pre-filter discontinuity guard (``moabb#1340``)**: flat zero-padding buffers
   (such as the 500-sample inter-block zero pad in ``nm000245``), ``BAD_*``
   spans, large step discontinuities, and concatenated-trial seams are detected
   and segmented *before* 4–40 Hz FIR bandpass filtering so no filter kernel
   crosses a discontinuity.
4. **Locked common input pipeline**: 22 BCI IV-2a channels -> average reference
   on those 22 channels -> 4–40 Hz zero-phase FIR bandpass per continuous
   segment -> resample to 128 Hz -> epoch ``[1, 3)`` s post-cue (256 samples) ->
   reset metadata index.
5. **Zero leakage**: target datasets are completely held out from training,
   scaling, hyperparameter tuning, and early stopping. Split manifests are
   checked for zero participant and recording overlap, and within-session
   shuffled-label controls verify chance (~50%) balanced accuracy.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
import torch
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from braindecode.models import EEGNet
from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

DATASET_BCI2A = "nm000139"
DATASET_CHO2017 = "nm000245"

CANONICAL_CHANNELS: tuple[str, ...] = (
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

CANONICAL_LABEL_MAP: dict[str, int] = {
    "left_hand": 0,
    "right_hand": 1,
}

# Dataset-specific (numeric value -> BIDS trial_type) tables verified from
# NEMAR BIDS sidecars. Note that value == 2 denotes OPPOSITE hands across
# nm000139 (left_hand) and nm000245 (right_hand).
EXPECTED_DATASET_VALUE_MAP: dict[str, dict[int, str]] = {
    DATASET_BCI2A: {
        1: "feet",
        2: "left_hand",
        3: "right_hand",
        4: "tongue",
    },
    DATASET_CHO2017: {
        1: "left_hand",
        2: "right_hand",
    },
}

EXPECTED_ELIGIBLE_LR_EVENTS: dict[str, int] = {
    DATASET_BCI2A: 2592,
    DATASET_CHO2017: 10520,
}

BANDPASS_LOW_HZ = 4.0
BANDPASS_HIGH_HZ = 40.0
BANDPASS_L_TRANS_HZ = 2.0
# MNE firwin filter length for 2.0 Hz transition bandwidth is ~3.3 / 2.0 = 1.65 s,
# so half-length is ~0.825 s. Use 0.85 s guard margin around [1, 3) s epochs.
FILTER_GUARD_HALF_S = 0.85
TARGET_SFREQ_HZ = 128.0
EPOCH_TMIN_S = 1.0
EPOCH_TMAX_S = 3.0
EPOCH_N_TIMES = 256
MU_BAND_HZ = (8.0, 12.0)
BETA_BAND_HZ = (13.0, 30.0)
FIFF_UNIT_V = 107

LR_C_GRID: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0)
_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logistic_regression(c_val: float, seed: int) -> LogisticRegression:
    """Create a balanced LogisticRegression compatible with scikit-learn <1.10 and >=1.10."""
    kwargs: dict[str, Any] = {
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": seed,
    }
    if _LR_USES_ALPHA:
        kwargs["alpha"] = 1.0 / float(c_val)
    else:
        kwargs["C"] = float(c_val)
    return LogisticRegression(**kwargs)


@dataclass
class RecordingAudit:
    """Per-recording verification, discontinuity, and QC summary."""

    dataset: str
    subject: str
    session: str
    run: str
    bidspath: str
    sfreq_hz: float
    n_times: int
    n_chans_raw: int
    units_verified_volts: bool
    channels_verified: bool
    eligible_lr_events: int
    retained_epochs: int
    excluded_epochs: int
    exclusion_reasons: dict[str, int]
    n_flat_spans: int
    flat_samples_total: int
    n_bad_spans: int
    n_step_jumps: int
    concatenated_trials_detected: bool
    n_continuous_segments: int
    filtered_epoch_rms_uv: float


def canonicalize_events_table(
    events_df: pd.DataFrame,
    dataset_id: str,
) -> pd.DataFrame:
    """Validate dataset-specific ``(value, trial_type)`` pairs and map to 0/1.

    Parameters
    ----------
    events_df : pandas.DataFrame
        BIDS ``events.tsv`` table containing ``onset``, ``trial_type``, and
        ``value`` columns.
    dataset_id : str
        EEGDash dataset identifier (``"nm000139"`` or ``"nm000245"``).

    Returns
    -------
    pandas.DataFrame
        Filtered table with only ``left_hand`` (``target=0``) and
        ``right_hand`` (``target=1``) events and a reset integer index.

    Raises
    ------
    ValueError
        If required columns are missing, ``dataset_id`` is unknown, or any
        observed ``(value, trial_type)`` pair contradicts the dataset contract.

    """
    required = {"onset", "trial_type", "value"}
    missing = required - set(events_df.columns)
    if missing:
        raise ValueError(
            f"{dataset_id}: events table missing columns {sorted(missing)}"
        )
    if dataset_id not in EXPECTED_DATASET_VALUE_MAP:
        raise ValueError(f"Unsupported dataset_id for label mapping: {dataset_id!r}")

    expected_map = EXPECTED_DATASET_VALUE_MAP[dataset_id]
    observed_pairs = (
        events_df[["value", "trial_type"]]
        .dropna()
        .drop_duplicates()
        .itertuples(index=False)
    )
    for raw_val, trial_type in observed_pairs:
        code = int(raw_val)
        tt = str(trial_type).strip()
        if code not in expected_map or expected_map[code] != tt:
            raise ValueError(
                f"{dataset_id}: unexpected (value={code}, trial_type={tt!r}); "
                f"expected mapping {expected_map}"
            )

    out = events_df.copy()
    out["trial_type"] = out["trial_type"].astype(str).str.strip()
    out["value"] = out["value"].astype(int)
    out = out[out["trial_type"].isin(CANONICAL_LABEL_MAP)].copy()
    out["target"] = out["trial_type"].map(CANONICAL_LABEL_MAP).astype(int)
    out["onset"] = out["onset"].astype(float)
    return out.reset_index(drop=True)


def align_raw_channels_and_verify_units(
    raw: mne.io.BaseRaw,
    channels: Sequence[str] = CANONICAL_CHANNELS,
) -> mne.io.BaseRaw:
    """Pick and reorder raw EEG channels to canonical order and verify volts.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Loaded or lazy MNE Raw object.
    channels : sequence of str
        Required ordered channel names (default: 22 BCI IV-2a channels).

    Returns
    -------
    mne.io.BaseRaw
        Copied Raw object containing exactly ``channels`` in exact order.

    Raises
    ------
    ValueError
        If any required channel is absent or any picked channel is not in volts.

    """
    ordered = list(channels)
    present = set(raw.ch_names)
    missing = [ch for ch in ordered if ch not in present]
    if missing:
        raise ValueError(f"Recording missing required canonical channels: {missing}")

    aligned = raw.copy().pick(ordered)
    aligned.reorder_channels(ordered)

    if list(aligned.ch_names) != ordered:
        raise ValueError("Channel reorder verification failed.")

    bad_units = [
        (ch["ch_name"], int(ch["unit"]))
        for ch in aligned.info["chs"]
        if int(ch["unit"]) != FIFF_UNIT_V
    ]
    if bad_units:
        raise ValueError(f"Channels not stored in volts (FIFF_UNIT_V=107): {bad_units}")
    return aligned


def _merge_sample_spans(
    spans: Sequence[tuple[int, int]],
    n_times: int,
) -> list[tuple[int, int]]:
    """Clamp and merge overlapping ``[start, end)`` sample spans."""
    cleaned = [
        (max(0, int(start)), min(n_times, int(end)))
        for start, end in spans
        if int(end) > int(start)
    ]
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[tuple[int, int]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _detect_flat_padding_spans(
    data: np.ndarray,
    flat_tol: float = 1e-12,
    min_flat_samples: int = 10,
) -> list[tuple[int, int]]:
    """Detect contiguous flat/zero-padded runs across all channels.

    Parameters
    ----------
    data : np.ndarray, shape (n_chans, n_times)
        Raw signal in volts before filtering.
    flat_tol : float
        Maximum per-sample absolute change across all channels considered flat.
    min_flat_samples : int
        Minimum contiguous constant samples required to flag a padding span.

    Returns
    -------
    list of (int, int)
        Half-open sample intervals ``[start, end)`` of flat padding segments.

    """
    n_times = data.shape[1]
    if n_times < min_flat_samples + 1:
        return []

    max_abs_diff = np.max(np.abs(np.diff(data, axis=1)), axis=0)
    is_flat_step = max_abs_diff <= flat_tol
    padded = np.concatenate(([False], is_flat_step, [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) + 1  # inclusive sample -> half-open end

    spans: list[tuple[int, int]] = []
    for start, end in zip(starts, ends):
        if int(end - start) >= min_flat_samples:
            spans.append((int(start), int(end)))
    return spans


def _detect_step_jumps(
    data: np.ndarray,
    excluded_mask: np.ndarray,
    jump_ratio_threshold: float = 40.0,
) -> list[int]:
    """Detect sample transitions with extreme relative step discontinuities.

    Parameters
    ----------
    data : np.ndarray, shape (n_chans, n_times)
        Raw signal in volts before filtering.
    excluded_mask : np.ndarray, shape (n_times,), dtype=bool
        Samples already excluded as flat-padding or ``BAD_*`` spans.
    jump_ratio_threshold : float
        Threshold on ``max_ch(|diff| / median_valid(|diff|))`` above which a
        transition is flagged as a discontinuity seam.

    Returns
    -------
    list of int
        Sorted sample indices ``k`` denoting a seam between sample ``k - 1``
        and sample ``k``.

    """
    if data.shape[1] < 4:
        return []
    abs_diff = np.abs(np.diff(data, axis=1))
    valid_step = (~excluded_mask[:-1]) & (~excluded_mask[1:])
    if not np.any(valid_step):
        return []

    medians = np.median(abs_diff[:, valid_step], axis=1, keepdims=True)
    scale = np.maximum(medians, 1e-12)
    rel_jump = np.max(abs_diff / scale, axis=0)
    jump_steps = np.flatnonzero(valid_step & (rel_jump >= jump_ratio_threshold))
    return [int(idx + 1) for idx in jump_steps]


def _detect_concatenated_trial_seams(
    events_df: pd.DataFrame,
    sfreq: float,
    n_times: int,
    flat_spans: Sequence[tuple[int, int]],
) -> tuple[bool, list[int]]:
    """Detect MOABB-style concatenated-trial recordings (e.g. Cho2017).

    In ``nm000245`` (``moabb#1340``), non-continuous 7-second trial snippets
    (``[-2, +5)`` s around each cue) are concatenated back-to-back with a
    500-sample zero buffer separating the ``left_hand`` and ``right_hand``
    blocks. When a recording exhibits both an interior flat padding buffer and
    uniform inter-trial spacing within blocks, every trial-start seam is
    returned so each trial snippet is filtered independently without any FIR
    kernel crossing a concatenation boundary.
    """
    if not flat_spans or len(events_df) < 4:
        return False, []

    onsets = np.sort(events_df["onset"].to_numpy(dtype=float))
    flat_intervals_s = [(s / sfreq, e / sfreq) for s, e in flat_spans]

    within_block_diffs: list[float] = []
    for t_prev, t_next in zip(onsets[:-1], onsets[1:]):
        crosses_flat = any(
            t_prev < f_end and t_next > f_start for f_start, f_end in flat_intervals_s
        )
        if not crosses_flat:
            within_block_diffs.append(float(t_next - t_prev))

    if not within_block_diffs:
        return False, []

    diffs = np.asarray(within_block_diffs, dtype=float)
    modal_dt = float(np.median(diffs))
    if modal_dt <= 0.0:
        return False, []

    # Check if >= 90% of within-block inter-cue intervals match the modal
    # cadence within 2 ms (exact 7.000 s cadence in Cho2017).
    near_modal = np.abs(diffs - modal_dt) <= 2e-3
    if float(np.mean(near_modal)) < 0.90:
        return False, []

    # Anchor pre-cue offset from the first trial onset (e.g. ~2.0 s in Cho2017).
    pre_cue_s = float(onsets[0])
    if pre_cue_s <= 0.0 or pre_cue_s >= modal_dt:
        return False, []

    seams: set[int] = set()
    for onset in onsets:
        start_idx = int(round((onset - pre_cue_s) * sfreq))
        end_idx = int(round((onset - pre_cue_s + modal_dt) * sfreq))
        if 0 < start_idx < n_times:
            seams.add(start_idx)
        if 0 < end_idx < n_times:
            seams.add(end_idx)
    return True, sorted(seams)


def detect_discontinuities_before_filtering(
    data: np.ndarray,
    sfreq: float,
    bad_spans_samples: Sequence[tuple[int, int]] = (),
    events_df: pd.DataFrame | None = None,
    flat_tol: float = 1e-12,
    min_flat_samples: int = 10,
    jump_ratio_threshold: float = 40.0,
) -> dict[str, Any]:
    """Detect padding, ``BAD_*``, step-jump, and trial-concatenation seams.

    Operates strictly on raw data *before* bandpass filtering and returns
    maximal continuous sample intervals ``[(seg_start, seg_end), ...]`` that
    are free of flat buffers, bad spans, and concatenation discontinuities.

    Parameters
    ----------
    data : np.ndarray, shape (n_chans, n_times)
        Aligned 22-channel EEG array in volts.
    sfreq : float
        Native recording sampling rate in Hz.
    bad_spans_samples : sequence of (int, int)
        Sample spans derived from MNE ``BAD_*`` annotations.
    events_df : pandas.DataFrame or None
        Canonicalized event table used to check for MOABB concatenated-trial
        cadence when flat zero-padding buffers are present.
    flat_tol : float
        Flat-sample tolerance in volts.
    min_flat_samples : int
        Minimum flat run length in samples.
    jump_ratio_threshold : float
        Relative step-jump ratio threshold.

    Returns
    -------
    dict
        Keys: ``flat_spans``, ``bad_spans``, ``step_jumps``,
        ``concatenated_trials_detected``, ``concatenated_seams``,
        ``continuous_segments``.

    """
    n_times = data.shape[1]
    flat_spans = _detect_flat_padding_spans(
        data, flat_tol=flat_tol, min_flat_samples=min_flat_samples
    )
    bad_spans = _merge_sample_spans(bad_spans_samples, n_times)
    all_excluded = _merge_sample_spans(list(flat_spans) + list(bad_spans), n_times)

    excluded_mask = np.zeros(n_times, dtype=bool)
    for start, end in all_excluded:
        excluded_mask[start:end] = True

    step_jumps = _detect_step_jumps(
        data, excluded_mask=excluded_mask, jump_ratio_threshold=jump_ratio_threshold
    )

    concat_detected = False
    concat_seams: list[int] = []
    if events_df is not None:
        concat_detected, concat_seams = _detect_concatenated_trial_seams(
            events_df=events_df,
            sfreq=sfreq,
            n_times=n_times,
            flat_spans=flat_spans,
        )

    split_points = sorted(set(step_jumps) | set(concat_seams))

    # Build valid intervals outside all_excluded spans, then split at seams.
    valid_blocks: list[tuple[int, int]] = []
    cursor = 0
    for start, end in all_excluded:
        if start > cursor:
            valid_blocks.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < n_times:
        valid_blocks.append((cursor, n_times))

    continuous_segments: list[tuple[int, int]] = []
    for blk_start, blk_end in valid_blocks:
        inner_cuts = [pt for pt in split_points if blk_start < pt < blk_end]
        seg_cursor = blk_start
        for cut in inner_cuts:
            continuous_segments.append((seg_cursor, cut))
            seg_cursor = cut
        continuous_segments.append((seg_cursor, blk_end))

    return {
        "flat_spans": flat_spans,
        "bad_spans": bad_spans,
        "step_jumps": step_jumps,
        "concatenated_trials_detected": concat_detected,
        "concatenated_seams": concat_seams,
        "continuous_segments": continuous_segments,
    }


def _extract_bad_annotation_spans(raw: mne.io.BaseRaw) -> list[tuple[int, int]]:
    """Convert MNE ``BAD_*`` annotations into ``[start, end)`` sample spans."""
    sfreq = float(raw.info["sfreq"])
    spans: list[tuple[int, int]] = []
    for ann in raw.annotations:
        desc = str(ann["description"])
        if desc.upper().startswith("BAD"):
            start = int(math.floor(float(ann["onset"]) * sfreq))
            end = int(math.ceil((float(ann["onset"]) + float(ann["duration"])) * sfreq))
            spans.append((start, end))
    return spans


def preprocess_recording_to_epochs(
    raw: mne.io.BaseRaw,
    events_df: pd.DataFrame,
    dataset_id: str,
    subject: str,
    session: str,
    run: str,
    bidspath: str,
    channels: Sequence[str] = CANONICAL_CHANNELS,
    filter_guard_half_s: float = FILTER_GUARD_HALF_S,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, RecordingAudit]:
    """Run the locked common preprocessing pipeline on one recording.

    Steps (strict order)
    --------------------
    1. Align to verified 22 BCI IV-2a channels and check volt units.
    2. Canonicalize ``events_df`` (verifying dataset-specific value->hand map).
    3. Detect flat padding, ``BAD_*`` spans, step discontinuities, and
       concatenated-trial seams *before* filtering.
    4. Average reference across the 22 canonical channels.
    5. Within each continuous segment long enough for the FIR filter, apply
       4–40 Hz zero-phase FIR bandpass filtering and resample to 128 Hz.
    6. Extract ``[1, 3)`` s epochs (256 samples) only when both the epoch and
       its filter-support guard window ``[1 - guard, 3 + guard]`` s lie inside
       one clean continuous segment. Reject non-finite or flat-channel epochs.

    Returns
    -------
    X : np.ndarray, shape (n_retained, 22, 256), dtype=float32
        Bandpass-filtered, average-referenced epochs in volts at 128 Hz.
    y : np.ndarray, shape (n_retained,), dtype=int64
        Canonical targets (``0=left_hand``, ``1=right_hand``).
    meta : pandas.DataFrame
        Per-epoch metadata with reset index.
    audit : RecordingAudit
        Verification, discontinuity, and QC counts for this recording.

    """
    aligned = align_raw_channels_and_verify_units(raw, channels=channels)
    aligned.load_data()
    canon_events = canonicalize_events_table(events_df, dataset_id=dataset_id)

    sfreq = float(aligned.info["sfreq"])
    n_times = int(aligned.n_times)
    raw_data = aligned.get_data()

    bad_spans = _extract_bad_annotation_spans(aligned)
    disc = detect_discontinuities_before_filtering(
        data=raw_data,
        sfreq=sfreq,
        bad_spans_samples=bad_spans,
        events_df=canon_events,
    )

    # Instantaneous common average reference across the 22 canonical channels.
    car_data = raw_data - np.mean(raw_data, axis=0, keepdims=True)
    # Minimum continuous segment length for MNE 4-40 Hz firwin filter
    # (transition bandwidth 2.0 Hz -> filter length ~1.65 s).
    min_filter_samples = int(math.ceil(2.0 * sfreq))

    # Map each event to its enclosing continuous segment (if fully guarded).
    segments: list[tuple[int, int]] = disc["continuous_segments"]
    seg_events: dict[int, list[tuple[int, pd.Series]]] = {}
    exclusion_counts: Counter[str] = Counter()

    for ev_idx, row in canon_events.iterrows():
        onset_s = float(row["onset"])
        guard_start = int(
            math.floor((onset_s + EPOCH_TMIN_S - filter_guard_half_s) * sfreq)
        )
        guard_end = int(
            math.ceil((onset_s + EPOCH_TMAX_S + filter_guard_half_s) * sfreq)
        )
        ep_start = int(math.floor((onset_s + EPOCH_TMIN_S) * sfreq))
        ep_end = int(math.ceil((onset_s + EPOCH_TMAX_S) * sfreq))

        if ep_start < 0 or ep_end > n_times:
            exclusion_counts["epoch_out_of_recording_bounds"] += 1
            continue

        matched_seg = -1
        for seg_idx, (seg_start, seg_end) in enumerate(segments):
            if seg_start <= guard_start and guard_end <= seg_end:
                matched_seg = seg_idx
                break

        if matched_seg < 0:
            exclusion_counts["discontinuity_or_padding_within_filter_guard"] += 1
            continue

        seg_start, seg_end = segments[matched_seg]
        if (seg_end - seg_start) < min_filter_samples:
            exclusion_counts["segment_shorter_than_filter_length"] += 1
            continue

        seg_events.setdefault(matched_seg, []).append((int(ev_idx), row))

    epochs_list: list[np.ndarray] = []
    targets_list: list[int] = []
    meta_rows: list[dict[str, Any]] = []
    participant_key = f"{dataset_id}:{subject}"

    for seg_idx, ev_items in sorted(seg_events.items()):
        seg_start, seg_end = segments[seg_idx]
        seg_array = np.ascontiguousarray(
            car_data[:, seg_start:seg_end], dtype=np.float64
        )
        filtered = mne.filter.filter_data(
            seg_array,
            sfreq=sfreq,
            l_freq=BANDPASS_LOW_HZ,
            h_freq=BANDPASS_HIGH_HZ,
            l_trans_bandwidth=BANDPASS_L_TRANS_HZ,
            fir_design="firwin",
            verbose=False,
        )
        if abs(sfreq - TARGET_SFREQ_HZ) > 1e-6:
            # Polyphase/FFT resampling via MNE public API.
            resampled = mne.filter.resample(
                filtered,
                up=TARGET_SFREQ_HZ,
                down=sfreq,
                npad="auto",
                verbose=False,
            )
        else:
            resampled = filtered

        seg_start_s = seg_start / sfreq
        n_resamp = resampled.shape[1]

        for ev_idx, row in ev_items:
            onset_s = float(row["onset"])
            rel_start = int(
                round((onset_s + EPOCH_TMIN_S - seg_start_s) * TARGET_SFREQ_HZ)
            )
            rel_end = rel_start + EPOCH_N_TIMES
            if rel_start < 0 or rel_end > n_resamp:
                exclusion_counts["resampled_epoch_out_of_segment_bounds"] += 1
                continue

            ep = resampled[:, rel_start:rel_end]
            if not np.all(np.isfinite(ep)):
                exclusion_counts["non_finite_values"] += 1
                continue
            if float(np.min(np.std(ep, axis=1))) <= 1e-12:
                exclusion_counts["flat_channel_in_epoch"] += 1
                continue

            epochs_list.append(ep.astype(np.float32, copy=False))
            targets_list.append(int(row["target"]))
            meta_rows.append(
                {
                    "dataset": dataset_id,
                    "subject": str(subject),
                    "participant_key": participant_key,
                    "session": str(session),
                    "run": str(run),
                    "bidspath": str(bidspath),
                    "event_index": int(ev_idx),
                    "onset_s": onset_s,
                    "trial_type": str(row["trial_type"]),
                    "raw_value": int(row["value"]),
                    "target": int(row["target"]),
                }
            )

    if epochs_list:
        X = np.stack(epochs_list, axis=0)
        y = np.asarray(targets_list, dtype=np.int64)
        meta = pd.DataFrame(meta_rows).reset_index(drop=True)
        rms_uv = float(np.sqrt(np.mean(X.astype(np.float64) ** 2)) * 1e6)
    else:
        X = np.empty((0, len(channels), EPOCH_N_TIMES), dtype=np.float32)
        y = np.empty((0,), dtype=np.int64)
        meta = pd.DataFrame(
            columns=[
                "dataset",
                "subject",
                "participant_key",
                "session",
                "run",
                "bidspath",
                "event_index",
                "onset_s",
                "trial_type",
                "raw_value",
                "target",
            ]
        )
        rms_uv = 0.0

    flat_samples_total = sum(end - start for start, end in disc["flat_spans"])
    audit = RecordingAudit(
        dataset=dataset_id,
        subject=str(subject),
        session=str(session),
        run=str(run),
        bidspath=str(bidspath),
        sfreq_hz=sfreq,
        n_times=n_times,
        n_chans_raw=len(raw.ch_names),
        units_verified_volts=True,
        channels_verified=True,
        eligible_lr_events=int(len(canon_events)),
        retained_epochs=int(len(y)),
        excluded_epochs=int(len(canon_events) - len(y)),
        exclusion_reasons=dict(sorted(exclusion_counts.items())),
        n_flat_spans=len(disc["flat_spans"]),
        flat_samples_total=int(flat_samples_total),
        n_bad_spans=len(disc["bad_spans"]),
        n_step_jumps=len(disc["step_jumps"]),
        concatenated_trials_detected=bool(disc["concatenated_trials_detected"]),
        n_continuous_segments=len(segments),
        filtered_epoch_rms_uv=rms_uv,
    )
    return X, y, meta, audit


def _resolve_events_tsv_path(recording: Any, cache_dir: Path) -> Path:
    """Locate the cached BIDS ``events.tsv`` sidecar for an EEGDash recording."""
    storage = recording.record.get("storage", {}) or {}
    dep_keys = storage.get("dep_keys", []) or []
    dataset_id = str(recording.record["dataset"])
    for key in dep_keys:
        if str(key).endswith("_events.tsv"):
            candidate = cache_dir / dataset_id / str(key)
            if candidate.exists():
                return candidate

    raw_key = str(storage.get("raw_key", ""))
    if raw_key:
        guessed = cache_dir / dataset_id / raw_key.replace("_eeg.bdf", "_events.tsv")
        if guessed.exists():
            return guessed

    raise FileNotFoundError(
        f"Could not locate cached events.tsv for {recording.record.get('bidspath')}"
    )


def load_and_preprocess_dataset(
    dataset_id: str,
    cache_dir: Path,
    max_subjects: int | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[RecordingAudit]]:
    """Load an EEGDash dataset and run the locked common pipeline on every recording.

    Parameters
    ----------
    dataset_id : str
        ``"nm000139"`` or ``"nm000245"``.
    cache_dir : Path
        EEGDash local cache directory.
    max_subjects : int or None
        Optional deterministic subject cap (sorted by subject ID) for smoke runs.

    Returns
    -------
    X : np.ndarray, shape (n_epochs, 22, 256), dtype=float32
    y : np.ndarray, shape (n_epochs,), dtype=int64
    metadata : pandas.DataFrame
        Concatenated epoch metadata with reset index.
    audits : list of RecordingAudit

    """
    ds = EEGDashDataset(cache_dir=str(cache_dir), dataset=dataset_id, n_jobs=1)
    recordings = list(ds.datasets)

    # Sort deterministically by (subject_numeric_or_str, session, run).
    recordings.sort(
        key=lambda rec: (
            int(rec.record["subject"])
            if str(rec.record["subject"]).isdigit()
            else str(rec.record["subject"]),
            str(rec.record.get("session", "")),
            str(rec.record.get("run", "")),
        )
    )

    if max_subjects is not None:
        unique_subs = []
        seen = set()
        for rec in recordings:
            sub = str(rec.record["subject"])
            if sub not in seen:
                seen.add(sub)
                unique_subs.append(sub)
        allowed = set(unique_subs[:max_subjects])
        recordings = [r for r in recordings if str(r.record["subject"]) in allowed]

    all_X: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_meta: list[pd.DataFrame] = []
    audits: list[RecordingAudit] = []

    for rec in recordings:
        raw = rec.raw
        events_path = _resolve_events_tsv_path(rec, cache_dir=cache_dir)
        events_df = pd.read_csv(events_path, sep="\t")
        X_rec, y_rec, meta_rec, audit = preprocess_recording_to_epochs(
            raw=raw,
            events_df=events_df,
            dataset_id=dataset_id,
            subject=str(rec.record["subject"]),
            session=str(rec.record.get("session", "")),
            run=str(rec.record.get("run", "")),
            bidspath=str(rec.record.get("bidspath", "")),
        )
        audits.append(audit)
        if len(y_rec) > 0:
            all_X.append(X_rec)
            all_y.append(y_rec)
            all_meta.append(meta_rec)

    X = (
        np.concatenate(all_X, axis=0)
        if all_X
        else np.empty((0, len(CANONICAL_CHANNELS), EPOCH_N_TIMES), dtype=np.float32)
    )
    y = np.concatenate(all_y, axis=0) if all_y else np.empty((0,), dtype=np.int64)
    metadata = (
        pd.concat(all_meta, axis=0, ignore_index=True) if all_meta else pd.DataFrame()
    )
    return X, y, metadata, audits


def verify_disjoint_manifests(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    val_meta: pd.DataFrame | None = None,
    require_cross_dataset: bool = False,
) -> dict[str, Any]:
    """Assert zero participant and recording overlap across split manifests.

    Raises
    ------
    ValueError
        If any ``participant_key`` or ``bidspath`` overlaps between splits, or
        if ``require_cross_dataset=True`` and source/target datasets overlap.

    """
    splits: dict[str, pd.DataFrame] = {"train": train_meta, "test": test_meta}
    if val_meta is not None:
        splits["val"] = val_meta

    names = list(splits.keys())
    for idx, left_name in enumerate(names):
        left = splits[left_name]
        left_parts = set(left["participant_key"].astype(str))
        left_recs = set(left["bidspath"].astype(str))
        for right_name in names[idx + 1 :]:
            right = splits[right_name]
            right_parts = set(right["participant_key"].astype(str))
            right_recs = set(right["bidspath"].astype(str))
            part_overlap = left_parts & right_parts
            rec_overlap = left_recs & right_recs
            if part_overlap:
                raise ValueError(
                    f"Participant overlap between {left_name} and {right_name}: "
                    f"{sorted(part_overlap)}"
                )
            if rec_overlap:
                raise ValueError(
                    f"Recording overlap between {left_name} and {right_name}: "
                    f"{sorted(rec_overlap)}"
                )

    train_ds = set(train_meta["dataset"].astype(str))
    test_ds = set(test_meta["dataset"].astype(str))
    if require_cross_dataset:
        if train_ds & test_ds:
            raise ValueError(
                f"Cross-dataset split violates held-out target invariant: "
                f"train={sorted(train_ds)}, test={sorted(test_ds)}"
            )
        if val_meta is not None:
            val_ds = set(val_meta["dataset"].astype(str))
            if val_ds & test_ds:
                raise ValueError(
                    f"Validation split leaks target dataset: "
                    f"val={sorted(val_ds)}, test={sorted(test_ds)}"
                )

    return {
        "n_train_participants": int(train_meta["participant_key"].nunique()),
        "n_val_participants": (
            int(val_meta["participant_key"].nunique()) if val_meta is not None else 0
        ),
        "n_test_participants": int(test_meta["participant_key"].nunique()),
        "n_train_records": int(train_meta["bidspath"].nunique()),
        "n_test_records": int(test_meta["bidspath"].nunique()),
        "participant_overlap": 0,
        "record_overlap": 0,
    }


def extract_mu_beta_log_power(
    X: np.ndarray,
    sfreq: float = TARGET_SFREQ_HZ,
    mu_band: tuple[float, float] = MU_BAND_HZ,
    beta_band: tuple[float, float] = BETA_BAND_HZ,
    channel_centered: bool = False,
) -> np.ndarray:
    """Compute log band-power features in mu (8–12 Hz) and beta (13–30 Hz).

    Uses a single-window Hann periodogram (``scipy.signal.welch`` with
    ``nperseg=n_times``) over each epoch, giving 0.5 Hz frequency resolution on
    2.0 s epochs at 128 Hz.

    Parameters
    ----------
    X : np.ndarray, shape (n_epochs, n_chans, n_times)
        Preprocessed EEG epochs in volts.
    sfreq : float
        Sampling rate in Hz (default 128.0).
    mu_band : (float, float)
        Mu frequency limits in Hz (default ``(8.0, 12.0)``).
    beta_band : (float, float)
        Beta frequency limits in Hz (default ``(13.0, 30.0)``).
    channel_centered : bool
        If ``True``, subtract each epoch's mean log-power across channels within
        each frequency band. This strictly single-trial operation removes any
        multiplicative recording gain mismatch without inspecting other trials
        or target dataset statistics.

    Returns
    -------
    features : np.ndarray, shape (n_epochs, 2 * n_chans), dtype=float64
        Concatenated ``[log_mu_power, log_beta_power]``.

    """
    if X.ndim != 3:
        raise ValueError(f"Expected 3D epoch array (N, C, T), got shape {X.shape}")

    n_times = X.shape[2]
    freqs, psd = signal.welch(
        X.astype(np.float64, copy=False),
        fs=sfreq,
        window="hann",
        nperseg=n_times,
        noverlap=0,
        axis=-1,
    )

    mu_mask = (freqs >= mu_band[0]) & (freqs <= mu_band[1])
    beta_mask = (freqs >= beta_band[0]) & (freqs <= beta_band[1])
    if not np.any(mu_mask) or not np.any(beta_mask):
        raise ValueError("Frequency grid does not cover requested mu/beta bands.")

    mu_power = np.trapezoid(psd[:, :, mu_mask], freqs[mu_mask], axis=-1)
    beta_power = np.trapezoid(psd[:, :, beta_mask], freqs[beta_mask], axis=-1)

    log_mu = np.log(np.maximum(mu_power, 1e-30))
    log_beta = np.log(np.maximum(beta_power, 1e-30))

    if channel_centered:
        log_mu = log_mu - np.mean(log_mu, axis=1, keepdims=True)
        log_beta = log_beta - np.mean(log_beta, axis=1, keepdims=True)

    return np.concatenate([log_mu, log_beta], axis=1)


def shuffle_labels_within_session(
    y: np.ndarray,
    metadata: pd.DataFrame,
    seed: int = 42,
) -> np.ndarray:
    """Permute binary labels independently within each ``(participant_key, session)``.

    Preserves exact class counts within every participant and session while
    destroying signal-to-label alignment, providing a zero-leakage chance-level
    control (~50% balanced accuracy).
    """
    rng = np.random.default_rng(seed)
    y_shuffled = np.asarray(y, dtype=np.int64).copy()
    grouped = metadata.groupby(["participant_key", "session"], sort=True)
    for _, idx in grouped.indices.items():
        y_shuffled[idx] = rng.permutation(y_shuffled[idx])
    return y_shuffled


def per_participant_balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    participant_keys: Sequence[str],
) -> dict[str, float]:
    """Compute balanced accuracy independently for each participant."""
    keys = np.asarray(participant_keys, dtype=str)
    scores: dict[str, float] = {}
    for pkey in sorted(set(keys.tolist())):
        mask = keys == pkey
        scores[pkey] = float(balanced_accuracy_score(y_true[mask], y_pred[mask]))
    return scores


def summarize_participant_scores(
    per_participant: dict[str, float],
) -> dict[str, Any]:
    """Compute mean, SD, SEM, two-sided 95% Student-t CI, median, and range."""
    vals = np.asarray(
        [per_participant[k] for k in sorted(per_participant)], dtype=float
    )
    n = int(len(vals))
    if n == 0:
        return {
            "n_participants": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "sem": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    mean = float(np.mean(vals))
    if n > 1:
        std = float(np.std(vals, ddof=1))
        sem = std / math.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean - t_crit * sem
        ci_high = mean + t_crit * sem
    else:
        std = 0.0
        sem = 0.0
        ci_low = mean
        ci_high = mean
    return {
        "n_participants": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "median": float(np.median(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def _select_lr_c_on_source(
    X_feat: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    c_grid: Sequence[float] = LR_C_GRID,
    seed: int = 42,
) -> tuple[float, dict[str, float]]:
    """Tune LogisticRegression ``C`` exclusively via source-participant GroupKFold."""
    n_groups = len(set(groups.tolist()))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        return 1.0, {"1.0": float("nan")}

    cv = GroupKFold(n_splits=n_splits)
    cv_scores: dict[str, float] = {}
    best_c = float(c_grid[0])
    best_score = -1.0

    for c_val in c_grid:
        fold_part_scores: dict[str, float] = {}
        for tr_idx, va_idx in cv.split(X_feat, y, groups):
            clf = make_pipeline(
                StandardScaler(),
                _make_logistic_regression(float(c_val), seed=seed),
            )
            clf.fit(X_feat[tr_idx], y[tr_idx])
            pred = clf.predict(X_feat[va_idx])
            fold_part_scores.update(
                per_participant_balanced_accuracy(y[va_idx], pred, groups[va_idx])
            )
        mean_score = float(np.mean(list(fold_part_scores.values())))
        cv_scores[str(c_val)] = mean_score
        if mean_score > best_score:
            best_score = mean_score
            best_c = float(c_val)

    return best_c, cv_scores


def run_log_power_lr_transfer(
    X_source: np.ndarray,
    y_source: np.ndarray,
    meta_source: pd.DataFrame,
    X_target: np.ndarray,
    y_target: np.ndarray,
    meta_target: pd.DataFrame,
    channel_centered: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Log-Power + LogisticRegression on source and evaluate on held-out target."""
    t0 = time.perf_counter()
    manifest_check = verify_disjoint_manifests(
        train_meta=meta_source,
        test_meta=meta_target,
        require_cross_dataset=True,
    )

    feat_src = extract_mu_beta_log_power(X_source, channel_centered=channel_centered)
    feat_tgt = extract_mu_beta_log_power(X_target, channel_centered=channel_centered)
    src_groups = meta_source["participant_key"].to_numpy(dtype=str)
    tgt_groups = meta_target["participant_key"].to_numpy(dtype=str)

    best_c, cv_scores = _select_lr_c_on_source(
        feat_src, y_source, src_groups, seed=seed
    )
    clf = make_pipeline(
        StandardScaler(),
        _make_logistic_regression(best_c, seed=seed),
    )
    clf.fit(feat_src, y_source)
    y_pred = clf.predict(feat_tgt)

    per_part = per_participant_balanced_accuracy(y_target, y_pred, tgt_groups)
    summary = summarize_participant_scores(per_part)
    elapsed = time.perf_counter() - t0
    return {
        "model": ("log_power_lr_centered" if channel_centered else "log_power_lr_raw"),
        "best_C": best_c,
        "source_cv_scores": cv_scores,
        "manifest_check": manifest_check,
        "summary": summary,
        "per_participant": per_part,
        "compute_seconds": float(elapsed),
    }


def run_log_power_lr_within_study(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    n_splits: int = 5,
    channel_centered: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run subject-grouped cross-validation within one dataset for Log-Power LR."""
    t0 = time.perf_counter()
    feat = extract_mu_beta_log_power(X, channel_centered=channel_centered)
    groups = metadata["participant_key"].to_numpy(dtype=str)
    n_unique = len(set(groups.tolist()))
    k = min(n_splits, n_unique)
    cv = GroupKFold(n_splits=k)

    per_part: dict[str, float] = {}
    chosen_cs: list[float] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(cv.split(feat, y, groups)):
        verify_disjoint_manifests(
            train_meta=metadata.iloc[tr_idx],
            test_meta=metadata.iloc[te_idx],
            require_cross_dataset=False,
        )
        best_c, _ = _select_lr_c_on_source(
            feat[tr_idx], y[tr_idx], groups[tr_idx], seed=seed + fold_idx
        )
        chosen_cs.append(best_c)
        clf = make_pipeline(
            StandardScaler(),
            _make_logistic_regression(best_c, seed=seed + fold_idx),
        )
        clf.fit(feat[tr_idx], y[tr_idx])
        pred = clf.predict(feat[te_idx])
        per_part.update(
            per_participant_balanced_accuracy(y[te_idx], pred, groups[te_idx])
        )

    summary = summarize_participant_scores(per_part)
    elapsed = time.perf_counter() - t0
    return {
        "model": ("log_power_lr_centered" if channel_centered else "log_power_lr_raw"),
        "n_splits": k,
        "chosen_Cs": chosen_cs,
        "summary": summary,
        "per_participant": per_part,
        "compute_seconds": float(elapsed),
    }


def _standardize_epochs_for_eegnet(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale ``(N, C, T)`` epochs in microvolts for EEGNet without target leakage.

    Modes
    -----
    - ``"source_channel"``: fit channel-wise ``(mean, std)`` strictly on
      ``X_train`` and apply to ``X_val`` and ``X_test``.
    - ``"per_trial_channel"``: z-score each ``(C, T)`` epoch independently per
      channel across time. Strictly single-trial (zero cross-trial or
      target-dataset leakage) and invariant to multiplicative dataset gain shift.
    """
    scale = 1e6  # volts -> microvolts for numerical conditioning
    train_uv = X_train.astype(np.float32, copy=True) * scale
    val_uv = X_val.astype(np.float32, copy=True) * scale
    test_uv = X_test.astype(np.float32, copy=True) * scale

    if mode == "source_channel":
        mean = train_uv.mean(axis=(0, 2), keepdims=True)
        std = np.maximum(train_uv.std(axis=(0, 2), keepdims=True), 1e-6)
        return (train_uv - mean) / std, (val_uv - mean) / std, (test_uv - mean) / std

    if mode == "per_trial_channel":
        train_out = (train_uv - train_uv.mean(axis=2, keepdims=True)) / np.maximum(
            train_uv.std(axis=2, keepdims=True), 1e-6
        )
        val_out = (val_uv - val_uv.mean(axis=2, keepdims=True)) / np.maximum(
            val_uv.std(axis=2, keepdims=True), 1e-6
        )
        test_out = (test_uv - test_uv.mean(axis=2, keepdims=True)) / np.maximum(
            test_uv.std(axis=2, keepdims=True), 1e-6
        )
        return train_out, val_out, test_out

    raise ValueError(f"Unknown EEGNet standardization mode: {mode!r}")


def _set_torch_seed(seed: int) -> None:
    """Set deterministic RNG seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _train_single_eegnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_groups: np.ndarray,
    X_test: np.ndarray,
    scaling_mode: str,
    seed: int,
    device: torch.device,
    max_epochs: int = 60,
    patience: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, float, int]:
    """Train one Braindecode EEGNet from scratch with source-only early stopping."""
    _set_torch_seed(seed)
    X_tr, X_va, X_te = _standardize_epochs_for_eegnet(
        X_train, X_val, X_test, mode=scaling_mode
    )

    model = EEGNet(
        n_chans=X_tr.shape[1],
        n_outputs=2,
        n_times=X_tr.shape[2],
        F1=8,
        D=2,
        F2=16,
        kernel_length=64,
        drop_prob=0.25,
        final_layer_with_constraint=True,
    ).to(device)

    counts = np.bincount(y_train, minlength=2).astype(np.float32)
    class_weights = torch.tensor(
        len(y_train) / (2.0 * np.maximum(counts, 1.0)),
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(y_train.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_tensor = torch.from_numpy(X_va)
    test_tensor = torch.from_numpy(X_te)

    best_val_score = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        val_preds_list: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(val_tensor), 256):
                batch_x = val_tensor[start : start + 256].to(device, non_blocking=True)
                val_preds_list.append(model(batch_x).argmax(dim=1).cpu().numpy())
        val_preds = np.concatenate(val_preds_list, axis=0)
        val_per_part = per_participant_balanced_accuracy(y_val, val_preds, val_groups)
        val_score = float(np.mean(list(val_per_part.values())))

        if val_score > best_val_score + 1e-4:
            best_val_score = val_score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    test_preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(test_tensor), 256):
            batch_x = test_tensor[start : start + 256].to(device, non_blocking=True)
            test_preds_list.append(model(batch_x).argmax(dim=1).cpu().numpy())
    test_preds = np.concatenate(test_preds_list, axis=0)
    return test_preds, best_val_score, best_epoch


def _split_source_train_val_participants(
    meta_source: pd.DataFrame,
    fold_slot: int,
    n_folds: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition source participants into train and validation."""
    groups = meta_source["participant_key"].to_numpy(dtype=str)
    unique_parts = sorted(set(groups.tolist()))
    k = min(n_folds, len(unique_parts))
    val_parts = {
        part for i, part in enumerate(unique_parts) if (i % k) == (fold_slot % k)
    }
    val_mask = np.isin(groups, list(val_parts))
    train_mask = ~val_mask
    return np.flatnonzero(train_mask), np.flatnonzero(val_mask)


def run_eegnet_transfer(
    X_source: np.ndarray,
    y_source: np.ndarray,
    meta_source: pd.DataFrame,
    X_target: np.ndarray,
    y_target: np.ndarray,
    meta_target: pd.DataFrame,
    scaling_mode: str,
    seeds: Sequence[int],
    device: torch.device,
    max_epochs: int = 60,
    patience: int = 15,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Train multi-seed EEGNet on source participants and evaluate on held-out target."""
    t0 = time.perf_counter()
    src_groups = meta_source["participant_key"].to_numpy(dtype=str)
    tgt_groups = meta_target["participant_key"].to_numpy(dtype=str)

    per_seed_scores: dict[str, dict[str, float]] = {}
    per_seed_val: dict[str, dict[str, Any]] = {}
    manifest_checks: list[dict[str, Any]] = []

    for seed_idx, seed in enumerate(seeds):
        tr_idx, va_idx = _split_source_train_val_participants(
            meta_source, fold_slot=seed_idx, n_folds=5
        )
        mcheck = verify_disjoint_manifests(
            train_meta=meta_source.iloc[tr_idx],
            val_meta=meta_source.iloc[va_idx],
            test_meta=meta_target,
            require_cross_dataset=True,
        )
        manifest_checks.append(mcheck)

        y_pred, best_val, best_epoch = _train_single_eegnet(
            X_train=X_source[tr_idx],
            y_train=y_source[tr_idx],
            X_val=X_source[va_idx],
            y_val=y_source[va_idx],
            val_groups=src_groups[va_idx],
            X_test=X_target,
            scaling_mode=scaling_mode,
            seed=int(seed),
            device=device,
            max_epochs=max_epochs,
            patience=patience,
            batch_size=batch_size,
        )
        per_part = per_participant_balanced_accuracy(y_target, y_pred, tgt_groups)
        per_seed_scores[str(seed)] = per_part
        per_seed_val[str(seed)] = {
            "best_source_val_bacc": float(best_val),
            "best_epoch": int(best_epoch),
        }

    # Seed-averaged balanced accuracy per participant (primary reported metric).
    all_parts = sorted(set(tgt_groups.tolist()))
    seed_avg_per_part = {
        pkey: float(np.mean([per_seed_scores[str(s)][pkey] for s in seeds]))
        for pkey in all_parts
    }
    seed_means = {
        str(s): float(np.mean(list(per_seed_scores[str(s)].values()))) for s in seeds
    }

    elapsed = time.perf_counter() - t0
    return {
        "model": f"eegnet_{scaling_mode}",
        "seeds": [int(s) for s in seeds],
        "manifest_check": manifest_checks[0],
        "per_seed_mean_bacc": seed_means,
        "per_seed_val": per_seed_val,
        "summary": summarize_participant_scores(seed_avg_per_part),
        "per_participant": seed_avg_per_part,
        "per_seed_per_participant": per_seed_scores,
        "compute_seconds": float(elapsed),
    }


def run_eegnet_within_study(
    X: np.ndarray,
    y: np.ndarray,
    metadata: pd.DataFrame,
    scaling_mode: str,
    seeds: Sequence[int],
    device: torch.device,
    n_splits: int = 5,
    max_epochs: int = 60,
    patience: int = 15,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run subject-grouped CV within one dataset for multi-seed EEGNet."""
    t0 = time.perf_counter()
    groups = metadata["participant_key"].to_numpy(dtype=str)
    n_unique = len(set(groups.tolist()))
    k = min(n_splits, n_unique)
    cv = GroupKFold(n_splits=k)
    folds = list(cv.split(X, y, groups))

    per_seed_scores: dict[str, dict[str, float]] = {str(s): {} for s in seeds}

    for fold_idx, (tr_val_idx, te_idx) in enumerate(folds):
        tr_val_meta = metadata.iloc[tr_val_idx].reset_index(drop=True)
        for seed_idx, seed in enumerate(seeds):
            rel_tr, rel_va = _split_source_train_val_participants(
                tr_val_meta, fold_slot=seed_idx, n_folds=4
            )
            tr_idx = tr_val_idx[rel_tr]
            va_idx = tr_val_idx[rel_va]
            verify_disjoint_manifests(
                train_meta=metadata.iloc[tr_idx],
                val_meta=metadata.iloc[va_idx],
                test_meta=metadata.iloc[te_idx],
                require_cross_dataset=False,
            )
            y_pred, _, _ = _train_single_eegnet(
                X_train=X[tr_idx],
                y_train=y[tr_idx],
                X_val=X[va_idx],
                y_val=y[va_idx],
                val_groups=groups[va_idx],
                X_test=X[te_idx],
                scaling_mode=scaling_mode,
                seed=int(seed) + 100 * fold_idx,
                device=device,
                max_epochs=max_epochs,
                patience=patience,
                batch_size=batch_size,
            )
            per_seed_scores[str(seed)].update(
                per_participant_balanced_accuracy(y[te_idx], y_pred, groups[te_idx])
            )

    all_parts = sorted(set(groups.tolist()))
    seed_avg_per_part = {
        pkey: float(np.mean([per_seed_scores[str(s)][pkey] for s in seeds]))
        for pkey in all_parts
    }
    seed_means = {
        str(s): float(np.mean(list(per_seed_scores[str(s)].values()))) for s in seeds
    }
    elapsed = time.perf_counter() - t0
    return {
        "model": f"eegnet_{scaling_mode}",
        "n_splits": k,
        "seeds": [int(s) for s in seeds],
        "per_seed_mean_bacc": seed_means,
        "summary": summarize_participant_scores(seed_avg_per_part),
        "per_participant": seed_avg_per_part,
        "compute_seconds": float(elapsed),
    }


def _aggregate_dataset_audit(
    dataset_id: str,
    audits: Sequence[RecordingAudit],
    metadata: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize recording audits into dataset-level QC and verification stats."""
    excl_totals: Counter[str] = Counter()
    for a in audits:
        excl_totals.update(a.exclusion_reasons)

    all_subjects = sorted({a.subject for a in audits})
    retained_subjects = (
        sorted(metadata["subject"].astype(str).unique().tolist())
        if len(metadata) > 0
        else []
    )
    rms_vals = [a.filtered_epoch_rms_uv for a in audits if a.retained_epochs > 0]
    return {
        "dataset": dataset_id,
        "n_recordings": len(audits),
        "n_subjects_total": len(all_subjects),
        "n_subjects_retained": len(retained_subjects),
        "excluded_subjects": sorted(set(all_subjects) - set(retained_subjects)),
        "all_units_verified_volts": all(a.units_verified_volts for a in audits),
        "all_channels_verified": all(a.channels_verified for a in audits),
        "eligible_lr_events_before_qc": int(sum(a.eligible_lr_events for a in audits)),
        "retained_epochs": int(sum(a.retained_epochs for a in audits)),
        "excluded_epochs": int(sum(a.excluded_epochs for a in audits)),
        "exclusion_reasons": dict(sorted(excl_totals.items())),
        "total_flat_spans": int(sum(a.n_flat_spans for a in audits)),
        "total_flat_samples": int(sum(a.flat_samples_total for a in audits)),
        "total_bad_spans": int(sum(a.n_bad_spans for a in audits)),
        "total_step_jumps": int(sum(a.n_step_jumps for a in audits)),
        "recordings_with_concatenated_trials": int(
            sum(1 for a in audits if a.concatenated_trials_detected)
        ),
        "median_filtered_epoch_rms_uv": (
            float(np.median(rms_vals)) if rms_vals else 0.0
        ),
        "mean_filtered_epoch_rms_uv": float(np.mean(rms_vals)) if rms_vals else 0.0,
        "label_counts": (
            {str(k): int(v) for k, v in metadata["trial_type"].value_counts().items()}
            if len(metadata) > 0
            else {}
        ),
        "per_recording": [asdict(a) for a in audits],
    }


def _save_preprocessed_cache(
    cache_path: Path,
    bci_bundle: tuple[np.ndarray, np.ndarray, pd.DataFrame, list[RecordingAudit]],
    cho_bundle: tuple[np.ndarray, np.ndarray, pd.DataFrame, list[RecordingAudit]],
) -> None:
    """Persist preprocessed epoch arrays and metadata for fast re-runs."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    X_bci, y_bci, meta_bci, aud_bci = bci_bundle
    X_cho, y_cho, meta_cho, aud_cho = cho_bundle
    np.savez_compressed(
        cache_path,
        X_bci=X_bci,
        y_bci=y_bci,
        X_cho=X_cho,
        y_cho=y_cho,
    )
    sidecar = cache_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "meta_bci": meta_bci.to_dict(orient="records"),
                "meta_cho": meta_cho.to_dict(orient="records"),
                "audits_bci": [asdict(a) for a in aud_bci],
                "audits_cho": [asdict(a) for a in aud_cho],
            }
        ),
        encoding="utf-8",
    )


def _load_preprocessed_cache(
    cache_path: Path,
) -> tuple[
    tuple[np.ndarray, np.ndarray, pd.DataFrame, list[RecordingAudit]],
    tuple[np.ndarray, np.ndarray, pd.DataFrame, list[RecordingAudit]],
]:
    """Load preprocessed epoch arrays and metadata saved by ``_save_preprocessed_cache``."""
    arrays = np.load(cache_path)
    sidecar = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
    bci_bundle = (
        arrays["X_bci"],
        arrays["y_bci"],
        pd.DataFrame(sidecar["meta_bci"]).reset_index(drop=True),
        [RecordingAudit(**a) for a in sidecar["audits_bci"]],
    )
    cho_bundle = (
        arrays["X_cho"],
        arrays["y_cho"],
        pd.DataFrame(sidecar["meta_cho"]).reset_index(drop=True),
        [RecordingAudit(**a) for a in sidecar["audits_cho"]],
    )
    return bci_bundle, cho_bundle


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Issue #599 cross-study transfer replication."""
    parser = argparse.ArgumentParser(
        description=(
            "Issue #599: Bidirectional cross-study motor imagery transfer "
            "between BCI IV-2a (nm000139) and Cho2017 (nm000245)."
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=get_default_cache_dir(),
        help="EEGDash local cache directory.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Path to write full structured JSON results.",
    )
    parser.add_argument(
        "--preprocessed-cache",
        type=Path,
        default=None,
        help="Optional .npz cache path for preprocessed epochs to speed reruns.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Torch device for EEGNet training.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Random seeds for multi-seed EEGNet training.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Maximum EEGNet training epochs per seed.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early-stopping patience on source validation balanced accuracy.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size for EEGNet training.",
    )
    parser.add_argument(
        "--skip-eegnet",
        action="store_true",
        help="Skip EEGNet training (run only Log-Power LR baselines and audits).",
    )
    parser.add_argument(
        "--max-subjects-bci2a",
        type=int,
        default=None,
        help="Optional cap on nm000139 subjects (for smoke testing).",
    )
    parser.add_argument(
        "--max-subjects-cho2017",
        type=int,
        default=None,
        help="Optional cap on nm000245 subjects (for smoke testing).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute full Issue #599 audit, bidirectional transfer, and controls."""
    args = parse_args(argv)
    t_total = time.perf_counter()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    t_prep = time.perf_counter()
    if (
        args.preprocessed_cache is not None
        and args.preprocessed_cache.exists()
        and args.preprocessed_cache.with_suffix(".json").exists()
    ):
        print(f"Loading preprocessed cache from {args.preprocessed_cache}", flush=True)
        (X_bci, y_bci, meta_bci, aud_bci), (X_cho, y_cho, meta_cho, aud_cho) = (
            _load_preprocessed_cache(args.preprocessed_cache)
        )
    else:
        print("Preprocessing nm000139 (BCI IV-2a)...", flush=True)
        X_bci, y_bci, meta_bci, aud_bci = load_and_preprocess_dataset(
            DATASET_BCI2A,
            cache_dir=args.cache_dir,
            max_subjects=args.max_subjects_bci2a,
        )
        print("Preprocessing nm000245 (Cho2017)...", flush=True)
        X_cho, y_cho, meta_cho, aud_cho = load_and_preprocess_dataset(
            DATASET_CHO2017,
            cache_dir=args.cache_dir,
            max_subjects=args.max_subjects_cho2017,
        )
        if args.preprocessed_cache is not None:
            _save_preprocessed_cache(
                args.preprocessed_cache,
                (X_bci, y_bci, meta_bci, aud_bci),
                (X_cho, y_cho, meta_cho, aud_cho),
            )
    prep_seconds = time.perf_counter() - t_prep

    audit_bci = _aggregate_dataset_audit(DATASET_BCI2A, aud_bci, meta_bci)
    audit_cho = _aggregate_dataset_audit(DATASET_CHO2017, aud_cho, meta_cho)
    total_eligible = (
        audit_bci["eligible_lr_events_before_qc"]
        + audit_cho["eligible_lr_events_before_qc"]
    )
    print(
        f"Audit complete in {prep_seconds:.1f}s: "
        f"nm000139={audit_bci['retained_epochs']}/{audit_bci['eligible_lr_events_before_qc']} "
        f"({audit_bci['n_subjects_retained']} subj, med RMS={audit_bci['median_filtered_epoch_rms_uv']:.2f} uV), "
        f"nm000245={audit_cho['retained_epochs']}/{audit_cho['eligible_lr_events_before_qc']} "
        f"({audit_cho['n_subjects_retained']} subj, med RMS={audit_cho['median_filtered_epoch_rms_uv']:.2f} uV), "
        f"total_eligible={total_eligible}",
        flush=True,
    )

    if args.max_subjects_bci2a is None and args.max_subjects_cho2017 is None:
        if (
            audit_bci["eligible_lr_events_before_qc"]
            != EXPECTED_ELIGIBLE_LR_EVENTS[DATASET_BCI2A]
        ):
            raise RuntimeError(
                f"Expected {EXPECTED_ELIGIBLE_LR_EVENTS[DATASET_BCI2A]} eligible "
                f"left/right events in nm000139, found {audit_bci['eligible_lr_events_before_qc']}"
            )
        if (
            audit_cho["eligible_lr_events_before_qc"]
            != EXPECTED_ELIGIBLE_LR_EVENTS[DATASET_CHO2017]
        ):
            raise RuntimeError(
                f"Expected {EXPECTED_ELIGIBLE_LR_EVENTS[DATASET_CHO2017]} eligible "
                f"left/right events in nm000245, found {audit_cho['eligible_lr_events_before_qc']}"
            )

    y_bci_shuf = shuffle_labels_within_session(y_bci, meta_bci, seed=999)
    y_cho_shuf = shuffle_labels_within_session(y_cho, meta_cho, seed=999)

    results: dict[str, Any] = {
        "config": {
            "channels": list(CANONICAL_CHANNELS),
            "canonical_label_map": CANONICAL_LABEL_MAP,
            "expected_dataset_value_map": {
                ds: {str(k): v for k, v in mapping.items()}
                for ds, mapping in EXPECTED_DATASET_VALUE_MAP.items()
            },
            "bandpass_hz": [BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ],
            "target_sfreq_hz": TARGET_SFREQ_HZ,
            "epoch_window_s": [EPOCH_TMIN_S, EPOCH_TMAX_S],
            "epoch_n_times": EPOCH_N_TIMES,
            "filter_guard_half_s": FILTER_GUARD_HALF_S,
            "mu_band_hz": list(MU_BAND_HZ),
            "beta_band_hz": list(BETA_BAND_HZ),
            "seeds": [int(s) for s in args.seeds],
            "device": str(device),
            "cuda_device_name": (
                torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
            ),
            "preprocessing_seconds": float(prep_seconds),
        },
        "audit": {
            DATASET_BCI2A: audit_bci,
            DATASET_CHO2017: audit_cho,
            "total_eligible_lr_events_before_qc": int(total_eligible),
            "rms_ratio_cho2017_over_bci2a": (
                float(
                    audit_cho["median_filtered_epoch_rms_uv"]
                    / max(audit_bci["median_filtered_epoch_rms_uv"], 1e-12)
                )
            ),
        },
        "experiments": {},
    }

    # --- 1. Log-Power + Logistic Regression (raw & channel-centered) ---
    print("Running Log-Power + Logistic Regression experiments...", flush=True)
    for centered, tag in [(False, "raw"), (True, "centered")]:
        exp_key = f"log_power_lr_{tag}"
        results["experiments"][exp_key] = {
            "bci2a_to_cho2017": run_log_power_lr_transfer(
                X_bci,
                y_bci,
                meta_bci,
                X_cho,
                y_cho,
                meta_cho,
                channel_centered=centered,
            ),
            "cho2017_to_bci2a": run_log_power_lr_transfer(
                X_cho,
                y_cho,
                meta_cho,
                X_bci,
                y_bci,
                meta_bci,
                channel_centered=centered,
            ),
            "within_bci2a": run_log_power_lr_within_study(
                X_bci, y_bci, meta_bci, channel_centered=centered
            ),
            "within_cho2017": run_log_power_lr_within_study(
                X_cho, y_cho, meta_cho, channel_centered=centered
            ),
            "shuffled_bci2a_to_cho2017": run_log_power_lr_transfer(
                X_bci,
                y_bci_shuf,
                meta_bci,
                X_cho,
                y_cho_shuf,
                meta_cho,
                channel_centered=centered,
            ),
            "shuffled_cho2017_to_bci2a": run_log_power_lr_transfer(
                X_cho,
                y_cho_shuf,
                meta_cho,
                X_bci,
                y_bci_shuf,
                meta_bci,
                channel_centered=centered,
            ),
            "shuffled_within_bci2a": run_log_power_lr_within_study(
                X_bci, y_bci_shuf, meta_bci, channel_centered=centered
            ),
            "shuffled_within_cho2017": run_log_power_lr_within_study(
                X_cho, y_cho_shuf, meta_cho, channel_centered=centered
            ),
        }
        for cond, res in results["experiments"][exp_key].items():
            s = res["summary"]
            print(
                f"  [{exp_key}] {cond:28s}: mean={s['mean']:.4f} +/- {s['sem']:.4f} "
                f"(95% CI [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}], n={s['n_participants']}, {res['compute_seconds']:.1f}s)",
                flush=True,
            )

    # --- 2. Braindecode EEGNet (multi-seed, source_channel & per_trial_channel) ---
    if not args.skip_eegnet:
        print(f"Running Braindecode EEGNet experiments on {device}...", flush=True)
        for scaling_mode in ("source_channel", "per_trial_channel"):
            exp_key = f"eegnet_{scaling_mode}"
            results["experiments"][exp_key] = {
                "bci2a_to_cho2017": run_eegnet_transfer(
                    X_bci,
                    y_bci,
                    meta_bci,
                    X_cho,
                    y_cho,
                    meta_cho,
                    scaling_mode=scaling_mode,
                    seeds=args.seeds,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                ),
                "cho2017_to_bci2a": run_eegnet_transfer(
                    X_cho,
                    y_cho,
                    meta_cho,
                    X_bci,
                    y_bci,
                    meta_bci,
                    scaling_mode=scaling_mode,
                    seeds=args.seeds,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                ),
                "within_bci2a": run_eegnet_within_study(
                    X_bci,
                    y_bci,
                    meta_bci,
                    scaling_mode=scaling_mode,
                    seeds=args.seeds,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                ),
                "within_cho2017": run_eegnet_within_study(
                    X_cho,
                    y_cho,
                    meta_cho,
                    scaling_mode=scaling_mode,
                    seeds=args.seeds,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                ),
                "shuffled_bci2a_to_cho2017": run_eegnet_transfer(
                    X_bci,
                    y_bci_shuf,
                    meta_bci,
                    X_cho,
                    y_cho_shuf,
                    meta_cho,
                    scaling_mode=scaling_mode,
                    seeds=args.seeds,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                ),
                "shuffled_cho2017_to_bci2a": run_eegnet_transfer(
                    X_cho,
                    y_cho_shuf,
                    meta_cho,
                    X_bci,
                    y_bci_shuf,
                    meta_bci,
                    scaling_mode=scaling_mode,
                    seeds=args.seeds,
                    device=device,
                    max_epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                ),
            }
            for cond, res in results["experiments"][exp_key].items():
                s = res["summary"]
                print(
                    f"  [{exp_key}] {cond:28s}: mean={s['mean']:.4f} +/- {s['sem']:.4f} "
                    f"(95% CI [{s['ci95_low']:.4f}, {s['ci95_high']:.4f}], n={s['n_participants']}, {res['compute_seconds']:.1f}s)",
                    flush=True,
                )

    results["config"]["total_wall_seconds"] = float(time.perf_counter() - t_total)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote structured results to {args.output_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
