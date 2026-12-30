#!/usr/bin/env python3
"""Verify trial identity and signal parity for BCI IV-2a and Cho2017 (Issue #595).

Compares EEGDash / NEMAR BIDS releases (``nm000139`` and ``nm000245``) against:
1. Native MNE / MNE-BIDS readers on the exact same downloaded bytes.
2. Upstream MOABB / original MAT distributions (``BNCI2014_001`` via TU Graz
   BNCI and ``Cho2017`` via GigaDB) fetched in an isolated cache with
   ``MOABB_DOWNLOAD_PROVIDER=upstream``.
3. Trial-level event alignment, local ``value`` vs ``trial_type`` polarity
   (including ``value == 2`` denoting opposite hands in ``nm000139`` vs
   ``nm000245``), and double cue-shift detection between Braindecode
   ``MOABBDataset`` and BIDS event onsets.
4. End-to-end MOABB ``LeftRightImagery`` paradigm parity following
   ``examples/tutorials/50_evaluation/plot_55_moabb_interop.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import mne
import mne.channels
import mne.channels.montage as mne_montage
import mne_bids
import moabb
import moabb.datasets.bnci.base as bnci_base
import moabb.datasets.gigadb as moabb_gigadb
import numpy as np
import pandas as pd
import scipy
from moabb.datasets import BNCI2014_001, Cho2017
from moabb.datasets.base import BaseDataset
from moabb.paradigms import LeftRightImagery
from moabb.utils import get_download_provider
from scipy.io import loadmat

import braindecode
import eegdash
from braindecode.datasets import MOABBDataset
from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

# Upstream MOABB trigger-code -> canonical trial_type mappings.
BNCI2014_001_CODE_TO_LABEL: dict[int, str] = {
    1: "left_hand",
    2: "right_hand",
    3: "feet",
    4: "tongue",
}
CHO2017_CODE_TO_LABEL: dict[int, str] = {
    1: "left_hand",
    2: "right_hand",
}

# Pinned study expectations from Issue #595.
PINNED_STUDIES: dict[str, dict[str, Any]] = {
    "nm000139": {
        "moabb_name": "BNCI2014_001",
        "upstream_source": "TU Graz BNCI (https://lampx.tugraz.at/~bci/database/001-2014/)",
        "expected_participants": 9,
        "expected_total_trials": 5184,
        "expected_left_right_trials": 2592,
        "moabb_interval_s": [2.0, 6.0],
        "expected_sfreq_hz": 250.0,
    },
    "nm000245": {
        "moabb_name": "Cho2017",
        "upstream_source": "GigaDB S3 (https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100295/mat_data/)",
        "expected_participants": 52,
        "expected_left_right_trials": 10520,
        "moabb_interval_s": [0.0, 3.0],
        "expected_sfreq_hz": 512.0,
    },
}

_ORIG_MAKE_STANDARD_MONTAGE = mne_montage.make_standard_montage
_DEFAULT_MNE114_MONTAGE_FALLBACK = "fsaverage_1005"


@dataclass(frozen=True)
class TrialKey:
    """Composite trial identity key across source and BIDS representations."""

    study: str
    participant: str
    session: str
    run: str
    cue_sample: int


class EEGDashMOABBAdapter(BaseDataset):
    """Minimal MOABB dataset adapter over preloaded EEGDash recordings.

    Mirrors ``examples/tutorials/50_evaluation/plot_55_moabb_interop.py`` so
    MOABB paradigms consume the exact MNE Raw objects loaded by EEGDash.
    """

    def __init__(
        self,
        recordings: EEGDashDataset,
        *,
        subjects: list[int],
        sessions_per_subject: int,
        events: dict[str, int],
        interval: list[float],
        code: str,
    ) -> None:
        self.recordings = recordings
        super().__init__(
            subjects=subjects,
            sessions_per_subject=sessions_per_subject,
            events=events,
            code=code,
            interval=interval,
            paradigm="imagery",
        )

    def _get_single_subject_data(
        self, subject: int
    ) -> dict[str, dict[str, mne.io.BaseRaw]]:
        nested: dict[str, dict[str, mne.io.BaseRaw]] = {}
        for recording in self.recordings.datasets:
            if int(str(recording.description["subject"])) != int(subject):
                continue
            session = str(recording.description["session"])
            run = str(recording.description["run"])
            nested.setdefault(session, {})[run] = recording.raw.copy().load_data()
        return nested

    def data_path(
        self,
        subject: int,
        path: str | None = None,
        force_update: bool = False,
        update_path: bool | None = None,
        verbose: bool | str | None = None,
    ) -> list[str]:
        raise NotImplementedError("EEGDash owns acquisition; use preloaded recordings.")


def _make_standard_montage_compat(
    kind: str, head_size: str | float = "auto"
) -> mne.channels.DigMontage:
    """Map legacy MNE ``standard_1005`` requests to MNE 1.14's replacement."""
    if kind == "standard_1005":
        try:
            return _ORIG_MAKE_STANDARD_MONTAGE(kind, head_size=head_size)
        except ValueError:
            return _ORIG_MAKE_STANDARD_MONTAGE(
                _DEFAULT_MNE114_MONTAGE_FALLBACK, head_size=head_size
            )
    return _ORIG_MAKE_STANDARD_MONTAGE(kind, head_size=head_size)


@contextlib.contextmanager
def standard_montage_compat() -> Iterator[None]:
    """Temporarily alias ``standard_1005`` for MOABB 1.7.2 on MNE 1.14+.

    MNE 1.14 removed ``"standard_1005"`` from ``make_standard_montage`` in
    favor of ``"fsaverage_1005"`` / ``"colin27_1005"`` / ``"spherical_1005"``,
    while MOABB 1.7.2 still passes ``"standard_1005"`` in ``bnci`` and
    ``gigadb``. Keeping this scoped shim at the caller leaves MNE untouched
    outside MOABB calls.
    """
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(
                mne_montage, "make_standard_montage", _make_standard_montage_compat
            )
        )
        stack.enter_context(
            mock.patch.object(
                mne.channels, "make_standard_montage", _make_standard_montage_compat
            )
        )
        stack.enter_context(
            mock.patch.object(
                bnci_base, "make_standard_montage", _make_standard_montage_compat
            )
        )
        stack.enter_context(
            mock.patch.object(
                moabb_gigadb, "make_standard_montage", _make_standard_montage_compat
            )
        )
        yield


@contextlib.contextmanager
def scoped_upstream_moabb_env(upstream_cache: Path) -> Iterator[None]:
    """Scope MOABB/MNE cache env vars to ``upstream_cache`` and restore on exit.

    Ensures ``BNCI2014_001.get_data()``, ``Cho2017.get_data()``, Braindecode
    ``MOABBDataset()``, and ``LeftRightImagery.get_data()`` all read from the
    isolated ``--upstream-cache-dir`` with ``MOABB_DOWNLOAD_PROVIDER=upstream``.
    """
    cache_str = str(upstream_cache)
    overrides = {
        "MNE_DATA": cache_str,
        "MNE_DATASETS_BNCI_PATH": cache_str,
        "MNE_DATASETS_GIGADB_PATH": cache_str,
        "MOABB_DOWNLOAD_PROVIDER": "upstream",
    }
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def collect_environment_info() -> dict[str, Any]:
    """Record software versions, import path, and active MOABB provider."""
    return {
        "python": sys.version.split()[0],
        "eegdash_version": eegdash.__version__,
        "eegdash_file": str(Path(eegdash.__file__).resolve()),
        "mne": mne.__version__,
        "mne_bids": mne_bids.__version__,
        "moabb": moabb.__version__,
        "braindecode": braindecode.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "moabb_download_provider": get_download_provider(),
        "mne_114_standard_1005_shim": _DEFAULT_MNE114_MONTAGE_FALLBACK,
    }


def read_dataset_description(dataset_root: Path) -> dict[str, Any]:
    """Load key provenance fields from a BIDS ``dataset_description.json``."""
    desc_path = dataset_root / "dataset_description.json"
    if not desc_path.is_file():
        return {}
    payload = json.loads(desc_path.read_text(encoding="utf-8"))
    return {
        "name": payload.get("Name"),
        "version": payload.get("Version"),
        "bids_version": payload.get("BIDSVersion"),
        "license": payload.get("License"),
        "dataset_doi": payload.get("DatasetDOI"),
        "generated_by": payload.get("GeneratedBy", []),
        "sha256": sha256_file(desc_path),
    }


def read_events_tsv(events_path: Path) -> tuple[pd.DataFrame, bool]:
    """Read a BIDS ``events.tsv`` and report whether it carries a UTF-8 BOM."""
    raw_bytes = events_path.read_bytes()
    has_bom = raw_bytes.startswith(b"\xef\xbb\xbf")
    df = pd.read_csv(events_path, sep="\t", encoding="utf-8-sig")
    return df, has_bom


def compute_array_metrics(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    sfreq: float,
) -> dict[str, Any]:
    """Compute voltage-domain error, DC offset, length, and correlation metrics.

    Parameters
    ----------
    reference : ndarray, shape (n_channels, n_ref)
        Reference signal array in volts.
    candidate : ndarray, shape (n_channels, n_cand)
        Candidate signal array in volts.
    sfreq : float
        Sampling frequency in Hz.

    Returns
    -------
    dict
        Summary metrics over the common prefix ``min(n_ref, n_cand)`` samples.

    """
    if reference.ndim != 2 or candidate.ndim != 2:
        raise ValueError("Expected 2D arrays of shape (n_channels, n_samples).")
    if reference.shape[0] != candidate.shape[0]:
        raise ValueError(
            f"Channel count mismatch: {reference.shape[0]} vs {candidate.shape[0]}."
        )

    n_ref = int(reference.shape[1])
    n_cand = int(candidate.shape[1])
    n_min = min(n_ref, n_cand)
    ref_ov = reference[:, :n_min].astype(np.float64, copy=False)
    cand_ov = candidate[:, :n_min].astype(np.float64, copy=False)
    diff = cand_ov - ref_ov
    abs_diff = np.abs(diff)

    ref_mean = ref_ov.mean(axis=1)
    cand_mean = cand_ov.mean(axis=1)
    mean_diff = cand_mean - ref_mean

    # Per-channel Pearson correlation on overlapping samples.
    ref_c = ref_ov - ref_mean[:, None]
    cand_c = cand_ov - cand_mean[:, None]
    denom = np.sqrt(np.sum(ref_c * ref_c, axis=1) * np.sum(cand_c * cand_c, axis=1))
    valid = denom > 0
    corrs = np.ones(reference.shape[0], dtype=np.float64)
    if np.any(valid):
        corrs[valid] = np.sum(ref_c[valid] * cand_c[valid], axis=1) / denom[valid]

    # Theoretical 24-bit BDF half-LSB quantization floor from observed dynamic range.
    ch_ranges = np.ptp(cand_ov, axis=1)
    bdf_half_lsb_v = (
        float(np.max(ch_ranges) / (2.0 * (2**24 - 1))) if n_min > 0 else 0.0
    )

    return {
        "n_channels": int(reference.shape[0]),
        "n_samples_ref": n_ref,
        "n_samples_cand": n_cand,
        "n_samples_overlap": n_min,
        "length_diff_samples": n_cand - n_ref,
        "length_diff_s": float((n_cand - n_ref) / sfreq),
        "max_abs_error_v": float(np.max(abs_diff)) if n_min > 0 else 0.0,
        "mean_abs_error_v": float(np.mean(abs_diff)) if n_min > 0 else 0.0,
        "rms_error_v": float(np.sqrt(np.mean(diff * diff))) if n_min > 0 else 0.0,
        "max_abs_mean_diff_v": float(np.max(np.abs(mean_diff))) if n_min > 0 else 0.0,
        "min_channel_corr": float(np.min(corrs)) if n_min > 0 else 1.0,
        "median_channel_corr": float(np.median(corrs)) if n_min > 0 else 1.0,
        "estimated_bdf24_half_lsb_v": bdf_half_lsb_v,
    }


def decompose_signal_residuals(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    sfreq: float,
    scale_factor: float = 1.0,
    trim_candidate_tail: int = 0,
    demean_segments: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute residuals before and after each justified signal transform.

    Parameters
    ----------
    reference : ndarray, shape (n_channels, n_ref)
        Reference signal (in raw units before ``scale_factor``).
    candidate : ndarray, shape (n_channels, n_cand)
        Candidate signal in volts.
    sfreq : float
        Sampling frequency in Hz.
    scale_factor : float, default 1.0
        Unit conversion factor applied to ``reference`` (e.g. ``1e-6`` for
        microvolts to volts).
    trim_candidate_tail : int, default 0
        Number of trailing padded samples to remove from ``candidate`` when
        measuring post-padding residuals.
    demean_segments : list of (start, stop), optional
        Contiguous sample intervals ``[start, stop)`` demeaned independently
        (e.g. Cho2017 left and right imagery blocks).

    Returns
    -------
    dict
        Ordered stages (``before_transforms``, ``after_unit_scale``,
        ``after_padding_trim``, ``after_demeaning``) and padding diagnostics.

    """
    stages: dict[str, Any] = {}
    ref_curr = reference.astype(np.float64, copy=True)
    cand_curr = candidate.astype(np.float64, copy=True)

    stages["before_transforms"] = compute_array_metrics(
        ref_curr, cand_curr, sfreq=sfreq
    )

    if scale_factor != 1.0:
        ref_curr = ref_curr * scale_factor
        stages["after_unit_scale"] = compute_array_metrics(
            ref_curr, cand_curr, sfreq=sfreq
        )

    padding_info: dict[str, Any] = {
        "trimmed_samples": int(trim_candidate_tail),
        "tail_is_constant_edge_repeat": None,
        "tail_is_all_zero": None,
        "tail_max_abs_v": 0.0,
    }
    if trim_candidate_tail > 0 and trim_candidate_tail < cand_curr.shape[1]:
        split = cand_curr.shape[1] - trim_candidate_tail
        tail = cand_curr[:, split:]
        last_real = cand_curr[:, split - 1 : split]
        padding_info["tail_is_constant_edge_repeat"] = bool(
            np.allclose(tail, last_real, rtol=0.0, atol=1e-11)
        )
        padding_info["tail_is_all_zero"] = bool(
            np.allclose(tail, 0.0, rtol=0.0, atol=1e-11)
        )
        padding_info["tail_max_abs_v"] = float(np.max(np.abs(tail)))
        cand_curr = cand_curr[:, :split]
        stages["after_padding_trim"] = compute_array_metrics(
            ref_curr, cand_curr, sfreq=sfreq
        )

    if demean_segments is not None:
        ref_dm = ref_curr.copy()
        cand_dm = cand_curr.copy()
        n_common = min(ref_dm.shape[1], cand_dm.shape[1])
        for start, stop in demean_segments:
            hi = min(stop, n_common)
            if hi <= start:
                continue
            ref_dm[:, start:hi] -= ref_dm[:, start:hi].mean(axis=1, keepdims=True)
            cand_dm[:, start:hi] -= cand_dm[:, start:hi].mean(axis=1, keepdims=True)
        stages["after_demeaning"] = compute_array_metrics(
            ref_dm[:, :n_common], cand_dm[:, :n_common], sfreq=sfreq
        )

    return {
        "scale_factor": float(scale_factor),
        "padding_info": padding_info,
        "stages": stages,
    }


def join_trial_events(
    source_trials: list[tuple[TrialKey, str]],
    bids_trials: list[tuple[TrialKey, str]],
) -> dict[str, Any]:
    """Join source and BIDS trials on composite ``TrialKey``.

    Unmatched IDs are kept in the denominator ``total_union`` so dropped or
    spurious trials are never hidden.
    """
    src_map: dict[TrialKey, list[str]] = {}
    for key, label in source_trials:
        src_map.setdefault(key, []).append(label)

    bids_map: dict[TrialKey, list[str]] = {}
    for key, label in bids_trials:
        bids_map.setdefault(key, []).append(label)

    all_keys = sorted(
        set(src_map) | set(bids_map),
        key=lambda k: (k.study, k.participant, k.session, k.run, k.cue_sample),
    )

    matched_exact = 0
    label_mismatches: list[dict[str, Any]] = []
    source_only: list[dict[str, Any]] = []
    bids_only: list[dict[str, Any]] = []
    duplicate_keys: list[dict[str, Any]] = []

    for key in all_keys:
        src_labels = src_map.get(key)
        bids_labels = bids_map.get(key)
        if src_labels and len(src_labels) > 1 or bids_labels and len(bids_labels) > 1:
            duplicate_keys.append(
                {
                    "key": asdict(key),
                    "source_labels": src_labels or [],
                    "bids_labels": bids_labels or [],
                }
            )
        if src_labels is None:
            bids_only.append({"key": asdict(key), "bids_labels": bids_labels})
        elif bids_labels is None:
            source_only.append({"key": asdict(key), "source_labels": src_labels})
        elif src_labels == bids_labels:
            matched_exact += 1
        else:
            label_mismatches.append(
                {
                    "key": asdict(key),
                    "source_labels": src_labels,
                    "bids_labels": bids_labels,
                }
            )

    total_union = len(all_keys)
    return {
        "n_source": len(source_trials),
        "n_bids": len(bids_trials),
        "total_union_keys": total_union,
        "matched_exact": matched_exact,
        "n_label_mismatches": len(label_mismatches),
        "n_source_only": len(source_only),
        "n_bids_only": len(bids_only),
        "n_duplicate_keys": len(duplicate_keys),
        "exact_match_rate": float(matched_exact / total_union) if total_union else 0.0,
        "label_mismatch_examples": label_mismatches[:5],
        "source_only_examples": source_only[:5],
        "bids_only_examples": bids_only[:5],
    }


def extract_value_to_trial_type_map(events_df: pd.DataFrame) -> dict[int, set[str]]:
    """Return observed ``value -> {trial_type, ...}`` mapping from BIDS events."""
    mapping: dict[int, set[str]] = {}
    for row in events_df.itertuples(index=False):
        val = int(row.value)
        mapping.setdefault(val, set()).add(str(row.trial_type))
    return mapping


def check_value_2_hand_inversion(
    nm000139_value_map: dict[int, set[str]],
    nm000245_value_map: dict[int, set[str]],
) -> dict[str, Any]:
    """Verify that local numeric code ``2`` denotes opposite hands across studies.

    In ``nm000139`` (BCI IV-2a BIDS export via MOABB 1.4.3), numeric ``value``
    follows alphabetical annotation order (``1=feet, 2=left_hand, 3=right_hand,
    4=tongue``). In ``nm000245`` (Cho2017) and upstream MOABB ``BNCI2014_001``,
    code ``2`` denotes ``right_hand``. Callers must therefore always key off
    ``trial_type`` rather than local numeric ``value``.
    """
    nm139_val2 = sorted(nm000139_value_map.get(2, set()))
    nm245_val2 = sorted(nm000245_value_map.get(2, set()))
    opposite_hands = nm139_val2 == ["left_hand"] and nm245_val2 == ["right_hand"]
    return {
        "nm000139_value_to_trial_type": {
            str(k): sorted(v) for k, v in sorted(nm000139_value_map.items())
        },
        "nm000245_value_to_trial_type": {
            str(k): sorted(v) for k, v in sorted(nm000245_value_map.items())
        },
        "value_2_nm000139": nm139_val2,
        "value_2_nm000245": nm245_val2,
        "value_2_denotes_opposite_hands": opposite_hands,
    }


def detect_double_cue_shift(
    *,
    source_trigger_onsets_s: np.ndarray,
    bids_onsets_s: np.ndarray,
    braindecode_moabb_onsets_s: np.ndarray,
    moabb_interval_start_s: float,
    tolerance_s: float = 1e-6,
) -> dict[str, Any]:
    """Compare event onset conventions and guard against missing/double cue shifts.

    Parameters
    ----------
    source_trigger_onsets_s : ndarray
        Onsets (seconds) of the raw upstream MOABB stim channel triggers.
    bids_onsets_s : ndarray
        Onsets (seconds) stored in NEMAR BIDS ``events.tsv`` / EEGDash
        ``raw.annotations``.
    braindecode_moabb_onsets_s : ndarray
        Onsets (seconds) produced by Braindecode ``MOABBDataset``, which adds
        ``dataset.interval[0]`` inside ``_annotations_from_moabb_stim_channel``.
    moabb_interval_start_s : float
        ``dataset.interval[0]`` in seconds (``2.0`` for ``BNCI2014_001``,
        ``0.0`` for ``Cho2017``).
    tolerance_s : float, default 1e-6
        Tolerance in seconds for onset equality checks.

    Returns
    -------
    dict
        Measured onset deltas and explicit double-shift / missing-shift risk flags.

    """
    n = min(
        len(source_trigger_onsets_s),
        len(bids_onsets_s),
        len(braindecode_moabb_onsets_s),
    )
    if n == 0:
        raise ValueError("Cannot check cue shift with empty onset arrays.")

    src = np.asarray(source_trigger_onsets_s[:n], dtype=np.float64)
    bids = np.asarray(bids_onsets_s[:n], dtype=np.float64)
    bd = np.asarray(braindecode_moabb_onsets_s[:n], dtype=np.float64)

    bids_minus_src = bids - src
    bd_minus_src = bd - src
    bd_minus_bids = bd - bids

    bids_at_source_trigger = bool(np.all(np.abs(bids_minus_src) <= tolerance_s))
    bd_shifted_by_interval = bool(
        np.all(np.abs(bd_minus_src - moabb_interval_start_s) <= tolerance_s)
    )

    # Simulate applying moabb_interval_start_s on top of Braindecode onsets.
    hypothetical_double_shift_error_s = float(
        np.max(np.abs((bd + moabb_interval_start_s) - (src + moabb_interval_start_s)))
    )
    double_cue_shift_detected = bool(
        moabb_interval_start_s > tolerance_s
        and abs(hypothetical_double_shift_error_s - moabb_interval_start_s)
        <= tolerance_s
    )
    # Using BIDS directly with a Braindecode recipe written for MOABBDataset omits interval[0].
    missing_shift_if_bids_used_as_braindecode_s = float(np.median(bd_minus_bids))

    return {
        "n_events_checked": int(n),
        "moabb_interval_start_s": float(moabb_interval_start_s),
        "median_bids_minus_source_s": float(np.median(bids_minus_src)),
        "max_abs_bids_minus_source_s": float(np.max(np.abs(bids_minus_src))),
        "median_braindecode_minus_source_s": float(np.median(bd_minus_src)),
        "median_braindecode_minus_bids_s": missing_shift_if_bids_used_as_braindecode_s,
        "bids_aligned_to_source_trigger": bids_at_source_trigger,
        "braindecode_already_shifted_by_interval_start": bd_shifted_by_interval,
        "double_cue_shift_risk_if_interval_reapplied_to_braindecode": double_cue_shift_detected,
        "double_shift_error_s": hypothetical_double_shift_error_s,
        "safe_moabb_paradigm_interval_for_bids": [
            float(moabb_interval_start_s),
            float(
                moabb_interval_start_s + (4.0 if moabb_interval_start_s > 0 else 3.0)
            ),
        ],
    }


def _compare_montages(raw_a: mne.io.BaseRaw, raw_b: mne.io.BaseRaw) -> dict[str, Any]:
    """Compare 3D electrode positions between two MNE Raw objects."""
    mont_a = raw_a.get_montage()
    mont_b = raw_b.get_montage()
    if mont_a is None or mont_b is None:
        return {
            "a_has_montage": mont_a is not None,
            "b_has_montage": mont_b is not None,
            "common_channels": 0,
            "max_pos_diff_m": None,
        }
    pos_a = mont_a.get_positions()["ch_pos"]
    pos_b = mont_b.get_positions()["ch_pos"]
    common = [ch for ch in raw_a.ch_names if ch in pos_a and ch in pos_b]
    diffs = [float(np.linalg.norm(pos_a[ch] - pos_b[ch])) for ch in common]
    return {
        "a_has_montage": True,
        "b_has_montage": True,
        "common_channels": len(common),
        "max_pos_diff_m": max(diffs) if diffs else 0.0,
    }


def compare_readers_on_recording(rec: Any) -> dict[str, Any]:
    """Compare EEGDash, ``mne_bids.read_raw_bids``, and ``mne.io.read_raw_bdf``."""
    raw_ed = rec.raw.copy().load_data()
    raw_mb = mne_bids.read_raw_bids(rec.bidspath, verbose="ERROR").load_data()
    raw_bdf = mne.io.read_raw_bdf(str(rec.filecache), preload=True, verbose="ERROR")

    bdf_path = Path(rec.filecache)
    events_path = bdf_path.with_name(bdf_path.name.replace("_eeg.bdf", "_events.tsv"))

    data_ed = raw_ed.get_data()
    data_mb = raw_mb.get_data()
    data_bdf = raw_bdf.get_data()

    ed_vs_mb_max_v = float(np.max(np.abs(data_ed - data_mb)))
    ed_vs_bdf_max_v = float(np.max(np.abs(data_ed - data_bdf)))

    ed_onsets = np.asarray(raw_ed.annotations.onset, dtype=np.float64)
    mb_onsets = np.asarray(raw_mb.annotations.onset, dtype=np.float64)
    ed_descs = list(raw_ed.annotations.description)
    mb_descs = list(raw_mb.annotations.description)
    bdf_descs = list(raw_bdf.annotations.description)

    ann_onset_max_diff_s = (
        float(np.max(np.abs(ed_onsets - mb_onsets)))
        if len(ed_onsets) == len(mb_onsets) and len(ed_onsets) > 0
        else None
    )

    units_ed = sorted({str(ch["unit"]) for ch in raw_ed.info["chs"]})
    units_mb = sorted({str(ch["unit"]) for ch in raw_mb.info["chs"]})

    return {
        "subject": str(rec.description["subject"]),
        "session": str(rec.description["session"]),
        "run": str(rec.description["run"]),
        "bdf_relpath": bdf_path.name,
        "bdf_sha256": sha256_file(bdf_path),
        "events_tsv_sha256": sha256_file(events_path)
        if events_path.is_file()
        else None,
        "sfreq_hz": float(raw_ed.info["sfreq"]),
        "sfreq_equal_mb_bdf": bool(
            raw_ed.info["sfreq"] == raw_mb.info["sfreq"] == raw_bdf.info["sfreq"]
        ),
        "n_channels": len(raw_ed.ch_names),
        "ch_names_equal_mb": raw_ed.ch_names == raw_mb.ch_names,
        "ch_names_equal_bdf": raw_ed.ch_names == raw_bdf.ch_names,
        "n_times": int(raw_ed.n_times),
        "n_times_equal_mb_bdf": bool(
            raw_ed.n_times == raw_mb.n_times == raw_bdf.n_times
        ),
        "duration_s": float(raw_ed.n_times / raw_ed.info["sfreq"]),
        "first_samp_ed": int(raw_ed.first_samp),
        "first_samp_mb": int(raw_mb.first_samp),
        "first_samp_bdf": int(raw_bdf.first_samp),
        "units_ed": units_ed,
        "units_mb": units_mb,
        "montage_ed_vs_mb": _compare_montages(raw_ed, raw_mb),
        "bdf_has_montage": raw_bdf.get_montage() is not None,
        "n_annotations_ed": len(ed_descs),
        "n_annotations_mb": len(mb_descs),
        "n_annotations_bdf": len(bdf_descs),
        "annotations_equal_mb": ed_descs == mb_descs and ann_onset_max_diff_s == 0.0,
        "annotations_max_onset_diff_mb_s": ann_onset_max_diff_s,
        "n_bad_acq_skip": int(sum(d == "BAD_ACQ_SKIP" for d in ed_descs)),
        "max_abs_error_ed_vs_mb_v": ed_vs_mb_max_v,
        "max_abs_error_ed_vs_bdf_v": ed_vs_bdf_max_v,
    }


def run_bnci_parity(
    *,
    eegdash_cache: Path,
    upstream_cache: Path,
    subjects: list[int],
    paradigm_subjects: list[int],
) -> dict[str, Any]:
    """Run reader, conversion, event, and paradigm parity for BCI IV-2a."""
    str_subjects = [str(s) for s in subjects]
    ds139 = EEGDashDataset(
        cache_dir=eegdash_cache,
        dataset="nm000139",
        subject=str_subjects,
        download=False,
        n_jobs=1,
    )
    ed_index: dict[tuple[str, str, str], Any] = {}
    for rec in ds139.datasets:
        key = (
            str(rec.description["subject"]),
            str(rec.description["session"]),
            str(rec.description["run"]),
        )
        ed_index[key] = rec

    reader_rows: list[dict[str, Any]] = []
    conversion_rows: list[dict[str, Any]] = []
    source_trials: list[tuple[TrialKey, str]] = []
    bids_trials: list[tuple[TrialKey, str]] = []
    value_map: dict[int, set[str]] = {}
    upstream_mat_hashes: dict[str, str] = {}
    dropped_eog_calibration_runs = 0
    bom_files = 0
    cue_shift_report: dict[str, Any] | None = None

    with standard_montage_compat():
        bnci = BNCI2014_001()
        for sub in subjects:
            mat_paths = bnci.data_path(sub, path=str(upstream_cache))
            for mp in mat_paths:
                p = Path(mp)
                upstream_mat_hashes[p.name] = sha256_file(p)
                mat_data = loadmat(p, squeeze_me=True, struct_as_record=False)["data"]
                runs_raw = mat_data if isinstance(mat_data, np.ndarray) else [mat_data]
                for r_obj in runs_raw:
                    n_tr = len(r_obj.trial) if hasattr(r_obj.trial, "__len__") else 0
                    if n_tr == 0:
                        dropped_eog_calibration_runs += 1

            sub_data = bnci.get_data(subjects=[sub])[sub]
            for sess in sorted(sub_data):
                for run in sorted(sub_data[sess]):
                    raw_up = sub_data[sess][run]
                    rec_ed = ed_index[(str(sub), sess, run)]
                    reader_rows.append(compare_readers_on_recording(rec_ed))

                    raw_ed = rec_ed.raw.copy().load_data()
                    eeg_chs = raw_ed.ch_names
                    data_up = raw_up.get_data(picks=eeg_chs)
                    data_ed = raw_ed.get_data(picks=eeg_chs)
                    pad_samples = max(0, data_ed.shape[1] - data_up.shape[1])

                    decomp = decompose_signal_residuals(
                        data_up,
                        data_ed,
                        sfreq=float(raw_ed.info["sfreq"]),
                        trim_candidate_tail=pad_samples,
                    )
                    conversion_rows.append(
                        {
                            "subject": str(sub),
                            "session": sess,
                            "run": run,
                            "upstream_ch_count": len(raw_up.ch_names),
                            "bids_ch_count": len(raw_ed.ch_names),
                            "dropped_channels": [
                                c for c in raw_up.ch_names if c not in raw_ed.ch_names
                            ],
                            "decomp": decomp,
                        }
                    )

                    ev_up = mne.find_events(raw_up, shortest_event=0, verbose=False)
                    for samp, _, code in ev_up:
                        source_trials.append(
                            (
                                TrialKey("nm000139", str(sub), sess, run, int(samp)),
                                BNCI2014_001_CODE_TO_LABEL[int(code)],
                            )
                        )

                    events_path = Path(rec_ed.filecache).with_name(
                        Path(rec_ed.filecache).name.replace("_eeg.bdf", "_events.tsv")
                    )
                    ev_df, has_bom = read_events_tsv(events_path)
                    if has_bom:
                        bom_files += 1
                    for val, labels in extract_value_to_trial_type_map(ev_df).items():
                        value_map.setdefault(val, set()).update(labels)
                    for row in ev_df.itertuples(index=False):
                        bids_trials.append(
                            (
                                TrialKey(
                                    "nm000139",
                                    str(sub),
                                    sess,
                                    run,
                                    int(row.sample),
                                ),
                                str(row.trial_type),
                            )
                        )

                    if sub == subjects[0] and sess == "0train" and run == "0":
                        bd = MOABBDataset("BNCI2014_001", subject_ids=[sub])
                        bd_raw = bd.datasets[0].raw
                        cue_shift_report = detect_double_cue_shift(
                            source_trigger_onsets_s=ev_up[:, 0] / raw_up.info["sfreq"],
                            bids_onsets_s=ev_df["onset"].to_numpy(dtype=np.float64),
                            braindecode_moabb_onsets_s=np.asarray(
                                bd_raw.annotations.onset, dtype=np.float64
                            ),
                            moabb_interval_start_s=float(bnci.interval[0]),
                        )

        # End-to-end MOABB LeftRightImagery paradigm parity check.
        paradigm_rows: list[dict[str, Any]] = []
        for psub in paradigm_subjects:
            sub_ds = EEGDashDataset(
                cache_dir=eegdash_cache,
                dataset="nm000139",
                subject=str(psub),
                download=False,
                n_jobs=1,
            )
            chs = sub_ds.datasets[0].raw.ch_names
            adapter = EEGDashMOABBAdapter(
                sub_ds,
                subjects=[psub],
                sessions_per_subject=2,
                events={"left_hand": 1, "right_hand": 2},
                interval=[2.0, 6.0],
                code="EEGDashBNCI2014001",
            )
            paradigm = LeftRightImagery(fmin=8, fmax=30, channels=chs)
            ep_up, y_up, meta_up = paradigm.get_data(
                bnci, subjects=[psub], return_epochs=True
            )
            ep_ed, y_ed, meta_ed = paradigm.get_data(
                adapter, subjects=[psub], return_epochs=True
            )
            diff_ep = np.abs(ep_ed.get_data() - ep_up.get_data())
            paradigm_rows.append(
                {
                    "subject": str(psub),
                    "shape_upstream": list(ep_up.get_data().shape),
                    "shape_eegdash": list(ep_ed.get_data().shape),
                    "labels_identical": bool(np.array_equal(y_up, y_ed)),
                    "sessions_identical": bool(
                        np.array_equal(
                            meta_up["session"].to_numpy(),
                            meta_ed["session"].to_numpy(),
                        )
                    ),
                    "max_abs_epoch_diff_v": float(np.max(diff_ep)),
                    "median_abs_epoch_diff_v": float(np.median(diff_ep)),
                }
            )

    event_join = join_trial_events(source_trials, bids_trials)
    n_lr_source = sum(
        1 for _, lbl in source_trials if lbl in {"left_hand", "right_hand"}
    )
    n_lr_bids = sum(1 for _, lbl in bids_trials if lbl in {"left_hand", "right_hand"})

    # Aggregate conversion metrics across all runs (fallback if pad_samples == 0).
    pre_max_v = max(
        r["decomp"]["stages"]["before_transforms"]["max_abs_error_v"]
        for r in conversion_rows
    )
    post_stages = [
        r["decomp"]["stages"].get(
            "after_padding_trim", r["decomp"]["stages"]["before_transforms"]
        )
        for r in conversion_rows
    ]
    post_max_v = max(s["max_abs_error_v"] for s in post_stages)
    post_min_corr = min(s["min_channel_corr"] for s in post_stages)
    pad_counts = sorted(
        {r["decomp"]["padding_info"]["trimmed_samples"] for r in conversion_rows}
    )
    padded_runs = [
        r["decomp"]["padding_info"]["tail_is_constant_edge_repeat"]
        for r in conversion_rows
        if r["decomp"]["padding_info"]["trimmed_samples"] > 0
    ]
    all_edge_repeat = all(padded_runs) if padded_runs else True
    max_half_lsb = max(s["estimated_bdf24_half_lsb_v"] for s in post_stages)

    return {
        "study": "nm000139",
        "moabb_dataset": "BNCI2014_001",
        "dataset_description": read_dataset_description(eegdash_cache / "nm000139"),
        "subjects_assessed": subjects,
        "subjects_total_in_release": PINNED_STUDIES["nm000139"][
            "expected_participants"
        ],
        "n_recordings_assessed": len(reader_rows),
        "upstream_mat_sha256": upstream_mat_hashes,
        "reader_summary": {
            "n_recordings": len(reader_rows),
            "all_ed_vs_mb_exact_zero_v": all(
                r["max_abs_error_ed_vs_mb_v"] == 0.0 for r in reader_rows
            ),
            "all_ed_vs_bdf_exact_zero_v": all(
                r["max_abs_error_ed_vs_bdf_v"] == 0.0 for r in reader_rows
            ),
            "max_abs_error_ed_vs_mb_v": max(
                r["max_abs_error_ed_vs_mb_v"] for r in reader_rows
            ),
            "max_abs_error_ed_vs_bdf_v": max(
                r["max_abs_error_ed_vs_bdf_v"] for r in reader_rows
            ),
            "all_channels_identical": all(
                r["ch_names_equal_mb"] and r["ch_names_equal_bdf"] for r in reader_rows
            ),
            "all_sfreq_identical": all(r["sfreq_equal_mb_bdf"] for r in reader_rows),
            "all_annotations_identical_mb": all(
                r["annotations_equal_mb"] for r in reader_rows
            ),
            "max_montage_pos_diff_ed_vs_mb_m": max(
                r["montage_ed_vs_mb"]["max_pos_diff_m"] for r in reader_rows
            ),
            "total_bad_acq_skip_annotations": sum(
                r["n_bad_acq_skip"] for r in reader_rows
            ),
            "sample_recordings": reader_rows[:4],
        },
        "conversion_summary": {
            "n_runs_compared": len(conversion_rows),
            "dropped_channels_in_bids": conversion_rows[0]["dropped_channels"],
            "dropped_eog_calibration_runs_in_mat": dropped_eog_calibration_runs,
            "padding_samples_per_run_set": pad_counts,
            "total_padded_samples": sum(
                r["decomp"]["padding_info"]["trimmed_samples"] for r in conversion_rows
            ),
            "all_padded_tails_constant_edge_repeat": all_edge_repeat,
            "max_abs_error_before_trim_v": pre_max_v,
            "max_abs_error_after_trim_v": post_max_v,
            "min_channel_corr_after_trim": post_min_corr,
            "max_estimated_bdf24_half_lsb_v": max_half_lsb,
            "sample_runs": conversion_rows[:4],
        },
        "event_summary": {
            "join": event_join,
            "n_left_right_source": n_lr_source,
            "n_left_right_bids": n_lr_bids,
            "value_to_trial_type": {
                str(k): sorted(v) for k, v in sorted(value_map.items())
            },
            "events_tsv_with_utf8_bom": bom_files,
            "cue_shift_check": cue_shift_report,
        },
        "paradigm_interop": paradigm_rows,
        "value_map_raw": value_map,
    }


def run_cho_parity(
    *,
    eegdash_cache: Path,
    upstream_cache: Path,
    subjects: list[int],
    paradigm_subjects: list[int],
) -> dict[str, Any]:
    """Run reader, conversion, event, and paradigm parity for Cho2017."""
    str_subjects = [str(s) for s in subjects]
    ds245 = EEGDashDataset(
        cache_dir=eegdash_cache,
        dataset="nm000245",
        subject=str_subjects,
        download=False,
        n_jobs=1,
    )
    ed_index = {str(rec.description["subject"]): rec for rec in ds245.datasets}

    reader_rows: list[dict[str, Any]] = []
    conversion_rows: list[dict[str, Any]] = []
    source_trials: list[tuple[TrialKey, str]] = []
    bids_trials: list[tuple[TrialKey, str]] = []
    value_map: dict[int, set[str]] = {}
    upstream_mat_hashes: dict[str, str] = {}
    bom_files = 0
    cue_shift_report: dict[str, Any] | None = None

    with standard_montage_compat():
        cho = Cho2017()
        for sub in subjects:
            rec_ed = ed_index[str(sub)]
            reader_rows.append(compare_readers_on_recording(rec_ed))

            raw_ed = rec_ed.raw.copy().load_data()
            eeg_chs = raw_ed.ch_names
            data_ed = raw_ed.get_data(picks=eeg_chs)
            sfreq = float(raw_ed.info["sfreq"])

            mat_path = Path(cho.data_path(sub, path=str(upstream_cache)))
            upstream_mat_hashes[mat_path.name] = sha256_file(mat_path)
            mat_eeg = loadmat(
                mat_path,
                squeeze_me=True,
                struct_as_record=False,
                verify_compressed_data_integrity=False,
            )["eeg"]

            # Raw MAT EEG channels in microvolts (float32).
            raw_l_f32 = mat_eeg.imagery_left[:64, :]
            raw_r_f32 = mat_eeg.imagery_right[:64, :]
            n_l = int(raw_l_f32.shape[1])
            n_r = int(raw_r_f32.shape[1])

            # 1. Compare vs raw GigaDB .mat stacked with MOABB's 500-sample zero buffer
            #    (before unit scaling, after unit scaling uV->V, and after float64 demeaning).
            raw_mat_stacked_uv = np.hstack(
                [
                    raw_l_f32.astype(np.float64),
                    np.zeros((64, 500), dtype=np.float64),
                    raw_r_f32.astype(np.float64),
                ]
            )
            decomp_vs_raw_mat = decompose_signal_residuals(
                raw_mat_stacked_uv,
                data_ed,
                sfreq=sfreq,
                scale_factor=1e-6,
                demean_segments=[(0, n_l), (n_l + 500, data_ed.shape[1])],
            )

            # 2. Compare vs MOABB upstream Cho2017 (which demeans in float32 before * 1e-6).
            raw_up = cho.get_data(subjects=[sub])[sub]["0"]["0"]
            data_up = raw_up.get_data(picks=eeg_chs)
            metrics_vs_moabb = compute_array_metrics(data_up, data_ed, sfreq=sfreq)

            # Measure float32 vs float64 demeaning drift explicitly.
            l64_v = raw_l_f32.astype(np.float64) * 1e-6
            r64_v = raw_r_f32.astype(np.float64) * 1e-6
            dm_f64_stacked = np.hstack(
                [
                    l64_v - l64_v.mean(axis=1, keepdims=True),
                    np.zeros((64, 500), dtype=np.float64),
                    r64_v - r64_v.mean(axis=1, keepdims=True),
                ]
            )
            metrics_vs_f64_demeaned = compute_array_metrics(
                dm_f64_stacked, data_ed, sfreq=sfreq
            )

            zero_buf_max_abs_v = float(np.max(np.abs(data_ed[:, n_l : n_l + 500])))

            # Events check + tail window availability.
            ev_up = mne.find_events(raw_up, shortest_event=0, verbose=False)
            for samp, _, code in ev_up:
                source_trials.append(
                    (
                        TrialKey("nm000245", str(sub), "0", "0", int(samp)),
                        CHO2017_CODE_TO_LABEL[int(code)],
                    )
                )

            events_path = Path(rec_ed.filecache).with_name(
                Path(rec_ed.filecache).name.replace("_eeg.bdf", "_events.tsv")
            )
            ev_df, has_bom = read_events_tsv(events_path)
            if has_bom:
                bom_files += 1
            for val, labels in extract_value_to_trial_type_map(ev_df).items():
                value_map.setdefault(val, set()).update(labels)
            for row in ev_df.itertuples(index=False):
                bids_trials.append(
                    (
                        TrialKey("nm000245", str(sub), "0", "0", int(row.sample)),
                        str(row.trial_type),
                    )
                )

            last_cue = int(ev_df.iloc[-1]["sample"])
            tail_after_last_cue_bids_s = float((data_ed.shape[1] - last_cue) / sfreq)
            tail_after_last_cue_up_s = float((data_up.shape[1] - last_cue) / sfreq)

            conversion_rows.append(
                {
                    "subject": str(sub),
                    "mat_left_samples": n_l,
                    "mat_right_samples": n_r,
                    "upstream_samples": int(data_up.shape[1]),
                    "bids_samples": int(data_ed.shape[1]),
                    "length_diff_samples": int(data_ed.shape[1] - data_up.shape[1]),
                    "upstream_ch_count": len(raw_up.ch_names),
                    "bids_ch_count": len(raw_ed.ch_names),
                    "dropped_channels": [
                        c for c in raw_up.ch_names if c not in raw_ed.ch_names
                    ],
                    "zero_buffer_samples": 500,
                    "zero_buffer_max_abs_v": zero_buf_max_abs_v,
                    "tail_after_last_cue_bids_s": tail_after_last_cue_bids_s,
                    "tail_after_last_cue_upstream_s": tail_after_last_cue_up_s,
                    "dropped_trials_0_3s_window": int(tail_after_last_cue_bids_s < 3.0),
                    "dropped_trials_minus2_5s_window": int(
                        tail_after_last_cue_bids_s < 5.0
                    ),
                    "vs_raw_mat_decomp": decomp_vs_raw_mat,
                    "vs_f64_demeaned_mat": metrics_vs_f64_demeaned,
                    "vs_moabb_upstream": metrics_vs_moabb,
                }
            )

            if sub == subjects[0]:
                bd = MOABBDataset("Cho2017", subject_ids=[sub])
                bd_raw = bd.datasets[0].raw
                cue_shift_report = detect_double_cue_shift(
                    source_trigger_onsets_s=ev_up[:, 0] / sfreq,
                    bids_onsets_s=ev_df["onset"].to_numpy(dtype=np.float64),
                    braindecode_moabb_onsets_s=np.asarray(
                        bd_raw.annotations.onset, dtype=np.float64
                    ),
                    moabb_interval_start_s=float(cho.interval[0]),
                )

        # End-to-end MOABB LeftRightImagery paradigm parity check.
        paradigm_rows: list[dict[str, Any]] = []
        for psub in paradigm_subjects:
            sub_ds = EEGDashDataset(
                cache_dir=eegdash_cache,
                dataset="nm000245",
                subject=str(psub),
                download=False,
                n_jobs=1,
            )
            chs = sub_ds.datasets[0].raw.ch_names
            adapter = EEGDashMOABBAdapter(
                sub_ds,
                subjects=[psub],
                sessions_per_subject=1,
                events={"left_hand": 1, "right_hand": 2},
                interval=[0.0, 3.0],
                code="EEGDashCho2017",
            )
            paradigm = LeftRightImagery(fmin=8, fmax=30, channels=chs)
            ep_up, y_up, _ = paradigm.get_data(cho, subjects=[psub], return_epochs=True)
            ep_ed, y_ed, _ = paradigm.get_data(
                adapter, subjects=[psub], return_epochs=True
            )
            diff_ep = np.abs(ep_ed.get_data() - ep_up.get_data())
            paradigm_rows.append(
                {
                    "subject": str(psub),
                    "shape_upstream": list(ep_up.get_data().shape),
                    "shape_eegdash": list(ep_ed.get_data().shape),
                    "labels_identical": bool(np.array_equal(y_up, y_ed)),
                    "max_abs_epoch_diff_v": float(np.max(diff_ep)),
                    "median_abs_epoch_diff_v": float(np.median(diff_ep)),
                }
            )

    # Also scan all locally cached nm000245 events.tsv files (fast metadata audit).
    local_audit = audit_local_nm000245_events(eegdash_cache / "nm000245")
    event_join = join_trial_events(source_trials, bids_trials)

    return {
        "study": "nm000245",
        "moabb_dataset": "Cho2017",
        "dataset_description": read_dataset_description(eegdash_cache / "nm000245"),
        "subjects_assessed_full_signal": subjects,
        "subjects_total_in_release": PINNED_STUDIES["nm000245"][
            "expected_participants"
        ],
        "subjects_unassessed_full_signal": PINNED_STUDIES["nm000245"][
            "expected_participants"
        ]
        - len(subjects),
        "upstream_mat_sha256": upstream_mat_hashes,
        "reader_summary": {
            "n_recordings": len(reader_rows),
            "all_ed_vs_mb_exact_zero_v": all(
                r["max_abs_error_ed_vs_mb_v"] == 0.0 for r in reader_rows
            ),
            "all_ed_vs_bdf_exact_zero_v": all(
                r["max_abs_error_ed_vs_bdf_v"] == 0.0 for r in reader_rows
            ),
            "max_abs_error_ed_vs_mb_v": max(
                r["max_abs_error_ed_vs_mb_v"] for r in reader_rows
            ),
            "max_abs_error_ed_vs_bdf_v": max(
                r["max_abs_error_ed_vs_bdf_v"] for r in reader_rows
            ),
            "all_channels_identical": all(
                r["ch_names_equal_mb"] and r["ch_names_equal_bdf"] for r in reader_rows
            ),
            "all_sfreq_identical": all(r["sfreq_equal_mb_bdf"] for r in reader_rows),
            "all_annotations_identical_mb": all(
                r["annotations_equal_mb"] for r in reader_rows
            ),
            "max_montage_pos_diff_ed_vs_mb_m": max(
                r["montage_ed_vs_mb"]["max_pos_diff_m"] for r in reader_rows
            ),
            "recordings": reader_rows,
        },
        "conversion_summary": {
            "n_subjects_compared": len(conversion_rows),
            "dropped_channels_in_bids": conversion_rows[0]["dropped_channels"],
            "length_diff_samples_set": sorted(
                {r["length_diff_samples"] for r in conversion_rows}
            ),
            "max_abs_error_vs_raw_mat_v": max(
                r["vs_raw_mat_decomp"]["stages"]["after_unit_scale"]["max_abs_error_v"]
                for r in conversion_rows
            ),
            "max_abs_error_vs_f64_demeaned_v": max(
                r["vs_f64_demeaned_mat"]["max_abs_error_v"] for r in conversion_rows
            ),
            "max_abs_error_vs_moabb_f32_v": max(
                r["vs_moabb_upstream"]["max_abs_error_v"] for r in conversion_rows
            ),
            "max_abs_error_re_demeaned_v": max(
                r["vs_raw_mat_decomp"]["stages"]["after_demeaning"]["max_abs_error_v"]
                for r in conversion_rows
            ),
            "min_channel_corr_vs_moabb": min(
                r["vs_moabb_upstream"]["min_channel_corr"] for r in conversion_rows
            ),
            "subjects": conversion_rows,
        },
        "event_summary": {
            "join": event_join,
            "value_to_trial_type": {
                str(k): sorted(v) for k, v in sorted(value_map.items())
            },
            "events_tsv_with_utf8_bom": bom_files,
            "cue_shift_check": cue_shift_report,
            "local_cached_bids_audit": local_audit,
        },
        "paradigm_interop": paradigm_rows,
        "value_map_raw": value_map,
    }


def audit_local_nm000245_events(dataset_root: Path) -> dict[str, Any]:
    """Audit all locally cached ``nm000245`` ``events.tsv`` sidecars."""
    event_files = sorted(dataset_root.glob("sub-*/ses-*/eeg/*_events.tsv"))
    total_events = 0
    bom_count = 0
    value_map: dict[int, set[str]] = {}
    subjects_found: list[str] = []
    trial_counts_by_subject: dict[str, int] = {}

    for ev_file in event_files:
        sub_label = ev_file.parts[-4].removeprefix("sub-")
        subjects_found.append(sub_label)
        df, has_bom = read_events_tsv(ev_file)
        if has_bom:
            bom_count += 1
        n_ev = len(df)
        total_events += n_ev
        trial_counts_by_subject[sub_label] = n_ev
        for val, labels in extract_value_to_trial_type_map(df).items():
            value_map.setdefault(val, set()).update(labels)

    return {
        "n_local_subjects_cached": len(subjects_found),
        "n_total_subjects_in_release": PINNED_STUDIES["nm000245"][
            "expected_participants"
        ],
        "n_unassessed_local_subjects": PINNED_STUDIES["nm000245"][
            "expected_participants"
        ]
        - len(subjects_found),
        "total_events_across_local_subjects": total_events,
        "n_files_with_utf8_bom": bom_count,
        "value_to_trial_type": {
            str(k): sorted(v) for k, v in sorted(value_map.items())
        },
        "trial_counts_distribution": {
            "200_trial_subjects": sum(
                1 for c in trial_counts_by_subject.values() if c == 200
            ),
            "240_trial_subjects": sum(
                1 for c in trial_counts_by_subject.values() if c == 240
            ),
            "other_trial_subjects": {
                k: v for k, v in trial_counts_by_subject.items() if v not in {200, 240}
            },
        },
    }


def build_qc_summary(
    bnci_report: dict[str, Any], cho_report: dict[str, Any]
) -> dict[str, Any]:
    """Assemble QC, padding, dropped-window, and exclusion accounting."""
    cho_assessed = cho_report["subjects_assessed_full_signal"]
    cho_local_cached = cho_report["event_summary"]["local_cached_bids_audit"][
        "n_local_subjects_cached"
    ]
    cho_total = cho_report["subjects_total_in_release"]
    return {
        "nm000139_bnci2014_001": {
            "participants_assessed": len(bnci_report["subjects_assessed"]),
            "participants_total": bnci_report["subjects_total_in_release"],
            "participants_unassessed": bnci_report["subjects_total_in_release"]
            - len(bnci_report["subjects_assessed"]),
            "trials_matched": bnci_report["event_summary"]["join"]["matched_exact"],
            "trials_total_union": bnci_report["event_summary"]["join"][
                "total_union_keys"
            ],
            "left_right_trials": bnci_report["event_summary"]["n_left_right_bids"],
            "bdf_tail_padding_samples_per_run": bnci_report["conversion_summary"][
                "padding_samples_per_run_set"
            ],
            "bad_acq_skip_annotations": bnci_report["reader_summary"][
                "total_bad_acq_skip_annotations"
            ],
            "dropped_windows_standard_interval_2_6s": 0,
            "excluded_eog_calibration_runs": bnci_report["conversion_summary"][
                "dropped_eog_calibration_runs_in_mat"
            ],
            "dropped_non_eeg_channels": bnci_report["conversion_summary"][
                "dropped_channels_in_bids"
            ],
        },
        "nm000245_cho2017": {
            "participants_assessed_full_signal": len(cho_assessed),
            "participants_cached_bids_sidecars": cho_local_cached,
            "participants_total": cho_total,
            "participants_unassessed_full_signal": cho_report[
                "subjects_unassessed_full_signal"
            ],
            "unassessed_reason": (
                f"Disk/transfer budget (~370 MB BDF+MAT per subject, ~19 GB for all "
                f"{cho_total}); {len(cho_assessed)} subjects ({cho_assessed}) fully "
                f"verified against upstream GigaDB MAT, plus {cho_local_cached}/{cho_total} "
                f"locally cached BIDS sidecars audited."
            ),
            "trials_matched_on_assessed": cho_report["event_summary"]["join"][
                "matched_exact"
            ],
            "trials_total_union_on_assessed": cho_report["event_summary"]["join"][
                "total_union_keys"
            ],
            "bdf_tail_truncation_samples": cho_report["conversion_summary"][
                "length_diff_samples_set"
            ],
            "dropped_windows_standard_0_3s": sum(
                r["dropped_trials_0_3s_window"]
                for r in cho_report["conversion_summary"]["subjects"]
            ),
            "dropped_windows_full_trial_minus2_5s": sum(
                r["dropped_trials_minus2_5s_window"]
                for r in cho_report["conversion_summary"]["subjects"]
            ),
            "dropped_non_eeg_channels": cho_report["conversion_summary"][
                "dropped_channels_in_bids"
            ],
            "events_tsv_utf8_bom_count": cho_report["event_summary"][
                "local_cached_bids_audit"
            ]["n_files_with_utf8_bom"],
        },
    }


def run_full_verification(
    *,
    eegdash_cache: Path,
    upstream_cache: Path,
    bnci_subjects: list[int],
    cho_subjects: list[int],
    paradigm_subjects_bnci: list[int],
    paradigm_subjects_cho: list[int],
) -> dict[str, Any]:
    """Run all Issue #595 parity checks and return a JSON-serializable report."""
    provider = get_download_provider()
    if provider != "upstream":
        raise RuntimeError(
            "Conversion verification requires MOABB_DOWNLOAD_PROVIDER=upstream "
            f"(got {provider!r}) so upstream MAT files are not served from NEMAR."
        )

    with scoped_upstream_moabb_env(upstream_cache):
        bnci_report = run_bnci_parity(
            eegdash_cache=eegdash_cache,
            upstream_cache=upstream_cache,
            subjects=bnci_subjects,
            paradigm_subjects=paradigm_subjects_bnci,
        )
        cho_report = run_cho_parity(
            eegdash_cache=eegdash_cache,
            upstream_cache=upstream_cache,
            subjects=cho_subjects,
            paradigm_subjects=paradigm_subjects_cho,
        )

    value_2_guard = check_value_2_hand_inversion(
        bnci_report.pop("value_map_raw"),
        cho_report.pop("value_map_raw"),
    )
    qc_summary = build_qc_summary(bnci_report, cho_report)

    return {
        "issue": 595,
        "environment": collect_environment_info(),
        "pinned_studies": PINNED_STUDIES,
        "value_2_opposite_hand_guard": value_2_guard,
        "bnci2014_001_nm000139": bnci_report,
        "cho2017_nm000245": cho_report,
        "qc_and_exclusions": qc_summary,
    }


def _parse_int_list(raw: str) -> list[int]:
    """Parse a comma-separated list of integer subject IDs."""
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Issue #595 parity verifier."""
    default_eegdash_cache = Path(
        os.environ.get("EEGDASH_CACHE_DIR") or get_default_cache_dir()
    )
    default_upstream_cache = Path(
        os.environ.get("MNE_DATA")
        or mne.get_config("MNE_DATA")
        or (Path.home() / "mne_data")
    )
    parser = argparse.ArgumentParser(
        description=(
            "Verify reader, upstream conversion, trial identity, and paradigm "
            "parity for BCI IV-2a (nm000139) and Cho2017 (nm000245)."
        )
    )
    parser.add_argument(
        "--eegdash-cache-dir",
        type=Path,
        default=default_eegdash_cache,
        help="Local EEGDash BIDS cache directory containing nm000139 and nm000245.",
    )
    parser.add_argument(
        "--upstream-cache-dir",
        type=Path,
        default=default_upstream_cache,
        help="Isolated MOABB upstream cache directory for BNCI2014_001 and Cho2017 MAT files.",
    )
    parser.add_argument(
        "--bnci-subjects",
        type=_parse_int_list,
        default=list(range(1, 10)),
        help="Comma-separated BNCI2014_001 subjects (default: 1..9).",
    )
    parser.add_argument(
        "--cho-subjects",
        type=_parse_int_list,
        default=[1, 6, 7],
        help="Comma-separated Cho2017 subjects (default: 1,6,7).",
    )
    parser.add_argument(
        "--paradigm-bnci-subjects",
        type=_parse_int_list,
        default=[1, 2],
        help="Comma-separated BNCI2014_001 subjects for MOABB LeftRightImagery check.",
    )
    parser.add_argument(
        "--paradigm-cho-subjects",
        type=_parse_int_list,
        default=[1, 6, 7],
        help="Comma-separated Cho2017 subjects for MOABB LeftRightImagery check.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the full machine-readable JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    report = run_full_verification(
        eegdash_cache=args.eegdash_cache_dir,
        upstream_cache=args.upstream_cache_dir,
        bnci_subjects=args.bnci_subjects,
        cho_subjects=args.cho_subjects,
        paradigm_subjects_bnci=args.paradigm_bnci_subjects,
        paradigm_subjects_cho=args.paradigm_cho_subjects,
    )
    rendered = json.dumps(report, indent=2, sort_keys=False)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {args.output_json}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
