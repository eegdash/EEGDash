#!/usr/bin/env python3
"""Reproduce ICLR 2026 ST-EEGFormer Figure G.2a within-subject EEGPT results.

Reference paper
---------------
Yang, L., Sun, Q., Li, A., & Van Hulle, M. M. (2026).
*Are EEG Foundation Models Worth It? Comparative Evaluation with Traditional
Decoders in Diverse BCI Tasks*. ICLR 2026 (OpenReview ID ``5Xwm8e6vbh``).

Reference repository
--------------------
``LiuyinYang1101/STEEGFormer`` at commit
``542ee17918c3c2c36ba1d4ea02bedff5eb149370`` (MIT license):
- ``data_preprocessing/yamls/bci_iv2a.yaml`` (lines 8-26)
- ``easy_start/bci_iv2a_dataset_tutorial.ipynb``
- ``benchmark/neural_networks/models/EEGPT.py`` (lines 953-974, ``LitEEGPTModel``)
- ``benchmark/neural_networks/util/utils.py`` (``linear_prob`` optimizer spec)

This script compares two input routes on BCI Competition IV-2a (9 subjects,
4 motor-imagery classes, 288 train trials in T / ``0train`` and 288 test trials
in E / ``1test`` per subject, 5,184 trials total):
1. Authors' upstream BNCI route via MOABB ``BNCI2014_001``.
2. EEGDash BIDS route via ``EEGDashDataset(dataset="nm000139")``.

Both routes share identical filtering, resampling, epoching, scaling, seeding,
pretrained EEGPT checkpoint (verified by SHA-256), and frozen-encoder probing
architecture (learned 22->22 channel projection + frozen EEGPT encoder +
two-layer max-norm constrained probe head).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mne
import moabb.datasets.bnci.base as bnci_base
import numpy as np
import safetensors.torch as safetensors_torch
import torch
from huggingface_hub import hf_hub_download
from moabb.datasets import BNCI2014_001
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from braindecode.models import EEGPT
from braindecode.modules import Conv1dWithConstraint
from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

STEEGFORMER_REPO = "LiuyinYang1101/STEEGFormer"
STEEGFORMER_COMMIT = "542ee17918c3c2c36ba1d4ea02bedff5eb149370"

HF_CHECKPOINT_REPO = "eeg-telecom-paris/eegpt-large-official"
HF_CHECKPOINT_REVISION = "11e0075c388e282a2762496f7f3775652c9e3db9"
HF_CHECKPOINT_FILENAME = "weights.safetensors"
HF_CHECKPOINT_URL = (
    f"https://huggingface.co/{HF_CHECKPOINT_REPO}/resolve/"
    f"{HF_CHECKPOINT_REVISION}/{HF_CHECKPOINT_FILENAME}"
)
HF_CHECKPOINT_SHA256 = (
    "c45c31cb42f68f8b9c630a7739a8084ae5dd6a6608a0d732a5165f180c755a96"
)

BCI_IV2A_CHANNELS: tuple[str, ...] = (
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

CLASS_TO_INDEX: dict[str, int] = {
    "left_hand": 0,
    "right_hand": 1,
    "feet": 2,
    "tongue": 3,
}

MOABB_EVENT_CODE_TO_CLASS: dict[int, str] = {
    1: "left_hand",
    2: "right_hand",
    3: "feet",
    4: "tongue",
}

ALL_SUBJECTS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)


@dataclass(frozen=True)
class STEEGFormerConfig:
    """Configuration mirroring STEEGFormer's BCI-IV-2a EEGPT benchmark recipe.

    Notes
    -----
    - Filtering and epoching match ``data_preprocessing/yamls/bci_iv2a.yaml``:
      notch at ``[50, 100]`` Hz, zero-phase FIR bandpass ``0.1-75.0`` Hz,
      resample to ``256`` Hz, and slice ``[2.0, 6.0)`` s after trial start
      (``1024`` samples at ``256`` Hz).
    - Scaling matches ``EEGPTDataTransformerWithChannelSelection`` with
      ``eegpt_divisor=1000`` on microvolt inputs (equivalently ``Volts * 1e3``
      to millivolts).
    - Optimization matches ``easy_start/bci_iv2a_dataset_tutorial.ipynb`` and
      ``benchmark/neural_networks/wandb_engine_finetune_eeg.py`` with
      ``optimizer_spec="linear_prob"``.

    """

    channels: tuple[str, ...] = BCI_IV2A_CHANNELS
    l_freq: float = 0.1
    h_freq: float = 75.0
    notch_freqs: tuple[float, ...] = (50.0, 100.0)
    resample_sfreq: int = 256
    tmin_s: float = 2.0
    tmax_s: float = 6.0
    eegpt_divisor_uv_to_mv: float = 1000.0
    n_classes: int = 4
    patch_size: int = 64
    patch_stride: int = 64
    embed_dim: int = 512
    embed_num: int = 4
    depth: int = 8
    num_heads: int = 8
    mlp_ratio: float = 4.0
    epochs: int = 100
    warmup_epochs: int = 10
    batch_size: int = 16
    eval_batch_size: int = 32
    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 0.05
    mixup_alpha: float = 0.2
    mixup_prob: float = 0.9
    label_smoothing: float = 0.1
    seed: int = 0

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def window_seconds(self) -> float:
        return self.tmax_s - self.tmin_s

    @property
    def n_times(self) -> int:
        return int(round(self.window_seconds * self.resample_sfreq))

    @property
    def n_patches(self) -> int:
        if self.n_times % self.patch_size != 0:
            raise ValueError(
                f"n_times={self.n_times} must be divisible by patch_size={self.patch_size}"
            )
        return self.n_times // self.patch_size

    @property
    def volts_to_eegpt_scale(self) -> float:
        """Scale factor converting SI Volts (MNE convention) to EEGPT mV units."""
        return 1e6 / self.eegpt_divisor_uv_to_mv


class MoabbStandard1005MontageShim:
    """Context manager mapping ``standard_1005`` to ``fsaverage_1005`` for MOABB.

    MNE 1.14-dev renamed ``standard_1005`` to ``fsaverage_1005`` while MOABB's
    ``BNCI2014_001`` still requests ``make_standard_montage("standard_1005")``
    via both ``mne.channels`` and its imported symbol in
    ``moabb.datasets.bnci.base``. This shim patches both symbols strictly
    within the ``with`` block and always restores the originals in ``__exit__``.
    """

    def __init__(self) -> None:
        self._orig_mne_make: Any = None
        self._orig_bnci_make: Any = None
        self._bnci_base: Any = None

    def _patched_make_standard_montage(self, kind: str, *args: Any, **kwargs: Any):
        resolved = "fsaverage_1005" if kind == "standard_1005" else kind
        return self._orig_mne_make(resolved, *args, **kwargs)

    def __enter__(self) -> MoabbStandard1005MontageShim:
        self._bnci_base = bnci_base
        self._orig_mne_make = mne.channels.make_standard_montage
        self._orig_bnci_make = bnci_base.make_standard_montage
        mne.channels.make_standard_montage = self._patched_make_standard_montage
        bnci_base.make_standard_montage = self._patched_make_standard_montage
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._orig_mne_make is not None:
            mne.channels.make_standard_montage = self._orig_mne_make
        if self._bnci_base is not None and self._orig_bnci_make is not None:
            self._bnci_base.make_standard_montage = self._orig_bnci_make


def compute_file_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_eegpt_checkpoint(
    checkpoint_path: str | Path | None = None,
    hf_home: str | Path | None = None,
    local_files_only: bool = True,
) -> Path:
    """Locate the official EEGPT pretrained checkpoint on disk or via HF Hub.

    Parameters
    ----------
    checkpoint_path : str or Path, optional
        Explicit local file path (``.safetensors`` or ``.ckpt``).
    hf_home : str or Path, optional
        HuggingFace cache root (defaults to ``$HF_HOME``).
    local_files_only : bool, default=True
        If True, resolve strictly from local cache without network requests.

    Returns
    -------
    Path
        Resolved checkpoint file path.

    Raises
    ------
    FileNotFoundError
        If no checkpoint file can be located.

    """
    if checkpoint_path is not None:
        resolved = Path(checkpoint_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"EEGPT checkpoint not found: {resolved}")
        return resolved

    cache_root = Path(
        hf_home or os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    )
    direct_snapshot = (
        cache_root
        / "hub"
        / f"models--{HF_CHECKPOINT_REPO.replace('/', '--')}"
        / "snapshots"
        / HF_CHECKPOINT_REVISION
        / HF_CHECKPOINT_FILENAME
    )
    if direct_snapshot.is_file():
        return direct_snapshot

    downloaded = hf_hub_download(
        repo_id=HF_CHECKPOINT_REPO,
        filename=HF_CHECKPOINT_FILENAME,
        revision=HF_CHECKPOINT_REVISION,
        cache_dir=str(cache_root / "hub"),
        local_files_only=local_files_only,
    )
    return Path(downloaded)


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cosine_warmup_lr(
    epoch_frac: float,
    total_epochs: int,
    warmup_epochs: int,
    base_lr: float,
    min_lr: float,
) -> float:
    """Per-iteration linear warmup + half-cycle cosine LR schedule.

    Matches ``STEEGFormer/benchmark/neural_networks/util/lr_sched.py``.
    """
    if total_epochs <= 0:
        raise ValueError(f"total_epochs must be positive, got {total_epochs}")
    if warmup_epochs < 0 or warmup_epochs >= total_epochs:
        raise ValueError(
            f"warmup_epochs must satisfy 0 <= warmup_epochs < total_epochs, "
            f"got warmup_epochs={warmup_epochs}, total_epochs={total_epochs}"
        )
    if warmup_epochs > 0 and epoch_frac < warmup_epochs:
        return base_lr * epoch_frac / warmup_epochs
    progress = (epoch_frac - warmup_epochs) / (total_epochs - warmup_epochs)
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def smooth_one_hot(
    targets: torch.Tensor,
    num_classes: int,
    label_smoothing: float,
) -> torch.Tensor:
    """Convert integer class indices to label-smoothed target distributions."""
    off_value = label_smoothing / num_classes
    on_value = 1.0 - label_smoothing + off_value
    one_hot = nn.functional.one_hot(targets, num_classes).to(dtype=torch.float32)
    return one_hot * (on_value - off_value) + off_value


def apply_batch_mixup(
    x: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
    mixup_alpha: float,
    mixup_prob: float,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply batch-mode Mixup + label smoothing matching ``timm.data.Mixup``.

    Replicates ``Mixup(mixup_alpha=0.2, cutmix_alpha=0.0, prob=0.9,
    switch_prob=0.0, mode='batch', label_smoothing=0.1)`` from
    ``STEEGFormer/benchmark/neural_networks/util/utils.py::construct_mixup``
    without requiring ``timm`` as a dependency.
    """
    y1 = smooth_one_hot(
        targets, num_classes=num_classes, label_smoothing=label_smoothing
    )
    if len(x) % 2 != 0 or mixup_prob <= 0.0 or mixup_alpha <= 0.0:
        return x, y1
    if np.random.rand() >= mixup_prob:
        return x, y1
    lam = float(np.random.beta(mixup_alpha, mixup_alpha))
    x_mix = lam * x + (1.0 - lam) * x.flip(0)
    y_mix = lam * y1 + (1.0 - lam) * y1.flip(0)
    return x_mix, y_mix


def soft_target_cross_entropy(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy loss for soft targets (equivalent to ``timm``)."""
    log_probs = nn.functional.log_softmax(logits, dim=-1)
    return torch.sum(-soft_targets * log_probs, dim=-1).mean()


def preprocess_continuous_raw(
    raw: mne.io.BaseRaw,
    cfg: STEEGFormerConfig,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Apply STEEGFormer's BCI-IV-2a continuous filtering and resampling.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous recording in SI Volts containing at least ``cfg.channels``.
    cfg : STEEGFormerConfig
        Preprocessing hyperparameters.

    Returns
    -------
    data_mv : np.ndarray, shape (22, n_times_resampled), dtype float64
        Preprocessed EEG scaled to EEGPT millivolt units (``Volts * 1e3``).
    orig_sfreq : float
        Original recording sampling frequency before resampling (250.0 Hz).
    pre_resample_uv : np.ndarray, shape (22, n_times_orig), dtype float64
        Notch + bandpass filtered EEG in microvolts prior to FFT resampling.

    """
    missing = [ch for ch in cfg.channels if ch not in raw.ch_names]
    if missing:
        raise ValueError(f"Recording is missing required EEG channels: {missing}")

    work = raw.copy().pick(list(cfg.channels))
    work.load_data()
    orig_sfreq = float(work.info["sfreq"])

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        notch_widths = np.asarray(cfg.notch_freqs, dtype=np.float64) / 200.0
        work.notch_filter(
            freqs=list(cfg.notch_freqs),
            notch_widths=notch_widths,
            verbose=False,
        )
    work.filter(
        l_freq=cfg.l_freq,
        h_freq=cfg.h_freq,
        picks=list(cfg.channels),
        fir_design="firwin",
        verbose=False,
    )
    pre_resample_uv = work.get_data() * 1e6

    work.resample(cfg.resample_sfreq, npad="auto", verbose=False)
    data_mv = work.get_data() * cfg.volts_to_eegpt_scale
    return data_mv, orig_sfreq, pre_resample_uv


def extract_trial_windows_from_events(
    data_mv: np.ndarray,
    event_samples_orig: Sequence[int],
    event_labels: Sequence[str],
    orig_sfreq: float,
    cfg: STEEGFormerConfig,
    trial_id_prefix: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Slice ``[tmin_s, tmax_s)`` motor-imagery windows relative to trial start.

    Parameters
    ----------
    data_mv : np.ndarray, shape (n_channels, n_times_resampled)
        Resampled continuous EEG in mV units.
    event_samples_orig : sequence of int
        0-based trial-start sample indices at ``orig_sfreq`` (250 Hz).
        Both MOABB ``BNCI2014_001`` stim markers and EEGDash ``nm000139``
        BIDS ``events.tsv`` onsets mark trial start ($t=0$ s, fixation cross);
        the visual cue appears at ``tmin_s=2.0`` s and imagery ends at
        ``tmax_s=6.0`` s.
    event_labels : sequence of str
        Canonical class names (``left_hand``, ``right_hand``, ``feet``, ``tongue``).
    orig_sfreq : float
        Sampling frequency of ``event_samples_orig``.
    cfg : STEEGFormerConfig
        Window and resampling specification.
    trial_id_prefix : str
        Prefix used to construct deterministic paired trial IDs.

    Returns
    -------
    X : np.ndarray, shape (n_trials, n_channels, n_times), dtype float32
    y : np.ndarray, shape (n_trials,), dtype int64
    trial_ids : list of str

    Raises
    ------
    ValueError
        If any event label is unknown or any trial window falls out of bounds.

    """
    if len(event_samples_orig) != len(event_labels):
        raise ValueError(
            f"Length mismatch: {len(event_samples_orig)} event samples vs "
            f"{len(event_labels)} labels"
        )
    if data_mv.ndim != 2 or data_mv.shape[0] != cfg.n_channels:
        raise ValueError(
            f"Expected data_mv shape ({cfg.n_channels}, T), got {data_mv.shape}"
        )

    start_offset = int(round(cfg.tmin_s * cfg.resample_sfreq))
    end_offset = int(round(cfg.tmax_s * cfg.resample_sfreq))
    expected_len = cfg.n_times
    if end_offset - start_offset != expected_len:
        raise ValueError(
            f"Window offset mismatch: {end_offset - start_offset} != {expected_len}"
        )

    trials: list[np.ndarray] = []
    targets: list[int] = []
    trial_ids: list[str] = []
    n_total_samples = data_mv.shape[1]

    for trial_idx, (sample_orig, label_name) in enumerate(
        zip(event_samples_orig, event_labels)
    ):
        if label_name not in CLASS_TO_INDEX:
            raise ValueError(
                f"Unknown class label {label_name!r}; expected one of "
                f"{sorted(CLASS_TO_INDEX)}"
            )
        trial_start_resampled = int(
            np.rint(float(sample_orig) * cfg.resample_sfreq / orig_sfreq)
        )
        start = trial_start_resampled + start_offset
        end = trial_start_resampled + end_offset
        if start < 0 or end > n_total_samples:
            raise ValueError(
                f"Trial {trial_idx} window [{start}, {end}) exceeds signal "
                f"length {n_total_samples}"
            )
        segment = data_mv[:, start:end]
        if segment.shape != (cfg.n_channels, expected_len):
            raise ValueError(
                f"Unexpected trial shape {segment.shape}; expected "
                f"({cfg.n_channels}, {expected_len})"
            )
        trials.append(segment)
        targets.append(CLASS_TO_INDEX[label_name])
        trial_ids.append(f"{trial_id_prefix}_trial-{trial_idx:02d}")

    if not trials:
        raise ValueError(f"No trials extracted for {trial_id_prefix}")

    return (
        np.stack(trials, axis=0).astype(np.float32),
        np.asarray(targets, dtype=np.int64),
        trial_ids,
    )


def reconcile_bids_trial_events(
    raw: mne.io.BaseRaw,
) -> tuple[list[int], list[str]]:
    """Extract 0-based trial-start sample indices and class names from BIDS raw.

    In ``nm000139`` (NEMAR BIDS conversion of BCI Competition IV-2a), each
    annotation onset marks the 0-based **trial start** ($t=0$ s, matching
    MOABB's ``BNCI2014_001`` stim channel sample-for-sample) even though the
    BIDS ``duration`` column records ``4.0`` s (the motor-imagery duration).
    Reconciling against ``tmin=2.0, tmax=6.0`` relative to each event onset
    therefore aligns exactly with the cue-locked ``[2, 6)`` s motor-imagery
    window in STEEGFormer's ``bci_iv2a.yaml``.
    """
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    inv_event_id = {code: name for name, code in event_id.items()}

    samples: list[int] = []
    labels: list[str] = []
    for sample_idx, _, code in events:
        name = inv_event_id[int(code)]
        if name in CLASS_TO_INDEX:
            samples.append(int(sample_idx))
            labels.append(name)
    if not samples:
        raise ValueError(
            f"No BCI-IV-2a motor-imagery annotations found in {sorted(event_id)}"
        )
    return samples, labels


@dataclass
class SubjectSessionData:
    """Preprocessed trials for one subject across T (``0train``) and E (``1test``)."""

    subject: int
    route: str
    train_x: np.ndarray
    train_y: np.ndarray
    train_ids: list[str]
    test_x: np.ndarray
    test_y: np.ndarray
    test_ids: list[str]
    pre_resample_runs: dict[str, list[np.ndarray]]


def load_subject_moabb_bnci(
    subject: int,
    cfg: STEEGFormerConfig,
    keep_pre_resample: bool = False,
) -> SubjectSessionData:
    """Load and preprocess one subject via MOABB ``BNCI2014_001`` (upstream route)."""
    mne.set_log_level("ERROR")
    with MoabbStandard1005MontageShim():
        dataset = BNCI2014_001()
        subject_sessions = dataset.get_data(subjects=[subject])[subject]

    session_arrays: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    pre_resample_runs: dict[str, list[np.ndarray]] = {"0train": [], "1test": []}

    for session_name in ("0train", "1test"):
        runs = subject_sessions[session_name]
        xs, ys, ids = [], [], []
        for run_key in sorted(runs.keys(), key=int):
            raw = runs[run_key]
            events = mne.find_events(raw, shortest_event=0, verbose=False)
            event_samples = [int(row[0]) for row in events]
            event_labels = [MOABB_EVENT_CODE_TO_CLASS[int(row[2])] for row in events]
            data_mv, orig_sfreq, pre_uv = preprocess_continuous_raw(raw, cfg)
            if keep_pre_resample:
                pre_resample_runs[session_name].append(pre_uv)
            x_run, y_run, id_run = extract_trial_windows_from_events(
                data_mv=data_mv,
                event_samples_orig=event_samples,
                event_labels=event_labels,
                orig_sfreq=orig_sfreq,
                cfg=cfg,
                trial_id_prefix=f"sub-{subject}_ses-{session_name}_run-{int(run_key)}",
            )
            xs.append(x_run)
            ys.append(y_run)
            ids.extend(id_run)
        session_arrays[session_name] = (
            np.concatenate(xs, axis=0),
            np.concatenate(ys, axis=0),
            ids,
        )

    train_x, train_y, train_ids = session_arrays["0train"]
    test_x, test_y, test_ids = session_arrays["1test"]
    return SubjectSessionData(
        subject=subject,
        route="upstream_bnci",
        train_x=train_x,
        train_y=train_y,
        train_ids=train_ids,
        test_x=test_x,
        test_y=test_y,
        test_ids=test_ids,
        pre_resample_runs=pre_resample_runs,
    )


def load_subject_eegdash_nm000139(
    subject: int,
    cfg: STEEGFormerConfig,
    cache_dir: str | Path,
    download: bool = False,
    keep_pre_resample: bool = False,
) -> SubjectSessionData:
    """Load and preprocess one subject via EEGDash ``nm000139`` (BIDS route)."""
    mne.set_log_level("ERROR")
    ds = EEGDashDataset(
        cache_dir=str(cache_dir),
        dataset="nm000139",
        query={"subject": str(subject)},
        download=download,
    )

    session_arrays: dict[str, tuple[np.ndarray, np.ndarray, list[str]]] = {}
    pre_resample_runs: dict[str, list[np.ndarray]] = {"0train": [], "1test": []}

    for session_name in ("0train", "1test"):
        matching = sorted(
            (int(row["run"]), int(idx))
            for idx, row in ds.description.iterrows()
            if str(row["session"]) == session_name
        )
        if not matching:
            raise ValueError(
                f"No nm000139 recordings found for sub-{subject} ses-{session_name}"
            )
        xs, ys, ids = [], [], []
        for run_num, ds_idx in matching:
            raw = ds.datasets[ds_idx].raw
            event_samples, event_labels = reconcile_bids_trial_events(raw)
            data_mv, orig_sfreq, pre_uv = preprocess_continuous_raw(raw, cfg)
            if keep_pre_resample:
                pre_resample_runs[session_name].append(pre_uv)
            x_run, y_run, id_run = extract_trial_windows_from_events(
                data_mv=data_mv,
                event_samples_orig=event_samples,
                event_labels=event_labels,
                orig_sfreq=orig_sfreq,
                cfg=cfg,
                trial_id_prefix=f"sub-{subject}_ses-{session_name}_run-{run_num}",
            )
            xs.append(x_run)
            ys.append(y_run)
            ids.extend(id_run)
        session_arrays[session_name] = (
            np.concatenate(xs, axis=0),
            np.concatenate(ys, axis=0),
            ids,
        )

    train_x, train_y, train_ids = session_arrays["0train"]
    test_x, test_y, test_ids = session_arrays["1test"]
    return SubjectSessionData(
        subject=subject,
        route="eegdash_nm000139",
        train_x=train_x,
        train_y=train_y,
        train_ids=train_ids,
        test_x=test_x,
        test_y=test_y,
        test_ids=test_ids,
        pre_resample_runs=pre_resample_runs,
    )


class STEEGFormerEEGPT(nn.Module):
    """STEEGFormer's ``LitEEGPTModel`` wrapper built on ``braindecode.models.EEGPT``.

    Preserves the exact architecture from
    ``STEEGFormer/benchmark/neural_networks/models/EEGPT.py#L953-L974``:
    1. Learned ``1x1`` channel projection ``Conv1dWithConstraint(C, C, 1, max_norm=1.0)``.
    2. Frozen pretrained EEGPT ``target_encoder`` (8-layer ViT, ``patch_size=64``,
       ``patch_stride=64``, ``embed_dim=512``, ``embed_num=4``, exact 62-channel
       pretrained ``CHANNEL_DICT`` lookup for the 22 BCI-IV-2a channels).
    3. Two-layer max-norm constrained probe head (``Dropout(0.5) -> Linear(2048, 16,
       max_norm=1.0) -> Flatten -> Linear(256, 4, max_norm=0.25)``).

    Notes
    -----
    ``braindecode.models.EEGPT(..., chan_proj_type="conv1d_constraint")``
    hardcodes ``n_chans_target=19`` (``EEGPT_19_CHANNELS``). To preserve the
    authors' exact 22->22 channel projection while reusing Braindecode's
    bit-exact ``target_encoder`` and ``_LinearConstraintProbe`` head, we
    instantiate ``EEGPT`` with ``chan_proj_type="none"`` and place
    ``Conv1dWithConstraint(n_chans, n_chans, kernel_size=1, max_norm=1.0)``
    immediately before it.

    """

    def __init__(self, cfg: STEEGFormerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.chan_conv = Conv1dWithConstraint(
            cfg.n_channels,
            cfg.n_channels,
            kernel_size=1,
            max_norm=1.0,
        )
        self.eegpt = EEGPT(
            n_outputs=cfg.n_classes,
            n_chans=cfg.n_channels,
            n_times=cfg.n_times,
            chs_info=[{"ch_name": ch} for ch in cfg.channels],
            patch_size=cfg.patch_size,
            patch_stride=cfg.patch_stride,
            embed_num=cfg.embed_num,
            embed_dim=cfg.embed_dim,
            depth=cfg.depth,
            num_heads=cfg.num_heads,
            mlp_ratio=cfg.mlp_ratio,
            drop_prob=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            init_std=0.02,
            qkv_bias=True,
            layer_norm_eps=1e-6,
            chan_proj_type="none",
        )
        self.freeze_encoder()

    def freeze_encoder(self) -> None:
        """Freeze ``target_encoder`` and keep projection + classifier head trainable."""
        for param in self.eegpt.target_encoder.parameters():
            param.requires_grad = False
        self.eegpt.target_encoder.eval()

        for param in self.chan_conv.parameters():
            param.requires_grad = True
        for param in self.eegpt.final_layer.parameters():
            param.requires_grad = True

    def train(self, mode: bool = True) -> STEEGFormerEEGPT:
        """Keep ``target_encoder`` permanently in eval mode during training."""
        super().train(mode)
        self.eegpt.target_encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on ``(batch, n_channels, n_times)`` EEG tensor in mV."""
        x = self.chan_conv(x)
        self.eegpt.target_encoder.eval()
        return self.eegpt(x)


def extract_target_encoder_state_dict(
    checkpoint_path: Path,
    expected_sha256: str | None = None,
) -> tuple[dict[str, torch.Tensor], str]:
    """Load ``target_encoder.*`` weights from ``.safetensors`` or ``.ckpt`` file.

    Parameters
    ----------
    checkpoint_path : Path
        Path to pretrained EEGPT weights file.
    expected_sha256 : str, optional
        If provided, verify the file's SHA-256 matches before loading.

    Returns
    -------
    encoder_state : dict[str, torch.Tensor]
        State dict with ``target_encoder.`` prefix stripped.
    sha256_digest : str
        Verified SHA-256 digest of ``checkpoint_path``.

    """
    digest = compute_file_sha256(checkpoint_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(
            f"Checkpoint SHA-256 mismatch for {checkpoint_path}: "
            f"expected {expected_sha256}, got {digest}"
        )

    if checkpoint_path.suffix == ".safetensors":
        raw_sd = safetensors_torch.load_file(str(checkpoint_path), device="cpu")
    else:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw_sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    prefix = "target_encoder."
    encoder_state = {
        key[len(prefix) :]: tensor
        for key, tensor in raw_sd.items()
        if key.startswith(prefix)
    }
    if not encoder_state:
        raise ValueError(f"No '{prefix}*' keys found in checkpoint {checkpoint_path}")
    return encoder_state, digest


def verify_parameter_freezing(model: STEEGFormerEEGPT) -> dict[str, int]:
    """Assert freezing invariants and return frozen vs trainable parameter counts."""
    encoder_params = list(model.eegpt.target_encoder.parameters())
    proj_params = list(model.chan_conv.parameters())
    head_params = list(model.eegpt.final_layer.parameters())

    if not encoder_params or any(p.requires_grad for p in encoder_params):
        raise AssertionError("All EEGPT target_encoder parameters must be frozen.")
    if not proj_params or not all(p.requires_grad for p in proj_params):
        raise AssertionError("All chan_conv parameters must be trainable.")
    if not head_params or not all(p.requires_grad for p in head_params):
        raise AssertionError("All classifier head parameters must be trainable.")
    if model.eegpt.target_encoder.training:
        raise AssertionError("EEGPT target_encoder must remain in eval mode.")

    frozen_count = sum(p.numel() for p in encoder_params)
    proj_count = sum(p.numel() for p in proj_params)
    head_count = sum(p.numel() for p in head_params)
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable_count != proj_count + head_count:
        raise AssertionError(
            f"Unexpected trainable parameter count: {trainable_count} != "
            f"{proj_count + head_count}"
        )
    return {
        "total_params": frozen_count + trainable_count,
        "frozen_encoder_params": frozen_count,
        "trainable_proj_params": proj_count,
        "trainable_head_params": head_count,
        "trainable_total_params": trainable_count,
    }


def compute_tensor_parity(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    ref_ids: Sequence[str],
    alt_x: np.ndarray,
    alt_y: np.ndarray,
    alt_ids: Sequence[str],
) -> dict[str, Any]:
    """Verify paired trial IDs, labels, shapes, and numerical similarity."""
    if ref_x.shape != alt_x.shape:
        raise ValueError(f"Tensor shape mismatch: {ref_x.shape} vs {alt_x.shape}")
    if list(ref_ids) != list(alt_ids):
        raise ValueError("Paired trial IDs do not match between routes.")
    if not np.array_equal(ref_y, alt_y):
        raise ValueError("Paired labels do not match between routes.")

    diff = np.abs(ref_x.astype(np.float64) - alt_x.astype(np.float64))
    corr = float(
        np.corrcoef(ref_x.astype(np.float64).ravel(), alt_x.astype(np.float64).ravel())[
            0, 1
        ]
    )
    return {
        "shape": list(ref_x.shape),
        "n_trials": int(ref_x.shape[0]),
        "trial_ids_identical": True,
        "labels_identical": True,
        "max_abs_diff_mv": float(diff.max()),
        "mean_abs_diff_mv": float(diff.mean()),
        "pearson_corr": corr,
    }


def compute_pre_resample_parity(
    ref_runs: Sequence[np.ndarray],
    alt_runs: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Compare filtered continuous runs before FFT resampling (in microvolts)."""
    if len(ref_runs) != len(alt_runs) or not ref_runs:
        raise ValueError(
            f"Expected equal non-empty run lists, got {len(ref_runs)} vs {len(alt_runs)}"
        )
    max_diffs: list[float] = []
    corrs: list[float] = []
    len_deltas: list[int] = []
    for ref_arr, alt_arr in zip(ref_runs, alt_runs):
        n_common = min(ref_arr.shape[1], alt_arr.shape[1])
        len_deltas.append(int(alt_arr.shape[1] - ref_arr.shape[1]))
        diff = np.abs(ref_arr[:, :n_common] - alt_arr[:, :n_common])
        max_diffs.append(float(diff.max()))
        corrs.append(
            float(
                np.corrcoef(
                    ref_arr[:, :n_common].ravel(), alt_arr[:, :n_common].ravel()
                )[0, 1]
            )
        )
    return {
        "n_runs": len(ref_runs),
        "max_abs_diff_uv": float(max(max_diffs)),
        "min_pearson_corr": float(min(corrs)),
        "sample_len_deltas_alt_minus_ref": len_deltas,
    }


def train_and_evaluate_subject(
    subject_data: SubjectSessionData,
    encoder_state: dict[str, torch.Tensor] | None,
    cfg: STEEGFormerConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Train within-subject EEGPT linear probe on ``0train`` and evaluate on ``1test``."""
    t_start = time.perf_counter()
    set_deterministic_seed(cfg.seed)

    model = STEEGFormerEEGPT(cfg)
    if encoder_state is not None:
        model.eegpt.target_encoder.load_state_dict(encoder_state, strict=True)
    model.freeze_encoder()
    param_summary = verify_parameter_freezing(model)
    model = model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    eval_criterion = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    train_gen = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(subject_data.train_x),
            torch.from_numpy(subject_data.train_y),
        ),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=train_gen,
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(subject_data.test_x),
            torch.from_numpy(subject_data.test_y),
        ),
        batch_size=cfg.eval_batch_size,
        shuffle=False,
    )

    n_steps = len(train_loader)
    for epoch in range(cfg.epochs):
        model.train()
        for step, (xb, yb) in enumerate(train_loader):
            cur_lr = cosine_warmup_lr(
                epoch_frac=epoch + step / n_steps,
                total_epochs=cfg.epochs,
                warmup_epochs=cfg.warmup_epochs,
                base_lr=cfg.lr,
                min_lr=cfg.min_lr,
            )
            for group in optimizer.param_groups:
                group["lr"] = cur_lr

            xb = xb.to(device, non_blocking=use_amp)
            yb = yb.to(device, non_blocking=use_amp)
            xb_in, yb_soft = apply_batch_mixup(
                xb,
                yb,
                num_classes=cfg.n_classes,
                mixup_alpha=cfg.mixup_alpha,
                mixup_prob=cfg.mixup_prob,
                label_smoothing=cfg.label_smoothing,
            )

            optimizer.zero_grad(set_to_none=True)
            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(xb_in)
                    loss = soft_target_cross_entropy(logits, yb_soft)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(xb_in)
                loss = soft_target_cross_entropy(logits, yb_soft)
                loss.backward()
                optimizer.step()

    model.eval()
    pred_chunks: list[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=use_amp)
            yb = yb.to(device, non_blocking=use_amp)
            logits = model(xb)
            loss = eval_criterion(logits, yb)
            total_loss += float(loss.item()) * int(yb.shape[0])
            total_samples += int(yb.shape[0])
            pred_chunks.append(logits.argmax(dim=1).cpu().numpy())

    preds = np.concatenate(pred_chunks, axis=0).astype(np.int64)
    y_true = subject_data.test_y
    runtime_s = time.perf_counter() - t_start

    return {
        "subject": int(subject_data.subject),
        "route": subject_data.route,
        "n_train": int(subject_data.train_x.shape[0]),
        "n_test": int(subject_data.test_x.shape[0]),
        "balanced_acc": float(balanced_accuracy_score(y_true, preds)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "cohen_kappa": float(cohen_kappa_score(y_true, preds)),
        "test_loss": float(total_loss / total_samples),
        "runtime_s": float(runtime_s),
        "preds": preds.tolist(),
        "param_summary": param_summary,
    }


def aggregate_diagonal_results(
    paired_subject_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-subject paired diagonal metrics across subjects.

    Parameters
    ----------
    paired_subject_records : sequence of dict
        Each item must contain ``subject``, ``upstream_bnci`` result dict,
        ``eegdash_nm000139`` result dict, and ``prediction_agreement`` dict.

    Returns
    -------
    dict
        Summary statistics (mean and sample/population std across subjects)
        for both input routes, route deltas, and prediction agreement.

    """
    if not paired_subject_records:
        raise ValueError("paired_subject_records must be non-empty")

    summary: dict[str, Any] = {
        "n_subjects": len(paired_subject_records),
        "subjects": [int(rec["subject"]) for rec in paired_subject_records],
    }

    for route in ("upstream_bnci", "eegdash_nm000139"):
        baccs = np.array(
            [rec[route]["balanced_acc"] for rec in paired_subject_records],
            dtype=np.float64,
        )
        accs = np.array(
            [rec[route]["accuracy"] for rec in paired_subject_records],
            dtype=np.float64,
        )
        kappas = np.array(
            [rec[route]["cohen_kappa"] for rec in paired_subject_records],
            dtype=np.float64,
        )
        losses = np.array(
            [rec[route]["test_loss"] for rec in paired_subject_records],
            dtype=np.float64,
        )
        runtimes = np.array(
            [rec[route]["runtime_s"] for rec in paired_subject_records],
            dtype=np.float64,
        )
        summary[route] = {
            "balanced_acc_mean": float(baccs.mean()),
            "balanced_acc_std": float(baccs.std(ddof=0)),
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std(ddof=0)),
            "cohen_kappa_mean": float(kappas.mean()),
            "cohen_kappa_std": float(kappas.std(ddof=0)),
            "test_loss_mean": float(losses.mean()),
            "test_loss_std": float(losses.std(ddof=0)),
            "total_runtime_s": float(runtimes.sum()),
            "mean_runtime_s": float(runtimes.mean()),
        }

    bacc_deltas = np.array(
        [
            rec["eegdash_nm000139"]["balanced_acc"]
            - rec["upstream_bnci"]["balanced_acc"]
            for rec in paired_subject_records
        ],
        dtype=np.float64,
    )
    agree_rates = np.array(
        [
            rec["prediction_agreement"]["agreement_rate"]
            for rec in paired_subject_records
        ],
        dtype=np.float64,
    )
    agree_counts = [
        int(rec["prediction_agreement"]["n_identical"])
        for rec in paired_subject_records
    ]
    total_trials = sum(
        int(rec["prediction_agreement"]["n_trials"]) for rec in paired_subject_records
    )
    summary["comparison"] = {
        "balanced_acc_delta_mean": float(bacc_deltas.mean()),
        "balanced_acc_delta_std": float(bacc_deltas.std(ddof=0)),
        "max_abs_balanced_acc_delta": float(np.abs(bacc_deltas).max()),
        "prediction_agreement_mean": float(agree_rates.mean()),
        "prediction_agreement_std": float(agree_rates.std(ddof=0)),
        "total_identical_predictions": int(sum(agree_counts)),
        "total_test_trials": int(total_trials),
        "overall_prediction_agreement": float(sum(agree_counts) / total_trials),
    }
    return summary


def compare_predictions(
    ref_preds: Sequence[int],
    alt_preds: Sequence[int],
) -> dict[str, Any]:
    """Compute exact prediction agreement between two paired evaluation runs."""
    ref_arr = np.asarray(ref_preds, dtype=np.int64)
    alt_arr = np.asarray(alt_preds, dtype=np.int64)
    if ref_arr.shape != alt_arr.shape:
        raise ValueError(
            f"Prediction shape mismatch: {ref_arr.shape} vs {alt_arr.shape}"
        )
    n_identical = int(np.sum(ref_arr == alt_arr))
    n_trials = int(ref_arr.size)
    return {
        "n_identical": n_identical,
        "n_trials": n_trials,
        "agreement_rate": float(n_identical / n_trials) if n_trials else 0.0,
    }


def resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI ``--device`` choice into a ``torch.device``."""
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce ICLR 2026 ST-EEGFormer Figure G.2a within-subject "
            "EEGPT BCI-IV-2a diagonal evaluation on upstream BNCI and EEGDash nm000139."
        )
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=list(ALL_SUBJECTS),
        help="Subject IDs (1..9) to evaluate (default: all 9).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Training epochs per subject (default: 100).",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=10,
        help="Linear warmup epochs (default: 10).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training mini-batch size (default: 16).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Peak learning rate after warmup (default: 1e-3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed shared across both input routes (default: 0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=str(get_default_cache_dir()),
        help=(
            "EEGDash cache directory containing nm000139 "
            "(default: get_default_cache_dir())."
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow EEGDash to download nm000139 if absent from cache.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Explicit path to EEGPT checkpoint (.safetensors or .ckpt).",
    )
    parser.add_argument(
        "--allow-hf-download",
        action="store_true",
        help="Allow HuggingFace Hub download if weights are not cached locally.",
    )
    parser.add_argument(
        "--skip-sha256-check",
        action="store_true",
        help="Skip expected SHA-256 verification (for custom checkpoints).",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to write full JSON results.",
    )
    return parser


def _write_results_json(
    out_path: Path,
    ckpt_path: Path,
    ckpt_sha256: str,
    cfg: STEEGFormerConfig,
    device: torch.device,
    paired_records: list[dict[str, Any]],
) -> None:
    """Atomically write structured results JSON after each completed subject."""
    summary = aggregate_diagonal_results(paired_records)
    payload = {
        "reference": {
            "repo": STEEGFORMER_REPO,
            "commit": STEEGFORMER_COMMIT,
            "checkpoint_repo": HF_CHECKPOINT_REPO,
            "checkpoint_revision": HF_CHECKPOINT_REVISION,
            "checkpoint_filename": HF_CHECKPOINT_FILENAME,
            "checkpoint_url": HF_CHECKPOINT_URL,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_sha256": ckpt_sha256,
        },
        "config": asdict(cfg),
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "subjects": paired_records,
        "summary": summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)


def main(argv: Sequence[str] | None = None) -> int:
    """Run paired Subject-1 parity and diagonal evaluation across requested subjects."""
    args = build_arg_parser().parse_args(argv)
    cache_dir = Path(args.cache_dir) if args.cache_dir else get_default_cache_dir()

    cfg = STEEGFormerConfig(
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    device = resolve_device(args.device)
    ckpt_path = resolve_eegpt_checkpoint(
        checkpoint_path=args.checkpoint_path,
        local_files_only=not args.allow_hf_download,
    )
    expected_sha = None if args.skip_sha256_check else HF_CHECKPOINT_SHA256
    encoder_state, ckpt_sha256 = extract_target_encoder_state_dict(
        ckpt_path, expected_sha256=expected_sha
    )

    print(
        f"ST-EEGFormer ref: {STEEGFORMER_REPO}@{STEEGFORMER_COMMIT[:12]}",
        flush=True,
    )
    print(
        f"Checkpoint: {ckpt_path} (sha256={ckpt_sha256})",
        flush=True,
    )
    print(
        f"Device: {device} | Epochs: {cfg.epochs} | LR: {cfg.lr} | "
        f"Batch size: {cfg.batch_size} | Seed: {cfg.seed}",
        flush=True,
    )

    paired_records: list[dict[str, Any]] = []
    for sub in args.subjects:
        keep_pre = sub == 1
        moabb_data = load_subject_moabb_bnci(sub, cfg, keep_pre_resample=keep_pre)
        dash_data = load_subject_eegdash_nm000139(
            sub,
            cfg,
            cache_dir=cache_dir,
            download=args.download,
            keep_pre_resample=keep_pre,
        )

        train_parity = compute_tensor_parity(
            moabb_data.train_x,
            moabb_data.train_y,
            moabb_data.train_ids,
            dash_data.train_x,
            dash_data.train_y,
            dash_data.train_ids,
        )
        test_parity = compute_tensor_parity(
            moabb_data.test_x,
            moabb_data.test_y,
            moabb_data.test_ids,
            dash_data.test_x,
            dash_data.test_y,
            dash_data.test_ids,
        )

        pre_resample_parity: dict[str, Any] | None = None
        if keep_pre:
            pre_resample_parity = {
                "0train": compute_pre_resample_parity(
                    moabb_data.pre_resample_runs["0train"],
                    dash_data.pre_resample_runs["0train"],
                ),
                "1test": compute_pre_resample_parity(
                    moabb_data.pre_resample_runs["1test"],
                    dash_data.pre_resample_runs["1test"],
                ),
            }

        moabb_res = train_and_evaluate_subject(moabb_data, encoder_state, cfg, device)
        dash_res = train_and_evaluate_subject(dash_data, encoder_state, cfg, device)
        agreement = compare_predictions(moabb_res["preds"], dash_res["preds"])

        record: dict[str, Any] = {
            "subject": int(sub),
            "tensor_parity": {"0train": train_parity, "1test": test_parity},
            "upstream_bnci": {k: v for k, v in moabb_res.items() if k != "preds"},
            "eegdash_nm000139": {k: v for k, v in dash_res.items() if k != "preds"},
            "prediction_agreement": agreement,
        }
        if pre_resample_parity is not None:
            record["pre_resample_parity"] = pre_resample_parity
        paired_records.append(record)

        print(
            f"sub-{sub}: "
            f"BNCI bacc={moabb_res['balanced_acc']:.4f} acc={moabb_res['accuracy']:.4f} "
            f"loss={moabb_res['test_loss']:.4f} ({moabb_res['runtime_s']:.1f}s) | "
            f"EEGDash bacc={dash_res['balanced_acc']:.4f} acc={dash_res['accuracy']:.4f} "
            f"loss={dash_res['test_loss']:.4f} ({dash_res['runtime_s']:.1f}s) | "
            f"agree={agreement['n_identical']}/{agreement['n_trials']} "
            f"({agreement['agreement_rate']:.4f}) | "
            f"test_corr={test_parity['pearson_corr']:.6f}",
            flush=True,
        )
        if args.output_json:
            _write_results_json(
                Path(args.output_json),
                ckpt_path,
                ckpt_sha256,
                cfg,
                device,
                paired_records,
            )

    summary = aggregate_diagonal_results(paired_records)
    print("\n=== Diagonal Summary ===", flush=True)
    for route in ("upstream_bnci", "eegdash_nm000139"):
        rs = summary[route]
        print(
            f"  {route:17s}: "
            f"bacc={rs['balanced_acc_mean']:.4f} +/- {rs['balanced_acc_std']:.4f}, "
            f"acc={rs['accuracy_mean']:.4f} +/- {rs['accuracy_std']:.4f}, "
            f"loss={rs['test_loss_mean']:.4f} +/- {rs['test_loss_std']:.4f}, "
            f"time={rs['total_runtime_s']:.1f}s",
            flush=True,
        )
    cmp = summary["comparison"]
    print(
        f"  route delta (bacc): {cmp['balanced_acc_delta_mean']:+.4f} +/- "
        f"{cmp['balanced_acc_delta_std']:.4f} | "
        f"pred agreement: {cmp['total_identical_predictions']}/"
        f"{cmp['total_test_trials']} ({cmp['overall_prediction_agreement']:.4f})",
        flush=True,
    )
    if args.output_json:
        print(f"Wrote results JSON to {args.output_json}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
