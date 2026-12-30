#!/usr/bin/env python3
"""Reproduce the NeuroAtlas Figure 5b EEGPT linear probe on BCI IV-2a.

Compares upstream MOABB ``BNCI2014_001`` against EEGDash ``nm000139`` under the
exact ``bci_motor_imagery`` ``token_flattening`` protocol from
``kkontras/NeuroAtlas`` (commit ``0eacf81839e3d9edf9e744a8028f443cbd4f62a9``):

* Preprocessing: 22 EEG channels, V -> uV, 50/100 Hz notch filter, 4-40 Hz
  band-pass filter, common average reference, resample to 256 Hz, and
  confound-controlled trial window ``[1, 4)`` s post-cue (768 samples =
  12 EEGPT patches of 64 samples, 576 trials per subject across T and E).
* Frozen encoder: official EEGPT target encoder (``eegpt_mcae_58chs_4s_large4E``,
  distributed as bit-identical ``weights.safetensors`` in
  ``eeg-telecom-paris/eegpt-large-official``), scaled ``uV -> mV`` (``* 1e-3``),
  no second CAR, per-patch token flattening ``(N, 12, 2048) -> (N, 24576)``.
* Evaluation: 9-fold leave-one-subject-out (LOSO) with ``seed=42`` (7 train,
  1 validation, 1 test subject per fold); ``StandardScaler`` + unweighted L2
  ``LogisticRegression`` (``lbfgs``, ``max_iter=1000``, ``random_state=0``)
  with ``C`` tuned over ``{0.001, 0.01, 0.1, 1, 10, 100}`` by validation
  Cohen's kappa, plus a separate fixed ``C = 1.0`` check.
* Headline metric: raw balanced accuracy and Equation 4 chance-normalized
  balanced accuracy ``((BA - 1/K) / (1 - 1/K)) * 0.5 + 0.5`` (chance = 0.50).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NEUROATLAS_REPO = "kkontras/NeuroAtlas"
NEUROATLAS_COMMIT = "0eacf81839e3d9edf9e744a8028f443cbd4f62a9"
EEGPT_HF_REPO = "eeg-telecom-paris/eegpt-large-official"
EEGPT_HF_FILENAME = "weights.safetensors"
EEGPT_WEIGHTS_SHA256 = (
    "c45c31cb42f68f8b9c630a7739a8084ae5dd6a6608a0d732a5165f180c755a96"
)

BNCI2014_001_SUBJECTS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9)
BNCI2014_001_CHANNELS: tuple[str, ...] = (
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
TRIAL_MAPPING: dict[str, int] = {
    "feet": 0,
    "left_hand": 1,
    "right_hand": 2,
    "tongue": 3,
}
N_CLASSES = 4
EXPECTED_TRIALS_PER_SUBJECT = 576
NATIVE_SFREQ = 250.0
TARGET_SFREQ = 256.0
NOTCH_BASE_HZ = 50.0
CONFOUND_FMIN_HZ = 4.0
CONFOUND_FMAX_HZ = 40.0
CONFOUND_TMIN_POST_CUE_S = 1.0
TRIAL_DURATION_POST_CUE_S = 4.0
BNCI_CUE_OFFSET_S = 2.0
EXPECTED_SAMPLES_POST_CUE = int(
    round((TRIAL_DURATION_POST_CUE_S - CONFOUND_TMIN_POST_CUE_S) * TARGET_SFREQ)
)

EEGPT_NATIVE_TILE_LEN = 1024
EEGPT_PATCH_SIZE = 64
EEGPT_BCI_SCALE = 1e-3

DEFAULT_C_GRID: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
FIXED_C_VALUE = 1.0
LOSO_SEED = 42
LOSO_VAL_RATIO = 0.1
PROBE_SEED = 0
PROBE_MAX_ITER = 1000

EEGPT_CHANNEL_LIST: tuple[str, ...] = (
    "FP1",
    "FPZ",
    "FP2",
    "AF7",
    "AF3",
    "AF4",
    "AF8",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO5",
    "PO3",
    "POZ",
    "PO4",
    "PO6",
    "PO8",
    "O1",
    "OZ",
    "O2",
)
EEGPT_CHANNEL_DICT: dict[str, int] = {
    name: idx for idx, name in enumerate(EEGPT_CHANNEL_LIST)
}

_MNE_LEGACY_MONTAGE_ALIASES: dict[str, str] = {
    "standard_1005": "fsaverage_1005",
    "standard_1010": "fsaverage_1010",
    "standard_1020": "fsaverage_1020",
}


@dataclass(frozen=True)
class LosoFold:
    """Subject assignment for one leave-one-subject-out fold."""

    fold: int
    train_subjects: tuple[int, ...]
    val_subjects: tuple[int, ...]
    test_subjects: tuple[int, ...]


@dataclass(frozen=True)
class FoldProbeMetrics:
    """Evaluation summary for one LOSO fold and one probe configuration."""

    fold: int
    train_subjects: tuple[int, ...]
    val_subjects: tuple[int, ...]
    test_subjects: tuple[int, ...]
    n_train_trials: int
    n_val_trials: int
    n_test_trials: int
    selected_c: float
    val_cohen_kappa: float
    val_balanced_accuracy: float
    test_balanced_accuracy: float
    test_chance_norm_bacc: float
    test_cohen_kappa: float
    test_macro_f1: float
    test_accuracy: float
    converged: bool
    elapsed_s: float


@dataclass(frozen=True)
class PairedPredictionDiff:
    """Trial-level prediction and metric agreement between two data pipelines."""

    fold: int
    test_subject: int
    n_trials: int
    n_agree: int
    n_differ: int
    agreement_rate: float
    both_correct: int
    a_only_correct: int
    b_only_correct: int
    both_wrong: int
    inter_predictor_kappa: float
    max_proba_abs_diff: float | None
    mean_proba_abs_diff: float | None
    delta_bacc_b_minus_a: float
    delta_norm_bacc_b_minus_a: float
    selected_c_a: float
    selected_c_b: float


def chance_normalized_balanced_accuracy(
    balanced_accuracy: float,
    n_classes: int = N_CLASSES,
) -> float:
    """Compute NeuroAtlas Appendix C.4 Equation 4 chance-normalized accuracy.

    Maps chance balanced accuracy ``1 / K`` to ``0.5`` and perfect accuracy
    ``1.0`` to ``1.0`` via:
    ``((BA - 1/K) / (1 - 1/K)) * 0.5 + 0.5``.

    Parameters
    ----------
    balanced_accuracy : float
        Raw balanced accuracy in ``[0, 1]``.
    n_classes : int, default=4
        Number of classes ``K`` (must be >= 2).

    Returns
    -------
    float
        Chance-normalized balanced accuracy where ``0.5`` is chance.

    """
    if n_classes < 2:
        raise ValueError(f"n_classes must be >= 2, got {n_classes}")
    chance = 1.0 / float(n_classes)
    return ((float(balanced_accuracy) - chance) / (1.0 - chance)) * 0.5 + 0.5


def build_loso_folds(
    subjects: Sequence[int] = BNCI2014_001_SUBJECTS,
    val_ratio: float = LOSO_VAL_RATIO,
    random_state: int = LOSO_SEED,
) -> list[LosoFold]:
    """Build exact NeuroAtlas LOSO splits matching ``dataio/bci.py:loso_split``.

    Subjects are sorted in ascending integer order. Fold ``k`` holds out
    ``ordered[k]`` as the test subject and splits the remaining ``N - 1``
    indices into train and validation using
    ``sklearn.model_selection.train_test_split(rest, test_size=val_ratio,
    random_state=random_state)``.

    Parameters
    ----------
    subjects : Sequence[int]
        Subject identifiers (must contain at least 3 distinct subjects).
    val_ratio : float, default=0.1
        Fraction of non-test subjects assigned to validation.
    random_state : int, default=42
        Random seed passed to ``train_test_split``.

    Returns
    -------
    list of LosoFold
        One ``LosoFold`` per subject in ascending order.

    """
    ordered = sorted(int(s) for s in subjects)
    if len(ordered) != len(set(ordered)):
        raise ValueError("subjects must be unique")
    if len(ordered) < 3:
        raise ValueError(
            f"LOSO with train/val/test needs >= 3 subjects, got {len(ordered)}"
        )

    folds: list[LosoFold] = []
    n_subjects = len(ordered)
    for k in range(n_subjects):
        rest = [i for i in range(n_subjects) if i != k]
        train_idx, val_idx = train_test_split(
            rest, test_size=val_ratio, random_state=random_state
        )
        folds.append(
            LosoFold(
                fold=k,
                train_subjects=tuple(ordered[i] for i in train_idx),
                val_subjects=tuple(ordered[i] for i in val_idx),
                test_subjects=(ordered[k],),
            )
        )
    return folds


def fit_and_eval_linear_probe(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    fold_spec: LosoFold,
    *,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    seed: int = PROBE_SEED,
    max_iter: int = PROBE_MAX_ITER,
    n_classes: int = N_CLASSES,
) -> tuple[FoldProbeMetrics, np.ndarray, np.ndarray]:
    """Fit NeuroAtlas's ``StandardScaler + LogisticRegression`` linear probe.

    Selects ``C`` from ``c_values`` by strictly maximizing validation Cohen's
    kappa (``score > best_val_kappa``), matching ``probes/probe.py``.

    Parameters
    ----------
    train_x, val_x, test_x : np.ndarray
        Feature matrices of shape ``(N, D)``.
    train_y, val_y, test_y : np.ndarray
        Integer class labels of shape ``(N,)``.
    fold_spec : LosoFold
        Subject assignment metadata for this fold.
    c_values : Sequence[float]
        Candidate inverse L2 regularization strengths ``C``.
    seed : int, default=0
        Random state passed to ``LogisticRegression``.
    max_iter : int, default=1000
        Maximum L-BFGS iterations.
    n_classes : int, default=4
        Class count ``K`` for Equation 4 chance normalization.

    Returns
    -------
    metrics : FoldProbeMetrics
        Fold summary metrics and timing.
    test_pred : np.ndarray
        Predicted integer class labels on ``test_x``.
    test_proba : np.ndarray
        Predicted class probabilities of shape ``(N_test, K)``.

    """
    if not c_values:
        raise ValueError("c_values must be non-empty")

    t0 = time.perf_counter()
    scaler = StandardScaler()
    train_x_s = scaler.fit_transform(train_x)
    val_x_s = scaler.transform(val_x)
    test_x_s = scaler.transform(test_x)

    best_clf: LogisticRegression | None = None
    best_c = float(c_values[0])
    best_val_kappa = -np.inf
    best_val_bacc = float("nan")
    best_converged = True

    for c_val in c_values:
        clf = LogisticRegression(
            C=float(c_val),
            max_iter=int(max_iter),
            random_state=int(seed),
            solver="lbfgs",
            class_weight=None,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            clf.fit(train_x_s, train_y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        val_pred = clf.predict(val_x_s)
        val_kappa = float(cohen_kappa_score(val_y, val_pred))
        if val_kappa > best_val_kappa:
            best_val_kappa = val_kappa
            best_val_bacc = float(balanced_accuracy_score(val_y, val_pred))
            best_clf = clf
            best_c = float(c_val)
            best_converged = converged

    assert best_clf is not None
    test_pred = np.asarray(best_clf.predict(test_x_s), dtype=np.int64)
    test_proba = np.asarray(best_clf.predict_proba(test_x_s), dtype=np.float64)
    test_bacc = float(balanced_accuracy_score(test_y, test_pred))
    elapsed_s = time.perf_counter() - t0

    metrics = FoldProbeMetrics(
        fold=fold_spec.fold,
        train_subjects=fold_spec.train_subjects,
        val_subjects=fold_spec.val_subjects,
        test_subjects=fold_spec.test_subjects,
        n_train_trials=int(len(train_y)),
        n_val_trials=int(len(val_y)),
        n_test_trials=int(len(test_y)),
        selected_c=best_c,
        val_cohen_kappa=best_val_kappa,
        val_balanced_accuracy=best_val_bacc,
        test_balanced_accuracy=test_bacc,
        test_chance_norm_bacc=chance_normalized_balanced_accuracy(
            test_bacc, n_classes=n_classes
        ),
        test_cohen_kappa=float(cohen_kappa_score(test_y, test_pred)),
        test_macro_f1=float(f1_score(test_y, test_pred, average="macro")),
        test_accuracy=float(accuracy_score(test_y, test_pred)),
        converged=best_converged,
        elapsed_s=elapsed_s,
    )
    return metrics, test_pred, test_proba


def compare_paired_predictions(
    fold: int,
    test_subject: int,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    selected_c_a: float,
    selected_c_b: float,
    proba_a: np.ndarray | None = None,
    proba_b: np.ndarray | None = None,
    n_classes: int = N_CLASSES,
) -> PairedPredictionDiff:
    """Compare trial-by-trial test predictions from two paired pipelines."""
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)
    if not (y_true.shape == pred_a.shape == pred_b.shape):
        raise ValueError(
            f"Prediction shapes must match: y={y_true.shape}, "
            f"a={pred_a.shape}, b={pred_b.shape}"
        )

    n_trials = int(y_true.size)
    agree = pred_a == pred_b
    n_agree = int(agree.sum())
    n_differ = n_trials - n_agree

    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    both_correct = int((a_ok & b_ok).sum())
    a_only_correct = int((a_ok & ~b_ok).sum())
    b_only_correct = int((~a_ok & b_ok).sum())
    both_wrong = int((~a_ok & ~b_ok).sum())

    bacc_a = float(balanced_accuracy_score(y_true, pred_a))
    bacc_b = float(balanced_accuracy_score(y_true, pred_b))
    norm_a = chance_normalized_balanced_accuracy(bacc_a, n_classes=n_classes)
    norm_b = chance_normalized_balanced_accuracy(bacc_b, n_classes=n_classes)

    max_prob_diff: float | None = None
    mean_prob_diff: float | None = None
    if proba_a is not None and proba_b is not None:
        diff = np.abs(np.asarray(proba_a) - np.asarray(proba_b))
        max_prob_diff = float(diff.max())
        mean_prob_diff = float(diff.mean())

    return PairedPredictionDiff(
        fold=fold,
        test_subject=test_subject,
        n_trials=n_trials,
        n_agree=n_agree,
        n_differ=n_differ,
        agreement_rate=float(n_agree / n_trials) if n_trials else float("nan"),
        both_correct=both_correct,
        a_only_correct=a_only_correct,
        b_only_correct=b_only_correct,
        both_wrong=both_wrong,
        inter_predictor_kappa=float(cohen_kappa_score(pred_a, pred_b)),
        max_proba_abs_diff=max_prob_diff,
        mean_proba_abs_diff=mean_prob_diff,
        delta_bacc_b_minus_a=bacc_b - bacc_a,
        delta_norm_bacc_b_minus_a=norm_b - norm_a,
        selected_c_a=float(selected_c_a),
        selected_c_b=float(selected_c_b),
    )


def summarize_loso_folds(
    fold_metrics: Sequence[FoldProbeMetrics],
) -> dict[str, Any]:
    """Aggregate per-fold LOSO metrics using population SD (``ddof=0``)."""
    baccs = np.array([m.test_balanced_accuracy for m in fold_metrics], dtype=float)
    norms = np.array([m.test_chance_norm_bacc for m in fold_metrics], dtype=float)
    kappas = np.array([m.test_cohen_kappa for m in fold_metrics], dtype=float)
    f1s = np.array([m.test_macro_f1 for m in fold_metrics], dtype=float)
    times = np.array([m.elapsed_s for m in fold_metrics], dtype=float)
    return {
        "n_folds": len(fold_metrics),
        "total_test_trials": int(sum(m.n_test_trials for m in fold_metrics)),
        "mean_balanced_accuracy": float(baccs.mean()),
        "sd_balanced_accuracy": float(baccs.std(ddof=0)),
        "mean_chance_norm_bacc": float(norms.mean()),
        "sd_chance_norm_bacc": float(norms.std(ddof=0)),
        "mean_cohen_kappa": float(kappas.mean()),
        "sd_cohen_kappa": float(kappas.std(ddof=0)),
        "mean_macro_f1": float(f1s.mean()),
        "sd_macro_f1": float(f1s.std(ddof=0)),
        "n_converged": int(sum(1 for m in fold_metrics if m.converged)),
        "total_probe_elapsed_s": float(times.sum()),
        "mean_probe_elapsed_s": float(times.mean()),
    }


def fit_fold_tuned_and_fixed(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    fold_spec: LosoFold,
    *,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    fixed_c: float = FIXED_C_VALUE,
    seed: int = PROBE_SEED,
    max_iter: int = PROBE_MAX_ITER,
    n_classes: int = N_CLASSES,
) -> tuple[
    tuple[FoldProbeMetrics, np.ndarray, np.ndarray],
    tuple[FoldProbeMetrics, np.ndarray, np.ndarray],
]:
    """Fit the C-grid once per fold and return both val-kappa tuned and fixed-C outcomes."""
    t_scale_start = time.perf_counter()
    scaler = StandardScaler()
    train_x_s = scaler.fit_transform(train_x)
    val_x_s = scaler.transform(val_x)
    test_x_s = scaler.transform(test_x)
    scale_s = time.perf_counter() - t_scale_start

    all_cs = list(c_values)
    if all(abs(float(c) - float(fixed_c)) > 1e-12 for c in all_cs):
        all_cs.append(float(fixed_c))

    best_clf: LogisticRegression | None = None
    best_c = float(c_values[0])
    best_val_kappa = -np.inf
    best_val_bacc = float("nan")
    best_converged = True
    tuned_fit_s = scale_s

    fixed_clf: LogisticRegression | None = None
    fixed_val_kappa = float("nan")
    fixed_val_bacc = float("nan")
    fixed_converged = True
    fixed_fit_s = scale_s

    c_grid_set = {float(c) for c in c_values}
    for c_val in all_cs:
        c_f = float(c_val)
        t_c = time.perf_counter()
        clf = LogisticRegression(
            C=c_f,
            max_iter=int(max_iter),
            random_state=int(seed),
            solver="lbfgs",
            class_weight=None,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            warnings.filterwarnings("ignore", category=FutureWarning)
            clf.fit(train_x_s, train_y)
        c_elapsed = time.perf_counter() - t_c
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        val_pred = clf.predict(val_x_s)
        val_kappa = float(cohen_kappa_score(val_y, val_pred))
        val_bacc = float(balanced_accuracy_score(val_y, val_pred))

        if c_f in c_grid_set:
            tuned_fit_s += c_elapsed
            if val_kappa > best_val_kappa:
                best_val_kappa = val_kappa
                best_val_bacc = val_bacc
                best_clf = clf
                best_c = c_f
                best_converged = converged

        if abs(c_f - float(fixed_c)) <= 1e-12:
            fixed_clf = clf
            fixed_val_kappa = val_kappa
            fixed_val_bacc = val_bacc
            fixed_converged = converged
            fixed_fit_s = scale_s + c_elapsed

    assert best_clf is not None and fixed_clf is not None
    tuned_pred = np.asarray(best_clf.predict(test_x_s), dtype=np.int64)
    tuned_proba = np.asarray(best_clf.predict_proba(test_x_s), dtype=np.float64)
    tuned_bacc = float(balanced_accuracy_score(test_y, tuned_pred))
    tuned_metrics = FoldProbeMetrics(
        fold=fold_spec.fold,
        train_subjects=fold_spec.train_subjects,
        val_subjects=fold_spec.val_subjects,
        test_subjects=fold_spec.test_subjects,
        n_train_trials=int(len(train_y)),
        n_val_trials=int(len(val_y)),
        n_test_trials=int(len(test_y)),
        selected_c=best_c,
        val_cohen_kappa=best_val_kappa,
        val_balanced_accuracy=best_val_bacc,
        test_balanced_accuracy=tuned_bacc,
        test_chance_norm_bacc=chance_normalized_balanced_accuracy(
            tuned_bacc, n_classes=n_classes
        ),
        test_cohen_kappa=float(cohen_kappa_score(test_y, tuned_pred)),
        test_macro_f1=float(f1_score(test_y, tuned_pred, average="macro")),
        test_accuracy=float(accuracy_score(test_y, tuned_pred)),
        converged=best_converged,
        elapsed_s=tuned_fit_s,
    )

    fixed_pred = np.asarray(fixed_clf.predict(test_x_s), dtype=np.int64)
    fixed_proba = np.asarray(fixed_clf.predict_proba(test_x_s), dtype=np.float64)
    fixed_bacc = float(balanced_accuracy_score(test_y, fixed_pred))
    fixed_metrics = FoldProbeMetrics(
        fold=fold_spec.fold,
        train_subjects=fold_spec.train_subjects,
        val_subjects=fold_spec.val_subjects,
        test_subjects=fold_spec.test_subjects,
        n_train_trials=int(len(train_y)),
        n_val_trials=int(len(val_y)),
        n_test_trials=int(len(test_y)),
        selected_c=float(fixed_c),
        val_cohen_kappa=fixed_val_kappa,
        val_balanced_accuracy=fixed_val_bacc,
        test_balanced_accuracy=fixed_bacc,
        test_chance_norm_bacc=chance_normalized_balanced_accuracy(
            fixed_bacc, n_classes=n_classes
        ),
        test_cohen_kappa=float(cohen_kappa_score(test_y, fixed_pred)),
        test_macro_f1=float(f1_score(test_y, fixed_pred, average="macro")),
        test_accuracy=float(accuracy_score(test_y, fixed_pred)),
        converged=fixed_converged,
        elapsed_s=fixed_fit_s,
    )
    return (tuned_metrics, tuned_pred, tuned_proba), (
        fixed_metrics,
        fixed_pred,
        fixed_proba,
    )


def run_loso_tuned_and_fixed(
    label: str,
    features_by_subject: Mapping[int, np.ndarray],
    labels_by_subject: Mapping[int, np.ndarray],
    folds: Sequence[LosoFold],
    *,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    fixed_c: float = FIXED_C_VALUE,
    seed: int = PROBE_SEED,
    max_iter: int = PROBE_MAX_ITER,
    n_classes: int = N_CLASSES,
    verbose: bool = True,
) -> tuple[
    tuple[list[FoldProbeMetrics], dict[int, np.ndarray], dict[int, np.ndarray]],
    tuple[list[FoldProbeMetrics], dict[int, np.ndarray], dict[int, np.ndarray]],
]:
    """Run all LOSO folds once, collecting both tuned-C and fixed-C results."""
    tuned_metrics: list[FoldProbeMetrics] = []
    tuned_preds: dict[int, np.ndarray] = {}
    tuned_probas: dict[int, np.ndarray] = {}
    fixed_metrics: list[FoldProbeMetrics] = []
    fixed_preds: dict[int, np.ndarray] = {}
    fixed_probas: dict[int, np.ndarray] = {}

    for fold_spec in folds:
        train_x = np.concatenate(
            [features_by_subject[s] for s in fold_spec.train_subjects], axis=0
        )
        train_y = np.concatenate(
            [labels_by_subject[s] for s in fold_spec.train_subjects], axis=0
        )
        val_x = np.concatenate(
            [features_by_subject[s] for s in fold_spec.val_subjects], axis=0
        )
        val_y = np.concatenate(
            [labels_by_subject[s] for s in fold_spec.val_subjects], axis=0
        )
        test_x = np.concatenate(
            [features_by_subject[s] for s in fold_spec.test_subjects], axis=0
        )
        test_y = np.concatenate(
            [labels_by_subject[s] for s in fold_spec.test_subjects], axis=0
        )
        (tm, tp, t_proba), (fm, fp, f_proba) = fit_fold_tuned_and_fixed(
            train_x,
            train_y,
            val_x,
            val_y,
            test_x,
            test_y,
            fold_spec,
            c_values=c_values,
            fixed_c=fixed_c,
            seed=seed,
            max_iter=max_iter,
            n_classes=n_classes,
        )
        tuned_metrics.append(tm)
        tuned_preds[fold_spec.fold] = tp
        tuned_probas[fold_spec.fold] = t_proba
        fixed_metrics.append(fm)
        fixed_preds[fold_spec.fold] = fp
        fixed_probas[fold_spec.fold] = f_proba
        if verbose:
            print(
                f"  [{label}] fold {fold_spec.fold}/8 "
                f"(test={fold_spec.test_subjects[0]}, val={fold_spec.val_subjects[0]}): "
                f"tuned C={tm.selected_c:g} bacc={tm.test_balanced_accuracy:.4f} "
                f"eq4={tm.test_chance_norm_bacc:.4f} | "
                f"fixed C=1 bacc={fm.test_balanced_accuracy:.4f} "
                f"({tm.elapsed_s:.1f}s)",
                flush=True,
            )

    return (tuned_metrics, tuned_preds, tuned_probas), (
        fixed_metrics,
        fixed_preds,
        fixed_probas,
    )


def run_loso_suite(
    features_by_subject: Mapping[int, np.ndarray],
    labels_by_subject: Mapping[int, np.ndarray],
    folds: Sequence[LosoFold],
    *,
    c_values: Sequence[float] = DEFAULT_C_GRID,
    seed: int = PROBE_SEED,
    max_iter: int = PROBE_MAX_ITER,
    n_classes: int = N_CLASSES,
) -> tuple[list[FoldProbeMetrics], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Run all LOSO folds on pre-extracted per-subject feature matrices."""
    metrics_list: list[FoldProbeMetrics] = []
    preds_by_fold: dict[int, np.ndarray] = {}
    probas_by_fold: dict[int, np.ndarray] = {}

    for fold_spec in folds:
        train_x = np.concatenate(
            [features_by_subject[s] for s in fold_spec.train_subjects], axis=0
        )
        train_y = np.concatenate(
            [labels_by_subject[s] for s in fold_spec.train_subjects], axis=0
        )
        val_x = np.concatenate(
            [features_by_subject[s] for s in fold_spec.val_subjects], axis=0
        )
        val_y = np.concatenate(
            [labels_by_subject[s] for s in fold_spec.val_subjects], axis=0
        )
        test_x = np.concatenate(
            [features_by_subject[s] for s in fold_spec.test_subjects], axis=0
        )
        test_y = np.concatenate(
            [labels_by_subject[s] for s in fold_spec.test_subjects], axis=0
        )
        metrics, pred, proba = fit_and_eval_linear_probe(
            train_x,
            train_y,
            val_x,
            val_y,
            test_x,
            test_y,
            fold_spec,
            c_values=c_values,
            seed=seed,
            max_iter=max_iter,
            n_classes=n_classes,
        )
        metrics_list.append(metrics)
        preds_by_fold[fold_spec.fold] = pred
        probas_by_fold[fold_spec.fold] = proba

    return metrics_list, preds_by_fold, probas_by_fold


# ---------------------------------------------------------------------------
# Frozen EEGPT target encoder (bit-identical to NeuroAtlas eegpt_encoder.py)
# ---------------------------------------------------------------------------


def _norm_cdf(x: float) -> float:
    return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0


def _trunc_normal_(
    tensor: torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> torch.Tensor:
    with torch.no_grad():
        lower = _norm_cdf((a - mean) / std)
        upper = _norm_cdf((b - mean) / std)
        tensor.uniform_(2.0 * lower - 1.0, 2.0 * upper - 1.0)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class _EEGPTMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class _EEGPTAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_size, tokens, 3, self.num_heads, channels // self.num_heads
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_drop if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, tokens, channels)
        return self.proj_drop(self.proj(out))


class _EEGPTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        norm_layer: Any = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = _EEGPTAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = _EEGPTMLP(in_features=dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class _EEGPTPatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: tuple[int, int] = (1, EEGPT_NATIVE_TILE_LEN),
        patch_size: int = EEGPT_PATCH_SIZE,
        embed_dim: int = 512,
    ) -> None:
        super().__init__()
        self.num_patches = (img_size[0], img_size[1] // patch_size)
        self.proj = nn.Conv2d(
            1, embed_dim, kernel_size=(1, patch_size), stride=(1, patch_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.unsqueeze(1)).transpose(1, 3)


class EEGPTTransformer(nn.Module):
    """Official EEGPT target encoder architecture (58-ch 4s Large4E)."""

    def __init__(
        self,
        img_size: tuple[int, int] = (1, EEGPT_NATIVE_TILE_LEN),
        patch_size: int = EEGPT_PATCH_SIZE,
        embed_dim: int = 512,
        embed_num: int = 4,
        depth: int = 8,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer: Any = partial(nn.LayerNorm, eps=1e-6),
        init_std: float = 0.02,
    ) -> None:
        super().__init__()
        self.embed_num = embed_num
        self.patch_embed = _EEGPTPatchEmbed(
            img_size=img_size, patch_size=patch_size, embed_dim=embed_dim
        )
        self.num_patches = self.patch_embed.num_patches
        self.chan_embed = nn.Embedding(len(EEGPT_CHANNEL_DICT), embed_dim)
        self.blocks = nn.ModuleList(
            [
                _EEGPTBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.summary_token = nn.Parameter(torch.zeros(1, embed_num, embed_dim))
        self.init_std = init_std
        _trunc_normal_(self.summary_token, std=self.init_std)
        self.apply(self._init_weights)
        self._fix_init_weight()

    def _fix_init_weight(self) -> None:
        for layer_id, layer in enumerate(self.blocks):
            scale = math.sqrt(2.0 * (layer_id + 1))
            layer.attn.proj.weight.data.div_(scale)
            layer.mlp.fc2.weight.data.div_(scale)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            _trunc_normal_(module.weight, std=self.init_std)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0.0)
            nn.init.constant_(module.weight, 1.0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @staticmethod
    def prepare_chan_ids(channels: Sequence[str]) -> torch.Tensor:
        ids = []
        for ch in channels:
            key = ch.upper().strip(".")
            if key not in EEGPT_CHANNEL_DICT:
                raise KeyError(f"Unsupported EEGPT channel name {ch!r}")
            ids.append(EEGPT_CHANNEL_DICT[key])
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def forward(
        self, x: torch.Tensor, chan_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.patch_embed(x)
        batch_size, num_patches, num_channels, _ = x.shape
        if chan_ids is None:
            chan_ids = torch.arange(0, num_channels, device=x.device).unsqueeze(0)
        chan_ids = chan_ids.to(x.device)
        x = x + self.chan_embed(chan_ids.long()).unsqueeze(0)
        x = x.flatten(0, 1)
        summary = self.summary_token.repeat((x.shape[0], 1, 1))
        x = torch.cat([x, summary], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x[:, -summary.shape[1] :, :])
        x = x.flatten(-2).reshape((batch_size, num_patches, -1))
        return x.reshape((batch_size, num_patches, self.embed_num, -1))


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_target_encoder_state(
    payload: Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """Extract the 102 ``target_encoder.*`` tensors from an EEGPT checkpoint."""
    if "state_dict" in payload and isinstance(payload["state_dict"], Mapping):
        payload = payload["state_dict"]
    prefix = "target_encoder."
    target_state = {
        key[len(prefix) :]: value
        for key, value in payload.items()
        if key.startswith(prefix)
    }
    if not target_state:
        raise KeyError("No 'target_encoder.*' keys found in EEGPT checkpoint")
    return target_state


def load_eegpt_encoder(
    weights_path: Path,
    device: str,
    *,
    expected_sha256: str = EEGPT_WEIGHTS_SHA256,
) -> tuple[EEGPTTransformer, str]:
    """Verify SHA-256 and load the frozen EEGPT target encoder."""
    from safetensors.torch import load as load_safetensors

    actual_sha = sha256_file(weights_path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(
            f"EEGPT checkpoint SHA-256 mismatch: got {actual_sha}, "
            f"expected {expected_sha256}"
        )

    raw_state = load_safetensors(weights_path.read_bytes())
    target_state = extract_target_encoder_state(raw_state)
    model = EEGPTTransformer()
    model.load_state_dict(target_state, strict=True)
    model.eval()
    model.to(device)
    return model, actual_sha


def resolve_eegpt_weights_path(
    weights_path: str | Path | None = None,
    *,
    download: bool = False,
) -> Path:
    """Resolve local Hugging Face cache path for official EEGPT weights."""
    if weights_path is not None:
        resolved = Path(weights_path)
        if not resolved.is_file():
            raise FileNotFoundError(f"EEGPT weights not found at {resolved}")
        return resolved

    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=EEGPT_HF_REPO,
            filename=EEGPT_HF_FILENAME,
            local_files_only=not download,
        )
    )


def extract_eegpt_token_flattened_embeddings(
    trials_by_subject: Mapping[int, np.ndarray],
    ch_names: Sequence[str],
    model: EEGPTTransformer,
    *,
    device: str,
    batch_size: int = 64,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Extract frozen EEGPT ``token_flattening`` embeddings for each subject.

    Applies NeuroAtlas's BCI amplitude scaling (``uV -> mV``, ``* 1e-3``) with
    no second CAR, passes each ``(B, C, 768)`` trial batch through the frozen
    EEGPT target encoder to obtain ``(B, 12, 4, 512)`` patch summary tokens,
    and flattens tokens in patch order to ``(B, 24576)``.
    """
    chan_ids = model.prepare_chan_ids(ch_names).to(device)
    embeddings_by_subject: dict[int, np.ndarray] = {}
    per_subject_elapsed: dict[int, float] = {}

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_total_start = time.perf_counter()

    with torch.inference_mode():
        for subject in sorted(trials_by_subject):
            t_sub = time.perf_counter()
            x_np = np.asarray(trials_by_subject[subject], dtype=np.float32)
            n_trials, _, n_samples = x_np.shape
            if n_samples <= 0 or n_samples % EEGPT_PATCH_SIZE != 0:
                raise ValueError(
                    f"Subject {subject} trial length {n_samples} is not a "
                    f"positive multiple of patch size {EEGPT_PATCH_SIZE}"
                )
            if n_samples > EEGPT_NATIVE_TILE_LEN:
                raise ValueError(
                    f"Expected single-tile <= {EEGPT_NATIVE_TILE_LEN} samples, "
                    f"got {n_samples}"
                )
            chunks: list[np.ndarray] = []
            for start in range(0, n_trials, batch_size):
                batch = torch.from_numpy(x_np[start : start + batch_size]).to(
                    device=device, dtype=torch.float32
                )
                batch = batch * EEGPT_BCI_SCALE
                feats = model(batch, chan_ids)  # (B, 12, 4, 512)
                flat = feats.flatten(1)  # (B, 12 * 4 * 512 = 24576)
                chunks.append(flat.detach().float().cpu().numpy())
            embeddings_by_subject[subject] = np.concatenate(chunks, axis=0)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            per_subject_elapsed[subject] = time.perf_counter() - t_sub

    total_elapsed = time.perf_counter() - t_total_start
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if device.startswith("cuda") and torch.cuda.is_available()
        else None
    )
    sample_shape = next(iter(embeddings_by_subject.values())).shape
    stats = {
        "device": device,
        "embedding_dim": int(sample_shape[1]),
        "total_elapsed_s": float(total_elapsed),
        "per_subject_elapsed_s": {
            str(k): round(v, 4) for k, v in per_subject_elapsed.items()
        },
        "peak_gpu_mem_mb": round(peak_mem_mb, 2) if peak_mem_mb is not None else None,
    }
    return embeddings_by_subject, stats


# ---------------------------------------------------------------------------
# Data loading & preprocessing (MOABB BNCI2014_001 vs EEGDash nm000139)
# ---------------------------------------------------------------------------


def _scale_volts_to_uv(data: np.ndarray) -> np.ndarray:
    """Convert MNE Volts array to microvolts."""
    return data * 1e6


class _LegacyStandardMontageCompat:
    """Caller-level MNE 1.14+ compatibility shim for MOABB BNCI loaders.

    MNE 1.14 removed the ``standard_1005`` montage alias in favor of
    ``fsaverage_1005``, while MOABB 1.7.2 ``bnci/base.py`` still requests
    ``standard_1005``. This context manager only intercepts ``ValueError`` for
    legacy standard montage names during MOABB loading and restores the
    original references on exit.
    """

    def __init__(self) -> None:
        self._orig_mne: Any = None
        self._orig_bnci: Any = None

    def _patched_make_standard_montage(self, kind: str, *args: Any, **kwargs: Any):
        try:
            return self._orig_mne(kind, *args, **kwargs)
        except ValueError:
            if kind in _MNE_LEGACY_MONTAGE_ALIASES:
                return self._orig_mne(
                    _MNE_LEGACY_MONTAGE_ALIASES[kind], *args, **kwargs
                )
            raise

    def __enter__(self) -> _LegacyStandardMontageCompat:
        import mne
        import moabb.datasets.bnci.base as bnci_base

        self._orig_mne = mne.channels.make_standard_montage
        self._orig_bnci = bnci_base.make_standard_montage
        mne.channels.make_standard_montage = self._patched_make_standard_montage
        bnci_base.make_standard_montage = self._patched_make_standard_montage
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        import mne
        import moabb.datasets.bnci.base as bnci_base

        mne.channels.make_standard_montage = self._orig_mne
        bnci_base.make_standard_montage = self._orig_bnci


def _build_neuroatlas_bci_preprocessors() -> list[Any]:
    """Build exact NeuroAtlas confound-controlled EEGPT BCI preprocessors."""
    from braindecode.preprocessing import Preprocessor

    notch_freqs = np.arange(NOTCH_BASE_HZ, NATIVE_SFREQ / 2.0, NOTCH_BASE_HZ)
    return [
        Preprocessor("pick", picks="eeg"),
        Preprocessor(_scale_volts_to_uv),
        Preprocessor("notch_filter", freqs=notch_freqs, verbose=False),
        Preprocessor(
            "filter",
            l_freq=CONFOUND_FMIN_HZ,
            h_freq=CONFOUND_FMAX_HZ,
            verbose=False,
        ),
        Preprocessor(
            "set_eeg_reference",
            ref_channels="average",
            ch_type="eeg",
            verbose=False,
        ),
        Preprocessor("resample", sfreq=TARGET_SFREQ, verbose=False),
    ]


def _extract_trials_by_subject(
    windows_dataset: Any,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Extract per-subject ``(N, C, T)`` float32 trials and int64 labels."""
    grouped: dict[int, tuple[list[np.ndarray], list[int]]] = {}
    for ds in windows_dataset.datasets:
        subj = int(ds.description["subject"])
        xs, ys = grouped.setdefault(subj, ([], []))
        for idx in range(len(ds)):
            x, y, _ = ds[idx]
            xs.append(np.asarray(x, dtype=np.float32))
            ys.append(int(y))
    trials = {s: np.stack(xs, axis=0) for s, (xs, _) in sorted(grouped.items())}
    labels = {
        s: np.asarray(ys, dtype=np.int64) for s, (_, ys) in sorted(grouped.items())
    }
    return trials, labels


def load_moabb_bnci2014_001_trials(
    subjects: Sequence[int] = BNCI2014_001_SUBJECTS,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[str], float]:
    """Load and preprocess upstream MOABB ``BNCI2014_001`` via NeuroAtlas rules."""
    import mne

    from braindecode.datasets import BaseConcatDataset
    from braindecode.datasets.moabb import MOABBDataset
    from braindecode.preprocessing import preprocess
    from braindecode.preprocessing.windowers import create_windows_from_events

    mne.set_log_level("WARNING")
    t0 = time.perf_counter()
    preprocessors = _build_neuroatlas_bci_preprocessors()
    parts = []
    with _LegacyStandardMontageCompat():
        for subject in subjects:
            part = MOABBDataset(dataset_name="BNCI2014_001", subject_ids=[int(subject)])
            preprocess(part, preprocessors, n_jobs=1)
            parts.append(part)
    concat = BaseConcatDataset([ds for part in parts for ds in part.datasets])
    ch_names = list(concat.datasets[0].raw.ch_names)
    start_offset = int(round(CONFOUND_TMIN_POST_CUE_S * TARGET_SFREQ))
    windows = create_windows_from_events(
        concat,
        trial_start_offset_samples=start_offset,
        trial_stop_offset_samples=0,
        mapping=TRIAL_MAPPING,
        preload=True,
    )
    trials, labels = _extract_trials_by_subject(windows)
    return trials, labels, ch_names, time.perf_counter() - t0


def load_eegdash_nm000139_trials(
    cache_dir: str | Path,
    subjects: Sequence[int] = BNCI2014_001_SUBJECTS,
    *,
    download: bool = False,
    trim_bdf_skip: bool = False,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[str], float]:
    """Load and preprocess EEGDash ``nm000139`` with identical NeuroAtlas rules.

    BIDS ``events.tsv`` in ``nm000139`` stores trial-start triggers (``t = 0``
    before the 2 s fixation period), whereas ``braindecode``'s ``MOABBDataset``
    shifts annotations by ``BNCI2014_001.interval[0] = +2.0`` s to cue onset.
    This loader aligns MI annotations by ``+2.0`` s so both pipelines cut the
    exact ``[1, 4)`` s post-cue imagery window.

    When ``trim_bdf_skip=True``, trailing BDF record-padding samples declared
    by ``BAD_ACQ_SKIP`` (0.06 s = 15 samples at 250 Hz) are cropped prior to
    resampling to isolate BDF record-length FFT-grid drift.
    """
    import mne

    from braindecode.datasets import BaseConcatDataset
    from braindecode.preprocessing import preprocess
    from braindecode.preprocessing.windowers import create_windows_from_events
    from eegdash import EEGDashDataset

    mne.set_log_level("WARNING")
    t0 = time.perf_counter()
    subject_set = {int(s) for s in subjects}
    ed_ds = EEGDashDataset(
        cache_dir=Path(cache_dir),
        dataset="nm000139",
        download=download,
    )
    selected = [
        ds for ds in ed_ds.datasets if int(ds.description["subject"]) in subject_set
    ]
    selected.sort(
        key=lambda ds: (
            int(ds.description["subject"]),
            str(ds.description["session"]),
            int(ds.description["run"]),
        )
    )

    for ds in selected:
        raw = ds.raw
        raw.load_data()
        if trim_bdf_skip:
            skip_onsets = [
                float(o)
                for o, desc in zip(raw.annotations.onset, raw.annotations.description)
                if desc == "BAD_ACQ_SKIP"
            ]
            if skip_onsets:
                sfreq = float(raw.info["sfreq"])
                raw.crop(tmax=min(skip_onsets) - 1.0 / sfreq)
        mi_mask = np.array(
            [desc in TRIAL_MAPPING for desc in raw.annotations.description], dtype=bool
        )
        aligned_ann = mne.Annotations(
            onset=raw.annotations.onset[mi_mask] + BNCI_CUE_OFFSET_S,
            duration=np.full(int(mi_mask.sum()), TRIAL_DURATION_POST_CUE_S),
            description=raw.annotations.description[mi_mask],
            orig_time=raw.annotations.orig_time,
        )
        raw.set_annotations(aligned_ann)

    concat = BaseConcatDataset(selected)
    preprocess(concat, _build_neuroatlas_bci_preprocessors(), n_jobs=1)
    ch_names = list(concat.datasets[0].raw.ch_names)
    start_offset = int(round(CONFOUND_TMIN_POST_CUE_S * TARGET_SFREQ))
    windows = create_windows_from_events(
        concat,
        trial_start_offset_samples=start_offset,
        trial_stop_offset_samples=0,
        mapping=TRIAL_MAPPING,
        preload=True,
    )
    trials, labels = _extract_trials_by_subject(windows)
    return trials, labels, ch_names, time.perf_counter() - t0


def compute_tensor_parity(
    trials_a: Mapping[int, np.ndarray],
    labels_a: Mapping[int, np.ndarray],
    trials_b: Mapping[int, np.ndarray],
    labels_b: Mapping[int, np.ndarray],
) -> dict[str, Any]:
    """Compute per-subject and overall input-tensor parity metrics."""
    per_subject: dict[str, dict[str, Any]] = {}
    all_max = 0.0
    all_mean_sum = 0.0
    all_corrs: list[float] = []
    all_labels_exact = True

    for subject in sorted(trials_a):
        xa, ya = trials_a[subject], labels_a[subject]
        xb, yb = trials_b[subject], labels_b[subject]
        labels_exact = bool(np.array_equal(ya, yb))
        all_labels_exact = all_labels_exact and labels_exact
        diff = np.abs(xa - xb)
        max_diff = float(diff.max())
        mean_diff = float(diff.mean())
        corr = float(np.corrcoef(xa.ravel(), xb.ravel())[0, 1])
        all_max = max(all_max, max_diff)
        all_mean_sum += mean_diff
        all_corrs.append(corr)
        per_subject[str(subject)] = {
            "n_trials_a": int(xa.shape[0]),
            "n_trials_b": int(xb.shape[0]),
            "shape_a": list(xa.shape),
            "shape_b": list(xb.shape),
            "labels_exact_match": labels_exact,
            "max_abs_diff_uv": max_diff,
            "mean_abs_diff_uv": mean_diff,
            "pearson_r": corr,
        }

    return {
        "all_labels_exact_match": all_labels_exact,
        "overall_max_abs_diff_uv": all_max,
        "mean_subject_abs_diff_uv": float(all_mean_sum / max(1, len(per_subject))),
        "min_subject_pearson_r": float(min(all_corrs)) if all_corrs else float("nan"),
        "mean_subject_pearson_r": (
            float(np.mean(all_corrs)) if all_corrs else float("nan")
        ),
        "per_subject": per_subject,
    }


def _build_pair_report(
    name_a: str,
    res_a: tuple[list[FoldProbeMetrics], dict[int, np.ndarray], dict[int, np.ndarray]],
    lab_a: Mapping[int, np.ndarray],
    name_b: str,
    res_b: tuple[list[FoldProbeMetrics], dict[int, np.ndarray], dict[int, np.ndarray]],
    *,
    c_values: Sequence[float],
) -> dict[str, Any]:
    """Assemble paired summary and per-fold prediction diff report."""
    metrics_a, preds_a, probas_a = res_a
    metrics_b, preds_b, probas_b = res_b

    diffs: list[PairedPredictionDiff] = []
    for ma, mb in zip(metrics_a, metrics_b):
        subj = ma.test_subjects[0]
        y_true = lab_a[subj]
        diffs.append(
            compare_paired_predictions(
                fold=ma.fold,
                test_subject=subj,
                y_true=y_true,
                pred_a=preds_a[ma.fold],
                pred_b=preds_b[mb.fold],
                selected_c_a=ma.selected_c,
                selected_c_b=mb.selected_c,
                proba_a=probas_a[ma.fold],
                proba_b=probas_b[mb.fold],
            )
        )

    total_trials = sum(d.n_trials for d in diffs)
    total_agree = sum(d.n_agree for d in diffs)
    return {
        "c_grid": [float(c) for c in c_values],
        name_a: {
            "summary": summarize_loso_folds(metrics_a),
            "folds": [asdict(m) for m in metrics_a],
        },
        name_b: {
            "summary": summarize_loso_folds(metrics_b),
            "folds": [asdict(m) for m in metrics_b],
        },
        "paired_diffs": {
            "total_trials": total_trials,
            "total_agree": total_agree,
            "total_differ": total_trials - total_agree,
            "overall_agreement_rate": (
                float(total_agree / total_trials) if total_trials else float("nan")
            ),
            "mean_abs_delta_bacc": float(
                np.mean([abs(d.delta_bacc_b_minus_a) for d in diffs])
            ),
            "mean_abs_delta_norm_bacc": float(
                np.mean([abs(d.delta_norm_bacc_b_minus_a) for d in diffs])
            ),
            "folds": [asdict(d) for d in diffs],
        },
    }


def _save_embeddings_cache(
    cache_path: Path,
    payload: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
) -> None:
    """Save extracted EEGPT embeddings and metadata for decoupled CPU probing."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        metadata_json=np.array(json.dumps(payload)),
        **arrays,
    )


def _load_embeddings_cache(
    cache_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load cached EEGPT embeddings and metadata produced by ``--stage extract``."""
    with np.load(cache_path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        arrays = {k: data[k] for k in data.files if k != "metadata_json"}
    return meta, arrays


def _pack_subject_arrays(
    prefix: str, mapping: Mapping[int, np.ndarray]
) -> dict[str, np.ndarray]:
    return {f"{prefix}_s{subj}": arr for subj, arr in sorted(mapping.items())}


def _unpack_subject_arrays(
    prefix: str, arrays: Mapping[str, np.ndarray], subjects: Sequence[int]
) -> dict[int, np.ndarray]:
    return {int(s): arrays[f"{prefix}_s{int(s)}"] for s in subjects}


def _collect_versions() -> dict[str, Any]:
    """Record runtime and package versions for provenance."""
    import mne
    import moabb
    import scipy
    import sklearn

    import braindecode
    import eegdash

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "mne": mne.__version__,
        "moabb": moabb.__version__,
        "braindecode": braindecode.__version__,
        "sklearn": sklearn.__version__,
        "eegdash": getattr(eegdash, "__version__", "unknown"),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the Issue #598 replication script."""
    parser = argparse.ArgumentParser(
        description=(
            "Reproduce NeuroAtlas Fig. 5b frozen EEGPT linear probe on BCI IV-2a "
            "(upstream MOABB BNCI2014_001 vs EEGDash nm000139)."
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "EEGDASH_CACHE_DIR", "/home/molin/eegdash_swarm_cache/eegdash"
            )
        ),
        help="Local cache directory for EEGDash nm000139.",
    )
    parser.add_argument(
        "--mne-data",
        type=Path,
        default=Path(
            os.environ.get("MNE_DATA", "/home/molin/eegdash_swarm_cache/mne_data")
        ),
        help="MNE_DATA directory for MOABB BNCI2014_001.",
    )
    parser.add_argument(
        "--weights-path",
        type=Path,
        default=None,
        help="Optional explicit path to EEGPT weights.safetensors.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow downloading weights/datasets if missing locally.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="PyTorch device for frozen EEGPT inference.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for frozen EEGPT embedding extraction.",
    )
    parser.add_argument(
        "--skip-trimmed-bdf",
        action="store_true",
        help="Skip secondary BAD_ACQ_SKIP-trimmed EEGDash parity ablation.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "extract", "probe"),
        default="all",
        help="Execution stage: extract GPU embeddings, run CPU probes, or both.",
    )
    parser.add_argument(
        "--embeddings-cache",
        type=Path,
        default=None,
        help="Path to save/load extracted EEGPT embeddings (.npz).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path for full structured JSON results.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the end-to-end Issue #598 paired MOABB vs EEGDash replication."""
    args = parse_args(argv)
    os.environ["MNE_DATA"] = str(args.mne_data)

    t_run_start = time.perf_counter()
    folds = build_loso_folds(
        BNCI2014_001_SUBJECTS, val_ratio=LOSO_VAL_RATIO, random_state=LOSO_SEED
    )

    if args.stage == "probe":
        if args.embeddings_cache is None or not args.embeddings_cache.is_file():
            raise FileNotFoundError(
                "--stage probe requires an existing --embeddings-cache .npz file"
            )
        cached_meta, cached_arrays = _load_embeddings_cache(args.embeddings_cache)
        moabb_ch = list(cached_meta["channels"])
        weights_path = Path(cached_meta["checkpoint"]["local_path"])
        weights_sha256 = str(cached_meta["checkpoint"]["sha256"])
        moabb_load_s = float(cached_meta["preprocessing_elapsed_s"]["moabb"])
        ed_load_s = float(cached_meta["preprocessing_elapsed_s"]["eegdash"])
        moabb_emb_stats = cached_meta["embedding_stats"]["moabb"]
        ed_emb_stats = cached_meta["embedding_stats"]["eegdash"]
        tensor_parity = cached_meta["input_tensor_parity"]
        emb_parity = cached_meta["embedding_parity"]
        moabb_emb = _unpack_subject_arrays(
            "moabb_emb", cached_arrays, BNCI2014_001_SUBJECTS
        )
        moabb_labels = _unpack_subject_arrays(
            "moabb_lab", cached_arrays, BNCI2014_001_SUBJECTS
        )
        ed_emb = _unpack_subject_arrays("ed_emb", cached_arrays, BNCI2014_001_SUBJECTS)
        ed_labels = _unpack_subject_arrays(
            "ed_lab", cached_arrays, BNCI2014_001_SUBJECTS
        )
        has_trim = cached_meta.get("trimmed_meta") is not None and not (
            args.skip_trimmed_bdf
        )
        if has_trim:
            trim_meta = cached_meta["trimmed_meta"]
            ed_trim_emb = _unpack_subject_arrays(
                "ed_trim_emb", cached_arrays, BNCI2014_001_SUBJECTS
            )
            ed_trim_labels = _unpack_subject_arrays(
                "ed_trim_lab", cached_arrays, BNCI2014_001_SUBJECTS
            )
        else:
            trim_meta = None
            ed_trim_emb = {}
            ed_trim_labels = {}
    else:
        weights_path = resolve_eegpt_weights_path(
            args.weights_path, download=args.download
        )
        model, weights_sha256 = load_eegpt_encoder(weights_path, device=args.device)

        print("Loading & preprocessing upstream MOABB BNCI2014_001...", flush=True)
        moabb_trials, moabb_labels, moabb_ch, moabb_load_s = (
            load_moabb_bnci2014_001_trials()
        )
        print(f"  MOABB ready ({moabb_load_s:.1f}s)", flush=True)

        print("Loading & preprocessing EEGDash nm000139 (untrimmed BDF)...", flush=True)
        ed_trials, ed_labels, ed_ch, ed_load_s = load_eegdash_nm000139_trials(
            args.cache_dir, download=args.download, trim_bdf_skip=False
        )
        print(f"  EEGDash untrimmed ready ({ed_load_s:.1f}s)", flush=True)

        if moabb_ch != ed_ch:
            raise RuntimeError(
                f"Channel order mismatch: MOABB={moabb_ch} vs EEGDash={ed_ch}"
            )

        tensor_parity = compute_tensor_parity(
            moabb_trials, moabb_labels, ed_trials, ed_labels
        )

        print(
            "Extracting frozen EEGPT token_flattening embeddings (MOABB)...",
            flush=True,
        )
        moabb_emb, moabb_emb_stats = extract_eegpt_token_flattened_embeddings(
            moabb_trials,
            moabb_ch,
            model,
            device=args.device,
            batch_size=args.batch_size,
        )
        print(
            f"  MOABB embeddings: dim={moabb_emb_stats['embedding_dim']} "
            f"({moabb_emb_stats['total_elapsed_s']:.2f}s)",
            flush=True,
        )

        print(
            "Extracting frozen EEGPT token_flattening embeddings (EEGDash)...",
            flush=True,
        )
        ed_emb, ed_emb_stats = extract_eegpt_token_flattened_embeddings(
            ed_trials, ed_ch, model, device=args.device, batch_size=args.batch_size
        )
        print(
            f"  EEGDash embeddings: dim={ed_emb_stats['embedding_dim']} "
            f"({ed_emb_stats['total_elapsed_s']:.2f}s)",
            flush=True,
        )

        emb_parity = compute_tensor_parity(moabb_emb, moabb_labels, ed_emb, ed_labels)

        trim_meta = None
        ed_trim_emb = {}
        ed_trim_labels = {}
        has_trim = not args.skip_trimmed_bdf
        if has_trim:
            print(
                "Extracting BAD_ACQ_SKIP-trimmed EEGDash embeddings...",
                flush=True,
            )
            ed_trim_trials, ed_trim_labels, ed_trim_ch, ed_trim_load_s = (
                load_eegdash_nm000139_trials(
                    args.cache_dir, download=False, trim_bdf_skip=True
                )
            )
            trim_tensor_parity = compute_tensor_parity(
                moabb_trials, moabb_labels, ed_trim_trials, ed_trim_labels
            )
            ed_trim_emb, ed_trim_emb_stats = extract_eegpt_token_flattened_embeddings(
                ed_trim_trials,
                ed_trim_ch,
                model,
                device=args.device,
                batch_size=args.batch_size,
            )
            trim_emb_parity = compute_tensor_parity(
                moabb_emb, moabb_labels, ed_trim_emb, ed_trim_labels
            )
            print(
                f"  EEGDash trimmed embeddings ready "
                f"(load={ed_trim_load_s:.1f}s, emb={ed_trim_emb_stats['total_elapsed_s']:.2f}s, "
                f"emb_r={trim_emb_parity['min_subject_pearson_r']:.8f})",
                flush=True,
            )
            trim_meta = {
                "load_elapsed_s": ed_trim_load_s,
                "embedding_stats": ed_trim_emb_stats,
                "tensor_parity_vs_moabb": trim_tensor_parity,
                "embedding_parity_vs_moabb": trim_emb_parity,
            }

        if args.embeddings_cache is not None:
            cache_meta = {
                "channels": list(moabb_ch),
                "checkpoint": {
                    "repo_id": EEGPT_HF_REPO,
                    "filename": EEGPT_HF_FILENAME,
                    "local_path": str(weights_path),
                    "sha256": weights_sha256,
                },
                "preprocessing_elapsed_s": {
                    "moabb": moabb_load_s,
                    "eegdash": ed_load_s,
                },
                "embedding_stats": {
                    "moabb": moabb_emb_stats,
                    "eegdash": ed_emb_stats,
                },
                "input_tensor_parity": tensor_parity,
                "embedding_parity": emb_parity,
                "trimmed_meta": trim_meta,
            }
            cache_arrays = {
                **_pack_subject_arrays("moabb_emb", moabb_emb),
                **_pack_subject_arrays("moabb_lab", moabb_labels),
                **_pack_subject_arrays("ed_emb", ed_emb),
                **_pack_subject_arrays("ed_lab", ed_labels),
                **(
                    {
                        **_pack_subject_arrays("ed_trim_emb", ed_trim_emb),
                        **_pack_subject_arrays("ed_trim_lab", ed_trim_labels),
                    }
                    if has_trim
                    else {}
                ),
            }
            _save_embeddings_cache(args.embeddings_cache, cache_meta, cache_arrays)
            print(f"Saved embeddings cache to {args.embeddings_cache}", flush=True)

        if args.stage == "extract":
            return 0

    print(
        "Running 9-fold LOSO linear probe (MOABB: tuned C + fixed C=1)...", flush=True
    )
    moabb_tuned_res, moabb_fixed_res = run_loso_tuned_and_fixed(
        "moabb", moabb_emb, moabb_labels, folds
    )

    print(
        "Running 9-fold LOSO linear probe (EEGDash untrimmed: tuned C + fixed C=1)...",
        flush=True,
    )
    ed_tuned_res, ed_fixed_res = run_loso_tuned_and_fixed(
        "eegdash", ed_emb, ed_labels, folds
    )

    tuned_pair = _build_pair_report(
        "moabb",
        moabb_tuned_res,
        moabb_labels,
        "eegdash",
        ed_tuned_res,
        c_values=DEFAULT_C_GRID,
    )
    fixed_pair = _build_pair_report(
        "moabb",
        moabb_fixed_res,
        moabb_labels,
        "eegdash",
        ed_fixed_res,
        c_values=(FIXED_C_VALUE,),
    )

    trimmed_section: dict[str, Any] | None = None
    if has_trim and trim_meta is not None:
        print(
            "Running 9-fold LOSO linear probe "
            "(EEGDash BAD_ACQ_SKIP-trimmed: tuned C + fixed C=1)...",
            flush=True,
        )
        trim_tuned_res, trim_fixed_res = run_loso_tuned_and_fixed(
            "eegdash_trimmed", ed_trim_emb, ed_trim_labels, folds
        )
        trim_tuned = _build_pair_report(
            "moabb",
            moabb_tuned_res,
            moabb_labels,
            "eegdash_trimmed_bdf_skip",
            trim_tuned_res,
            c_values=DEFAULT_C_GRID,
        )
        trim_fixed = _build_pair_report(
            "moabb",
            moabb_fixed_res,
            moabb_labels,
            "eegdash_trimmed_bdf_skip",
            trim_fixed_res,
            c_values=(FIXED_C_VALUE,),
        )
        trimmed_section = {
            **trim_meta,
            "tuned_c": trim_tuned,
            "fixed_c_1": trim_fixed,
        }

    report: dict[str, Any] = {
        "protocol": {
            "upstream_repo": NEUROATLAS_REPO,
            "upstream_commit": NEUROATLAS_COMMIT,
            "benchmark": "bci_motor_imagery",
            "variant": "token_flattening",
            "equation_4": "((BA - 1/K) / (1 - 1/K)) * 0.5 + 0.5",
            "n_classes": N_CLASSES,
            "subjects": list(BNCI2014_001_SUBJECTS),
            "channels": list(moabb_ch),
            "trial_mapping": TRIAL_MAPPING,
            "bandpass_hz": [CONFOUND_FMIN_HZ, CONFOUND_FMAX_HZ],
            "notch_hz": [50.0, 100.0],
            "resample_sfreq_hz": TARGET_SFREQ,
            "window_post_cue_s": [
                CONFOUND_TMIN_POST_CUE_S,
                TRIAL_DURATION_POST_CUE_S,
            ],
            "eegdash_cue_offset_s": BNCI_CUE_OFFSET_S,
            "loso_seed": LOSO_SEED,
            "probe_seed": PROBE_SEED,
            "probe_max_iter": PROBE_MAX_ITER,
            "c_grid": list(DEFAULT_C_GRID),
            "fixed_c": FIXED_C_VALUE,
        },
        "checkpoint": {
            "repo_id": EEGPT_HF_REPO,
            "filename": EEGPT_HF_FILENAME,
            "local_path": str(weights_path),
            "sha256": weights_sha256,
            "sha256_verified": weights_sha256 == EEGPT_WEIGHTS_SHA256,
        },
        "versions": _collect_versions(),
        "fold_manifest": [asdict(f) for f in folds],
        "preprocessing_elapsed_s": {
            "moabb": moabb_load_s,
            "eegdash": ed_load_s,
        },
        "embedding_stats": {
            "moabb": moabb_emb_stats,
            "eegdash": ed_emb_stats,
        },
        "input_tensor_parity": tensor_parity,
        "embedding_parity": emb_parity,
        "tuned_c": tuned_pair,
        "fixed_c_1": fixed_pair,
        "trimmed_bdf_ablation": trimmed_section,
        "total_wall_elapsed_s": time.perf_counter() - t_run_start,
    }

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    m_tuned = tuned_pair["moabb"]["summary"]
    e_tuned = tuned_pair["eegdash"]["summary"]
    d_tuned = tuned_pair["paired_diffs"]
    print(
        f"\n[Tuned C] MOABB   raw BA={m_tuned['mean_balanced_accuracy']:.4f} "
        f"(SD {m_tuned['sd_balanced_accuracy']:.4f}), "
        f"Eq.4={m_tuned['mean_chance_norm_bacc']:.4f} "
        f"(SD {m_tuned['sd_chance_norm_bacc']:.4f})"
    )
    print(
        f"[Tuned C] EEGDash raw BA={e_tuned['mean_balanced_accuracy']:.4f} "
        f"(SD {e_tuned['sd_balanced_accuracy']:.4f}), "
        f"Eq.4={e_tuned['mean_chance_norm_bacc']:.4f} "
        f"(SD {e_tuned['sd_chance_norm_bacc']:.4f})"
    )
    print(
        f"[Tuned C] Paired agreement: {d_tuned['total_agree']}/{d_tuned['total_trials']} "
        f"({100.0 * d_tuned['overall_agreement_rate']:.2f}%)"
    )

    m_fix = fixed_pair["moabb"]["summary"]
    e_fix = fixed_pair["eegdash"]["summary"]
    d_fix = fixed_pair["paired_diffs"]
    print(
        f"[Fixed C=1] MOABB   raw BA={m_fix['mean_balanced_accuracy']:.4f} "
        f"(SD {m_fix['sd_balanced_accuracy']:.4f}), "
        f"Eq.4={m_fix['mean_chance_norm_bacc']:.4f}"
    )
    print(
        f"[Fixed C=1] EEGDash raw BA={e_fix['mean_balanced_accuracy']:.4f} "
        f"(SD {e_fix['sd_balanced_accuracy']:.4f}), "
        f"Eq.4={e_fix['mean_chance_norm_bacc']:.4f}"
    )
    print(
        f"[Fixed C=1] Paired agreement: {d_fix['total_agree']}/{d_fix['total_trials']} "
        f"({100.0 * d_fix['overall_agreement_rate']:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
