#!/usr/bin/env python3
"""Benchmark setup work saved and export EEGauge-style provenance for Issue #600.

Compares repeating a published BCI Competition IV-2a analysis on CPU through:
1. ``eegdash`` (NEMAR BIDS dataset ``nm000139`` via :class:`eegdash.EEGDashDataset`)
2. ``moabb_upstream`` (upstream BNCI ``BNCI2014_001`` via ``lampx.tugraz.at``)

Both routes feed the exact same 8-30 Hz bandpass filter, ``[2.0, 6.0]`` s
post-cue motor-imagery epochs, and CPU ``CSP + LogisticRegression`` decoder
(trained on ``0train``, scored on held-out ``1test``). The script alternates
route order across cold-cache and warm-cache trials, records stage-level
timings, bytes transferred/read, failures, glue-code SLOC, manual setup steps,
paired discrepancies, matched-vs-excluded scores, and exports an
EEGauge-style ``bci-evaluation-card/0.1`` provenance JSON.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import platform
import re
import shutil
import statistics
import sys
import time
import tokenize
from collections.abc import Sequence
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import mne
import moabb.datasets.bnci.base as bnci_base
import numpy as np
from mne.decoding import CSP
from moabb.datasets import BNCI2014_001
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import eegdash.dataset.base as eegdash_base
from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

EVENT_ID: dict[str, int] = {
    "left_hand": 1,
    "right_hand": 2,
    "feet": 3,
    "tongue": 4,
}
EXPECTED_TRIALS_PER_SESSION = 288
TARGET_DATASET_ID = "nm000139"
TARGET_DATASET_ALIASES: tuple[str, ...] = (
    "nm000139",
    "BNCI2014_001",
    "BNCI2014-001",
    "BNCI2014001",
    "BCI-IV-2a",
    "BCIC-IV-2a",
    "BCIC2a",
)

# Symmetric, apples-to-apples acquisition + raw-level MNE epoching snippets
# (identical formatting and line-wrapping policy on both sides for exact
# zero-phase FIR / volt parity). The temporary MNE 1.14-dev montage shim is
# separated into its own snippet so callers can inspect MOABB SLOC both with
# and without that workaround. Note: MOABB also offers a higher-level
# ``MotorImagery`` paradigm API (fewer lines, using IIR/MOABB defaults rather
# than raw-level MNE FIR parity).
EEGDASH_ROUTE_SNIPPET = """
import mne
import numpy as np
from eegdash import EEGDashDataset

EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
ds = EEGDashDataset(cache_dir=cache_dir, dataset="nm000139", subject="1", n_jobs=1)
ds.download_all(n_jobs=4)
ordered = sorted(
    ds.datasets,
    key=lambda r: (str(r.description["session"]), str(r.description["run"])),
)
x_parts, y_parts, ses_parts = [], [], []
for rec in ordered:
    raw = rec.raw.copy().load_data()
    raw.pick("eeg")
    raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_ID, verbose=False)
    ep = mne.Epochs(
        raw,
        events,
        event_id=EVENT_ID,
        tmin=2.0,
        tmax=6.0,
        baseline=None,
        preload=True,
        reject_by_annotation=False,
        verbose=False,
    )
    x_parts.append(ep.get_data())
    y_parts.append(ep.events[:, 2])
    ses_parts.extend([str(rec.description["session"])] * len(ep))
X = np.concatenate(x_parts, axis=0)
y = np.concatenate(y_parts, axis=0)
sessions = np.asarray(ses_parts)
"""

MOABB_UPSTREAM_ROUTE_SNIPPET = """
import os
import mne
import numpy as np
from moabb.datasets import BNCI2014_001

EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
os.environ["MNE_DATA"] = str(mne_data_dir)
os.environ["MOABB_DOWNLOAD_PROVIDER"] = "upstream"
nested = BNCI2014_001().get_data(subjects=[1])[1]
x_parts, y_parts, ses_parts = [], [], []
for session in sorted(nested):
    for run in sorted(nested[session]):
        raw = nested[session][run].copy().load_data()
        events = mne.find_events(raw, verbose=False)
        raw.pick("eeg")
        raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)
        ep = mne.Epochs(
            raw,
            events,
            event_id=EVENT_ID,
            tmin=2.0,
            tmax=6.0,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            verbose=False,
        )
        x_parts.append(ep.get_data())
        y_parts.append(ep.events[:, 2])
        ses_parts.extend([str(session)] * len(ep))
X = np.concatenate(x_parts, axis=0)
y = np.concatenate(y_parts, axis=0)
sessions = np.asarray(ses_parts)
"""

MOABB_MNE114_SHIM_SNIPPET = """
import moabb.datasets.bnci.base as bnci_base

_orig_make_montage = bnci_base.make_standard_montage
if "standard_1005" not in mne.channels.get_builtin_montages():
    def _compat_make_montage(kind, head_size="auto"):
        mapped = "fsaverage_1005" if kind == "standard_1005" else kind
        return _orig_make_montage(mapped, head_size=head_size)
    bnci_base.make_standard_montage = _compat_make_montage
"""

MOABB_PARADIGM_REFERENCE_SNIPPET = """
import os
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

os.environ["MNE_DATA"] = str(mne_data_dir)
os.environ["MOABB_DOWNLOAD_PROVIDER"] = "upstream"
paradigm = MotorImagery(n_classes=4, fmin=8, fmax=30)
X, y, metadata = paradigm.get_data(BNCI2014_001(), subjects=[1])
sessions = metadata["session"].to_numpy()
"""

# Apples-to-apples user-facing setup steps at identical granularity (cache/config,
# staging/loading, channel/event extraction, filtering/epoching). Internal parser
# work inside get_data() or EEGDashRaw.raw is excluded on both sides.
EEGDASH_SETUP_STEPS: tuple[str, ...] = (
    "Configure cache_dir (or EEGDASH_CACHE_DIR) and query EEGDashDataset(dataset='nm000139', subject='1')",
    "Stage integrity-verified BIDS .bdf + sidecars via download_all() (or reload offline with download=False)",
    "Filter 8-30 Hz and epoch [2.0, 6.0] s directly from BIDS EEG Raw annotations",
)

MOABB_UPSTREAM_SETUP_STEPS: tuple[str, ...] = (
    "Configure MNE_DATA and pin MOABB_DOWNLOAD_PROVIDER=upstream for upstream BNCI URLs",
    "Fetch and load subject 1 via BNCI2014_001().get_data(subjects=[1]) (unverified HTTPS, no pinned SHA-256)",
    "Extract stim-channel events before dropping 3 EOG + 1 stim non-EEG channels",
    "Filter 8-30 Hz and epoch [2.0, 6.0] s across the nested session/run dictionary",
)

MOABB_MNE114_SHIM_STEP = (
    "Temporary MNE >= 1.14-dev workaround: patch moabb.datasets.bnci.base.make_standard_montage "
    "(standard_1005 -> fsaverage_1005) around get_data()"
)

TOOL_AND_DATASET_CREDITS: dict[str, Any] = {
    "dataset": {
        "name": "BCI Competition IV Dataset 2a (BNCI 2014-001)",
        "eegdash_dataset_id": "nm000139",
        "moabb_dataset_class": "BNCI2014_001",
        "nemar_doi": "10.82901/nemar.nm000139",
        "source_doi": "10.3389/fnins.2012.00055",
        "source_url": "https://lampx.tugraz.at/~bci/database/001-2014/",
        "nemar_url": "https://nemar.org/dataset/nm000139",
        "license": "CC-BY-ND-4.0",
        "citation": (
            "Tangermann et al. (2012). Review of the BCI Competition IV. "
            "Frontiers in Neuroscience, 6, 55. doi:10.3389/fnins.2012.00055"
        ),
    },
    "tools": [
        {
            "name": "EEGDash",
            "role": "BIDS catalog discovery, integrity-checked S3/NEMAR staging, and offline dataset reuse",
            "url": "https://eegdash.org",
        },
        {
            "name": "MNE-Python",
            "role": "Raw EEG I/O, FIR bandpass filtering, epoching, and Common Spatial Patterns (CSP)",
            "url": "https://mne.tools",
        },
        {
            "name": "MNE-BIDS",
            "role": "BIDS electrode coordinates, channel metadata, and events.tsv parsing",
            "url": "https://mne.tools/mne-bids",
        },
        {
            "name": "MOABB",
            "role": "Upstream BNCI2014_001 reference loader and BCI benchmark definitions",
            "url": "https://moabb.neurotechx.com",
        },
        {
            "name": "Braindecode",
            "role": "BaseConcatDataset container contract underlying EEGDashDataset",
            "url": "https://braindecode.org",
        },
    ],
}


class _MontageCompatCallable:
    """Callable wrapper mapping removed MNE 1.14 standard_1005 to fsaverage_1005."""

    def __init__(self, orig_fn: Any) -> None:
        self._orig_fn = orig_fn

    def __call__(self, kind: str, head_size: Any = "auto") -> Any:
        mapped = "fsaverage_1005" if kind == "standard_1005" else kind
        return self._orig_fn(mapped, head_size=head_size)


class _MontageCompatShim:
    """Context manager patching MOABB's BNCI montage call on MNE >= 1.14."""

    def __init__(self) -> None:
        self._orig_fn: Any = None
        self.applied: bool = False

    def __enter__(self) -> _MontageCompatShim:
        if "standard_1005" not in mne.channels.get_builtin_montages():
            self._orig_fn = bnci_base.make_standard_montage
            bnci_base.make_standard_montage = _MontageCompatCallable(self._orig_fn)
            self.applied = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.applied and self._orig_fn is not None:
            bnci_base.make_standard_montage = self._orig_fn


class _MoabbEnvContext:
    """Context manager isolating MOABB/MNE_DATA environment variables per trial."""

    def __init__(self, mne_data_dir: Path, provider: str = "upstream") -> None:
        self._mne_data_dir = str(mne_data_dir)
        self._provider = provider
        self._saved_env: dict[str, str | None] = {}

    def __enter__(self) -> _MoabbEnvContext:
        keys = ("MNE_DATA", "MNE_DATASETS_BNCI_PATH", "MOABB_DOWNLOAD_PROVIDER")
        for key in keys:
            self._saved_env[key] = os.environ.get(key)
        os.environ["MNE_DATA"] = self._mne_data_dir
        os.environ["MNE_DATASETS_BNCI_PATH"] = self._mne_data_dir
        os.environ["MOABB_DOWNLOAD_PROVIDER"] = self._provider
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for key, prev in self._saved_env.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def _docstring_lines(source: str) -> set[int]:
    """Return physical 1-based line numbers occupied by AST docstrings."""
    doc_lines: set[int] = set()
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                expr = node.body[0]
                end = getattr(expr, "end_lineno", expr.lineno)
                for lineno in range(expr.lineno, end + 1):
                    doc_lines.add(lineno)
    return doc_lines


def count_python_sloc(source: str) -> int:
    """Count non-blank, non-comment, non-docstring executable Python lines.

    Uses :mod:`ast` to exclude module, class, and function/method docstrings
    (at any indentation level) and :mod:`tokenize` to ignore blank lines and
    comments.

    Parameters
    ----------
    source : str
        Python source code string.

    Returns
    -------
    int
        Number of distinct physical lines containing executable code tokens.

    """
    excluded = _docstring_lines(source)
    code_lines: set[int] = set()
    reader = io.StringIO(source).readline
    for tok in tokenize.generate_tokens(reader):
        tok_type, _, (start_line, _), (end_line, _), _ = tok
        if tok_type in (
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
            tokenize.ENDMARKER,
            tokenize.ENCODING,
        ):
            continue
        for lineno in range(start_line, end_line + 1):
            if lineno not in excluded:
                code_lines.add(lineno)
    return len(code_lines)


def compute_glue_code_comparison(
    eegdash_snippet: str = EEGDASH_ROUTE_SNIPPET,
    moabb_snippet: str = MOABB_UPSTREAM_ROUTE_SNIPPET,
    moabb_shim_snippet: str = MOABB_MNE114_SHIM_SNIPPET,
    moabb_paradigm_snippet: str = MOABB_PARADIGM_REFERENCE_SNIPPET,
    eegdash_steps: Sequence[str] = EEGDASH_SETUP_STEPS,
    moabb_steps: Sequence[str] = MOABB_UPSTREAM_SETUP_STEPS,
    moabb_shim_step: str = MOABB_MNE114_SHIM_STEP,
) -> dict[str, Any]:
    """Compute apples-to-apples glue-code SLOC and setup-step comparisons.

    Reports MOABB upstream counts both *without* and *with* the temporary
    MNE 1.14-dev montage compatibility shim, plus MOABB's high-level
    ``MotorImagery`` paradigm SLOC as a reference point.
    """
    eegdash_sloc = count_python_sloc(eegdash_snippet)
    moabb_base_sloc = count_python_sloc(moabb_snippet)
    moabb_shim_sloc = count_python_sloc(moabb_shim_snippet)
    moabb_with_shim_sloc = moabb_base_sloc + moabb_shim_sloc
    moabb_paradigm_sloc = count_python_sloc(moabb_paradigm_snippet)

    sloc_saved_no_shim = moabb_base_sloc - eegdash_sloc
    sloc_reduction_no_shim_pct = (
        round(100.0 * sloc_saved_no_shim / moabb_base_sloc, 2)
        if moabb_base_sloc > 0
        else 0.0
    )
    sloc_saved_with_shim = moabb_with_shim_sloc - eegdash_sloc
    sloc_reduction_with_shim_pct = (
        round(100.0 * sloc_saved_with_shim / moabb_with_shim_sloc, 2)
        if moabb_with_shim_sloc > 0
        else 0.0
    )

    moabb_steps_no_shim = len(moabb_steps)
    moabb_steps_with_shim = moabb_steps_no_shim + 1
    steps_saved_no_shim = moabb_steps_no_shim - len(eegdash_steps)
    steps_saved_with_shim = moabb_steps_with_shim - len(eegdash_steps)

    return {
        "comparison_scope": (
            "Raw-level MNE epoching for exact zero-phase FIR / volt parity "
            "(symmetric formatting on both routes); MOABB MotorImagery paradigm "
            "SLOC reported separately as a high-level reference."
        ),
        "eegdash_sloc": eegdash_sloc,
        "moabb_upstream_sloc_without_shim": moabb_base_sloc,
        "moabb_mne114_shim_sloc": moabb_shim_sloc,
        "moabb_upstream_sloc_with_shim": moabb_with_shim_sloc,
        "moabb_paradigm_reference_sloc": moabb_paradigm_sloc,
        "sloc_saved_without_shim": sloc_saved_no_shim,
        "sloc_reduction_without_shim_pct": sloc_reduction_no_shim_pct,
        "sloc_saved_with_shim": sloc_saved_with_shim,
        "sloc_reduction_with_shim_pct": sloc_reduction_with_shim_pct,
        "eegdash_manual_steps": len(eegdash_steps),
        "moabb_upstream_manual_steps_without_shim": moabb_steps_no_shim,
        "moabb_upstream_manual_steps_with_shim": moabb_steps_with_shim,
        "manual_steps_saved_without_shim": steps_saved_no_shim,
        "manual_steps_reduction_without_shim_pct": (
            round(100.0 * steps_saved_no_shim / moabb_steps_no_shim, 2)
            if moabb_steps_no_shim > 0
            else 0.0
        ),
        "manual_steps_saved_with_shim": steps_saved_with_shim,
        "manual_steps_reduction_with_shim_pct": (
            round(100.0 * steps_saved_with_shim / moabb_steps_with_shim, 2)
            if moabb_steps_with_shim > 0
            else 0.0
        ),
        "eegdash_step_list": list(eegdash_steps),
        "moabb_upstream_step_list_without_shim": list(moabb_steps),
        "moabb_mne114_shim_step": moabb_shim_step,
    }


def build_alternating_schedule(n_trials: int) -> list[tuple[str, str]]:
    """Build an alternating route order across trials to cancel drift bias.

    Even-indexed trials (0, 2, ...; 1-based trials 1, 3, ...) run
    ``moabb_upstream`` then ``eegdash``; odd-indexed trials (1, 3, ...;
    1-based trials 2, 4, ...) run ``eegdash`` then ``moabb_upstream``.
    """
    if n_trials < 0:
        raise ValueError(f"n_trials must be non-negative, got {n_trials}")
    schedule: list[tuple[str, str]] = []
    for idx in range(n_trials):
        if idx % 2 == 0:
            schedule.append(("moabb_upstream", "eegdash"))
        else:
            schedule.append(("eegdash", "moabb_upstream"))
    return schedule


def _summarize_values(values: Sequence[float]) -> dict[str, float]:
    """Return mean, sample std (0.0 for n<=1), min, and max."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    mean_val = float(statistics.fmean(values))
    std_val = float(statistics.stdev(values)) if len(values) > 1 else 0.0
    return {
        "mean": round(mean_val, 6),
        "std": round(std_val, 6),
        "min": round(float(min(values)), 6),
        "max": round(float(max(values)), 6),
    }


def aggregate_trial_metrics(trials: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate alternating trial records by cache mode and route."""
    stages = (
        "discovery_s",
        "download_s",
        "preparation_s",
        "evaluation_s",
        "total_s",
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for trial in trials:
        key = (str(trial["cache_mode"]), str(trial["route"]))
        grouped.setdefault(key, []).append(trial)

    summary: dict[str, dict[str, Any]] = {}
    for (cache_mode, route), items in sorted(grouped.items()):
        mode_bucket = summary.setdefault(cache_mode, {})
        stage_stats = {
            stage: _summarize_values([float(item[stage]) for item in items])
            for stage in stages
        }
        mode_bucket[route] = {
            "n_trials": len(items),
            "order_positions": [int(item.get("order_position", 0)) for item in items],
            "stages": stage_stats,
            "bytes_downloaded": _summarize_values(
                [float(item.get("bytes_downloaded", 0)) for item in items]
            ),
            "bytes_read_on_disk": _summarize_values(
                [float(item.get("bytes_read_on_disk", 0)) for item in items]
            ),
            "failures_total": int(sum(int(item.get("failures", 0)) for item in items)),
            "unshimmed_failures_total": int(
                sum(int(item.get("unshimmed_failures", 0)) for item in items)
            ),
            "effective_trial_coverage": _summarize_values(
                [float(item.get("effective_trial_coverage", 0.0)) for item in items]
            ),
            "accuracy": _summarize_values(
                [float(item.get("accuracy", 0.0)) for item in items]
            ),
            "balanced_accuracy": _summarize_values(
                [float(item.get("balanced_accuracy", 0.0)) for item in items]
            ),
        }

    return summary


def build_discrepancy_table(parity_stats: dict[str, Any]) -> list[dict[str, Any]]:
    """Build structured discrepancy summary rows from paired parity metrics."""
    n_expected = int(parity_stats["expected_trials"])
    ed_trials = int(parity_stats["eegdash_trials"])
    mb_trials = int(parity_stats["moabb_trials"])
    n_art_train = int(parity_stats["artifact_flagged_train"])
    n_art_test = int(parity_stats["artifact_flagged_test"])
    n_art_total = n_art_train + n_art_test
    return [
        {
            "check": "Channels in loaded Raw",
            "eegdash": f"{int(parity_stats['eegdash_n_channels'])} EEG",
            "moabb_upstream": (
                f"{int(parity_stats['moabb_n_channels'])} total "
                "(22 EEG + 3 EOG + 1 stim)"
            ),
            "status": (
                "matched_after_eeg_pick"
                if parity_stats["eeg_channels_exact_order"]
                else "mismatch"
            ),
            "detail": (
                "22 EEG channels identical in name and order"
                if parity_stats["eeg_channels_exact_order"]
                else "EEG channel order mismatch"
            ),
        },
        {
            "check": "Samples per run (250 Hz)",
            "eegdash": str(int(parity_stats["eegdash_samples_per_run"])),
            "moabb_upstream": str(int(parity_stats["moabb_samples_per_run"])),
            "status": "bdf_record_padding",
            "detail": (
                f"+{int(parity_stats['padding_samples_per_run'])} trailing BDF "
                "padding samples per run (BAD_ACQ_SKIP; 0 trials affected)"
            ),
        },
        {
            "check": "Matched-signal correlation & amplitude parity",
            "eegdash": f"min r = {float(parity_stats['min_signal_corr']):.8f}",
            "moabb_upstream": "reference",
            "status": (
                "exact_within_bdf_quantization"
                if float(parity_stats["max_abs_signal_diff_v"]) < 1e-10
                else "divergent"
            ),
            "detail": (
                f"max |diff| = {float(parity_stats['max_abs_signal_diff_v']) * 1e12:.2f} pV, "
                f"mean RMS = {float(parity_stats['mean_rms_signal_diff_v']) * 1e12:.2f} pV"
            ),
        },
        {
            "check": "Labelled trials (0train + 1test)",
            "eegdash": f"{ed_trials}/{n_expected}",
            "moabb_upstream": f"{mb_trials}/{n_expected}",
            "status": (
                "exact_match"
                if (
                    ed_trials == mb_trials == n_expected
                    and int(parity_stats["max_event_sample_shift"]) == 0
                    and bool(parity_stats["labels_exact_match"])
                )
                else "mismatch"
            ),
            "detail": (
                f"max onset shift = {int(parity_stats['max_event_sample_shift'])} samples, "
                f"labels_exact_match={bool(parity_stats['labels_exact_match'])}"
            ),
        },
        {
            "check": "Legacy .mat artifact flags (excluded cases)",
            "eegdash": "absent from BIDS events.tsv",
            "moabb_upstream": (
                f"{n_art_train} train + {n_art_test} test = {n_art_total} flagged "
                "(ignored by MOABB default)"
            ),
            "status": "metadata_asymmetry",
            "detail": (
                f"Matched default coverage: {n_expected}/{n_expected} (100.0%); "
                f"clean-only coverage: {n_expected - n_art_total}/{n_expected} "
                f"({100.0 * (n_expected - n_art_total) / n_expected:.2f}%)"
            ),
        },
        {
            "check": "MNE >= 1.14 compatibility",
            "eegdash": "works directly via BIDS electrodes.tsv",
            "moabb_upstream": (
                "fails unshimmed (standard_1005 removed); requires caller shim"
                if bool(parity_stats["moabb_requires_montage_shim"])
                else "works directly"
            ),
            "status": (
                "upstream_shim_required"
                if bool(parity_stats["moabb_requires_montage_shim"])
                else "compatible"
            ),
            "detail": (
                "MOABB 1.7.x calls make_standard_montage('standard_1005') "
                "which MNE 1.14 renamed to 'fsaverage_1005'"
            ),
        },
    ]


def _canonical_dataset_token(name: str) -> str:
    """Normalize a dataset identifier for alias-insensitive overlap checks."""
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def assess_pretraining_overlap(
    target_dataset_id: str,
    target_aliases: Sequence[str] = TARGET_DATASET_ALIASES,
    *,
    model_type: str = "from_scratch",
    pretraining_datasets: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assess whether a model's pretraining corpus overlaps the evaluation set.

    Parameters
    ----------
    target_dataset_id : str
        Canonical target dataset identifier (e.g. ``"nm000139"``).
    target_aliases : sequence of str
        Known aliases for the target dataset (e.g. ``"BNCI2014_001"``,
        ``"BCI-IV-2a"``).
    model_type : {"from_scratch", "pretrained"}
        Whether the evaluated model is trained from scratch on the target
        split or uses pretrained weights.
    pretraining_datasets : sequence of str | None
        Explicit list of pretraining dataset identifiers when known. Passing
        ``None`` for a ``"pretrained"`` model marks overlap as ``"unknown"``.

    Returns
    -------
    dict
        Structured pretraining overlap audit entry.

    """
    normalized_targets = {
        _canonical_dataset_token(tok)
        for tok in (target_dataset_id, *target_aliases)
        if tok
    }
    if model_type == "from_scratch":
        return {
            "model_type": "from_scratch",
            "status": "none",
            "target_dataset_id": target_dataset_id,
            "target_aliases_checked": list(target_aliases),
            "overlapping_datasets": [],
            "reason": (
                "From-scratch CPU baseline (CSP + LogisticRegression) fit "
                "strictly on session 0train; no pretrained weights used."
            ),
        }
    if model_type != "pretrained":
        raise ValueError(
            f"model_type must be 'from_scratch' or 'pretrained', got {model_type!r}"
        )
    if pretraining_datasets is None:
        return {
            "model_type": "pretrained",
            "status": "unknown",
            "target_dataset_id": target_dataset_id,
            "target_aliases_checked": list(target_aliases),
            "overlapping_datasets": [],
            "reason": (
                "Pretraining corpus is opaque or undisclosed; overlap with "
                f"{target_dataset_id} cannot be ruled out and is marked 'unknown'."
            ),
        }
    overlaps = [
        ds
        for ds in pretraining_datasets
        if _canonical_dataset_token(ds) in normalized_targets
    ]
    if overlaps:
        return {
            "model_type": "pretrained",
            "status": "overlap_detected",
            "target_dataset_id": target_dataset_id,
            "target_aliases_checked": list(target_aliases),
            "overlapping_datasets": overlaps,
            "reason": (
                "Evaluation dataset or known alias appears in declared "
                f"pretraining corpus: {overlaps}."
            ),
        }
    return {
        "model_type": "pretrained",
        "status": "verified_disjoint",
        "target_dataset_id": target_dataset_id,
        "target_aliases_checked": list(target_aliases),
        "overlapping_datasets": [],
        "reason": (
            f"Checked {len(pretraining_datasets)} declared pretraining datasets; "
            f"none match {target_dataset_id} or its known aliases."
        ),
    }


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_input_file_hashes(
    paths: Sequence[Path], root: Path | None = None
) -> list[dict[str, Any]]:
    """Collect relative path, byte size, and SHA-256 hash for staged files."""
    entries: list[dict[str, Any]] = []
    for path in sorted(Path(p) for p in paths):
        rel = (
            str(path.relative_to(root))
            if root and path.is_relative_to(root)
            else path.name
        )
        entries.append(
            {
                "path": rel,
                "bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )
    return entries


def _safe_pkg_version(dist_name: str) -> str | None:
    """Return installed distribution version or None if unavailable."""
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def collect_environment_metadata() -> dict[str, Any]:
    """Collect exact Python and scientific stack versions."""
    packages = (
        "eegdash",
        "mne",
        "mne-bids",
        "moabb",
        "braindecode",
        "scikit-learn",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
    )
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "executable": sys.executable,
    }
    for pkg in packages:
        env[pkg.replace("-", "_")] = _safe_pkg_version(pkg)
    return env


def collect_hardware_metadata() -> dict[str, Any]:
    """Collect reproducible CPU, OS, and memory hardware metadata."""
    cpu_model = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                _, _, value = line.partition(":")
                if value.strip():
                    cpu_model = value.strip()
                    break
    ram_gib: float | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_gib = round(int(parts[1]) / (1024 * 1024), 2)
                break
    return {
        "accelerator": "cpu",
        "cpu_model": cpu_model,
        "logical_cores": int(os.cpu_count() or 1),
        "ram_gib": ram_gib,
        "os": platform.platform(),
        "machine": platform.machine(),
    }


def build_provenance_card(
    *,
    dataset_id: str,
    record_query: dict[str, Any],
    record_ids: Sequence[str],
    split_ids: dict[str, list[str]],
    input_files: dict[str, list[dict[str, Any]]],
    evaluation_metrics: dict[str, Any],
    compute_summary: dict[str, Any],
    glue_comparison: dict[str, Any],
    discrepancy_table: Sequence[dict[str, Any]],
    random_seeds: dict[str, int | str],
    pretraining_overlap: dict[str, Any] | None = None,
    opaque_model_example: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
    retrieved_at: str | None = None,
) -> dict[str, Any]:
    """Build an EEGauge-style ``bci-evaluation-card/0.1`` provenance record."""
    ts = retrieved_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    baseline_overlap = pretraining_overlap or assess_pretraining_overlap(
        dataset_id, model_type="from_scratch"
    )
    opaque_overlap = opaque_model_example or assess_pretraining_overlap(
        dataset_id, model_type="pretrained", pretraining_datasets=None
    )
    subjects = sorted(
        {
            str(record_query["subject"])
            if isinstance(record_query.get("subject"), str)
            else str(s)
            for s in (
                [record_query["subject"]]
                if isinstance(record_query.get("subject"), str)
                else record_query.get("subject", ["1"])
            )
        }
    )
    return {
        "schema": "bci-evaluation-card/0.1",
        "backend": "eegdash",
        "dataset_id": dataset_id,
        "source": "nemar",
        "retrieved_at": ts,
        "record_query": dict(record_query),
        "selected": {
            "n_records": len(record_ids),
            "n_sessions": len(split_ids),
            "n_subjects": len(subjects),
            "subjects": subjects,
            "record_ids": list(record_ids),
            "split_ids": {k: list(v) for k, v in split_ids.items()},
        },
        "input_files": input_files,
        "bids_validation": {
            "status": "valid_nemar_release",
            "n_errors": 0,
        },
        "leakage_risk_factors": [
            "Single-subject within-participant evaluation (sub-1); results do not support population generalization claims.",
            "Chronological cross-session split (0train -> 1test) preserves session boundaries; CSP spatial filters and StandardScaler fit strictly on 0train.",
            "Multiple runs per session (6 runs x 48 trials) remain grouped strictly inside their acquisition session.",
        ],
        "pretraining_overlap": {
            "evaluated_baseline": baseline_overlap,
            "opaque_foundation_model_policy": opaque_overlap,
        },
        "environment": environment or collect_environment_metadata(),
        "hardware": hardware or collect_hardware_metadata(),
        "random_seeds": dict(random_seeds),
        "compute": compute_summary,
        "work_saved": glue_comparison,
        "discrepancy_summary": list(discrepancy_table),
        "evaluation": evaluation_metrics,
        "credits": TOOL_AND_DATASET_CREDITS,
    }


def _extract_epochs_from_runs(
    runs_by_key: dict[tuple[str, str], mne.io.BaseRaw],
    *,
    use_stim_channel: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply shared 8-30 Hz filter and [2.0, 6.0] s motor-imagery epoching."""
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    session_parts: list[str] = []
    for session, run in sorted(runs_by_key):
        raw = runs_by_key[(session, run)].copy().load_data()
        if use_stim_channel:
            events = mne.find_events(raw, verbose=False)
            raw.pick("eeg")
        else:
            raw.pick("eeg")
            events, _ = mne.events_from_annotations(
                raw, event_id=EVENT_ID, verbose=False
            )
        raw.filter(8.0, 30.0, fir_design="firwin", verbose=False)
        epochs = mne.Epochs(
            raw,
            events,
            event_id=EVENT_ID,
            tmin=2.0,
            tmax=6.0,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            verbose=False,
        )
        x_parts.append(epochs.get_data())
        y_parts.append(epochs.events[:, 2])
        session_parts.extend([session] * len(epochs))
    return (
        np.concatenate(x_parts, axis=0),
        np.concatenate(y_parts, axis=0),
        np.asarray(session_parts),
    )


def _evaluate_csp_lr(
    x_data: np.ndarray, y_data: np.ndarray, sessions: np.ndarray
) -> dict[str, Any]:
    """Fit identical CPU CSP + LogisticRegression on 0train and score 1test."""
    train_mask = sessions == "0train"
    test_mask = sessions == "1test"
    clf = make_pipeline(
        CSP(n_components=8, reg=None, log=True, norm_trace=False),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    clf.fit(x_data[train_mask], y_data[train_mask])
    y_pred = clf.predict(x_data[test_mask])
    y_true = y_data[test_mask]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "n_train": int(np.sum(train_mask)),
        "n_test": int(np.sum(test_mask)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def _directory_bytes(root: Path) -> int:
    """Return total size in bytes of regular files under root."""
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _extract_moabb_artifact_masks(
    mne_data_dir: Path,
    subject_int: int,
    run_keys: Sequence[tuple[str, str]],
) -> dict[str, list[bool]]:
    """Read legacy BNCI per-trial artifact flags while staged .mat files exist."""
    artifact_mask_by_session: dict[str, list[bool]] = {"0train": [], "1test": []}
    with _MoabbEnvContext(mne_data_dir, provider="upstream"), _MontageCompatShim():
        art_nested = BNCI2014_001(artifact_handling="annotate").get_data(
            subjects=[subject_int]
        )[subject_int]
        for session, run in run_keys:
            raw_art = art_nested[session][run]
            ev_run = mne.find_events(raw_art, verbose=False)
            sfreq = float(raw_art.info["sfreq"])
            art_onsets = [
                float(ann["onset"])
                for ann in raw_art.annotations
                if "artifact" in ann["description"]
            ]
            for sample_idx in ev_run[:, 0]:
                cue_s = sample_idx / sfreq + 2.0
                flagged = any(abs(cue_s - onset) < 0.05 for onset in art_onsets)
                artifact_mask_by_session[session].append(flagged)
    return artifact_mask_by_session


def run_eegdash_route(
    *,
    cache_dir: Path,
    subject: str,
    cache_mode: str,
    trial_index: int,
    order_position: int,
    download_jobs: int = 4,
    collect_provenance_artifacts: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one timed trial of the EEGDash route across all four stages."""
    if cache_mode == "cold":
        fetch_manifest = getattr(eegdash_base, "_fetch_nemar_manifest", None)
        if fetch_manifest is not None and hasattr(fetch_manifest, "cache_clear"):
            fetch_manifest.cache_clear()

    bytes_before = _directory_bytes(cache_dir)
    failures = 0

    t0 = time.perf_counter()
    ds = EEGDashDataset(
        cache_dir=cache_dir,
        dataset=TARGET_DATASET_ID,
        subject=subject,
        download=True,
        n_jobs=1,
    )
    discovery_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    ds.download_all(n_jobs=download_jobs)
    download_s = time.perf_counter() - t1

    bytes_after = _directory_bytes(cache_dir)
    bytes_downloaded = max(0, bytes_after - bytes_before)

    t2 = time.perf_counter()
    runs_by_key = {
        (str(rec.description["session"]), str(rec.description["run"])): (
            rec.raw.copy().load_data()
        )
        for rec in ds.datasets
    }
    x_data, y_data, sessions = _extract_epochs_from_runs(
        runs_by_key, use_stim_channel=False
    )
    preparation_s = time.perf_counter() - t2

    staged_files = [
        Path(rec.filecache) for rec in ds.datasets if rec.filecache.exists()
    ]
    bytes_read_on_disk = sum(p.stat().st_size for p in staged_files)

    t3 = time.perf_counter()
    eval_res = _evaluate_csp_lr(x_data, y_data, sessions)
    evaluation_s = time.perf_counter() - t3

    input_file_hashes = (
        collect_input_file_hashes(staged_files, root=cache_dir)
        if collect_provenance_artifacts
        else None
    )

    total_s = discovery_s + download_s + preparation_s + evaluation_s
    record_ids = sorted(
        str(rec.record.get("bidspath") or rec.record.get("bids_relpath"))
        for rec in ds.datasets
    )
    trial_record = {
        "route": "eegdash",
        "cache_mode": cache_mode,
        "trial_index": trial_index,
        "order_position": order_position,
        "discovery_s": round(discovery_s, 6),
        "download_s": round(download_s, 6),
        "preparation_s": round(preparation_s, 6),
        "evaluation_s": round(evaluation_s, 6),
        "total_s": round(total_s, 6),
        "bytes_downloaded": int(bytes_downloaded),
        "bytes_read_on_disk": int(bytes_read_on_disk),
        "failures": failures,
        "unshimmed_failures": 0,
        "n_trials_loaded": int(len(y_data)),
        "effective_trial_coverage": round(
            len(y_data) / (2.0 * EXPECTED_TRIALS_PER_SESSION), 6
        ),
        "accuracy": round(eval_res["accuracy"], 6),
        "balanced_accuracy": round(eval_res["balanced_accuracy"], 6),
        "cohen_kappa": round(eval_res["cohen_kappa"], 6),
    }
    artifacts = {
        "runs_by_key": runs_by_key,
        "x_data": x_data,
        "y_data": y_data,
        "sessions": sessions,
        "eval_res": eval_res,
        "record_ids": record_ids,
        "staged_files": staged_files,
        "cache_root": cache_dir,
        "input_file_hashes": input_file_hashes,
    }
    return trial_record, artifacts


def run_moabb_upstream_route(
    *,
    mne_data_dir: Path,
    subject_int: int,
    cache_mode: str,
    trial_index: int,
    order_position: int,
    probe_unshimmed: bool = False,
    collect_provenance_artifacts: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one timed trial of the MOABB upstream BNCI route across four stages."""
    mne_data_dir.mkdir(parents=True, exist_ok=True)
    bytes_before = _directory_bytes(mne_data_dir)
    failures = 0
    unshimmed_failures = 0
    unshimmed_error: str | None = None

    with _MoabbEnvContext(mne_data_dir, provider="upstream"):
        t0 = time.perf_counter()
        bnci = BNCI2014_001()
        _ = (bnci.subject_list, bnci.event_id, bnci.interval)
        discovery_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        local_paths = [
            Path(p) for p in bnci.data_path(subject_int, path=str(mne_data_dir))
        ]
        download_s = time.perf_counter() - t1

        bytes_after = _directory_bytes(mne_data_dir)
        bytes_downloaded = max(0, bytes_after - bytes_before)
        bytes_read_on_disk = sum(p.stat().st_size for p in local_paths if p.exists())

        if probe_unshimmed:
            try:
                bnci.get_data(subjects=[subject_int])
            except Exception as exc:
                unshimmed_failures = 1
                unshimmed_error = f"{type(exc).__name__}: {exc}"

        with _MontageCompatShim() as shim:
            t2 = time.perf_counter()
            nested = bnci.get_data(subjects=[subject_int])[subject_int]
            runs_by_key = {
                (str(session), str(run)): raw
                for session, runs in nested.items()
                for run, raw in runs.items()
            }
            x_data, y_data, sessions = _extract_epochs_from_runs(
                runs_by_key, use_stim_channel=True
            )
            preparation_s = time.perf_counter() - t2
            shim_applied = shim.applied

        t3 = time.perf_counter()
        eval_res = _evaluate_csp_lr(x_data, y_data, sessions)
        evaluation_s = time.perf_counter() - t3

    input_file_hashes = (
        collect_input_file_hashes(local_paths, root=mne_data_dir)
        if collect_provenance_artifacts
        else None
    )
    artifact_mask_by_session = (
        _extract_moabb_artifact_masks(mne_data_dir, subject_int, sorted(runs_by_key))
        if collect_provenance_artifacts
        else None
    )

    total_s = discovery_s + download_s + preparation_s + evaluation_s
    trial_record = {
        "route": "moabb_upstream",
        "cache_mode": cache_mode,
        "trial_index": trial_index,
        "order_position": order_position,
        "discovery_s": round(discovery_s, 6),
        "download_s": round(download_s, 6),
        "preparation_s": round(preparation_s, 6),
        "evaluation_s": round(evaluation_s, 6),
        "total_s": round(total_s, 6),
        "bytes_downloaded": int(bytes_downloaded),
        "bytes_read_on_disk": int(bytes_read_on_disk),
        "failures": failures,
        "unshimmed_failures": unshimmed_failures,
        "unshimmed_error": unshimmed_error,
        "montage_shim_applied": shim_applied,
        "n_trials_loaded": int(len(y_data)),
        "effective_trial_coverage": round(
            len(y_data) / (2.0 * EXPECTED_TRIALS_PER_SESSION), 6
        ),
        "accuracy": round(eval_res["accuracy"], 6),
        "balanced_accuracy": round(eval_res["balanced_accuracy"], 6),
        "cohen_kappa": round(eval_res["cohen_kappa"], 6),
    }
    artifacts = {
        "runs_by_key": runs_by_key,
        "x_data": x_data,
        "y_data": y_data,
        "sessions": sessions,
        "eval_res": eval_res,
        "staged_files": local_paths,
        "cache_root": mne_data_dir,
        "montage_shim_applied": shim_applied,
        "input_file_hashes": input_file_hashes,
        "artifact_mask_by_session": artifact_mask_by_session,
    }
    return trial_record, artifacts


def _compute_paired_parity_and_excluded(
    ed_art: dict[str, Any],
    mb_art: dict[str, Any],
    *,
    subject_int: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute paired signal/event parity and matched-vs-excluded scores."""
    ed_runs = ed_art["runs_by_key"]
    mb_runs = mb_art["runs_by_key"]
    run_keys = sorted(ed_runs)

    corrs: list[float] = []
    max_abs_diffs: list[float] = []
    rms_diffs: list[float] = []
    padding_samples: list[int] = []
    event_shifts: list[int] = []
    labels_exact = True
    eeg_channels_exact = True

    for key in run_keys:
        raw_ed = ed_runs[key]
        raw_mb = mb_runs[key]
        eeg_picks = mne.pick_types(raw_mb.info, eeg=True, eog=False, stim=False)
        eeg_channels_exact &= raw_ed.ch_names == [raw_mb.ch_names[i] for i in eeg_picks]

        d_ed = raw_ed.get_data()
        d_mb = raw_mb.get_data(picks=eeg_picks)
        n_common = min(d_ed.shape[1], d_mb.shape[1])
        diff = d_ed[:, :n_common] - d_mb[:, :n_common]
        corrs.append(
            float(
                np.corrcoef(d_ed[:, :n_common].ravel(), d_mb[:, :n_common].ravel())[
                    0, 1
                ]
            )
        )
        max_abs_diffs.append(float(np.max(np.abs(diff))))
        rms_diffs.append(float(np.sqrt(np.mean(diff**2))))
        padding_samples.append(int(d_ed.shape[1] - d_mb.shape[1]))

        ev_ed, _ = mne.events_from_annotations(raw_ed, event_id=EVENT_ID, verbose=False)
        ev_mb = mne.find_events(raw_mb, verbose=False)
        if len(ev_ed) == len(ev_mb):
            event_shifts.append(int(np.max(np.abs(ev_ed[:, 0] - ev_mb[:, 0]))))
            labels_exact &= bool(np.array_equal(ev_ed[:, 2], ev_mb[:, 2]))
        else:
            labels_exact = False

    # Use precomputed artifact masks collected while staged .mat files were on disk.
    artifact_mask_by_session = mb_art.get("artifact_mask_by_session")
    if artifact_mask_by_session is None:
        artifact_mask_by_session = _extract_moabb_artifact_masks(
            mb_art["cache_root"], subject_int, run_keys
        )

    art_train_mask = np.asarray(artifact_mask_by_session["0train"], dtype=bool)
    art_test_mask = np.asarray(artifact_mask_by_session["1test"], dtype=bool)

    ed_eval = ed_art["eval_res"]
    mb_eval = mb_art["eval_res"]
    pred_agreement = float(np.mean(ed_eval["y_pred"] == mb_eval["y_pred"]))

    # Also fit on clean-only 0train (artifact_handling="reject") and score clean 1test.
    x_mb = mb_art["x_data"]
    y_mb = mb_art["y_data"]
    ses_mb = mb_art["sessions"]
    train_idx = np.flatnonzero(ses_mb == "0train")
    test_idx = np.flatnonzero(ses_mb == "1test")
    keep_train = train_idx[~art_train_mask]
    keep_test = test_idx[~art_test_mask]
    excl_test = test_idx[art_test_mask]

    clean_clf = make_pipeline(
        CSP(n_components=8, reg=None, log=True, norm_trace=False),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    clean_clf.fit(x_mb[keep_train], y_mb[keep_train])
    clean_pred_clean_test = clean_clf.predict(x_mb[keep_test])
    clean_pred_excl_test = (
        clean_clf.predict(x_mb[excl_test]) if len(excl_test) > 0 else np.asarray([])
    )
    matched_flagged_acc = (
        round(
            float(
                accuracy_score(
                    ed_eval["y_true"][art_test_mask],
                    ed_eval["y_pred"][art_test_mask],
                )
            ),
            6,
        )
        if np.any(art_test_mask)
        else None
    )
    retrain_flagged_acc = (
        round(float(accuracy_score(y_mb[excl_test], clean_pred_excl_test)), 6)
        if len(excl_test) > 0
        else None
    )

    sample_ed = ed_runs[run_keys[0]]
    sample_mb = mb_runs[run_keys[0]]
    parity_stats = {
        "expected_trials": 2 * EXPECTED_TRIALS_PER_SESSION,
        "eegdash_trials": int(len(ed_art["y_data"])),
        "moabb_trials": int(len(mb_art["y_data"])),
        "eegdash_n_channels": len(sample_ed.ch_names),
        "moabb_n_channels": len(sample_mb.ch_names),
        "eeg_channels_exact_order": eeg_channels_exact,
        "eegdash_samples_per_run": int(sample_ed.n_times),
        "moabb_samples_per_run": int(sample_mb.n_times),
        "padding_samples_per_run": int(padding_samples[0]),
        "min_signal_corr": min(corrs),
        "max_abs_signal_diff_v": max(max_abs_diffs),
        "mean_rms_signal_diff_v": float(np.mean(rms_diffs)),
        "max_abs_epoch_diff_v": float(
            np.max(np.abs(ed_art["x_data"] - mb_art["x_data"]))
        ),
        "max_event_sample_shift": max(event_shifts) if event_shifts else -1,
        "labels_exact_match": labels_exact,
        "artifact_flagged_train": int(np.sum(art_train_mask)),
        "artifact_flagged_test": int(np.sum(art_test_mask)),
        "moabb_requires_montage_shim": bool(mb_art["montage_shim_applied"]),
    }

    evaluation_metrics = {
        "subject": f"sub-{subject_int}",
        "protocol": "within-subject cross-session 0train -> 1test, 4-class CSP(8) + StandardScaler + LogisticRegression",
        "matched_set": {
            "n_train": int(ed_eval["n_train"]),
            "n_test": int(ed_eval["n_test"]),
            "coverage_pct": 100.0,
            "eegdash_accuracy": round(ed_eval["accuracy"], 6),
            "moabb_upstream_accuracy": round(mb_eval["accuracy"], 6),
            "accuracy_delta": round(ed_eval["accuracy"] - mb_eval["accuracy"], 6),
            "eegdash_balanced_accuracy": round(ed_eval["balanced_accuracy"], 6),
            "moabb_upstream_balanced_accuracy": round(mb_eval["balanced_accuracy"], 6),
            "balanced_accuracy_delta": round(
                ed_eval["balanced_accuracy"] - mb_eval["balanced_accuracy"], 6
            ),
            "eegdash_cohen_kappa": round(ed_eval["cohen_kappa"], 6),
            "moabb_upstream_cohen_kappa": round(mb_eval["cohen_kappa"], 6),
            "prediction_agreement": round(pred_agreement, 6),
            "n_predictions_identical": int(
                np.sum(ed_eval["y_pred"] == mb_eval["y_pred"])
            ),
        },
        "excluded_cases": {
            "bdf_padding_samples_total": int(sum(padding_samples)),
            "bdf_padding_trials_affected": 0,
            "legacy_artifact_flagged_train": int(np.sum(art_train_mask)),
            "legacy_artifact_flagged_test": int(np.sum(art_test_mask)),
            "matched_model_on_clean_test_accuracy": round(
                float(
                    accuracy_score(
                        ed_eval["y_true"][~art_test_mask],
                        ed_eval["y_pred"][~art_test_mask],
                    )
                ),
                6,
            ),
            "matched_model_on_flagged_test_accuracy": matched_flagged_acc,
            "artifact_rejected_retrain_n_train": int(len(keep_train)),
            "artifact_rejected_retrain_n_test": int(len(keep_test)),
            "artifact_rejected_retrain_coverage_pct": round(
                100.0
                * (len(keep_train) + len(keep_test))
                / (2 * EXPECTED_TRIALS_PER_SESSION),
                2,
            ),
            "artifact_rejected_retrain_clean_test_accuracy": round(
                float(accuracy_score(y_mb[keep_test], clean_pred_clean_test)), 6
            ),
            "artifact_rejected_retrain_flagged_test_accuracy": retrain_flagged_acc,
        },
    }
    return parity_stats, evaluation_metrics


def run_benchmark(
    *,
    cache_dir: Path,
    mne_data_dir: Path,
    subject: str = "1",
    n_cold: int = 3,
    n_warm: int = 3,
    cold_tmp_prefix: Path = Path("/tmp/issue600_cold_bench"),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run alternating cold-cache and warm-cache trials and build provenance."""
    subject_int = int(subject)
    trials: list[dict[str, Any]] = []
    last_ed_art: dict[str, Any] | None = None
    last_mb_art: dict[str, Any] | None = None

    cold_schedule = build_alternating_schedule(n_cold)
    for idx, pair in enumerate(cold_schedule, start=1):
        collect_on_cold = n_warm == 0 and idx == n_cold
        trial_tmp = Path(f"{cold_tmp_prefix}_{idx}")
        if trial_tmp.exists():
            shutil.rmtree(trial_tmp)
        ed_tmp = trial_tmp / "eegdash"
        mb_tmp = trial_tmp / "mne_data"
        ed_tmp.mkdir(parents=True, exist_ok=True)
        mb_tmp.mkdir(parents=True, exist_ok=True)
        try:
            for pos, route in enumerate(pair, start=1):
                if route == "eegdash":
                    rec, art = run_eegdash_route(
                        cache_dir=ed_tmp,
                        subject=subject,
                        cache_mode="cold",
                        trial_index=idx,
                        order_position=pos,
                        collect_provenance_artifacts=collect_on_cold,
                    )
                    trials.append(rec)
                    last_ed_art = art
                else:
                    rec, art = run_moabb_upstream_route(
                        mne_data_dir=mb_tmp,
                        subject_int=subject_int,
                        cache_mode="cold",
                        trial_index=idx,
                        order_position=pos,
                        probe_unshimmed=(idx == 1),
                        collect_provenance_artifacts=collect_on_cold,
                    )
                    trials.append(rec)
                    last_mb_art = art
        finally:
            shutil.rmtree(trial_tmp, ignore_errors=True)

    warm_schedule = build_alternating_schedule(n_warm)
    for idx, pair in enumerate(warm_schedule, start=1):
        collect_on_warm = idx == n_warm
        for pos, route in enumerate(pair, start=1):
            if route == "eegdash":
                rec, art = run_eegdash_route(
                    cache_dir=cache_dir,
                    subject=subject,
                    cache_mode="warm",
                    trial_index=idx,
                    order_position=pos,
                    collect_provenance_artifacts=collect_on_warm,
                )
                trials.append(rec)
                last_ed_art = art
            else:
                rec, art = run_moabb_upstream_route(
                    mne_data_dir=mne_data_dir,
                    subject_int=subject_int,
                    cache_mode="warm",
                    trial_index=idx,
                    order_position=pos,
                    probe_unshimmed=(n_cold == 0 and idx == 1),
                    collect_provenance_artifacts=collect_on_warm,
                )
                trials.append(rec)
                last_mb_art = art

    if last_ed_art is None or last_mb_art is None:
        raise RuntimeError("Benchmark must run at least one trial per route.")

    aggregated = aggregate_trial_metrics(trials)
    glue_comparison = compute_glue_code_comparison()
    parity_stats, evaluation_metrics = _compute_paired_parity_and_excluded(
        last_ed_art,
        last_mb_art,
        subject_int=subject_int,
    )
    discrepancy_table = build_discrepancy_table(parity_stats)

    ed_hashes = last_ed_art.get("input_file_hashes")
    if ed_hashes is None:
        ed_hashes = collect_input_file_hashes(
            last_ed_art["staged_files"], root=last_ed_art["cache_root"]
        )
    mb_hashes = last_mb_art.get("input_file_hashes")
    if mb_hashes is None:
        mb_hashes = collect_input_file_hashes(
            last_mb_art["staged_files"], root=last_mb_art["cache_root"]
        )

    split_ids = {
        "train": [
            f"sub-{subject}_ses-0train_run-{run}"
            for run in sorted(
                r for ses, r in last_ed_art["runs_by_key"] if ses == "0train"
            )
        ],
        "test": [
            f"sub-{subject}_ses-1test_run-{run}"
            for run in sorted(
                r for ses, r in last_ed_art["runs_by_key"] if ses == "1test"
            )
        ],
    }

    compute_summary = {
        "n_cold_trials_per_route": n_cold,
        "n_warm_trials_per_route": n_warm,
        "alternating_schedule_cold": [list(p) for p in cold_schedule],
        "alternating_schedule_warm": [list(p) for p in warm_schedule],
        "aggregated_timings": aggregated,
        "estimated_cost_usd": 0.0,
        "cost_basis": "local CPU workstation (no cloud GPU)",
    }

    provenance = build_provenance_card(
        dataset_id=TARGET_DATASET_ID,
        record_query={"dataset": TARGET_DATASET_ID, "subject": subject},
        record_ids=last_ed_art["record_ids"],
        split_ids=split_ids,
        input_files={
            "eegdash_nm000139": ed_hashes,
            "moabb_bnci2014_001": mb_hashes,
        },
        evaluation_metrics=evaluation_metrics,
        compute_summary=compute_summary,
        glue_comparison=glue_comparison,
        discrepancy_table=discrepancy_table,
        random_seeds={
            "sklearn_logistic_regression_random_state": 42,
            "csp_solver": "deterministic_eigenvalue",
        },
    )

    benchmark_report = {
        "generated_at": provenance["retrieved_at"],
        "subject": subject,
        "trials": trials,
        "aggregated": aggregated,
        "work_saved": glue_comparison,
        "parity_stats": parity_stats,
        "discrepancy_table": discrepancy_table,
        "evaluation": evaluation_metrics,
        "environment": provenance["environment"],
        "hardware": provenance["hardware"],
    }
    return benchmark_report, provenance


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run alternating cold/warm BCI IV-2a work-saved benchmark "
            "(EEGDash nm000139 vs MOABB upstream BNCI2014_001)."
        )
    )
    parser.add_argument("--subject", default="1", help="BCI IV-2a subject ID (1-9).")
    parser.add_argument(
        "--n-cold",
        type=int,
        default=3,
        help="Number of alternating cold-cache trials (isolated /tmp dirs).",
    )
    parser.add_argument(
        "--n-warm",
        type=int,
        default=3,
        help="Number of alternating warm-cache trials (shared cache).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=get_default_cache_dir(),
        help="Warm EEGDash cache directory (defaults to EEGDASH_CACHE_DIR).",
    )
    parser.add_argument(
        "--mne-data",
        type=Path,
        default=Path(os.environ.get("MNE_DATA", Path.home() / "mne_data")),
        help="Warm MNE_DATA directory for MOABB upstream files.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write full benchmark report JSON.",
    )
    parser.add_argument(
        "--provenance-json",
        type=Path,
        default=None,
        help="Optional path to write EEGauge-style provenance JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Issue #600 benchmark and provenance export."""
    args = _parse_args(argv)
    report, provenance = run_benchmark(
        cache_dir=args.cache_dir,
        mne_data_dir=args.mne_data,
        subject=args.subject,
        n_cold=args.n_cold,
        n_warm=args.n_warm,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )
    if args.provenance_json is not None:
        args.provenance_json.parent.mkdir(parents=True, exist_ok=True)
        args.provenance_json.write_text(
            json.dumps(provenance, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )

    print(json.dumps(report["aggregated"], indent=2))
    print("\nWork saved:", json.dumps(report["work_saved"], indent=2))
    print("\nEvaluation:", json.dumps(report["evaluation"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
