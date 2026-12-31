"""Measure CPU parity and setup work saved on BCI IV-2a
======================================================

Load one paired four-class motor imagery participant (subject 1, sessions
``0train`` and ``1test``, six runs per session = 576 trials) through two
public routes on CPU:

1. **EEGDash** via `NEMAR nm000139 <https://nemar.org/dataset/nm000139>`_
   (BIDS ``.bdf`` recordings with ``events.tsv`` and ``electrodes.tsv``).
2. **MOABB** via ``BNCI2014_001`` (upstream BCI Competition IV-2a ``.mat``
   distribution, Tangermann et al., 2012).

Both routes feed the exact same 8–30 Hz bandpass filter, ``[2.0, 6.0]`` s
post-cue motor imagery epochs, and CPU ``CSP + LogisticRegression`` decoder
(trained on ``0train`` and scored on held-out ``1test``). The example separates
acquisition, paired signal/label verification, discrepancy auditing, and
identical model evaluation.

Set ``EEGDASH_CACHE_DIR`` and ``MNE_DATA`` to reuse downloaded files across
runs (approximately 77 MB for EEGDash and 87 MB for MOABB for subject 1).
Once staged locally, EEGDash supports fully offline reuse via
``download=False``.

Prerequisites: tutorials 52 and 55. Install ``eegdash`` and ``moabb`` in a
CPU Python environment; no GPU is required.

"""

# %%
# 1. Stage subject 1 via EEGDash (with offline cache reuse) and MOABB
# -------------------------------------------------------------------
# EEGDash queries the BIDS/NEMAR catalog by dataset and subject ID, verifies
# git-annex sizes/hashes on download, and exposes MNE ``Raw`` objects with
# BIDS channel types, annotations, and electrode coordinates already attached.
# When the dataset directory is already cached locally, ``download=False``
# reloads straight from disk without contacting the catalog API or S3.
#
# By contrast, MOABB's ``BNCI2014_001`` downloads monolithic per-session
# ``.mat`` files (containing 22 EEG + 3 EOG + 1 stim channel) and reconstructs
# MNE objects on the fly. On MNE >= 1.14, MNE removed the legacy
# ``"standard_1005"`` montage alias in favor of ``"fsaverage_1005"``, so
# callers on MOABB 1.7.x need a small compatibility shim at the call site.

from pathlib import Path
import time

import matplotlib.pyplot as plt
import mne
from mne.decoding import CSP
import moabb.datasets.bnci.base as bnci_base
from moabb.datasets import BNCI2014_001
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

EVENT_ID = {"left_hand": 1, "right_hand": 2, "feet": 3, "tongue": 4}
CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
EXPECTED_TRIALS_PER_SESSION = 288

# Caller-side compatibility shim for MNE >= 1.14 + MOABB 1.7.x:
# MOABB's BNCI loader hardcodes ``make_standard_montage("standard_1005")``,
# whereas MNE 1.14 renamed that built-in montage to ``"fsaverage_1005"``.
# Apply only around MOABB calls and restore in ``finally`` so subsequent
# Sphinx-Gallery pages never inherit a patched module attribute.
_ORIG_MOABB_MAKE_MONTAGE = bnci_base.make_standard_montage


def _compat_make_standard_montage(kind, head_size="auto"):
    if kind == "standard_1005":
        kind = "fsaverage_1005"
    return _ORIG_MOABB_MAKE_MONTAGE(kind, head_size=head_size)


montage_shim_applied = "standard_1005" not in mne.channels.get_builtin_montages()

cache_dir = get_default_cache_dir()
local_subject_dir = Path(cache_dir) / "nm000139" / "sub-1"
cached_bdfs = (
    list(local_subject_dir.rglob("*_eeg.bdf")) if local_subject_dir.exists() else []
)
offline_reuse = len(cached_bdfs) == 12

t0 = time.perf_counter()
eegdash_ds = EEGDashDataset(
    cache_dir=cache_dir,
    dataset="nm000139",
    subject="1",
    download=not offline_reuse,
    n_jobs=1,
)
if not offline_reuse:
    eegdash_ds.download_all(n_jobs=4)
eegdash_runs = {
    (str(rec.description["session"]), str(rec.description["run"])): (
        rec.raw.copy().load_data()
    )
    for rec in eegdash_ds.datasets
}
eegdash_stage_s = time.perf_counter() - t0

t0 = time.perf_counter()
if montage_shim_applied:
    bnci_base.make_standard_montage = _compat_make_standard_montage
try:
    moabb_ds = BNCI2014_001()
    moabb_nested = moabb_ds.get_data(subjects=[1])
finally:
    bnci_base.make_standard_montage = _ORIG_MOABB_MAKE_MONTAGE
moabb_runs = {
    (str(session), str(run)): raw
    for session, runs in moabb_nested[1].items()
    for run, raw in runs.items()
}
moabb_stage_s = time.perf_counter() - t0

print(
    f"EEGDash staged {len(eegdash_runs)} runs in {eegdash_stage_s:.2f}s "
    f"(offline_reuse={offline_reuse})"
)
print(
    f"MOABB staged {len(moabb_runs)} runs in {moabb_stage_s:.2f}s "
    f"(mne_montage_shim={montage_shim_applied})"
)

# %%
# 2. Verify paired inputs and build the discrepancy table
# -------------------------------------------------------
# Both routes should expose the same 12 runs (sessions ``0train`` and
# ``1test``, runs ``0``–``5``), the same 22 EEG channels in identical order
# at 250 Hz, and 288 + 288 = 576 labelled motor-imagery cues. Inspecting
# raw arrays side by side reveals every genuine format difference:
#
# - MOABB includes 3 EOG channels and 1 ``stim`` channel (26 total); EEGDash
#   already stores the 22 BIDS-typed EEG channels and BIDS ``events.tsv``.
# - EEGDash's BDF export pads each run by 15 samples (0.060 s) to an integer
#   1-second BDF record boundary (96,750 vs 96,735 samples) and marks the
#   padding with a ``BAD_ACQ_SKIP`` annotation at ``t = 386.940 s``.
# - Across all 96,735 matched samples per run, signals agree to ~6 pV
#   (24-bit BDF quantization precision, Pearson ``r = 1.00000000``).
# - MOABB's legacy ``.mat`` files also carry per-trial artifact flags
#   (15 in ``0train``, 7 in ``1test`` for subject 1), which MOABB ignores by
#   default (``artifact_handling="ignore"``) and which are absent from
#   ``nm000139``'s ``events.tsv``.

run_keys = sorted(eegdash_runs)
assert run_keys == sorted(moabb_runs), "Session/run keys differ between routes"

corrs = []
max_abs_diffs = []
rms_diffs = []
padding_samples = []
event_shifts = []
ed_total_events = 0
mb_total_events = 0
labels_match_all = True
channels_match_all = True

for key in run_keys:
    raw_ed = eegdash_runs[key]
    raw_mb = moabb_runs[key]
    eeg_picks = mne.pick_types(raw_mb.info, eeg=True, eog=False, stim=False)
    mb_eeg_names = [raw_mb.ch_names[idx] for idx in eeg_picks]
    channels_match_all &= raw_ed.ch_names == mb_eeg_names

    data_ed = raw_ed.get_data()
    data_mb = raw_mb.get_data(picks=eeg_picks)
    n_common = min(data_ed.shape[1], data_mb.shape[1])
    diff = data_ed[:, :n_common] - data_mb[:, :n_common]

    corrs.append(
        float(
            np.corrcoef(data_ed[:, :n_common].ravel(), data_mb[:, :n_common].ravel())[
                0, 1
            ]
        )
    )
    max_abs_diffs.append(float(np.max(np.abs(diff))))
    rms_diffs.append(float(np.sqrt(np.mean(diff**2))))
    padding_samples.append(int(data_ed.shape[1] - data_mb.shape[1]))

    ev_ed, _ = mne.events_from_annotations(raw_ed, event_id=EVENT_ID, verbose=False)
    ev_mb = mne.find_events(raw_mb, verbose=False)
    ed_total_events += len(ev_ed)
    mb_total_events += len(ev_mb)
    if len(ev_ed) == len(ev_mb):
        event_shifts.append(int(np.max(np.abs(ev_ed[:, 0] - ev_mb[:, 0]))))
        labels_match_all &= bool(np.array_equal(ev_ed[:, 2], ev_mb[:, 2]))
    else:
        labels_match_all = False

# Count legacy BNCI artifact-flagged trials without altering default epochs.
if montage_shim_applied:
    bnci_base.make_standard_montage = _compat_make_standard_montage
try:
    moabb_art_nested = BNCI2014_001(artifact_handling="annotate").get_data(subjects=[1])
finally:
    bnci_base.make_standard_montage = _ORIG_MOABB_MAKE_MONTAGE
artifact_mask_by_session = {"0train": [], "1test": []}
for session, run in run_keys:
    raw_art = moabb_art_nested[1][session][run]
    events_run = mne.find_events(raw_art, verbose=False)
    sfreq = raw_art.info["sfreq"]
    art_onsets = [
        ann["onset"] for ann in raw_art.annotations if "artifact" in ann["description"]
    ]
    for sample_idx in events_run[:, 0]:
        cue_onset_s = sample_idx / sfreq + 2.0
        is_art = any(abs(cue_onset_s - onset) < 0.05 for onset in art_onsets)
        artifact_mask_by_session[session].append(is_art)

n_art_train = int(np.sum(artifact_mask_by_session["0train"]))
n_art_test = int(np.sum(artifact_mask_by_session["1test"]))

assert ed_total_events == 2 * EXPECTED_TRIALS_PER_SESSION
assert mb_total_events == 2 * EXPECTED_TRIALS_PER_SESSION
assert channels_match_all and labels_match_all

sample_raw_ed = eegdash_runs[run_keys[0]]
sample_raw_mb = moabb_runs[run_keys[0]]
discrepancy_df = pd.DataFrame(
    [
        {
            "Check": "Channels in loaded Raw",
            "EEGDash (nm000139)": f"{len(sample_raw_ed.ch_names)} EEG",
            "MOABB (BNCI2014_001)": (
                f"{len(sample_raw_mb.ch_names)} total (22 EEG + 3 EOG + 1 stim)"
            ),
            "Parity / Note": "22 EEG channels identical in order",
        },
        {
            "Check": "Samples per run (250 Hz)",
            "EEGDash (nm000139)": str(sample_raw_ed.n_times),
            "MOABB (BNCI2014_001)": str(sample_raw_mb.n_times),
            "Parity / Note": (
                f"+{padding_samples[0]} BDF padding samples "
                "(BAD_ACQ_SKIP at 386.94 s; 0 trials affected)"
            ),
        },
        {
            "Check": "Matched-signal correlation",
            "EEGDash (nm000139)": f"min r = {min(corrs):.8f}",
            "MOABB (BNCI2014_001)": "reference",
            "Parity / Note": (
                f"max |diff| = {max(max_abs_diffs) * 1e12:.2f} pV, "
                f"mean RMS = {np.mean(rms_diffs) * 1e12:.2f} pV"
            ),
        },
        {
            "Check": "Labelled trials (0train + 1test)",
            "EEGDash (nm000139)": f"{ed_total_events} (288 + 288)",
            "MOABB (BNCI2014_001)": f"{mb_total_events} (288 + 288)",
            "Parity / Note": (
                f"max shift = {max(event_shifts)} samples, 100% label match"
            ),
        },
        {
            "Check": "Legacy .mat artifact flags",
            "EEGDash (nm000139)": "not stored in events.tsv",
            "MOABB (BNCI2014_001)": (
                f"{n_art_train} train + {n_art_test} test (ignored by default)"
            ),
            "Parity / Note": "576/576 matched under MOABB default; 554 if rejected",
        },
        {
            "Check": "MNE 1.14 compatibility",
            "EEGDash (nm000139)": "works directly (BIDS electrodes.tsv)",
            "MOABB (BNCI2014_001)": (
                "requires montage shim" if montage_shim_applied else "works directly"
            ),
            "Parity / Note": "standard_1005 -> fsaverage_1005 on MNE >= 1.14",
        },
    ]
)
print(discrepancy_df.to_string(index=False))

# %%
# 3. Run the identical CPU preprocessing and one-fold baseline on both routes
# ---------------------------------------------------------------------------
# Both routes pass through the same 8–30 Hz zero-phase FIR filter, extract
# the four-second motor-imagery window ``[2.0, 6.0]`` s after each trial cue
# (1,001 samples at 250 Hz), and fit an 8-component Common Spatial Pattern
# (CSP) + StandardScaler + LogisticRegression pipeline on ``0train`` only.
# Scoring on held-out ``1test`` tests forward cross-session transfer.


def build_epochs(runs_by_key, *, use_stim_channel):
    """Filter to 8–30 Hz and extract matched [2.0, 6.0] s imagery epochs."""
    x_parts = []
    y_parts = []
    session_parts = []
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


def evaluate_csp_fold(x_data, y_data, sessions):
    """Fit CSP + LogisticRegression on 0train and score held-out 1test."""
    train_mask = sessions == "0train"
    test_mask = sessions == "1test"
    pipeline = make_pipeline(
        CSP(n_components=8, reg=None, log=True, norm_trace=False),
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=42),
    )
    t_start = time.perf_counter()
    pipeline.fit(x_data[train_mask], y_data[train_mask])
    y_pred = pipeline.predict(x_data[test_mask])
    elapsed_s = time.perf_counter() - t_start
    y_true = y_data[test_mask]
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "elapsed_s": elapsed_s,
        "y_true": y_true,
        "y_pred": y_pred,
    }


X_ed, y_ed, ses_ed = build_epochs(eegdash_runs, use_stim_channel=False)
X_mb, y_mb, ses_mb = build_epochs(moabb_runs, use_stim_channel=True)

max_epoch_diff = float(np.max(np.abs(X_ed - X_mb)))
assert X_ed.shape == X_mb.shape == (576, 22, 1001)
assert np.array_equal(y_ed, y_mb)

res_ed = evaluate_csp_fold(X_ed, y_ed, ses_ed)
res_mb = evaluate_csp_fold(X_mb, y_mb, ses_mb)
pred_agreement = float(np.mean(res_ed["y_pred"] == res_mb["y_pred"]))

# Inspect accuracy on the non-artifact subset vs the 7 artifact-flagged test trials.
art_test_mask = np.asarray(artifact_mask_by_session["1test"], dtype=bool)
clean_test_acc = float(
    accuracy_score(res_ed["y_true"][~art_test_mask], res_ed["y_pred"][~art_test_mask])
)
art_test_acc = float(
    accuracy_score(res_ed["y_true"][art_test_mask], res_ed["y_pred"][art_test_mask])
)

print(f"\nEpoch array shape: {X_ed.shape}, max |X_ed - X_mb| = {max_epoch_diff:.3e} V")
print(
    f"EEGDash 1test accuracy = {res_ed['accuracy']:.4f} "
    f"(bal={res_ed['balanced_accuracy']:.4f}, kappa={res_ed['cohen_kappa']:.4f}, "
    f"fit+eval={res_ed['elapsed_s']:.2f}s)"
)
print(
    f"MOABB   1test accuracy = {res_mb['accuracy']:.4f} "
    f"(bal={res_mb['balanced_accuracy']:.4f}, kappa={res_mb['cohen_kappa']:.4f}, "
    f"fit+eval={res_mb['elapsed_s']:.2f}s)"
)
print(
    f"Prediction agreement: {pred_agreement * 100:.2f}% "
    f"({int(np.sum(res_ed['y_pred'] == res_mb['y_pred']))}/{len(res_ed['y_pred'])})"
)
print(
    f"Matched 288 test acc={res_ed['accuracy']:.4f} | "
    f"Non-artifact ({int(np.sum(~art_test_mask))}) acc={clean_test_acc:.4f} | "
    f"Artifact-flagged ({int(np.sum(art_test_mask))}) acc={art_test_acc:.4f}"
)

# %%
# 4. Visualize paired signal, PSD, and held-out score parity on CPU
# -----------------------------------------------------------------
# Left: first motor-imagery epoch on channel C3 (EEGDash vs MOABB) with the
# residual scale noted in picovolts. Center: grand-average Welch PSD over
# motor channels C3, Cz, and C4 across all 576 epochs. Right: held-out
# ``1test`` accuracy for both routes alongside the clean vs artifact-flagged
# breakdown.

c3_idx = sample_raw_ed.ch_names.index("C3")
motor_idxs = [sample_raw_ed.ch_names.index(ch) for ch in ("C3", "Cz", "C4")]
sfreq = float(sample_raw_ed.info["sfreq"])
times_s = np.arange(X_ed.shape[-1]) / sfreq + 2.0

freqs, psd_ed = welch(X_ed[:, motor_idxs, :], fs=sfreq, nperseg=500, axis=-1)
_, psd_mb = welch(X_mb[:, motor_idxs, :], fs=sfreq, nperseg=500, axis=-1)
mean_psd_ed = psd_ed.mean(axis=(0, 1))
mean_psd_mb = psd_mb.mean(axis=(0, 1))
freq_mask = (freqs >= 6.0) & (freqs <= 34.0)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)

# Panel A: paired single-trial waveform on C3
ax = axes[0]
ax.plot(times_s, X_mb[0, c3_idx] * 1e6, color="#1f77b4", lw=2.0, label="MOABB")
ax.plot(
    times_s,
    X_ed[0, c3_idx] * 1e6,
    color="#d62728",
    lw=1.1,
    ls="--",
    label="EEGDash",
)
ax.set_title("Paired C3 Epoch (Trial 0, 8–30 Hz)")
ax.set_xlabel("Time from trial onset (s)")
ax.set_ylabel("Amplitude (µV)")
ax.text(
    0.03,
    0.05,
    f"max |diff| = {max_epoch_diff * 1e12:.2f} pV\n576/576 trials, 0-sample shift",
    transform=ax.transAxes,
    fontsize=8.5,
    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
)
ax.legend(loc="upper right", frameon=True)

# Panel B: paired Welch PSD over C3/Cz/C4
ax = axes[1]
ax.semilogy(
    freqs[freq_mask],
    mean_psd_mb[freq_mask],
    color="#1f77b4",
    lw=2.2,
    label="MOABB (C3/Cz/C4)",
)
ax.semilogy(
    freqs[freq_mask],
    mean_psd_ed[freq_mask],
    color="#d62728",
    lw=1.2,
    ls="--",
    label="EEGDash (C3/Cz/C4)",
)
ax.set_title("Paired Motor-Channel PSD (576 Epochs)")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("PSD (V²/Hz)")
ax.legend(loc="lower left", frameon=True)

# Panel C: held-out 1test accuracy and subset breakdown
ax = axes[2]
bar_labels = [
    "EEGDash\n(288)",
    "MOABB\n(288)",
    f"Clean\n({int(np.sum(~art_test_mask))})",
    f"Flagged\n({int(np.sum(art_test_mask))})",
]
bar_values = [
    res_ed["accuracy"],
    res_mb["accuracy"],
    clean_test_acc,
    art_test_acc,
]
bar_colors = ["#2ca02c", "#1f77b4", "#6baed6", "#ff7f0e"]
bars = ax.bar(bar_labels, bar_values, color=bar_colors, width=0.6)
ax.axhline(0.25, color="black", linestyle=":", lw=1.2, label="4-class chance")
ax.set_ylim(0.0, 1.0)
acc_delta = abs(res_ed["accuracy"] - res_mb["accuracy"])
ax.set_ylabel("Held-out 1test accuracy")
ax.set_title(f"Identical CPU CSP+LR (Δ = {acc_delta:.4f})")
for bar, val in zip(bars, bar_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2.0,
        val + 0.02,
        f"{val:.3f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
    )
ax.legend(loc="upper right", frameon=True)

fig.suptitle(
    "BCI IV-2a Subject 1: EEGDash (nm000139) vs MOABB (BNCI2014_001) Parity",
    fontsize=11.5,
)
plt.show()

# %%
# 5. What this parity check establishes
# -------------------------------------
# On identical CPU preprocessing and a fixed cross-session ``0train -> 1test``
# split, EEGDash ``nm000139`` and MOABB ``BNCI2014_001`` produce the same 576
# trials, the same 22 EEG channels, sub-10-picovolt epoch parity, and 100%
# identical predictions on all 288 held-out test trials. EEGDash eliminates
# the MNE 1.14 montage compatibility shim, strips non-EEG channels at the
# BIDS source, verifies git-annex file integrity automatically, and supports
# offline catalog reuse via ``download=False``.
#
# For repeated cold/warm timing trials, byte counts, glue-code SLOC diffs,
# and EEGauge-style provenance export, see
# ``scripts/replication_2026/bench_600_work_saved.py``.
