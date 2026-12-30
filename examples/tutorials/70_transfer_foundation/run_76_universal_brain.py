"""Test the Universal Brain Model on resting EEG
=============================================

Can a linear classifier read the instruction to open or close the eyes from
a frozen EEG representation? Run Meta's smallest pretrained encoder on three
people, then compare it with relative alpha power on the same windows.

From the EEGDash checkout, create a fresh Python 3.12 environment::

    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install --torch-backend=cpu . universal-brain==0.1.1
    python examples/tutorials/70_transfer_foundation/run_76_universal_brain.py

This optional CPU example downloads about 281 MB of EEG and 185 MB of weights.
The gallery displays the code without fetching either. The
`XTiny weights <https://huggingface.co/facebook/universal-brain-xtiny>`_
are for noncommercial use (CC BY-NC 4.0). See
`Universal Brain Model: A unified architecture to scale with human brain activity
<https://github.com/facebookresearch/universal-brain/tree/v0.1.1>`_ (Banville et al.).

The recordings are from `Healthy Brain Network release 9
<https://doi.org/10.18112/openneuro.ds005514.v1.0.1>`_ (CC BY-SA 4.0).
See `Shirazi et al. <https://doi.org/10.1101/2024.10.03.615261>`_ and
`Alexander et al. <https://doi.org/10.1038/sdata.2017.181>`_.
"""

# %%
# Load the three participants from the resting EEG tutorial
# ---------------------------------------------------------
# Use its steady intervals and the three posterior electrodes from the
# CBraMod linear probe. Pick by name so the positions travel with the EEG.
# The source stores microvolts. MNE has already converted them to volts.

import numpy as np
import torch
from mne.io.constants import FIFF
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from universal_brain import load_encoder, load_processor

from eegdash import EEGDashDataset
from eegdash.paths import get_default_cache_dir

SUBJECTS = ["NDARAE710YWG", "NDARAH239PGG", "NDARAL897CYV"]
CHANNELS = ["E70", "E75", "E83"]
OFFSETS = {"instructed_toOpenEyes": 5, "instructed_toCloseEyes": 15}
DURATION = 8
SFREQ = 200
REVISION = "8730d15302be0622e2bd12c3c2ffb52c26cddf1f"

dataset = EEGDashDataset(
    cache_dir=get_default_cache_dir(),
    dataset="ds005514",
    subject=SUBJECTS,
    task="RestingState",
    n_jobs=1,
)
if sorted(dataset.description["subject"]) != SUBJECTS:
    raise ValueError("Expected one resting recording for each selected participant")

# %%
# Run a frozen encoder
# --------------------
# Pass the continuous recording to the official processor. It applies 50 and
# 60 Hz notch filters and their harmonics, a 0.1 to 75 Hz bandpass, resampling
# to 200 Hz, robust scaling per channel and clipping at ±20. It maps head
# coordinates to MNI305 in metres. This is an approximate spatial alignment.
# Each recording supplies its own unlabelled scaling statistics, so the
# example is offline. No filter is fitted across people.
#
# Take one complete window per cue, stopping before the next instruction.
# The last open cue in each file is too close to the end. Each half second
# on each electrode yields one token. Average the 48 tokens as in the
# upstream example to get one vector of 128 values per window. Run each
# batch twice to check repeatability before using the features.

processor = load_processor("xtiny", device="eeg", revision=REVISION)
encoder = load_encoder("xtiny", device="eeg", revision=REVISION)
encoder.eval().requires_grad_(False)

vectors, windows, labels, people = [], [], [], []
for recording in dataset.datasets:
    subject = recording.description["subject"]
    raw = recording.raw.copy().pick(CHANNELS)
    if raw.ch_names != CHANNELS or raw.info["sfreq"] != 500 or raw.info["bads"]:
        raise ValueError(f"Unexpected EEG channels or sample rate for {subject}")
    if any(ch["unit"] != FIFF.FIFF_UNIT_V for ch in raw.info["chs"]):
        raise ValueError("Expected MNE voltages in volts")

    cues = [
        (a["onset"] - raw.first_time, a["description"])
        for a in raw.annotations
        if a["description"] in OFFSETS
    ]
    end = raw.n_times / raw.info["sfreq"]
    starts, targets = [], []
    for i, (onset, cue) in enumerate(cues):
        start = onset + OFFSETS[cue]
        stop = cues[i + 1][0] if i + 1 < len(cues) else end
        if start + DURATION <= stop:
            starts.append(start)
            targets.append(int(cue == "instructed_toCloseEyes"))
    if targets.count(0) != 5 or targets.count(1) != 5:
        raise ValueError(
            f"Expected five complete windows per instruction for {subject}"
        )

    inputs = processor(raw, starts=starts, duration=DURATION)
    x, positions = inputs["x"], inputs["channel_positions"]
    if (
        x.shape != (len(starts), len(CHANNELS), SFREQ * DURATION)
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected eight seconds of finite EEG at 200 Hz")
    if not torch.isfinite(positions).all() or (positions.norm(dim=-1) == 0).any():
        raise ValueError("Missing electrode positions")
    with torch.no_grad():
        tokens = encoder(**inputs)
        features = tokens.mean(dim=1)
        torch.testing.assert_close(encoder(**inputs), tokens)
    if not torch.isfinite(tokens).all() or torch.allclose(features[0], features[1]):
        raise ValueError("Expected finite features that change between windows")
    print(
        subject, "open and closed counts", np.bincount(targets), "tokens", tokens.shape
    )
    vectors.append(features.numpy())
    windows.append(x.numpy())
    labels.extend(targets)
    people.extend([subject] * len(targets))

# %%
# Test one participant at a time
# ------------------------------
# Predict 0 for open and 1 for closed. Compare with always predicting open
# and with the fraction of 1 to 40 Hz power in the 8 to 13 Hz band per
# channel. Both linear classifiers use the same splits and training-only
# standardization. Balanced accuracy gives both instructions equal weight.

embeddings = np.concatenate(vectors)
y, groups = np.asarray(labels), np.asarray(people)
freqs, power = welch(np.concatenate(windows), fs=SFREQ, nperseg=2 * SFREQ)
alpha = power[..., (freqs >= 8) & (freqs <= 13)].sum(axis=-1)
relative_alpha = alpha / power[..., (freqs >= 1) & (freqs <= 40)].sum(axis=-1)

scores = []
for train, test in LeaveOneGroupOut().split(embeddings, y, groups):
    predictions = [np.zeros_like(y[test])]
    for X in (relative_alpha, embeddings):
        probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        probe.fit(X[train], y[train])
        predictions.append(probe.predict(X[test]))
    scores.append([balanced_accuracy_score(y[test], pred) for pred in predictions])
    print("Held out", groups[test[0]], "constant, alpha, XTiny", scores[-1])
print("Mean balanced accuracy (constant, alpha, XTiny)", np.mean(scores, axis=0))

# %%
# A successful forward pass only establishes that the encoder runs. These
# scores describe three people and a fixed cue order. The cues do not prove
# compliance, and the training folds overlap. Pretraining overlap is unknown.
# This small example cannot establish a benefit from pretraining.
