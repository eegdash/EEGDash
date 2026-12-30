"""Compare the optional Universal Brain tutorial with direct file inference."""

import runpy
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import PredefinedSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parents[2]
EXAMPLE = ROOT / "examples/tutorials/70_transfer_foundation/run_76_universal_brain.py"


@pytest.mark.network
@pytest.mark.slow
def test_universal_brain_on_hbn(tmp_path):
    """With universal-brain 0.1.1, download about 466 MB on the first run."""
    ub = pytest.importorskip("universal_brain", exc_type=ModuleNotFoundError)
    run = runpy.run_path(str(EXAMPLE))
    assert not any(p.requires_grad for p in run["encoder"].parameters())
    assert run["embeddings"].shape == (30, 128)
    assert not run["encoder"].training
    scores = np.asarray(run["scores"])
    np.testing.assert_array_equal(scores[:, 0], [0.5] * 3)
    # Reconstruct the folds from participant identity, independent of the loop.
    subjects, folds = np.unique(run["groups"], return_inverse=True)
    assert subjects.tolist() == run["SUBJECTS"]
    for col, key in enumerate(("relative_alpha", "embeddings"), start=1):
        reference = cross_val_score(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            run[key],
            run["y"],
            cv=PredefinedSplit(folds),
            scoring="balanced_accuracy",
        )
        np.testing.assert_allclose(scores[:, col], reference)

    # Read the original EEGLAB files and BIDS event codes independently.
    # Use the upstream file API on the same channels and check every embedding.
    processor = ub.load_processor("xtiny", device="eeg", revision=run["REVISION"])
    encoder = ub.load_encoder("xtiny", device="eeg", revision=run["REVISION"]).eval()
    for recording in run["dataset"].datasets:
        subject = recording.description["subject"]
        rows = run["groups"] == subject
        path = Path(recording.raw.filenames[0])
        raw = mne.io.read_raw_eeglab(path).pick(["E70", "E75", "E83"])
        events = pd.read_csv(
            path.with_name(path.name.replace("eeg.set", "events.tsv")), sep="\t"
        )
        cues = events[events.event_code.isin(["20", "30"])]
        assert cues.event_code.tolist() == ["20", "30"] * 5 + ["20"]
        closed = (cues.event_code == "30").to_numpy()
        starts = cues.onset.to_numpy() + np.where(closed, 15, 5)
        assert (starts[:-1] + 8 <= cues.onset.to_numpy()[1:]).all()
        assert starts[-1] + 8 > raw.n_times / raw.info["sfreq"]
        np.testing.assert_array_equal(run["y"][rows], closed[:-1])
        fif = tmp_path / f"{subject}_raw.fif"
        raw.save(fif)
        inputs = processor(fif, starts=starts[:-1], duration=8)
        with torch.no_grad():
            tokens = encoder(**inputs)
        assert tokens.shape == (10, 48, 128)
        np.testing.assert_allclose(
            run["embeddings"][rows], tokens.mean(dim=1).numpy(), rtol=1e-5, atol=1e-6
        )
