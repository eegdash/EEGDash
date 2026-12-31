"""Open and verify a staged recording in an independent offline process
===================================================================

Stage one real 5.6 MB BNCI2014-004 recording online and export an offline
restore manifest, then copy and run the entire second code cell on the
offline machine, including its imports. EEGDash must already be installed.
Keep the signal, BIDS sidecars, and ``.eegdash/restore_manifest.json``
together under ``EEGDASH_CACHE_DIR``. Running this whole script still requires
a connection for stage 1; only stage 2 is the standalone offline recipe.
Source: `nm000135 <https://nemar.org/dataset/nm000135>`_.
"""

# %%
# 1. Run once on a network-enabled staging machine
# ------------------------------------------------
import hashlib
import json

import mne

from eegdash import EEGDashDataset
from eegdash.dataset.snapshot import OfflineRestoreSnapshot
from eegdash.paths import get_default_cache_dir

cache_dir = get_default_cache_dir()
query = dict(dataset="nm000135", subject="1", session="0train", run="0", task="imagery")
online = EEGDashDataset(cache_dir=cache_dir, **query, n_jobs=1)
online.download_all(n_jobs=1)

# Export a manifest covering both archive-keyed recordings and locally hashed
# keyless BIDS sidecars (channels, events, inherited electrodes/coordsystem).
staged = OfflineRestoreSnapshot.plan(online.data_dir, dataset=online)
staged_report = staged.verify(level="hash")
assert staged_report.ok, staged_report.counts

# Save a tiny reference excerpt (IDs, event count, first 250 samples SHA-256)
# so the offline compute job can confirm bit-for-bit signal and event parity.
raw_online = online.datasets[0].raw
events_online, event_id_online = mne.events_from_annotations(raw_online, verbose=False)
slice_online = raw_online.get_data(start=0, stop=250)
reference = {
    "recording_ids": staged.manifest["recording_ids"],
    "n_events": int(len(events_online)),
    "event_id": event_id_online,
    "slice_shape": list(slice_online.shape),
    "slice_sha256": hashlib.sha256(slice_online.tobytes()).hexdigest(),
}
(online.data_dir / ".eegdash" / "reference_excerpt.json").write_text(
    json.dumps(reference, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
online.description[["subject", "session", "run", "task"]]

# %%
# 2. Standalone offline recipe: run this entire cell in a fresh process
# ---------------------------------------------------------------------
# Set EEGDASH_CACHE_DIR to the staged root before starting Python. This cell
# has no in-memory dependency on stage 1 and no network fallback. If manifest
# verification, discovery, or opening fails, repair the complete staged BIDS
# tree on a connected host; do not create stand-in files or switch downloads
# on inside the compute job.
import hashlib
import json

import mne

from eegdash import EEGDashDataset
from eegdash.dataset.snapshot import DEFAULT_RESTORE_MANIFEST, OfflineRestoreSnapshot
from eegdash.paths import get_default_cache_dir

cache_dir = get_default_cache_dir()
query = dict(dataset="nm000135", subject="1", session="0train", run="0", task="imagery")
dataset_root = cache_dir / query["dataset"]

# Verify archive-keyed files and locally recorded sidecars before opening raw.
restored = OfflineRestoreSnapshot.from_manifest(dataset_root / DEFAULT_RESTORE_MANIFEST)
report = restored.verify(level="hash")
assert report.ok, f"Offline verification failed: {report.counts}"

offline = EEGDashDataset(cache_dir=cache_dir, **query, download=False, n_jobs=1)
parity = restored.verify_records(offline.records)
assert parity.exact_match, parity.to_dict()

raw = offline.datasets[0].raw
events, event_id = mne.events_from_annotations(raw, verbose=False)
slice_offline = raw.get_data(start=0, stop=250)

ref = json.loads(
    (dataset_root / ".eegdash" / "reference_excerpt.json").read_text(encoding="utf-8")
)
assert len(events) == ref["n_events"]
assert event_id == ref["event_id"]
assert list(slice_offline.shape) == ref["slice_shape"]
assert hashlib.sha256(slice_offline.tobytes()).hexdigest() == ref["slice_sha256"]
raw

# %%
# Test network independence by disconnecting and running only stage 2.
# ``OfflineRestoreSnapshot.verify(level="hash")`` distinguishes
# ``archive_verified``, ``local_recorded``, ``optional_absent``,
# ``missing_required``, and ``hash_mismatch`` so even same-size edits to
# keyless BIDS sidecars or companion files are caught before analysis.
