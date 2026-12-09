"""MNE-BIDS's ``read_raw_bids``, tolerant of sidecar layouts real deposits have.

Each fix patches one global of MNE-BIDS 0.21 (``read.py``, ``path.py``):

- ``RecordingType: "epoched"`` on a continuous container (``.vhdr``, ``.edf``,
  ``.bdf``): ``read_raw_bids`` refuses the file and points to
  ``read_epochs_bids``, which slices it with ``EpochLength`` and fails on most
  real events.tsv files (no ``EpochLength``, stimulus rows, empty or
  non-integer events). The file on disk is continuous, so it is read as Raw;
  events.tsv still becomes annotations. Only ``.set`` with trials is refused.
- A reader that drops a recording's leading samples (``mef.py``: on004624's
  neural channels start 0.1-0.2 s after its aux channels) sets
  ``raw._eegdash_lead_s``; events.tsv onsets, counted from the earliest start,
  are moved back by as much so they stay on the same samples.

MNE-BIDS 0.21 does what EEGDash patched in 0.20: an events.tsv column named after
a reserved ``mne.Annotations`` key is kept as ``events_<name>`` (nm000536), a
negative ``duration`` becomes 0 (on004703), a participants.tsv ``age`` that is a
year leaves the birthday unset (nm000149), a TSV is checked whole and read as
cp1252 when it is not UTF-8 (on004588), and channels.tsv ``NIRSCWHBO``,
``NIRSCWHBR`` and ``NIRSCWOPTICALDENSITY`` map to ``hbo``, ``hbr`` and
``fnirs_od`` (nm000641, nm000714).

Several ``space-`` electrodes files matching a recording equally well (nm000485
``space-Other`` and ``space-Talairach``) make MNE-BIDS read no positions, and
``BIDSPath(space=)`` would rename the data file too. The electrodes and
coordsystem lookups then take one space: a named coordinate system before
``Other``, then alphabetical. Positions are never merged across spaces.

:func:`without_events` reads a recording as if it had no events.tsv, for an
events file MNE-BIDS cannot turn into annotations. Only reads in the calling
thread are affected; nothing in the dataset folder is renamed, so other runs
read in parallel keep their own events.
"""

import codecs
import gzip
import logging
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from unittest import mock

from mne_bids import get_entities_from_fname
from mne_bids import read as _read

logger = logging.getLogger("eegdash")
_orig_make_annotation_kwargs = _read._make_annotation_kwargs
_orig_find_matching_sidecar = _read._find_matching_sidecar
_skip_events = ContextVar("eegdash_skip_events_tsv", default=False)
_lead_s = ContextVar("eegdash_events_lead_s", default=0.0)


def _make_annotation_kwargs(*args, **kwargs):
    info, rows = _orig_make_annotation_kwargs(*args, **kwargs)
    info["onset"] = info["onset"] - _lead_s.get()
    return info, rows


def _handle_events_reading(handle, events_fname, raw, **kwargs):
    """events.tsv onsets count from the recording's first sample; a reader that
    dropped leading samples (``mef.crop_to_common_window``) sets ``_eegdash_lead_s``.
    """
    token = _lead_s.set(getattr(raw, "_eegdash_lead_s", 0.0))
    try:
        return handle(events_fname, raw, **kwargs)
    finally:
        _lead_s.reset(token)


# ponytail: wraps a private MNE-BIDS helper; switch to a read_raw_bids option to
# skip events.tsv once MNE-BIDS has one (none in 0.21).
def _find_matching_sidecar(
    bids_path, suffix=None, extension=None, on_error="raise", **kwargs
):
    # **kwargs: MNE-BIDS 0.21's keyword-only ``inherit`` and ``candidates``.
    if suffix == "events" and _skip_events.get():
        return [] if kwargs.get("inherit") else None  # no events.tsv / events.json
    if suffix in ("electrodes", "coordsystem") and bids_path.space is None:
        bids_path = _pick_space(bids_path, log=suffix == "electrodes")
    return _orig_find_matching_sidecar(
        bids_path, suffix=suffix, extension=extension, on_error=on_error, **kwargs
    )


def _electrodes(bids_path):
    return _orig_find_matching_sidecar(bids_path, "electrodes", ".tsv", "ignore")


def _pick_space(bids_path, log=False):
    """Give ``bids_path`` one ``space`` when its electrodes.tsv is a tie of spaces."""
    if bids_path.root is None or _electrodes(bids_path) is not None:
        return bids_path
    subject_dir = Path(bids_path.root) / f"sub-{bids_path.subject}"
    spaces = {
        get_entities_from_fname(p.name)["space"]
        for p in subject_dir.rglob("*_space-*_electrodes.tsv")
    }
    for space in sorted(spaces, key=lambda s: (s == "Other", s)):
        candidate = bids_path.copy().update(space=space, check=False)
        if _electrodes(candidate) is not None:
            if log:
                logger.warning(
                    "%s: electrodes.tsv in several spaces (%s); reading space-%s.",
                    bids_path.basename,
                    ", ".join(sorted(spaces)),
                    space,
                )
            return candidate
    return bids_path


@contextmanager
def without_events():
    """Make ``read_raw_bids`` in this thread (or task) skip the events sidecars."""
    token = _skip_events.set(True)
    try:
        yield
    finally:
        _skip_events.reset(token)


def tsv_encoding(fname):
    """Return the encoding to read the TSV ``fname`` with (UTF-8, else cp1252, else latin-1).

    EEGDash's own TSV reads use it; MNE-BIDS 0.21 detects the same encodings.
    """
    fname = Path(fname)
    opener = gzip.open if fname.suffix == ".gz" else open
    with opener(fname, "rb") as f:
        # ponytail: whole file in memory, fine for sidecars; chunked if a GB TSV shows up
        content = f.read()
    if content.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    for encoding in ("utf-8", "cp1252"):
        try:
            content.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"  # decodes any byte


@contextmanager
def fixes():
    """Patch MNE-BIDS's reader globals while reading."""
    with ExitStack() as stack:
        stack.enter_context(
            # .set only: MNE-BIDS 0.21 also lists .fif (read_epochs), which
            # would refuse a continuous .fif whose sidecar says "epoched".
            mock.patch.object(_read, "_EPOCHED_EXTS", frozenset({".set"}))
        )
        stack.enter_context(
            mock.patch.object(_read, "_make_annotation_kwargs", _make_annotation_kwargs)
        )
        stack.enter_context(
            mock.patch.object(  # wraps the one in place (tests patch it too)
                _read,
                "_handle_events_reading",
                partial(_handle_events_reading, _read._handle_events_reading),
            )
        )
        stack.enter_context(
            mock.patch.object(_read, "_find_matching_sidecar", _find_matching_sidecar)
        )
        yield
