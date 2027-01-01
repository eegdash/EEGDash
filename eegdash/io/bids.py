"""MNE-BIDS's ``read_raw_bids``, tolerant of sidecar layouts real deposits have.

Each fix patches one global of MNE-BIDS 0.22 (``read.py``):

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
- Onsets or durations in milliseconds: scaled to seconds when events.json
  gives the column ``"Units": "ms"`` (ds004444, ds004446, ds004447, ds004448:
  onsets only), or when it gives none and the caller says so
  (:func:`events_in_ms`, ds004196). Read as seconds, MNE drops every such event
  as outside the recording. Only the exact string ``ms`` is honoured: five
  reve-v0 deposits (ds004147, ds004152, ds004262, ds004264, ds005586) declare
  a misspelt millisecond unit while holding seconds.

Several ``space-`` electrodes files matching a recording equally well (nm000485
``space-Other`` and ``space-Talairach``) make MNE-BIDS read no positions, and
``BIDSPath(space=)`` would rename the data file too. The electrodes and
coordsystem lookups then take one space: a named coordinate system before
``Other``, then alphabetical. Positions are never merged across spaces.

:func:`without_events` reads a recording as if it had no events.tsv, for an
events file MNE-BIDS cannot turn into annotations. :func:`events_column` takes the
event descriptions from another events.tsv column, for deposits whose class is
not in ``trial_type`` or ``value``. Only reads in the calling
thread are affected; nothing in the dataset folder is renamed, so other runs
read in parallel keep their own events.
"""

import json
import logging
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
from mne_bids import get_entities_from_fname
from mne_bids import read as _read

logger = logging.getLogger("eegdash")
_orig_make_annotation_kwargs = _read._make_annotation_kwargs
_orig_find_matching_sidecar = _read._find_matching_sidecar
_skip_events = ContextVar("eegdash_skip_events_tsv", default=False)
_column = ContextVar("eegdash_events_column", default=None)
_in_ms = ContextVar("eegdash_events_in_ms", default=False)
# the read in progress: lead s, the units events.json declares for onset and duration
_reading = ContextVar("eegdash_events_read", default=(0.0, {}))


def _make_annotation_kwargs(events_dict, *args, **kwargs):
    column = _column.get()
    if column in events_dict:  # it replaces trial_type and value (no "class/value")
        drop = ("trial_type", "stim_type", "value")
        events_dict = {k: v for k, v in events_dict.items() if k not in drop} | {
            "trial_type": events_dict[column]
        }
    info, rows = _orig_make_annotation_kwargs(events_dict, *args, **kwargs)
    lead_s, units = _reading.get()
    for key in ("onset", "duration"):  # a declared unit wins
        if units.get(key, "ms" if _in_ms.get() else "s") == "ms":
            info[key] = info[key] / 1e3
    info["onset"] = info["onset"] - lead_s
    return info, rows


def _handle_events_reading(handle, events_fname, raw, **kwargs):
    """events.tsv onsets count from the recording's first sample; a reader that
    dropped leading samples (``mef.crop_to_common_window``) sets ``_eegdash_lead_s``.
    The events.json files are merged from the root down, as MNE-BIDS does.
    """
    sidecar = {}
    for fname in np.atleast_1d(kwargs.get("events_json_fname") or []):
        with suppress(OSError, TypeError, ValueError):  # MNE-BIDS warns about it
            sidecar.update(json.loads(Path(fname).read_text(encoding="utf-8")))
    units = {
        key: sidecar[key]["Units"]
        for key in ("onset", "duration")
        if isinstance(sidecar.get(key), dict) and "Units" in sidecar[key]
    }
    token = _reading.set((getattr(raw, "_eegdash_lead_s", 0.0), units))
    try:
        return handle(events_fname, raw, **kwargs)
    finally:
        _reading.reset(token)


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


@contextmanager
def events_column(column):
    """Make ``read_raw_bids`` in this thread describe events by events.tsv's ``column``.

    A file without the column keeps ``trial_type`` (or ``value``); ``None`` changes nothing.
    """
    token = _column.set(column)
    try:
        yield
    finally:
        _column.reset(token)


@contextmanager
def events_in_ms(on=True):
    """Make ``read_raw_bids`` in this thread read events.tsv onsets and durations
    whose unit events.json does not declare as milliseconds.
    """
    token = _in_ms.set(on)
    try:
        yield
    finally:
        _in_ms.reset(token)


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
