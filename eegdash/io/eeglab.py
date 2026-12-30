"""MNE's EEGLAB reader, tolerant of two struct layouts real deposits have.

Each fix wraps one helper of ``mne/io/eeglab/eeglab.py`` (MNE 1.14, unchanged on
main as of 2026-12-21) and is the diff proposed upstream (``upstream/eeglab.md``):

- A ``chanlocs`` field empty on every channel comes back from pymatreader as one
  empty array, not one per channel (on004166: ``chanlocs.type`` and ``.ref``).
  ``_dol_to_lod`` then raises ``IndexError`` or, when the empty field happens to
  come first, returns no channels at all (default names ``EEG 000`` ...).
- Events without a ``type`` field (on008496: one event, ``latency`` only)
  break ``_read_annotations_eeglab``; they get the description ``"n/a"``.
- Events with an empty latency (on004350: a trailing event with every field
  empty) make ``np.array(EEG.event.latency)`` ragged, and events before the
  first sample (on004851: latency -1.3e9) make ``_check_latencies`` raise
  although ``set_annotations`` has already cropped them away. Both are
  dropped with a warning, as EEGLAB's ``eeg_checkset`` drops out-of-range
  events.

One more fix picks the data file at read time (``_check_load_mat``). It replaces
EEGDash's old rewrite of the cached ``.set`` (``savemat``), which made every new
session download the ``.set`` again and let a second process read it half
written. When ``EEG.data`` names another file than ``<set stem>.fdt`` while that
file exists, the own ``.fdt`` is read. MNE trusts ``EEG.data`` whenever the file
it names exists, and on004348 has 7 ``*_task-wake_eeg.set`` that name the same
subject's ``*_task-sleep_eeg.fdt``. (MNE already falls back to the own ``.fdt``
when the named one is missing.)
"""

import inspect
import logging
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import mne
import numpy as np
from mne.io.eeglab import eeglab as _eeglab
from mne.io.eeglab import read_raw_eeglab as _mne_read_raw_eeglab
from mne.utils import warn

from .eeglab_salvage import read_raw_truncated_eeglab

logger = logging.getLogger("eegdash")

_repair_recorder: Callable[..., Any] | None = None


def set_repair_recorder(recorder: Callable[..., Any] | None) -> None:
    """Register a callback invoked when EEGLAB reader repairs run."""
    global _repair_recorder
    _repair_recorder = recorder


def _record_repair(
    rule_id: str,
    *,
    trigger: str,
    attempted: bool,
    applied: bool,
    outcome: str,
    before_summary: dict[str, Any] | None = None,
    after_summary: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
) -> None:
    if _repair_recorder is not None:
        _repair_recorder(
            rule_id,
            trigger=trigger,
            attempted=attempted,
            applied=applied,
            outcome=outcome,
            before_summary=before_summary,
            after_summary=after_summary,
            warnings=warnings,
        )


_orig = {
    name: getattr(_eeglab, name)
    for name in (
        "_dol_to_lod",
        "_bunchify",
        "_read_annotations_eeglab",
        "_check_load_mat",
    )
}


def own_data_file(set_fname, dataname):
    """Return the ``.fdt`` to read for ``set_fname`` whose ``EEG.data`` is ``dataname``.

    ``<set stem>.fdt`` when it exists, else the file ``EEG.data`` names (which
    may not exist). A ``dataname`` that is the ``.set`` itself (samples stored
    in the ``.set``) is kept.
    """
    set_fname = Path(set_fname)
    named = set_fname.parent / str(dataname)
    own = set_fname.with_suffix(".fdt")
    # ponytail: the BIDS name wins over EEG.data; wrong only if a deposit stores
    # the right samples under another name next to a wrong <stem>.fdt.
    if named.suffix.lower() == ".set" or not own.is_file():
        return named
    return own


def _len(value):
    if isinstance(value, np.ndarray):
        return len(value) if value.ndim else 0
    return len(value) if isinstance(value, list) else 0


def _is_empty(value):
    if isinstance(value, np.ndarray):
        return value.size == 0
    return isinstance(value, list) and not value


def _dol_to_lod(dol):
    # MNE takes the length of the first field, and pymatreader orders the fields
    # of a v7.3 struct by set() iteration (string hash), so the first can be the
    # empty one: then MNE drops every channel name instead of raising.
    n = max(map(_len, dol.values()), default=0)
    empty_fields = [k for k, v in dol.items() if _is_empty(v)] if n > 0 else []
    if not empty_fields:
        return _orig["_dol_to_lod"](dol)
    empty = [np.array([])] * n
    result = _orig["_dol_to_lod"](
        {k: empty if _is_empty(v) else v for k, v in dol.items()}
    )
    _record_repair(
        "eeglab_empty_chanlocs_fields",
        trigger="eeglab_chanlocs_dol_to_lod",
        attempted=True,
        applied=True,
        outcome="full_recovery",
        before_summary={"n_channels": n, "empty_fields": sorted(empty_fields)},
        after_summary={"n_channels": n, "expanded_fields": sorted(empty_fields)},
    )
    return result


def _bunchify(items):
    items = _orig["_bunchify"](items)
    filled = 0
    for item in items:
        if isinstance(item, dict) and "latency" in item and "type" not in item:
            item["type"] = "n/a"
            filled += 1
    if filled:
        _record_repair(
            "eeglab_event_missing_type",
            trigger="eeglab_event_bunchify",
            attempted=True,
            applied=True,
            outcome="partial_recovery",
            before_summary={"n_events_missing_type": filled},
            after_summary={"default_type": "n/a", "n_events_filled": filled},
        )
    return items


def _no_sample(latency):
    # NaN is left to MNE, which drops it with its own warning.
    return _is_empty(latency) or (np.ndim(latency) == 0 and latency < 0)


def _read_annotations_eeglab(eeg, uint16_codec=None):
    event = getattr(eeg, "event", None)
    latency = event.get("latency") if isinstance(event, dict) else None
    if isinstance(latency, list):
        keep = [i for i, x in enumerate(latency) if not _no_sample(x)]
        if len(keep) < len(latency):
            dropped = len(latency) - len(keep)
            warning_msg = (
                f"{dropped} EEGLAB event(s) have an empty or "
                "negative latency (no sample in the recording) and are dropped."
            )
            warn(warning_msg)
            eeg.event = {
                k: [v[i] for i in keep]
                if isinstance(v, list) and len(v) == len(latency)
                else v
                for k, v in event.items()
            }
            _record_repair(
                "eeglab_drop_invalid_events",
                trigger="eeglab_event_invalid_latency",
                attempted=True,
                applied=True,
                outcome="partial_recovery",
                before_summary={"n_events": len(latency)},
                after_summary={"n_events": len(keep), "dropped_events": dropped},
                warnings=[warning_msg],
            )
    return _orig["_read_annotations_eeglab"](eeg, uint16_codec=uint16_codec)


def _check_load_mat(fname, uint16_codec, *, preload=False):
    eeg = _orig["_check_load_mat"](fname, uint16_codec, preload=preload)
    if not isinstance(eeg.get("data"), str) or not eeg.data:
        return eeg
    fname = Path(fname)
    orig_data = eeg.data
    data_file = own_data_file(fname, orig_data)
    named = fname.parent / orig_data
    if data_file != named:
        warnings_list: list[str] = []
        if named.is_file():  # MNE would read it; it logs nothing at verbose=ERROR
            warning_msg = (
                f"{fname.name}: EEG.data names {orig_data!r}, the data file of "
                f"another recording; reading {data_file.name} instead."
            )
            logger.warning(
                "%s: EEG.data names %r, the data file of another recording; "
                "reading %s instead.",
                fname.name,
                orig_data,
                data_file.name,
            )
            warnings_list.append(warning_msg)
        eeg.data = data_file.name  # MNE resolves it next to the .set
        _record_repair(
            "eeglab_own_fdt_override",
            trigger="eeglab_mismatched_fdt_pointer",
            attempted=True,
            applied=True,
            outcome="full_recovery",
            before_summary={
                "declared_data_file": orig_data,
                "declared_exists": named.is_file(),
            },
            after_summary={"resolved_data_file": data_file.name},
            warnings=warnings_list,
        )
    return eeg


@contextmanager
def fixes():
    """Patch MNE's EEGLAB helpers while reading."""
    with ExitStack() as stack:
        for name in _orig:
            stack.enter_context(mock.patch.object(_eeglab, name, globals()[name]))
        stack.enter_context(
            mock.patch.object(mne.io, "read_raw_eeglab", _read_or_salvage)
        )
        yield


def _read_or_salvage(input_fname, **kwargs):
    inspect.signature(_mne_read_raw_eeglab).bind(input_fname, **kwargs)
    try:
        return _mne_read_raw_eeglab(input_fname, **kwargs)
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as original:
        if kwargs.get("eog", ()) not in ((), None):
            _record_repair(
                "eeglab_truncated_salvage",
                trigger=f"exception:{type(original).__name__}",
                attempted=True,
                applied=False,
                outcome="failed",
                before_summary={
                    "file": Path(input_fname).name,
                    "error": str(original),
                },
                after_summary={"refusal_reason": "custom eog argument unsupported"},
            )
            raise original from None  # salvage uses only deposited channel types
        try:
            salvaged = read_raw_truncated_eeglab(
                input_fname, preload=kwargs.get("preload", False)
            )
        except (OSError, ValueError, KeyError, UnicodeError) as refusal:
            logger.debug("Truncated EEGLAB salvage refused: %s", refusal)
            _record_repair(
                "eeglab_truncated_salvage",
                trigger=f"exception:{type(original).__name__}",
                attempted=True,
                applied=False,
                outcome="failed",
                before_summary={
                    "file": Path(input_fname).name,
                    "error": str(original),
                },
                after_summary={"refusal_reason": str(refusal)},
                warnings=[f"Truncated EEGLAB salvage refused: {refusal}"],
            )
            raise original from None
        description = salvaged.info.get("description") or ""
        _record_repair(
            "eeglab_truncated_salvage",
            trigger=f"exception:{type(original).__name__}",
            attempted=True,
            applied=True,
            outcome="truncated",
            before_summary={"file": Path(input_fname).name, "error": str(original)},
            after_summary={
                "kept_samples": int(salvaged.n_times),
                "n_channels": len(salvaged.ch_names),
                "sfreq": float(salvaged.info["sfreq"]),
            },
            warnings=[description] if description else [],
        )
        return salvaged


def read_raw_eeglab(input_fname, **kwargs):
    """Read an EEGLAB file with :func:`mne.io.read_raw_eeglab` under :func:`fixes`."""
    with fixes():
        return _read_or_salvage(input_fname, **kwargs)
