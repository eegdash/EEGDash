"""Technical-metadata cascade for the BIDS digest pipeline.

Resolves ``(sampling_frequency, nchans, ntimes, ch_names)`` plus a
per-field provenance dict by trying up to five sources in order with
first-writer-wins semantics: MneBidsStep → ModalitySidecarStep →
ChannelsTsvStep → BinaryParserStep → MneFallbackStep.

Public surface: :class:`MetadataCascade.run` takes a
:class:`CascadeContext` and returns a :class:`CascadeResult`.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

# Imported as modules (not symbols) so the cheap-tier helpers stay
# monkeypatchable in tests and so a single seam carries the wiring.
import _edf_header
import _file_utils
import _mef3_parser
import _nemar_records
import _parser_utils
import _remote_header
import _set_parser
import _snirf_parser
import mne
from _format_parser_registry import get_parser_for_extension
from _source_id import _source_from_dataset_id

# Provenance source names persisted into ``_metadata_provenance``; values are
# snapshot-tested for byte-level stability — do not rename.
PROV_MNE_BIDS = "mne_bids"
PROV_MODALITY_SIDECAR = "modality_sidecar"
PROV_CHANNELS_TSV = "channels_tsv"
PROV_BINARY_PARSER = "binary_parser"
PROV_MNE_FALLBACK = "mne_fallback"
# New cheap-tier sources (Phase 1): sidecar arithmetic for ntimes, and
# pure derivation (ntimes / sfreq) for duration_seconds.
PROV_SIDECAR_ARITHMETIC = "sidecar_arithmetic"
PROV_DERIVED = "derived"
# Remote-header tier (RH5): zero-byte size arithmetic (SET external .fdt) and
# the opt-in ranged remote header read (EDF 256-byte main header).
PROV_SIZE_ARITHMETIC = "size_arithmetic"
PROV_REMOTE_HEADER = "remote_header"
# NEMAR records.json fast-path: exact upstream signal_summary, served per
# dataset version. Sits first in the cascade; everything else fills its gaps.
PROV_NEMAR_RECORDS = "nemar_records"

# HDF5 object headers in a SNIRF can sit deep in the file, so the ranged h5py
# read needs a larger budget than the 256-byte EDF header — but the metadata
# actually fetched is tiny (~0.2% of an 80 MB file). Cap keeps it bounded.
_SNIRF_RANGE_BUDGET = 4 * 1024 * 1024  # 4 MB

_METADATA_FIELDS: tuple[str, ...] = (
    "sampling_frequency",
    "nchans",
    "ntimes",
    "ch_names",
    "duration_seconds",
)


# ─── BIDS sidecar helpers ─────────────────────────────────────────────────


# Per-modality JSON sidecar suffixes. MEG before EEG so a co-recorded
# MEG+EEG study finds the MEG sidecar first (authoritative for n_megchans).
_MODALITY_SIDECAR_SUFFIXES = (
    "_meg.json",
    "_eeg.json",
    "_ieeg.json",
    "_nirs.json",
    "_emg.json",
)

_BIDS_CHANNEL_COUNT_FIELDS: tuple[str, ...] = (
    "MEGChannelCount",
    "EEGChannelCount",
    "EOGChannelCount",
    "ECGChannelCount",
    "EMGChannelCount",
    "MiscChannelCount",
    "TriggerChannelCount",
    "iEEGChannelCount",
    "SEEGChannelCount",
    "ECOGChannelCount",
    "NIRSChannelCount",
    "ACCELChannelCount",
)


def sum_bids_channel_counts(sidecar_data: dict[str, Any]) -> int | None:
    """Sum all known BIDS ``*ChannelCount`` fields; return ``None`` when zero."""
    total = sum(sidecar_data.get(field, 0) or 0 for field in _BIDS_CHANNEL_COUNT_FIELDS)
    return total if total > 0 else None


def _build_bids_search_paths(
    bids_file_path: Path, bids_root: Path
) -> tuple[list[str], list[Path]]:
    """Return base-name variants and ancestor directories for a BIDS inheritance walk."""
    stem = bids_file_path.stem
    parts = stem.split("_")

    base_names_to_try: list[str] = []
    full_base = "_".join(parts[:-1]) if len(parts) > 1 else stem
    base_names_to_try.append(full_base)

    if "_run-" in full_base:
        without_run = "_".join(p for p in parts[:-1] if not p.startswith("run-"))
        base_names_to_try.append(without_run)

    if "_acq-" in full_base:
        without_acq_run = "_".join(
            p
            for p in parts[:-1]
            if not p.startswith("run-") and not p.startswith("acq-")
        )
        base_names_to_try.append(without_acq_run)

    task_part = next((p for p in parts if p.startswith("task-")), None)
    if task_part and task_part not in base_names_to_try:
        base_names_to_try.append(task_part)

    parent_dir = bids_file_path.parent
    dirs_to_try: list[Path] = [parent_dir]
    current = parent_dir
    while current != bids_root and current.parent != current:
        current = current.parent
        dirs_to_try.append(current)
        if current == bids_root:
            break

    return base_names_to_try, dirs_to_try


def extract_sfreq_nchans_from_modality_sidecar(
    bids_file_path: Path,
    bids_root: Path,
    sampling_frequency: float | None,
    nchans: int | None,
) -> tuple[float | None, int | None]:
    """Fill missing sfreq/nchans from a modality JSON sidecar using BIDS inheritance."""
    if sampling_frequency and nchans:
        return sampling_frequency, nchans

    base_names_to_try, dirs_to_try = _build_bids_search_paths(bids_file_path, bids_root)

    for search_dir in dirs_to_try:
        if sampling_frequency and nchans:
            break
        for base_name in base_names_to_try:
            if sampling_frequency and nchans:
                break
            for sidecar_suffix in _MODALITY_SIDECAR_SUFFIXES:
                sidecar_path = search_dir / f"{base_name}{sidecar_suffix}"
                if not sidecar_path.exists():
                    continue
                try:
                    with open(sidecar_path) as f:
                        sidecar_data = json.load(f)
                except (OSError, json.JSONDecodeError, ValueError, TypeError):
                    # Unreadable or malformed sidecar — try next candidate.
                    continue
                if not sampling_frequency and "SamplingFrequency" in sidecar_data:
                    try:
                        sampling_frequency = float(sidecar_data["SamplingFrequency"])
                    except (TypeError, ValueError):
                        pass
                if not nchans:
                    summed = sum_bids_channel_counts(sidecar_data)
                    if summed is not None:
                        nchans = summed
                break  # only consult one sidecar variant per (dir, base)

    return sampling_frequency, nchans


def extract_sfreq_nchans_from_channels_tsv(
    bids_file_path: Path,
    bids_root: Path,
    sampling_frequency: float | None,
    nchans: int | None,
) -> tuple[float | None, int | None]:
    """Fill missing sfreq/nchans from a ``*_channels.tsv`` using BIDS inheritance."""
    if sampling_frequency and nchans:
        return sampling_frequency, nchans

    base_names_to_try, dirs_to_try = _build_bids_search_paths(bids_file_path, bids_root)

    for search_dir in dirs_to_try:
        if sampling_frequency and nchans:
            break
        for base_name in base_names_to_try:
            if sampling_frequency and nchans:
                break
            channels_path = search_dir / f"{base_name}_channels.tsv"
            if not channels_path.exists():
                continue
            try:
                channels_df = pd.read_csv(
                    channels_path,
                    sep="\t",
                    dtype="string",
                    keep_default_na=False,
                )
            except (
                pd.errors.ParserError,
                pd.errors.EmptyDataError,
                OSError,
                UnicodeDecodeError,
                ValueError,
                KeyError,
            ):
                # channels.tsv malformed; try next search dir.
                continue
            if not nchans:
                nchans = len(channels_df)
            if not sampling_frequency:
                for col in ("sampling_frequency", "SamplingFrequency"):
                    if col not in channels_df.columns:
                        continue
                    for val in channels_df[col]:
                        try:
                            sfreq_val = float(val)
                        except (TypeError, ValueError):
                            continue
                        if sfreq_val > 0:
                            sampling_frequency = sfreq_val
                            break
                    if sampling_frequency:
                        break
            break  # one channels.tsv per (dir, base) is authoritative

    return sampling_frequency, nchans


def channels_tsv_units(bids_file_path: Path, bids_root: Path) -> dict[str, str]:
    """``name -> units`` from the nearest ``*_channels.tsv`` (BIDS inheritance)."""
    base_names, dirs = _build_bids_search_paths(bids_file_path, bids_root)
    for search_dir in dirs:
        for base_name in base_names:
            path = search_dir / f"{base_name}_channels.tsv"
            if not path.is_file():
                continue
            try:
                df = pd.read_csv(path, sep="\t", dtype="string", keep_default_na=False)
            except Exception:  # noqa: BLE001
                return {}
            if "name" not in df or "units" not in df:
                return {}
            return dict(zip(df["name"], df["units"], strict=True))
    return {}


def extract_recording_duration_from_sidecar(
    bids_file_path: Path,
    bids_root: Path,
) -> float | None:
    """Return ``RecordingDuration`` (seconds) from a modality JSON sidecar via BIDS inheritance, or ``None``.

    Pure sidecar read — no signal access. Feeds the cheap ``ntimes =
    round(sfreq * duration)`` arithmetic in :class:`ModalitySidecarStep`.
    """
    base_names_to_try, dirs_to_try = _build_bids_search_paths(bids_file_path, bids_root)

    for search_dir in dirs_to_try:
        for base_name in base_names_to_try:
            for sidecar_suffix in _MODALITY_SIDECAR_SUFFIXES:
                sidecar_path = search_dir / f"{base_name}{sidecar_suffix}"
                if not sidecar_path.exists():
                    continue
                try:
                    with open(sidecar_path) as f:
                        sidecar_data = json.load(f)
                except (OSError, json.JSONDecodeError, ValueError, TypeError):
                    # Unreadable or malformed sidecar — try next candidate.
                    continue
                raw = sidecar_data.get("RecordingDuration")
                if raw is not None:
                    try:
                        dur = float(raw)
                    except (TypeError, ValueError):
                        return None
                    return dur if dur > 0 else None
                break  # only consult one sidecar variant per (dir, base)
    return None


# ─── FIF metadata helper ──────────────────────────────────────────────────


def _parse_fif_with_mne(fif_path: Path) -> tuple[dict[str, Any] | None, bool]:
    """Parse FIF metadata via MNE; ``on_split_missing="warn"`` lets git-annex hash-named files yield header data."""
    # Broken git-annex symlinks resolve to non-existent targets.
    if not fif_path.exists():
        return None, False
    try:
        resolved = fif_path.resolve()
        if not resolved.exists():
            return None, False
    except (OSError, RuntimeError):
        return None, False

    try:
        is_split = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            raw = mne.io.read_raw_fif(
                str(fif_path),
                preload=False,
                on_split_missing="warn",
                verbose=False,
            )
        for w in caught:
            if "split" in str(w.message).lower():
                is_split = True
                break

        try:
            result: dict[str, Any] = {}

            sfreq = raw.info.get("sfreq")
            if sfreq:
                result["sampling_frequency"] = float(sfreq)

            ch_names = raw.info.get("ch_names")
            if ch_names:
                result["ch_names"] = list(ch_names)
                result["nchans"] = len(ch_names)

            if raw.n_times and raw.n_times > 0:
                result["n_times"] = int(raw.n_times)

            return (result if result else None), is_split
        finally:
            try:
                raw.close()
            except (OSError, AttributeError):
                pass

    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError):
        # AttributeError: mne >=1.12 raises this from _fiff/open.py:151
        # when reading a malformed FIF (tag is None → tag.kind crashes).
        return None, False


# ─── Dataclasses ──────────────────────────────────────────────────────────


@dataclass
class CascadeContext:
    """Input bundle for one cascade run; derived fields populated in ``__post_init__``."""

    bids_dataset: Any
    bids_file: str

    # Derived in __post_init__.
    bids_file_path: Path = field(init=False)
    bids_root: Path = field(init=False)
    ext: str = field(init=False)
    dataset_id: str = field(init=False)
    bids_relpath: str = field(init=False)

    def __post_init__(self) -> None:
        self.bids_file_path = Path(self.bids_file)
        self.bids_root = Path(self.bids_dataset.bidsdir)
        self.ext = self.bids_file_path.suffix.lower()
        # The dataset id is the BIDS root dir name; bids_relpath is the file's
        # path RELATIVE to that root (matches NEMAR's records.json key and the
        # OpenNeuro S3 relpath). bids_file may be absolute (the local clone) or,
        # in tests, a bare name — fall back to the name when it is not under root.
        self.dataset_id = self.bids_root.name
        try:
            self.bids_relpath = str(self.bids_file_path.relative_to(self.bids_root))
        except ValueError:
            self.bids_relpath = self.bids_file_path.name


@dataclass
class CascadeResult:
    """Accumulated output of one cascade run; ``provenance[field]`` is the first source that filled it, or ``None``."""

    sampling_frequency: float | None = None
    nchans: int | None = None
    ntimes: int | None = None
    ch_names: list[str] | None = None
    recording_duration: float | None = None
    duration_seconds: float | None = None
    # NEMAR records.json ntimes, held back until no exact source produced one.
    nemar_ntimes: int | None = None
    fif_is_split: bool = False
    # A parser reported trials > 1: no length source may flatten the epochs.
    epoched: bool = False
    fif_continuations_ok: bool = True
    # Channels MNE reads at an implausible scale (EDF/BDF header range x unit).
    header_issues: list[str] = field(default_factory=list)
    provenance: dict[str, str | None] = field(
        default_factory=lambda: {f: None for f in _METADATA_FIELDS}
    )

    def stamp(self, source: str, field_name: str, old: Any, new: Any) -> None:
        """Record ``source`` as the provenance for ``field_name`` on first write."""
        if old is None and new is not None and self.provenance[field_name] is None:
            self.provenance[field_name] = source


# ntimes sources that are byte-exact (not arithmetic), so ntimes/sfreq is the
# ground-truth duration and should beat the rounded sidecar RecordingDuration.
# NEMAR's records.json ntimes is NOT one: it equals round(sfreq x
# recording_duration) (nm000242: 2,652,999 at 1000 Hz for 2652.999 s), and
# 341 of 964 values checked against MNE reads were one sample short.
_EXACT_NTIMES_SOURCES: frozenset[str] = frozenset(
    {PROV_BINARY_PARSER, PROV_MNE_FALLBACK, PROV_REMOTE_HEADER}
)


def correct_arithmetic_ntimes(ntimes: int, sfreq: float, ext: str) -> int:
    """Undo the sample a ``sfreq x RecordingDuration`` product loses.

    MNE-BIDS writes ``RecordingDuration = raw.times[-1] = (n - 1) / sfreq``, so
    the product is ``n - 1``. An EDF/BDF holds whole data records (1 s each in
    practice) and its sidecar duration may also omit the padded last record
    (nm000160: 772,839 vs 773,000), so round up to whole seconds. Elsewhere add
    the sample back only when that lands on a whole second (MNE-BIDS wrote a
    whole-second recording); any other value is kept as is.
    """
    whole = round(sfreq)
    if ntimes <= 0 or whole <= 0 or abs(sfreq - whole) > 1e-6:
        return ntimes
    if ext in (".edf", ".bdf"):
        return -(-ntimes // whole) * whole
    if ntimes % whole and (ntimes + 1) % whole == 0:
        return ntimes + 1
    return ntimes


def derive_duration_seconds(result: CascadeResult) -> None:
    """Fill ``duration_seconds``, keeping it consistent with ntimes. Provenance-stamped.

    Pure arithmetic — never reads signal. Order:
    1. When ``ntimes`` came from an EXACT source (binary header / file-size / MNE),
       ``ntimes / sfreq`` is the true duration — prefer it so duration_seconds and
       ntimes agree.
    2. Otherwise the sidecar ``RecordingDuration`` is authoritative.
    3. Otherwise derive from an approximate ``ntimes / sfreq``.
    """
    if result.duration_seconds is not None:
        return

    has_sfreq = bool(result.sampling_frequency and result.sampling_frequency > 0)
    has_ntimes = bool(result.ntimes and result.ntimes > 0)
    ntimes_is_exact = result.provenance.get("ntimes") in _EXACT_NTIMES_SOURCES

    if has_sfreq and has_ntimes and ntimes_is_exact:
        result.duration_seconds = float(result.ntimes) / float(
            result.sampling_frequency
        )
        if result.provenance.get("duration_seconds") is None:
            result.provenance["duration_seconds"] = PROV_DERIVED
        return

    if result.recording_duration is not None and result.recording_duration > 0:
        result.duration_seconds = float(result.recording_duration)
        if result.provenance.get("duration_seconds") is None:
            result.provenance["duration_seconds"] = PROV_SIDECAR_ARITHMETIC
        return

    if has_sfreq and has_ntimes:
        result.duration_seconds = float(result.ntimes) / float(
            result.sampling_frequency
        )
        if result.provenance.get("duration_seconds") is None:
            result.provenance["duration_seconds"] = PROV_DERIVED


# ─── Step Protocol + concrete implementations ─────────────────────────────


class CascadeStep(Protocol):
    """Protocol for cascade steps; each mutates ``result`` in-place."""

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None: ...


class NemarRecordsStep:
    """Step 0: seed from NEMAR's exact upstream ``records.json`` signal_summary.

    Runs *first* so its byte-exact values win first-writer; every later step
    fills only the fields NEMAR left ``null``. A no-op for non-NEMAR datasets,
    when the file is absent from ``records.json``, or when offline — so the
    digest of any non-NEMAR dataset (and the golden-master snapshots) is
    byte-for-byte unchanged. Never raises (FormatParser contract).

    ``ctx.dataset_id`` / ``ctx.bids_relpath`` are the canonical key into NEMAR's
    ``records.json`` (the same relpath OpenNeuro addresses on S3).
    """

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        summary = _nemar_records.signal_summary(ctx.dataset_id, ctx.bids_relpath)
        if not summary:
            return
        for field_name in ("sampling_frequency", "nchans"):
            value = summary.get(field_name)
            if value is not None and getattr(result, field_name) is None:
                setattr(result, field_name, value)
                result.stamp(PROV_NEMAR_RECORDS, field_name, None, value)
        # ntimes is arithmetic (see _EXACT_NTIMES_SOURCES): exact header and
        # file-size sources must beat it, so SidecarArithmeticStep applies it.
        result.nemar_ntimes = summary.get("ntimes")
        # recording_duration is not a provenance-tracked field (it feeds
        # derive_duration_seconds), so set it directly without stamping.
        rec_dur = summary.get("recording_duration")
        if rec_dur is not None and result.recording_duration is None:
            result.recording_duration = rec_dur


class MneBidsStep:
    """Step 1: ``EEGBIDSDataset`` attribute getters (mne_bids backend)."""

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        bd = ctx.bids_dataset
        try:
            sf = bd.get_bids_file_attribute("sfreq", ctx.bids_file)
            nc = bd.get_bids_file_attribute("nchans", ctx.bids_file)
            # RecordingDuration via the mne_bids getter, which matches sidecars
            # CASE-INSENSITIVELY (e.g. data ``task-Rest`` vs sidecar ``task-rest``).
            # Captured here so parser-less formats keep getting ntimes on a
            # case-sensitive filesystem; the exact-case walker in
            # SidecarArithmeticStep is only a fallback.
            dur = bd.get_bids_file_attribute("duration", ctx.bids_file)
        except (FileNotFoundError, OSError):
            # Broken git-annex symlink on the BIDS sidecar JSON.
            sf = nc = dur = None

        if sf:
            result.sampling_frequency = float(sf)
            result.provenance["sampling_frequency"] = PROV_MNE_BIDS
        if nc:
            result.nchans = int(nc)
            result.provenance["nchans"] = PROV_MNE_BIDS
        if dur is not None:
            try:
                duration = float(dur)
            except (TypeError, ValueError):
                duration = None
            if duration and duration > 0:
                result.recording_duration = duration
        # NOTE: ntimes is intentionally NOT taken here. mne_bids computes it as
        # round(sfreq * RecordingDuration) — an APPROXIMATE value that must not
        # suppress the exact header/file-size counts produced by later steps.
        # Sidecar-arithmetic ntimes is filled last, by SidecarArithmeticStep.

        # channel_labels reads channels.tsv via mne_bids — same provenance bucket.
        try:
            ch_names = bd.channel_labels(ctx.bids_file)
        except (FileNotFoundError, OSError, ValueError, KeyError, AttributeError):
            ch_names = None
        if ch_names:
            result.ch_names = ch_names
            result.provenance["ch_names"] = PROV_MNE_BIDS
            # channel_labels count is more complete than sidecar *ChannelCount sums;
            # overwrite the value but only claim provenance if not yet stamped.
            if result.provenance["nchans"] is None:
                result.provenance["nchans"] = PROV_MNE_BIDS
            result.nchans = len(ch_names)


class ModalitySidecarStep:
    """Step 2: modality JSON sidecar with BIDS-inheritance walk."""

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        sf_before = result.sampling_frequency
        n_before = result.nchans
        sf, nc = extract_sfreq_nchans_from_modality_sidecar(
            ctx.bids_file_path, ctx.bids_root, sf_before, n_before
        )
        result.sampling_frequency = sf
        result.nchans = nc
        result.stamp(PROV_MODALITY_SIDECAR, "sampling_frequency", sf_before, sf)
        result.stamp(PROV_MODALITY_SIDECAR, "nchans", n_before, nc)


class ChannelsTsvStep:
    """Step 3: ``channels.tsv`` with BIDS-inheritance walk."""

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        sf_before = result.sampling_frequency
        n_before = result.nchans
        sf, nc = extract_sfreq_nchans_from_channels_tsv(
            ctx.bids_file_path, ctx.bids_root, sf_before, n_before
        )
        result.sampling_frequency = sf
        result.nchans = nc
        result.stamp(PROV_CHANNELS_TSV, "sampling_frequency", sf_before, sf)
        result.stamp(PROV_CHANNELS_TSV, "nchans", n_before, nc)


def header_names_win(
    result: CascadeResult, names: list[str] | None, source: str
) -> None:
    """Take the data file's channel names when the sidecar lists another number.

    Raw is the truth (Bruno, 2026-10-21): on006910 channels.tsv names 128
    contacts ``A1``..``B64``; the EDF holds 49 bipolar ``POL B10-B18``.. signals.
    ``names`` are the header's, as MNE reads them; ``None`` (absent, or two
    labels collide) keeps the sidecar names. Equal counts keep the sidecar.
    """
    if names and result.ch_names and len(names) != len(result.ch_names):
        result.ch_names = list(names)
        result.provenance["ch_names"] = source


def _local_edf_channel_names(path: Path) -> list[str] | None:
    """Header channel names of a local EDF/BDF (:func:`_edf_header.edf_channel_names`)."""
    try:
        with open(path, "rb") as f:
            n_signals = _edf_header.edf_n_signals(f.read(_edf_header.EDF_HEADER_LEN))
            if not n_signals:
                return None
            return _edf_header.edf_channel_names(f.read(16 * n_signals), n_signals)
    except OSError:
        return None


def _parsed_header_names(md: dict[str, Any]) -> list[str] | None:
    """A BrainVision/EEGLAB header's channel names, when they are the file's.

    The parsers name channels as MNE does ([Channel Infos] with an escaped
    comma and ``Ch<n>`` for an empty name; EEGLAB ``chanlocs.labels``). They
    count only when there is one per channel of the header and no two collide
    (MNE would rename those). on003702 channels.tsv lists 59 of the vhdr's 64
    channels (no Fp1, Fpz, M1, M2, EOG); on004917/on005571 add ``Ref`` and
    ``Gnd``, which are not channels of the file (2026-11-03).
    """
    names = [str(n) for n in md.get("ch_names") or []]
    nchans = md.get("nchans")
    if not names or len(set(names)) != len(names):
        return None
    if nchans is not None and int(nchans) != len(names):
        return None
    return names


class BinaryParserStep:
    """Step 4: per-extension binary parser via the format registry."""

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        parser = get_parser_for_extension(ctx.ext)
        if parser is None:
            return

        # Skip when all four fields are already populated.
        if (
            result.sampling_frequency
            and result.nchans
            and result.ntimes
            and result.ch_names
        ):
            return

        md = parser(ctx.bids_file_path)
        if not md:
            return
        if (md.get("trials") or 1) > 1:
            # Epoched: n_samples is one epoch, not the recording (QA of #501).
            result.epoched = True
            md = {k: v for k, v in md.items() if k not in ("n_samples", "n_times")}

        sf_before = result.sampling_frequency
        n_before = result.nchans
        nt_before = result.ntimes
        ch_before = result.ch_names

        result.sampling_frequency = sf_before or md.get("sampling_frequency")
        # The reader takes the rate from the header; a sidecar holds the nominal
        # rate (on007605: 1000 vs SamplingInterval 999.976914 us).
        header_sf = md.get("sampling_frequency")
        if sf_before and header_sf and abs(float(header_sf) - float(sf_before)) > 1e-9:
            result.sampling_frequency = float(header_sf)
            result.provenance["sampling_frequency"] = PROV_BINARY_PARSER
        result.nchans = n_before or md.get("nchans")
        # Likewise the header's channel count (on005815: NumberOfChannels=30, channels.tsv 31).
        if n_before and md.get("nchans") and md["nchans"] != n_before:
            result.nchans = int(md["nchans"])
            result.provenance["nchans"] = PROV_BINARY_PARSER
        result.ntimes = nt_before or md.get("n_times") or md.get("n_samples")
        result.ch_names = ch_before or md.get("ch_names")

        for fname, old, new in (
            ("sampling_frequency", sf_before, result.sampling_frequency),
            ("nchans", n_before, result.nchans),
            ("ntimes", nt_before, result.ntimes),
            ("ch_names", ch_before, result.ch_names),
        ):
            result.stamp(PROV_BINARY_PARSER, fname, old, new)
        if md.get("ch_names") and ch_before and len(md["ch_names"]) != len(ch_before):
            if ctx.ext in (".edf", ".bdf"):
                names = _local_edf_channel_names(ctx.bids_file_path)
            elif ctx.ext in (".vhdr", ".set"):
                names = _parsed_header_names(md)
            else:
                names = None
            header_names_win(result, names, PROV_BINARY_PARSER)


class SizeArithmeticStep:
    """Zero-byte ntimes from file SIZE alone (annex key / os.stat — no signal read).

    Currently handles the EEGLAB external ``.set`` case: when ``ntimes`` is still
    missing, ``nchans`` is known, and a companion ``.fdt`` (or its annex pointer)
    is resolvable, ``n_times = fdt_size / (nchans x 4)`` via
    :func:`_set_parser._fdt_n_times`. EDF/BDF size-arithmetic is intentionally
    NOT done here — it is unsafe without the 256-byte main header (EDF+
    annotations channel), so it lives behind the ranged :class:`RemoteHeaderStep`.

    Placed AFTER the local binary parsers (which are exact) and BEFORE the MNE
    fallback. Fetches 0 bytes. Never raises (FormatParser contract).
    """

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        if result.ntimes is not None or result.epoched:
            # Epoched: the .fdt holds all trials; size / (nchans x 4) would
            # flatten them into a continuous length (QA round 2 of #501).
            return
        if ctx.ext != ".set":
            return
        if not result.nchans:
            return
        try:
            fdt_path = ctx.bids_file_path.with_suffix(".fdt")
            n_times = _set_parser._fdt_n_times(fdt_path, result.nchans)
        except Exception:  # noqa: BLE001
            # Defensive: the helper already swallows recoverable failures, but
            # the cascade must never raise on a single record.
            return
        if n_times is not None:
            nt_before = result.ntimes
            result.ntimes = n_times
            result.stamp(PROV_SIZE_ARITHMETIC, "ntimes", nt_before, result.ntimes)


class MneFallbackStep:
    """Step 5: MNE fallbacks for VHDR ntimes and FIF metadata + split detection."""

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        # --- VHDR: try MNE for n_times specifically (needs binary companion). ---
        if ctx.ext == ".vhdr" and not result.ntimes:
            raw = None
            try:
                raw = mne.io.read_raw_brainvision(
                    str(ctx.bids_file_path), preload=False, verbose=False
                )
                if raw.n_times and raw.n_times > 0:
                    result.ntimes = int(raw.n_times)
                    if result.provenance["ntimes"] is None:
                        result.provenance["ntimes"] = PROV_MNE_FALLBACK
            except Exception:  # noqa: BLE001
                # Missing companion file, malformed header, unsupported variant,
                # or a git-annex POINTER file mistaken for a header (shallow
                # clones surface e.g. configparser.NoSectionError here). Any
                # parse failure degrades to the next tier — never fatal.
                pass
            finally:
                if raw is not None:
                    try:
                        raw.close()
                    except (OSError, AttributeError):
                        pass

        # --- FIF: full-record fallback + split detection. ---
        if ctx.ext == ".fif" and (
            not result.sampling_frequency or not result.nchans or not result.ntimes
        ):
            fif_metadata, fif_is_split = _parse_fif_with_mne(ctx.bids_file_path)
            result.fif_is_split = fif_is_split
            if fif_metadata:
                sf_before = result.sampling_frequency
                n_before = result.nchans
                nt_before = result.ntimes
                ch_before = result.ch_names

                result.sampling_frequency = sf_before or fif_metadata.get(
                    "sampling_frequency"
                )
                result.nchans = n_before or fif_metadata.get("nchans")
                result.ntimes = nt_before or fif_metadata.get("n_times")
                result.ch_names = ch_before or fif_metadata.get("ch_names")

                for fname, old, new in (
                    ("sampling_frequency", sf_before, result.sampling_frequency),
                    ("nchans", n_before, result.nchans),
                    ("ntimes", nt_before, result.ntimes),
                    ("ch_names", ch_before, result.ch_names),
                ):
                    result.stamp(PROV_MNE_FALLBACK, fname, old, new)


class RemoteHeaderStep:
    """Opt-in ranged remote header read — gated by ``EEGDASH_REMOTE_HEADERS``.

    Unset (or any other value) → a complete no-op, so the local/shallow path
    and the digest golden masters are byte-for-byte unchanged. ``1`` reads the
    header before any arithmetic. ``missing`` reads only EDF/BDF headers, for
    every record no exact source sized, also before the arithmetic (a sidecar
    duration can be up to one data record longer than the file, on008082); the
    ``last_resort=True`` variant retries after :class:`SidecarArithmeticStep`
    (nm000281: 2,785 recordings whose sidecars lack RecordingDuration). When ON, it
    resolves a missing
    EDF/BDF ``ntimes`` by fetching ONLY the 256-byte main header over an HTTP
    Range read (:class:`_remote_header.RangeReader`) and computing the
    annotation-safe record-count formula
    (:func:`_edf_header.edf_n_times_from_main_header`).

    Placed as a last-resort step (after the MNE fallback, before the
    sidecar-arithmetic approximation) so any exact/local source still wins.
    Never raises (FormatParser contract) — any locate/fetch/parse failure
    degrades silently to the next tier.

    Three ranged paths are wired, each fetching only header bytes:
    EDF/BDF (256-byte main header), MEF3 ``.mefd`` (the ≤16-KB ``.tmet``),
    and SNIRF (HDF5 metadata via a :class:`_remote_header.RangeReader`
    file-like). All other extensions are skipped.
    """

    def __init__(self, last_resort: bool = False) -> None:
        self.last_resort = last_resort

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        mode = os.environ.get("EEGDASH_REMOTE_HEADERS")
        edf = ctx.ext in (".edf", ".bdf")
        if self.last_resort:
            # MEF3 has no exact local source on a shallow clone (on004624).
            if mode != "missing" or not (edf or ctx.ext in (".mefd", ".set", ".ds")):
                return
        elif mode != "1" and not (mode == "missing" and (edf or ctx.ext == ".snirf")):
            # opt-in only; default OFF keeps snapshots byte-identical. ``missing``
            # reads EDF/BDF headers here, BEFORE the sidecar arithmetic: whole
            # data records make sfreq x RecordingDuration up to one record too
            # long (on008082: 158,104 vs 131 x 6 s x 200 Hz = 157,200). SNIRF too:
            # its time vector, not the sidecar, sets the rate (on007554).
            return
        if result.ntimes is not None and (result.nchans is not None or not edf):
            return
        try:
            if edf:
                self._fill_edf(ctx, result)
            elif ctx.ext == ".mefd":
                self._fill_mefd(ctx, result)
            elif ctx.ext == ".set" and self.last_resort:
                self._fill_set(ctx, result)
            elif ctx.ext == ".ds" and self.last_resort:
                self._fill_ctf(ctx, result)
            elif ctx.ext == ".snirf":
                self._fill_snirf(ctx, result)
        except Exception:  # noqa: BLE001
            # Any transport/parse failure → next tier; never raise on a record.
            return

    # ── per-format ranged readers ────────────────────────────────────────

    def _fill_edf(self, ctx: CascadeContext, result: CascadeResult) -> None:
        _size, url = _remote_header.locate(
            {"dataset": ctx.dataset_id, "bids_relpath": ctx.bids_relpath}
        )
        if not url:
            url = _nemar_object_url(ctx)
        if not url:
            return  # no derivable URL → drop to T3
        # block == the 256-byte main header → fetch EXACTLY 256 bytes (the
        # whole point: few bytes). The annotation-safe record-count formula
        # needs only the main header, not the per-signal headers.
        reader = _remote_header.RangeReader(url, block=_edf_header.EDF_HEADER_LEN)
        buf = reader.read(0, _edf_header.EDF_HEADER_LEN)
        if not buf:
            return
        n_signals = _edf_header.edf_n_signals(buf)
        # One ranged request for all signal headers: a 256-byte block made this
        # n_signals round trips (nm000108: 12,625 requests for 100 headers,
        # past the 1800 s per-dataset digest limit).
        sig = (
            reader.read_once(_edf_header.EDF_HEADER_LEN, 256 * n_signals)
            if n_signals
            else b""
        ) or b""
        if n_signals and len(sig) >= 256 * n_signals:
            result.header_issues = _edf_header.edf_scale_issues(
                sig,
                n_signals,
                channels_tsv_units(ctx.bids_file_path, ctx.bids_root),
            )
        # The signal headers give the rate, length and channels MNE reads; they
        # beat the sidecar (on006465: 1000 samples per 1 s record, sidecar 500 Hz).
        shape = _edf_header.edf_raw_shape(buf, sig)
        if shape is not None:
            for name, value in zip(
                ("sampling_frequency", "ntimes", "nchans"), shape, strict=True
            ):
                if getattr(result, name) != value:
                    setattr(result, name, value)
                    result.provenance[name] = PROV_REMOTE_HEADER
            header_names_win(
                result,
                _edf_header.edf_channel_names(sig, n_signals),
                PROV_REMOTE_HEADER,
            )
            return
        n_times = _edf_header.edf_n_times_from_main_header(
            buf, result.sampling_frequency
        )
        if result.ntimes is None and n_times is not None and n_times > 0:
            result.ntimes = int(n_times)
            result.stamp(PROV_REMOTE_HEADER, "ntimes", None, result.ntimes)
        # nchans needs the 16-byte labels after the main header (ds005841: no channels.tsv)
        if result.nchans is None and n_signals:
            nchans = _edf_header.edf_data_channel_count(
                sig[: 16 * n_signals], n_signals
            )
            if nchans:
                result.nchans = nchans
                result.stamp(PROV_REMOTE_HEADER, "nchans", None, nchans)

    def _fill_mefd(self, ctx: CascadeContext, result: CascadeResult) -> None:
        # ctx.bids_file_path is the ``.mefd`` directory; the n_times count lives
        # in the first ``.tmet`` inside it. Located by name only (no read), so a
        # not-present git-annex pointer still resolves.
        tmet = _mef3_parser.find_first_tmet(ctx.bids_file_path)
        if tmet is None:
            return
        # The ranged read targets the .tmet INSIDE the .mefd dir, not the .mefd
        # itself — so this relpath is tmet-relative, distinct from ctx.bids_relpath.
        try:
            relpath = tmet.relative_to(ctx.bids_root)
        except ValueError:
            relpath = Path(tmet.name)
        _size, url = _remote_header.locate(
            {"dataset": ctx.dataset_id, "bids_relpath": str(relpath)}
        )
        if not url:
            url = _nemar_object_url(ctx, tmet)
        if not url:
            return  # no derivable URL → drop to T3
        # The ``.tmet`` header is ~16 KB; one ranged GET of 20 KB covers it.
        data = _parser_utils.fetch_bytes_from_s3(url, max_bytes=20000)
        if not data:
            return
        sfreq = result.sampling_frequency or _mef3_parser.tmet_sfreq_from_bytes(data)
        n_times = _mef3_parser.tmet_n_times_from_bytes(data, sfreq)
        if n_times is not None and n_times > 0:
            nt_before = result.ntimes
            result.ntimes = int(n_times)
            result.stamp(PROV_REMOTE_HEADER, "ntimes", nt_before, result.ntimes)

    def _fill_snirf(self, ctx: CascadeContext, result: CascadeResult) -> None:
        _size, url = _remote_header.locate(
            {"dataset": ctx.dataset_id, "bids_relpath": ctx.bids_relpath}
        )
        if not url:
            url = _nemar_object_url(ctx)
        if not url:
            return  # no derivable URL → drop to T3
        # RangeReader is the seekable HDF5-over-Range file-like; reading
        # ``.shape`` fetches only HDF5 metadata blocks (zero signal). HDF5 object
        # headers are NOT guaranteed near the start (a real 80 MB SNIRF needed a
        # metadata block ~31 MB in), so a larger budget than the EDF default is
        # required — but the actual fetch is still tiny (~0.2% of the file). A
        # blown budget / h5py error is caught by the outer guard in ``fill``.
        reader = _remote_header.RangeReader(url, budget=_SNIRF_RANGE_BUDGET)
        # The time vector's rate beats the sidecar's (on007554: 0.02 s steps, sidecar 10 Hz).
        sfreq, n_times = _remote_header.read_h5(
            reader, _snirf_parser.snirf_rate_and_n_times_from_fileobj
        )
        if n_times is not None and n_times > 0:
            nt_before = result.ntimes
            result.ntimes = int(n_times)
            result.stamp(PROV_REMOTE_HEADER, "ntimes", nt_before, result.ntimes)
        if sfreq and result.sampling_frequency != sfreq:
            result.sampling_frequency = sfreq
            result.provenance["sampling_frequency"] = PROV_REMOTE_HEADER

    def _fill_set(self, ctx: CascadeContext, result: CascadeResult) -> None:
        """Size an annexed EEGLAB ``.set`` from its public object (continuous only).

        MAT-v7.3 (HDF5) is read by range, scalars only (on004105: ~0.4 MB of
        674 MB). MAT-v5 cannot be range-read, so it is fetched whole, and only
        under the loadmat ceiling (on007822: 4.1 MB). An epoched ``.set``
        (trials > 1) is skipped: its ``pnts`` is one epoch.
        """
        _size, url = _remote_header.locate(
            {"dataset": ctx.dataset_id, "bids_relpath": ctx.bids_relpath}
        )
        url = url or _nemar_object_url(ctx)
        if not url:
            return
        reader = _remote_header.RangeReader(url, budget=_SNIRF_RANGE_BUDGET)
        magic = reader.read(10)
        reader.seek(0)
        # MAT-v7.3 is HDF5 behind a 512-byte "MATLAB 7.3 MAT-file" text block.
        if magic.startswith((b"MATLAB 7.3", b"\x89HDF")):
            import h5py  # noqa: PLC0415 — optional, as in _set_parser

            with h5py.File(reader, "r") as f:
                fields = _set_parser.set_fields_from_h5(f)
        else:
            size = _file_utils.parse_annex_size(
                _file_utils.get_annex_file_key(ctx.bids_file_path) or ""
            )
            if not size or size > _set_parser._SET_EMBEDDED_LOADMAT_CEILING:
                return
            data = _parser_utils.fetch_bytes_from_s3(url, max_bytes=size, timeout=120.0)
            if not data:
                return
            with tempfile.TemporaryDirectory() as tmp:
                local = Path(tmp) / ctx.bids_file_path.name
                local.write_bytes(data)
                fields = _set_parser.parse_set_metadata(local) or {}
        if (fields.get("trials") or 1) > 1:
            return
        n_times = fields.get("n_samples")
        if n_times and result.ntimes is None:
            result.ntimes = int(n_times)
            result.stamp(PROV_REMOTE_HEADER, "ntimes", None, result.ntimes)
        sfreq = fields.get("sampling_frequency")
        if sfreq and result.sampling_frequency is None:
            result.sampling_frequency = float(sfreq)
            result.stamp(PROV_REMOTE_HEADER, "sampling_frequency", None, sfreq)

    def _fill_ctf(self, ctx: CascadeContext, result: CascadeResult) -> None:
        """Size an annexed CTF ``.ds`` exactly as ``mne.io.read_raw_ctf`` does (on002761).

        Fetches the ~3 MB ``.res4`` and, per ``.meg4`` file, the SCLK01 clock
        samples MNE's default ``system_clock='truncate'`` inspects: the count
        stops at the clock's first zero (``_get_sample_info``). Files are taken in
        MNE's order (``.meg4``, ``.1_meg4``, ...), stopping at the first missing
        or empty one. Byte divisibility alone is not enough (QA of #501). Any
        failed check, no valid sample, or a clock read over
        ``_CTF_CLOCK_MAX_BYTES`` leaves the recording unsized.
        """
        d = ctx.bids_file_path
        if not d.is_dir():
            return
        stem = d.name[: -len(".ds")]
        res4 = d / f"{stem}.res4"
        if not (res4.exists() or res4.is_symlink()):
            return
        url = self._object_url(ctx, res4)
        size = _annex_size(res4)
        if not url or not size or size > _CTF_RES4_MAX_BYTES:
            return
        data = _parser_utils.fetch_bytes_from_s3(url, max_bytes=size, timeout=120.0)
        if not data:
            return
        info = _ctf_res4_from_bytes(data, d.name)
        nsamp, nchan = int(info["nsamp"]), int(info["nchan"])
        if nsamp <= 0 or nchan <= 0:
            return
        clock = _ctf_clock_index(info)
        total, budget = 0, _CTF_CLOCK_MAX_BYTES
        for k in range(_CTF_MAX_SPLITS + 1):
            meg4 = d / (f"{stem}.meg4" if k == 0 else f"{stem}.{k}_meg4")
            if not (meg4.exists() or meg4.is_symlink()):
                break
            if k == _CTF_MAX_SPLITS:
                return  # more split files than the cap: length not proven
            n_samp, budget = self._ctf_file_samples(
                ctx, meg4, nsamp, nchan, clock, budget
            )
            if n_samp is None:
                return  # not provable: leave unsized
            if n_samp == 0:
                break
            total += n_samp
        if total and result.ntimes is None:
            result.ntimes = int(total)
            result.stamp(PROV_REMOTE_HEADER, "ntimes", None, result.ntimes)
        if total and info.get("sfreq") and result.sampling_frequency is None:
            result.sampling_frequency = float(info["sfreq"])
            result.stamp(
                PROV_REMOTE_HEADER,
                "sampling_frequency",
                None,
                result.sampling_frequency,
            )

    def _object_url(self, ctx: CascadeContext, path: Path) -> str | None:
        relpath = str(path.relative_to(ctx.bids_root))
        _size, url = _remote_header.locate(
            {"dataset": ctx.dataset_id, "bids_relpath": relpath}
        )
        return url or _nemar_object_url(ctx, path)

    def _ctf_file_samples(
        self,
        ctx: CascadeContext,
        meg4: Path,
        nsamp: int,
        nchan: int,
        clock: int | None,
        budget: int,
    ) -> tuple[int | None, int]:
        """``n_samp`` of one ``.meg4`` per MNE's truncate rule, and the budget left."""
        size = _annex_size(meg4)
        trial_bytes = 4 * nsamp * nchan
        if not size or (size - _CTF_HEADER) % trial_bytes:
            return None, budget  # MNE raises: not a whole number of trials
        n_samp_tot = (size - _CTF_HEADER) // (4 * nchan)
        if clock is None:
            return n_samp_tot, budget
        url = self._object_url(ctx, meg4)
        if not url:
            return None, budget
        for trial in range(n_samp_tot // nsamp):
            budget -= 4 * nsamp
            if budget < 0:
                return None, budget
            offset = _CTF_HEADER + (trial * nsamp * nchan + clock * nsamp) * 4
            raw = _parser_utils.fetch_bytes_from_s3(
                url, start=offset, max_bytes=4 * nsamp, timeout=120.0
            )
            if not raw or len(raw) != 4 * nsamp:
                return None, budget
            zeros = np.flatnonzero(np.frombuffer(raw, ">i4") == 0)
            if zeros.size:
                return trial * nsamp + int(zeros[0]), budget
        return n_samp_tot, budget


#: Split ``.meg4`` files read per recording; more leaves it unsized.
_CTF_MAX_SPLITS = 1000
#: CTF ``.meg4`` files start with an 8-byte header (``CTF.HEADER_SIZE``).
_CTF_HEADER = 8
#: Clock bytes read per recording for the truncate check (on002761: 2.2 MB).
_CTF_CLOCK_MAX_BYTES = 16 * 1024 * 1024


def _annex_size(path: Path) -> int | None:
    return _file_utils.parse_annex_size(_file_utils.get_annex_file_key(path) or "")


def _ctf_clock_index(info: dict[str, Any]) -> int | None:
    """Index of the SCLK01 system-clock channel, as ``_get_sample_info`` finds it."""
    from mne.io.ctf.constants import CTF  # noqa: PLC0415

    names = list(info.get("ch_names") or [])
    clock = names.index(CTF.SYSTEM_CLOCK_CH) if CTF.SYSTEM_CLOCK_CH in names else None
    for k, ch in enumerate(info.get("chs") or []):
        if ch.get("ch_name") == CTF.SYSTEM_CLOCK_CH:
            return k
    return clock


#: A CTF ``.res4`` is ~3 MB (on002761: 3,341,749 B); refuse anything far larger.
_CTF_RES4_MAX_BYTES = 16 * 1024 * 1024


def _ctf_res4_from_bytes(data: bytes, ds_name: str) -> dict[str, Any]:
    """``nsamp``/``nchan``/``sfreq`` of a ``.res4`` held in memory, via MNE's reader."""
    from mne.io.ctf.res4 import _read_res4  # noqa: PLC0415 — private, header only

    with tempfile.TemporaryDirectory() as tmp:
        ds = Path(tmp) / ds_name
        ds.mkdir()
        (ds / (ds_name[: -len(".ds")] + ".res4")).write_bytes(data)
        return _read_res4(str(ds))


def _nemar_object_url(ctx: CascadeContext, path: Path | None = None) -> str | None:
    """Public NEMAR object URL of a clone's git-annex file, or ``None``.

    NEMAR serves public objects by annex key only, on the virtual-hosted
    endpoint (the path-style ``s3.amazonaws.com/nemar/...`` answers
    PermanentRedirect).
    """
    if _source_from_dataset_id(ctx.dataset_id) != "nemar":
        return None
    key = _file_utils.get_annex_file_key(path or ctx.bids_file_path)
    if not key:
        return None
    return f"https://nemar.s3.amazonaws.com/{ctx.dataset_id}/objects/{key}"


class SidecarArithmeticStep:
    """Last resort: ``ntimes = round(sfreq * RecordingDuration)`` when no EXACT source produced it.

    Runs after the binary/MNE steps so an exact header-struct / file-size / MNE
    sample count always wins. The arithmetic value is APPROXIMATE — BIDS
    ``RecordingDuration`` is stored at limited precision, so this can be off by a
    few samples — and is therefore only used to fill a still-missing ntimes.
    Always records ``recording_duration`` so ``duration_seconds`` can derive from
    the authoritative sidecar value even when ntimes came from an exact source.

    NEMAR's records.json ntimes (held in ``nemar_ntimes``) is the same product
    computed upstream, so it is applied here too, ahead of the local sidecar.
    Both go through :func:`correct_arithmetic_ntimes`.
    """

    def fill(self, ctx: CascadeContext, result: CascadeResult) -> None:
        if result.recording_duration is None:
            result.recording_duration = extract_recording_duration_from_sidecar(
                ctx.bids_file_path, ctx.bids_root
            )
        if result.ntimes is not None or result.epoched:
            # Epoched: rate x RecordingDuration (or NEMAR's same product) is not a
            # recording sample count. recording_duration above stays as metadata.
            return
        sfreq = float(result.sampling_frequency or 0.0)
        if result.nemar_ntimes:
            source, ntimes = PROV_NEMAR_RECORDS, int(result.nemar_ntimes)
        elif sfreq and result.recording_duration and result.recording_duration > 0:
            source = PROV_SIDECAR_ARITHMETIC
            ntimes = round(sfreq * float(result.recording_duration))
        else:
            return
        result.ntimes = correct_arithmetic_ntimes(ntimes, sfreq, ctx.ext)
        result.stamp(source, "ntimes", None, result.ntimes)


# ─── Cascade runner ───────────────────────────────────────────────────────


class MetadataCascade:
    """Runs cascade steps in order; first writer per field wins. Inject ``steps`` in tests."""

    def __init__(self, steps: tuple[CascadeStep, ...] | None = None) -> None:
        self.steps = steps or (
            NemarRecordsStep(),
            MneBidsStep(),
            ModalitySidecarStep(),
            ChannelsTsvStep(),
            BinaryParserStep(),
            SizeArithmeticStep(),
            MneFallbackStep(),
            RemoteHeaderStep(),
            SidecarArithmeticStep(),
            RemoteHeaderStep(last_resort=True),
        )

    def run(self, ctx: CascadeContext) -> CascadeResult:
        result = CascadeResult()
        for step in self.steps:
            step.fill(ctx, result)
        derive_duration_seconds(result)
        return result
