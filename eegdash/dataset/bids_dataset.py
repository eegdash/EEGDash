# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Local BIDS dataset interface for EEGDash.

This module provides the EEGBIDSDataset class for interfacing with local BIDS
datasets on the filesystem, parsing metadata, and retrieving BIDS-related information.
"""

import fnmatch
import os
import re
import time
import warnings
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
from mne_bids import (
    BIDSPath,
    get_entities_from_fname,
    read_participants,
)
from mne_bids.config import (
    ALLOWED_DATATYPE_EXTENSIONS,
    ALLOWED_PATH_ENTITIES_SHORT,
    EPHY_ALLOWED_DATATYPES,
    reader,
)
from mne_bids.path import _find_best_candidates
from mne_bids.read import _read_json_object
from mne_bids.tsv_handler import _from_tsv

# Known companion/sidecar files for specific formats (BIDS spec requirement)
# These files must be downloaded together with the primary file
_COMPANION_FILES = {
    ".set": [".fdt"],  # EEGLAB: data file
    ".vhdr": [".eeg", ".vmrk"],  # BrainVision: data + marker files
}

# Modality directory aliases - different sources use different naming conventions
# BIDS spec uses 'nirs' but some sources (NEMAR, older datasets) use 'fnirs'
_MODALITY_DIR_ALIASES = {
    "nirs": ["nirs", "fnirs"],
    "fnirs": ["nirs", "fnirs"],
}


_ENTITIES = frozenset(ALLOWED_PATH_ENTITIES_SHORT.values())

# The <kind>ChannelCount fields of a BIDS sidecar, summed into nchans
_CHANNEL_COUNT_KINDS = "EEG MEG MEGREF iEEG NIRS EOG ECG EMG Misc Trigger".split()


def position_sidecars(bids_relpath: str, relpaths: Iterable[str]) -> list[str]:
    """Return the electrodes.tsv and coordsystem.json MNE-BIDS weighs for a recording.

    ``relpaths`` are the dataset's files, relative to its root. By BIDS
    inheritance a sidecar in the recording's folder, or in a parent folder up to
    the subject's, applies unless one of its entities contradicts the
    recording's (``sub-01_acq-1min_space-MNI152NLin2009aSym_electrodes.tsv`` for
    ``sub-01_task-x_acq-1min_ieeg.vhdr``). Of those, MNE-BIDS reads the best
    match (``_find_best_candidates``); every tie is returned, such as one file
    per ``space-`` label.
    """
    rec = PurePosixPath(bids_relpath)
    subject = rec.parts[0]
    if not subject.startswith("sub-"):
        return []
    folders = {rec.parents[i] for i in range(len(rec.parts) - 1)}
    entities = get_entities_from_fname(rec.name, on_error="ignore")
    relpaths = list(relpaths)
    found = []
    # ponytail: dataset-root sidecars (no sub- entity) are not looked for; no
    # catalogue iEEG deposit has one. MNE-BIDS reads them when no subject one fits.
    # Deletable for find_matching_sidecar(inherit=True) once mne-bids #1751
    # (space-* electrodes) merges; until then it drops the space- ties.
    for suffix in ("_electrodes.tsv", "_coordsystem.json"):
        candidates = sorted(
            p
            for p in relpaths
            if p.endswith(suffix)
            and PurePosixPath(p).parent in folders
            and PurePosixPath(p).name.startswith(f"{subject}_")
        )
        found += _find_best_candidates(entities, candidates)
    return found


_RACY_NS = 2_000_000_000


@lru_cache(maxsize=256)
def _dir_names(path: str, mtime_ns: int) -> tuple[str, ...]:
    return tuple(sorted(os.listdir(path)))


def glob_dir(directory: Path, pattern: str) -> list[Path]:
    """``directory.glob(pattern)`` (one level, sorted) from a cached listing.

    Per-recording sidecar lookups re-list the same directory; with 22,507 files
    in one folder (nm000359) that is quadratic. The listing is keyed on the
    directory's mtime, so adding or removing a file invalidates it.
    """
    try:
        mtime_ns = os.stat(directory).st_mtime_ns
    except OSError:
        return []
    if time.time_ns() - mtime_ns < _RACY_NS:
        # ponytail: "racy git" rule. A file added within the filesystem's mtime
        # granularity (1 s on some) may not change mtime, so a just-modified
        # directory is listed fresh; only settled directories are cached.
        names = tuple(sorted(os.listdir(directory)))
    else:
        names = _dir_names(str(directory), mtime_ns)
    return [directory / n for n in fnmatch.filter(names, pattern)]


class EEGBIDSDataset:
    """An interface to a local BIDS dataset containing electrophysiology recordings.

    This class centralizes interactions with a BIDS dataset on the local
    filesystem, providing methods to parse metadata, find files, and
    retrieve BIDS-related information. Supports multiple modalities including
    EEG, MEG, iEEG, and NIRS.

    Sidecars are found by BIDS inheritance with
    :meth:`mne_bids.BIDSPath.find_matching_sidecar` and ``participants.tsv`` is
    read with :func:`mne_bids.read_participants`. Recordings are found by a
    glob per datatype folder, not ``find_matching_paths(recordings_only=True)``,
    which drops recordings the catalogue lists (CTF ``.ds`` without ``_meg``,
    ds004212 ``sub-emptyroom``; ``sourcedata/``, ds004802; non-BIDS names).

    Parameters
    ----------
    data_dir : str or Path
        The path to the local BIDS dataset directory.
    dataset : str
        A name for the dataset (e.g., "ds002718").
    allow_symlinks : bool, default False
        If True, accept broken symlinks (e.g., git-annex) for metadata extraction.
        If False, require actual readable files for data loading.
        Set to True when doing metadata digestion without loading raw data.
    modalities : list of str or None, default None
        List of modalities to search for (e.g., ["eeg", "meg"]).
        If None, defaults to all electrophysiology modalities from MNE-BIDS:
        ['eeg', 'emg', 'ieeg', 'meg', 'nirs'].

    Attributes
    ----------
    RAW_EXTENSIONS : dict
        Mapping of file extensions to their companion files, dynamically
        built from mne_bids.config.reader.
    files : list of str
        List of all recording file paths found in the dataset.
    detected_modality : str
        The modality of the first file found (e.g., 'eeg', 'meg').

    Examples
    --------
    >>> # Load EEG-only dataset
    >>> dataset = EEGBIDSDataset(
    ...     data_dir="/path/to/ds002718",
    ...     dataset="ds002718",
    ...     modalities=["eeg"]
    ... )

    >>> # Load dataset with multiple modalities
    >>> dataset = EEGBIDSDataset(
    ...     data_dir="/path/to/ds005810",
    ...     dataset="ds005810",
    ...     modalities=["meg", "eeg"]
    ... )

    >>> # Metadata extraction from git-annex (symlinks)
    >>> dataset = EEGBIDSDataset(
    ...     data_dir="/path/to/dataset",
    ...     dataset="ds000001",
    ...     allow_symlinks=True
    ... )

    """

    # Primary extension + companions = files that must be downloaded together
    RAW_EXTENSIONS = {
        ext: [ext] + _COMPANION_FILES.get(ext, []) for ext in reader.keys()
    }

    def __init__(
        self,
        data_dir=None,  # location of bids dataset
        dataset="",  # dataset name
        allow_symlinks=False,  # allow broken symlinks for digestion
        modalities=None,
    ):
        if data_dir is None or not os.path.exists(data_dir):
            raise ValueError("data_dir must be specified and must exist")

        self.bidsdir = Path(data_dir)
        self.dataset = dataset
        self.data_dir = data_dir
        self.allow_symlinks = allow_symlinks

        # Set modalities to search for (default: all electrophysiology modalities from MNE-BIDS)
        if modalities is None:
            self.modalities = EPHY_ALLOWED_DATATYPES
        else:
            self.modalities = (
                modalities if isinstance(modalities, list) else [modalities]
            )

        # Accept exact dataset folder or a variant with informative suffixes
        # (e.g., dsXXXXX-bdf, dsXXXXX-bdf-mini) to avoid collisions.
        dir_name = self.bidsdir.name
        if not (dir_name == self.dataset or dir_name.startswith(self.dataset + "-")):
            raise ValueError(
                f"BIDS directory '{dir_name}' does not correspond to dataset '{self.dataset}'"
            )

        self._init_bids_paths()

        # get all recording files in the bids directory
        assert len(self.files) > 0, ValueError(
            f"Unable to construct dataset. No recordings found for modalities: {self.modalities}"
        )
        # Store the detected modality for later use
        self.detected_modality = self.get_bids_file_attribute(
            "modality", self.files[0]
        ).lower()

    def check_eeg_dataset(self) -> bool:
        """Check if the BIDS dataset contains EEG data.

        Returns
        -------
        bool
            True if the dataset's modality is EEG, False otherwise.

        """
        return self.detected_modality == "eeg"

    def _init_bids_paths(self) -> None:
        """Find the recordings of ``self.modalities`` under the dataset root.

        When allow_symlinks=True, includes broken symlinks (e.g., git-annex)
        for metadata extraction without requiring actual data files.

        Searches across multiple modalities (eeg, meg, ieeg) based on self.modalities.
        """
        self._bids_entity_cache = {}

        # Find all recordings across specified modalities
        # Use MNE-BIDS constants to get valid extensions per modality
        self.files = []
        for modality in self.modalities:
            for ext in ALLOWED_DATATYPE_EXTENSIONS.get(modality, []):
                found_files = _find_bids_files(
                    self.bidsdir,
                    ext,
                    modalities=[modality],
                    allow_symlinks=self.allow_symlinks,
                )
                if found_files:
                    self.files.extend(found_files)
                    # Continue searching for other extensions and modalities to ensure
                    # we capture all data (e.g., mixed EEG/MEG datasets).

    def _get_bids_entities_from_file(self, data_filepath: str) -> dict[str, Any]:
        """Parse BIDS filename entities for a data file with caching."""
        if data_filepath not in self._bids_entity_cache:
            filepath = Path(data_filepath)

            # Detect modality from the directory path
            # BIDS structure: .../sub-XX/[ses-YY/]<modality>/sub-XX_...
            modality = "eeg"  # default
            for part in filepath.parts:
                if part in ["eeg", "meg", "ieeg", "emg", "nirs", "fnirs"]:
                    # Normalize fnirs -> nirs for MNE-BIDS compatibility
                    modality = "nirs" if part == "fnirs" else part
                    break

            # "autofix" tolerates non-standard entity keys (with a warning) and
            # splits a missing separator: "task-ECONrun-1" -> task ECON, run 1.
            entities = get_entities_from_fname(filepath.name, on_error="autofix")

            self._bids_entity_cache[data_filepath] = {**entities, "modality": modality}

        return self._bids_entity_cache[data_filepath]

    def _sidecars(self, data_filepath: str, suffix: str, extension: str) -> list[Path]:
        """Return the sidecars that apply to a recording, from the root down.

        MNE-BIDS finds them by BIDS inheritance, in the folders of a BIDSPath
        whose datatype is the recording's folder (``fnirs/`` included). A
        sidecar in the recording's own folder whose entities match the
        recording's only when case is ignored applies too, last: ds003751 names
        its recordings ``task-Emotion`` and their sidecars ``task-emotion``.
        """
        path = Path(data_filepath)
        entities = self._get_bids_entities_from_file(data_filepath)
        entities = {k: v for k, v in entities.items() if k in _ENTITIES and v}
        try:
            bids_path = BIDSPath(
                root=self.bidsdir, datatype=path.parent.name, check=False, **entities
            )
            found = bids_path.find_matching_sidecar(
                suffix, extension, inherit=True, on_error="ignore"
            )
        except ValueError:  # a file name without any entity
            found = []
        own = {k: v.lower() for k, v in entities.items()}
        return found + [
            p
            for p in glob_dir(path.parent, f"*_{suffix}{extension}")
            if p not in found and _lower_entities(p.name).items() <= own.items()
        ]

    def _sidecar_json(self, data_filepath: str, suffix: str) -> dict[str, Any]:
        """Merge the JSON sidecars of a recording, lower folders overriding."""
        merged = {}
        for fname in self._sidecars(data_filepath, suffix, ".json"):
            merged.update(_read_json_object(fname))
        return merged

    def get_bids_metadata_files(
        self, filepath: str | Path, metadata_file_extension: str
    ) -> list[Path]:
        """Retrieve all metadata files that apply to a given data file.

        .. deprecated:: 0.9.2
            Use :meth:`mne_bids.BIDSPath.find_matching_sidecar` with
            ``inherit=True``, whose files this returns, from the root down.

        Parameters
        ----------
        filepath : str or Path
            The path to the data file.
        metadata_file_extension : str
            The suffix and extension of the metadata file (e.g., "channels.tsv").

        Returns
        -------
        list of Path
            A list of paths to the matching metadata files.

        """
        warnings.warn(
            "get_bids_metadata_files is deprecated; use "
            "mne_bids.BIDSPath.find_matching_sidecar(inherit=True).",
            DeprecationWarning,
            stacklevel=2,
        )
        suffix, _, ext = metadata_file_extension.partition(".")
        return self._sidecars(str(filepath), suffix, f".{ext}")

    def get_files(self) -> list[str]:
        """Get all EEG recording file paths in the BIDS dataset.

        Returns
        -------
        list of str
            A list of file paths for all valid EEG recordings.

        """
        return self.files

    def get_relative_bidspath(self, filepath: str | Path) -> str:
        """Get the dataset-relative path for a file.

        Parameters
        ----------
        filepath : str or Path
            The absolute or relative path to a file in the BIDS dataset.

        Returns
        -------
        str
            The path relative to the dataset root, prefixed with the dataset name.
            e.g., "ds004477/sub-001/eeg/sub-001_task-PES_eeg.json"

        """
        filepath = Path(filepath)
        try:
            rel_path = filepath.relative_to(self.bidsdir)
        except ValueError:
            # If filepath is not under bidsdir, just use the filename
            rel_path = Path(filepath.name)
        return f"{self.dataset}/{rel_path.as_posix()}"

    def get_bids_file_attribute(self, attribute: str, data_filepath: str) -> Any:
        """Retrieve a specific attribute from BIDS metadata.

        Parameters
        ----------
        attribute : str
            The name of the attribute to retrieve (e.g., "sfreq", "subject").
        data_filepath : str
            The path to the data file.

        Returns
        -------
        Any
            The value of the requested attribute, or None if not found.

        """
        entities = self._get_bids_entities_from_file(data_filepath)
        if attribute in (
            "subject",
            "session",
            "task",
            "run",
            "acquisition",
            "modality",
        ):
            return entities.get(attribute)

        # For JSON-based attributes, read the modality-specific JSON file
        # (eeg.json for EEG, meg.json for MEG, ieeg.json for iEEG, nirs.json for NIRS)
        modality_json = self._sidecar_json(data_filepath, entities["modality"])

        # BIDS sidecars report per-type counts (MEGChannelCount,
        # MEGREFChannelCount, etc.) but no single total field.
        nchans_total = sum(
            modality_json.get(f"{kind}ChannelCount", 0) or 0
            for kind in _CHANNEL_COUNT_KINDS
        )
        json_attrs = {
            "sfreq": modality_json.get("SamplingFrequency"),
            "duration": modality_json.get("RecordingDuration"),
            "nchans": nchans_total or None,
        }

        if attribute == "ntimes":
            try:
                return int(float(json_attrs["sfreq"]) * float(json_attrs["duration"]))
            except (TypeError, ValueError):
                return None

        return json_attrs.get(attribute)

    def _channels_column(self, data_filepath: str, column: str) -> list[str]:
        """Read a column of the recording's channels.tsv, or ``[]`` if unreadable."""
        found = self._sidecars(data_filepath, "channels", ".tsv")
        if not found:
            raise FileNotFoundError(f"No channels.tsv found for {data_filepath}")
        try:
            return list(_from_tsv(found[-1])[column])
        except Exception:
            return []

    def channel_labels(self, data_filepath: str) -> list[str]:
        """Get a list of channel labels from channels.tsv."""
        return self._channels_column(data_filepath, "name")

    def channel_types(self, data_filepath: str) -> list[str]:
        """Get a list of channel types from channels.tsv."""
        return self._channels_column(data_filepath, "type")

    def num_times(self, data_filepath: str) -> int:
        """Get the number of time points in the recording.

        Calculated from ``SamplingFrequency`` and ``RecordingDuration`` in the
        modality-specific JSON sidecar (e.g., ``eeg.json`` or ``meg.json``).

        Parameters
        ----------
        data_filepath : str
            The path to the data file.

        Returns
        -------
        int
            The approximate number of time points.

        """
        ntimes = self.get_bids_file_attribute("ntimes", data_filepath)
        return int(ntimes or 0)

    def get_all_participants_tsv(self) -> dict[str, dict[str, Any]]:
        """Get all rows of participants.tsv, as :func:`mne_bids.read_participants`.

        Returns
        -------
        dict
            A dictionary mapping the subject label (``participant_id`` without
            ``sub-``) to its row. Returns ``{}`` if no participants.tsv exists,
            it is empty or it cannot be read.

        """
        try:
            return read_participants(self.bidsdir / "participants.tsv")
        except (OSError, ValueError):
            return {}

    def subject_participant_tsv(self, data_filepath: str) -> dict[str, Any]:
        """Get the participants.tsv record for a subject.

        Parameters
        ----------
        data_filepath : str
            The path to a data file belonging to the subject.

        Returns
        -------
        dict
            The subject's row, without ``participant_id``. A subject listed
            under another ID is found by ``_match_subject_fallback``; an
            unlisted one gets every column as ``"n/a"`` (a skeleton row). ``{}``
            when participants.tsv has no rows.

        """
        participants = self.get_all_participants_tsv()
        subject = self.get_bids_file_attribute("subject", data_filepath)
        if not participants or subject is None:
            return {}
        label = _participant_label(subject, participants)
        if label is None:
            row = dict.fromkeys(next(iter(participants.values())), "n/a")
        else:
            row = participants[label]
        return {k: v for k, v in row.items() if k != "participant_id"}

    def get_orphan_participants(self) -> dict[str, dict[str, Any]]:
        """Get participant rows that have no matching file in the dataset.

        Identifies subjects present in ``participants.tsv`` but with no
        corresponding recording file in ``self.files``.

        Returns
        -------
        dict
            The rows of :meth:`get_all_participants_tsv` without a recording.
            Returns ``{}`` if there are no orphans, no TSV, or no files.

        """
        participants = self.get_all_participants_tsv()
        subjects = {self.get_bids_file_attribute("subject", f) for f in self.files}
        matched = {_participant_label(s, participants) for s in subjects - {None}}
        return {k: row for k, row in participants.items() if k not in matched}

    def eeg_json(self, data_filepath: str) -> dict[str, Any]:
        """Get the merged eeg.json metadata for a data file.

        Parameters
        ----------
        data_filepath : str
            The path to the data file.

        Returns
        -------
        dict
            The merged eeg.json metadata, lower folders overriding.

        """
        return self._sidecar_json(data_filepath, "eeg")


def _lower_entities(fname: str) -> dict[str, str]:
    """The entities of a file name, lower-cased."""
    entities = get_entities_from_fname(fname, on_error="ignore")
    return {k: v.lower() for k, v in entities.items() if v}


def _participant_label(subject: str, participants: dict) -> str | None:
    """The participants.tsv label of a subject, or None when it is not listed."""
    label = subject.removeprefix("sub-")
    if label in participants:
        return label
    index = pd.Index([f"sub-{k}" for k in participants])
    matched = _match_subject_fallback(f"sub-{label}", subject, index)
    return None if matched is None else matched.removeprefix("sub-")


def _match_subject_fallback(subject: str, subj_val: str, index: pd.Index) -> str | None:
    """Try to match a subject ID against participants.tsv index using fuzzy strategies.

    Matching tiers (tried in order):
    1. Case-insensitive exact match
    2. Numeric suffix with prefix preserved (e.g., sub-S01 -> sub-S1)
    3. Numeric suffix with prefix stripped (e.g., sub-FFE001 -> sub-001)

    Parameters
    ----------
    subject : str
        The full subject string (with ``sub-`` prefix).
    subj_val : str
        The subject entity value (may or may not have ``sub-`` prefix).
    index : pd.Index
        The participants.tsv index to match against.

    Returns
    -------
    str or None
        The matched participant_id string, or None if no match found.

    """
    # Build a case-insensitive lookup: lowered -> original
    lower_map = {entry.lower(): entry for entry in index}

    # Tier 1: case-insensitive exact match
    if subject.lower() in lower_map:
        return lower_map[subject.lower()]

    bare = subj_val.removeprefix("sub-")
    numeric_match = re.search(r"(\d+)$", bare)
    if not numeric_match:
        return None

    digits = numeric_match.group(1)
    prefix = bare[: numeric_match.start()]
    stripped = digits.lstrip("0") or "0"
    numbers = [digits, stripped, *(stripped.zfill(n) for n in (2, 3, 4))]
    # Tier 2 keeps the prefix (sub-S01 -> sub-S1), tier 3 strips it
    # (sub-FFE001 -> sub-001); each candidate exactly, then ignoring case.
    for kept in [prefix] * bool(prefix) + [""]:
        for number in numbers:
            candidate = f"sub-{kept}{number}"
            if candidate in index:
                return candidate
            if candidate.lower() in lower_map:
                return lower_map[candidate.lower()]

    return None


def _is_valid_eeg_file(filepath: Path, allow_symlinks: bool = False) -> bool:
    """Check if a file path is valid for EEG processing.

    Parameters
    ----------
    filepath : Path
        The file path to check.
    allow_symlinks : bool, default False
        If True, accept broken symlinks (e.g., git-annex pointers).
        If False, only accept files that actually exist and can be read.

    Returns
    -------
    bool
        True if the file is valid for the current mode.

    """
    if filepath.exists():
        return True
    if allow_symlinks and filepath.is_symlink():
        return True
    return False


def _find_bids_files(
    bidsdir: Path,
    extension: str,
    modalities: list[str] = None,
    allow_symlinks: bool = False,
) -> list[str]:
    """Find BIDS files in a BIDS directory across multiple modalities.

    Parameters
    ----------
    bidsdir : Path
        The BIDS dataset root directory.
    extension : str
        File extension to search for (e.g., '.set', '.bdf', '.fif').
    modalities : list of str, optional
        List of modalities to search (e.g., ["eeg", "meg", "ieeg"]).
        If None, defaults to EPHY_ALLOWED_DATATYPES from mne_bids.config.
    allow_symlinks : bool, default False
        If True, include broken symlinks in results (for metadata extraction).
        If False, only return files that can be read (for data loading).

    Returns
    -------
    list of str
        List of file paths found.

    """
    if modalities is None:
        modalities = EPHY_ALLOWED_DATATYPES

    all_files = []

    for modality in modalities:
        # Glob, not find_matching_paths: it also finds broken (git-annex)
        # symlinks and the fnirs/ alias folders, and everything the latter
        # finds. Sorted as find_matching_paths sorts, folder name by folder name.
        found = [
            f
            for d in _MODALITY_DIR_ALIASES.get(modality, [modality])
            for f in sorted(bidsdir.glob(f"**/{d}/*{extension}"), key=str)
        ]
        all_files.extend(
            str(f)
            for f in found
            if _is_valid_eeg_file(f, allow_symlinks=allow_symlinks)
            and "derivatives" not in f.parts
        )

    return list(dict.fromkeys(all_files))  # nirs and fnirs share folders


__all__ = ["EEGBIDSDataset"]
