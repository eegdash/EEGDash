# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Data utilities and dataset classes for EEG data handling.

This module provides core dataset classes for working with EEG data in the EEGDash ecosystem,
including classes for individual recordings and collections of datasets. It integrates with
braindecode for machine learning workflows and handles data loading from both local and remote sources.
"""

import configparser
import inspect
import json
import os
import re
import shutil
import threading
import urllib.error
import urllib.request
import uuid
from functools import lru_cache, partial
from pathlib import Path, PurePosixPath
from typing import Any
from unittest import mock

import mne
import mne.io.ctf.ctf as ctf_reader
import mne.io.ctf.info as ctf_info
import mne_bids
import mne_bids.read as mne_bids_read  # _handle_channels_reading (0.19-0.21)
import nemar
import numpy as np
import pandas as pd
from mne.io import BaseRaw
from mne.io.ctf.constants import CTF
from mne_bids import BIDSPath, get_entities_from_fname
from mne_bids.tsv_handler import _detect_file_encoding

from braindecode.datasets.base import RawDataset

from .. import downloader
from ..const import MODALITY_ALIASES
from ..io import brainvision, tolerant
from ..io.bids import _find_matching_sidecar, without_events
from ..io.fif import crop_unreadable_tail
from ..logging import logger
from ..schemas import NEMAR_ROOT_METADATA_FILES, validate_record
from ._source_inference import (
    correct_storage_inplace,
)
from .bids_dataset import _COMPANION_FILES, position_sidecars
from .channel_positions import fill_missing_positions
from .exceptions import DataIntegrityError, StorageAccessError
from .io import (
    _ANNEX_KEY_RE,
    _clamp_negative_durations,
    _convert_time_with_numeric_dash,
    _eeglab_fdt_path,
    _eeglab_load_first_eeg,
    _fix_negative_annotation_durations,
    _generate_coordsystem_json,
    _generate_vhdr_from_metadata,
    _generate_vhdr_from_sibling,
    _is_annex_placeholder,
    _load_raw_direct,
    _load_raw_eeglab_alleeg,
    _load_raw_from_eeglab_epochs,
    _repair_channels_tsv,
    _repair_participants_tsv_ids,
    _repair_snirf_bids_metadata,
    _warn_no_coordsystem,
)
from .repair_trace import (
    RecordingRepairTrace,
    RepairOutcome,
    record_active_repair,
    run_traced_repair,
    trace_context,
)


def _raw_trace_summary(raw: BaseRaw) -> dict[str, Any]:
    """Return concise metadata summary for a loaded MNE Raw object."""
    info = getattr(raw, "info", None)
    sfreq = info.get("sfreq") if hasattr(info, "get") else None
    summary: dict[str, Any] = {
        "n_channels": len(getattr(raw, "ch_names", ())),
        "n_times": int(getattr(raw, "n_times", 0)),
        "n_annotations": len(getattr(raw, "annotations", ())),
    }
    if sfreq is not None:
        summary["sfreq"] = float(sfreq)
    return summary


# Error messages indicating unrecoverable data corruption — the source
# file itself is broken and no amount of BIDS-metadata repair will help.
_UNRECOVERABLE_PATTERNS = [
    "Bad EDF",
    "invalid literal for int",
    # NumPy / SciPy array errors from corrupt MAT / EEGLAB files
    "could not read bytes",
    "buffer is too small for requested array",
    "buffer size must be",
    "iteration over a 0-d array",
    "cannot reshape array",
    "setting an array element with a sequence",
    # EEGLAB reader: invalid file extension check
    "EEGLAB file extension",
    # EEGLAB reader errors from non-standard .set structures
    "Allowed values",
    "has no attribute",
    # MNE data read: sample count mismatch (corrupt/truncated data file)
    "Incorrect number of samples",
    # Hardware / format-level issues that no metadata repair can fix
    "incorrect number of samples",
    # SNIRF TD-NIRS: handled by _load_raw_snirf_fallback for .snirf files,
    # but still unrecoverable for other formats.
    "only supports reading continuous",
    # EDF / generic reader: corrupt or empty data file
    "Could not find any data",
    "no valid samples found",
]

_SPLIT_FIF_MISSING_RE = re.compile(
    r"Split raw file detected but next file (?P<path>.+?) does not exist"
)
_SPLIT_ENTITY_RE = re.compile(r"_split-(?P<num>\d+)(?=_)")
_SPLIT_PART_RE = re.compile(r"-(?P<num>\d+)(?=\.fif$)", re.IGNORECASE)


def _parse_split_fif_missing_path(message: str) -> Path | None:
    """Extract the missing continuation path from an MNE split FIF error."""
    match = _SPLIT_FIF_MISSING_RE.search(message)
    if match is None:
        return None
    return Path(match.group("path").strip().strip("'\""))


def _increment_name_match(name: str, match: re.Match[str]) -> str:
    """Increment the numeric portion captured by ``match`` in ``name``."""
    width = len(match.group("num"))
    next_num = int(match.group("num")) + 1
    return f"{name[: match.start('num')]}{next_num:0{width}d}{name[match.end('num') :]}"


def _iter_split_fif_candidates(
    current_key: str,
    current_path: Path,
    expected_path: Path | None,
) -> list[tuple[str, Path]]:
    """Return candidate remote/local paths for the next FIF continuation."""
    key_path = PurePosixPath(current_key)
    current_name = key_path.name
    candidate_names: list[str] = []

    if expected_path is not None and expected_path.suffix.lower() == ".fif":
        candidate_names.append(expected_path.name)

    if match := _SPLIT_PART_RE.search(current_name):
        candidate_names.append(_increment_name_match(current_name, match))
    else:
        if match := _SPLIT_ENTITY_RE.search(current_name):
            candidate_names.append(_increment_name_match(current_name, match))

        if current_name.lower().endswith(".fif"):
            candidate_names.append(f"{current_name[:-4]}-1{current_name[-4:]}")

    candidates: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for candidate_name in candidate_names:
        if candidate_name == current_name or candidate_name in seen:
            continue
        seen.add(candidate_name)
        candidates.append(
            (
                str(key_path.parent / candidate_name),
                current_path.with_name(candidate_name),
            )
        )
    return candidates


def _make_tolerant_get_sample_info(orig_fn):
    """Build a tolerant ``_get_sample_info`` wrapper for truncated CTF meg4.

    Returns a function with the same signature as
    ``mne.io.ctf.ctf._get_sample_info``. A meg4 stores, after its 8-byte
    header, one ``[channel][sample]`` block of ``res4["nsamp"]`` samples per
    trial. When the file ends inside a trial, only the whole trials are
    read; the partial trial is dropped. With no whole trial the original
    function runs and raises: a partial trial holds only some channels.
    """

    def _tolerant_get_sample_info(fname, res4, system_clock):
        st_size = os.path.getsize(fname)
        nchan = res4["nchan"]
        nsamp = res4["nsamp"]
        data_bytes = st_size - CTF.HEADER_SIZE
        trial_bytes = 4 * nsamp * nchan
        n_trial = data_bytes // trial_bytes if trial_bytes > 0 else 0
        if n_trial > 0 and data_bytes % trial_bytes != 0:
            n_samp_tot = n_trial * nsamp
            logger.warning(
                "CTF meg4 ends inside trial %d (%d trailing bytes); reading "
                "the %d whole trials of %d samples only.",
                n_trial + 1,
                data_bytes - n_trial * trial_bytes,
                n_trial,
                nsamp,
            )
            return dict(
                n_samp=n_samp_tot,
                n_samp_tot=n_samp_tot,
                block_size=nsamp,
                res4_nsamp=nsamp,
                n_chan=nchan,
            )
        return orig_fn(fname, res4, system_clock)

    return _tolerant_get_sample_info


# NEMAR's S3 bucket allows anonymous GET on SHA-keyed objects under
# ``s3://nemar/<id>/objects/<KEY>`` but not on BIDS-named paths (git-annex
# stores by content hash). The BIDS-path → SHA-key mapping lives in the
# dataset's git-annex pointer file, fetched here from GitHub raw.

_NEMAR_RAW_URL = (
    "https://raw.githubusercontent.com/NEMARDatasets/{dataset_id}/HEAD/{relpath}"
)
_NEMAR_POINTER_TIMEOUT = 30  # seconds — pointer files are tiny
_NEMAR_USER_AGENT = "eegdash-runtime/nemar-resolver"


def _fetch_nemar_pointer(dataset_id: str, relpath: str) -> bytes:
    """Fetch the raw bytes of a NEMAR-tracked file from GitHub.

    For annex-managed files this returns the git-annex symlink target
    string; for files committed directly to git (sidecars) it returns
    the actual file content.
    """
    url = _NEMAR_RAW_URL.format(dataset_id=dataset_id, relpath=relpath.lstrip("/"))
    req = urllib.request.Request(url, headers={"User-Agent": _NEMAR_USER_AGENT})
    with urllib.request.urlopen(req, timeout=_NEMAR_POINTER_TIMEOUT) as resp:
        return resp.read()


@lru_cache(maxsize=64)
def _fetch_nemar_manifest(dataset_id: str):
    """Fetch and cache the data.nemar.org ``VersionManifest`` for *dataset_id*.

    Delegates to the official ``nemar-py`` client so eegdash never has to
    know the URL layout, the auth posture, or the index → version → manifest
    chain — those are nemar-py's job. Returns ``None`` on any error.
    """
    try:
        with nemar.NEMARClient() as client:
            index = client.fetch_index(dataset_id)
            version = index.resolve_version("latest")
            return client.fetch_manifest(index, version)
    except Exception as exc:
        logger.warning("Could not fetch NEMAR manifest for %s: %s", dataset_id, exc)
        return None


# git-annex keeps no extension in the key of a file without one, or with one
# longer than annex.maxextensionlength (4): CTF ``BadChannels``, ``.infods``.
_ANNEX_BARE_KEY_RE = re.compile(r"^(SHA256E?|MD5E?)-s\d+--[0-9a-f]+$", re.IGNORECASE)


@lru_cache(maxsize=4096)
def _resolve_nemar_pointer(dataset_id: str, relpath: str) -> tuple[str | None, bytes]:
    """Return ``(annex_key, raw_bytes)`` for a NEMAR-tracked file.

    ``annex_key`` is the SHA-keyed object name when the file is
    annex-managed, ``None`` when the file is committed directly to git
    (in which case ``raw_bytes`` is the actual content).
    """
    raw = _fetch_nemar_pointer(dataset_id, relpath)
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None, raw
    # git-annex pointers/symlinks always reference ``/annex/objects/``;
    # everything else is a directly-tracked file (sidecar JSON/TSV).
    if "/annex/objects/" not in text:
        return None, raw
    candidate = text.rsplit("/", 1)[-1]
    if _ANNEX_KEY_RE.match(candidate) or _ANNEX_BARE_KEY_RE.match(candidate):
        return candidate, raw
    return None, raw


def _nemar_fast_paths(storage: dict, relpath: str) -> tuple[str | None, str | None]:
    """Return ``(annex SHA key, inline sidecar text)`` for *relpath*.

    Either or both may be ``None``. They are mutually exclusive by
    schema invariant; ``_resolve_one_nemar_entry`` prefers the SHA key
    when both are present.
    """
    return (
        (storage.get("annex_keys") or {}).get(relpath),
        (storage.get("sidecar_inline") or {}).get(relpath),
    )


_NEMAR_TREE_URL = (
    "https://api.github.com/repos/NEMARDatasets/{dataset_id}/git/trees/HEAD?recursive=1"
)
_DIRECTORY_SUFFIXES = (".ds", ".mefd")


@lru_cache(maxsize=16)
def _nemar_tree(dataset_id: str) -> tuple[str, ...]:
    """Every file path in a NEMAR dataset's git repo (one GitHub API call).

    NEMAR's bucket denies ListBucket and GitHub raw cannot list, so directory
    recordings (CTF ``.ds``, MEF3 ``.mefd``) are enumerated from the git tree.
    """
    headers = {"User-Agent": _NEMAR_USER_AGENT}
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    url = _NEMAR_TREE_URL.format(dataset_id=dataset_id)
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=_NEMAR_POINTER_TIMEOUT) as resp:
        tree = json.load(resp)
    if tree.get("truncated"):
        raise OSError(f"GitHub truncated the file tree of {dataset_id}")
    return tuple(e["path"] for e in tree["tree"] if e["type"] == "blob")


def _holds_annex_pointer(directory: Path) -> bool:
    """Whether a file under *directory* is a git-annex pointer, not content.

    Older eegdash wrote the pointer text of extension-less annex keys (CTF
    ``BadChannels``, ``.infods``) as the file, and MNE then reads it as data.
    """
    return any(
        p.is_file() and p.stat().st_size < 512 and b"/annex/objects/" in p.read_bytes()
        for p in directory.rglob("*")
    )


def _download_nemar_directory(
    record: dict, dest: Path, filesystem, *, replace: bool = False
) -> None:
    """Fetch a NEMAR directory recording file by file, then move it into place.

    Staged in a caller-unique sibling and renamed, so ``dest`` only appears
    complete and an existing ``dest`` is kept unless *replace* is set.
    Concurrent callers (threads, or two jobs sharing a cache such as ds005279
    and on005279) never share a staging folder.
    """
    if dest.is_dir() and not replace:
        return
    storage = record["storage"]
    dataset_id, base = record["dataset"], storage["base"].rstrip("/")
    prefix = storage["raw_key"].rstrip("/") + "/"
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
    stale = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.stale")
    try:
        pairs = []
        for path in _nemar_tree(dataset_id):
            if not path.startswith(prefix):
                continue
            local = tmp / path[len(prefix) :]
            annex_key, payload = _resolve_nemar_pointer(dataset_id, path)
            if annex_key:
                pairs.append((f"{base}/objects/{annex_key}", local))
            else:
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(payload)
        if not pairs:
            raise FileNotFoundError(f"{base}/{prefix}")
        downloader.download_files(pairs, filesystem=filesystem, skip_existing=True)
        if replace and dest.is_dir():  # set the incomplete copy aside
            try:
                dest.rename(stale)
            except FileNotFoundError:
                pass
        try:
            tmp.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            # A peer published first (ENOTEMPTY/EEXIST); its copy is complete.
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.rmtree(stale, ignore_errors=True)


def _resolve_nemar_uris(
    record: dict, raw_dest: Path, dep_keys: list[str], dep_dests: list[Path]
) -> tuple[str | None, list[tuple[str, Path]]]:
    """Resolve SHA-keyed S3 URIs for a NEMAR record.

    Per-entry resolution is delegated to ``_resolve_one_nemar_entry``
    which honors the digest-time fast paths.

    Returns
    -------
    raw_uri : str or None
        URI of the recording itself, ``None`` when it needs no download.
    dep_downloads : list of (str, pathlib.Path)
        One ``(uri, destination)`` pair per dependency that still needs
        fetching. Dependencies already written to disk during resolution, and
        those whose resolution failed, are absent: each surviving URI carries
        its own destination so it can never be re-paired by position.

    """
    storage = record.get("storage") or {}
    base = (storage.get("base") or "").rstrip("/")
    raw_key = storage.get("raw_key", "")
    dataset_id = record.get("dataset", "")
    if not (base and raw_key and dataset_id):
        return None, []

    raw_uri = None
    stored_key, stored_sidecar = _nemar_fast_paths(storage, raw_key)
    if not raw_dest.exists() and raw_dest.suffix.lower() in _DIRECTORY_SUFFIXES:
        raw_uri = f"{base}/{raw_key}"  # listed and fetched per file at download
    elif not _cached_complete(
        raw_dest, stored_key, verify_hash=_verify_nemar_raw_hash(record)
    ):  # short or wrong-content copy: refetch
        raw_uri = _resolve_one_nemar_entry(
            dataset_id=dataset_id,
            relpath=raw_key,
            base=base,
            dest=raw_dest,
            stored_key=stored_key,
            stored_sidecar=stored_sidecar,
            is_required=True,
        )

    dep_downloads: list[tuple[str, Path]] = []
    for dep_key, dep_dest in zip(dep_keys, dep_dests, strict=True):
        dep_stored_key, dep_stored_sidecar = _nemar_fast_paths(storage, dep_key)
        try:
            uri = _resolve_one_nemar_entry(
                dataset_id=dataset_id,
                relpath=dep_key,
                base=base,
                dest=dep_dest,
                stored_key=dep_stored_key,
                stored_sidecar=dep_stored_sidecar,
                is_required=False,
            )
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            # Sidecar resolution failures are best-effort: log and skip,
            # so a missing sidecar doesn't take out the whole load.
            logger.warning(
                "Could not resolve NEMAR sidecar %s/%s: %s",
                dataset_id,
                dep_key,
                e,
            )
            continue
        if uri:
            dep_downloads.append((uri, dep_dest))

    return raw_uri, dep_downloads


_DESTINATION_LOCKS: dict[Path, threading.Lock] = {}
_DESTINATION_LOCKS_GUARD = threading.Lock()


def _destination_lock(dest: Path) -> threading.Lock:
    """Return the process-wide lock guarding transfers into *dest*.

    ``EEGDashDataset.download_all`` fans records out over threads, and records
    share destinations: every record of a dataset resolves the same root
    metadata, and every run of a subject the same ``_electrodes.tsv`` and
    ``_coordsystem.json``.
    """
    # resolve(), not absolute(): two spellings of one file must map to one lock.
    # absolute() leaves symlinks and ".." in place and is cwd-dependent, and
    # cache_dir is frequently relative (EEGDASH_CACHE_DIR or a cache_dir
    # argument such as ".eegdash_cache"), so absolute() would hand two callers
    # different locks for the same destination and serialize nothing.
    key = dest.resolve()
    with _DESTINATION_LOCKS_GUARD:
        return _DESTINATION_LOCKS.setdefault(key, threading.Lock())


def _verify_nemar_raw_hash(record: dict) -> bool:
    """Legacy on* caches may hold equal-size bytes from their OpenNeuro twin."""
    return bool(
        str(record.get("dataset", "")).startswith("on")
        and (record.get("storage") or {}).get("backend") == "nemar"
    )


def _cached_complete(
    local_path: Path, annex_key: str | None, *, verify_hash: bool = False
) -> bool:
    """Offline key check; never probe S3 during the bulk pre-scan.

    Cached directory contents are not revalidated here.
    """
    try:
        downloader.verify_file(local_path, annex_key or "", verify_hash=verify_hash)
    except OSError:
        return False
    return True


def _write_staged(dest: Path, payload: bytes) -> None:
    """Write *payload* to *dest* through a caller-unique ``.part`` sibling.

    A failed or concurrent write never leaves a partial file under *dest*.
    """
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.part")
    try:
        with open(tmp, "wb") as fh:
            fh.write(payload)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _download_via_nemar(
    dataset_id: str,
    relpath: str,
    local_path: Path,
    annex_key: str | None = None,
    *,
    verify_hash: bool = False,
) -> bool:
    """Download *relpath* from data.nemar.org via ``nemar-py``.

    nemar-py resolves the dataset index → version manifest → file mapping
    and streams the bytes (version-pinned, with retries and checksum
    verification), so this is the canonical NEMAR sidecar/companion path.
    Returns ``True`` once the file is on disk (including already-present, and
    of the size *annex_key* gives when one is known), ``False`` when the
    dataset/file isn't served by data.nemar.org (callers then fall back to the
    GitHub-raw pointer).
    """
    if not (dataset_id and relpath):
        return False
    if _cached_complete(local_path, annex_key, verify_hash=verify_hash):
        return True
    manifest = _fetch_nemar_manifest(dataset_id)
    if manifest is None:
        return False
    target = relpath.lstrip("/")
    if target not in manifest:
        return False
    entry = manifest.file(target)
    expected = downloader.annex_key_info(annex_key)[0] if annex_key else None
    manifest_size = getattr(entry, "size", None)
    if expected is not None and manifest_size is not None and expected != manifest_size:
        raise DataIntegrityError(
            f"Record key for {local_path} expects {expected} bytes, but NEMAR "
            f"manifest {getattr(manifest, 'manifest_url', 'latest')} has {manifest_size}; "
            "verify the deposit and re-digest the record before downloading.",
            record={"dataset": dataset_id, "bids_relpath": relpath},
            issues=["Record key disagrees with NEMAR manifest"],
        )
    # One thread at a time per destination, to deduplicate rather than to
    # protect: 86 records of nm000183 resolve one sub-012_electrodes.tsv, and
    # only the first pays for the transfer. Correctness comes from the unique
    # staging name below, which also holds across processes.
    with _destination_lock(local_path):
        # A peer may have finished this transfer while we waited for the lock.
        # The pre-lock exists() above is an optimisation, not a guarantee:
        # ``download_one`` and ``S3Client.get_file`` do publish with an atomic
        # rename, and so does the GitHub-raw fallback below (``_write_staged``).
        if _cached_complete(local_path, annex_key, verify_hash=verify_hash):
            return True
        # Stage under a caller-unique name. nemar derives its staging path from
        # the target (``<target>.part``), so handing it the destination makes
        # every concurrent caller share one staging file -- and ``commit()``
        # reopens that file with ``open(staging, "ab")``, which CREATES it, so
        # a caller whose staging file a peer already consumed publishes zero
        # bytes and returns normally. A unique target makes the staging unique,
        # which is what actually closes the race, and unlike the lock it holds
        # across processes (the SLURM examples share one cache_dir over 50).
        staging = local_path.with_name(f"{local_path.name}.{uuid.uuid4().hex}")
        try:
            local_path.parent.mkdir(parents=True, exist_ok=True)
            result = nemar.download_one(entry, staging)
            # download_one *returns* its verdict rather than raising: MISSING,
            # SIZE_MISMATCH, HASH_MISMATCH and the ERROR_SENTINEL body all come
            # back as a value. Dropping it publishes corruption as success.
            # Compared by name because nemar exports VerifyPolicy, not
            # VerifyResult.
            if getattr(result, "name", None) != "OK":
                logger.warning(
                    "NEMAR download of %s/%s did not verify (%s); discarding",
                    dataset_id,
                    relpath,
                    result,
                )
                return False
            if annex_key:
                try:
                    downloader.verify_file(
                        staging,
                        annex_key,
                        verify_hash=verify_hash,
                        display_path=local_path,
                    )
                except downloader.DownloadIntegrityError as exc:
                    raise DataIntegrityError(
                        f"{exc} NEMAR manifest and record disagree; re-digest the record.",
                        record={"dataset": dataset_id, "bids_relpath": relpath},
                        issues=[str(exc)],
                    ) from exc
            os.replace(staging, local_path)
        except DataIntegrityError:
            raise
        except Exception as exc:
            logger.warning(
                "NEMAR download failed for %s/%s: %s", dataset_id, relpath, exc
            )
            return False
        finally:
            # nemar deliberately keeps its partial for a Range resume, but ours
            # is single-use: a stale partial under a fresh uuid is unreachable.
            staging.unlink(missing_ok=True)
            staging.with_name(staging.name + ".part").unlink(missing_ok=True)
    return True


def _resolve_one_nemar_entry(
    *,
    dataset_id: str,
    relpath: str,
    base: str,
    dest: Path,
    stored_key: str | None,
    stored_sidecar: str | None,
    is_required: bool,
) -> str | None:
    """Return the S3 URI for one entry, or ``None`` if it was inlined.

    Two digest-time fast paths take precedence over the GitHub fetch:
    ``stored_key`` (annex SHA key) yields the SHA-addressed S3 URI
    directly; ``stored_sidecar`` (inline UTF-8 bytes) is written to disk
    and we return ``None`` to signal "no remote URI needed". Both fast
    paths are populated only at digest time and are never set together
    for the same relpath. When neither is present we fall back to the
    original ``_resolve_nemar_pointer`` GitHub-raw path, whose inline content
    is written through a staging file, never straight to *dest*.
    """
    if stored_key:
        return f"{base}/objects/{stored_key}"

    if stored_sidecar is not None:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            _write_staged(dest, stored_sidecar.encode("utf-8"))
        return None

    # No digest-time fast path: fetch from data.nemar.org via nemar-py
    # (version-pinned manifest, retries + checksum verification) — the
    # canonical NEMAR path — rather than a raw GitHub ``HEAD`` read that
    # drifts as the dataset evolves.
    if _download_via_nemar(dataset_id, relpath, dest):
        return None

    # Legacy fallback for datasets not yet served by data.nemar.org:
    # resolve the git-annex pointer from GitHub raw.
    try:
        annex_key, payload = _resolve_nemar_pointer(dataset_id, relpath)
    except urllib.error.URLError as e:
        if not is_required:
            raise
        detail = (
            f"HTTP {e.code} {e.reason}"
            if isinstance(e, urllib.error.HTTPError)
            else str(e.reason)
        )
        raise StorageAccessError(
            f"Could not resolve NEMAR pointer {dataset_id}/{relpath} from "
            f"GitHub raw: {detail}",
            dataset_id=dataset_id,
            backend="nemar",
            logical_uri=f"{base}/{relpath}",
            cache_path=str(dest),
        ) from e

    if annex_key:
        return f"{base}/objects/{annex_key}"

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        _write_staged(dest, payload)
    return None


# Anatomical labels of iEEG electrodes.tsv: never coordinates. Surfaces in
# raw.info["electrode_labels"]; never feeds an xyz position.
_LABEL_SUBSTR = ("region", "label", "anatom", "location", "target", "trajector")


def electrode_labels(path: Path) -> pd.DataFrame:
    """Anatomical labels of a recording (BIDS electrodes.tsv, NWB electrodes table).

    Returns a DataFrame indexed by channel/electrode name with the label columns
    the deposit carries (eg anatomical_label, region, target, location); empty if
    none. BIDS channels.tsv ``anatomy``/``location`` columns are honoured too.
    A column found in several sources keeps its name from the first (NWB, then
    electrodes.tsv) and gets ``_electrodes`` or ``_channels`` from the others.
    """
    path = Path(path)
    frames = []
    if path.suffix.lower() == ".nwb":
        try:
            import h5py

            with h5py.File(path, "r") as f:
                tab = f.get("general/extracellular_ephys/electrodes")
                if tab is not None and "location" in tab:
                    loc = [
                        v.decode() if isinstance(v, bytes) else str(v)
                        for v in tab["location"][()]
                    ]
                    if "id" in tab:
                        names = [str(v) for v in tab["id"][()]]
                    elif "ch_name" in tab:
                        names = [
                            v.decode() if isinstance(v, bytes) else str(v)
                            for v in tab["ch_name"][()]
                        ]
                    else:
                        names = [str(i) for i in range(len(loc))]
                    nwb = pd.DataFrame({"name": names, "location": loc})
                    frames.append(("_nwb", nwb.set_index("name")))
        except Exception:
            pass
    for suffix, ext in (("electrodes", ".tsv"), ("channels", ".tsv")):
        try:
            bp = mne_bids.get_bids_path_from_fname(path, check=False)
            f = _find_matching_sidecar(bp, suffix, ext, on_error="ignore")
        except Exception:
            f = None
        if f is None and suffix == "channels":
            cand = sorted(path.parent.glob("*_channels.tsv"))
            f = cand[0] if cand else None
        if f is None or not Path(f).exists():
            continue
        try:
            encoding = _detect_file_encoding(f, chunk_size=None)
            df = pd.read_csv(f, sep="\t", dtype=str, encoding=encoding)
        except Exception:
            continue
        if "name" not in df.columns:
            continue
        cols = [
            c
            for c in df.columns
            if c != "name" and any(sub in c.lower() for sub in _LABEL_SUBSTR)
        ]
        if cols:
            frames.append((f"_{suffix}", df.set_index("name")[cols]))
    if not frames:
        return pd.DataFrame()
    out = frames[0][1]
    # a later source's copy of a shared column gets its own suffix; merge is what
    # join(lsuffix=, rsuffix=) runs, and those keywords warn in pandas 3.1
    for source, extra in frames[1:]:
        out = out.merge(
            extra,
            how="outer",
            left_index=True,
            right_index=True,
            suffixes=("", source),
        )
    out.index.name = "name"
    out = out.replace({"n/a": np.nan, "": np.nan})  # BIDS n/a / empty -> NaN
    return out.dropna(how="all")


def _attach_electrode_labels(path: Path, raw: BaseRaw) -> BaseRaw:
    labels = electrode_labels(path)
    if not labels.empty:  # MNE Info refuses new keys; "temp" is its scratch slot
        raw.info["temp"] = {"electrode_labels": labels}
    return raw


def _read_nwb_with_channels_tsv(path: Path) -> BaseRaw:
    """Read an NWB recording, then apply its BIDS channels.tsv as read_raw_bids would.

    The NWB reader can only guess channel types (sEEG); the sidecar has the real
    ones (e.g. ECOG) and the bad channels. The electrode positions follow, from
    the electrodes.tsv and coordsystem.json read_raw_bids would pick.
    """
    raw = _load_raw_direct(path)
    _attach_electrode_labels(path, raw)
    tsv = path.with_name(path.name.rsplit("_", 1)[0] + "_channels.tsv")
    if not tsv.exists():
        return raw
    # NWB names channels by electrode id; channels.tsv lists them in data order
    # (BIDS), so take its names (on008610: ch01.., nm000350: 0..).
    names = mne_bids_read._from_tsv(tsv).get("name", [])
    if len(names) == len(raw.ch_names) and len(set(names)) == len(names):
        raw.rename_channels(dict(zip(raw.ch_names, names)))
    with tolerant():  # TSV in its own encoding; the space-aware sidecar lookup
        raw = mne_bids_read._handle_channels_reading(tsv, raw, on_ch_mismatch="warn")
        # positions, as read_raw_bids reads them, for a file in a BIDS tree
        if any(p.name.startswith("sub-") for p in path.parents):
            bp = mne_bids.get_bids_path_from_fname(path, check=False)
            find = partial(mne_bids_read._find_matching_sidecar, bp, on_error="ignore")
            if (el := find("electrodes", ".tsv")) and (
                co := find("coordsystem", ".json")
            ):
                mne_bids_read._read_dig_bids(el, co, bp.datatype, raw)
    return raw


class EEGDashRaw(RawDataset):
    """A single EEG recording dataset.

    Represents a single EEG recording, typically hosted on a remote server (like AWS S3)
    and cached locally upon first access. This class is a subclass of
    :class:`braindecode.datasets.BaseDataset` and can be used with braindecode's
    preprocessing and training pipelines.

    Parameters
    ----------
    record : dict
        A v2 record containing all metadata and storage information.
        Must have schema_version=2 and include storage.base (no default bucket).
    cache_dir : str
        The local directory where the data will be cached.
    on_error : str, default "raise"
        How to handle :class:`DataIntegrityError` when accessing ``.raw``:

        - ``"raise"`` (default): propagate the exception.
        - ``"warn"``: log the error as a warning and set ``.raw`` to ``None``.
        - ``"skip"``: silently set ``.raw`` to ``None``.
    **kwargs
        Additional keyword arguments passed to the
        :class:`braindecode.datasets.BaseDataset` constructor.

    Raises
    ------
    ValueError
        If the record is not a valid v2 record or is missing required fields.

    """

    def __init__(
        self,
        record: dict[str, Any],
        cache_dir: str,
        **kwargs,
    ):
        self._on_error = kwargs.pop("on_error", "raise")
        self._max_concurrency = kwargs.pop("max_concurrency", 20)
        self._skipped = False
        self._integrity_error = None
        super().__init__(None, **kwargs)
        self.cache_dir = Path(cache_dir)

        # Validate record
        errors = validate_record(record)
        if errors:
            raise ValueError(f"Invalid record: {errors}")

        self.record = record

        # Self-heal records constructed directly (bypassing
        # ``EEGDashDataset._normalize_records``).
        correct_storage_inplace(self.record)

        storage = self.record.get("storage", {})
        dataset_id = self.record["dataset"]
        bids_relpath = self.record["bids_relpath"]
        dep_keys = storage.get("dep_keys") or []

        self.bids_root = self.cache_dir / dataset_id
        self.filecache = self.bids_root / bids_relpath
        self._dep_paths = [self.bids_root / p for p in dep_keys]

        backend = storage.get("backend")
        base = storage.get("base", "").rstrip("/")
        raw_key = storage.get("raw_key", "")

        # Default: no remote URIs. The two backends below override.
        self._raw_uri: str | None = None
        self._dep_uris: list[str] = []
        # (uri, destination) work list for the dependency download. The
        # destination travels with its URI so a filtered list of URIs can never
        # be re-paired against ``_dep_paths`` by position.
        self._dep_downloads: list[tuple[str, Path]] = []
        self._storage_backend = backend

        if backend in ("s3", "https") and base and raw_key:
            self._raw_uri = f"{base}/{raw_key}"
            self._dep_uris = [f"{base}/{k}" for k in dep_keys]
            self._dep_downloads = list(
                zip(self._dep_uris, self._dep_paths, strict=True)
            )
        elif backend == "local" and base:
            local_base = Path(base)
            self.bids_root = local_base
            self.filecache = local_base / raw_key if raw_key else self.filecache
            if dep_keys:
                self._dep_paths = [local_base / k for k in dep_keys]

        if not self.bids_root.exists() and self._raw_uri:
            self.bids_root.mkdir(parents=True, exist_ok=True)

        # Public-ish attribute used in tests; now reflects the actual remote URI.
        self.s3file = self._raw_uri

        entities_mne = self.record.get("entities_mne") or {}
        # Records carry sub/ses/task/run/acq only; desc, split, proc, space,
        # recording come from the file name, or MNE-BIDS looks for another file
        # (on006923 ``*_desc-preprocessed_eeg.set`` -> ``*_eeg.set``). The run
        # stays the record's: ``None`` when the name's run is not a number.
        entities = get_entities_from_fname(
            PurePosixPath(bids_relpath).name, on_error="ignore"
        )
        entities.update(
            (k, v) for k, v in entities_mne.items() if k in entities and v is not None
        )
        entities["run"] = entities_mne.get("run")
        # Parsing recognizes entities (e.g. part) that BIDSPath cannot represent.
        # Keep their values so loading cannot silently select a different file.
        parameters = inspect.signature(BIDSPath).parameters
        self._unsupported_bids_entities = {
            k: v for k, v in entities.items() if k not in parameters and v is not None
        }
        entities = {k: v for k, v in entities.items() if k in parameters}

        self.bidspath = BIDSPath(
            root=self.bids_root,
            datatype=MODALITY_ALIASES.get(
                self.record.get("datatype", "eeg"), self.record.get("datatype", "eeg")
            ),
            suffix=MODALITY_ALIASES.get(
                self.record.get("suffix", "eeg"), self.record.get("suffix", "eeg")
            ),
            extension=self.record.get("extension", self.filecache.suffix),
            **entities,
            check=False,
        )

        self._raw = None
        self._repair_trace: RecordingRepairTrace | None = None

    def _has_non_numeric_run(self) -> bool:
        """Return True when the original BIDS run entity exists but is non-numeric.

        MNE-BIDS requires numeric run values.  Non-numeric values like
        ``"5H"`` cause ``BIDSPath`` to fail, so we detect them here to
        trigger a direct-loading fallback.
        """
        entities = self.record.get("entities") or {}
        run = entities.get("run")
        return run is not None and not str(run).isdigit()

    def _resolve_annex_key_uri(self, uri: str) -> str | None:
        """Return a BIDS-named URI when *uri* contains a git-annex key filename.

        Git-annex stores files under hash-based names like
        ``MD5E-s11657--7a519e74754041a678931b7b7d72f0ab.vhdr``.  When the
        ingestion pipeline records these as S3 keys the download will fail
        because OpenNeuro stores objects under their BIDS names.  This
        method detects such keys and derives the correct URI from
        ``bids_relpath``.
        """
        filename = PurePosixPath(uri).name
        if not _ANNEX_KEY_RE.match(filename):
            return None
        bids_filename = PurePosixPath(self.record["bids_relpath"]).name
        return uri.rsplit("/", 1)[0] + "/" + bids_filename

    def _annex_key_for(self, path: Path) -> str | None:
        """The record's git-annex key for *path* (raw file or sidecar), if any.

        An OpenNeuro twin serves BIDS-named URIs that carry no key, while the
        record still names one (ds004840, 2026-10-21): the key must flow from
        the record for its size, and hash, to govern.
        """
        storage = self.record.get("storage") or {}
        keys = storage.get("annex_keys") or {}
        if not keys:
            return None
        if path == self.filecache and storage.get("raw_key") in keys:
            return keys[storage["raw_key"]]
        try:
            return keys.get(Path(path).relative_to(self.bids_root).as_posix())
        except ValueError:
            return None

    def _cached_files_complete(self) -> bool:
        """Whether the raw file and every dependency are cached at their key's size.

        Existence alone kept a truncated or pointer-text file forever.
        """
        storage = self.record.get("storage") or {}
        pins = {
            self.bids_root / key: pin
            for key, pin in (storage.get("version_ids") or {}).items()
        }
        if storage.get("version_id"):
            pins[self.filecache] = storage["version_id"]
        uris = {dest: uri for uri, dest in self._dep_downloads}
        uris[self.filecache] = self._raw_uri
        for path in (self.filecache, *self._dep_paths):
            if not _cached_complete(
                path,
                self._annex_key_for(path),
                verify_hash=path == self.filecache
                and _verify_nemar_raw_hash(self.record),
            ):
                return False
            marker = path.with_name(path.name + ".s3-version.json")
            pin = pins.get(path)
            if pin:
                try:
                    identity = json.loads(marker.read_text())
                except (OSError, ValueError):
                    return False
                if identity != {"uri": uris.get(path), "version_id": pin}:
                    return False
            elif marker.exists():
                return False
        return True

    @property
    def _is_remote(self) -> bool:
        """Whether the recording must be fetched from a remote source.

        ``s3``/``https`` set ``_raw_uri`` up front; ``nemar`` leaves it
        ``None`` until it is resolved lazily in :meth:`_download_required_files`
        (its BIDS path is a git-annex symlink, not a fetchable object);
        ``local`` needs no download.
        """
        return self._raw_uri is not None or self._storage_backend == "nemar"

    def _download_required_files(self) -> None:
        """Download a record, translating byte-integrity errors with its context."""
        try:
            self._download_required_files_impl()
        except downloader.DownloadIntegrityError as exc:
            raise DataIntegrityError(
                str(exc), record=self.record, issues=[str(exc)]
            ) from exc

    def _download_required_files_impl(self) -> None:
        # NEMAR records carry a logical ``s3://nemar/<id>/<bids_relpath>``
        # base, but actual fetching has to go through the SHA-keyed
        # object name under ``s3://nemar/<id>/objects/<KEY>``. Resolve
        # the keys lazily (and only when the file isn't already cached)
        # so that we don't hit GitHub raw for files that are already on
        # disk.
        dep_keys = (self.record.get("storage") or {}).get("dep_keys") or []
        deferred_nemar_deps = (
            self._storage_backend == "nemar" and self.filecache.suffix.lower() == ".set"
        )
        storage = self.record.get("storage") or {}
        raw_annex_key, _ = _nemar_fast_paths(storage, storage.get("raw_key", ""))
        if (
            self._raw_uri is None
            and self._storage_backend == "nemar"
            and (
                not _cached_complete(
                    self.filecache,
                    raw_annex_key,
                    verify_hash=_verify_nemar_raw_hash(self.record),
                )
                or any(
                    not _cached_complete(path, self._annex_key_for(path))
                    for path in self._dep_paths
                )
            )
        ):
            self._raw_uri, self._dep_downloads = _resolve_nemar_uris(
                self.record,
                raw_dest=self.filecache,
                dep_keys=[] if deferred_nemar_deps else list(dep_keys),
                dep_dests=[] if deferred_nemar_deps else list(self._dep_paths),
            )

        if self._raw_uri is not None or self._dep_downloads or deferred_nemar_deps:
            filesystem = downloader.get_s3_filesystem(
                max_concurrency=self._max_concurrency
            )

            try:
                if (
                    self._raw_uri is not None
                    and self.filecache.suffix.lower() in _DIRECTORY_SUFFIXES
                ):
                    # a directory recording is an S3 prefix, not one object
                    if self._storage_backend == "nemar":
                        _download_nemar_directory(
                            self.record, self.filecache, filesystem
                        )
                    else:
                        downloader.download_s3_directory(
                            self._raw_uri, self.filecache, filesystem=filesystem
                        )
                elif self._raw_uri is not None:
                    raw_annex_key = self._annex_key_for(self.filecache)
                    downloader.download_s3_file(
                        self._raw_uri,
                        self.filecache,
                        filesystem=filesystem,
                        **(
                            {"version_id": self.record["storage"]["version_id"]}
                            if (self.record.get("storage") or {}).get("version_id")
                            else {}
                        ),
                        **({"annex_key": raw_annex_key} if raw_annex_key else {}),
                        **(
                            {"verify_hash": True}
                            if raw_annex_key and _verify_nemar_raw_hash(self.record)
                            else {}
                        ),
                    )
            except FileNotFoundError:
                raw_key = (self.record.get("storage") or {}).get("raw_key", "")
                if self._storage_backend == "nemar" and self._download_nemar_data_file(
                    raw_key, self.filecache
                ):
                    pass  # manifest fallback succeeded
                # If the URI contains a git-annex key, try the BIDS-named
                # alternative before giving up.
                elif resolved_uri := self._resolve_annex_key_uri(self._raw_uri):
                    logger.info(
                        "Raw URI %s contains git-annex key; trying BIDS name: %s",
                        self._raw_uri,
                        resolved_uri,
                    )
                    raw_annex_key = self._annex_key_for(self.filecache)
                    try:
                        downloader.download_s3_file(
                            resolved_uri,
                            self.filecache,
                            filesystem=filesystem,
                            **({"annex_key": raw_annex_key} if raw_annex_key else {}),
                            **(
                                {"verify_hash": True}
                                if raw_annex_key and _verify_nemar_raw_hash(self.record)
                                else {}
                            ),
                        )
                    except FileNotFoundError:
                        raise DataIntegrityError(
                            message=(
                                "Primary data file not found on S3 "
                                "(tried annex key and BIDS name): "
                                f"{self._raw_uri}"
                            ),
                            record=self.record,
                            issues=[
                                f"Missing S3 file: {self._raw_uri}",
                                f"Also tried BIDS name: {resolved_uri}",
                            ],
                        )
                else:
                    raise DataIntegrityError(
                        message=(f"Primary data file not found on S3: {self._raw_uri}"),
                        record=self.record,
                        issues=[f"Missing S3 file: {self._raw_uri}"],
                    )
            except PermissionError as exc:
                raw_key = (self.record.get("storage") or {}).get("raw_key", "")
                if self._storage_backend == "nemar" and self._download_nemar_data_file(
                    raw_key, self.filecache
                ):
                    pass  # manifest fallback succeeded
                # NEMAR S3 returns 403 on GetObject when the blob isn't on
                # the public bucket yet — common for private-repo datasets
                # whose git-annex pointer lives on GitHub but whose binary
                # NEMAR hasn't mirrored. Re-raise with a message that names
                # the cause instead of leaking the raw AccessDenied.
                elif self._storage_backend == "nemar":
                    raise DataIntegrityError(
                        message=(
                            "NEMAR has not yet published this recording's binary "
                            "to public S3 (only metadata + sidecars are available). "
                            "This is common for datasets whose GitHub repository is "
                            "still private; the data will become accessible once "
                            f"NEMAR mirrors the blob to {self._raw_uri}."
                        ),
                        record=self.record,
                        issues=[
                            f"S3 GetObject denied: {self._raw_uri}",
                            f"Underlying error: {exc}",
                        ],
                    ) from exc
                else:
                    raise

            # Some catalogue records list an .fdt even though EEG.data contains
            # the samples. Inspect the acquired .set before requesting companions.
            embedded_samples = False
            if self.filecache.suffix.lower() == ".set":
                eeg = _eeglab_load_first_eeg(self.filecache)
                data = np.asarray(eeg.get("data")) if eeg is not None else None
                embedded_samples = (
                    data is not None
                    and data.size > 0
                    and np.issubdtype(data.dtype, np.number)
                )
            if deferred_nemar_deps:
                selected = [
                    (key, dest)
                    for key, dest in zip(dep_keys, self._dep_paths, strict=True)
                    if not _cached_complete(dest, self._annex_key_for(dest))
                    and not (embedded_samples and dest.suffix.lower() == ".fdt")
                ]
                _, self._dep_downloads = _resolve_nemar_uris(
                    self.record,
                    raw_dest=self.filecache,
                    dep_keys=[key for key, _ in selected],
                    dep_dests=[dest for _, dest in selected],
                )
            dependencies = [
                (uri, dest)
                for uri, dest in self._dep_downloads
                if not (embedded_samples and dest.suffix.lower() == ".fdt")
            ]
            version_ids = (self.record.get("storage") or {}).get("version_ids") or {}
            pinned = {
                self.bids_root / key: version for key, version in version_ids.items()
            }
            dep_annex_keys = {
                dest: key
                for _, dest in dependencies
                if (key := self._annex_key_for(dest))
            }
            for uri, dest in dependencies:
                if dest in pinned:
                    downloader.download_s3_file(
                        uri,
                        dest,
                        filesystem=filesystem,
                        version_id=pinned[dest],
                        **(
                            {"annex_key": dep_annex_keys[dest]}
                            if dest in dep_annex_keys
                            else {}
                        ),
                    )
            downloader.download_files(
                [(uri, dest) for uri, dest in dependencies if dest not in pinned],
                filesystem=filesystem,
                skip_existing=True,
                skip_missing=True,
                **({"annex_keys": dep_annex_keys} if dep_annex_keys else {}),
            )

            # Auto-discover and download companion files (.fdt, .eeg, .vmrk)
            # that may not have been included in dep_keys.
            if not embedded_samples:
                self._download_companion_files(filesystem)
            if self._storage_backend == "nemar":
                self._fetch_nemar_root_metadata()

        # CTF MEG .ds directories require internal files (.meg4, .res4, etc.)
        if self.filecache and self.filecache.suffix == ".ds":
            self._ensure_ctf_directory_complete()

        # Always set filenames (important for local datasets)
        self.filenames = [self.filecache]
        self._download_position_sidecars()

    def _download_position_sidecars(self) -> None:
        """Fetch the electrodes.tsv and coordsystem.json MNE-BIDS will look for.

        ``dep_keys`` hold only sidecars named like the recording, so those BIDS
        inheritance applies were never fetched: ``space-`` files, ``acq-`` or
        ``task-`` level ones, subject-level ones (6,389 iEEG records with
        deposited positions read none). They are found in the dataset's file list.
        """
        relpath = self.record["bids_relpath"]
        subject = PurePosixPath(relpath).parts[0]
        dataset_id = self.record["dataset"]
        base = ((self.record.get("storage") or {}).get("base") or "").rstrip("/")
        if self._storage_backend not in ("s3", "nemar") or not base:
            return
        try:
            filesystem = downloader.get_s3_filesystem()
            if self._storage_backend == "nemar":
                manifest = _fetch_nemar_manifest(dataset_id)
                files = (
                    [f.path for f in manifest.files]
                    if manifest
                    else _nemar_tree(dataset_id)
                )
            else:
                key = downloader._split_s3_uri(base)[1]
                files = [
                    o["Key"][len(key) + 1 :]
                    for o in filesystem._iter_objects(f"{base}/{subject}/")
                ]
            for sidecar in position_sidecars(relpath, files):
                dest = self.bids_root / sidecar
                annex_key = self._annex_key_for(dest)
                if _cached_complete(dest, annex_key):
                    continue
                if self._storage_backend == "nemar":
                    self._fetch_nemar_companion(dest, sidecar, filesystem)
                else:
                    downloader.download_s3_file(
                        f"{base}/{sidecar}",
                        dest,
                        filesystem=filesystem,
                        **({"annex_key": annex_key} if annex_key else {}),
                    )
        except Exception as exc:  # positions are optional; the recording reads
            logger.warning(
                "Could not fetch the electrode sidecars of %s: %s", relpath, exc
            )

    def _download_nemar_data_file(self, relpath: str, local_path: Path) -> bool:
        """Resolve *relpath* via ``nemar-py`` (data.nemar.org) and stream it.

        Safety net for records whose pre-computed ``annex_keys`` don't
        cover *relpath*. Delegates to :func:`_download_via_nemar`, which
        handles ID/version resolution, the BIDS-path → file mapping, and
        the transfer (retries + checksum verification). A cached file counts
        only at the size of the record's annex key for *relpath*, if any.
        """
        annex_key, _ = _nemar_fast_paths(self.record.get("storage") or {}, relpath)
        return _download_via_nemar(
            self.record.get("dataset", ""),
            relpath,
            local_path,
            annex_key,
            verify_hash=local_path == self.filecache
            and _verify_nemar_raw_hash(self.record),
        )

    # BIDS root files not enumerated in dep_keys but expected by mne-bids /
    # braindecode. All are direct-git on NEMAR (excluded from annex).
    # Source of truth lives in eegdash.schemas to keep digest + runtime aligned.
    _NEMAR_ROOT_METADATA_FILES = NEMAR_ROOT_METADATA_FILES

    def _fetch_nemar_root_metadata(self) -> None:
        storage = self.record.get("storage") or {}
        dataset_id = self.record.get("dataset", "")
        base = (storage.get("base") or "").rstrip("/")
        if not (dataset_id and base and self.bids_root):
            return
        self.bids_root.mkdir(parents=True, exist_ok=True)
        # If the digest enriched this record (sidecar_inline non-empty),
        # trust the inlined apex map as authoritative: skip GitHub probes
        # for files not present in it. Legacy un-enriched records keep
        # the original full-iteration GitHub-fallback behavior.
        sidecar_inline = storage.get("sidecar_inline") or {}
        if sidecar_inline:
            candidates = tuple(
                n for n in self._NEMAR_ROOT_METADATA_FILES if n in sidecar_inline
            )
        else:
            candidates = self._NEMAR_ROOT_METADATA_FILES
        for relname in candidates:
            dest = self.bids_root / relname
            if dest.exists():
                continue
            stored_key, stored_sidecar = _nemar_fast_paths(storage, relname)
            try:
                _resolve_one_nemar_entry(
                    dataset_id=dataset_id,
                    relpath=relname,
                    base=base,
                    dest=dest,
                    stored_key=stored_key,
                    stored_sidecar=stored_sidecar,
                    is_required=False,
                )
            except urllib.error.URLError as e:
                # 404 = file simply absent; everything else is worth a warning.
                if not (isinstance(e, urllib.error.HTTPError) and e.code == 404):
                    logger.warning(
                        "Could not fetch NEMAR root metadata %s for %s: %s",
                        relname,
                        dataset_id,
                        e,
                    )

    def _fetch_nemar_session_metadata(
        self, filesystem, seen: set[Path] | None = None
    ) -> None:
        """Fetch the BIDS ``scans.tsv`` beside this recording's subject or session.

        ``seen`` collects the relpaths already attempted in this sweep. Many
        records share one ``scans.tsv``, and the file is only RECOMMENDED by
        BIDS: when it is absent the resolution ends in a GitHub 404, which
        ``lru_cache`` does not memoize because exceptions are not cached.
        Without this guard a 632-record dataset with no ``scans.tsv`` issues
        632 live round-trips and 632 identical warnings on every download.
        """
        parts = PurePosixPath(self.record["bids_relpath"]).parts
        if len(parts) < 3 or not parts[0].startswith("sub-"):
            return
        # scans.tsv sits one level above the datatype directory: at the session
        # for a dataset that has one, at the subject for a dataset that does not
        scans_dir = parts[:2] if parts[1].startswith("ses-") else parts[:1]
        stem = "_".join(scans_dir)  # "sub-001" or "sub-01_ses-02"
        relpath = str(PurePosixPath(*scans_dir, f"{stem}_scans.tsv"))
        # Key on the absolute path, not the relpath: bids_root is per dataset,
        # so one records= list spanning two datasets shares the same relpath
        # for two different files.
        path = self.bids_root / relpath
        if seen is None:
            seen = set()
        if path in seen:
            return
        seen.add(path)
        if not path.exists():
            self._fetch_nemar_companion(path, relpath, filesystem)

    def _download_companion_files(self, filesystem) -> None:
        """Download companion files for formats that require them.

        Some EEG file formats store data across multiple files (e.g.,
        EEGLAB ``.set`` + ``.fdt``, BrainVision ``.vhdr`` + ``.eeg`` +
        ``.vmrk``).  When the ingestion pipeline does not list these in
        ``dep_keys``, they are never fetched.  This method inspects
        ``_COMPANION_FILES`` and attempts to download any missing
        companions, routed appropriately per backend.
        """
        suffix = self.filecache.suffix.lower()
        companions = _COMPANION_FILES.get(suffix)
        if not companions:
            return

        storage = self.record.get("storage") or {}
        dep_keys = set(storage.get("dep_keys") or [])
        raw_relpath = storage.get("raw_key") or self.record.get("bids_relpath") or ""

        for ext in companions:
            local_path = self.filecache.with_suffix(ext)
            annex_key = self._annex_key_for(local_path)
            if _cached_complete(local_path, annex_key):
                continue

            # Skip companions already declared at digest time — they were
            # resolved through the backend's dep_keys path (success or
            # legitimate 404). Re-fetching them here either duplicates work
            # or re-issues the same failing request.
            companion_relpath = (
                raw_relpath.rsplit(".", 1)[0] + ext if raw_relpath else ""
            )
            if companion_relpath and companion_relpath in dep_keys:
                continue

            if self._storage_backend == "nemar":
                self._fetch_nemar_companion(local_path, companion_relpath, filesystem)
                continue

            # Other backends (OpenNeuro etc.) store under BIDS-named keys.
            base_uri = self._resolve_annex_key_uri(self._raw_uri) or self._raw_uri
            companion_uri = base_uri.rsplit(".", 1)[0] + ext

            try:
                downloader.download_s3_file(
                    companion_uri,
                    local_path,
                    filesystem=filesystem,
                    **({"annex_key": annex_key} if annex_key else {}),
                )
            except FileNotFoundError:
                # A .fdt named otherwise in the .set header (e.g.
                # "1673.s.1hzHighpass.fdt") is fetched by _require_data_file.
                logger.warning(
                    "Companion file %s not found on S3 for %s", ext, base_uri
                )

        self._require_data_file(filesystem)

    def _require_data_file(self, filesystem) -> None:
        """Fetch the file holding the samples by the name its header gives, or raise.

        Dependencies download with ``skip_missing=True``: a missing sidecar is
        skipped with a warning, and so was a missing BrainVision ``DataFile=``
        or EEGLAB ``.fdt``, which left the record half downloaded (#427).
        """
        folder = self.filecache.parent
        if self.filecache.suffix.lower() == ".vhdr":
            names = brainvision.companion_names(self.filecache)[0]
        else:
            eeg = _eeglab_load_first_eeg(self.filecache)
            fdt = eeg and _eeglab_fdt_path(self.filecache, eeg)
            if not fdt or fdt.suffix.lower() != ".fdt":
                return  # the samples are in the .set
            names = (fdt.name,)
        if any((folder / name).is_file() for name in names):
            return
        relpath = PurePosixPath(self.record["bids_relpath"]).parent
        tried = set((self.record.get("storage") or {}).get("dep_keys") or [])
        for name in names:
            dest = folder / name
            if str(relpath / name) in tried or dest == self.filecache.with_suffix(
                dest.suffix
            ):
                continue  # already requested as a dependency or a companion
            if self._storage_backend == "nemar":
                self._fetch_nemar_companion(dest, str(relpath / name), filesystem)
            elif self._raw_uri:
                uri = f"{self._raw_uri.rsplit('/', 1)[0]}/{name}"
                try:
                    downloader.download_s3_file(uri, dest, filesystem=filesystem)
                except (FileNotFoundError, PermissionError):
                    pass
            if dest.is_file():
                return
        missing = relpath / names[0]
        raise DataIntegrityError(
            message=(
                f"Required data file missing: {missing}, named by "
                f"{self.filecache.name}, is not available from the source"
            ),
            record=self.record,
            issues=[f"Missing required file: {missing}"],
        )

    def _fetch_nemar_companion(
        self, local_path: Path, companion_relpath: str, filesystem
    ) -> None:
        """Resolve a NEMAR companion file via the GitHub-annex pointer path.

        The git-annex pointer at ``raw.githubusercontent.com/.../<relpath>``
        is authoritative for whether the file exists and where its bytes
        live: a directly-tracked file (typically <100 KB metadata) returns
        its content inline, an annexed file returns a SHA-keyed pointer
        that resolves to ``s3://nemar/<id>/objects/<KEY>``. A 404 from
        GitHub is the genuine "missing" answer (S3 by itself can't tell
        us, since anonymous ListBucket is denied).
        """
        if not companion_relpath:
            return
        storage = self.record.get("storage") or {}
        dataset_id = self.record.get("dataset", "")
        base = (storage.get("base") or "").rstrip("/")
        if not (dataset_id and base):
            return
        stored_key, stored_sidecar = _nemar_fast_paths(storage, companion_relpath)
        try:
            companion_uri = _resolve_one_nemar_entry(
                dataset_id=dataset_id,
                relpath=companion_relpath,
                base=base,
                dest=local_path,
                stored_key=stored_key,
                stored_sidecar=stored_sidecar,
                is_required=False,
            )
        except (urllib.error.HTTPError, urllib.error.URLError) as e:
            logger.warning(
                "Companion %s not available on NEMAR for %s: %s",
                companion_relpath,
                dataset_id,
                e,
            )
            return
        if companion_uri:
            try:
                downloader.download_s3_file(
                    companion_uri, local_path, filesystem=filesystem
                )
            except (FileNotFoundError, PermissionError):
                self._download_nemar_data_file(companion_relpath, local_path)

    def _ensure_ctf_directory_complete(self) -> None:
        """Verify a CTF ``.ds`` directory has the required internal files.

        CTF MEG datasets are stored as directories containing ``.meg4``
        (data), ``.res4`` (header), and other supporting files.  When
        downloading from S3 the individual dependency keys may not
        include all internal files.  This method checks for the minimum
        required files and, if missing, attempts a recursive download of
        the entire ``.ds`` S3 prefix.
        """
        # Never create ds_dir here: an empty .ds would pass for cached forever.
        ds_dir = self.filecache

        required_exts = (".meg4", ".res4")
        missing = [ext for ext in required_exts if not list(ds_dir.glob(f"*{ext}"))]
        nemar = self._storage_backend == "nemar"
        if not missing and not (nemar and _holds_annex_pointer(ds_dir)):
            return

        if nemar:
            # Left incomplete, or with annex pointer text, by an older eegdash.
            try:
                _download_nemar_directory(
                    self.record,
                    ds_dir,
                    downloader.get_s3_filesystem(max_concurrency=self._max_concurrency),
                    replace=True,
                )
            except Exception as e:
                logger.warning("NEMAR CTF download failed: %s", e)
        # Attempt recursive S3 download of the full .ds prefix
        elif self._raw_uri is not None:
            logger.info(
                "CTF .ds directory missing %s — attempting recursive S3 download.",
                ", ".join(missing),
            )
            try:
                filesystem = downloader.get_s3_filesystem(
                    max_concurrency=self._max_concurrency
                )
                # ls accepts bucket/key or s3://bucket/key; pass the prefix as-is.
                remote_files = filesystem.ls(self._raw_uri, detail=False)
                pairs = []
                for remote in remote_files:
                    fname = Path(remote).name
                    local = ds_dir / fname
                    pairs.append((f"s3://{remote}", local))
                if pairs:
                    downloader.download_files(
                        pairs, filesystem=filesystem, skip_existing=True
                    )
            except Exception as e:
                logger.warning("Recursive CTF download failed: %s", e)

        # Re-check after download attempt
        still_missing = [
            ext for ext in required_exts if not list(ds_dir.glob(f"*{ext}"))
        ]
        if still_missing:
            raise DataIntegrityError(
                message=(
                    f"CTF .ds directory incomplete — missing {', '.join(still_missing)} "
                    f"in {ds_dir}"
                ),
                record=self.record,
                issues=[f"Missing required CTF file(s): {', '.join(still_missing)}"],
            )

    def _repair_current_channels_tsv(
        self, *, trigger: str = "preflight_channels_tsv"
    ) -> bool:
        """Never rewrite siblings absent from this record's sparse key map."""
        current = self.filecache.with_name(
            self.filecache.stem.rsplit("_", 1)[0] + "_channels.tsv"
        )
        eligible = {current} | {
            path for path in self._dep_paths if path.name.endswith("_channels.tsv")
        }
        repaired = _repair_channels_tsv(
            self.filecache.parent,
            protected=self._protected_cache_paths(),
            eligible=eligible,
        )
        if repaired:
            record_active_repair(
                "channels_tsv_repair",
                trigger=trigger,
                attempted=True,
                applied=True,
                outcome=RepairOutcome.FULL_RECOVERY,
                before_summary={"parent": str(self.filecache.parent)},
                after_summary={"repaired": True},
            )
        return repaired

    def _repair_participants_tsv(
        self, *, trigger: str = "preflight_participants_tsv"
    ) -> bool:
        """Align participants.tsv subject IDs with sub-* folders and trace it."""
        repaired = _repair_participants_tsv_ids(
            self.bids_root, protected=self._protected_cache_paths()
        )
        if repaired:
            record_active_repair(
                "participants_tsv_id_repair",
                trigger=trigger,
                attempted=True,
                applied=True,
                outcome=RepairOutcome.FULL_RECOVERY,
                before_summary={"bids_root": str(self.bids_root)},
                after_summary={"repaired": True},
            )
        return repaired

    def _load_raw_direct_traced(
        self,
        trigger: str,
        *,
        before_summary: dict[str, Any] | None = None,
    ) -> BaseRaw:
        """Load via the direct MNE reader (bypassing MNE-BIDS) and trace it."""
        return run_traced_repair(
            "direct_reader_fallback",
            partial(_load_raw_direct, self.filecache),
            trigger=trigger,
            success_outcome=RepairOutcome.PARTIAL_RECOVERY,
            before_summary=before_summary or {},
            after_summary_fn=_raw_trace_summary,
        )

    def _protected_cache_paths(self) -> set[Path]:
        """Files described by annex keys must never be rewritten by read repairs."""
        keys = (self.record.get("storage") or {}).get("annex_keys") or {}
        return {self.bids_root / key for key in keys}

    def _regenerate_vhdr_preflight(self, reason: str) -> None:
        """Attempt VHDR header regeneration from metadata or sibling and trace it."""
        if self._repair_trace is not None and self.filecache.is_file():
            self._repair_trace.compute_input_sha256(self.filecache)
        source = None
        if _generate_vhdr_from_metadata(self.filecache, self.record):
            source = "metadata"
        elif _generate_vhdr_from_sibling(self.filecache):
            source = "sibling"
        record_active_repair(
            "vhdr_header_regenerate",
            trigger=f"preflight_vhdr_{reason}",
            attempted=True,
            applied=source is not None,
            outcome=(
                RepairOutcome.FULL_RECOVERY
                if source is not None
                else RepairOutcome.FAILED
            ),
            before_summary={"vhdr": self.filecache.name, "reason": reason},
            after_summary={"source": source},
        )

    def _ensure_raw(self) -> None:
        """Ensure the raw data file and its dependencies are cached locally.

        Warns if the record has known data integrity issues but continues loading.
        """
        # Check for data integrity issues and warn (but don't block loading)
        if self.record.get("_has_missing_files"):
            DataIntegrityError.warn_from_record(self.record)

        self._download_required_files()

        recording_id = (
            f"{self.record.get('dataset', '')}:{self.record.get('bids_relpath', '')}"
            if self.record.get("bids_relpath")
            else str(self.filecache)
        )
        trace = RecordingRepairTrace.for_path(self.filecache, recording_id=recording_id)
        self._repair_trace = trace

        with trace_context(trace):
            try:
                # Helper: Fix participants.tsv ID padding to match sub-* folder names
                if self.bids_root and self.bids_root.exists():
                    self._repair_participants_tsv()

                if self.filecache and self.filecache.parent.exists():
                    _warn_no_coordsystem(self.bidspath, self.record.get("dataset"))
                    self._repair_current_channels_tsv()

                # Helper: Handle VHDR files - generate if missing, repair if broken
                if (
                    self.filecache
                    and self.filecache.suffix == ".vhdr"
                    and not self._annex_key_for(self.filecache)
                ):
                    # Early exit: when the data file (.eeg) is a git-annex
                    # placeholder (content never fetched), no header repair can
                    # help — the binary data is simply not available.
                    eeg_path = self.filecache.with_suffix(".eeg")
                    if _is_annex_placeholder(eeg_path):  # an empty file counts
                        record_active_repair(
                            "vhdr_header_regenerate",
                            trigger="preflight_vhdr_annex_placeholder",
                            attempted=True,
                            applied=False,
                            outcome=RepairOutcome.FAILED,
                            before_summary={"eeg_path": eeg_path.name},
                            after_summary={"refusal_reason": "git-annex placeholder"},
                        )
                        raise DataIntegrityError(
                            message=(
                                f"BrainVision data file is a git-annex placeholder "
                                f"(content unavailable): {eeg_path.name}"
                            ),
                            record=self.record,
                            issues=[
                                f"Data file {eeg_path.name} contains placeholder "
                                f"content instead of actual EEG data",
                                "The git-annex content was likely never fetched or "
                                "has been dropped from this clone",
                            ],
                        )

                    # Stale DataFile=/MarkerFile= pointers are not rewritten: they are
                    # passed to MNE as overrides at read time (eegdash.io.brainvision).
                    if not self.filecache.exists():
                        # Generate VHDR from database metadata if file is missing
                        self._regenerate_vhdr_preflight("missing")
                    else:
                        # Check if the VHDR contains required sections; if completely
                        # corrupted, regenerate before trying pointer repairs.
                        try:
                            vhdr_text = self.filecache.read_text(encoding="utf-8")
                        except Exception:
                            vhdr_text = ""
                        if (
                            "[Common Infos]" not in vhdr_text
                            and "[Common infos]" not in vhdr_text
                        ):
                            logger.warning(
                                "VHDR file %s is corrupted, regenerating from metadata.",
                                self.filecache.name,
                            )
                            self._regenerate_vhdr_preflight("corrupted")

                # A .set naming another recording's .fdt, or a truncated .fdt, is handled
                # at read time by eegdash.io.eeglab; the cached .set is not rewritten.

                if self._raw is None:
                    try:
                        self._raw = self._load_raw()
                    except DataIntegrityError as e:
                        e.log_warning()
                        raise
                    except Exception as e:
                        logger.error(
                            f"Error reading {self.bidspath}: {e}. Try `rm -rf {self.bids_root}`"
                        )
                        raise

                    # negative durations crash later crops (EEGLAB .set)
                    durations = self._raw.annotations.duration
                    neg_mask = durations < 0
                    if neg_mask.any():
                        n_neg = int(neg_mask.sum())
                        min_dur = float(durations.min())
                        _clamp_negative_durations(self._raw.annotations)
                        record_active_repair(
                            "clamp_negative_annotation_durations",
                            trigger="postload_negative_duration",
                            attempted=True,
                            applied=True,
                            outcome=RepairOutcome.PARTIAL_RECOVERY,
                            before_summary={
                                "n_negative_durations": n_neg,
                                "min_duration": min_dur,
                            },
                            after_summary={
                                "clamped_to": 0.0,
                                "n_annotations": len(self._raw.annotations),
                            },
                        )
                    self._fill_derived_positions()

                    # Validate that data is actually readable (catches corrupt/truncated
                    # data files that MNE only discovers during lazy segment reads).
                    # Read from start and end to catch truncated files.
                    n = self._raw.n_times
                    try:
                        if n > 0:
                            self._raw.get_data(start=0, stop=min(1, n))
                            if n > 1:
                                self._raw.get_data(start=n - 1, stop=n)
                    except Exception as e:
                        # A FIF file cut inside its last data buffer, or an EEGLAB
                        # .fdt shorter than its .set: keep the samples that are there.
                        cropped = crop_unreadable_tail(self._raw)
                        if cropped is None:
                            record_active_repair(
                                "tail_crop_unreadable_samples",
                                trigger=f"tail_read_error:{type(e).__name__}",
                                attempted=True,
                                applied=False,
                                outcome=RepairOutcome.FAILED,
                                before_summary={
                                    "declared_samples": int(n),
                                    "error": str(e),
                                },
                                after_summary={"kept_samples": 0},
                            )
                            self._raw = None
                            raise DataIntegrityError(
                                message=f"Data file unreadable: {e}",
                                record=self.record,
                                issues=[str(e)],
                            ) from e
                        issue = (
                            f"Truncated data file: {cropped.n_times} of {n} samples are in "
                            f"the file; the last {(n - cropped.n_times) / cropped.info['sfreq']:.3f} s are missing."
                        )
                        DataIntegrityError(
                            issue, record=self.record, issues=[issue]
                        ).log_warning()
                        old = cropped.info["description"]
                        cropped.info["description"] = (
                            f"{old}; {issue}" if old else issue
                        )
                        record_active_repair(
                            "tail_crop_unreadable_samples",
                            trigger=f"tail_read_error:{type(e).__name__}",
                            attempted=True,
                            applied=True,
                            outcome=RepairOutcome.TRUNCATED,
                            before_summary={
                                "declared_samples": int(n),
                                "error": str(e),
                            },
                            after_summary={
                                "kept_samples": int(cropped.n_times),
                                "dropped_samples": int(n - cropped.n_times),
                                "lost_seconds": round(
                                    (n - cropped.n_times) / cropped.info["sfreq"], 6
                                ),
                            },
                            warnings=[issue],
                        )
                        self._raw = cropped
            except Exception as exc:
                trace.error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                trace.snapshot_post_read_stat(self.filecache)

    def _fill_derived_positions(self) -> None:
        """Place iEEG channels MNE-BIDS left unpositioned, from their contacts.

        ``POL A3``, ``EEG A1-Ref`` and bipolar ``A1-A2`` channels name contacts
        of electrodes.tsv without being a row of it (on004551, on004789,
        on006910); :func:`.channel_positions.fill_missing_positions` places them
        and leaves every measured position as it is. Never fails a read.
        """
        if (
            self._raw is None
            or self._unsupported_bids_entities  # direct reader: no sidecars applied
            or (self.bidspath.datatype or "").lower() != "ieeg"
        ):
            return
        try:
            bp = self.bidspath
            electrodes = _find_matching_sidecar(bp, "electrodes", ".tsv", "ignore")
            coordsystem = _find_matching_sidecar(bp, "coordsystem", ".json", "ignore")
            if electrodes and coordsystem:
                fill_missing_positions(
                    self._raw, Path(electrodes), Path(coordsystem), "ieeg"
                )
        except Exception as exc:  # noqa: BLE001 - positions are optional
            logger.warning(
                "%s: channel positions from contacts skipped (%s).",
                self.bidspath.basename,
                exc,
            )

    def _read_raw_bids(self, extra_params: dict | None = None) -> BaseRaw:
        """Call ``mne_bids.read_raw_bids`` with the standard arguments.

        MNE-BIDS 0.20 already covers what used to be patched here: a
        ``BIDSPath`` without ``task`` is read with a warning, a lock that
        cannot be taken (read-only dataset directory) is skipped with a
        warning, and ``on_ch_mismatch="rename"`` also de-duplicates repeated
        names in channels.tsv (``-0``, ``-1``, ...).

        Runs under :func:`eegdash.io.tolerant`, the MNE fixes not yet released.
        A BrainVision header whose ``DataFile=``/``MarkerFile=`` name other files
        than the recording's own gets ``overrides`` (MNE 1.13) in ``extra_params``.
        A FIF whose next split is missing raises (MNE-BIDS would read the splits
        that are there, ``on_split_missing="warn"``), so :meth:`_load_raw`
        downloads the continuation instead of returning part of the recording.
        """
        suffix = self.filecache.suffix.lower() if self.filecache is not None else ""
        bv_overrides = (
            brainvision.overrides(self.filecache) if suffix == ".vhdr" else {}
        )
        if bv_overrides:
            extra_params = {**(extra_params or {}), "overrides": bv_overrides}
        if suffix == ".fif":
            extra_params = {"on_split_missing": "raise", **(extra_params or {})}
        with tolerant():
            try:
                raw = mne_bids.read_raw_bids(
                    bids_path=self.bidspath,
                    extra_params=extra_params,
                    verbose="ERROR",
                    on_ch_mismatch="rename",
                )
            except Exception as exc:
                if bv_overrides:
                    record_active_repair(
                        "brainvision_pointer_override",
                        trigger="preflight_vhdr_stale_pointer",
                        attempted=True,
                        applied=False,
                        outcome=RepairOutcome.FAILED,
                        before_summary={
                            "vhdr": self.filecache.name,
                            "overrides": dict(bv_overrides),
                        },
                        after_summary={"error": f"{type(exc).__name__}: {exc}"},
                    )
                raise
        if bv_overrides:
            record_active_repair(
                "brainvision_pointer_override",
                trigger="preflight_vhdr_stale_pointer",
                attempted=True,
                applied=True,
                outcome=RepairOutcome.FULL_RECOVERY,
                before_summary={"vhdr": self.filecache.name},
                after_summary={
                    "overrides": dict(bv_overrides),
                    **_raw_trace_summary(raw),
                },
            )
        return raw

    def _download_split_fif_continuation(
        self,
        *,
        current_key: str,
        current_path: Path,
        error_message: str,
        attempted_keys: set[str],
    ) -> tuple[str, Path] | None:
        """Download the next split FIF continuation file, if it exists."""
        storage = self.record.get("storage", {})
        backend = storage.get("backend")
        base = str(storage.get("base", "")).rstrip("/")
        if backend not in ("s3", "https") or not base:
            return None

        expected_path = _parse_split_fif_missing_path(error_message)
        candidates = _iter_split_fif_candidates(
            current_key=current_key,
            current_path=current_path,
            expected_path=expected_path,
        )
        if not candidates:
            return None

        filesystem = downloader.get_s3_filesystem(max_concurrency=self._max_concurrency)
        failures: list[str] = []
        for next_key, next_path in candidates:
            if next_key in attempted_keys:
                continue
            attempted_keys.add(next_key)
            next_uri = downloader.get_s3path(base, next_key)
            try:
                logger.info(
                    "Split FIF continuation missing; attempting download %s -> %s",
                    next_uri,
                    next_path,
                )
                downloader.download_s3_file(
                    next_uri,
                    next_path,
                    filesystem=filesystem,
                )
                # When the primary file is resolved through git-annex, MNE
                # expects the continuation at the annex path, not the BIDS
                # path.  Place a copy there so MNE can find it on retry.
                if (
                    expected_path is not None
                    and expected_path.resolve() != next_path.resolve()
                ):
                    try:
                        expected_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(next_path, expected_path)
                        logger.info(
                            "Copied continuation to expected path %s",
                            expected_path,
                        )
                    except Exception as copy_err:
                        logger.warning(
                            "Failed to copy continuation to expected path %s: %s",
                            expected_path,
                            copy_err,
                        )
                return next_key, next_path
            except Exception as error:
                failures.append(f"{next_uri}: {error}")

        if failures:
            logger.warning(
                "Unable to download split FIF continuation for %s. Tried %s",
                current_key,
                "; ".join(failures),
            )
        return None

    def _load_raw(self) -> BaseRaw:
        """Load raw data, preferring MNE-BIDS if BIDSPath resolves.

        Applies on-the-fly fixes and retries for known failure modes. What
        MNE-BIDS 0.20 already tolerates is left to it: TSV cells with padding
        or decimal commas, ``n/a``/NaN event onsets, unparsable scans.tsv
        ``acq_time`` (meas_date kept from the file), duplicate channels.tsv
        names (``on_ch_mismatch="rename"``) and a missing ``task`` entity.

        - **Wrong-key ``coordsystem.json``**: mne-bids raises ``KeyError``
          when it has keys for another datatype (e.g. ``EEGCoordinateSystem``
          in iEEG data). We (re-)generate a minimal ``coordsystem.json`` with
          the datatype-specific keys and retry.
        - **SNIRF** metadata issues: regenerates ``channels.tsv`` from the
          file's channel names and retries.
        - **EEGLAB char-encoding** (``.set`` files with non-UTF char fields):
          ``scipy.io.loadmat`` raises ``TypeError: buffer is too small``.
          Retries with ``uint16_codec='latin-1'`` via ``extra_params``.
        - **Unrecoverable corruption** (Bad EDF, empty MEG data, corrupt
          MAT/EEGLAB files with array errors, etc.): attempts the epoch loader
          for ``.set`` files and the direct MNE reader before raising
          ``DataIntegrityError``.
        - **participants.tsv subject mismatches**: repairs ``participant_id``
          values to match ``sub-*`` folder names and retries.
        - **Split FIF continuations missing locally**: derives the next split
          key, downloads it from remote storage, and retries. When it cannot,
          reads the splits present with the sidecars (``on_split_missing="warn"``).
        - **Sidecar ``RecordingType: epoched``**: mne-bids refuses it; falls
          back to direct MNE reader (EEGLAB trials are concatenated).
        - **Invalid BIDS entity characters** (hyphens in task, etc.):
          falls back to direct MNE reader.
        - **Non-numeric ``run`` entity** (e.g. ``run-5H``): MNE-BIDS rejects
          non-integer run values. Falls back to direct MNE reader for any
          file format.
        - **CTF "Illegal date"** (MNE reads %d-%m-%Y and English %d-%b-%Y):
          patches its date parser to also read %m-%d-%Y, %Y-%m-%d and
          non-English month names (14-Okt-1925), and retries.
        - **Empty/malformed channels.tsv** (KeyError: 'name'): removes empty
          files or renames the first column to 'name' and retries.
        - **Missing sidecars** (channels.tsv, events.tsv absent from S3):
          falls back to direct MNE reader.
        - **Split FIF** (record points to split-02+ file): direct MNE reader
          loads with ``on_split_missing="warn"`` so partial data is returned.
        """
        if self._unsupported_bids_entities:
            logger.warning(
                "BIDSPath does not support entities %s; reading the exact file %s "
                "with the direct reader (BIDS sidecars are not applied).",
                self._unsupported_bids_entities,
                self.filecache,
            )
            return self._load_raw_direct_traced(
                "unsupported_bids_entities",
                before_summary={"entities": dict(self._unsupported_bids_entities)},
            )

        # mne_bids.read_raw_bids raises for .nwb ("allowed, but not yet
        # implemented"), so NWB goes straight to the direct reader.
        if self.filecache.suffix.lower() == ".nwb":
            return _read_nwb_with_channels_tsv(self.filecache)

        current_split_key = self.record.get("storage", {}).get("raw_key")
        current_split_path = self.filecache
        attempted_split_keys: set[str] = set()

        while True:
            try:
                return _attach_electrode_labels(self.filecache, self._read_raw_bids())
            except NotImplementedError as first_error:
                msg = str(first_error)
                if (
                    "ALLEEG" in msg
                    and self.filecache
                    and self.filecache.suffix.lower() == ".set"
                ):
                    logger.info(
                        "EEGLAB file contains ALLEEG array; loading first dataset (bypassing MNE-BIDS)."
                    )
                    try:
                        return run_traced_repair(
                            "eeglab_alleeg_first_dataset",
                            partial(_load_raw_eeglab_alleeg, self.filecache),
                            trigger="exception:NotImplementedError",
                            success_outcome=RepairOutcome.PARTIAL_SELECTION,
                            before_summary={"error": msg},
                            after_summary_fn=_raw_trace_summary,
                        )
                    except Exception as fallback_error:
                        raise fallback_error from first_error
                raise
            except RuntimeError as first_error:
                if "Illegal date" in str(first_error):
                    return self._retry_with_ctf_date_patch(first_error)

                msg = str(first_error)

                # Sidecar says RecordingType "epoched": mne-bids refuses it,
                # the direct reader ignores sidecars. EEGLAB files that do hold
                # trials are concatenated, as in the TypeError branch below.
                if 'RecordingType is "epoched"' in msg and self.filecache:
                    try:
                        return self._load_raw_direct_traced(
                            "recording_type_epoched", before_summary={"error": msg}
                        )
                    except TypeError as direct_err:
                        if "number of trials is" not in str(direct_err):
                            raise
                        return _load_raw_from_eeglab_epochs(self.filecache)

                # Projector channel type conflict during MNE-BIDS channel
                # renaming — the direct reader bypasses this.
                if "in projector" in msg and self.filecache:
                    return self._retry_without_projectors(first_error)

                # CTF trial-size mismatch — the meg4 file ends inside a
                # trial.  Patch MNE's _get_sample_info to read the whole
                # trials only.
                if "even multiple of the trial size" in msg and self.filecache:
                    logger.warning(
                        "CTF trial size mismatch — retrying with "
                        "truncation-tolerant sample info."
                    )
                    try:
                        return self._retry_with_ctf_truncated_fix(first_error)
                    except DataIntegrityError:
                        raise
                    except Exception as fallback_error:
                        raise DataIntegrityError(
                            message=f"CTF trial size mismatch and all fallbacks failed: {fallback_error}",
                            record=self.record,
                            issues=[str(fallback_error)],
                        ) from first_error

                # Unrecoverable patterns in RuntimeError
                if any(p in msg for p in _UNRECOVERABLE_PATTERNS):
                    # For supported formats, try direct MNE reader (bypasses BIDS)
                    if self.filecache:
                        try:
                            return self._load_raw_direct_traced(
                                "unrecoverable_runtime_error",
                                before_summary={"error": msg},
                            )
                        except Exception as direct_err:
                            logger.debug(
                                "Direct reader fallback also failed: %s",
                                direct_err,
                            )

                    raise DataIntegrityError(
                        message=f"Cannot read data file: {msg}",
                        record=self.record,
                        issues=[msg],
                    ) from first_error

                raise
            except (
                TypeError,
                ValueError,
                OSError,
                KeyError,
                AttributeError,
            ) as first_error:
                msg = str(first_error)

                if (
                    current_split_key
                    and current_split_path
                    and ("Split raw file detected but next file" in msg)
                ):
                    split_download = self._download_split_fif_continuation(
                        current_key=current_split_key,
                        current_path=current_split_path,
                        error_message=msg,
                        attempted_keys=attempted_split_keys,
                    )
                    if split_download is not None:
                        current_split_key, current_split_path = split_download
                        continue

                    # No continuation to download: read the splits present,
                    # with the sidecars (MNE-BIDS's default), then without.
                    if self.filecache:
                        logger.warning(
                            "Split FIF continuation download failed — "
                            "reading the splits present."
                        )
                        try:
                            return _attach_electrode_labels(
                                self.filecache,
                                self._read_raw_bids(
                                    extra_params={"on_split_missing": "warn"}
                                ),
                            )
                        except Exception as bids_err:
                            logger.debug("Partial BIDS read failed: %s", bids_err)
                        try:
                            return self._load_raw_direct_traced(
                                "split_fif_missing_continuation",
                                before_summary={"error": msg},
                            )
                        except Exception as fallback_error:
                            raise DataIntegrityError(
                                message=(
                                    f"Split FIF continuation missing and "
                                    f"direct reader failed: {fallback_error}"
                                ),
                                record=self.record,
                                issues=[msg, str(fallback_error)],
                            ) from first_error

                # CTF "no valid samples" — MNE misinterprets a zeroed
                # system clock (SCLK01) channel as empty data (OSError).
                # Retry with system_clock="ignore" to bypass the SCLK check.
                if (
                    isinstance(first_error, OSError)
                    and ("no valid samples" in msg or "Could not find any data" in msg)
                    and self.filecache
                    and self.filecache.suffix.lower() == ".ds"
                ):
                    logger.warning(
                        "CTF no valid samples — retrying with system_clock='ignore'."
                    )
                    try:
                        return mne.io.read_raw_ctf(
                            str(self.filecache),
                            system_clock="ignore",
                            preload=False,
                            verbose="ERROR",
                        )
                    except Exception as fallback_error:
                        raise DataIntegrityError(
                            message=f"CTF no valid samples (system_clock=ignore also failed): {fallback_error}",
                            record=self.record,
                            issues=[str(fallback_error)],
                        ) from first_error

                # FIFFV_COIL_NONE KeyError from MNE-BIDS montage setting —
                # the data is readable, just the montage lookup fails.
                if (
                    isinstance(first_error, KeyError)
                    and ("FIFFV_COIL_NONE" in msg or first_error.args == (0,))
                    and self.filecache
                ):
                    logger.warning(
                        "FIFFV_COIL_NONE montage error — falling back to direct reader."
                    )
                    try:
                        return self._load_raw_direct_traced(
                            "fiffv_coil_none", before_summary={"error": msg}
                        )
                    except Exception as fallback_error:
                        raise DataIntegrityError(
                            message=f"FIFFV_COIL_NONE and direct reader failed: {fallback_error}",
                            record=self.record,
                            issues=[str(fallback_error)],
                        ) from first_error

                # Wrong keys in coordsystem.json (e.g., EEGCoordinateSystem for iEEG data)
                if isinstance(first_error, KeyError) and "CoordinateSystem" in msg:
                    return self._retry_with_generated_coordsystem(first_error)

                # Malformed channels.tsv (empty or missing 'name' column)
                if isinstance(first_error, KeyError) and first_error.args == ("name",):
                    if self.filecache and self._repair_current_channels_tsv(
                        trigger="exception:KeyError"
                    ):
                        logger.info("Repaired malformed channels.tsv, retrying load...")
                        try:
                            return self._read_raw_bids()
                        except Exception as retry_error:
                            raise retry_error from first_error

                # EEGLAB epoch files: trials > 1 → use read_epochs_eeglab
                if (
                    isinstance(first_error, TypeError)
                    and "number of trials is" in msg
                    and self.filecache
                    and self.filecache.suffix.lower() == ".set"
                ):
                    logger.info(
                        "EEGLAB file contains epochs (trials > 1), "
                        "loading via read_epochs_eeglab."
                    )
                    try:
                        return _load_raw_from_eeglab_epochs(self.filecache)
                    except Exception as fallback_error:
                        raise DataIntegrityError(
                            message=f"Cannot read epoched EEGLAB file: {fallback_error}",
                            record=self.record,
                            issues=[str(fallback_error)],
                        ) from first_error

                # EEGLAB .set files with non-UTF char fields: scipy.io.loadmat
                # crashes with "buffer is too small" in read_char.  Retry with
                # uint16_codec='latin-1' before giving up.
                if (
                    isinstance(first_error, TypeError)
                    and "buffer is too small" in msg
                    and self.filecache
                    and self.filecache.suffix.lower() == ".set"
                ):
                    logger.info(
                        "EEGLAB char-encoding error, retrying with "
                        "uint16_codec='latin-1'..."
                    )
                    try:
                        return run_traced_repair(
                            "eeglab_latin1_codec",
                            partial(
                                self._read_raw_bids,
                                extra_params={"uint16_codec": "latin-1"},
                            ),
                            trigger="exception:TypeError",
                            success_outcome=RepairOutcome.FULL_RECOVERY,
                            before_summary={"error": msg},
                            after_summary_fn=_raw_trace_summary,
                        )
                    except Exception as retry_error:
                        raise retry_error from first_error

                # Unrecoverable data corruption (bad EDF, empty MEG, corrupt MAT,
                # or any TypeError/AttributeError from array/parsing failures
                # in scipy/numpy)
                if any(p in msg for p in _UNRECOVERABLE_PATTERNS) or isinstance(
                    first_error, (TypeError, AttributeError)
                ):
                    if self.filecache and self.filecache.suffix.lower() == ".set":
                        # Try epoch loader (file may be epoched but MNE-BIDS
                        # failed before detecting trials, e.g. missing chanlocs)
                        try:
                            return _load_raw_from_eeglab_epochs(self.filecache)
                        except Exception as epoch_err:
                            logger.debug("EEGLAB epoch fallback failed: %s", epoch_err)

                    # Try direct reader — bypasses BIDS metadata entirely,
                    # handles missing chanlocs and other sidecar issues.
                    if self.filecache:
                        try:
                            return self._load_raw_direct_traced(
                                f"exception:{type(first_error).__name__}",
                                before_summary={"error": msg},
                            )
                        except Exception as direct_err:
                            logger.debug(
                                "Direct reader fallback also failed: %s",
                                direct_err,
                            )

                    raise DataIntegrityError(
                        message=f"Cannot read data file: {msg}",
                        record=self.record,
                        issues=[msg],
                    ) from first_error

                # Projector channels not found in data — bypass MNE-BIDS
                # channel renaming and remove projectors from the raw object.
                if "projector channels not found" in msg and self.filecache:
                    return self._retry_without_projectors(first_error)

                # scans.tsv path mismatch (EEG file not listed in scans.tsv)
                if (
                    "is not in list" in msg
                    and ("Did you mean" in msg or "PosixPath" in msg)
                    and self.filecache
                ):
                    logger.warning(
                        "scans.tsv path mismatch — falling back to direct reader."
                    )
                    try:
                        return self._load_raw_direct_traced(
                            "scans_tsv_path_mismatch", before_summary={"error": msg}
                        )
                    except Exception as fallback_error:
                        raise fallback_error from first_error

                # Subject/session ID mismatch between folders and participants.tsv
                if "is not in list" in msg and self.bids_root:
                    if self._repair_participants_tsv(trigger="retry_participants_tsv"):
                        logger.info(
                            "Repaired participants.tsv ID padding, retrying load..."
                        )
                        try:
                            return self._read_raw_bids()
                        except Exception as retry_error:
                            raise retry_error from first_error

                # Invalid BIDS entity characters (hyphens/underscores in task, etc.)
                if "Unallowed" in msg and self.filecache:
                    try:
                        return self._load_raw_direct_traced(
                            "unallowed_bids_entity", before_summary={"error": msg}
                        )
                    except Exception as fallback_error:
                        raise fallback_error from first_error

                # Non-numeric run (ValueError from MNE-BIDS entity validation)
                if self.filecache and self._has_non_numeric_run():
                    logger.warning(
                        "MNE-BIDS failed for file with non-numeric run, "
                        "falling back to direct MNE reader."
                    )
                    try:
                        return self._load_raw_direct_traced(
                            "non_numeric_run", before_summary={"error": msg}
                        )
                    except Exception as fallback_error:
                        raise fallback_error from first_error

                # Missing sidecar or data file (FileNotFoundError is a subclass
                # of OSError) — bypass MNE-BIDS and load directly with MNE.
                if isinstance(first_error, FileNotFoundError) and self.filecache:
                    logger.warning(
                        "MNE-BIDS failed due to missing file (%s), "
                        "falling back to direct MNE reader.",
                        msg,
                    )
                    try:
                        return self._load_raw_direct_traced(
                            "missing_sidecar_or_file", before_summary={"error": msg}
                        )
                    except FileNotFoundError as fallback_error:
                        # Both MNE-BIDS and direct reader can't find a
                        # required file (e.g. .fdt missing from S3).
                        raise DataIntegrityError(
                            message=f"Required data file missing: {fallback_error}",
                            record=self.record,
                            issues=[str(fallback_error)],
                        ) from first_error
                    except Exception as fallback_error:
                        raise fallback_error from first_error

                raise
            except AssertionError as first_error:
                # Annotation assertion errors (negative duration) — try
                # loading with the duration-clamping monkey-patch first;
                # only hide events.tsv as a last resort.
                try:
                    with _fix_negative_annotation_durations():
                        return run_traced_repair(
                            "clamp_negative_annotation_durations",
                            self._read_raw_bids,
                            trigger="exception:AssertionError",
                            success_outcome=RepairOutcome.PARTIAL_RECOVERY,
                            before_summary={"error": str(first_error)},
                            after_summary_fn=_raw_trace_summary,
                            warnings=[
                                "Clamped negative annotation duration(s) to 0.0 during BIDS read."
                            ],
                        )
                except Exception:
                    pass
                # Still failing — hide the events file and retry.
                if self.filecache and self.filecache.parent.exists():
                    return self._retry_without_events_tsv(first_error)
                raise
            except Exception as first_error:
                # Corrupted VHDR file (missing required sections)
                if isinstance(first_error, configparser.NoSectionError):
                    raise DataIntegrityError(
                        message=f"Corrupted header file: {first_error}",
                        record=self.record,
                        issues=[str(first_error)],
                    ) from first_error

                # EDF annotation encoding error — retry with latin1
                if "encoding='latin1'" in str(first_error) and self.filecache:
                    logger.info(
                        "EDF annotation encoding error, retrying with encoding='latin1'..."
                    )
                    try:
                        return run_traced_repair(
                            "edf_latin1_encoding",
                            partial(
                                self._read_raw_bids,
                                extra_params={"encoding": "latin1"},
                            ),
                            trigger=f"exception:{type(first_error).__name__}",
                            success_outcome=RepairOutcome.FULL_RECOVERY,
                            before_summary={"error": str(first_error)},
                            after_summary_fn=_raw_trace_summary,
                        )
                    except Exception as retry_error:
                        raise retry_error from first_error

                # IndexError from scans.tsv handling (empty file list) —
                # fall back to direct reader
                if isinstance(first_error, IndexError) and self.filecache:
                    logger.warning(
                        "IndexError during BIDS loading (likely malformed scans.tsv) "
                        "— falling back to direct reader."
                    )
                    try:
                        return self._load_raw_direct_traced(
                            "exception:IndexError",
                            before_summary={"error": str(first_error)},
                        )
                    except Exception as fallback_error:
                        raise fallback_error from first_error

                # For SNIRF files, try to fix and retry
                if self.filecache and self.filecache.suffix.lower() == ".snirf":
                    logger.warning(
                        "Initial load failed for SNIRF file, attempting to fix BIDS metadata..."
                    )
                    if _repair_snirf_bids_metadata(self.filecache, self.record):
                        try:
                            return self._read_raw_bids()
                        except Exception as retry_error:
                            logger.error("Retry also failed: %s", retry_error)
                            raise retry_error from first_error

                # Not a fixable case - re-raise original error
                raise

    def _retry_with_generated_coordsystem(self, first_error: Exception) -> BaseRaw:
        """Generate a minimal coordsystem.json on-the-fly and retry loading.

        This handles the case where mne-bids raises ``RuntimeError`` for
        missing ``coordsystem.json`` — particularly strict for iEEG where
        coordinates are always required.
        """
        data_dir = self.filecache.parent if self.filecache else None
        if data_dir is None or not data_dir.exists():
            raise first_error

        datatype = data_dir.name  # eeg, ieeg, meg
        electrodes_files = list(data_dir.glob("*_electrodes.tsv"))
        if not electrodes_files:
            raise first_error

        logger.warning(
            f"Missing coordsystem.json for {datatype} data, "
            "generating minimal one and retrying..."
        )
        if _generate_coordsystem_json(electrodes_files[0], datatype=datatype):
            try:
                return self._read_raw_bids()
            except Exception as retry_error:
                logger.error(
                    f"Retry after coordsystem generation also failed: {retry_error}"
                )
                raise retry_error from first_error

        # Generation failed (e.g. read-only directory) — fall back to direct reader
        if self.filecache:
            logger.warning(
                "coordsystem.json generation failed — falling back to direct reader."
            )
            try:
                return self._load_raw_direct_traced(
                    "coordsystem_generation_failed",
                    before_summary={"error": str(first_error)},
                )
            except Exception as fallback_error:
                raise fallback_error from first_error
        raise first_error

    def _retry_with_ctf_date_patch(self, first_error: Exception) -> BaseRaw:
        """Retry CTF read with MNE's date parser extended (month-first, ISO, localized months)."""
        convert = partial(_convert_time_with_numeric_dash, orig=ctf_info._convert_time)
        with mock.patch.object(ctf_info, "_convert_time", convert):
            return self._read_raw_bids()

    def _retry_with_ctf_truncated_fix(self, first_error: Exception) -> BaseRaw:
        """Retry CTF read with a tolerant sample-info parser.

        When a ``.meg4`` file ends inside a trial, MNE raises
        ``RuntimeError("The number of samples is not an even multiple of
        the trial size")``. This method patches
        ``mne.io.ctf.ctf._get_sample_info`` to read the whole trials only.
        """
        sample_info = _make_tolerant_get_sample_info(ctf_reader._get_sample_info)
        with mock.patch.object(ctf_reader, "_get_sample_info", sample_info):
            return mne.io.read_raw_ctf(
                str(self.filecache),
                system_clock="ignore",
                preload=False,
                verbose="ERROR",
            )

    def _retry_without_projectors(self, first_error: Exception) -> BaseRaw:
        """Fall back to a direct reader and strip projectors.

        MNE-BIDS channel renaming can cause a mismatch between projector
        channel names and the renamed data channels, triggering
        ``ValueError: projector channels not found in data``.  Loading
        via the format-specific reader bypasses the rename and lets us
        delete the offending projectors safely.
        """
        logger.warning(
            "Projector channel mismatch — retrying with direct reader "
            "and removing projectors."
        )
        try:
            raw = self._load_raw_direct_traced(
                "projector_channel_mismatch",
                before_summary={"error": str(first_error)},
            )
        except Exception as fallback_error:
            raise fallback_error from first_error
        projs = raw.info.get("projs") or []
        if projs:
            n_projs = len(projs)
            raw.del_proj()
            record_active_repair(
                "strip_conflicting_projectors",
                trigger="projector_channel_mismatch",
                attempted=True,
                applied=True,
                outcome=RepairOutcome.PARTIAL_RECOVERY,
                before_summary={"n_projs": n_projs, "error": str(first_error)},
                after_summary={"n_projs": 0, **_raw_trace_summary(raw)},
            )
        return raw

    def _retry_without_events_tsv(self, first_error: Exception) -> BaseRaw:
        """Retry the read as if the recording had no ``*_events.tsv``.

        Some datasets have malformed events files that cause
        ``AssertionError`` inside MNE-BIDS annotation handling.  The
        underlying data is fine — only the event markers are broken.

        Only this read skips the events sidecar
        (:func:`eegdash.io.bids.without_events`); no file is renamed, so the
        other runs of the folder, read by other threads or processes, keep
        their events.
        """
        data_dir = self.filecache.parent
        if not any(data_dir.glob("*_events.tsv")):
            raise first_error
        logger.warning(
            "Reading %s without its events.tsv (annotations dropped): %s",
            self.filecache.name,
            first_error,
        )
        try:
            with without_events():
                return run_traced_repair(
                    "retry_without_events_tsv",
                    self._read_raw_bids,
                    trigger=f"exception:{type(first_error).__name__}",
                    success_outcome=RepairOutcome.PARTIAL_RECOVERY,
                    before_summary={"error": str(first_error)},
                    after_summary_fn=_raw_trace_summary,
                    warnings=[
                        f"Reading {self.filecache.name} without its events.tsv (annotations dropped)"
                    ],
                )
        except Exception as retry_error:
            raise retry_error from first_error

    def _make_mne_info(self):
        """Return :class:`mne.Info` for the recording without loading the data.

        Once :attr:`raw` has been materialized this returns ``raw.info``.
        Before that, we build a minimal :class:`mne.Info` from the record
        metadata so callers (including :meth:`braindecode.datasets.RawDataset._build_repr`)
        don't have to force a download.
        """
        if self._raw is not None:
            return self._raw.info
        ch_names = list(self.record.get("channel_names") or []) or [
            f"ch{i}" for i in range(int(self.record.get("nchans") or 1))
        ]
        ch_type = (self.record.get("datatype") or "misc").lower()
        # BIDS datatypes such as ieeg, meg or nirs are no MNE channel type
        if ch_type not in mne.io.get_channel_type_constants():
            ch_type = "misc"
        return mne.create_info(
            ch_names=ch_names,
            sfreq=float(self.record.get("sampling_frequency") or 1.0),
            ch_types=[ch_type] * len(ch_names),
        )

    def _build_repr(self):
        """Render a :class:`braindecode._ReprBuilder` from record metadata.

        The parent ``RawDataset._build_repr`` reads ``self._zarr_data.shape[1]``
        when ``self._raw`` is ``None``; that path is for zarr-backed datasets
        only. EEGDashRaw is lazy on a remote object instead, so we read the
        same headers (channels, sfreq, samples) directly from the record.
        """
        if self._raw is not None:
            return super()._build_repr()
        from braindecode.datasets.base import _ReprBuilder

        record = self.record
        n_ch = int(record.get("nchans") or len(record.get("channel_names") or []) or 0)
        sfreq = float(record.get("sampling_frequency") or 0.0)
        type_str = (record.get("datatype") or "?").upper()
        n_times = int(record.get("ntimes") or 0)
        duration = float(record.get("duration") or (n_times / sfreq if sfreq else 0.0))
        b = _ReprBuilder(type(self).__name__)
        b.add_header(f"{n_ch} ch ({type_str})", "Channels", f"{n_ch} ({type_str})")
        b.add_header(f"{sfreq:.1f} Hz", "Sfreq", f"{sfreq:.1f} Hz")
        b.add_header(
            f"{n_times} samples ({duration:.1f} s)",
            "Samples",
            f"{n_times} ({duration:.1f} s)",
        )
        if self.description is not None:
            desc_items = ", ".join(f"{k}={v}" for k, v in self.description.items())
            b.add_row("description", desc_items)
        b.add_footnote("Data not loaded yet — info derived from record metadata.")
        return b

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        if self._skipped:
            return 0
        if self._raw is None:
            ntimes = self.record.get("ntimes")
            if ntimes is not None:
                return int(ntimes)
            try:
                self._ensure_raw()
            except Exception as e:
                # If we can't load the raw data (corrupted file, etc.),
                # return 0 to mark this dataset as invalid
                logger.warning(
                    f"Could not load raw data for {self.bidspath}, "
                    f"marking as invalid (length=0). Error: {e}"
                )
                return 0
        return len(self._raw)

    @property
    def repair_trace(self) -> RecordingRepairTrace | None:
        """Structured trace of reader repairs attempted or applied during loading."""
        return self._repair_trace

    @property
    def raw(self) -> BaseRaw | None:
        """The MNE Raw object for this recording.

        Accessing this property triggers the download and caching of the data
        if it has not been accessed before.

        Returns ``None`` when ``on_error`` is ``"warn"`` or ``"skip"`` and
        the record could not be loaded due to a
        :class:`~eegdash.dataset.exceptions.DataIntegrityError`.

        Returns
        -------
        mne.io.BaseRaw | None
            The loaded MNE Raw object, or ``None`` for skipped records.

        """
        if self._raw is None and not self._skipped:
            try:
                self._ensure_raw()
            except DataIntegrityError as e:
                if self._on_error == "raise":
                    raise
                self._skipped = True
                self._integrity_error = e
                if self._on_error == "warn":
                    e.log_warning()
        return self._raw

    @raw.setter
    def raw(self, raw: BaseRaw):
        self._raw = raw


__all__ = ["EEGDashRaw"]
