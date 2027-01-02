# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Plan, download, verify and hold a corpus of datasets: :class:`EEGDashCorpus`.

A corpus is a shipped name, a list of dataset ids, or a CSV with a
``dataset_id`` column. It uses :meth:`EEGDashDataset.download_all` and tracks
expected files and verification per dataset::

    corpus = EEGDashCorpus("eegdash-corpus-reve-v0")
    corpus.download(n_jobs=16, n_datasets=4, time_budget=6 * 3600)
    corpus.verify(level="hash")

Run ``python -m eegdash.corpus --help`` for CLI commands. Exit status 1
reports problems, including missing required files. Corpus build scripts live
in https://github.com/eegdash/eegdash-corpus.

Local ids such as ``tdbrain-3.1`` refer to BIDS trees or symlinks under the
cache. They stay offline and are checked against ``corpora/files/<id>.csv``,
then ``<cache_dir>/<id>.files.csv``, or by recording presence alone.
:func:`write_file_list` writes the ``path,size,sha256`` list.

Catalogue datasets use ``.eegdash/manifest.jsonl`` (a header, then one row
per file) and a plan-specific ``.eegdash/COMPLETE`` marker. Missing keyless
companions are reported as ``absent``, including unused EEGLAB ``.fdt`` files
in on002680.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import pandas as pd

from . import downloader
from .const import CORPUS_EEG_EXTENSIONS, LOCAL_DATASET_ID
from .corpus_merge import (
    MergeReport,
    merge_parts,
    trial_problems,
    write_csv,
    write_trials,
)
from .corpus_store import (
    LicenceTermsNotAccepted,
    ZarrCorpusMetadata,
    ZarrDownloadReport,
    ZarrFileList,
    download_zarr_files,
    fetch_zarr_file_list,
    licence_terms,
)
from .dataset._source_inference import nemar_twin_of
from .logging import logger
from .paths import get_default_cache_dir
from .schemas import NEMAR_ROOT_METADATA_FILES, nemar_root_events_json

_MANIFEST = Path(".eegdash", "manifest.jsonl")
_COMPLETE = Path(".eegdash", "COMPLETE")
_OK = ("present", "absent")
_GONE = "404 on data.nemar.org and GitHub"
_COUNTED = ("files", "present", "absent", "missing", "corrupt", "incomplete")
_CORPORA = Path(__file__).parent / "corpora"  # <name>.csv: the named corpora
_PRIMARY_SUFFIXES = tuple(f"_eeg{ext}" for ext in CORPUS_EEG_EXTENSIONS)
_BIDS_DONE = Path(".eegdash", "to_bids", "DONE")  # a finished eegdash.to_bids tree


def _read_manifest(root: Path) -> tuple[dict, dict[str, dict]]:
    path = root / _MANIFEST
    if not path.exists():
        return {}, {}
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return rows[0], {e["path"]: e for e in rows[1:]}


def _write_atomic(path: Path, text: str) -> None:
    """Replace a cache file after writing it to a unique temporary path."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_manifest(root: Path, header: dict, entries: dict[str, dict]) -> None:
    path = root / _MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(
        path, "".join(json.dumps(r) + "\n" for r in (header, *entries.values()))
    )


def _expected_files(doc: dict, dataset: Any) -> dict[str, dict]:
    """The files ``download_all`` fetches for *dataset*, from its records.

    A recording is required, and a NEMAR dataset's root events.json; another
    sidecar or dataset-level file only when the record carries its git-annex
    key (a keyless one the archive lacks is skipped by ``download_all`` too).
    """
    files: dict[str, tuple[str, str | None]] = {}  # first reference wins
    storage = doc.get("storage") or {}
    keys = storage.get("annex_keys") or {}
    events = []  # a NEMAR root events.json: required, it may declare units (#638)
    if storage.get("backend") in ("s3", "https"):  # _download_dataset_files
        for rel in filter(
            None, [storage.get("raw_key"), *(storage.get("dep_keys") or [])]
        ):
            files.setdefault(rel, ("dataset", keys.get(rel)))
    elif storage.get("backend") == "nemar":
        events = nemar_root_events_json(storage.get("dep_keys") or [])
        for rel in events:
            files.setdefault(rel, ("dataset", keys.get(rel)))
    for raw in dataset.datasets:
        if raw._storage_backend == "nemar":  # _fetch_nemar_root_metadata
            inline = raw.record["storage"].get("sidecar_inline") or {}
            for name in NEMAR_ROOT_METADATA_FILES:
                if name in inline:
                    files.setdefault(name, ("dataset", None))
        for path in (raw.filecache, *raw._dep_paths):
            kind = "recording" if path == raw.filecache else "sidecar"
            rel = path.relative_to(raw.bids_root).as_posix()
            files.setdefault(rel, (kind, raw._annex_key_for(path)))
    return {
        rel: {
            "path": rel,
            "kind": kind,
            "size": downloader.annex_key_info(key)[0] if key else None,
            "key": key,
            "required": kind == "recording" or bool(key) or rel in events,
        }
        for rel, (kind, key) in files.items()
    }


def _check(root: Path, entry: dict, level: str) -> None:
    """Set ``entry["state"]``: present, absent, missing, corrupt or incomplete."""
    path = root / entry["path"]
    entry["bytes"] = None
    if not path.exists():
        entry["state"] = "missing" if entry["required"] else "absent"
        return
    if path.is_dir():  # CTF .ds / MEF3 .mefd: the reader's files, not just a folder
        entry["bytes"] = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        if path.suffix.lower() == ".mefd":
            from .io.mef import check_session  # noqa: PLC0415 (imports pymef)

            try:
                check_session(path)
                whole = any(path.glob("*.timd"))
            except ValueError:
                whole = False
        else:
            whole = any(path.glob("*.meg4")) and any(path.glob("*.res4"))
        entry["state"] = "present" if whole else "incomplete"
        return
    entry["bytes"] = path.stat().st_size
    entry["state"] = "present"
    if entry["size"] is not None and entry["bytes"] != entry["size"]:
        entry["state"] = "corrupt"
    elif level == "hash" and entry["key"]:
        try:
            downloader.verify_file(path, entry["key"], verify_hash=True)
        except OSError:
            entry["state"] = "corrupt"
    if entry["state"] == "present" and path.suffix.lower() == ".vhdr":
        # dep_keys may not list the samples file (#427): the header names it.
        from .io.brainvision import companion_names  # noqa: PLC0415

        if not any((path.parent / n).is_file() for n in companion_names(path)[0]):
            entry["state"] = "incomplete"
    # ponytail: a .set's .fdt is not checked here (reading a .set loads its matrix);
    # download_all raises for a missing one (_require_data_file), so download reports it.


def _check_entries(
    root: Path, entries: Iterable[dict], level: str, n_jobs: int
) -> None:
    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool:
        list(pool.map(lambda entry: _check(root, entry, level), entries))


def _listed(path: Path) -> tuple[int, str] | None:
    """Return size and SHA-256 for a regular file, following file symlinks."""
    if not path.is_file():
        return None
    size = path.stat().st_size
    with path.open("rb") as f:
        return size, hashlib.file_digest(f, "sha256").hexdigest()


def _names_under(top: Path) -> list[Path]:
    """List visible entries without statting symlink targets.

    ``os.walk`` spent 50 minutes resolving TUEG's 65,816 links on Lustre.
    The worker pool later checks targets and hashes regular files.
    """
    found, stack = [], [top]
    while stack:
        with os.scandir(stack.pop()) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                else:
                    found.append(Path(e.path))
    return found


def write_file_list(root: str | Path, out: str | Path, *, n_jobs: int = 8) -> int:
    """Write a sorted ``path,size,sha256`` CSV outside *root* and return its row count.

    Follow links to the root and to regular files. Skip hidden entries and
    nested directory symlinks. Scan and hash with up to *n_jobs* workers.
    """
    root, out = Path(root).resolve(), Path(out)
    if not root.is_dir():
        raise ValueError(f"{root}: not a folder")
    if out.resolve().is_relative_to(root):
        raise ValueError(f"{out}: the file list must not be written inside {root}")
    with os.scandir(root) as it:
        entries = [e for e in it if not e.name.startswith(".")]
    dirs = [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]
    paths = [Path(e.path) for e in entries if not e.is_dir(follow_symlinks=False)]
    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool:
        for names in pool.map(_names_under, dirs):
            paths += names
        paths.sort(key=lambda p: p.relative_to(root).as_posix())
        found = list(pool.map(_listed, paths))
    rows = [
        {"path": p.relative_to(root).as_posix(), "size": f[0], "sha256": f[1]}
        for p, f in zip(paths, found)
        if f is not None
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out, rows, ["path", "size", "sha256"])
    return len(rows)


def _tree_key(dsid: str, root: Path) -> str | None:
    """What identifies a finished :mod:`eegdash.to_bids` tree and its file list; None for any other tree.

    ``to_bids`` removes its ``DONE`` at the start of a run and writes it anew at
    the end, so a scan saved under one ``DONE`` is not read after the tree is
    rewritten; a file list written or replaced beside the tree changes it too.
    """
    try:
        done = (root / _BIDS_DONE).stat()
    except OSError:
        return None
    key = [f"{done.st_mtime_ns}:{done.st_size}"]
    for listing in (
        _CORPORA / "files" / f"{dsid}.csv",
        root.parent / f"{dsid}.files.csv",
    ):
        try:
            st = listing.stat()
        except OSError:
            continue
        key.append(f"{listing.name}:{st.st_mtime_ns}:{st.st_size}")
    return "|".join(key)


def _local_scan(dsid: str, root: Path, **updates: Any) -> dict:
    """Read or update the scan keyed by a finished tree and its file lists.

    Shard workers can reuse a scan of the same tree without walking it again.
    """
    key = _tree_key(dsid, root)
    if key is None:
        return {}
    path = root.with_name(f"{root.name}.local.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict) or data.get("key") != key:
        data = {}
    if updates:
        data.update(updates, key=key)
        try:
            _write_atomic(path, json.dumps(data, sort_keys=True))
        except OSError as err:
            logger.warning("%s: the scan of the tree is not saved (%s)", dsid, err)
    return data


def _local_files(dsid: str, root: Path) -> dict[str, dict]:
    """The expected files of a local dataset: its file list, packaged or beside the tree, else its recordings."""
    listing = _CORPORA / "files" / f"{dsid}.csv"
    if not listing.is_file():
        listing = root.parent / f"{dsid}.files.csv"
    if listing.is_file():
        rows = pd.read_csv(listing, dtype=str, keep_default_na=False)
        out = {}
        for path, size, sha in zip(rows["path"], rows["size"], rows["sha256"]):
            suffix = "".join(Path(path).suffixes[-1:])
            is_recording = path.endswith(_PRIMARY_SUFFIXES)
            size = int(size)
            out[path] = {
                "path": path,
                "kind": "recording" if is_recording else "sidecar",
                "size": size,
                "key": f"SHA256E-s{size}--{sha.lower()}{suffix}",
                "required": True,
            }
        return out
    return {
        p: {"path": p, "kind": "recording", "size": None, "key": None, "required": True}
        for p in sorted(
            path.relative_to(root).as_posix()
            for path in root.glob("sub-*/**/eeg/*_eeg.*")
            if path.suffix in CORPUS_EEG_EXTENSIONS
        )
    }


def _state(root: Path, entries: dict[str, dict]) -> str:
    """Complete (COMPLETE written), fetched, partial, planned or unplanned."""
    if not entries:
        return "unplanned"
    if (root / _COMPLETE).exists():
        return "complete"
    states = [e.get("state") for e in entries.values()]
    if all(s in _OK for s in states):
        return "fetched"
    return "partial" if "present" in states else "planned"


@dataclass
class DatasetReport:
    """What one method found for one dataset."""

    dataset_id: str
    served_as: str | None = None  # the id the catalogue serves it under (ds* -> on*)
    state: str = "unplanned"
    entries: dict[str, dict] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    subjects: int | None = None
    size_bytes: int | None = None
    drift: dict[str, list[str]] | None = None  # plan: paths added, removed

    @property
    def ok(self) -> bool:
        states = [e.get("state") for e in self.entries.values()]
        return not self.problems and bool(states) and all(s in _OK for s in states)

    @property
    def twins(self) -> list[list[str]]:
        """Recordings the file list names more than once: the same bytes (one key) under several paths.

        An archive that renames its files may list both names for a while, and
        both would be converted: the same signal twice.
        """
        by_key: dict[str, list[str]] = {}
        for path, e in self.entries.items():
            if e.get("kind") == "recording" and e.get("key"):
                by_key.setdefault(e["key"], []).append(path)
        return sorted(sorted(paths) for paths in by_key.values() if len(paths) > 1)

    def row(self) -> dict[str, Any]:
        c = Counter(e.get("state") for e in self.entries.values())
        c["files"] = len(self.entries)
        present = sum(
            e["bytes"] or 0
            for e in self.entries.values()
            if e.get("state") == "present"
        )
        expected = self.size_bytes or sum(e["size"] or 0 for e in self.entries.values())
        return {
            "dataset_id": self.dataset_id,
            "served_as": self.served_as or "",
            "state": self.state,
            **{k: c[k] for k in _COUNTED},
            "gb_present": round(present / 1e9, 2),
            "gb_expected": round(expected / 1e9, 2),
            "subjects": self.subjects,
            "twins": sum(len(t) - 1 for t in self.twins),
        }


@dataclass
class CorpusReport:
    """The result of plan, download, verify or status."""

    action: str
    datasets: list[DatasetReport] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def problems(self) -> list[str]:
        return [f"{d.dataset_id}: {p}" for d in self.datasets for p in d.problems]

    @property
    def ok(self) -> bool:
        """No problem; and, except after a plan, every required file present."""
        if self.action == "plan":
            return not self.problems
        return all(d.ok for d in self.datasets)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "ok": self.ok,
            "seconds": round(self.seconds, 1),
            "datasets": [
                {
                    **d.row(),
                    "problems": d.problems,
                    "drift": d.drift,
                    "twins": d.twins,
                    "not_present": [
                        e for e in d.entries.values() if e.get("state") != "present"
                    ],
                }
                for d in self.datasets
            ],
        }

    def __str__(self) -> str:
        frame = pd.DataFrame([d.row() for d in self.datasets])
        total = frame[list(_COUNTED)].sum()
        return "\n".join(
            [
                frame.to_string(index=False),
                *(f"PROBLEM {p}" for p in self.problems),
                *(
                    f"TWINS {d.dataset_id}: {sum(len(t) - 1 for t in d.twins)} "
                    f"recording(s) listed under a second name, first: {' = '.join(d.twins[0])}"
                    for d in self.datasets
                    if d.twins
                ),
                *(
                    f"ABSENT {d.dataset_id}: {e['path']}, {e['gone']}"
                    for d in self.datasets
                    for e in d.entries.values()
                    if e.get("gone")
                ),
                f"{self.action}: {len(frame)} datasets, "
                + ", ".join(f"{total[k]} {k}" for k in _COUNTED)
                + f"; {len(self.problems)} problem(s); {self.seconds:.0f} s",
            ]
        )


class EEGDashCorpus:
    """Manage a corpus of EEGDash datasets and pre-converted Zarr stores.

    *source* is a shipped corpus name, one or more dataset ids, a DataFrame,
    or a CSV with a ``dataset_id`` column. Multiple ids can be a sequence or a
    comma-separated string. An optional ``n_subjects`` column sets the expected
    minimum subject count.

    Parameters
    ----------
    source : str, Path, DataFrame, or sequence of str
        Corpus name (e.g. ``"eegdash-corpus-reve-v0"``), path to a corpus CSV,
        DataFrame with a ``dataset_id`` column, or sequence of dataset ids.
    cache_dir : str or Path, optional
        Local cache root. Defaults to :func:`eegdash.paths.get_default_cache_dir`.
    eeg_dash_instance : EEGDash, optional
        Catalogue client created on demand for online operations.
    name : str, optional
        Explicit corpus identifier used by :meth:`bundle` and
        :meth:`zarr_file_list`. Inferred automatically for shipped or server
        corpora.

    """

    def __init__(
        self,
        source: str | Path | Sequence[str],
        *,
        cache_dir: str | Path | None = None,
        eeg_dash_instance: Any = None,
        name: str | None = None,
    ):
        inferred_name: str | None = name
        if isinstance(source, str):
            path, named = Path(source), _CORPORA / f"{source}.csv"
            try:
                table_path = next((p for p in (path, named) if p.is_file()), None)
            except OSError:  # a comma-separated list can exceed the filename limit
                table_path = None
            dataset_id = source.strip()
            if table_path is not None:
                if inferred_name is None and table_path == named:
                    inferred_name = dataset_id
                source = table_path
            elif (
                path.name == source
                and path.suffix != ".csv"
                and not dataset_id.startswith("eegdash-corpus-")
                and dataset_id not in {".", ".."}
            ):
                source = source.split(",")
            else:
                known = sorted(p.stem for p in _CORPORA.glob("*.csv"))
                raise ValueError(f"{source!r} is neither a file nor a corpus: {known}")
        if isinstance(source, Path):
            if inferred_name is None:
                inferred_name = source.stem
            table = pd.read_csv(source, dtype=str, keep_default_na=False)
            if "dataset_id" not in table.columns:
                raise ValueError(f"{source}: a corpus table needs a dataset_id column")
        elif isinstance(source, pd.DataFrame):
            table = source.copy()
            if "dataset_id" not in table.columns:
                raise ValueError("a corpus table needs a dataset_id column")
        else:
            table = pd.DataFrame({"dataset_id": list(source)})
        table["dataset_id"] = table["dataset_id"].astype(str).str.strip()
        self.table = table[table["dataset_id"] != ""].set_index("dataset_id")
        self.ids: list[str] = self.table.index.tolist()
        if not self.ids:
            raise ValueError("EEGDashCorpus needs at least one dataset id")
        if self.table.index.has_duplicates:
            dup = sorted(set(self.table.index[self.table.index.duplicated()]))
            raise ValueError(f"duplicate dataset ids in the corpus: {dup}")
        self.name: str | None = inferred_name
        self.cache_dir = Path(cache_dir or get_default_cache_dir())
        self.client = eeg_dash_instance

    @classmethod
    def from_server(
        cls,
        corpus_id: str,
        *,
        cache_dir: str | Path | None = None,
        eeg_dash_instance: Any = None,
    ) -> EEGDashCorpus:
        """Instantiate a corpus from the EEGDash server (``GET /api/{db}/corpora/{id}``).

        Allows new corpora registered on ``data.eegdash.org`` to be resolved
        without shipping a new local CSV.
        """
        client = eeg_dash_instance
        if client is None:
            from .api import EEGDash  # noqa: PLC0415

            client = EEGDash()
        doc = client.get_corpus(corpus_id)
        if not doc:
            raise LookupError(
                f"Corpus {corpus_id!r} was not found on the EEGDash server"
            )
        rows: list[dict[str, str]] = []
        for entry in doc.get("datasets") or ():
            if not isinstance(entry, dict):
                continue
            dsid = str(entry.get("dataset_id") or "").strip()
            if not dsid:
                continue
            if (
                entry.get("access") == "private"
                or entry.get("visibility") == "restricted"
            ):
                continue
            rows.append(
                {
                    "dataset_id": dsid,
                    "eegdash_id": str(entry.get("served_as") or dsid),
                    "short_name": str(entry.get("short_name") or ""),
                    "name": str(entry.get("name") or ""),
                    "paradigm": str(entry.get("paradigm") or ""),
                    "archive": str(entry.get("archive") or ""),
                    "n_subjects": str(entry.get("n_subjects") or ""),
                    "hours": str(entry.get("hours") or ""),
                    "licence": str(entry.get("licence") or entry.get("license") or ""),
                    "distribution": str(entry.get("distribution") or ""),
                }
            )
        if not rows:
            raise ValueError(f"Server corpus {corpus_id!r} contains no public datasets")
        return cls(
            pd.DataFrame(rows),
            cache_dir=cache_dir,
            eeg_dash_instance=client,
            name=corpus_id,
        )

    def _root(self, dsid: str) -> Path:
        """The cache folder of *dsid*, offline: its NEMAR twin's when the plan wrote there."""
        twin = nemar_twin_of(dsid)
        if twin and (self.cache_dir / twin / _MANIFEST).exists():
            return self.cache_dir / twin
        return self.cache_dir / dsid

    def _local(self, dsid: str, level: str | None, n_jobs: int) -> DatasetReport:
        """Check a local BIDS tree offline.

        Size checks reuse the scan beside a finished ``to_bids`` tree.
        Explicit verification requests a fresh scan.
        """
        root = self.cache_dir / dsid
        rep = DatasetReport(dsid, state="local")
        if not root.is_dir():
            rep.state = "problem"
            rep.problems.append(
                f"local: obtain it under its terms and place its BIDS tree at {root}"
            )
            return rep
        saved = _local_scan(dsid, root) if level is None else {}
        rep.entries = saved.get("entries") or _local_files(dsid, root)
        for rel in rep.entries:
            path = Path(rel)
            if path.is_absolute() or ".." in path.parts:
                rep.entries = {}
                rep.problems.append(f"path outside the dataset folder: {rel}")
                return rep
        if not saved.get("entries"):
            _check_entries(root, rep.entries.values(), level or "size", n_jobs)
            if rep.entries:
                _local_scan(dsid, root, entries=rep.entries)
        rep.subjects = len({p.split("/")[0] for p in rep.entries if p[:4] == "sub-"})
        if not rep.entries:
            rep.problems.append(f"no recording under {root}")
        elif not rep.ok:
            rep.state = "partial"
        return rep

    def _from_disk(
        self, dsid: str, *, level: str | None = None, n_jobs: int = 16
    ) -> DatasetReport:
        if LOCAL_DATASET_ID.fullmatch(dsid):
            return self._local(dsid, level, n_jobs)
        root = self._root(dsid)
        header, entries = _read_manifest(root)
        rep = DatasetReport(
            dsid,
            served_as=root.name if root.name != dsid else None,
            state=_state(root, entries),
            entries=entries,
            subjects=header.get("n_subjects"),
            size_bytes=header.get("size_bytes"),
        )
        if not entries:
            rep.problems.append("no manifest: run plan or download first")
        elif level is not None:
            self._check_all(rep, root, level, n_jobs)
        return rep

    # -- plan -------------------------------------------------------------

    def plan(self, *, subjects: Sequence[str] | None = None) -> CorpusReport:
        """Query the catalogue and write every dataset's manifest; no download.

        A catalogue change (files added, dropped or re-keyed) withdraws
        ``COMPLETE``; the report's ``drift`` lists the paths.
        """
        t0 = time.monotonic()
        reps = [self._plan(d, subjects)[0] for d in self.ids]
        return CorpusReport("plan", reps, time.monotonic() - t0)

    def _plan(
        self, dsid: str, subjects: Sequence[str] | None
    ) -> tuple[DatasetReport, Any]:
        """Plan one dataset; returns its report and the ``EEGDashDataset`` (None on a problem)."""
        from .dataset import EEGDashDataset  # noqa: PLC0415 (heavy import)

        if LOCAL_DATASET_ID.fullmatch(dsid):
            return self._from_disk(dsid), None
        rep = DatasetReport(dsid, state="problem")
        self._get_client()
        try:
            doc = self.client.get_dataset(dsid)
            query = {"subject": [str(s) for s in subjects]} if subjects else {}
            records = list(self.client.find(dataset=dsid, **query)) if doc else []
            if not records:
                rep.problems.append("not served by the catalogue")
                return rep, None
            # A retired OpenNeuro id is served as its NEMAR re-host (ds003810 ->
            # on003810, #404); EEGDashDataset caches it under the served id.
            served = str(doc.get("dataset_id") or records[0]["dataset"])
            dataset = EEGDashDataset(
                cache_dir=self.cache_dir,
                dataset=served,
                records=records,
                eeg_dash_instance=self.client,
                _suppress_comp_warning=True,
            )
            entries = _expected_files(doc, dataset)
        except Exception as exc:  # one broken dataset must not hide the others
            rep.problems.append(f"plan failed: {exc!r}"[:300])
            return rep, None
        root = self.cache_dir / served
        # The catalogue is a trust boundary: no path may leave the dataset folder.
        resolved_root = root.resolve()
        for rel in entries:
            if not (root / rel).resolve().is_relative_to(resolved_root):
                rep.problems.append(f"path outside the dataset folder: {rel}")
                return rep, None
        rep.served_as = served if served != dsid else None
        rep.size_bytes = doc.get("size_bytes")
        rep.subjects = len({r["subject"] for r in records if r.get("subject")})
        wanted = self.table.loc[dsid].get("n_subjects", "")
        if wanted and not subjects and rep.subjects < int(float(wanted)):
            rep.problems.append(
                f"the catalogue lists {rep.subjects} subjects, the table {wanted}"
            )
        _, old = _read_manifest(root)
        for path, entry in entries.items():  # keep what the last check found
            prev = old.get(path)
            if prev and prev.get("key") == entry["key"] and "state" in prev:
                entry["state"], entry["bytes"] = prev["state"], prev["bytes"]
                # the verdict kept; a complete dataset is not fetched again
                if "gone" in prev:
                    entry["required"], entry["gone"] = False, prev["gone"]
        if old and not subjects:
            rep.drift = {
                "added": sorted(set(entries) - set(old)),
                "removed": sorted(set(old) - set(entries)),
            }
        identity = sorted((p, e["key"] or "") for p, e in entries.items())
        header = {
            "dataset": served,
            "requested": dsid,
            "planned": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "plan_hash": hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16],
            "fingerprint": doc.get("ingestion_fingerprint"),
            "subjects": sorted(map(str, subjects)) if subjects else None,
            "n_subjects": rep.subjects,
            "size_bytes": rep.size_bytes,
        }
        _write_manifest(root, header, entries)
        complete = root / _COMPLETE
        if (
            complete.exists()
            and json.loads(complete.read_text()).get("plan_hash") != header["plan_hash"]
        ):
            complete.unlink()  # COMPLETE holds for the plan it was written for only
        rep.entries, rep.state = entries, _state(root, entries)
        return rep, dataset

    # -- download ---------------------------------------------------------

    def download(
        self,
        *,
        n_jobs: int = 8,
        n_datasets: int = 2,
        subjects: Sequence[str] | None = None,
        time_budget: float | None = None,
    ) -> CorpusReport:
        """Plan, fetch what is missing with ``download_all``, then check sizes.

        Datasets go smallest first, *n_datasets* at a time, *n_jobs* workers in
        all. A dataset ``COMPLETE`` for the current plan whose files are all
        still at their sizes is skipped without network. No dataset starts
        after *time_budget* seconds (those left are ``deferred``). Resuming is
        free: ``download_all`` skips every file already at its key's size.
        """
        t0 = time.monotonic()
        planned = [self._plan(d, subjects) for d in self.ids]
        queue = sorted(
            (p for p in planned if p[1] is not None),
            key=lambda p: (p[0].size_bytes is None, p[0].size_bytes or 0),
        )
        n_datasets = max(1, min(n_datasets, n_jobs))
        workers = max(1, n_jobs // n_datasets)
        deadline = None if time_budget is None else t0 + time_budget
        with ThreadPoolExecutor(max_workers=n_datasets) as pool:
            list(pool.map(lambda p: self._fetch(*p, workers, deadline), queue))
        return CorpusReport("download", [p[0] for p in planned], time.monotonic() - t0)

    def _fetch(
        self, rep: DatasetReport, dataset: Any, workers: int, deadline: float | None
    ) -> None:
        if deadline is not None and time.monotonic() >= deadline:
            rep.state = "deferred"
            rep.problems.append("not started: time budget spent")
            return
        root = self.cache_dir / (rep.served_as or rep.dataset_id)
        if rep.state == "complete":  # stat only; a file deleted since is refetched
            self._check_all(rep, root, "size", workers)
            if rep.ok:
                return
        t0 = time.monotonic()
        # download_all checks sizes only: a file verify found corrupt at the
        # right size would be kept, so it goes first and is fetched again.
        for entry in rep.entries.values():
            if entry.get("state") == "corrupt" and (root / entry["path"]).is_file():
                (root / entry["path"]).unlink()
        try:
            dataset.download_all(n_jobs=workers)
        except Exception as exc:  # DataIntegrityError lists the failed recordings
            failures = getattr(exc, "failures", None) or [(None, exc)]
            rep.problems.append(
                f"{len(failures)} recording(s) failed, first: {failures[0][1]!r}"[:300]
            )
        for rel in getattr(dataset, "_nemar_gone", ()):  # listed, never deposited
            if rel in rep.entries:
                rep.entries[rel].update(required=False, gone=_GONE)
        self._check_all(rep, root, "size", workers)
        logger.info("%s: %s, %.0f s", rep.dataset_id, rep.row(), time.monotonic() - t0)

    # -- verify and status ------------------------------------------------

    def verify(self, *, level: str = "size", n_jobs: int = 8) -> CorpusReport:
        """Check every expected file, offline; write or withdraw ``COMPLETE``.

        ``size`` compares sizes with the git-annex keys; ``hash`` also reads
        every keyed file (*n_jobs* at a time: one reader hashed 19 MB/s on
        Lustre). Directory recordings and the BrainVision data file are checked
        too.
        """
        if level not in ("size", "hash"):
            raise ValueError(f"level must be 'size' or 'hash', got {level!r}")
        t0 = time.monotonic()
        reports = [
            self._from_disk(dsid, level=level, n_jobs=n_jobs) for dsid in self.ids
        ]
        return CorpusReport("verify", reports, time.monotonic() - t0)

    @staticmethod
    def _check_all(rep: DatasetReport, root: Path, level: str, n_jobs: int) -> None:
        _check_entries(root, rep.entries.values(), level, n_jobs)
        header, _ = _read_manifest(root)
        _write_manifest(root, header, rep.entries)
        complete = root / _COMPLETE
        if not rep.ok:
            complete.unlink(missing_ok=True)
        elif level == "hash" or not complete.exists():  # keep a hash-level record
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            info = {"verified": now, "level": level, "plan_hash": header["plan_hash"]}
            _write_atomic(complete, json.dumps(info) + "\n")
        rep.state = _state(root, rep.entries)

    def status(self) -> CorpusReport:
        """Per dataset, from the manifests and ``COMPLETE`` markers only (no network, no stat)."""
        t0 = time.monotonic()
        return CorpusReport(
            "status", [self._from_disk(d) for d in self.ids], time.monotonic() - t0
        )

    def shards(
        self,
        out: str | Path,
        *,
        max_bytes: int | None = None,
        max_hours: float | None = None,
        max_records: int | None = None,
        workers: int = 8,
    ) -> list[dict]:
        """Plan conversion shards for this corpus's datasets (headers only, no data read).

        A shard holds at most *max_bytes* of raw data (20 GiB when None); *max_hours*
        and *max_records* are further limits, off by default.

        Writes ``records_<dsid>.csv``, ``shards.tsv`` and ``plan_summary.json`` under
        *out* (see :func:`eegdash.corpus_shards.plan_shards`) and returns the shard rows.
        """
        from .corpus_shards import DEFAULT_SHARD_BYTES, plan_shards  # noqa: PLC0415

        rows, _ = plan_shards(
            self.cache_dir,
            out,
            offline_ids=self.ids,
            max_bytes=max_bytes or DEFAULT_SHARD_BYTES,
            max_hours=max_hours,
            max_records=max_records,
            workers=workers,
        )
        return rows

    def convert(
        self,
        parts: str | Path,
        *,
        shards_tsv: str | Path | None = None,
        n_jobs: int = 1,
        shard: int | None = None,
        n_shards: int | None = None,
        positions: str | Path | None = None,
        accept_unverified: bool = False,
    ) -> list[dict]:
        """Convert the planned shards of this corpus into finished Zarr parts under *parts*.

        With no *shards_tsv*, the plan in ``<parts>/plan`` is used (call :meth:`shards`
        first, or pass a plan written by it). Row *shard* of the plan alone, or with
        *n_shards* every *n_shards*-th row from it, so that ``n_shards`` processes
        convert the plan between them. *positions* is a ``{name: [x, y, z]}`` JSON bank
        (default: braindecode's). Each shard converts through
        :func:`eegdash.corpus_convert.convert_shard`; one that fails does not stop the
        others and is returned as ``{"shard_id", "dataset", "problem"}``, as is a
        dataset of the corpus the plan lacks (by the first process only). Publish the
        parts with :meth:`merge`. Returns the parts' summaries.
        """
        from .corpus_convert import Bank, convert_shard  # noqa: PLC0415

        parts = Path(parts)
        rows, absent = self._plan_rows(parts, shards_tsv)
        if shard is not None:
            if not 0 <= shard < max(n_shards or len(rows), 1):
                raise ValueError(f"shard {shard} of {n_shards or len(rows)}")
            rows = rows[shard::n_shards] if n_shards else rows[shard : shard + 1]
        bank = Bank.from_json(positions) if positions else Bank.from_braindecode()
        summaries = [
            dict(
                shard_id=d,
                dataset=d,
                problem="not in the plan (not on disk, or shards not run)",
            )
            for d in (absent if not shard else [])
        ]
        for row in rows:
            subjects = (
                row["subjects"].split() if row["subjects"] not in ("", "all") else None
            )
            try:
                summaries.append(
                    convert_shard(
                        row["dataset"],
                        subjects,
                        Path(self.cache_dir),
                        parts / row["shard_id"],
                        offline=row["mode"] == "offline",
                        n_jobs=n_jobs,
                        bank=bank,
                        accept_unverified=accept_unverified,
                    )
                )
            except (Exception, SystemExit) as exc:  # one shard must not stop the others
                logger.error("%s: %s", row["shard_id"], exc)
                summaries.append(
                    dict(
                        shard_id=row["shard_id"],
                        dataset=row["dataset"],
                        problem=repr(exc)[:300],
                    )
                )
        return summaries

    def _plan_rows(
        self, parts: Path, shards_tsv: str | Path | None
    ) -> tuple[list[dict], list[str]]:
        """The plan's rows for this corpus's datasets, in the plan's order, and the datasets it lacks."""
        plan = Path(shards_tsv) if shards_tsv else parts / "plan" / "shards.tsv"
        if not plan.is_file():
            raise ValueError(f"{plan}: no plan, run shards first")
        with plan.open(newline="") as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        rows = [row for row in rows if row["dataset"] in self.ids]
        planned = {row["dataset"] for row in rows}
        return rows, [d for d in self.ids if d not in planned]

    def merge(
        self,
        parts: str | Path,
        dest: str | Path,
        name: str,
        *,
        shards_tsv: str | Path | None = None,
        base: str | Path | None = None,
        link: str = "hard",
    ) -> MergeReport:
        """Merge the planned parts into ``<dest>/<name>/<name>.zarr``; returns the merge report.

        Buckets follow the corpus's dataset order, then the shard number, whatever
        the plan's order. The table's ``licence`` column, when there is one, gives
        each bucket its licence (:func:`eegdash.corpus_merge.merge_parts`). Refused
        when the plan lacks a dataset of the corpus or a planned part is unfinished.
        """
        parts = Path(parts)
        rows, absent = self._plan_rows(parts, shards_tsv)
        if absent:
            raise ValueError(
                f"not in the plan (not on disk, or shards not run): {', '.join(absent)}"
            )
        missing = [
            r["shard_id"]
            for r in rows
            if not (parts / r["shard_id"] / "_DONE").exists()
        ]
        if missing:
            raise ValueError(
                f"{len(missing)} part(s) without _DONE: {', '.join(missing)}; convert "
                "them, or remove from shards.tsv a shard that cannot write any session "
                "(its dataset's only shard: leave the dataset out of the corpus)"
            )
        rows.sort(
            key=lambda r: (
                self.ids.index(r["dataset"]),
                int(r["shard_id"].rsplit("_", 1)[1]),
            )
        )
        licences = {
            d: v.strip() for d, v in self.table.get("licence", {}).items() if v.strip()
        }
        return merge_parts(
            [parts / r["shard_id"] for r in rows],
            dest,
            name,
            base=base,
            link=link,
            licences=licences,
        )

    def _get_client(self) -> Any:
        if self.client is None:
            from .api import EEGDash  # noqa: PLC0415

            self.client = EEGDash()
        return self.client

    def bundle(self) -> dict[str, Any] | None:
        """Fetch the server-hosted ``CorpusBundle`` lockfile for this corpus.

        Returns counts, licence and paradigm breakdowns, Parquet/Croissant
        artifact URLs, and ``external_artifacts`` (including AWS S3 Zarr file
        lists when published on ``data.eegdash.org``).
        """
        if not self.name:
            raise ValueError(
                "bundle() requires a named corpus (e.g. 'eegdash-corpus-reve-v0')"
            )
        return self._get_client().get_corpus_bundle(self.name)

    def zarr_file_list(
        self,
        *,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        buckets: Iterable[str | int] | None = None,
        licence_tier: str | None = None,
    ) -> ZarrFileList:
        """Fetch and filter the hosted Zarr store file list for this corpus.

        Parameters
        ----------
        licences : iterable of str, optional
            Explicit SPDX licence identifiers to keep.
        datasets : iterable of str, optional
            Restrict the file list to specific dataset identifiers.
        buckets : iterable of str or int, optional
            Restrict the file list to specific Zarr bucket identifiers.
        licence_tier : {"commercial"}, optional
            Keep the licences of ``corpus_store.COMMERCIAL_LICENCES``, in place
            of ``licences``.

        Returns
        -------
        ZarrFileList
            Filtered file list ready for inspection or :meth:`download_zarr`.

        """
        if not self.name:
            raise ValueError(
                "zarr_file_list() requires a named corpus (e.g. 'eegdash-corpus-reve-v0')"
            )
        return fetch_zarr_file_list(
            self.name,
            licences=licences,
            datasets=datasets,
            buckets=buckets,
            licence_tier=licence_tier,
            client=self._get_client(),
        )

    def download_zarr(
        self,
        dest: str | Path | None = None,
        *,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        buckets: Iterable[str | int] | None = None,
        licence_tier: str | None = None,
        n_jobs: int = 8,
        verify: str = "size",
        accept_licences: bool = False,
    ) -> ZarrDownloadReport:
        """Download the pre-converted Zarr v3 store (or a licence/bucket subset).

        The datasets keep their own licences; no file of the store is downloaded
        until ``accept_licences=True`` accepts them (the terms are in the error).

        Parameters
        ----------
        dest : str or Path, optional
            Destination directory. Defaults to ``<cache_dir>/<corpus_name>``.
        licences : iterable of str, optional
            Explicit SPDX licence identifiers to keep.
        datasets : iterable of str, optional
            Restrict downloads to specific dataset identifiers.
        buckets : iterable of str or int, optional
            Restrict downloads to specific Zarr bucket identifiers.
        licence_tier : {"commercial"}, optional
            Keep the licences of ``corpus_store.COMMERCIAL_LICENCES``, in place
            of ``licences``; read the store with the same tier.
        n_jobs : int, default 8
            Number of parallel download worker threads.
        verify : {"size", "hash"}, default "size"
            Check of a file already on disk and of each download: its size, or
            its size and SHA-256.
        accept_licences : bool, default False
            Accept the licences of the datasets downloaded. Required.

        Returns
        -------
        ZarrDownloadReport
            Counts of downloaded and skipped files.

        Raises
        ------
        LicenceTermsNotAccepted
            Without ``accept_licences=True``; its message gives the terms.
        OSError
            When a file fails, after every file was tried; a rerun resumes.

        """
        file_list = self.zarr_file_list(
            licences=licences,
            datasets=datasets,
            buckets=buckets,
            licence_tier=licence_tier,
        )
        terms = licence_terms(file_list)
        if accept_licences is not True:
            raise LicenceTermsNotAccepted(
                f"{terms}\nPass accept_licences=True to accept these terms and download."
            )
        logger.info("Licences accepted: %s", terms)
        target = Path(dest) if dest is not None else self.cache_dir / self.name
        return download_zarr_files(file_list, target, n_jobs=n_jobs, verify=verify)

    def open_zarr(self, store_path: str | Path | None = None) -> ZarrCorpusMetadata:
        """Read the root metadata of a local pre-converted Zarr v3 store.

        Parameters
        ----------
        store_path : str or Path, optional
            Path to ``<corpus>.zarr``. Defaults to
            ``<cache_dir>/<corpus_name>/<corpus_name>.zarr``, where
            :meth:`download_zarr` puts it.

        Returns
        -------
        ZarrCorpusMetadata
            The store's datasets, licences, buckets and sample count.

        """
        if store_path is None:
            if not self.name:
                raise ValueError(
                    "open_zarr() requires a store_path or a named corpus "
                    "(e.g. 'eegdash-corpus-reve-v0')"
                )
            store_path = self.cache_dir / self.name / f"{self.name}.zarr"
        return ZarrCorpusMetadata(store_path)

    def records(self) -> Iterator[Any]:
        """Every recording (:class:`EEGDashRaw`) of every dataset, offline."""
        from .dataset import EEGDashDataset  # noqa: PLC0415 (heavy import)

        for dsid in self.ids:
            root = self._root(dsid)
            if root.is_symlink():  # paths are recorded against the real folder
                root = root.resolve()
            yield from EEGDashDataset(
                cache_dir=root.parent, dataset=root.name, download=False
            ).datasets


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m eegdash.corpus",
        description="Plan, download, verify and report a corpus of EEGDash datasets.",
    )
    parser.add_argument(
        "command",
        choices=(
            "plan",
            "download",
            "verify",
            "status",
            "shards",
            "convert",
            "merge",
            "trials",
            "files",
            "bids",
            "download-zarr",
        ),
    )
    parser.add_argument(
        "corpus",
        help="a corpus name, a CSV with a dataset_id column, or ids a,b,c; "
        "trials: the store (<name>.zarr)",
    )
    parser.add_argument(
        "--cache-dir", help="default: eegdash.paths.get_default_cache_dir()"
    )
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--n-datasets", type=int, default=2, help="download")
    parser.add_argument(
        "--time-budget", type=float, help="download: seconds, then no new dataset"
    )
    parser.add_argument(
        "--level",
        choices=("size", "hash"),
        default="size",
        help="verify, download-zarr",
    )
    parser.add_argument("--json", help="write the report here as JSON")
    parser.add_argument(
        "--out",
        help="files: the CSV to write; shards: the plan directory; "
        "convert, merge: the parts directory (its plan in <out>/plan)",
    )
    parser.add_argument(
        "--shard", type=int, help="convert, bids: this process's number"
    )
    parser.add_argument(
        "--n-shards",
        type=int,
        help="convert: how many processes share the plan; bids: the subjects",
    )
    parser.add_argument(
        "--max-gb", type=float, help="shards: raw GiB per shard (default 20)"
    )
    parser.add_argument(
        "--positions", help="convert: a {name: [x, y, z]} JSON position bank, metres"
    )
    parser.add_argument(
        "--accept-unverified",
        action="store_true",
        help="convert: also a dataset whose raw files are not all verified",
    )
    parser.add_argument("--name", help="merge: the store's name")
    parser.add_argument(
        "--dest",
        help="merge: the folder the release goes to; "
        "download-zarr: the folder the store goes to (default <cache-dir>/<corpus>)",
    )
    parser.add_argument("--base", help="merge: a finished store to extend")
    parser.add_argument(
        "--labels",
        help="trials: the label map (CSV); run trials before the store's files list",
    )
    parser.add_argument(
        "--link",
        choices=("hard", "symlink", "copy"),
        help="merge (default hard), bids (default symlink): how to place data files",
    )
    parser.add_argument("--src", help="bids: the source tree")
    parser.add_argument(
        "--exclude", help="bids: a CSV key,match,reason of recordings to leave out"
    )
    parser.add_argument(
        "--keep-held-out",
        action="store_true",
        help="bids: do not apply the adapter's held-out table",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="bids: read every header, write only --json",
    )
    parser.add_argument("--adapter", help="bids: another adapter, module:Class")
    parser.add_argument("--datasets", help="download-zarr: only these, a,b,c")
    parser.add_argument("--buckets", help="download-zarr: only these, 0,1")
    parser.add_argument("--licences", help="download-zarr: only these, a,b,c")
    parser.add_argument(
        "--licence-tier",
        choices=("commercial",),
        help="download-zarr: only the licences that allow commercial use",
    )
    parser.add_argument(
        "--accept-licences",
        action="store_true",
        help="download-zarr: accept the datasets' licences; without it, their terms",
    )
    args = parser.parse_args(argv)
    command = args.command
    dataset_id = args.corpus.strip()
    if command in ("bids", "files") and not LOCAL_DATASET_ID.fullmatch(dataset_id):
        example = "tueg-2.0.1" if command == "bids" else "tdbrain-3.1"
        parser.error(f"{command} takes exactly one local dataset id ({example})")
    if command == "bids":
        from .to_bids import to_bids  # noqa: PLC0415

        if not args.src:
            parser.error("bids needs --src")
        try:
            report = to_bids(
                dataset_id,
                args.src,
                cache_dir=args.cache_dir,
                link=args.link or "symlink",
                exclude=args.exclude,
                keep_held_out=args.keep_held_out,
                dry_run=args.dry_run,
                n_jobs=args.n_jobs,
                shard=args.shard,
                n_shards=args.n_shards,
                adapter=args.adapter,
            )
        except ValueError as exc:
            print(f"BIDS REFUSED: {exc}")
            return 1
        print(report)
        if args.json:
            report.write(args.json)
        return 0 if report.ok else 1
    if command == "files":
        if not args.out:
            parser.error("files needs --out")
        root = Path(args.cache_dir or get_default_cache_dir()) / dataset_id
        try:
            n = write_file_list(root, args.out, n_jobs=args.n_jobs)
        except ValueError as exc:
            parser.error(str(exc))
        size = pd.read_csv(args.out)["size"].sum() if n else 0
        print(f"files: {n} files, {size / 1e9:.2f} GB -> {args.out}")
        return 0
    if command == "trials":
        if not args.labels:
            parser.error("trials needs --labels (the label map)")
        try:
            counts = write_trials(dataset_id, args.labels)
        except (ValueError, OSError) as exc:
            print(f"TRIALS REFUSED: {exc}")
            return 1
        problems = trial_problems(dataset_id)
        print(
            "\n".join(
                [*(f"PROBLEM {p}" for p in problems), json.dumps(counts, indent=1)]
            )
        )
        return 1 if problems else 0
    corpus = EEGDashCorpus(args.corpus, cache_dir=args.cache_dir)
    if command == "shards":
        if not args.out:
            parser.error("shards needs --out (the plan directory)")
        if args.max_gb is not None and args.max_gb <= 0:
            parser.error("--max-gb must be positive")
        rows = corpus.shards(
            args.out,
            max_bytes=int(args.max_gb * 1024**3) if args.max_gb else None,
            workers=args.n_jobs,
        )
        print(f"shards: {len(rows)} shard(s) -> {args.out}/shards.tsv")
        return 0
    if command == "convert":
        if not args.out:
            parser.error("convert needs --out (the parts directory)")
        try:
            summaries = corpus.convert(
                args.out,
                n_jobs=args.n_jobs,
                shard=args.shard,
                n_shards=args.n_shards,
                positions=args.positions,
                accept_unverified=args.accept_unverified,
            )
        except ValueError as exc:
            print(f"CONVERT REFUSED: {exc}")
            return 1
        failed = [s for s in summaries if "problem" in s]
        for s in failed:
            print(f"PROBLEM {s['shard_id']}: {s['problem']}")
        done = sum(s.get("n_sessions", 0) for s in summaries)
        print(
            f"convert: {len(summaries) - len(failed)} part(s), {done} sessions, "
            f"{len(failed)} problem(s) -> {args.out}"
        )
        return 1 if failed else 0
    if command == "merge":
        if not (args.out and args.name and args.dest):
            parser.error("merge needs --out (the parts directory), --name and --dest")
        try:
            merged = corpus.merge(
                args.out,
                args.dest,
                args.name,
                base=args.base,
                link=args.link or "hard",
            )
        except ValueError as exc:
            print(f"MERGE REFUSED: {exc}")
            return 1
        print(json.dumps(merged.to_dict(), indent=1))
        return 0
    if command == "download-zarr":
        for option in ("datasets", "buckets", "licences"):
            if getattr(args, option) == "":
                parser.error(f"--{option} needs at least one value")
        try:
            done = corpus.download_zarr(
                args.dest,
                licences=args.licences.split(",") if args.licences else None,
                licence_tier=args.licence_tier,
                datasets=args.datasets.split(",") if args.datasets else None,
                buckets=args.buckets.split(",") if args.buckets else None,
                n_jobs=args.n_jobs,
                verify=args.level,
                accept_licences=args.accept_licences,
            )
        except LicenceTermsNotAccepted as exc:
            print(f"DOWNLOAD REFUSED: {exc}")
            print("On the command line, pass --accept-licences.")
            return 1
        except ValueError as exc:
            print(f"DOWNLOAD REFUSED: {exc}")
            return 1
        print(
            f"download-zarr: {done.downloaded} downloaded, {done.skipped} skipped, "
            f"{done.bytes_downloaded / 1e9:.2f} GB -> {done.dest}"
        )
        return 0
    if command == "plan":
        report = corpus.plan()
    elif command == "download":
        report = corpus.download(
            n_jobs=args.n_jobs, n_datasets=args.n_datasets, time_budget=args.time_budget
        )
    elif command == "verify":
        report = corpus.verify(level=args.level, n_jobs=args.n_jobs)
    else:
        report = corpus.status()
    print(report)
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=1) + "\n")
    return 0 if report.ok else 1


__all__ = [
    "EEGDashCorpus",
    "CorpusReport",
    "DatasetReport",
    "main",
    "write_file_list",
]

if __name__ == "__main__":
    sys.exit(main())
