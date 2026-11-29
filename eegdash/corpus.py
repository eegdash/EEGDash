# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Plan, download, verify and hold a corpus of datasets: :class:`EEGDashCorpus`.

A corpus is a shipped name, a list of dataset ids, or a CSV with a
``dataset_id`` column. It uses :meth:`EEGDashDataset.download_all` and tracks
expected files and verification per dataset::

    corpus = EEGDashCorpus("eegdash-corpus-v0")
    corpus.download(n_jobs=16, n_datasets=4, time_budget=6 * 3600)
    corpus.verify(level="hash")
    corpus.convert("/data/out", shard=3, n_shards=64)
    corpus.merge("/data/out", "my-corpus")

Run ``python -m eegdash.corpus --help`` for CLI commands. Exit status 1
reports problems, including missing required files or a refused merge.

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
from .corpus_convert import (
    DEFAULT_SHARD_BYTES,
    LOCAL_SCAN_THREADS,
    PRIMARY_SUFFIXES,
    Bank,
    ConvertReport,
    Recipe,
    Shard,
    ShardReport,
    convert_shard,
    finished_part,
    get_recipe,
    is_local_id,
    local_subjects,
    plan_shards,
    recording_paths,
    shard_report,
    write_csv,
)
from .corpus_merge import MergeReport, merge_parts
from .dataset._source_inference import nemar_twin_of
from .logging import logger
from .paths import get_default_cache_dir
from .schemas import NEMAR_ROOT_METADATA_FILES

_MANIFEST = Path(".eegdash", "manifest.jsonl")
_COMPLETE = Path(".eegdash", "COMPLETE")
_OK = ("present", "absent")
_COUNTED = ("files", "present", "absent", "missing", "corrupt", "incomplete")
_CORPORA = Path(__file__).parent / "corpora"  # <name>.csv: the named corpora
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

    A recording is required; a sidecar or dataset-level file only when the
    record carries its git-annex key (a keyless one the archive lacks is
    skipped by ``download_all`` too).
    """
    files: dict[str, tuple[str, str | None]] = {}  # first reference wins
    storage = doc.get("storage") or {}
    keys = storage.get("annex_keys") or {}
    if storage.get("backend") in ("s3", "https"):  # _download_dataset_files
        for rel in filter(
            None, [storage.get("raw_key"), *(storage.get("dep_keys") or [])]
        ):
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
            "required": kind == "recording" or bool(key),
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
            is_recording = path.endswith(PRIMARY_SUFFIXES)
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
            p.relative_to(root).as_posix() for p in recording_paths(root, eeg_only=True)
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
                f"{self.action}: {len(frame)} datasets, "
                + ", ".join(f"{total[k]} {k}" for k in _COUNTED)
                + f"; {len(self.problems)} problem(s); {self.seconds:.0f} s",
            ]
        )


class EEGDashCorpus:
    """Manage datasets in a shared EEGDash cache.

    *source* is a shipped corpus name, one or more dataset ids, or a CSV with a
    ``dataset_id`` column. Multiple ids can be a sequence or a comma-separated
    string. An optional ``n_subjects`` column sets the expected
    minimum subject count. *cache_dir* defaults to
    :func:`eegdash.paths.get_default_cache_dir`. The optional catalogue client
    (*eeg_dash_instance*) is created on demand for online operations.
    """

    def __init__(
        self,
        source: str | Path | Sequence[str],
        *,
        cache_dir: str | Path | None = None,
        eeg_dash_instance: Any = None,
    ):
        if isinstance(source, str):
            path, named = Path(source), _CORPORA / f"{source}.csv"
            try:
                table_path = next((p for p in (path, named) if p.is_file()), None)
            except OSError:  # a comma-separated list can exceed the filename limit
                table_path = None
            dataset_id = source.strip()
            if table_path is not None:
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
            table = pd.read_csv(source, dtype=str, keep_default_na=False)
            if "dataset_id" not in table.columns:
                raise ValueError(f"{source}: a corpus table needs a dataset_id column")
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
        self.cache_dir = Path(cache_dir or get_default_cache_dir())
        self.client = eeg_dash_instance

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
        self, dsid: str, *, level: str | None = None, n_jobs: int = LOCAL_SCAN_THREADS
    ) -> DatasetReport:
        if is_local_id(dsid):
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

        if is_local_id(dsid):
            return self._from_disk(dsid), None
        rep = DatasetReport(dsid, state="problem")
        if self.client is None:
            from .api import EEGDash  # noqa: PLC0415

            self.client = EEGDash()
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

    # -- convert ----------------------------------------------------------

    def _subject_bytes(self, dsid: str) -> dict[str, int]:
        """Subject -> bytes, offline: from the manifest, else from the tree."""
        root = self._root(dsid)
        local = is_local_id(dsid)
        entries = {} if local else _read_manifest(root)[1]
        if not entries:
            if not root.is_dir():
                return {}
            saved = _local_scan(dsid, root) if local else {}
            if "subject_bytes" in saved:
                return saved["subject_bytes"]
            sizes = local_subjects(root)
            if local:
                _local_scan(dsid, root, subject_bytes=sizes)
            return sizes
        sizes: Counter = Counter()
        subjects = set()
        for path, entry in entries.items():
            first = path.split("/")[0]
            if not first.startswith("sub-"):
                continue
            sizes[first[4:]] += entry.get("size") or entry.get("bytes") or 0
            if entry.get("kind") == "recording":
                subjects.add(first[4:])
        return {s: sizes[s] for s in subjects}

    def shards(self, *, max_bytes: int = DEFAULT_SHARD_BYTES) -> list[Shard]:
        """The parts a conversion writes: per dataset, its subjects in groups of *max_bytes*.

        Computed offline from the manifests (or the tree of a local dataset),
        datasets in the order of the corpus and subjects sorted, so every
        process that asks gets the same list. A dataset that is not on disk
        has no shard.
        """
        return [
            shard
            for dsid in self.ids
            for shard in plan_shards(dsid, self._subject_bytes(dsid), max_bytes)
        ]

    def convert(
        self,
        out: str | Path,
        *,
        recipe: str | Recipe = "reve",
        shard: int | None = None,
        n_shards: int | None = None,
        max_bytes: int = DEFAULT_SHARD_BYTES,
        n_jobs: int = 1,
        positions: str | Path | Bank | None = None,
        require_complete: bool = True,
        compress: bool = True,
    ) -> ConvertReport:
        """Apply *recipe* and write one part per shard under ``<out>/parts/``.

        With *shard* omitted, convert every part. With *n_shards* omitted,
        convert just *shard*. Otherwise use *shard* as the starting index and
        *n_shards* as the stride. All workers use the same *max_bytes* and skip
        parts with ``_DONE``.

        Use *n_jobs* for each recording's filter and resampling. *positions*
        accepts a bank or JSON coordinates in metres and defaults to REVE's
        public bank. *require_complete* requires a successful verification;
        *compress* enables Blosc-zstd. The report succeeds when each shard
        holds at least one session.
        """
        t0 = time.monotonic()
        recipe = get_recipe(recipe)
        refused = [d for d in self.ids if recipe.refuses(d)]
        if refused:
            raise ValueError(
                f"benchmark source(s) of recipe {recipe.name!r} in the corpus: {refused}"
            )
        todo = self.shards(max_bytes=max_bytes)
        planned = {s.dataset_id for s in todo}
        reps = [
            ShardReport(d, d, problems=["nothing on disk: download or place it first"])
            for d in self.ids
            if d not in planned
        ]
        if shard is not None:
            n = len(todo) if n_shards is None else n_shards
            if not 0 <= shard < max(n, 1):
                raise ValueError(f"shard {shard} of {n}")
            todo = todo[shard::n] if n_shards else todo[shard : shard + 1]
            reps = reps if shard == 0 else []  # reported once, by the first process
        bank = positions if isinstance(positions, Bank) else None
        datasets: dict[str, tuple[set[str] | None, list[str]]] = {}
        for part in todo:
            dsid, dest = part.dataset_id, Path(out) / "parts" / part.name
            if (
                summary := finished_part(dest, dsid, part.subjects, recipe)
            ) is not None:
                reps.append(shard_report(part, "done", summary))
                continue
            if dsid not in datasets:
                rep = self._from_disk(dsid)
                names = {
                    p for p, e in rep.entries.items() if e.get("kind") == "recording"
                }
                problems = []
                if require_complete and not rep.ok:
                    problems = rep.problems or [
                        "files missing or unchecked: run verify first"
                    ]
                datasets[dsid] = names or None, problems
            files, problems = datasets[dsid]
            if problems:
                reps.append(ShardReport(part.name, dsid, problems=problems))
                continue
            if bank is None:
                bank = (
                    Bank.from_json(positions) if positions else Bank.from_braindecode()
                )
            try:
                summary = convert_shard(
                    dsid,
                    part.subjects,
                    self._root(dsid),
                    dest,
                    recipe=recipe,
                    bank=bank,
                    n_jobs=n_jobs,
                    compress=compress,
                    files=files,
                )
            except Exception as exc:  # one broken shard must not hide the others
                reps.append(
                    ShardReport(part.name, dsid, problems=[f"failed: {exc!r}"[:300]])
                )
                continue
            reps.append(shard_report(part, "converted", summary))
        return ConvertReport(reps, time.monotonic() - t0)

    # -- merge ------------------------------------------------------------

    def merge(
        self,
        out: str | Path,
        name: str,
        *,
        base: str | Path | None = None,
        link: str = "hard",
        max_bytes: int = DEFAULT_SHARD_BYTES,
        overwrite: bool = False,
        dest: str | Path | None = None,
    ) -> MergeReport:
        """Merge ``<out>/parts/`` into ``<dest>/<name>.zarr`` and its two CSVs.

        *dest* defaults to *out*. Use the *max_bytes* selected during conversion.
        Extend an optional read-only *base*. *link* selects hard links, symlinks,
        or copies. Replacing an existing store requires *overwrite*.
        """
        parts = [Path(out) / "parts" / s.name for s in self.shards(max_bytes=max_bytes)]
        licences = {}
        if "licence" in self.table.columns:
            licences = {
                d: str(v).strip()
                for d, v in self.table["licence"].items()
                if str(v).strip()
            }
        return merge_parts(
            parts,
            out if dest is None else dest,
            name,
            base=base,
            link=link,
            licences=licences,
            overwrite=overwrite,
        )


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
            "files",
            "bids",
        ),
    )
    parser.add_argument(
        "corpus", help="a corpus name, a CSV with a dataset_id column, or ids a,b,c"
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
        "--level", choices=("size", "hash"), default="size", help="verify"
    )
    parser.add_argument("--json", help="write the report here as JSON")
    parser.add_argument(
        "--out",
        help="convert: the parts go to <out>/parts/; merge: the parts are read "
        "from there and the store goes to <out>/<name>.zarr unless --dest; "
        "files: the CSV to write",
    )
    parser.add_argument(
        "--dest", help="merge: the folder the store goes to (default --out)"
    )
    parser.add_argument(
        "--shard", type=int, help="convert, bids: this process's number"
    )
    parser.add_argument(
        "--n-shards",
        type=int,
        help="convert: how many processes share the shards; bids: the subjects",
    )
    parser.add_argument("--recipe", default="reve", help="convert")
    parser.add_argument(
        "--max-gb", type=float, help="shards, convert: raw gigabytes per shard"
    )
    parser.add_argument(
        "--positions", help="convert: a {name: [x, y, z]} JSON position bank, metres"
    )
    parser.add_argument("--name", help="merge: the store's name")
    parser.add_argument("--base", help="merge: a finished store to extend")
    parser.add_argument(
        "--link",
        choices=("hard", "symlink", "copy"),
        help="merge (default hard), bids (default symlink)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="merge: replace a store of that name"
    )
    parser.add_argument(
        "--unverified",
        action="store_true",
        help="convert: also a dataset whose files were not all verified (refused by default)",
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
    args = parser.parse_args(argv)
    command = args.command
    dataset_id = args.corpus.strip()
    if command in ("bids", "files") and not is_local_id(dataset_id):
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
    corpus = EEGDashCorpus(args.corpus, cache_dir=args.cache_dir)
    max_bytes = int(args.max_gb * 1024**3) if args.max_gb else DEFAULT_SHARD_BYTES
    if command == "shards":
        shards = corpus.shards(max_bytes=max_bytes)
        for k, s in enumerate(shards):
            print(f"{k}\t{s.name}\t{len(s.subjects)}\t{s.n_bytes / 1e9:.2f} GB")
        print(f"shards: {len(shards)}")
        return 0 if shards else 1
    if command == "merge":
        if not args.out or not args.name:
            parser.error("merge needs --out and --name")
        try:
            report = corpus.merge(
                args.out,
                args.name,
                base=args.base,
                link=args.link or "hard",
                max_bytes=max_bytes,
                overwrite=args.overwrite,
                dest=args.dest,
            )
        except ValueError as exc:
            print(f"MERGE REFUSED: {exc}")
            return 1
    elif command == "convert":
        if not args.out:
            parser.error("convert needs --out")
        report = corpus.convert(
            args.out,
            recipe=args.recipe,
            shard=args.shard,
            n_shards=args.n_shards,
            max_bytes=max_bytes,
            n_jobs=args.n_jobs,
            positions=args.positions,
            require_complete=not args.unverified,
        )
    elif command == "plan":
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
    return 0 if command == "merge" or report.ok else 1


__all__ = [
    "EEGDashCorpus",
    "CorpusReport",
    "ConvertReport",
    "DatasetReport",
    "MergeReport",
    "Recipe",
    "Shard",
    "main",
    "write_file_list",
]

if __name__ == "__main__":
    sys.exit(main())
