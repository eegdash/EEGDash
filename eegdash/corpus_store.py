# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Server-hosted Zarr corpus file lists, Zarr v3 store metadata and a reader of the store.

Provides the client-side entry point for serving pre-converted Zarr v3 corpora
(e.g. hosted on AWS S3 with file lists published via
``https://data.eegdash.org/api/eegdash/corpora/{corpus_id}/bundle``) while
keeping the released ``eegdash-corpus-v0.zarr`` on-disk schema unchanged.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Iterable
from urllib.parse import urljoin

import numpy as np
import requests
import torch
from torch.utils.data import Dataset

from . import downloader


def _validate_relpath(relpath: str) -> str:
    cleaned = relpath.strip().lstrip("/")
    if not cleaned:
        raise ValueError("File-list entry has an empty path")
    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe relative path in Zarr file list: {relpath!r}")
    return pure.as_posix()


class LicenceTermsNotAccepted(RuntimeError):
    """Raised by :meth:`EEGDashCorpus.download_zarr` until ``accept_licences=True`` is passed."""


def licence_terms(file_list: "ZarrFileList") -> str:
    """The terms of a download: the licences of the datasets it holds, with what using them together means.

    A corpus has no licence of its own: each dataset keeps its own, and nothing is relicensed.
    The duties named are those of the Creative Commons (attribution, ``-NC``, ``-SA``,
    ``-ND``) and GNU (``GPL``, ``LGPL``, ``AGPL``) licence families; any other licence is
    listed by name only. A dataset with no listed licence is named, so it is not missed.
    """
    counts = file_list.licence_counts
    datasets = file_list.datasets
    if not datasets:
        return (
            "This file list names no dataset or licence: check each dataset's licence "
            "before using the files, as nothing is relicensed."
        )
    unlicensed = sorted(
        set(datasets) - {f.dataset for f in file_list.files if f.licence}
    )
    listed = ", ".join(f"{lic} ({n})" for lic, n in counts.items())
    if unlicensed:
        listed += (
            ", " if listed else ""
        ) + f"none listed ({len(unlicensed)}: {', '.join(unlicensed)})"
    upper = [lic.upper() for lic in counts]
    duties = []
    if any(lic.startswith("CC-BY") for lic in upper):
        duties.append("credit the datasets under a CC-BY licence")
    if any("-NC" in lic for lic in upper):
        duties.append("non-commercial use only (the -NC licences)")
    if any("-SA" in lic for lic in upper):
        duties.append("share-alike (the -SA licences)")
    if any("-ND" in lic for lic in upper):
        duties.append("no derivatives (the -ND licences)")
    if any("GPL" in lic for lic in upper):
        duties.append("the GNU licence's terms for the GPL-family datasets")
    n = len(datasets)
    return (
        f"This download holds {n} dataset{'' if n == 1 else 's'}, each under its own licence: {listed}. "
        "Nothing is relicensed: by accepting you agree to abide by every one of them"
        + (": " + "; ".join(duties) if duties else "")
        + ". Each file's licence is in the file list, each dataset's in the corpus's -licences.csv."
    )


# The SPDX licences licence_tier="commercial" keeps, and the known ones it leaves out; a licence in
# neither is refused. GPL-3.0 is left out by choice (copyleft).
COMMERCIAL_LICENCES = frozenset({"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"})
NOT_COMMERCIAL_LICENCES = frozenset({"CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0"})


def tier_licences(
    licence_tier: str, held: Iterable[str | None], where: str
) -> set[str]:
    """The licences among *held* (one per bucket) that *licence_tier* keeps.

    Raises ``ValueError`` for a tier other than ``"commercial"``, for a held
    licence in neither :data:`COMMERCIAL_LICENCES` nor
    :data:`NOT_COMMERCIAL_LICENCES` (or a bucket with none: it is never
    classed by guess), and when it keeps none of them.
    """
    if licence_tier != "commercial":
        raise ValueError(
            f"licence_tier must be 'commercial', or None for every licence; got {licence_tier!r}"
        )
    held = set(held)
    if unknown := held - COMMERCIAL_LICENCES - NOT_COMMERCIAL_LICENCES:
        raise ValueError(
            f"{where}: licence_tier={licence_tier!r} needs every bucket's licence "
            f"known; unknown: {sorted(map(str, unknown))} (select with licences= instead)"
        )
    if not (allowed := held & COMMERCIAL_LICENCES):
        raise ValueError(f"{where}: no bucket is in the licence tier {licence_tier!r}")
    return allowed


@dataclass(frozen=True)
class ZarrFileEntry:
    """One file in a pre-converted Zarr v3 store file list."""

    path: str
    size: int
    sha256: str
    bucket: str | None = None
    dataset: str | None = None
    licence: str | None = None


def _entry(line: int, row: dict[str, str]) -> ZarrFileEntry:
    """File-list row *line*; refused unless its size is a byte count and its SHA-256 64 hex digits."""
    size, sha256 = row["size"] or "", row["sha256"] or ""
    if not size.isdigit() or not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
        raise ValueError(
            f"file list row {line} ({row['path']!r}): size must be a byte count and "
            f"sha256 64 hex digits; got size={size!r}, sha256={sha256!r}"
        )
    return ZarrFileEntry(
        path=_validate_relpath(row["path"] or ""),
        size=int(size),
        sha256=sha256,
        bucket=row.get("bucket") or None,
        dataset=row.get("dataset") or None,
        licence=row.get("licence") or None,
    )


@dataclass(frozen=True)
class ZarrFileList:
    """The hosted file list of a pre-converted Zarr v3 store."""

    corpus_id: str
    files: tuple[ZarrFileEntry, ...]
    base_url: str | None = None

    @property
    def total_bytes(self) -> int:
        """Total declared byte size across all files in the file list."""
        return sum(f.size for f in self.files)

    @property
    def buckets(self) -> list[str]:
        """Sorted list of bucket identifiers present in the file list."""
        seen = {f.bucket for f in self.files if f.bucket is not None}
        return sorted(seen, key=lambda b: (0, int(b)) if b.isdigit() else (1, b))

    @property
    def datasets(self) -> list[str]:
        """Sorted list of unique dataset identifiers present in the file list."""
        return sorted({f.dataset for f in self.files if f.dataset})

    @property
    def licence_counts(self) -> dict[str, int]:
        """Number of unique datasets per SPDX licence in the file list."""
        by_ds = {f.dataset: f.licence for f in self.files if f.dataset and f.licence}
        return dict(sorted(Counter(by_ds.values()).items()))

    def filter(
        self,
        *,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        buckets: Iterable[str | int] | None = None,
        licence_tier: str | None = None,
    ) -> ZarrFileList:
        """Keep the files of these licences, datasets and buckets, and every file without a bucket.

        The files without a bucket (the store's root ``zarr.json`` and the tables
        beside the store, which :func:`eegdash.corpus_merge.merge_parts` reads
        with ``base=``) are kept whatever the filter. A bare string is one value.
        Raises ``ValueError`` for a value no file has, and when a filter is given
        and no file has a bucket (a list without a ``bucket`` column).

        Parameters
        ----------
        licences : iterable of str, optional
            SPDX licence identifiers to keep.
        datasets : iterable of str, optional
            Dataset identifiers to keep.
        buckets : iterable of str or int, optional
            Bucket identifiers to keep.
        licence_tier : {"commercial"}, optional
            Keep the licences of :data:`COMMERCIAL_LICENCES`, in place of
            ``licences``. A convenience filter, not access control.

        Returns
        -------
        ZarrFileList
            The kept files, with the same ``base_url``.

        """
        if licence_tier is not None:
            if licences is not None:
                raise ValueError("pass licence_tier or licences, not both")
            licences = tier_licences(
                licence_tier,
                {f.licence for f in self.files if f.bucket},
                self.corpus_id,
            )
        keep = {"licence": licences, "dataset": datasets, "bucket": buckets}
        keep = {
            k: {str(x).strip() for x in ([v] if isinstance(v, str) else v)}
            for k, v in keep.items()
            if v is not None
        }
        if keep and not any(f.bucket for f in self.files):
            raise ValueError(
                f"{self.corpus_id}: the file list has no bucket column to filter on"
            )
        for k, wanted in keep.items():
            if unknown := wanted - {getattr(f, k) for f in self.files}:
                raise ValueError(f"{self.corpus_id}: {k} {sorted(unknown)} not found")
        files = tuple(
            f
            for f in self.files
            if f.bucket is None or all(getattr(f, k) in v for k, v in keep.items())
        )
        return ZarrFileList(self.corpus_id, files, base_url=self.base_url)


@dataclass
class ZarrDownloadReport:
    """Outcome summary of :func:`download_zarr_files`."""

    dest: Path
    total_files: int
    downloaded: int = 0
    skipped: int = 0
    bytes_downloaded: int = 0


def fetch_zarr_file_list(
    corpus_id: str,
    *,
    licences: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    buckets: Iterable[str | int] | None = None,
    licence_tier: str | None = None,
    client: Any,
) -> ZarrFileList:
    """Load and optionally filter the corpus's hosted Zarr file list.

    The list is the CSV ``client.get_corpus_bundle(corpus_id)["external_artifacts"]
    ["zarr_manifest"]["href"]`` points to: the ``path,size,sha256`` columns
    :func:`eegdash.corpus.write_file_list` writes, plus ``bucket,dataset,licence``.
    *client* is an :class:`eegdash.EEGDash`; a relative ``href`` is resolved
    against its API URL. The list is fetched without the client's headers.
    """
    bundle = client.get_corpus_bundle(corpus_id)
    if not bundle:
        raise LookupError(
            f"Corpus bundle {corpus_id!r} was not found on the EEGDash server."
        )
    art = (bundle.get("external_artifacts") or {}).get("zarr_manifest")
    if not isinstance(art, dict) or not art.get("href"):
        raise LookupError(
            f"Corpus {corpus_id!r} does not publish a hosted Zarr file list in "
            "bundle['external_artifacts'] yet (expected key 'zarr_manifest')."
        )
    resp = requests.get(urljoin(f"{client._client.api_url}/", art["href"]), timeout=60)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))
    if missing := {"path", "size", "sha256"} - set(reader.fieldnames or ()):
        raise ValueError(f"{corpus_id}: the file list has no {sorted(missing)} column")
    files = tuple(_entry(line, row) for line, row in enumerate(reader, start=2))
    return ZarrFileList(corpus_id, files, base_url=art.get("base_url")).filter(
        licences=licences, datasets=datasets, buckets=buckets, licence_tier=licence_tier
    )


def _fetch(
    fs: downloader.S3Client,
    base_url: str,
    dest: Path,
    verify_hash: bool,
    entry: ZarrFileEntry,
) -> str | Exception:
    """Fetch *entry* unless its file is already there: "skipped", "downloaded" or the error."""
    target = dest / entry.path
    key = f"SHA256-s{entry.size}--{entry.sha256}"
    try:
        downloader.verify_file(target, key, verify_hash=verify_hash)
    except OSError:  # absent, or not the listed file
        pass
    else:
        return "skipped"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fs.get_file(
            f"{base_url}/{entry.path}", target, annex_key=key, verify_hash=verify_hash
        )
    except Exception as exc:  # a missing object is a 403, botocore's are not OSError
        return exc
    return "downloaded"


def download_zarr_files(
    file_list: ZarrFileList,
    dest: str | Path,
    *,
    n_jobs: int = 8,
    verify: str = "size",
) -> ZarrDownloadReport:
    """Download the files of *file_list* from its ``s3://`` base URL into *dest*.

    A file already in *dest* with the listed size (and SHA-256, with
    ``verify="hash"``) is skipped. Each download goes through
    :meth:`eegdash.downloader.S3Client.get_file`, which retries and publishes a
    file only once it matches the list. Every file is tried; then one
    ``OSError`` names the files that failed, and a rerun fetches only those.
    """
    if verify not in ("size", "hash"):
        raise ValueError(f"verify must be 'size' or 'hash'; got {verify!r}")
    base_url = file_list.base_url or ""
    if not base_url.startswith("s3://"):
        raise ValueError(f"the file list's base_url must be s3://...; got {base_url!r}")
    dest = Path(dest)
    workers = max(1, int(n_jobs))
    fetch = partial(
        _fetch,
        downloader.get_s3_filesystem(max_concurrency=workers),
        base_url.rstrip("/"),
        dest,
        verify == "hash",
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fetch, file_list.files))
    failed = [
        f"{e.path} ({type(r).__name__}: {r})"
        for e, r in zip(file_list.files, results)
        if isinstance(r, Exception)
    ]
    if failed:
        raise OSError(
            f"{len(failed)} of {len(results)} files failed to download into {dest} "
            f"(rerun to resume): {'; '.join(failed[:5])}"
        )
    fetched = [e for e, r in zip(file_list.files, results) if r == "downloaded"]
    return ZarrDownloadReport(
        dest=dest,
        total_files=len(results),
        downloaded=len(fetched),
        skipped=len(results) - len(fetched),
        bytes_downloaded=sum(e.size for e in fetched),
    )


class ZarrCorpusMetadata:
    """The root metadata of a released EEGDash Zarr v3 store.

    Reads the root group's attributes as
    :func:`eegdash.corpus_merge.merge_parts` writes them (``datasets``,
    ``licences``, ``n_samples``, ``buckets``); no array is read. The metadata
    describe the whole store, whatever part of it was downloaded.
    """

    def __init__(self, store_path: str | Path):
        import zarr  # noqa: PLC0415

        self.path = Path(store_path)
        self._attrs = dict(zarr.open_group(str(self.path), mode="r").attrs)

    @property
    def datasets(self) -> list[str]:
        """Dataset identifiers held by the store."""
        return list(self._attrs.get("datasets") or [])

    @property
    def licences(self) -> dict[str, str]:
        """Mapping from dataset identifier to SPDX licence string."""
        return dict(self._attrs.get("licences") or {})

    @property
    def n_samples(self) -> int:
        """Total number of windows recorded in the store's root metadata."""
        return int(self._attrs.get("n_samples") or 0)

    def buckets(
        self,
        *,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return bucket metadata rows filtered by SPDX set or datasets.

        Parameters
        ----------
        licences : iterable of str, optional
            Explicit set of allowed SPDX licence identifiers.
        datasets : iterable of str, optional
            Restrict buckets to these dataset identifiers.

        Returns
        -------
        list of dict
            Matching bucket metadata dictionaries with resolved ``"licence"``.

        """
        allowed_licences = (
            frozenset(str(x).strip() for x in licences)
            if licences is not None
            else None
        )
        allowed_datasets = (
            frozenset(str(d).strip() for d in datasets)
            if datasets is not None
            else None
        )
        ds_licences = self.licences
        selected: list[dict[str, Any]] = []
        for row in self._attrs.get("buckets") or ():
            dsid = str(row.get("dataset", ""))
            lic = row.get("licence") or ds_licences.get(dsid)
            if allowed_licences is not None and lic not in allowed_licences:
                continue
            if allowed_datasets is not None and dsid not in allowed_datasets:
                continue
            selected.append(dict(row, licence=lic))
        return selected

    def dataset(
        self,
        *,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        licence_tier: str | None = None,
        sd_floor: float = 1e-6,
        clip: float = 15.0,
        buckets: Iterable[str | int] | None = None,
        normalize: bool = True,
        metadata: bool = False,
        scale: str = "sd",
    ) -> ZarrCorpusDataset:
        """The windows of the selected buckets as a :class:`ZarrCorpusDataset`.

        A bare string is one value; ``licence_tier`` selects as in
        :meth:`ZarrFileList.filter`, so a store downloaded with a tier is read
        with the same tier. Raises ``ValueError`` for a store of another
        format or version, a window its buckets do not have, a dataset or
        licence the store does not hold, a selection with no bucket, and a
        selected bucket whose group is absent from disk (rerun
        :meth:`eegdash.EEGDashCorpus.download_zarr` to complete an interrupted
        download; a bucket missing only some chunk files is not detected here,
        ``download_zarr`` checks every file).

        ``buckets`` keeps these bucket numbers (str or int), combined with
        ``licences``, ``licence_tier`` and ``datasets`` (a bucket is kept when it matches every
        filter given); a bucket the store does not hold is refused.
        ``normalize=False`` reads the stored microvolts, so ``sd_floor`` and
        ``clip`` are then ignored; ``metadata=True`` adds each window's
        metadata to its item (see :class:`ZarrCorpusDataset`). ``scale="iqr"``
        centres on each session's median and divides by its interquartile range
        (the ``robust`` array, written by recipes that ask for it) in place of
        its mean and SD. A version-2 store (a recipe that keeps each session's
        last, zero-padded window) is read with that window, its padding left at 0.
        """
        rows = self._select(licences, datasets, licence_tier, buckets, scale)
        return ZarrCorpusDataset(
            self.path,
            rows,
            sd_floor=sd_floor,
            clip=clip,
            normalize=normalize,
            metadata=metadata,
            scale=scale,
        )

    def trials(
        self,
        tmin: float | None = None,
        tmax: float | None = None,
        *,
        event_id: dict[str, int] | Iterable[str] | None = None,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        licence_tier: str | None = None,
        buckets: Iterable[str | int] | None = None,
        sd_floor: float = 1e-6,
        clip: float = 15.0,
        normalize: bool = True,
        metadata: bool = False,
        scale: str = "sd",
    ) -> ZarrCorpusTrials:
        """One trial a stored event, from ``tmin`` to ``tmax`` seconds after its onset.

        For stores whose recipe keeps events and each session's last window
        (``bci-v0``, ``bci-v0-eval``); another store is refused. A trial holds
        ``round((tmax - tmin) * sfreq)`` samples, ``tmax`` excluded (one sample
        fewer than ``mne.Epochs``). ``event_id`` maps the event descriptions to
        keep to integer labels; a list of descriptions (or one string) labels
        them 0, 1, … in its order; ``None`` keeps every description of the
        selected buckets but those starting ``BAD``, labelled in sorted order. A
        trial that would start before its session or end after it is dropped
        (counted in ``n_dropped``). Selection, ``scale``, ``sd_floor``, ``clip``
        and ``normalize`` are those of :meth:`dataset`, with the stats of the
        trial's session. Construction reads the selected buckets' events and
        sessions, no signal.

        With ``event_id=None`` on a store whose selected buckets hold ``trials``
        (:func:`eegdash.corpus_merge.write_trials`), the trials are those stored,
        in the buckets that hold them (the others have no label): ``y`` is the
        class code within the trial's head (``head``, an index into ``heads``,
        the sorted ``(dataset, head name)`` pairs), each trial its stored window, or
        ``tmin`` to ``tmax`` seconds from its event's onset when both are given
        (``n_times`` is then their length, else ``None``).
        """
        import zarr  # noqa: PLC0415

        rows = self._select(licences, datasets, licence_tier, buckets, scale)
        sfreq = float(self._attrs["sfreq"])
        groups = [
            zarr.open_group(str(self.path / str(b["bucket"])), mode="r") for b in rows
        ]
        # without "length", a session's last samples are in no window
        if no := [
            b["bucket"]
            for b, g in zip(rows, groups)
            if "length" not in g or "events" not in g
        ]:
            raise ValueError(
                f"{self.path}: buckets without events or kept last windows {no}"
            )
        stored = (
            []
            if event_id is not None
            else [k for k, g in enumerate(groups) if "trials" in g]
        )
        n = None
        if tmin is not None or tmax is not None or not stored:
            if tmin is None or tmax is None:
                raise ValueError("tmin and tmax: both, or neither with stored trials")
            n, offset = round((tmax - tmin) * sfreq), round(tmin * sfreq)
            if n < 1:
                raise ValueError(f"tmax {tmax} must exceed tmin {tmin}")
        index, dropped = [], 0
        if stored:
            rows, groups = [rows[k] for k in stored], [groups[k] for k in stored]
            names = [dict(g["trials"].attrs) for g in groups]
            for k, g in enumerate(groups):
                durations = np.array([int(s["duration"]) for s in g.attrs["sessions"]])
                t = g["trials"][:].astype(np.int64)
                start, stop = t[:, 2], t[:, 3]
                if n is not None:
                    start = t[:, 1] + offset
                    stop = start + n
                fits = (start >= 0) & (stop <= durations[t[:, 0]])
                dropped += int((~fits).sum())
                index += np.column_stack(
                    [np.full(len(t), k), t[:, 0], start, stop, t[:, 4], t[:, 5]]
                )[fits].tolist()
        else:
            names = [g.attrs["event_types"] for g in groups]
            if event_id is None:
                every = {
                    d for t in names for d in t.values() if not d.startswith("BAD")
                }
                event_id = sorted(every)
            if isinstance(event_id, str):
                event_id = [event_id]
            if not isinstance(event_id, dict):
                event_id = {d: i for i, d in enumerate(event_id)}
            for k, (g, t) in enumerate(zip(groups, names)):
                durations = [int(s["duration"]) for s in g.attrs["sessions"]]
                for s, _, sample, _, code in g["events"][:]:
                    desc = t[str(int(code))]
                    if desc not in event_id:
                        continue
                    start = int(sample) + offset
                    if start < 0 or start + n > durations[int(s)]:
                        dropped += 1
                        continue
                    index.append((k, int(s), start, start + n, event_id[desc], code))
        if not index:
            which = "stored" if stored else f"of {sorted(event_id)}"
            raise ValueError(f"{self.path}: no trial {which} fits")
        return ZarrCorpusTrials(
            self.path,
            rows,
            np.array(index, dtype=np.int64),
            n,
            event_id,
            names,
            dropped,
            sd_floor=sd_floor,
            clip=clip,
            normalize=normalize,
            metadata=metadata,
            scale=scale,
        )

    def _select(self, licences, datasets, licence_tier, buckets, scale) -> list[dict]:
        """The rows of the buckets every filter keeps, checked on disk."""
        import zarr  # noqa: PLC0415

        kind = tuple(self._attrs.get(k) for k in ("format", "version", "window"))
        if kind[0] != "reve-samples" or kind[1] not in (1, 2):
            raise ValueError(f"{self.path}: (format, version, window) {kind}")
        if scale not in ("sd", "iqr"):
            raise ValueError(f"scale {scale!r}: 'sd' or 'iqr'")
        every = self.buckets()
        entries = ZarrFileList(  # the buckets, selected as a file list is
            str(self.path),
            tuple(
                ZarrFileEntry(
                    str(b["bucket"]),
                    0,
                    "",
                    str(b["bucket"]),
                    str(b["dataset"]),
                    b["licence"],
                )
                for b in every
            ),
        ).filter(
            licences=licences,
            datasets=datasets,
            buckets=buckets,
            licence_tier=licence_tier,
        )
        kept = {f.bucket for f in entries.files}
        if not (rows := [b for b in every if str(b["bucket"]) in kept]):
            raise ValueError(f"{self.path}: no bucket matches every filter given")
        if missing := [
            b["bucket"]
            for b in rows
            if not (self.path / str(b["bucket"]) / "zarr.json").exists()
        ]:
            raise ValueError(f"{self.path}: selected buckets missing on disk {missing}")
        # the store's own window (a recipe's), which a merge checks every bucket against
        data = zarr.open_array(
            str(self.path / str(rows[0]["bucket"]) / "data"), mode="r"
        )
        if data.shape[1] != kind[2]:
            raise ValueError(f"{self.path}: (format, version, window) {kind}")
        if (
            scale == "iqr"
            and not (self.path / str(rows[0]["bucket"]) / "robust").exists()
        ):
            raise ValueError(
                f"{self.path}: scale='iqr' needs the robust array; this store has none"
            )
        return rows


class ZarrCorpusDataset(Dataset):
    """The windows of a Zarr corpus store, normalised and clipped as REVE trains on them.

    Windows are ordered by bucket number, then row. Item ``i`` is ``(x, pos)``:
    ``x`` float32 ``(C, window)``, ``clip((x - mean) / sd, -clip, clip)`` with
    the stats of the window's session, where a channel whose SD is at most
    ``sd_floor`` reads 0 (so ``sd_floor=0`` still zeroes a channel of SD 0); ``pos`` float32 ``(C, 3)``, the bucket's stored
    electrode positions in metres. With ``normalize=False``, ``x`` is the
    stored window in microvolts, neither normalised nor clipped. With
    ``metadata=True``, item ``i`` is ``(x, pos, meta)``, ``meta`` a dict of
    the window's ``dataset`` (str), ``bucket`` (int), ``session`` (int, its
    index in the bucket's ``session`` array and ``sessions`` attribute),
    ``row`` (int, its index in the bucket), ``file`` (str, the session's
    source recording as the bucket's ``sessions`` attribute records it) and
    ``length`` (int, the window's valid samples: less than the window only for
    a session's last window in a version-2 store, whose padding reads 0), which
    torch's default collate batches. ``scale="iqr"`` uses the session's median
    and interquartile range (the ``robust`` array) for its mean and SD. ``n_chans`` holds one channel count per
    window, for samplers that batch windows of one channel count together.
    Construction reads no array: a bucket's sessions, stats and positions
    are loaded on its first window. Zarr's local store keeps no file open,
    so DataLoader workers, forked or spawned, read with what they inherit.
    Each window is one read through Zarr itself, with no batched or direct
    shard reads: the reader is not yet tuned for multi-GPU training throughput.
    """

    def __init__(
        self,
        path,
        buckets: list[dict[str, Any]],
        *,
        sd_floor: float,
        clip: float,
        normalize: bool = True,
        metadata: bool = False,
        scale: str = "sd",
    ):
        self.path, self.sd_floor, self.clip = str(path), sd_floor, clip
        self.normalize, self.metadata, self.scale = normalize, metadata, scale
        self.buckets = [str(b["bucket"]) for b in buckets]
        self._datasets = [str(b["dataset"]) for b in buckets]  # one a bucket
        counts = [int(b["n_samples"]) for b in buckets]
        self.n_chans = np.repeat(  # 2 bytes a window
            np.array([b["n_chans"] for b in buckets], dtype=np.int16), counts
        )
        self._ends = np.cumsum(counts)
        self._cache: dict[int, tuple] = {}

    def __len__(self) -> int:
        return int(self._ends[-1])

    def _bucket(self, k: int):
        if k not in self._cache:
            import zarr  # noqa: PLC0415

            g = zarr.open_group(f"{self.path}/{self.buckets[k]}", mode="r")
            stats = g["robust" if self.scale == "iqr" else "stats"][:]
            stats[:, 1][stats[:, 1] <= self.sd_floor] = np.inf  # (x - mean) / inf = 0
            self._cache[k] = (
                g["data"],
                g["session"][:],
                stats,
                torch.from_numpy(g["positions"][:]).float(),
                [str(s["file"]) for s in g.attrs["sessions"]]
                if self.metadata
                else None,
                g["length"][:] if "length" in g else None,  # version 2
            )
        return self._cache[k]

    def _normalised(self, x: np.ndarray, stats_row: np.ndarray) -> np.ndarray:
        if not self.normalize:
            return x
        mean, sd = stats_row
        return np.clip((x - mean) / sd, -self.clip, self.clip)

    def __getitem__(self, i: int) -> tuple:
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(np.searchsorted(self._ends, i, side="right"))
        row = int(i - (self._ends[k - 1] if k else 0))
        data, session, stats, pos, files, length = self._bucket(k)
        x = self._normalised(data[row], stats[session[row]])
        valid = len(x) if length is None else int(length[row])
        x[valid:] = 0  # the padding of a session's last window stays 0
        item = (
            torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32)),
            pos.clone(),
        )
        if not self.metadata:
            return item
        s = int(session[row])
        meta = dict(
            dataset=self._datasets[k],
            bucket=int(self.buckets[k]),
            session=s,
            row=row,
            file=files[s],
            length=valid,
        )
        return (*item, meta)


class ZarrCorpusTrials(ZarrCorpusDataset):
    """One trial a stored event or stored trial, cut across window boundaries; see :meth:`ZarrCorpusMetadata.trials`.

    Item ``i`` is ``(x, pos, y)``: ``x`` float32 ``(C, n_times)`` (with stored
    windows, the trial's own length), normalised as :class:`ZarrCorpusDataset`
    with the stats of the trial's session (or microvolts with
    ``normalize=False``), ``pos`` the bucket's positions, ``y`` the event's
    label in ``event_id`` (with stored trials, the class code). With
    ``metadata=True``, item ``i`` is ``(x, pos, y, meta)``, ``meta`` a dict of
    ``dataset``, ``bucket``, ``session``, ``subject`` (the ``sub-`` label of
    the session's file), ``file``, ``start`` (the trial's first sample in its
    session) and ``description``, or with stored trials ``label`` (the class
    name) and ``head``. ``y``, ``n_chans`` and ``n_dropped`` are arrays and
    counts over the whole selection, for splits and samplers. With stored
    trials, ``y`` is a class code within a head: ``head`` gives each trial's
    index into ``heads``, the sorted ``(dataset, head name)`` pairs of the
    selection, so a class code is read with its head (``None`` when cutting
    events).
    """

    def __init__(self, path, buckets, index, n_times, event_id, names, n_dropped, **kw):
        super().__init__(path, buckets, **kw)
        self._index, self.n_times = index, n_times
        self.event_id = None if event_id is None else dict(event_id)
        self.n_dropped = n_dropped
        self.y = index[:, 4]
        chans = np.array([b["n_chans"] for b in buckets], dtype=np.int16)
        self.n_chans = chans[index[:, 0]]
        # each bucket's event_types (code (str) -> description), or its trials' heads and classes
        self._names = names
        self.heads = self.head = None
        if event_id is None:
            keys, inverse = np.unique(index[:, [0, 5]], axis=0, return_inverse=True)
            pairs = [(self._datasets[k], names[k]["heads"][h]) for k, h in keys]
            self.heads = sorted(set(pairs))
            self.head = np.array([self.heads.index(p) for p in pairs])[inverse.ravel()]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, i: int) -> tuple:
        if not 0 <= i < len(self):
            raise IndexError(i)
        k, s, start, stop, label, code = (int(v) for v in self._index[i])
        data, session, stats, pos, files, _ = self._bucket(k)
        w = data.shape[1]
        first = int(np.searchsorted(session, s))  # a session's windows are contiguous
        r0, r1 = first + start // w, first + (stop - 1) // w
        x = data[r0 : r1 + 1].reshape(-1, data.shape[-1])[start % w :][: stop - start]
        x = self._normalised(x, stats[s])
        item = (
            torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32)),
            pos.clone(),
            label,
        )
        if not self.metadata:
            return item
        meta = dict(
            dataset=self._datasets[k],
            bucket=int(self.buckets[k]),
            session=s,
            subject=files[s].split("/", 1)[0].removeprefix("sub-"),
            file=files[s],
            start=start,
        )
        if self.event_id is None:
            head = self._names[k]["heads"][code]
            meta.update(label=self._names[k]["classes"][head][label], head=head)
        else:
            meta["description"] = self._names[k][str(code)]
        return (*item, meta)


__all__ = [
    "ZarrCorpusDataset",
    "ZarrCorpusMetadata",
    "ZarrCorpusTrials",
    "ZarrDownloadReport",
    "ZarrFileEntry",
    "ZarrFileList",
    "download_zarr_files",
    "fetch_zarr_file_list",
]
