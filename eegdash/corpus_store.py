# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Server-hosted Zarr corpus file lists and Zarr v3 store loading.

Provides the client-side entry point for serving pre-converted Zarr v3 corpora
(e.g. hosted on AWS S3 with file lists published via
``https://data.eegdash.org/api/eegdash/corpora/{corpus_id}/bundle``) while
keeping the released ``eegdash-corpus-v0.zarr`` on-disk schema unchanged.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator
from urllib.parse import urljoin

import numpy as np
import requests

from . import downloader


def _validate_relpath(relpath: str) -> str:
    cleaned = relpath.strip().lstrip("/")
    if not cleaned:
        raise ValueError("File-list entry has an empty path")
    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe relative path in Zarr file list: {relpath!r}")
    return pure.as_posix()


@dataclass(frozen=True)
class ZarrFileEntry:
    """One file in a pre-converted Zarr v3 store file list."""

    path: str
    size: int
    sha256: str
    bucket: str | None = None
    dataset: str | None = None
    licence: str | None = None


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
    ) -> ZarrFileList:
        """Keep the files of these licences, datasets and buckets, and every file without a bucket.

        The files without a bucket (the store's root ``zarr.json`` and the tables
        beside the store, which :func:`eegdash.corpus_merge.merge_parts` reads
        with ``base=``) are kept whatever the filter. Raises ``ValueError`` when
        a filter is given and no file has a bucket (a list without a ``bucket``
        column).

        Parameters
        ----------
        licences : iterable of str, optional
            SPDX licence identifiers to keep.
        datasets : iterable of str, optional
            Dataset identifiers to keep.
        buckets : iterable of str or int, optional
            Bucket identifiers to keep.

        Returns
        -------
        ZarrFileList
            The kept files, with the same ``base_url``.

        """
        keep = {"licence": licences, "dataset": datasets, "bucket": buckets}
        keep = {
            k: {str(x).strip() for x in v} for k, v in keep.items() if v is not None
        }
        if keep and not any(f.bucket for f in self.files):
            raise ValueError(
                f"{self.corpus_id}: the file list has no bucket column to filter on"
            )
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
    files = tuple(
        ZarrFileEntry(
            path=_validate_relpath(row["path"]),
            size=int(row["size"]),
            sha256=row["sha256"],
            bucket=row.get("bucket") or None,
            dataset=row.get("dataset") or None,
            licence=row.get("licence") or None,
        )
        for row in csv.DictReader(io.StringIO(resp.text))
    )
    return ZarrFileList(corpus_id, files, base_url=art.get("base_url")).filter(
        licences=licences, datasets=datasets, buckets=buckets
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


class ZarrCorpusStore:
    """Read-only wrapper over a released EEGDash Zarr v3 store.

    Preserves the released ``eegdash-corpus-v0.zarr`` on-disk schema unchanged
    (``root.attrs["buckets"]``, ``root.attrs["licences"]``, ``b["data"]``,
    ``b["stats"]``, ``b["session"]``, ``b["positions"]``) and provides licence
    filtering and recipe-defined per-session normalization.
    """

    def __init__(self, store_path: str | Path, *, root: Any = None):
        self.path = Path(store_path)
        if root is not None:
            self._root = root
        else:
            try:
                import zarr  # noqa: PLC0415
            except ImportError as exc:
                raise ImportError(
                    "Opening a Zarr corpus store requires zarr>=3 "
                    "(install with `pip install 'zarr>=3'`)."
                ) from exc
            self._root = zarr.open_group(str(self.path), mode="r")

    @property
    def attrs(self) -> dict[str, Any]:
        """Copy of the root Zarr group's attributes."""
        return dict(self._root.attrs)

    @property
    def licences(self) -> dict[str, str]:
        """Mapping from dataset identifier to SPDX licence string."""
        return dict(self._root.attrs.get("licences") or {})

    @property
    def n_samples(self) -> int:
        """Total number of windows recorded in the store's root metadata."""
        return int(self._root.attrs.get("n_samples") or 0)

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
        for row in self._root.attrs.get("buckets") or ():
            dsid = str(row.get("dataset", ""))
            lic = row.get("licence") or ds_licences.get(dsid)
            if allowed_licences is not None and lic not in allowed_licences:
                continue
            if allowed_datasets is not None and dsid not in allowed_datasets:
                continue
            selected.append(dict(row, licence=lic))
        return selected

    def read_sample(
        self,
        bucket: str | int,
        index: int,
        *,
        normalize: bool = True,
        clip: float | None = 15.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Load one window ``(x, positions, metadata)`` from *bucket* at *index*.

        When *normalize* is ``True``, applies REVE's per-session z-score
        normalization using ``b["stats"][session_idx]`` and clips to
        ``[-clip, clip]`` (matching the published ``eegdash-corpus-v0`` recipe).
        """
        grp = self._root[str(bucket)]
        x = np.asarray(grp["data"][index], dtype=np.float32)
        session_idx = int(grp["session"][index])
        if normalize:
            mean, sd = grp["stats"][session_idx]
            mean = np.asarray(mean, dtype=np.float32)
            sd = np.asarray(sd, dtype=np.float32)
            safe_sd = np.where(sd == 0, 1.0, sd)
            x = (x - mean) / safe_sd
            if clip is not None:
                x = np.clip(x, -clip, clip)
        positions = np.asarray(grp["positions"][:], dtype=np.float32)
        meta = {
            "bucket": str(bucket),
            "index": int(index),
            "session": session_idx,
            "dataset": grp.attrs.get("dataset"),
            "licence": grp.attrs.get("licence"),
            "source": grp.attrs.get("source"),
            "channels": list(grp.attrs.get("channels") or ()),
        }
        return x, positions, meta

    def iter_samples(
        self,
        *,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        normalize: bool = True,
        clip: float | None = 15.0,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        """Iterate ``(x, positions, metadata)`` across all matching buckets."""
        for row in self.buckets(licences=licences, datasets=datasets):
            bucket_id = str(row["bucket"])
            grp = self._root[bucket_id]
            n = int(grp["data"].shape[0])
            for idx in range(n):
                yield self.read_sample(bucket_id, idx, normalize=normalize, clip=clip)


__all__ = [
    "ZarrCorpusStore",
    "ZarrDownloadReport",
    "ZarrFileEntry",
    "ZarrFileList",
    "download_zarr_files",
    "fetch_zarr_file_list",
]
