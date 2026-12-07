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
import hashlib
import io
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator
from urllib.parse import urljoin, urlparse

import numpy as np
import requests

_ROOT_FILENAMES = frozenset(
    {
        "zarr.json",
        "LICENSES.csv",
        "LICENCES.csv",
        "README.md",
        "recipe.json",
        "SHA256SUMS",
    }
)


def _validate_relpath(relpath: str) -> str:
    cleaned = relpath.strip().lstrip("/")
    if not cleaned:
        raise ValueError("File-list entry has an empty path")
    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe relative path in Zarr file list: {relpath!r}")
    return pure.as_posix()


def _is_root_metadata(relpath: str, bucket: str | None) -> bool:
    if bucket is not None and str(bucket).strip() != "":
        return False
    name = PurePosixPath(relpath).name
    return name in _ROOT_FILENAMES or name.endswith("-SHA256SUMS")


def _join_remote_url(base_url: str | None, relpath: str) -> str | None:
    if not base_url:
        return None
    if base_url.startswith("s3://"):
        return f"{base_url.rstrip('/')}/{relpath.lstrip('/')}"
    base = base_url if base_url.endswith("/") else f"{base_url}/"
    return urljoin(base, relpath.lstrip("/"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ZarrFileEntry:
    """One file in a pre-converted Zarr v3 store file list."""

    path: str
    size: int
    sha256: str
    bucket: str | None = None
    dataset: str | None = None
    licence: str | None = None
    url: str | None = None

    @property
    def is_root(self) -> bool:
        """Whether this file belongs to store-level metadata rather than a bucket."""
        return _is_root_metadata(self.path, self.bucket)

    def resolved_url(self, base_url: str | None = None) -> str | None:
        """Return explicit ``url`` or join ``path`` against *base_url*."""
        return self.url or _join_remote_url(base_url, self.path)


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
        """Return a filtered file list while keeping root store metadata files.

        Parameters
        ----------
        licences : iterable of str, optional
            Explicit set of allowed SPDX licence identifiers.
        datasets : iterable of str, optional
            Restrict bucket files to these dataset identifiers.
        buckets : iterable of str or int, optional
            Restrict bucket files to these bucket identifiers.

        Returns
        -------
        ZarrFileList
            Filtered file list retaining store-level root metadata files.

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
        allowed_buckets = (
            frozenset(str(b).strip() for b in buckets) if buckets is not None else None
        )

        kept: list[ZarrFileEntry] = []
        for entry in self.files:
            if entry.is_root:
                kept.append(entry)
                continue
            if allowed_licences is not None:
                if entry.licence is None or entry.licence not in allowed_licences:
                    continue
            if allowed_datasets is not None:
                if entry.dataset is None or entry.dataset not in allowed_datasets:
                    continue
            if allowed_buckets is not None:
                if entry.bucket is None or entry.bucket not in allowed_buckets:
                    continue
            kept.append(entry)

        return ZarrFileList(
            corpus_id=self.corpus_id,
            files=tuple(kept),
            base_url=self.base_url,
        )


@dataclass
class ZarrDownloadReport:
    """Outcome summary of :func:`download_zarr_files`."""

    dest: Path
    total_files: int
    downloaded: int = 0
    skipped: int = 0
    bytes_downloaded: int = 0
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether all listed files downloaded or verified without errors."""
        return not self.failed


def fetch_zarr_file_list(
    corpus_id: str,
    *,
    licences: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    buckets: Iterable[str | int] | None = None,
    client: Any = None,
    session: requests.Session | None = None,
) -> ZarrFileList:
    """Load and optionally filter the corpus's hosted Zarr file list.

    The list is the CSV ``client.get_corpus_bundle(corpus_id)["external_artifacts"]
    ["zarr_manifest"]["href"]`` points to: the ``path,size,sha256`` columns
    :func:`eegdash.corpus.write_file_list` writes, plus ``bucket,dataset,licence``.
    """
    if client is None:
        from .http_api_client import get_client  # noqa: PLC0415

        client = get_client()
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
    href = str(art["href"])
    api_base = getattr(client, "api_url", "") or str(
        bundle.get("public_base_url") or ""
    )
    source_url = (
        href
        if href.startswith(("http://", "https://"))
        else urljoin(api_base.rstrip("/") + "/", href.lstrip("/"))
    )
    http = session or getattr(client, "_session", None) or requests.Session()
    resp = http.get(source_url, timeout=60)
    resp.raise_for_status()
    files = tuple(
        ZarrFileEntry(
            path=_validate_relpath(row["path"]),
            size=int(row["size"]),
            sha256=row["sha256"],
            bucket=row.get("bucket") or None,
            dataset=row.get("dataset") or None,
            licence=row.get("licence") or None,
            url=row.get("url") or None,
        )
        for row in csv.DictReader(io.StringIO(resp.text))
    )
    file_list = ZarrFileList(corpus_id, files, base_url=art.get("base_url"))
    if licences is not None or datasets is not None or buckets is not None:
        file_list = file_list.filter(
            licences=licences,
            datasets=datasets,
            buckets=buckets,
        )
    return file_list


def _is_already_valid(path: Path, entry: ZarrFileEntry, verify: str) -> bool:
    if not path.is_file():
        return False
    if entry.size is not None and path.stat().st_size != entry.size:
        return False
    if verify == "hash" and entry.sha256:
        return _sha256_file(path).lower() == entry.sha256.lower()
    return True


def _download_one(
    entry: ZarrFileEntry,
    dest: Path,
    base_url: str | None,
    *,
    verify: str,
    s3_client: Any,
    session: requests.Session,
) -> tuple[str, int, str | None]:
    target = dest / entry.path
    if _is_already_valid(target, entry, verify):
        return "skipped", 0, None

    url = entry.resolved_url(base_url)
    if not url:
        return "failed", 0, f"No download URL or file-list base_url for {entry.path}"

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    written = 0
    try:
        if url.startswith("s3://"):
            parsed = urlparse(url)
            bucket = parsed.netloc
            key = parsed.path.lstrip("/")
            body = s3_client.get_object(Bucket=bucket, Key=key)["Body"]
            with tmp.open("wb") as fh:
                for chunk in body.iter_chunks(chunk_size=1 << 20):
                    fh.write(chunk)
                    written += len(chunk)
        else:
            with session.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)

        if entry.size is not None and written != entry.size:
            raise OSError(
                f"Size mismatch for {entry.path}: got {written}, expected {entry.size}"
            )
        if verify == "hash" and entry.sha256:
            got = _sha256_file(tmp)
            if got.lower() != entry.sha256.lower():
                raise OSError(
                    f"SHA-256 mismatch for {entry.path}: got {got}, expected {entry.sha256}"
                )
        tmp.replace(target)
        return "downloaded", written, None
    except Exception as exc:  # noqa: BLE001
        return "failed", 0, str(exc)
    finally:
        tmp.unlink(missing_ok=True)


def _make_unsigned_s3_client() -> Any:
    import boto3  # noqa: PLC0415
    from botocore import UNSIGNED  # noqa: PLC0415
    from botocore.config import Config  # noqa: PLC0415

    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def _download_entry_task(
    entry: ZarrFileEntry,
    *,
    dest_path: Path,
    base_url: str | None,
    verify: str,
    s3_client: Any,
    session: requests.Session,
) -> tuple[ZarrFileEntry, str, int, str | None]:
    status, nbytes, err = _download_one(
        entry,
        dest_path,
        base_url,
        verify=verify,
        s3_client=s3_client,
        session=session,
    )
    return entry, status, nbytes, err


def download_zarr_files(
    file_list: ZarrFileList,
    dest: str | Path,
    *,
    n_jobs: int = 8,
    verify: str = "size",
    s3_client: Any = None,
    session: requests.Session | None = None,
) -> ZarrDownloadReport:
    """Download all files in *file_list* into *dest* over AWS S3 or HTTPS."""
    if verify not in ("size", "hash", "none"):
        raise ValueError(f"verify must be 'size', 'hash', or 'none'; got {verify!r}")

    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()

    needs_s3 = any(
        (e.resolved_url(file_list.base_url) or "").startswith("s3://")
        for e in file_list.files
    )
    if needs_s3 and s3_client is None:
        s3_client = _make_unsigned_s3_client()

    report = ZarrDownloadReport(dest=dest_path, total_files=len(file_list.files))

    workers = max(1, int(n_jobs))
    if workers == 1 or len(file_list.files) <= 1:
        results = [
            _download_entry_task(
                e,
                dest_path=dest_path,
                base_url=file_list.base_url,
                verify=verify,
                s3_client=s3_client,
                session=http,
            )
            for e in file_list.files
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _download_entry_task,
                    e,
                    dest_path=dest_path,
                    base_url=file_list.base_url,
                    verify=verify,
                    s3_client=s3_client,
                    session=http,
                )
                for e in file_list.files
            ]
            results = [fut.result() for fut in futures]

    for entry, status, nbytes, err in results:
        if status == "downloaded":
            report.downloaded += 1
            report.bytes_downloaded += nbytes
        elif status == "skipped":
            report.skipped += 1
        else:
            report.failed[entry.path] = err or "download failed"
    return report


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
