# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Server-hosted Zarr corpus manifests, licence tiers, and Zarr v3 store loading.

Provides the client-side entry point for serving pre-converted Zarr v3 corpora
(e.g. hosted on AWS S3 with file lists published via
``https://data.eegdash.org/api/eegdash/corpora/{corpus_id}/bundle``) while
keeping the released ``eegdash-corpus-v0.zarr`` on-disk schema unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator
from urllib.parse import urljoin, urlparse

import numpy as np
import requests

# Named licence tiers for corpus subsetting.
# ``None`` means no licence exclusion (full public corpus).
LICENCE_TIERS: dict[str, frozenset[str] | None] = {
    "commercial": frozenset({"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"}),
    "permissive": frozenset({"CC0-1.0", "CC-BY-4.0"}),
    "non-commercial": None,
    "all": None,
}

# Candidate keys looked up inside ``CorpusBundle["external_artifacts"]``.
_TIER_ARTIFACT_KEYS: dict[str | None, tuple[str, ...]] = {
    "commercial": (
        "zarr_manifest_commercial",
        "zarr_files_commercial",
        "zarr_manifest",
        "zarr_files",
    ),
    "permissive": (
        "zarr_manifest_permissive",
        "zarr_manifest_commercial",
        "zarr_manifest",
        "zarr_files",
    ),
    "non-commercial": (
        "zarr_manifest_non_commercial",
        "zarr_files_non_commercial",
        "zarr_manifest",
        "zarr_files",
    ),
    "all": ("zarr_manifest", "zarr_files"),
    None: ("zarr_manifest", "zarr_files"),
}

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


def resolve_licences(
    *,
    licence_tier: str | None = None,
    licences: Iterable[str] | None = None,
) -> frozenset[str] | None:
    """Resolve *licence_tier* or an explicit *licences* set into allowed SPDX ids.

    Returns ``None`` when no licence restriction applies.
    """
    if licence_tier is not None and licences is not None:
        raise ValueError("Pass either licence_tier or licences, not both")
    if licence_tier is not None:
        key = licence_tier.strip().lower()
        if key not in LICENCE_TIERS:
            known = ", ".join(sorted(LICENCE_TIERS))
            raise ValueError(
                f"Unknown licence_tier {licence_tier!r}; choose from: {known}"
            )
        return LICENCE_TIERS[key]
    if licences is not None:
        resolved = frozenset(str(x).strip() for x in licences if str(x).strip())
        if not resolved:
            raise ValueError("licences must contain at least one SPDX identifier")
        return resolved
    return None


def _validate_relpath(relpath: str) -> str:
    cleaned = relpath.strip().lstrip("/")
    if not cleaned:
        raise ValueError("Manifest file entry has an empty path")
    pure = PurePosixPath(cleaned)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe relative path in Zarr manifest: {relpath!r}")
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
    """One file in a pre-converted Zarr v3 store manifest."""

    path: str
    size: int | None = None
    sha256: str | None = None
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
class ZarrManifest:
    """Server-hosted or local file list describing a pre-converted Zarr v3 store."""

    corpus_id: str
    files: tuple[ZarrFileEntry, ...]
    store_name: str = ""
    base_url: str | None = None
    tier: str | None = None
    source_url: str | None = None

    @property
    def total_bytes(self) -> int:
        """Total declared byte size across all files in the manifest."""
        return sum(f.size or 0 for f in self.files)

    @property
    def buckets(self) -> list[str]:
        """Sorted list of bucket identifiers present in the manifest."""
        seen = {f.bucket for f in self.files if f.bucket is not None}
        return sorted(seen, key=lambda b: (0, int(b)) if b.isdigit() else (1, b))

    @property
    def datasets(self) -> list[str]:
        """Sorted list of unique dataset identifiers present in the manifest."""
        return sorted({f.dataset for f in self.files if f.dataset})

    @property
    def licence_counts(self) -> dict[str, int]:
        """Number of unique datasets per SPDX licence in the manifest."""
        by_ds = {f.dataset: f.licence for f in self.files if f.dataset and f.licence}
        return dict(sorted(Counter(by_ds.values()).items()))

    def filter(
        self,
        *,
        licence_tier: str | None = None,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        buckets: Iterable[str | int] | None = None,
    ) -> ZarrManifest:
        """Return a filtered manifest while keeping root store metadata files.

        Parameters
        ----------
        licence_tier : str, optional
            Named licence tier (``"commercial"``, ``"permissive"``,
            ``"non-commercial"``, or ``"all"``). Mutually exclusive with
            *licences*.
        licences : iterable of str, optional
            Explicit set of allowed SPDX licence identifiers.
        datasets : iterable of str, optional
            Restrict bucket files to these dataset identifiers.
        buckets : iterable of str or int, optional
            Restrict bucket files to these bucket identifiers.

        Returns
        -------
        ZarrManifest
            Filtered manifest retaining store-level root metadata files.

        """
        allowed_licences = resolve_licences(
            licence_tier=licence_tier, licences=licences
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

        return ZarrManifest(
            corpus_id=self.corpus_id,
            files=tuple(kept),
            store_name=self.store_name,
            base_url=self.base_url,
            tier=licence_tier or self.tier,
            source_url=self.source_url,
        )


@dataclass
class ZarrDownloadReport:
    """Outcome summary of :func:`download_zarr_manifest`."""

    dest: Path
    total_files: int
    downloaded: int = 0
    skipped: int = 0
    bytes_downloaded: int = 0
    failed: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether all manifest files downloaded or verified without errors."""
        return not self.failed


def parse_zarr_manifest(
    payload: str | bytes | dict[str, Any],
    *,
    corpus_id: str,
    source_url: str | None = None,
    base_url: str | None = None,
    tier: str | None = None,
) -> ZarrManifest:
    """Parse a JSON, CSV/TSV, or SHA256SUMS Zarr file list into :class:`ZarrManifest`."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")

    if isinstance(payload, dict):
        data = payload
    else:
        text = payload.strip()
        if text.startswith("{"):
            data = json.loads(text)
        elif "," in text.splitlines()[0] and "path" in text.splitlines()[0].lower():
            return _parse_delimited_manifest(
                text,
                delimiter=",",
                corpus_id=corpus_id,
                source_url=source_url,
                base_url=base_url,
                tier=tier,
            )
        elif "\t" in text.splitlines()[0] and "path" in text.splitlines()[0].lower():
            return _parse_delimited_manifest(
                text,
                delimiter="\t",
                corpus_id=corpus_id,
                source_url=source_url,
                base_url=base_url,
                tier=tier,
            )
        else:
            return _parse_sha256sums_manifest(
                text,
                corpus_id=corpus_id,
                source_url=source_url,
                base_url=base_url,
                tier=tier,
            )

    raw_files = data.get("files") or []
    entries = tuple(
        ZarrFileEntry(
            path=_validate_relpath(str(row["path"])),
            size=int(row["size"]) if row.get("size") not in (None, "") else None,
            sha256=str(row["sha256"]).strip() if row.get("sha256") else None,
            bucket=str(row["bucket"]).strip()
            if row.get("bucket") not in (None, "")
            else None,
            dataset=str(row["dataset"]).strip() if row.get("dataset") else None,
            licence=str(row.get("licence") or row.get("license") or "").strip() or None,
            url=str(row["url"]).strip() if row.get("url") else None,
        )
        for row in raw_files
    )
    return ZarrManifest(
        corpus_id=str(data.get("corpus_id") or corpus_id),
        files=entries,
        store_name=str(data.get("store_name") or f"{corpus_id}.zarr"),
        base_url=data.get("base_url") or base_url,
        tier=data.get("tier") or tier,
        source_url=source_url,
    )


def _parse_delimited_manifest(
    text: str,
    *,
    delimiter: str,
    corpus_id: str,
    source_url: str | None,
    base_url: str | None,
    tier: str | None,
) -> ZarrManifest:
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    entries: list[ZarrFileEntry] = []
    for row in reader:
        path = row.get("path") or ""
        if not path.strip():
            continue
        entries.append(
            ZarrFileEntry(
                path=_validate_relpath(path),
                size=int(row["size"]) if row.get("size") not in (None, "") else None,
                sha256=(row.get("sha256") or "").strip() or None,
                bucket=(row.get("bucket") or "").strip() or None,
                dataset=(row.get("dataset") or "").strip() or None,
                licence=(row.get("licence") or row.get("license") or "").strip()
                or None,
                url=(row.get("url") or "").strip() or None,
            )
        )
    return ZarrManifest(
        corpus_id=corpus_id,
        files=tuple(entries),
        store_name=f"{corpus_id}.zarr",
        base_url=base_url,
        tier=tier,
        source_url=source_url,
    )


def _parse_sha256sums_manifest(
    text: str,
    *,
    corpus_id: str,
    source_url: str | None,
    base_url: str | None,
    tier: str | None,
) -> ZarrManifest:
    entries: list[ZarrFileEntry] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, rel = parts[0].strip(), parts[1].strip().lstrip("*")
        entries.append(ZarrFileEntry(path=_validate_relpath(rel), sha256=digest))
    return ZarrManifest(
        corpus_id=corpus_id,
        files=tuple(entries),
        store_name=f"{corpus_id}.zarr",
        base_url=base_url,
        tier=tier,
        source_url=source_url,
    )


def resolve_zarr_manifest_artifact(
    bundle: dict[str, Any],
    *,
    licence_tier: str | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Locate the Zarr file-list artifact pointer inside a ``CorpusBundle`` lockfile."""
    tier_key = licence_tier.strip().lower() if licence_tier else None
    if tier_key is not None and tier_key not in LICENCE_TIERS:
        known = ", ".join(sorted(LICENCE_TIERS))
        raise ValueError(f"Unknown licence_tier {licence_tier!r}; choose from: {known}")
    ext = bundle.get("external_artifacts") or {}
    for key in _TIER_ARTIFACT_KEYS.get(tier_key, ("zarr_manifest", "zarr_files")):
        art = ext.get(key)
        if isinstance(art, dict) and art.get("href"):
            return key, art
    return None


def fetch_zarr_manifest(
    corpus_id: str,
    *,
    licence_tier: str | None = None,
    licences: Iterable[str] | None = None,
    datasets: Iterable[str] | None = None,
    buckets: Iterable[str | int] | None = None,
    manifest_url: str | Path | None = None,
    client: Any = None,
    session: requests.Session | None = None,
) -> ZarrManifest:
    """Load and optionally filter a Zarr store file-list manifest.

    When *manifest_url* is omitted, resolves the file list from
    ``client.get_corpus_bundle(corpus_id)["external_artifacts"]``.
    """
    resolve_licences(licence_tier=licence_tier, licences=licences)
    base_url: str | None = None
    source_url: str | None = None
    pre_filtered_by_server = False

    if manifest_url is not None:
        maybe_path = Path(manifest_url)
        if isinstance(manifest_url, Path) or (
            not str(manifest_url).startswith(("http://", "https://"))
            and maybe_path.is_file()
        ):
            payload = maybe_path.read_text(encoding="utf-8")
            source_url = str(maybe_path)
        else:
            source_url = str(manifest_url)
            http = session or requests.Session()
            resp = http.get(source_url, timeout=60)
            resp.raise_for_status()
            payload = resp.text
    else:
        if client is None:
            from .http_api_client import get_client  # noqa: PLC0415

            client = get_client()
        bundle = client.get_corpus_bundle(corpus_id)
        if not bundle:
            raise LookupError(
                f"Corpus bundle {corpus_id!r} was not found on the EEGDash server."
            )
        found = resolve_zarr_manifest_artifact(bundle, licence_tier=licence_tier)
        if found is None:
            raise LookupError(
                f"Corpus {corpus_id!r} does not publish a hosted Zarr file list in "
                "bundle['external_artifacts'] yet (expected key 'zarr_manifest', "
                "'zarr_manifest_commercial', or 'zarr_manifest_non_commercial')."
            )
        art_key, art = found
        pre_filtered_by_server = bool(
            licence_tier and art_key.endswith(licence_tier.replace("-", "_"))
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
        base_url = art.get("base_url")
        http = session or getattr(client, "_session", None) or requests.Session()
        resp = http.get(source_url, timeout=60)
        resp.raise_for_status()
        payload = resp.text

    manifest = parse_zarr_manifest(
        payload,
        corpus_id=corpus_id,
        source_url=source_url,
        base_url=base_url,
        tier=licence_tier,
    )
    if (
        (licence_tier is not None and not pre_filtered_by_server)
        or licences is not None
        or datasets is not None
        or buckets is not None
    ):
        manifest = manifest.filter(
            licence_tier=None if pre_filtered_by_server else licence_tier,
            licences=licences,
            datasets=datasets,
            buckets=buckets,
        )
    return manifest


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
        return "failed", 0, f"No download URL or manifest base_url for {entry.path}"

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


def download_zarr_manifest(
    manifest: ZarrManifest,
    dest: str | Path,
    *,
    n_jobs: int = 8,
    verify: str = "size",
    s3_client: Any = None,
    session: requests.Session | None = None,
) -> ZarrDownloadReport:
    """Download all files in *manifest* into *dest* over AWS S3 or HTTPS."""
    if verify not in ("size", "hash", "none"):
        raise ValueError(f"verify must be 'size', 'hash', or 'none'; got {verify!r}")

    dest_path = Path(dest)
    dest_path.mkdir(parents=True, exist_ok=True)
    http = session or requests.Session()

    needs_s3 = any(
        (e.resolved_url(manifest.base_url) or "").startswith("s3://")
        for e in manifest.files
    )
    if needs_s3 and s3_client is None:
        s3_client = _make_unsigned_s3_client()

    report = ZarrDownloadReport(dest=dest_path, total_files=len(manifest.files))

    workers = max(1, int(n_jobs))
    if workers == 1 or len(manifest.files) <= 1:
        results = [
            _download_entry_task(
                e,
                dest_path=dest_path,
                base_url=manifest.base_url,
                verify=verify,
                s3_client=s3_client,
                session=http,
            )
            for e in manifest.files
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _download_entry_task,
                    e,
                    dest_path=dest_path,
                    base_url=manifest.base_url,
                    verify=verify,
                    s3_client=s3_client,
                    session=http,
                )
                for e in manifest.files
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
        licence_tier: str | None = None,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return bucket metadata rows filtered by licence tier, SPDX set, or datasets.

        Parameters
        ----------
        licence_tier : str, optional
            Named licence tier (``"commercial"``, ``"permissive"``,
            ``"non-commercial"``, or ``"all"``).
        licences : iterable of str, optional
            Explicit set of allowed SPDX licence identifiers.
        datasets : iterable of str, optional
            Restrict buckets to these dataset identifiers.

        Returns
        -------
        list of dict
            Matching bucket metadata dictionaries with resolved ``"licence"``.

        """
        allowed_licences = resolve_licences(
            licence_tier=licence_tier, licences=licences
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
        licence_tier: str | None = None,
        licences: Iterable[str] | None = None,
        datasets: Iterable[str] | None = None,
        normalize: bool = True,
        clip: float | None = 15.0,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, dict[str, Any]]]:
        """Iterate ``(x, positions, metadata)`` across all matching buckets."""
        for row in self.buckets(
            licence_tier=licence_tier, licences=licences, datasets=datasets
        ):
            bucket_id = str(row["bucket"])
            grp = self._root[bucket_id]
            n = int(grp["data"].shape[0])
            for idx in range(n):
                yield self.read_sample(bucket_id, idx, normalize=normalize, clip=clip)


__all__ = [
    "LICENCE_TIERS",
    "ZarrCorpusStore",
    "ZarrDownloadReport",
    "ZarrFileEntry",
    "ZarrManifest",
    "download_zarr_manifest",
    "fetch_zarr_manifest",
    "parse_zarr_manifest",
    "resolve_licences",
    "resolve_zarr_manifest_artifact",
]
