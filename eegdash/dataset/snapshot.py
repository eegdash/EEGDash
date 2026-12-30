"""Single data-access seam for the docs build.

One server ``chart-data`` call (rows + montages + metadata, all shaped
server-side) with disk-cache and package-CSV fallbacks, self-reporting
provenance via :attr:`DatasetSnapshot.source`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterable, Literal, Mapping, Sequence

import pandas as pd

from ..downloader import annex_key_info
from ..io.brainvision import companion_names as _bv_companion_names
from ..paths import get_default_cache_dir

logger = logging.getLogger(__name__)

# Provenance tag; CI gates on ``source == "live"`` before publishing.
Source = Literal["live", "cached", "package-csv"]

# Package-shipped registry CSV — the final fallback. A constant so tests
# can monkeypatch the path.
PACKAGE_CSV_PATH: Path = Path(__file__).resolve().parent / "dataset_summary.csv"

# Process-wide cache of built snapshots, keyed by (api_base, database, limit).
_INSTANCE_CACHE: dict[tuple[str, str, int], "DatasetSnapshot"] = {}
_INSTANCE_CACHE_LOCK = Lock()


class DatasetSnapshot:
    """A frozen view of the dataset catalog for one docs build.

    Build with :meth:`build`, read via the accessors; provenance on
    :attr:`source` / :attr:`fetched_at` / :attr:`api_errors`.
    """

    __slots__ = ("_rows", "_aggregations", "_montages", "_metadata", "__dict__")

    # Class-level sentinels so ``hasattr(cls, name)`` holds; instances shadow.
    source: Source = "package-csv"
    fetched_at: datetime | None = None
    api_errors: list[str] = []  # noqa: RUF012
    manifest: dict[str, Any] = {}  # noqa: RUF012

    def __init__(
        self,
        *,
        rows: pd.DataFrame,
        aggregations: dict[str, Any],
        montages: Mapping[str, Mapping[str, Any]],
        source: Source,
        fetched_at: datetime,
        api_errors: list[str] | None = None,
        manifest: dict[str, Any] | None = None,
        metadata: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_aggregations", aggregations)
        object.__setattr__(self, "_montages", montages)
        object.__setattr__(self, "_metadata", dict(metadata or {}))
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "fetched_at", fetched_at)
        object.__setattr__(self, "api_errors", list(api_errors or []))
        object.__setattr__(self, "manifest", dict(manifest or {}))

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: D401
        raise AttributeError(f"DatasetSnapshot is immutable; cannot assign to {name!r}")

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"DatasetSnapshot(source={self.source!r}, "
            f"dataset_count={self.dataset_count}, "
            f"api_errors={len(self.api_errors)})"
        )

    # ----- accessors -----------------------------------------------------

    def rows(self) -> pd.DataFrame:
        """Per-dataset records as a DataFrame (a copy, so callers can't leak state)."""
        return self._rows.copy()

    def aggregations(self) -> dict[str, Any]:
        """Server-side totals; empty on a fallback (cached / package-csv) build."""
        return dict(self._aggregations)

    def montage(self, dataset_id: str) -> Mapping[str, Any] | None:
        """Top montage dict for one dataset (case-insensitive), or ``None``."""
        if not dataset_id:
            return None
        result = self._montages.get(dataset_id) or self._montages.get(
            dataset_id.lower()
        )
        return dict(result) if result is not None else None

    def metadata(self, dataset_id: str) -> Mapping[str, Any] | None:
        """Server metadata dict for one dataset (case-insensitive), or ``None``.

        Live builds only; cached / package-csv builds carry none.
        """
        if not dataset_id:
            return None
        hit = self._metadata.get(dataset_id) or self._metadata.get(dataset_id.lower())
        return dict(hit) if hit is not None else None

    @property
    def dataset_count(self) -> int:
        return int(len(self._rows))

    @property
    def schema_version(self) -> str | None:
        """Server ``schema_version`` from the manifest, or ``None``."""
        value = self.manifest.get("schema_version")
        return value if isinstance(value, str) else None

    # ----- builder -------------------------------------------------------

    @classmethod
    def build(
        cls,
        api_base: str = "https://data.eegdash.org/api",
        database: str = "eegdash",
        *,
        limit: int | None = None,
        force_refresh: bool = False,
    ) -> "DatasetSnapshot":
        """Fetch / cache / fallback in one call, memoised per process.

        Order: live ``chart-data`` → disk cache → package CSV (each failure
        recorded on :attr:`api_errors`). ``limit`` defaults to
        ``EEGDASH_DOC_LIMIT``, else none: the server sends its whole catalog.
        ``force_refresh`` skips both caches.
        """
        env_limit = os.environ.get("EEGDASH_DOC_LIMIT")
        if limit is None and env_limit:
            limit = int(env_limit)
        resolved_limit = limit
        cache_key = (api_base.rstrip("/"), database, resolved_limit)

        if not force_refresh:
            with _INSTANCE_CACHE_LOCK:
                cached = _INSTANCE_CACHE.get(cache_key)
            if cached is not None:
                return cached

        snapshot = _build_uncached(
            api_base=cache_key[0],
            database=database,
            limit=resolved_limit,
            force_refresh=force_refresh,
        )

        with _INSTANCE_CACHE_LOCK:
            # Prefer a live result over a racing fallback; else keep the
            # first winner so callers see one consistent instance.
            existing = _INSTANCE_CACHE.get(cache_key)
            if existing is None or (
                snapshot.source == "live" and existing.source != "live"
            ):
                _INSTANCE_CACHE[cache_key] = snapshot
            else:
                snapshot = existing

        logger.info(  # format is grepped by CI — do not change
            "DatasetSnapshot source=%s dataset_count=%d fetched_at=%s",
            snapshot.source,
            snapshot.dataset_count,
            snapshot.fetched_at.isoformat(),
        )
        return snapshot


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _build_uncached(
    *, api_base: str, database: str, limit: int | None, force_refresh: bool
) -> "DatasetSnapshot":
    """The fetch/fallback chain: live chart-data → disk cache → package CSV."""
    errors: list[str] = []
    cache_dir = get_default_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"snapshot_{database or 'default'}.json"

    # 1. Live: one chart-data call carries server-shaped rows + montages +
    # metadata. Each is lifted off the response verbatim (no client mapping).
    url = (
        f"{api_base}/{database}/datasets/chart-data"
        f"?{f'limit={limit}&' if limit else ''}include=montages,metadata,rows"
    )
    datasets: list[dict[str, Any]] | None = None
    aggregations: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("success"):
            datasets = data.get("datasets") or []
            aggregations = data.get("aggregations") or {}
        else:
            errors.append(f"chart-data returned success=False at {url}")
    except Exception as exc:  # noqa: BLE001 — network/JSON raise broadly
        errors.append(f"chart-data error at {url}: {exc}")

    if datasets:
        rows = pd.DataFrame(
            [d["row"] for d in datasets if isinstance(d.get("row"), dict)]
        )
        if not rows.empty:
            montages = {
                str(d.get("dataset_id") or "").strip().lower(): d["montage"]
                for d in datasets
                if isinstance(d.get("montage"), dict) and d["montage"]
            }
            # Per-dataset metadata: the server's ``metadata`` sub-object
            # (clean: bare ORCID, ISO created_at) plus ``license`` from the
            # dataset row, keyed by lowercased id for case-insensitive lookup.
            metadata = {
                str(d.get("dataset_id") or "").strip().lower(): {
                    **d["metadata"],
                    "license": d.get("license") or None,
                }
                for d in datasets
                if isinstance(d.get("metadata"), dict) and d["metadata"]
            }
            now = datetime.now(timezone.utc)
            # Server provenance from /build-manifest, best-effort; on any
            # failure we keep the local projection below.
            manifest: dict[str, Any] = {
                "source": "live",
                "dataset_count": len(rows),
                "fetched_at": now.isoformat(),
            }
            manifest_url = f"{api_base}/{database}/build-manifest"
            try:
                with urllib.request.urlopen(manifest_url, timeout=5.0) as response:
                    manifest = json.loads(response.read().decode("utf-8"))
                # A server/rows dataset_count skew is a benign ingestion-window
                # warning for the CI gate, not a failure.
                count = manifest.get("dataset_count")
                if isinstance(count, int) and count != len(rows):
                    errors.append(
                        f"build-manifest dataset_count={count} "
                        f"but snapshot.rows()={len(rows)}"
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"build-manifest error at {manifest_url}: {exc}")
            try:  # best-effort disk cache write
                cache_path.write_text(rows.to_json(orient="records"), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                logger.debug("snapshot disk cache write failed: %s", exc)
            return DatasetSnapshot(
                rows=rows,
                aggregations=aggregations,
                montages=montages,
                source="live",
                fetched_at=now,
                api_errors=list(errors),
                manifest=dict(manifest),
                metadata=metadata,
            )
        errors.append("chart-data returned 0 datasets")

    # 2. Disk cache (rows only; montage/metadata are not persisted, so those
    # accessors return None on a cached build). Skipped on force_refresh.
    if not force_refresh and cache_path.exists() and cache_path.stat().st_size > 0:
        try:
            cached_rows = pd.read_json(cache_path, orient="records")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"disk cache read failed at {cache_path}: {exc}")
            cached_rows = pd.DataFrame()
        if not cached_rows.empty:
            at = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc)
            return DatasetSnapshot(
                rows=cached_rows,
                aggregations={},
                montages={},
                source="cached",
                fetched_at=at,
                api_errors=list(errors),
                manifest={
                    "source": "cached",
                    "dataset_count": len(cached_rows),
                    "fetched_at": at.isoformat(),
                },
            )

    # 3. Package CSV — the floor. Always returns a snapshot; CI inspects
    # ``api_errors`` and refuses to publish on a non-live source.
    try:  # read_csv raises FileNotFoundError when the CSV is absent
        csv_rows = pd.read_csv(PACKAGE_CSV_PATH, comment="#", skip_blank_lines=True)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"package CSV unavailable at {PACKAGE_CSV_PATH}: {exc}")
        csv_rows = pd.DataFrame()
    at = (
        datetime.fromtimestamp(PACKAGE_CSV_PATH.stat().st_mtime, tz=timezone.utc)
        if PACKAGE_CSV_PATH.exists()
        else datetime.now(timezone.utc)
    )
    return DatasetSnapshot(
        rows=csv_rows,
        aggregations={},
        montages={},
        source="package-csv",
        fetched_at=at,
        api_errors=list(errors),
        manifest={
            "source": "package-csv",
            "dataset_count": len(csv_rows),
            "fetched_at": at.isoformat(),
        },
    )


# ---------------------------------------------------------------------------
# Offline restore verification & catalog parity (Issue #587)
# ---------------------------------------------------------------------------

VerificationStatus = Literal[
    "archive_verified",
    "local_recorded",
    "optional_absent",
    "missing_required",
    "hash_mismatch",
]

RESTORE_MANIFEST_VERSION = 1
DEFAULT_RESTORE_MANIFEST = Path(".eegdash", "restore_manifest.json")

_VERIFICATION_STATUSES: tuple[VerificationStatus, ...] = (
    "archive_verified",
    "local_recorded",
    "optional_absent",
    "missing_required",
    "hash_mismatch",
)
_ROOT_METADATA_FILES = (
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "README.md",
    "README",
)
_BIDS_ENTITY_RE = re.compile(r"(?:^|_)([a-zA-Z0-9]+)-([a-zA-Z0-9]+)")
_INHERITABLE_SIDECARS: tuple[tuple[str, str], ...] = (
    ("channels", ".tsv"),
    ("channels", ".json"),
    ("events", ".tsv"),
    ("events", ".json"),
    ("electrodes", ".tsv"),
    ("coordsystem", ".json"),
    ("scans", ".tsv"),
    ("scans", ".json"),
)
_OPTIONAL_PROBE_SIDECARS: tuple[tuple[str, str], ...] = (
    ("channels", ".tsv"),
    ("events", ".tsv"),
    ("electrodes", ".tsv"),
    ("coordsystem", ".json"),
)
_RECORD_SUMMARY_FIELDS = (
    "data_name",
    "bidspath",
    "bids_relpath",
    "dataset",
    "subject",
    "session",
    "task",
    "run",
    "extension",
)


def _hash_file(path: Path, algorithm: str = "sha256") -> str:
    """Return the hex digest of *path* using *algorithm*."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, algorithm).hexdigest()


def _normalize_hex_digest(value: Any) -> str | None:
    """Convert raw digest bytes or a hex string to lowercase hex, else ``None``."""
    if isinstance(value, (bytes, bytearray)):
        return value.hex().lower()
    if isinstance(value, str):
        text = value.strip().lower()
        return text or None
    return None


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON to *path* via a unique sibling temp file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _validate_relpath(dataset_root: Path, relpath: str) -> tuple[str, Path]:
    """Validate that *relpath* stays inside *dataset_root* and return normalized POSIX path."""
    if not isinstance(relpath, str) or not relpath.strip():
        raise ValueError(
            f"Manifest path must be a non-empty relative path: {relpath!r}"
        )
    rel = Path(relpath)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError(f"Manifest path escapes dataset root: {relpath!r}")
    resolved_root = dataset_root.resolve()
    full = (dataset_root / rel).resolve()
    if full == resolved_root or not full.is_relative_to(resolved_root):
        raise ValueError(f"Manifest path escapes dataset root: {relpath!r}")
    return rel.as_posix(), dataset_root / rel


def _parse_bids_entities(filename: str) -> dict[str, str]:
    """Parse ``key-value`` BIDS entities from a filename."""
    stem = Path(filename).stem
    return dict(_BIDS_ENTITY_RE.findall(stem))


def _bids_suffix_and_ext(filename: str) -> tuple[str, str]:
    """Return ``(suffix, lower_ext)`` for a BIDS filename."""
    path = Path(filename)
    stem = path.stem
    suffix = stem.rsplit("_", 1)[-1] if "_" in stem else stem
    return suffix, path.suffix.lower()


def _sidecar_applies(
    sidecar_name: str,
    recording_entities: Mapping[str, str],
    recording_suffix: str,
) -> tuple[str, str] | None:
    """Return ``(suffix, ext)`` if *sidecar_name* applies to the recording under BIDS inheritance."""
    suffix, ext = _bids_suffix_and_ext(sidecar_name)
    valid = (suffix == recording_suffix and ext == ".json") or (
        suffix,
        ext,
    ) in _INHERITABLE_SIDECARS
    if not valid:
        return None
    sidecar_entities = _parse_bids_entities(sidecar_name)
    for key, val in sidecar_entities.items():
        if key in ("space", "desc"):
            continue
        if recording_entities.get(key) != val:
            return None
    return suffix, ext


def _brainvision_companions(vhdr_path: Path) -> list[tuple[Path, bool]]:
    """Return ``(path, required)`` companions for a BrainVision ``.vhdr`` file.

    Delegates candidate extraction to :func:`eegdash.io.brainvision.companion_names`,
    selecting the first candidate that exists on disk and falling back to the
    BIDS stem name when none exists (avoiding stale pre-BIDS header pointers).
    """
    out: list[tuple[Path, bool]] = []
    data_candidates, marker_candidates = _bv_companion_names(vhdr_path)
    for raw_candidates, ext, always_required in (
        (data_candidates, ".eeg", True),
        (marker_candidates, ".vmrk", False),
    ):
        candidates = [
            name
            for name in raw_candidates
            if name not in ("", ".", "..") and Path(name).name == name
        ]
        chosen = next(
            (
                vhdr_path.parent / name
                for name in candidates
                if (vhdr_path.parent / name).is_file()
            ),
            vhdr_path.with_suffix(ext),
        )
        out.append((chosen, always_required or chosen.is_file()))
    return out


def _extract_record_ids(records: Any, id_field: str) -> list[str]:
    """Extract string recording identifiers from a DataFrame or iterable of records."""
    if isinstance(records, pd.DataFrame):
        if id_field not in records.columns:
            raise KeyError(f"Column {id_field!r} not found in DataFrame")
        return [str(v) for v in records[id_field].dropna().tolist()]
    out: list[str] = []
    for item in records:
        if isinstance(item, Mapping):
            val = item.get(id_field)
            if val is not None:
                out.append(str(val))
        else:
            out.append(str(item))
    return out


def _id_set_sha256(ids: Iterable[str]) -> str:
    """Compute canonical SHA-256 over the sorted distinct recording IDs."""
    payload = "\n".join(sorted(set(ids))).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class CatalogParityReport:
    """Comparison of distinct recording ID sets across two catalog views.

    Used both to verify static Parquet vs paginated REST parity (including
    queries spanning >1,000 records) and to verify that an offline restore
    discovers the exact recording ID set captured in a manifest.
    """

    query: dict[str, Any]
    id_field: str
    parquet_count: int
    rest_count: int
    parquet_distinct: int
    rest_distinct: int
    only_in_parquet: tuple[str, ...]
    only_in_rest: tuple[str, ...]
    parquet_id_sha256: str
    rest_id_sha256: str
    catalog_revision: str | None = None
    parquet_sha256: str | None = None
    lock_sha256: str | None = None
    excluded_ids: tuple[str, ...] = ()

    @property
    def exact_match(self) -> bool:
        """True when both views yield the identical distinct recording ID set."""
        return (
            not self.only_in_parquet
            and not self.only_in_rest
            and self.parquet_id_sha256 == self.rest_id_sha256
        )

    @property
    def checksum_match(self) -> bool | None:
        """Whether the Parquet artifact SHA-256 matches ``lock.json``, or ``None`` if omitted."""
        if self.parquet_sha256 is None or self.lock_sha256 is None:
            return None
        return self.parquet_sha256.lower() == self.lock_sha256.lower()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the parity report."""
        return {
            "query": dict(self.query),
            "id_field": self.id_field,
            "catalog_revision": self.catalog_revision,
            "parquet_count": self.parquet_count,
            "rest_count": self.rest_count,
            "parquet_distinct": self.parquet_distinct,
            "rest_distinct": self.rest_distinct,
            "only_in_parquet": list(self.only_in_parquet),
            "only_in_rest": list(self.only_in_rest),
            "parquet_id_sha256": self.parquet_id_sha256,
            "rest_id_sha256": self.rest_id_sha256,
            "parquet_sha256": self.parquet_sha256,
            "lock_sha256": self.lock_sha256,
            "checksum_match": self.checksum_match,
            "excluded_ids": list(self.excluded_ids),
            "exact_match": self.exact_match,
        }


def compare_catalog_parity(
    parquet_records: Any,
    rest_records: Any,
    *,
    id_field: str = "data_name",
    query: Mapping[str, Any] | None = None,
    catalog_revision: str | None = None,
    parquet_sha256: str | None = None,
    lock_sha256: str | None = None,
    exclude_ids: Iterable[str] = (),
) -> CatalogParityReport:
    """Compare distinct recording IDs between a Parquet catalog view and paginated REST records.

    Parameters
    ----------
    parquet_records : pandas.DataFrame or iterable of Mapping or str
        Records from the static Parquet catalog (or frozen restore manifest).
    rest_records : pandas.DataFrame or iterable of Mapping or str
        Records from the paginated REST API (or reopened offline dataset).
    id_field : str, default "data_name"
        Field identifying each distinct recording (e.g. ``"data_name"`` or ``"bidspath"``).
    query : Mapping, optional
        Query dictionary recorded for provenance.
    catalog_revision : str, optional
        Catalog snapshot / lock revision identifier.
    parquet_sha256 : str, optional
        SHA-256 of the downloaded Parquet artifact.
    lock_sha256 : str, optional
        Expected SHA-256 published in ``lock.json``.
    exclude_ids : iterable of str, optional
        Explicitly excluded recording IDs dropped from both sets before comparison.

    Returns
    -------
    CatalogParityReport
        Structured parity report with counts, ID-set hashes, and set differences.

    """
    excluded = frozenset(str(x) for x in exclude_ids)
    pq_raw = _extract_record_ids(parquet_records, id_field)
    rest_raw = _extract_record_ids(rest_records, id_field)
    pq_filtered = [x for x in pq_raw if x not in excluded]
    rest_filtered = [x for x in rest_raw if x not in excluded]
    pq_set = set(pq_filtered)
    rest_set = set(rest_filtered)
    return CatalogParityReport(
        query=dict(query or {}),
        id_field=id_field,
        parquet_count=len(pq_filtered),
        rest_count=len(rest_filtered),
        parquet_distinct=len(pq_set),
        rest_distinct=len(rest_set),
        only_in_parquet=tuple(sorted(pq_set - rest_set)),
        only_in_rest=tuple(sorted(rest_set - pq_set)),
        parquet_id_sha256=_id_set_sha256(pq_set),
        rest_id_sha256=_id_set_sha256(rest_set),
        catalog_revision=catalog_revision,
        parquet_sha256=parquet_sha256,
        lock_sha256=lock_sha256,
        excluded_ids=tuple(sorted(excluded)),
    )


@dataclass(frozen=True)
class FileVerificationResult:
    """Verification outcome for a single file entry in an offline restore manifest."""

    path: str
    kind: str
    status: VerificationStatus
    required: bool
    expected_size: int | None
    actual_size: int | None
    expected_digest: str | None
    actual_digest: str | None
    digest_source: Literal["archive", "local", "none"]
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this result."""
        return {
            "path": self.path,
            "kind": self.kind,
            "status": self.status,
            "required": self.required,
            "expected_size": self.expected_size,
            "actual_size": self.actual_size,
            "expected_digest": self.expected_digest,
            "actual_digest": self.actual_digest,
            "digest_source": self.digest_source,
            "detail": self.detail,
        }


@dataclass
class RestoreVerificationReport:
    """Summary of offline manifest verification across all tracked files."""

    dataset: str
    level: Literal["size", "hash"]
    results: list[FileVerificationResult]
    counts: dict[str, int]

    @property
    def ok(self) -> bool:
        """True when zero required files are missing and zero files are corrupted."""
        verified = self.counts["archive_verified"] + self.counts["local_recorded"]
        return (
            verified > 0
            and self.counts["missing_required"] == 0
            and self.counts["hash_mismatch"] == 0
        )

    @property
    def archive_verified(self) -> list[FileVerificationResult]:
        """Entries verified against an authoritative upstream archive digest."""
        return [r for r in self.results if r.status == "archive_verified"]

    @property
    def local_recorded(self) -> list[FileVerificationResult]:
        """Keyless entries verified against the locally recorded staging SHA-256."""
        return [r for r in self.results if r.status == "local_recorded"]

    @property
    def optional_absent(self) -> list[FileVerificationResult]:
        """Optional sidecars recorded as absent at staging time and still absent."""
        return [r for r in self.results if r.status == "optional_absent"]

    @property
    def missing_required(self) -> list[FileVerificationResult]:
        """Required recording, companion, directory, or staged sidecar files missing."""
        return [r for r in self.results if r.status == "missing_required"]

    @property
    def corrupted(self) -> list[FileVerificationResult]:
        """Files failing size, digest, or unexpected-presence verification."""
        return [r for r in self.results if r.status == "hash_mismatch"]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the verification report."""
        return {
            "dataset": self.dataset,
            "level": self.level,
            "ok": self.ok,
            "counts": dict(self.counts),
            "results": [r.to_dict() for r in self.results],
        }


def _register_entry(
    entries: dict[str, dict[str, Any]],
    dataset_root: Path,
    relpath: str,
    *,
    kind: str,
    required: bool,
    archive_key: str | None = None,
    archive_sha256: str | None = None,
) -> None:
    """Insert or upgrade a single file entry in *entries* with staging metadata."""
    rel, full = _validate_relpath(dataset_root, relpath)
    key_size = annex_key_info(archive_key)[0] if archive_key else None
    existing = entries.get(rel)
    if existing is not None:
        if required or archive_key or archive_sha256:
            existing["required"] = True
        if archive_key and not existing.get("archive_key"):
            existing["archive_key"] = archive_key
        if archive_sha256 and not existing.get("archive_sha256"):
            existing["archive_sha256"] = archive_sha256
        if key_size is not None and existing.get("size_bytes") is None:
            existing["size_bytes"] = key_size
        return

    if full.is_file():
        size_bytes = full.stat().st_size
        local_sha256 = _hash_file(full, "sha256")
        entries[rel] = {
            "path": rel,
            "kind": kind,
            "required": True,
            "staged_present": True,
            "size_bytes": size_bytes,
            "archive_key": archive_key,
            "archive_sha256": archive_sha256,
            "local_sha256": local_sha256,
        }
    else:
        entries[rel] = {
            "path": rel,
            "kind": kind,
            "required": required or bool(archive_key) or bool(archive_sha256),
            "staged_present": False,
            "size_bytes": key_size,
            "archive_key": archive_key,
            "archive_sha256": archive_sha256,
            "local_sha256": None,
        }


def _collect_recording_entries(
    entries: dict[str, dict[str, Any]],
    dataset_root: Path,
    record: Mapping[str, Any],
    archive_digests: Mapping[str, str],
) -> None:
    """Discover recording, companion, directory, explicit, and inherited sidecar files."""
    storage = record.get("storage") or {}
    annex_keys = storage.get("annex_keys") or {}
    raw_rel = storage.get("raw_key") or record.get("bids_relpath")
    if not raw_rel:
        raise ValueError("Record is missing both 'storage.raw_key' and 'bids_relpath'")

    raw_rel_norm, raw_full = _validate_relpath(dataset_root, str(raw_rel))
    raw_key = annex_keys.get(raw_rel_norm) or annex_keys.get(str(raw_rel))
    raw_sha = _normalize_hex_digest(record.get("raw_sha256")) or archive_digests.get(
        raw_rel_norm
    )

    if raw_full.is_dir():
        members = sorted(p for p in raw_full.rglob("*") if p.is_file())
        if not members:
            _register_entry(
                entries,
                dataset_root,
                raw_rel_norm,
                kind="recording",
                required=True,
                archive_key=raw_key,
                archive_sha256=raw_sha,
            )
        else:
            for member in members:
                member_rel = member.relative_to(dataset_root).as_posix()
                _register_entry(
                    entries,
                    dataset_root,
                    member_rel,
                    kind="directory_member",
                    required=True,
                    archive_key=annex_keys.get(member_rel),
                    archive_sha256=archive_digests.get(member_rel),
                )
    else:
        _register_entry(
            entries,
            dataset_root,
            raw_rel_norm,
            kind="recording",
            required=True,
            archive_key=raw_key,
            archive_sha256=raw_sha,
        )

    # Companion files (.vhdr -> .eeg/.vmrk; .set -> .fdt).
    ext = raw_full.suffix.lower()
    if ext == ".vhdr":
        for comp_path, comp_required in _brainvision_companions(raw_full):
            comp_rel = comp_path.relative_to(dataset_root).as_posix()
            _register_entry(
                entries,
                dataset_root,
                comp_rel,
                kind="companion",
                required=comp_required,
                archive_key=annex_keys.get(comp_rel),
                archive_sha256=archive_digests.get(comp_rel),
            )
    elif ext == ".set":
        fdt_path = raw_full.with_suffix(".fdt")
        fdt_rel = fdt_path.relative_to(dataset_root).as_posix()
        if fdt_path.is_file():
            _register_entry(
                entries,
                dataset_root,
                fdt_rel,
                kind="companion",
                required=True,
                archive_key=annex_keys.get(fdt_rel),
                archive_sha256=archive_digests.get(fdt_rel),
            )

    # Explicit record dep_keys.
    for dep in storage.get("dep_keys") or ():
        dep_rel, _ = _validate_relpath(dataset_root, str(dep))
        _register_entry(
            entries,
            dataset_root,
            dep_rel,
            kind="sidecar",
            required=False,
            archive_key=annex_keys.get(dep_rel),
            archive_sha256=archive_digests.get(dep_rel),
        )

    # Inherited BIDS sidecars along the directory chain up to dataset_root.
    rec_entities = _parse_bids_entities(raw_full.name)
    rec_suffix, _ = _bids_suffix_and_ext(raw_full.name)
    matched_kinds: set[tuple[str, str]] = set()
    cur = raw_full.parent
    resolved_root = dataset_root.resolve()
    while True:
        if cur.is_dir():
            for item in sorted(cur.iterdir()):
                if not item.is_file() or item.name.startswith("."):
                    continue
                matched = _sidecar_applies(item.name, rec_entities, rec_suffix)
                if matched is None:
                    continue
                matched_kinds.add(matched)
                rel = item.relative_to(dataset_root).as_posix()
                _register_entry(
                    entries,
                    dataset_root,
                    rel,
                    kind="inherited_sidecar",
                    required=True,
                    archive_key=annex_keys.get(rel),
                    archive_sha256=archive_digests.get(rel),
                )
        if cur.resolve() == resolved_root or cur.parent == cur:
            break
        cur = cur.parent

    # Record canonical optional-absent probes for standard BIDS sidecars
    # that were not found anywhere in the inheritance hierarchy.
    prefix = raw_full.stem.rsplit("_", 1)[0] if "_" in raw_full.stem else raw_full.stem
    probe_specs = ((rec_suffix, ".json"), *_OPTIONAL_PROBE_SIDECARS)
    for probe_suffix, probe_ext in probe_specs:
        if (probe_suffix, probe_ext) in matched_kinds:
            continue
        probe_rel = (
            (raw_full.parent / f"{prefix}_{probe_suffix}{probe_ext}")
            .relative_to(dataset_root)
            .as_posix()
        )
        _register_entry(
            entries,
            dataset_root,
            probe_rel,
            kind="sidecar",
            required=False,
        )


def _verify_entry(
    dataset_root: Path, entry: Mapping[str, Any], level: Literal["size", "hash"]
) -> FileVerificationResult:
    """Verify a single manifest file entry offline against *dataset_root*."""
    rel, path = _validate_relpath(dataset_root, str(entry["path"]))
    kind = str(entry.get("kind", "sidecar"))
    required = bool(entry.get("required", True))
    staged_present = bool(entry.get("staged_present", True))
    archive_key = entry.get("archive_key")
    archive_sha256 = _normalize_hex_digest(entry.get("archive_sha256"))
    local_sha256 = _normalize_hex_digest(entry.get("local_sha256"))

    key_size, key_alg, key_digest = (
        annex_key_info(archive_key) if archive_key else (None, None, None)
    )
    expected_size = key_size if key_size is not None else entry.get("size_bytes")
    if key_alg and key_digest:
        digest_source: Literal["archive", "local", "none"] = "archive"
        algorithm, expected_digest = key_alg, key_digest
    elif archive_sha256:
        digest_source = "archive"
        algorithm, expected_digest = "sha256", archive_sha256
    elif local_sha256:
        digest_source = "local"
        algorithm, expected_digest = "sha256", local_sha256
    else:
        digest_source = "none"
        algorithm, expected_digest = "sha256", None

    if not path.is_file():
        status: VerificationStatus = (
            "missing_required" if required else "optional_absent"
        )
        detail = (
            "required staged input missing on disk"
            if required
            else "optional sidecar absent at staging and restore"
        )
        return FileVerificationResult(
            path=rel,
            kind=kind,
            status=status,
            required=required,
            expected_size=expected_size,
            actual_size=None,
            expected_digest=expected_digest,
            actual_digest=None,
            digest_source=digest_source,
            detail=detail,
        )

    actual_size = path.stat().st_size
    if not staged_present and expected_digest is None and expected_size is None:
        return FileVerificationResult(
            path=rel,
            kind=kind,
            status="hash_mismatch",
            required=required,
            expected_size=None,
            actual_size=actual_size,
            expected_digest=None,
            actual_digest=_hash_file(path, "sha256"),
            digest_source="none",
            detail="file absent at staging time unexpectedly appeared on disk",
        )

    if expected_size is not None and actual_size != expected_size:
        return FileVerificationResult(
            path=rel,
            kind=kind,
            status="hash_mismatch",
            required=required,
            expected_size=expected_size,
            actual_size=actual_size,
            expected_digest=expected_digest,
            actual_digest=None,
            digest_source=digest_source,
            detail=f"size mismatch: expected {expected_size} B, got {actual_size} B",
        )

    if level == "hash":
        if expected_digest is None:
            return FileVerificationResult(
                path=rel,
                kind=kind,
                status="hash_mismatch",
                required=required,
                expected_size=expected_size,
                actual_size=actual_size,
                expected_digest=None,
                actual_digest=_hash_file(path, "sha256"),
                digest_source="none",
                detail="no expected digest recorded for hash verification",
            )
        actual_digest = _hash_file(path, algorithm)
        if actual_digest != expected_digest:
            return FileVerificationResult(
                path=rel,
                kind=kind,
                status="hash_mismatch",
                required=required,
                expected_size=expected_size,
                actual_size=actual_size,
                expected_digest=expected_digest,
                actual_digest=actual_digest,
                digest_source=digest_source,
                detail=(
                    f"{algorithm} mismatch ({digest_source}): "
                    f"expected {expected_digest[:16]}..., got {actual_digest[:16]}..."
                ),
            )
        verified_status: VerificationStatus = (
            "archive_verified" if digest_source == "archive" else "local_recorded"
        )
        return FileVerificationResult(
            path=rel,
            kind=kind,
            status=verified_status,
            required=required,
            expected_size=expected_size,
            actual_size=actual_size,
            expected_digest=expected_digest,
            actual_digest=actual_digest,
            digest_source=digest_source,
            detail=f"verified via {digest_source} {algorithm}",
        )

    # level == "size"
    if expected_size is None:
        return FileVerificationResult(
            path=rel,
            kind=kind,
            status="hash_mismatch",
            required=required,
            expected_size=None,
            actual_size=actual_size,
            expected_digest=expected_digest,
            actual_digest=None,
            digest_source=digest_source,
            detail="no expected size recorded for size verification",
        )
    size_verified_status: VerificationStatus = (
        "archive_verified" if key_size is not None else "local_recorded"
    )
    size_source = "archive" if key_size is not None else "local"
    return FileVerificationResult(
        path=rel,
        kind=kind,
        status=size_verified_status,
        required=required,
        expected_size=expected_size,
        actual_size=actual_size,
        expected_digest=expected_digest,
        actual_digest=None,
        digest_source=digest_source,
        detail=f"verified via {size_source} size",
    )


def _validate_manifest_schema(manifest: Any, source: Path) -> dict[str, Any]:
    """Validate structure and version of a loaded offline restore manifest."""
    if not isinstance(manifest, dict):
        raise ValueError(
            f"Invalid restore manifest at {source}: "
            f"expected JSON object, got {type(manifest).__name__}"
        )
    version = manifest.get("schema_version")
    if version != RESTORE_MANIFEST_VERSION:
        raise ValueError(
            f"Invalid restore manifest at {source}: "
            f"expected schema_version={RESTORE_MANIFEST_VERSION!r}, got {version!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError(
            f"Invalid restore manifest at {source}: 'files' must be a list"
        )
    for idx, entry in enumerate(files):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not entry["path"].strip()
        ):
            raise ValueError(
                f"Invalid restore manifest at {source}: "
                f"files[{idx}] must be an object with a non-empty string 'path'"
            )
    return manifest


class OfflineRestoreSnapshot:
    """Frozen manifest and offline verifier for a staged BIDS dataset tree.

    Captures both upstream archive digests (git-annex keys / ``files.parquet``
    SHA-256) and locally recorded SHA-256 digests for keyless files, inherited
    BIDS sidecars, companion files (``.fdt``, ``.eeg``, ``.vmrk``), and
    directory-recording members (``.ds``, ``.mefd``).

    Use :meth:`plan` on the staging host to export the manifest, then
    :meth:`from_manifest` and :meth:`verify` on the offline restore host.
    """

    def __init__(
        self,
        *,
        dataset_root: Path,
        manifest_path: Path,
        manifest: Mapping[str, Any],
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.manifest_path = Path(manifest_path)
        self.manifest: dict[str, Any] = dict(manifest)
        self._last_report: RestoreVerificationReport | None = None

    @classmethod
    def plan(
        cls,
        dataset_root: str | Path,
        *,
        dataset: Any = None,
        records: Sequence[Mapping[str, Any]] | None = None,
        dataset_doc: Mapping[str, Any] | None = None,
        query: Mapping[str, Any] | None = None,
        catalog_revision: str | None = None,
        manifest_path: str | Path | None = None,
        archive_digests: Mapping[str, Any] | None = None,
    ) -> "OfflineRestoreSnapshot":
        """Build and atomically write an offline restore manifest for *dataset_root*.

        Parameters
        ----------
        dataset_root : str or Path
            Root directory of the staged BIDS dataset (e.g. ``cache_dir / "nm000139"``).
        dataset : EEGDashDataset, optional
            Staged dataset instance from which ``records``, ``query``, and
            ``dataset_doc`` are read when not passed explicitly.
        records : sequence of Mapping, optional
            Catalog or local BIDS records included in the staged analysis set.
        dataset_doc : Mapping, optional
            Dataset-level catalog document (for global files / annex keys).
        query : Mapping, optional
            Query parameters used to select the staged records.
        catalog_revision : str, optional
            Catalog snapshot or ``lock.json`` revision identifier.
        manifest_path : str or Path, optional
            Destination JSON manifest path. Defaults to
            ``<dataset_root>/.eegdash/restore_manifest.json``.
        archive_digests : Mapping[str, str | bytes], optional
            Optional map from dataset-relative POSIX path to upstream archive
            SHA-256 digest (for example from ``files.parquet``).

        Returns
        -------
        OfflineRestoreSnapshot
            Snapshot bound to the written manifest.

        """
        root = Path(dataset_root)
        if not root.is_dir():
            raise ValueError(f"dataset_root does not exist: {root}")
        resolved_records = (
            list(records)
            if records is not None
            else list(getattr(dataset, "records", ()) or ())
        )
        if not resolved_records:
            raise ValueError("OfflineRestoreSnapshot.plan requires at least one record")
        resolved_query = dict(
            query if query is not None else getattr(dataset, "query", {}) or {}
        )
        resolved_doc = (
            dataset_doc
            if dataset_doc is not None
            else getattr(dataset, "dataset_doc", None)
        )
        dataset_id = str(
            resolved_query.get("dataset")
            or resolved_records[0].get("dataset")
            or root.name
        )

        norm_archive_digests: dict[str, str] = {}
        for rel, digest in (archive_digests or {}).items():
            norm = _normalize_hex_digest(digest)
            if norm is not None:
                norm_archive_digests[Path(str(rel)).as_posix()] = norm

        entries: dict[str, dict[str, Any]] = {}

        # Dataset-level root metadata (both catalog-declared and present on disk).
        doc_storage = (resolved_doc or {}).get("storage") or {}
        doc_annex = doc_storage.get("annex_keys") or {}
        doc_files = [
            rel
            for rel in (
                doc_storage.get("raw_key"),
                *(doc_storage.get("dep_keys") or ()),
            )
            if rel
        ]
        for rel in doc_files:
            rel_norm, _ = _validate_relpath(root, str(rel))
            _register_entry(
                entries,
                root,
                rel_norm,
                kind="dataset",
                required=False,
                archive_key=doc_annex.get(rel_norm),
                archive_sha256=norm_archive_digests.get(rel_norm),
            )
        for name in _ROOT_METADATA_FILES:
            if (root / name).is_file():
                _register_entry(
                    entries,
                    root,
                    name,
                    kind="dataset",
                    required=True,
                    archive_key=doc_annex.get(name),
                    archive_sha256=norm_archive_digests.get(name),
                )

        record_summaries: list[dict[str, Any]] = []
        recording_ids: list[str] = []
        for rec in resolved_records:
            _collect_recording_entries(entries, root, rec, norm_archive_digests)
            rec_id = str(
                rec.get("data_name") or rec.get("bidspath") or rec.get("bids_relpath")
            )
            recording_ids.append(rec_id)
            record_summaries.append(
                {k: rec.get(k) for k in _RECORD_SUMMARY_FIELDS if k in rec}
            )

        manifest = {
            "schema_version": RESTORE_MANIFEST_VERSION,
            "dataset": dataset_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "catalog_revision": catalog_revision,
            "query": resolved_query,
            "recording_ids": sorted(set(recording_ids)),
            "id_set_sha256": _id_set_sha256(recording_ids),
            "records": record_summaries,
            "files": [entries[k] for k in sorted(entries)],
        }
        out_path = (
            Path(manifest_path) if manifest_path else root / DEFAULT_RESTORE_MANIFEST
        )
        _write_json_atomic(out_path, manifest)
        return cls(dataset_root=root, manifest_path=out_path, manifest=manifest)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        dataset_root: str | Path | None = None,
    ) -> "OfflineRestoreSnapshot":
        """Load and validate a previously written offline restore manifest with zero network access."""
        path = Path(manifest_path)
        manifest = _validate_manifest_schema(
            json.loads(path.read_text(encoding="utf-8")), path
        )
        if dataset_root is not None:
            root = Path(dataset_root)
        elif path.parent.name == ".eegdash":
            root = path.parent.parent
        else:
            root = path.parent
        return cls(dataset_root=root, manifest_path=path, manifest=manifest)

    def verify(
        self, *, level: Literal["size", "hash"] = "hash"
    ) -> RestoreVerificationReport:
        """Verify every manifest file offline against ``dataset_root``.

        Parameters
        ----------
        level : {"size", "hash"}, default "hash"
            ``"size"`` checks file existence and byte length; ``"hash"``
            additionally checks the archive digest or locally recorded SHA-256
            so same-size byte modifications to keyless sidecars or companions
            are detected as ``"hash_mismatch"``.

        Returns
        -------
        RestoreVerificationReport
            Report distinguishing ``archive_verified``, ``local_recorded``,
            ``optional_absent``, ``missing_required``, and ``hash_mismatch``.

        """
        if level not in ("size", "hash"):
            raise ValueError(f"level must be 'size' or 'hash', got {level!r}")
        results = [
            _verify_entry(self.dataset_root, entry, level)
            for entry in self.manifest.get("files", ())
        ]
        raw_counts = Counter(r.status for r in results)
        counts = {status: raw_counts[status] for status in _VERIFICATION_STATUSES}
        report = RestoreVerificationReport(
            dataset=str(self.manifest.get("dataset", self.dataset_root.name)),
            level=level,
            results=results,
            counts=counts,
        )
        self._last_report = report
        return report

    def status(self) -> dict[str, Any]:
        """Summarize manifest provenance and file coverage without hashing disk files."""
        files = self.manifest.get("files", ())
        archive_keyed = sum(
            1
            for f in files
            if f.get("staged_present")
            and (
                (f.get("archive_key") and annex_key_info(f["archive_key"])[1])
                or f.get("archive_sha256")
            )
        )
        local_only = sum(
            1
            for f in files
            if f.get("staged_present")
            and f.get("local_sha256")
            and not (
                (f.get("archive_key") and annex_key_info(f["archive_key"])[1])
                or f.get("archive_sha256")
            )
        )
        optional_absent = sum(
            1 for f in files if not f.get("staged_present") and not f.get("required")
        )
        summary: dict[str, Any] = {
            "dataset": self.manifest.get("dataset"),
            "catalog_revision": self.manifest.get("catalog_revision"),
            "query": dict(self.manifest.get("query") or {}),
            "recording_count": len(self.manifest.get("recording_ids", ())),
            "id_set_sha256": self.manifest.get("id_set_sha256"),
            "total_files": len(files),
            "archive_keyed_files": archive_keyed,
            "local_recorded_files": local_only,
            "optional_absent_files": optional_absent,
        }
        if self._last_report is not None:
            summary["last_verification"] = {
                "level": self._last_report.level,
                "ok": self._last_report.ok,
                "counts": dict(self._last_report.counts),
            }
        return summary

    def records(self) -> list[dict[str, Any]]:
        """Return a copy of the frozen recording metadata captured in the manifest."""
        return [dict(r) for r in self.manifest.get("records", ())]

    def verify_records(
        self, actual_records: Any, *, id_field: str = "data_name"
    ) -> CatalogParityReport:
        """Verify that reopened offline *actual_records* match the manifest recording IDs."""
        return compare_catalog_parity(
            self.manifest.get("records", ()),
            actual_records,
            id_field=id_field,
            query=self.manifest.get("query"),
            catalog_revision=self.manifest.get("catalog_revision"),
        )


__all__ = [
    "CatalogParityReport",
    "DEFAULT_RESTORE_MANIFEST",
    "DatasetSnapshot",
    "FileVerificationResult",
    "OfflineRestoreSnapshot",
    "PACKAGE_CSV_PATH",
    "RESTORE_MANIFEST_VERSION",
    "RestoreVerificationReport",
    "Source",
    "VerificationStatus",
    "compare_catalog_parity",
]
