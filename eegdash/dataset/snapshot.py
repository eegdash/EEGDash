"""Single data-access seam for the docs build.

One server ``chart-data`` call (rows + montages + metadata, all shaped
server-side) with disk-cache and package-CSV fallbacks, self-reporting
provenance via :attr:`DatasetSnapshot.source`.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Literal, Mapping

import pandas as pd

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


__all__ = [
    "DatasetSnapshot",
    "PACKAGE_CSV_PATH",
    "Source",
]
