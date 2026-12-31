# Authors: The EEGDash contributors.
# License: BSD-3-Clause

"""HTTP API client for EEGDash REST API."""

import json
import os
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .bids_metadata import normalize_regex_query
from .dataset._source_inference import nemar_twin_of

DEFAULT_API_URL = "https://data.eegdash.org"
# Retry on 429 (Too Many Requests) and standard server errors
_RETRY = Retry(total=5, status_forcelist=[429, 500, 502, 503, 504], backoff_factor=1.0)


def _nemar_twin(dataset_id: Any) -> str | None:
    """Return the NEMAR twin id for an OpenNeuro dataset id, else ``None``."""
    return nemar_twin_of(dataset_id) if isinstance(dataset_id, str) else None


def _twin_value(value: Any) -> Any | None:
    """Return ``value`` with OpenNeuro ids swapped for NEMAR twins, else ``None``.

    Handles a plain id and an ``{"$in": [...]}`` list, since selecting several
    datasets by id is a common query shape. Any other operator form (a regex, a
    negated list) is left alone.
    """
    twin = _nemar_twin(value)
    if twin is not None:
        return twin
    if isinstance(value, dict) and isinstance(value.get("$in"), list):
        members = value["$in"]
        swapped = [_nemar_twin(m) or m for m in members]
        if swapped != members:
            return {**value, "$in": swapped}
    return None


def _aliased(query: dict[str, Any] | None, key: str) -> dict[str, Any] | None:
    """Copy of ``query`` with ``query[key]`` swapped for its NEMAR twin(s).

    Returns ``None`` when there is nothing to alias.
    """
    if not isinstance(query, dict):
        return None
    swapped = _twin_value(query.get(key))
    return None if swapped is None else {**query, key: swapped}


def _with_twin(fetch, query, key: str):
    """``fetch(query)``, retried once with the NEMAR twin id(s) when it finds nothing."""
    found = fetch(query)
    alias = None if found else _aliased(query, key)
    return found if alias is None else fetch(alias)


def _payload(data: Any) -> Any:
    """The ``data`` list of an API response (some endpoints return a bare list)."""
    return data.get("data", []) if isinstance(data, dict) else data


def _make_session(auth_token: str | None = None) -> requests.Session:
    """Create session with retry strategy."""
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=_RETRY))
    session.mount("http://", HTTPAdapter(max_retries=_RETRY))
    if auth_token:
        session.headers.update({"Authorization": f"Bearer {auth_token}"})

    # Inject Admin Token for Rate Limit Bypass in tests/dev (without full auth)
    admin_token_env = os.environ.get("EEGDASH_ADMIN_TOKEN")
    if admin_token_env:
        session.headers.update({"X-EEGDASH-TOKEN": admin_token_env})

    return session


class EEGDashAPIClient:
    """HTTP client for EEGDash API.

    Parameters
    ----------
    api_url : str, optional
        Base API URL. Default: https://data.eegdash.org
    database : str, default "eegdash"
        Database name ("eegdash", "eegdash_staging", or "eegdash_v1").
    auth_token : str, optional
        Auth token for admin write operations.

    Notes
    -----
    A query by an OpenNeuro ``dataset``/``dataset_id`` that finds nothing is
    retried once against its NEMAR twin, so code written against a ``ds`` id
    keeps working after that id is retired in favour of the NEMAR re-host.
    Ids that still resolve are never rewritten.

    """

    def __init__(
        self,
        api_url: str | None = None,
        database: str = "eegdash",
        auth_token: str | None = None,
    ):
        self.api_url = (
            api_url or os.getenv("EEGDASH_API_URL", DEFAULT_API_URL)
        ).rstrip("/")
        self.database = database
        self._session = _make_session(auth_token or os.getenv("EEGDASH_API_TOKEN"))

    def _call(self, method, path, *, timeout=30, missing_ok=False, **kwargs):
        """Send one request to ``{api_url}/{path}``; its JSON, or None on a 404."""
        resp = getattr(self._session, method)(
            f"{self.api_url}/{path}", timeout=timeout, **kwargs
        )
        if missing_ok and resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json()

    def _get(self, path, query=None, *, timeout=30, **params):
        """GET ``api/{database}/{path}``, filtered by *query* when given."""
        if query:
            params["filter"] = json.dumps(normalize_regex_query(query))
        url = f"api/{self.database}/{path}"
        return self._call("get", url, timeout=timeout, params=params)

    def find(
        self,
        query: dict[str, Any] | None = None,
        limit: int | None = None,
        skip: int | None = None,
        **kwargs,
    ) -> list[dict[str, Any]]:
        """Query records. Auto-paginates if no limit specified."""
        return _with_twin(
            lambda q: self._paged("records", q, limit, skip), query, "dataset"
        )

    def _paged(self, path, query, limit, skip=None, timeout=30) -> list[dict]:
        """One page of *limit* rows, or every row in pages of 1000 (the server's cap)."""
        if limit is not None:
            params = {"skip": skip, "limit": limit} if skip else {"limit": limit}
            return _payload(self._get(path, query, timeout=timeout, **params))
        rows: list[dict] = []
        page_skip = skip or 0
        while True:
            page = _payload(
                self._get(path, query, timeout=60, limit=1000, skip=page_skip)
            )
            rows.extend(page)
            if len(page) < 1000:
                return rows
            page_skip += 1000

    def find_one(
        self, query: dict[str, Any] | None = None, **kwargs
    ) -> dict[str, Any] | None:
        """Find a single record."""
        results = self.find(query, limit=1)
        return results[0] if results else None

    def get_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        """Fetch a dataset document by ID (or its NEMAR twin's), else ``None``."""
        for ds_id in filter(None, (dataset_id, _nemar_twin(dataset_id))):
            doc = self._call(
                "get", f"api/{self.database}/datasets/{ds_id}", missing_ok=True
            )
            # a 404 and a {"data": null} answer both fall through to the twin
            data = doc and doc.get("data")
            if data is not None:
                return data
        return None

    def find_datasets(
        self, query: dict[str, Any] | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Find datasets matching query: all of them, or at most *limit*."""
        return _with_twin(
            lambda q: self._paged("datasets", q, limit, timeout=60),
            query,
            "dataset_id",
        )

    def count_documents(self, query: dict[str, Any] | None = None, **kwargs) -> int:
        """Count documents matching query."""
        return _with_twin(
            lambda q: self._get("count", q).get("count", 0), query, "dataset"
        )

    def list_corpora(self) -> list[dict[str, Any]]:
        """List public curated corpora hosted by the EEGDash server."""
        return _payload(self._call("get", f"api/{self.database}/corpora"))

    def get_corpus(self, corpus_id: str) -> dict[str, Any] | None:
        """Fetch a single curated corpus manifest by ID, or ``None`` if not found."""
        data = self._call(
            "get", f"api/{self.database}/corpora/{corpus_id}", missing_ok=True
        )
        if isinstance(data, dict) and "data" in data:
            return data["data"]
        return data

    def get_corpus_bundle(self, corpus_id: str) -> dict[str, Any] | None:
        """Fetch the materialized ``CorpusBundle`` lockfile for *corpus_id*.

        Returns counts, licence and paradigm breakdowns, Parquet/Croissant
        artifact pointers, and ``external_artifacts`` (including pre-converted
        Zarr store / AWS S3 file-list pointers when hosted).
        """
        return self._call(
            "get", f"api/{self.database}/corpora/{corpus_id}/bundle", missing_ok=True
        )

    def insert_one(self, record: dict[str, Any]) -> str:
        """Insert single record (requires auth)."""
        path = f"admin/{self.database}/records"
        return self._call("post", path, json=record).get("insertedId", "")

    def insert_many(self, records: list[dict[str, Any]]) -> int:
        """Insert multiple records (requires auth)."""
        path = f"admin/{self.database}/records/bulk"
        data = self._call("post", path, json=records, timeout=60)
        return data.get("insertedCount", 0)

    def update_many(
        self, query: dict[str, Any], update: dict[str, Any]
    ) -> tuple[int, int]:
        """Update records matching *query* with *update* (``$set``; requires auth).

        Returns ``(matched_count, modified_count)``.
        """
        data = self._call(
            "patch",
            f"admin/{self.database}/records",
            json={"filter": normalize_regex_query(query), "update": update},
            timeout=60,
        )
        return data.get("matched_count", 0), data.get("modified_count", 0)

    def update_dataset(self, dataset_id: str, update: dict[str, Any]) -> int:
        """Update dataset metadata with *update* (``$set``; requires auth).

        Returns the modified count (1 or 0).
        """
        path = f"admin/{self.database}/datasets/{dataset_id}"
        data = self._call("patch", path, json={"update": update})
        return data.get("modified_count", 0)

    def upsert_many(self, records: list[dict[str, Any]]) -> dict[str, int]:
        """Upsert multiple records on dataset+bidspath (requires auth)."""
        path = f"admin/{self.database}/records/upsert"
        data = self._call("post", path, json=records, timeout=60)
        return {
            "inserted_count": data.get("inserted_count", 0),
            "updated_count": data.get("updated_count", 0),
        }


def get_client(
    api_url: str | None = None,
    database: str = "eegdash",
    auth_token: str | None = None,
    *,
    backend: str = "eegdash",
):
    """Get a client; NEMAR is explicit, experimental and metadata-only."""
    if backend == "nemar":
        if api_url is not None or database != "eegdash" or auth_token is not None:
            raise ValueError("NEMAR does not support EEGDash URL/database/auth options")
        from .nemar_backend import NemarMetadataClient  # noqa: PLC0415

        return NemarMetadataClient()
    if backend != "eegdash":
        raise ValueError(f"Unknown EEGDash backend: {backend!r}")
    return EEGDashAPIClient(api_url=api_url, database=database, auth_token=auth_token)


__all__ = ["EEGDashAPIClient", "get_client", "normalize_regex_query"]
