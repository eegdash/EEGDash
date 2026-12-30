# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""High-level interface to the EEGDash metadata database.

This module provides the main EEGDash class which serves as the primary entry point for
interacting with the EEGDash ecosystem. It offers methods to query, insert, and update
metadata records stored in the EEGDash database via REST API.
"""

import re
from collections.abc import Mapping
from typing import Any

from .bids_metadata import (
    build_query_from_kwargs,
    merge_query,
    records_to_dataframe,
    warn_unmatched_filter_values,
)
from .const import (
    DATASET_FIELD_ALIASES,
    DATASET_QUERY_ALLOWED,
    DATASET_QUERY_FIELD_SPEC,
    DATASET_SUMMARY_COLUMNS,
)
from .http_api_client import (
    _merge_clause,
    _pattern_to_mongo,
    get_client,
    normalize_regex_query,
)

# Dataset catalog fields searched by the website search palette (eegdash-search.js).
_CATALOG_SEARCH_FIELDS: tuple[str, ...] = (
    "dataset_id",
    "name",
    "computed_title",
    "tasks",
    "task",
    "recording_modality",
    "tags.pathology",
    "tags.modality",
    "tags.type",
)


def _validate_kwarg_patterns(kwargs: Mapping[str, Any]) -> None:
    """Validate compiled regex flags/patterns in keyword filters up front."""
    for value in kwargs.values():
        if isinstance(value, re.Pattern):
            _pattern_to_mongo(value)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if isinstance(item, re.Pattern):
                    _pattern_to_mongo(item)


def _value_has_regex(value: Any) -> bool:
    """Return True when *value* contains a compiled pattern or ``$regex``/``$not``."""
    if isinstance(value, re.Pattern):
        return True
    if isinstance(value, (list, tuple, set)):
        return any(isinstance(item, re.Pattern) for item in value)
    if isinstance(value, Mapping):
        return "$regex" in value or "$not" in value
    return False


def _prepare_query(
    query: dict[str, Any] | None,
    *,
    require_query: bool,
    **kwargs: Any,
) -> dict[str, Any]:
    """Merge and regex-normalize a positional query dict and keyword filters."""
    _validate_kwarg_patterns(kwargs)
    if isinstance(query, Mapping) and kwargs:
        shared = set(query.keys()) & set(kwargs.keys())
        if any(
            _value_has_regex(query[k]) or _value_has_regex(kwargs[k]) for k in shared
        ):
            kw_query = merge_query(None, require_query=require_query, **kwargs)
            return {
                "$and": [
                    normalize_regex_query(query),
                    normalize_regex_query(kw_query),
                ]
            }
    merged = merge_query(query, require_query=require_query, **kwargs)
    return normalize_regex_query(merged) or {}


def _build_catalog_search_clause(query: str | re.Pattern[str]) -> dict[str, Any]:
    """Build a webpage-mirroring ``$or`` regex clause across catalog fields."""
    if isinstance(query, re.Pattern):
        regex_clause = _pattern_to_mongo(query)
    elif isinstance(query, str):
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Received an empty string for search query.")
        regex_clause = {"$regex": re.escape(cleaned), "$options": "i"}
    else:
        raise TypeError(
            "search_datasets query must be a string, compiled re.Pattern, or None."
        )
    return {"$or": [{field: dict(regex_clause)} for field in _CATALOG_SEARCH_FIELDS]}


def _build_dataset_regex_clause(key: str, pattern: re.Pattern[str]) -> dict[str, Any]:
    """Convert a compiled regex for a ``search_datasets`` filter into a Mongo clause."""
    spec = DATASET_QUERY_FIELD_SPEC.get(key, {})
    if spec.get("operator"):
        raise ValueError(
            f"Field '{key}' uses range operator '{spec['operator']}' and does not "
            "support regex patterns."
        )
    regex_clause = _pattern_to_mongo(pattern)
    paths = list(spec.get("paths") or [key])
    if len(paths) == 1:
        return {paths[0]: regex_clause}
    return {"$or": [{path: dict(regex_clause)} for path in paths]}


class EEGDash:
    """High-level interface to the EEGDash metadata database.

    Provides methods to query, insert, and update metadata records stored in the
    EEGDash database via REST API gateway.

    For working with collections of recordings as PyTorch datasets, prefer
    :class:`EEGDashDataset`.
    """

    def __init__(
        self,
        *,
        database: str = "eegdash",
        api_url: str | None = None,
        auth_token: str | None = None,
        backend: str = "eegdash",
    ) -> None:
        """Create a new EEGDash client.

        Parameters
        ----------
        database : str, default "eegdash"
            Name of the MongoDB database to connect to. Common values:
            ``"eegdash"`` (production), ``"eegdash_staging"`` (staging),
            ``"eegdash_v1"`` (legacy archive).
        api_url : str, optional
            Override the default API URL. If not provided, uses the default
            public endpoint or the ``EEGDASH_API_URL`` environment variable.
        auth_token : str, optional
            Authentication token for admin write operations. Not required for
            public read operations.

        backend : {"eegdash", "nemar"}, default "eegdash"
            Experimental ``nemar`` supports dataset listing and exact canonical
            dataset lookup only. It rejects record queries/counts, writes and
            other filters. It never falls back automatically or downloads signals.

        Examples
        --------
        >>> eegdash = EEGDash()  # production
        >>> eegdash = EEGDash(database="eegdash_staging")  # staging
        >>> records = eegdash.find({"dataset": "ds002718"})

        """
        self._client = get_client(api_url, database, auth_token, backend=backend)

    def find_datasets(
        self, query: dict[str, Any] | None = None, limit: int | None = None
    ) -> list[Mapping[str, Any]]:
        """Find datasets matching query.

        Parameters
        ----------
        query : dict, optional
            Filter query. Compiled :class:`re.Pattern` values (with
            ``re.IGNORECASE``, ``re.MULTILINE``, and/or ``re.DOTALL``) are
            converted recursively to MongoDB ``$regex`` clauses.
        limit : int | None
            Max number of datasets to return. ``None`` (default) returns every
            matching dataset.

        Returns
        -------
        list of dict
            List of dataset metadata documents.

        """
        return self._client.find_datasets(normalize_regex_query(query), limit=limit)

    def search_datasets(
        self,
        query: str | re.Pattern[str] | None = None,
        *,
        modality: str | re.Pattern[str] | None = None,
        task: str | re.Pattern[str] | None = None,
        clinical_group: str | re.Pattern[str] | None = None,
        source: str | re.Pattern[str] | None = None,
        n_subjects_min: int | None = None,
        license: str | re.Pattern[str] | None = None,
        limit: int = 100,
    ):
        """Search the dataset catalogue with friendly keyword or regex filters.

        Convenience wrapper around :meth:`find_datasets` that translates a
        free-text/regex query and structured keyword filters into a
        MongoDB-style query and returns a tidy summary :class:`pandas.DataFrame`.
        This is the metadata-only entry point used by tutorials such as
        ``plot_00_first_search``.

        Parameters
        ----------
        query : str or re.Pattern, optional
            Free-text or compiled regex search matched across the same dataset
            catalogue fields as the website search palette (``dataset_id``,
            ``name``, ``computed_title``, ``tasks``, ``task``,
            ``recording_modality``, and ``tags.*``). Plain strings perform a
            case-insensitive literal substring match; pass
            ``re.compile("eeg|meg", re.IGNORECASE)`` for full regex syntax.
        modality : str or re.Pattern, optional
            Filter by recording modality (e.g., ``"eeg"``, ``"meeg"``).
            Strings are matched case-insensitively against ``modality``; a
            compiled :class:`re.Pattern` becomes a ``$regex`` filter.
        task : str or re.Pattern, optional
            Filter by BIDS task name (e.g., ``"rest"``, ``re.compile("rest", re.I)``).
        clinical_group : str or re.Pattern, optional
            Filter by clinical cohort label (e.g., ``"healthy"``, ``"adhd"``).
            Matched against ``clinical.group`` (nested) and falls back to the
            flat ``clinical_group`` field.
        source : str or re.Pattern, optional
            Filter by data source (e.g., ``"openneuro"``, ``"nemar"``,
            ``"hbn"``). Matched against ``source`` and ``provider`` fields.
        n_subjects_min : int, optional
            Minimum number of subjects in the dataset. Maps to
            ``{"n_subjects": {"$gte": n_subjects_min}}``.
        license : str or re.Pattern, optional
            Filter by data license (e.g., ``"CC0"``, ``re.compile("^CC", re.I)``).
            Matched against the ``license`` field.
        limit : int, default 100
            Maximum number of datasets to return.

        Returns
        -------
        pandas.DataFrame
            One row per matching dataset with summary columns:
            ``dataset_id``, ``name``, ``modality``, ``task``, ``n_subjects``,
            ``source``, ``license``, ``dataset_doi``. Missing fields surface
            as ``None``. The frame is empty (zero rows) when nothing matches.

        Notes
        -----
        ``search_datasets`` does not download any signal bytes; only small
        JSON catalogue documents are transferred. Pair with
        :class:`~eegdash.EEGDashDataset` once a candidate dataset is chosen.

        Examples
        --------
        >>> client = EEGDash()
        >>> df = client.search_datasets(modality="eeg", n_subjects_min=10)
        >>> df = client.search_datasets(re.compile("rest", re.IGNORECASE))
        >>> df = client.search_datasets("epilepsy", source="openneuro")

        """
        # Build a MongoDB-style query through the shared helper. Fields
        # with multiple plausible storage shapes (flat vs nested) and
        # range operators are encoded once in DATASET_QUERY_FIELD_SPEC.
        kw = {
            "modality": modality,
            "task": task,
            "clinical_group": clinical_group,
            "source": source,
            "license": license,
            "n_subjects_min": n_subjects_min,
        }
        kw = {k: v for k, v in kw.items() if v is not None}
        regex_kw = {k: v for k, v in kw.items() if isinstance(v, re.Pattern)}
        plain_kw = {k: v for k, v in kw.items() if not isinstance(v, re.Pattern)}

        mongo_query: dict[str, Any] = (
            build_query_from_kwargs(
                allowed_fields=DATASET_QUERY_ALLOWED,
                field_spec=DATASET_QUERY_FIELD_SPEC,
                **plain_kw,
            )
            if plain_kw
            else {}
        )
        for key, pattern in regex_kw.items():
            _merge_clause(mongo_query, _build_dataset_regex_clause(key, pattern))
        if query is not None:
            _merge_clause(mongo_query, _build_catalog_search_clause(query))

        return records_to_dataframe(
            self._client.find_datasets(mongo_query or None, limit=limit) or [],
            DATASET_SUMMARY_COLUMNS,
            DATASET_FIELD_ALIASES,
        )

    def find(
        self, query: dict[str, Any] = None, /, **kwargs
    ) -> list[Mapping[str, Any]]:
        """Find records in the collection.

        Examples
        --------
        >>> from eegdash import EEGDash
        >>> eegdash = EEGDash()
        >>> eegdash.find({"dataset": "ds002718", "subject": {"$in": ["012", "013"]}})  # pre-built query
        >>> eegdash.find(dataset="ds002718", subject="012")  # keyword filters
        >>> eegdash.find(dataset="ds002718", subject=["012", "013"])  # sequence -> $in
        >>> eegdash.find({})  # fetch all (use with care)
        >>> eegdash.find({"dataset": "ds002718"}, subject=["012", "013"])  # combine query + kwargs (AND)

        Parameters
        ----------
        query : dict, optional
            Complete MongoDB query dictionary. This is a positional-only
            argument. Compiled :class:`re.Pattern` values anywhere in *query*
            (including inside ``$and``/``$or``/``$nor``/``$not``/``$elemMatch``
            and ``$in``) are normalized to MongoDB ``$regex`` clauses.
        **kwargs
            User-friendly field filters that are converted to a MongoDB query.
            Values can be scalars (e.g., ``"sub-01"``), compiled
            :class:`re.Pattern` objects (supporting ``re.IGNORECASE``,
            ``re.MULTILINE``, and ``re.DOTALL``), or sequences (translated to
            ``$in``, or ``$or`` when containing patterns). Special parameters:
            ``limit`` (int) and ``skip`` (int) for pagination.

        Returns
        -------
        list of dict
            DB records that match the query.

        """
        limit = kwargs.pop("limit", None)
        skip = kwargs.pop("skip", None)
        final_query = _prepare_query(query, require_query=True, **kwargs)
        find_kwargs = {
            k: v for k, v in {"limit": limit, "skip": skip}.items() if v is not None
        }
        records = list(self._client.find(final_query, **find_kwargs))
        # Surface filter values that matched no records (e.g. a misspelled
        # task in a list of tasks) instead of silently dropping them (#141).
        warn_unmatched_filter_values(final_query, records)
        return records

    def exists(self, query: dict[str, Any] = None, /, **kwargs) -> bool:
        """Check if at least one record matches the query.

        Parameters
        ----------
        query : dict, optional
            Complete query dictionary. This is a positional-only argument.
        **kwargs
            User-friendly field filters (same as find()).

        Returns
        -------
        bool
            True if at least one matching record exists; False otherwise.

        Examples
        --------
        >>> eeg = EEGDash()
        >>> eeg.exists(dataset="ds002718")  # check by dataset
        >>> eeg.exists({"data_name": "ds002718_sub-001_eeg.set"})  # check by data_name

        """
        return self.find_one(query, **kwargs) is not None

    def count(self, query: dict[str, Any] = None, /, **kwargs) -> int:
        """Count documents matching the query.

        Parameters
        ----------
        query : dict, optional
            Complete query dictionary. This is a positional-only argument.
        **kwargs
            User-friendly field filters (same as find()).

        Returns
        -------
        int
            Number of matching documents.

        Examples
        --------
        >>> eeg = EEGDash()
        >>> count = eeg.count({})  # count all
        >>> count = eeg.count(dataset="ds002718")  # count by dataset

        """
        kwargs.pop("limit", None)
        kwargs.pop("skip", None)
        final_query = _prepare_query(query, require_query=False, **kwargs)
        return self._client.count_documents(final_query)

    def find_one(
        self, query: dict[str, Any] = None, /, **kwargs
    ) -> Mapping[str, Any] | None:
        """Find a single record matching the query.

        Parameters
        ----------
        query : dict, optional
            Complete query dictionary. This is a positional-only argument.
        **kwargs
            User-friendly field filters (same as find()).

        Returns
        -------
        dict or None
            The first matching record, or None if no match.

        Examples
        --------
        >>> eeg = EEGDash()
        >>> record = eeg.find_one(data_name="ds002718_sub-001_eeg.set")

        """
        final_query = _prepare_query(query, require_query=True, **kwargs)
        return self._client.find_one(final_query)

    def get_dataset(self, dataset_id: str) -> Mapping[str, Any] | None:
        """Fetch metadata for a specific dataset.

        Parameters
        ----------
        dataset_id : str
            The unique identifier of the dataset (e.g., 'ds002718').

        Returns
        -------
        dict or None
            The dataset metadata document, or None if not found.

        """
        return self._client.get_dataset(dataset_id)

    def list_corpora(self) -> list[Mapping[str, Any]]:
        """List public curated corpora registered on the EEGDash server.

        Returns
        -------
        list of dict
            Corpus summary documents returned by ``GET /api/{db}/corpora``.

        """
        return self._client.list_corpora()

    def get_corpus(self, corpus_id: str) -> Mapping[str, Any] | None:
        """Fetch a curated corpus manifest by ID.

        Parameters
        ----------
        corpus_id : str
            Corpus identifier (e.g., ``"eegdash-corpus-reve-v0"``).

        Returns
        -------
        dict or None
            The corpus document, or ``None`` if not found.

        """
        return self._client.get_corpus(corpus_id)

    def get_corpus_bundle(self, corpus_id: str) -> Mapping[str, Any] | None:
        """Fetch the materialized ``CorpusBundle`` lockfile for *corpus_id*.

        Parameters
        ----------
        corpus_id : str
            Corpus identifier (e.g., ``"eegdash-corpus-reve-v0"``).

        Returns
        -------
        dict or None
            Unified bundle lockfile with ``counts``, ``license_breakdown``,
            ``paradigm_breakdown``, Parquet/Croissant ``artifacts``, and
            ``external_artifacts`` (such as AWS S3 Zarr file lists), or
            ``None`` if not found.

        """
        return self._client.get_corpus_bundle(corpus_id)

    def insert(self, records: dict[str, Any] | list[dict[str, Any]]) -> int:
        """Insert one or more records (requires auth_token).

        Parameters
        ----------
        records : dict or list of dict
            A single record or list of records to insert.

        Returns
        -------
        int
            Number of records inserted.

        Examples
        --------
        >>> eeg = EEGDash(auth_token="...")
        >>> eeg.insert({"dataset": "ds001", "subject": "01", ...})  # single
        >>> eeg.insert([record1, record2, record3])  # batch

        """
        if isinstance(records, dict):
            self._client.insert_one(records)
            return 1
        return self._client.insert_many(records)

    def update_field(
        self,
        query: dict[str, Any] = None,
        /,
        *,
        update: dict[str, Any],
        **kwargs,
    ) -> tuple[int, int]:
        """Update fields on records matching the query (requires auth_token).

        Use this to add or modify fields across matching records,
        e.g., after re-extracting entities with an improved algorithm.

        Parameters
        ----------
        query : dict, optional
            Filter query to match records. This is a positional-only argument.
        update : dict
            Fields to update. Keys are field names, values are new values.
        **kwargs
            User-friendly field filters (same as find()).

        Returns
        -------
        tuple of (matched_count, modified_count)
            Number of records matched and actually modified.

        Examples
        --------
        >>> eeg = EEGDash(auth_token="...")
        >>> # Update entities for all records in a dataset
        >>> eeg.update_field({"dataset": "ds002718"}, update={"entities": {"subject": "01"}})
        >>> # Using kwargs for filter
        >>> eeg.update_field(dataset="ds002718", update={"entities": new_entities})
        >>> # Combine query + kwargs
        >>> eeg.update_field({"dataset": "ds002718"}, subject="01", update={"entities": new_entities})

        """
        final_query = _prepare_query(query, require_query=True, **kwargs)
        return self._client.update_many(final_query, update)

    def update_dataset(self, dataset_id: str, update: dict[str, Any]) -> int:
        """Update metadata for a specific dataset (requires auth_token).

        Parameters
        ----------
        dataset_id : str
            The unique identifier of the dataset (e.g., 'ds002718').
        update : dict
            Dictionary of fields to update.

        Returns
        -------
        int
            Number of documents modified (0 or 1).

        Examples
        --------
        >>> eeg = EEGDash(auth_token="...")
        >>> eeg.update_dataset("ds002718", {"clinical.is_clinical": True})

        """
        return self._client.update_dataset(dataset_id, update)


def __getattr__(name: str):
    # Backward-compat: allow ``from eegdash.api import EEGDashDataset`` without
    # importing braindecode unless needed.
    if name == "EEGDashDataset":
        from .dataset.dataset import EEGDashDataset

        return EEGDashDataset
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["EEGDash"]
