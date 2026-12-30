# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""BIDS metadata processing and query building utilities.

This module provides functions for building database queries from user parameters
and enriching metadata records with participant information from BIDS datasets.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import AbstractSet, Any

import pandas as pd

from .const import ALLOWED_QUERY_FIELDS
from .logging import logger

__all__ = [
    "build_description",
    "build_query_from_kwargs",
    "find_key_in_nested_dict",
    "merge_query",
    "normalize_key",
    "normalize_regex_query",
    "pattern_to_mongo",
    "merge_participants_fields",
    "participants_row_for_subject",
    "participants_extras_from_tsv",
    "attach_participants_extras",
    "enrich_from_participants",
    "get_entity_from_record",
    "get_entities_from_record",
    "records_to_dataframe",
    "warn_unmatched_filter_values",
]

# The EEGDash REST API accepts only MongoDB $options i, m, s.
_SUPPORTED_REGEX_FLAGS: tuple[tuple[re.RegexFlag, str], ...] = (
    (re.IGNORECASE, "i"),
    (re.MULTILINE, "m"),
    (re.DOTALL, "s"),
)
_ALLOWED_REGEX_FLAG_MASK: int = re.UNICODE | re.IGNORECASE | re.MULTILINE | re.DOTALL
# Split literal so pre-commit codespell does not flag MongoDB's not-in operator.
_OP_NOT_IN = "$n" + "in"
_PATTERN_FORBIDDEN_OPS = frozenset({"$in", _OP_NOT_IN, "$all"})


def pattern_to_mongo(pattern: re.Pattern[Any]) -> dict[str, str]:
    """Convert a compiled :class:`re.Pattern` to a MongoDB ``$regex`` dict.

    Validates that *pattern* is a non-empty ``str`` and uses only flags
    supported by the EEGDash API server (``re.IGNORECASE``, ``re.MULTILINE``,
    ``re.DOTALL``).
    """
    if not isinstance(pattern.pattern, str):
        raise ValueError("Regex query patterns must be strings, not bytes.")
    if not pattern.pattern:
        raise ValueError("Received an empty regex pattern in query.")
    unsupported = pattern.flags & ~_ALLOWED_REGEX_FLAG_MASK
    if unsupported:
        raise ValueError(
            f"Unsupported regex flag(s) {re.RegexFlag(unsupported)!r} for "
            f"pattern {pattern.pattern!r}. EEGDash queries support only "
            "re.IGNORECASE, re.MULTILINE, and re.DOTALL."
        )
    clause: dict[str, str] = {"$regex": pattern.pattern}
    options = "".join(
        flag for bit, flag in _SUPPORTED_REGEX_FLAGS if pattern.flags & bit
    )
    if options:
        clause["$options"] = options
    return clause


def _merge_clause(target: dict[str, Any], clause: dict[str, Any]) -> None:
    """Merge *clause* into *target*, moving colliding keys under ``$and``."""
    if len(clause) == 1:
        key, value = next(iter(clause.items()))
        if key not in target and key != "$and":
            target[key] = value
            return
    target["$and"] = [*target.get("$and", []), clause]


def _has_pattern_item(operand: Any) -> bool:
    """Return True if *operand* is a list/tuple/set containing a compiled pattern."""
    return isinstance(operand, (list, tuple, set)) and any(
        isinstance(item, re.Pattern) for item in operand
    )


def _normalize_value(value: Any) -> Any:
    """Recursively normalize ``re.Pattern`` instances inside a query value."""
    if isinstance(value, re.Pattern):
        return pattern_to_mongo(value)
    if isinstance(value, Mapping):
        return _normalize_mapping(value)
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item) for item in value]
    return value


def _expand_pattern_membership(
    field: str, operator_map: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Rewrite field-level ``$in`` / not-in pattern lists into ``$or`` / ``$nor``.

    JSON MongoDB queries cannot place ``{"$regex": ...}`` objects inside
    ``$in``, not-in, or ``$all``. Field-level ``$in`` and not-in lists are
    expanded to ``$or`` / ``$nor`` while preserving sibling operators on
    *field*; ``$all`` with patterns is rejected explicitly.
    """
    remaining: dict[str, Any] = {}
    extra: list[dict[str, Any]] = []
    for op, operand in operator_map.items():
        if op in ("$in", _OP_NOT_IN) and _has_pattern_item(operand):
            branches = [{field: _normalize_value(item)} for item in operand]
            if op == "$in":
                extra.append(branches[0] if len(branches) == 1 else {"$or": branches})
            else:
                extra.append({"$nor": branches})
        elif op == "$all" and _has_pattern_item(operand):
            raise ValueError(
                f"Operator '$all' on field '{field}' does not support compiled "
                "regex patterns in JSON queries."
            )
        else:
            remaining[op] = _normalize_value(operand)
    return remaining, extra


def _normalize_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of *mapping* with nested ``re.Pattern`` values normalized."""
    out: dict[str, Any] = {}
    extra_clauses: list[dict[str, Any]] = []
    for key, value in mapping.items():
        if key in _PATTERN_FORBIDDEN_OPS and _has_pattern_item(value):
            raise ValueError(
                f"Nested operator '{key}' does not support compiled regex "
                "patterns in JSON queries."
            )
        if not key.startswith("$") and isinstance(value, Mapping):
            remaining, expanded = _expand_pattern_membership(key, value)
            if remaining or not expanded:
                out[key] = remaining
            extra_clauses.extend(expanded)
        else:
            out[key] = _normalize_value(value)
    if len(extra_clauses) == 1:
        _merge_clause(out, extra_clauses[0])
    elif extra_clauses:
        out["$and"] = [*out.get("$and", []), *extra_clauses]
    return out


def normalize_regex_query(query: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return a JSON-serializable copy of *query* with ``re.Pattern`` normalized.

    Recursively converts compiled :class:`re.Pattern` values anywhere in *query*
    (top-level fields, nested operators such as ``$and``/``$or``/``$nor``/
    ``$not``/``$elemMatch``, and field-level ``$in``/not-in lists) into MongoDB
    ``$regex`` clauses accepted by the EEGDash REST API. Never mutates *query*.
    """
    if query is None or not isinstance(query, Mapping):
        return query  # type: ignore[return-value]
    return _normalize_mapping(query)


def warn_unmatched_filter_values(
    query: Mapping[str, Any] | None,
    records: Sequence[Mapping[str, Any]],
) -> None:
    """Warn about explicit filter values that matched no returned records (#141).

    A scalar filter that matches nothing simply returns zero records (handled
    by the caller). This targets the subtler case where a field constrains a
    *list* of values (``$in``) and only some of them match — the unmatched
    values are otherwise silently dropped. Operators other than ``$in`` (e.g.
    ``$regex``, range operators) and the logical ``$and``/``$or`` keys are
    skipped, as is the ``dataset`` field.

    Parameters
    ----------
    query : mapping or None
        The MongoDB query that was executed.
    records : sequence of mapping
        The records returned for ``query``.

    """
    if not query:
        return

    requested: dict[str, list[str]] = {}
    for field, value in query.items():
        if field == "dataset" or field.startswith("$"):
            continue
        if isinstance(value, re.Pattern):
            continue
        if isinstance(value, Mapping):
            if "$in" in value:
                requested[field] = [str(v) for v in value["$in"]]
            continue
        if isinstance(value, (list, tuple, set)):
            requested[field] = [str(v) for v in value]
        else:
            requested[field] = [str(value)]

    if not requested:
        return

    actual: dict[str, set[str]] = {field: set() for field in requested}
    for record in records:
        entities = record.get("entities_mne") or {}
        for field in requested:
            value = entities.get(field)
            if value is None:
                value = record.get(field)
            if value is not None:
                actual[field].add(str(value))

    for field, values in requested.items():
        if not actual[field]:
            # Nothing matched at all; the empty-result path covers it.
            continue
        unmatched = [v for v in values if v not in actual[field]]
        if unmatched:
            logger.warning(
                "Filter %r requested value(s) %s that matched no records "
                "(available: %s); they were ignored.",
                field,
                unmatched,
                sorted(actual[field]),
            )


def records_to_dataframe(
    records: Iterable[Mapping[str, Any]],
    columns: Sequence[str],
    aliases: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Project a list of MongoDB JSON records onto a fixed DataFrame layout.

    Uses :func:`pandas.json_normalize` to flatten one level of nesting (so
    dotted alias paths like ``"clinical.group"`` resolve), then for each
    canonical column picks the first non-null value across its alias list.
    Records that are not mappings are skipped.

    Parameters
    ----------
    records : iterable of dict
        Raw JSON records (e.g., from :meth:`EEGDash.find_datasets`).
    columns : sequence of str
        Canonical column names in the order they should appear in the
        returned DataFrame.
    aliases : mapping of str to sequence of str, optional
        For each canonical column, the ordered list of source field paths
        to look at (back-fill). Dotted paths supported via ``json_normalize``.
        When omitted, the canonical column name itself is the only source.

    Returns
    -------
    pandas.DataFrame
        One row per mapping record, with exactly ``columns``. Missing
        fields surface as ``None``/``NaN``. Empty input returns an empty
        DataFrame with the right column set, so callers get a stable
        schema regardless of result size.

    """
    aliases = dict(aliases or {})
    rows = [r for r in records if isinstance(r, Mapping)]
    if not rows:
        return pd.DataFrame(columns=list(columns))

    flat = pd.json_normalize(rows, max_level=1)
    out = pd.DataFrame(index=flat.index)
    for col in columns:
        sources = aliases.get(col, (col,))
        present = [s for s in sources if s in flat.columns]
        if not present:
            out[col] = None
        elif len(present) == 1:
            out[col] = flat[present[0]]
        else:
            out[col] = flat[present].bfill(axis=1).iloc[:, 0]
    return out[list(columns)]


def get_entity_from_record(record: dict[str, Any], entity: str) -> Any:
    """Get an entity value from a record, supporting both v1 (flat) and v2 (nested) formats.

    Parameters
    ----------
    record : dict
        A record dictionary.
    entity : str
        Entity name (e.g., "subject", "task", "session", "run").

    Returns
    -------
    Any
        The entity value, or None if not found.

    Examples
    --------
    >>> # v2 record (nested)
    >>> rec = {"entities": {"subject": "01", "task": "rest"}}
    >>> get_entity_from_record(rec, "subject")
    '01'
    >>> # v1 record (flat)
    >>> rec = {"subject": "01", "task": "rest"}
    >>> get_entity_from_record(rec, "subject")
    '01'

    """
    # Try nested entities first (v2 format)
    if "entities" in record and isinstance(record["entities"], dict):
        val = record["entities"].get(entity)
        if val is not None:
            return val
    # Fall back to flat format (v1 / legacy)
    return record.get(entity)


def get_entities_from_record(
    record: dict[str, Any],
    entities: tuple[str, ...] = ("subject", "session", "run", "task"),
) -> dict[str, Any]:
    """Get multiple entity values from a record.

    Parameters
    ----------
    record : dict
        A record dictionary.
    entities : tuple of str
        Entity names to extract.

    Returns
    -------
    dict
        Dictionary of entity values (only non-None values included).

    """
    return {
        k: v for k in entities if (v := get_entity_from_record(record, k)) is not None
    }


def _clean_scalar(key: str, value: Any) -> Any:
    """Trim a string value, raise on None/empty."""
    if value is None:
        raise ValueError(
            f"Received None for query parameter '{key}'. Provide a concrete value."
        )
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"Received an empty string for query parameter '{key}'.")
        return cleaned
    return value


def _clean_list(key: str, value: Iterable[Any]) -> list[Any]:
    """Strip strings, drop None/empties, dedupe."""
    cleaned: list[Any] = []
    for item in value:
        if item is None:
            continue
        if isinstance(item, str):
            item = item.strip()
            if not item:
                continue
        cleaned.append(item)
    cleaned = list(dict.fromkeys(cleaned))  # dedupe preserving order
    if not cleaned:
        raise ValueError(f"Received an empty list for query parameter '{key}'.")
    return cleaned


def build_query_from_kwargs(
    *,
    allowed_fields: AbstractSet[str] | None = None,
    field_spec: Mapping[str, Mapping[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build and validate a MongoDB query from keyword arguments.

    Converts user-friendly keyword arguments into a valid MongoDB query
    dictionary. Scalar values become exact matches; list-like values
    become ``$in`` queries; a compiled :class:`re.Pattern` becomes a
    ``$regex`` query (with Python ``IGNORECASE``/``MULTILINE``/``DOTALL``
    flags mapped onto ``$options``). For example
    ``build_query_from_kwargs(dataset="ds002718",
    task=re.compile("rest", re.IGNORECASE))`` matches any task containing
    "rest" case-insensitively.

    Entity fields (subject, task, session, run) are queried at the top
    level since the inject script flattens these from nested entities.

    Parameters
    ----------
    allowed_fields : set of str, optional
        Override the default :data:`eegdash.const.ALLOWED_QUERY_FIELDS`
        whitelist. Useful when querying a different collection (e.g.
        the ``datasets`` collection from
        :meth:`~eegdash.api.EEGDash.search_datasets`).
    field_spec : mapping of str to mapping, optional
        Per-field rule map describing how a friendly key translates to a
        MongoDB filter. Each rule is a dict with optional keys:

        - ``"paths"`` (sequence of str): DB field paths the key resolves
          to. When more than one path is given, the rule emits an
          ``$or`` over ``{path: value}`` per path. Default: ``[<key>]``.
        - ``"operator"`` (str, e.g. ``"$gte"``): wrap the value in
          ``{operator: value}`` (range operators). Default: exact match.
        - ``"value_aliases"`` (callable): ``v -> list`` returns the full
          list of values to OR-match (e.g. ``lambda v: [v, v.lower()]``
          for case-insensitive fallback, or ``lambda v: [int(v)]`` to
          coerce). Default: just ``[v]``. Result is deduplicated.

        Keys without a spec follow the legacy scalar / ``$in`` rules.
    **kwargs
        Query filters. Allowed keys are constrained by ``allowed_fields``.

    Returns
    -------
    dict
        A MongoDB query dictionary. Multiple OR-flavoured fields collect
        under a top-level ``$and``; single-path single-value fields stay
        flat.

    Raises
    ------
    ValueError
        If an unsupported field is provided, or if a value is None/empty.

    """
    allowed = ALLOWED_QUERY_FIELDS if allowed_fields is None else set(allowed_fields)
    spec_map = dict(field_spec) if field_spec else {}

    unknown_fields = set(kwargs.keys()) - allowed
    if unknown_fields:
        raise ValueError(
            f"Unsupported query field(s): {', '.join(sorted(unknown_fields))}. "
            f"Allowed fields are: {', '.join(sorted(allowed))}"
        )

    query: dict[str, Any] = {}
    or_clauses: list[dict[str, Any]] = []

    for key, value in kwargs.items():
        spec = spec_map.get(key, {})
        paths = list(spec.get("paths") or [key])
        operator = spec.get("operator")
        value_aliases = spec.get("value_aliases")

        if isinstance(value, re.Pattern):
            # Regex support (#135, #387): validate and translate via the single
            # shared converter. Range operators (e.g. $gte) reject regexes,
            # while multi-path specs expand cleanly to $or across all paths.
            if operator:
                raise ValueError(
                    f"Field '{key}' uses range operator '{operator}' and does "
                    "not support regex patterns."
                )
            regex_clause = pattern_to_mongo(value)
            if len(paths) == 1:
                query[paths[0]] = regex_clause
            else:
                or_clauses.append(
                    {"$or": [{path: dict(regex_clause)} for path in paths]}
                )
            continue

        if isinstance(value, (list, tuple, set)):
            # List values keep the legacy $in semantics; specs that try
            # to combine $in with operator/aliases would be ambiguous.
            cleaned = _clean_list(key, value)
            if operator or value_aliases or len(paths) > 1:
                raise ValueError(
                    f"Field '{key}' was given a list, but its spec uses "
                    "operator/value_aliases/multi-path which only support "
                    "scalar values."
                )
            if any(isinstance(item, re.Pattern) for item in cleaned):
                branches = [
                    {
                        paths[0]: (
                            pattern_to_mongo(item)
                            if isinstance(item, re.Pattern)
                            else item
                        )
                    }
                    for item in cleaned
                ]
                if len(branches) == 1:
                    query[paths[0]] = branches[0][paths[0]]
                else:
                    or_clauses.append({"$or": branches})
            else:
                query[paths[0]] = {"$in": cleaned}
            continue

        scalar = _clean_scalar(key, value)
        values: list[Any]
        if value_aliases is not None:
            values = list(dict.fromkeys(value_aliases(scalar)))
            if not values:
                raise ValueError(f"value_aliases for '{key}' returned an empty list.")
        else:
            values = [scalar]

        branches = [
            {path: ({operator: v} if operator else v)} for path in paths for v in values
        ]
        if len(branches) == 1:
            path, mongo_value = next(iter(branches[0].items()))
            query[path] = mongo_value
        else:
            or_clauses.append({"$or": branches})

    if or_clauses:
        if len(or_clauses) == 1:
            # A single $or fits at the top level alongside the flat fields.
            query.update(or_clauses[0])
        else:
            query["$and"] = or_clauses

    return query


def merge_query(
    query: dict[str, Any] | None = None,
    require_query: bool = True,
    **kwargs,
) -> dict[str, Any]:
    """Merge a raw query dict with keyword arguments into a final query.

    Parameters
    ----------
    query : dict or None
        Raw MongoDB query dictionary. Pass ``{}`` to match all documents.
    require_query : bool, default True
        If True, raise ValueError when no query or kwargs provided.
    **kwargs
        User-friendly field filters (converted via ``build_query_from_kwargs``).

    Returns
    -------
    dict
        The merged MongoDB query.

    Raises
    ------
    ValueError
        If ``require_query=True`` and neither query nor kwargs provided,
        or if conflicting constraints are detected.

    """
    raw = normalize_regex_query(query) if isinstance(query, dict) else None
    kw = build_query_from_kwargs(**kwargs) if kwargs else None

    if raw is not None and kw:
        for key in set(raw.keys()) & set(kw.keys()) & ALLOWED_QUERY_FIELDS:
            _check_constraint_conflict(raw, kw, key)
        return {"$and": [raw, kw]} if raw else kw
    if raw is not None:
        return raw
    if kw:
        return kw
    if require_query:
        raise ValueError(
            "Query required: pass a query dict or keyword arguments. "
            "Use query={} to match all documents."
        )
    return {}


def _literal_value_set(value: Any) -> set[Any] | None:
    """Return the exact-match value set for a literal or literal ``$in`` constraint.

    Returns ``None`` for regexes, non-literal operator dicts (such as
    ``$regex``, ``$not``, or range operators), or unhashable members so
    conflict checking skips only that key.
    """
    if isinstance(value, re.Pattern):
        return None
    if isinstance(value, Mapping):
        if set(value.keys()) != {"$in"} or not isinstance(
            value["$in"], (list, tuple, set)
        ):
            return None
        items = value["$in"]
        if any(isinstance(item, (re.Pattern, Mapping, list, set)) for item in items):
            return None
        return set(items)
    if isinstance(value, (list, set)):
        return None
    return {value}


def _check_constraint_conflict(
    q1: dict[str, Any], q2: dict[str, Any], key: str
) -> None:
    """Raise ValueError if q1 and q2 have incompatible literal constraints on key."""
    v1, v2 = q1.get(key), q2.get(key)
    if v1 is None or v2 is None:
        return

    s1 = _literal_value_set(v1)
    s2 = _literal_value_set(v2)
    if s1 is None or s2 is None:
        return

    if not s1 & s2:
        raise ValueError(f"Conflicting constraints for '{key}': {v1!r} vs {v2!r}")


# =============================================================================
# Participants.tsv utilities
# =============================================================================


def normalize_key(key: str) -> str:
    """Normalize a string key for robust matching.

    Converts to lowercase, replaces non-alphanumeric chars with underscores.

    """
    return re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")


def participants_row_for_subject(
    bids_root: str | Path,
    subject: str,
    id_columns: tuple[str, ...] = ("participant_id", "participant", "subject"),
) -> pd.Series | None:
    """Load participants.tsv and return the row for a specific subject.

    Parameters
    ----------
    bids_root : str or Path
        Root directory of the BIDS dataset.
    subject : str
        Subject identifier (e.g., "01" or "sub-01").
    id_columns : tuple of str
        Column names to search for the subject identifier.

    Returns
    -------
    pandas.Series or None
        Subject's data if found, otherwise None.

    """
    try:
        participants_tsv = Path(bids_root) / "participants.tsv"
        if not participants_tsv.exists():
            return None

        df = pd.read_csv(
            participants_tsv, sep="\t", dtype="string", keep_default_na=False
        )
        if df.empty:
            return None

        candidates = {str(subject), f"sub-{subject}"}
        present_cols = [c for c in id_columns if c in df.columns]
        if not present_cols:
            return None

        mask = pd.Series(False, index=df.index)
        for col in present_cols:
            mask |= df[col].isin(candidates)
        match = df.loc[mask]
        if match.empty:
            return None
        return match.iloc[0]
    except Exception:
        return None


def participants_extras_from_tsv(
    bids_root: str | Path,
    subject: str,
    *,
    id_columns: tuple[str, ...] = ("participant_id", "participant", "subject"),
    na_like: tuple[str, ...] = ("", "n/a", "na", "nan", "unknown", "none"),
) -> dict[str, Any]:
    """Extract additional participant information from participants.tsv.

    Parameters
    ----------
    bids_root : str or Path
        Root directory of the BIDS dataset.
    subject : str
        Subject identifier.
    id_columns : tuple of str
        Column names treated as identifiers (excluded from output).
    na_like : tuple of str
        Values considered as "Not Available" (excluded).

    Returns
    -------
    dict
        Extra participant information.

    """
    row = participants_row_for_subject(bids_root, subject, id_columns=id_columns)
    if row is None:
        return {}

    extras = row.drop(labels=[c for c in id_columns if c in row.index], errors="ignore")
    s = extras.astype("string").str.strip()
    valid = ~s.isna() & ~s.str.lower().isin(na_like)
    return s[valid].to_dict()


def merge_participants_fields(
    description: dict[str, Any],
    participants_row: dict[str, Any] | None,
    description_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Merge fields from a participants.tsv row into a description dict.

    Parameters
    ----------
    description : dict
        The description dictionary to enrich.
    participants_row : dict or None
        A row from participants.tsv. If None, returns description unchanged.
    description_fields : list of str, optional
        Specific fields to include (matched using normalized keys).

    Returns
    -------
    dict
        The enriched description dictionary.

    """
    if not isinstance(description, dict) or not isinstance(participants_row, dict):
        return description

    norm_map: dict[str, Any] = {}
    for part_key, part_value in participants_row.items():
        norm_key = normalize_key(part_key)
        if norm_key not in norm_map and part_value is not None:
            norm_map[norm_key] = part_value

    requested = list(description_fields or [])

    for key in requested:
        if key in description:
            continue
        requested_norm_key = normalize_key(key)
        if requested_norm_key in norm_map:
            description[key] = norm_map[requested_norm_key]

    requested_norm = {normalize_key(k) for k in requested}
    for norm_key, part_value in norm_map.items():
        if norm_key in requested_norm:
            continue
        if norm_key not in description:
            description[norm_key] = part_value

    return description


def attach_participants_extras(
    raw: Any,
    description: Any,
    extras: dict[str, Any],
) -> None:
    """Attach extra participant data to a raw object and its description.

    Parameters
    ----------
    raw : mne.io.Raw
        The MNE Raw object to be updated.
    description : dict or pandas.Series
        The description object to be updated.
    extras : dict
        Extra participant information to attach.

    """
    if not extras:
        return

    try:
        subject_info = raw.info.get("subject_info") or {}
        if not isinstance(subject_info, dict):
            subject_info = {}
        pe = subject_info.get("participants_extras") or {}
        if not isinstance(pe, dict):
            pe = {}
        for k, v in extras.items():
            pe.setdefault(k, v)
        subject_info["participants_extras"] = pe
        raw.info["subject_info"] = subject_info
    except Exception:
        pass

    try:
        if isinstance(description, dict):
            for k, v in extras.items():
                description.setdefault(k, v)
        elif isinstance(description, pd.Series):
            missing = [k for k in extras.keys() if k not in description.index]
            if missing:
                description.loc[missing] = [extras[m] for m in missing]
    except Exception:
        pass


def enrich_from_participants(
    bids_root: str | Path,
    bidspath: Any,
    raw: Any,
    description: Any,
) -> dict[str, Any]:
    """Read participants.tsv and attach extra info for the subject.

    Parameters
    ----------
    bids_root : str or Path
        Root directory of the BIDS dataset.
    bidspath : mne_bids.BIDSPath
        BIDSPath object for the current data file.
    raw : mne.io.Raw
        The MNE Raw object to be updated.
    description : dict or pandas.Series
        The description object to be updated.

    Returns
    -------
    dict
        The extras that were attached.

    """
    subject = getattr(bidspath, "subject", None)
    if not subject:
        return {}
    extras = participants_extras_from_tsv(bids_root, subject)
    attach_participants_extras(raw, description, extras)
    return extras


def find_key_in_nested_dict(data: Any, target_key: str) -> Any:
    """Recursively search nested dicts/lists for target_key (case- and separator-insensitive)."""
    norm_target = normalize_key(target_key)
    if isinstance(data, dict):
        for k, v in data.items():
            if normalize_key(k) == norm_target:
                return v
            if (res := find_key_in_nested_dict(v, target_key)) is not None:
                return res
    elif isinstance(data, list):
        for item in data:
            if (res := find_key_in_nested_dict(item, target_key)) is not None:
                return res
    return None


def build_description(
    record: dict[str, Any],
    description_fields: list[str],
    description_precedence: str = "record",
    participants_row: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a description dict for one record, merging participant metadata."""
    desc = {
        f: v
        for f in description_fields
        if (v := find_key_in_nested_dict(record, f)) is not None
    }
    part = participants_row
    if part is None:
        embedded = find_key_in_nested_dict(record, "participant_tsv")
        if isinstance(embedded, dict):
            part = embedded
    if isinstance(part, dict):
        if description_precedence == "participant_tsv":
            norm = {normalize_key(k): k for k, v in desc.items() if v is not None}
            for part_key, part_val in part.items():
                if field := norm.get(normalize_key(part_key)):
                    desc[field] = part_val
        desc = merge_participants_fields(
            description=desc,
            participants_row=part,
            description_fields=description_fields,
        )
    for field in description_fields:
        desc.setdefault(field, None)
    return desc
