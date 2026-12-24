"""Shared helpers for wrapping comma-separated values as HTML tags.

These utilities are used by both the model and dataset summary table
preparation scripts so the generated markup stays consistent.
"""

from __future__ import annotations

import ast
import json
import re
from html import escape
from typing import Iterable

import pandas as pd

_TAG_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _maybe_parse_list_literal(text: str):
    """Attempt to parse list-like literals that may come from CSV serialization."""
    if not (text.startswith("[") and text.endswith("]")):
        return None

    for loader in (json.loads, ast.literal_eval):
        try:
            return loader(text)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
    return None


def parse_stat_counts(cell: object) -> list:
    """Parse a ``[{"val": …, "count": …}]`` stat cell into (val, count) pairs.

    The ONE shared grammar for ``nchans_set`` / ``sampling_freqs``-style
    columns — every consumer (search index, summary table formatting,
    editorial labels, related-dataset distances) must parse through here
    so the schema knowledge lives in a single place.

    Accepts the serialized CSV cell (JSON or Python literal string) or an
    already-parsed list (API rows). Returns ``(val, count)`` tuples sorted
    by descending count. Entries without a usable ``val`` are dropped;
    missing/None/NaN counts coerce to 0 so the ordering stays total.
    """
    if isinstance(cell, (list, tuple)):
        items = list(cell)
    elif isinstance(cell, str):
        parsed = _maybe_parse_list_literal(cell.strip())
        items = parsed if isinstance(parsed, list) else []
    else:
        items = []

    pairs = []
    for item in items:
        if not isinstance(item, dict):
            continue
        val = item.get("val")
        if val is None:
            continue
        count = item.get("count")
        # ``count != count`` is the import-free NaN test — NaN is truthy
        # and would make the sort ordering undefined.
        if not isinstance(count, (int, float)) or count != count:
            count = 0
        pairs.append((val, int(count)))
    pairs.sort(key=lambda p: -p[1])
    return pairs


def _normalize_values(cell: object) -> Iterable[str]:
    """Yield cleaned string tokens from a table cell.

    Handles ``None``/empty strings/"NaN" gracefully and normalises common
    separators (comma/semicolon/pipe/newline).
    """
    if cell is None:
        return []

    if isinstance(cell, (list, tuple, set)):
        values: list[str] = []
        for item in cell:
            values.extend(_normalize_values(item))
        deduped: list[str] = []
        seen_nested: set[str] = set()
        for value in values:
            key = value.lower()
            if key in seen_nested:
                continue
            seen_nested.add(key)
            deduped.append(value)
        return deduped

    text = str(cell).strip()
    if not text:
        return []

    lowered = text.lower()
    if lowered in {"nan", "none", "null", ""}:
        return []

    parsed = _maybe_parse_list_literal(text)
    if isinstance(parsed, (list, tuple, set)):
        return _normalize_values(parsed)

    # Normalise separators so we can split reliably. Treat both slash-delimited
    # pairs (e.g. "Visual/Resting State") and explicit separators as
    # independent tags.
    for sep in ("/", ";", "|", "\n"):
        text = text.replace(sep, ",")

    tokens = [t.strip() for t in text.split(",") if t.strip()]
    # Remove duplicates while preserving order.
    seen = set()
    unique_tokens = []
    for token in tokens:
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        unique_tokens.append(token)
    return unique_tokens


def _slugify(value: str) -> str:
    slug = _TAG_SLUG_RE.sub("-", value.lower()).strip("-")
    return slug or "tag"


# Human-readable category label used in tag tooltips / aria-label. Maps the
# raw ``kind`` argument passed to ``wrap_tags`` into the column-header wording
# the reader actually sees in the table. Unknown kinds fall back to Title case.
_TAG_KIND_LABELS = {
    "dataset-record-modality": "Recording",
    "record-modality": "Recording",
    "dataset-pathology": "Pathology",
    "pathology": "Pathology",
    "dataset-modality": "Perceptual modality",
    "modality": "Modality",
    "dataset-type": "Cognitive domain",
    "type": "Type",
    "categorization": "Category",
}


def _pretty_kind(kind_slug: str) -> str:
    if kind_slug in _TAG_KIND_LABELS:
        return _TAG_KIND_LABELS[kind_slug]
    return kind_slug.replace("-", " ").title()


# Known acronym-style recording modalities. Title() would mangle them
# ("Meg" instead of "MEG"), so map explicitly.
_TAG_VALUE_FORMATTERS = {
    "eeg": "EEG",
    "meg": "MEG",
    "ieeg": "iEEG",
    "ecog": "ECoG",
    "emg": "EMG",
    "ecg": "ECG",
    "fnirs": "fNIRS",
    "fmri": "fMRI",
    "mri": "MRI",
}


def wrap_tags(
    cell: object,
    *,
    kind: str,
    joiner: str = " ",
    include_slug_class: bool = False,
    empty_placeholder: str | None = None,
    normalizer: callable | None = None,
) -> str:
    """Format the given cell as a collection of HTML ``<span class="tag">``.

    Parameters
    ----------
    cell
        Value to wrap. Can be a comma-separated string, list-like, or ``None``.
    kind
        Logical tag family (e.g. ``"categorization"`` or ``"pathology"``).
        Used to attach CSS hooks like ``tag-kind-pathology`` and data
        attributes for client-side styling.
    joiner
        Delimiter inserted between tags. Defaults to a single space.
    include_slug_class
        When ``True`` also add ``tag-value-<slug>`` classes. Helpful when CSS
        wants per-value hooks without relying on ``data-*`` attributes.
    empty_placeholder
        Optional fallback label when no tokens are available.

    """
    kind_slug = _slugify(kind)
    tokens = _normalize_values(cell)
    if not tokens and empty_placeholder:
        tokens = [empty_placeholder]
    if not tokens:
        return ""

    spans = []
    for token in tokens:
        value = normalizer(token) if normalizer else token
        if value is None:
            continue
        value = str(value).strip()
        if not value:
            continue
        token_slug = _slugify(value)
        classes = ["tag", f"tag-kind-{kind_slug}"]
        if include_slug_class:
            classes.append(f"tag-value-{token_slug}")
        class_attr = " ".join(classes)
        kind_label = _pretty_kind(kind_slug)
        # Raw values arrive as-is from the CSV (e.g. "meg", "eeg"). Render
        # acronyms in their canonical case (MEG, iEEG, fNIRS, ECoG) and
        # first-letter-capitalise the rest. The CSS `text-transform` hook
        # for this tag family is set to `none` so the renderer-supplied
        # casing wins — otherwise "iEEG" would render as "IEEG" etc.
        display_value = _TAG_VALUE_FORMATTERS.get(value.lower()) or (
            value[:1].upper() + value[1:] if value else value
        )
        token_text = escape(display_value)
        # Keep the original for the data-* attribute (still raw) + for the
        # aria-label text.
        raw_text = escape(value)
        tooltip = f"{kind_label}: {display_value}"
        tooltip_attr = escape(tooltip, quote=True)
        spans.append(
            (
                f'<span class="{class_attr}" '
                f'data-tag-kind="{kind_slug}" '
                f'data-tag-value="{token_slug}" '
                f'data-tag-label="{raw_text}" '
                f'title="{tooltip_attr}" '
                f'aria-label="{tooltip_attr}">{token_text}</span>'
            )
        )
    return joiner.join(spans)


__all__ = ["wrap_tags"]


def _non_empty(df, col: str):
    """``df[col]`` with blank strings as NaN; an all-NaN Series if absent."""
    if col not in df.columns:
        return pd.Series(index=df.index, dtype="object")
    return df[col].where(df[col].astype(str).str.strip().ne(""))


def prefer_api_record_modality(df, csv_col: str = "record_modality_csv"):
    """Resolve the recording modality after merging the packaged CSV in.

    The API row is authoritative; the packaged ``dataset_summary.csv`` only
    fills cells the API leaves empty. The CSV predates the ``ds`` -> ``on``
    (NEMAR re-host) rename, so letting it win blanked the Recording column
    for every dataset it does not list, about 70% of the catalog.

    Returns ``df`` with ``record_modality`` / ``recording_modality``
    resolved and ``csv_col`` dropped. A frame without ``csv_col`` is
    returned unchanged.
    """
    if csv_col not in df.columns:
        return df
    df = df.copy()
    df["record_modality"] = _non_empty(df, "record_modality").combine_first(df[csv_col])
    df["recording_modality"] = _non_empty(df, "recording_modality").combine_first(
        df["record_modality"]
    )
    return df.drop(columns=[csv_col])
