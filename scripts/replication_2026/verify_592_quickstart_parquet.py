#!/usr/bin/env python3
"""Verify lightweight Parquet catalog queries, EEGDash parity, and MNE read.

Reproducible verification script for EEGDash Issue #592:

1. Downloads the pinned catalog snapshot lockfile (``lock.json``) and the
   static per-dataset Parquet index for ``nm000118``, verifying SHA-256 and
   byte size against the lockfile.
2. Evaluates three representative queries directly on the Parquet table using
   ``pyarrow.compute`` (single quickstart recording, tutorial 00 3-subject
   cohort, and full ``nm000118`` dataset).
3. Runs the equivalent ``EEGDash().find(...)`` REST queries and asserts 100%
   recording-ID parity (``data_name`` and ``bidspath``) plus matching signal
   metadata (``sampling_frequency``, ``nchans``, ``ntimes``, ``bids_relpath``).
4. Reads one second of EEG from the matched quickstart recording with
   ``EEGDashDataset`` / MNE / NumPy and checks shape, channel names, and
   finite non-constant samples.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import eegdash
from eegdash.paths import get_default_cache_dir

DEFAULT_API_BASE = "https://data.eegdash.org/api/eegdash"
DEFAULT_DATASET = "nm000118"
METADATA_PARITY_FIELDS = (
    "dataset",
    "subject",
    "session",
    "run",
    "task",
    "bids_relpath",
    "bidspath",
    "nchans",
    "ntimes",
    "sampling_frequency",
)

DEFAULT_QUERIES: dict[str, dict[str, Any]] = {
    "quickstart_single": {
        "dataset": "nm000118",
        "subject": "1",
        "session": "0",
        "run": "0",
        "task": "ssvep",
    },
    "tutorial_00_cohort": {
        "dataset": "nm000118",
        "subject": {"$in": ["1", "2", "3"]},
        "session": "0",
        "run": "0",
        "task": "ssvep",
    },
    "dataset_full": {
        "dataset": "nm000118",
    },
}


def verify_sha256(payload: bytes, expected_sha256: str) -> str:
    """Verify SHA-256 digest of downloaded catalog bytes.

    Parameters
    ----------
    payload : bytes
        Raw bytes fetched from the catalog endpoint.
    expected_sha256 : str
        Expected lowercase hexadecimal SHA-256 digest from ``lock.json``.

    Returns
    -------
    str
        Verified SHA-256 hexadecimal digest.

    Raises
    ------
    ValueError
        If the computed digest does not match ``expected_sha256``.

    """
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    return actual


def _column_as_string(column: pa.ChunkedArray | pa.Array) -> pa.ChunkedArray | pa.Array:
    """Cast dictionary-encoded string columns to plain Arrow strings."""
    if pa.types.is_dictionary(column.type):
        return pc.cast(column, pa.string())
    return column


def filter_parquet_table(table: pa.Table, query: Mapping[str, Any]) -> pa.Table:
    """Apply an EEGDash Mongo-style equality / ``$in`` filter to an Arrow table.

    Parameters
    ----------
    table : pyarrow.Table
        Parquet records table loaded with ``pyarrow.parquet.read_table``.
    query : Mapping[str, Any]
        Filter dictionary using scalar equality or ``{"$in": [...]}`` values.

    Returns
    -------
    pyarrow.Table
        Filtered table containing only matching rows.

    """
    mask: pa.ChunkedArray | pa.Array | None = None
    for field, condition in query.items():
        if field not in table.column_names:
            raise KeyError(f"Query field {field!r} not in Parquet schema")
        col = _column_as_string(table[field])
        if isinstance(condition, Mapping):
            if set(condition.keys()) != {"$in"}:
                raise ValueError(
                    f"Unsupported operator for {field!r}: {sorted(condition.keys())}"
                )
            values = pa.array(list(condition["$in"]))
            clause = pc.is_in(col, value_set=values)
        else:
            clause = pc.equal(col, condition)
        mask = clause if mask is None else pc.and_(mask, clause)

    if mask is None:
        return table
    return table.filter(mask)


def extract_recording_ids(rows: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    """Extract canonical ``data_name`` and ``bidspath`` ID sets from records.

    Raises
    ------
    ValueError
        If any row is missing a non-empty ``data_name`` or ``bidspath``, or if
        duplicate IDs appear within the same record collection.

    """
    data_names: list[str] = []
    bidspaths: list[str] = []
    for idx, row in enumerate(rows):
        data_name = row.get("data_name")
        bidspath = row.get("bidspath")
        if not isinstance(data_name, str) or not data_name:
            raise ValueError(f"Row {idx} missing non-empty 'data_name'")
        if not isinstance(bidspath, str) or not bidspath:
            raise ValueError(f"Row {idx} missing non-empty 'bidspath'")
        data_names.append(data_name)
        bidspaths.append(bidspath)

    data_name_set = set(data_names)
    bidspath_set = set(bidspaths)
    if len(data_name_set) != len(data_names):
        raise ValueError("Duplicate 'data_name' values detected in record set")
    if len(bidspath_set) != len(bidspaths):
        raise ValueError("Duplicate 'bidspath' values detected in record set")
    return {"data_name": data_name_set, "bidspath": bidspath_set}


def _values_equal(left: Any, right: Any) -> bool:
    """Compare scalar metadata values across Parquet float32 and REST float64."""
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return bool(np.isclose(float(left), float(right), rtol=1e-6, atol=1e-9))
    return left == right


def reconcile_parquet_and_rest(
    parquet_rows: Sequence[Mapping[str, Any]],
    rest_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare recording IDs and core metadata between Parquet and REST results.

    Parameters
    ----------
    parquet_rows : Sequence[Mapping[str, Any]]
        Rows returned by filtering the static Parquet catalog.
    rest_rows : Sequence[Mapping[str, Any]]
        Rows returned by ``EEGDash().find(...)`` for the same query.

    Returns
    -------
    dict[str, Any]
        Structured parity summary with ``exact_id_parity``,
        ``exact_metadata_parity``, diff lists, and matched ``data_name`` IDs.

    """
    pq_ids = extract_recording_ids(parquet_rows)
    rest_ids = extract_recording_ids(rest_rows)

    missing_in_rest = sorted(pq_ids["data_name"] - rest_ids["data_name"])
    extra_in_rest = sorted(rest_ids["data_name"] - pq_ids["data_name"])
    missing_bidspath = sorted(pq_ids["bidspath"] - rest_ids["bidspath"])
    extra_bidspath = sorted(rest_ids["bidspath"] - pq_ids["bidspath"])

    pq_by_name = {row["data_name"]: row for row in parquet_rows}
    rest_by_name = {row["data_name"]: row for row in rest_rows}
    shared_names = sorted(pq_ids["data_name"] & rest_ids["data_name"])

    metadata_mismatches: list[dict[str, Any]] = []
    for name in shared_names:
        pq_row = pq_by_name[name]
        rest_row = rest_by_name[name]
        for field in METADATA_PARITY_FIELDS:
            pq_val = pq_row.get(field)
            rest_val = rest_row.get(field)
            if not _values_equal(pq_val, rest_val):
                metadata_mismatches.append(
                    {
                        "data_name": name,
                        "field": field,
                        "parquet": pq_val,
                        "rest": rest_val,
                    }
                )

    exact_id_parity = (
        not missing_in_rest
        and not extra_in_rest
        and not missing_bidspath
        and not extra_bidspath
    )
    exact_metadata_parity = exact_id_parity and not metadata_mismatches

    return {
        "parquet_count": len(parquet_rows),
        "rest_count": len(rest_rows),
        "exact_id_parity": exact_id_parity,
        "exact_metadata_parity": exact_metadata_parity,
        "missing_in_rest": missing_in_rest,
        "extra_in_rest": extra_in_rest,
        "missing_bidspath_in_rest": missing_bidspath,
        "extra_bidspath_in_rest": extra_bidspath,
        "metadata_mismatches": metadata_mismatches,
        "matched_data_names": shared_names,
    }


def fetch_catalog_lock(
    api_base: str = DEFAULT_API_BASE,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Download the live EEGDash catalog snapshot lockfile (``lock.json``)."""
    lock_url = f"{api_base.rstrip('/')}/catalog/lock.json"
    with urllib.request.urlopen(lock_url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def resolve_pinned_parquet_url(
    dataset: str,
    lock: Mapping[str, Any],
    api_base: str = DEFAULT_API_BASE,
) -> str:
    """Resolve the snapshot-pinned Parquet URL from ``lock.json``."""
    parsed = urllib.parse.urlsplit(api_base)
    origin = f"{parsed.scheme}://{parsed.netloc}/"
    public_base = str(lock.get("public_base_url") or "").strip()
    if public_base:
        base_url = urllib.parse.urljoin(origin, public_base.rstrip("/") + "/")
        return urllib.parse.urljoin(base_url, f"records/{dataset}.parquet")
    snapshot_id = lock["snapshot_id"]
    return urllib.parse.urljoin(
        origin, f"/static/catalog/eegdash/v1/{snapshot_id}/records/{dataset}.parquet"
    )


def fetch_dataset_parquet(
    dataset: str,
    lock: Mapping[str, Any],
    api_base: str = DEFAULT_API_BASE,
    timeout: float = 30.0,
) -> tuple[pa.Table, dict[str, Any]]:
    """Fetch a dataset's pinned static Parquet table and verify its checksum."""
    dataset_entry = lock["datasets"][dataset]
    snapshot_id = lock["snapshot_id"]
    pinned_url = resolve_pinned_parquet_url(
        dataset=dataset,
        lock=lock,
        api_base=api_base,
    )
    with urllib.request.urlopen(pinned_url, timeout=timeout) as response:
        payload = response.read()
        final_url = response.geturl()

    verified_sha = verify_sha256(payload, dataset_entry["records_sha256"])
    expected_size = int(dataset_entry["records_size_bytes"])
    if len(payload) != expected_size:
        raise ValueError(
            f"Size mismatch for {dataset}.parquet: "
            f"expected {expected_size} bytes, got {len(payload)}"
        )

    table = pq.read_table(io.BytesIO(payload))
    expected_count = int(dataset_entry["records_count"])
    if table.num_rows != expected_count:
        raise ValueError(
            f"Row count mismatch for {dataset}.parquet: "
            f"expected {expected_count}, got {table.num_rows}"
        )

    provenance = {
        "dataset": dataset,
        "snapshot_id": snapshot_id,
        "created_at": lock.get("created_at"),
        "pinned_url": final_url,
        "size_bytes": len(payload),
        "sha256": verified_sha,
        "records_count": table.num_rows,
    }
    return table, provenance


def verify_small_mne_read(
    query: Mapping[str, Any],
    expected_row: Mapping[str, Any],
    cache_dir: Path,
) -> dict[str, Any]:
    """Read one second of EEG with EEGDashDataset/MNE/NumPy and verify invariants.

    Parameters
    ----------
    query : Mapping[str, Any]
        Single-recording selection query (e.g. ``nm000118`` subject ``"1"``).
    expected_row : Mapping[str, Any]
        Matched Parquet metadata row providing expected ``nchans``,
        ``sampling_frequency``, and ``ch_names``.
    cache_dir : Path
        Local EEGDash cache directory.

    Returns
    -------
    dict[str, Any]
        Measured array shape, sampling rate, channel names, and summary stats
        in microvolts.

    """
    dataset = eegdash.EEGDashDataset(cache_dir=cache_dir, n_jobs=1, **query)
    if len(dataset.datasets) != 1:
        raise RuntimeError(f"Expected exactly 1 recording, got {len(dataset.datasets)}")
    raw = dataset.datasets[0].raw
    sfreq = float(raw.info["sfreq"])
    stop_sample = int(sfreq)
    samples = raw.get_data(start=0, stop=stop_sample)

    expected_shape = (int(expected_row["nchans"]), stop_sample)
    if samples.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected 1-second array shape: expected {expected_shape}, "
            f"got {samples.shape}"
        )
    if not np.all(np.isfinite(samples)):
        raise RuntimeError("Non-finite values encountered in 1-second EEG slice")
    if float(np.std(samples)) <= 0.0:
        raise RuntimeError("Zero-variance signal slice encountered")

    expected_channels = list(expected_row.get("ch_names") or [])
    if expected_channels and list(raw.ch_names) != expected_channels:
        raise RuntimeError(
            f"Channel mismatch: Parquet={expected_channels}, MNE={raw.ch_names}"
        )

    samples_uv = samples * 1e6
    return {
        "data_name": expected_row["data_name"],
        "cache_dir": str(cache_dir),
        "n_recordings": len(dataset.datasets),
        "sfreq": sfreq,
        "shape": list(samples.shape),
        "dtype": str(samples.dtype),
        "ch_names": list(raw.ch_names),
        "min_uv": round(float(np.min(samples_uv)), 4),
        "max_uv": round(float(np.max(samples_uv)), 4),
        "std_uv": round(float(np.std(samples_uv)), 4),
    }


def run_verification(
    cache_dir: Path,
    api_base: str = DEFAULT_API_BASE,
    skip_signal_read: bool = False,
) -> dict[str, Any]:
    """Execute full Issue #592 Parquet vs REST parity and MNE read verification."""
    lock = fetch_catalog_lock(api_base=api_base)
    table, provenance = fetch_dataset_parquet(
        dataset=DEFAULT_DATASET,
        lock=lock,
        api_base=api_base,
    )

    api_root = api_base.split("/api/")[0]
    client = eegdash.EEGDash(api_url=api_root)

    parity_results: dict[str, dict[str, Any]] = {}
    quickstart_expected_row: dict[str, Any] | None = None
    for name, query in DEFAULT_QUERIES.items():
        parquet_rows = filter_parquet_table(table, query).to_pylist()
        rest_rows = client.find(query)
        result = reconcile_parquet_and_rest(parquet_rows, rest_rows)
        parity_results[name] = result
        if not result["exact_id_parity"]:
            raise RuntimeError(f"Recording ID parity failed for {name!r}: {result}")
        if not result["exact_metadata_parity"]:
            raise RuntimeError(f"Metadata parity failed for {name!r}: {result}")
        if name == "quickstart_single":
            if len(parquet_rows) != 1:
                raise RuntimeError(
                    f"Expected 1 quickstart recording, got {len(parquet_rows)}"
                )
            quickstart_expected_row = parquet_rows[0]

    signal_read: dict[str, Any] | None = None
    if not skip_signal_read and quickstart_expected_row is not None:
        signal_read = verify_small_mne_read(
            query=DEFAULT_QUERIES["quickstart_single"],
            expected_row=quickstart_expected_row,
            cache_dir=cache_dir,
        )

    return {
        "provenance": provenance,
        "parity": parity_results,
        "signal_read": signal_read,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify lightweight Parquet catalog queries against EEGDash().find() "
            "and read one second of EEG with MNE/NumPy."
        )
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("EEGDASH_CACHE_DIR", str(get_default_cache_dir()))),
        help="Cache directory for EEGDashDataset downloads.",
    )
    parser.add_argument(
        "--api-base",
        default=DEFAULT_API_BASE,
        help=f"EEGDash catalog API base URL (default: {DEFAULT_API_BASE}).",
    )
    parser.add_argument(
        "--skip-signal-read",
        action="store_true",
        help="Only run Parquet vs REST parity checks without opening a signal file.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write the structured verification JSON report.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    report = run_verification(
        cache_dir=args.cache_dir,
        api_base=args.api_base,
        skip_signal_read=args.skip_signal_read,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
