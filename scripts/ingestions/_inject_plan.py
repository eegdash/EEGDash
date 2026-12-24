"""Build the Stage 5 Injection Plan from a Digest Corpus."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from _constants import EXCLUDED_DATASETS
from _fingerprint import fingerprint_from_records
from _http import get_client, request_json
from _records_io import load_json, records_path
from _source_id import _source_from_dataset_id
from verified_timing import restore_timing


@dataclass
class InjectionPlan:
    """Structured write plan produced from a Digest Corpus."""

    dataset_dirs: list[Path] = field(default_factory=list)
    datasets: list[dict] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)
    montages: list[dict] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    skipped_ids: list[str] = field(default_factory=list)
    changed_ids: list[str] = field(default_factory=list)
    duplicate_montage_sightings: int = 0


def prune_cutoffs(records: list[dict]) -> dict[str, str]:
    """Oldest nonempty string timestamp per dataset, used by prune and admission."""
    cutoffs: dict[str, str] = {}
    for record in records:
        dataset, stamp = record.get("dataset"), record.get("digested_at")
        if dataset and isinstance(stamp, str) and stamp:
            cutoffs[dataset] = min(stamp, cutoffs.get(dataset, stamp))
    return cutoffs


def _dataset_source(dataset_dir: Path, dataset_id: str) -> str | None:
    """Return the source of a digested dataset dir.

    Trusts the ``source`` field of the Dataset document; falls back to
    dataset-id prefix inference (ds* → openneuro, nm*/on* → nemar) when the
    document is missing or omits the field.
    """
    try:
        doc = load_dataset(dataset_dir) or {}
    except (OSError, json.JSONDecodeError):
        doc = {}
    source = doc.get("source")
    if source:
        return str(source)

    inferred = _source_from_dataset_id(dataset_id)
    return None if inferred == "unknown" else inferred


def find_digested_datasets(
    input_dir: Path,
    datasets: list[str] | None = None,
    sources: list[str] | None = None,
) -> list[Path]:
    """Find all dataset directories in the Digest Corpus.

    ``datasets`` restricts to explicit dataset IDs; ``sources`` restricts to
    datasets whose source matches one of the given names (e.g. ``nemar``).
    """
    dataset_dirs = []
    sources_set = {s.strip().lower() for s in sources} if sources else None

    for dataset_dir in sorted(input_dir.iterdir()):
        if not dataset_dir.is_dir():
            continue

        dataset_id = dataset_dir.name

        if (
            dataset_id.startswith(".")
            or dataset_id.startswith("_")
            or dataset_id in EXCLUDED_DATASETS
        ):
            continue

        if datasets and dataset_id not in datasets:
            continue

        if sources_set and _dataset_source(dataset_dir, dataset_id) not in sources_set:
            continue

        dataset_file = dataset_dir / f"{dataset_id}_dataset.json"
        records_file = records_path(dataset_dir, dataset_id)

        if dataset_file.exists() or records_file is not None:
            dataset_dirs.append(dataset_dir)

    return dataset_dirs


def load_dataset(dataset_dir: Path) -> dict | None:
    """Load a Dataset document from a directory."""
    dataset_id = dataset_dir.name
    dataset_file = dataset_dir / f"{dataset_id}_dataset.json"

    if not dataset_file.exists():
        return None

    with open(dataset_file) as f:
        return json.load(f)


# Column names accepted in the validator-sweep CSV produced by the (held)
# offline BIDS-validator audit. Kept permissive so the sweep harness can
# evolve its header without breaking population here.
_VALIDATOR_STATUS_COLUMNS = ("bids_validator_status", "status", "validator_status")
_VALIDATOR_NERRORS_COLUMNS = ("n_validator_errors", "n_errors", "num_errors")
_VALIDATOR_TOPCODE_COLUMNS = ("top_issue_code", "top_code", "issue_code")


def _pick_column(row: dict, columns: tuple[str, ...]) -> str | None:
    """Return the first non-empty value among ``columns`` in ``row``."""
    for col in columns:
        if col in row and str(row[col]).strip():
            return str(row[col]).strip()
    return None


def load_validator_status(sweep_csv: Path | str | None) -> dict[str, dict]:
    """Load per-dataset BIDS-validator status from an audit-sweep CSV.

    The CSV is produced by the offline BIDS-validator sweep (the audit
    harness that backs the paper's validator Sankey / repair-impact figures;
    see ``EEGDash-Paper/figures/validator_sankey.py``). It is keyed by
    dataset id and carries, per dataset, a status (``pass``/``fail``), the
    error count, and the top (first-reported) BIDS issue code.

    TODO(validator-sweep): the sweep CSV
    (``experiments/results_sweep_*/openneuro_validator.csv`` referenced by
    the paper) is **not** committed to this repo, so in normal ingestion runs
    this returns ``{}`` and the validator-status fields stay ``None`` /
    ``"unknown"``. Once the sweep harness ships, point ``--validator-sweep``
    at its CSV (or set ``EEGDASH_VALIDATOR_SWEEP``) and the fields populate
    automatically. The schema fields exist regardless, so the metadata is
    queryable the moment the audit data is available.

    Parameters
    ----------
    sweep_csv : Path | str | None
        Path to the validator-sweep CSV. ``None`` or a missing file yields an
        empty mapping (population is a no-op).

    Returns
    -------
    dict[str, dict]
        Mapping ``dataset_id -> {bids_validator_status, n_validator_errors,
        top_issue_code}``. Empty when no usable CSV is available.
    """
    if not sweep_csv:
        return {}
    path = Path(sweep_csv)
    if not path.exists():
        return {}

    import csv  # noqa: PLC0415 (only needed on the rare sweep-CSV path)

    out: dict[str, dict] = {}
    try:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ds_id = (row.get("dataset") or row.get("dataset_id") or "").strip()
                if not ds_id:
                    continue
                status_raw = (
                    _pick_column(row, _VALIDATOR_STATUS_COLUMNS) or ""
                ).lower()
                if status_raw in ("pass", "fail", "unknown"):
                    status: str | None = status_raw
                elif status_raw in ("true", "1", "compliant", "valid"):
                    status = "pass"
                elif status_raw in ("false", "0", "noncompliant", "invalid"):
                    status = "fail"
                else:
                    status = None

                n_errors_raw = _pick_column(row, _VALIDATOR_NERRORS_COLUMNS)
                try:
                    n_errors = int(float(n_errors_raw)) if n_errors_raw else None
                except (TypeError, ValueError):
                    n_errors = None

                # Infer status from the error count when not given explicitly.
                if status is None and n_errors is not None:
                    status = "fail" if n_errors > 0 else "pass"

                out[ds_id] = {
                    "bids_validator_status": status,
                    "n_validator_errors": n_errors,
                    "top_issue_code": _pick_column(row, _VALIDATOR_TOPCODE_COLUMNS),
                }
    except (OSError, csv.Error):
        return {}
    return out


def apply_validator_status(dataset: dict | None, status: dict | None) -> dict | None:
    """Populate a dataset doc's BIDS-validator fields from a sweep entry.

    Additive and idempotent: only sets fields that are present in ``status``
    and not already populated on ``dataset``. When ``status`` is ``None`` the
    dataset is returned unchanged, so datasets absent from the sweep keep the
    schema defaults (``None``, i.e. ``"unknown"``).
    """
    if not dataset:
        return dataset
    if not status:
        return dataset
    for key in ("bids_validator_status", "n_validator_errors", "top_issue_code"):
        value = status.get(key)
        if value is not None and dataset.get(key) is None:
            dataset[key] = value
    return dataset


def load_records(dataset_dir: Path) -> list[dict]:
    """Load records from a directory; supports new schema and legacy formats."""
    dataset_id = dataset_dir.name

    def _prepare(records: list) -> list[dict]:
        out = []
        for r in records:
            r = _flatten_entities(r)
            r.setdefault("dataset", dataset_id)
            restore_timing(r)
            out.append(r)
        return out

    records_file = records_path(dataset_dir, dataset_id)
    if records_file is not None:
        data = load_json(records_file)
        if isinstance(data, dict) and "records" in data:
            records = data["records"]
        elif isinstance(data, list):
            records = data
        else:
            records = []
        return _prepare(records)

    for legacy_name in [f"{dataset_id}_core.json", f"{dataset_id}_minimal.json"]:
        legacy_file = dataset_dir / legacy_name
        if legacy_file.exists():
            with open(legacy_file) as f:
                data = json.load(f)
            if isinstance(data, list):
                records = data
            elif isinstance(data, dict) and "records" in data:
                records = data["records"]
            else:
                records = []
            return _prepare(records)

    return []


def load_montages(dataset_dir: Path) -> list[dict]:
    """Load Montage documents from a dataset's digest directory."""
    dataset_id = dataset_dir.name
    montages_file = dataset_dir / f"{dataset_id}_montages.json"
    try:
        with open(montages_file) as f:
            data = json.load(f)
    except FileNotFoundError:
        return []

    if isinstance(data, dict) and "montages" in data:
        return data.get("montages") or []
    if isinstance(data, list):
        return data
    return []


def _flatten_entities(record: dict) -> dict:
    """Flatten BIDS entities to top-level fields for Gateway compatibility."""
    result = record.copy()
    entities = result.pop("entities", {})
    if entities:
        for key in ("subject", "task", "session", "run"):
            if key in entities and key not in result:
                result[key] = entities[key]
    return result


def fetch_existing_dataset(
    api_url: str,
    database: str,
    dataset_id: str,
):
    """Fetch existing dataset metadata from the API; returns None if missing or ambiguous."""
    url = f"{api_url}/api/{database}/datasets/{dataset_id}"
    data, response = request_json("get", url, timeout=30, client=get_client())
    if response is None:
        return None
    if response.status_code == 404:
        return None
    if response.status_code != 200 or data is None:
        return None
    payload = data.get("data")
    if not payload:
        # 200 with missing/empty data is ambiguous; don't claim 'new'.
        return None
    return payload


def fetch_record_count(api_url: str, database: str, dataset_id: str) -> int | None:
    """Return the live record count of a dataset; None when the API gives no count."""
    data, response = request_json(
        "get",
        f"{api_url}/api/{database}/count",
        params={"filter": json.dumps({"dataset": dataset_id})},
        timeout=30,
        client=get_client(),
    )
    if response is None or response.status_code != 200 or not data:
        return None
    count = data.get("count")
    return count if isinstance(count, int) else None


def _ensure_fingerprint(dataset_id: str, dataset: dict | None, records: list[dict]):
    """Ensure ingestion_fingerprint is set; honours any fingerprint already stamped by digest stage."""
    if dataset is None:
        dataset = {"dataset_id": dataset_id}
    if dataset.get("ingestion_fingerprint"):
        return dataset
    if records:
        dataset["ingestion_fingerprint"] = fingerprint_from_records(
            dataset_id,
            dataset.get("source", "unknown"),
            records,
        )
    return dataset


def filter_changed_datasets(
    dataset_ids: list[str],
    datasets_by_id: dict[str, dict],
    records_by_id: dict[str, list[dict]],
    api_url: str,
    database: str,
):
    """Return dataset IDs that are new or updated, plus skipped IDs."""
    changed_ids: list[str] = []
    skipped_ids: list[str] = []

    for dataset_id in dataset_ids:
        dataset = datasets_by_id.get(dataset_id)
        records = records_by_id.get(dataset_id, [])
        dataset = _ensure_fingerprint(dataset_id, dataset, records)
        datasets_by_id[dataset_id] = dataset

        existing = fetch_existing_dataset(api_url, database, dataset_id)
        existing_fp = (existing or {}).get("ingestion_fingerprint")
        current_fp = dataset.get("ingestion_fingerprint")

        if not existing:
            changed_ids.append(dataset_id)
            continue
        # A matching fingerprint says the doc is current, not that its
        # records were written: 37 docs had 0 records under a matching
        # fingerprint and stayed empty. Re-inject when the counts differ
        # (only when records were loaded, i.e. not for --only-datasets).
        if existing_fp and current_fp and existing_fp == current_fp:
            if dataset_id not in records_by_id or fetch_record_count(
                api_url, database, dataset_id
            ) in (None, len(records)):
                skipped_ids.append(dataset_id)
                continue
        changed_ids.append(dataset_id)

    return changed_ids, skipped_ids


def build_injection_plan(
    dataset_dirs: list[Path],
    *,
    want_datasets: bool,
    want_records: bool,
    want_montages: bool,
    force: bool,
    only_montages: bool,
    api_url: str,
    database: str,
    progress: Callable[[Iterable[Path]], Iterable[Path]] | None = None,
    validator_sweep: Path | str | None = None,
) -> InjectionPlan:
    """Load a Digest Corpus and decide which documents Stage 5 should write.

    Parameters
    ----------
    validator_sweep : Path | str | None
        Optional path to a BIDS-validator sweep CSV. When provided (or when
        ``EEGDASH_VALIDATOR_SWEEP`` is set), each loaded dataset doc is
        populated with ``bids_validator_status`` / ``n_validator_errors`` /
        ``top_issue_code``. Defaults to ``None``, in which case those fields
        stay unset (the sweep CSV does not currently ship in-repo; see
        :func:`load_validator_status`).
    """
    iter_dirs = progress(dataset_dirs) if progress else dataset_dirs

    if validator_sweep is None:
        validator_sweep = os.environ.get("EEGDASH_VALIDATOR_SWEEP") or None
    validator_status = load_validator_status(validator_sweep)

    all_datasets = []
    all_records = []
    all_montages_by_hash: dict[str, dict] = {}
    montage_dataset_sources: dict[str, set[str]] = {}
    dataset_docs: dict[str, dict] = {}
    errors: list[dict[str, str]] = []

    for dataset_dir in iter_dirs:
        dataset_id = dataset_dir.name

        try:
            records = load_records(dataset_dir)
            if want_records and records:
                all_records.extend(records)

            # Always load dataset doc even when records is empty (metadata-only seeds).
            dataset = load_dataset(dataset_dir)
            if dataset:
                # Populate BIDS-validator status from the audit sweep when
                # available; no-op (fields stay unset) when it is not.
                apply_validator_status(dataset, validator_status.get(dataset_id))
                dataset_docs[dataset_id] = dataset
                if want_datasets:
                    all_datasets.append(dataset)

            if want_montages:
                for montage in load_montages(dataset_dir):
                    montage_hash = montage.get("hash")
                    if not montage_hash:
                        continue
                    if montage_hash not in all_montages_by_hash:
                        all_montages_by_hash[montage_hash] = montage
                    montage_dataset_sources.setdefault(montage_hash, set()).add(
                        dataset_id
                    )

        except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError) as e:
            errors.append({"dataset": dataset_id, "error": str(e)})
            print(f"  Error loading {dataset_id}: {e}", file=sys.stderr)

    all_montages = list(all_montages_by_hash.values())
    duplicate_sightings = sum(
        max(0, len(sources) - 1) for sources in montage_dataset_sources.values()
    )

    datasets_by_id = {ds_id: ds for ds_id, ds in dataset_docs.items() if ds_id and ds}
    records_by_id: dict[str, list[dict]] = {}
    for record in all_records:
        dataset_id = record.get("dataset")
        if not dataset_id:
            continue
        records_by_id.setdefault(dataset_id, []).append(record)

    dataset_ids = sorted(set(datasets_by_id) | set(records_by_id))

    for dataset_id in dataset_ids:
        dataset = datasets_by_id.get(dataset_id)
        records = records_by_id.get(dataset_id, [])
        datasets_by_id[dataset_id] = _ensure_fingerprint(dataset_id, dataset, records)

    changed_ids = dataset_ids
    skipped_ids: list[str] = []
    if not force and not only_montages:
        changed_ids, skipped_ids = filter_changed_datasets(
            dataset_ids,
            datasets_by_id,
            records_by_id,
            api_url,
            database,
        )
        changed_set = set(changed_ids)
        all_datasets = [
            datasets_by_id[ds_id] for ds_id in changed_ids if ds_id in datasets_by_id
        ]
        all_records = [r for r in all_records if r.get("dataset") in changed_set]

    return InjectionPlan(
        dataset_dirs=dataset_dirs,
        datasets=all_datasets,
        records=all_records,
        montages=all_montages,
        errors=errors,
        skipped_ids=skipped_ids,
        changed_ids=changed_ids,
        duplicate_montage_sightings=duplicate_sightings,
    )
