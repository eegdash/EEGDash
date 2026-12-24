"""Restore source-verified recording measurements on re-injection."""

import hashlib
import json
from pathlib import Path

_MEASUREMENTS = json.loads(Path(__file__).with_name("measurements.json").read_text())


def restore_timing(record: dict) -> None:
    """Match the recording and every annexed companion before filling gaps."""
    dataset = record["dataset"]
    rows = _MEASUREMENTS.get(dataset)
    if not rows:
        return
    storage = record.get("storage") or {}
    path = record.get("bids_relpath")
    if storage.get("raw_key") != path or storage.get("backend") != "nemar":
        return
    identity = json.dumps([dataset, path, storage.get("annex_keys")], sort_keys=True)
    row = rows.get(hashlib.sha256(identity.encode()).hexdigest())
    if not row:
        return

    provenance = record.get("_metadata_provenance") or {}
    fields = row.keys() - {"stale_sidecar_duration"}
    for field in fields:
        value = record.get(field)
        if value is None or value == row[field]:
            continue
        if (
            field == "duration_seconds"
            and value == row.get("stale_sidecar_duration")
            and provenance.get(field) == "sidecar_arithmetic"
            and record.get("sampling_frequency") is None
        ):
            continue
        raise ValueError(f"{dataset}: conflicting {field} for verified recording")

    for field in fields:
        if record.get(field) != row[field]:
            record[field] = row[field]
            provenance[field] = "verified_timing"
    if provenance:
        record["_metadata_provenance"] = provenance
