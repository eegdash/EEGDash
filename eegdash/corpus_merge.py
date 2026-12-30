# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Merge converted parts into one store, or extend a finished store with them.

``<name>.zarr`` holds numbered buckets in part order, after any base buckets.
The root attributes record the recipe and bucket index. The companion
``<name>-buckets.csv`` mirrors the index. Each session's row in
``<name>-manifest.csv`` names its bucket in ``big_recording_index``.

:func:`merge_parts` checks recipe compatibility and duplicate datasets.
It copies Zarr metadata so source attributes stay intact, and links or copies
chunks. The staged store is checked before publication.

:func:`write_trials` then writes each labelled bucket's ``trials`` from a label map.

"""

from __future__ import annotations

import csv
import errno
import functools
import hashlib
import io
import json
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

import numpy as np

from .const import LOCAL_DATASET_ID
from .dataset._source_inference import nemar_twin_of

# The recipe of every conversion and merge in this process: ``eegdash/corpora/<name>.json``,
# named by EEGDASH_CORPUS_RECIPE (default reve-v1). Keys a recipe lacks keep reve-v1's behaviour:
# min_sfreq = sfreq, the last partial window dropped, no robust statistics, no events, no crop,
# min_seconds = window / sfreq, no notch (notch: base frequencies in Hz, harmonics to notch_max_hz),
# a FIR longer than the longest unannotated span filtered with MNE's warning (skip_fir_too_long: skipped).
# Without h_freq_max_ratio (the low-pass clamped to that fraction of the native rate), a low-pass at or
# above Nyquist is dropped, as neuralset does.
RECIPE = json.loads(
    Path(__file__)
    .with_name("corpora")
    .joinpath(f"{os.environ.get('EEGDASH_CORPUS_RECIPE', 'reve-v1')}.json")
    .read_text(encoding="utf-8")
)
PART_STORE = "samples.zarr"


def dataset_family(dataset: str) -> str:
    """Use the same release identity for a dataset and its NEMAR mirror."""
    return nemar_twin_of(dataset) or dataset


HELD_OUT = {dataset_family(dataset) for dataset in RECIPE["refused"]}
LINK_MODES = ("hard", "symlink", "copy")
# The root attributes a store takes from its parts; the parts must agree on them.
STORE_KEYS = ("format", "version", "sfreq", "window", "units", "band_pass_hz")
BUCKET_FIELDS = ["bucket", "dataset", "shard", "n_samples", "n_sessions", "n_chans"]
META = "zarr.json"


def write_csv(
    path: Path, rows: list[dict], fields: list[str], delimiter: str = ","
) -> None:
    """Write the given rows in the requested column order."""
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def _differ(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Report changed or missing keys, including keys set to JSON null."""
    missing = object()
    return sorted(
        k for k in a.keys() | b.keys() if a.get(k, missing) != b.get(k, missing)
    )


def bucket_problems(
    name: str, group: Any, window: int, recipe: Mapping[str, Any] | None
) -> list[str]:
    """What is wrong with one bucket; empty when it agrees with its record of sessions.

    Samples, session ids, stats, channels and positions must agree with the
    ``sessions`` attribute: a part two workers wrote at once does not
    (2026-09-19, an older layout). The arrays *recipe* asks for (``length``,
    ``robust``, ``events`` with ``event_types``) must be present and agree too.
    """
    try:
        sessions, channels = group.attrs["sessions"], group.attrs["channels"]
        data, positions, stats = group["data"], group["positions"], group["stats"]
        session = group["session"]
        if len(data.shape) != 3:
            return [f"bucket {name}: data of shape {data.shape}"]
        n, w, c = data.shape
        counts = [index(x["n_samples"]) for x in sessions]
        short = any(x["duration"] <= window for x in sessions)
    except (KeyError, TypeError) as exc:
        return [f"bucket {name}: unreadable ({exc!r})"]
    out = []
    if w != window or c != len(channels) or positions.shape != (c, 3):
        out.append(
            f"bucket {name}: data {data.shape} for {len(channels)} channels, "
            f"positions {positions.shape}"
        )
    total = sum(counts)
    valid_sessions = (
        session.shape == (n,) and total == n and all(c >= 0 for c in counts)
    )
    if valid_sessions:
        ends = np.cumsum(counts, dtype=np.int64)
        step = min(session.chunks[0], 1_000_000)
        for start in range(0, n, step):
            stop = min(n, start + step)
            expected = np.searchsorted(ends, np.arange(start, stop), side="right")
            if not np.array_equal(session[start:stop], expected):
                valid_sessions = False
                break
    if not valid_sessions:
        out.append(
            f"bucket {name}: {n} samples, {session.size} session ids, "
            f"{total} per the record of sessions or incorrect session order"
        )
    if stats.shape != (len(sessions), 2, c):
        out.append(f"bucket {name}: stats {stats.shape} for {len(sessions)} sessions")
    recipe = recipe or {}
    asked = [
        key
        for key, flag in (
            ("length", "keep_last_window"),
            ("robust", "robust"),
            ("events", "events"),
        )
        if recipe.get(flag)
    ]
    if missing := [k for k in asked if k not in group]:
        out.append(f"bucket {name}: no {', '.join(missing)} array")
    asked = [k for k in asked if k in group]
    if "length" in asked and valid_sessions:
        durations = [index(x["duration"]) for x in sessions]
        expected = np.concatenate(  # every window full but each session's last
            [
                np.minimum(window, t - window * np.arange(k))
                for t, k in zip(durations, counts)
            ]
            or [np.zeros(0, dtype=np.int64)]
        )
        if not ((expected >= 1).all() and np.array_equal(group["length"][:], expected)):
            out.append(
                f"bucket {name}: length disagrees with the sessions' durations "
                f"or a window holds no sample"
            )
    if "robust" in asked and group["robust"].shape != (len(sessions), 2, c):
        out.append(
            f"bucket {name}: robust {group['robust'].shape} for {len(sessions)} sessions"
        )
    if "events" in asked:
        events, types = group["events"][:], group.attrs.get("event_types")
        if events.ndim != 2 or events.shape[1] != 5 or not isinstance(types, dict):
            out.append(
                f"bucket {name}: events {events.shape}, expected (E, 5) and event_types"
            )
        else:
            s, sample, code = events[:, 0], events[:, 2], events[:, 4]
            whole = (events[:, [0, 2, 4]] == np.round(events[:, [0, 2, 4]])).all()
            inside = whole and ((0 <= s) & (s < len(sessions))).all()
            if not inside:
                out.append(
                    f"bucket {name}: an event outside its {len(sessions)} sessions"
                )
            elif not (
                (0 <= sample)
                & (sample < np.array([x["duration"] for x in sessions])[s.astype(int)])
            ).all():
                out.append(f"bucket {name}: an event sample outside its session")
            if whole and not {str(int(k)) for k in code} <= set(types):
                out.append(f"bucket {name}: an event type code not in event_types")
    if short:
        out.append(f"bucket {name}: a session of {window} timesteps or fewer")
    return out


def _part_config(
    parts: list[Path], sources: list[Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check that parts agree on the recipe and Zarr root attributes."""
    recipe, attrs = None, {}
    for part, src in zip(parts, sources, strict=True):
        # Parts from the original release recorded only the signal settings.
        other = src.attrs.get("recipe", RECIPE)
        sidecar = part / "recipe.json"
        if sidecar.is_file():
            legacy = json.loads(sidecar.read_text())
            if not isinstance(legacy, dict):
                raise ValueError(
                    f"part {part.name}: recipe.json must contain an object"
                )
            if "recipe" not in src.attrs:
                other = legacy
            elif isinstance(other, dict) and (diff := _differ(other, legacy)):
                raise ValueError(
                    f"part {part.name}: Zarr recipe and recipe.json disagree: {', '.join(diff)} differ"
                )
        if not isinstance(other, dict):
            raise ValueError(f"part {part.name}: Zarr recipe must be an object")
        settings = {k: src.attrs.get(k) for k in STORE_KEYS}
        if recipe is None:
            recipe, attrs = other, settings
        if diff := _differ(recipe, other):
            raise ValueError(
                f"part {part.name} was converted with another recipe than "
                f"{parts[0].name}: {', '.join(diff)} differ"
            )
        if diff := _differ(attrs, settings):
            raise ValueError(
                f"part {part.name} differs from {parts[0].name}: {', '.join(diff)}"
            )
    lacking = [k for k, v in attrs.items() if v is None]
    if lacking:
        raise ValueError(f"part {parts[0].name}: no {', '.join(lacking)} attribute")
    signal = {k: recipe.get(k) for k in ("sfreq", "window", "units")}
    signal["band_pass_hz"] = [recipe.get("l_freq"), recipe.get("h_freq")]
    if diff := _differ(signal, {k: attrs[k] for k in signal}):
        raise ValueError(
            f"part {parts[0].name}: Zarr settings and recipe disagree: {', '.join(diff)} differ"
        )
    return recipe, attrs


def _check_base(
    base: Path, recipe: dict[str, Any], store_attrs: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The base's root attributes and bucket index, once it is known to take the parts.

    A store written before the recipe was recorded (the published
    ``eegdash-corpus-v0``) is compared on what it does record. Its arrays are
    not read: each listed bucket must only be on disk.
    """
    meta = base / META
    if not meta.is_file():
        raise ValueError(f"{base}: not a Zarr v3 store (no {META})")
    attrs = json.loads(meta.read_text()).get("attributes", {})
    recorded = store_attrs
    if "recipe" not in attrs:
        recorded = {k: v for k, v in store_attrs.items() if k != "version"}
    base_recipe = attrs.get("recipe", recipe)
    if not isinstance(base_recipe, dict):
        raise ValueError(f"base {base.name}: Zarr recipe must be an object")
    diff = _differ(base_recipe, recipe) + _differ(
        recorded, {k: attrs[k] for k in recorded if k in attrs}
    )
    if diff:
        raise ValueError(
            f"base {base.name} was not converted as the parts were: "
            f"{', '.join(diff)} differ"
        )
    rows = [dict(r) for r in attrs.get("buckets") or []]
    k = len(rows)
    if [r.get("bucket") for r in rows] != list(range(k)) or attrs.get(
        "n_buckets", k
    ) != k:
        raise ValueError(f"base {base.name}: its buckets are not numbered 0 to {k - 1}")
    total = sum(int(r["n_samples"]) for r in rows)
    if attrs.get("n_samples", total) != total:
        raise ValueError(
            f"base {base.name}: n_samples {attrs['n_samples']}, its buckets {total}"
        )
    missing = [
        str(r["bucket"]) for r in rows if not (base / str(r["bucket"]) / META).is_file()
    ]
    if missing:
        raise ValueError(
            f"base {base.name}: {len(missing)} listed bucket(s) not on disk, "
            f"first: {', '.join(missing[:5])}"
        )
    return attrs, rows


def _check_datasets(
    sources: list[Any],
    recipe: dict[str, Any],
    base_attrs: dict[str, Any],
    base_rows: list[dict[str, Any]],
) -> None:
    """Refuse benchmark sources and duplicate dataset families."""
    mine = {src.attrs.get("dataset") for src in sources}
    if not all(isinstance(d, str) and d for d in mine):
        raise ValueError("each part must declare its dataset")
    banks = {}
    for src in sources:
        dataset = src.attrs["dataset"]
        bank = src.attrs.get("position_bank_sha256")
        if banks.setdefault(dataset, bank) != bank:
            raise ValueError(
                f"{dataset}: parts use different or unrecorded electrode banks"
            )
    held = set(base_attrs.get("datasets") or []) | {r.get("dataset") for r in base_rows}
    held.discard(None)
    held_out = HELD_OUT | {dataset_family(d) for d in recipe.get("refused") or ()}
    refused = sorted(d for d in mine | held if dataset_family(d) in held_out)
    if refused:
        raise ValueError(
            f"benchmark source(s) of recipe {recipe.get('name')!r}, never "
            f"pretrained on: {refused}"
        )
    aliases = sorted(
        d for d in mine if (family := dataset_family(d)) != d and family in mine
    )
    if aliases:
        raise ValueError(f"parts contain two archive copies of: {aliases}")
    held_families = {dataset_family(d) for d in held}
    twice = sorted(d for d in mine if dataset_family(d) in held_families)
    if twice:
        raise ValueError(
            f"dataset(s) already in the base: {twice}; a dataset is never stored twice"
        )


# -------------------------------------------------------------------- writing


def _place_file(source: str, dest: str, *, link: str) -> None:
    """Copy metadata and link or copy a chunk without changing the source."""
    if Path(source).name == META:  # metadata is updated in the new store
        shutil.copyfile(source, dest)
    elif link == "copy":
        shutil.copy2(source, dest)
    elif link == "symlink":
        os.symlink(Path(source).resolve(), dest)
    else:
        try:
            os.link(source, dest)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.ENOTSUP, errno.ENOSYS, errno.EPERM):
                raise
            raise ValueError(
                f"hard links are not possible from {source} to {dest} "
                f"({exc.strerror or exc}): pass link='symlink' or link='copy'"
            ) from exc


def _place_bucket(src: Path, dst: Path, link: str) -> None:
    shutil.copytree(src, dst, copy_function=functools.partial(_place_file, link=link))


def _manifest_fields(paths: Sequence[Path]) -> list[str]:
    fields: dict[str, None] = {}
    for path in paths:
        with path.open(newline="") as file:
            fields.update(dict.fromkeys(csv.DictReader(file).fieldnames or []))
    return list(fields) or ["dataset_id", "file"]


def _write_manifest_rows(
    source: Path, buckets: Mapping[int, dict], writer: csv.DictWriter
) -> None:
    """Stream remapped rows and require exactly one row per indexed session."""
    seen = {
        key: bytearray(int(bucket["n_sessions"])) for key, bucket in buckets.items()
    }
    with source.open(newline="") as file:
        for row in csv.DictReader(file):
            try:
                key, session = (
                    int(row[field])
                    for field in ("big_recording_index", "session_index")
                )
            except (KeyError, TypeError, ValueError) as err:
                raise ValueError(f"{source}: invalid bucket or session index") from err
            if key not in buckets:
                raise ValueError(f"{source}: names a bucket {key} it lacks")
            bucket, sessions = buckets[key], seen[key]
            if row.get("dataset_id") != bucket["dataset"] or not 0 <= session < len(
                sessions
            ):
                raise ValueError(f"{source}: wrong dataset or session for bucket {key}")
            if sessions[session]:
                raise ValueError(
                    f"{source}: duplicate session {session} in bucket {key}"
                )
            sessions[session] = 1
            row["big_recording_index"] = bucket["bucket"]
            writer.writerow(row)
    if any(0 in sessions for sessions in seen.values()):
        raise ValueError(f"{source}: missing session rows")


# --------------------------------------------------------------------- report


@dataclass
class MergeReport:
    """The result of :func:`merge_parts`."""

    store: Path
    name: str
    n_buckets: int = 0
    n_samples: int = 0
    n_base_buckets: int = 0
    datasets: list[str] = field(default_factory=list)
    new_datasets: list[str] = field(default_factory=list)
    link: str = "hard"
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "store": str(self.store),
            "seconds": round(self.seconds, 1),
        }


# ---------------------------------------------------------------------- merge


def merge_parts(
    parts: Sequence[str | Path],
    out: str | Path,
    name: str,
    *,
    base: str | Path | None = None,
    link: str = "hard",
    licences: Mapping[str, str] | None = None,
) -> MergeReport:
    """Publish ordered parts in ``<out>/<name>/`` with the Zarr store and both CSVs.

    The store is ``<name>.zarr`` inside the release directory. Parts need
    ``_DONE``, ``manifest_part.csv``, and ``samples.zarr``. A read-only
    *base* keeps its bucket numbers, manifest rows and licences. Refuse
    incompatible recipes, benchmark sources, duplicate datasets and
    overlapping input and output paths. Parts of a single dataset must agree
    on their electrode bank. The merged buckets keep their bank fingerprints.
    *licences* (dataset id -> licence) labels the new buckets and joins the
    root's ``licences``.

    *link* is ``hard``, ``symlink`` or ``copy``. Choose a new name for each release.
    """
    import zarr  # noqa: PLC0415

    t0 = time.monotonic()
    if link not in LINK_MODES:
        raise ValueError(f"link must be one of {LINK_MODES}, got {link!r}")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"a store's name is a plain file name, got {name!r}")
    parts = [Path(p) for p in parts]
    if not parts:
        raise ValueError("a merge needs at least one part")
    roots = {p.resolve(): p for p in parts}
    if len(roots) != len(parts):
        raise ValueError("a merge needs distinct part directories")
    missing = [p.name for p in parts if not (p / "_DONE").exists()]
    if missing:
        raise ValueError(
            f"{len(missing)} part(s) without _DONE, convert them first: "
            f"{', '.join(missing[:5])}"
        )
    for part in parts:
        lacking = [
            f for f in ("manifest_part.csv", PART_STORE) if not (part / f).exists()
        ]
        if lacking:
            raise ValueError(
                f"part {part}: no {', '.join(lacking)} (not a finished part)"
            )
    out = Path(out)
    target = out / name
    base = None if base is None else Path(base)
    if base is not None:
        roots[base.resolve()] = base
    mine = target.resolve()
    for held, source in roots.items():
        if mine.is_relative_to(held) or held.is_relative_to(mine):
            raise ValueError(
                f"the release {target} and input {source} must lie outside each other"
            )
    if target.exists() or target.is_symlink():
        raise ValueError(f"{target} exists: choose a new release name")

    sources = [zarr.open_group(p / PART_STORE, mode="r") for p in parts]
    recipe, store_attrs = _part_config(parts, sources)
    window = int(store_attrs["window"])
    base_attrs, base_rows = (
        ({}, []) if base is None else _check_base(base, recipe, store_attrs)
    )
    _check_datasets(sources, recipe, base_attrs, base_rows)
    base_manifest = base.with_name(f"{base.stem}-manifest.csv") if base else None
    if base_manifest is not None and not base_manifest.is_file():
        raise ValueError(f"missing base session manifest: {base_manifest}")

    licences = dict(licences or {})
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out, prefix=".merge-") as staging:
        release = Path(staging) / name
        release.mkdir()
        partial = release / f"{name}.zarr"
        store = zarr.open_group(partial, mode="w")
        for row in base_rows:
            key = str(row["bucket"])
            _place_bucket(base / key, partial / key, link)
            shape = (int(row["n_samples"]), window, int(row["n_chans"]))
            if store[key]["data"].shape != shape:
                raise ValueError(
                    f"base bucket {key}: data {store[key]['data'].shape}, index {shape}"
                )
        rows = list(base_rows)
        manifests = [part / "manifest_part.csv" for part in parts]
        fields = _manifest_fields(
            [base_manifest, *manifests] if base_manifest else manifests
        )
        with (release / f"{name}-manifest.csv").open("w", newline="") as file:
            manifest = csv.DictWriter(file, fields)
            manifest.writeheader()
            if base_manifest:
                _write_manifest_rows(
                    base_manifest, {r["bucket"]: r for r in base_rows}, manifest
                )
            for part, src in zip(parts, sources, strict=True):
                dataset = src.attrs["dataset"]
                remap = {}
                bank_hash = src.attrs.get("position_bank_sha256")
                for key in sorted(src.group_keys(), key=int):
                    number = len(rows)
                    _place_bucket(part / PART_STORE / key, partial / str(number), link)
                    g = store[str(number)]
                    if problems := bucket_problems(key, g, window, recipe):
                        raise ValueError(
                            f"damaged part {part.name}: {'; '.join(problems)}"
                        )
                    if g.attrs.get("dataset") != dataset:
                        raise ValueError(
                            f"part {part.name}: bucket {key} belongs to another dataset"
                        )
                    n_samples, _, n_chans = g["data"].shape
                    rows.append(
                        dict(
                            bucket=number,
                            dataset=dataset,
                            shard=part.name,
                            n_samples=n_samples,
                            n_sessions=len(g.attrs["sessions"]),
                            n_chans=n_chans,
                        )
                    )
                    g.attrs.update(bucket=number, source_shard=part.name)
                    if bank_hash is not None:
                        g.attrs["position_bank_sha256"] = bank_hash
                    if dataset in licences:
                        g.attrs["licence"] = licences[dataset]
                    remap[int(key)] = rows[-1]
                _write_manifest_rows(part / "manifest_part.csv", remap, manifest)

        new_datasets = sorted({r["dataset"] for r in rows[len(base_rows) :]})
        datasets = sorted(
            set(base_attrs.get("datasets") or []) | {r["dataset"] for r in rows}
        )
        attrs: dict[str, Any] = {
            **store_attrs,
            "recipe": recipe,
            "datasets": datasets,
            "n_buckets": len(rows),
            "n_samples": sum(int(r["n_samples"]) for r in rows),
            "buckets": rows,
            "local_datasets": [d for d in datasets if LOCAL_DATASET_ID.fullmatch(d)],
        }
        if base is not None:
            attrs["base"] = {
                "name": base.name.removesuffix(".zarr"),
                "n_buckets": len(base_rows),
                "n_samples": base_attrs.get(
                    "n_samples", sum(int(r["n_samples"]) for r in base_rows)
                ),
            }
            attrs.update(
                {
                    k: base_attrs[k]
                    for k in ("licence", "licences", "licence_file")
                    if k in base_attrs
                }
            )
        known = {d: licences[d] for d in new_datasets if d in licences}
        if known:
            attrs["licences"] = {**attrs.get("licences", {}), **known}
        store.attrs.update(attrs)
        write_csv(
            release / f"{name}-buckets.csv",
            rows,
            list(dict.fromkeys([*BUCKET_FIELDS, *(k for r in rows for k in r)])),
        )
        release.rename(target)
    return MergeReport(
        store=target / partial.name,
        name=name,
        n_buckets=len(rows),
        n_samples=attrs["n_samples"],
        n_base_buckets=len(base_rows),
        datasets=datasets,
        new_datasets=new_datasets,
        link=link,
        seconds=time.monotonic() - t0,
    )


def zarr_problems(store: Path) -> list[str]:
    """Validate a published store for check_layout.py, its trials too (:func:`trial_problems`)."""
    import zarr  # noqa: PLC0415

    root = zarr.open_group(store, mode="r")
    return [
        problem
        for name, group in root.groups()
        for problem in bucket_problems(
            name, group, root.attrs["window"], root.attrs.get("recipe")
        )
    ] + trial_problems(store)


def trial_problems(store: str | Path) -> list[str]:
    """What the label map left without trials, from the buckets' ``trials``.

    Per dataset with kept rows: no trial at all, kept rows without a window, a
    kept row that matched no event (its event in none of its recordings) in
    any bucket, and a class of the map with no trial (its code kept).
    """
    import zarr  # noqa: PLC0415

    found: dict[str, dict[str, Any]] = {}
    for _, g in zarr.open_group(str(store), mode="r").groups():
        if "trials" not in g:
            continue
        t, attrs = g["trials"], dict(g["trials"].attrs)
        unmatched = set(attrs.get("unmatched", []))  # absent before 2027-01
        d = found.setdefault(
            g.attrs["dataset"], dict(attrs, n=0, used=set(), unmatched=unmatched)
        )
        d["n"] += t.shape[0]
        d["used"] |= set(map(tuple, t[:, 4:].tolist()))
        d["unmatched"] &= unmatched
    out = []
    for ds, d in sorted(found.items()):
        if d["n"] == 0:
            out.append(f"dataset {ds}: kept rows in the label map, no trial")
        if d["no_window"]:
            out.append(f"dataset {ds}: kept rows without a window")
        out += [
            f"dataset {ds}: kept row {r} matched no event"
            for r in sorted(d["unmatched"])
        ]
        out += [
            f"dataset {ds}: class {c!r} (head {h!r}) has no trial"
            for i, h in enumerate(d["heads"])
            for k, c in enumerate(d["classes"][h])
            if d["n"] and (k, i) not in d["used"]
        ]
    return out


def write_trials(store: str | Path, labels: str | Path) -> dict[str, dict[str, int]]:
    """Write each labelled bucket's ``trials`` from a label map; returns each dataset's trial and drop counts.

    *labels* is a CSV with the columns ``dataset, event, use, label, status,
    recordings, window_s, head`` (others ignored). A row is kept when ``use`` is
    ``yes`` and ``status`` is ``rule`` or ``fix`` (``check``: labels still
    unresolved). A kept row makes every stored event named ``event`` a trial of
    class ``label``, in the sessions whose ``file`` contains one of the
    ``;``-separated ``recordings`` (every session when empty; a part ending in
    a letter or digit must not be followed by one, so ``run-03`` misses
    ``run-030``), from ``a`` to ``b`` seconds after the onset for ``window_s``
    ``"a-b"``; a kept row without a window makes no trial. ``head`` groups a
    dataset's classes into one classification problem (empty: one head). An
    event two rows match is a trial of each; an event of a session that two
    rows of one head match with different labels is refused, before anything
    is written.

    Every bucket of a dataset with kept rows gets ``trials``, int32 ``(T, 6)``:
    session, event onset sample, window start and stop samples (stop excluded),
    class code and head code, in event order; its attributes ``heads`` (the
    head names of the rows with a window, sorted, by head code), ``classes``
    (head name -> class names of those rows, sorted, by class code, a class
    with no trial kept), ``no_window`` (the kept rows without a window),
    ``unmatched`` (the rows with a window that matched no event of the bucket,
    each named by event, head, label and recordings) and ``labels_sha256`` (of
    the map's bytes); :func:`trial_problems` reports them. A trial whose window
    leaves its session or holds no sample is dropped and counted. A rerun
    replaces every bucket's ``trials`` and changes no other file: run it
    before the store's file list (``files``) is written. Refused on a store
    whose recipe keeps no events.
    """
    import zarr  # noqa: PLC0415

    text = Path(labels).read_bytes()
    table = csv.DictReader(io.StringIO(text.decode("utf-8"), newline=""))
    need = {
        "dataset",
        "event",
        "use",
        "label",
        "status",
        "recordings",
        "window_s",
        "head",
    }
    if missing := sorted(need - set(table.fieldnames or ())):
        raise ValueError(f"{labels}: no column {', '.join(missing)}")
    kept: dict[str, list[tuple]] = {}
    for r in table:
        if r["use"] != "yes" or r["status"] not in ("rule", "fix"):
            continue
        window = None
        if r["window_s"]:
            if not (m := re.fullmatch(r"(-?[\d.]+)-(-?[\d.]+)", r["window_s"])):
                raise ValueError(
                    f"{labels}: {r['dataset']} {r['event']!r}: window_s "
                    f"{r['window_s']!r}, expected 'a-b' seconds"
                )
            window = (float(m[1]), float(m[2]))
        parts = tuple(p for p in r["recordings"].split(";") if p)
        row = (r["event"], r["label"], parts, window, r["head"])
        kept.setdefault(r["dataset"], []).append(row)
    if not (Path(store) / "zarr.json").is_file():
        raise ValueError(f"{store}: not a Zarr store")
    root = zarr.open_group(str(store), mode="r+")
    if not (root.attrs.get("recipe") or {}).get("events"):
        raise ValueError(f"{store}: its recipe keeps no events")
    sfreq, sha = float(root.attrs["sfreq"]), hashlib.sha256(text).hexdigest()
    report: dict[str, dict[str, int]] = {}
    planned = []  # every bucket's trials, computed before any is written
    for name, g in sorted(root.groups(), key=lambda item: int(item[0])):
        if (dataset := g.attrs["dataset"]) not in kept:
            planned.append((g, None, None))
            continue
        rows = [row for row in kept[dataset] if row[3]]
        heads = sorted({head for *_, head in rows})
        classes = {
            h: sorted({label for _, label, *_, head in rows if head == h})
            for h in heads
        }
        match = [  # a part ending in a letter or digit ends there in the file name
            [
                re.compile(re.escape(p) + "(?![A-Za-z0-9])" * p[-1].isalnum())
                for p in parts
            ]
            for _, _, parts, *_ in rows
        ]
        sessions, types = g.attrs["sessions"], g.attrs["event_types"]
        out, dropped, matched = [], 0, set()
        for s, _, sample, _, code in g["events"][:]:
            s, sample, desc = int(s), int(sample), types[str(int(code))]
            file, labelled = sessions[s]["file"], {}
            for j, (event, label, _, window, head) in enumerate(rows):
                if event != desc or (
                    match[j] and not any(m.search(file) for m in match[j])
                ):
                    continue
                if labelled.setdefault(head, label) != label:
                    raise ValueError(
                        f"{labels}: {dataset} {event!r} (head {head!r}) is "
                        f"{labelled[head]!r} and {label!r} in {file} (bucket {name})"
                    )
                matched.add(j)
                start, stop = (sample + round(x * sfreq) for x in window)
                if start < 0 or stop <= start or stop > sessions[s]["duration"]:
                    dropped += 1
                    continue
                ids = classes[head].index(label), heads.index(head)
                out.append((s, sample, start, stop, *ids))
        attrs = dict(
            heads=heads,
            classes=classes,
            no_window=len(kept[dataset]) - len(rows),
            unmatched=sorted(
                f"{e!r} (head {h!r}) as {lab!r} in {';'.join(p) or 'every recording'!r}"
                for j, (e, lab, p, _, h) in enumerate(rows)
                if j not in matched
            ),
            labels_sha256=sha,
        )
        planned.append((g, np.array(out, dtype=np.int32).reshape(-1, 6), attrs))
        n = report.setdefault(dataset, {"trials": 0, "dropped": 0})
        n["trials"] += len(out)
        n["dropped"] += dropped
    for g, trials, attrs in planned:
        if "trials" in g:
            del g["trials"]
        if trials is not None:
            g.create_array("trials", data=trials).attrs.update(attrs)
    return report


__all__ = ["MergeReport", "merge_parts", "trial_problems", "write_trials"]
