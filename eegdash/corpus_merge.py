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
"""

from __future__ import annotations

import csv
import errno
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Mapping, Sequence

import numpy as np

from .corpus_convert import PART_STORE, is_local_id, write_csv
from .corpus_recipes import dataset_aliases

LINK_MODES = ("hard", "symlink", "copy")
# The root attributes a store takes from its parts; the parts must agree on them.
STORE_KEYS = ("format", "version", "sfreq", "window", "units", "band_pass_hz")
BUCKET_FIELDS = ["bucket", "dataset", "shard", "n_samples", "n_sessions", "n_chans"]
META = "zarr.json"


# --------------------------------------------------------------------- checks


def _differ(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Report changed or missing keys, including keys set to JSON null."""
    missing = object()
    return sorted(
        k for k in a.keys() | b.keys() if a.get(k, missing) != b.get(k, missing)
    )


def _groups(store: Any) -> list[tuple[str, Any]]:
    """The bucket groups of a part or a store, by number."""
    return sorted(store.groups(), key=lambda kv: int(kv[0]))


def bucket_problems(name: str, group: Any, window: int) -> list[str]:
    """What is wrong with one bucket; empty when it agrees with its record of sessions.

    Samples, session ids, stats, channels and positions must agree with the
    ``sessions`` attribute: a part two workers wrote at once does not
    (2026-09-19, an older layout).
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
    if short:
        out.append(f"bucket {name}: a session of {window} timesteps or fewer")
    return out


def _part_config(
    parts: list[Path], sources: list[Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check that parts agree on the recipe and Zarr root attributes."""
    first = parts[0]
    recipe = json.loads((first / "recipe.json").read_text())
    attrs = {k: sources[0].attrs.get(k) for k in STORE_KEYS}
    lacking = [k for k, v in attrs.items() if v is None]
    if lacking:
        raise ValueError(f"part {first.name}: no {', '.join(lacking)} attribute")
    for part, src in zip(parts, sources, strict=True):
        other = (
            recipe if part == first else json.loads((part / "recipe.json").read_text())
        )
        if not isinstance(other, dict):
            raise ValueError(f"part {part.name}: recipe.json must contain an object")
        if diff := _differ(recipe, other):
            raise ValueError(
                f"part {part.name} was converted with another recipe than "
                f"{first.name}: {', '.join(diff)} differ"
            )
        recorded = src.attrs.get("recipe", other)
        if not isinstance(recorded, dict):
            raise ValueError(f"part {part.name}: Zarr recipe must be an object")
        if diff := _differ(other, recorded):
            raise ValueError(
                f"part {part.name}: Zarr recipe and recipe.json disagree: {', '.join(diff)} differ"
            )
        diff = _differ(attrs, {k: src.attrs.get(k) for k in STORE_KEYS})
        if diff:
            raise ValueError(
                f"part {part.name} differs from {first.name}: {', '.join(diff)}"
            )
    signal = {k: recipe.get(k) for k in ("sfreq", "window", "units")}
    signal["band_pass_hz"] = [recipe.get("l_freq"), recipe.get("h_freq")]
    if diff := _differ(signal, {k: attrs[k] for k in signal}):
        raise ValueError(
            f"part {first.name}: Zarr settings and recipe.json disagree: {', '.join(diff)} differ"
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
    """Refuse a benchmark source anywhere, and a dataset of the parts the base holds."""
    mine: set[str] = set()
    for src in sources:
        mine |= {src.attrs.get("dataset")} | {
            g.attrs.get("dataset") for _, g in src.groups()
        }
    mine.discard(None)
    held = set(base_attrs.get("datasets") or []) | {r.get("dataset") for r in base_rows}
    held.discard(None)
    held_out = set(recipe.get("refused") or ())
    refused = sorted(d for d in mine | held if dataset_aliases(d) & held_out)
    if refused:
        raise ValueError(
            f"benchmark source(s) of recipe {recipe.get('name')!r}, never "
            f"pretrained on: {refused}"
        )
    held_aliases = {alias for d in held for alias in dataset_aliases(d)}
    twice = sorted(d for d in mine if dataset_aliases(d) & held_aliases)
    if twice:
        raise ValueError(
            f"dataset(s) already in the base: {twice}; a dataset is never stored twice"
        )


# -------------------------------------------------------------------- writing


class _Placer:
    """Puts a bucket's files into the new store: ``zarr.json`` copied, the rest as *link* says."""

    def __init__(self, link: str):
        self.link = link

    def tree(self, src: Path, dst: Path) -> None:
        for dirpath, _, files in os.walk(src):
            target = dst / Path(dirpath).relative_to(src)
            target.mkdir(parents=True, exist_ok=True)
            for name in sorted(files):
                self.file(Path(dirpath) / name, target / name)

    def file(self, src: Path, dst: Path) -> None:
        if src.name == META:  # a new file: attributes set here never reach the source
            shutil.copyfile(src, dst)
        elif self.link == "copy":
            shutil.copy2(src, dst)
        elif self.link == "symlink":
            dst.symlink_to(src.resolve())
        else:
            try:
                os.link(src, dst)
            except OSError as exc:
                if exc.errno not in (
                    errno.EXDEV,
                    errno.ENOTSUP,
                    errno.ENOSYS,
                    errno.EPERM,
                ):
                    raise
                raise ValueError(
                    f"hard links are not possible from {src.parent} to {dst.parent} "
                    f"({exc.strerror or exc}): pass link='symlink' or link='copy'"
                ) from exc


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Columns and rows of a CSV file."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _union(*columns: Sequence[str]) -> list[str]:
    """Every column once, in order of first appearance."""
    return list(dict.fromkeys(c for cols in columns for c in cols))


def _final_check(
    zarr: Any, path: Path, rows: list[dict[str, Any]], n_base: int, window: int
) -> None:
    """Re-open the new store: buckets ``0..n-1``, each new one sound, each base one of its indexed shape."""
    root = zarr.open_group(path, mode="r")
    names = sorted(int(k) for k, _ in root.groups())
    problems = []
    if names != list(range(len(rows))):
        problems.append(f"buckets {names[:5]}... are not 0 to {len(rows) - 1}")
    else:
        for row in rows:
            g = root[str(row["bucket"])]
            shape = (int(row["n_samples"]), window, int(row["n_chans"]))
            if g["data"].shape != shape:  # metadata only: no chunk is read
                problems.append(
                    f"bucket {row['bucket']}: data {g['data'].shape}, index {shape}"
                )
            if row["bucket"] >= n_base:
                problems += bucket_problems(str(row["bucket"]), g, window)
    if problems:
        raise ValueError(
            "the merged store failed its check: " + "; ".join(problems[:10])
        )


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

    def __str__(self) -> str:
        lines = [f"store: {self.store}"]
        if self.n_base_buckets:
            lines.append(
                f"base: {self.n_base_buckets} bucket(s) kept with their numbers"
            )
        lines.append(
            f"new datasets ({len(self.new_datasets)}): {', '.join(self.new_datasets) or '-'}"
        )
        lines.append(
            f"merge: {self.name}: {self.n_buckets} buckets, {self.n_samples} samples, "
            f"{len(self.datasets)} datasets ({len(self.new_datasets)} new); "
            f"link={self.link}; {self.seconds:.0f} s"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------- merge


def merge_parts(
    parts: Sequence[str | Path],
    out: str | Path,
    name: str,
    *,
    base: str | Path | None = None,
    link: str = "hard",
    licences: Mapping[str, str] | None = None,
    overwrite: bool = False,
) -> MergeReport:
    """Merge ordered parts into ``<out>/<name>.zarr`` and its index and manifest CSVs.

    Parts need ``_DONE``, ``recipe.json``, and ``samples.zarr``. A read-only
    *base* keeps its bucket numbers, manifest rows and licences. Refuse
    incompatible recipes, benchmark sources, duplicate datasets and
    overlapping base and output paths.

    *link* is ``hard``, ``symlink`` or ``copy``. Apply *licences* by dataset
    to new buckets and the root index. With *overwrite*, replace the old
    store after the staged store passes validation.
    """
    import zarr  # noqa: PLC0415 (optional dependency)

    t0 = time.monotonic()
    if link not in LINK_MODES:
        raise ValueError(f"link must be one of {LINK_MODES}, got {link!r}")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"a store's name is a plain file name, got {name!r}")
    parts = [Path(p) for p in parts]
    if not parts:
        raise ValueError("a merge needs at least one part")
    missing = [p.name for p in parts if not (p / "_DONE").exists()]
    if missing:
        raise ValueError(
            f"{len(missing)} part(s) without _DONE, convert them first: "
            f"{', '.join(missing[:5])}"
        )
    for part in parts:
        lacking = [f for f in ("recipe.json", PART_STORE) if not (part / f).exists()]
        if lacking:
            raise ValueError(
                f"part {part}: no {', '.join(lacking)} (not a finished part)"
            )
    out = Path(out)
    target, partial = out / f"{name}.zarr", out / f"{name}.zarr.partial"
    base = None if base is None else Path(base)
    if base is not None:
        held = base.resolve()
        for path in (target, partial):
            mine = path.resolve()
            if mine.is_relative_to(held) or held.is_relative_to(mine):
                raise ValueError(
                    f"the new store {target} and the base {base} must lie outside each other"
                )
    if target.exists() and not overwrite:
        raise ValueError(f"{target} exists: pass overwrite=True to replace it")

    sources = [zarr.open_group(p / PART_STORE, mode="r") for p in parts]
    recipe, store_attrs = _part_config(parts, sources)
    window = int(store_attrs["window"])
    base_attrs, base_rows = (
        ({}, []) if base is None else _check_base(base, recipe, store_attrs)
    )
    _check_datasets(sources, recipe, base_attrs, base_rows)
    damaged = [
        f"{p.name}: {m}"
        for p, s in zip(parts, sources)
        for key, group in _groups(s)
        for m in bucket_problems(key, group, window)
    ]
    if damaged:
        raise ValueError(
            f"{len(damaged)} problem(s) in the parts; delete them and convert again: "
            + "; ".join(damaged[:10])
        )

    licences = dict(licences or {})
    out.mkdir(parents=True, exist_ok=True)
    if partial.exists():  # left by an interrupted merge
        shutil.rmtree(partial)
    try:
        store = zarr.open_group(partial, mode="w")
        placer = _Placer(link)
        for row in base_rows:
            placer.tree(base / str(row["bucket"]), partial / str(row["bucket"]))
        rows = list(base_rows)
        manifest_cols, manifest = [], []
        base_manifest = (
            None
            if base is None
            else base.parent / f"{base.name.removesuffix('.zarr')}-manifest.csv"
        )
        if base_manifest is not None and base_manifest.is_file():
            manifest_cols, manifest = _read_csv(base_manifest)
        for part, src in zip(parts, sources):
            remap = {}
            for key, g in _groups(src):
                number = len(rows)
                dataset = g.attrs["dataset"]
                n_samples, _, n_chans = g["data"].shape
                placer.tree(part / PART_STORE / key, partial / str(number))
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
                extra = {"licence": licences[dataset]} if dataset in licences else {}
                store[str(number)].attrs.update(
                    bucket=number, source_shard=part.name, **extra
                )
                remap[int(key)] = number
            cols, part_rows = _read_csv(part / "manifest_part.csv")
            manifest_cols = _union(manifest_cols, cols)
            for r in part_rows:
                old = int(r["big_recording_index"])
                if old not in remap:
                    raise ValueError(
                        f"{part.name}: manifest_part.csv names a bucket {old} it lacks"
                    )
                r["big_recording_index"] = remap[old]
                manifest.append(r)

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
            "local_datasets": [d for d in datasets if is_local_id(d)],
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
        _final_check(zarr, partial, rows, len(base_rows), window)
        with TemporaryDirectory(dir=out) as staging:
            buckets = Path(staging) / f"{name}-buckets.csv"
            sessions = Path(staging) / f"{name}-manifest.csv"
            write_csv(buckets, rows, _union(BUCKET_FIELDS, *(r.keys() for r in rows)))
            write_csv(sessions, manifest, manifest_cols or ["dataset_id", "file"])
            if target.exists():
                shutil.rmtree(target)
            partial.rename(target)
            buckets.replace(out / buckets.name)
            sessions.replace(out / sessions.name)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return MergeReport(
        store=target,
        name=name,
        n_buckets=len(rows),
        n_samples=attrs["n_samples"],
        n_base_buckets=len(base_rows),
        datasets=datasets,
        new_datasets=new_datasets,
        link=link,
        seconds=time.monotonic() - t0,
    )


__all__ = ["LINK_MODES", "MergeReport", "bucket_problems", "merge_parts"]
