# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Convert the recordings of a corpus into training samples, one part per shard.

Each shard covers a dataset or a subset of its subjects.
:meth:`~eegdash.corpus.EEGDashCorpus.convert` writes
``<out>/parts/<dataset>_<kkk>/`` with::

    samples.zarr/<g>/data       (N, window, C) float32, one row per training sample
    samples.zarr/<g>/session    (N,) int32, the session each sample came from
    samples.zarr/<g>/stats      (S, 2, C) float32, mean and std per session
    samples.zarr/<g>/positions  (C, 3) float32, metres
    manifest_part.csv           one row per session written
    summary.json                counts, skipped recordings, dropped channels, the recipe
    recipe.json                 the recipe alone
    _DONE                       written last; a part that has it is never redone

Each group holds sessions with the same sorted channel names. The REVE
recipe (paper section 3.1.1) stores unnormalised microvolts and per-session
statistics for the loader. See :mod:`eegdash.corpus_recipes` for the signal
processing settings. Writing requires Zarr.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Iterator, Sequence

import numpy as np
import pandas as pd

from .const import CORPUS_EEG_EXTENSIONS as PRIMARY_EXT
from .const import LOCAL_DATASET_ID
from .corpus_recipes import HELD_OUT, RECIPES, Recipe, get_recipe
from .logging import logger

PART_STORE = "samples.zarr"
SHARD_SAMPLES = 128  # samples per Zarr shard file: about 130 MB at 129 channels
DEFAULT_SHARD_BYTES = 20 * 1024**3  # raw bytes of one shard
PRIMARY_SUFFIXES = tuple(f"_eeg{ext}" for ext in PRIMARY_EXT)
# the datatype folders and suffixes EEGDash's offline discovery reads by default
DATATYPES = ("eeg", "meg", "ieeg", "nirs", "emg")

BIOSEMI_RING = re.compile(r"([A-H])(?:[1-9]|[12]\d|3[0-2])")
# Guard against 10-10 names that look like individual BioSemi labels.
BIOSEMI_MIN_INNER = 32
BIOSEMI160_MIN_E = 8
BIOSEMI256_MIN_FGH = 4
# P03, P0z: a zero typed for the letter O
ZERO_FOR_O_RE = re.compile(r"^([A-Za-z]+)0(\d+|[zZ])$")
ALIGN_MIN_SHARED = 8  # electrodes an electrodes.tsv must share with the bank
# RMS residual of the fit, metres. A file that projects the electrodes onto a
# unit sphere fits the template head to 16 mm; a mirrored or random file sits
# far above.
ALIGN_MAX_RMS_M = 0.020
FILTER_ONE_CORE_BYTES = 1_000_000_000
# Channel names that are not scalp EEG, never placed from a dataset's
# coordinates. A bare I is an inion electrode.
NON_EEG_RE = re.compile(
    r"(EXG|EOG|HEO|VEO|E[CK]G|EMG|GSR|Erg\d*|Resp|Plet|Pulse|Optic|Temp|Status|Trig"
    r"|Audio|Mastoid|Eye|SpO2|Dia-|\bHR\b"
    r"|^(Empty|M[12]|REF\w*|GND|Ground|MK|\d+|[A-HJ-Z])$)",
    re.IGNORECASE,
)
# A modality prefix some EDF writers put on every label: "EEG Fp1", "EEG-Cz".
EEG_PREFIX_RE = re.compile(r"^EEG[\s_-]+", re.IGNORECASE)
ENTITY_RE = re.compile(r"(?:^|_)(sub|ses)-([^_]+)")


def is_local_id(dataset_id: str) -> bool:
    """Whether *dataset_id* names a local dataset, ``<name>-<version>``.

    Such a dataset is not in the catalogue (a gated one, or the user's own):
    its BIDS tree is read from ``<cache_dir>/<dataset_id>/`` and is never
    queried or downloaded.
    """
    return LOCAL_DATASET_ID.fullmatch(dataset_id) is not None


# --------------------------------------------------------------- position bank


def strip_eeg_prefix(name: str) -> str:
    """``EEG Fp1`` -> ``Fp1``; a name that would become empty is returned unchanged."""
    bare = EEG_PREFIX_RE.sub("", name.strip())
    return bare or name


def zero_for_o(name: str) -> str | None:
    """``P03`` -> ``PO3``, ``P0z`` -> ``POz``; None without a zero after the letters."""
    m = ZERO_FOR_O_RE.match(name)
    return f"{m[1]}O{m[2]}" if m else None


def with_biosemi_templates(
    names: list[str], xyz: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """Add MNE's biosemi160 and biosemi256 templates to a bank.

    They enter as ``biosemi160_A1..E32`` and ``biosemi256_A1..H32`` (metres,
    the frame in which the bank's ``biosemi128_*`` equal MNE's). A bank with
    the 128 cap alone gave rings A-D of a bigger cap the 128 cap's positions.
    Names already present are not added twice.
    """
    import mne  # noqa: PLC0415 (heavy import)

    existing = set(names)
    extra = {}
    for cap in ("biosemi160", "biosemi256"):
        ch_pos = mne.channels.make_standard_montage(cap).get_positions()["ch_pos"]
        extra.update({f"{cap}_{name}": pos for name, pos in ch_pos.items()})
    extra = {name: pos for name, pos in extra.items() if name not in existing}
    if extra:
        xyz = np.concatenate([xyz, list(extra.values())])
    return [*names, *extra], np.asarray(xyz, dtype=np.float32)


class Bank:
    """Electrode name -> 3-D position (metres), with the naming rules of the corpus.

    The rules, applied by :meth:`resolve`:

    - the bank is case-sensitive, but its case-fold duplicates share
      coordinates, so a case-insensitive match is safe;
    - a modality prefix (``EEG Fp1``) is dropped when the bare name fails;
    - bare ``A1..D32`` are 10-20 names, but 32 or more of them are the rings
      of a BioSemi cap: ``biosemi128_*``, or ``biosemi160_*`` / ``biosemi256_*``
      when the outer rings are there;
    - a zero typed for the letter O (``P03``) is tried last;
    - the same electrode twice (``Cz`` and ``CZ``) is kept once.
    """

    def __init__(self, names: Sequence[str], xyz: np.ndarray):
        xyz = np.asarray(xyz, dtype=np.float32)
        if len(names) != len(xyz) or xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("a position bank needs one (x, y, z) per name")
        self.names = list(names)
        self.xyz = xyz
        self.exact = {n: i for i, n in enumerate(self.names)}
        self.fold: dict[str, int] = {}
        for i, n in enumerate(self.names):
            self.fold.setdefault(n.casefold(), i)

    @classmethod
    def from_braindecode(cls) -> Bank:
        """REVE's public position bank, through braindecode's cached copy."""
        from braindecode.models.reve import RevePositionBank  # noqa: PLC0415

        bank = RevePositionBank()
        return cls(
            *with_biosemi_templates(
                list(bank.position_names), bank.embedding.detach().cpu().numpy()
            )
        )

    @classmethod
    def from_json(cls, path: str | Path) -> Bank:
        """A ``{name: [x, y, z]}`` file in metres, plus the BioSemi templates."""
        d = json.loads(Path(path).read_text())
        return cls(
            *with_biosemi_templates(
                list(d), np.array(list(d.values()), dtype=np.float32)
            )
        )

    def lookup(self, name: str) -> int | None:
        """Row of *name*, exact spelling first, then ignoring case."""
        i = self.exact.get(name)
        return i if i is not None else self.fold.get(name.casefold())

    def resolve(self, ch_names: list[str]) -> tuple[list[int], list[str], list[str]]:
        """Return (indices kept, their bank names in the same order, names dropped)."""
        rings = [BIOSEMI_RING.fullmatch(name) for name in ch_names]
        counts = Counter(match[1] for match in rings if match)
        cap = None
        if sum(counts[r] for r in "ABCD") >= BIOSEMI_MIN_INNER:
            if sum(counts[r] for r in "FGH") >= BIOSEMI256_MIN_FGH:
                cap = "biosemi256"
            elif counts["E"] >= BIOSEMI160_MIN_E:
                cap = "biosemi160"
            else:
                cap = "biosemi128"
        kept, canonical, dropped, seen = [], [], [], set()
        for i, (name, ring) in enumerate(zip(ch_names, rings)):
            candidates = [name, strip_eeg_prefix(name)]
            candidates.extend(o for o in map(zero_for_o, tuple(candidates)) if o)
            if cap == "biosemi128" and ring and ring[1] in "ABCD":
                candidates.insert(0, f"{cap}_{name}")
            elif cap in ("biosemi160", "biosemi256") and ring:
                candidates = [
                    f"{cap}_{name}"
                ]  # never borrow a smaller cap's coordinates
            hits = (self.lookup(candidate) for candidate in candidates)
            hit = next((h for h in hits if h is not None), None)
            # an unknown name, or the same electrode twice (Cz and CZ)
            if hit is None or self.names[hit].casefold() in seen:
                dropped.append(name)
                continue
            seen.add(self.names[hit].casefold())
            kept.append(i)
            canonical.append(self.names[hit])
        return kept, canonical, dropped

    def positions(self, canonical: list[str]) -> np.ndarray:
        """The (C, 3) positions of bank names, in the order given."""
        return np.stack([self.xyz[self.exact[n]] for n in canonical]).astype(np.float32)


# ------------------------------------------------- positions from the dataset


def find_electrodes_tsv(root: Path, relpath: str) -> Path | None:
    """Pick the nearest electrodes.tsv using the corpus recipe's tie-breaks.

    Prefer matching subject/session labels, then a file without ``space-``.
    """
    root = Path(root)
    rec = root / relpath
    ents = dict(ENTITY_RE.findall(rec.name))
    for d in rec.parents:
        if d == root or root not in d.parents:
            break
        ranked = []
        for f in sorted(d.glob("*_electrodes.tsv")):
            fe = dict(ENTITY_RE.findall(f.name))
            if "sub" in fe and "sub" in ents and fe["sub"] != ents["sub"]:
                continue
            mismatch = not all(ents.get(k) == v for k, v in fe.items())
            ranked.append((mismatch, "space-" in f.name, f.name, f))
        if ranked:
            return min(ranked)[-1]
    return None


def read_electrodes_tsv(path: Path) -> dict[str, np.ndarray]:
    """Name -> (x, y, z) in the file's own units and frame.

    Rows with n/a or all-zero coordinates are skipped (some datasets write
    0 0 0 for an electrode they did not digitise). The first of two spellings
    wins.
    """
    out: dict[str, np.ndarray] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            try:
                xyz = np.array([float(row[k]) for k in ("x", "y", "z")])
            except (KeyError, TypeError, ValueError):
                continue
            name = str(row.get("name") or "").strip()
            if name and np.all(np.isfinite(xyz)) and np.any(xyz != 0):
                out.setdefault(name, xyz)
    return out


def similarity_fit(
    src: np.ndarray, dst: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Scale s, rotation R, translation t minimising ``|dst - (s R src + t)|^2``.

    Umeyama (1991). R is a proper rotation (det +1): a mirrored file must fail
    the residual test, not be silently flipped.
    """
    mu_s, mu_d = src.mean(0), dst.mean(0)
    x, y = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(y.T @ x / len(src))
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1
    r = u @ np.diag(sign) @ vt
    var = (x**2).sum() / len(src)
    s = float((d * sign).sum() / var) if var > 0 else 0.0
    return s, r, mu_d - s * r @ mu_s


def _tsv_name(name: str, coords: dict, folded: dict[str, str]) -> str | None:
    """The spelling of *name* in an electrodes.tsv, with or without its EEG prefix."""
    for c in dict.fromkeys((name, strip_eeg_prefix(name))):
        if c in coords:
            return c
        if c.casefold() in folded:
            return folded[c.casefold()]
    return None


def dataset_positions(
    path: Path, names: list[str], kept: list[int], canonical: list[str], bank: Bank
) -> tuple[list[int], list[str], np.ndarray, float | None]:
    """Align otherwise unknown electrodes to the bank by a similarity transform.

    Fit on resolved channels. Return indices, original names, (k, 3) positions
    in bank-frame metres, and RMS error in metres (None before fitting). A fit
    needs ``ALIGN_MIN_SHARED`` common channels and RMS at most ``ALIGN_MAX_RMS_M``.
    """
    none = ([], [], np.zeros((0, 3), dtype=np.float32))
    try:
        coords = read_electrodes_tsv(path)
    except (OSError, UnicodeDecodeError, csv.Error):
        return (*none, None)
    folded: dict[str, str] = {}
    for k in coords:
        folded.setdefault(k.casefold(), k)
    pairs = []
    for i, c in zip(kept, canonical):
        k = _tsv_name(names[i], coords, folded)
        if k:
            pairs.append((coords[k], bank.xyz[bank.exact[c]]))
    if len(pairs) < ALIGN_MIN_SHARED:
        return (*none, None)
    src = np.array([p[0] for p in pairs])
    dst = np.array([p[1] for p in pairs], dtype=np.float64)
    s, r, t = similarity_fit(src, dst)
    rms = float(np.sqrt(((s * src @ r.T + t - dst) ** 2).sum(1).mean()))
    if not np.isfinite(rms) or s <= 0 or rms > ALIGN_MAX_RMS_M:
        return (*none, rms)
    taken = {c.casefold() for c in canonical}
    idx, out, pos = [], [], []
    keep = set(kept)
    for i, n in enumerate(names):
        # an electrode the bank knows (a duplicate, or a ring label of a cap
        # the bank lacks) is not re-placed
        if (
            i in keep
            or NON_EEG_RE.search(n.strip())
            or bank.lookup(n) is not None
            or bank.lookup(strip_eeg_prefix(n)) is not None
        ):
            continue
        k = _tsv_name(n, coords, folded)
        if k is None or k.casefold() in taken:
            continue
        taken.add(k.casefold())
        idx.append(i)
        out.append(k)
        pos.append(s * r @ coords[k] + t)
    if not idx:
        return (*none, rms)
    return idx, out, np.array(pos, dtype=np.float32), rms


# -------------------------------------------------------------- preprocessing


@dataclass
class Prepared:
    """One recording after the recipe."""

    data: np.ndarray  # (T, C) float32, channels in sorted name order
    names: list[str]
    dropped: list[str]
    sfreq_native: float
    positions: np.ndarray  # (C, 3) metres, same order as names
    typed_from_names: bool = False  # channel types came from the bank, not the file
    aligned: list[str] = field(default_factory=list)  # placed from electrodes.tsv


@dataclass
class Skipped:
    """A recording the recipe leaves out, and why."""

    reason: str
    detail: str = ""


def preprocess_recording(
    raw: Any,
    bank: Bank,
    recipe: Recipe = RECIPES["reve"],
    *,
    n_jobs: int = 1,
    electrodes: Path | None = None,
) -> Prepared | Skipped:
    """Apply *recipe* to one MNE ``Raw`` (not yet loaded).

    EEG channels only, those with a position (the bank, then *electrodes*, the
    recording's ``*_electrodes.tsv``: see :func:`dataset_positions`), band-pass,
    resample, microvolts, float32.
    """
    sfreq = float(raw.info["sfreq"])
    if sfreq < recipe.sfreq - 1e-6:
        return Skipped(f"sfreq_lt_{recipe.sfreq}", f"{sfreq:g} Hz")
    if raw.n_times / sfreq <= recipe.window / recipe.sfreq:
        return Skipped("too_short", f"{raw.n_times / sfreq:.1f} s")
    types = raw.get_channel_types()
    eeg = [n for n, t in zip(raw.ch_names, types) if t == "eeg"]
    # An untyped channels.tsv can leave every channel "misc"; resolve by name.
    typed_from_names = not eeg
    eeg = eeg or raw.ch_names
    kept, canonical, dropped = bank.resolve(eeg)
    if typed_from_names and not kept:
        return Skipped(
            "no_eeg", "no EEG-typed channels and no name resolves in the position bank"
        )
    if len(kept) < recipe.min_channels:
        return Skipped(
            f"lt{recipe.min_channels}_resolvable", f"{len(kept)} of {len(eeg)}"
        )
    a_idx, a_names, a_pos = [], [], np.zeros((0, 3), dtype=np.float32)
    if electrodes is not None and dropped:
        a_idx, a_names, a_pos, _ = dataset_positions(
            Path(electrodes), eeg, kept, canonical, bank
        )
        placed = {eeg[i] for i in a_idx}
        dropped = [n for n in dropped if n not in placed]
    idx, canonical = kept + a_idx, canonical + a_names
    pos = np.concatenate([bank.positions(canonical[: len(kept)]), a_pos])
    order = np.argsort(canonical)
    raw = raw.copy().pick([eeg[idx[i]] for i in order]).load_data(verbose="ERROR")
    if typed_from_names:  # MNE filters "data" channels only
        raw.set_channel_types({n: "eeg" for n in raw.ch_names}, verbose="ERROR")
    n_bytes = (
        len(raw.ch_names) * raw.n_times * 8
    )  # joblib copies float64 data per worker
    jobs = 1 if n_bytes > FILTER_ONE_CORE_BYTES else max(1, n_jobs)
    raw.filter(
        recipe.l_freq,
        min(recipe.h_freq, recipe.h_freq_max_ratio * sfreq),
        n_jobs=jobs,
        verbose="ERROR",
    )
    if abs(sfreq - recipe.sfreq) > 1e-6:
        raw.resample(
            recipe.sfreq, method=recipe.resample_method, n_jobs=jobs, verbose="ERROR"
        )
    data = raw.get_data(units=recipe.units).T  # (T, C)
    return Prepared(
        np.ascontiguousarray(data, dtype="<f4"),
        [canonical[i] for i in order],
        dropped,
        sfreq,
        typed_from_names=typed_from_names,
        positions=np.ascontiguousarray(pos[order], dtype=np.float32),
        aligned=sorted(a_names),
    )


# --------------------------------------------------------------------- writer


def sample_offsets(n_times: int, window: int = RECIPES["reve"].window) -> np.ndarray:
    """Start of every training sample in a session of *n_times* timesteps.

    As REVE's loader cuts them: ``np.arange(start, end - window, window)``.
    The exclusive end means a session of exactly ``k * window`` timesteps
    yields ``k - 1`` samples. Reproduced on purpose, so a store holds
    precisely the samples REVE trains on.
    """
    return np.arange(0, n_times - window, window)


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Write *rows* with *fields* as the header."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@dataclass
class ZarrGroup:
    """One channel set of a part while it is written."""

    index: int
    names: list[str]
    data: Any  # the zarr array (N, window, C)
    positions: np.ndarray  # (C, 3) metres, of the group's first session
    pending: list = field(default_factory=list)  # blocks not yet written
    stats: list = field(default_factory=list)  # (2, C) per session
    sessions: list = field(default_factory=list)  # provenance per session


class ZarrGroupWriter:
    """Stream sessions into one part: a Zarr store of samples, a group per channel set.

    One chunk per sample, ``SHARD_SAMPLES`` chunks to a file. Positions are
    those of a group's first session: a bank name has one position; a name
    placed from an electrodes.tsv may differ by a few millimetres between the
    subjects of one shard, and the first wins.
    """

    def __init__(self, out: Path, dataset: str, recipe: Recipe, compress: bool = True):
        import zarr  # noqa: PLC0415 (optional dependency)
        from zarr.codecs import BloscCodec  # noqa: PLC0415

        self.out, self.dataset, self.recipe = Path(out), dataset, recipe
        self.out.mkdir(parents=True, exist_ok=True)
        self.root = zarr.open_group(self.out / PART_STORE, mode="w")
        self.root.attrs.update(
            format="reve-samples",
            version=1,
            sfreq=recipe.sfreq,
            window=recipe.window,
            units=recipe.units,
            band_pass_hz=[recipe.l_freq, recipe.h_freq],
            dataset=dataset,
            recipe=recipe.to_dict(),
        )
        self.compressors = (
            BloscCodec(cname="zstd", clevel=5, shuffle="shuffle") if compress else None
        )
        self.groups: dict[tuple, ZarrGroup] = {}
        self.manifest: list[dict] = []

    def _group(self, prep: Prepared) -> ZarrGroup:
        key = tuple(prep.names)
        if key not in self.groups:
            idx, n_chans, window = len(self.groups), len(prep.names), self.recipe.window
            data = self.root.create_group(str(idx)).create_array(
                "data",
                shape=(0, window, n_chans),
                chunks=(1, window, n_chans),
                shards=(SHARD_SAMPLES, window, n_chans),
                dtype="float32",
                compressors=self.compressors,
            )
            self.groups[key] = ZarrGroup(idx, list(prep.names), data, prep.positions)
        return self.groups[key]

    def _flush(self, grp: ZarrGroup, final: bool = False) -> None:
        """Write pending samples in whole shards, a partial one only at the end."""
        pending = sum(map(len, grp.pending))
        n = pending if final else pending // SHARD_SAMPLES * SHARD_SAMPLES
        if not n:
            return
        block = np.concatenate(grp.pending)
        grp.data.append(block[:n])
        grp.pending = [block[n:].copy()] if n < pending else []

    def append(self, prep: Prepared, file: str, meta: dict) -> int:
        """Add one session; returns its group's index."""
        n_times, n_chans = prep.data.shape
        window = self.recipe.window
        if n_times <= window:  # the loader drops it: stats rows would misalign
            raise ValueError(f"session {file} has {n_times} <= {window} timesteps")
        grp = self._group(prep)
        s = len(grp.sessions)
        n = len(sample_offsets(n_times, window))
        # offsets are 0, window, 2 * window, ... so this is exact
        samples = prep.data[: n * window].reshape(n, window, n_chans)
        first = grp.data.shape[0] + sum(map(len, grp.pending))
        grp.pending.append(samples)
        # over the whole session, not only its samples
        grp.stats.append(np.stack([prep.data.mean(0), prep.data.std(0)]).astype("<f4"))
        grp.sessions.append(
            dict(file=file, duration=n_times, n_samples=n, first_sample=first)
        )
        self.manifest.append(
            dict(
                dataset_id=self.dataset,
                file=file,
                big_recording_index=grp.index,
                session_index=s,
                n_chans=n_chans,
                duration_s=round(n_times / self.recipe.sfreq, 2),
                sfreq_native=prep.sfreq_native,
                n_dropped_no_position=len(prep.dropped),
                n_positions_aligned=len(prep.aligned),
                n_samples=n,
                **meta,
            )
        )
        self._flush(grp)
        return grp.index

    def finalize(self, summary: dict) -> None:
        """Write what is pending, the side files and, last, ``_DONE``."""
        groups = self.groups.values()
        for grp in groups:
            self._flush(grp, final=True)
            g = self.root[str(grp.index)]
            g.create_array(
                "session",
                data=np.repeat(
                    np.arange(len(grp.sessions), dtype=np.int32),
                    [session["n_samples"] for session in grp.sessions],
                ),
            )
            g.create_array("stats", data=np.stack(grp.stats))
            g.create_array("positions", data=grp.positions)
            g.attrs.update(
                channels=grp.names, dataset=self.dataset, sessions=grp.sessions
            )
        fields = (
            list(self.manifest[0].keys()) if self.manifest else ["dataset_id", "file"]
        )
        write_csv(self.out / "manifest_part.csv", self.manifest, fields)
        sfreq, window = self.recipe.sfreq, self.recipe.window
        timesteps = sum(s["duration"] for g in groups for s in g.sessions)
        n_samples = sum(g.data.shape[0] for g in groups)
        summary.update(
            format="zarr",
            n_big_recordings=len(groups),
            n_sessions=sum(len(g.sessions) for g in groups),
            n_samples=n_samples,
            hours_written=round(timesteps / sfreq / 3600, 3),
            hours_in_samples=round(n_samples * window / sfreq / 3600, 3),
            recipe=self.recipe.to_dict(),
        )
        (self.out / "summary.json").write_text(
            json.dumps(summary, indent=1, default=str)
        )
        (self.out / "recipe.json").write_text(
            json.dumps(summary["recipe"], indent=1) + "\n"
        )
        (self.out / "_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# -------------------------------------------------------------------- records


LOCAL_SCAN_THREADS = 16  # file lookups at a time when a local tree is scanned


def _subject_bytes_of(d: Path) -> tuple[str, int] | None:
    """One subject folder: its label and the bytes of its EEG folders, when it holds a recording."""
    files = [p for p in d.glob("**/eeg/*") if p.is_file()]
    if any(p.name.endswith(PRIMARY_SUFFIXES) for p in files):
        return d.name[4:], sum(p.stat().st_size for p in files)
    return None


def local_subjects(root: Path, n_jobs: int = LOCAL_SCAN_THREADS) -> dict[str, int]:
    """Count EEG-folder bytes per subject with a recording.

    Use *n_jobs* to parallelize symlink target lookups on shared storage.
    """
    dirs = sorted(Path(root).glob("sub-*"))
    with ThreadPoolExecutor(max_workers=max(1, n_jobs)) as pool:
        return dict(found for found in pool.map(_subject_bytes_of, dirs) if found)


def recording_paths(
    root: Path, subjects: Sequence[str] | None = None, *, eeg_only: bool = False
) -> Iterator[Path]:
    """List BIDS recordings under the requested subjects without resolving symlinks."""
    from mne_bids.config import ALLOWED_DATATYPE_EXTENSIONS  # noqa: PLC0415

    extensions = {e for d in DATATYPES for e in ALLOWED_DATATYPE_EXTENSIONS.get(d, [])}
    folders = (
        [root / f"sub-{subject}" for subject in subjects]
        if subjects
        else sorted(root.glob("sub-*"))
    )
    for folder in folders:
        if eeg_only:
            yield from (
                p
                for p in sorted(folder.glob("**/eeg/*_eeg.*"))
                if p.suffix in PRIMARY_EXT
            )
            continue
        for datatype in DATATYPES:
            for path in folder.glob(f"**/{datatype}/*"):
                suffix = path.name.split(".")[0].rsplit("_", 1)[-1]
                if suffix in DATATYPES and path.suffix.lower() in extensions:
                    yield path


def record_file(rec: Any) -> str:
    """The path of a record inside its dataset."""
    if isinstance(rec, str):
        return rec
    r = rec.record
    return str(r.get("bids_relpath") or r.get("bidspath") or r.get("data_name") or "?")


def _record_order(rec: Any) -> tuple[str, ...]:
    d = rec.description
    keys = tuple(str(d.get(k) or "") for k in ("subject", "session", "run"))
    return (*keys, record_file(rec))


def discover_records(
    cache_dir: Path, folder: str, subjects: Sequence[str] | None
) -> list[Any]:
    """The recordings of a dataset in the cache, offline, in a fixed order.

    The files are listed per subject and handed to
    :class:`~eegdash.EEGDashDataset` as records, the same record its offline
    discovery builds, so each is read by the same loader.
    """
    from mne_bids import get_entities_from_fname  # noqa: PLC0415

    from .dataset import EEGDashDataset  # noqa: PLC0415 (heavy import)
    from .schemas import create_record  # noqa: PLC0415

    # resolved: the loader reads sidecars against the real folder
    root = (Path(cache_dir) / folder).resolve()
    records = []
    names = {"sub": "subject", "ses": "session", "acq": "acquisition"}
    for path in sorted(set(recording_paths(root, subjects))):
        name = path.name
        entities = get_entities_from_fname(name, on_error="ignore")
        # MNE-BIDS trims values containing extra hyphens. Keep deposited labels.
        for piece in name.split(".")[0].split("_")[:-1]:
            key, _, label = piece.partition("-")
            if "-" in label:
                entities[names.get(key, key)] = label
        records.append(
            create_record(
                dataset=root.name,
                storage_base=str(root),
                bids_relpath=path.relative_to(root).as_posix(),
                subject=entities["subject"],
                session=entities["session"],
                task=entities["task"],
                run=entities["run"],
                acquisition=entities["acquisition"],
                dep_keys=[],
                datatype=path.parent.name,
                suffix=name.split(".")[0].rsplit("_", 1)[-1],
                storage_backend="local",
            )
        )
    if not records:
        return []
    dataset = EEGDashDataset(
        cache_dir=str(root.parent),
        dataset=root.name,
        records=records,
        download=False,
        n_jobs=1,
    )
    return sorted(dataset.datasets, key=_record_order)


def keep_listed(
    recs: Sequence[Any], files: Collection[str] | None
) -> tuple[list[Any], list[dict]]:
    """Split *recs* into the recordings to convert and those left out, with the reason.

    A recording is a dataset's own only under a subject folder of its root:
    ``sourcedata/`` holds the files a dataset was made from (the same signal a
    second time), ``derivatives/`` what was computed from it. When *files* is
    given (the recordings the catalogue or a shipped file list names), a file on
    disk that is not in it is left out too: a cache keeps a file after the
    archive renames it, and both names would be converted.
    """
    kept, left = [], []
    for rec in recs:
        file = record_file(rec)
        top = file.split("/")[0]
        if not top.startswith("sub-"):
            left.append(dict(file=file, reason="outside_subject_folders", detail=top))
        elif files is not None and file not in files:
            left.append(dict(file=file, reason="not_in_file_list", detail=""))
        else:
            kept.append(rec)
    return kept, left


# ---------------------------------------------------------------------- shard


@dataclass(frozen=True)
class Shard:
    """One part to convert: a dataset, or some of its subjects."""

    dataset_id: str
    index: int
    subjects: tuple[str, ...]
    n_bytes: int = 0

    @property
    def name(self) -> str:
        """The part's folder name, ``<dataset>_<kkk>``."""
        return f"{self.dataset_id}_{self.index:03d}"


def plan_shards(
    dataset_id: str, subject_bytes: dict[str, int], max_bytes: int
) -> list[Shard]:
    """Pack the subjects of a dataset, in sorted order, into shards of at most *max_bytes*.

    A subject larger than *max_bytes* is a shard of its own. The plan depends
    only on its arguments, so every process computes the same one.
    """
    shards: list[Shard] = []
    current: list[str] = []
    size = 0
    for subject in sorted(subject_bytes):
        n = subject_bytes[subject]
        if current and size + n > max_bytes:
            shards.append(Shard(dataset_id, len(shards), tuple(current), size))
            current, size = [], 0
        current.append(subject)
        size += n
    if current:
        shards.append(Shard(dataset_id, len(shards), tuple(current), size))
    return shards


def finished_part(
    out: Path, dataset: str, subjects: Sequence[str] | None, recipe: Recipe
) -> dict | None:
    """Return a completed part only when it matches the requested conversion."""
    if not (out / "_DONE").exists():
        return None
    summary = json.loads((out / "summary.json").read_text())
    if (
        summary.get("recipe") != recipe.to_dict()
        or summary.get("dataset") != dataset
        or summary.get("subjects") != (list(subjects) if subjects else None)
    ):
        raise ValueError(
            f"{out}: finished part has a different recipe or dataset selection; "
            "use a fresh output directory"
        )
    return summary


def convert_shard(
    dataset: str,
    subjects: Sequence[str] | None,
    root: Path,
    out: Path,
    *,
    recipe: str | Recipe = "reve",
    bank: Bank | None = None,
    n_jobs: int = 1,
    compress: bool = True,
    files: Collection[str] | None = None,
) -> dict:
    """Convert selected *subjects* from the BIDS tree *root* and return the summary.

    With no *subjects*, visit every subject. Reuse *out* when it has
    ``_DONE`` and rebuild it otherwise. Local ids use MNE-BIDS
    directly and catalogue ids use EEGDash's offline reader.

    *recipe* defines preprocessing and *bank* defaults to REVE's public
    positions. *n_jobs* controls filter and resampling workers. *compress*
    enables Blosc-zstd. *files* restricts conversion to listed relative
    paths, with exclusions recorded in the summary.
    """
    from mne_bids import get_bids_path_from_fname, read_raw_bids  # noqa: PLC0415

    from .io import tolerant  # noqa: PLC0415

    recipe = get_recipe(recipe)
    if recipe.refuses(dataset):
        raise ValueError(
            f"{dataset} is a benchmark source of recipe {recipe.name!r} "
            "and must not be pretrained on"
        )
    root, out = Path(root), Path(out)
    if (summary := finished_part(out, dataset, subjects, recipe)) is not None:
        return summary
    if out.exists():  # no _DONE: an interrupted run
        shutil.rmtree(out)
    t0 = time.time()
    bank = bank or Bank.from_braindecode()
    if is_local_id(dataset):
        recs = [
            path.relative_to(root).as_posix()
            for path in recording_paths(root, subjects, eeg_only=True)
        ]
    else:
        recs = discover_records(root.parent, root.name, subjects)
    if not recs:
        raise ValueError(
            f"no recordings found for {dataset} subjects={subjects or 'all'} under {root}"
        )
    recs, skipped = keep_listed(recs, files)
    n_left_out = len(skipped)
    if files is not None and subjects:  # a listed recording the disk does not hold
        on_disk = {record_file(r) for r in recs}
        mine = tuple(f"sub-{s}/" for s in subjects)
        skipped += [
            dict(file=f, reason="not_on_disk", detail="")
            for f in sorted(files)
            if f.startswith(mine) and f not in on_disk
        ]
    if skipped:
        reasons = dict(Counter(s["reason"] for s in skipped))
        logger.warning(
            "%s: %d recording(s) left out: %s", dataset, len(skipped), reasons
        )
    logger.info("%s subjects=%s: %d recordings", dataset, subjects or "all", len(recs))

    writer = ZarrGroupWriter(out, dataset, recipe, compress)
    dropped_names: Counter = Counter()
    aligned_names: Counter = Counter()
    sfreqs: Counter = Counter()
    n_typed_from_names = 0
    for k, rec in enumerate(recs, 1):
        file = record_file(rec)
        try:
            if isinstance(rec, str):
                electrodes = find_electrodes_tsv(root, rec)
                bids_path = get_bids_path_from_fname(root / rec, check=False).update(
                    root=root
                )
                with tolerant():
                    raw = read_raw_bids(
                        bids_path, verbose="ERROR", on_ch_mismatch="rename"
                    )
                description = bids_path.entities
            else:
                relpath = rec.record.get("bids_relpath")
                electrodes = (
                    find_electrodes_tsv(rec.bids_root or root, relpath)
                    if relpath
                    else None
                )
                raw, description = rec.raw, rec.description
            res = preprocess_recording(
                raw, bank, recipe, n_jobs=n_jobs, electrodes=electrodes
            )
        except Exception as err:  # keep the shard going; the summary lists it
            res = Skipped("load_error", f"{err.__class__.__name__}: {err}"[:300])
        finally:
            if not isinstance(rec, str):
                rec.raw = None  # EEGDash retains embedded EEGLAB samples in memory
            raw = None
        if isinstance(res, Skipped):
            skipped.append(dict(file=file, reason=res.reason, detail=res.detail))
            logger.info("%s skipped: %s (%s)", file, res.reason, res.detail)
            continue
        sfreqs[str(int(res.sfreq_native))] += 1
        dropped_names.update(res.dropped)
        aligned_names.update(res.aligned)
        n_typed_from_names += res.typed_from_names
        meta = {
            key: "" if description.get(key) is None else str(description[key])
            for key in ("subject", "session", "run", "task")
        }
        g = writer.append(res, file, meta)
        logger.info("[%d/%d] %s -> group %d", k, len(recs), file, g)

    summary = dict(
        dataset=dataset,
        subjects=list(subjects) if subjects else None,
        offline=True,
        n_records_seen=len(recs) + n_left_out,
        n_records_typed_from_names=n_typed_from_names,
        skipped=skipped,
        skipped_by_reason=dict(Counter(s["reason"] for s in skipped)),
        channels_dropped_no_position=dict(dropped_names.most_common()),
        channels_aligned_from_dataset=dict(aligned_names.most_common()),
        sfreq_native_hist=dict(sfreqs),
        elapsed_s=round(time.time() - t0, 1),
    )
    writer.finalize(summary)
    return summary


# --------------------------------------------------------------------- report


@dataclass
class ShardReport:
    """What :meth:`EEGDashCorpus.convert` did with one shard."""

    shard: str
    dataset_id: str
    state: str = "problem"  # converted, done (already there), problem
    summary: dict[str, Any] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def row(self) -> dict[str, Any]:
        s = self.summary
        return {
            "shard": self.shard,
            "state": self.state,
            "recordings": s.get("n_records_seen", 0),
            "sessions": s.get("n_sessions", 0),
            "skipped": len(s.get("skipped", [])),
            "groups": s.get("n_big_recordings", 0),
            "samples": s.get("n_samples", 0),
            "hours": s.get("hours_written", 0.0),
        }


@dataclass
class ConvertReport:
    """The result of :meth:`EEGDashCorpus.convert`."""

    shards: list[ShardReport] = field(default_factory=list)
    seconds: float = 0.0
    action: str = "convert"

    @property
    def problems(self) -> list[str]:
        return [f"{s.shard}: {p}" for s in self.shards for p in s.problems]

    @property
    def ok(self) -> bool:
        """Every shard converted, now or before, and none without a session."""
        return all(s.ok for s in self.shards)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "ok": self.ok,
            "seconds": round(self.seconds, 1),
            "shards": [
                {
                    **s.row(),
                    "dataset_id": s.dataset_id,
                    "problems": s.problems,
                    "skipped_by_reason": s.summary.get("skipped_by_reason", {}),
                }
                for s in self.shards
            ],
        }

    def __str__(self) -> str:
        rows = [s.row() for s in self.shards]
        lines = [pd.DataFrame(rows).to_string(index=False)] if rows else []
        total = {k: sum(r[k] for r in rows) for k in ("sessions", "samples", "hours")}
        return "\n".join(
            [
                *lines,
                *(f"PROBLEM {p}" for p in self.problems),
                f"{self.action}: {len(rows)} shard(s), {total['sessions']} sessions, "
                f"{total['samples']} samples, {total['hours']:.1f} h; "
                f"{len(self.problems)} problem(s); {self.seconds:.0f} s",
            ]
        )


def shard_report(shard: Shard, state: str, summary: dict) -> ShardReport:
    """A :class:`ShardReport` from a part's summary; a part without a session is a problem."""
    rep = ShardReport(shard.name, shard.dataset_id, state, summary)
    if not summary.get("n_sessions"):
        why = summary.get("skipped_by_reason") or "no recording found"
        rep.problems.append(f"no session written: {why}")
    return rep


__all__ = [
    "Bank",
    "ConvertReport",
    "HELD_OUT",
    "Recipe",
    "RECIPES",
    "Shard",
    "ShardReport",
    "convert_shard",
    "get_recipe",
    "is_local_id",
    "keep_listed",
    "plan_shards",
    "preprocess_recording",
    "sample_offsets",
]
