"""Convert one dataset's subject shard to REVE Zarr v3 training samples (in EEGDash since the corpus work came home).

Each bucket groups sessions by sorted channel names and stores samples,
positions in metres, and per-session statistics in microvolts. The writer
keeps REVE's exclusive window end and stores the signal before normalisation.
Publish the finished parts with :func:`eegdash.corpus_merge.merge_parts`.
The public entry point is :func:`convert_shard`; the CLI lives in scripts.
The recipe is ``eegdash/corpora/<name>.json``, named by the environment variable
EEGDASH_CORPUS_RECIPE (default ``reve-v1``), read once at import.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eegdash.const import CORPUS_EEG_EXTENSIONS as PRIMARY_EXT
from eegdash.const import LOCAL_DATASET_ID
from eegdash.corpus_merge import HELD_OUT, PART_STORE, RECIPE, dataset_family, write_csv
from eegdash.dataset.bids_dataset import glob_dir
from eegdash.io.bids import events_column, events_in_ms

SFREQ, WINDOW = RECIPE["sfreq"], RECIPE["window"]
L_FREQ, H_FREQ = RECIPE["l_freq"], RECIPE["h_freq"]
MIN_RESOLVABLE = RECIPE["min_channels"]
MIN_SFREQ = RECIPE.get(
    "min_sfreq", SFREQ
)  # a slower recording is upsampled; below it, skipped
KEEP_LAST = RECIPE.get(
    "keep_last_window", False
)  # the last partial window zero-padded, its length stored
INCLUSIVE_END = RECIPE.get(
    "inclusive_end", False
)  # a window that ends exactly at the recording's end kept (neuralset's count)
MIN_SECONDS = RECIPE.get(
    "min_seconds", WINDOW / SFREQ
)  # a recording this long or shorter is skipped
# A flat channel keeps a residue of SD 1e-21 to 3e-11 µV (consistent with the band-pass
# of a constant channel). REVE adds 1e-10 to the SD only when some channel's SD is exactly
# 0, so it divides the residue by its own SD, into unit-variance noise. No SD of the
# census's 89-dataset store lies between 1e-10 and 1e-5 µV; the reader's sd_floor is
# also 1e-6. A channel at or below it is stored as zeros.
FLAT_SD_UV = 1e-6
BIOSEMI_RE = re.compile(r"[A-D]([1-9]|[12]\d|3[0-2])")  # A1..D32
RING_E_RE = re.compile(
    r"E([1-9]|[12]\d|3[0-2])"
)  # E1..E32: the fifth ring of a BioSemi-160 or -256 cap (and GSN's first 32 names)
RING_FGH_RE = re.compile(
    r"[F-H]([1-9]|[12]\d|3[0-2])"
)  # F1..H32: the three outer rings of a BioSemi-256 cap
RING_EH_RE = re.compile(r"[E-H]([1-9]|[12]\d|3[0-2])")
# A 256 cap needs many outer labels, not just some: a 10-10 cap has F1..F10 beside C1..C6, a BioSemi-160 cap one ring E.
BIOSEMI_MIN_INNER = 32  # >= 32 labels from rings A-D: a BioSemi cap (a 10-10 cap has at most A1, A2 and C1..C6)
BIOSEMI256_MIN_FGH = 4  # then any real presence of rings F-H makes it a 256 cap (bad channels removed per recording: ds003004)
BIOSEMI160_MIN_E = 8  # else a ring E makes it a 160 cap; else the 128 cap
ZERO_FOR_O_RE = re.compile(
    r"^([A-Za-z]+)0(\d+|[zZ])$"
)  # P03, P0z: a zero typed for O (SparrKULee, 42 of 659 files)
ALIGN_MIN_SHARED = 8  # electrodes a dataset's electrodes.tsv must share with the bank before it is fitted
ALIGN_MAX_RMS_M = 0.020  # RMS residual of that fit over the shared electrodes, metres; above it the file is not used. 20 mm, not
# 10: a file that projects the electrodes onto a unit sphere (EEGLAB's export, ds002680) fits the template head to 16 mm, about
# the spread of real 10-20 positions between people; a mirrored or random file sits far above (2026-10-18)
FILTER_ONE_CORE_BYTES = 1_000_000_000  # a recording larger than this in memory is filtered on one core (filter_jobs)


def filter_jobs(n_bytes: int, n_jobs: int) -> int:
    """MNE's filter and resample hand the channels to joblib workers, each with its own copy of the data: a 3 GB
    recording (ds005697: 64 channels, 1.7 h at 1,000 Hz, float64) on ten cores is 30 GB and was killed in a 19 GB job
    (rc=137, 2026-10-18). Above FILTER_ONE_CORE_BYTES one core does the work; it is a few minutes per recording.
    """
    return 1 if n_bytes > FILTER_ONE_CORE_BYTES else max(1, n_jobs)


# Channel names that are not scalp EEG, never placed from a dataset's coordinates. The same pattern as
# corpus_tables.NON_EEG_RE (the dropped-channels audit); a test keeps the two equal.
NON_EEG_RE = re.compile(
    r"(EXG|EOG|HEO|VEO|E[CK]G|EMG|GSR|Erg\d*|Resp|Plet|Pulse|Optic|Temp|Status|Trig|Audio|Mastoid|Eye|SpO2|Dia-|\bHR\b"
    r"|^(Empty|M[12]|REF\w*|GND|Ground|MK|\d+|[A-HJ-Z])$)",
    re.IGNORECASE,
)  # a bare I is ds002680's inion electrode
# A modality prefix some EDF writers put on every label ("EEG Fp1", "EEG-Cz", "EEG_O1"): Siena (nm000385) labels
# all its electrodes so, and without stripping it the bank matches none and every recording is skipped (2026-10-13).
EEG_PREFIX_RE = re.compile(r"^EEG[\s_-]+", re.IGNORECASE)


def strip_eeg_prefix(name: str) -> str:
    """`EEG Fp1` -> `Fp1`; a name without the prefix, or one that would become empty, is returned unchanged."""
    bare = EEG_PREFIX_RE.sub("", name.strip())
    return bare or name


def with_biosemi_templates(
    names: list[str], xyz: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """The bank plus MNE's biosemi160 and biosemi256 templates as biosemi160_A1..E32 and biosemi256_A1..H32 (metres,
    the bank's head frame: its biosemi128_* equal MNE's biosemi128 to 0.0 mm). REVE's bank has only the 128 cap;
    without these, rings A-D of a bigger cap took the 128 cap's positions, ring E GSN's and rings F-H were dropped.
    Names already present are not added twice.
    """
    import mne

    have = set(names)
    extra = []
    for cap in ("biosemi160", "biosemi256"):
        ch_pos = mne.channels.make_standard_montage(cap).get_positions()["ch_pos"]
        extra += [
            (f"{cap}_{k}", v) for k, v in ch_pos.items() if f"{cap}_{k}" not in have
        ]
    if not extra:
        return list(names), np.asarray(xyz, dtype=np.float32)
    return (
        list(names) + [n for n, _ in extra],
        np.concatenate(
            [
                np.asarray(xyz, dtype=np.float32),
                np.array([v for _, v in extra], dtype=np.float32),
            ]
        ),
    )


def zero_for_o(name: str) -> str | None:
    """`P03` -> `PO3`, `P0z` -> `POz`; None for a name without a zero after its letters."""
    m = ZERO_FOR_O_RE.match(name)
    return f"{m[1]}O{m[2]}" if m else None


class Bank:
    """Electrode name -> 3-D position (metres), with REVE's naming quirks handled."""

    def __init__(self, names: list[str], xyz: np.ndarray):
        assert len(names) == len(xyz) and xyz.shape[1] == 3
        self.names = list(names)
        self.xyz = np.asarray(xyz, dtype=np.float32)
        self.exact = {n: i for i, n in enumerate(self.names)}
        self.fold: dict[str, int] = {}
        for i, n in enumerate(self.names):
            self.fold.setdefault(n.casefold(), i)

    def fingerprint(self) -> str:
        """Hash the ordered electrode names and the effective float32 coordinates."""
        digest = hashlib.sha256(json.dumps(self.names, separators=(",", ":")).encode())
        digest.update(self.xyz.astype("<f4", copy=False).tobytes())
        return digest.hexdigest()

    @classmethod
    def from_braindecode(cls) -> "Bank":
        """brain-bzh/reve-positions via braindecode's cached copy (REVE_POSITIONS_PATH or ~/mne_data)."""
        from braindecode.models.reve import RevePositionBank

        bank = RevePositionBank()
        return cls(
            *with_biosemi_templates(
                list(bank.position_names), bank.embedding.detach().cpu().numpy()
            )
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "Bank":
        """A {name: [x, y, z]} bank, plus biosemi256_* so that it resolves as the braindecode bank does."""
        d = json.loads(Path(path).read_text())
        return cls(
            *with_biosemi_templates(
                list(d), np.array(list(d.values()), dtype=np.float32)
            )
        )

    def _lookup(self, name: str) -> int | None:
        i = self.exact.get(name)
        return i if i is not None else self.fold.get(name.casefold())

    def resolve(self, ch_names: list[str]) -> tuple[list[int], list[str], list[str]]:
        """Return (indices kept, canonical bank names in the same order, names dropped)."""
        inner = sum(bool(BIOSEMI_RE.fullmatch(n)) for n in ch_names)
        cap = None  # which BioSemi cap the ring labels belong to, decided once per recording from the rings present
        if inner >= BIOSEMI_MIN_INNER:
            if (
                sum(bool(RING_FGH_RE.fullmatch(n)) for n in ch_names)
                >= BIOSEMI256_MIN_FGH
            ):
                cap = "biosemi256"
            elif (
                sum(bool(RING_E_RE.fullmatch(n)) for n in ch_names) >= BIOSEMI160_MIN_E
            ):
                cap = "biosemi160"
        biosemi = inner >= BIOSEMI_MIN_INNER and cap is None
        kept, canonical, dropped, seen = [], [], [], set()
        for i, n in enumerate(ch_names):
            bare = strip_eeg_prefix(n)
            if cap and (BIOSEMI_RE.fullmatch(n) or RING_EH_RE.fullmatch(n)):
                cands = [
                    f"{cap}_{n}"
                ]  # never the 128 cap's ring, the 10-20 name or GSN's E1..E32
            else:
                cands = (
                    ([f"biosemi128_{n}"] if biosemi and BIOSEMI_RE.fullmatch(n) else [])
                    + [n]
                    + ([bare] if bare != n else [])
                )
                cands += [
                    o for o in map(zero_for_o, cands) if o
                ]  # fallback only: after every exact candidate
            hit = next(
                (self._lookup(c) for c in cands if self._lookup(c) is not None), None
            )
            # unknown name, or the same electrode twice (Cz and CZ are both bank entries with one position)
            if hit is None or self.names[hit].casefold() in seen:
                dropped.append(n)
                continue
            seen.add(self.names[hit].casefold())
            kept.append(i)
            canonical.append(self.names[hit])
        return kept, canonical, dropped

    def positions(self, canonical: list[str]) -> np.ndarray:
        return np.stack([self.xyz[self.exact[n]] for n in canonical]).astype(np.float32)


# ----------------------------------------------------------------------------- positions from the dataset
ENTITY_RE = re.compile(r"(?:^|_)(sub|ses)-([^_]+)")


def find_electrodes_tsv(root: Path, relpath: str) -> Path | None:
    """The ``*_electrodes.tsv`` that applies to the recording at root/relpath, by BIDS inheritance: its own folder first,
    then the session and subject folders. Within a folder: a file whose sub/ses entities match the recording's, then
    one without `space-`; another subject's file never.
    """
    root = Path(root)
    rec = root / relpath
    ents = dict(ENTITY_RE.findall(rec.name))
    for d in rec.parents:
        if d == root or root not in d.parents:
            break
        ranked = []
        for f in glob_dir(d, "*_electrodes.tsv"):
            fe = dict(ENTITY_RE.findall(f.name))
            if "sub" in fe and "sub" in ents and fe["sub"] != ents["sub"]:
                continue
            ranked.append(
                (
                    not all(ents.get(k) == v for k, v in fe.items()),
                    "space-" in f.name,
                    f.name,
                    f,
                )
            )
        if ranked:
            return min(ranked)[-1]
    return None


def read_electrodes_tsv(path: Path) -> dict[str, np.ndarray]:
    """Name -> (x, y, z) in the file's own units and frame; rows with n/a or all-zero coordinates are skipped (some
    datasets write 0 0 0 for an electrode they did not digitise). The first of two spellings wins.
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
    """Scale s, rotation R and translation t minimising ``|dst - (s R src + t)|^2`` (Umeyama 1991). R is a proper
    rotation (det +1): a mirrored file must fail the residual test, not be silently flipped.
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


def _tsv_lookup(coords, folded, n):
    for c in dict.fromkeys((n, strip_eeg_prefix(n))):
        if c in coords:
            return c
        if c.casefold() in folded:
            return folded[c.casefold()]
    return None


def dataset_positions(
    path: Path, names: list[str], kept: list[int], canonical: list[str], bank: Bank
) -> tuple[list[int], list[str], np.ndarray, float | None]:
    """Channels of `names` the bank does not know, placed from the dataset's electrodes.tsv after fitting the file to
    the bank on the channels `resolve` kept (ds002680's primed 10-20 names, CB1/CB2, EP1/EP2). Returns (indices into
    names, canonical names = the file's spelling, positions (k, 3) metres in the bank's frame, RMS residual of the fit
    in metres or None when no fit was made). Empty when the file is unreadable, shares too few channels or fits badly.
    """
    none = ([], [], np.zeros((0, 3), dtype=np.float32))
    try:
        coords = read_electrodes_tsv(path)
    except (OSError, UnicodeDecodeError, csv.Error):
        return (*none, None)
    folded: dict[str, str] = {}
    for k in coords:
        folded.setdefault(k.casefold(), k)

    pairs = [
        (coords[k], bank.xyz[bank.exact[c]])
        for i, c in zip(kept, canonical)
        if (k := _tsv_lookup(coords, folded, names[i]))
    ]
    if len(pairs) < ALIGN_MIN_SHARED:
        return (*none, None)
    src, dst = (
        np.array([p[0] for p in pairs]),
        np.array([p[1] for p in pairs], dtype=np.float64),
    )
    s, r, t = similarity_fit(src, dst)
    rms = float(np.sqrt(((s * src @ r.T + t - dst) ** 2).sum(1).mean()))
    if not np.isfinite(rms) or s <= 0 or rms > ALIGN_MAX_RMS_M:
        return (*none, rms)
    taken = {c.casefold() for c in canonical}
    idx, out, pos = [], [], []
    keep = set(kept)
    for i, n in enumerate(names):
        if (
            i in keep
            or NON_EEG_RE.search(n.strip())
            or bank._lookup(n) is not None
            or bank._lookup(strip_eeg_prefix(n)) is not None
        ):
            continue  # an electrode the bank knows (a duplicate, or a ring label of a cap the bank lacks) is not re-placed
        k = _tsv_lookup(coords, folded, n)
        if k is None or k.casefold() in taken:
            continue
        taken.add(k.casefold())
        idx.append(i)
        out.append(k)
        pos.append(s * r @ coords[k] + t)
    if not idx:
        return (*none, rms)
    return idx, out, np.array(pos, dtype=np.float32), rms


def landmark_positions(
    path: Path, names: list[str], bank: Bank
) -> tuple[list[int], list[str], np.ndarray]:
    """Channels of `names` placed from an electrodes.tsv whose names the bank does not know (nm000152: EEG001 to
    EEG017), by fitting the NAS, LPA and RPA of its coordsystem.json to the template head of the bank's 10-05 names.
    Same return as `dataset_positions` without the residual. Empty when a landmark is missing or the electrodes land
    off the template's scalp.
    """
    import mne

    none = ([], [], np.zeros((0, 3), dtype=np.float32))
    sidecar = path.with_name(path.name.replace("_electrodes.tsv", "_coordsystem.json"))
    try:
        coords = read_electrodes_tsv(path)
        meta = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        marks = meta["AnatomicalLandmarkCoordinates"]
        src = np.array([marks[k] for k in ("NAS", "LPA", "RPA")], dtype=np.float64)
    except (OSError, ValueError, KeyError, TypeError, csv.Error):
        return none
    same_frame = all(
        meta.get(f"AnatomicalLandmarkCoordinate{k}") == meta.get(f"EEGCoordinate{k}")
        for k in ("System", "Units")
    )
    if src.shape != (3, 3) or not np.all(np.isfinite(src)) or not same_frame:
        return none
    head = mne.channels.make_standard_montage("colin27_1005").get_positions()
    dst = np.array([head[k] for k in ("nasion", "lpa", "rpa")])
    s, r, t = similarity_fit(src, dst)
    folded: dict[str, str] = {}
    for k in coords:
        folded.setdefault(k.casefold(), k)
    idx, out = [], []
    for i, n in enumerate(names):
        k = None if NON_EEG_RE.search(n.strip()) else _tsv_lookup(coords, folded, n)
        if k is not None and k not in out:
            idx.append(i)
            out.append(k)
    if not idx or s <= 0:
        return none
    pos = s * np.array([coords[k] for k in out]) @ r.T + t
    scalp = np.array([p for n, p in head["ch_pos"].items() if n in bank.exact])
    if not len(scalp):
        return none
    # Montages define the preauricular points differently, which leaves a shift of about 15 mm: slide onto the scalp.
    for _ in range(50):
        gap = pos[:, None] - scalp[None]
        near = np.linalg.norm(gap, axis=-1).argmin(1)
        pos = pos - gap[np.arange(len(pos)), near].mean(0)
    off = np.linalg.norm(pos[:, None] - scalp[None], axis=-1).min(1)
    if not np.sqrt((off**2).mean()) <= ALIGN_MAX_RMS_M:
        return none
    return idx, out, pos.astype(np.float32)


# ----------------------------------------------------------------------------- preprocessing
@dataclass
class Prepared:
    data: np.ndarray  # (T, C) float32, channels in sorted canonical order
    names: list[str]  # sorted canonical names
    dropped: list[str]
    sfreq_native: float
    typed_from_names: bool = (
        False  # channel types came from the position bank, not from the file's metadata
    )
    positions: np.ndarray | None = (
        None  # (C, 3) float32 metres, same order as names; None = all from the writer's bank
    )
    aligned: list[str] = field(
        default_factory=list
    )  # names placed from the dataset's electrodes.tsv, not the bank
    events: list = field(
        default_factory=list
    )  # (onset s, sample at SFREQ, duration s, description) from the annotations (or the stim channel), when the recipe asks


def positions_of(prep: Prepared, bank: Bank) -> np.ndarray:
    """The positions a writer stores for a session: the recording's own when preprocessing set them."""
    return prep.positions if prep.positions is not None else bank.positions(prep.names)


@dataclass
class Skipped:
    reason: str
    detail: str = ""


def preprocess_recording(
    raw,
    bank: Bank,
    n_jobs: int = 1,
    electrodes: Path | None = None,
    stim_events: bool = False,
) -> Prepared | Skipped:
    """The recipe on one MNE Raw (not yet loaded): EEG only, known positions, its band and rate. `electrodes`,
    the recording's ``*_electrodes.tsv``, places EEG channels the bank does not know (dataset_positions).
    `stim_events` adds the stim channel's events to the annotations' (the recipe's ``events_from_stim``).
    A recording without a stim channel then fails (find_events raises; convert_shard records a load_error).
    """
    sfreq = float(raw.info["sfreq"])
    if sfreq < MIN_SFREQ - 1e-6:
        return Skipped(f"sfreq_lt_{MIN_SFREQ:g}", f"{sfreq:g} Hz")
    if RECIPE.get("crop_trailing_skip"):
        # MNE marks the filler of an incomplete last BDF/EDF record BAD_ACQ_SKIP (0.4-0.7 s in BCI datasets' BDF files): cut it off
        ann, end = raw.annotations, raw.n_times / sfreq
        starts = [
            onset
            for onset, duration, desc in zip(
                ann.onset - raw.first_time, ann.duration, ann.description
            )
            if desc == "BAD_ACQ_SKIP" and abs(onset + duration - end) <= 1 / sfreq
        ]
        if starts and min(starts) > 0:
            raw = raw.copy().crop(tmax=min(starts), include_tmax=False)
    if raw.n_times / sfreq <= MIN_SECONDS:
        return Skipped("too_short", f"{raw.n_times / sfreq:.1f} s")
    types = raw.get_channel_types()
    eeg = [n for n, t in zip(raw.ch_names, types) if t == "eeg"]
    typed_from_names = False
    if not eeg:
        # Some datasets ship channels.tsv with type "n/a" (ds005697, ds002680, ds004315); EEGDash then marks
        # every channel "misc". Fall back to all channels and let the position bank decide: a name that
        # resolves to a scalp electrode is EEG.
        eeg, typed_from_names = list(raw.ch_names), True
    kept, canonical, dropped = bank.resolve(eeg)
    if typed_from_names and not kept:
        return Skipped(
            "no_eeg", "no EEG-typed channels and no name resolves in the position bank"
        )
    a_idx, a_names, a_pos = [], [], np.zeros((0, 3), dtype=np.float32)
    if len(kept) < MIN_RESOLVABLE:
        # Only recordings that were skipped before take this path: the output of every other one is unchanged.
        if electrodes is not None and not typed_from_names:
            a_idx, a_names, a_pos = landmark_positions(Path(electrodes), eeg, bank)
        if len(a_idx) < MIN_RESOLVABLE:
            return Skipped("lt3_resolvable", f"{len(kept)} of {len(eeg)}")
        kept, canonical = [], []  # every position from the file, none from the bank
        placed = {eeg[i] for i in a_idx}
        dropped = [n for n in eeg if n not in placed]
    elif electrodes is not None and dropped:
        a_idx, a_names, a_pos, _ = dataset_positions(
            Path(electrodes), eeg, kept, canonical, bank
        )
        placed = {eeg[i] for i in a_idx}
        dropped = [n for n in dropped if n not in placed]
    idx, canonical = kept + a_idx, canonical + a_names
    pos = (
        np.concatenate([bank.positions(canonical[: len(kept)]), a_pos])
        if kept
        else a_pos
    )
    by_file = np.argsort(
        idx, kind="stable"
    )  # pick in file order, so the data rows follow idx whatever pick does
    idx, canonical, pos = (
        [idx[k] for k in by_file],
        [canonical[k] for k in by_file],
        pos[by_file],
    )
    stim = []  # ds003626: the same Status channel MOABB decodes; its bare codes stored
    if stim_events:
        import mne

        found = mne.find_events(  # BioSemi's codes are bits 1-16 (read_raw_bdf's notes)
            raw, consecutive=True, shortest_event=1, mask=2**16 - 1, verbose="ERROR"
        )
        stim = [((s - raw.first_samp) / sfreq, 0.0, str(c)) for s, _, c in found]
    h_freq = H_FREQ  # h_freq null: no low-pass, only the resampler's anti-aliasing
    if h_freq is not None and "h_freq_max_ratio" in RECIPE:
        h_freq = min(h_freq, RECIPE["h_freq_max_ratio"] * sfreq)
    elif h_freq is not None and h_freq >= sfreq / 2:  # neuralset drops it
        h_freq = None
    if RECIPE.get("skip_fir_too_long"):
        # neuralset refuses a FIR longer than the longest span raw.filter filters alone (between its default
        # skip_by_annotation's annotations), where MNE only warns. MNE has no public API for these spans.
        from mne.annotations import _annotations_starts_stops
        from mne.filter import create_filter

        starts, stops = _annotations_starts_stops(
            raw, ("edge", "bad_acq_skip"), invert=True
        )
        longest = (stops - starts).max(initial=0)
        n_fir = max(
            len(create_filter(None, sfreq, L_FREQ, None, verbose="ERROR")),
            len(create_filter(None, sfreq, None, h_freq, verbose="ERROR")),
        )
        if n_fir > longest:
            return Skipped(
                "fir_too_long",
                f"{n_fir / sfreq:.1f} s FIR, longest segment {longest / sfreq:.1f} s",
            )
    raw = raw.copy().pick([eeg[i] for i in idx]).load_data(verbose="ERROR")
    if (
        typed_from_names
    ):  # MNE filters "data" channels only; these are EEG in all but their metadata
        raw.set_channel_types({n: "eeg" for n in raw.ch_names}, verbose="ERROR")
    jobs = filter_jobs(
        len(raw.ch_names) * raw.n_times * 8, n_jobs
    )  # float64 in memory; no copy to count it
    # neuralset's notch: each harmonic up to notch_max_hz whose stop band ends below Nyquist
    if RECIPE.get("notch"):
        nyquist = sfreq / 2
        freqs = [
            f
            for base in RECIPE["notch"]
            for f in np.arange(base, min(nyquist, RECIPE["notch_max_hz"] + 1), base)
            if f * 1.0025 + 0.5 < nyquist
        ]
        if freqs:
            raw.notch_filter(freqs, n_jobs=jobs, verbose="ERROR")
    raw.filter(L_FREQ, h_freq, n_jobs=jobs, verbose="ERROR")
    if abs(sfreq - SFREQ) > 1e-6:
        raw.resample(
            SFREQ, method=RECIPE["resample_method"], n_jobs=jobs, verbose="ERROR"
        )
    order = np.argsort(canonical)
    data = raw.get_data(units=RECIPE["units"])[order].T  # (T, C)
    events = []
    if RECIPE.get("events"):
        ann = raw.annotations  # MNE counts onsets from meas_date (or sample 0); the data start at first_time
        rows = zip(ann.onset - raw.first_time, ann.duration, ann.description)
        for onset, duration, desc in sorted([*rows, *stim], key=lambda e: e[0]):
            sample = round(onset * SFREQ)
            if 0 <= sample < len(data):
                events.append((float(onset), sample, float(duration), str(desc)))
    prep = Prepared(
        np.ascontiguousarray(data, dtype="<f4"),
        [canonical[i] for i in order],
        dropped,
        sfreq,
        typed_from_names=typed_from_names,
        positions=np.ascontiguousarray(pos[order], dtype=np.float32),
        aligned=sorted(a_names),
        events=events,
    )
    if len(prep.data) <= WINDOW:
        return Skipped("too_short", f"{len(prep.data) / SFREQ:.1f} s")
    return prep


# ----------------------------------------------------------------------------- writer
SHARD_SAMPLES = 128  # samples per Zarr shard file: ~130 MB at 129 channels, so millions of samples are thousands of files


@dataclass
class ZarrGroup:
    index: int
    names: list[str]
    data: object  # the zarr array (N, WINDOW, C)
    positions: (
        np.ndarray
    )  # (C, 3) metres, of the group's first session (for the whole bucket)
    pending: list = field(
        default_factory=list
    )  # sample blocks not yet written, each (n, WINDOW, C)
    stats: list = field(default_factory=list)  # (2, C) per session
    sessions: list = field(default_factory=list)  # provenance per session
    robust: list = field(
        default_factory=list
    )  # (2, C) per session, when the recipe asks
    events: list = field(default_factory=list)  # (5,) rows, when the recipe asks
    event_types: dict = field(
        default_factory=dict
    )  # description -> code, in order of first appearance


class ZarrGroupWriter:
    """Streams sessions into one Zarr store of training samples, one group per channel set.

    Each group in ``<out>/samples.zarr`` contains four arrays.

    * ``data`` (N, 2000, C), float32, one row per REVE training sample
    * ``session`` (N,), int32, source session of each sample
    * ``stats`` (S, 2, C), float32, per-session mean and standard deviation
    * ``positions`` (C, 3), float32, metres from the position bank or dataset

    A recipe may ask for more (the root ``version`` is 2 when the last window is kept):

    * ``keep_last_window``: the last partial window, zero-padded, and
      ``length`` (N,), int32, the valid samples of each window
    * ``inclusive_end``: a window ending exactly at the session's end kept, so ``T // window``
      windows instead of REVE's ``(T - 1) // window``
    * ``robust``: ``robust`` (S, 2, C), float32, per-session median and interquartile range
    * ``events``: ``events`` (E, 5), float64, rows of session, onset s, sample, duration s
      and type code, the codes' descriptions in the ``event_types`` attribute

    Statistics are taken over the session, never the padding. Channels with SD at most
    ``FLAT_SD_UV`` have zero samples, mean and SD (and median and IQR).

    One chunk per sample, grouped SHARD_SAMPLES to a file. Signals are microvolts, not normalised.
    """

    def __init__(self, out: Path, dataset: str, bank: Bank, compress: bool = True):
        import zarr
        from zarr.codecs import BloscCodec

        self.out, self.dataset, self.bank = Path(out), dataset, bank
        self.out.mkdir(parents=True, exist_ok=True)
        self.root = zarr.open_group(self.out / PART_STORE, mode="w")
        self.root.attrs.update(
            format="reve-samples",
            version=2 if KEEP_LAST else 1,
            sfreq=SFREQ,
            window=WINDOW,
            units=RECIPE["units"],
            band_pass_hz=[L_FREQ, H_FREQ],
            dataset=dataset,
            recipe=RECIPE,
            position_bank_sha256=bank.fingerprint(),
        )
        self.compressors = (
            BloscCodec(cname="zstd", clevel=5, shuffle="shuffle") if compress else None
        )
        self.groups: dict[tuple, ZarrGroup] = {}
        self.manifest: list[dict] = []

    def _group(self, prep: Prepared) -> ZarrGroup:
        names = prep.names
        key = tuple(names)
        if key not in self.groups:
            idx, C = len(self.groups), len(names)
            g = self.root.create_group(str(idx))
            data = g.create_array(
                "data",
                shape=(0, WINDOW, C),
                chunks=(1, WINDOW, C),
                shards=(SHARD_SAMPLES, WINDOW, C),
                dtype="float32",
                compressors=self.compressors,
            )
            self.groups[key] = ZarrGroup(
                idx, list(names), data, positions_of(prep, self.bank)
            )
        return self.groups[key]

    def _flush(self, grp: ZarrGroup, final: bool = False) -> None:
        """Write pending samples in whole shards (a partial shard only at the end), so no shard is rewritten."""
        pending = sum(map(len, grp.pending))
        n = pending if final else pending // SHARD_SAMPLES * SHARD_SAMPLES
        if n:
            block = np.concatenate(grp.pending)
            grp.data.append(block[:n])
            grp.pending = [block[n:].copy()] if n < pending else []

    def append(self, prep: Prepared, file: str, meta: dict) -> int:
        T, C = prep.data.shape
        if (
            T <= WINDOW
        ):  # never write a session the loader will drop (stats rows would misalign)
            raise ValueError(
                f"session {file} has {T} <= {WINDOW} samples; skip it before calling append"
            )
        grp = self._group(prep)
        s = len(grp.sessions)
        # over the whole session
        stats = np.stack([prep.data.mean(0), prep.data.std(0)]).astype("<f4")
        flat = stats[1] <= FLAT_SD_UV
        if flat.any():  # in place, and only then
            prep.data[:, flat] = stats[:, flat] = 0
        if RECIPE.get("robust"):
            q25, q50, q75 = np.percentile(prep.data, [25, 50, 75], axis=0)
            grp.robust.append(np.stack([q50, q75 - q25]).astype("<f4"))
        # REVE excludes the end at T - WINDOW; a recipe that keeps the last window pads it
        n = T // WINDOW if KEEP_LAST or INCLUSIVE_END else (T - 1) // WINDOW
        samples = prep.data[: n * WINDOW].reshape(
            n, WINDOW, C
        )  # offsets are 0, 2000, 4000, … so this is exact
        first = grp.data.shape[0] + sum(map(len, grp.pending))
        grp.pending.append(samples)
        if KEEP_LAST and T % WINDOW:
            tail = np.zeros((1, WINDOW, C), dtype="<f4")
            tail[0, : T % WINDOW] = prep.data[n * WINDOW :]
            grp.pending.append(tail)
            n += 1
        grp.stats.append(stats)
        for onset, sample, duration, desc in prep.events:
            code = grp.event_types.setdefault(desc, len(grp.event_types))
            grp.events.append((s, onset, sample, duration, code))
        grp.sessions.append(
            dict(file=file, duration=T, n_samples=n, first_sample=first)
        )
        self.manifest.append(
            dict(
                dataset_id=self.dataset,
                file=file,
                big_recording_index=grp.index,
                session_index=s,
                n_chans=C,
                duration_s=round(T / SFREQ, 2),
                sfreq_native=prep.sfreq_native,
                n_dropped_no_position=len(prep.dropped),
                n_positions_aligned=len(prep.aligned),
                n_samples=n,
                **({"n_events": len(prep.events)} if RECIPE.get("events") else {}),
                **meta,
            )
        )
        self._flush(grp)
        return grp.index

    def finalize(self, summary: dict) -> None:
        groups = sorted(self.groups.values(), key=lambda g: g.index)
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
            if KEEP_LAST:  # every window full but each session's last
                g.create_array(
                    "length",
                    data=np.concatenate(
                        [
                            np.minimum(
                                WINDOW,
                                x["duration"] - WINDOW * np.arange(x["n_samples"]),
                            )
                            for x in grp.sessions
                        ]
                    ).astype(np.int32),
                )
            if RECIPE.get("robust"):
                g.create_array("robust", data=np.stack(grp.robust))
            if RECIPE.get("events"):
                g.create_array(
                    "events", data=np.array(grp.events, dtype=np.float64).reshape(-1, 5)
                )
                g.attrs["event_types"] = {
                    str(code): desc for desc, code in grp.event_types.items()
                }
        write_csv(
            self.out / "manifest_part.csv",
            self.manifest,
            list(self.manifest[0].keys()) if self.manifest else ["dataset_id", "file"],
        )
        summary.update(
            format="zarr",
            recipe=RECIPE,
            position_bank_sha256=self.root.attrs["position_bank_sha256"],
            n_big_recordings=len(groups),
            n_sessions=sum(len(g.sessions) for g in groups),
            n_samples=sum(g.data.shape[0] for g in groups),
            hours_written=round(
                sum(s["duration"] for g in groups for s in g.sessions) / SFREQ / 3600, 3
            ),
            hours_in_samples=round(  # the valid samples: a padded last window counts its length
                sum(
                    min(s["duration"], s["n_samples"] * WINDOW)
                    for g in groups
                    for s in g.sessions
                )
                / SFREQ
                / 3600,
                3,
            ),
        )
        (self.out / "summary.json").write_text(
            json.dumps(summary, indent=1, default=str)
        )
        (self.out / "recipe.json").write_text(json.dumps(RECIPE, indent=1) + "\n")
        (self.out / "_DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- records


def _record_sort_key(rec):
    d = rec.description
    return tuple(str(d.get(k) or "") for k in ("subject", "session", "run")) + (
        record_file(rec),
    )


def discover_records(
    cache_dir: Path, dataset: str, subjects: list[str] | None, offline: bool
):
    """EEGDash records of one dataset. offline=True indexes the local BIDS mirror (no API);
    offline=False queries the catalog and downloads lazily (needed for NEMAR nm* ids).
    """
    from eegdash import EEGDashDataset

    if offline:
        root = (cache_dir / dataset).resolve()
        cache_dir, dataset = root.parent, root.name
    kwargs = dict(
        cache_dir=str(cache_dir), dataset=dataset, download=not offline, n_jobs=1
    )
    if subjects:
        kwargs["subject"] = list(subjects)
    try:
        recs = list(EEGDashDataset(**kwargs).datasets)
    except ValueError as err:  # braindecode: "datasets should not be an empty iterable"
        if "empty" not in str(err):
            raise
        where = f"{cache_dir / dataset}" if offline else "the EEGDash catalog"
        raise SystemExit(
            f"no recordings found for {dataset} subjects={subjects or 'all'} in {where} "
            f"(wrong subject labels? dataset not downloaded?)"
        ) from None

    if subjects:
        recs = [
            rec for rec in recs if record_file(rec).split("/", 1)[0][4:] in subjects
        ]
    return sorted(recs, key=_record_sort_key)


@dataclass
class LocalRecord:
    """A recording of a local BIDS tree read without EEGDash, shaped like the EEGDash records the converter uses."""

    path: Path
    root: Path

    @property
    def record(self) -> dict:
        return {"bids_relpath": self.path.relative_to(self.root).as_posix()}

    @property
    def description(self) -> dict:
        from mne_bids import get_entities_from_fname

        e = get_entities_from_fname(self.path.name)
        return {
            "subject": e.get("subject"),
            "session": e.get("session"),
            "run": e.get("run"),
            "task": e.get("task"),
        }

    @property
    def raw(self):
        from mne_bids import get_bids_path_from_fname, read_raw_bids

        from eegdash.io import tolerant

        bp = get_bids_path_from_fname(self.path, check=False).update(root=self.root)
        with tolerant():
            return read_raw_bids(bp, verbose="ERROR", on_ch_mismatch="rename")


def discover_bids(root: Path, subjects: list[str] | None) -> list[LocalRecord]:
    """Recordings of a local BIDS tree EEGDash does not carry (I-CARE), listed per subject folder. EEGDash's offline
    discovery walks the whole tree for every shard (I-CARE's 36,123 files: over 30 min before the first recording,
    job 54436119) and records paths relative to the resolved root, which breaks behind a symlink (2026-09-24).
    """
    subs = (
        [f"sub-{s}" for s in subjects]
        if subjects
        else sorted(d.name for d in root.glob("sub-*") if d.is_dir())
    )
    files = sorted(
        p
        for s in subs
        for p in (root / s).glob("**/eeg/*_eeg.*")
        if p.suffix in PRIMARY_EXT
    )
    if not files:
        raise SystemExit(
            f"no recordings found for subjects={subjects or 'all'} under {root}"
        )
    return [LocalRecord(f, root) for f in files]


def record_file(rec) -> str:
    return str(
        rec.record.get("bids_relpath")
        or rec.record.get("bidspath")
        or rec.record.get("data_name")
        or "?"
    )


def record_electrodes(rec, cache_dir: Path, dataset: str) -> Path | None:
    """The ``*_electrodes.tsv`` of a record: LocalRecord paths are relative to its root, EEGDash's bids_relpath to its
    bids_root (cache_dir/dataset unless the record says otherwise).
    """
    if isinstance(rec, LocalRecord):
        return find_electrodes_tsv(rec.root, rec.path.relative_to(rec.root).as_posix())
    rel = rec.record.get("bids_relpath")
    if not rel:
        return None
    return find_electrodes_tsv(
        Path(getattr(rec, "bids_root", None) or Path(cache_dir) / dataset), str(rel)
    )


def record_meta(rec) -> dict:
    d = rec.description
    return {
        k: ("" if d.get(k) is None else str(d.get(k)))
        for k in ("subject", "session", "run", "task")
    }


# ----------------------------------------------------------------------------- shard
def convert_shard(
    dataset: str,
    subjects: list[str] | None,
    cache_dir: Path,
    out: Path,
    *,
    offline: bool = True,
    n_jobs: int = 1,
    bank: Bank | None = None,
    compress: bool = True,
    bids_root: Path | None = None,
    accept_unverified: bool = False,
) -> dict:
    """Convert one subject shard and publish it after all its files are written.

    A dataset whose raw files are not all verified, or a catalogue dataset with
    no manifest, is refused, the failed files named; *accept_unverified* converts
    it and records the shard's unverified files in the part (all its recordings
    when there is no manifest).
    """
    out = Path(out)
    cache_dir = Path(cache_dir)
    root = Path(bids_root) if bids_root else cache_dir / dataset
    sources = (dataset, root.name, root.resolve().name)
    if HELD_OUT.intersection(map(dataset_family, sources)):
        raise SystemExit(
            f"{dataset} uses "
            + (
                "an OpenEEGBench evaluation set"
                if RECIPE["name"] == "reve"
                else f"an evaluation set of recipe {RECIPE['name']!r}"
            )
            + " and must not be pretrained on"
        )
    local = bids_root is not None or bool(LOCAL_DATASET_ID.fullmatch(dataset))
    files, unverified, unlisted = None, [], False
    if (offline and not bids_root) or (local and LOCAL_DATASET_ID.fullmatch(root.name)):
        from eegdash import EEGDashCorpus

        report = EEGDashCorpus(root.name, cache_dir=root.parent).status().datasets[0]
        if report.served_as:
            root = root.with_name(report.served_as)
        failed = sorted(
            path
            for path, entry in report.entries.items()
            if entry.get("state") not in ("present", "absent")
        )
        if not report.ok and not accept_unverified:
            why = list(report.problems)
            if failed:
                why.append(f"{len(failed)} file(s) not verified, first: {failed[:5]}")
            raise ValueError(f"{dataset}: verify the raw cache first: {'; '.join(why)}")
        mine = {f"sub-{s}" for s in subjects or ()}
        unverified = [  # another subject's files are another shard's; the dataset's, every shard's
            p
            for p in failed
            if not mine or not p.startswith("sub-") or p.split("/")[0] in mine
        ]
        unlisted = not report.entries and not LOCAL_DATASET_ID.fullmatch(root.name)
        if not unlisted:
            files = {
                path
                for path, entry in report.entries.items()
                if entry.get("kind") == "recording"
            }
    if out.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(
        out.resolve()
    ):
        raise ValueError(f"{out}: output and source must lie outside each other")
    subjects = list(subjects) if subjects else None
    if (out / "_DONE").is_file():
        summary = json.loads((out / "summary.json").read_text())
        if (
            summary.get("format"),
            summary.get("dataset"),
            summary.get("subjects") or None,
            summary.get("recipe", RECIPE),
        ) != ("zarr", dataset, subjects, RECIPE):
            raise ValueError(
                f"{out}: finished part has a different recipe or dataset selection"
            )
        previous = summary.get("position_bank_sha256")
        if (
            previous is None
            or previous != (bank or Bank.from_braindecode()).fingerprint()
        ):
            raise ValueError(
                f"{out}: finished part uses a different or unrecorded electrode bank; choose a new part path"
            )
        return summary
    if out.exists() or out.is_symlink():
        raise ValueError(
            f"{out}: choose a new part path or move the incomplete part aside"
        )
    t0 = time.time()
    bank = bank or Bank.from_braindecode()
    recs = (
        discover_bids(root, subjects)
        if local
        else discover_records(cache_dir, root.name, subjects, offline)
    )
    if unlisted:  # accepted without a manifest: none of the shard's files was verified
        unverified = sorted(map(record_file, recs))
    print(
        f"== {dataset} subjects={subjects or 'all'} offline={offline}: {len(recs)} recordings"
        f" (recipe {RECIPE['name']} v{RECIPE['version']}, {len(HELD_OUT)} refused)"
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".convert-") as tmp:
        staged = Path(tmp) / out.name
        writer = ZarrGroupWriter(staged, dataset, bank, compress)
        if unverified:
            writer.root.attrs["unverified_files"] = unverified
        skipped, dropped_names, aligned_names, sfreqs = (
            [],
            Counter(),
            Counter(),
            Counter(),
        )
        n_typed_from_names = 0
        for k, rec in enumerate(recs, 1):
            file = record_file(rec)
            if not file.startswith("sub-") or (files is not None and file not in files):
                skipped.append(
                    dict(file=file, reason="outside_raw_file_list", detail="")
                )
                continue
            try:
                electrodes = record_electrodes(rec, cache_dir, root.name)
                with (
                    events_column(RECIPE.get("events_column", {}).get(dataset)),
                    events_in_ms(dataset in RECIPE.get("events_ms", ())),
                ):
                    res = preprocess_recording(
                        rec.raw,
                        bank,
                        n_jobs=n_jobs,
                        electrodes=electrodes,
                        stim_events=dataset in RECIPE.get("events_from_stim", ()),
                    )
            except Exception as err:  # the summary lists unreadable recordings
                res = Skipped("load_error", f"{err.__class__.__name__}: {err}"[:300])
            finally:
                if not isinstance(rec, LocalRecord):
                    rec.raw = None  # release any embedded samples retained by EEGDash
            if isinstance(res, Skipped):
                skipped.append(dict(file=file, reason=res.reason, detail=res.detail))
                print(
                    f"   [{k}/{len(recs)}] skip {file}: {res.reason} {res.detail}",
                    flush=True,
                )
                continue
            sfreqs[str(int(res.sfreq_native))] += 1
            dropped_names.update(res.dropped)
            aligned_names.update(res.aligned)
            n_typed_from_names += res.typed_from_names
            g = writer.append(res, file, record_meta(rec))
            print(
                f"   [{k}/{len(recs)}] {file}: {res.data.shape[1]} ch, {res.data.shape[0] / SFREQ:.0f} s, "
                f"{int(res.sfreq_native)} Hz -> group {g}"
                + (f", dropped {len(res.dropped)}" if res.dropped else "")
                + (f", aligned {len(res.aligned)}" if res.aligned else "")
                + (" (types from names)" if res.typed_from_names else ""),
                flush=True,
            )

        summary = dict(
            dataset=dataset,
            subjects=subjects,
            offline=offline,
            n_records_seen=len(recs),
            n_records_typed_from_names=n_typed_from_names,
            skipped=skipped,
            skipped_by_reason=dict(Counter(s["reason"] for s in skipped)),
            channels_dropped_no_position=dict(dropped_names.most_common()),
            channels_aligned_from_dataset=dict(aligned_names.most_common()),
            sfreq_native_hist=dict(sfreqs),
            unverified_files=unverified,
            elapsed_s=round(time.time() - t0, 1),
        )
        if not writer.manifest:
            raise ValueError(
                f"{dataset}: no session written: {summary['skipped_by_reason']}"
            )
        writer.finalize(summary)
        staged.rename(out)
    print(
        f"done {dataset}: {summary['n_sessions']} sessions in {summary['n_big_recordings']} big recordings, "
        f"{summary['hours_written']} h, {len(skipped)} skipped, {summary['elapsed_s']} s -> {out}"
    )
    return summary


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset", required=True, help="EEGDash dataset id (ds*, nm*)")
    ap.add_argument(
        "--subjects",
        nargs="*",
        default=None,
        help="subject labels for this shard (default: all)",
    )
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True, help="this shard's part directory")
    ap.add_argument(
        "--online",
        action="store_true",
        help="query the EEGDash catalog and download (NEMAR); "
        "default is offline indexing of the local mirror",
    )
    ap.add_argument(
        "--n-jobs", type=int, default=1, help="threads for MNE filter/resample"
    )
    ap.add_argument(
        "--positions",
        "--positions-json",
        default=None,
        help="position bank JSON (default: braindecode's cached copy)",
    )
    ap.add_argument(
        "--no-compress",
        action="store_true",
        help="zarr only: store chunks uncompressed",
    )
    ap.add_argument(
        "--bids-root",
        default=None,
        help="read this local BIDS tree directly, not through EEGDash "
        "(datasets EEGDash does not carry, e.g. I-CARE); --dataset then only names the output",
    )
    ap.add_argument(
        "--accept-unverified",
        action="store_true",
        help="also a dataset whose raw files are not all verified; they are recorded in the part",
    )
    a = ap.parse_args()
    bank = Bank.from_json(a.positions) if a.positions else None
    convert_shard(
        a.dataset,
        a.subjects,
        Path(a.cache_dir),
        Path(a.out),
        offline=not a.online,
        n_jobs=a.n_jobs,
        bank=bank,
        compress=not a.no_compress,
        bids_root=Path(a.bids_root) if a.bids_root else None,
        accept_unverified=a.accept_unverified,
    )


if __name__ == "__main__":
    main()
