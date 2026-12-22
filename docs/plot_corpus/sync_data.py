"""Copy the EEGDash Corpus tables from their source of truth into ``plot_corpus/data/``.

Usage::

    python docs/plot_corpus/sync_data.py --from ../replicating-reve            # copy, scan, write MANIFEST.json
    python docs/plot_corpus/sync_data.py --from ../replicating-reve --allow-dirty
    python docs/plot_corpus/sync_data.py --check                              # re-hash against MANIFEST.json

The source repository holds the corpus tables and the scripts that derive
``eegdash-corpus/corpus-atlas/atlas.csv`` (one row per dataset) and the channel
sets of the released Zarr store, eegdash-corpus-reve-v0 (one row per bucket), the
corpus table ``eegdash-corpus/eegdash-corpus-reve-v0.csv`` (one row per dataset of
reve-v0, the list ``eegdash.corpus.EEGDashCorpus`` takes), and the per-dataset recording, token
and demographic tables when it carries them. This script copies those files and derives ``electrodes.json`` (one entry per
electrode position used by the buckets, and the channel names the bank lacks)
from the converter's position bank. ``atlas.csv`` is copied as its public
projection (``public_atlas``): the internal ``note`` column (provenance, with
the dates of the work) and the columns of unreleased stores are dropped, and a
public ``reason`` column, derived from the status, the licence and the note
(``derive_reason``), says why a dataset is not in the corpus; the corpus table
is copied without ``TABLE_DROP`` (``public_table``). Both carry one converted
status (``RENAMED`` maps the source's other spelling). Every published
file is scanned for cluster names, internal paths, e-mail addresses, dates,
unreleased stores, retired names and the source repository's author names; a
hit stops the sync. A dirty source tree is refused unless ``--allow-dirty``
(the manifest then records ``"dirty": true``). No network.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from plot_corpus.data import (  # noqa: E402
    BLOCKED,
    DEMOGRAPHIC_COLUMNS,
    EXCLUDED,
    GATED,
    RECORDING_COLUMNS,
    RENAMED,
    TABLE,
    read_buckets,
    read_optional,
    read_rows,
    read_table,
)
from plot_corpus.electrodes import aggregate_positions, unplaced_names  # noqa: E402

ATLAS = "eegdash-corpus/corpus-atlas"
SOURCES = {  # data file -> path in the source repository
    "atlas.csv": f"{ATLAS}/atlas.csv",
    "eegdash-corpus-reve-v0-channels.csv": f"{ATLAS}/eegdash-corpus-reve-v0-channels.csv",
    "eegdash-corpus-reve-v0-recordings.csv": f"{ATLAS}/eegdash-corpus-reve-v0-recordings.csv",
    "eegdash-corpus-demographics.csv": f"{ATLAS}/eegdash-corpus-demographics.csv",
    TABLE: f"eegdash-corpus/{TABLE}",
}
# Tables the pages can do without: copied when the source carries them, skipped (and absent from the manifest)
# otherwise; the chart that reads one says so on the page.
OPTIONAL = {
    "eegdash-corpus-reve-v0-recordings.csv",
    "eegdash-corpus-demographics.csv",
}
BANK = f"{ATLAS}/electrode-positions.json"  # the converter's position bank (REVE's public one and MNE's BioSemi templates), {name: [x, y, z]} in metres
DERIVED = "electrodes.json"
FILES = [*SOURCES, DERIVED]
# Words and paths that must never reach the public site.
DENY = [
    r"\b(expanse|delta|deltaai|sdsc|ncsa|sdp190|sdp207|csd403|bbnv|bixu)\b",
    r"reve-public-nc", r"/expanse/", r"/work/hdd", r"/Users/", r"/home/", r"\$PROJECT", r"\$OUTROOT",
    r"[\w.+-]+@[\w-]+\.[\w.-]+",
]  # fmt: skip
# What else must never reach the public site, in any published file: a date of the work (``2026-10-09``; the
# demographics' ``year`` column holds four-digit years, which do not match), the name of an unreleased store
# (``v1``, case-sensitive) and a retired paradigm label. No column is exempt.
PUBLIC = [r"20\d\d-\d\d-\d\d", r"(?-i:v1)", r"development \(HBN\)"]
DROP_COLUMNS = (
    "note",
    "in_v1",
)  # atlas.csv columns not published: internal provenance, an unreleased store
TABLE_DROP = (
    "note",
    "catalogue_snapshot",
)  # the corpus table's internal provenance and the date of the catalogue it was checked against
# Why an excluded dataset is out, from its note: (pattern, words), first match wins; otherwise the note's first
# clause after "excluded from the corpus:".
EXCLUDED_WHY = [
    (r"test task", "held out for evaluation (an OpenEEGBench test task)"),
    (r"fMRI", "an fMRI accession with no EEG"),
    (r"names no dataset", "a release-card entry that names no dataset"),
]


def git(src: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(src), *args], check=True, capture_output=True, text=True
    ).stdout


def author_patterns(src: Path) -> list[str]:
    """The source repository's author names (each word of three letters or more), so no name is typed here."""
    try:
        names = set(git(src, "log", "--format=%an").split("\n"))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    words = {w for n in names for w in re.split(r"[\s.]+", n) if len(w) >= 3}
    return [rf"\b{re.escape(w)}\b" for w in sorted(words)]


def scan(texts: dict[str, str], patterns: list[str]) -> list[str]:
    """Every (file, line, match) hit of a deny pattern, case-insensitive."""
    rx = re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)
    hits = []
    for name, text in texts.items():
        for k, line in enumerate(text.splitlines(), 1):
            for m in rx.finditer(line):
                hits.append(f"{name}:{k}: {m.group(0)!r}")
    return hits


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_of(path: Path) -> int:
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            return sum(1 for _ in csv.DictReader(fh))
    return len(json.loads(path.read_text(encoding="utf-8"))["electrodes"])


def derive_reason(r: dict[str, str]) -> str:
    """Why a dataset is not in the corpus, in a few public words (empty for a converted one). Blocked: ``No
    Derivatives licence (<licence>)`` when the licence carries ND, ``no licence stated`` when it is empty, else
    ``licence <licence> forbids a converted copy``. Gated: ``gated (<kind>): redistribution forbidden``, the kind read
    from the note's leading ``gated (<kind>)``. Excluded: ``EXCLUDED_WHY``'s words for the note, else the note's first
    clause (``recorded at 100 Hz, below REVE's 200 Hz input``).
    """
    note, lic = r.get("note", ""), r.get("licence", "")
    if r["status"] == BLOCKED:
        if re.search(r"(^|-)ND(-|$)", lic):
            return f"No Derivatives licence ({lic})"
        return f"licence {lic} forbids a converted copy" if lic else "no licence stated"
    if r["status"] == GATED:
        m = re.match(r"gated \(([^)]+)\)", note)
        return (
            f"gated ({m.group(1)}): redistribution forbidden"
            if m
            else "gated: redistribution forbidden"
        )
    if r["status"] == EXCLUDED:
        for pat, words in EXCLUDED_WHY:
            if re.search(pat, note):
                return words
        first = re.sub(r"^excluded from the corpus:\s*", "", note).split(";")[0].strip()
        return first or "not a dataset for the corpus"
    return ""


def public_atlas(text: str) -> str:
    """``atlas.csv`` as the pages publish it: ``reason`` derived in place of ``note``, without ``DROP_COLUMNS``."""
    reader = csv.DictReader(io.StringIO(text))
    fields = [
        f for f in reader.fieldnames or [] if f not in DROP_COLUMNS and f != "reason"
    ]
    fields.insert(
        fields.index("link") if "link" in fields else len(fields), "reason"
    )  # where the note stood
    buf = io.StringIO()
    w = csv.DictWriter(
        buf, fieldnames=fields, lineterminator="\n", extrasaction="ignore"
    )
    w.writeheader()
    for r in reader:
        r["status"] = RENAMED.get(r["status"], r["status"])
        w.writerow(dict(r, reason=derive_reason(r)))
    return buf.getvalue()


def public_table(text: str) -> str:
    """The corpus table as the pages publish it: the source's columns in their order, without ``TABLE_DROP``, with one
    converted status.
    """
    reader = csv.DictReader(io.StringIO(text))
    fields = [f for f in reader.fieldnames or [] if f not in TABLE_DROP]
    buf = io.StringIO()
    w = csv.DictWriter(
        buf, fieldnames=fields, lineterminator="\n", extrasaction="ignore"
    )
    w.writeheader()
    w.writerows(dict(r, status=RENAMED.get(r["status"], r["status"])) for r in reader)
    return buf.getvalue()


def derive_electrodes(buckets_csv: Path, bank_json: Path) -> dict:
    bank = json.loads(bank_json.read_text(encoding="utf-8"))
    buckets = read_buckets(buckets_csv)
    return {
        "about": "Electrode positions used by the channel sets of the eegdash-corpus-reve-v0 Zarr store (hours, datasets, "
        "buckets), derived from the converter's position bank (REVE's public bank and MNE's BioSemi-160/256 "
        "templates; coordinates in metres, head-centred, x right, y anterior, z up, rounded to 1e-4 m); case-fold "
        "spellings sharing a coordinate are merged. 'unplaced' lists the channel names the bank lacks, which the "
        "converter placed from their dataset's own coordinates (not drawn). Generated by "
        "docs/plot_corpus/sync_data.py, do not hand-edit.",
        "electrodes": aggregate_positions(buckets, bank),
        "unplaced": unplaced_names(buckets, bank),
    }


def dump_electrodes(derived: dict) -> str:
    """One electrode per line, so a resync diffs per position."""
    lines = ",\n".join(
        "  " + json.dumps(e, ensure_ascii=False) for e in derived["electrodes"]
    )
    unplaced = ",\n".join(
        "  " + json.dumps(u, ensure_ascii=False) for u in derived.get("unplaced", [])
    )
    return (f'{{\n "about": {json.dumps(derived["about"])},\n "electrodes": [\n{lines}\n ],\n'
            f' "unplaced": [\n{unplaced}\n ]\n}}\n')  # fmt: skip


def sync(
    src: Path, out: Path, allow_dirty: bool, synced: str, extra_deny: list[str]
) -> dict:
    src = src.resolve()
    dirty = bool(git(src, "status", "--porcelain").strip())
    if dirty and not allow_dirty:
        raise SystemExit(
            f"{src} has uncommitted changes: commit them or pass --allow-dirty"
        )
    commit = git(src, "rev-parse", "HEAD").strip()
    texts = {
        name: (src / rel).read_text(encoding="utf-8")
        for name, rel in SOURCES.items()
        if name not in OPTIONAL or (src / rel).is_file()
    }
    texts["atlas.csv"] = public_atlas(texts["atlas.csv"])
    texts[TABLE] = public_table(texts[TABLE])
    derived = derive_electrodes(
        src / SOURCES["eegdash-corpus-reve-v0-channels.csv"], src / BANK
    )
    texts[DERIVED] = dump_electrodes(derived)
    hits = scan(texts, DENY + PUBLIC + author_patterns(src) + extra_deny)
    if hits:
        raise SystemExit(
            "refused, internal or unreleased names or paths in the data:\n  "
            + "\n  ".join(hits)
        )
    out.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out / name).write_text(text, encoding="utf-8")
    read_rows(
        out / "atlas.csv"
    )  # refuses an unknown status before the manifest is written
    read_optional(
        out / "eegdash-corpus-reve-v0-recordings.csv", RECORDING_COLUMNS
    )  # refuses a header that misses a column
    read_optional(out / "eegdash-corpus-demographics.csv", DEMOGRAPHIC_COLUMNS)
    read_table(out / TABLE)  # refuses a missing column or a repeated dataset id
    manifest = {
        "about": "Generated by docs/plot_corpus/sync_data.py, do not hand-edit.",
        "source_commit": commit,
        "dirty": dirty,
        "synced": synced,
        "files": {name: {"source": SOURCES.get(name, f"derived from {BANK} and the channel sets"),
                         "sha256": sha256(out / name), "rows": rows_of(out / name)} for name in FILES
                  if name in texts},
    }  # fmt: skip
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def check(out: Path) -> list[str]:
    """Mismatches between the files and MANIFEST.json (empty = clean)."""
    manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
    errs = []
    for name, meta in manifest["files"].items():
        p = out / name
        if not p.is_file():
            errs.append(f"{name}: missing")
        elif sha256(p) != meta["sha256"]:
            errs.append(
                f"{name}: sha256 differs from MANIFEST.json (hand-edited? resync)"
            )
        elif rows_of(p) != meta["rows"]:
            errs.append(f"{name}: {rows_of(p)} rows, MANIFEST.json says {meta['rows']}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--from",
        dest="src",
        type=Path,
        help=f"the source repository (holds {ATLAS}/)",
    )
    ap.add_argument(
        "--out", type=Path, default=DATA, help="data folder (default plot_corpus/data)"
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="re-hash the data files against MANIFEST.json",
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="sync from a source tree with uncommitted changes",
    )
    ap.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="sync date recorded in MANIFEST.json",
    )
    ap.add_argument(
        "--deny-file", type=Path, help="extra deny patterns (regex), one per line"
    )
    a = ap.parse_args(argv)
    if a.check:
        errs = check(a.out)
        print("\n".join(errs) if errs else f"{a.out}: clean")
        return 1 if errs else 0
    if not a.src:
        ap.error("--from is required unless --check")
    extra = (
        [ln.strip() for ln in a.deny_file.read_text().splitlines() if ln.strip()]
        if a.deny_file
        else []
    )
    m = sync(a.src, a.out, a.allow_dirty, a.date, extra)
    for name, meta in m["files"].items():
        print(f"{name}: {meta['rows']} rows, sha256 {meta['sha256'][:12]}")
    print(
        f"source {m['source_commit'][:12]}{' (dirty)' if m['dirty'] else ''}, synced {m['synced']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
