"""Compare native MNE-BIDS and EEGDash reads of the same local recordings.

    python scripts/audit_bids_repair.py BIDS_ROOT [--recordings LIST] [--output CSV]

``BIDS_ROOT`` is a dataset directory named after its dataset. The list (paths
in it, one a line) comes from ``--recordings`` or local discovery, and is saved
as ``<CSV stem>.recordings.txt``. ``mne_bids.read_raw_bids`` reads it in a
process that never imports EEGDash, ``EEGDashDataset(...).datasets`` in another.
Each read uses a temporary copy of the root files and one top-level folder.
``outcome``: ``ok``, ``incomplete`` (stopped, short, or cut), ``no_raw``,
``not_listed`` (by EEGDash), ``error``, ``not_run`` (no copy, or the process
ended; rows finished before that stay in ``<CSV stem>.<path>.jsonl``).

A warning from either reader for a cut file or a missing split marks both rows
of a recording. Cut detection depends on the readers' own messages (``CUT``),
so a message that is not known there can be missed. A cut file is ``ok`` if a
reader takes its length from its size and neither reader says so. MNE gives its
EDF/BDF cut warning also for a whole file whose header record count is wrong or
-1, so that file is ``incomplete`` too, as is a FIF file that lost only its end
tags. EEGDash can drop the samples that not all MEF channels have and keep
``ok``; its ``warnings`` cell says so.
A dangling link or git-annex pointer text is no data and is not copied.
Discovery makes the default list and leaves out a dangling recording, so
``--recordings`` is needed to account for one and to get ``not_listed``.
``warnings`` does not keep INFO repair notes. EEGDash silences MNE's own
warnings, so an empty cell on its rows does not mean a clean read.
A successful read shows readability, not signal fidelity.
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # imports nothing yet

CHUNK = 10_000  # samples per get_data call, to bound memory
# What EEGDash and its readers say when they read the rest of a cut recording.
CUT = re.compile(
    r"truncated (data file|file|eeglab)|meg4 ends inside|does not match the file size"
    r"|next file .+ does not exist|reading the splits present|invalid tag with only",
    re.I,
)
PATHS = ("native", "eegdash")
FIELDS = (
    "recording path outcome samples_read samples_expected "
    "first_error warnings input_sha256 inputs_changed"
).split()


class NotListed(Exception):
    """EEGDash built a dataset without this recording."""


def open_native(folder: Path, name: str):
    from mne_bids import get_bids_path_from_fname, read_raw_bids

    # The inferred root also serves files under sourcedata/ or derivatives/.
    path = get_bids_path_from_fname(folder / name, check=False)
    # The user's MNE log level must not hide the warning that a file is cut.
    return read_raw_bids(path, verbose="WARNING")


def open_eegdash(folder: Path, name: str):
    from eegdash import EEGDashDataset
    from eegdash.local_bids import discover_local_bids_records

    records = discover_local_bids_records(folder, {"dataset": folder.name})
    found = [record for record in records if record["bids_relpath"] == name]
    if not found:
        raise NotListed("not listed by EEGDash local discovery")
    return EEGDashDataset(cache_dir=folder.parent, records=found).datasets[0].raw


def digest(folder: Path) -> str:
    """One SHA-256 over the names and contents of every file under ``folder``."""
    total = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        with path.open("rb") as f:
            content = hashlib.file_digest(f, "sha256").hexdigest()
        total.update(f"{path.relative_to(folder).as_posix()}\0{content}\n".encode())
    return total.hexdigest()


def has_content(path: Path) -> bool:
    """False for a dangling link, or git-annex pointer text in place of data."""
    if path.is_file() and path.stat().st_size < 512:
        return b"/annex/objects/" not in path.read_bytes()
    return path.exists()


def copy_inputs(root: Path, name: str, dest: Path) -> None:
    """Copy the root files and the top-level folder that holds ``name``."""
    # shortcut: one copy per read, so cost grows with the square of the runs in
    # a top-level folder; reuse an unchanged copy if a large subject needs it.
    if not has_content(root / name):
        raise FileNotFoundError(f"{name}: no file or no content in BIDS_ROOT")
    dest.mkdir()
    for path in root.iterdir():
        if path.is_file():
            shutil.copy2(path, dest)
    top = Path(name).parts[0]
    if (root / top).is_dir():
        # Unfetched git-annex files are left out: missing, not a failed copy.
        absent = lambda d, names: [n for n in names if not has_content(Path(d, n))]  # noqa: E731
        shutil.copytree(root / top, dest / top, ignore=absent)


def audit_one(open_raw, root: Path, name: str, messages: list[str]) -> dict:
    """Read one recording from its own copy; every failure becomes a row."""
    row = dict.fromkeys(FIELDS, "") | {"recording": name, "samples_read": 0}
    messages.clear()
    with (
        tempfile.TemporaryDirectory() as tmp,
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", UserWarning)
        warnings.simplefilter("always", RuntimeWarning)
        folder = Path(tmp).resolve() / root.name  # discovery rejects a linked TMPDIR
        try:
            copy_inputs(root, name, folder)
            row["input_sha256"] = digest(folder)
            raw = open_raw(folder, name)
            if raw is None:
                row["outcome"] = "no_raw"
            else:
                row["samples_expected"] = int(raw.n_times)  # np.int64 after a crop
                for start in range(0, raw.n_times, CHUNK):
                    chunk = raw.get_data(start=start, stop=start + CHUNK)
                    row["samples_read"] += chunk.shape[1]
                row["outcome"] = "ok" if row["samples_read"] else "incomplete"
                note = raw.info.get("description") or ""  # EEGLAB salvage says it here
                messages += [note] if CUT.search(note) else []
        except NotListed as exc:
            row["outcome"], row["first_error"] = "not_listed", str(exc)
        except Exception as exc:
            row["outcome"] = "incomplete" if row["samples_expected"] else "error"
            row["first_error"] = " ".join(f"{type(exc).__name__}: {exc}".split())
        if row["input_sha256"]:
            row["inputs_changed"] = digest(folder) != row["input_sha256"]
        else:
            row["outcome"] = "not_run"
    seen = [str(w.message) for w in caught] + messages
    row["warnings"] = " | ".join(dict.fromkeys(" ".join(m.split()) for m in seen))
    # The copy's random directory would make two audits of the same data differ.
    for field in ("first_error", "warnings"):
        row[field] = row[field].replace(f"{folder.parent}{os.sep}", "")
    return row


def run_path(path: str, root: Path, names: list[str], output: Path) -> None:
    """Child process: audit ``names`` with one reader, a JSON line each."""
    if path == "eegdash":
        import eegdash.logging  # noqa: F401  (replaces the root log handlers)
    messages: list[str] = []
    handler = logging.Handler(logging.WARNING)
    handler.emit = lambda record: messages.append(record.getMessage())
    logging.getLogger().addHandler(handler)
    open_raw = open_native if path == "native" else open_eegdash
    with output.open("w", encoding="utf-8") as out:
        for name in names:
            row = audit_one(open_raw, root, name, messages) | {"path": path}
            if path == "native" and "eegdash" in sys.modules:
                sys.exit("the native process imported eegdash")
            out.write(json.dumps(row) + "\n")
            out.flush()


def run_readers(root: Path, names: list[str], output: Path) -> tuple[dict, bool]:
    """Run each reader in its own process: rows by (name, path), and any failure."""
    frozen = output.with_suffix(".recordings.txt")
    frozen.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    rows, failed = {}, False
    for path in PATHS:
        result = output.with_suffix(f".{path}.jsonl")
        result.unlink(missing_ok=True)
        command = [sys.executable, __file__, str(root), "--path", path]
        command += ["--recordings", str(frozen), "--output", str(result)]
        code = subprocess.run(command).returncode
        failed = failed or code != 0
        lines = result.read_text("utf-8").splitlines() if result.exists() else []
        done = {row["recording"]: row for row in map(json.loads, lines)}
        for name in names:
            missing = {"recording": name, "path": path, "outcome": "not_run"}
            missing["first_error"] = f"process exited with code {code}"
            rows[name, path] = done.get(name, missing)
    return rows, failed


def judge_pair(pair: list[dict]) -> None:
    """Judge the two rows of one recording by what either reader saw."""
    # A reader may crop a cut file, so hold both to the larger count. EEGDash
    # hides MNE's warnings, so a cut warning from one reader counts for both.
    expected = max(row.get("samples_expected") or 0 for row in pair)
    cut = any(CUT.search(row.get("warnings") or "") for row in pair)
    for row in pair:
        row["samples_expected"] = expected or ""
        if row["outcome"] == "ok" and (cut or row["samples_read"] < expected):
            row["outcome"] = "incomplete"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="local BIDS dataset directory")
    parser.add_argument("--recordings", type=Path, help="file: one path a line")
    parser.add_argument("--output", type=Path, default=Path("audit_results.csv"))
    parser.add_argument("--path", choices=PATHS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()

    if args.recordings:
        lines = args.recordings.read_text(encoding="utf-8").splitlines()
        names = [Path(line.strip()).as_posix() for line in lines if line.strip()]
        names = list(dict.fromkeys(names))
    else:
        from eegdash.local_bids import discover_local_bids_records

        records = discover_local_bids_records(root, {"dataset": root.name})
        names = sorted(record["bids_relpath"] for record in records)
    if not names or any(Path(n).is_absolute() or ".." in Path(n).parts for n in names):
        parser.error("need at least one recording, each a path inside BIDS_ROOT")
    if args.output.resolve().is_relative_to(root):
        parser.error("--output must be outside BIDS_ROOT: it would change the inputs")

    if args.path:
        run_path(args.path, root, names, args.output)
        return

    rows, failed = run_readers(root, names, args.output)
    for name in names:
        judge_pair([rows[name, path] for path in PATHS])

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    for path in PATHS:
        print(path, dict(Counter(rows[name, path]["outcome"] for name in names)))
    if failed or "not_run" in {row["outcome"] for row in rows.values()}:
        sys.exit(1)


if __name__ == "__main__":
    main()
