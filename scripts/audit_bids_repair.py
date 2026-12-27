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

A cut file is ``ok`` if a reader takes its length from its size and says
nothing. Discovery makes the default list, so ``not_listed`` needs
``--recordings``. ``warnings`` does not keep INFO repair notes.
A successful read shows readability, not signal fidelity.
"""

import argparse
import csv
import hashlib
import json
import logging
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
# What EEGDash and its readers say when they crop a cut file and read the rest.
CUT = re.compile(r"truncated (data file|file|eeglab)|meg4 ends inside", re.I)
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
    return read_raw_bids(get_bids_path_from_fname(folder / name, check=False))


def open_eegdash(folder: Path, name: str):
    from eegdash import EEGDashDataset
    from eegdash.local_bids import discover_local_bids_records

    # EEGDashDataset cannot be built empty, so ask its discovery first.
    records = discover_local_bids_records(folder, {"dataset": folder.name})
    if name not in [record["bids_relpath"] for record in records]:
        raise NotListed("not listed by EEGDash local discovery")
    ds = EEGDashDataset(cache_dir=folder.parent, dataset=folder.name, download=False)
    return next(r for r in ds.datasets if r.record["bids_relpath"] == name).raw


def digest(folder: Path) -> str:
    """One SHA-256 over the names and contents of every file under ``folder``."""
    total = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        with path.open("rb") as f:
            content = hashlib.file_digest(f, "sha256").hexdigest()
        total.update(f"{path.relative_to(folder).as_posix()}\0{content}\n".encode())
    return total.hexdigest()


def copy_inputs(root: Path, name: str, dest: Path) -> None:
    """Copy the root files and the top-level folder that holds ``name``."""
    # shortcut: one copy per read, so cost grows with the square of the runs in
    # a top-level folder; reuse an unchanged copy if a large subject needs it.
    if not (root / name).exists():
        raise FileNotFoundError(f"{name}: no file (or a dangling link) in BIDS_ROOT")
    dest.mkdir()
    for path in root.iterdir():
        if path.is_file():
            shutil.copy2(path, dest)
    top = Path(name).parts[0]
    if (root / top).is_dir():
        # A dangling git-annex link is left out: missing file, not a failed copy.
        dangling = lambda d, names: [n for n in names if not Path(d, n).exists()]  # noqa: E731
        shutil.copytree(root / top, dest / top, ignore=dangling)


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
    if row["outcome"] == "ok" and CUT.search(row["warnings"]):
        row["outcome"] = "incomplete"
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

    frozen = args.output.with_suffix(".recordings.txt")
    frozen.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    rows, codes = {}, []
    for path in PATHS:
        result = args.output.with_suffix(f".{path}.jsonl")
        result.unlink(missing_ok=True)
        command = [sys.executable, __file__, str(root), "--path", path]
        command += ["--recordings", str(frozen), "--output", str(result)]
        codes.append(subprocess.run(command).returncode)
        lines = result.read_text("utf-8").splitlines() if result.exists() else []
        done = {row["recording"]: row for row in map(json.loads, lines)}
        for name in names:
            missing = {"recording": name, "path": path, "outcome": "not_run"}
            missing["first_error"] = f"process exited with code {codes[-1]}"
            rows[name, path] = done.get(name, missing)

    # A reader may crop a truncated file, so hold both to the larger count.
    for name in names:
        pair = [rows[name, path] for path in PATHS]
        expected = max(row.get("samples_expected") or 0 for row in pair)
        for row in pair:
            row["samples_expected"] = expected or ""
            if row["outcome"] == "ok" and row["samples_read"] < expected:
                row["outcome"] = "incomplete"

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    for path in PATHS:
        print(path, dict(Counter(rows[name, path]["outcome"] for name in names)))
    if any(codes) or "not_run" in {row["outcome"] for row in rows.values()}:
        sys.exit(1)


if __name__ == "__main__":
    main()
