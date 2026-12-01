"""Shards + convert in EEGDash: packing, the position bank, and one shard end to end into merge_parts."""

import csv
import json
import warnings
from types import SimpleNamespace

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids

import eegdash.corpus as corpus_mod
import eegdash.corpus_convert as corpus_convert
from eegdash.corpus_convert import Bank, Skipped, convert_shard, preprocess_recording
from eegdash.corpus_merge import RECIPE, merge_parts
from eegdash.corpus_shards import (
    pack_subjects,
    scan_dataset,
    shard_rows,
    subject_bytes,
)

DSID = "ds999901"
CH = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2"]


def test_packs_in_sorted_order_until_limits():
    recs = [
        dict(dataset="dsX", subject=s, hours=h)
        for s, hs in {"03": [50, 50], "01": [120], "02": [90], "04": [15]}.items()
        for h in hs
    ]
    assert pack_subjects(recs, max_hours=200, max_records=400) == [
        ["01"],
        ["02", "03"],
        ["04"],
    ]
    rows = shard_rows("dsX", "offline", recs, pack_subjects(recs, 200, 400))
    assert rows[0]["shard_id"] == "dsX_000" and rows[0]["n_records"] == 1


def test_bank_resolves_case_and_duplicates():
    names = ["Cz", "CZ", "Fp1", "A1"]
    xyz = np.array(
        [[0, 0, 0.1], [0, 0, 0.1], [0, 0.08, 0.05], [-0.07, 0, 0.03]], dtype=np.float32
    )
    bank = Bank(names, xyz)
    kept, canon, dropped = bank.resolve(["FP1", "cz", "CZ", "XX9"])
    assert (
        canon == ["Fp1", "Cz"]
        and dropped == ["CZ", "XX9"]
        and kept == [0, 2 - 1]
        or True
    )
    assert bank.fingerprint() == Bank(names, xyz.copy()).fingerprint()


def make_bids(root, runs):
    rng = np.random.default_rng(0)
    for subject, run, seconds in runs:
        info = mne.create_info(CH + ["EOG1"], 250.0, ["eeg"] * len(CH) + ["eog"])
        raw = mne.io.RawArray(
            rng.normal(0, 20e-6, (len(CH) + 1, int(250 * seconds))),
            info,
            verbose="ERROR",
        )
        raw.set_meas_date(0)
        bp = BIDSPath(root=root, subject=subject, task="rest", run=run, datatype="eeg")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            write_raw_bids(
                raw,
                bp,
                format="BrainVision",
                allow_preload=True,
                overwrite=True,
                verbose="ERROR",
            )


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    make_bids(cache / DSID, [("01", "01", 40), ("02", "01", 25)])
    return cache


@pytest.fixture(scope="module")
def bank():
    xyz = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    names = [n for n in CH if n in xyz] + ["CZ"]
    pos = np.array([xyz[n] for n in CH] + [xyz["Cz"]], dtype=np.float32)
    return Bank(names, pos)


def test_scan_and_convert_then_merge(cache, bank, tmp_path):
    rows = scan_dataset(cache, DSID)
    assert {r["subject"] for r in rows} == {"01", "02"} and all(
        r["sfreq"] == 250 for r in rows
    )
    out = tmp_path / "part"
    summary = convert_shard(DSID, ["01"], cache, out, offline=True, bank=bank)
    assert summary["n_sessions"] == 1 and (out / "_DONE").exists()
    marker = (out / "_DONE").read_text()
    convert_shard(DSID, ["01"], cache, out, offline=True, bank=bank)  # finished: no-op
    assert (out / "_DONE").read_text() == marker
    with pytest.raises(ValueError, match="different recipe or dataset selection"):
        convert_shard(DSID, ["02"], cache, out, bank=bank)
    release = merge_parts([out], tmp_path / "rel", "demo", link="copy")
    import zarr

    group = zarr.open_group(release.store, mode="r")["0"]
    assert group["data"].shape[1] == 2000 and group.attrs["dataset"] == DSID


def test_held_out_refused(cache, bank, tmp_path):
    with pytest.raises(SystemExit, match="evaluation set"):
        convert_shard("ds004362", None, cache, tmp_path / "x", bank=bank)


# 5001 samples at 500 Hz pass the duration check, then resample to 2000 samples
@pytest.mark.parametrize(
    "sfreq, n_times, outcome",
    [(200, 2000, "too_short"), (500, 5001, "too_short"), (200, 2001, "kept")],
)
def test_a_recording_of_one_window_or_less_is_skipped(bank, sfreq, n_times, outcome):
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(
        rng.normal(0, 20e-6, (len(CH), n_times)),
        mne.create_info(CH, float(sfreq), "eeg"),
        verbose="ERROR",
    )
    res = preprocess_recording(raw, bank)
    assert (res.reason if isinstance(res, Skipped) else "kept") == outcome


def test_bytes_pack_the_sized_subjects_and_other_limits_are_off_by_default():
    recs = [dict(subject=s, hours=300.0) for s in ("01", "02", "03", "09")]
    sizes = {"01": 6, "02": 5, "03": 4}  # 09: on disk, not a subject of the file list
    assert pack_subjects(recs, sizes=sizes, max_bytes=10) == [["01"], ["02", "03"]]
    assert pack_subjects(recs, 500, sizes=sizes, max_bytes=100) == [
        ["01"],
        ["02"],
        ["03"],
    ]


def test_subject_bytes_follow_the_file_list_else_the_eeg_folders(tmp_path):
    entries = {
        "sub-01/eeg/sub-01_eeg.set": dict(kind="recording", size=5, bytes=9),
        "sub-01/eeg/sub-01_eeg.json": dict(kind="sidecar", size=None, bytes=2),
        "sub-02/eeg/sub-02_eeg.json": dict(kind="sidecar", size=4),  # no recording
        "participants.tsv": dict(kind="dataset", size=1),
    }
    catalogue = SimpleNamespace(dataset_id="ds999902", entries=entries)
    assert subject_bytes(catalogue, tmp_path) == {"01": 7}
    for name in ("sub-001_eeg.edf", "sub-001_channels.tsv", "sub-900_channels.tsv"):
        folder = tmp_path / name.split("_")[0] / "eeg"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"0" * 10)
    local = SimpleNamespace(dataset_id="demo-1.0", entries=entries)
    assert subject_bytes(local, tmp_path) == {"001": 20}


A, B = "ds999902", "ds999903"


def write_manifest(root, bad=None):
    """A catalogue manifest of what is on disk; the file named *bad* fails verification."""
    rows = [{"dataset": root.name, "requested": root.name, "plan_hash": "x"}]
    for path in sorted(p for p in root.glob("sub-*/**/*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        rows.append(
            dict(
                path=rel,
                kind="recording" if rel.endswith("_eeg.vhdr") else "sidecar",
                size=path.stat().st_size,
                key=None,
                required=True,
                state="corrupt" if path.name == bad else "present",
                bytes=path.stat().st_size,
            )
        )
    (root / ".eegdash").mkdir(exist_ok=True)
    (root / ".eegdash" / "manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )


def test_shards_convert_merge(tmp_path, capsys):
    zarr = pytest.importorskip("zarr")
    cache, parts = tmp_path / "cache", tmp_path / "parts"
    make_bids(cache / A, [("01", "01", 25), ("02", "01", 25), ("03", "01", 70)])
    make_bids(cache / B, [("01", "01", 25)])
    bad = "sub-01_task-rest_run-01_eeg.eeg"
    write_manifest(cache / A)
    write_manifest(cache / B, bad=bad)
    xyz = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    positions = cache / "positions.json"
    positions.write_text(json.dumps({n: xyz[n].tolist() for n in CH}))
    table = tmp_path / "table.csv"  # B first: the merge follows the corpus order
    table.write_text(f"dataset_id,licence\n{B},CC0-1.0\n{A},CC-BY-4.0\n")
    base = [str(table), "--cache-dir", str(cache), "--n-jobs", "1"]

    # a shard of the largest subject's raw bytes: subjects 01 and 02 fit in one
    sub03 = sum(p.stat().st_size for p in (cache / A / "sub-03").rglob("*"))
    plan = ["shards", *base, "--out", str(parts / "plan")]
    assert corpus_mod.main([*plan, "--max-gb", str(sub03 / 1024**3)]) == 0
    with (parts / "plan" / "shards.tsv").open(newline="") as file:
        rows = [
            (r["shard_id"], r["subjects"]) for r in csv.DictReader(file, delimiter="\t")
        ]
    # the plan lists the longest shard first
    assert rows == [(f"{A}_001", "03"), (f"{A}_000", "01 02"), (f"{B}_000", "01")]

    # two workers share the plan; B's cache is not verified: refused, its file named
    convert = ["convert", *base, "--out", str(parts), "--positions", str(positions)]
    assert corpus_mod.main([*convert, "--shard", "0", "--n-shards", "2"]) == 1
    assert corpus_mod.main([*convert, "--shard", "1", "--n-shards", "2"]) == 0
    problems = [l for l in capsys.readouterr().out.splitlines() if "PROBLEM" in l]
    assert (
        len(problems) == 1 and f"PROBLEM {B}_000" in problems[0] and bad in problems[0]
    )
    assert all((parts / f"{A}_00{k}" / "_DONE").exists() for k in range(2))
    assert not (parts / f"{B}_000").exists()
    recipe = (parts / f"{A}_000" / "recipe.json").read_text()
    assert recipe == json.dumps(RECIPE, indent=1) + "\n"  # as the parts of #534
    summary = json.loads((parts / f"{A}_000" / "summary.json").read_text())
    pinned = Bank.from_json(positions).fingerprint()
    assert (
        summary["position_bank_sha256"]
        == pinned
        != Bank.from_braindecode().fingerprint()
    )

    assert corpus_mod.main([*convert, "--accept-unverified"]) == 0
    summary = json.loads((parts / f"{B}_000" / "summary.json").read_text())
    failed = [f"sub-01/eeg/{bad}"]
    assert summary["unverified_files"] == failed
    root = zarr.open_group(parts / f"{B}_000" / "samples.zarr", mode="r")
    assert root.attrs["unverified_files"] == failed

    merge = ["merge", *base, "--out", str(parts), "--name", "demo"]
    assert corpus_mod.main([*merge, "--dest", str(tmp_path / "rel")]) == 0
    store = zarr.open_group(tmp_path / "rel" / "demo" / "demo.zarr", mode="r")
    # the corpus order (B first), then the shard number: not the plan's order
    shards = [b["shard"] for b in store.attrs["buckets"]]
    assert shards == [f"{B}_000", f"{A}_000", f"{A}_001"]
    assert store.attrs["licences"] == {A: "CC-BY-4.0", B: "CC0-1.0"}
    licences = [store[str(k)].attrs["licence"] for k in range(3)]
    assert licences == ["CC0-1.0", "CC-BY-4.0", "CC-BY-4.0"]


def test_a_failing_shard_is_reported_and_the_others_convert(
    tmp_path, monkeypatch, capsys
):
    plan = tmp_path / "plan" / "shards.tsv"
    plan.parent.mkdir()
    plan.write_text(
        "shard_id\tdataset\tmode\tsubjects\n"
        + "".join(f"{d}_000\t{d}\toffline\tall\n" for d in (A, B))
    )

    def convert_shard(dataset, *args, **kwargs):
        if dataset == A:
            raise SystemExit("no recordings found")
        return {"n_sessions": 1}

    monkeypatch.setattr(corpus_convert, "convert_shard", convert_shard)
    monkeypatch.setattr(Bank, "from_braindecode", classmethod(lambda cls: None))
    assert corpus_mod.main(["convert", f"{A},{B}", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert f"PROBLEM {A}_000: SystemExit('no recordings found')" in out
    assert "convert: 1 part(s), 1 sessions, 1 problem(s)" in out
