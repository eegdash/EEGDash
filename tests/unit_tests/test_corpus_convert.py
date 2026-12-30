"""Shards + convert in EEGDash: packing, the position bank, and one shard end to end into merge_parts."""

import csv
import hashlib
import importlib
import json
import warnings
from itertools import product
from types import SimpleNamespace

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids

import eegdash.corpus as corpus_mod
import eegdash.corpus_convert as corpus_convert
import eegdash.corpus_merge as corpus_merge
import eegdash.corpus_shards as corpus_shards
from eegdash.corpus_convert import (
    Bank,
    Prepared,
    Skipped,
    ZarrGroupWriter,
    convert_shard,
    preprocess_recording,
)
from eegdash.corpus_merge import merge_parts
from eegdash.corpus_shards import (
    pack_subjects,
    plan_shards,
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
    assert bank.resolve(["FP1", "cz", "CZ", "XX9"]) == (
        [0, 1],
        ["Fp1", "Cz"],
        ["CZ", "XX9"],
    )
    assert bank.fingerprint() == Bank(names, xyz.copy()).fingerprint()


@pytest.mark.parametrize(
    "cap,rings", [(128, "ABCD"), (160, "ABCDE"), (256, "ABCDEFGH")]
)
def test_ring_labels_select_one_cap(cap, rings):
    labels = [f"{ring}{i}" for ring in rings for i in range(1, 33)]
    names = [f"biosemi128_{label}" for label in labels[:128]] + ["A1", "E1"]
    bank = Bank(
        *corpus_convert.with_biosemi_templates(names, np.zeros((len(names), 3)))
    )
    assert bank.resolve(labels) == (
        list(range(cap)),
        [f"biosemi{cap}_{label}" for label in labels],
        [],
    )


@pytest.mark.parametrize("layout", ["translated", "too_few", "mirrored"])
def test_only_aligned_scalp_electrodes_are_added(tmp_path, layout):
    names = CH + ["F3"]
    xyz = np.array(list(product((-0.05, 0.05), repeat=3)))
    bank = Bank(names, xyz)
    # The sidecar uses millimetres and a different origin.
    points = xyz * 1000 + 100
    if layout == "mirrored":
        points[:, 0] *= -1
    if layout == "too_few":
        points = points[:-1]
    path = tmp_path / "sub-01_electrodes.tsv"
    rows = [f"{n}\t{x}\t{y}\t{z}\n" for n, (x, y, z) in zip(names, points)]
    path.write_text(
        "name\tx\ty\tz\n"
        + "".join(rows)
        + "CB1\t100\t120\t130\nEOG\t130\t130\t110\nbad\tn/a\t0\t0\norigin\t0\t0\t0\n"
    )
    channels = ["EEG cb1", "EOG", "bad", *names]
    raw = mne.io.RawArray(
        np.zeros((len(channels), 3000)), mne.create_info(channels, 250, "misc")
    )
    result = preprocess_recording(raw, bank, electrodes=path)
    extra = ["CB1"] if layout == "translated" else []
    assert result.typed_from_names and result.aligned == extra
    assert result.names == sorted(names + extra)
    if extra:
        np.testing.assert_allclose(
            result.positions[result.names.index("CB1")], [0, 0.02, 0.03], atol=1e-7
        )


@pytest.mark.parametrize("case", ["placed", "no_landmarks", "other_frame", "off_scalp"])
def test_landmarks_place_a_cap_the_bank_cannot_name(tmp_path, case):
    """nm000152 names its electrodes EEG001 to EEG017 and gives their coordinates: 105 recordings were skipped."""
    truth = mne.channels.make_standard_montage("colin27_1005").get_positions()
    labels = "Fp1 Fp2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 Fz".split()
    bank = Bank(list(truth["ch_pos"]), np.array(list(truth["ch_pos"].values())))
    # A biosemi64 head: its own electrode positions and its own landmarks, in millimetres.
    cap = mne.channels.make_standard_montage("biosemi64").get_positions()
    marks = {
        k: (cap[n] * 1000).tolist()
        for k, n in (("NAS", "nasion"), ("LPA", "lpa"), ("RPA", "rpa"))
    }
    names = [f"EEG{i:03d}" for i in range(1, 18)]
    xyz = np.array([cap["ch_pos"][n] for n in labels]) * 1000
    if case == "off_scalp":
        xyz *= 3
    if case == "no_landmarks":
        del marks["NAS"]
    path = tmp_path / "sub-1_space-CapTrak_electrodes.tsv"
    path.write_text(
        "name\tx\ty\tz\n"
        + "".join(f"{n}\t{x}\t{y}\t{z}\n" for n, (x, y, z) in zip(names, xyz))
    )
    path.with_name("sub-1_space-CapTrak_coordsystem.json").write_text(
        json.dumps(
            {
                "EEGCoordinateSystem": "CapTrak",
                "EEGCoordinateUnits": "mm",
                "AnatomicalLandmarkCoordinateSystem": "CapTrak",
                "AnatomicalLandmarkCoordinateUnits": "m"
                if case == "other_frame"
                else "mm",
                "AnatomicalLandmarkCoordinates": marks,
            }
        )
    )
    raw = mne.io.RawArray(np.zeros((17, 3000)), mne.create_info(names, 250, "eeg"))
    result = preprocess_recording(raw, bank, electrodes=path)
    if case != "placed":
        assert isinstance(result, Skipped) and result.reason == "lt3_resolvable"
        return
    assert result.names == names and result.aligned == names and not result.dropped
    want = np.array([truth["ch_pos"][n] for n in labels])
    rms = np.sqrt(((result.positions - want) ** 2).sum(1).mean())
    assert rms < corpus_convert.ALIGN_MAX_RMS_M


def make_bids(root, runs, annotations=None, channels=CH, sfreq=250.0):
    rng = np.random.default_rng(0)
    for subject, run, seconds in runs:
        info = mne.create_info(
            channels + ["EOG1"], sfreq, ["eeg"] * len(channels) + ["eog"]
        )
        raw = mne.io.RawArray(
            rng.normal(0, 20e-6, (len(channels) + 1, int(sfreq * seconds))),
            info,
            verbose="ERROR",
        )
        raw.set_meas_date(0)
        if annotations is not None:
            raw.set_annotations(annotations)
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
    xyz = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
    names = [n for n in CH if n in xyz] + ["CZ"]
    pos = np.array([xyz[n] for n in CH] + [xyz["Cz"]], dtype=np.float32)
    return Bank(names, pos)


def test_scan_and_convert_then_merge(cache, bank, tmp_path):
    rows = scan_dataset(cache, DSID)
    assert {r["subject"] for r in rows} == {"01", "02"} and all(
        r["sfreq"] == 250 for r in rows
    )
    out = tmp_path / "part"
    # no manifest: refused unless accepted, then every recording of the shard unverified
    with pytest.raises(ValueError, match="no manifest: run plan or download first"):
        convert_shard(DSID, ["01"], cache, out, offline=True, bank=bank)
    assert not out.exists()
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    summary = convert_shard(DSID, ["01"], cache, out, **kw)
    assert summary["n_sessions"] == 1 and (out / "_DONE").exists()
    assert summary["unverified_files"] == [
        "sub-01/eeg/sub-01_task-rest_run-01_eeg.vhdr"
    ]
    marker = (out / "_DONE").read_text()
    convert_shard(DSID, ["01"], cache, out, **kw)  # finished: no-op
    assert (out / "_DONE").read_text() == marker
    with pytest.raises(ValueError, match="different recipe or dataset selection"):
        convert_shard(DSID, ["02"], cache, out, **kw)
    with pytest.raises(ValueError, match="electrode bank"):
        convert_shard(
            DSID,
            ["01"],
            cache,
            out,
            bank=Bank(CH, np.zeros((len(CH), 3))),
            accept_unverified=True,
        )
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
    [
        (199, 3000, "sfreq_lt_200"),
        (200, 2000, "too_short"),
        (500, 5001, "too_short"),
        (200, 2001, "kept"),
    ],
)
def test_duration_and_sample_rate_limits(bank, sfreq, n_times, outcome):
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(
        rng.normal(0, 20e-6, (len(CH), n_times)),
        mne.create_info(CH, float(sfreq), "eeg"),
        verbose="ERROR",
    )
    res = preprocess_recording(raw, bank)
    assert (res.reason if isinstance(res, Skipped) else "kept") == outcome


# a constant channel leaves a band-pass residue (1e-21 to 3e-11 µV in reve-v0);
# amplitudes are powers of two so that the float32 mean and SD are exact
@pytest.mark.parametrize(
    "floor, sd_in, zeroed",
    [
        (1e-6, 2.0**-40, True),  # a residue of about 1e-12 µV
        (2.0**-20, 2.0**-20, True),  # an SD equal to the threshold is flat
        (1e-6, 2.0**4, False),  # a live channel
    ],
)
def test_a_flat_channel_is_stored_as_zeros(
    tmp_path, bank, monkeypatch, floor, sd_in, zeroed
):
    import zarr

    assert corpus_convert.FLAT_SD_UV == 1e-6
    monkeypatch.setattr(corpus_convert, "FLAT_SD_UV", floor)
    T = 4096
    probe = sd_in * np.where(np.arange(T) % 2, 2.0, 0.0)  # mean and SD sd_in
    live = np.random.default_rng(0).normal(0, 20, T)
    data = np.stack([probe, live], axis=1).astype("<f4")
    expected, live_stats = data.copy(), [data.mean(0)[1], data.std(0)[1]]
    writer = ZarrGroupWriter(tmp_path, DSID, bank, compress=False)
    writer.append(Prepared(data, ["Cz", "Fz"], [], 200.0), "r0", {})
    writer.finalize({})
    root = zarr.open_group(tmp_path / "samples.zarr", mode="r")
    if zeroed:
        expected[:, 0] = 0
    windows = expected[: 2 * 2000].reshape(2, 2000, 2)
    np.testing.assert_array_equal(root["0/data"][:], windows)  # Fz kept in every case
    stats = root["0/stats"][0]
    assert list(stats[:, 0]) == ([0, 0] if zeroed else [sd_in, sd_in])
    assert list(stats[:, 1]) == live_stats


def test_bytes_pack_the_sized_subjects_and_other_limits_are_off_by_default():
    recs = [dict(subject=s, hours=300.0) for s in ("01", "02", "03", "09")]
    sizes = {"01": 6, "02": 5, "03": 4}  # 09: on disk, not a subject of the file list
    assert pack_subjects(recs, sizes=sizes, max_bytes=10) == [["01"], ["02", "03"]]
    assert pack_subjects(recs, sizes=sizes, max_bytes=11) == [["01", "02"], ["03"]]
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
    (tmp_path / "sub-001" / "sub-001_scans.tsv").write_bytes(b"0" * 10)  # not eeg
    local = SimpleNamespace(dataset_id="demo-1.0", entries=entries)
    assert subject_bytes(local, tmp_path) == {"001": 20}


A, B, C = "ds999902", "ds999903", "ds999904"  # C: in no plan


def write_manifest(root, bad=()):
    """A catalogue manifest of what is on disk; the files named in *bad* fail verification."""
    rows = [{"dataset": root.name, "requested": root.name, "plan_hash": "x"}]
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        rows.append(
            dict(
                path=rel,
                kind="recording" if rel.endswith("_eeg.vhdr") else "sidecar",
                size=path.stat().st_size,
                key=None,
                required=True,
                state="corrupt" if path.name in bad else "present",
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
    write_manifest(cache / B, bad={bad})
    xyz = mne.channels.make_standard_montage("colin27_1005").get_positions()["ch_pos"]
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
    recipe = (parts / f"{A}_000" / "recipe.json").read_bytes()
    assert (  # the bytes the parts of #534 (8d687453) carry
        hashlib.sha256(recipe).hexdigest()
        == "251c8397bda9df3c355aa978ebbc251c34289953a08984ba3c1816ce728ae6af"
    )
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


def test_the_part_records_the_unverified_files_of_its_own_subjects(tmp_path, bank):
    make_bids(tmp_path / A, [("1", "01", 25), ("10", "01", 25)])
    eeg = "sub-10/eeg/sub-10_task-rest_run-01_eeg.eeg"
    write_manifest(tmp_path / A, bad={"participants.tsv", eeg.split("/")[-1]})
    # sub-1 is not sub-10; a dataset-level file is every shard's
    for subject, failed in [
        ("1", ["participants.tsv"]),
        ("10", ["participants.tsv", eeg]),
    ]:
        out = tmp_path / "parts" / subject
        summary = convert_shard(
            A, [subject], tmp_path, out, bank=bank, accept_unverified=True
        )
        assert summary["unverified_files"] == failed


@pytest.fixture
def plan(tmp_path, monkeypatch):
    """A plan of one shard for A and one for B in the working directory; no part converted."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "plan").mkdir()
    (tmp_path / "plan" / "shards.tsv").write_text(
        "shard_id\tdataset\tmode\tsubjects\n"
        + "".join(f"{d}_000\t{d}\toffline\tall\n" for d in (A, B))
    )

    def convert_shard(dataset, *args, **kwargs):
        if dataset == A:
            raise SystemExit("no recordings found" + "." * 400)
        return {"n_sessions": 1}

    monkeypatch.setattr(corpus_convert, "convert_shard", convert_shard)
    monkeypatch.setattr(Bank, "from_braindecode", classmethod(lambda cls: None))
    return tmp_path


def test_a_failing_shard_is_reported_and_the_others_convert(plan, capsys):
    assert corpus_mod.main(["convert", f"{A},{B}", "--out", str(plan)]) == 1
    out = capsys.readouterr().out
    prefix = f"PROBLEM {A}_000: "
    lines = [line for line in out.splitlines() if line.startswith(prefix)]
    assert lines[0].startswith(f"{prefix}SystemExit('no recordings found...")
    assert [len(line) for line in lines] == [len(prefix) + 300]  # cut at 300
    assert "convert: 1 part(s), 1 sessions, 1 problem(s)" in out


def test_a_dataset_missing_from_the_plan_is_reported_by_the_first_process(plan, capsys):
    convert = ["convert", f"{B},{C}", "--out", ".", "--n-shards", "2", "--shard"]
    assert [corpus_mod.main([*convert, k]) for k in "01"] == [1, 0]
    assert capsys.readouterr().out.count(f"PROBLEM {C}: not in the plan") == 1


@pytest.mark.parametrize("flag", ["--positions", "--positions-json"])
def test_the_converter_takes_the_bank_under_both_names(monkeypatch, flag):
    seen = {}
    monkeypatch.setattr(Bank, "from_json", classmethod(lambda cls, path: path))
    monkeypatch.setattr(
        corpus_convert, "convert_shard", lambda *a, **kw: seen.update(kw)
    )
    argv = ["--dataset", A, "--cache-dir", "c", "--out", "o", flag, "bank.json"]
    monkeypatch.setattr("sys.argv", ["corpus_convert", *argv])
    corpus_convert.main()
    assert seen["bank"] == "bank.json"


@pytest.mark.parametrize(
    "argv, code, message",
    [
        (["convert", f"{B},{C}"], 1, f"PROBLEM {C}: not in the plan (not on disk"),
        (
            ["convert", C, "--shard", "0"],
            1,
            f"PROBLEM {C}: not in the plan (not on disk",
        ),
        (["convert", B, "--shard", "1"], 1, "CONVERT REFUSED: shard 1 of 1"),
        (
            ["convert", B, "--out", "none"],
            1,
            "CONVERT REFUSED: none/plan/shards.tsv: no plan",
        ),
        (
            ["merge", B, "--out", "none"],
            1,
            "MERGE REFUSED: none/plan/shards.tsv: no plan",
        ),
        (
            ["merge", f"{B},{C}"],
            1,
            f"MERGE REFUSED: not in the plan (not on disk, or shards not run): {C}",
        ),
        (
            ["merge", f"{A},{B}"],
            1,
            f"MERGE REFUSED: 2 part(s) without _DONE: {A}_000, {B}_000; convert them, "
            "or remove from shards.tsv a shard that cannot write any session "
            "(its dataset's only shard: leave the dataset out of the corpus)",
        ),
        (["shards", B, "--max-gb", "0"], 2, "--max-gb must be positive"),
        (["shards", B, "--max-gb", "-1"], 2, "--max-gb must be positive"),
    ],
)
def test_the_command_line_refuses_with_a_message(plan, capsys, argv, code, message):
    try:  # the last --out wins
        result = corpus_mod.main(
            ["--out", ".", "--name", "demo", "--dest", "rel", *argv]
        )
    except SystemExit as err:
        result = err.code
    captured = capsys.readouterr()
    assert result == code and message in captured.out + captured.err


@pytest.mark.parametrize("task,expected", [("rest", 500), ("other", 250)])
def test_inherited_sidecar_or_header(tmp_path, task, expected):
    root = tmp_path / DSID
    make_bids(root, [("01", "01", 2)])
    next(root.rglob("*_eeg.json")).unlink()
    (root / f"task-{task}_eeg.json").write_text(
        json.dumps({"SamplingFrequency": 500, "RecordingDuration": 2})
    )
    (row,) = scan_dataset(tmp_path, DSID)
    assert (row["sfreq"], row["ntimes"]) == (expected, 2 * expected)


@pytest.mark.parametrize("subject", ["01", "02"])
def test_inherit_only_same_subject_electrodes(tmp_path, subject):
    path = tmp_path / "sub-01" / f"sub-{subject}_electrodes.tsv"
    path.parent.mkdir()
    path.touch()
    result = corpus_convert.find_electrodes_tsv(
        tmp_path, "sub-01/eeg/sub-01_task-rest_eeg.edf"
    )
    assert result == (path if subject == "01" else None)


@pytest.mark.parametrize("kind,reason", [("misc", "no_eeg"), ("eeg", "lt3_resolvable")])
def test_unmapped_channels(bank, kind, reason):
    raw = mne.io.RawArray(np.zeros((1, 3000)), mne.create_info(["unknown"], 250, kind))
    assert preprocess_recording(raw, bank).reason == reason


@pytest.mark.parametrize("offline", [True, False])
@pytest.mark.parametrize("error", ["empty iterable", "malformed record"])
def test_discovery_errors(tmp_path, offline, error):
    from unittest.mock import patch

    empty = error.startswith("empty")
    where = str(tmp_path / DSID) if offline else "EEGDash catalog"
    with patch("eegdash.EEGDashDataset", side_effect=ValueError(error)) as dataset:
        with pytest.raises(
            SystemExit if empty else ValueError, match=where if empty else error
        ):
            corpus_convert.discover_records(tmp_path, DSID, None, offline)
    dataset.assert_called_once_with(
        cache_dir=str(tmp_path), dataset=DSID, download=not offline, n_jobs=1
    )


def test_online_shards(tmp_path):
    rows, summary = plan_shards(tmp_path, tmp_path, online_ids=[DSID])
    assert summary[DSID] == {"status": "online", "n_shards": 1}
    assert rows[0]["subjects"] == "all"
    with pytest.raises(ValueError, match="held-out"):
        plan_shards(tmp_path, tmp_path, online_ids=["ds004362"])


def test_refuse_unsafe_part_paths(tmp_path, bank):
    root = tmp_path / "source"
    out = tmp_path / "part"
    out.mkdir()
    for target, reason in [(root / "part", "outside"), (out, "incomplete")]:
        with pytest.raises(ValueError, match=reason):
            convert_shard(DSID, None, tmp_path, target, bank=bank, bids_root=root)


def test_no_part_when_no_usable_recordings(tmp_path, bank):
    root = tmp_path / "source"
    out = tmp_path / "part"
    with pytest.raises(SystemExit, match="no recordings"):
        convert_shard(DSID, None, tmp_path, out, bank=bank, bids_root=root)
    make_bids(root, [("01", "01", 2)])
    with pytest.raises(ValueError, match="no session written.*too_short"):
        convert_shard(DSID, None, tmp_path, out, bank=bank, bids_root=root)
    assert not out.exists()


# ----------------------------------------------------------------------------- recipes (EEGDASH_CORPUS_RECIPE)
CORPORA = corpus_merge.Path(corpus_merge.__file__).with_name("corpora")
BCI_EVALUATION_SETS = {  # bci-datasets.csv, heldout "BCI evaluation set" (2026-12-31)
    "ds004362", "nm000339", "nm000139", "nm000202", "nm000234", "nm000129", "nm000128",
    "nm001401", "nm000178",
}  # fmt: skip
SECOND_DEPOSITS = {  # an evaluation set's data in another deposit
    "nm000260",  # nm000202's, under the same Zenodo DOI
    "nm001443",  # nm000339's (Stieger2021), the same 598 recordings
}


@pytest.fixture
def recipe(monkeypatch):
    """Reload merge, shards and convert under EEGDASH_CORPUS_RECIPE; their namespaces are restored afterwards."""
    saved = {m: dict(vars(m)) for m in (corpus_merge, corpus_shards, corpus_convert)}

    def use(name):
        monkeypatch.setenv("EEGDASH_CORPUS_RECIPE", name)
        importlib.reload(corpus_merge)
        importlib.reload(corpus_shards)
        return importlib.reload(corpus_convert)

    yield use
    for module, names in saved.items():
        vars(module).clear()
        vars(module).update(names)


def test_the_recipe_is_named_by_the_environment(recipe):
    reve = json.loads((CORPORA / "reve-v1.json").read_text())
    assert corpus_merge.RECIPE == reve
    assert (corpus_convert.MIN_SFREQ, corpus_convert.KEEP_LAST) == (200, False)
    cc = recipe("bci-v0")
    assert corpus_merge.RECIPE["name"] == "bci" and cc.H_FREQ is None
    assert corpus_merge.HELD_OUT >= {corpus_merge.dataset_family("nm000202")}


def test_the_bci_plan_refuses_an_evaluation_set_and_names_its_recipe(
    recipe, tmp_path, capsys
):
    recipe("bci-v0")
    with pytest.raises(ValueError, match="held-out"):
        corpus_shards.plan_shards(tmp_path, tmp_path, online_ids=["nm000202"])
    assert "recipe bci v0, 16 refused" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name, dataset, message",
    [
        ("reve-v1", "ds004362", "ds004362 uses an OpenEEGBench evaluation set"),
        ("bci-v0", "nm000260", "nm000260 uses an evaluation set of recipe 'bci'"),
    ],
)
def test_conversion_refuses_an_evaluation_set_of_its_recipe(
    recipe, bank, tmp_path, name, dataset, message
):
    cc = recipe(name)
    with pytest.raises(SystemExit) as refused:
        cc.convert_shard(dataset, None, tmp_path, tmp_path / "x", bank=bank)
    assert str(refused.value) == f"{message} and must not be pretrained on"


def test_bci_recipes_refuse_the_evaluation_sets_only_for_the_release():
    reve, bci, ev = (
        json.loads((CORPORA / f"{n}.json").read_text())
        for n in ("reve-v1", "bci-v0", "bci-v0-eval")
    )
    assert (
        set(bci["refused"])
        == set(reve["refused"]) | BCI_EVALUATION_SETS | SECOND_DEPOSITS
    )
    assert len(BCI_EVALUATION_SETS) == 9 and ev["refused"] == []
    assert (bci["min_sfreq"], ev["min_sfreq"]) == (200, 0)
    same = {k: v for k, v in ev.items() if k not in ("name", "refused", "min_sfreq")}
    assert same == {k: bci[k] for k in same} and bci["h_freq"] is None
    assert (bci["events_ms"], bci["events_from_stim"]) == (["ds004196"], ["ds003626"])
    assert bci["events_column"] == {
        "ds004447": "instruction",
        "ds004621": "event_type",
        "nm001653": "target_code",
        "nm001674": "stimulus_frequency_hz",
    }


@pytest.mark.parametrize("name", ["bci-v0", "bci-v0-eval"])
def test_a_150_hz_recording_is_upsampled_without_low_pass_only_for_evaluation(
    recipe, bank, monkeypatch, name
):
    cc = recipe(name)
    bands, filt = [], mne.io.BaseRaw.filter
    monkeypatch.setattr(
        mne.io.BaseRaw,
        "filter",
        lambda raw, l_freq, h_freq, **kw: bands.append((l_freq, h_freq))
        or filt(raw, l_freq, h_freq, **kw),
    )
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(
        rng.normal(0, 20e-6, (len(CH), 150 * 60)),
        mne.create_info(CH, 150.0, "eeg"),
        verbose="ERROR",
    )
    res = cc.preprocess_recording(raw, bank)
    if name == "bci-v0":
        assert isinstance(res, cc.Skipped) and res.reason == "sfreq_lt_200"
        return
    assert bands == [(0.1, None)] and res.data.shape == (200 * 60, len(CH))


@pytest.mark.parametrize(
    "T, lengths, robust",  # robust: median and IQR of the 1, 2, 3, 4 channel
    [
        (4000, [2000, 2000], [2.5, 1.5]),
        (4001, [2000, 2000, 1], [2.0, 2.0]),
        (4500, [2000, 2000, 500], [2.5, 1.5]),
    ],
)
def test_bci_writer_pads_the_last_window_and_keeps_robust_stats(
    recipe, bank, tmp_path, T, lengths, robust
):
    import zarr

    cc = recipe("bci-v0")
    data = np.stack(
        [np.tile([1.0, 2.0, 3.0, 4.0], T // 4 + 1)[:T], np.arange(T) % 7], axis=1
    ).astype("<f4")
    expected, tail = data.copy(), T - 2000 * (len(lengths) - 1)
    part, summary = tmp_path / "part", {}
    writer = cc.ZarrGroupWriter(part, DSID, bank, compress=False)
    writer.append(cc.Prepared(data, ["Cz", "Fz"], [], 200.0), "r0", {})
    writer.finalize(summary)
    assert (
        summary["hours_in_samples"] == summary["hours_written"]
    )  # padding not counted
    root = zarr.open_group(part / "samples.zarr", mode="r")
    assert root.attrs["version"] == 2 and root.attrs["band_pass_hz"] == [0.1, None]
    store = merge_parts([part], tmp_path / "rel", "bci", link="copy").store
    g = zarr.open_group(store, mode="r")["0"]
    assert g["data"].shape == (len(lengths), 2000, 2)
    assert g["length"][:].tolist() == lengths
    np.testing.assert_array_equal(g["data"][-1, :tail], expected[T - tail :])
    assert not g["data"][-1, tail:].any()
    np.testing.assert_allclose(  # over the T samples, not the padding
        g["stats"][0], [expected.mean(0), expected.std(0)], rtol=1e-6
    )
    q25, q50, q75 = np.percentile(expected, [25, 50, 75], axis=0)
    np.testing.assert_allclose(g["robust"][0], [q50, q75 - q25])
    assert g["robust"][0, :, 0].tolist() == robust
    assert g.attrs["sessions"][0]["n_samples"] == len(lengths)
    assert g["events"].shape == (0, 5)


@pytest.mark.parametrize(  # first: a recording that starts after sample 0
    "name, first", [("bci-v0", 0), ("bci-v0", 1250), ("reve-v1", 0)]
)
def test_bci_crops_a_trailing_acquisition_skip_only(
    recipe, bank, tmp_path, name, first
):
    import zarr

    cc = recipe(name)
    data = np.random.default_rng(0).normal(0, 20e-6, (len(CH), 250 * 30))
    data[:, -125:] = 1e-2  # the last 0.5 s: filler of an incomplete BDF record
    info = mne.create_info(CH, 250.0, "eeg")
    raw = mne.io.RawArray(data, info, first_samp=first, verbose="ERROR")
    raw.set_annotations(mne.Annotations([10.0, 29.5], [0.2, 0.5], ["BAD_ACQ_SKIP"] * 2))
    res = cc.preprocess_recording(raw, bank)
    writer = cc.ZarrGroupWriter(tmp_path, DSID, bank, compress=False)
    writer.append(res, "r0", {})
    writer.finalize({})
    g = zarr.open_group(tmp_path / "samples.zarr", mode="r")["0"]
    if name == "reve-v1":  # today's output: the filler stored and in the stats
        assert g.attrs["sessions"][0]["duration"] == 6000 and "events" not in g
        assert g["stats"][0, 1].max() > 1000
        return
    assert g.attrs["sessions"][0]["duration"] == 5900  # 29.5 s at 200 Hz
    assert g["stats"][0, 1].max() < 100 and np.abs(res.data).max() < 1000
    assert g.attrs["event_types"] == {"0": "BAD_ACQ_SKIP"}  # the skip inside remains
    np.testing.assert_allclose(g["events"][:], [[0, 10.0, 2000, 0.2, 0]])


@pytest.mark.parametrize("named", [True, False])
def test_bci_events_come_from_the_stim_channel_of_a_named_dataset(recipe, bank, named):
    cc = recipe("bci-v0")
    assert "ds003626" in cc.RECIPE["events_from_stim"]
    data = np.random.default_rng(0).normal(0, 20e-6, (len(CH) + 1, 250 * 20))
    data[-1] = 0x1E0000  # BioSemi's Status: constant system bits above the codes
    # ds003626's codes; 34 then 31 at once, and 33 for one sample on the way to 32
    for start, stop, code in [(500, 510, 21), (1000, 1010, 34), (1010, 1020, 31),
                              (3001, 3002, 33), (3002, 3011, 32)]:  # fmt: skip
        data[-1, start:stop] += code
    info = mne.create_info(CH + ["Status"], 250.0, ["eeg"] * len(CH) + ["stim"])
    raw = mne.io.RawArray(data, info, first_samp=250, verbose="ERROR")
    res = cc.preprocess_recording(raw, bank, stim_events=named)
    if not named:
        assert res.events == []
        return
    assert res.events == [(2.0, 400, 0.0, "21"), (4.0, 800, 0.0, "34"),
                          (4.04, 808, 0.0, "31"), (12.004, 2401, 0.0, "33"),
                          (12.008, 2402, 0.0, "32")]  # fmt: skip
    assert "Status" not in res.names


def test_bci_convert_reads_the_stim_channel_of_a_dataset_the_recipe_names(
    recipe, bank, tmp_path, monkeypatch
):
    import zarr

    cc = recipe("bci-v0")
    monkeypatch.setitem(cc.RECIPE, "events_from_stim", [DSID])
    data = np.random.default_rng(0).normal(0, 20e-6, (len(CH) + 1, 250 * 25))
    data[-1, 500:510] = 21  # at 2 s
    info = mne.create_info(CH + ["STI"], 250.0, ["eeg"] * len(CH) + ["stim"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.set_meas_date(0)
    bp = BIDSPath(root=tmp_path / "cache" / DSID, subject="01", task="rest",
                  run="01", datatype="eeg")  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_raw_bids(raw, bp, format="BDF", allow_preload=True, verbose="ERROR")
    part = tmp_path / "part"
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    cc.convert_shard(DSID, ["01"], tmp_path / "cache", part, **kw)
    g = zarr.open_group(part / "samples.zarr", mode="r")["0"]
    assert g.attrs["event_types"] == {"0": "21"}
    np.testing.assert_allclose(g["events"][:], [[0, 2.0, 400, 0.0, 0]])


@pytest.mark.parametrize("named", [True, False])
def test_bci_events_column_and_ms_of_the_recipe_read_the_events(
    recipe, bank, tmp_path, monkeypatch, named
):
    import zarr

    cc = recipe("bci-v0")
    if named:
        monkeypatch.setitem(cc.RECIPE, "events_column", {DSID: "instruction"})
        monkeypatch.setitem(cc.RECIPE, "events_ms", [DSID])
    make_bids(tmp_path / "cache" / DSID, [("01", "01", 25.3)])
    (
        tmp_path / "cache" / DSID / "sub-01/eeg/sub-01_task-rest_run-01_events.tsv"
    ).write_text(
        "onset\tduration\ttrial_type\tvalue\tinstruction\n"
        "1000\t500\tcue\t1\trest\n3500\t500\tcue\t2\ttask\n"
    )  # ds004447: the class in "instruction"; ds004196: undeclared ms
    part = tmp_path / "part"
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    cc.convert_shard(DSID, ["01"], tmp_path / "cache", part, **kw)
    g = zarr.open_group(part / "samples.zarr", mode="r")["0"]
    if not named:  # read as seconds: past the end, dropped
        assert g["events"].shape == (0, 5)
        return
    assert g.attrs["event_types"] == {"0": "rest", "1": "task"}
    np.testing.assert_allclose(
        g["events"][:], [[0, 1.0, 200, 0.5, 0], [0, 3.5, 700, 0.5, 1]]
    )


def test_bci_events_in_ms_declared_only_at_the_dataset_root(recipe, bank, tmp_path):
    """ds004444: onset "Units": "ms" in task-smrbmi_events.json at the root only.

    The reader already inherits it (#638); what was missing was the file in the
    cache (test_corpus.py::test_root_events_json_of_a_nemar_dataset_is_required).
    """
    import zarr

    cc = recipe("bci-v0")
    root = tmp_path / "cache" / DSID
    make_bids(root, [("01", "01", 25.3)])
    eeg = root / "sub-01/eeg"
    (eeg / "sub-01_task-rest_run-01_events.tsv").write_text(
        "onset\tduration\ttrial_type\n1000\t0.5\tleft\n3500\t0.5\tright\n"
    )
    assert not list(eeg.glob("*_events.json"))
    sidecar = {"onset": {"Units": "ms"}, "duration": {"Units": "s"}}
    (root / "task-rest_events.json").write_text(json.dumps(sidecar))
    part = tmp_path / "part"
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    cc.convert_shard(DSID, ["01"], tmp_path / "cache", part, **kw)
    g = zarr.open_group(part / "samples.zarr", mode="r")["0"]
    assert g.attrs["event_types"] == {"0": "left", "1": "right"}
    np.testing.assert_allclose(
        g["events"][:], [[0, 1.0, 200, 0.5, 0], [0, 3.5, 700, 0.5, 1]]
    )


def _bci_store(cc, bank, tmp_path):
    """A bci-v0 store: bucket 0 of DSID (runs 01, 02), bucket 1 of ds999902 (five channels)."""
    ann = mne.Annotations(
        [1.0, 3.5, 9.8, 12.0, 25.0],
        [0.5] * 5,
        ["left", "right", "right", "BAD_x", "left"],
    )
    make_bids(tmp_path / "cache" / DSID, [("01", "01", 25.3), ("01", "02", 26.0)], ann)
    other = "ds999902"  # a second bucket: five channels, its own event codes
    ann = mne.Annotations([2.0, 4.0, 6.0], [0.5] * 3, ["up", "left", "up"])
    make_bids(tmp_path / "cache" / other, [("01", "01", 12.0)], ann, CH[:5])
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    parts = [tmp_path / "part", tmp_path / "other"]
    for dataset, part in zip([DSID, other], parts):
        cc.convert_shard(dataset, ["01"], tmp_path / "cache", part, **kw)
    return merge_parts(parts, tmp_path / "rel", "bci", link="copy").store


def test_bci_store_reads_padded_windows_and_trials_across_windows(
    recipe, bank, tmp_path
):
    import torch
    import zarr

    from eegdash.corpus_store import ZarrCorpusMetadata

    store = _bci_store(recipe("bci-v0"), bank, tmp_path)
    meta = ZarrCorpusMetadata(store)
    uv, z = meta.dataset(normalize=False, metadata=True), meta.dataset()
    lengths = [uv[i][2]["length"] for i in range(len(uv))]
    assert lengths == [2000, 2000, 1060, 2000, 2000, 1200, 2000, 400]  # 25.3, 26, 12 s
    assert (uv[2][0][:, 1060:] == 0).all() and (z[2][0][:, 1060:] == 0).all()
    assert (z[2][0][:, :1060] != 0).any()  # the padding alone stays 0 once normalised
    rows = {(0, 0): range(3), (0, 1): range(3, 6), (1, 0): range(6, 8)}

    def session(d, key):  # a session's valid samples, rejoined from its windows
        return torch.cat([d[i][0][:, : lengths[i]] for i in rows[key]], 1)

    robust = [zarr.open_group(store, mode="r")[f"{b}/robust"][:] for b in (0, 1)]
    median, iqr = robust[0][0]
    want = np.clip((uv[2][0].numpy().T - median) / iqr, -15, 15).T
    want[:, 1060:] = 0
    np.testing.assert_allclose(meta.dataset(scale="iqr")[2][0], want, rtol=1e-5)
    trials = meta.trials(-0.5, 1.5, normalize=False, metadata=True)
    assert (
        trials.event_id == {"left": 0, "right": 1, "up": 2} and trials.n_dropped == 2
    )  # 25.0 s
    assert trials.y.tolist() == [0, 1, 1] * 2 + [2, 0, 2]
    assert trials.n_chans.tolist() == [len(CH)] * 6 + [5] * 3
    assert [t[3]["description"] for t in trials] == ["left", "right", "right"] * 2 + [
        "up",
        "left",
        "up",
    ]
    starts = [100, 600, 1860] * 2 + [300, 700, 1100]  # 9.8 s crosses into a window
    keys = [(0, 0)] * 3 + [(0, 1)] * 3 + [(1, 0)] * 3  # (bucket, session)
    for i, (t, start, key) in enumerate(zip(trials, starts, keys)):
        cut = slice(start, start + 400)
        assert (t[3]["bucket"], t[3]["session"]) == key and t[3]["start"] == start
        assert torch.equal(t[0], session(uv, key)[:, cut])
        assert torch.equal(meta.trials(-0.5, 1.5)[i][0], session(z, key)[:, cut])
        median, iqr = robust[key[0]][key[1]]
        want = (session(uv, key).numpy().T - median) / iqr
        got = meta.trials(-0.5, 1.5, scale="iqr")[i][0]
        np.testing.assert_allclose(got, np.clip(want, -15, 15).T[:, cut], rtol=1e-5)
    end = meta.trials(
        0, 1.0, event_id="left"
    )  # run 02's 25.0 s ends on its last sample
    assert (len(end), end.n_dropped) == (4, 1) and end[2][0].shape[1] == 200
    assert meta.trials(0, 1.005, event_id="left").n_dropped == 2
    assert meta.trials(0, 0.5, event_id="right").y.tolist() == [0] * 4
    both = meta.trials(0, 0.5, event_id={"left": 1, "right": 1})
    assert both.y.tolist() == [1] * 8 and both.n_dropped == 1
    assert meta.trials(-1.5, 0).n_dropped == 2  # 1.0 s would start before its session
    for args, kw, error in [
        ((1, 1), {}, "must exceed"),
        ((0, 1), {"event_id": ["down"]}, "no trial"),
    ]:
        with pytest.raises(ValueError, match=error):
            meta.trials(*args, **kw)


LABELS = """dataset,event,use,label,status,recordings,window_s,head,note
ds999901,left,yes,L,rule,,-0.5-1.5,,
ds999901,right,yes,R,fix,run-02,0-1,,
ds999901,BAD_x,yes,X,check,,0-1,,
ds999902,up,yes,U,rule,,0-0.5,a,
ds999902,left,yes,L2,rule,,0-2,b,
ds999902,up,yes,U,rule,,0-1,b,
ds999902,left,yes,L3,drop,,0-2,a,
ds999903,left,yes,L,rule,,0-1,,
"""


def test_bci_trials_written_from_a_label_map_and_read_back(
    recipe, bank, tmp_path, capsys
):
    import torch
    import zarr

    from eegdash.corpus_store import ZarrCorpusMetadata

    store = _bci_store(recipe("bci-v0"), bank, tmp_path)
    labels = tmp_path / "labels.csv"
    labels.write_text(LABELS)

    def files():
        return {
            p.relative_to(store): p.read_bytes()
            for p in store.rglob("*")
            if p.is_file()
        }

    before = files()
    assert corpus_merge.write_trials(store, labels) == {
        DSID: {"trials": 4, "dropped": 2},  # left at 25.0 s ends past both runs
        "ds999902": {"trials": 5, "dropped": 0},
    }
    after = files()
    assert {k: v for k, v in after.items() if "trials" not in k.parts} == before
    g = zarr.open_group(store, mode="r")
    # DSID: "right" only in run 02 (session 1); BAD_x's row is "check"; classes sorted
    after_rows = [
        [0, 200, 100, 500, 0, 0],
        [1, 200, 100, 500, 0, 0],
        [1, 700, 700, 900, 1, 0],
        [1, 1960, 1960, 2160, 1, 0],
    ]
    assert g["0/trials"][:].tolist() == after_rows
    # ds999902: "up" in two heads; L3's row is "drop"
    assert g["1/trials"][:].tolist() == [
        [0, 400, 400, 500, 0, 0],
        [0, 400, 400, 600, 1, 1],
        [0, 800, 800, 1200, 0, 1],
        [0, 1200, 1200, 1300, 0, 0],
        [0, 1200, 1200, 1400, 1, 1],
    ]
    attrs = dict(g["1/trials"].attrs)
    assert attrs["heads"] == ["a", "b"]
    assert attrs["classes"] == {"a": ["U"], "b": ["L2", "U"]}
    assert g["1/trials"].dtype == np.int32 and len(attrs["labels_sha256"]) == 64
    assert corpus_merge.zarr_problems(store) == []
    corpus_merge.write_trials(store, labels)  # a rerun changes no file
    assert files() == after

    meta = ZarrCorpusMetadata(store)
    trials = meta.trials(normalize=False, metadata=True)
    assert (len(trials), trials.n_times, trials.n_dropped) == (9, None, 0)
    assert trials.y.tolist() == [0, 0, 1, 1, 0, 1, 0, 0, 1]
    # y is a class code within a head: U (head a) and L2 (head b) are both 0
    assert trials.heads == [(DSID, ""), ("ds999902", "a"), ("ds999902", "b")]
    assert trials.head.tolist() == [0, 0, 0, 0, 1, 2, 2, 1, 2]
    assert meta.trials(0, 1.0, event_id="left").head is None
    assert [t[0].shape for t in trials][:5] == [(len(CH), 400)] * 2 + [
        (len(CH), 200)
    ] * 2 + [(5, 100)]
    info = trials[2][3]
    assert (info["dataset"], info["subject"], info["label"], info["head"]) == (
        DSID,
        "01",
        "R",
        "",
    )
    assert "run-02" in info["file"] and info["start"] == 700
    same = meta.trials(0, 1.0, event_id=["right"], normalize=False)
    assert torch.equal(trials[2][0], same[2][0])  # run 02's right at 3.5 s
    assert [(t[3]["label"], t[3]["head"]) for t in trials][4:6] == [
        ("U", "a"),
        ("U", "b"),
    ]
    fixed = meta.trials(-0.5, 1.5, datasets=["ds999902"])
    assert (len(fixed), fixed.n_times) == (5, 400)
    assert {t[0].shape for t in fixed} == {(5, 400)}
    assert len(meta.trials(0, 1.0, event_id="left")) == 4  # events, as before

    # ds999902 without kept rows: its trials removed, DSID's unchanged
    labels.write_text(
        "".join(
            r.replace(",yes,", ",no,") if r.startswith("ds999902") else r
            for r in LABELS.splitlines(keepends=True)
        )
    )
    assert list(corpus_merge.write_trials(store, labels)) == [DSID]
    assert "trials" not in zarr.open_group(store, mode="r")["1"]
    now = files()
    assert now.keys() == {k for k in after if k.parts[:2] != ("1", "trials")}
    assert all(  # but the map's hash
        now[k] == after[k] for k in now if k.parts != ("0", "trials", "zarr.json")
    )
    # a row matching no recording ("run-0" ends inside "run-01"): a problem, its class kept
    labels.write_text(LABELS + "ds999901,BAD_x,yes,Z,rule,run-0,0-1,,\n")
    corpus_merge.write_trials(store, labels)
    g = zarr.open_group(store, mode="r")
    assert g["0/trials"][:].tolist() == after_rows
    assert g["0/trials"].attrs["classes"] == {"": ["L", "R", "Z"]}
    assert corpus_merge.zarr_problems(store) == [
        "dataset ds999901: kept row 'BAD_x' (head '') as 'Z' in 'run-0' matched no event",
        "dataset ds999901: class 'Z' (head '') has no trial",
    ]
    # one event, head and recording with two labels: refused before any write
    labels.write_text(LABELS + "ds999901,right,yes,Q,rule,,0-1,,\n")
    written = files()
    with pytest.raises(ValueError, match="'R' and 'Q' in sub-01/.*run-02"):
        corpus_merge.write_trials(store, labels)
    assert files() == written
    # a kept row without a window: no trial of it, a problem, and the command exits 1
    labels.write_text(LABELS.replace("0-0.5,a", ",a"))
    argv = ["trials", str(store), "--labels", str(labels)]
    assert corpus_mod.main(argv) == 1
    assert (
        "PROBLEM dataset ds999902: kept rows without a window"
        in capsys.readouterr().out
    )
    g = zarr.open_group(store, mode="r")
    assert g["1/trials"][:, 5].tolist() == [0] * 3 and g["1/trials"].attrs["heads"] == [
        "b"
    ]
    assert corpus_merge.zarr_problems(store) == [
        "dataset ds999902: kept rows without a window"
    ]
    # kept rows but no trial: a problem, and the command exits 1
    labels.write_text(LABELS.replace("ds999902,left,yes,L2,rule,,0-2", "ds999902,down,yes,D,rule,,0-2")
                      .replace("ds999902,up,yes", "ds999902,up,no"))  # fmt: skip
    assert corpus_mod.main(argv) == 1
    assert (
        "PROBLEM dataset ds999902: kept rows in the label map, no trial"
        in capsys.readouterr().out
    )
    assert zarr.open_group(store, mode="r")["1/trials"].shape == (0, 6)
    assert corpus_merge.zarr_problems(store) == [
        "dataset ds999902: kept rows in the label map, no trial",
        "dataset ds999902: kept row 'down' (head 'b') as 'D' in 'every recording' "
        "matched no event",
    ]
    with pytest.raises(ValueError, match="no trial stored fits"):
        meta.trials(datasets=["ds999902"])
    labels.write_text(LABELS.replace("-0.5-1.5", "0.5"))
    with pytest.raises(ValueError, match="expected 'a-b' seconds"):
        corpus_merge.write_trials(store, labels)
    # a map without a column, or no store: one line, no traceback
    labels.write_text(LABELS.replace(",status,", ",state,"))
    for path in (store, tmp_path / "none.zarr"):
        assert corpus_mod.main(["trials", str(path), "--labels", str(labels)]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("TRIALS REFUSED") and out[0].endswith("no column status")
    labels.write_text(LABELS)
    assert (
        corpus_mod.main(
            ["trials", str(tmp_path / "none.zarr"), "--labels", str(labels)]
        )
        == 1
    )
    assert capsys.readouterr().out.endswith("none.zarr: not a Zarr store\n")


def test_bci_trials_rows_are_matched_and_refused_on_the_stored_sessions(
    recipe, bank, tmp_path
):
    """One dataset in two buckets (two shards): sub-01 in bucket 0, sub-02 in bucket 1."""
    cc = recipe("bci-v0")
    ann = mne.Annotations([1.0], [0.5], ["cue"])
    make_bids(tmp_path / "cache" / DSID, [("01", "01", 12.0), ("02", "01", 12.0)], ann)
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    parts = [tmp_path / "p1", tmp_path / "p2"]
    for subject, part in zip(["01", "02"], parts):
        cc.convert_shard(DSID, [subject], tmp_path / "cache", part, **kw)
    store = merge_parts(parts, tmp_path / "rel", "bci", link="copy").store
    labels = tmp_path / "labels.csv"
    head = "dataset,event,use,label,status,recordings,window_s,head\n"

    def write(*rows):
        lines = [f"{DSID},cue,yes,{r.replace(',', ',rule,')},0-1,\n" for r in rows]
        labels.write_text(head + "".join(lines))
        return corpus_merge.write_trials(store, labels)

    # a row per bucket: each matched in its own bucket, so no problem
    assert write("A,sub-01", "B,sub-02") == {DSID: {"trials": 2, "dropped": 0}}
    assert corpus_merge.trial_problems(store) == []
    # "run-010" ends inside no file name: its row matches nothing, and is not a conflict
    assert write("A,run-01", "B,run-010") == {DSID: {"trials": 2, "dropped": 0}}
    assert corpus_merge.trial_problems(store) == [
        f"dataset {DSID}: kept row 'cue' (head '') as 'B' in 'run-010' matched no event",
        f"dataset {DSID}: class 'B' (head '') has no trial",
    ]
    # two rows of one head whose different parts both match sub-01's file: refused
    with pytest.raises(ValueError, match="'A' and 'B' in sub-01/"):
        write("A,task-rest", "B,sub-01")


def test_bci_events_round_trip_through_convert_and_merge(recipe, bank, tmp_path):
    import zarr

    from eegdash.corpus_store import ZarrCorpusMetadata

    cc = recipe("bci-v0")
    ann = mne.Annotations([1.0, 3.5, 6.2], [0.5, 0.5, 1.0], ["left", "right", "left"])
    make_bids(tmp_path / "cache" / DSID, [("01", "01", 25.3)], annotations=ann)
    part = tmp_path / "part"
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    cc.convert_shard(DSID, ["01"], tmp_path / "cache", part, **kw)
    release = merge_parts([part], tmp_path / "rel", "bci", link="copy")
    g = zarr.open_group(release.store, mode="r")["0"]
    robust = zarr.open_group(part / "samples.zarr", mode="r")["0/robust"][:]
    assert robust.shape == (1, 2, len(CH)) and (robust[0, 1] > 0).all()
    np.testing.assert_array_equal(g["robust"][:], robust)
    codes = {d: int(c) for c, d in g.attrs["event_types"].items()}
    np.testing.assert_allclose(
        g["events"][:],
        [
            [0, 1.0, 200, 0.5, codes["left"]],
            [0, 3.5, 700, 0.5, codes["right"]],
            [0, 6.2, 1240, 1.0, codes["left"]],
        ],
    )
    assert g["length"][:].tolist() == [2000, 2000, 1060]  # 25.3 s at 200 Hz
    with release.store.with_name("bci-manifest.csv").open(newline="") as file:
        assert next(csv.DictReader(file))["n_events"] == "3"
    assert len(ZarrCorpusMetadata(release.store).dataset()) == 3  # version 2 is read
    # an evaluation set in a release part is refused, whatever the process's recipe
    for node in (part / "samples.zarr", part / "samples.zarr" / "0"):
        zarr.open_group(node, mode="r+").attrs["dataset"] = "nm000202"
    for name in ("bci-v0", "reve-v1"):
        recipe(name)
        with pytest.raises(ValueError, match="benchmark source"):
            corpus_merge.merge_parts([part], tmp_path / name, "bci", link="copy")


# neuralset's eeg_200hz: notch harmonics below min(Nyquist, 301) whose stop band ends below Nyquist, then 0.1-75 Hz
@pytest.mark.parametrize(
    "sfreq, notches, band",
    [
        (250.0, [50, 60, 100, 120], (0.1, 75)),
        (1000.0, sorted([*range(50, 301, 50), *range(60, 301, 60)]), (0.1, 75)),
        (
            100.0,
            None,
            (0.1, None),
        ),  # no harmonic fits; the low-pass at Nyquist is dropped
    ],
)
def test_unibrain_notches_at_the_native_rate_then_drops_a_low_pass_at_nyquist(
    recipe, bank, monkeypatch, sfreq, notches, band
):
    cc = recipe("unibrain-eeg-v0")
    calls, filt, notch = [], mne.io.BaseRaw.filter, mne.io.BaseRaw.notch_filter
    monkeypatch.setattr(
        mne.io.BaseRaw,
        "filter",
        lambda raw, l_freq, h_freq, **kw: calls.append((l_freq, h_freq))
        or filt(raw, l_freq, h_freq, **kw),
    )
    monkeypatch.setattr(
        mne.io.BaseRaw,
        "notch_filter",
        lambda raw, freqs, **kw: calls.append(sorted(freqs)) or notch(raw, freqs, **kw),
    )
    raw = mne.io.RawArray(
        np.random.default_rng(0).normal(0, 20e-6, (len(CH), int(sfreq * 40))),
        mne.create_info(CH, sfreq, "eeg"),
        verbose="ERROR",
    )
    res = cc.preprocess_recording(raw, bank)
    assert calls == ([notches] if notches else []) + [band]
    assert res.data.shape == (200 * 40, len(CH))


@pytest.mark.parametrize(
    "name, skipped", [("unibrain-eeg-v0", True), ("bci-v0", False)]
)
def test_unibrain_skips_a_recording_whose_high_pass_outlasts_its_segments(
    recipe, bank, name, skipped
):
    cc = recipe(name)
    raw = mne.io.RawArray(
        np.random.default_rng(0).normal(0, 20e-6, (len(CH), 250 * 40)),
        mne.create_info(CH, 250.0, "eeg"),
        verbose="ERROR",
    )
    raw.set_annotations(mne.Annotations([19.9], [0.2], ["BAD_ACQ_SKIP"]))
    res = cc.preprocess_recording(raw, bank)  # 0.1 Hz: a 33 s FIR, two 20 s spans
    assert isinstance(res, cc.Skipped) == skipped
    if skipped:
        assert (res.reason, res.detail) == (
            "fir_too_long",
            "33.0 s FIR, longest segment 19.9 s",
        )


def test_unibrain_store_has_8_s_windows_and_reads_under_the_default_recipe(
    recipe, bank, tmp_path
):
    from eegdash.corpus_store import ZarrCorpusMetadata

    cc = recipe("unibrain-eeg-v0")
    root = tmp_path / "cache" / DSID
    make_bids(root, [("01", "01", 41.3), ("01", "02", 33.0)])  # 33 s: too short
    make_bids(root, [("01", "03", 40.0)], sfreq=160.0)  # upsampled; exactly 5 windows
    part = tmp_path / "part"
    kw = dict(offline=True, bank=bank, accept_unverified=True)
    summary = cc.convert_shard(DSID, ["01"], tmp_path / "cache", part, **kw)
    assert summary["skipped_by_reason"] == {"too_short": 1}
    assert summary["sfreq_native_hist"] == {"250": 1, "160": 1}
    store = merge_parts([part], tmp_path / "rel", "unibrain", link="copy").store
    recipe("reve-v1")  # a process of the default recipe reads the store's own window
    meta = ZarrCorpusMetadata(store)
    uv = meta.dataset(normalize=False, metadata=True)
    # 8260 samples at 200 Hz: five whole windows, the partial one dropped; 8000: five, the last
    # ending at the recording's end (inclusive_end, neuralset's count; REVE would keep four)
    assert [(m["session"], m["length"]) for *_, m in uv] == [(0, 1600)] * 5 + [
        (1, 1600)
    ] * 5
    import zarr

    robust = zarr.open_group(store, mode="r")["0/robust"][:]
    z = meta.dataset(scale="iqr", clip=20)
    for i in (0, 9):
        s = uv[i][2]["session"]
        want = np.clip((uv[i][0].numpy().T - robust[s, 0]) / robust[s, 1], -20, 20)
        assert z[i][0].shape == (len(CH), 1600)
        np.testing.assert_allclose(z[i][0], want.T, rtol=1e-5, atol=1e-6)
