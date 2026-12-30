"""Shards + convert in EEGDash: packing, the position bank, and one shard end to end into merge_parts."""

import csv
import hashlib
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
