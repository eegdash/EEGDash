"""EEGDashCorpus: plan, download (via EEGDashDataset.download_all), verify, status, CLI.

The catalogue is a dict of documents and records; S3 is the real ``S3Client``
over a fake boto3 client serving bytes from a dict, so the downloader's
staging and key checks run for real. Position sidecars and NEMAR root/session
metadata (separate network paths with their own tests) are stubbed.
"""

from __future__ import annotations

import hashlib
import json
import threading
import urllib.error
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

import eegdash.corpus as corpus_mod
import eegdash.downloader as downloader
from eegdash.corpus import EEGDashCorpus, _read_manifest
from eegdash.dataset.base import EEGDashRaw

DATA = b"0123456789abcdefghij"  # 20 bytes
CHANNELS = b"name\ttype\nCz\tEEG\n"
PARTICIPANTS = b"participant_id\nsub-01\nsub-02\n"
RAW = "sub-{s}/eeg/sub-{s}_task-rest_eeg.edf"
DEP = "sub-{s}/eeg/sub-{s}_task-rest_channels.tsv"


def _key(data: bytes, ext: str) -> str:
    return f"SHA256E-s{len(data)}--{hashlib.sha256(data).hexdigest()}.{ext}"


class FakeBoto:
    def __init__(self, objects: dict[str, bytes]):
        self.objects, self.gets, self.lock = objects, [], threading.Lock()

    @staticmethod
    def _error(status: int, op: str) -> ClientError:
        return ClientError(
            {
                "Error": {"Code": str(status)},
                "ResponseMetadata": {"HTTPStatusCode": status},
            },
            op,
        )

    def head_object(self, Bucket, Key, **_):
        if f"{Bucket}/{Key}" not in self.objects:
            raise self._error(404, "HeadObject")
        return {"ContentLength": len(self.objects[f"{Bucket}/{Key}"])}

    def get_object(self, Bucket, Key, **_):
        path = f"{Bucket}/{Key}"
        with self.lock:
            self.gets.append(path)
        if path not in self.objects:
            raise self._error(404, "GetObject")
        data = self.objects[path]

        class _Body:
            def iter_chunks(self, chunk_size):
                yield data

        return {"Body": _Body(), "ContentLength": len(data)}


class FakeCatalogue:
    def __init__(self, docs: dict, records: dict):
        self.docs, self.records, self.queries = docs, records, 0

    def get_dataset(self, dataset_id):
        self.queries += 1
        return self.docs.get(dataset_id)

    def find(self, query=None, /, **kw):
        self.queries += 1
        recs = [
            dict(r, storage=dict(r["storage"]))
            for r in self.records.get(kw["dataset"], [])
        ]
        if "subject" in kw:
            recs = [r for r in recs if r["subject"] in kw["subject"]]
        return recs


class Archive:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.docs: dict[str, dict] = {}
        self.records: dict[str, list[dict]] = {}

    def dataset(self, dsid, subjects, *, size_bytes=None, nemar=False):
        bucket = "nemar" if nemar else "openneuro.org"
        base = f"s3://{bucket}/{dsid}"
        backend = "nemar" if nemar else "s3"
        self.docs[dsid] = {
            "dataset_id": dsid,
            "size_bytes": size_bytes,
            "ingestion_fingerprint": f"fp-{dsid}",
            "storage": {
                "backend": backend,
                "base": base,
                "raw_key": "participants.tsv",
                "dep_keys": [],
                "annex_keys": {"participants.tsv": _key(PARTICIPANTS, "tsv")},
            },
        }
        if not nemar:
            self.objects[f"{bucket}/{dsid}/participants.tsv"] = PARTICIPANTS
        self.records[dsid] = []
        for i, sub in enumerate(subjects):
            self.recording(dsid, sub, DATA + bytes(range(i)), nemar=nemar)
        return self

    def recording(self, dsid, sub, data, *, nemar=False, raw=None, ext="edf"):
        bucket = "nemar" if nemar else "openneuro.org"
        raw = raw or RAW.format(s=sub)
        dep = DEP.format(s=sub)
        raw_key, dep_key = _key(data, ext), _key(CHANNELS, "tsv")
        self.records[dsid].append(
            {
                "dataset": dsid,
                "bids_relpath": raw,
                "subject": sub,
                "extension": f".{ext}",
                "storage": {
                    "backend": "nemar" if nemar else "s3",
                    "base": f"s3://{bucket}/{dsid}",
                    "raw_key": raw,
                    "dep_keys": [dep],
                    "annex_keys": {raw: raw_key, dep: dep_key},
                },
            }
        )
        if nemar:
            self.objects[f"nemar/{dsid}/objects/{raw_key}"] = data
            self.objects[f"nemar/{dsid}/objects/{dep_key}"] = CHANNELS
        else:
            self.objects[f"openneuro.org/{dsid}/{raw}"] = data
            self.objects[f"openneuro.org/{dsid}/{dep}"] = CHANNELS
        return self.records[dsid][-1]


@pytest.fixture(autouse=True)
def offline_metadata(monkeypatch):
    for name in (
        "_download_position_sidecars",
        "_fetch_nemar_root_metadata",
        "_fetch_nemar_session_metadata",
    ):
        monkeypatch.setattr(EEGDashRaw, name, lambda *a, **k: None)


@pytest.fixture
def archive():
    return (
        Archive()
        .dataset("ds1", ("01", "02"), size_bytes=200)
        .dataset("nm2", ("03",), size_bytes=100, nemar=True)
    )


@pytest.fixture
def s3(archive, monkeypatch):
    client = downloader.S3Client.__new__(downloader.S3Client)
    client._client = FakeBoto(archive.objects)
    monkeypatch.setattr(downloader, "get_s3_filesystem", lambda **_: client)
    return client._client


def _corpus(tmp_path, archive, ids=("ds1", "nm2")):
    return EEGDashCorpus(
        list(ids),
        cache_dir=tmp_path,
        eeg_dash_instance=FakeCatalogue(archive.docs, archive.records),
    )


# ---------------------------------------------------------------- construction


def test_table_and_ids(tmp_path):
    table = tmp_path / "my.csv"
    table.write_text("dataset_id,n_subjects,note\nds1,2,x\nnm2,,\n")
    corpus = EEGDashCorpus(table, cache_dir=tmp_path)
    assert corpus.ids == ["ds1", "nm2"]
    assert corpus.table.loc["ds1", "n_subjects"] == "2"
    (tmp_path / "bad.csv").write_text("id\nds1\n")
    with pytest.raises(ValueError, match="dataset_id"):
        EEGDashCorpus(tmp_path / "bad.csv")
    with pytest.raises(ValueError, match="duplicate"):
        EEGDashCorpus(["ds1", "ds1"])
    with pytest.raises(ValueError, match="at least one"):
        EEGDashCorpus([" ", ""])


# ---------------------------------------------------------------- plan


def test_plan_lists_files_from_the_records(tmp_path, archive, s3):
    report = _corpus(tmp_path, archive).plan()
    assert report.ok and s3.gets == []
    ds1, nm2 = report.datasets
    assert set(ds1.entries) == {
        "participants.tsv",
        *(f.format(s=s) for s in ("01", "02") for f in (RAW, DEP)),
    }
    assert ds1.entries[RAW.format(s="02")]["size"] == 21
    assert ds1.entries[RAW.format(s="02")]["required"] is True
    assert ds1.subjects == 2 and ds1.size_bytes == 200
    assert nm2.entries[RAW.format(s="03")]["key"].startswith("SHA256E-s20--")
    header, entries = _read_manifest(tmp_path / "ds1")
    assert header["fingerprint"] == "fp-ds1" and set(entries) == set(ds1.entries)


def test_plan_reports_unserved_short_and_broken(tmp_path, archive, s3):
    table = tmp_path / "t.csv"
    table.write_text("dataset_id,n_subjects\nds1,3\nds404,\n")
    corpus = EEGDashCorpus(
        table,
        cache_dir=tmp_path,
        eeg_dash_instance=FakeCatalogue(archive.docs, archive.records),
    )
    report = corpus.plan()
    assert report.problems == [
        "ds1: the catalogue lists 2 subjects, the table 3",
        "ds404: not served by the catalogue",
    ]
    assert not (tmp_path / "ds404").exists()

    class Broken(FakeCatalogue):
        def get_dataset(self, dataset_id):
            raise ConnectionError("api down")

    broken = EEGDashCorpus(
        ["ds1"], cache_dir=tmp_path, eeg_dash_instance=Broken({}, {})
    )
    assert "plan failed: ConnectionError" in broken.plan().problems[0]


def test_catalogue_paths_cannot_escape_the_cache(tmp_path, archive, s3):
    """The catalogue is a trust boundary: a '../' path is refused, nothing written."""
    cache = tmp_path / "cache"
    archive.records["ds1"][0]["storage"]["dep_keys"].append("../../escaped.tsv")
    archive.objects["openneuro.org/ds1/../../escaped.tsv"] = b"x"
    report = _corpus(cache, archive, ids=("ds1",)).download(n_jobs=1)
    assert "outside the dataset folder" in report.problems[0]
    assert not (tmp_path / "escaped.tsv").exists() and s3.gets == []


# ---------------------------------------------------------------- download


def test_download_smallest_first_then_verify_and_resume(tmp_path, archive, s3):
    archive.dataset("ds3", ("05",), size_bytes=50)
    corpus = _corpus(tmp_path, archive, ids=("ds1", "nm2", "ds3"))
    report = corpus.download(n_jobs=1, n_datasets=1)
    assert report.ok, report.problems
    assert [g.split("/")[1] for g in s3.gets][0] == "ds3"  # smallest first
    assert {d.state for d in report.datasets} == {"complete"}
    assert (tmp_path / "ds1" / RAW.format(s="01")).read_bytes() == DATA
    assert not list(tmp_path.rglob("*.part"))
    gets = len(s3.gets)
    assert corpus.download(n_jobs=4).ok and len(s3.gets) == gets  # no network
    (tmp_path / "ds1" / RAW.format(s="02")).unlink()  # deleted since: refetched
    assert corpus.download(n_jobs=1).ok and len(s3.gets) == gets + 1


def test_short_archive_object_is_refused(tmp_path, archive, s3):
    """S3's own length can be short (nm000289): the key governs, nothing is accepted."""
    raw = RAW.format(s="01")
    archive.objects[f"openneuro.org/ds1/{raw}"] = DATA[:10]
    report = _corpus(tmp_path, archive, ids=("ds1",)).download(n_jobs=1)
    assert not report.ok and "1 recording(s) failed" in report.problems[0]
    assert report.datasets[0].entries[raw]["state"] == "missing"
    assert not (tmp_path / "ds1" / raw).exists()
    archive.objects[f"openneuro.org/ds1/{raw}"] = DATA
    assert _corpus(tmp_path, archive, ids=("ds1",)).download(n_jobs=1).ok


def test_nemar_objects_route(tmp_path, archive, s3):
    report = _corpus(tmp_path, archive, ids=("nm2",)).download(n_jobs=1)
    assert report.ok, report.problems
    assert any("nemar/nm2/objects/SHA256E" in g for g in s3.gets)


def _nemar_py(calls):
    def fetch(dataset_id, relpath, dest, *a, **k):
        calls.append((dataset_id, relpath))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text('{"onset": {"Units": "ms"}}')
        return True

    return fetch


ROOT_FILES = [  # on004444's kinds; on002336: ragged root events.tsv
    "task-rest_events.json",
    "task-rest_events.tsv",
    "task-rest_channels.tsv",
    "task-rest_eeg.json",
]


@pytest.mark.parametrize(  # transient: a timeout, a 429, a 404 data.nemar.org cannot confirm
    "error",
    [TimeoutError("GitHub raw")]
    + [urllib.error.HTTPError("u", code, "", {}, None) for code in (429, 404)],
)
def test_root_events_json_of_a_nemar_dataset_is_required(
    tmp_path, archive, s3, monkeypatch, error
):
    """on004444 declares its onset unit in task-smrbmi_events.json at the root only.

    Only that file is fetched, and it is required: a failed fetch withholds
    COMPLETE and the next download retries. A cache downloaded before gets it
    without any recording fetched again.
    """
    import eegdash.dataset.base as base

    corpus = _corpus(tmp_path, archive, ids=("nm2",))
    assert corpus.download(n_jobs=1).ok
    gets = len(s3.gets)
    archive.docs["nm2"]["storage"]["dep_keys"] += ROOT_FILES

    def timeout(*a, **k):
        raise error

    monkeypatch.setattr(base, "_download_via_nemar", lambda *a, **k: False)
    monkeypatch.setattr(base, "_resolve_nemar_pointer", timeout)
    monkeypatch.setattr("eegdash.dataset.dataset._fetch_nemar_manifest", lambda d: None)
    report = corpus.download(n_jobs=1)
    entry = report.datasets[0].entries["task-rest_events.json"]
    assert not report.ok and (entry["required"], entry["state"]) == (True, "missing")
    assert not (tmp_path / "nm2" / ".eegdash" / "COMPLETE").exists()

    calls = []
    monkeypatch.setattr(base, "_download_via_nemar", _nemar_py(calls))
    report = corpus.download(n_jobs=1)
    assert report.ok, report.problems
    assert report.datasets[0].entries["task-rest_events.json"]["state"] == "present"
    assert calls == [("nm2", "task-rest_events.json")] and len(s3.gets) == gets
    for name in ROOT_FILES[1:]:  # never listed nor fetched
        assert name not in report.datasets[0].entries
        assert not (tmp_path / "nm2" / name).exists()


def test_root_events_json_both_archives_lack_is_absent(
    tmp_path, archive, s3, monkeypatch
):
    """nm000154 lists root events.json files neither data.nemar.org nor GitHub has.

    A definitive 404 on both is reported and the dataset completes; the archives
    are not asked again.
    """
    import eegdash.dataset.base as base

    archive.docs["nm2"]["storage"]["dep_keys"] += ROOT_FILES
    asked = []

    def not_found(dataset_id, relpath):
        asked.append(relpath)
        raise urllib.error.HTTPError(relpath, 404, "Not Found", {}, None)

    monkeypatch.setattr(base, "_download_via_nemar", lambda *a, **k: False)
    monkeypatch.setattr(
        "eegdash.dataset.dataset._fetch_nemar_manifest", lambda dsid: set()
    )
    monkeypatch.setattr(base, "_resolve_nemar_pointer", not_found)
    corpus = _corpus(tmp_path, archive, ids=("nm2",))
    report = corpus.download(n_jobs=1)
    assert report.ok, report.problems
    entry = report.datasets[0].entries["task-rest_events.json"]
    assert (entry["required"], entry["state"]) == (False, "absent")
    assert "ABSENT nm2: task-rest_events.json, 404 on data.nemar.org and GitHub" in str(
        report
    )
    assert report.datasets[0].state == "complete" and asked == ["task-rest_events.json"]
    assert corpus.download(n_jobs=1).ok and len(asked) == 1


def test_root_events_json_goes_to_the_served_folder(tmp_path, archive, s3, monkeypatch):
    """EEGDashDataset(dataset="ds4") reads on4's records from cache/on4."""
    from eegdash import EEGDashDataset

    archive.dataset("on4", ("04",), nemar=True)
    archive.docs["on4"]["storage"]["dep_keys"] += ROOT_FILES
    archive.docs["ds4"] = archive.docs["on4"]
    calls = []
    monkeypatch.setattr("eegdash.dataset.base._download_via_nemar", _nemar_py(calls))
    ds = EEGDashDataset(
        cache_dir=tmp_path,
        dataset="ds4",
        records=archive.records["on4"],
        eeg_dash_instance=FakeCatalogue(archive.docs, archive.records),
        _suppress_comp_warning=True,
    )
    ds._download_dataset_files()
    assert calls == [("on4", "task-rest_events.json")]
    assert (tmp_path / "on4" / "task-rest_events.json").is_file()
    assert not (tmp_path / "ds4").exists()


def test_keyless_companion_the_archive_lacks_is_absent(tmp_path, archive, s3):
    """on002680 lists an .fdt the archive never had: reported, never required."""
    ghost = "sub-01/eeg/sub-01_task-rest_eeg.fdt"
    archive.records["ds1"][0]["storage"]["dep_keys"].append(ghost)
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    report = corpus.download(n_jobs=1)
    assert report.ok, report.problems
    assert report.datasets[0].entries[ghost]["state"] == "absent"
    gets = len(s3.gets)
    assert corpus.download(n_jobs=1).ok and len(s3.gets) == gets  # stays complete


def test_time_budget_defers(tmp_path, archive, s3):
    corpus = _corpus(tmp_path, archive)
    report = corpus.download(n_jobs=1, n_datasets=1, time_budget=0)
    assert {d.state for d in report.datasets} == {"deferred"} and s3.gets == []
    assert corpus.download(n_jobs=1).ok


def test_subjects_restrict_the_plan(tmp_path, archive, s3):
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    assert corpus.download(n_jobs=1, subjects=["02"]).ok
    assert not (tmp_path / "ds1/sub-01").exists()
    assert _read_manifest(tmp_path / "ds1")[0]["subjects"] == ["02"]
    full = corpus.plan().datasets[0]  # the full plan withdraws COMPLETE
    assert (
        full.state == "partial"
        and full.entries[RAW.format(s="01")].get("state") is None
    )


def test_retired_openneuro_id_follows_its_nemar_twin(tmp_path, archive, s3):
    archive.dataset("on000003", ("04",), size_bytes=30, nemar=True)
    archive.docs["ds000003"] = archive.docs["on000003"]
    archive.records["ds000003"] = archive.records["on000003"]
    report = _corpus(tmp_path, archive, ids=("ds000003",)).download(n_jobs=1)
    assert report.ok, report.problems
    assert report.datasets[0].served_as == "on000003"
    assert (tmp_path / "on000003" / RAW.format(s="04")).read_bytes() == DATA
    assert not (tmp_path / "ds000003").exists()
    offline = EEGDashCorpus(["ds000003"], cache_dir=tmp_path)  # no client
    assert offline.verify(level="hash").ok
    assert offline.status().datasets[0].served_as == "on000003"


def test_two_corpora_share_one_cache(tmp_path, archive, s3):
    a, b = _corpus(tmp_path, archive), _corpus(tmp_path, archive)
    reports = {}
    threads = [
        threading.Thread(
            target=lambda c=c, k=k: reports.__setitem__(k, c.download(n_jobs=2))
        )
        for k, c in (("a", a), ("b", b))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert reports["a"].ok and reports["b"].ok
    assert not list(tmp_path.rglob("*.part"))


# ---------------------------------------------------------------- verify and status


def test_verify_finds_missing_and_corrupt(tmp_path, archive, s3):
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    assert corpus.download(n_jobs=1).ok
    raw1, raw2 = (tmp_path / "ds1" / RAW.format(s=s) for s in ("01", "02"))
    raw1.write_bytes(DATA[:-1] + b"!")  # right size, wrong bytes
    raw2.write_bytes(DATA)  # wrong size (21 expected)
    states = lambda r: {p: e["state"] for p, e in r.datasets[0].entries.items()}  # noqa: E731
    size = corpus.verify()
    assert states(size)[RAW.format(s="01")] == "present"
    assert states(size)[RAW.format(s="02")] == "corrupt" and not size.ok
    assert states(corpus.verify(level="hash"))[RAW.format(s="01")] == "corrupt"
    assert corpus.status().datasets[0].state == "partial"
    assert corpus.download(n_jobs=1).ok and corpus.verify(level="hash").ok


@pytest.mark.parametrize("filename", ["manifest.jsonl", "COMPLETE"])
def test_interrupted_verification_preserves_the_previous_cache_file(
    tmp_path, archive, s3, monkeypatch, filename
):
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    assert corpus.download(n_jobs=1).ok
    path = tmp_path / "ds1" / ".eegdash" / filename
    original = path.read_bytes()
    replace = Path.replace

    def interrupt(source, target):
        if target == path:
            raise OSError("interrupted replacement")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted replacement"):
        corpus.verify(level="hash", n_jobs=1)
    assert path.read_bytes() == original
    assert not list(path.parent.glob("*.tmp"))


def test_partial_directory_recording_is_incomplete(tmp_path):
    ds = tmp_path / "x.ds"
    ds.mkdir()
    (ds / "BadChannels").write_bytes(b"x")
    entry = {
        "path": "x.ds",
        "kind": "recording",
        "size": None,
        "key": None,
        "required": True,
    }
    corpus_mod._check(tmp_path, entry, "hash")
    assert entry["state"] == "incomplete"
    (ds / "x.meg4").write_bytes(b"x")
    (ds / "x.res4").write_bytes(b"x")
    corpus_mod._check(tmp_path, entry, "size")
    assert entry["state"] == "present"


def test_brainvision_samples_file_is_required(tmp_path, archive, s3):
    """dep_keys may not list the .eeg: COMPLETE must still imply the samples are on disk."""
    raw = "sub-09/eeg/sub-09_task-rest_eeg.vhdr"
    header = b"Brain Vision Data Exchange Header File Version 1.0\nDataFile=sub-09_task-rest_eeg.eeg\n"
    archive.recording("ds1", "09", header, raw=raw, ext="vhdr")
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    report = corpus.download(n_jobs=1)  # the archive has no .eeg
    assert not report.ok and report.datasets[0].entries[raw]["state"] == "incomplete"
    assert report.datasets[0].state != "complete"


def test_a_recording_listed_under_two_names_is_reported(tmp_path):
    """The same bytes (one key) under two paths: an archive that renamed its files lists both."""
    manifest = tmp_path / "nm9" / ".eegdash" / "manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    old = "sub-1/eeg/sub-1_task-x_run-0_recording-a_eeg.bdf"
    new = "sub-1/eeg/sub-1_task-x_acq-a_run-0_eeg.bdf"
    rows = [
        {"dataset": "nm9"},
        {"path": new, "kind": "recording", "size": 9, "key": "MD5E-s9--aa.bdf"},
        {"path": old, "kind": "recording", "size": 9, "key": "MD5E-s9--aa.bdf"},
        {
            "path": "sub-2/eeg/sub-2_task-x_eeg.bdf",
            "kind": "recording",
            "size": 9,
            "key": "MD5E-s9--bb.bdf",
        },
        {
            "path": "sub-1/eeg/a_channels.tsv",
            "kind": "sidecar",
            "size": 1,
            "key": "MD5E-s1--cc.tsv",
        },
        {
            "path": "sub-2/eeg/a_channels.tsv",
            "kind": "sidecar",
            "size": 1,
            "key": "MD5E-s1--cc.tsv",
        },
    ]
    for r in rows[1:]:
        r.update(required=True, state="present", bytes=r["size"])
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = EEGDashCorpus(["nm9"], cache_dir=tmp_path).status()
    assert report.datasets[0].twins == [[new, old]]  # sidecars may share bytes
    assert report.datasets[0].row()["twins"] == 1
    assert report.to_dict()["datasets"][0]["twins"] == [[new, old]]
    assert (
        f"TWINS nm9: 1 recording(s) listed under a second name, first: {new} = {old}"
        in str(report)
    )


def test_status_is_offline(tmp_path, archive, s3):
    corpus = _corpus(tmp_path, archive)
    report = corpus.status()
    assert [d.state for d in report.datasets] == ["unplanned"] * 2 and not report.ok
    _corpus(tmp_path, archive, ids=("nm2",)).download(n_jobs=1)
    corpus.plan()
    for f in (tmp_path / "nm2").rglob("*.edf"):
        f.unlink()  # status reads the manifests: it must not even stat the files
    queries = corpus.client.queries
    by_id = {
        d.dataset_id: d
        for d in EEGDashCorpus(["ds1", "nm2"], cache_dir=tmp_path).status().datasets
    }
    assert corpus.client.queries == queries
    assert by_id["nm2"].state == "complete" and by_id["ds1"].state == "planned"
    assert by_id["ds1"].row()["subjects"] == 2


def test_datasets_and_records_offline(tmp_path, archive, s3):
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    assert corpus.download(n_jobs=1).ok
    assert sorted(r.record["bids_relpath"] for r in corpus.records()) == [
        RAW.format(s="01"),
        RAW.format(s="02"),
    ]


def test_cli(tmp_path, archive, s3, monkeypatch, capsys):
    import eegdash.api

    monkeypatch.setattr(
        eegdash.api, "EEGDash", lambda: FakeCatalogue(archive.docs, archive.records)
    )
    cache = str(tmp_path / "cache")
    assert corpus_mod.main(["status", "ds1,nm2", "--cache-dir", cache]) == 1
    out = tmp_path / "r.json"
    assert (
        corpus_mod.main(
            ["download", "ds1,nm2", "--cache-dir", cache, "--json", str(out)]
        )
        == 0
    )
    assert json.loads(out.read_text())["ok"] is True
    assert (
        corpus_mod.main(["verify", "ds1,nm2", "--cache-dir", cache, "--level", "hash"])
        == 0
    )
    assert "complete" in capsys.readouterr().out
    table = tmp_path / "c.csv"
    table.write_text("dataset_id\nds1\nds404\n")
    assert corpus_mod.main(["status", str(table), "--cache-dir", cache]) == 1
    assert "PROBLEM ds404" in capsys.readouterr().out
    assert corpus_mod.main(["status", "ds1", "--cache-dir", cache]) == 0


def test_cli_and_python_take_a_list_of_ids_longer_than_a_file_name(tmp_path, capsys):
    """75 ids on the command line were tested as one file name: ``File name too long``."""
    ids = [f"ds{k:06d}" for k in range(75)]
    assert len(",".join(ids)) > 255
    assert EEGDashCorpus(",".join(ids), cache_dir=tmp_path).ids == ids
    assert corpus_mod.main(["status", ",".join(ids), "--cache-dir", str(tmp_path)]) == 1
    assert "status: 75 datasets" in capsys.readouterr().out


@pytest.mark.parametrize(
    "dataset_id", ["ds1", "on1", "nm2", "demo-1.0", "EEG2025r1", "gin-study"]
)
def test_single_dataset_id_in_python(dataset_id, tmp_path):
    assert EEGDashCorpus(dataset_id, cache_dir=tmp_path).ids == [dataset_id]


def test_relative_cache_dir(tmp_path, archive, s3, monkeypatch):
    """EEGDASH_CACHE_DIR defaults to a relative ./.eegdash_cache."""
    monkeypatch.chdir(tmp_path)
    corpus = EEGDashCorpus(
        ["ds1"],
        cache_dir=".eegdash_cache",
        eeg_dash_instance=FakeCatalogue(archive.docs, archive.records),
    )
    report = corpus.download(n_jobs=1)
    assert report.ok, report.problems
    assert RAW.format(s="01") in report.datasets[0].entries
    assert corpus.verify(level="hash").ok


def test_catalogue_drift_withdraws_complete(tmp_path, archive, s3):
    corpus = _corpus(tmp_path, archive, ids=("ds1",))
    assert corpus.download(n_jobs=1).ok
    assert corpus.plan().datasets[0].drift == {"added": [], "removed": []}
    assert corpus.status().datasets[0].state == "complete"  # same plan: kept
    archive.records["ds1"].pop()  # sub-02 retracted, sub-07 added
    archive.recording("ds1", "07", DATA + b"!!")
    drift = corpus.plan().datasets[0].drift
    assert drift["added"] == [DEP.format(s="07"), RAW.format(s="07")]
    assert drift["removed"] == [DEP.format(s="02"), RAW.format(s="02")]
    assert corpus.status().datasets[0].state == "partial"
    assert corpus.download(n_jobs=1).ok


def test_named_corpus(tmp_path):
    corpus = EEGDashCorpus("eegdash-corpus-v0", cache_dir=tmp_path)
    assert len(corpus.ids) == 77 and "ds004395" in corpus.ids
    assert corpus.table.loc["ds004395", "n_subjects"] == "364"
    reve = EEGDashCorpus("eegdash-corpus-reve-v0", cache_dir=tmp_path)
    assert reve.name == "eegdash-corpus-reve-v0"
    assert set(reve.ids) - set(corpus.ids) == {"nm000115"} and len(reve.ids) == 78
    with pytest.raises(ValueError, match="neither a file nor a corpus"):
        EEGDashCorpus("eegdash-corpus-v9", cache_dir=tmp_path)
