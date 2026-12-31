"""Unit tests for server-backed Corpus API and Zarr store entry point."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
import torch
from botocore.exceptions import ClientError
from torch.utils.data import DataLoader

import eegdash.corpus as corpus_mod
from eegdash import EEGDash, EEGDashCorpus, downloader
from eegdash.corpus_convert import WINDOW, Bank, Prepared, ZarrGroupWriter
from eegdash.corpus_merge import merge_parts
from eegdash.corpus_store import (
    COMMERCIAL_LICENCES,
    NOT_COMMERCIAL_LICENCES,
    LicenceTermsNotAccepted,
    ZarrCorpusMetadata,
    ZarrDownloadReport,
    licence_terms,
)
from eegdash.http_api_client import EEGDashAPIClient


def _mock_response(payload, status_code: int = 200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = payload if isinstance(payload, str) else json.dumps(payload)
    resp.raise_for_status = MagicMock()
    return resp


def _corpus(
    monkeypatch,
    csv_text: str,
    href: str = "https://host/files.csv",
    base_url: str = "s3://eegdash-corpus/v0",
    **kw,
):
    """The shipped v0 corpus whose server record points to *csv_text* at *href*."""
    client = EEGDashAPIClient(api_url="https://data.eegdash.org")
    client.get_corpus_bundle = MagicMock(
        return_value={
            "external_artifacts": {
                "zarr_manifest": {"href": href, "base_url": base_url}
            }
        }
    )
    api = EEGDash.__new__(EEGDash)
    api._client = client
    monkeypatch.setattr(
        requests, "get", MagicMock(return_value=_mock_response(csv_text))
    )
    return EEGDashCorpus("eegdash-corpus-v0", eeg_dash_instance=api, **kw)


class _Body:
    def __init__(self, data: bytes):
        self.data = data

    def iter_chunks(self, chunk_size: int):
        yield self.data


class _FakeS3:
    """boto3's get_object over a dict; a missing key is a 403, as on a public bucket.

    A stored exception is raised as it is.
    """

    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects
        self.calls: list[str] = []

    def get_object(self, Bucket: str, Key: str):
        uri = f"{Bucket}/{Key}"
        self.calls.append(uri)
        if uri not in self.objects:
            error = {"Error": {"Code": "AccessDenied"}}
            error["ResponseMetadata"] = {"HTTPStatusCode": 403}
            raise ClientError(error, "GetObject")
        data = self.objects[uri]
        if isinstance(data, Exception):
            raise data
        return {"Body": _Body(data), "ContentLength": len(data)}


def test_http_client_and_eegdash_corpus_api_methods():
    client = EEGDashAPIClient(api_url="https://data.eegdash.org", database="eegdash")
    session = MagicMock()
    session.get.side_effect = [
        _mock_response({"success": True, "data": [{"corpus_id": "eegdash-corpus-v0"}]}),
        _mock_response(
            {
                "success": True,
                "data": {"corpus_id": "eegdash-corpus-v0", "datasets": []},
            }
        ),
        _mock_response({"detail": "Not found"}, status_code=404),
        _mock_response(
            {
                "corpus_id": "eegdash-corpus-v0",
                "snapshot_id": "snap-1",
                "license_breakdown": {"CC0-1.0": {"datasets": 52}},
            }
        ),
        _mock_response({"detail": "Not found"}, status_code=404),
    ]
    client._session = session

    api = EEGDash.__new__(EEGDash)
    api._client = client

    assert api.list_corpora() == [{"corpus_id": "eegdash-corpus-v0"}]
    assert api.get_corpus("eegdash-corpus-v0")["corpus_id"] == "eegdash-corpus-v0"
    assert api.get_corpus("missing-corpus") is None
    assert api.get_corpus_bundle("eegdash-corpus-v0")["snapshot_id"] == "snap-1"
    assert api.get_corpus_bundle("missing-corpus") is None


def test_corpus_from_server_resolves_and_filters_private():
    fake_api = MagicMock()
    fake_api.get_corpus.return_value = {
        "corpus_id": "eegdash-corpus-v1",
        "datasets": [
            {"dataset_id": "ds001", "licence": "CC0-1.0", "hours": 10.5},
            {"dataset_id": "ds002", "licence": "CC-BY-NC-4.0", "hours": 4.0},
            {"dataset_id": "ds_priv", "licence": "CC0-1.0", "access": "private"},
        ],
    }

    full = EEGDashCorpus.from_server("eegdash-corpus-v1", eeg_dash_instance=fake_api)
    assert full.name == "eegdash-corpus-v1"
    assert full.ids == ["ds001", "ds002"]


H = "0" * 64  # a well-formed SHA-256
_FILE_LIST = (
    "path,size,sha256,bucket,dataset,licence\n"
    f"eegdash-corpus-v0.zarr/zarr.json,12,{H},,,\n"
    f"eegdash-corpus-v0-buckets.csv,5,{H},,,\n"
    f"eegdash-corpus-v0-manifest.csv,5,{H},,,\n"
    f"eegdash-corpus-v0-licences.csv,5,{H},,,\n"
    f"eegdash-corpus-v0.zarr/0/zarr.json,20,{H},0,ds001,CC0-1.0\n"
    f"eegdash-corpus-v0.zarr/1/zarr.json,30,{H},1,ds002,CC-BY-NC-4.0\n"
)


@pytest.mark.parametrize(
    "subset",
    [
        {"datasets": ["ds001"]},
        {"datasets": "ds001"},  # a bare string is one dataset, not its characters
        {"buckets": [0]},
        {"licences": ["CC0-1.0"]},
    ],
)
def test_zarr_file_list_keeps_the_files_without_a_bucket_under_every_filter(
    monkeypatch, subset
):
    corpus = _corpus(monkeypatch, _FILE_LIST)
    assert [f.path for f in corpus.zarr_file_list(**subset).files] == [
        "eegdash-corpus-v0.zarr/zarr.json",
        "eegdash-corpus-v0-buckets.csv",
        "eegdash-corpus-v0-manifest.csv",
        "eegdash-corpus-v0-licences.csv",
        "eegdash-corpus-v0.zarr/0/zarr.json",
    ]


def test_zarr_file_list_refuses_unsafe_paths_and_filters_without_buckets(
    monkeypatch,
):
    corpus = _corpus(monkeypatch, _FILE_LIST)
    file_list = corpus.zarr_file_list()
    assert file_list.total_bytes == 77
    assert file_list.buckets == ["0", "1"]
    assert file_list.licence_counts == {"CC-BY-NC-4.0": 1, "CC0-1.0": 1}
    with pytest.raises(ValueError, match=r"dataset \['ds999'\] not found"):
        corpus.zarr_file_list(datasets=["ds001", "ds999"])
    with pytest.raises(ValueError, match=r"bucket \['7'\] not found"):
        corpus.zarr_file_list(buckets=[7])

    corpus = _corpus(monkeypatch, f"path,size,sha256\n../escape.json,1,{H}\n")
    with pytest.raises(ValueError, match="Unsafe relative path"):
        corpus.zarr_file_list()

    # a size and a SHA-256 on every row: an empty one would skip the hash check
    for text, error in [
        ("path,size\nx.zarr/zarr.json,1\n", r"no \['sha256'\] column"),
        ("path,size,sha256\nx.zarr/zarr.json,1,\n", "row 2 .*sha256=''"),
        ("path,size,sha256\nx.zarr/zarr.json,1,abc\n", "row 2 .*sha256='abc'"),
        (f"path,size,sha256\nx.zarr/zarr.json,,{H}\n", "row 2 .*size=''"),
    ]:
        with pytest.raises(ValueError, match=error):
            _corpus(monkeypatch, text).zarr_file_list()

    # write_file_list's own columns: the whole list, but no subset
    corpus = _corpus(monkeypatch, f"path,size,sha256\nx.zarr/zarr.json,1,{H}\n")
    assert len(corpus.zarr_file_list().files) == 1
    with pytest.raises(ValueError, match="no bucket column"):
        corpus.zarr_file_list(datasets=["ds001"])

    unnamed = EEGDashCorpus(["ds001"], eeg_dash_instance=corpus.client)
    with pytest.raises(ValueError, match="named corpus"):
        unnamed.zarr_file_list()
    with pytest.raises(ValueError, match="named corpus"):
        unnamed.open_zarr()


@pytest.mark.parametrize(
    "href, url",
    [
        ("https://bucket.example/files.csv", "https://bucket.example/files.csv"),
        (
            "/static/corpora/files.csv",
            "https://data.eegdash.org/static/corpora/files.csv",
        ),
    ],
)
def test_zarr_file_list_resolves_the_href_against_the_api(monkeypatch, href, url):
    corpus = _corpus(monkeypatch, _FILE_LIST, href=href)
    assert len(corpus.zarr_file_list().files) == 6
    # a plain GET: the catalogue session's tokens do not leave for the bucket
    requests.get.assert_called_once_with(url, timeout=60)

    corpus.client._client.get_corpus_bundle.return_value = {"external_artifacts": {}}
    with pytest.raises(LookupError, match="zarr_manifest"):
        corpus.zarr_file_list()


def test_download_zarr_resumes_verifies_and_raises_naming_the_failed_file(
    monkeypatch, tmp_path: Path
):
    root_bytes = b'{"zarr_format": 3}'
    chunk_bytes = b"0123456789abcdef"
    csv_text = (  # the chunk first: its failure must not stop the root's download
        "path,size,sha256,bucket,dataset,licence\n"
        f"eegdash-corpus-v0.zarr/0/data/c/0,{len(chunk_bytes)},"
        f"{hashlib.sha256(chunk_bytes).hexdigest()},0,ds001,CC0-1.0\n"
        f"eegdash-corpus-v0.zarr/zarr.json,{len(root_bytes)},"
        f"{hashlib.sha256(root_bytes).hexdigest()},,,\n"
    )
    key = "eegdash-corpus/v0/eegdash-corpus-v0.zarr/0/data/c/0"
    bad_request = ClientError(
        {"Error": {"Code": "BadRequest"}, "ResponseMetadata": {"HTTPStatusCode": 400}},
        "GetObject",
    )
    s3 = _FakeS3(
        {
            "eegdash-corpus/v0/eegdash-corpus-v0.zarr/zarr.json": root_bytes,
            key: chunk_bytes,
        }
    )
    fs = downloader.S3Client()
    fs._client = s3
    monkeypatch.setattr(downloader, "get_s3_filesystem", lambda **kw: fs)
    corpus = _corpus(monkeypatch, csv_text, cache_dir=tmp_path)
    store = tmp_path / "eegdash-corpus-v0" / "eegdash-corpus-v0.zarr"
    chunk = store / "0/data/c/0"

    # no store file is fetched until the licences are accepted; the error gives the terms
    with pytest.raises(
        LicenceTermsNotAccepted,
        match=r"(?s)1 dataset, .*CC0-1.0 \(1\).*accept_licences=True",
    ):
        corpus.download_zarr()
    with pytest.raises(LicenceTermsNotAccepted):  # only True itself accepts
        corpus.download_zarr(accept_licences="yes")
    assert s3.calls == [] and not store.exists()

    rep = corpus.download_zarr(n_jobs=2, verify="hash", accept_licences=True)
    assert (rep.downloaded, rep.skipped, rep.bytes_downloaded) == (2, 0, 34)
    assert (store / "zarr.json").read_bytes() == root_bytes

    # a rerun reads nothing; a file of the right size but wrong bytes is
    # skipped by the size check and fetched again by the hash check
    s3.calls.clear()
    chunk.write_bytes(b"x" * len(chunk_bytes))
    assert corpus.download_zarr(accept_licences=True).skipped == 2 and s3.calls == []
    assert corpus.download_zarr(verify="hash", accept_licences=True).downloaded == 1
    assert chunk.read_bytes() == chunk_bytes

    # a missing object, a short one, then a botocore error that is no OSError:
    # every file tried (the root still lands), one error naming the file,
    # nothing left in its folder; a rerun fetches only that file
    for stored in (None, chunk_bytes[:-1], bad_request):
        chunk.unlink(missing_ok=True)
        (store / "zarr.json").unlink()
        s3.objects.pop(key, None)
        if stored is not None:
            s3.objects[key] = stored
        with pytest.raises(OSError, match="1 of 2 files .*0/data/c/0"):
            corpus.download_zarr(accept_licences=True)
        assert list(chunk.parent.iterdir()) == []
        assert (store / "zarr.json").read_bytes() == root_bytes
    s3.objects[key] = chunk_bytes
    s3.calls.clear()
    assert corpus.download_zarr(accept_licences=True).downloaded == 1 and s3.calls == [
        key
    ]

    with pytest.raises(ValueError, match="s3://"):
        _corpus(monkeypatch, csv_text, base_url="https://host/").download_zarr(
            tmp_path, accept_licences=True
        )


@pytest.mark.parametrize(
    "options, expected",
    [
        (
            [],
            dict(
                dest=None,
                licences=None,
                licence_tier=None,
                datasets=None,
                buckets=None,
                n_jobs=8,
                verify="size",
                accept_licences=False,
            ),
        ),
        (
            "--dest D --licences CC0-1.0,CC-BY-4.0 --datasets ds001,ds002 "
            "--buckets 0,1 --n-jobs 2 --level hash --accept-licences".split(),
            dict(
                dest="D",
                licences=["CC0-1.0", "CC-BY-4.0"],
                licence_tier=None,
                datasets=["ds001", "ds002"],
                buckets=["0", "1"],
                n_jobs=2,
                verify="hash",
                accept_licences=True,
            ),
        ),
        (
            ["--licence-tier", "commercial"],
            dict(
                dest=None,
                licences=None,
                licence_tier="commercial",
                datasets=None,
                buckets=None,
                n_jobs=8,
                verify="size",
                accept_licences=False,
            ),
        ),
    ],
)
def test_download_zarr_command_passes_each_option_to_download_zarr(
    monkeypatch, options, expected
):
    calls = []

    def download_zarr(self, dest=None, **kw):
        calls.append((self.name, dict(dest=dest, **kw)))
        return ZarrDownloadReport(dest=Path("D"), total_files=0)

    monkeypatch.setattr(EEGDashCorpus, "download_zarr", download_zarr)
    argv = ["download-zarr", "eegdash-corpus-reve-v0", *options]
    assert corpus_mod.main(argv) == 0
    assert calls == [("eegdash-corpus-reve-v0", expected)]


@pytest.mark.parametrize("option", ["--datasets", "--buckets", "--licences"])
def test_download_zarr_command_refuses_an_empty_list(monkeypatch, capsys, option):
    monkeypatch.setattr(EEGDashCorpus, "download_zarr", MagicMock())
    with pytest.raises(SystemExit) as exit_:
        corpus_mod.main(["download-zarr", "eegdash-corpus-reve-v0", option, ""])
    assert exit_.value.code == 2 and f"{option} needs at least one value" in (
        capsys.readouterr().err
    )
    EEGDashCorpus.download_zarr.assert_not_called()


def test_download_zarr_command_refuses_another_licence_tier(monkeypatch, capsys):
    monkeypatch.setattr(EEGDashCorpus, "download_zarr", MagicMock())
    with pytest.raises(SystemExit) as exit_:
        corpus_mod.main(["download-zarr", "x", "--licence-tier", "non-commercial"])
    assert exit_.value.code == 2 and "invalid choice" in capsys.readouterr().err
    EEGDashCorpus.download_zarr.assert_not_called()


def test_download_zarr_command_refuses_without_the_licences_then_downloads_a_subset(
    monkeypatch, tmp_path: Path, capsys
):
    data = {
        "eegdash-corpus-v0.zarr/zarr.json": b"{}",
        "eegdash-corpus-v0.zarr/0/c": b"x",
    }
    csv_text = "path,size,sha256,bucket,dataset,licence\n" + "".join(
        f"{path},{len(b)},{hashlib.sha256(b).hexdigest()},{row}\n"
        for (path, b), row in zip(data.items(), [",,", "0,ds001,CC0-1.0"])
    )
    csv_text += f"eegdash-corpus-v0.zarr/1/c,1,{H},1,ds002,CC-BY-NC-4.0\n"
    s3 = _FakeS3({f"eegdash-corpus/v0/{p}": b for p, b in data.items()})
    fs = downloader.S3Client()
    fs._client = s3
    monkeypatch.setattr(downloader, "get_s3_filesystem", lambda **kw: fs)
    corpus = _corpus(monkeypatch, csv_text)
    monkeypatch.setattr("eegdash.api.EEGDash", lambda: corpus.client)
    with pytest.raises(LicenceTermsNotAccepted) as refused:
        corpus.download_zarr(datasets=["ds001"])
    assert "CC0-1.0 (1)" in str(refused.value)
    assert "CC-BY-NC" not in str(refused.value)
    capsys.readouterr()  # the setup's output, such as the cache directory logged once
    argv = ["download-zarr", "eegdash-corpus-v0", "--dest", str(tmp_path)]

    # without --accept-licences: the Python message unchanged, no file fetched
    assert corpus_mod.main([*argv, "--datasets", "ds001"]) == 1
    assert capsys.readouterr().out == (
        f"DOWNLOAD REFUSED: {refused.value}\n"
        "On the command line, pass --accept-licences.\n"
    )
    assert s3.calls == [] and not any(tmp_path.iterdir())
    assert corpus_mod.main([*argv, "--datasets", "ds999", "--accept-licences"]) == 1
    assert capsys.readouterr().out.startswith(
        "DOWNLOAD REFUSED: eegdash-corpus-v0: dataset ['ds999'] not found"
    )

    assert corpus_mod.main([*argv, "--datasets", "ds001", "--accept-licences"]) == 0
    assert "2 downloaded, 0 skipped" in capsys.readouterr().out
    assert sorted(s3.calls) == sorted(f"eegdash-corpus/v0/{p}" for p in data)
    assert (tmp_path / "eegdash-corpus-v0.zarr/0/c").read_bytes() == b"x"

    # --licence-tier commercial: the CC-BY-NC bucket left out, the rest already there
    argv_tier = [*argv, "--licence-tier", "commercial", "--accept-licences"]
    assert corpus_mod.main(argv_tier) == 0
    assert "0 downloaded, 2 skipped" in capsys.readouterr().out
    assert len(s3.calls) == 2 and not (tmp_path / "eegdash-corpus-v0.zarr/1").exists()
    assert corpus_mod.main([*argv_tier, "--licences", "CC0-1.0"]) == 1
    assert "pass licence_tier or licences, not both" in capsys.readouterr().out

    # without --dest: into <cache-dir>/<corpus>/
    cache = tmp_path / "cache"
    argv = ["download-zarr", "eegdash-corpus-v0", "--cache-dir", str(cache)]
    assert corpus_mod.main([*argv, "--datasets", "ds001", "--accept-licences"]) == 0
    store = cache / "eegdash-corpus-v0" / "eegdash-corpus-v0.zarr"
    assert (store / "0/c").read_bytes() == b"x"


@pytest.fixture
def store(tmp_path: Path):
    """A merged store and each dataset's raw sessions (T, C) and positions.

    ds999901 (CC0-1.0): two sessions on 2 channels, one value to clip;
    ds999902 (CC-BY-NC-4.0): one session on 3 channels, the second flat.
    """
    pytest.importorskip("zarr")
    rng = np.random.default_rng(0)
    bank = Bank(["Cz", "Fz", "Pz"], rng.normal(0, 0.05, (3, 3)).astype("float32"))
    licences = {"ds999901": "CC0-1.0", "ds999902": "CC-BY-NC-4.0"}
    sessions = {
        "ds999901": [
            rng.normal(5, 20, (2 * WINDOW + 1, 2)),
            rng.normal(0, 5, (3 * WINDOW + 1, 2)),
        ],
        "ds999902": [rng.normal(0, 20, (2 * WINDOW + 1, 3))],
    }
    sessions["ds999901"][0][7, 1] = 1e4
    sessions["ds999902"][0][:, 1] = rng.normal(0, 1e-8, 2 * WINDOW + 1)
    raw = {}
    for dsid, signals in sessions.items():
        names = ["Cz", "Fz", "Pz"][: signals[0].shape[1]]
        writer = ZarrGroupWriter(tmp_path / dsid, dsid, bank, compress=False)
        signals = [s.astype("<f4") for s in signals]
        for k, signal in enumerate(signals):
            writer.append(Prepared(signal.copy(), names, [], 200.0), f"r{k}", {})
        writer.finalize({})
        raw[dsid] = (signals, bank.positions(names))
    merge_parts(
        [tmp_path / d for d in licences],
        tmp_path,
        "eegdash-corpus-v0",
        link="copy",
        licences=licences,
    )
    return EEGDashCorpus("eegdash-corpus-v0", cache_dir=tmp_path).open_zarr(), raw


def test_open_zarr_reads_the_metadata_of_a_merged_store(store):
    meta, _ = store
    licences = {"ds999901": "CC0-1.0", "ds999902": "CC-BY-NC-4.0"}
    assert meta.datasets == ["ds999901", "ds999902"]
    assert meta.licences == licences
    assert meta.n_samples == 7
    assert [b["dataset"] for b in meta.buckets(licences={"CC0-1.0"})] == ["ds999901"]
    assert [b["licence"] for b in meta.buckets(datasets=["ds999902"])] == [
        "CC-BY-NC-4.0"
    ]


def test_zarr_dataset_items_are_the_windows_normalised_by_session(store):
    meta, raw = store
    ds = meta.dataset()
    assert len(ds) == 7 and ds.n_chans.tolist() == [2] * 5 + [3] * 2
    i = 0
    for signals, positions in raw.values():
        for signal in signals:
            mean, sd = signal.mean(0), signal.std(0)  # the writer's session stats
            for row in range((len(signal) - 1) // WINDOW):
                x, pos = ds[i]
                want = (signal[row * WINDOW : (row + 1) * WINDOW] - mean) / sd
                want = np.clip(want, -15, 15).T
                want[sd <= 1e-6] = 0  # the flat channel reads 0
                assert x.dtype == pos.dtype == torch.float32
                np.testing.assert_array_equal(x.numpy(), want)
                np.testing.assert_array_equal(pos.numpy(), positions)
                i += 1
    assert ds[0][0][1, 7] == 15 and (ds[5][0][1] == 0).all()
    assert ds[0][1] is not ds[1][1]  # a fresh positions tensor per item
    assert torch.equal(ds[np.int64(6)][0], ds[6][0])
    for i in (-1, 7):
        with pytest.raises(IndexError):
            ds[i]
    assert meta.dataset(clip=1.0)[0][0].abs().max() == 1
    # a store written before the writer zeroed flat channels keeps their residue
    zarr = pytest.importorskip("zarr")
    g = zarr.open_group(meta.path, mode="r+")["1"]
    data, stats = g["data"][:], g["stats"][:]
    data[:, :, 1] = 1e-8 * np.where(np.arange(WINDOW) % 2, 1, -1)
    stats[0, :, 1] = 0, 1e-8
    g["data"][:], g["stats"][:] = data, stats
    assert (meta.dataset()[5][0][1] == 0).all()
    assert (meta.dataset(sd_floor=0)[5][0][1] != 0).any()


def test_zarr_dataset_raw_values_and_metadata(store):
    meta, raw = store
    ds = meta.dataset(normalize=False, metadata=True)
    x, pos, info = ds[6]
    signal = raw["ds999902"][0][0]
    want = signal[WINDOW : 2 * WINDOW].T.copy()
    want[1] = 0  # the flat channel, stored as zeros by the writer
    np.testing.assert_array_equal(x.numpy(), want)
    assert (
        x.dtype == pos.dtype == torch.float32 and ds[0][0][1, 7] == 1e4
    )  # µV, unclipped
    assert torch.equal(
        meta.dataset(normalize=False, sd_floor=1e9, clip=1.0)[0][0], ds[0][0]
    )
    assert len(meta.dataset()[0]) == 2  # (x, pos) unless metadata=True
    w = {"length": WINDOW}  # version 1: every window full
    assert [ds[i][2] for i in (1, 2, 6)] == [
        {"dataset": "ds999901", "bucket": 0, "session": 0, "row": 1, "file": "r0", **w},
        {"dataset": "ds999901", "bucket": 0, "session": 1, "row": 2, "file": "r1", **w},
        {"dataset": "ds999902", "bucket": 1, "session": 0, "row": 1, "file": "r0", **w},
    ]
    assert all(
        type(v) is int for k, v in ds[2][2].items() if k in ("bucket", "session", "row")
    )
    assert (
        meta.dataset(buckets=[1], metadata=True)[0][2]["bucket"] == 1
    )  # the id, not the position
    x, pos, info = next(iter(DataLoader(meta.dataset(metadata=True), batch_size=2)))
    assert x.shape == (2, 2, WINDOW) and info["dataset"] == ["ds999901"] * 2
    assert info["file"] == ["r0"] * 2
    for key, want in {"bucket": [0, 0], "session": [0, 0], "row": [0, 1]}.items():
        assert torch.equal(info[key], torch.tensor(want))


def test_zarr_dataset_n_chans_feeds_braindecodes_grouped_sampler(store):
    samplers = pytest.importorskip("braindecode.samplers")
    if not hasattr(samplers, "GroupedBatchSampler"):
        pytest.skip("this braindecode has no GroupedBatchSampler")
    ds = store[0].dataset()
    assert ds.n_chans.dtype == np.int16
    batches = samplers.GroupedBatchSampler(ds.n_chans, {2: 5, 3: 2})
    assert sorted(map(sorted, batches)) == [[0, 1, 2, 3, 4], [5, 6]]


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_zarr_dataset_loads_in_worker_processes(store, context):
    meta, _ = store
    ds = meta.dataset()
    ds[0]  # a bucket the parent loaded goes to the workers with the dataset
    batches = [np.flatnonzero(ds.n_chans == c).tolist() for c in (2, 3)]
    loader = DataLoader(
        ds, batch_sampler=batches, num_workers=2, multiprocessing_context=context
    )
    for (x, pos), batch in zip(loader, batches, strict=True):
        assert torch.equal(x, torch.stack([ds[i][0] for i in batch]))
        assert pos.shape == (len(batch), ds.n_chans[batch[0]], 3)


def test_zarr_dataset_filters_and_refusals(store):
    import zarr

    meta, _ = store
    assert meta.dataset(datasets=["ds999902"]).n_chans.tolist() == [3, 3]
    assert torch.equal(meta.dataset(datasets=["ds999902"])[0][0], meta.dataset()[5][0])
    assert len(meta.dataset(licences=(lic for lic in ["CC0-1.0"]))) == 5
    assert len(meta.dataset(datasets="ds999901")) == 5  # a bare string is one value
    assert torch.equal(meta.dataset(buckets=[1])[1][0], meta.dataset()[6][0])
    assert len(meta.dataset(buckets="0", licences=["CC0-1.0"])) == 5
    assert len(meta.dataset(buckets=[0], licence_tier="commercial")) == 5
    for kw, error in [
        ({"datasets": ["ds999901", "ds999999"]}, r"dataset \['ds999999'\]"),
        ({"licences": ["MIT"]}, r"licence \['MIT'\]"),
        ({"buckets": [0, 9]}, r"bucket \['9'\] not found"),
        ({"buckets": "10"}, r"bucket \['10'\] not found"),  # one id, not "1" and "0"
        ({"buckets": []}, "no bucket matches"),
        ({"datasets": ["ds999901"], "licences": ["CC-BY-NC-4.0"]}, "no bucket matches"),
        ({"datasets": ["ds999901"], "buckets": [1]}, "no bucket matches"),
        ({"licence_tier": "commercial", "buckets": [1]}, "no bucket matches"),
    ]:
        with pytest.raises(ValueError, match=error):
            meta.dataset(**kw)
    for kw, error in [
        ({"scale": "mad"}, "'sd' or 'iqr'"),
        ({"scale": "iqr"}, "needs the robust array"),  # version 1 has none
    ]:
        with pytest.raises(ValueError, match=error):
            meta.dataset(**kw)
    with pytest.raises(
        ValueError, match=r"buckets without events or kept last windows \[0, 1\]"
    ):
        meta.trials(0, 1)  # version 1 keeps no events
    shutil.rmtree(meta.path / "1")  # a bucket absent from disk: the others read
    assert len(meta.dataset(datasets=["ds999901"])) == 5
    with pytest.raises(ValueError, match=r"missing on disk \[1\]"):
        meta.dataset()
    for key, value in [("format", "reve-memmap"), ("version", 3), ("window", 1000)]:
        root = zarr.open_group(meta.path, mode="r+")
        kept, root.attrs[key] = root.attrs[key], value
        with pytest.raises(ValueError, match=r"\(format, version, window\)"):
            ZarrCorpusMetadata(meta.path).dataset(datasets=["ds999901"])
        root.attrs[key] = kept


def test_licence_terms_name_each_licence_and_its_duties(monkeypatch):
    """The terms come from the file list: the licences present, and non-commercial, share-alike, GPL duties only when present."""
    from eegdash.corpus_store import ZarrFileEntry, ZarrFileList

    def terms(*lics):
        files = tuple(
            ZarrFileEntry(
                path=f"s.zarr/{i}/x",
                size=1,
                sha256="0" * 64,
                bucket=str(i),
                dataset=f"d{i}",
                licence=lic,
            )
            for i, lic in enumerate(lics)
        )
        return licence_terms(
            ZarrFileList(corpus_id="c", files=files, base_url="s3://b/c/")
        )

    t = terms("CC0-1.0", "CC0-1.0", "CC-BY-NC-4.0", "CC-BY-SA-4.0", "GPL-3.0")
    assert "5 datasets" in t and "CC0-1.0 (2)" in t and "credit the datasets" in t
    assert "non-commercial" in t and "share-alike" in t and "GNU licence's terms" in t
    plain = terms("CC0-1.0", "CC-BY-4.0")
    assert "credit the datasets" in plain
    assert not any(
        w in plain for w in ("non-commercial", "share-alike", "derivatives", "GNU")
    )
    assert "credit" not in terms("CC0-1.0") and "derivatives" in terms("cc-by-nd-4.0")
    assert "GNU" in terms("LGPL-3.0-only") and "share-alike" in terms("CC-BY-NC-SA-4.0")
    # a dataset with no listed licence is named; a list with no dataset column says so
    assert "none listed (1: d1)" in terms("CC0-1.0", None) and "2 datasets" in terms(
        "CC0-1.0", None
    )
    bare = ZarrFileList(
        corpus_id="c",
        files=(ZarrFileEntry(path="s.zarr/zarr.json", size=1, sha256="0" * 64),),
    )
    assert "names no dataset or licence" in licence_terms(bare)


def test_licence_tier_selects_the_file_list_the_terms_and_the_reader(
    monkeypatch, store
):
    assert (COMMERCIAL_LICENCES, NOT_COMMERCIAL_LICENCES) == (
        {"CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0"},
        {"CC-BY-NC-4.0", "CC-BY-NC-SA-4.0", "GPL-3.0"},
    )
    tiered = _FILE_LIST + f"eegdash-corpus-v0.zarr/2/zarr.json,40,{H},2,ds003,GPL-3.0\n"
    corpus = _corpus(monkeypatch, tiered)
    buckets = lambda tier: corpus.zarr_file_list(licence_tier=tier).buckets  # noqa: E731
    # commercial keeps CC0 and leaves out the -NC and the GPL buckets; None keeps every licence
    assert (buckets("commercial"), buckets(None)) == (["0"], ["0", "1", "2"])
    # the 4 root files kept
    assert len(corpus.zarr_file_list(licence_tier="commercial").files) == 5
    with pytest.raises(LicenceTermsNotAccepted) as terms:
        corpus.download_zarr(licence_tier="commercial")
    assert "1 dataset," in str(terms.value)
    assert "-NC" not in str(terms.value) and "GNU" not in str(terms.value)

    meta, _ = store
    assert (
        len(meta.dataset(licence_tier="commercial")) == 5 and len(meta.dataset()) == 7
    )
    # as after a commercial download: the tier reads, the whole store does not
    shutil.rmtree(meta.path / "1")
    assert meta.dataset(licence_tier="commercial").buckets == ["0"]

    custom = tiered.replace("CC0-1.0", "LicenseRef-x")
    nc_only = "\n".join(tiered.splitlines()[:5] + tiered.splitlines()[6:]) + "\n"
    for text, kw, error in [
        (tiered, {"licence_tier": "permissive"}, "must be 'commercial'"),
        (tiered, {"licence_tier": ["commercial"]}, "must be 'commercial'"),
        (tiered, {"licence_tier": "commercial", "licences": ["CC0-1.0"]}, "not both"),
        (custom, {"licence_tier": "commercial"}, r"unknown: \['LicenseRef-x'\]"),
        (nc_only, {"licence_tier": "commercial"}, "no bucket is in the licence tier"),
    ]:
        with pytest.raises(ValueError, match=error):
            _corpus(monkeypatch, text).zarr_file_list(**kw)
    # no tier: no refusal
    assert len(_corpus(monkeypatch, custom).zarr_file_list().files) == 7
    # the root metadata's buckets, relabelled for the last two
    rows = meta._attrs["buckets"]
    for licence, kw, error in [
        (None, {"licence_tier": "permissive"}, "must be 'commercial'"),
        (None, {"licence_tier": "commercial", "licences": ["CC0-1.0"]}, "not both"),
        (
            "LicenseRef-x",
            {"licence_tier": "commercial"},
            r"unknown: \['LicenseRef-x'\]",
        ),
        (
            "CC-BY-NC-4.0",
            {"licence_tier": "commercial"},
            "no bucket is in the licence tier",
        ),
    ]:
        meta._attrs["buckets"] = [
            dict(b, licence=licence) if licence else b for b in rows
        ]
        with pytest.raises(ValueError, match=error):
            meta.dataset(**kw)
