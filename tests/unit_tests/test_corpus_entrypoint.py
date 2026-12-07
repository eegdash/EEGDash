"""Unit tests for server-backed Corpus API and Zarr store entry point."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from botocore.exceptions import ClientError

from eegdash import EEGDash, EEGDashCorpus, downloader
from eegdash.corpus_store import ZarrCorpusStore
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
    """boto3's get_object over a dict; a missing key is a 403, as on a public bucket."""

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
        return {"Body": _Body(data), "ContentLength": len(data)}


class _FakeZarrGroup:
    def __init__(self, attrs: dict, children: dict):
        self.attrs = attrs
        self._children = children

    def __getitem__(self, key: str):
        return self._children[key]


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


_FILE_LIST = (
    "path,size,sha256,bucket,dataset,licence\n"
    "eegdash-corpus-v0.zarr/zarr.json,12,abc,,,\n"
    "eegdash-corpus-v0-buckets.csv,5,abc,,,\n"
    "eegdash-corpus-v0-manifest.csv,5,abc,,,\n"
    "eegdash-corpus-v0-licences.csv,5,abc,,,\n"
    "eegdash-corpus-v0.zarr/0/zarr.json,20,def,0,ds001,CC0-1.0\n"
    "eegdash-corpus-v0.zarr/1/zarr.json,30,ghi,1,ds002,CC-BY-NC-4.0\n"
)


@pytest.mark.parametrize(
    "subset", [{"datasets": ["ds001"]}, {"buckets": [0]}, {"licences": ["CC0-1.0"]}]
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

    corpus = _corpus(monkeypatch, "path,size,sha256\n../escape.json,1,abc\n")
    with pytest.raises(ValueError, match="Unsafe relative path"):
        corpus.zarr_file_list()

    # write_file_list's own columns: the whole list, but no subset
    corpus = _corpus(monkeypatch, "path,size,sha256\nx.zarr/zarr.json,1,abc\n")
    assert len(corpus.zarr_file_list().files) == 1
    with pytest.raises(ValueError, match="no bucket column"):
        corpus.zarr_file_list(datasets=["ds001"])

    with pytest.raises(ValueError, match="named corpus"):
        EEGDashCorpus(["ds001"], eeg_dash_instance=corpus.client).zarr_file_list()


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
    csv_text = (
        "path,size,sha256,bucket,dataset,licence\n"
        f"eegdash-corpus-v0.zarr/zarr.json,{len(root_bytes)},"
        f"{hashlib.sha256(root_bytes).hexdigest()},,,\n"
        f"eegdash-corpus-v0.zarr/0/data/c/0,{len(chunk_bytes)},"
        f"{hashlib.sha256(chunk_bytes).hexdigest()},0,ds001,CC0-1.0\n"
    )
    key = "eegdash-corpus/v0/eegdash-corpus-v0.zarr/0/data/c/0"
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

    rep = corpus.download_zarr(n_jobs=2, verify="hash")
    assert (rep.downloaded, rep.skipped, rep.bytes_downloaded) == (2, 0, 34)
    assert (store / "zarr.json").read_bytes() == root_bytes

    # a rerun reads nothing; a file of the right size but wrong bytes is
    # skipped by the size check and fetched again by the hash check
    s3.calls.clear()
    chunk.write_bytes(b"x" * len(chunk_bytes))
    assert corpus.download_zarr().skipped == 2 and s3.calls == []
    assert corpus.download_zarr(verify="hash").downloaded == 1
    assert chunk.read_bytes() == chunk_bytes

    # a missing object, then a short one: every file tried, one error naming
    # the file, nothing left in its folder; a rerun fetches only that file
    chunk.unlink()
    for stored in (None, chunk_bytes[:-1]):
        s3.objects.pop(key, None)
        if stored is not None:
            s3.objects[key] = stored
        with pytest.raises(OSError, match="1 of 2 files .*0/data/c/0"):
            corpus.download_zarr()
        assert list(chunk.parent.iterdir()) == []
    s3.objects[key] = chunk_bytes
    s3.calls.clear()
    assert corpus.download_zarr().downloaded == 1 and s3.calls == [key]

    with pytest.raises(ValueError, match="s3://"):
        _corpus(monkeypatch, csv_text, base_url="https://host/").download_zarr(tmp_path)


def test_zarr_corpus_store_filtering_and_reve_normalization(tmp_path: Path):
    data = np.array([[[10.0, 100.0], [20.0, -100.0]]], dtype=np.float32)  # (1, 2, 2)
    stats = np.array(
        [[[10.0, 0.0], [2.0, 2.0]]], dtype=np.float32
    )  # (1, 2, C) -> mean, sd
    session = np.array([0], dtype=np.int64)
    positions = np.array([[0.0, 0.0, 0.08], [0.05, 0.0, 0.06]], dtype=np.float32)

    b0 = _FakeZarrGroup(
        attrs={
            "dataset": "ds001",
            "licence": "CC0-1.0",
            "source": "NEMAR",
            "channels": ["Cz", "C4"],
        },
        children={
            "data": data,
            "stats": stats,
            "session": session,
            "positions": positions,
        },
    )
    b1 = _FakeZarrGroup(
        attrs={
            "dataset": "ds002",
            "licence": "CC-BY-NC-4.0",
            "source": "OpenNeuro",
            "channels": ["Cz", "C4"],
        },
        children={
            "data": data,
            "stats": stats,
            "session": session,
            "positions": positions,
        },
    )
    root = _FakeZarrGroup(
        attrs={
            "n_samples": 2,
            "licences": {"ds001": "CC0-1.0", "ds002": "CC-BY-NC-4.0"},
            "buckets": [
                {"bucket": 0, "dataset": "ds001", "n_samples": 1},
                {"bucket": 1, "dataset": "ds002", "n_samples": 1},
            ],
        },
        children={"0": b0, "1": b1},
    )

    store = ZarrCorpusStore(tmp_path / "eegdash-corpus-v0.zarr", root=root)
    assert len(store.buckets()) == 2
    assert [b["dataset"] for b in store.buckets(licences={"CC0-1.0"})] == ["ds001"]

    x_norm, pos, meta = store.read_sample(0, 0, normalize=True, clip=15.0)
    # Channel 0: (10-10)/2=0, (20-10)/2=5; Channel 1: (100-0)/2=50 -> clipped to 15, -50 -> -15
    np.testing.assert_allclose(
        x_norm, np.array([[0.0, 15.0], [5.0, -15.0]], dtype=np.float32)
    )
    assert pos.shape == (2, 3)
    assert meta["dataset"] == "ds001"
    assert meta["channels"] == ["Cz", "C4"]

    x_raw, _, _ = store.read_sample(0, 0, normalize=False)
    np.testing.assert_allclose(x_raw, data[0])

    samples = list(store.iter_samples(licences={"CC0-1.0"}))
    assert len(samples) == 1
