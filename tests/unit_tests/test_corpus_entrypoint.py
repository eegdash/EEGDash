"""Unit tests for server-backed Corpus API, licence tiers, and Zarr store entry point."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from eegdash import EEGDash, EEGDashCorpus
from eegdash.corpus_store import (
    LICENCE_TIERS,
    ZarrCorpusStore,
    download_zarr_manifest,
    fetch_zarr_manifest,
    parse_zarr_manifest,
    resolve_licences,
    resolve_zarr_manifest_artifact,
)
from eegdash.http_api_client import EEGDashAPIClient


def _mock_response(payload, status_code: int = 200):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.text = payload if isinstance(payload, str) else json.dumps(payload)
    resp.raise_for_status = MagicMock()
    return resp


class _FakeS3:
    def __init__(self, objects: dict[str, bytes]):
        self.objects = objects
        self.calls: list[str] = []

    def get_object(self, Bucket: str, Key: str):
        uri = f"{Bucket}/{Key}"
        self.calls.append(uri)
        if uri not in self.objects:
            raise KeyError(uri)
        data = self.objects[uri]

        class _Body:
            def iter_chunks(self, chunk_size: int = 1 << 20):
                yield data

        return {"Body": _Body()}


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


def test_licence_tiers_on_shipped_v0_corpus():
    full = EEGDashCorpus("eegdash-corpus-v0")
    commercial = EEGDashCorpus("eegdash-corpus-v0", licence_tier="commercial")
    permissive = EEGDashCorpus("eegdash-corpus-v0", licence_tier="permissive")
    non_commercial = EEGDashCorpus("eegdash-corpus-v0", licence_tier="non-commercial")
    cc0_only = EEGDashCorpus("eegdash-corpus-v0", licences={"CC0-1.0"})

    assert full.name == "eegdash-corpus-v0"
    assert len(full.ids) == 77
    assert len(non_commercial.ids) == 77
    assert len(commercial.ids) == 75
    assert len(permissive.ids) == 63
    assert len(cc0_only.ids) == 52

    # Commercial tier excludes CC-BY-NC-4.0 and GPL-3.0
    commercial_licences = set(commercial.table["licence"])
    assert commercial_licences == LICENCE_TIERS["commercial"]
    assert "CC-BY-NC-4.0" not in commercial_licences
    assert "GPL-3.0" not in commercial_licences

    summary = full.licence_summary()
    assert summary["CC0-1.0"]["datasets"] == 52
    assert summary["CC0-1.0"]["commercial"] is True
    assert summary["CC-BY-NC-4.0"]["datasets"] == 1
    assert summary["CC-BY-NC-4.0"]["commercial"] is False


def test_resolve_licences_validation():
    with pytest.raises(ValueError, match="not both"):
        resolve_licences(licence_tier="commercial", licences={"CC0-1.0"})
    with pytest.raises(ValueError, match="Unknown licence_tier"):
        resolve_licences(licence_tier="unknown-tier")
    with pytest.raises(ValueError, match="at least one"):
        resolve_licences(licences=[])


def test_corpus_from_server_resolves_and_filters_private_and_licences():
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

    comm = EEGDashCorpus.from_server(
        "eegdash-corpus-v1", licence_tier="commercial", eeg_dash_instance=fake_api
    )
    assert comm.ids == ["ds001"]


def test_parse_manifest_formats_and_path_traversal_guard():
    csv_text = (
        "path,size,sha256,bucket,dataset,licence\n"
        "eegdash-corpus-v0.zarr/zarr.json,12,abc,,,\n"
        "eegdash-corpus-v0.zarr/0/zarr.json,20,def,0,ds001,CC0-1.0\n"
        "eegdash-corpus-v0.zarr/1/zarr.json,30,ghi,1,ds002,CC-BY-NC-4.0\n"
    )
    manifest = parse_zarr_manifest(
        csv_text, corpus_id="eegdash-corpus-v0", base_url="s3://eegdash-zarr/v0"
    )
    assert manifest.total_bytes == 62
    assert manifest.buckets == ["0", "1"]
    assert manifest.licence_counts == {"CC-BY-NC-4.0": 1, "CC0-1.0": 1}

    comm = manifest.filter(licence_tier="commercial")
    assert [f.path for f in comm.files] == [
        "eegdash-corpus-v0.zarr/zarr.json",
        "eegdash-corpus-v0.zarr/0/zarr.json",
    ]

    sums_text = "deadbeef  eegdash-corpus-v0.zarr/zarr.json\n"
    sums_manifest = parse_zarr_manifest(sums_text, corpus_id="eegdash-corpus-v0")
    assert sums_manifest.files[0].sha256 == "deadbeef"

    with pytest.raises(ValueError, match="Unsafe relative path"):
        parse_zarr_manifest(
            {"files": [{"path": "../escape.json"}]}, corpus_id="eegdash-corpus-v0"
        )


def test_fetch_zarr_manifest_from_server_bundle_and_missing_error():
    bundle = {
        "corpus_id": "eegdash-corpus-v0",
        "public_base_url": "https://data.eegdash.org",
        "external_artifacts": {
            "zarr_manifest_commercial": {
                "href": "/static/catalog/eegdash/corpora/eegdash-corpus-v0/zarr-commercial.json",
                "base_url": "s3://eegdash-corpus/v0",
            },
            "zarr_manifest": {
                "href": "/static/catalog/eegdash/corpora/eegdash-corpus-v0/zarr-all.json",
                "base_url": "s3://eegdash-corpus/v0",
            },
        },
    }
    key, _ = resolve_zarr_manifest_artifact(bundle, licence_tier="commercial")
    assert key == "zarr_manifest_commercial"

    manifest_json = {
        "corpus_id": "eegdash-corpus-v0",
        "base_url": "s3://eegdash-corpus/v0",
        "files": [
            {"path": "eegdash-corpus-v0.zarr/zarr.json", "size": 10},
            {
                "path": "eegdash-corpus-v0.zarr/0/zarr.json",
                "size": 20,
                "bucket": "0",
                "dataset": "ds001",
                "licence": "CC0-1.0",
            },
        ],
    }

    fake_client = MagicMock()
    fake_client.api_url = "https://data.eegdash.org"
    fake_client.get_corpus_bundle.return_value = bundle
    fake_session = MagicMock()
    fake_session.get.return_value = _mock_response(manifest_json)

    manifest = fetch_zarr_manifest(
        "eegdash-corpus-v0",
        licence_tier="commercial",
        client=fake_client,
        session=fake_session,
    )
    assert len(manifest.files) == 2
    assert manifest.source_url == (
        "https://data.eegdash.org/static/catalog/eegdash/corpora/"
        "eegdash-corpus-v0/zarr-commercial.json"
    )

    # Bundle without Zarr file list raises actionable LookupError
    fake_client.get_corpus_bundle.return_value = {
        "corpus_id": "eegdash-corpus-v0",
        "external_artifacts": {
            "bundle_lock": {"href": "/api/eegdash/corpora/eegdash-corpus-v0/bundle"}
        },
    }
    with pytest.raises(LookupError, match="zarr_manifest"):
        fetch_zarr_manifest("eegdash-corpus-v0", client=fake_client)


def test_download_zarr_manifest_s3_resumable_and_hash_verified(tmp_path: Path):
    root_bytes = b'{"zarr_format": 3}'
    chunk_bytes = b"0123456789abcdef"
    manifest_payload = {
        "corpus_id": "eegdash-corpus-v0",
        "base_url": "s3://eegdash-corpus/v0",
        "files": [
            {
                "path": "eegdash-corpus-v0.zarr/zarr.json",
                "size": len(root_bytes),
                "sha256": hashlib.sha256(root_bytes).hexdigest(),
            },
            {
                "path": "eegdash-corpus-v0.zarr/0/data/c/0",
                "size": len(chunk_bytes),
                "sha256": hashlib.sha256(chunk_bytes).hexdigest(),
                "bucket": "0",
                "dataset": "ds001",
                "licence": "CC0-1.0",
            },
        ],
    }
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest_payload), encoding="utf-8")

    s3 = _FakeS3(
        {
            "eegdash-corpus/v0/eegdash-corpus-v0.zarr/zarr.json": root_bytes,
            "eegdash-corpus/v0/eegdash-corpus-v0.zarr/0/data/c/0": chunk_bytes,
        }
    )

    corpus = EEGDashCorpus("eegdash-corpus-v0", cache_dir=tmp_path)
    dest = tmp_path / "zarr-out"
    rep1 = corpus.download_zarr(
        dest,
        licence_tier="commercial",
        manifest_url=manifest_file,
        n_jobs=2,
        verify="hash",
        s3_client=s3,
    )
    assert rep1.ok
    assert rep1.downloaded == 2
    assert rep1.skipped == 0
    assert (dest / "eegdash-corpus-v0.zarr/zarr.json").read_bytes() == root_bytes

    # Second run skips already-valid files with zero S3 calls
    s3.calls.clear()
    rep2 = download_zarr_manifest(
        parse_zarr_manifest(manifest_payload, corpus_id="eegdash-corpus-v0"),
        dest,
        n_jobs=2,
        verify="hash",
        s3_client=s3,
    )
    assert rep2.ok
    assert rep2.downloaded == 0
    assert rep2.skipped == 2
    assert s3.calls == []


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
    assert len(store.buckets(licence_tier="non-commercial")) == 2
    assert [b["dataset"] for b in store.buckets(licence_tier="commercial")] == ["ds001"]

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

    samples = list(store.iter_samples(licence_tier="commercial"))
    assert len(samples) == 1
