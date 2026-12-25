import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("MNE_USE_USER_CONFIG", "false")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import pytest

import eegdash.downloader as downloader

OPENNEURO_EEG_FILE = (
    "s3://openneuro.org/ds005505/sub-NDARAC904DMU/eeg/"
    "sub-NDARAC904DMU_task-RestingState_eeg.set"
)
OPENNEURO_SMALL_FILES = [
    "ds005505/dataset_description.json",
    "ds005505/participants.tsv",
]

CHALLENGE_EEG_FILE = (
    "s3://nmdatasets/NeurIPS25/R5_mini_L100_bdf/sub-NDARAH793FBF/eeg/"
    "sub-NDARAH793FBF_task-DespicableMe_eeg.bdf"
)
CHALLENGE_SMALL_FILES = [
    "dataset_description.json",
    "participants.tsv",
]


def _require_s3(uri: str) -> None:
    """Skip the test if the requested S3 object cannot be reached."""
    try:
        filesystem = downloader.get_s3_filesystem()
        filesystem.info(uri)
    except Exception as exc:  # pragma: no cover - defensive skip
        pytest.skip(f"S3 resource {uri} not reachable: {exc}")


@pytest.fixture(scope="module")
def openneuro_local_file(cache_dir: Path) -> Path:
    _require_s3("s3://openneuro.org/ds005505/dataset_description.json")
    destination = cache_dir / Path(OPENNEURO_EEG_FILE).name
    if not destination.exists():
        downloader.download_s3_file(OPENNEURO_EEG_FILE, destination)
    return destination


@pytest.fixture(scope="module")
def challenge_local_file(cache_dir: Path) -> Path:
    _require_s3("s3://nmdatasets/NeurIPS25/R5_mini_L100_bdf/dataset_description.json")
    destination = cache_dir / Path(CHALLENGE_EEG_FILE).name
    if not destination.exists():
        downloader.download_s3_file(CHALLENGE_EEG_FILE, destination)
    return destination


@pytest.mark.network
def test_download_s3_file_openneuro_writes_to_destination(openneuro_local_file: Path):
    assert openneuro_local_file.exists()
    assert openneuro_local_file.suffix == ".set"
    assert openneuro_local_file.stat().st_size > 0


@pytest.mark.network
def test_download_s3_file_competition_dataset_converts_to_bdf(
    challenge_local_file: Path,
):
    assert challenge_local_file.exists()
    assert challenge_local_file.suffix == ".bdf"
    assert challenge_local_file.stat().st_size > 0


@pytest.mark.network
def test_download_dependencies_fetches_sidecar_files(cache_dir: Path):
    _require_s3("s3://openneuro.org/ds005505/dataset_description.json")
    pairs = [
        (downloader.get_s3path("s3://openneuro.org", rel_path), cache_dir / rel_path)
        for rel_path in OPENNEURO_SMALL_FILES
    ]
    downloader.download_files(pairs)

    for rel_path in OPENNEURO_SMALL_FILES:
        local_path = cache_dir / rel_path
        assert local_path.exists()
        assert local_path.stat().st_size > 0


@pytest.mark.network
def test_download_dependencies_handles_competition_paths(cache_dir: Path):
    _require_s3("s3://nmdatasets/NeurIPS25/R5_mini_L100_bdf/dataset_description.json")
    dataset_subdir = cache_dir / "ds005509-bdf-mini"
    dataset_subdir.mkdir(parents=True, exist_ok=True)
    pairs = [
        (
            downloader.get_s3path("s3://nmdatasets/NeurIPS25/R5_mini_L100_bdf", rel),
            dataset_subdir / rel,
        )
        for rel in CHALLENGE_SMALL_FILES
    ]
    downloader.download_files(pairs)

    for rel in CHALLENGE_SMALL_FILES:
        local_path = dataset_subdir / rel
        assert local_path.exists()
        assert local_path.stat().st_size > 0


@pytest.mark.parametrize(
    "info,expected",
    [
        (OSError("HEAD unavailable"), None),
        ({}, None),
        ({"size": "invalid"}, None),
        ({"size": 0}, 0),
        ({"size": "7"}, 7),
    ],
)
def test_remote_size(info, expected):
    fs = MagicMock()
    fs.info.side_effect = [info]
    assert downloader._remote_size(fs, "s3://bucket/key") == expected


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize("info", [{"size": 7}, {}, OSError("HEAD unavailable")])
def test_cache_hit_avoids_download(tmp_path, batch, info):
    uri, path = "s3://bucket/key", tmp_path / "cached"
    path.write_bytes(b"content")
    fs = MagicMock()
    fs.info.side_effect = [info]
    if batch:
        assert (
            downloader.download_files([(uri, path)], filesystem=fs, skip_existing=True)
            == []
        )
    else:
        assert downloader.download_s3_file(uri, path, filesystem=fs) == path
    fs.get_file.assert_not_called()
    assert path.read_bytes() == b"content"


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
@pytest.mark.parametrize("cached", [None, b"", b"old"])
@pytest.mark.parametrize("payload", [b"short", b"0123456789", b"too many bytes"])
def test_transfer_checks_downloaded_length(tmp_path, batch, cached, payload):
    uri, path = "s3://bucket/key", tmp_path / "data"
    if cached is not None:
        path.write_bytes(cached)
    fs = MagicMock()
    fs.info.return_value = {"size": 10}
    fs.get_file.side_effect = lambda uri, dest, **kw: Path(dest).write_bytes(payload)
    check = (
        nullcontext()
        if len(payload) == 10
        else pytest.raises(OSError, match="Incomplete download")
    )
    with check:
        if batch:
            assert downloader.download_files([(uri, path)], filesystem=fs) == [path]
        else:
            assert downloader.download_s3_file(uri, path, filesystem=fs) == path
    # A shared path might already contain a concurrent writer's replacement.
    assert path.read_bytes() == payload


def test_batch_forced_refresh_checks_same_size_cache(tmp_path):
    dest = tmp_path / "data"
    dest.write_bytes(b"old")
    fs = MagicMock()
    fs.info.return_value = {"size": 3}
    fs.get_file.side_effect = lambda uri, path, **kw: Path(path).write_bytes(b"long")
    with pytest.raises(OSError, match="Incomplete download"):
        downloader.download_files(
            [("s3://bucket/key", dest)], filesystem=fs, skip_existing=False
        )


def test_downloader_get_s3_util():
    fs = downloader.get_s3_filesystem()
    assert isinstance(fs, downloader.S3Client)
    assert downloader.get_s3path("s3://bucket", "file") == "s3://bucket/file"
    assert downloader.get_s3path("s3://bucket", "/file") == "s3://bucket/file"
    assert downloader.get_s3path("s3://bucket", "") == "s3://bucket"


def test_downloader_batch_skip_existing(tmp_path):
    f1 = tmp_path / "f1"
    f1.write_text("a")
    f2 = tmp_path / "f2"

    mock_fs = MagicMock()
    # f1 size 1 (matches "a"), f2 size 10 (needs DL)
    mock_fs.info.side_effect = [{"size": 1}, {"size": 10}]

    # For f2, assume 'get_file' writes the file
    def mock_get(s3, local, **kwargs):
        Path(local).write_text("b" * 10)

    mock_fs.get_file.side_effect = mock_get

    files = [("s3://b/f1", f1), ("s3://b/f2", f2)]
    downloaded = downloader.download_files(
        files, filesystem=mock_fs, skip_existing=True
    )

    assert len(downloaded) == 1
    assert downloaded == [f2]


def test_filesystem_get_shows_a_tqdm_bar(tmp_path):
    """_filesystem_get feeds a tqdm progress bar and closes it."""
    mock_fs = MagicMock()
    dest = tmp_path / "test.txt"

    with patch("eegdash.downloader.TqdmCallback") as mock_tqdm:
        downloader._filesystem_get(mock_fs, "s3://b/f", dest, size=100)
        mock_tqdm.assert_called_once_with(size=100, description="Downloading test.txt")
        mock_tqdm.return_value.close.assert_called_once()
        mock_fs.get_file.assert_called_once()


def _bare_s3client():
    """An S3Client whose boto3 client is a mock (skips real client creation)."""
    from eegdash.downloader import S3Client

    c = S3Client.__new__(S3Client)
    c._client = MagicMock()
    return c


def _client_error(code, status):
    from botocore.exceptions import ClientError

    return ClientError(
        {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "GetObject",
    )


@pytest.mark.parametrize(
    "status,code,error",
    [
        (404, "NoSuchKey", FileNotFoundError),
        (403, "AccessDenied", PermissionError),
        (400, "InvalidRequest", downloader.ClientError),
        (429, "TooManyRequests", downloader.ClientError),
        (500, "InternalError", downloader.ClientError),
        (503, "SlowDown", downloader.ClientError),
    ],
)
def test_failed_get_retries_only_transient_errors(tmp_path, status, code, error):
    client = _bare_s3client()
    get = client._client.get_object
    get.side_effect = _client_error(code, status)
    with patch("eegdash.downloader.time.sleep") as sleep, pytest.raises(error):
        client.get_file("s3://bucket/key", str(tmp_path / "out.bin"))
    retries = 2 if status in (429, 500, 503) else 0
    assert get.call_count == retries + 1
    assert sleep.call_count == retries
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("detail", [False, True])
def test_s3_listing_is_shallow_but_size_is_recursive(detail):
    client = _bare_s3client()
    pages = client._client.get_paginator.return_value.paginate
    obj = {"Key": "ds/a", "Size": 4}
    pages.return_value = [{}, {"Contents": [obj]}]
    assert client.ls("s3://bucket/ds", detail=detail) == (
        [{"name": "bucket/ds/a", "type": "file"}] if detail else ["bucket/ds/a"]
    )
    pages.assert_called_once_with(Bucket="bucket", Prefix="ds/", Delimiter="/")
    pages.return_value = [
        {"Contents": [obj]},
        {"Contents": [{"Key": "ds/sub/b", "Size": 3}]},
    ]
    assert client.du("s3://bucket/ds/") == 7
    pages.assert_called_with(Bucket="bucket", Prefix="ds/")


@pytest.mark.parametrize("skip", [True, False])
def test_missing_batch_object(tmp_path, skip):
    fs = MagicMock()
    fs.get_file.side_effect = FileNotFoundError("gone")
    files = [("s3://bucket/key", tmp_path / "missing")]
    check = nullcontext() if skip else pytest.raises(FileNotFoundError)
    with check:
        assert downloader.download_files(files, filesystem=fs, skip_missing=skip) == []
    assert not files[0][1].exists()


def test_get_file_atomic_success(tmp_path):
    """Successful download renames the .part temp into place; no temp remains."""
    c = _bare_s3client()
    body = MagicMock()
    body.iter_chunks.return_value = [b"ab", b"cd"]
    c._client.get_object.return_value = {"Body": body, "ContentLength": 4}
    dest = tmp_path / "out.bin"
    c.get_file("s3://bucket/key", str(dest))
    assert dest.read_bytes() == b"abcd"
    assert not (tmp_path / "out.bin.part").exists()


def test_get_file_leaves_no_partial_on_stream_error(tmp_path):
    """A mid-stream failure must not leave a truncated file at the destination
    (skip_existing would otherwise trust it as complete).
    """
    c = _bare_s3client()

    def broken_chunks(**_):
        yield b"partial"
        raise ConnectionError("dropped mid-stream")

    body = MagicMock()
    body.iter_chunks.side_effect = broken_chunks
    c._client.get_object.return_value = {"Body": body, "ContentLength": 999}
    dest = tmp_path / "out.bin"
    with pytest.raises(ConnectionError):
        c.get_file("s3://bucket/key", str(dest))
    assert not dest.exists()
    assert not (tmp_path / "out.bin.part").exists()


class _PrefixFS:
    """Minimal S3Client double: a listable prefix of nested objects (MEF3 layout)."""

    def __init__(self, objects):
        self.objects = objects  # key -> bytes

    def _iter_objects(self, path, delimiter=None):
        _, prefix = downloader._split_s3_uri(path)
        for k, v in self.objects.items():
            if k.startswith(prefix):
                yield {"Key": k, "Size": len(v)}

    def info(self, path):
        return {"size": len(self.objects[downloader._split_s3_uri(path)[1]])}

    def get_file(self, rpath, lpath, **kwargs):
        Path(lpath).write_bytes(self.objects[downloader._split_s3_uri(rpath)[1]])


def test_download_s3_directory_keeps_nested_layout(tmp_path):
    fs = _PrefixFS(
        {
            "ds1/sub-01/ieeg/r_ieeg.mefd/C1.timd/C1-000000.segd/C1-000000.tdat": b"abc",
            "ds1/sub-01/ieeg/r_ieeg.mefd/C1.timd/C1-000000.segd/C1-000000.tmet": b"m",
            "ds1/sub-01/ieeg/r_ieeg.mefd2/other": b"not mine",
        }
    )
    dest = tmp_path / "r_ieeg.mefd"
    downloader.download_s3_directory(
        "s3://openneuro.org/ds1/sub-01/ieeg/r_ieeg.mefd", dest, filesystem=fs
    )
    seg = dest / "C1.timd" / "C1-000000.segd"
    assert (seg / "C1-000000.tdat").read_bytes() == b"abc"
    assert (seg / "C1-000000.tmet").read_bytes() == b"m"
    assert sorted(p.name for p in dest.iterdir()) == ["C1.timd"]


def test_download_s3_directory_empty_prefix_is_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        downloader.download_s3_directory(
            "s3://openneuro.org/ds1/missing.mefd",
            tmp_path / "x",
            filesystem=_PrefixFS({}),
        )


class _SlowBody:
    def __init__(self, data, gate):
        self.data, self.gate = data, gate

    def iter_chunks(self, chunk_size):
        half = len(self.data) // 2
        yield self.data[:half]
        self.gate.wait(5)  # both GETs are mid-stream at the same time
        yield self.data[half:]


class _SharedSidecarS3:
    """Two records of a dataset fetch the same sidecar at once (download_all threads)."""

    def __init__(self, data):
        import threading as _t  # noqa: PLC0415

        self.data, self.gate = data, _t.Barrier(2)

    def get_object(self, Bucket, Key):
        return {
            "Body": _SlowBody(self.data, self.gate),
            "ContentLength": len(self.data),
        }


def _fetch_shared(client, dest, errors):
    try:
        downloader.S3Client.get_file(
            client, "s3://openneuro.org/ds1/sub-01/events.tsv", str(dest)
        )
    except BaseException as e:  # noqa: BLE001
        errors.append(e)


def test_get_file_concurrent_same_destination(tmp_path):
    import threading  # noqa: PLC0415

    data = b"onset\tduration\n" * 4096
    client = downloader.S3Client.__new__(downloader.S3Client)
    client._client = _SharedSidecarS3(data)
    dest, errors = tmp_path / "sub-01_events.tsv", []
    threads = [
        threading.Thread(target=_fetch_shared, args=(client, dest, errors))
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert errors == []
    assert dest.read_bytes() == data
    assert not list(tmp_path.glob("*.part"))


class _DropOnceS3:
    """The first stream breaks mid-body (BrokenPipe on a busy node); the retry succeeds."""

    def __init__(self, data):
        self.data, self.calls = data, 0

    def get_object(self, Bucket, Key):
        from botocore.exceptions import ResponseStreamingError  # noqa: PLC0415

        self.calls += 1
        data, broken = self.data, self.calls == 1

        class _Body:
            def iter_chunks(self, chunk_size):
                yield data[:10]
                if broken:
                    raise ResponseStreamingError(
                        error="Connection broken: BrokenPipeError(32)"
                    )
                yield data[10:]

        return {"Body": _Body(), "ContentLength": len(data)}


def test_get_file_retries_dropped_stream(tmp_path):
    data = b"0123456789abcdefghij"
    client = downloader.S3Client.__new__(downloader.S3Client)
    client._client = _DropOnceS3(data)
    dest = tmp_path / "sub-01_eeg.bdf"
    client.get_file("s3://openneuro.org/ds1/sub-01_eeg.bdf", str(dest))
    assert dest.read_bytes() == data
    assert client._client.calls == 2
    assert not list(tmp_path.glob("*.part"))
