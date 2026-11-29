import os
from pathlib import Path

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


def test_downloader_gap(tmp_path):
    # Trigger downloader.py 99 (return local_path)
    p = tmp_path / "dummy.txt"
    p.write_text("hello")
    # download_s3_file will return local_path if it exists and remote_size is None
    from unittest.mock import patch

    with patch("eegdash.downloader._remote_size", return_value=None):
        res = downloader.download_s3_file("s3://bucket/dummy.txt", p)
        assert res == p


from unittest.mock import MagicMock, patch

import pytest


def test_download_s3_file_incomplete_raises_oserror(tmp_path):
    """Test that incomplete download raises OSError (line 92-96)."""
    from eegdash.downloader import download_s3_file

    local_file = tmp_path / "test.txt"

    mock_fs = MagicMock()
    # Remote says file is 100 bytes
    mock_fs.info.return_value = {"size": 100}

    # Mock _filesystem_get to write fewer bytes than expected
    def mock_get(filesystem, s3path, filepath, size):
        filepath.write_bytes(b"short")  # Only 5 bytes, not 100

    with patch("eegdash.downloader._filesystem_get", mock_get):
        with pytest.raises(OSError, match="Incomplete download"):
            download_s3_file(
                s3_path="s3://bucket/test.txt",
                local_path=local_file,
                filesystem=mock_fs,
            )

    pass


def test_download_file_incomplete_error(tmp_path):
    """Test that incomplete download raises OSError."""
    from unittest.mock import MagicMock, patch

    import pytest

    from eegdash.downloader import download_s3_file

    local_path = tmp_path / "incomplete_file.txt"

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 1000}  # Expected 1000 bytes

    # Mock _filesystem_get to create a file with wrong size (simulates incomplete download)
    def mock_get(*args, **kwargs):
        local_path.write_bytes(b"short")  # Only 5 bytes, not 1000

    with patch("eegdash.downloader._filesystem_get", side_effect=mock_get):
        with pytest.raises(OSError, match="Incomplete download"):
            download_s3_file("s3://bucket/file.txt", local_path, filesystem=mock_fs)


def test_download_file_existing_with_unknown_remote_size(tmp_path):
    """Test download when remote size is None and file exists."""
    from unittest.mock import MagicMock

    from eegdash.downloader import download_s3_file

    local_file = tmp_path / "test.txt"
    local_file.write_text("existing content")

    mock_fs = MagicMock()
    # Return None for remote size (line 84)
    mock_fs.info.side_effect = Exception("No size info")

    result = download_s3_file(
        s3_path="s3://bucket/test.txt", local_path=local_file, filesystem=mock_fs
    )
    # Should return existing file since we can't verify size
    assert result == local_file


def test_download_files_skip_existing_with_matching_size(tmp_path):
    """Test download_files skips files with matching size."""
    from unittest.mock import MagicMock

    from eegdash.downloader import download_files

    local_file = tmp_path / "test.txt"
    local_file.write_bytes(b"12345")  # 5 bytes

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 5}  # Remote size matches

    # Line 130: skip existing file with matching size
    result = download_files(
        [("s3://bucket/test.txt", local_file)],
        filesystem=mock_fs,
        skip_existing=True,
    )
    # Should return empty since file was skipped
    assert local_file not in result


def test_download_files_skip_existing_false(tmp_path):
    """Test download_files with skip_existing=False removes existing files."""
    from unittest.mock import MagicMock, patch

    import pytest

    from eegdash.downloader import download_files

    local_file = tmp_path / "test.txt"
    local_file.write_bytes(b"old content")

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 10}

    # Line 130: dest exists, skip_existing=False, unlinks file
    with patch("eegdash.downloader._filesystem_get") as mock_get:
        # Simulate new file being written
        def write_new_content(*args, **kwargs):
            local_file.write_bytes(b"new content!")  # 12 bytes != 10

        mock_get.side_effect = write_new_content

        # Lines 136-137: size mismatch raises OSError
        with pytest.raises(OSError, match="Incomplete download"):
            download_files(
                [("s3://bucket/test.txt", local_file)],
                filesystem=mock_fs,
                skip_existing=False,
            )


def test_download_file_remote_size_none(tmp_path):
    """Test download when remote size is None (line 84)."""
    from unittest.mock import MagicMock

    from eegdash.downloader import download_s3_file

    local_path = tmp_path / "test.txt"
    local_path.write_text("existing content")

    mock_fs = MagicMock()
    mock_fs.info.side_effect = Exception("No size info")

    # File exists, remote size is None - should return early
    result = download_s3_file("s3://bucket/key", local_path, filesystem=mock_fs)
    assert result == local_path


def test_download_file_incomplete(tmp_path):
    """Test download raises on incomplete download (line 99)."""
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from eegdash.downloader import download_s3_file

    local_path = tmp_path / "test.txt"

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 1000}  # Expected size

    def mock_get(rpath, lpath, **kwargs):
        Path(lpath).write_text("short")  # Write less than expected

    mock_fs.get_file = mock_get

    with pytest.raises(OSError, match="Incomplete download"):
        download_s3_file("s3://bucket/key", local_path, filesystem=mock_fs)


def test_download_files_skip_existing(tmp_path):
    """Test download_files with skip_existing (line 130)."""
    from unittest.mock import MagicMock

    from eegdash.downloader import download_files

    existing_file = tmp_path / "existing.txt"
    existing_file.write_text("existing content")

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": len("existing content")}

    files = [("s3://bucket/existing.txt", existing_file)]

    result = download_files(files, filesystem=mock_fs, skip_existing=True)
    # Should skip and return empty list
    assert result == []


def test_remote_size_returns_none_on_exception():
    """Test _remote_size returns None on exception (lines 136-137)."""
    from unittest.mock import MagicMock

    from eegdash.downloader import _remote_size

    mock_fs = MagicMock()
    mock_fs.info.side_effect = Exception("Error")

    result = _remote_size(mock_fs, "s3://bucket/key")
    assert result is None


def test_remote_size_invalid_size_type():
    """Test _remote_size with non-integer size."""
    from unittest.mock import MagicMock

    from eegdash.downloader import _remote_size

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": "not_a_number"}

    result = _remote_size(mock_fs, "s3://bucket/key")
    assert result is None


def test_downloader_get_s3_util():
    from eegdash import downloader

    fs = downloader.get_s3_filesystem()
    assert isinstance(fs, downloader.S3Client)
    assert downloader.get_s3path("s3://bucket", "file") == "s3://bucket/file"
    assert downloader.get_s3path("s3://bucket", "/file") == "s3://bucket/file"
    assert downloader.get_s3path("s3://bucket", "") == "s3://bucket"


def test_downloader_remote_size_errors():
    from unittest.mock import MagicMock

    from eegdash import downloader

    mock_fs = MagicMock()
    mock_fs.info.side_effect = Exception("S3 Error")
    assert downloader._remote_size(mock_fs, "s3://b/f") is None

    mock_fs.info.side_effect = None
    mock_fs.info.return_value = {}  # No size key
    assert downloader._remote_size(mock_fs, "s3://b/f") is None

    mock_fs.info.return_value = {"Size": "not_int"}
    assert downloader._remote_size(mock_fs, "s3://b/f") is None


def test_downloader_download_s3_file_exists_match(tmp_path):
    from unittest.mock import MagicMock

    from eegdash import downloader

    f = tmp_path / "test.txt"
    f.write_text("content")

    mock_fs = MagicMock()
    # Remote size matches local (7 bytes)
    mock_fs.info.return_value = {"size": 7}

    res = downloader.download_s3_file("s3://b/test.txt", f, filesystem=mock_fs)
    assert res == f
    mock_fs.get_file.assert_not_called()


def test_downloader_download_s3_file_incomplete(tmp_path):
    from pathlib import Path
    from unittest.mock import MagicMock

    import pytest

    from eegdash import downloader

    f = tmp_path / "incomplete.txt"
    f.touch()  # size 0

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 100}

    # Mock get_file to recreate file but with wrong size
    def mock_get(s3, local, **kwargs):
        Path(local).write_text("b" * 50)  # only 50 bytes, expected 100

    mock_fs.get_file.side_effect = mock_get

    with pytest.raises(OSError, match="Incomplete download"):
        downloader.download_s3_file("s3://b/f", f, filesystem=mock_fs)

    # A custom client wrote an invalid file, but deleting this shared path
    # could remove a concurrent caller's completed replacement.
    assert f.read_text() == "b" * 50


def test_downloader_batch_skip_existing(tmp_path):
    from pathlib import Path
    from unittest.mock import MagicMock

    from eegdash import downloader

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


def test_filesystem_get_rich_fallback(tmp_path):
    """Test _filesystem_get uses TQDM or Rich."""
    from unittest.mock import MagicMock, patch

    import eegdash.downloader as downloader

    mock_fs = MagicMock()
    dest = tmp_path / "test.txt"

    # Force NO Rich
    with patch("eegdash.downloader.Console") as mock_console:
        mock_console.return_value.is_terminal = False
        with patch("eegdash.downloader.TqdmCallback") as mock_tqdm:
            downloader._filesystem_get(mock_fs, "s3://b/f", dest)
            mock_tqdm.assert_called()


def test_download_files_skip_existing_check_explicit(tmp_path):
    """Test download_files checks remote size for skipping."""
    from unittest.mock import MagicMock, patch

    import eegdash.downloader as downloader

    mock_fs = MagicMock()
    dest = tmp_path / "existing.txt"
    dest.write_text("content")

    # Remote size = local size -> skip
    with patch("eegdash.downloader._remote_size", return_value=7):
        downloader.download_files(
            [("s3://b/f", dest)], filesystem=mock_fs, skip_existing=True
        )
        # Should NOT call get_file
        mock_fs.get_file.assert_not_called()


def test_rich_callback_methods():
    """Test RichCallback set_size, relative_update, and close methods."""
    from eegdash.downloader import RichCallback

    callback = RichCallback(size=100, description="Test download")

    # Test set_size updates the total
    callback.set_size(200)
    assert callback.progress.tasks[callback.task_id].total == 200

    # Test relative_update advances progress
    callback.relative_update(50)
    assert callback.progress.tasks[callback.task_id].completed == 50

    # Test close stops the progress
    callback.close()
    assert not callback.progress.live.is_started


def test_filesystem_get_with_rich_console(tmp_path):
    """Test _filesystem_get uses Rich when console is terminal."""
    from unittest.mock import MagicMock, patch

    import eegdash.downloader as downloader

    mock_fs = MagicMock()
    dest = tmp_path / "rich_test.txt"

    # Force Rich path by mocking Console to return is_terminal=True
    with patch("eegdash.downloader.Console") as mock_console:
        mock_console.return_value.is_terminal = True
        with patch("eegdash.downloader.RichCallback") as mock_rich:
            mock_rich.return_value.close = MagicMock()
            downloader._filesystem_get(mock_fs, "s3://b/f", dest, size=100)
            mock_rich.assert_called_once()
            mock_fs.get_file.assert_called_once()


def test_filesystem_get_rich_exception_fallback(tmp_path):
    """Test _filesystem_get falls back to TQDM when Console raises."""
    from unittest.mock import MagicMock, patch

    import eegdash.downloader as downloader

    mock_fs = MagicMock()
    dest = tmp_path / "fallback_test.txt"

    # Force Console to raise exception
    with patch("eegdash.downloader.Console", side_effect=Exception("No console")):
        with patch("eegdash.downloader.TqdmCallback") as mock_tqdm:
            mock_tqdm.return_value.close = MagicMock()
            downloader._filesystem_get(mock_fs, "s3://b/f", dest, size=100)
            mock_tqdm.assert_called_once()


def test_download_files_incomplete_download_raises(tmp_path):
    """Test download_files raises OSError on incomplete download (lines 138-142)."""
    from unittest.mock import MagicMock, patch

    import pytest

    from eegdash.downloader import download_files

    dest = tmp_path / "incomplete.txt"

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 100}

    # Mock _filesystem_get to write wrong size
    def mock_get(*args, **kwargs):
        dest.write_bytes(b"short")  # 5 bytes, expected 100

    with patch("eegdash.downloader._filesystem_get", side_effect=mock_get):
        with pytest.raises(OSError, match="Incomplete download"):
            download_files([("s3://b/f", dest)], filesystem=mock_fs)


def test_download_files_success_path(tmp_path):
    """Test download_files returns downloaded files on success."""
    from unittest.mock import MagicMock, patch

    from eegdash.downloader import download_files

    dest = tmp_path / "success.txt"

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 10}

    # Mock _filesystem_get to write correct size
    def mock_get(*args, **kwargs):
        dest.write_bytes(b"0123456789")  # 10 bytes

    with patch("eegdash.downloader._filesystem_get", side_effect=mock_get):
        result = download_files([("s3://b/f", dest)], filesystem=mock_fs)
        assert dest in result


def test_remote_size_returns_size_from_Size_key():
    """Test _remote_size extracts size from 'Size' key (capital S)."""
    from unittest.mock import MagicMock

    from eegdash.downloader import _remote_size

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"Size": 42}  # Capital S

    result = _remote_size(mock_fs, "s3://bucket/key")
    assert result == 42


def test_download_s3_file_replaces_mismatched_local(tmp_path):
    """Test download_s3_file replaces a cache whose size mismatches."""
    from unittest.mock import MagicMock, patch

    from eegdash.downloader import download_s3_file

    local_file = tmp_path / "mismatch.txt"
    local_file.write_bytes(b"old")  # 3 bytes

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 10}

    # Mock _filesystem_get to write correct size (using kwargs)
    def mock_get(filesystem, s3path, filepath, size=None):
        filepath.write_bytes(b"0123456789")  # 10 bytes

    with patch("eegdash.downloader._filesystem_get", side_effect=mock_get):
        result = download_s3_file("s3://b/f", local_file, filesystem=mock_fs)
        assert result == local_file
        assert local_file.stat().st_size == 10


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


def test_get_file_maps_404_to_file_not_found(tmp_path):
    """A missing key (NoSuchKey / 404) surfaces as FileNotFoundError."""
    c = _bare_s3client()
    c._client.get_object.side_effect = _client_error("NoSuchKey", 404)
    with pytest.raises(FileNotFoundError):
        c.get_file("s3://bucket/key", str(tmp_path / "out.bin"))


def test_get_file_maps_403_to_permission_error(tmp_path):
    """A 403 AccessDenied (how NEMAR reports a missing key with ListBucket denied)
    must surface as PermissionError, which base.py catches to raise a friendly
    DataIntegrityError instead of leaking a raw ClientError.
    """
    c = _bare_s3client()
    c._client.get_object.side_effect = _client_error("AccessDenied", 403)
    with pytest.raises(PermissionError):
        c.get_file("s3://bucket/key", str(tmp_path / "out.bin"))
    # No stray .part file left behind on the error path.
    assert not (tmp_path / "out.bin.part").exists()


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


def test_remote_size_zero_byte_object_is_zero_not_none():
    """A legitimate 0-byte object must report size 0, not None (which would
    disable size verification for empty keys).
    """
    from eegdash.downloader import _remote_size

    mock_fs = MagicMock()
    mock_fs.info.return_value = {"size": 0}
    assert _remote_size(mock_fs, "s3://bucket/empty") == 0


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
