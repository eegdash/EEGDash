"""Exercise corpus cache policy without touching the user's data or the network."""

from unittest.mock import patch

import pytest

from eegdash import testing


@pytest.mark.parametrize("offline", [True, False])
@pytest.mark.parametrize("cached", [True, False])
def test_corpus_cache(tmp_path, monkeypatch, request, offline, cached):
    monkeypatch.setenv("EEGDASH_TESTING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EEGDASH_SKIP_TESTING_DATA", str(offline))
    testing.data_path.cache_clear()
    request.addfinalizer(testing.data_path.cache_clear)
    root = tmp_path / f"eegdash-testing-data-{testing.VERSION}"
    root.mkdir()
    sample = root / "sample.edf"
    if cached:
        sample.touch()
    assert testing.has_testing_data() is cached
    with patch("pooch.retrieve") as retrieve:
        if not cached:
            with pytest.raises(RuntimeError, match="refusing" if offline else "empty"):
                testing.data_path()
            if offline:
                retrieve.assert_not_called()
                return
            retrieve.side_effect = lambda **kwargs: sample.touch()
        assert testing.data_file(sample.name) == sample
        assert testing.has_testing_data()

        @testing.requires_testing_data
        def marked():
            pass

        assert marked.pytestmark[0].args == (offline,)
        if cached:
            retrieve.assert_not_called()
        else:
            assert retrieve.call_count == 2
            assert retrieve.call_args.kwargs["known_hash"] == f"sha256:{testing.SHA256}"
