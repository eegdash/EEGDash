"""A digest is redone when its source moved to another commit (stale paths after a re-curation)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from _helpers import load_digest

from eegdash.testing import data_file

DS = "ds_snapshot_vhdr"


def _git(repo: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "HOME": str(repo),
            "PATH": "/usr/bin:/bin:/usr/local/bin",
        },
    )
    return out.stdout.strip()


@pytest.fixture
def cloned(tmp_path: Path) -> Path:
    src = data_file(f"digest_snapshots/inputs/{DS}")
    if not src.exists() or shutil.which("git") is None:
        pytest.skip("snapshot fixture or git not available")
    inputs = tmp_path / "inputs"
    shutil.copytree(src, inputs / DS)
    repo = inputs / DS
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v1")
    return inputs


def _summary(out: Path) -> dict:
    return json.loads((out / DS / f"{DS}_summary.json").read_text())


def test_summary_records_source_commit(cloned: Path, tmp_path: Path):
    digest = load_digest()
    out = tmp_path / "out"
    summary = digest.digest_dataset(DS, cloned, out)
    assert summary["status"] == "success", summary
    head = _git(cloned / DS, "rev-parse", "HEAD")
    assert _summary(out)["source_commit"] == head


def test_same_commit_is_skipped(cloned: Path, tmp_path: Path):
    digest = load_digest()
    out = tmp_path / "out"
    digest.digest_dataset(DS, cloned, out)
    again = digest.digest_dataset(DS, cloned, out)
    assert again == {
        "status": "skipped",
        "dataset_id": DS,
        "reason": "already digested",
    }


def test_new_commit_is_redigested(cloned: Path, tmp_path: Path):
    digest = load_digest()
    out = tmp_path / "out"
    digest.digest_dataset(DS, cloned, out)
    old = _summary(out)["source_commit"]

    repo = cloned / DS
    (repo / "CHANGES").write_text("1.0.1 renamed runs\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v2")

    again = digest.digest_dataset(DS, cloned, out)
    assert again["status"] == "success", again
    new = _summary(out)["source_commit"]
    assert new != old
    assert new == _git(repo, "rev-parse", "HEAD")


def test_sidecar_only_change_changes_the_fingerprint(cloned: Path, tmp_path: Path):
    """Same recordings, new sidecar: inject must see a different fingerprint."""
    digest = load_digest()
    out = tmp_path / "out"
    digest.digest_dataset(DS, cloned, out)
    fp = lambda: json.loads((out / DS / f"{DS}_dataset.json").read_text())[  # noqa: E731
        "ingestion_fingerprint"
    ]
    before = fp()
    repo = cloned / DS
    (repo / "task-x_eeg.json").write_text('{"RecordingDuration": 1}')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "sidecar")
    digest.digest_dataset(DS, cloned, out)
    assert fp() != before


def test_digest_without_recorded_commit_is_kept(cloned: Path, tmp_path: Path):
    """Digests made before source_commit existed are not redone wholesale."""
    digest = load_digest()
    out = tmp_path / "out"
    digest.digest_dataset(DS, cloned, out)
    summary_path = out / DS / f"{DS}_summary.json"
    legacy = _summary(out)
    legacy.pop("source_commit")
    summary_path.write_text(json.dumps(legacy))

    repo = cloned / DS
    (repo / "CHANGES").write_text("x\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v2")

    again = digest.digest_dataset(DS, cloned, out)
    assert again["status"] == "skipped"
    assert "source_commit" not in _summary(out)


PINNED = "on000001"


def _new_commit(repo: Path) -> None:
    (repo / "CHANGES").write_text("1.0.1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "v2")


def _tree(folder: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_old_digest_survives_a_failed_redigest(
    cloned: Path, tmp_path: Path, monkeypatch
):
    """A digest killed or failing half-way must not delete the published one."""
    digest = load_digest()
    out = tmp_path / "out"
    digest.digest_dataset(DS, cloned, out)
    before = _tree(out / DS)
    _new_commit(cloned / DS)

    monkeypatch.setattr(
        digest,
        "_run_enumerator_with_manifest_fallback",
        Mock(side_effect=SystemExit("terminated")),
    )
    with pytest.raises(SystemExit):
        digest.digest_dataset(DS, cloned, out)
    assert _tree(out / DS) == before


@pytest.fixture
def pinned(cloned: Path, tmp_path: Path):
    """A NEMAR digest whose first record was pinned by hand, then a new source commit."""
    digest = load_digest()
    shutil.move(cloned / DS, cloned / PINNED)
    out = tmp_path / "out"
    summary = digest.digest_dataset(PINNED, cloned, out)
    assert summary["status"] == "success", summary
    path = out / PINNED / f"{PINNED}_records.json"
    data = json.loads(path.read_text())
    record = data["records"][0]
    record["storage"] = {
        **record["storage"],
        "backend": "s3",
        "base": "s3://openneuro.org/ds000001",
        "version_id": "approved",
    }
    record["ntimes"] = 12345
    path.write_text(json.dumps(data))
    _new_commit(cloned / PINNED)
    return digest, cloned, out, path, record


def test_redigest_keeps_an_approved_pin(pinned):
    """on004346 lost its pin on 2026-12-28 and inject then refused every dataset."""
    digest, inputs, out, path, old = pinned
    assert digest.digest_dataset(PINNED, inputs, out)["status"] == "success"
    data = json.loads(path.read_text())
    new = next(r for r in data["records"] if r["bids_relpath"] == old["bids_relpath"])
    assert new["storage"] == old["storage"]
    assert new["ntimes"] == 12345
    # Inject prunes records with an old timestamp.
    assert new["digested_at"] == data["digested_at"] != old["digested_at"]


def test_redigest_does_not_keep_an_unapproved_storage(pinned):
    digest, inputs, out, path, _ = pinned
    data = json.loads(path.read_text())
    data["records"][0]["storage"]["base"] = "s3://openneuro.org/ds999999"
    path.write_text(json.dumps(data))
    assert digest.digest_dataset(PINNED, inputs, out)["status"] == "success"
    storage = json.loads(path.read_text())["records"][0]["storage"]
    assert "version_id" not in storage


def test_lost_pinned_recording_keeps_the_old_digest(pinned):
    digest, inputs, out, path, _ = pinned
    data = json.loads(path.read_text())
    data["records"][0]["bids_relpath"] = "sub-99/eeg/sub-99_task-gone_eeg.vhdr"
    path.write_text(json.dumps(data))
    before = _tree(out / PINNED)
    summary = digest.digest_dataset(PINNED, inputs, out)
    assert summary["status"] == "error"
    assert "sub-99" in summary["error"]
    assert _tree(out / PINNED) == before
