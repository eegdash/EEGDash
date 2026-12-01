"""The corpus's read-only BIDS verification and file lists."""

import hashlib

import mne
import numpy as np
import pytest
from mne_bids import BIDSPath, write_raw_bids

import eegdash.corpus as corpus_mod
from eegdash.corpus import EEGDashCorpus

NAMES = ["Fp1", "Fp2", "C3", "C4", "Cz", "Fz"]


def _recording(root, subject, *, names=NAMES, seconds=30.0, sfreq=250, run=1):
    """One EEGLAB recording: the named EEG channels and an EOG channel."""
    rng = np.random.default_rng(int(subject) * 10 + run)
    data = rng.standard_normal((len(names) + 1, int(seconds * sfreq))) * 2e-5
    info = mne.create_info([*names, "EOG1"], sfreq, ["eeg"] * len(names) + ["eog"])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    raw.info["line_freq"] = 50
    path = BIDSPath(root=root, subject=subject, task="rest", run=run, datatype="eeg")
    write_raw_bids(
        raw, path, format="EEGLAB", allow_preload=True, overwrite=True, verbose="ERROR"
    )


def _tree(root):
    """Three subjects: two runs; four of the six channels; one of 8 s."""
    _recording(root, "01", seconds=30)  # 6000 timesteps at 200 Hz: 2 samples
    _recording(root, "01", seconds=45, run=2)  # 9000: 4 samples
    _recording(root, "02", names=NAMES[:4], seconds=30, sfreq=500)
    _recording(root, "03", seconds=8)  # 10 s or less
    return root


@pytest.fixture
def cache(tmp_path):
    _tree(tmp_path / "cache" / "demo-1.0")
    return tmp_path / "cache"


def test_a_local_dataset_is_read_in_place_and_never_downloaded(cache):
    corpus = EEGDashCorpus(["demo-1.0", "other-2.0"], cache_dir=cache)
    for report in (corpus.plan(), corpus.download(), corpus.verify(), corpus.status()):
        demo, other = report.datasets
        assert demo.ok and demo.state == "local" and demo.row()["present"] == 4
        assert demo.subjects == 3
        assert not other.ok and "obtain it under its terms" in other.problems[0]
        assert str(cache / "other-2.0") in other.problems[0]
    assert not (cache / "demo-1.0" / ".eegdash").exists()  # the tree is not written to
    assert len(list(EEGDashCorpus(["demo-1.0"], cache_dir=cache).records())) == 4


@pytest.mark.parametrize("packaged", [True, False], ids=["packaged", "beside-cache"])
def test_a_local_copy_is_checked_against_its_file_list(
    cache, tmp_path, monkeypatch, packaged
):
    root = cache / "demo-1.0"
    corpora = tmp_path / "corpora"
    monkeypatch.setattr(corpus_mod, "_CORPORA", corpora)
    listing = (
        corpora / "files" / "demo-1.0.csv" if packaged else cache / "demo-1.0.files.csv"
    )
    n_files = corpus_mod.write_file_list(root, listing)
    corpus = EEGDashCorpus(["demo-1.0"], cache_dir=cache)
    report = corpus.verify(level="hash")
    assert report.ok and report.datasets[0].row()["present"] == n_files > 4
    victim = root / "sub-02" / "eeg" / "sub-02_task-rest_run-1_channels.tsv"
    victim.write_bytes(victim.read_bytes()[::-1])  # the same size, other bytes
    assert corpus.verify(level="size").ok
    report = corpus.verify(level="hash")
    assert not report.ok and report.datasets[0].row()["corrupt"] == 1
    victim.unlink()
    assert corpus.status().datasets[0].row()["missing"] == 1
    listing.write_text("path,size,sha256\n../x.edf,1,00\n")
    assert "outside the dataset folder" in corpus.status().problems[0]
    listing.unlink()
    assert corpus.verify(level="hash").datasets[0].row()["present"] == 4


def test_a_file_list_is_written_from_a_tree_behind_a_link(tmp_path):
    held = tmp_path / "held" / "v1"
    (held / "sub-01" / "eeg").mkdir(parents=True)
    (held / "sub-01" / "eeg" / "b.txt").write_bytes(b"bb")
    (held / "a.txt").write_bytes(b"a")
    (held / "sub-01" / "z.txt").write_bytes(b"zzz")
    (held / ".git").mkdir()
    (held / ".git" / "HEAD").write_bytes(b"hidden folder")
    (held / "sub-01" / ".DS_Store").write_bytes(b"hidden file")
    (tmp_path / "cache").mkdir()
    root = tmp_path / "cache" / "demo-1.0"
    root.symlink_to(held, target_is_directory=True)
    out = tmp_path / "lists" / "demo-1.0.csv"
    assert corpus_mod.write_file_list(root, out, n_jobs=2) == 3
    lines = out.read_text().splitlines()
    assert lines[0] == "path,size,sha256"
    rows = [line.split(",") for line in lines[1:]]
    assert [r[0] for r in rows] == ["a.txt", "sub-01/eeg/b.txt", "sub-01/z.txt"]
    assert [int(r[1]) for r in rows] == [1, 2, 3]
    assert [r[2] for r in rows] == [
        hashlib.sha256(b).hexdigest() for b in (b"a", b"bb", b"zzz")
    ]
    with pytest.raises(ValueError, match="inside"):
        corpus_mod.write_file_list(root, root / "list.csv")
    assert not (held / "list.csv").exists()


def test_a_file_list_follows_linked_files_and_leaves_out_broken_links(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "rec.edf").write_bytes(b"edf data")
    root = tmp_path / "cache" / "demo-1.0"
    (root / "sub-01" / "eeg").mkdir(parents=True)
    (root / "sub-01" / "eeg" / "sub-01_eeg.edf").symlink_to(raw / "rec.edf")
    (root / "sub-01" / "eeg" / "sub-01_channels.tsv").write_bytes(b"name")
    (root / "sub-01" / "eeg" / "gone.edf").symlink_to(raw / "missing.edf")
    out = tmp_path / "demo-1.0.csv"
    assert corpus_mod.write_file_list(root, out, n_jobs=4) == 2
    rows = [line.split(",") for line in out.read_text().splitlines()[1:]]
    assert rows == [
        ["sub-01/eeg/sub-01_channels.tsv", "4", hashlib.sha256(b"name").hexdigest()],
        ["sub-01/eeg/sub-01_eeg.edf", "8", hashlib.sha256(b"edf data").hexdigest()],
    ]


def test_a_file_list_walks_nested_folders_and_does_not_enter_a_linked_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.edf").write_bytes(b"x")
    root = tmp_path / "cache" / "demo-1.0"
    (root / "sub-01" / "ses-01" / "eeg").mkdir(parents=True)
    (root / "sub-01" / "ses-01" / "eeg" / "a.edf").write_bytes(b"aa")
    (root / "sub-02").mkdir()
    (root / "sub-02" / "b.edf").write_bytes(b"b")
    (root / "sub-02" / "linked").symlink_to(outside, target_is_directory=True)
    (root / "top.json").write_bytes(b"{}")
    out = tmp_path / "demo-1.0.csv"
    assert corpus_mod.write_file_list(root, out, n_jobs=3) == 3
    paths = [line.split(",")[0] for line in out.read_text().splitlines()[1:]]
    assert paths == ["sub-01/ses-01/eeg/a.edf", "sub-02/b.edf", "top.json"]


def test_cli_writes_the_file_list_of_one_local_dataset(cache, tmp_path, capsys):
    out = tmp_path / "demo.csv"
    args = ["--cache-dir", str(cache), "--out", str(out), "--n-jobs", "2"]
    assert corpus_mod.main(["files", "demo-1.0", *args]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("files: ") and f"-> {out}" in printed
    n = len(out.read_text().splitlines()) - 1
    assert f"files: {n} files, " in printed
    for wrong in ("ds000001", "demo-1.0,other-2.0", "eegdash-corpus-v0"):
        with pytest.raises(SystemExit) as exc:
            corpus_mod.main(["files", wrong, *args])
        assert exc.value.code == 2
    with pytest.raises(SystemExit):
        corpus_mod.main(["files", "demo-1.0", "--cache-dir", str(cache)])  # no --out
