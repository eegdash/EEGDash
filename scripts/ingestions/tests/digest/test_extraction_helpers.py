"""Unit tests for the decomposition helpers in 3_digest.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from _helpers import load_digest


def test_readme_returns_none_when_absent(tmp_path: Path):
    digest = load_digest()
    assert digest._read_bids_readme(tmp_path) is None


def test_readme_finds_uppercase_readme_file(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "README").write_text("First line\n\nThird line\n")
    text = digest._read_bids_readme(tmp_path)
    assert text == "First line\nThird line"  # blank lines stripped


def test_readme_finds_readme_md_if_no_README(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "README.md").write_text("# Title\n\nBody")
    assert digest._read_bids_readme(tmp_path) == "# Title\nBody"


def test_readme_prefers_no_extension_over_md(tmp_path: Path):
    """``README`` is tried before ``README.md``; different extensions used to avoid APFS case-folding."""
    digest = load_digest()
    (tmp_path / "README").write_text("primary")
    (tmp_path / "README.md").write_text("fallback — should not be read")
    assert digest._read_bids_readme(tmp_path) == "primary"


def test_readme_tolerates_non_utf8(tmp_path: Path):
    """README with invalid UTF-8 yields None (function tries next candidate)."""
    digest = load_digest()
    (tmp_path / "README").write_bytes(b"\xff\xfe\xfd")  # invalid UTF-8
    assert digest._read_bids_readme(tmp_path) is None


def test_demographics_returns_zeros_when_no_participants_tsv(tmp_path: Path):
    digest = load_digest()
    count, ages, sex, hand = digest._read_participants_demographics(tmp_path)
    assert count == 0
    assert ages == []
    assert sex == {}
    assert hand == {}


def test_demographics_basic_row_count(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tage\nsub-01\t30\nsub-02\t25\nsub-03\t40\n"
    )
    count, ages, _, _ = digest._read_participants_demographics(tmp_path)
    assert count == 3
    assert sorted(ages) == [25, 30, 40]


def test_demographics_ignores_invalid_ages(tmp_path: Path):
    """Ages outside (0, 120) and non-numeric values are skipped."""
    digest = load_digest()
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tage\nsub-01\tn/a\nsub-02\t-1\nsub-03\t150\nsub-04\t30\n"
    )
    _, ages, _, _ = digest._read_participants_demographics(tmp_path)
    assert ages == [30]


def test_demographics_handles_age_column_variants(tmp_path: Path):
    """Age column header is matched case-insensitively."""
    digest = load_digest()
    (tmp_path / "participants.tsv").write_text("participant_id\tAge\nsub-01\t42\n")
    _, ages, _, _ = digest._read_participants_demographics(tmp_path)
    assert ages == [42]


def test_demographics_sex_distribution(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tsex\n"
        "sub-01\tM\n"
        "sub-02\tfemale\n"
        "sub-03\tf\n"
        "sub-04\tother\n"
        "sub-05\tn/a\n"
    )
    _, _, sex, _ = digest._read_participants_demographics(tmp_path)
    assert sex == {"m": 1, "f": 2, "o": 1}  # n/a is excluded


def test_demographics_handedness_distribution(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "participants.tsv").write_text(
        "participant_id\thandedness\n"
        "sub-01\tR\n"
        "sub-02\tleft\n"
        "sub-03\tA\n"
        "sub-04\tambidextrous\n"
    )
    _, _, _, hand = digest._read_participants_demographics(tmp_path)
    assert hand == {"r": 1, "l": 1, "a": 2}


def test_demographics_malformed_file_returns_zeros(tmp_path: Path):
    """Unreadable participants.tsv → empty demographics, no exception raised."""
    digest = load_digest()
    (tmp_path / "participants.tsv").write_bytes(b"\x00\x01\x02 garbage")
    count, ages, sex, hand = digest._read_participants_demographics(tmp_path)
    assert isinstance(count, int)
    assert isinstance(ages, list)
    assert isinstance(sex, dict)
    assert isinstance(hand, dict)


def test_storage_info_returns_none_for_unknown_source(tmp_path: Path):
    """Unknown sources not in STORAGE_CONFIGS → None."""
    digest = load_digest()
    info = digest._build_global_storage_info(
        "ds-xyz", "totally_unknown_source", tmp_path
    )
    assert info is None


def test_storage_info_finds_dataset_description(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "dataset_description.json").write_text("{}")
    info = digest._build_global_storage_info("ds002893", "openneuro", tmp_path)
    assert info is not None
    assert info["raw_key"] == "dataset_description.json"
    assert info["backend"] == "s3"
    assert "ds002893" in info["base"]


def test_storage_info_collects_dep_keys_for_other_globals(tmp_path: Path):
    """README, participants.tsv etc. appear in dep_keys (sorted, deduped)."""
    digest = load_digest()
    (tmp_path / "dataset_description.json").write_text("{}")
    (tmp_path / "participants.tsv").write_text("participant_id\n")
    (tmp_path / "README").write_text("test")
    info = digest._build_global_storage_info("ds002893", "openneuro", tmp_path)
    assert info is not None
    assert "participants.tsv" in info["dep_keys"]
    assert "README" in info["dep_keys"]
    assert info["dep_keys"] == sorted(set(info["dep_keys"]))  # sorted, deduped


def test_storage_info_excludes_manifest_json_and_dotfiles(tmp_path: Path):
    digest = load_digest()
    (tmp_path / "dataset_description.json").write_text("{}")
    (tmp_path / "manifest.json").write_text("{}")
    (tmp_path / ".hidden_file.json").write_text("{}")
    info = digest._build_global_storage_info("ds002893", "openneuro", tmp_path)
    assert info is not None
    assert "manifest.json" not in info["dep_keys"]
    assert ".hidden_file.json" not in info["dep_keys"]


def test_dep_keys_finds_channels_tsv_alongside_recording(tmp_path: Path):
    """channels.tsv alongside a recording appears in dep_keys."""
    digest = load_digest()
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    record = eeg_dir / "sub-01_task-rest_eeg.edf"
    record.touch()
    (eeg_dir / "sub-01_task-rest_channels.tsv").write_text("name\n")

    dep_keys, is_split, ok = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    assert "sub-01/eeg/sub-01_task-rest_channels.tsv" in dep_keys
    assert is_split is False
    assert ok is True


def test_dep_keys_finds_session_level_sidecar_via_inheritance(tmp_path: Path):
    """Session-level events.json (BIDS inheritance) appears in dep_keys."""
    digest = load_digest()
    sub_dir = tmp_path / "sub-01"
    eeg_dir = sub_dir / "eeg"
    eeg_dir.mkdir(parents=True)
    record = eeg_dir / "sub-01_task-rest_run-01_eeg.edf"
    record.touch()
    # Session-level events.json (no task/run entities)
    (eeg_dir / "sub-01_events.json").write_text("{}")

    dep_keys, _, _ = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    assert "sub-01/eeg/sub-01_events.json" in dep_keys


@pytest.mark.parametrize("datatype", ["eeg", "ieeg", "meg", "emg", "nirs"])
def test_dep_keys_finds_the_datatype_sidecar(tmp_path: Path, datatype: str):
    """Every datatype's required JSON sidecar appears in dep_keys, not just EEG's."""
    digest = load_digest()
    data_dir = tmp_path / "sub-01" / datatype
    data_dir.mkdir(parents=True)
    record = data_dir / f"sub-01_task-rest_{datatype}.edf"
    record.touch()
    (data_dir / f"sub-01_task-rest_{datatype}.json").write_text("{}")

    dep_keys, _, _ = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    assert f"sub-01/{datatype}/sub-01_task-rest_{datatype}.json" in dep_keys


def test_dep_keys_ignores_another_datatype_sidecar(tmp_path: Path):
    """A record depends on its OWN datatype sidecar, never a co-recorded one.

    At an inherited level the base name carries no datatype, so probing a fixed
    list of every datatype suffix made each record of a co-recorded MEG+EEG
    session depend on the other modality's sidecar too.
    """
    digest = load_digest()
    session_dir = tmp_path / "sub-01" / "ses-01"
    data_dir = session_dir / "eeg"
    data_dir.mkdir(parents=True)
    record = data_dir / "sub-01_ses-01_task-rest_eeg.edf"
    record.touch()
    (session_dir / "sub-01_ses-01_eeg.json").write_text("{}")
    (session_dir / "sub-01_ses-01_meg.json").write_text("{}")
    (session_dir / "sub-01_ses-01_ieeg.json").write_text("{}")

    dep_keys, _, _ = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    assert "sub-01/ses-01/sub-01_ses-01_eeg.json" in dep_keys
    assert not [k for k in dep_keys if k.endswith(("_meg.json", "_ieeg.json"))]


def test_dep_keys_find_the_position_sidecars_bids_inheritance_applies(
    tmp_path: Path, monkeypatch
):
    """electrodes.tsv / coordsystem.json named without the recording's task/run.

    nm000362 ``sub-031_acq-10min_space-MNI152NLin2009aSym_*``, on007118
    ``*_task-sleep_acq-A_coordsystem.json`` and on004624's subject-level files
    were never listed, so EEGDash read no positions for 6,389 iEEG records.
    """
    digest = load_digest()
    sub = tmp_path / "sub-01"
    ieeg = sub / "ses-01" / "ieeg"
    ieeg.mkdir(parents=True)
    record = ieeg / "sub-01_ses-01_task-sleep_acq-A_run-01_ieeg.edf"
    record.touch()
    for name in (
        "ses-01/ieeg/sub-01_ses-01_acq-A_space-MNI152NLin2009aSym_electrodes.tsv",
        "ses-01/ieeg/sub-01_ses-01_acq-A_space-Talairach_electrodes.tsv",
        "ses-01/ieeg/sub-01_ses-01_acq-B_space-Talairach_electrodes.tsv",
        "ses-01/ieeg/sub-01_ses-01_task-sleep_acq-A_coordsystem.json",
        "sub-01_coordsystem.json",
    ):
        (sub / name).write_text("x")

    # Walking the subject for every record took on004624 past its 30 min limit.
    monkeypatch.delattr(Path, "rglob")
    dep_keys, _, _ = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    positions = [k for k in dep_keys if k.endswith(("electrodes.tsv", "system.json"))]
    assert positions == [
        "sub-01/ses-01/ieeg/sub-01_ses-01_acq-A_space-MNI152NLin2009aSym_electrodes.tsv",
        "sub-01/ses-01/ieeg/sub-01_ses-01_acq-A_space-Talairach_electrodes.tsv",
        "sub-01/ses-01/ieeg/sub-01_ses-01_task-sleep_acq-A_coordsystem.json",
    ]


@pytest.mark.parametrize("deposit", ["absent", "file", "annex"])
def test_dep_keys_lists_fdt_only_when_the_deposit_holds_it(tmp_path: Path, deposit):
    """A .set may embed its data: on002680 listed 350 .fdt files that answer 404."""
    digest = load_digest()
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    record = eeg_dir / "sub-01_task-rest_eeg.set"
    record.touch()
    fdt = record.with_suffix(".fdt")
    if deposit == "file":
        fdt.touch()
    elif deposit == "annex":  # content not in the clone: a dangling symlink
        fdt.symlink_to(tmp_path / ".git" / "annex" / "absent")
    dep_keys, _, _ = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    expected = [] if deposit == "absent" else ["sub-01/eeg/sub-01_task-rest_eeg.fdt"]
    assert [k for k in dep_keys if k.endswith(".fdt")] == expected


def _brainvision_companions(tmp_path: Path, header: str | None, present: list[str]):
    digest = load_digest()
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    record = eeg_dir / "sub-01_task-rest_eeg.vhdr"
    if header is None:  # an annexed header whose content is not in the clone
        record.symlink_to(tmp_path / ".git" / "annex" / "absent")
    else:
        record.write_text(f"[Common Infos]\n{header}")
    for name in present:
        (eeg_dir / name).symlink_to(tmp_path / ".git" / "annex" / name)
    dep_keys, _, _ = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    return [k for k in dep_keys if k.endswith((".eeg", ".vmrk", ".dat"))]


def test_dep_keys_brainvision_lists_the_files_its_header_names(tmp_path: Path):
    """DataFile=/MarkerFile= name the companions, not a fixed list (#427).

    ``.vhdr: [.eeg, .vmrk, .dat]`` put ``<stem>.dat`` in every BrainVision
    record's dep_keys (ds006576 67/67, ds007454 42/42), a file no deposit holds.
    """
    header = "DataFile=rest.dat\nMarkerFile=sub-01_task-rest_eeg.vmrk\n"
    present = ["rest.dat", "sub-01_task-rest_eeg.vmrk"]
    assert _brainvision_companions(tmp_path, header, present) == [
        "sub-01/eeg/rest.dat",
        "sub-01/eeg/sub-01_task-rest_eeg.vmrk",
    ]


def test_dep_keys_brainvision_never_lists_a_file_absent_from_the_deposit(
    tmp_path: Path,
):
    """ds006576 sub-170: the .eeg the header names is not in the deposit."""
    header = "DataFile=sub-01_task-rest_eeg.eeg\nMarkerFile=sub-01_task-rest_eeg.vmrk\n"
    present = ["sub-01_task-rest_eeg.vmrk"]
    assert _brainvision_companions(tmp_path, header, present) == [
        "sub-01/eeg/sub-01_task-rest_eeg.vmrk"
    ]


def test_dep_keys_brainvision_unreadable_header_gives_eeg_and_vmrk(tmp_path: Path):
    """Header content not in the clone, or a stale name: the BIDS .eeg and .vmrk."""
    present = ["sub-01_task-rest_eeg.eeg", "sub-01_task-rest_eeg.vmrk"]
    expected = [
        "sub-01/eeg/sub-01_task-rest_eeg.eeg",
        "sub-01/eeg/sub-01_task-rest_eeg.vmrk",
    ]
    assert _brainvision_companions(tmp_path, None, present) == expected
    stale = "DataFile=old.eeg\nMarkerFile=MD5E-s4--0123456789abcdef.vmrk\n"
    assert _brainvision_companions(tmp_path / "b", stale, present) == expected


def test_dep_keys_detects_split_fif_continuation(tmp_path: Path):
    """``<stem>-1.fif`` triggers split-FIF detection."""
    digest = load_digest()
    meg_dir = tmp_path / "sub-01" / "meg"
    meg_dir.mkdir(parents=True)
    record = meg_dir / "sub-01_task-rest_meg.fif"
    record.touch()
    (meg_dir / "sub-01_task-rest_meg-1.fif").touch()

    dep_keys, is_split, ok = digest._build_dep_keys(
        record, tmp_path, fif_is_split=False, fif_continuations_ok=True
    )
    assert is_split is True
    assert ok is True
    assert "sub-01/meg/sub-01_task-rest_meg-1.fif" in dep_keys


def test_dep_keys_broken_fif_continuation_flags_integrity(tmp_path: Path):
    """Broken-symlink FIF continuation sets fif_continuations_ok=False."""
    digest = load_digest()
    meg_dir = tmp_path / "sub-01" / "meg"
    meg_dir.mkdir(parents=True)
    record = meg_dir / "sub-01_task-rest_meg.fif"
    record.touch()
    broken_target = tmp_path / ".no_such_target.fif"
    (meg_dir / "sub-01_task-rest_meg-1.fif").symlink_to(broken_target)

    _, is_split, ok = digest._build_dep_keys(
        record, tmp_path, fif_is_split=True, fif_continuations_ok=True
    )
    assert is_split is True
    assert ok is False


def test_storage_base_explicit_in_manifest_kept_when_canonical():
    """storage_base matching the source prefix is returned as-is."""
    digest = load_digest()
    manifest = {"storage_base": "https://zenodo.org/records/12345/extra"}
    result = digest._determine_manifest_storage_base("zenodo", "ds-001", manifest)
    assert result == "https://zenodo.org/records/12345/extra"


def test_storage_base_explicit_rejected_when_wrong_source():
    """storage_base mismatching the source prefix is rebuilt (openneuro base → nemar source)."""
    digest = load_digest()
    manifest = {"storage_base": "s3://openneuro.org/wrong-dataset"}
    result = digest._determine_manifest_storage_base("nemar", "nm000176", manifest)
    assert result == "s3://nemar/nm000176"


@pytest.mark.parametrize(
    ("source", "dataset_id", "manifest", "expected_substrings"),
    [
        pytest.param(
            "figshare",
            "ds-001",
            {"external_links": {"source_url": "https://figshare.com/articles/12345"}},
            ["https://figshare.com/articles/12345"],
            id="figshare_source_url",
        ),
        pytest.param(
            "figshare",
            "ds-001",
            {},
            ["ds-001"],
            id="figshare_fallback_to_default",
        ),
        pytest.param(
            "zenodo",
            "ds-001",
            {"zenodo_id": "999999"},
            ["999999"],
            id="zenodo_uses_zenodo_id",
        ),
        pytest.param(
            "gin",
            "ds-001",
            {"organization": "MyLab"},
            ["MyLab", "ds-001"],
            id="gin_includes_organization",
        ),
        pytest.param(
            "totally_unknown",
            "ds-001",
            {},
            ["ds-001"],
            id="unknown_source_default",
        ),
    ],
)
def test_storage_base_source_variants(
    source, dataset_id, manifest, expected_substrings
):
    """_determine_manifest_storage_base builds the correct base URL per source."""
    digest = load_digest()
    result = digest._determine_manifest_storage_base(source, dataset_id, manifest)
    for substring in expected_substrings:
        assert substring in result


def test_entities_collects_neuro_subjects_only():
    """Non-neuro files (e.g. anat) are excluded from subjects/tasks counts."""
    digest = load_digest()
    files = [
        {"path": "sub-01/eeg/sub-01_task-rest_eeg.edf"},
        {"path": "sub-02/eeg/sub-02_task-motor_eeg.edf"},
        # Non-neuro file (anat) should NOT contribute to subjects/tasks
        {"path": "sub-99/anat/sub-99_T1w.nii.gz"},
    ]
    subjects, _sessions, tasks, modalities = digest._collect_bids_entities_from_paths(
        files, []
    )
    assert subjects == {"01", "02"}
    assert tasks == {"rest", "motor"}
    assert "eeg" in modalities


def test_entities_walks_zip_contents():
    """_zip_contents entries inside a ZIP file contribute to subjects/tasks."""
    digest = load_digest()
    files = [
        {
            "path": "data.zip",
            "_zip_contents": [
                {"path": "sub-01/eeg/sub-01_task-rest_eeg.edf"},
                {"path": "sub-02/eeg/sub-02_task-motor_eeg.edf"},
            ],
        },
    ]
    subjects, _, tasks, _ = digest._collect_bids_entities_from_paths(files, [])
    assert subjects == {"01", "02"}
    assert tasks == {"rest", "motor"}


def test_entities_accepts_plain_string_paths():
    """Files can be plain strings (early manifest schema)."""
    digest = load_digest()
    files = ["sub-01/eeg/sub-01_task-rest_eeg.edf"]
    subjects, _, tasks, _ = digest._collect_bids_entities_from_paths(files, [])
    assert subjects == {"01"}
    assert tasks == {"rest"}


def test_entities_standalone_zip_contents_array():
    """Top-level zip_contents array contributes to subjects/tasks."""
    digest = load_digest()
    files = []
    zip_contents = [{"path": "sub-01/eeg/sub-01_task-rest_eeg.edf"}]
    subjects, _, tasks, _ = digest._collect_bids_entities_from_paths(
        files, zip_contents
    )
    assert subjects == {"01"}
    assert tasks == {"rest"}


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        pytest.param("dataset_bids_v1.zip", True, id="dataset_bids"),
        pytest.param("data_bids.zip", True, id="data_bids"),
        pytest.param("recording_eeg.zip", True, id="recording_eeg"),
        pytest.param("study_meg.zip", True, id="study_meg"),
        pytest.param("clinical_ieeg.zip", True, id="clinical_ieeg"),
        pytest.param("rawdata_v2.zip", True, id="rawdata"),
        pytest.param("data.zip", True, id="data"),
        pytest.param("dataset_v1.zip", True, id="dataset_v1"),
        pytest.param("analysis_results.zip", False, id="analysis_results"),
        pytest.param("supplementary_figures.zip", False, id="supplementary_figures"),
        pytest.param("readme.zip", False, id="readme"),
        pytest.param("DATA_BIDS.ZIP", True, id="case_insensitive_upper"),
        pytest.param("Recording_EEG.zip", True, id="case_insensitive_mixed"),
    ],
)
def test_is_bids_data_zip(filename, expected):
    """_is_bids_data_zip matches BIDS data zip patterns case-insensitively."""
    digest = load_digest()
    assert digest._is_bids_data_zip(filename) == expected


def test_regular_record_skips_non_neuro_files():
    digest = load_digest()
    record, errors = digest._build_regular_manifest_record(
        {"path": "README.md", "size": 100},
        dataset_id="ds-001",
        storage_base="https://example.org/ds-001",
        source="zenodo",
        digested_at="2026-05-22T12:00:00Z",
    )
    assert record is None
    assert errors == []


def test_regular_record_builds_for_eeg_file():
    digest = load_digest()
    record, errors = digest._build_regular_manifest_record(
        {
            "path": "sub-01/eeg/sub-01_task-rest_eeg.edf",
            "size": 1024,
            "download_url": "https://example.org/file.edf",
        },
        dataset_id="ds-001",
        storage_base="https://example.org/ds-001",
        source="zenodo",
        digested_at="2026-05-22T12:00:00Z",
    )
    assert record is not None
    assert errors == []
    assert record["bids_relpath"] == "sub-01/eeg/sub-01_task-rest_eeg.edf"
    assert record["download_url"] == "https://example.org/file.edf"
    assert record["file_size"] == 1024


def test_regular_record_accepts_plain_string_file_entry():
    """Plain-string file entries (old manifest shape) are accepted."""
    digest = load_digest()
    record, _ = digest._build_regular_manifest_record(
        "sub-01/eeg/sub-01_task-rest_eeg.edf",
        dataset_id="ds-001",
        storage_base="https://example.org/ds-001",
        source="zenodo",
        digested_at="2026-05-22T12:00:00Z",
    )
    assert record is not None
    assert record["bids_relpath"] == "sub-01/eeg/sub-01_task-rest_eeg.edf"


def test_ctf_records_dedup_to_ds_directories():
    """Multiple files inside one .ds dir → one Record per dir."""
    digest = load_digest()
    files = [
        {"path": "sub-01/meg/sub-01_task-rest_meg.ds/raw.meg4"},
        {"path": "sub-01/meg/sub-01_task-rest_meg.ds/res4"},
        {"path": "sub-01/meg/sub-01_task-rest_meg.ds/hc"},
        {"path": "sub-02/meg/sub-02_task-rest_meg.ds/raw.meg4"},
    ]
    records, errors = digest._build_ctf_ds_records(
        files,
        dataset_id="ds-meg",
        storage_base="https://example.org/ds-meg",
        source="nemar",
        digested_at="2026-05-22T12:00:00Z",
    )
    assert errors == []
    assert len(records) == 2
    relpaths = {r["bids_relpath"] for r in records}
    assert relpaths == {
        "sub-01/meg/sub-01_task-rest_meg.ds",
        "sub-02/meg/sub-02_task-rest_meg.ds",
    }


def test_ctf_records_no_ds_dirs_returns_empty():
    digest = load_digest()
    files = [
        {"path": "sub-01/eeg/sub-01_task-rest_eeg.edf"},
    ]
    records, errors = digest._build_ctf_ds_records(
        files,
        dataset_id="ds-eeg",
        storage_base="https://example.org/ds-eeg",
        source="nemar",
        digested_at="2026-05-22T12:00:00Z",
    )
    assert records == []
    assert errors == []


def test_zip_extracted_skips_non_neuro_inside_zip():
    digest = load_digest()
    file_info = {
        "name": "data.zip",
        "download_url": "https://example.org/data.zip",
        "_zip_contents": [
            {"path": "sub-01/eeg/sub-01_task-rest_eeg.edf", "size": 1024},
            {"path": "README.md", "size": 100},
        ],
    }
    records, errors = digest._build_zip_extracted_records(
        file_info,
        dataset_id="ds-001",
        storage_base="https://example.org/ds-001",
        digested_at="2026-05-22T12:00:00Z",
    )
    assert len(records) == 1
    assert errors == []
    assert records[0]["container_url"] == "https://example.org/data.zip"
    assert records[0]["container_type"] == "zip"


def test_subject_zip_record_matches_sub_prefix_pattern():
    digest = load_digest()
    rec, errs = digest._build_subject_zip_record(
        {
            "path": "sub-007.zip",
            "download_url": "https://example.org/sub-007.zip",
            "size": 1_000_000,
        },
        dataset_id="ds-001",
        storage_base="https://example.org/ds-001",
        primary_mod="eeg",
        recording_modality_val=["eeg"],
        digested_at="2026-05-22T12:00:00Z",
    )
    assert rec is not None
    assert errs == []
    assert rec["zip_contains_bids"] is True
    assert rec["container_url"] == "https://example.org/sub-007.zip"


def test_subject_zip_record_rejects_unrelated_zip():
    digest = load_digest()
    rec, errs = digest._build_subject_zip_record(
        {"path": "analysis.zip"},
        dataset_id="ds-001",
        storage_base="https://example.org/ds-001",
        primary_mod="eeg",
        recording_modality_val=["eeg"],
        digested_at="2026-05-22T12:00:00Z",
    )
    assert rec is None
    assert errs == []


@pytest.mark.parametrize(
    ("name", "companions", "header", "expected"),
    [
        ("x.vhdr", ["x.dat"], "", {"errors": [], "warnings": []}),
        (
            "x.vhdr",
            [],
            "DataFile=orig.eeg\n",
            {
                "errors": [
                    "Missing data file: need one of ['.eeg', '.dat']",
                    "VHDR references missing data file: orig.eeg",
                ],
                "warnings": [],
            },
        ),
        (
            "x.set",
            [],
            "",
            {
                "errors": [],
                "warnings": ["Optional companion files not found: ['.fdt']"],
            },
        ),
        ("x.set", ["x.fdt"], "", {"errors": [], "warnings": []}),
    ],
)
def test_validate_companion_files(tmp_path: Path, name, companions, header, expected):
    """The messages land in a record's ``_data_integrity_issues`` and the log."""
    digest = load_digest()
    (tmp_path / name).write_text(header)
    for companion in companions:
        (tmp_path / companion).write_text("")
    assert digest.validate_companion_files(tmp_path / name) == expected
