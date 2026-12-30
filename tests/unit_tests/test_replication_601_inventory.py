"""Offline unit tests for the Issue #601 Replication 2026 inventory & parsers."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from scripts.replication_2026.audit_601_inventory import (
    BRAINDECODE_CLASSIFICATIONS,
    CONFERENCE_EXPECTED_COUNTS,
    classify_braindecode_evidence,
    classify_license_text,
    detect_dataset_references,
    detect_spdx_license,
    extract_ast_imports,
    parse_brainpro_block_selection,
    parse_eegx_manifest,
    render_markdown_report,
    scan_dependency_declarations,
    scan_repository_imports,
    validate_inventory_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_JSON_PATH = REPO_ROOT / "docs/replication_2026/issue_601_inventory.json"
INVENTORY_MD_PATH = REPO_ROOT / "docs/replication_2026/issue_601_inventory.md"


@pytest.fixture(scope="module")
def inventory_data() -> dict:
    """Load the committed verified Issue #601 JSON inventory offline."""
    assert INVENTORY_JSON_PATH.exists(), f"Missing {INVENTORY_JSON_PATH}"
    return json.loads(INVENTORY_JSON_PATH.read_text(encoding="utf-8"))


def test_committed_inventory_schema_and_counts(inventory_data: dict):
    """Validate schema invariants, conference counts, and repository metadata."""
    errors = validate_inventory_schema(inventory_data)
    assert errors == [], f"Schema validation failed: {errors}"

    candidates = inventory_data["candidates"]
    assert len(candidates) == 60

    for conf, expected_n in CONFERENCE_EXPECTED_COUNTS.items():
        actual = [c for c in candidates if c["conference"] == conf]
        assert len(actual) == expected_n

    linked = [c for c in candidates if c["code_url"]]
    assert len(linked) == 27
    assert inventory_data["summary"]["linked_repositories"] == 27
    assert inventory_data["summary"]["reachable_repositories"] == 27

    for entry in linked:
        repo = entry["repository"]
        assert repo["reachable"] is True
        assert repo["default_branch"] in {"main", "master"}
        assert re.fullmatch(r"[0-9a-f]{40}", repo["head_sha"])
        assert repo["license"]["spdx"]
        assert repo["license"]["detail"]
        assert set(repo["libraries"].keys()) == {"eegdash", "moabb", "mne"}


def test_committed_braindecode_classifications(inventory_data: dict):
    """Verify strict Braindecode evidence enum values and key repo findings."""
    candidates = inventory_data["candidates"]
    by_slug = {c["repo_slug"]: c for c in candidates if c["repo_slug"]}

    counts = {cls: 0 for cls in BRAINDECODE_CLASSIFICATIONS}
    for entry in candidates:
        cls = entry["braindecode_evidence"]["classification"]
        assert cls in BRAINDECODE_CLASSIFICATIONS
        assert entry["braindecode_evidence"]["notes"]
        counts[cls] += 1

    assert counts == inventory_data["summary"]["braindecode_classification_counts"]
    assert sum(counts.values()) == 60

    # Execution-path imports
    for slug in (
        "xw1216/EEG-FM-Bench",
        "GlassBrainLab/ROAMM",
        "kkontras/NeuroAtlas",
    ):
        ev = by_slug[slug]["braindecode_evidence"]
        assert ev["classification"] == "execution_path_import"
        assert len(ev["execution_imports"]) >= 1

    # Package declarations without execution imports
    for slug in ("luo-huan-123/BTTA-DG", "ncclab-sustech/MindPilot"):
        ev = by_slug[slug]["braindecode_evidence"]
        assert ev["classification"] == "package_declaration_only"
        assert ev["execution_imports"] == []
        assert len(ev["package_declarations"]) >= 1

    # Separate Braindecode ports (must NOT claim author usage)
    ports = [
        c
        for c in candidates
        if c["braindecode_evidence"]["classification"] == "separate_braindecode_port"
    ]
    assert len(ports) == 7
    for entry in ports:
        ev = entry["braindecode_evidence"]
        assert ev["separate_port_verified"] is True
        assert ev["execution_imports"] == []
        assert ev["package_declarations"] == []

    # SeeEmotion only carries adapted Braindecode docstrings (not import/dep/BCI2a)
    see_emotion = by_slug["xian-sh/SeeEmotion"]
    assert see_emotion["braindecode_evidence"]["classification"] == "none"
    assert see_emotion["repository"]["datasets"]["bci_iv_2a"] is False


def test_committed_headline_targets_and_checks(inventory_data: dict):
    """Verify #596/#597/#598 cross-checks and EEG-X/BrainPro checks in JSON."""
    targets = {t["issue"]: t for t in inventory_data["headline_targets"]}
    assert set(targets.keys()) == {596, 597, 598}
    assert targets[596]["repo_slug"] == "LiuyinYang1101/STEEGFormer"
    assert targets[597]["repo_slug"] == "xw1216/EEG-FM-Bench"
    assert targets[598]["repo_slug"] == "kkontras/NeuroAtlas"
    for target in targets.values():
        assert re.fullmatch(r"[0-9a-f]{40}", target["pinned_commit"])
        assert re.fullmatch(r"[0-9a-f]{40}", target["verified_head_sha"])
        assert target["license_spdx"] in {"MIT", "Apache-2.0"}
        assert target["dataset_version"]["eegdash_target"] == "nm000139"

    eegx_bci = inventory_data["verification_checks"]["eegx_split_manifest"][
        "bciciv_2a_check"
    ]
    assert eegx_bci["total_trials"] == 5184
    assert eegx_bci["matches_nm000139_total"] is True
    assert eegx_bci["subject_04_retains_full_576"] is True

    bp = inventory_data["verification_checks"]["brainpro_block_selection"]
    assert bp["block_loop_line"] == 67
    assert bp["hardcoded_start_index"] == 3
    assert bp["a04t_impact"]["dropped_mi_blocks"] == [1, 2]
    assert bp["a04t_impact"]["dropped_trials"] == 96
    assert bp["a04t_impact"]["train_split_actual_trials"] == 2784
    assert bp["comparison"]["moabb_control"]["dynamic_labeled_run_guard"] is True


def test_committed_markdown_matches_renderer(inventory_data: dict):
    """Ensure the committed Markdown report is deterministically generated."""
    assert INVENTORY_MD_PATH.exists(), f"Missing {INVENTORY_MD_PATH}"
    rendered = render_markdown_report(inventory_data)
    on_disk = INVENTORY_MD_PATH.read_text(encoding="utf-8")
    assert on_disk == rendered
    assert "#571" in on_disk
    assert "No model result is marked reproduced by this inventory." in on_disk


@pytest.mark.parametrize(
    ("imports", "decls", "label", "url", "expected"),
    [
        (
            [{"path": "train.py", "kind": "py", "symbols": ["braindecode.models"]}],
            ["requirements.txt:1: braindecode==1.4.0"],
            "Dependency",
            "https://example.org/req",
            "execution_path_import",
        ),
        (
            [{"path": "trainer.py", "kind": "py", "symbols": ["braindecode.models"]}],
            [],
            "Baseline import",
            "https://example.org/trainer",
            "execution_path_import",
        ),
        (
            [],
            ["environment.yml:10: - braindecode==0.8.1"],
            None,
            None,
            "package_declaration_only",
        ),
        (
            [],
            [],
            "Port",
            "https://github.com/braindecode/braindecode/blob/abc/braindecode/models/x.py",
            "separate_braindecode_port",
        ),
        ([], [], None, None, "none"),
    ],
)
def test_classify_braindecode_evidence(
    imports: list, decls: list, label: str | None, url: str | None, expected: str
):
    """Parameterized check for all four Braindecode evidence categories."""
    result = classify_braindecode_evidence(
        execution_imports=imports,
        package_declarations=decls,
        issue_601_label=label,
        issue_601_url=url,
        port_verified=True if label == "Port" else None,
    )
    assert result["classification"] == expected
    assert result["notes"]


@pytest.mark.parametrize(
    ("text", "expected_spdx"),
    [
        ("MIT License\n\nCopyright (c) 2026 Author", "MIT"),
        ("Apache License\nVersion 2.0, January 2004", "Apache-2.0"),
        ("Attribution-NonCommercial 4.0 International", "CC-BY-NC-4.0"),
        (
            "MIT + NO CLAUDE License (MITNC-1.0)\nSPDX-License-Identifier: LicenseRef-MITNC-1.0",
            "custom",
        ),
        ("CBCR License 1.0\nCopyright 2026 CBCR", "custom"),
        ("Released for research and academic purposes only.", "custom"),
    ],
)
def test_classify_license_text(text: str, expected_spdx: str):
    """Verify SPDX and custom license classification."""
    info = classify_license_text(text, "LICENSE")
    assert info["spdx"] == expected_spdx


def test_offline_repo_scanners_ignore_comments_and_docstrings(tmp_path: Path):
    """Verify AST import scanner, dependency scanner, license & dataset filters."""
    (tmp_path / "README.md").write_text("# Demo\n## License\nCC-BY-NC-4.0\n")
    (tmp_path / "requirements.txt").write_text(
        "# braindecode==1.0.0\nmne==1.10.0\nmoabb==1.2.0\n"
    )
    (tmp_path / "model.py").write_text(
        '"""Adapted from braindecode; originally evaluated on BCI-IV 2a."""\n'
        "# from braindecode.models import EEGNet\n"
        "import mne\n"
        "DS_ID = 'ds007629'\n"
    )
    nb_payload = {
        "cells": [
            {"cell_type": "markdown", "source": ["import braindecode"]},
            {
                "cell_type": "code",
                "source": ["from braindecode.models import EEGNet\n"],
            },
        ]
    }
    (tmp_path / "analysis.ipynb").write_text(json.dumps(nb_payload))

    lic = detect_spdx_license(tmp_path)
    assert lic["spdx"] == "CC-BY-NC-4.0"

    decls = scan_dependency_declarations(tmp_path)
    assert decls["braindecode"] == []  # commented line ignored
    assert len(decls["mne"]) == 1
    assert len(decls["moabb"]) == 1

    imports = scan_repository_imports(tmp_path)
    assert [i["path"] for i in imports["mne"]] == ["model.py"]
    assert [i["path"] for i in imports["braindecode"]] == ["analysis.ipynb"]

    datasets = detect_dataset_references(tmp_path)
    assert datasets["bci_iv_2a"] is False  # docstring-only mention ignored
    assert datasets["openneuro_ids"] == ["ds007629"]

    # Also verify extract_ast_imports ignores comments directly.
    ast_res = extract_ast_imports("# import eegdash\nimport moabb.datasets\n")
    assert ast_res["eegdash"] == []
    assert ast_res["moabb"] == ["moabb.datasets"]


@pytest.mark.parametrize(
    ("val_count", "expected_match", "expected_s04_ok"),
    [(576, True, True), (480, False, False)],
)
def test_parse_eegx_manifest(
    val_count: int, expected_match: bool, expected_s04_ok: bool
):
    """Verify EEG-X split manifest parser on full and 96-trial-deficit inputs."""
    sample_manifest = {
        "protocol": {
            "name": "eegx-fixed-v1",
            "expected_runs": 49,
            "training_seeds": [241, 242, 243],
        },
        "selection_evidence": {"file": "split-selection-evidence.json", "sha256": "aa"},
        "datasets": {
            "bciciv_2a": {
                "file": "bciciv-2a.h5",
                "bytes": 109733054,
                "sha256": "c612",
                "release_id": "368c",
                "signal_catalog_sha256": "1462",
                "selection": {"rule": "fixed_fallback", "split_seed": 241},
                "banks": {
                    "subject_holdout/241": {
                        "fingerprint": "4148",
                        "counts": {
                            "train": 3456,
                            "validation": val_count,
                            "test": 1152,
                        },
                        "subjects": {
                            "01": "train",
                            "02": "test",
                            "03": "train",
                            "04": "validation",
                            "05": "train",
                            "06": "train",
                            "07": "train",
                            "08": "test",
                            "09": "train",
                        },
                    }
                },
            }
        },
    }
    parsed = parse_eegx_manifest(sample_manifest, commit_sha="435d5c89" * 5)
    bci = parsed["bciciv_2a_check"]
    assert bci["total_trials"] == 3456 + val_count + 1152
    assert bci["matches_nm000139_total"] is expected_match
    assert bci["subject_04_retains_full_576"] is expected_s04_ok


@pytest.mark.parametrize(
    ("start_idx", "expected_dropped_blocks", "expected_dropped_trials"),
    [(3, [1, 2], 96), (1, [], 0)],
)
def test_parse_brainpro_block_selection(
    start_idx: int, expected_dropped_blocks: list[int], expected_dropped_trials: int
):
    """Verify BrainPro AST block-selection parser and MOABB/EEG-FM-Bench diff."""
    brainpro_src = (
        "files_dict = {\n"
        "    'train': ['A01E.mat', 'A01T.mat', 'A02E.mat', 'A02T.mat',\n"
        "              'A03E.mat', 'A03T.mat', 'A04E.mat', 'A04T.mat',\n"
        "              'A05E.mat', 'A05T.mat'],\n"
        "    'val': ['A06E.mat', 'A06T.mat'],\n"
        "    'test': ['A07E.mat', 'A07T.mat', 'A08E.mat', 'A08T.mat',\n"
        "             'A09E.mat', 'A09T.mat'],\n"
        "}\n"
        "num = 7\n"
        f"for j in range({start_idx}, num):\n"
        "    pass\n"
    )
    moabb_src = "if len(run.trial) > 0:\n    pass\nelse:\n    return None, None\n"
    fmbench_src = (
        "file_ext: str = 'set'\n"
        "df.loc[df['subject'].isin(np.array([1, 2, 3, 4, 5])), 'split'] = 'train'\n"
        "raw = mne.io.read_raw_eeglab(file_path)\n"
    )
    parsed = parse_brainpro_block_selection(
        brainpro_src, moabb_source=moabb_src, eegfmbench_source=fmbench_src
    )
    assert parsed["hardcoded_start_index"] == start_idx
    assert parsed["a04t_impact"]["dropped_mi_blocks"] == expected_dropped_blocks
    assert parsed["a04t_impact"]["dropped_trials"] == expected_dropped_trials
    assert (
        parsed["a04t_impact"]["train_split_actual_trials"]
        == 2880 - expected_dropped_trials
    )
    assert parsed["comparison"]["moabb_control"]["dynamic_labeled_run_guard"] is True
    assert (
        parsed["comparison"]["eeg_fm_bench_issue_597"]["reads_preconverted_set_files"]
        is True
    )


def test_validate_inventory_schema_catches_regressions(inventory_data: dict):
    """Ensure schema validation fails when required invariants are broken."""
    broken = copy.deepcopy(inventory_data)
    broken["candidates"][0]["braindecode_evidence"]["classification"] = "invalid_enum"
    broken["candidates"][0]["repository"]["head_sha"] = "not-a-sha"
    broken["verification_checks"]["eegx_split_manifest"]["bciciv_2a_check"][
        "total_trials"
    ] = 5088
    broken["verification_checks"]["brainpro_block_selection"]["a04t_impact"][
        "dropped_trials"
    ] = 0

    errors = validate_inventory_schema(broken)
    assert len(errors) >= 4
    joined = "\n".join(errors)
    assert "invalid braindecode classification" in joined
    assert "invalid head_sha" in joined
    assert "5184" in joined
    assert "96" in joined
