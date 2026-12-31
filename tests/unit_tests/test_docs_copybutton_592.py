"""Regression tests for Issue #592: copy-button regex and Parquet/REST parity."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import textwrap
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_PY = REPO_ROOT / "docs" / "source" / "conf.py"
QUICKSTART_RST = REPO_ROOT / "docs" / "source" / "tutorials" / "quickstart.rst"
VERIFY_SCRIPT = (
    REPO_ROOT / "scripts" / "replication_2026" / "verify_592_quickstart_parquet.py"
)
TUTORIAL_FILES = (
    REPO_ROOT / "examples" / "tutorials" / "00_start_here" / "plot_00_first_search.py",
    REPO_ROOT
    / "examples"
    / "tutorials"
    / "00_start_here"
    / "plot_02_dataset_to_dataloader.py",
    REPO_ROOT
    / "examples"
    / "tutorials"
    / "10_core_workflow"
    / "plot_10_preprocess_and_window.py",
)


def _load_verify_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "verify_592_quickstart_parquet", VERIFY_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFY_MOD = _load_verify_module()


def _read_copybutton_config() -> tuple[str, bool]:
    """Read ``copybutton_prompt_text`` and ``copybutton_prompt_is_regexp`` via AST."""
    tree = ast.parse(CONF_PY.read_text(encoding="utf-8"), filename=str(CONF_PY))
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {
                "copybutton_prompt_text",
                "copybutton_prompt_is_regexp",
            }:
                values[target.id] = ast.literal_eval(node.value)
    assert "copybutton_prompt_text" in values
    assert "copybutton_prompt_is_regexp" in values
    return str(values["copybutton_prompt_text"]), bool(
        values["copybutton_prompt_is_regexp"]
    )


def _apply_copybutton(
    code_block: str,
    prompt_text: str,
    is_regexp: bool = True,
    only_copy_prompt_lines: bool = True,
) -> str:
    """Mirror sphinx-copybutton prompt matching and stripping on a code block."""
    pattern = re.compile(
        f"^({prompt_text})" if is_regexp else f"^({re.escape(prompt_text)})"
    )
    lines = code_block.splitlines()
    has_prompt = any(pattern.match(line) for line in lines)
    if not has_prompt:
        return code_block

    output: list[str] = []
    for line in lines:
        match = pattern.match(line)
        if match:
            output.append(line[match.end() :])
        elif not only_copy_prompt_lines:
            output.append(line)
    return "\n".join(output)


def _extract_rst_code_blocks(rst_path: Path) -> list[tuple[str, str]]:
    """Extract ``(language, dedented_code)`` pairs from ``.. code-block::`` directives."""
    lines = rst_path.read_text(encoding="utf-8").splitlines()
    blocks: list[tuple[str, str]] = []
    idx = 0
    while idx < len(lines):
        match = re.match(r"^\s*\.\.\s+code-block::\s*(\S+)\s*$", lines[idx])
        if not match:
            idx += 1
            continue
        lang = match.group(1)
        idx += 1
        while idx < len(lines) and (
            not lines[idx].strip() or lines[idx].lstrip().startswith(":")
        ):
            idx += 1
        body: list[str] = []
        while idx < len(lines):
            line = lines[idx]
            if line and not line.startswith(" "):
                break
            body.append(line)
            idx += 1
        while body and not body[-1].strip():
            body.pop()
        blocks.append((lang, textwrap.dedent("\n".join(body))))
    return blocks


def _extract_gallery_code_cells(py_path: Path) -> list[str]:
    """Extract executable Python code cells from a Sphinx-Gallery tutorial script."""
    source = py_path.read_text(encoding="utf-8")
    raw_cells = re.split(r"(?m)^# %%\s*$", source)
    code_cells: list[str] = []
    for cell in raw_cells[1:]:
        lines = cell.splitlines()
        # Strip Sphinx-Gallery leading prose comment block (consecutive # lines at top)
        idx = 0
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        while idx < len(lines) and lines[idx].startswith("#"):
            idx += 1
        body = "\n".join(lines[idx:]).strip()
        if body:
            code_cells.append(body)
    return code_cells


def test_copybutton_config_is_valid_regex() -> None:
    prompt_text, is_regexp = _read_copybutton_config()
    assert is_regexp is True
    assert re.compile(f"^({prompt_text})") is not None


@pytest.mark.parametrize(
    "comment_line",
    [
        "# BIDS identifiers are strings, including session and run.",
        "    # indented Python comment",
        "#!/usr/bin/env python3",
        "# %%",
        "# key: value",
        '     : "${MAIN_HOST:?set MAIN_HOST}"',
    ],
)
def test_copybutton_preserves_comments_and_non_prompts(comment_line: str) -> None:
    prompt_text, is_regexp = _read_copybutton_config()
    pattern = re.compile(f"^({prompt_text})")
    assert pattern.match(comment_line) is None
    assert _apply_copybutton(comment_line, prompt_text, is_regexp) == comment_line


@pytest.mark.parametrize(
    ("raw_line", "expected"),
    [
        (">>> from eegdash import EEGDash", "from eegdash import EEGDash"),
        ("...     pass", "    pass"),
        ("$ python -m pip install eegdash", "python -m pip install eegdash"),
        ("In [1]: from eegdash import EEGDash", "from eegdash import EEGDash"),
        ("In [12]: records = EEGDash().find(query)", "records = EEGDash().find(query)"),
        ("   ...:     x = 1", "    x = 1"),
    ],
)
def test_copybutton_strips_interactive_prompts(raw_line: str, expected: str) -> None:
    prompt_text, is_regexp = _read_copybutton_config()
    assert _apply_copybutton(raw_line, prompt_text, is_regexp) == expected


def test_copybutton_multiline_interactive_and_commented_blocks() -> None:
    prompt_text, is_regexp = _read_copybutton_config()

    repl_block = "\n".join(
        [
            ">>> from eegdash import EEGDash",
            ">>> len(EEGDash().find({'dataset': 'nm000118'}))",
            "9",
        ]
    )
    assert _apply_copybutton(repl_block, prompt_text, is_regexp) == (
        "from eegdash import EEGDash\nlen(EEGDash().find({'dataset': 'nm000118'}))"
    )

    commented_python = "\n".join(
        [
            "# Select one recording.",
            "query = dict(dataset='nm000118', subject='1')",
            "if query:",
            "    # Keep string identifiers.",
            "    print(query)",
        ]
    )
    assert _apply_copybutton(commented_python, prompt_text, is_regexp) == (
        commented_python
    )


def test_copybutton_preserves_all_quickstart_code_blocks() -> None:
    prompt_text, is_regexp = _read_copybutton_config()
    blocks = _extract_rst_code_blocks(QUICKSTART_RST)
    assert len(blocks) >= 5
    commented_blocks = [code for _, code in blocks if "#" in code]
    assert commented_blocks, "Expected at least one commented block in quickstart.rst"
    for lang, code in blocks:
        copied = _apply_copybutton(code, prompt_text, is_regexp)
        assert copied == code, f"Copy-button altered {lang} block in quickstart.rst"


@pytest.mark.parametrize("tutorial_path", TUTORIAL_FILES, ids=lambda p: p.name)
def test_copybutton_preserves_tutorial_code_cells(tutorial_path: Path) -> None:
    prompt_text, is_regexp = _read_copybutton_config()
    cells = _extract_gallery_code_cells(tutorial_path)
    assert cells, f"No code cells found in {tutorial_path}"
    assert any("#" in cell for cell in cells), (
        f"Expected inline or standalone comments in {tutorial_path}"
    )
    for idx, cell in enumerate(cells):
        copied = _apply_copybutton(cell, prompt_text, is_regexp)
        assert copied == cell, (
            f"Copy-button altered code cell {idx} in {tutorial_path.name}"
        )


def _sample_parquet_table() -> pa.Table:
    dict_type = pa.dictionary(pa.int16(), pa.string())
    return pa.table(
        {
            "dataset": pa.array(["nm000118", "nm000118", "nm000118"], type=dict_type),
            "subject": pa.array(["1", "2", "4"], type=pa.string()),
            "session": pa.array(["0", "0", "0"], type=pa.string()),
            "run": pa.array(["0", "0", "0"], type=pa.string()),
            "task": pa.array(["ssvep", "ssvep", "ssvep"], type=dict_type),
            "bids_relpath": pa.array(
                [
                    "sub-1/ses-0/eeg/sub-1_ses-0_task-ssvep_run-0_eeg.set",
                    "sub-2/ses-0/eeg/sub-2_ses-0_task-ssvep_run-0_eeg.set",
                    "sub-4/ses-0/eeg/sub-4_ses-0_task-ssvep_run-0_eeg.set",
                ]
            ),
            "bidspath": pa.array(
                [
                    "nm000118/sub-1/ses-0/eeg/sub-1_ses-0_task-ssvep_run-0_eeg.set",
                    "nm000118/sub-2/ses-0/eeg/sub-2_ses-0_task-ssvep_run-0_eeg.set",
                    "nm000118/sub-4/ses-0/eeg/sub-4_ses-0_task-ssvep_run-0_eeg.set",
                ]
            ),
            "data_name": pa.array(
                [
                    "nm000118_sub-1_ses-0_task-ssvep_run-0_eeg.set",
                    "nm000118_sub-2_ses-0_task-ssvep_run-0_eeg.set",
                    "nm000118_sub-4_ses-0_task-ssvep_run-0_eeg.set",
                ]
            ),
            "nchans": pa.array([8, 8, 8], type=pa.int32()),
            "ntimes": pa.array([218519, 218519, 218519], type=pa.int64()),
            "sampling_frequency": pa.array([256.0, 256.0, 256.0], type=pa.float32()),
        }
    )


def test_filter_parquet_table_equality_and_in_operator() -> None:
    table = _sample_parquet_table()

    single = VERIFY_MOD.filter_parquet_table(
        table,
        {
            "dataset": "nm000118",
            "subject": "1",
            "session": "0",
            "run": "0",
            "task": "ssvep",
        },
    )
    assert single["data_name"].to_pylist() == [
        "nm000118_sub-1_ses-0_task-ssvep_run-0_eeg.set"
    ]

    cohort = VERIFY_MOD.filter_parquet_table(
        table,
        {
            "dataset": "nm000118",
            "subject": {"$in": ["1", "2", "3"]},
            "task": "ssvep",
        },
    )
    assert cohort["subject"].to_pylist() == ["1", "2"]


def test_reconcile_parquet_and_rest_parity_and_diffs() -> None:
    pq_rows = _sample_parquet_table().to_pylist()
    # Reordered REST rows with float64 sampling_frequency should still have exact parity.
    rest_rows = [dict(row, sampling_frequency=256.0) for row in reversed(pq_rows)]
    ok = VERIFY_MOD.reconcile_parquet_and_rest(pq_rows, rest_rows)
    assert ok["exact_id_parity"] is True
    assert ok["exact_metadata_parity"] is True
    assert ok["parquet_count"] == 3
    assert ok["rest_count"] == 3

    # Missing recording in REST fails ID parity.
    missing = VERIFY_MOD.reconcile_parquet_and_rest(pq_rows, rest_rows[:-1])
    assert missing["exact_id_parity"] is False
    assert missing["missing_in_rest"] == [
        "nm000118_sub-1_ses-0_task-ssvep_run-0_eeg.set"
    ]

    # Metadata drift keeps ID parity but fails metadata parity.
    drifted = [dict(row) for row in rest_rows]
    drifted[0]["ntimes"] = 999
    drift_report = VERIFY_MOD.reconcile_parquet_and_rest(pq_rows, drifted)
    assert drift_report["exact_id_parity"] is True
    assert drift_report["exact_metadata_parity"] is False
    assert drift_report["metadata_mismatches"][0]["field"] == "ntimes"


def test_extract_recording_ids_rejects_duplicates() -> None:
    row = _sample_parquet_table().to_pylist()[0]
    with pytest.raises(ValueError, match="Duplicate"):
        VERIFY_MOD.extract_recording_ids([row, dict(row)])


def test_verify_sha256_and_pinned_url_resolution() -> None:
    payload = b"eegdash-parquet-test"
    digest = hashlib.sha256(payload).hexdigest()
    assert VERIFY_MOD.verify_sha256(payload, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        VERIFY_MOD.verify_sha256(payload, "0" * 64)

    rel_lock = {
        "snapshot_id": "20261230T002000Z-8895416528",
        "public_base_url": "/static/catalog/eegdash/v1/20261230T002000Z-8895416528",
    }
    assert VERIFY_MOD.resolve_pinned_parquet_url("nm000118", rel_lock) == (
        "https://data.eegdash.org/static/catalog/eegdash/v1/"
        "20261230T002000Z-8895416528/records/nm000118.parquet"
    )
    abs_lock = {
        "snapshot_id": "20261230T002000Z-8895416528",
        "public_base_url": "https://cdn.example.org/catalog/v1/snap",
    }
    assert VERIFY_MOD.resolve_pinned_parquet_url("nm000118", abs_lock) == (
        "https://cdn.example.org/catalog/v1/snap/records/nm000118.parquet"
    )
