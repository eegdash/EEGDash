"""Unit tests for Sphinx live dataset counter substitution."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_counter_values_module():
    path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "source"
        / "_extensions"
        / "counter_values.py"
    )
    spec = importlib.util.spec_from_file_location("counter_values", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_counter_values_injected_on_index_and_dataset_summary():
    mod = _load_counter_values_module()

    for docname in ("index", "dataset_summary"):
        src = [
            "Title |datasets_plus| total |datasets_total| subjects |subjects_plus| modalities |modalities_total|"
        ]
        mod._inject_counter_values(None, docname, src)
        assert "|datasets_plus|" not in src[0]
        assert "|datasets_total|" not in src[0]
        assert "|subjects_plus|" not in src[0]
        assert "|modalities_total|" not in src[0]
        assert "+" in src[0]

    # Non-target pages are left untouched
    other = ["Keep |datasets_total| literal"]
    mod._inject_counter_values(None, "corpus/index", other)
    assert other[0] == "Keep |datasets_total| literal"
