import inspect
import json
import logging
import math
from unittest.mock import patch

import pandas as pd
import pytest

from eegdash.dataset.registry import (
    _parse_canonical_names,
    _resolve_author_year,
    register_openneuro_datasets,
)
from eegdash.dataset.snapshot import DatasetSnapshot


class DummyBase:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@pytest.mark.parametrize("query", [None, {"task": "rest"}])
def test_registered_class_keeps_its_dataset(tmp_path, query):
    ns = _register(tmp_path, [{"dataset": "ds_one"}, {"dataset": "ds_two"}])
    for name in ("ds_one", "ds_two"):
        obj = ns[name.upper()](
            cache_dir=tmp_path, query=query, s3_bucket="s3://custom", download=False
        )
        assert obj.kwargs == dict(
            cache_dir=tmp_path,
            query={"dataset": name, **(query or {})},
            s3_bucket="s3://custom",
            download=False,
        )


def test_empty_dataset_id_skipped(tmp_path):
    ns = _register(
        tmp_path,
        [{"dataset": value, "n_subjects": 2} for value in ["", "ds_valid", "  "]],
    )
    assert ns["__all__"] == ["DS_VALID"]
    assert set(ns) == {"DS_VALID", "__all__"}


@pytest.mark.parametrize("export", [False, True])
def test_aliases_exported_once(tmp_path, export):
    csv = tmp_path / "summary.csv"
    ns = {}
    assert register_openneuro_datasets(csv, namespace=ns) == {}
    pd.DataFrame([{"dataset": "ds1", "canonical_name": '["DS1","Alias"]'}]).to_csv(
        csv, index=False
    )
    registered = register_openneuro_datasets(csv, namespace=ns, add_to_all=export)
    assert set(registered) == {"DS1", "Alias"}
    assert ns["DS1"] is ns["Alias"] is registered["DS1"]
    assert ns["DS1"].canonical_name == ["Alias"]
    assert ns.get("__all__", []) == (["DS1", "Alias"] if export else [])


def test_registry_docstring_generation():
    """Test rich docstring generation with various missing fields."""
    from eegdash.dataset.dataset import EEGDashDataset
    from eegdash.dataset.registry import _generate_rich_docstring

    row = pd.Series(
        {
            "dataset": "ds003",
            "n_subjects": None,  # Should be handled
            "n_records": 10,
            "n_tasks": "rest",
            "dataset_doi": "doi:10.1000/1",
            "record_modality": "eeg",  # Recording modality (BIDS data type)
            "modality of exp": "visual",  # Experimental modality
            "type of exp": "task",
            "Type Subject": "patient",
        }
    )

    doc = _generate_rich_docstring("ds003", row, EEGDashDataset)
    # When n_subjects is None, "Subjects:" is skipped (not shown as "Unknown")
    assert "Subjects:" not in doc  # Gracefully handled by omitting
    assert "recordings: 10" in doc  # But n_records is shown
    assert "Modality: ``eeg``" in doc
    assert "https://doi.org/10.1000/1" in doc


def test_registry_registers_all_datasets_no_denylist(tmp_path):
    """Even formerly blocked IDs and the test dataset must bind their own queries."""
    ids = ["ABUDUKADI", "test", "valid", "ds_dyn"]
    data = {
        "success": True,
        "datasets": [{"dataset_id": i, "row": {"dataset": i}} for i in ids],
    }
    namespace = {}
    with (
        patch("urllib.request.urlopen") as urlopen,
        patch("eegdash.dataset.snapshot.get_default_cache_dir", return_value=tmp_path),
    ):
        urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
            data
        ).encode()
        classes = register_openneuro_datasets(
            from_api=True, namespace=namespace, base_class=DummyBase
        )
    assert set(classes) == {i.upper() for i in ids}
    for name in ids:
        obj = namespace[name.upper()](cache_dir=tmp_path)
        assert obj.kwargs["query"] == {"dataset": name}
        assert obj.kwargs["cache_dir"] == tmp_path


@pytest.mark.parametrize(
    "source,expected", [("live", "DS_0"), ("package-csv", "DS001")]
)
def test_registry_prefers_live_then_explicit_summary(
    tmp_path, gate_snapshot, source, expected
):
    csv = tmp_path / "summary.csv"
    csv.write_text("dataset,n_subjects\nds001,5")
    snapshot = gate_snapshot(source=source, dataset_count=1)
    with patch.object(DatasetSnapshot, "build", return_value=snapshot):
        registered = register_openneuro_datasets(
            summary_file=csv, namespace={}, from_api=True
        )
    assert set(registered) == {expected}


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, []),
        ("", []),
        ("   ", []),
        ("nan", []),
        ("null", []),
        ("[]", []),
        ("<NA>", []),
        (math.nan, []),
        (pd.NA, []),
        (pd.NaT, []),
        ([], []),
        (["A", " B ", ""], ["A", "B"]),
        (["Foo", "Foo", "Bar"], ["Foo", "Bar"]),
        ('["BrainTreeBank"]', ["BrainTreeBank"]),
        ('["SleepEDF", "SleepEDFPlus"]', ["SleepEDF", "SleepEDFPlus"]),
        ('["Foo", "Foo"]', ["Foo"]),
        ('"OnlyOne"', ["OnlyOne"]),
        ("Foo, Bar", ["Foo", "Bar"]),
    ],
)
def test_parse_canonical_names(raw, expected):
    assert _parse_canonical_names(raw) == expected


def _register(tmp_path, rows, namespace=None):
    csv_path = tmp_path / "summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    ns = {} if namespace is None else namespace
    register_openneuro_datasets(
        summary_file=csv_path, namespace=ns, base_class=DummyBase
    )
    return ns


@pytest.mark.parametrize(
    "canonical_field, expected_aliases",
    [
        ('["BrainTreeBank"]', ["BrainTreeBank"]),
        ('["SleepEDF", "SleepEDFPlus"]', ["SleepEDF", "SleepEDFPlus"]),
        ('["Sleep-EDF+", "ValidName"]', ["ValidName"]),
        ('["class", "None", "True", "GoodName"]', ["GoodName"]),
        ('["Foo", "Foo", "Bar"]', ["Foo", "Bar"]),
        ('["   ", "Ok"]', ["Ok"]),
        ("[]", []),
        ("", []),
    ],
    ids=[
        "single",
        "multiple",
        "bad-ident",
        "kw",
        "dup",
        "blank-entry",
        "empty",
        "blank",
    ],
)
def test_canonical_name_registration(tmp_path, canonical_field, expected_aliases):
    ns = _register(tmp_path, [{"dataset": "ds1", "canonical_name": canonical_field}])
    assert ns["DS1"].canonical_name == expected_aliases
    for alias in expected_aliases:
        assert ns[alias] is ns["DS1"]
        assert alias in ns["__all__"]


def test_canonical_name_column_absent(tmp_path):
    (tmp_path / "s.csv").write_text("dataset\nds_nocol\n")
    ns = {}
    register_openneuro_datasets(
        summary_file=tmp_path / "s.csv", namespace=ns, base_class=DummyBase
    )
    assert ns["DS_NOCOL"].canonical_name == []


@pytest.mark.parametrize(
    "seed, rows, taken, winner_ds",
    [
        # Alias-vs-alias: first row wins.
        (
            None,
            [
                {"dataset": "ds_a", "canonical_name": '["Shared"]'},
                {"dataset": "ds_b", "canonical_name": '["Shared"]'},
            ],
            "Shared",
            "ds_a",
        ),
        # Alias collides with another row's DS class name → DS class keeps it.
        (
            None,
            [
                {"dataset": "ds_a", "canonical_name": '["DS_B"]'},
                {"dataset": "ds_b", "canonical_name": "[]"},
            ],
            "DS_B",
            "ds_b",
        ),
        # Alias collides with a pre-existing module global → global untouched.
        (
            "EEGDashDataset",
            [{"dataset": "ds1", "canonical_name": '["EEGDashDataset", "Good"]'}],
            "EEGDashDataset",
            None,  # None ⇒ expect the seeded object to remain
        ),
    ],
    ids=["alias-vs-alias", "alias-vs-ds-class", "alias-vs-module-global"],
)
def test_canonical_name_reserved_names_skipped(
    tmp_path, caplog, seed, rows, taken, winner_ds
):
    seed_obj = object()
    ns = {seed: seed_obj} if seed else {}
    # Per-collision message lives at DEBUG (alias overlaps are routine);
    # an aggregate INFO summary surfaces the count to operators.
    with caplog.at_level(logging.DEBUG, logger="eegdash.dataset.registry"):
        _register(tmp_path, rows, namespace=ns)

    if winner_ds is None:
        assert ns[taken] is seed_obj
    else:
        assert ns[taken]._dataset == winner_ds
    assert any(
        "already registered" in r.message or "reserved" in r.message
        for r in caplog.records
    )
    assert any(
        r.levelno == logging.INFO and "Skipped" in r.message for r in caplog.records
    )


def test_canonical_name_in_docstring(tmp_path):
    ns = _register(
        tmp_path, [{"dataset": "ds_doc", "canonical_name": '["Foo", "Bar"]'}]
    )
    doc = ns["DS_DOC"].__doc__ or ""
    assert "Also importable as" in doc and "``Foo``" in doc and "``Bar``" in doc


# ---------------------------------------------------------------------------
# _resolve_author_year: shared precedence rule for the author-year column
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name_source, raw_aliases, explicit, expected",
    [
        # Explicit column value always wins.
        ("author_year", ["Smith2023"], "Jones2024", "Jones2024"),
        ("canonical", ["BrainTreeBank"], "Smith2023", "Smith2023"),
        # No explicit → fall back to first alias ONLY when source=author_year.
        ("author_year", ["Smith2023", "Smith2023_exp2"], None, "Smith2023"),
        ("author_year", ["Smith2023"], "", "Smith2023"),
        # Canonical source: no fallback to alias.
        ("canonical", ["BrainTreeBank"], None, None),
        # No inputs → None.
        ("none", [], None, None),
        ("", None, None, None),
        # Explicit whitespace-only is treated as empty.
        ("author_year", ["Smith2023"], "   ", "Smith2023"),
        # Strips whitespace on alias fallback.
        ("author_year", ["  Smith2023  "], None, "Smith2023"),
    ],
)
def test_resolve_author_year(name_source, raw_aliases, explicit, expected):
    assert (
        _resolve_author_year(
            name_source=name_source, raw_aliases=raw_aliases, explicit=explicit
        )
        == expected
    )


def test_identity_block_rendered_in_docstring(tmp_path):
    """3-line :Study:/:Author (year):/:Canonical: field block shows up."""
    ns = _register(
        tmp_path,
        [
            {
                "dataset": "ds_id",
                "dataset_title": "Example Study",
                "source": "openneuro",
                "canonical_name": '["Foo"]',
                "name_source": "canonical",
                "author_year": "Smith2023",
            }
        ],
    )
    doc = ns["DS_ID"].__doc__ or ""
    assert "Example Study" in doc.splitlines()[0]
    assert ":Study: ``ds_id`` (OpenNeuro)" in doc
    assert ":Author (year): ``Smith2023``" in doc
    assert ":Canonical: ``Foo``" in doc


def test_identity_block_suppresses_author_year_in_canonical(tmp_path):
    """When canonical equals the author_year, the Canonical row is em-dash."""
    ns = _register(
        tmp_path,
        [
            {
                "dataset": "ds_same",
                "dataset_title": "T",
                "source": "openneuro",
                "canonical_name": '["Smith2023"]',
                "name_source": "author_year",
            }
        ],
    )
    doc = ns["DS_SAME"].__doc__ or ""
    assert ":Author (year): ``Smith2023``" in doc
    assert ":Canonical: —" in doc


@pytest.mark.parametrize("base", [None, DummyBase])
def test_registered_classes_share_constructor_and_attributes(tmp_path, base):
    from braindecode.datasets import BaseConcatDataset
    from eegdash.dataset.dataset import EEGDashDataset

    path = tmp_path / "summary.csv"
    path.write_text(
        "dataset,num_subjects,num_channels,sampling_rate\nds002718,18,74,250\nds000001,1,1,1\n"
    )
    ns = {}
    classes = register_openneuro_datasets(path, namespace=ns, base_class=base)
    assert set(classes) == {"DS002718", "DS000001"}
    for name, cls in classes.items():
        assert cls is ns[name]
        assert issubclass(cls, base or EEGDashDataset)
        if base is None:
            assert issubclass(cls, BaseConcatDataset)
        assert cls._dataset == name.lower()
        assert isinstance(cls.canonical_name, list)
        assert tuple(inspect.signature(cls.__init__).parameters) == (
            "self",
            "cache_dir",
            "query",
            "s3_bucket",
            "kwargs",
        )


@pytest.mark.parametrize("prefix", ["ds", "on", "nm"])
def test_archive_references(tmp_path, prefix):
    summary = tmp_path / "summary.csv"
    dataset = prefix + "000247"
    summary.write_text(f"dataset,n_subjects\n{dataset},6\n")
    classes = register_openneuro_datasets(
        summary, namespace={}, base_class=DummyBase, from_api=False
    )
    doc = classes[dataset.upper()].__doc__
    assert ("openneuro.org/datasets/ds000247" in doc) == (prefix != "nm")
    assert ("openneuro.org" in doc) == (prefix != "nm")
    assert (f"nemar.org/dataset/{dataset}" in doc) == (prefix != "ds")
