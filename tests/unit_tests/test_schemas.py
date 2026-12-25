import pytest

from eegdash import schemas
from eegdash.schemas import (
    _sanitize_run_for_mne,
    create_dataset,
    create_record,
    validate_dataset,
    validate_record,
)


def test_create_openneuro_record():
    """Test creating a record for OpenNeuro."""
    record = create_record(
        dataset="ds000001",
        storage_base="s3://openneuro.org/ds000001",
        bids_relpath="sub-01/eeg/sub-01_task-test_run-5F_eeg.vhdr",
        subject="01",
        task="test",
        run="5F",
        dep_keys=["participants.tsv", "sub-01/eeg/sub-01_task-test_run-5F_events.tsv"],
    )

    assert record["dataset"] == "ds000001"
    assert record["bids_relpath"] == "sub-01/eeg/sub-01_task-test_run-5F_eeg.vhdr"

    # Original run is preserved, MNE-safe run is None (non-numeric)
    assert record["entities"]["run"] == "5F"
    assert record["entities_mne"]["run"] is None

    assert record["storage"]["base"] == "s3://openneuro.org/ds000001"
    assert record["storage"]["raw_key"] == record["bids_relpath"]
    assert len(record["storage"]["dep_keys"]) == 2


def test_create_challenge_record():
    """Test creating a challenge record."""
    record = create_record(
        dataset="ds005509",
        storage_base="s3://nmdatasets/NeurIPS25/R5_mini_L100_bdf",
        bids_relpath="sub-NDARAH793FBF/eeg/sub-NDARAH793FBF_task-DespicableMe_eeg.bdf",
        subject="NDARAH793FBF",
        task="DespicableMe",
        dep_keys=["dataset_description.json"],
    )

    assert record["dataset"] == "ds005509"
    assert record["bids_relpath"].endswith("_eeg.bdf")
    assert record["storage"]["base"] == "s3://nmdatasets/NeurIPS25/R5_mini_L100_bdf"


@pytest.mark.parametrize(
    "record,missing",
    [
        ({}, ["dataset", "bids_relpath"]),
        ({"dataset": "ds001", "bids_relpath": "x", "bidspath": "y"}, ["storage"]),
        (
            {
                "dataset": "ds001",
                "bids_relpath": "x",
                "bidspath": "y",
                "storage": {"backend": "local"},
            },
            ["storage.base"],
        ),
    ],
)
def test_validate_record_missing_fields(record, missing):
    errors = validate_record(record)
    for field in missing:
        assert f"missing: {field}" in errors


@pytest.mark.parametrize("run", ["01", 1])
def test_numeric_run_preserved(run):
    """Test numeric run is preserved in entities_mne."""
    record = create_record(
        dataset="ds000001",
        storage_base="s3://openneuro.org/ds000001",
        bids_relpath="sub-01/eeg/sub-01_task-rest_run-01_eeg.vhdr",
        subject="01",
        task="rest",
        run=run,
    )
    assert record["entities"]["run"] == run
    assert record["entities_mne"]["run"] == str(run)


def test_timestamps_auto_generated():
    """Test digested_at is automatically set."""
    record = create_record(
        dataset="ds000001",
        storage_base="s3://openneuro.org/ds000001",
        bids_relpath="sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        subject="01",
    )
    assert "digested_at" in record
    assert record["digested_at"].endswith("Z")


def test_digested_at_custom_value():
    """Test digested_at with explicit value."""
    record = create_record(
        dataset="ds000001",
        storage_base="s3://openneuro.org/ds000001",
        bids_relpath="sub-01/eeg/sub-01_task-rest_eeg.vhdr",
        digested_at="2024-12-24T10:00:00Z",
    )
    assert record["digested_at"] == "2024-12-24T10:00:00Z"


def test_record_slim_no_clinical_paradigm():
    """Test Record doesn't have clinical/paradigm - those are Dataset-level."""
    record = create_record(
        dataset="ds000001",
        storage_base="s3://openneuro.org/ds000001",
        bids_relpath="sub-01/eeg/sub-01_task-rest_eeg.vhdr",
    )
    assert "clinical" not in record
    assert "paradigm" not in record
    assert "timestamps" not in record  # Flat digested_at now
    assert "digested_at" in record


def test_dataset_clinical_info():
    """Test clinical classification at Dataset level."""
    dataset = create_dataset(
        dataset_id="ds000001",
        is_clinical=True,
        clinical_purpose="epilepsy",
    )
    assert dataset["clinical"]["is_clinical"] is True
    assert dataset["clinical"]["purpose"] == "epilepsy"


# =============================================================================
# Dataset Tests
# =============================================================================


def test_create_dataset_minimal():
    """Test creating a dataset with minimal fields."""
    dataset = create_dataset(dataset_id="ds001785")

    assert dataset["dataset_id"] == "ds001785"
    assert dataset["name"] == "ds001785"  # Defaults to dataset_id
    assert dataset["source"] == "openneuro"
    assert dataset["recording_modality"] == ["eeg"]
    assert "digested_at" in dataset["timestamps"]


def test_create_dataset_full():
    """Test creating a dataset with all fields from OpenNeuro."""
    dataset = create_dataset(
        dataset_id="ds001785",
        name="Evidence accumulation relates to perceptual consciousness",
        source="openneuro",
        recording_modality="eeg",
        modalities=["eeg"],
        bids_version="1.1.1",
        license="CC0",
        authors=["Michael Pereira", "Nathan Faivre"],
        funding=["Bertarelli Foundation", "Swiss National Science Foundation"],
        dataset_doi="10.18112/openneuro.ds001785.v1.1.1",
        tasks=["tactile detection"],
        sessions=["01"],
        total_files=242,
        size_bytes=26701806128,
        study_domain="Perceptual consciousness",
        subjects_count=18,
        ages=[30, 26, 22, 29, 28, 26],
        participants_age_units="years",
        tags_modality=["tactile"],
        species="Human",
        dataset_modified_at="2021-04-28T15:27:09.000Z",
    )

    assert dataset["dataset_id"] == "ds001785"
    assert (
        dataset["name"] == "Evidence accumulation relates to perceptual consciousness"
    )
    assert dataset["license"] == "CC0"
    assert len(dataset["authors"]) == 2
    assert dataset["tasks"] == ["tactile detection"]
    assert dataset["total_files"] == 242
    assert dataset["demographics"]["subjects_count"] == 18
    assert dataset["tags"]["modality"] == ["tactile"]
    assert dataset["demographics"]["participants_age_units"] == "years"
    assert dataset["demographics"]["age_min"] == 22
    assert dataset["demographics"]["age_max"] == 30
    assert dataset["demographics"]["species"] == "Human"
    assert dataset["timestamps"]["dataset_modified_at"] == "2021-04-28T15:27:09.000Z"


def test_create_dataset_ages_filters_none():
    """Test that None values in ages are filtered out."""
    dataset = create_dataset(
        dataset_id="ds000117",
        ages=[31, 25, None, 30, None, 26],
    )
    assert dataset["demographics"]["ages"] == [31, 25, 30, 26]
    assert dataset["demographics"]["age_min"] == 25
    assert dataset["demographics"]["age_max"] == 31


def test_validate_dataset():
    """Test dataset validation."""
    errors = validate_dataset({})
    assert any("dataset_id" in e for e in errors)

    errors = validate_dataset({"dataset_id": "ds001785"})
    assert len(errors) == 0


def test_create_dataset_requires_id():
    """Test that create_dataset raises without dataset_id."""
    with pytest.raises(ValueError, match="dataset_id is required"):
        create_dataset(dataset_id="")


@pytest.mark.parametrize(
    "fields,expected",
    [
        ({"path": " /path/to/file ", "name": "name.txt"}, "/path/to/file"),
        ({"name": " name.txt "}, "name.txt"),
        ({}, ""),
    ],
)
def test_manifest_file_model_path_or_name_priority(fields, expected):
    assert schemas.ManifestFileModel(**fields).path_or_name() == expected


def test_create_dataset_with_external_links():
    """Test create_dataset with external links."""
    from eegdash.schemas import create_dataset

    # Lines 439, 448: external_links added
    dataset = create_dataset(
        dataset_id="ds001",
        source_url="https://example.com",
        github_url="https://github.com/example",
    )
    assert "external_links" in dataset
    assert dataset["external_links"]["source_url"] == "https://example.com"


def test_create_dataset_with_repository_stats():
    """Test create_dataset with repository stats."""
    from eegdash.schemas import create_dataset

    # Lines 448: repository_stats added
    dataset = create_dataset(dataset_id="ds001", stars=100, forks=20, watchers=50)
    assert "repository_stats" in dataset
    assert dataset["repository_stats"]["stars"] == 100


@pytest.mark.parametrize(
    "value,expected",
    [
        (1, "1"),
        ("01", "01"),
        (" 5 ", "5"),
        ("2", "2"),
        (None, None),
        ("", None),
        ("  ", None),
        ("run-01", None),
        ("run1", None),
        ("A123", None),
        ("abc", None),
        (3.14, None),
        (["1"], None),
        ({"run": 1}, None),
    ],
)
def test_sanitize_run_for_mne(value, expected):
    assert _sanitize_run_for_mne(value) == expected


@pytest.mark.parametrize("field", ["dataset", "storage_base", "bids_relpath"])
def test_create_record_validation_errors(field):
    kwargs = dict(dataset="ds001", storage_base="s3://b", bids_relpath="f.set")
    kwargs[field] = ""
    with pytest.raises(ValueError, match=f"{field} is required"):
        create_record(**kwargs)


def test_inline_storage_limits(monkeypatch):
    monkeypatch.setattr("eegdash.schemas._MAX_INLINE_TOTAL_BYTES", 3)
    annex = {"f.set": "key"}
    kwargs = dict(
        dataset="ds001", storage_base="s3://b", bids_relpath="f.set", annex_keys=annex
    )
    inline = {"a.tsv": "é", "b.tsv": "a"}
    storage = create_record(**kwargs, sidecar_inline=inline)["storage"]
    assert storage["annex_keys"] == annex
    assert storage["sidecar_inline"] == inline
    with pytest.raises(ValueError, match="4 bytes"):
        create_record(**kwargs, sidecar_inline={**inline, "b.tsv": "aa"})
    with pytest.raises(ValueError, match="overlap.*f.set"):
        create_record(**kwargs, sidecar_inline={"f.set": "x"})


def test_create_record_minimal():
    """Test create_record with minimal required fields."""
    from eegdash.schemas import create_record

    record = create_record(
        dataset="ds001234",
        storage_base="s3://bucket",
        bids_relpath="sub-01/eeg/sub-01_eeg.set",
    )

    assert record["dataset"] == "ds001234"
    assert "storage" in record
    assert record["storage"]["base"] == "s3://bucket"


def test_create_record_with_all_fields():
    """Test create_record with all optional fields."""
    from eegdash.schemas import create_record

    record = create_record(
        dataset="ds001234",
        storage_base="s3://bucket",
        bids_relpath="sub-01/eeg/sub-01_task-rest_eeg.set",
        subject="01",
        session="01",
        task="rest",
        run="01",
        dep_keys=["key1", "key2"],
        datatype="eeg",
        suffix="eeg",
        storage_backend="s3",
    )

    # Check entities are in the record
    assert record["entities"]["subject"] == "01"
    assert record["entities"]["session"] == "01"
    assert record["entities"]["task"] == "rest"


# =============================================================================
# Schema Contract Tests - Pydantic Models vs TypedDicts
# =============================================================================


def _get_typeddict_fields(td_class: type) -> set[str]:
    """Extract field names from a TypedDict."""
    annotations = set()
    # Walk through MRO to get all annotations including inherited ones
    for cls in td_class.__mro__:
        if hasattr(cls, "__annotations__"):
            annotations.update(cls.__annotations__.keys())
    return annotations


def _get_pydantic_fields(model_class: type) -> set[str]:
    """Extract field names from a Pydantic model."""
    return set(model_class.model_fields.keys())


# =============================================================================
# Auto-discovered schema pairs: (PydanticModel, TypedDict)
# Add new pairs here and they will be automatically tested
# =============================================================================

PYDANTIC_TYPEDDICT_PAIRS = [
    (schemas.StorageModel, schemas.Storage),
    (schemas.EntitiesModel, schemas.Entities),
    # Note: RecordModel and DatasetModel are intentionally lighter than their
    # TypedDict counterparts (they only validate core fields for API input)
]

# These pairs have Pydantic models that are subsets of TypedDicts
# (Pydantic validates input, TypedDict represents full document)
PYDANTIC_SUBSET_PAIRS = [
    (schemas.RecordModel, schemas.Record),
    (schemas.DatasetModel, schemas.Dataset),
]

# All TypedDicts that should have documentation
DOCUMENTED_TYPEDDICTS = [
    schemas.Demographics,
    schemas.Clinical,
    schemas.Tags,
    schemas.ExternalLinks,
    schemas.Storage,
    schemas.Entities,
    schemas.Timestamps,
    schemas.RepositoryStats,
    schemas.Record,
    schemas.Dataset,
]

# Deprecated schemas that should NOT exist
REMOVED_SCHEMAS = ["Paradigm"]


class TestSchemaContract:
    """Tests to ensure Pydantic models and TypedDicts stay in sync.

    These tests use pytest.parametrize to automatically test all schema pairs.
    When adding a new Pydantic/TypedDict pair, just add it to the lists above.
    """

    @pytest.mark.parametrize(
        "pydantic_model,typeddict",
        PYDANTIC_TYPEDDICT_PAIRS,
        ids=lambda x: getattr(x, "__name__", str(x)),
    )
    def test_pydantic_typeddict_fields_match(self, pydantic_model, typeddict):
        """Verify Pydantic model fields match TypedDict fields exactly."""
        pydantic_fields = _get_pydantic_fields(pydantic_model)
        typeddict_fields = _get_typeddict_fields(typeddict)

        # Check TypedDict fields exist in Pydantic model
        missing_in_pydantic = typeddict_fields - pydantic_fields
        assert not missing_in_pydantic, (
            f"{typeddict.__name__} has fields not in {pydantic_model.__name__}: "
            f"{missing_in_pydantic}"
        )

        # Check Pydantic fields exist in TypedDict
        missing_in_typeddict = pydantic_fields - typeddict_fields
        assert not missing_in_typeddict, (
            f"{pydantic_model.__name__} has fields not in {typeddict.__name__}: "
            f"{missing_in_typeddict}"
        )

    @pytest.mark.parametrize(
        "pydantic_model,typeddict",
        PYDANTIC_SUBSET_PAIRS,
        ids=lambda x: getattr(x, "__name__", str(x)),
    )
    def test_pydantic_subset_of_typeddict(self, pydantic_model, typeddict):
        """Verify Pydantic model fields are a subset of TypedDict fields.

        Some Pydantic models (like RecordModel, DatasetModel) are intentionally
        lighter than their TypedDict counterparts - they validate API input
        while TypedDicts represent the full stored document.
        """
        pydantic_fields = _get_pydantic_fields(pydantic_model)
        typeddict_fields = _get_typeddict_fields(typeddict)

        # All Pydantic fields must exist in TypedDict
        missing_in_typeddict = pydantic_fields - typeddict_fields
        assert not missing_in_typeddict, (
            f"{pydantic_model.__name__} has fields not in {typeddict.__name__}: "
            f"{missing_in_typeddict}"
        )

    @pytest.mark.parametrize(
        "typeddict", DOCUMENTED_TYPEDDICTS, ids=lambda x: x.__name__
    )
    def test_typeddict_has_docstring(self, typeddict):
        """Verify TypedDict has a docstring with Attributes section."""
        assert typeddict.__doc__ is not None, f"{typeddict.__name__} missing docstring"
        assert "Attributes" in typeddict.__doc__, (
            f"{typeddict.__name__} docstring should have 'Attributes' section"
        )


# =============================================================================
# BIDS-validator status fields on DatasetModel (queryable metadata)
# =============================================================================


class TestDatasetModelValidatorStatus:
    """The dataset schema must surface BIDS-validator status as queryable
    metadata (backs main.tex: "surfaces the validator status of every dataset
    as queryable metadata"). Fields are optional with ``None`` defaults so
    documents predating the validator audit still validate.
    """

    VALIDATOR_FIELDS = (
        "bids_validator_status",
        "n_validator_errors",
        "top_issue_code",
    )

    def test_fields_exist_on_dataset_model(self):
        """All three validator fields are declared on DatasetModel."""
        fields = set(schemas.DatasetModel.model_fields.keys())
        for name in self.VALIDATOR_FIELDS:
            assert name in fields, f"DatasetModel missing field {name!r}"

    def test_fields_default_to_none(self):
        """Without validator data the fields validate and default to None."""
        ds = schemas.DatasetModel.model_validate(
            {
                "dataset_id": "ds000001",
                "source": "openneuro",
                "recording_modality": ["eeg"],
            }
        )
        for name in self.VALIDATOR_FIELDS:
            assert getattr(ds, name) is None

    def test_round_trip_without_fields_set(self):
        """A minimal dataset round-trips (serialize -> deserialize)."""
        ds = schemas.DatasetModel.model_validate(
            {
                "dataset_id": "ds000001",
                "source": "openneuro",
                "recording_modality": ["eeg"],
            }
        )
        restored = schemas.DatasetModel.model_validate(ds.model_dump())
        for name in self.VALIDATOR_FIELDS:
            assert getattr(restored, name) is None

    def test_round_trip_with_fields_set(self):
        """Populated validator fields survive a serialize/deserialize cycle."""
        ds = schemas.DatasetModel.model_validate(
            {
                "dataset_id": "ds000002",
                "source": "openneuro",
                "recording_modality": ["eeg"],
                "bids_validator_status": "fail",
                "n_validator_errors": 12,
                "top_issue_code": "NOT_INCLUDED",
            }
        )
        assert ds.bids_validator_status == "fail"
        assert ds.n_validator_errors == 12
        assert ds.top_issue_code == "NOT_INCLUDED"

        restored = schemas.DatasetModel.model_validate(ds.model_dump())
        assert restored.bids_validator_status == "fail"
        assert restored.n_validator_errors == 12
        assert restored.top_issue_code == "NOT_INCLUDED"

    @pytest.mark.parametrize("status", ["pass", "fail", "unknown"])
    def test_status_accepts_enum_values(self, status):
        """The status field accepts the pass/fail/unknown vocabulary."""
        ds = schemas.DatasetModel.model_validate(
            {
                "dataset_id": "ds000003",
                "source": "openneuro",
                "recording_modality": ["eeg"],
                "bids_validator_status": status,
            }
        )
        assert ds.bids_validator_status == status

    def test_status_rejects_unknown_vocabulary(self):
        """A status outside the vocabulary is rejected by validation."""
        with pytest.raises(Exception):
            schemas.DatasetModel.model_validate(
                {
                    "dataset_id": "ds000004",
                    "source": "openneuro",
                    "recording_modality": ["eeg"],
                    "bids_validator_status": "maybe",
                }
            )

    @pytest.mark.parametrize("schema_name", REMOVED_SCHEMAS)
    def test_deprecated_schema_removed(self, schema_name):
        """Verify deprecated schemas have been removed."""
        assert not hasattr(schemas, schema_name), (
            f"{schema_name} should be removed from schemas"
        )
        assert schema_name not in schemas.__all__, (
            f"{schema_name} should not be in __all__"
        )

    def test_create_dataset_no_deprecated_params(self):
        """Verify create_dataset doesn't accept deprecated parameters."""
        import inspect

        sig = inspect.signature(schemas.create_dataset)
        param_names = list(sig.parameters.keys())

        # Check for paradigm-related params (removed)
        paradigm_params = [p for p in param_names if "paradigm" in p.lower()]
        assert not paradigm_params, (
            f"create_dataset still has paradigm params: {paradigm_params}"
        )

    def test_all_exported_typeddicts_documented(self):
        """Verify all TypedDicts in __all__ are in DOCUMENTED_TYPEDDICTS."""
        from typing import _TypedDictMeta

        documented_names = {td.__name__ for td in DOCUMENTED_TYPEDDICTS}

        for name in schemas.__all__:
            obj = getattr(schemas, name, None)
            if obj is not None and isinstance(obj, _TypedDictMeta):
                assert name in documented_names, (
                    f"TypedDict '{name}' is exported but not in DOCUMENTED_TYPEDDICTS. "
                    f"Add it to the list in test_schemas.py"
                )
