# Authors: The EEGDash contributors.
# License: BSD-3-Clause
"""EEGDash Data Schemas
====================

This module defines the core data structures used throughout EEGDash to represent
neuroimaging datasets and individual recording files.

It provides two types of schemas for each core object:

1.  **Pydantic Models** (``*Model``): Used for strict data validation, serialization,
    and schema generation (e.g., for APIs).
2.  **TypedDict Definitions**: Used for high-performance internal usage, static type
    checking, and efficient loading of large metadata collections.

Core Concepts
-------------

The data model is organized into a two-level hierarchy:

*   **Dataset**: Represents a collection of data (e.g., "ds001785"). It contains
    study-level metadata such as:
    *   Identity (ID, name, source)
    *   Demographics (subject ages, sex distribution)
    *   Clinical (diagnosis, purpose)
    *   Experiment Paradigm (tasks, stimuli)
    *   Provenance (timestamps, authors)

*   **Record**: Represents a single data file within a dataset (e.g., a specific
    .vhdr or .edf file). It is optimized for fast access and contains:
    *   File location (storage backend, path)
    *   BIDS Entities (subject, session, task, run)
    *   Basic signal properties (sampling rate, channel names)

Usage
-----

Creating a Dataset:

.. code-block:: python

    from eegdash.schemas import create_dataset

    ds = create_dataset(
        dataset_id="ds001",
        name="My Study",
        subjects_count=20,
        ages=[20, 25, 30],
        recording_modality=["eeg"],
    )

Creating a Record:

.. code-block:: python

    from eegdash.schemas import create_record

    rec = create_record(
        dataset="ds001",
        storage_base="https://my.storage.com",
        bids_relpath="sub-01/eeg/sub-01_task-rest_eeg.edf",
        subject="01",
        task="rest",
    )

"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    # Pydantic Models ("Model" suffix)
    "DatasetModel",
    "RecordModel",
    "StorageModel",
    "EntitiesModel",
    "ManifestModel",
    "ManifestFileModel",
    # TypedDicts (No suffix)
    "Dataset",
    "Record",
    "Storage",
    "Entities",
    "Demographics",
    "Clinical",
    "ExternalLinks",
    "RepositoryStats",
    "Timestamps",
    # Factory Functions
    "create_dataset",
    "create_record",
    # Validation Functions
    "validate_dataset",
    "validate_record",
]


class StorageModel(BaseModel):
    """Pydantic model for storage location details."""

    model_config = ConfigDict(extra="allow")

    backend: str = Field(
        min_length=1, description="Storage type (e.g., 's3', 'https', 'local')"
    )
    base: str = Field(min_length=1, description="Base URI of the storage location")
    raw_key: str = Field(min_length=1, description="Relative path key to the raw file")
    version_id: str | None = Field(
        default=None,
        min_length=1,
        description="S3 version ID of raw_key only; dependencies remain unpinned.",
    )
    dep_keys: list[str] = Field(
        default_factory=list, description="List of dependency file keys"
    )
    version_ids: dict[str, str] | None = Field(
        default=None,
        description="S3 version IDs by dependency key; keys must appear in dep_keys.",
    )
    annex_keys: dict[str, str] | None = Field(
        default=None,
        description="Sparse map relpath -> git-annex key (NEMAR and OpenNeuro clones).",
    )
    sidecar_inline: dict[str, str] | None = Field(
        default=None,
        description="Sparse map relpath -> UTF-8 text (NEMAR digest fast path).",
    )


class EntitiesModel(BaseModel):
    """Pydantic model for BIDS entities."""

    model_config = ConfigDict(extra="allow")

    subject: str | None = None
    session: str | None = None
    task: str | None = None
    run: str | None = None
    acquisition: str | None = None


class RecordModel(BaseModel):
    """Pydantic model for a single recording file."""

    model_config = ConfigDict(extra="allow")

    dataset: str = Field(min_length=1, description="ID of the parent dataset")
    bids_relpath: str = Field(
        min_length=1, description="BIDS-compliant relative path string"
    )
    storage: StorageModel
    recording_modality: list[str] = Field(
        min_length=1, description="List of modalities (e.g. ['eeg'])"
    )

    datatype: str | None = None
    suffix: str | None = None
    extension: str | None = None
    entities: EntitiesModel | dict[str, Any] | None = None


class DatasetModel(BaseModel):
    """Pydantic model for dataset-level metadata."""

    model_config = ConfigDict(extra="allow")

    dataset_id: str = Field(
        min_length=1, description="Unique identifier for the dataset"
    )
    source: str = Field(
        min_length=1, description="Source of the dataset (e.g., 'openneuro')"
    )
    recording_modality: list[str] = Field(
        min_length=1, description="Recording modalities present in the dataset"
    )
    ingestion_fingerprint: str | None = None
    senior_author: str | None = None
    contact_info: list[str] | None = None
    timestamps: dict[str, Any] | None = None
    storage: StorageModel | None = None

    # BIDS-validator audit status (surfaced as queryable metadata).
    # Populated from the offline validator sweep; defaults keep existing
    # documents valid. See the ``Dataset`` TypedDict for field semantics.
    bids_validator_status: Literal["pass", "fail", "unknown"] | None = None
    n_validator_errors: int | None = None
    top_issue_code: str | None = None


class ManifestFileModel(BaseModel):
    """Pydantic model for a file entry in a manifest."""

    model_config = ConfigDict(extra="allow")

    path: str | None = None
    name: str | None = None

    def path_or_name(self) -> str:
        """Return the path or name of the file."""
        return (self.path or self.name or "").strip()


class ManifestModel(BaseModel):
    """Pydantic model for a dataset file manifest."""

    model_config = ConfigDict(extra="allow")

    source: str | None = None
    files: list[str | ManifestFileModel]


# =============================================================================
# TypedDict Schemas (Optimized for fast loading/runtime usage)
# =============================================================================


class Timestamps(TypedDict, total=False):
    """Processing and lifecycle timestamps.

    Attributes
    ----------
    digested_at : str
        ISO 8601 timestamp of when the data was processed by EEGDash.
    dataset_created_at : str | None
        ISO 8601 timestamp of when the dataset was originally created.
    dataset_modified_at : str | None
        ISO 8601 timestamp of when the dataset was last updated.

    """

    digested_at: str
    dataset_created_at: str | None
    dataset_modified_at: str | None


# =============================================================================
# Dataset Schema (per-dataset, for discovery/filtering)
# =============================================================================


# How many of each age unit make one year. These are the units EEGDash
# converts when a dataset's participants.json declares one for its ``age``
# column (BIDS defines ``age`` in years); see
# ``Demographics.participants_age_units``.
AGE_UNITS_PER_YEAR: dict[str, float] = {
    "years": 1.0,
    "months": 12.0,
    "weeks": 365.25 / 7.0,
    "days": 365.25,
    "hours": 365.25 * 24.0,
}


class Demographics(TypedDict, total=False):
    """Subject demographics summary for a dataset.

    Attributes
    ----------
    subjects_count : int
        Total number of subjects.
    ages : list[float]
        List of all subject ages in years (if available). Whole-year ages
        are stored as ``int``; fractional ages (infants) as ``float``.
    age_min : float | None
        Minimum age in the cohort, in years.
    age_max : float | None
        Maximum age in the cohort, in years.
    age_mean : float | None
        Mean age of subjects, in years.
    participants_age_units : str
        Unit of the ``age`` column in ``participants.tsv`` (and therefore of
        ``participant_tsv['age']`` on records) when participants.json
        declares one other than years: a key of :data:`AGE_UNITS_PER_YEAR`.
        The key is absent (not None) when ages are in years. ``ages``,
        ``age_min``, ``age_max`` and ``age_mean`` are always converted to
        years.
    species : str | None
        Species of subjects (e.g., "Human", "Mouse").
    sex_distribution : dict[str, int] | None
        Count of subjects by sex (e.g., {"m": 50, "f": 45}).
    handedness_distribution : dict[str, int] | None
        Count of subjects by handedness (e.g., {"r": 80, "l": 15}).

    """

    subjects_count: int
    ages: list[float]
    age_min: float | None
    age_max: float | None
    age_mean: float | None
    participants_age_units: str
    species: str | None
    sex_distribution: dict[str, int] | None
    handedness_distribution: dict[str, int] | None


class Tags(TypedDict, total=False):
    """Classification tags for the dataset.

    Each tag category can contain multiple values as a list of strings.

    Attributes
    ----------
    pathology : list[str] | None
        Health/clinical conditions (e.g., ["Healthy"], ["Epilepsy", "Drug-resistant"]).
        Use "Healthy" for neurotypical/control subjects.
    modality : list[str] | None
        Sensory or stimulus modalities (e.g., ["Visual"], ["Auditory", "Tactile"]).
        Includes "Resting State" for resting-state paradigms.
    type : list[str] | None
        Experimental paradigm types (e.g., ["Perception"], ["Memory"], ["BCI"]).
        Describes the cognitive domain or task category.

    """

    pathology: list[str] | None
    modality: list[str] | None
    type: list[str] | None


# Legacy aliases for backwards compatibility
class Clinical(TypedDict, total=False):
    """Clinical classification metadata (dataset-level).

    .. deprecated::
        Use the ``tags`` field with ``pathology`` key instead.

    Attributes
    ----------
    is_clinical : bool
        True if the dataset contains clinical population data.
    purpose : str | None
        The clinical condition or purpose (e.g., "epilepsy", "depression").

    """

    is_clinical: bool
    purpose: str | None


class ExternalLinks(TypedDict, total=False):
    """Relevant external hyperlinks for the dataset.

    Attributes
    ----------
    source_url : str | None
        URL to the primary data source (e.g. OpenNeuro page).
    osf_url : str | None
        URL to the Open Science Framework project.
    github_url : str | None
        URL to the associated GitHub repository.
    paper_url : str | None
        URL to the primary publication.

    """

    source_url: str | None
    osf_url: str | None
    github_url: str | None
    paper_url: str | None


class RepositoryStats(TypedDict, total=False):
    """Statistics for git-based repositories (e.g. GIN).

    Attributes
    ----------
    stars : int
        Number of stars.
    forks : int
        Number of forks.
    watchers : int
        Number of watchers.

    """

    stars: int
    forks: int
    watchers: int


class Dataset(TypedDict, total=False):
    """TypedDict schema for a full Dataset document.

    This Dictionary represents all metadata available for a study/dataset.

    Attributes
    ----------
    dataset_id : str
        Unique identifier (e.g., "ds001785").
    name : str
        Descriptive title of the dataset.
    canonical_name : list[str] | None
        Canonical / community-recognized name(s) for the dataset, each a valid
        Python identifier (e.g. ``["BrainTreeBank"]``, ``["SleepEDF",
        "SleepEDFPlus"]``). Used to register importable class aliases alongside
        the ``DS…``-style ID. Empty list or ``None`` means no alias is
        registered.
    source : str
        Origin source (e.g., "openneuro", "nemar").
    readme : str | None
        Content of the dataset's README file.
    recording_modality : list[str]
        List of recording modalities (e.g., ["eeg", "meg"]).
    datatypes : list[str]
        BIDS datatypes present (e.g., ["eeg", "anat"]).
    experimental_modalities : list[str] | None
        Stimulus types used (e.g., ["visual", "auditory"]).
    bids_version : str | None
        Version of the BIDS standard used.
    license : str | None
        License string (e.g., "CC0").
    authors : list[str]
        List of author names.
    funding : list[str]
        List of funding sources.
    dataset_doi : str | None
        Digital Object Identifier for the dataset.
    associated_paper_doi : str | None
        DOI of the paper associated with the dataset.
    tasks : list[str]
        List of task names found in the dataset.
    sessions : list[str]
        List of session names.
    total_files : int | None
        Total file count.
    size_bytes : int | None
        Total dataset size in bytes.
    data_processed : bool | None
        Indicates if the data has been pre-processed.
    study_domain : str | None
        General domain of the study.
    study_design : str | None
        Description of the study design.
    contributing_labs : list[str] | None
        List of labs contributing to the dataset.
    n_contributing_labs : int | None
        Count of contributing labs.
    demographics : Demographics
        Summary of subject demographics.
    tags : Tags
        Classification tags (pathology, modality, type).
    clinical : Clinical
        Clinical classification details (deprecated, use tags instead).
    external_links : ExternalLinks
        Links to external resources.
    repository_stats : RepositoryStats | None
        Stats for the source repository (if applicable).
    senior_author : str | None
        Name of the senior author.
    contact_info : list[str] | None
        Contact emails or names.
    timestamps : Timestamps
        Timestamps for data processing and creation.
    nemar_citation_count : int | None
        Number of papers citing this dataset (from NEMAR citations repository).
    bids_validator_status : {"pass", "fail", "unknown"} | None
        Outcome of running the official BIDS validator on this dataset's
        source tree: ``"pass"`` (0 errors), ``"fail"`` (>=1 error), or
        ``"unknown"`` (validator did not run to completion / not yet
        audited). ``None`` is equivalent to ``"unknown"`` for documents
        predating the audit.
    n_validator_errors : int | None
        Number of BIDS-validator errors reported for this dataset. ``None``
        when the dataset has not been audited.
    top_issue_code : str | None
        The first BIDS-validator error code reported for this dataset (e.g.
        ``"NOT_INCLUDED"``), used as the dominant-issue label. ``None`` when
        the dataset passes or has not been audited.

    """

    # Identity
    dataset_id: str
    name: str
    canonical_name: list[str] | None
    source: str
    readme: str | None
    ingestion_fingerprint: str | None

    # Recording info
    recording_modality: list[str]
    datatypes: list[str]

    # Experimental info
    experimental_modalities: list[str] | None

    # BIDS metadata
    bids_version: str | None
    license: str | None
    authors: list[str]
    funding: list[str]
    dataset_doi: str | None
    associated_paper_doi: str | None

    # Content summary
    tasks: list[str]
    sessions: list[str]
    total_files: int | None
    size_bytes: int | None
    data_processed: bool | None

    # Study classification
    study_domain: str | None
    study_design: str | None

    # Multi-site studies
    contributing_labs: list[str] | None
    n_contributing_labs: int | None

    # Demographics
    demographics: Demographics

    # Classification (new)
    tags: Tags

    # Classification (legacy - deprecated, use tags instead)
    clinical: Clinical

    # External resources
    external_links: ExternalLinks
    repository_stats: RepositoryStats | None

    # Contact
    senior_author: str | None
    contact_info: list[str] | None

    # Timestamps
    timestamps: Timestamps

    # Storage for global files (e.g., participants.tsv)
    storage: Storage | None

    # Citation metrics
    nemar_citation_count: (
        int | None
    )  # Number of papers citing this dataset (from NEMAR)

    # BIDS-validator audit status (queryable metadata)
    bids_validator_status: Literal["pass", "fail", "unknown"] | None
    n_validator_errors: int | None
    top_issue_code: str | None


def create_dataset(
    *,
    dataset_id: str,
    name: str | None = None,
    canonical_name: list[str] | None = None,
    source: str = "openneuro",
    readme: str | None = None,
    recording_modality: list[str] | None = None,
    datatypes: list[str] | None = None,
    modalities: list[str] | None = None,
    experimental_modalities: list[str] | None = None,
    bids_version: str | None = None,
    license: str | None = None,
    authors: list[str] | None = None,
    funding: list[str] | None = None,
    dataset_doi: str | None = None,
    associated_paper_doi: str | None = None,
    tasks: list[str] | None = None,
    sessions: list[str] | None = None,
    total_files: int | None = None,
    size_bytes: int | None = None,
    data_processed: bool | None = None,
    study_domain: str | None = None,
    study_design: str | None = None,
    # Demographics
    subjects_count: int | None = None,
    ages: list[float] | None = None,
    age_mean: float | None = None,
    participants_age_units: str | None = None,
    species: str | None = None,
    sex_distribution: dict[str, int] | None = None,
    handedness_distribution: dict[str, int] | None = None,
    # Multi-site studies
    contributing_labs: list[str] | None = None,
    # Tags classification (new)
    tags_pathology: list[str] | None = None,
    tags_modality: list[str] | None = None,
    tags_type: list[str] | None = None,
    # Clinical classification (legacy - use tags instead)
    is_clinical: bool | None = None,
    clinical_purpose: str | None = None,
    # External links
    source_url: str | None = None,
    osf_url: str | None = None,
    github_url: str | None = None,
    paper_url: str | None = None,
    # Repository stats (for git-based sources)
    stars: int | None = None,
    forks: int | None = None,
    watchers: int | None = None,
    # Contact
    senior_author: str | None = None,
    contact_info: list[str] | None = None,
    # Timestamps
    digested_at: str | None = None,
    dataset_created_at: str | None = None,
    dataset_modified_at: str | None = None,
    # Storage
    storage: Storage | None = None,
) -> Dataset:
    """Create a Dataset document.

    This helper function constructs a :class:`Dataset` TypedDict with default values
    and logic to handle nested structures like demographics, clinical info, and
    external links.

    Parameters
    ----------
    dataset_id : str
        Dataset identifier (e.g., "ds001785").
    name : str, optional
        Dataset title/name.
    canonical_name : list[str], optional
        Canonical / community-recognized name(s) for the dataset (each a valid
        Python identifier, e.g. ``["BrainTreeBank"]`` or ``["SleepEDF",
        "SleepEDFPlus"]``). Used by the dataset class registry to expose
        importable aliases. Empty list or ``None`` registers no aliases.
    source : str, default "openneuro"
        Data source ("openneuro", "nemar", "gin").
    recording_modality : list[str], optional
        Recording types (e.g., ["eeg", "meg", "ieeg"]).
    datatypes : list[str], optional
        BIDS datatypes present in the dataset (e.g., ["eeg", "anat", "beh"]).
    experimental_modalities : list[str], optional
        Stimulus/experimental modalities (e.g., ["visual", "auditory", "tactile"]).
    bids_version : str, optional
        BIDS version of the dataset.
    license : str, optional
        Dataset license (e.g., "CC0", "CC-BY-4.0").
    authors : list[str], optional
        Dataset authors.
    funding : list[str], optional
        Funding sources.
    dataset_doi : str, optional
        Dataset DOI.
    associated_paper_doi : str, optional
        DOI of associated publication.
    tasks : list[str], optional
        Tasks in the dataset.
    sessions : list[str], optional
        Sessions in the dataset.
    total_files : int, optional
        Total number of files.
    size_bytes : int, optional
        Total size in bytes.
    data_processed : bool, optional
        Whether data is processed.
    study_domain : str, optional
        Study domain/topic.
    study_design : str, optional
        Study design description.
    subjects_count : int, optional
        Number of subjects.
    ages : list[float], optional
        Subject ages, in years.
    age_mean : float, optional
        Mean age of subjects, in years.
    participants_age_units : str, optional
        Unit of the participants.tsv ``age`` column when it is not years
        (a key of :data:`AGE_UNITS_PER_YEAR`). Stored only when set, so
        documents of datasets with ages in years are unchanged.
    species : str, optional
        Species (e.g., "Human").
    sex_distribution : dict[str, int], optional
        Sex distribution (e.g., {"m": 50, "f": 45}).
    handedness_distribution : dict[str, int], optional
        Handedness distribution (e.g., {"r": 80, "l": 15}).
    contributing_labs : list[str], optional
        Labs that contributed data (for multi-site studies).
    is_clinical : bool, optional
        Whether this is clinical data.
    clinical_purpose : str, optional
        Clinical purpose (e.g., "epilepsy", "depression").
    paradigm_modality : str, optional
        Experimental modality (e.g., "visual", "auditory", "text", "multisensory", "resting_state").
    cognitive_domain : str, optional
        Cognitive domain (e.g., "attention", "memory", "motor").
    is_10_20_system : bool, optional
        Whether electrodes follow the 10-20 system.
    source_url : str, optional
        Primary URL to the dataset source.
    osf_url : str, optional
        Open Science Framework URL.
    github_url : str, optional
        GitHub repository URL.
    paper_url : str, optional
        URL to associated paper.
    stars : int, optional
        Repository stars count (for git-based sources).
    forks : int, optional
        Repository forks count.
    watchers : int, optional
        Repository watchers count.
    digested_at : str, optional
        ISO 8601 timestamp. If not provided, no timestamp is set (for deterministic output).
    dataset_modified_at : str, optional
        Last modification timestamp.

    Returns
    -------
    Dataset
        A fully populated Dataset document.

    """
    if not dataset_id:
        raise ValueError("dataset_id is required")

    if datatypes is None and modalities:
        datatypes = modalities

    ages = ages or []
    ages_clean = [a for a in ages if a is not None]

    # Build demographics
    demographics = Demographics(
        subjects_count=subjects_count or 0,
        ages=ages_clean,
        age_min=min(ages_clean) if ages_clean else None,
        age_max=max(ages_clean) if ages_clean else None,
        age_mean=age_mean,
        species=species,
        sex_distribution=sex_distribution,
        handedness_distribution=handedness_distribution,
    )
    if participants_age_units:
        demographics["participants_age_units"] = participants_age_units

    _canonical = (
        [n.strip() for n in canonical_name if isinstance(n, str) and n.strip()]
        if canonical_name
        else []
    )

    dataset = Dataset(
        dataset_id=dataset_id,
        name=name or dataset_id,
        canonical_name=_canonical or None,
        source=source,
        readme=readme,
        recording_modality=recording_modality or ["eeg"],
        datatypes=datatypes or recording_modality or ["eeg"],
        experimental_modalities=experimental_modalities,
        bids_version=bids_version,
        license=license,
        authors=authors or [],
        funding=funding or [],
        dataset_doi=dataset_doi,
        associated_paper_doi=associated_paper_doi,
        tasks=tasks or [],
        sessions=sessions or [],
        total_files=total_files,
        size_bytes=size_bytes,
        data_processed=data_processed,
        study_domain=study_domain,
        study_design=study_design,
        contributing_labs=contributing_labs,
        n_contributing_labs=len(contributing_labs) if contributing_labs else None,
        demographics=demographics,
        senior_author=senior_author,
        contact_info=contact_info,
        timestamps=Timestamps(
            digested_at=digested_at,
            dataset_created_at=dataset_created_at,
            dataset_modified_at=dataset_modified_at,
        ),
        storage=storage,
    )

    # Add tags if any field provided (new structure)
    if tags_pathology or tags_modality or tags_type:
        dataset["tags"] = Tags(
            pathology=tags_pathology,
            modality=tags_modality,
            type=tags_type,
        )

    # Add clinical if any field provided (legacy - deprecated, use tags instead)
    if is_clinical is not None or clinical_purpose is not None:
        dataset["clinical"] = Clinical(
            is_clinical=is_clinical if is_clinical is not None else False,
            purpose=clinical_purpose,
        )

    # Add external links if any provided
    if source_url or osf_url or github_url or paper_url:
        dataset["external_links"] = ExternalLinks(
            source_url=source_url,
            osf_url=osf_url,
            github_url=github_url,
            paper_url=paper_url,
        )

    # Add repository stats if any provided
    if stars is not None or forks is not None or watchers is not None:
        dataset["repository_stats"] = RepositoryStats(
            stars=stars,
            forks=forks,
            watchers=watchers,
        )

    return dataset


# =============================================================================
# Record Schema (per-file, for loading)
# =============================================================================


class Storage(TypedDict):
    """Remote storage location details.

    Attributes
    ----------
    backend : {'s3', 'https', 'local', 'nemar'}
        Storage backend protocol. ``"nemar"`` is a non-fetchable marker
        for NEMAR-hosted datasets — see ``StorageAccessError`` for the
        out-of-band access paths (git-annex / nemar CLI / NEMAR API).
    base : str
        Base URI (e.g., "s3://openneuro.org/ds000001").
    raw_key : str
        Path relative to `base` to reach the file.
    version_id : str, optional
        S3 version ID for ``raw_key`` only, not its dependencies.
    version_ids : dict[str, str], optional
        S3 version IDs for dependencies, keyed by entries in ``dep_keys``.
    dep_keys : list[str]
        Paths relative to `base` for sidecar files (e.g., .json, .vhdr).
    annex_keys : dict[str, str], optional
        Sparse map ``relpath -> SHA-key`` populated at digest time for
        NEMAR records so the runtime can build the SHA-addressed S3 URI
        directly without a GitHub-pointer round-trip. Mutually exclusive
        with ``sidecar_inline`` for any given relpath.
    sidecar_inline : dict[str, str], optional
        Sparse map ``relpath -> UTF-8 text`` populated at digest time
        for small git-tracked NEMAR sidecars (TSV/JSON/README) so the
        runtime can write them directly to disk without a GitHub fetch.
        Mutually exclusive with ``annex_keys`` for any given relpath.

    """

    backend: Literal["s3", "https", "local", "nemar"]
    base: str
    raw_key: str
    dep_keys: list[str]
    version_id: NotRequired[str]
    version_ids: NotRequired[dict[str, str]]
    annex_keys: NotRequired[dict[str, str]]
    sidecar_inline: NotRequired[dict[str, str]]


class Entities(TypedDict, total=False):
    """BIDS entities parsed from the file path.

    Attributes
    ----------
    subject : str | None
        Subject label (e.g., "01").
    session : str | None
        Session label (e.g., "pre").
    task : str | None
        Task label (e.g., "rest").
    run : str | None
        Run label (e.g., "1" or "01").
    acquisition : str | None
        Acquisition label (e.g., "bipolar", "PSG").

    """

    subject: str | None
    session: str | None
    task: str | None
    run: str | None
    acquisition: str | None


class Record(TypedDict, total=False):
    """TypedDict schema for a Record document.

    Represents a single data file and its metadata. This structure is kept flat
    and minimal to ensure fast loading times when querying millions of records.

    Attributes
    ----------
    dataset : str
        Foreign key matching :attr:`Dataset.dataset_id`.
    data_name : str
        Unique name for the data item (e.g., "ds001_sub-01_task-rest").
    bidspath : str
        Legacy path identifier (e.g., "ds001/sub-01/eeg/...").
    bids_relpath : str
        Standard BIDS relative path (e.g., "sub-01/eeg/...").
    datatype : str
        BIDS datatype (e.g., "eeg").
    suffix : str
        Filename suffix (e.g., "eeg").
    extension : str
        File extension (e.g., ".vhdr").
    recording_modality : list[str] | None
        Modality of the recording.
    entities : Entities
        BIDS entities dict (subject, session, etc.).
    entities_mne : Entities
        BIDS entities sanitized for compatibility with MNE-Python (e.g. numeric numeric runs).
    storage : Storage
        Storage location details.
    ch_names : list[str] | None
        List of channel names.
    sampling_frequency : float | None
        Sampling rate in Hz.
    nchans : int | None
        Channel count.
    ntimes : int | None
        Number of time points.
    digested_at : str
        Timestamp of when this record was processed.
    montage_hash : str | None
        Foreign key into the ``montages`` collection, pointing at the BIDS
        ``*_electrodes.tsv`` layout this record was recorded with. ``None``
        when the dataset publishes no scalp electrode positions (e.g.
        iEEG depth-electrode datasets or MEG-only recordings).

    """

    dataset: str
    data_name: str
    bidspath: str
    bids_relpath: str
    datatype: str
    suffix: str
    extension: str
    recording_modality: list[str] | None
    entities: Entities
    entities_mne: Entities
    storage: Storage
    ch_names: list[str] | None
    sampling_frequency: float | None
    nchans: int | None
    ntimes: int | None
    duration_seconds: float | None
    digested_at: str
    montage_hash: str | None


class MontageChannel(TypedDict, total=False):
    """A single entry inside :attr:`Montage.channels`.

    BIDS ``electrodes.tsv`` requires ``name, x, y, z`` (in the coordinate
    system declared by the sibling ``coordsystem.json``). The optional
    columns are preserved as-is when present.

    A row of electrodes.tsv is measured and has no ``position_source``. An
    iEEG channel that names contacts without being a row (``POL A3``,
    ``A1-Ref``, bipolar ``A1-A2``) is derived from them by
    :mod:`eegdash.dataset.channel_positions`: ``position_source`` is
    ``"electrode_alias"`` or ``"bipolar_midpoint"``, ``contacts`` lists the
    contact names and ``contact_distance`` (a pair only) is their distance,
    in the coordinate units of the layout.
    """

    name: str
    x: float
    y: float
    z: float
    type: str
    material: str
    impedance: str
    position_source: str
    contacts: list[str]
    contact_distance: float


class Montage(TypedDict, total=False):
    """TypedDict schema for a Montage document (polymorphic by modality).

    A Montage captures the sensor layout used by one or more Records.
    Identical layouts (same channel names + same positions to 1 mm)
    collapse to a single document via :attr:`hash`; every Record that
    uses them carries the hash as a foreign key.

    **Modalities.** The collection is polymorphic — a :attr:`modality`
    tag discriminates between layouts. Coordinate semantics vary by
    modality, so viewers must branch on :attr:`modality` before
    interpreting :attr:`space_declared` / :attr:`units_declared`:

    - ``"eeg"``  — scalp electrodes on a fitted sphere.
    - ``"ieeg"`` — intracranial contacts in MRI / ACPC / MNI space.
    - ``"meg"``  — sensor helmet (device or head frame, both accepted).
    - ``"emg"``  — surface electrodes with body-landmark frames.
    - ``"nirs"`` — fNIRS optodes (sources + detectors).

    The document is populated during Phase 3 digestion by the
    per-modality extractors in ``scripts.ingestions._montage``. The
    provenance fields (``first_seen``, ``representative_dataset``,
    ``representative_subject``) are set by the admin bulk-upsert endpoint
    when a new hash is first inserted; subsequent upserts don't overwrite
    them.

    Attributes
    ----------
    hash : str
        16-char SHA1-prefix over sorted ``(modality, name, x_mm, y_mm,
        z_mm, type?)`` tuples. Stable under row-order changes and sub-mm
        jitter; modality is included so an EEG cap and a MEG helmet
        cannot alias by name + position.
    modality : str
        One of ``"eeg" | "ieeg" | "meg" | "emg" | "nirs"``.
    n_channels : int
        Number of channels with finite coordinates (rows with ``n/a``
        positions are excluded).
    space_declared : str | None
        Raw value of ``<modality>CoordinateSystem`` from the companion
        ``coordsystem.json`` (or the FIF-derived frame label for MEG:
        ``"device" | "head" | "mixed" | "unknown"``). Preserved even
        when known to be wrong — client-side viewers infer the actual
        space from the data.
    units_declared : str | None
        Raw value of ``<modality>CoordinateUnits``: ``"m" | "cm" | "mm"``
        (or ``"percent"`` for EMG body-landmark frames). Client-side
        viewers infer actual units from the fitted sphere radius.
    channels : list[MontageChannel]
        The full sensor list, preserving BIDS row order after ``n/a``
        drops.
    first_seen : str
        ISO 8601 timestamp of the first ingest that saw this hash.
    representative_dataset : str
        Dataset ID that first introduced this hash.
    representative_subject : str
        Subject ID within ``representative_dataset`` used to extract
        the canonical channel list.

    """

    hash: str
    modality: str
    n_channels: int
    space_declared: str | None
    units_declared: str | None
    channels: list[MontageChannel]
    first_seen: str
    representative_dataset: str
    representative_subject: str


def _sanitize_run_for_mne(value: Any) -> str | None:
    """Sanitize run value for MNE-BIDS (must be numeric or None)."""
    if value is None:
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        return value if value.isdigit() else None
    return None


# Headroom under MongoDB's 16 MB BSON document limit for the inline
# sidecar payload, leaving ~4 MB for the rest of the record.
_MAX_INLINE_TOTAL_BYTES = 12 * 1024 * 1024


# BIDS apex files that aren't in dep_keys but mne-bids / braindecode
# still expect to find on disk. The NEMAR digest pipeline inlines these
# into each record's storage.sidecar_inline, and the runtime reads them
# back via _fetch_nemar_root_metadata. Source of truth shared with
# eegdash/dataset/base.py:_NEMAR_ROOT_METADATA_FILES.
NEMAR_ROOT_METADATA_FILES: tuple[str, ...] = (
    "dataset_description.json",
    "participants.tsv",
    "participants.json",
    "README",
    "README.md",
    "CHANGES",
    "LICENSE",
    ".bidsignore",
)


def nemar_root_events_json(dep_keys: Iterable[str]) -> list[str]:
    """The dataset-root ``*_events.json`` of a NEMAR dataset document's ``dep_keys``.

    The only root files fetched beyond ``NEMAR_ROOT_METADATA_FILES``: their
    ``"Units": "ms"`` is inherited by every recording (ds004444). Root
    events.tsv and channels.tsv are not: they would relabel or retype recordings.
    """
    return [k for k in dep_keys if "/" not in k and k.endswith("_events.json")]


def create_record(
    *,
    dataset: str,
    storage_base: str,
    bids_relpath: str,
    subject: str | None = None,
    session: str | None = None,
    task: str | None = None,
    run: str | None = None,
    acquisition: str | None = None,
    dep_keys: list[str] | None = None,
    datatype: str = "eeg",
    suffix: str = "eeg",
    storage_backend: Literal["s3", "https", "local", "nemar"] = "s3",
    recording_modality: list[str] | None = None,
    ch_names: list[str] | None = None,
    sampling_frequency: float | None = None,
    nchans: int | None = None,
    ntimes: int | None = None,
    duration_seconds: float | None = None,
    digested_at: str | None = None,
    annex_keys: dict[str, str] | None = None,
    sidecar_inline: dict[str, str] | None = None,
) -> Record:
    """Create an EEGDash record.

    Helper to construct a valid :class:`Record` TypedDict.

    Parameters
    ----------
    dataset : str
        Dataset identifier (e.g., "ds000001").
    storage_base : str
        Remote storage base URI (e.g., "s3://openneuro.org/ds000001").
    bids_relpath : str
        BIDS-relative path to the raw file (e.g., "sub-01/eeg/sub-01_task-rest_eeg.vhdr").
    subject, session, task, run, acquisition : str, optional
        BIDS entities.
    dep_keys : list[str], optional
        Dependency paths relative to storage_base.
    datatype : str, default "eeg"
        BIDS datatype.
    suffix : str, default "eeg"
        BIDS suffix.
    storage_backend : {"s3", "https", "local"}, default "s3"
        Storage backend type.
    recording_modality : list[str], optional
        Recording modalities (e.g., ["eeg", "meg", "ieeg"]).
    digested_at : str, optional
        ISO 8601 timestamp. Defaults to current time.

    Returns
    -------
    Record
        A slim EEGDash record optimized for loading.

    Notes
    -----
    Clinical and paradigm info is stored at the Dataset level, not per-file.

    Examples
    --------
    >>> record = create_record(
    ...     dataset="ds000001",
    ...     storage_base="s3://openneuro.org/ds000001",
    ...     bids_relpath="sub-01/eeg/sub-01_task-rest_eeg.vhdr",
    ...     subject="01",
    ...     task="rest",
    ... )

    """
    if not dataset:
        raise ValueError("dataset is required")
    if not storage_base:
        raise ValueError("storage_base is required")
    if not bids_relpath:
        raise ValueError("bids_relpath is required")

    dep_keys = dep_keys or []
    extension = PurePosixPath(bids_relpath).suffix

    entities: Entities = {
        "subject": subject,
        "session": session,
        "task": task,
        "run": run,
        "acquisition": acquisition,
    }

    entities_mne: Entities = dict(entities)  # type: ignore[assignment]
    entities_mne["run"] = _sanitize_run_for_mne(run)

    storage_block: dict[str, Any] = {
        "backend": storage_backend,
        "base": storage_base.rstrip("/"),
        "raw_key": bids_relpath,
        "dep_keys": dep_keys,
    }
    if annex_keys and sidecar_inline:
        # Mutually exclusive: a single relpath is either annex-managed
        # (binary on S3) or directly committed to git (text inline),
        # never both. Surface the violation at write time.
        overlap = annex_keys.keys() & sidecar_inline.keys()
        if overlap:
            raise ValueError(
                f"annex_keys and sidecar_inline overlap on {sorted(overlap)} "
                f"for dataset={dataset!r}; each relpath must be in at most one map"
            )
    if annex_keys:
        storage_block["annex_keys"] = dict(annex_keys)
    if sidecar_inline:
        # Headroom under MongoDB's 16 MB BSON document limit, leaving
        # room for the rest of the record (entities, ch_names, etc.).
        total_inline_bytes = sum(
            len(v.encode("utf-8")) for v in sidecar_inline.values()
        )
        if total_inline_bytes > _MAX_INLINE_TOTAL_BYTES:
            raise ValueError(
                f"sidecar_inline payload for dataset={dataset!r} is "
                f"{total_inline_bytes} bytes (> {_MAX_INLINE_TOTAL_BYTES}); "
                "drop oversized entries and let the runtime fetch them on demand"
            )
        storage_block["sidecar_inline"] = dict(sidecar_inline)

    return Record(
        dataset=dataset,
        data_name=f"{dataset}_{PurePosixPath(bids_relpath).name}",
        bidspath=f"{dataset}/{bids_relpath}",
        bids_relpath=bids_relpath,
        datatype=datatype,
        suffix=suffix,
        extension=extension,
        recording_modality=recording_modality or [datatype],
        entities=entities,
        entities_mne=entities_mne,
        storage=storage_block,  # type: ignore[arg-type]
        ch_names=ch_names,
        sampling_frequency=sampling_frequency,
        nchans=nchans,
        ntimes=ntimes,
        duration_seconds=duration_seconds,
        digested_at=digested_at
        or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )


def validate_record(record: dict[str, Any]) -> list[str]:
    """Validate a record has required fields. Returns list of errors.

    Notes
    -----
    - `bids_relpath` is the canonical unique identifier for records
    - `bidspath` is a computed field (dataset + "/" + bids_relpath) and not strictly required
    - `storage.raw_key` always equals `bids_relpath` when created via `create_record`

    """
    errors: list[str] = []

    if not record.get("dataset"):
        errors.append("missing: dataset")
    if not record.get("bids_relpath"):
        errors.append("missing: bids_relpath")
    # Note: bidspath is optional - it's computed from (dataset + "/" + bids_relpath)
    # and maintained for backwards compatibility

    storage = record.get("storage")
    if not storage:
        errors.append("missing: storage")
    elif not storage.get("base"):
        errors.append("missing: storage.base")

    return errors


def validate_dataset(dataset: dict[str, Any]) -> list[str]:
    """Validate a dataset has required fields. Returns list of errors."""
    errors: list[str] = []

    if not dataset.get("dataset_id"):
        errors.append("missing: dataset_id")

    return errors
