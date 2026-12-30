# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Unit tests for offline citation and license notice preview/export."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import eegdash
from braindecode.datasets import BaseConcatDataset
from braindecode.datasets.base import RawDataset
from eegdash.corpus import EEGDashCorpus
from eegdash.corpus_store import (
    COMMERCIAL_LICENCES,
    NOT_COMMERCIAL_LICENCES,
    ZarrCorpusDataset,
    ZarrCorpusMetadata,
    ZarrFileEntry,
    ZarrFileList,
)
from eegdash.dataset import (
    CitationExportResult,
    CitationNoticeReport,
    CorpusNotice,
    EEGDashDataset,
    assess_license,
    export_citations,
    preview_notices,
)
from eegdash.dataset.base import EEGDashRaw
from eegdash.schemas import create_dataset, create_record


def _make_record(
    dataset: str,
    subject: str = "01",
    *,
    version: str | None = None,
    extra: dict | None = None,
) -> dict:
    rec = create_record(
        dataset=dataset,
        storage_base=f"/tmp/offline/{dataset}",
        storage_backend="local",
        bids_relpath=f"sub-{subject}/eeg/sub-{subject}_task-rest_eeg.edf",
        subject=subject,
        task="rest",
        ntimes=1000,
    )
    if version is not None:
        rec["version"] = version
    if extra:
        rec.update(extra)
    return rec


def _make_concat_dataset(tmp_path: Path, records: list[dict]) -> EEGDashDataset:
    return EEGDashDataset(
        cache_dir=tmp_path,
        records=records,
        download=False,
        _suppress_comp_warning=True,
    )


# ---------------------------------------------------------------------------
# 1. Repeated recordings of the same study + version
# ---------------------------------------------------------------------------


def test_repeated_recordings_deduplicated_with_recording_count(tmp_path: Path):
    """Repeated recordings of the same (dataset_id, version) collapse into one notice."""
    records = [
        _make_record("ds000117", subject="01"),
        _make_record("ds000117", subject="02"),
        _make_record("ds000117", subject="03"),
    ]
    ds = _make_concat_dataset(tmp_path, records)

    report = preview_notices(ds)

    assert len(report.datasets) == 1
    entry = report.datasets[0]
    assert entry.dataset_id == "ds000117"
    assert entry.version == "1.1.0"
    assert entry.stable_source_id == "ds000117@1.1.0"
    assert entry.dataset_doi == "10.18112/openneuro.ds000117.v1.1.0"
    assert entry.recording_count == 3
    assert report.summary["n_datasets"] == 1
    assert report.summary["n_recordings"] == 3

    # Also collapses when one record omits the version (inheriting it from the
    # catalog DOI) and a later record supplies the matching version plus extra
    # metadata (authors, data_papers) — later bucket metadata MUST be preserved.
    mixed = [
        _make_record("ds000117", subject="01"),
        _make_record(
            "ds000117",
            subject="02",
            version="1.1.0",
            extra={
                "authors": ["Wakeman", "Henson"],
                "data_papers": ["10.1038/sdata.2015.1"],
            },
        ),
    ]
    mixed_report = preview_notices(mixed)
    assert len(mixed_report.datasets) == 1
    assert mixed_report.datasets[0].recording_count == 2
    assert mixed_report.datasets[0].authors == ("Wakeman", "Henson")
    assert mixed_report.datasets[0].data_papers.status == "resolved"
    assert mixed_report.datasets[0].data_papers.dois == ("10.1038/sdata.2015.1",)

    # Case-variant IDs (DS000117 vs ds000117) and v-prefixed versions (v1.1.0 vs 1.1.0)
    # deduplicate cleanly while preserving canonical catalog casing.
    variant_report = preview_notices(["DS000117", "ds000117@v1.1.0", "ds000117@1.1.0"])
    assert len(variant_report.datasets) == 1
    assert variant_report.datasets[0].dataset_id == "ds000117"
    assert variant_report.datasets[0].version == "1.1.0"
    assert variant_report.datasets[0].stable_source_id == "ds000117@1.1.0"


# ---------------------------------------------------------------------------
# 2. Two distinct versions of the same study
# ---------------------------------------------------------------------------


def test_two_distinct_versions_kept_separate():
    """Two distinct versions of the same study remain separate in preview, JSON, and BibTeX."""
    records = [
        _make_record(
            "ds000117",
            subject="01",
            version="1.0.0",
            extra={"dataset_doi": "10.18112/openneuro.ds000117.v1.0.0"},
        ),
        _make_record(
            "ds000117",
            subject="02",
            version="1.0.0",
            extra={"dataset_doi": "10.18112/openneuro.ds000117.v1.0.0"},
        ),
        _make_record("ds000117", subject="03", version="1.1.0"),
    ]

    report = preview_notices(records)

    assert [(d.dataset_id, d.version, d.recording_count) for d in report.datasets] == [
        ("ds000117", "1.0.0", 2),
        ("ds000117", "1.1.0", 1),
    ]
    assert report.datasets[0].dataset_doi == "10.18112/openneuro.ds000117.v1.0.0"
    assert report.datasets[1].dataset_doi == "10.18112/openneuro.ds000117.v1.1.0"

    bib = report.to_bibtex(include_software=False)
    assert "@dataset{ds000117_v1_0_0," in bib
    assert "@dataset{ds000117_v1_1_0," in bib

    # Version differing from catalog DOI does not silently borrow the wrong version's DOI.
    mismatched = preview_notices([("ds000117", "0.9.0"), ("ds000117", "1.1.0")])
    by_ver = {d.version: d for d in mismatched.datasets}
    assert by_ver["0.9.0"].dataset_doi is None
    assert by_ver["0.9.0"].stable_source_id == "ds000117@0.9.0"
    assert any("Catalog DOI" in n for n in by_ver["0.9.0"].notices)
    assert by_ver["1.1.0"].dataset_doi == "10.18112/openneuro.ds000117.v1.1.0"


# ---------------------------------------------------------------------------
# 3. Filtered-out study excluded from preview, notices, and BibTeX
# ---------------------------------------------------------------------------


def test_filtered_out_study_excluded(tmp_path: Path):
    """Studies excluded after filtering never appear in preview, JSON, or BibTeX."""
    rec_keep = _make_record("ds000117", subject="01")
    rec_drop = _make_record("ds000248", subject="01")

    full = BaseConcatDataset(
        [
            EEGDashRaw(rec_keep, str(tmp_path)),
            EEGDashRaw(rec_drop, str(tmp_path)),
        ]
    )
    retained = BaseConcatDataset(
        [ds for ds in full.datasets if ds.record["dataset"] != "ds000248"]
    )

    report = preview_notices(retained)

    assert [d.dataset_id for d in report.datasets] == ["ds000117"]
    assert "ds000248" not in report.format_preview()
    assert "ds000248" not in report.to_json()
    assert "ds000248" not in report.to_bibtex()

    # Empty filtered collection produces zero retained datasets.
    empty_report = preview_notices([])
    assert empty_report.datasets == ()
    assert empty_report.summary["n_datasets"] == 0
    assert empty_report.summary["n_recordings"] == 0
    assert empty_report.to_bibtex(include_software=False) == ""


# ---------------------------------------------------------------------------
# 4. Absent vs empty paper metadata & strict paper-type separation
# ---------------------------------------------------------------------------


def test_paper_metadata_absent_vs_empty_and_strict_separation(tmp_path: Path):
    """Distinguish unresolved (absent) vs none_listed (explicitly empty) and keep DOI types separate."""
    ds_absent = create_dataset(dataset_id="ds000117")  # associated_paper_doi=None
    ds_empty = {
        "dataset_id": "ds000248",
        "associated_paper_doi": "",
        "citing_papers": [],
        "nemar_citation_count": 0,
    }
    ds_resolved = {
        "dataset_id": "ds001785",
        "dataset_doi": "10.18112/openneuro.ds001785.v1.1.1",
        # Include the dataset DOI in data_papers to verify it is stripped and never conflated!
        "data_papers": [
            "10.18112/openneuro.ds001785.v1.1.1",
            {
                "doi": "https://doi.org/10.1038/s41467-019-12345-6",
                "title": "Perceptual consciousness study",
                "authors": [{"given": "Michael", "family": "Pereira"}],
                "journal": "Nature Communications",
                "year": 2019,
            },
        ],
        "citing_papers": ["10.1016/j.neuroimage.2022.118999"],
    }

    report = preview_notices([ds_absent, ds_empty, ds_resolved])
    by_id = {d.dataset_id: d for d in report.datasets}

    # Absent paper metadata -> unresolved
    assert by_id["ds000117"].data_papers.status == "unresolved"
    assert by_id["ds000117"].data_papers.count is None
    assert by_id["ds000117"].data_papers.dois == ()
    # CSV has nemar_citation_count=77.0 for ds000117 -> citing_papers is resolved, NOT data_papers!
    assert by_id["ds000117"].citing_papers.status == "resolved"
    assert by_id["ds000117"].citing_papers.count == 77

    # Explicitly empty paper metadata -> none_listed
    assert by_id["ds000248"].data_papers.status == "none_listed"
    assert by_id["ds000248"].data_papers.count == 0
    assert by_id["ds000248"].citing_papers.status == "none_listed"
    assert by_id["ds000248"].citing_papers.count == 0

    # Resolved: dataset DOI, data paper DOI, and citing paper DOI stay strictly separate
    d3 = by_id["ds001785"]
    assert d3.dataset_doi == "10.18112/openneuro.ds001785.v1.1.1"
    assert d3.data_papers.status == "resolved"
    assert d3.data_papers.dois == ("10.1038/s41467-019-12345-6",)
    assert d3.citing_papers.status == "resolved"
    assert d3.citing_papers.dois == ("10.1016/j.neuroimage.2022.118999",)
    assert d3.citing_papers.count == 2  # max(len(dois)=1, csv nemar_citation_count=2)

    # BibTeX includes @dataset and @article for data paper, NEVER citing paper!
    bib = report.to_bibtex(include_software=False)
    assert "@article{ds001785_v1_1_1_paper_1," in bib
    assert "10.1038/s41467-019-12345-6" in bib
    assert "10.1016/j.neuroimage.2022.118999" not in bib

    # Offline NEMAR citations file enrichment (wrapped dict + empty list + sequence format)
    nemar_file = tmp_path / "nemar_citations.json"
    nemar_file.write_text(
        json.dumps(
            {
                "datasets": {
                    "ds000117": {
                        "data_papers": ["10.1038/sdata.2015.1"],
                        "citing_papers": [{"doi": "10.1101/2024.01.01.000001"}],
                        "citation_count": 10,
                    },
                    "ds000246": {"data_papers": [], "citing_papers": []},
                }
            }
        ),
        encoding="utf-8",
    )
    enriched = preview_notices(
        ["ds000117", "ds000246", "EEG2025r10"], nemar_citations=nemar_file
    )
    eby = {d.dataset_id: d for d in enriched.datasets}
    assert eby["ds000117"].data_papers.status == "resolved"
    assert eby["ds000117"].data_papers.dois == ("10.1038/sdata.2015.1",)
    assert eby["ds000117"].citing_papers.dois == ("10.1101/2024.01.01.000001",)
    assert eby["ds000246"].data_papers.status == "none_listed"
    assert eby["EEG2025r10"].data_papers.status == "unresolved"
    assert eby["EEG2025r10"].citing_papers.status == "unresolved"

    # Sequence-of-rows NEMAR citations input (with non-mapping / blank rows ignored)
    seq_enriched = preview_notices(
        ["ds000117"],
        nemar_citations=[
            {
                "dataset_id": "ds000117",
                "doi": "10.1038/sdata.2015.1",
                "title": "Wakeman & Henson",
            },
            {
                "dataset_id": "ds000117",
                "doi": "10.1038/sdata.2015.1",
                "title": "Duplicate entry",
            },
            {"title": "missing dataset_id"},
            "ignored-non-mapping",  # type: ignore[list-item]
        ],
    )
    assert seq_enriched.datasets[0].data_papers.dois == ("10.1038/sdata.2015.1",)
    assert len(seq_enriched.datasets[0].data_papers.entries) == 1

    # Direct list value in nemar_citations mapping (including explicitly empty list)
    # plus mapping with only citing_papers (no data_papers field -> unresolved data_papers)
    list_enriched = preview_notices(
        ["ds000117", "ds000248", "ds000246"],
        nemar_citations={
            "ds000117": ["10.1038/sdata.2015.1"],
            "ds000248": [],
            "ds000246": {"citing_papers": ["10.1101/2025.01.01.000002"]},
        },
    )
    lby = {d.dataset_id: d for d in list_enriched.datasets}
    assert lby["ds000117"].data_papers.status == "resolved"
    assert lby["ds000248"].data_papers.status == "none_listed"
    assert lby["ds000246"].data_papers.status == "unresolved"
    assert lby["ds000246"].citing_papers.dois == ("10.1101/2025.01.01.000002",)

    # Paper items edge cases: title-only paper without DOI/URL, mapping matching
    # dataset_doi skipped, empty mapping skipped, non-numeric citation count ignored.
    edge_papers = preview_notices(
        [
            {
                "dataset": "custom_paper_edge",
                "dataset_doi": "10.1234/dataset.v1",
                "data_papers": [
                    {"doi": "10.1234/dataset.v1", "title": "Self DOI skipped"},
                    {"title": "Preprint without DOI or URL"},
                    {},
                    123,
                ],
                "nemar_citation_count": "not-a-number",
            }
        ],
        summary_csv=None,
    )
    ep = edge_papers.datasets[0]
    assert ep.data_papers.status == "resolved"
    assert ep.data_papers.dois == ()
    assert len(ep.data_papers.entries) == 1
    assert ep.citing_papers.status == "unresolved"
    edge_bib = edge_papers.to_bibtex(include_software=False)
    assert "Preprint without DOI or URL" in edge_bib
    assert "Self DOI skipped" not in edge_bib


# ---------------------------------------------------------------------------
# 5. Unknown / missing / unclear / restricted license flagging & corpus tier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "raw_license",
        "expected_spdx",
        "expected_tier",
        "expected_review",
        "expected_reason",
    ),
    [
        ("CC0", "CC0-1.0", "commercial", False, None),
        ("CC BY 4.0", "CC-BY-4.0", "commercial", False, None),
        (
            "CC-BY-SA 4.0",
            "CC-BY-SA-4.0",
            "commercial",
            True,
            "share_alike_or_copyleft_redistribution",
        ),
        (
            "CC-BY-NC-4.0",
            "CC-BY-NC-4.0",
            "non_commercial_or_copyleft",
            True,
            "non_commercial_restriction",
        ),
        (
            "CC-BY-NC-SA 4.0",
            "CC-BY-NC-SA-4.0",
            "non_commercial_or_copyleft",
            True,
            "non_commercial_restriction",
        ),
        ("CC-BY-ND-4.0", "CC-BY-ND-4.0", "unknown", True, "no_derivatives_restriction"),
        (
            "CC-BY-NC-ND-4.0",
            "CC-BY-NC-ND-4.0",
            "unknown",
            True,
            "no_derivatives_restriction",
        ),
        (
            "GPL-3.0",
            "GPL-3.0",
            "non_commercial_or_copyleft",
            True,
            "share_alike_or_copyleft_redistribution",
        ),
        ("ODC-By-1.0", "ODC-By-1.0", "unknown", False, None),
        (
            "ODbL v1.0",
            "ODbL-1.0",
            "unknown",
            True,
            "share_alike_or_copyleft_redistribution",
        ),
        (None, None, "unknown", True, "missing_or_unknown_license"),
        ("", None, "unknown", True, "missing_or_unknown_license"),
        ("Unknown", None, "unknown", True, "missing_or_unknown_license"),
        ("Creative commons", None, "unknown", True, "unclear_or_custom_license"),
        (
            "Non-commercial research use",
            None,
            "unknown",
            True,
            "non_commercial_restriction",
        ),
        (
            "Custom no-derivatives terms",
            None,
            "unknown",
            True,
            "no_derivatives_restriction",
        ),
    ],
)
def test_license_assessment_and_review_flags(
    raw_license, expected_spdx, expected_tier, expected_review, expected_reason
):
    """License assessment reuses corpus_store tiers and flags ambiguous/restricted terms."""
    info = assess_license(raw_license)
    assert info.spdx == expected_spdx
    assert info.commercial_tier == expected_tier
    assert info.needs_review is expected_review
    if expected_reason is not None:
        assert expected_reason in info.review_reasons
    else:
        assert info.review_reasons == ()

    # Verify strict alignment with corpus_store constants (single source of truth).
    if expected_spdx in COMMERCIAL_LICENCES:
        assert info.commercial_tier == "commercial"
    elif expected_spdx in NOT_COMMERCIAL_LICENCES:
        assert info.commercial_tier == "non_commercial_or_copyleft"


def test_real_csv_unknown_and_unclear_licenses_flagged():
    """Real dataset_summary.csv rows with missing/unclear licenses are flagged for review."""
    report = preview_notices(["nm000147", "ds001971", "ds000117"])
    by_id = {d.dataset_id: d for d in report.datasets}

    # nm000147 has empty license in dataset_summary.csv
    assert by_id["nm000147"].needs_review is True
    assert "missing_or_unknown_license" in by_id["nm000147"].review_reasons

    # ds001971 has "Creative commons" in dataset_summary.csv
    assert by_id["ds001971"].needs_review is True
    assert "unclear_or_custom_license" in by_id["ds001971"].review_reasons

    # ds000117 is CC0
    assert by_id["ds000117"].needs_review is False
    assert report.needs_review is True
    assert {d.dataset_id for d in report.datasets_needing_review} == {
        "nm000147",
        "ds001971",
    }
    assert report.summary["n_needs_review"] == 2
    assert "REVIEW:" in report.format_preview()


# ---------------------------------------------------------------------------
# 6. Missing / invalid DOI fallback to stable source ID
# ---------------------------------------------------------------------------


def test_missing_or_invalid_doi_falls_back_to_stable_source_id():
    """Missing or invalid DOIs fall back to dataset_id[@version] and archive/source URLs."""
    report = preview_notices(
        [
            "EEG2025r10",  # real CSV row with empty DOI
            "nm000147",  # real CSV row with empty DOI and NEMAR archive link
            {
                "dataset": "custom_study",
                "version": "2.0",
                "doi": "mockDOI",  # invalid DOI rejected
                "source": "zenodo",
                "source_url": "https://zenodo.org/records/123456",
                "license": "CC-BY-4.0",
                "authors": "Jane Doe and John Smith",
            },
        ]
    )
    by_id = {d.dataset_id: d for d in report.datasets}

    assert by_id["EEG2025r10"].dataset_doi is None
    assert by_id["EEG2025r10"].stable_source_id == "EEG2025r10"
    assert by_id["nm000147"].dataset_doi is None
    assert by_id["nm000147"].primary_url == "https://nemar.org/dataset/nm000147"

    custom = by_id["custom_study"]
    assert custom.dataset_doi is None
    assert custom.stable_source_id == "custom_study@2.0"
    assert custom.primary_url == "https://zenodo.org/records/123456"
    assert custom.authors == ("Jane Doe", "John Smith")
    assert custom.archive_label == "Zenodo"

    bib = report.to_bibtex(include_software=False)
    assert "howpublished = {Source ID: custom\\_study@2.0}," in bib
    assert "url = {https://zenodo.org/records/123456}," in bib
    assert "mockDOI" not in bib
    assert report.summary["n_missing_doi"] == 3


# ---------------------------------------------------------------------------
# 7. Source data vs converted Corpus vs EEGDash client software separation
# ---------------------------------------------------------------------------


def test_source_vs_corpus_vs_software_separation(tmp_path: Path):
    """Source data, converted corpus, and client software stay strictly distinct."""
    file_list = ZarrFileList(
        corpus_id="eegdash-corpus-reve-v0",
        files=(
            ZarrFileEntry("zarr.json", 10, "a" * 64),
            ZarrFileEntry("0/c/0", 100, "b" * 64, "0", "nm000338", "CC0-1.0"),
            # First entry for nm000250 omits licence; later entry sets CC-BY-4.0.
            ZarrFileEntry("1/meta.json", 20, "e" * 64, "1", "nm000250", None),
            ZarrFileEntry("1/c/0", 200, "c" * 64, "1", "nm000250", "CC-BY-4.0"),
            ZarrFileEntry("2/c/0", 300, "d" * 64, "2", "nm000267", "GPL-3.0"),
        ),
    )

    report = preview_notices(file_list)

    # Layer 1: source data
    assert [d.dataset_id for d in report.datasets] == [
        "nm000250",
        "nm000267",
        "nm000338",
    ]
    assert report.datasets[0].license.spdx == "CC-BY-4.0"
    # Layer 2: converted corpus (reuses corpus_store.licence_terms & tier_licences)
    assert report.corpus is not None
    assert report.corpus.corpus_id == "eegdash-corpus-reve-v0"
    assert report.corpus.accept_licences_required is True
    assert "Nothing is relicensed" in (report.corpus.licence_terms_summary or "")
    assert report.check_licence_tier("commercial") == {"CC0-1.0", "CC-BY-4.0"}
    # Layer 3: client software
    assert report.software.package == "eegdash"
    assert report.software.license == "BSD-3-Clause"
    assert report.software.version == eegdash.__version__

    payload = report.to_dict()
    assert set(payload.keys()) >= {
        "schema_version",
        "summary",
        "source_data",
        "converted_corpus",
        "client_software",
        "notices",
    }
    assert payload["converted_corpus"]["corpus_id"] == "eegdash-corpus-reve-v0"
    assert payload["client_software"]["license"] == "BSD-3-Clause"

    bib = report.to_bibtex()
    assert "@dataset{nm000338," in bib
    assert "@misc{corpus_eegdash_corpus_reve_v0," in bib
    assert "@software{eegdash_" in bib
    assert "Converted corpus: eegdash-corpus-reve-v0" in str(report)

    # Also test ZarrCorpusMetadata, ZarrCorpusDataset, and EEGDashCorpus inputs.
    meta_obj = object.__new__(ZarrCorpusMetadata)
    meta_obj.path = tmp_path / "demo.zarr"
    meta_obj._attrs = {
        "datasets": ["ds000117", "nm000250"],
        "licences": {"ds000117": "CC0-1.0", "nm000250": "CC-BY-4.0"},
    }
    meta_report = preview_notices(meta_obj)
    assert meta_report.corpus is not None
    assert meta_report.corpus.corpus_id == "demo"
    assert [d.dataset_id for d in meta_report.datasets] == ["ds000117", "nm000250"]

    zarr_ds = ZarrCorpusDataset(
        tmp_path / "demo.zarr",
        [{"bucket": 0, "dataset": "ds000117", "n_samples": 4, "n_chans": 32}],
        sd_floor=1e-6,
        clip=15.0,
    )
    zds_report = preview_notices(zarr_ds)
    assert zds_report.corpus is not None
    assert [d.dataset_id for d in zds_report.datasets] == ["ds000117"]
    assert "Converted corpus: demo" in zds_report.format_preview()

    corpus_obj = EEGDashCorpus(
        pd.DataFrame(
            [
                {"dataset_id": "ds000117", "licence": "CC0-1.0"},
                {"dataset_id": "nm000250", "licence": ""},
            ]
        ),
        cache_dir=tmp_path,
        name="custom-mini-corpus",
    )
    corpus_report = preview_notices(corpus_obj)
    assert corpus_report.corpus is not None
    assert corpus_report.corpus.corpus_id == "custom-mini-corpus"
    assert [d.dataset_id for d in corpus_report.datasets] == ["ds000117", "nm000250"]

    # Corpus duck-type without a table attribute still builds cleanly.
    plain_corpus = SimpleNamespace(
        ids=["ds000117"], name=None, download_zarr=lambda: None
    )
    plain_report = preview_notices(plain_corpus)
    assert plain_report.corpus is not None
    assert plain_report.corpus.corpus_id == "custom-corpus"

    # Explicit corpus override (CorpusNotice and mapping)
    explicit_report = preview_notices(
        ["ds000117"],
        corpus={"corpus_id": "tagged-corpus", "licence_tier": "commercial"},
    )
    assert explicit_report.corpus is not None
    assert explicit_report.corpus.corpus_id == "tagged-corpus"
    assert explicit_report.corpus.licence_tier == "commercial"

    notice_obj = CorpusNotice(corpus_id="direct-corpus")
    assert preview_notices(["ds000117"], corpus=notice_obj).corpus == notice_obj


# ---------------------------------------------------------------------------
# 8. Offline round-trip export (JSON notices + BibTeX) against real CSV rows
# ---------------------------------------------------------------------------


def test_offline_round_trip_export_against_real_csv(tmp_path: Path):
    """Export notices.json and citations.bib offline and verify complete round-trip."""
    result = export_citations(
        [
            "ds000117",
            "ds000248",
            "EEG2025r1",
            "nm000147",
        ],
        output_dir=tmp_path / "credits",
        metadata=[
            {
                "dataset_id": "ds000117",
                "authors": ["Daniel Wakeman", "Richard Henson"],
                "associated_paper_doi": "10.1038/sdata.2015.1",
            }
        ],
    )

    assert isinstance(result, CitationExportResult)
    assert isinstance(result.report, CitationNoticeReport)
    assert result.json_path == tmp_path / "credits" / "notices.json"
    assert result.bibtex_path == tmp_path / "credits" / "citations.bib"
    assert result.json_path.is_file()
    assert result.bibtex_path.is_file()

    # Validate JSON structure and real CSV metadata
    loaded = json.loads(result.json_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "1.0"
    assert loaded["summary"]["n_datasets"] == 4
    assert loaded["converted_corpus"] is None
    assert loaded["client_software"]["package"] == "eegdash"

    by_id = {d["dataset_id"]: d for d in loaded["source_data"]}
    assert by_id["ds000117"]["dataset_doi"] == "10.18112/openneuro.ds000117.v1.1.0"
    assert by_id["ds000117"]["authors"] == ["Daniel Wakeman", "Richard Henson"]
    assert by_id["ds000117"]["data_papers"]["status"] == "resolved"
    assert by_id["ds000248"]["title"] == "MNE-Sample-Data"
    assert by_id["EEG2025r1"]["license"]["spdx"] == "CC-BY-SA-4.0"
    assert by_id["EEG2025r1"]["needs_review"] is True
    assert by_id["nm000147"]["needs_review"] is True

    # Validate BibTeX syntax: balanced braces and expected entry blocks
    bib_text = result.bibtex_path.read_text(encoding="utf-8")
    assert bib_text.count("{") == bib_text.count("}")
    assert "@dataset{ds000117_v1_1_0," in bib_text
    assert "@misc{ds000117_v1_1_0_paper_1," in bib_text
    assert "@dataset{ds000248_v1_2_4," in bib_text
    assert "@dataset{EEG2025r1_v1_0_1," in bib_text
    assert "@dataset{nm000147," in bib_text
    assert "@software{eegdash_" in bib_text

    # Passing an existing CitationNoticeReport directly and exporting only one file
    json_only = export_citations(result.report, json_path=tmp_path / "only.json")
    assert json_only.json_path == tmp_path / "only.json"
    assert json_only.bibtex_path is None
    assert json_only.json_path.is_file()

    bib_only = export_citations(
        result.report,
        bibtex_path=tmp_path / "only.bib",
        include_data_papers=False,
        include_software=False,
    )
    assert bib_only.json_path is None
    assert bib_only.bibtex_path is not None
    assert "@software{" not in bib_only.bibtex_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Additional coverage: inputs, escaping, validation, top-level lazy imports
# ---------------------------------------------------------------------------


def test_top_level_lazy_exports_and_input_variants(tmp_path: Path):
    """Test top-level eegdash lazy exports, BaseDataset description, and spec parsing."""
    assert eegdash.preview_notices is preview_notices
    assert eegdash.export_citations is export_citations

    # Spec string with @version, tuple of two dataset IDs, and BaseDataset with description
    spec_report = preview_notices(("ds000117@1.1.0", "ds000248"))
    assert [d.dataset_id for d in spec_report.datasets] == ["ds000117", "ds000248"]

    # Single string and single mapping
    single_str = preview_notices("ds000117")
    assert len(single_str.datasets) == 1
    single_map = preview_notices(
        {
            "dataset": "my-study@3.0",
            "title": "A & B {study} 100% #1_test\\x $5 x^2 ~10",
            "doi": "10.1234/bad{brace}doi",  # braces in DOI must be rejected
            "authors": [{"name": "Alice"}, "Bob", "Alice"],
            "year": 2025,
            "external_links": {"source_url": "https://example.org/study/{id}\n?q=a b"},
            "license": "MIT",
        },
        summary_csv=None,
    )
    d = single_map.datasets[0]
    assert d.dataset_id == "my-study"
    assert d.version == "3.0"
    assert d.dataset_doi is None
    assert d.authors == ("Alice", "Bob")
    assert d.year == 2025
    bib = single_map.to_bibtex(include_software=False)
    assert r"\&" in bib
    assert r"\%" in bib
    assert r"\#" in bib
    assert r"\_" in bib
    assert r"\$" in bib
    assert r"\textasciicircum " in bib
    assert r"\textasciitilde " in bib
    assert "https://example.org/study/%7Bid%7D?q=a%20b" in bib
    assert "bad{brace}doi" not in bib
    assert bib.count("{") == bib.count("}")

    # Braindecode RawDataset (description-only, no .record)
    bds = RawDataset(
        None, description=pd.Series({"dataset": "ds000248", "version": "1.2.4"})
    )
    bds_report = preview_notices(bds)
    assert bds_report.datasets[0].dataset_id == "ds000248"
    assert bds_report.datasets[0].recording_count == 1

    # Duplicate sanitized BibTeX keys get unique suffixes
    dup_bib = preview_notices(["study-a", "study_a"], summary_csv=None).to_bibtex(
        include_software=False
    )
    assert "@dataset{study_a," in dup_bib
    assert "@dataset{study_a_2," in dup_bib

    # Metadata dict keyed by dataset_id + nonexistent summary_csv fallback
    # + sequence metadata with ignored entries + author edge cases + merge upgrade
    meta_map_report = preview_notices(
        [
            {"dataset": "custom_x", "authors": "", "title": ""},
            {"dataset": "custom_x", "authors": ["", "Dr. Z"], "title": "Filled Title"},
        ],
        metadata={"custom_x": {"license": "CC0-1.0"}, "ignored": "not-a-dict"},  # type: ignore[dict-item]
        summary_csv=tmp_path / "does_not_exist.csv",
    )
    assert meta_map_report.datasets[0].title == "Filled Title"
    assert meta_map_report.datasets[0].authors == ("Dr. Z",)
    assert meta_map_report.datasets[0].primary_url is None

    # Sequence metadata skipping non-mappings & missing IDs, plus non-sequence authors
    seq_meta_report = preview_notices(
        ["custom_y"],
        metadata=[
            "not-a-mapping",  # type: ignore[list-item]
            {"title": "no id"},
            {"dataset_id": "custom_y", "authors": 999, "year": False},
        ],
        summary_csv=None,
    )
    assert seq_meta_report.datasets[0].authors == ()
    assert seq_meta_report.datasets[0].year is None

    # Summary CSV with a blank dataset row is skipped cleanly
    tiny_csv = tmp_path / "tiny.csv"
    tiny_csv.write_text("dataset,license,doi\n,CC0,\nds999999,CC0,\n", encoding="utf-8")
    tiny_report = preview_notices(["ds999999"], summary_csv=tiny_csv)
    assert tiny_report.datasets[0].license.spdx == "CC0-1.0"


def test_validation_errors():
    """Invalid inputs raise clear ValueError/TypeError exceptions."""
    with pytest.raises(ValueError, match="output_dir"):
        export_citations(["ds000117"])

    with pytest.raises(ValueError, match="cannot be empty"):
        preview_notices("")

    with pytest.raises(ValueError, match="Invalid dataset spec"):
        preview_notices("@1.0.0")

    with pytest.raises(ValueError, match="cannot be empty"):
        preview_notices([("   ", "1.0")])

    with pytest.raises(ValueError, match="dataset"):
        preview_notices({"title": "missing id"})

    with pytest.raises(TypeError, match="Unsupported citation source item"):
        preview_notices([SimpleNamespace(foo="bar")])

    with pytest.raises(TypeError, match="Unsupported citation source item"):
        preview_notices([SimpleNamespace(description={"subject": "01"})])

    with pytest.raises(TypeError, match="Unsupported citation source"):
        preview_notices(12345)

    with pytest.raises(TypeError, match="nemar_citations"):
        preview_notices(["ds000117"], nemar_citations=12345)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="corpus mapping"):
        preview_notices(["ds000117"], corpus={})

    with pytest.raises(TypeError, match="corpus must be"):
        preview_notices(["ds000117"], corpus=12345)  # type: ignore[arg-type]

    # Unknown license fails corpus_store.tier_licences check without guessing
    with pytest.raises(ValueError, match="unknown"):
        preview_notices(["nm000147"]).check_licence_tier("commercial")
