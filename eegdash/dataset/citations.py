# Authors: The EEGDash contributors.
# License: BSD-3-Clause
# Copyright the EEGDash contributors.

"""Preview and export citations and license notices for retained datasets.

A filtered analysis often retains only a subset of a collection or corpus.
This module inspects the exact retained datasets/recordings before or after
download, separates **source data**, **converted corpus** (when applicable),
and **EEGDash client software**, keeps dataset DOIs, associated data papers,
and citing papers strictly distinct, and exports machine-readable JSON notices
plus valid BibTeX offline.
"""

from __future__ import annotations

import csv
import json
import re
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from braindecode.datasets import BaseConcatDataset

from .. import __version__ as EEGDASH_VERSION
from ..corpus_store import (
    COMMERCIAL_LICENCES,
    NOT_COMMERCIAL_LICENCES,
    ZarrCorpusDataset,
    ZarrCorpusMetadata,
    ZarrFileEntry,
    ZarrFileList,
    licence_terms,
    tier_licences,
)
from ._source_inference import dataset_archive_links, infer_source_from_dataset_id
from .snapshot import PACKAGE_CSV_PATH

__all__ = [
    "CitationExportResult",
    "CitationNoticeReport",
    "CorpusNotice",
    "DatasetCitationNotice",
    "LicenseAssessment",
    "PaperReferences",
    "SoftwareNotice",
    "assess_license",
    "export_citations",
    "preview_notices",
]

PaperStatus = Literal["resolved", "none_listed", "unresolved"]
CommercialTier = Literal["commercial", "non_commercial_or_copyleft", "unknown"]

_SCHEMA_VERSION = "1.0"
_CORPUS_LICENCE_POLICY = (
    "A corpus has no licence of its own: each dataset keeps its own, "
    "and nothing is relicensed."
)
_CORPUS_REPO_URL = "https://github.com/eegdash/eegdash-corpus"
_EEGDASH_AUTHORS: tuple[str, ...] = (
    "Bruno Aristimunha",
    "Aviv Dotan",
    "Pierre Guetschel",
    "Aman Jaiswal",
    "Gal Ashkenazi",
    "Dung Truong",
    "Kuntal Kokate",
    "Amitrava Majumdar",
    "Oren Shriki",
    "Arnaud Delorme",
)

_DOI_REGEX = re.compile(r"^10\.\d{4,}/[^\s{}]+$")
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)
_DOI_VERSION_RE = re.compile(r"\.v(\d+(?:\.\d+)*)$", re.IGNORECASE)
_SEMVER_V_PREFIX_RE = re.compile(r"^[vV](\d+(?:\.\d+)*)$")
_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")
_KEY_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_]+")
_NON_COMMERCIAL_TEXT_RE = re.compile(r"(?:non[- ]?commercial|\bnc\b)", re.IGNORECASE)
_NO_DERIVATIVES_TEXT_RE = re.compile(r"(?:no[- ]?derivatives|\bnd\b)", re.IGNORECASE)

_SOURCE_LABELS: dict[str, str] = {
    "openneuro": "OpenNeuro",
    "nemar": "NEMAR",
    "gin": "GIN",
    "figshare": "Figshare",
    "zenodo": "Zenodo",
    "osf": "OSF",
    "scidb": "SciDB",
    "datarn": "DataRN",
}

_UNKNOWN_LICENSE_TOKENS = frozenset({"", "unknown", "none", "null", "n/a", "na", "nan"})

# Narrow, unambiguous mapping from observed catalog strings to canonical SPDX IDs.
# Anything ambiguous or custom (e.g. "Creative commons", "PD", "CC0 BY 4.0",
# "Non-commercial research use") is intentionally left unmapped and flagged for review.
_SPDX_ALIASES: dict[str, str] = {
    "CC0": "CC0-1.0",
    "CC0 1.0": "CC0-1.0",
    "CC0-1.0": "CC0-1.0",
    "CC0 1.0 UNIVERSAL": "CC0-1.0",
    "CC BY 4.0": "CC-BY-4.0",
    "CC-BY 4.0": "CC-BY-4.0",
    "CC-BY-4.0": "CC-BY-4.0",
    "CC BY-SA 4.0": "CC-BY-SA-4.0",
    "CC-BY-SA 4.0": "CC-BY-SA-4.0",
    "CC-BY-SA-4.0": "CC-BY-SA-4.0",
    "CC BY-NC 4.0": "CC-BY-NC-4.0",
    "CC-BY-NC 4.0": "CC-BY-NC-4.0",
    "CC-BY-NC-4.0": "CC-BY-NC-4.0",
    "CC BY-NC-SA 4.0": "CC-BY-NC-SA-4.0",
    "CC-BY-NC-SA 4.0": "CC-BY-NC-SA-4.0",
    "CC-BY-NC-SA-4.0": "CC-BY-NC-SA-4.0",
    "CC BY-ND 4.0": "CC-BY-ND-4.0",
    "CC-BY-ND 4.0": "CC-BY-ND-4.0",
    "CC-BY-ND-4.0": "CC-BY-ND-4.0",
    "CC BY-NC-ND 4.0": "CC-BY-NC-ND-4.0",
    "CC-BY-NC-ND 4.0": "CC-BY-NC-ND-4.0",
    "CC-BY-NC-ND-4.0": "CC-BY-NC-ND-4.0",
    "GPL-3.0": "GPL-3.0",
    "GPL-3.0-ONLY": "GPL-3.0",
    "GPL 3.0": "GPL-3.0",
    "ODC-BY-1.0": "ODC-By-1.0",
    "ODC-BY 1.0": "ODC-By-1.0",
    "OPEN DATA COMMONS ATTRIBUTION LICENSE V1.0": "ODC-By-1.0",
    "ODBL V1.0": "ODbL-1.0",
    "ODBL-1.0": "ODbL-1.0",
    "ODC-ODBL-1.0": "ODbL-1.0",
    "PDDL": "PDDL-1.0",
    "PDDL-1.0": "PDDL-1.0",
    "BSD-3-CLAUSE": "BSD-3-Clause",
    "MIT": "MIT",
    "APACHE-2.0": "Apache-2.0",
}

_SPDX_URLS: dict[str, str] = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
    "CC-BY-NC-SA-4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    "CC-BY-ND-4.0": "https://creativecommons.org/licenses/by-nd/4.0/",
    "CC-BY-NC-ND-4.0": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
    "GPL-3.0": "https://www.gnu.org/licenses/gpl-3.0.en.html",
    "ODC-By-1.0": "https://opendatacommons.org/licenses/by/1-0/",
    "ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/",
    "PDDL-1.0": "https://opendatacommons.org/licenses/pddl/1-0/",
    "BSD-3-Clause": "https://opensource.org/licenses/BSD-3-Clause",
    "MIT": "https://opensource.org/licenses/MIT",
    "Apache-2.0": "https://www.apache.org/licenses/LICENSE-2.0",
}

_SPDX_REDISTRIBUTION: dict[str, tuple[str, tuple[str, ...]]] = {
    "CC0-1.0": ("public_domain", ()),
    "PDDL-1.0": ("public_domain", ()),
    "CC-BY-4.0": ("attribution", ("attribution",)),
    "ODC-By-1.0": ("attribution", ("attribution",)),
    "BSD-3-Clause": ("attribution", ("attribution",)),
    "MIT": ("attribution", ("attribution",)),
    "Apache-2.0": ("attribution", ("attribution",)),
    "CC-BY-SA-4.0": ("share_alike", ("attribution", "share_alike")),
    "ODbL-1.0": ("share_alike", ("attribution", "share_alike")),
    "GPL-3.0": ("copyleft", ("attribution", "copyleft")),
    "CC-BY-NC-4.0": ("non_commercial", ("attribution", "non_commercial")),
    "CC-BY-NC-SA-4.0": (
        "non_commercial_share_alike",
        ("attribution", "non_commercial", "share_alike"),
    ),
    "CC-BY-ND-4.0": ("no_derivatives", ("attribution", "no_derivatives")),
    "CC-BY-NC-ND-4.0": (
        "non_commercial_no_derivatives",
        ("attribution", "non_commercial", "no_derivatives"),
    ),
}

_RECORD_ONLY_KEYS = frozenset(
    {"bids_relpath", "bidspath", "data_name", "subject", "task", "run", "session"}
)


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PaperReferences:
    """Structured publication references kept distinct from dataset DOIs.

    Attributes
    ----------
    status : {"resolved", "none_listed", "unresolved"}
        ``"resolved"`` when at least one paper DOI/entry or non-zero count is
        present, ``"none_listed"`` when paper metadata was explicitly checked
        and empty, and ``"unresolved"`` when paper metadata was absent.
    dois : tuple of str
        Normalized paper DOIs.
    entries : tuple of dict
        Structured paper entries (e.g., from NEMAR citations metadata).
    count : int or None
        Paper count when known, else ``None`` when unresolved.

    """

    status: PaperStatus
    dois: tuple[str, ...] = ()
    entries: tuple[dict[str, Any], ...] = ()
    count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "status": self.status,
            "dois": list(self.dois),
            "entries": [dict(entry) for entry in self.entries],
            "count": self.count,
        }


@dataclass(frozen=True)
class LicenseAssessment:
    """Normalized license terms, tier classification, and manual-review flags.

    Uses :data:`eegdash.corpus_store.COMMERCIAL_LICENCES` and
    :data:`eegdash.corpus_store.NOT_COMMERCIAL_LICENCES` as the single source
    of truth for commercial-tier classification.
    """

    raw: str | None
    spdx: str | None
    url: str | None
    commercial_tier: CommercialTier
    redistribution: str
    obligations: tuple[str, ...]
    needs_review: bool
    review_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "raw": self.raw,
            "spdx": self.spdx,
            "url": self.url,
            "commercial_tier": self.commercial_tier,
            "redistribution": self.redistribution,
            "obligations": list(self.obligations),
            "needs_review": self.needs_review,
            "review_reasons": list(self.review_reasons),
        }


@dataclass(frozen=True)
class DatasetCitationNotice:
    """Citation and license notice for one retained ``(dataset_id, version)``."""

    dataset_id: str
    version: str | None
    stable_source_id: str
    source: str | None
    archive_label: str
    title: str | None
    authors: tuple[str, ...]
    year: int | None
    dataset_doi: str | None
    doi_url: str | None
    source_url: str | None
    archive_links: dict[str, str]
    recording_count: int
    license: LicenseAssessment
    data_papers: PaperReferences
    citing_papers: PaperReferences
    notices: tuple[str, ...] = ()

    @property
    def dedup_key(self) -> tuple[str, str | None]:
        """Deduplication key ``(dataset_id, version)``."""
        return (self.dataset_id, self.version)

    @property
    def needs_review(self) -> bool:
        """Whether this study's license/redistribution terms require manual review."""
        return self.license.needs_review

    @property
    def review_reasons(self) -> tuple[str, ...]:
        """Machine-readable reasons why manual review is required."""
        return self.license.review_reasons

    @property
    def primary_url(self) -> str | None:
        """Best available canonical URL for this dataset."""
        if self.doi_url:
            return self.doi_url
        if self.source_url:
            return self.source_url
        if self.archive_links:
            return next(iter(self.archive_links.values()))
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "dataset_id": self.dataset_id,
            "version": self.version,
            "stable_source_id": self.stable_source_id,
            "source": self.source,
            "archive": self.archive_label,
            "title": self.title,
            "authors": list(self.authors),
            "year": self.year,
            "dataset_doi": self.dataset_doi,
            "doi_url": self.doi_url,
            "source_url": self.source_url,
            "archive_links": dict(self.archive_links),
            "primary_url": self.primary_url,
            "recording_count": self.recording_count,
            "license": self.license.to_dict(),
            "needs_review": self.needs_review,
            "review_reasons": list(self.review_reasons),
            "data_papers": self.data_papers.to_dict(),
            "citing_papers": self.citing_papers.to_dict(),
            "notices": list(self.notices),
        }


@dataclass(frozen=True)
class CorpusNotice:
    """Attribution and terms notice for a converted EEGDash corpus layer."""

    corpus_id: str
    format: str = "zarr-v3"
    licence_policy: str = _CORPUS_LICENCE_POLICY
    licence_terms_summary: str | None = None
    licence_tier: str | None = None
    accept_licences_required: bool = True
    url: str = _CORPUS_REPO_URL

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "corpus_id": self.corpus_id,
            "format": self.format,
            "licence_policy": self.licence_policy,
            "licence_terms_summary": self.licence_terms_summary,
            "licence_tier": self.licence_tier,
            "accept_licences_required": self.accept_licences_required,
            "url": self.url,
        }


@dataclass(frozen=True)
class SoftwareNotice:
    """Attribution and license notice for the EEGDash client software layer."""

    name: str = "EEG-DaSh"
    package: str = "eegdash"
    version: str = EEGDASH_VERSION
    license: str = "BSD-3-Clause"
    license_url: str = "https://opensource.org/licenses/BSD-3-Clause"
    repository_url: str = "https://github.com/eegdash/EEGDash"
    homepage_url: str = "https://eegdash.org"
    authors: tuple[str, ...] = _EEGDASH_AUTHORS

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "package": self.package,
            "version": self.version,
            "license": self.license,
            "license_url": self.license_url,
            "repository_url": self.repository_url,
            "homepage_url": self.homepage_url,
            "authors": list(self.authors),
        }


@dataclass(frozen=True)
class CitationNoticeReport:
    """Structured citation and license preview for a retained set of studies.

    Strictly separates three attribution layers:

    * ``datasets``: source data studies, deduplicated by ``(dataset_id, version)``.
    * ``corpus``: converted corpus terms (only when derived from or tagged with a corpus).
    * ``software``: the ``eegdash`` client library itself.
    """

    datasets: tuple[DatasetCitationNotice, ...]
    corpus: CorpusNotice | None = None
    software: SoftwareNotice = SoftwareNotice()
    notices: tuple[str, ...] = ()

    @property
    def needs_review(self) -> bool:
        """True if any retained dataset has license/redistribution review flags."""
        return any(ds.needs_review for ds in self.datasets)

    @property
    def datasets_needing_review(self) -> tuple[DatasetCitationNotice, ...]:
        """Retained datasets flagged for manual license/redistribution review."""
        return tuple(ds for ds in self.datasets if ds.needs_review)

    @property
    def summary(self) -> dict[str, Any]:
        """Aggregate counts derived from the retained dataset notices."""
        license_counts = dict(
            sorted(
                Counter(
                    ds.license.spdx or ds.license.raw or "unspecified"
                    for ds in self.datasets
                ).items()
            )
        )
        tier_counts = dict(
            sorted(Counter(ds.license.commercial_tier for ds in self.datasets).items())
        )
        return {
            "n_datasets": len(self.datasets),
            "n_recordings": sum(ds.recording_count for ds in self.datasets),
            "n_needs_review": sum(1 for ds in self.datasets if ds.needs_review),
            "n_missing_doi": sum(1 for ds in self.datasets if ds.dataset_doi is None),
            "n_unresolved_data_papers": sum(
                1 for ds in self.datasets if ds.data_papers.status == "unresolved"
            ),
            "licenses": license_counts,
            "commercial_tiers": tier_counts,
        }

    def check_licence_tier(self, licence_tier: str = "commercial") -> set[str]:
        """Validate retained licenses against :func:`eegdash.corpus_store.tier_licences`.

        Raises ``ValueError`` if any retained dataset has an unmapped/unknown
        license or if no retained dataset belongs to *licence_tier*.
        """
        where = self.corpus.corpus_id if self.corpus else "retained datasets"
        return tier_licences(
            licence_tier,
            [ds.license.spdx for ds in self.datasets],
            where,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full report to a JSON-compatible dictionary."""
        return {
            "schema_version": _SCHEMA_VERSION,
            "summary": self.summary,
            "source_data": [ds.to_dict() for ds in self.datasets],
            "converted_corpus": self.corpus.to_dict() if self.corpus else None,
            "client_software": self.software.to_dict(),
            "notices": list(self.notices),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize the full report as formatted UTF-8 JSON."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"

    def to_bibtex(
        self,
        *,
        include_data_papers: bool = True,
        include_corpus: bool = True,
        include_software: bool = True,
    ) -> str:
        """Render valid BibTeX entries for retained studies and optional layers.

        Citing papers are intentionally excluded from BibTeX export so they are
        never conflated with dataset citations or associated data papers.
        """
        blocks: list[str] = []
        used_keys: set[str] = set()

        for ds in self.datasets:
            ds_key = _unique_bib_key(_dataset_bib_key(ds), used_keys)
            blocks.append(_format_dataset_bibtex(ds_key, ds))
            if include_data_papers and ds.data_papers.status == "resolved":
                blocks.extend(_format_data_paper_bibtex(ds_key, ds, used_keys))

        if include_corpus and self.corpus is not None:
            corpus_key = _unique_bib_key(
                f"corpus_{_sanitize_bib_token(self.corpus.corpus_id)}", used_keys
            )
            blocks.append(_format_corpus_bibtex(corpus_key, self.corpus))

        if include_software:
            sw_key = _unique_bib_key(
                f"{_sanitize_bib_token(self.software.package)}_"
                f"{_sanitize_bib_token(self.software.version)}",
                used_keys,
            )
            blocks.append(_format_software_bibtex(sw_key, self.software))

        return "\n\n".join(blocks) + ("\n" if blocks else "")

    def format_preview(self) -> str:
        """Render a concise human-readable terms and citation preview."""
        s = self.summary
        lines = [
            f"Retained source studies: {s['n_datasets']} "
            f"(recordings: {s['n_recordings']}, needs review: {s['n_needs_review']})",
        ]
        for ds in self.datasets:
            lic = ds.license.spdx or ds.license.raw or "UNSPECIFIED"
            ident = f"doi:{ds.dataset_doi}" if ds.dataset_doi else ds.stable_source_id
            flag = (
                f" [REVIEW: {', '.join(ds.review_reasons)}]" if ds.needs_review else ""
            )
            paper_note = (
                f"papers={len(ds.data_papers.dois) or len(ds.data_papers.entries)}"
                if ds.data_papers.status == "resolved"
                else f"papers={ds.data_papers.status}"
            )
            rec_note = (
                f", recordings={ds.recording_count}" if ds.recording_count else ""
            )
            lines.append(
                f"  - {ds.stable_source_id} ({ds.archive_label}) | "
                f"license={lic} | {ident} | {paper_note}{rec_note}{flag}"
            )
        if self.corpus is not None:
            lines.append(
                f"Converted corpus: {self.corpus.corpus_id} ({self.corpus.format}) | "
                f"accept_licences_required={self.corpus.accept_licences_required}"
            )
            if self.corpus.licence_terms_summary:
                lines.append(f"  Terms: {self.corpus.licence_terms_summary}")
        lines.append(
            f"Client software: {self.software.name} {self.software.version} "
            f"({self.software.license}) — {self.software.homepage_url}"
        )
        for notice in self.notices:
            lines.append(f"Notice: {notice}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_preview()


@dataclass(frozen=True)
class CitationExportResult:
    """Paths written and report generated by :func:`export_citations`."""

    report: CitationNoticeReport
    json_path: Path | None
    bibtex_path: Path | None


# ---------------------------------------------------------------------------
# Normalization & assessment helpers
# ---------------------------------------------------------------------------


def _clean_str(value: Any) -> str | None:
    """Return stripped non-empty string, or ``None`` for null-like values."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>", "nat"}:
        return None
    return text


def _normalize_doi(raw: Any) -> str | None:
    """Normalize and validate a DOI against ``10.XXXX/...``; return ``None`` if invalid."""
    text = _clean_str(raw)
    if not text:
        return None
    candidate = _DOI_PREFIX_RE.sub("", text).strip()
    if not _DOI_REGEX.match(candidate):
        return None
    return candidate


def _extract_doi_version(doi: str | None) -> str | None:
    """Extract version suffix from a versioned dataset DOI (e.g. ``.v1.1.0``)."""
    if not doi:
        return None
    match = _DOI_VERSION_RE.search(doi)
    return match.group(1) if match else None


def _normalize_version(version: Any) -> str | None:
    """Canonicalize a dataset version string (stripping leading ``v``/``V`` on numeric versions)."""
    cleaned = _clean_str(version)
    if cleaned is None:
        return None
    match = _SEMVER_V_PREFIX_RE.match(cleaned)
    return match.group(1) if match else cleaned


def _extract_year(value: Any) -> int | None:
    """Extract a 4-digit publication year (1900-2099) from an int or string."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1900 <= value <= 2099 else None
    match = _YEAR_RE.search(_clean_str(value) or "")
    return int(match.group(1)) if match else None


def _parse_authors(raw: Any) -> tuple[str, ...]:
    """Normalize author metadata into a deduplicated tuple of non-empty names."""
    if isinstance(raw, str):
        cleaned = _clean_str(raw)
        if not cleaned:
            return ()
        parts = [p.strip() for p in re.split(r";|\band\b", cleaned) if p.strip()]
        return tuple(dict.fromkeys(parts))
    if isinstance(raw, Sequence):
        names: list[str] = []
        for item in raw:
            if isinstance(item, Mapping):
                name = _clean_str(item.get("name")) or " ".join(
                    p
                    for p in (
                        _clean_str(item.get("given") or item.get("given_name")),
                        _clean_str(item.get("family") or item.get("family_name")),
                    )
                    if p
                )
            else:
                name = _clean_str(item)
            if name:
                names.append(name)
        return tuple(dict.fromkeys(names))
    return ()


def assess_license(raw_license: str | None) -> LicenseAssessment:
    """Normalize a license string and evaluate tier, redistribution, and review flags.

    Parameters
    ----------
    raw_license : str or None
        Raw license text from a record, dataset document, or catalog CSV.

    Returns
    -------
    LicenseAssessment
        Structured assessment reusing :data:`eegdash.corpus_store.COMMERCIAL_LICENCES`
        and :data:`eegdash.corpus_store.NOT_COMMERCIAL_LICENCES`.

    """
    cleaned = _clean_str(raw_license)
    if cleaned is None or cleaned.lower() in _UNKNOWN_LICENSE_TOKENS:
        return LicenseAssessment(
            raw=cleaned,
            spdx=None,
            url=None,
            commercial_tier="unknown",
            redistribution="unknown",
            obligations=(),
            needs_review=True,
            review_reasons=("missing_or_unknown_license",),
        )

    collapsed = re.sub(r"\s+", " ", cleaned).upper()
    spdx = _SPDX_ALIASES.get(collapsed)

    if spdx is None:
        reasons = ["unclear_or_custom_license"]
        redistribution = "unknown"
        obligations: list[str] = []
        if _NON_COMMERCIAL_TEXT_RE.search(cleaned):
            reasons.append("non_commercial_restriction")
            obligations.append("non_commercial")
            redistribution = "restricted"
        if _NO_DERIVATIVES_TEXT_RE.search(cleaned):
            reasons.append("no_derivatives_restriction")
            obligations.append("no_derivatives")
            redistribution = "restricted"
        return LicenseAssessment(
            raw=cleaned,
            spdx=None,
            url=None,
            commercial_tier="unknown",
            redistribution=redistribution,
            obligations=tuple(obligations),
            needs_review=True,
            review_reasons=tuple(reasons),
        )

    if spdx in COMMERCIAL_LICENCES:
        tier: CommercialTier = "commercial"
    elif spdx in NOT_COMMERCIAL_LICENCES:
        tier = "non_commercial_or_copyleft"
    else:
        tier = "unknown"

    redistribution, obligations_tuple = _SPDX_REDISTRIBUTION[spdx]
    review_reasons: list[str] = []
    if "non_commercial" in obligations_tuple:
        review_reasons.append("non_commercial_restriction")
    if "no_derivatives" in obligations_tuple:
        review_reasons.append("no_derivatives_restriction")
    if "share_alike" in obligations_tuple or "copyleft" in obligations_tuple:
        review_reasons.append("share_alike_or_copyleft_redistribution")

    return LicenseAssessment(
        raw=cleaned,
        spdx=spdx,
        url=_SPDX_URLS.get(spdx),
        commercial_tier=tier,
        redistribution=redistribution,
        obligations=obligations_tuple,
        needs_review=bool(review_reasons),
        review_reasons=tuple(review_reasons),
    )


# ---------------------------------------------------------------------------
# Offline catalog & NEMAR citations loaders
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _load_summary_csv(csv_path_str: str) -> dict[str, dict[str, str]]:
    """Load ``dataset_summary.csv`` keyed by lowercased dataset ID."""
    path = Path(csv_path_str)
    if not path.is_file():
        return {}
    catalog: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ds_id = _clean_str(row.get("dataset"))
            if ds_id:
                catalog[ds_id.lower()] = dict(row)
    return catalog


def _index_metadata(
    metadata: Mapping[str, Mapping[str, Any]] | Sequence[Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    """Normalize optional supplementary metadata into a lowercased-ID dict."""
    if metadata is None:
        return {}
    if isinstance(metadata, Mapping):
        return {
            str(key).strip().lower(): dict(value)
            for key, value in metadata.items()
            if isinstance(value, Mapping)
        }
    indexed: dict[str, dict[str, Any]] = {}
    for item in metadata:
        if isinstance(item, Mapping):
            ds_id = _clean_str(item.get("dataset_id") or item.get("dataset"))
            if ds_id:
                indexed[ds_id.lower()] = dict(item)
    return indexed


def _load_nemar_citations(
    nemar_citations: Path
    | str
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]]
    | None,
) -> dict[str, Any]:
    """Load optional offline NEMAR citations metadata into a lowercased-ID dict.

    Accepts a JSON file path, a mapping keyed by dataset ID (directly or under
    ``"datasets"``), or a sequence of row dicts carrying ``dataset_id``/``dataset``.
    """
    if nemar_citations is None:
        return {}
    raw: Any = nemar_citations
    if isinstance(nemar_citations, (str, Path)):
        raw = json.loads(Path(nemar_citations).read_text(encoding="utf-8"))

    if isinstance(raw, Mapping):
        payload = raw["datasets"] if isinstance(raw.get("datasets"), Mapping) else raw
        return {str(k).strip().lower(): v for k, v in payload.items()}

    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in raw:
            if isinstance(row, Mapping):
                ds_id = _clean_str(row.get("dataset_id") or row.get("dataset"))
                if ds_id:
                    grouped.setdefault(ds_id.lower(), []).append(dict(row))
        return grouped

    raise TypeError(
        "nemar_citations must be a JSON path, mapping, or sequence of dicts"
    )


# ---------------------------------------------------------------------------
# Input extraction & deduplication
# ---------------------------------------------------------------------------


def _parse_dataset_spec(spec: str) -> tuple[str, str | None]:
    """Parse ``'dataset_id'`` or ``'dataset_id@version'`` into ``(dataset_id, version)``."""
    text = spec.strip()
    if not text:
        raise ValueError("Dataset identifier cannot be empty")
    if "@" in text:
        ds_id, version = text.split("@", 1)
        ds_id = ds_id.strip()
        version_clean = version.strip() or None
        if not ds_id:
            raise ValueError(f"Invalid dataset spec: {spec!r}")
        return ds_id, version_clean
    return text, None


def _merge_item_metadata(target: dict[str, Any], incoming: Mapping[str, Any]) -> None:
    """Merge non-empty fields from *incoming* into *target*, preserving explicit empty lists/strings."""
    for key, value in incoming.items():
        if key not in target or target[key] is None:
            target[key] = value
        elif target[key] in ("", [], ()) and value not in (None, "", [], ()):
            target[key] = value


def _add_retained_entry(
    buckets: dict[tuple[str, str | None], dict[str, Any]],
    *,
    dataset_id: str,
    version: str | None,
    recording_increment: int,
    item_meta: Mapping[str, Any] | None = None,
) -> None:
    """Insert or accumulate a retained ``(dataset_id, version)`` entry."""
    clean_id = dataset_id.strip()
    if not clean_id:
        raise ValueError("Dataset identifier cannot be empty")
    clean_version = _normalize_version(version)
    key = (clean_id.lower(), clean_version)
    bucket = buckets.get(key)
    if bucket is None:
        bucket = {
            "dataset_id": clean_id,
            "version": clean_version,
            "recording_count": 0,
            "meta": {},
        }
        buckets[key] = bucket
    bucket["recording_count"] += recording_increment
    if item_meta:
        _merge_item_metadata(bucket["meta"], item_meta)


def _extract_mapping_item(
    buckets: dict[tuple[str, str | None], dict[str, Any]],
    item: Mapping[str, Any],
) -> None:
    """Extract a record or dataset metadata mapping into *buckets*."""
    raw_id = item.get("dataset") or item.get("dataset_id")
    ds_id = _clean_str(raw_id)
    if not ds_id:
        raise ValueError(
            "Record or dataset mapping must contain 'dataset' or 'dataset_id'"
        )
    explicit_version = (
        item.get("version") or item.get("dataset_version") or item.get("snapshot")
    )
    if "@" in ds_id and not explicit_version:
        ds_id, explicit_version = _parse_dataset_spec(ds_id)
    is_record = "dataset" in item or any(k in item for k in _RECORD_ONLY_KEYS)
    _add_retained_entry(
        buckets,
        dataset_id=ds_id,
        version=explicit_version,
        recording_increment=1 if is_record else 0,
        item_meta=item,
    )


def _extract_dataset_item(
    buckets: dict[tuple[str, str | None], dict[str, Any]],
    item: Any,
) -> None:
    """Extract a single recording, record, dataset ID, or ``(id, version)`` tuple."""
    if isinstance(item, BaseConcatDataset):
        for child in item.datasets:
            _extract_dataset_item(buckets, child)
        return

    if isinstance(item, str):
        ds_id, version = _parse_dataset_spec(item)
        _add_retained_entry(
            buckets, dataset_id=ds_id, version=version, recording_increment=0
        )
        return

    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
        _add_retained_entry(
            buckets, dataset_id=item[0], version=item[1], recording_increment=0
        )
        return

    if isinstance(item, Mapping):
        _extract_mapping_item(buckets, item)
        return

    record = getattr(item, "record", None)
    if isinstance(record, Mapping):
        _extract_mapping_item(buckets, record)
        return

    description = getattr(item, "description", None)
    if description is not None and hasattr(description, "get"):
        ds_id = _clean_str(description.get("dataset") or description.get("dataset_id"))
        if ds_id:
            version = (
                description.get("version")
                or description.get("dataset_version")
                or description.get("snapshot")
            )
            _add_retained_entry(
                buckets,
                dataset_id=ds_id,
                version=version,
                recording_increment=1,
            )
            return

    raise TypeError(f"Unsupported citation source item of type {type(item).__name__!r}")


def _corpus_terms_from_mapping(
    corpus_id: str, dataset_licences: Mapping[str, str | None]
) -> str:
    """Compute official corpus terms string via :func:`eegdash.corpus_store.licence_terms`."""
    entries = tuple(
        ZarrFileEntry(
            path=ds_id,
            size=0,
            sha256="",
            bucket=ds_id,
            dataset=ds_id,
            licence=lic,
        )
        for ds_id, lic in dataset_licences.items()
    )
    return licence_terms(ZarrFileList(corpus_id=corpus_id, files=entries))


def _extract_source(
    source: Any,
) -> tuple[dict[tuple[str, str | None], dict[str, Any]], CorpusNotice | None]:
    """Extract deduplicated retained entries and optional corpus notice from *source*."""
    buckets: dict[tuple[str, str | None], dict[str, Any]] = {}

    if isinstance(source, ZarrFileList):
        by_ds: dict[str, str | None] = {}
        for entry in source.files:
            if entry.dataset:
                if entry.dataset not in by_ds or (
                    not by_ds[entry.dataset] and entry.licence
                ):
                    by_ds[entry.dataset] = entry.licence
        for ds_id, lic in by_ds.items():
            meta = {"license": lic} if lic else None
            _add_retained_entry(
                buckets,
                dataset_id=ds_id,
                version=None,
                recording_increment=0,
                item_meta=meta,
            )
        corpus_notice = CorpusNotice(
            corpus_id=source.corpus_id,
            format="zarr-v3",
            licence_terms_summary=licence_terms(source),
        )
        return buckets, corpus_notice

    if isinstance(source, ZarrCorpusMetadata):
        licences = source.licences
        ds_map: dict[str, str | None] = {}
        for ds_id in source.datasets:
            lic = licences.get(ds_id)
            ds_map[ds_id] = lic
            meta = {"license": lic} if lic else None
            _add_retained_entry(
                buckets,
                dataset_id=ds_id,
                version=None,
                recording_increment=0,
                item_meta=meta,
            )
        corpus_id = source.path.stem
        corpus_notice = CorpusNotice(
            corpus_id=corpus_id,
            format="zarr-v3",
            licence_terms_summary=_corpus_terms_from_mapping(corpus_id, ds_map),
        )
        return buckets, corpus_notice

    if isinstance(source, ZarrCorpusDataset):
        for ds_id in dict.fromkeys(source._datasets):
            _add_retained_entry(
                buckets, dataset_id=ds_id, version=None, recording_increment=0
            )
        corpus_notice = CorpusNotice(
            corpus_id=Path(source.path).stem,
            format="zarr-v3",
        )
        return buckets, corpus_notice

    if hasattr(source, "ids") and hasattr(source, "download_zarr"):
        lic_by_id: dict[str, str] = {}
        table = getattr(source, "table", None)
        if table is not None and hasattr(table, "iterrows"):
            for _, row in table.iterrows():
                ds_id = _clean_str(row.get("dataset_id") or row.get("eegdash_id"))
                lic = _clean_str(row.get("licence") or row.get("license"))
                if ds_id and lic:
                    lic_by_id[ds_id] = lic
        ds_map = {}
        for ds_id in source.ids:
            lic = lic_by_id.get(ds_id)
            ds_map[ds_id] = lic
            meta = {"license": lic} if lic else None
            _add_retained_entry(
                buckets,
                dataset_id=ds_id,
                version=None,
                recording_increment=0,
                item_meta=meta,
            )
        corpus_id = getattr(source, "name", None) or "custom-corpus"
        corpus_notice = CorpusNotice(
            corpus_id=corpus_id,
            format="corpus",
            licence_terms_summary=_corpus_terms_from_mapping(corpus_id, ds_map),
        )
        return buckets, corpus_notice

    if (
        isinstance(source, (BaseConcatDataset, str, Mapping))
        or hasattr(source, "record")
        or hasattr(source, "description")
    ):
        _extract_dataset_item(buckets, source)
        return buckets, None

    if isinstance(source, Iterable):
        for item in source:
            _extract_dataset_item(buckets, item)
        return buckets, None

    raise TypeError(f"Unsupported citation source of type {type(source).__name__!r}")


# ---------------------------------------------------------------------------
# Paper reference builders (strictly separated from dataset DOIs)
# ---------------------------------------------------------------------------


def _normalize_paper_items(
    raw: Any,
    *,
    dataset_doi: str | None,
    source_tag: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract normalized paper DOIs and structured entries, excluding *dataset_doi*."""
    dois: list[str] = []
    entries: list[dict[str, Any]] = []
    items = [raw] if isinstance(raw, (str, Mapping)) else list(raw)
    for item in items:
        if isinstance(item, str):
            doi = _normalize_doi(item)
            if doi and doi != dataset_doi:
                dois.append(doi)
                entries.append(
                    {"doi": doi, "url": f"https://doi.org/{doi}", "source": source_tag}
                )
        elif isinstance(item, Mapping):
            doi = _normalize_doi(
                item.get("doi") or item.get("paper_doi") or item.get("identifier")
            )
            if doi and doi == dataset_doi:
                continue
            title = _clean_str(item.get("title"))
            url = _clean_str(item.get("url")) or (
                f"https://doi.org/{doi}" if doi else None
            )
            if not doi and not title and not url:
                continue
            entry: dict[str, Any] = {
                "source": _clean_str(item.get("source")) or source_tag
            }
            if doi:
                dois.append(doi)
                entry["doi"] = doi
            if title:
                entry["title"] = title
            authors = _parse_authors(item.get("authors"))
            if authors:
                entry["authors"] = list(authors)
            year = _extract_year(item.get("year"))
            if year is not None:
                entry["year"] = year
            journal = _clean_str(item.get("journal") or item.get("venue"))
            if journal:
                entry["journal"] = journal
            if url:
                entry["url"] = url
            entries.append(entry)
    return list(dict.fromkeys(dois)), entries


def _build_data_papers(
    meta: Mapping[str, Any],
    nemar_entry: Any,
    *,
    dataset_doi: str | None,
) -> PaperReferences:
    """Resolve associated data papers while distinguishing absent vs empty metadata."""
    dois: list[str] = []
    entries: list[dict[str, Any]] = []
    explicitly_checked_empty = False

    for key in (
        "associated_paper_doi",
        "data_papers",
        "data_paper_dois",
        "data_paper_doi",
    ):
        if key not in meta:
            continue
        val = meta[key]
        if val is None:
            continue
        if val == "" or (
            isinstance(val, Sequence) and not isinstance(val, str) and len(val) == 0
        ):
            explicitly_checked_empty = True
            continue
        found_dois, found_entries = _normalize_paper_items(
            val, dataset_doi=dataset_doi, source_tag="metadata"
        )
        dois.extend(found_dois)
        entries.extend(found_entries)

    if nemar_entry is not None:
        nemar_papers: Any = None
        nemar_has_paper_field = False
        if isinstance(nemar_entry, Mapping):
            for key in ("data_papers", "associated_paper_doi", "paper_doi", "papers"):
                if key in nemar_entry:
                    nemar_has_paper_field = True
                    nemar_papers = nemar_entry[key]
                    break
        elif isinstance(nemar_entry, Sequence) and not isinstance(nemar_entry, str):
            nemar_has_paper_field = True
            nemar_papers = nemar_entry

        if nemar_has_paper_field:
            if (
                nemar_papers is None
                or nemar_papers == ""
                or (
                    isinstance(nemar_papers, Sequence)
                    and not isinstance(nemar_papers, str)
                    and len(nemar_papers) == 0
                )
            ):
                explicitly_checked_empty = True
            else:
                found_dois, found_entries = _normalize_paper_items(
                    nemar_papers, dataset_doi=dataset_doi, source_tag="nemar-citations"
                )
                dois.extend(found_dois)
                entries.extend(found_entries)

    dedup_dois = tuple(dict.fromkeys(dois))
    dedup_entries = _dedupe_paper_entries(entries)
    if dedup_dois or dedup_entries:
        return PaperReferences(
            status="resolved",
            dois=dedup_dois,
            entries=dedup_entries,
            count=max(len(dedup_dois), len(dedup_entries)),
        )
    if explicitly_checked_empty:
        return PaperReferences(status="none_listed", dois=(), entries=(), count=0)
    return PaperReferences(status="unresolved", dois=(), entries=(), count=None)


def _build_citing_papers(
    meta: Mapping[str, Any],
    csv_row: Mapping[str, str],
    nemar_entry: Any,
    *,
    dataset_doi: str | None,
) -> PaperReferences:
    """Resolve citing papers (strictly distinct from data papers and dataset DOIs)."""
    dois: list[str] = []
    entries: list[dict[str, Any]] = []
    explicit_count: int | None = None
    explicitly_checked_empty = False

    raw_count = meta.get("nemar_citation_count")
    if raw_count is None and isinstance(nemar_entry, Mapping):
        raw_count = nemar_entry.get("citation_count")
        if raw_count is None:
            raw_count = nemar_entry.get("nemar_citation_count")
    if raw_count is None:
        raw_count = csv_row.get("nemar_citation_count")

    cleaned_count = _clean_str(raw_count)
    if cleaned_count is not None:
        try:
            explicit_count = int(float(cleaned_count))
        except ValueError:
            explicit_count = None

    for container, tag in ((meta, "metadata"), (nemar_entry, "nemar-citations")):
        if not isinstance(container, Mapping):
            continue
        for key in ("citing_papers", "citations"):
            if key not in container or container[key] is None:
                continue
            val = container[key]
            if isinstance(val, Sequence) and not isinstance(val, str) and len(val) == 0:
                explicitly_checked_empty = True
                continue
            found_dois, found_entries = _normalize_paper_items(
                val, dataset_doi=dataset_doi, source_tag=tag
            )
            dois.extend(found_dois)
            entries.extend(found_entries)

    dedup_dois = tuple(dict.fromkeys(dois))
    dedup_entries = _dedupe_paper_entries(entries)
    listed_count = max(len(dedup_dois), len(dedup_entries))

    if listed_count > 0 or (explicit_count is not None and explicit_count > 0):
        total = max(listed_count, explicit_count or 0)
        return PaperReferences(
            status="resolved",
            dois=dedup_dois,
            entries=dedup_entries,
            count=total,
        )
    if explicitly_checked_empty or explicit_count == 0:
        return PaperReferences(status="none_listed", dois=(), entries=(), count=0)
    return PaperReferences(status="unresolved", dois=(), entries=(), count=None)


def _dedupe_paper_entries(
    entries: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Collapse duplicate paper entries by DOI (or title+url when un-DOI'd)."""
    seen: set[tuple[str | None, str | None, str | None]] = set()
    result: list[dict[str, Any]] = []
    for entry in entries:
        key = (
            entry.get("doi"),
            None if entry.get("doi") else entry.get("title"),
            None if entry.get("doi") else entry.get("url"),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(entry)
    return tuple(result)


# ---------------------------------------------------------------------------
# BibTeX rendering
# ---------------------------------------------------------------------------


def _sanitize_bib_token(text: str) -> str:
    """Convert *text* into a BibTeX-safe identifier token."""
    token = _KEY_UNSAFE_RE.sub("_", text.strip()).strip("_")
    return token or "entry"


def _dataset_bib_key(ds: DatasetCitationNotice) -> str:
    base = _sanitize_bib_token(ds.dataset_id)
    if ds.version:
        ver = _sanitize_bib_token(ds.version.lstrip("vV"))
        return f"{base}_v{ver}"
    return base


def _unique_bib_key(candidate: str, used: set[str]) -> str:
    key = candidate
    suffix = 2
    while key in used:
        key = f"{candidate}_{suffix}"
        suffix += 1
    used.add(key)
    return key


def _escape_bibtex_text(text: str) -> str:
    """Escape LaTeX/BibTeX special characters that break BibTeX field values."""
    cleaned = text.replace("{", "(").replace("}", ")")
    cleaned = cleaned.replace("\\", r"\textbackslash ")
    for char, replacement in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("$", r"\$"),
        ("^", r"\textasciicircum "),
        ("~", r"\textasciitilde "),
    ):
        cleaned = cleaned.replace(char, replacement)
    return re.sub(r"\s+", " ", cleaned).strip()


def _sanitize_bibtex_url(url: str) -> str:
    """Strip newlines/whitespace and percent-encode braces so URLs never break BibTeX."""
    cleaned = re.sub(r"[\r\n]+", "", url.strip())
    return cleaned.replace("{", "%7B").replace("}", "%7D").replace(" ", "%20")


def _format_bibtex_entry(
    entry_type: str, key: str, fields: Sequence[tuple[str, str]]
) -> str:
    lines = [f"@{entry_type}{{{key},"]
    for name, value in fields:
        lines.append(f"  {name} = {{{value}}},")
    lines.append("}")
    return "\n".join(lines)


def _format_dataset_bibtex(key: str, ds: DatasetCitationNotice) -> str:
    fields: list[tuple[str, str]] = [
        ("title", _escape_bibtex_text(ds.title or ds.stable_source_id)),
    ]
    if ds.authors:
        fields.append(
            ("author", " and ".join(_escape_bibtex_text(a) for a in ds.authors))
        )
    if ds.year is not None:
        fields.append(("year", str(ds.year)))
    if ds.version:
        fields.append(("version", _escape_bibtex_text(ds.version)))
    if ds.archive_label and ds.archive_label != "Unknown":
        fields.append(("publisher", _escape_bibtex_text(ds.archive_label)))

    note_parts: list[str] = []
    if ds.dataset_doi:
        fields.append(("doi", ds.dataset_doi))
        fields.append(
            ("url", _sanitize_bibtex_url(f"https://doi.org/{ds.dataset_doi}"))
        )
    else:
        fields.append(
            ("howpublished", _escape_bibtex_text(f"Source ID: {ds.stable_source_id}"))
        )
        if ds.primary_url:
            fields.append(("url", _sanitize_bibtex_url(ds.primary_url)))
        note_parts.append(f"Stable source ID: {ds.stable_source_id} (DOI unavailable)")

    lic_label = ds.license.spdx or ds.license.raw or "Unspecified"
    note_parts.append(f"License: {lic_label}")
    if ds.needs_review:
        note_parts.append(f"Review required: {', '.join(ds.review_reasons)}")
    fields.append(("note", _escape_bibtex_text("; ".join(note_parts))))
    return _format_bibtex_entry("dataset", key, fields)


def _format_data_paper_bibtex(
    ds_key: str, ds: DatasetCitationNotice, used_keys: set[str]
) -> list[str]:
    blocks: list[str] = []
    for idx, entry in enumerate(ds.data_papers.entries, start=1):
        paper_key = _unique_bib_key(f"{ds_key}_paper_{idx}", used_keys)
        has_journal = bool(entry.get("journal"))
        entry_type = "article" if has_journal else "misc"
        title = entry.get("title") or f"Associated data paper for {ds.stable_source_id}"
        fields: list[tuple[str, str]] = [("title", _escape_bibtex_text(str(title)))]
        if entry.get("authors"):
            fields.append(
                (
                    "author",
                    " and ".join(_escape_bibtex_text(str(a)) for a in entry["authors"]),
                )
            )
        if entry.get("journal"):
            fields.append(("journal", _escape_bibtex_text(str(entry["journal"]))))
        if entry.get("year") is not None:
            fields.append(("year", str(entry["year"])))
        if entry.get("doi"):
            fields.append(("doi", str(entry["doi"])))
        if entry.get("url"):
            fields.append(("url", _sanitize_bibtex_url(str(entry["url"]))))
        fields.append(
            (
                "note",
                _escape_bibtex_text(f"Associated data paper for {ds.stable_source_id}"),
            )
        )
        blocks.append(_format_bibtex_entry(entry_type, paper_key, fields))
    return blocks


def _format_corpus_bibtex(key: str, corpus: CorpusNotice) -> str:
    fields: list[tuple[str, str]] = [
        ("title", _escape_bibtex_text(f"EEGDash Converted Corpus: {corpus.corpus_id}")),
        ("publisher", "EEGDash"),
        ("url", _sanitize_bibtex_url(corpus.url)),
        (
            "note",
            _escape_bibtex_text(f"Format: {corpus.format}. {corpus.licence_policy}"),
        ),
    ]
    return _format_bibtex_entry("misc", key, fields)


def _format_software_bibtex(key: str, software: SoftwareNotice) -> str:
    fields: list[tuple[str, str]] = [
        (
            "title",
            _escape_bibtex_text(
                f"{software.name}: an open data, tool, and compute resource for EEG"
            ),
        ),
        ("author", " and ".join(_escape_bibtex_text(a) for a in software.authors)),
        ("version", _escape_bibtex_text(software.version)),
        ("url", _sanitize_bibtex_url(software.repository_url)),
        (
            "note",
            _escape_bibtex_text(
                f"Client software ({software.package}); License: {software.license}"
            ),
        ),
    ]
    return _format_bibtex_entry("software", key, fields)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _build_dataset_notice(
    *,
    dataset_id: str,
    version: str | None,
    recording_count: int,
    item_meta: Mapping[str, Any],
    extra_meta: Mapping[str, Any],
    csv_row: Mapping[str, str],
    nemar_entry: Any,
) -> DatasetCitationNotice:
    """Combine retained item metadata, explicit metadata, NEMAR data, and CSV row."""
    merged: dict[str, Any] = dict(extra_meta)
    _merge_item_metadata(merged, item_meta)

    explicit_doi = _normalize_doi(
        merged.get("dataset_doi") or merged.get("DatasetDOI") or merged.get("doi")
    )
    catalog_doi = _normalize_doi(csv_row.get("doi"))
    catalog_doi_version = _extract_doi_version(catalog_doi)

    notices: list[str] = []
    resolved_version = version
    dataset_doi = explicit_doi

    if dataset_doi is None and catalog_doi is not None:
        if resolved_version is None:
            dataset_doi = catalog_doi
            resolved_version = catalog_doi_version
        elif catalog_doi_version is None or resolved_version.lstrip(
            "vV"
        ) == catalog_doi_version.lstrip("vV"):
            dataset_doi = catalog_doi
        else:
            notices.append(
                f"Catalog DOI ({catalog_doi}) targets version {catalog_doi_version}, "
                f"not requested version {resolved_version}; using stable source ID instead."
            )
    elif dataset_doi is not None and resolved_version is None:
        resolved_version = _extract_doi_version(dataset_doi)

    stable_source_id = (
        f"{dataset_id}@{resolved_version}" if resolved_version else dataset_id
    )

    source_raw = (
        _clean_str(merged.get("source"))
        or _clean_str(csv_row.get("source"))
        or infer_source_from_dataset_id(dataset_id)
    )
    source_norm = source_raw.lower() if source_raw else None
    archive_label = (
        _SOURCE_LABELS.get(source_norm, source_raw) if source_norm else "Unknown"
    )

    title = (
        _clean_str(merged.get("title"))
        or _clean_str(merged.get("dataset_title"))
        or _clean_str(merged.get("name"))
        or _clean_str(csv_row.get("dataset_title"))
    )
    authors = _parse_authors(merged.get("authors"))
    year = _extract_year(merged.get("year")) or _extract_year(
        csv_row.get("author_year")
    )

    ext_links = merged.get("external_links")
    source_url = _clean_str(merged.get("source_url")) or (
        _clean_str(ext_links.get("source_url"))
        if isinstance(ext_links, Mapping)
        else None
    )
    archive_links = dataset_archive_links(dataset_id)
    doi_url = f"https://doi.org/{dataset_doi}" if dataset_doi else None

    raw_license = (
        _clean_str(merged.get("license"))
        or _clean_str(merged.get("licence"))
        or _clean_str(csv_row.get("license"))
    )
    license_info = assess_license(raw_license)

    data_papers = _build_data_papers(merged, nemar_entry, dataset_doi=dataset_doi)
    citing_papers = _build_citing_papers(
        merged, csv_row, nemar_entry, dataset_doi=dataset_doi
    )

    if dataset_doi is None:
        notices.append(
            f"No valid dataset DOI available; cite stable source ID '{stable_source_id}'."
        )
    if license_info.needs_review:
        notices.append(
            f"Manual license review required: {', '.join(license_info.review_reasons)}."
        )

    return DatasetCitationNotice(
        dataset_id=dataset_id,
        version=resolved_version,
        stable_source_id=stable_source_id,
        source=source_norm,
        archive_label=archive_label,
        title=title,
        authors=authors,
        year=year,
        dataset_doi=dataset_doi,
        doi_url=doi_url,
        source_url=source_url,
        archive_links=archive_links,
        recording_count=recording_count,
        license=license_info,
        data_papers=data_papers,
        citing_papers=citing_papers,
        notices=tuple(notices),
    )


def _coerce_corpus_notice(
    corpus: CorpusNotice | Mapping[str, Any] | None,
    detected: CorpusNotice | None,
) -> CorpusNotice | None:
    if corpus is None:
        return detected
    if isinstance(corpus, CorpusNotice):
        return corpus
    if isinstance(corpus, Mapping):
        corpus_id = _clean_str(corpus.get("corpus_id") or corpus.get("name"))
        if not corpus_id:
            raise ValueError("corpus mapping must provide 'corpus_id' or 'name'")
        return CorpusNotice(
            corpus_id=corpus_id,
            format=_clean_str(corpus.get("format")) or "zarr-v3",
            licence_policy=_clean_str(corpus.get("licence_policy"))
            or _CORPUS_LICENCE_POLICY,
            licence_terms_summary=_clean_str(corpus.get("licence_terms_summary")),
            licence_tier=_clean_str(corpus.get("licence_tier")),
            accept_licences_required=bool(corpus.get("accept_licences_required", True)),
            url=_clean_str(corpus.get("url")) or _CORPUS_REPO_URL,
        )
    raise TypeError(
        f"corpus must be CorpusNotice, Mapping, or None; got {type(corpus).__name__!r}"
    )


def preview_notices(
    source: Any,
    *,
    metadata: Mapping[str, Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    nemar_citations: Path
    | str
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]]
    | None = None,
    summary_csv: Path | str | None = PACKAGE_CSV_PATH,
    corpus: CorpusNotice | Mapping[str, Any] | None = None,
) -> CitationNoticeReport:
    """Build an offline citation and license preview for the retained studies.

    Parameters
    ----------
    source : EEGDashDataset, BaseConcatDataset, ZarrFileList, ZarrCorpusMetadata,
        ZarrCorpusDataset, EEGDashCorpus, record/dataset mapping, or iterable thereof
        The exact retained collection after filtering/exclusions. Repeated
        recordings of the same ``(dataset_id, version)`` are collapsed while
        distinct versions of the same study remain separate.
    metadata : mapping or sequence of mappings, optional
        Supplementary study metadata keyed by dataset ID (e.g., from
        :meth:`eegdash.EEGDash.find_datasets` or local BIDS metadata).
    nemar_citations : path, mapping, or sequence of mappings, optional
        Optional offline NEMAR data-paper / citing-paper enrichment in
        ``nemar-citations`` format (JSON file path or in-memory dict/list).
    summary_csv : path or str, optional
        Local catalog summary CSV used for offline fallback metadata. Defaults
        to the packaged ``dataset_summary.csv``; pass ``None`` to disable.
    corpus : CorpusNotice or mapping, optional
        Explicit converted-corpus notice overriding auto-detection.

    Returns
    -------
    CitationNoticeReport
        Structured report separating source data, converted corpus, and
        EEGDash client software.

    """
    buckets, detected_corpus = _extract_source(source)
    corpus_notice = _coerce_corpus_notice(corpus, detected_corpus)

    catalog = (
        _load_summary_csv(str(Path(summary_csv))) if summary_csv is not None else {}
    )
    extra_meta = _index_metadata(metadata)
    nemar_map = _load_nemar_citations(nemar_citations)

    # Canonicalize (dataset_id.lower(), resolved_version) and merge bucket
    # metadata BEFORE building notices so metadata from later buckets (such as
    # authors or data_papers when one record carried an explicit version and
    # another inherited the same version from the catalog DOI) is never dropped.
    canonical_buckets: dict[tuple[str, str | None], dict[str, Any]] = {}
    for bucket in buckets.values():
        ds_key = bucket["dataset_id"].lower()
        csv_row = catalog.get(ds_key, {})
        extra = extra_meta.get(ds_key, {})
        canonical_id = _clean_str(csv_row.get("dataset")) or bucket["dataset_id"]

        resolved_version = bucket["version"]
        if resolved_version is None:
            explicit_doi = _normalize_doi(
                bucket["meta"].get("dataset_doi")
                or bucket["meta"].get("DatasetDOI")
                or bucket["meta"].get("doi")
                or extra.get("dataset_doi")
                or extra.get("DatasetDOI")
                or extra.get("doi")
            )
            resolved_version = _extract_doi_version(
                explicit_doi or _normalize_doi(csv_row.get("doi"))
            )

        dedup_key = (ds_key, resolved_version)
        merged_bucket = canonical_buckets.get(dedup_key)
        if merged_bucket is None:
            merged_bucket = {
                "dataset_id": canonical_id,
                "version": resolved_version,
                "recording_count": 0,
                "meta": {},
            }
            canonical_buckets[dedup_key] = merged_bucket
        merged_bucket["recording_count"] += bucket["recording_count"]
        _merge_item_metadata(merged_bucket["meta"], bucket["meta"])

    resolved_notices = [
        _build_dataset_notice(
            dataset_id=bucket["dataset_id"],
            version=bucket["version"],
            recording_count=bucket["recording_count"],
            item_meta=bucket["meta"],
            extra_meta=extra_meta.get(bucket["dataset_id"].lower(), {}),
            csv_row=catalog.get(bucket["dataset_id"].lower(), {}),
            nemar_entry=nemar_map.get(bucket["dataset_id"].lower()),
        )
        for bucket in canonical_buckets.values()
    ]

    ordered = tuple(
        sorted(
            resolved_notices,
            key=lambda item: (item.dataset_id.lower(), item.version or ""),
        )
    )

    report_notices: list[str] = []
    if corpus_notice is not None:
        report_notices.append(corpus_notice.licence_policy)
    flagged = [ds.stable_source_id for ds in ordered if ds.needs_review]
    if flagged:
        report_notices.append(
            f"{len(flagged)} dataset(s) require manual license/redistribution review: "
            f"{', '.join(flagged)}."
        )

    return CitationNoticeReport(
        datasets=ordered,
        corpus=corpus_notice,
        software=SoftwareNotice(),
        notices=tuple(report_notices),
    )


def _write_text_atomic(path: Path, text: str) -> Path:
    """Atomically write UTF-8 text to *path* so interrupted writes never corrupt state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def export_citations(
    source: Any,
    output_dir: str | Path | None = None,
    *,
    json_path: str | Path | None = None,
    bibtex_path: str | Path | None = None,
    metadata: Mapping[str, Mapping[str, Any]]
    | Sequence[Mapping[str, Any]]
    | None = None,
    nemar_citations: Path
    | str
    | Mapping[str, Any]
    | Sequence[Mapping[str, Any]]
    | None = None,
    summary_csv: Path | str | None = PACKAGE_CSV_PATH,
    corpus: CorpusNotice | Mapping[str, Any] | None = None,
    include_data_papers: bool = True,
    include_corpus: bool = True,
    include_software: bool = True,
) -> CitationExportResult:
    """Export machine-readable JSON notices and BibTeX for the retained datasets.

    Parameters
    ----------
    source : CitationNoticeReport or any input accepted by :func:`preview_notices`
        Retained dataset collection or an already-built :class:`CitationNoticeReport`.
    output_dir : path or str, optional
        Directory where ``notices.json`` and ``citations.bib`` are written when
        explicit ``json_path`` / ``bibtex_path`` are omitted.
    json_path : path or str, optional
        Explicit destination path for machine-readable JSON notices.
    bibtex_path : path or str, optional
        Explicit destination path for BibTeX citations.
    metadata, nemar_citations, summary_csv, corpus
        Forwarded to :func:`preview_notices` when *source* is not already a
        :class:`CitationNoticeReport`.
    include_data_papers : bool, default True
        Include separate BibTeX entries for resolved associated data papers.
    include_corpus : bool, default True
        Include a separate BibTeX entry for the converted corpus when present.
    include_software : bool, default True
        Include a separate ``@software`` BibTeX entry for ``eegdash``.

    Returns
    -------
    CitationExportResult
        The report and the file paths written.

    Raises
    ------
    ValueError
        If none of ``output_dir``, ``json_path``, or ``bibtex_path`` is provided.

    """
    if output_dir is None and json_path is None and bibtex_path is None:
        raise ValueError(
            "Provide output_dir, json_path, or bibtex_path to export citations."
        )

    report = (
        source
        if isinstance(source, CitationNoticeReport)
        else preview_notices(
            source,
            metadata=metadata,
            nemar_citations=nemar_citations,
            summary_csv=summary_csv,
            corpus=corpus,
        )
    )

    out_dir = Path(output_dir) if output_dir is not None else None
    resolved_json = (
        Path(json_path)
        if json_path is not None
        else (out_dir / "notices.json" if out_dir is not None else None)
    )
    resolved_bib = (
        Path(bibtex_path)
        if bibtex_path is not None
        else (out_dir / "citations.bib" if out_dir is not None else None)
    )

    written_json = (
        _write_text_atomic(resolved_json, report.to_json())
        if resolved_json is not None
        else None
    )
    written_bib = (
        _write_text_atomic(
            resolved_bib,
            report.to_bibtex(
                include_data_papers=include_data_papers,
                include_corpus=include_corpus,
                include_software=include_software,
            ),
        )
        if resolved_bib is not None
        else None
    )

    return CitationExportResult(
        report=report,
        json_path=written_json,
        bibtex_path=written_bib,
    )
