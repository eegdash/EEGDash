"""Regression tests for Issue #593: no oversized drop-cap on dataset descriptions.

Verifies across all docs stylesheets that no ``::first-letter`` / ``:first-letter``
or ``initial-letter`` drop-cap rule targets dataset description paragraphs or
catalog intro ledes, while keeping unrelated editorial typography, dark-theme,
responsive, and print rules intact and syntactically balanced.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import logging as stdlib_logging
import re
import sys
import types
from pathlib import Path

import pytest
from docutils.core import publish_parts

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "docs" / "source" / "_static"
EDITORIAL_CSS = STATIC_DIR / "css" / "dataset-editorial.css"
CUSTOM_CSS = STATIC_DIR / "custom.css"
ALL_STATIC_CSS = sorted(STATIC_DIR.rglob("*.css"))

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_FIRST_LETTER_RE = re.compile(r"::?first-letter\b", re.IGNORECASE)
_INITIAL_LETTER_PROP_RE = re.compile(r"(?:^|[;{\s])initial-letter\s*:", re.IGNORECASE)


def _strip_css_comments(css_text: str) -> str:
    """Return CSS source with block comments removed."""
    return _CSS_COMMENT_RE.sub("", css_text)


def _extract_css_rules(
    css_text: str,
) -> list[tuple[str | None, list[str], dict[str, str]]]:
    """Parse ``(media_condition, selectors, declarations)`` tuples from CSS text."""
    cleaned = _strip_css_comments(css_text)
    rules: list[tuple[str | None, list[str], dict[str, str]]] = []
    _walk_css_block(cleaned, None, rules)
    return rules


def _walk_css_block(
    chunk: str,
    media: str | None,
    out: list[tuple[str | None, list[str], dict[str, str]]],
) -> None:
    """Recursively collect CSS rules and preserve enclosing ``@media`` queries."""
    i = 0
    n = len(chunk)
    while i < n:
        while i < n and chunk[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and chunk[i] not in "{;}":
            i += 1
        if i >= n:
            break
        if chunk[i] in ";}":
            i += 1
            continue
        header = chunk[start:i].strip()
        depth = 1
        i += 1
        body_start = i
        while i < n and depth > 0:
            if chunk[i] == "{":
                depth += 1
            elif chunk[i] == "}":
                depth -= 1
            i += 1
        body = chunk[body_start : i - 1].strip()
        if header.startswith("@media"):
            cond = header[len("@media") :].strip()
            nested_media = cond if media is None else f"{media} and {cond}"
            _walk_css_block(body, nested_media, out)
        elif header.startswith("@"):
            continue
        else:
            decls: dict[str, str] = {}
            for item in body.split(";"):
                if ":" in item:
                    prop, val = item.split(":", 1)
                    decls[prop.strip().lower()] = val.strip()
            selectors = [
                re.sub(r"\s+", " ", s.strip()) for s in header.split(",") if s.strip()
            ]
            out.append((media, selectors, decls))


def _ensure_sphinx_logging_shim() -> None:
    """Allow importing ``dataset_page.sections`` when Sphinx is absent."""
    if "sphinx" in sys.modules or importlib.util.find_spec("sphinx") is not None:
        return
    sphinx = types.ModuleType("sphinx")
    sphinx.__spec__ = importlib.machinery.ModuleSpec("sphinx", loader=None)
    sphinx_util = types.ModuleType("sphinx.util")
    sphinx_util.__spec__ = importlib.machinery.ModuleSpec("sphinx.util", loader=None)
    sphinx_util_logging = types.ModuleType("sphinx.util.logging")
    sphinx_util_logging.__spec__ = importlib.machinery.ModuleSpec(
        "sphinx.util.logging", loader=None
    )
    sphinx_util_logging.getLogger = stdlib_logging.getLogger
    sphinx_util.logging = sphinx_util_logging
    sphinx.util = sphinx_util
    sys.modules["sphinx"] = sphinx
    sys.modules["sphinx.util"] = sphinx_util
    sys.modules["sphinx.util.logging"] = sphinx_util_logging


@pytest.fixture
def section_module():
    """Import ``docs/source/_extensions/dataset_page/sections.py``."""
    _ensure_sphinx_logging_shim()
    pkg_root = REPO_ROOT / "docs" / "source" / "_extensions"
    if str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))
    from dataset_page import sections  # type: ignore[import-not-found]

    return sections


@pytest.mark.parametrize(
    "css_path",
    ALL_STATIC_CSS,
    ids=[str(p.relative_to(STATIC_DIR)) for p in ALL_STATIC_CSS],
)
def test_static_css_balanced_and_free_of_dropcap_rules(css_path: Path) -> None:
    """Every docs stylesheet must be brace-balanced and free of drop-cap rules."""
    raw = css_path.read_text(encoding="utf-8")
    stripped = _strip_css_comments(raw)

    assert stripped.count("{") == stripped.count("}"), (
        f"Unbalanced braces in {css_path.relative_to(REPO_ROOT)}"
    )
    assert not _FIRST_LETTER_RE.search(stripped), (
        f"Found ::first-letter rule in {css_path.relative_to(REPO_ROOT)}"
    )
    assert not _INITIAL_LETTER_PROP_RE.search(stripped), (
        f"Found initial-letter declaration in {css_path.relative_to(REPO_ROOT)}"
    )


def test_dataset_editorial_preserves_non_dropcap_prose_and_theme_rules() -> None:
    """Removing drop-cap rules must leave editorial prose, dark theme, and layout intact."""
    raw = EDITORIAL_CSS.read_text(encoding="utf-8")
    rules = _extract_css_rules(raw)

    # Stale drop-cap comments must not linger after removal.
    assert "Dropcap on the first body paragraph" not in raw
    assert "keep the drop-cap" not in raw

    # Core lede, prose, and dark-theme rules must remain present.
    by_selector: dict[str, list[dict[str, str]]] = {}
    for _, selectors, decls in rules:
        for sel in selectors:
            by_selector.setdefault(sel, []).append(decls)

    assert ".eegdash-ed-lede" in by_selector
    lede_decls = by_selector[".eegdash-ed-lede"][0]
    assert lede_decls.get("font-size") == "17px"
    assert lede_decls.get("line-height") == "1.6"

    assert "article.bd-article .eegdash-ed-lede p" in by_selector
    lede_p_decls = by_selector["article.bd-article .eegdash-ed-lede p"][0]
    assert lede_p_decls.get("overflow-wrap") == "anywhere"
    assert lede_p_decls.get("max-width") == "none"

    assert "article.bd-article p" in by_selector
    assert "article.bd-article li" in by_selector
    assert 'html[data-theme="dark"]' in by_selector


def test_custom_css_preserves_catalog_intro_and_print_rules() -> None:
    """Catalog summary intro lede, dark theme, and print styles must remain intact."""
    raw = CUSTOM_CSS.read_text(encoding="utf-8")
    rules = _extract_css_rules(raw)

    assert "drop the editorial drop-cap" not in raw

    selectors = {sel for _, sels, _ in rules for sel in sels}
    assert ".dataset-summary-page .sd-tab-content > p.rubric + p" in selectors
    assert ".dataset-summary-page .sd-tab-content > p.rubric" in selectors
    assert (
        'html[data-theme="dark"].dataset-summary-page .sd-tab-content > p.rubric'
        in selectors
    )

    print_rules = [sels for media, sels, _ in rules if media and "print" in media]
    assert print_rules, "Expected @media print rules to remain in custom.css"


@pytest.mark.parametrize(
    ("readme_text", "expected_tokens"),
    [
        (
            "ON000247 (ds000247) contains MEG-BIDS OMEGA RestingState_sample "
            "recordings from 6 healthy participants.\n\n"
            "Each session includes resting-state and empty-room scans.",
            ["ON000247 (ds000247)", "RestingState_sample", "eegdash-ed-lede"],
        ),
        (
            "DS000247 provides multi-session resting-state MEG recordings.\n\n"
            "- Session structure:\n"
            "  - ses-0001: resting-state eyes open\n"
            "    - meg/: raw CTF .ds folders\n"
            "  - ses-noise: empty-room noise recording\n",
            ["DS000247", "ses-0001", "meg/: raw CTF .ds folders", "<ul>"],
        ),
        (
            "ON000247 sample resting-state dataset.",
            ["ON000247 sample resting-state dataset.", "eegdash-ed-lede"],
        ),
    ],
    ids=["identifier-leading", "nested-list", "short-description"],
)
def test_rendered_dataset_descriptions_preserve_text_without_dropcap(
    section_module,
    readme_text: str,
    expected_tokens: list[str],
) -> None:
    """Rendered description HTML preserves upstream text with zero drop-cap rules."""
    rst = section_module._format_readme_section({"readme": readme_text})
    html_body = publish_parts(
        rst, writer="html5", settings_overrides={"report_level": 4}
    )["body"]

    for token in expected_tokens:
        assert token in html_body

    # Neither the generated HTML nor the loaded stylesheets may style ::first-letter.
    assert "first-letter" not in html_body.lower()
    assert "initial-letter" not in html_body.lower()

    for css_path in (EDITORIAL_CSS, CUSTOM_CSS):
        rules = _extract_css_rules(css_path.read_text(encoding="utf-8"))
        for _, selectors, decls in rules:
            for sel in selectors:
                assert not _FIRST_LETTER_RE.search(sel)
            assert "initial-letter" not in decls
