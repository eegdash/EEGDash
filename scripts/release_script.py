#!/usr/bin/env python3
"""Robust release version bumper.
- Reads __version__ from --init-file (default: eegdash/__init__.py)
- Normalizes to base release (drops any .dev/a/b/rc/post/local)
- Appends a PEP 440 compliant .devN
  * If --pr is provided and numeric -> N = PR number
  * If --pr is provided but NOT numeric -> treat its value as a suffix seed
  * Else if --suffix provided -> N derived from suffix
  * Else -> error
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

from packaging.version import Version


def numeric_from_suffix(s: str) -> int:
    """Turn an arbitrary string into a stable positive integer for .devN.

    Strategy:
    - If purely digits -> int(s)
    - If it contains a hex-like run (e.g., git sha) of length>=5 -> use first 7 chars as hex
    - Otherwise -> sha1(s) and use first 8 hex chars as int
    """
    s = (s or "").strip()
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    m = re.search(r"([0-9a-fA-F]{5,})", s)
    if m:
        return int(m.group(1)[:7], 16)
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:8], 16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--init-file",
        type=Path,
        default=Path("eegdash/__init__.py"),
        help="Path to __init__.py holding __version__",
    )
    ap.add_argument(
        "--pr", help="PR number (non-numeric values are interpreted as a suffix)"
    )
    ap.add_argument(
        "--suffix",
        help="Arbitrary suffix used to derive a numeric .devN when no --pr is given",
    )
    ap.add_argument(
        "--dry-run", action="store_true", help="Print new version without writing file"
    )
    args = ap.parse_args()
    seed = args.pr or args.suffix
    if not seed:
        ap.error("Either --pr or --suffix must be provided")

    text = args.init_file.read_text(encoding="utf-8")
    m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text)
    if not m:
        raise SystemExit(f"ERROR: __version__ not found in {args.init_file}")
    base_release = ".".join(map(str, Version(m.group(1)).release))
    new_version = f"{base_release}.dev{numeric_from_suffix(seed)}"

    if not args.dry_run:
        args.init_file.write_text(
            text[: m.start(1)] + new_version + text[m.end(1) :], encoding="utf-8"
        )
    print(new_version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
