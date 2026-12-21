"""Parse metadata from BrainVision VHDR header files.

This module provides a fallback mechanism to extract EEG metadata
(sampling_frequency, nchans, ch_names) from BrainVision VHDR header files
when BIDS sidecar files (JSON/TSV) are unavailable.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from _parser_utils import (
    is_broken_symlink,
    path_is_within_root,
    read_with_encoding_fallback,
)
from _sizing import data_file_size

logger = logging.getLogger(__name__)

# BrainVision BinaryFormat -> bytes per sample (multiplexed/vectorized binary).
_VHDR_BINARY_FORMAT_BYTES: dict[str, int] = {
    "INT_16": 2,
    "UINT_16": 2,
    "INT_32": 4,
    "UINT_32": 4,
    "IEEE_FLOAT_32": 4,
    "IEEE_FLOAT_64": 8,
}


def _vhdr_n_times(content: str, vhdr_path: Path, nchans: int | None) -> int | None:
    """Cheap n_times for BrainVision — authoritative ``.eeg`` file-size arithmetic.

    ``n_times = datafile_bytes // (nchans * dtype_bytes)``. This mirrors how MNE
    computes n_times for binary BrainVision: it **recomputes from the file size and
    ignores the header ``DataPoints``** (which exporters write inconsistently as
    per-channel or total-across-channels). The size comes from
    :func:`_sizing.data_file_size`, which uses the git-annex key on a shallow clone
    — zero signal bytes fetched.

    ``DataPoints`` is deliberately NOT used as a standalone value: an exporter that
    writes it as total-across-channels would yield an ``nchans``x-inflated count,
    and a confidently-wrong value must never ship. Returns ``None`` when the binary
    size is unavailable or does not divide evenly (e.g. a truncated stub).
    """
    fmt = re.search(
        r"^\s*BinaryFormat\s*=\s*(\w+)", content, re.MULTILINE | re.IGNORECASE
    )
    dtype_bytes = _VHDR_BINARY_FORMAT_BYTES.get(fmt.group(1).upper()) if fmt else None
    if not dtype_bytes or not nchans:
        return None

    refs = extract_vhdr_references(vhdr_path)
    datafile = refs.get("datafile") or vhdr_path.with_suffix(".eeg").name
    size = data_file_size(vhdr_path.parent / datafile)
    if not size:
        # DataFile= still names the pre-BIDS file (on007471: IBS_0001.eeg): size
        # the BIDS sibling, the file eegdash.io.brainvision makes MNE read.
        size = data_file_size(vhdr_path.with_suffix(".eeg"))
    if not size or size % dtype_bytes != 0:
        return None
    total_samples = size // dtype_bytes
    if total_samples % nchans != 0:
        return None
    return total_samples // nchans


def parse_vhdr_metadata(vhdr_path: Path | str) -> dict[str, Any] | None:
    r"""Parse metadata from BrainVision VHDR header file.

    Extracts sampling frequency, number of channels, and channel names
    from a VHDR file. This is useful as a fallback when BIDS sidecar
    files are missing.

    Parameters
    ----------
    vhdr_path : Path | str
        Path to the VHDR header file.

    Returns
    -------
    dict[str, Any] | None
        Dictionary with keys:
        - sampling_frequency: float (in Hz)
        - nchans: int
        - ch_names: list[str]
        Returns None if file cannot be parsed.

    Notes
    -----
    VHDR files are INI-like text files with sections:
    - [Common Infos]: Contains NumberOfChannels and SamplingInterval
    - [Channel Infos]: Contains channel definitions (Ch1=name,,resolution,unit)

    SamplingInterval is in microseconds, so Hz = 1,000,000 / interval.

    Channel names may contain escaped commas (\\1 -> ,).

    For broken git-annex symlinks in OpenNeuro datasets, this function
    will automatically fetch the file content from S3.

    """
    vhdr_path = Path(vhdr_path)

    # Check if file exists (either directly or as a broken symlink that we can fetch from S3)
    if not vhdr_path.exists() and not is_broken_symlink(vhdr_path):
        return None

    # Read file content with encoding fallback (includes S3 fallback for git-annex)
    content = read_with_encoding_fallback(vhdr_path)
    if content is None:
        return None

    # Parse the VHDR content
    result: dict[str, Any] = {}

    # Extract NumberOfChannels from [Common Infos] section
    nchans_match = re.search(
        r"^\s*NumberOfChannels\s*=\s*(\d+)",
        content,
        re.MULTILINE | re.IGNORECASE,
    )
    if nchans_match:
        result["nchans"] = int(nchans_match.group(1))

    # Extract SamplingInterval from [Common Infos] section
    # SamplingInterval is in microseconds
    sampling_interval_match = re.search(
        r"^\s*SamplingInterval\s*=\s*([\d.]+(?:[eE][+-]?\d+)?)",
        content,
        re.MULTILINE | re.IGNORECASE,
    )
    if sampling_interval_match:
        interval_us = float(sampling_interval_match.group(1))
        if interval_us > 0:
            # Convert microseconds to Hz: Hz = 1,000,000 / interval_us
            result["sampling_frequency"] = 1_000_000.0 / interval_us

    # Extract channel names from [Channel Infos] section
    # Format: Ch1=Fp1,,0.0488281,µV or Ch1=Fp1,ref,0.1,µV
    ch_names = []

    # Find [Channel Infos] section
    channel_section_match = re.search(
        r"\[Channel\s*Infos?\](.+?)(?:\[|$)",
        content,
        re.DOTALL | re.IGNORECASE,
    )
    if channel_section_match:
        channel_section = channel_section_match.group(1)

        # Match channel definitions: Ch1=name,ref,resolution,unit
        # The name is everything before the first comma (or empty/escaped)
        channel_pattern = re.compile(
            r"^\s*Ch(\d+)\s*=\s*([^,]*)",
            re.MULTILINE | re.IGNORECASE,
        )

        channels = []
        for match in channel_pattern.finditer(channel_section):
            ch_num = int(match.group(1))
            ch_name = match.group(2).strip()

            # Handle escaped commas: \1 means comma in BrainVision format
            ch_name = ch_name.replace("\\1", ",")

            # If channel name is empty, use generic name
            if not ch_name:
                ch_name = f"Ch{ch_num}"

            channels.append((ch_num, ch_name))

        # Sort by channel number and extract names
        channels.sort(key=lambda x: x[0])
        ch_names = [name for _, name in channels]

    if ch_names:
        result["ch_names"] = ch_names
        # If we found channel names but not nchans, derive it
        if "nchans" not in result:
            result["nchans"] = len(ch_names)

    # Cheap n_times: DataPoints / file-size arithmetic (no signal read).
    n_times = _vhdr_n_times(content, vhdr_path, result.get("nchans"))
    if n_times is not None and n_times > 0:
        result["n_times"] = n_times

    # Return None if we couldn't extract any useful metadata
    if not result:
        return None

    return result


def extract_vhdr_references(vhdr_path: Path | str) -> dict[str, str | None]:
    """Extract DataFile and MarkerFile references from VHDR header.

    Parameters
    ----------
    vhdr_path : Path | str
        Path to the VHDR header file.

    Returns
    -------
    dict[str, str | None]
        Dictionary with keys:
        - datafile: Referenced .eeg data file name (or None)
        - markerfile: Referenced .vmrk marker file name (or None)
        - datafile_exists: bool - whether the referenced data file exists
        - markerfile_exists: bool - whether the referenced marker file exists

    """
    vhdr_path = Path(vhdr_path)
    result = {
        "datafile": None,
        "markerfile": None,
        "datafile_exists": False,
        "markerfile_exists": False,
    }

    # Read file content
    content = read_with_encoding_fallback(vhdr_path)
    if content is None:
        return result

    # Extract DataFile reference. Path-traversal hardening: a malicious
    # .vhdr could set DataFile=../../../etc/passwd. We accept
    # the field but only mark *_exists=True if the resolved sibling
    # stays inside the .vhdr's parent directory.
    parent_dir = vhdr_path.parent
    datafile_match = re.search(
        r"^\s*DataFile\s*=\s*(.+?)\s*$",
        content,
        re.MULTILINE | re.IGNORECASE,
    )
    if datafile_match:
        result["datafile"] = datafile_match.group(1).strip()
        data_path = parent_dir / result["datafile"]
        result["datafile_exists"] = (
            path_is_within_root(data_path, parent_dir) and data_path.exists()
        )

    # Extract MarkerFile reference (same containment check)
    markerfile_match = re.search(
        r"^\s*MarkerFile\s*=\s*(.+?)\s*$",
        content,
        re.MULTILINE | re.IGNORECASE,
    )
    if markerfile_match:
        result["markerfile"] = markerfile_match.group(1).strip()
        marker_path = parent_dir / result["markerfile"]
        result["markerfile_exists"] = (
            path_is_within_root(marker_path, parent_dir) and marker_path.exists()
        )

    return result
