"""Tests for the remote-ready SNIRF ``n_times`` reader (file-like input).

``snirf_n_times_from_fileobj`` takes any seekable read-only file-like
(e.g. ``_remote_header.RangeReader`` or ``io.BytesIO``) and returns the
time-axis length, reading only HDF5 metadata (``.shape``) — never the
signal. These tests exercise it against small in-memory HDF5 files.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import pytest

# h5py is required to BUILD the in-memory fixtures and is the engine the
# reader uses; missing → skip the whole module.
h5py = pytest.importorskip("h5py")

import numpy as np

from _remote_header import RangeReader, read_h5
from _snirf_parser import (
    snirf_n_times_from_fileobj,
    snirf_rate_and_n_times_from_fileobj,
)

# Time-axis length encoded in every well-formed fixture below.
_N_TIMES = 1234
_N_CHANS = 8


def _build_snirf_with_datatimeseries() -> io.BytesIO:
    """Well-formed SNIRF: nirs/data1/dataTimeSeries of shape (n_times, nchans)."""
    bio = io.BytesIO()
    f = h5py.File(bio, "w")
    nirs = f.create_group("nirs")
    d = nirs.create_group("data1")
    d.create_dataset("dataTimeSeries", data=np.zeros((_N_TIMES, _N_CHANS)))
    f.close()
    bio.seek(0)
    return bio


def _build_snirf_time_only() -> io.BytesIO:
    """SNIRF variant with only a /time dataset (no dataTimeSeries)."""
    bio = io.BytesIO()
    f = h5py.File(bio, "w")
    nirs = f.create_group("nirs")
    d = nirs.create_group("data1")
    d.create_dataset("time", data=np.zeros((_N_TIMES,)))
    f.close()
    bio.seek(0)
    return bio


def test_snirf_n_times_from_datatimeseries():
    """dataTimeSeries.shape[0] is the preferred time-axis length."""
    bio = _build_snirf_with_datatimeseries()
    assert snirf_n_times_from_fileobj(bio) == _N_TIMES


def test_snirf_n_times_from_time_only():
    """With no dataTimeSeries, fall back to the /time dataset length."""
    bio = _build_snirf_time_only()
    assert snirf_n_times_from_fileobj(bio) == _N_TIMES


def test_snirf_n_times_junk_returns_none():
    """A non-HDF5 BytesIO returns None (never raises)."""
    junk = io.BytesIO(b"NOT HDF5 AT ALL" * 16)
    assert snirf_n_times_from_fileobj(junk) is None


def _h5py_lock_is_free() -> bool:
    got = h5py._objects.phil.acquire(blocking=False)
    if got:
        h5py._objects.phil.release()
    return got


class _LockCheckingFetcher:
    """Serve byte ranges and note whether another thread could use h5py meanwhile."""

    def __init__(self, body: bytes):
        self.body = body
        self.content_length = len(body)
        self.lock_was_free: list[bool] = []

    def __call__(self, url, *, start=0, max_bytes=0, timeout=0):
        with ThreadPoolExecutor(1) as other_thread:
            self.lock_was_free.append(other_thread.submit(_h5py_lock_is_free).result())
        return self.body[start : start + max_bytes]


def test_read_h5_fetches_without_the_h5py_lock():
    """A request made under h5py's global lock stalls every other thread."""
    bio = io.BytesIO()
    with h5py.File(bio, "w") as f:
        d = f.create_group("nirs").create_group("data1")
        d.create_dataset("dataTimeSeries", data=np.zeros((_N_TIMES, _N_CHANS)))
        d.create_dataset("time", data=np.arange(_N_TIMES) / 10.0)
    body = bio.getvalue()
    fetch = _LockCheckingFetcher(body)
    reader = RangeReader("https://x/y.snirf", block=1024, budget=1 << 20, fetcher=fetch)
    got = read_h5(reader, snirf_rate_and_n_times_from_fileobj)
    assert got == snirf_rate_and_n_times_from_fileobj(io.BytesIO(body))
    assert got[1] == _N_TIMES
    assert len(fetch.lock_was_free) > 1
    assert all(fetch.lock_was_free)
