"""MNE's NWB reader, tolerant of timestamps that jitter around a nominal rate.

Wraps ``_read_nwb_time`` of ``mne/io/nwb/nwb.py`` (MNE 1.14, mne-python#14526):

- MNE allows each timestamp to deviate from a uniform clock by 1e-3 of a sample
  period. nm000371 stores 1024 Hz LSL timestamps that jitter, even backwards,
  so MNE refuses the file ("nonuniform timestamps"). The samples are uniform;
  only the clock that stamped them is not. The nominal rate (the median step) is
  taken when it agrees with the mean rate over the whole recording; a series
  whose rate really changes is still refused.
"""

import logging
from contextlib import contextmanager
from unittest import mock

import numpy as np
from mne.io import read_raw_nwb as _mne_read_raw_nwb
from mne.io.nwb import nwb as _nwb

logger = logging.getLogger("eegdash")
_orig_read_nwb_time = _nwb._read_nwb_time


def _read_nwb_time(series, n_times):
    try:
        return _orig_read_nwb_time(series, n_times)
    except ValueError as exc:
        if "nonuniform timestamps" not in str(exc):
            raise
    ts = series["timestamps"][()]
    median = 1.0 / float(np.median(np.diff(ts)))
    mean = (n_times - 1) / float(ts[-1] - ts[0])
    if not np.isclose(median, mean, rtol=1e-3):
        raise ValueError(
            f"Irregular timestamps: median rate {median} Hz, mean rate {mean} Hz"
        )
    logger.warning("NWB timestamps jitter; using the nominal rate %s Hz.", median)
    return median, float(ts[0])


@contextmanager
def fixes():
    """Patch MNE's NWB clock reader while reading."""
    with mock.patch.object(_nwb, "_read_nwb_time", _read_nwb_time):
        yield


def read_raw_nwb(fname, **kwargs):
    """Read an NWB file with :func:`mne.io.read_raw_nwb` under :func:`eegdash.io.tolerant`."""
    from eegdash.io import tolerant  # noqa: PLC0415 (eegdash.io imports this module)

    with tolerant():
        return _mne_read_raw_nwb(fname, **kwargs)
