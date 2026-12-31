"""MNE's NWB reader, tolerant of timestamps that jitter around a nominal rate.

Wraps ``_read_nwb_time`` of ``mne/io/nwb/nwb.py`` (MNE 1.14, mne-python#14526):

- MNE allows each timestamp to deviate from a uniform clock by 1e-3 of a sample
  period. nm000371 stores 1024 Hz LSL timestamps that jitter, even backwards,
  so MNE refuses the file ("nonuniform timestamps"). The samples are uniform;
  only the clock that stamped them is not. The nominal rate (the median step) is
  taken when it agrees with the mean rate over the whole recording and no
  timestamp strays more than 32 sample periods from that clock (nm000371: 17);
  the start is the median offset. A series whose rate changes or that has a
  gap is still refused, and MNE's error is kept when the median step is zero
  (chunked stamps) or the clock runs backwards.
"""

import logging
from contextlib import contextmanager
from unittest import mock

import numpy as np
from mne.io import read_raw_nwb as _mne_read_raw_nwb
from mne.io.nwb import nwb as _nwb

logger = logging.getLogger("eegdash")
_orig_read_nwb_time = _nwb._read_nwb_time
_MAX_STRAY = 32  # sample periods; nm000371's iEEG strays up to 17


def _read_nwb_time(series, n_times):
    try:
        return _orig_read_nwb_time(series, n_times)
    except ValueError as exc:
        if "nonuniform timestamps" not in str(exc):
            raise
        ts = series["timestamps"][()]
        steps = np.array([np.median(np.diff(ts)), (ts[-1] - ts[0]) / (n_times - 1)])
        if not (np.isfinite(steps).all() and (steps > 0).all()):
            raise  # chunked (zero median step) or decreasing clock
    median, mean = 1.0 / steps
    offsets = ts - np.arange(n_times) / median
    mid = np.partition(offsets, ((n_times - 1) // 2, n_times // 2))
    lo, hi = float(mid[(n_times - 1) // 2]), float(mid[n_times // 2])
    start = 0.5 * (lo + hi)
    # Measure stray against both middle order statistics so an even-length
    # 50/50 step discontinuity cannot halve its excursion around their average.
    stray = max(float(offsets.max()) - lo, hi - float(offsets.min())) * median
    if not np.isclose(median, mean, rtol=1e-3) or stray > _MAX_STRAY:
        raise ValueError(
            f"Irregular timestamps: median rate {median} Hz, mean rate {mean} Hz, "
            f"{stray:.0f} samples off the median-rate clock"
        )
    logger.warning("NWB timestamps jitter; using the nominal rate %s Hz.", median)
    return float(median), start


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
