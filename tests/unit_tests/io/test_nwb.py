"""eegdash.io.nwb, laid out like the catalogue's NWB files (nm000350, on008610)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import h5py
import mne
import numpy as np
import pytest

from eegdash.dataset.base import _read_nwb_with_channels_tsv
from eegdash.dataset.dataset import _VALID_DATA_EXTENSIONS
from eegdash.io import tolerant
from eegdash.io.nwb import read_raw_nwb


def _write(path, data, *, conversion=1.0, unit="volts", n_series=1):
    with h5py.File(path, "w") as f:
        table = f.create_group("general/extracellular_ephys/electrodes")
        table.create_dataset("id", data=np.arange(data.shape[1]))
        for i in range(n_series):
            es = f.create_group(f"acquisition/es{i}")
            es.attrs["neurodata_type"] = "ElectricalSeries"
            d = es.create_dataset("data", data=data)
            d.attrs["conversion"] = conversion
            d.attrs["unit"] = unit
            es.create_dataset("electrodes", data=np.arange(data.shape[1])).attrs[
                "table"
            ] = table.ref
            es.create_dataset("starting_time", data=0.0).attrs["rate"] = 1000.0
    return path


@pytest.mark.parametrize("preload", [False, True])
def test_nwb_voltage_and_trial_alignment(tmp_path, preload):
    data = np.arange(192, dtype=np.int16).reshape(64, 3)
    path = _write(tmp_path / "trial.nwb", data, conversion=2e-6)
    gains = np.array([0.5, 1.0, 2.0])
    with h5py.File(path, "a") as f:
        series = f["acquisition/es0"]
        series["data"].attrs["offset"] = 3e-6
        series["channel_conversion"] = gains
        series["electrodes"][:] = [2, 0, 1]
        series["starting_time"][()] = 2.0
        f["intervals/trials/start_time"] = [2.016]
        f["intervals/trials/stop_time"] = [2.032]
    volts = (data * 2e-6 * gains + 3e-6).T
    for reader in (mne.io.read_raw_nwb, read_raw_nwb):
        raw = reader(path, preload=preload, ch_type="eeg")
        assert raw.ch_names == ["2", "0", "1"]
        assert mne.events_from_annotations(raw)[0][:, 0].tolist() == [16]
        np.testing.assert_allclose(raw.annotations.duration, [0.016])
        np.testing.assert_allclose(raw.get_data(), volts)
        np.testing.assert_allclose(raw.get_data([2, 0], 16, 32), volts[[2, 0], 16:32])
        raw.set_eeg_reference("average", projection=True).apply_proj()
        np.testing.assert_allclose(
            raw.get_data(), volts - volts.mean(axis=0), atol=1e-15
        )


def test_scaled_lazy_read(tmp_path):
    data = np.arange(150, dtype=np.float32).reshape(50, 3)  # (n_times, n_channels)
    raw = read_raw_nwb(_write(tmp_path / "a.nwb", data, conversion=1e-3))
    assert (raw.info["sfreq"], raw.ch_names, raw.preload) == (
        1000.0,
        ["0", "1", "2"],
        False,
    )
    np.testing.assert_allclose(raw.get_data(), data.T * 1e-3, rtol=1e-6)
    np.testing.assert_allclose(
        raw.get_data(picks=[2], start=10, stop=13), data[10:13, 2:3].T * 1e-3, rtol=1e-6
    )
    assert ".nwb" in _VALID_DATA_EXTENSIONS


@pytest.mark.parametrize("kwargs", [{"unit": "degrees"}, {"n_series": 2}])
def test_rejects_what_it_cannot_read(tmp_path, kwargs):
    with pytest.raises(ValueError):
        read_raw_nwb(_write(tmp_path / "b.nwb", np.zeros((10, 2)), **kwargs))


def test_channels_tsv_names_types_bads(tmp_path):
    path = _write(tmp_path / "sub-01_task-x_ieeg.nwb", np.zeros((10, 2)))
    (tmp_path / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\tstatus\nch01\tECOG\tV\tgood\nch02\tECOG\tV\tbad\n"
    )
    raw = _read_nwb_with_channels_tsv(path)
    assert raw.ch_names == ["ch01", "ch02"]
    assert raw.get_channel_types() == ["ecog", "ecog"]
    assert raw.info["bads"] == ["ch02"]


def test_electrode_positions_as_read_raw_bids(tmp_path):
    """nm000369 sub-S6, nm000371: the deposit's electrodes.tsv + coordsystem.json apply."""
    ieeg = tmp_path / "sub-01" / "ieeg"
    ieeg.mkdir(parents=True)
    path = _write(ieeg / "sub-01_task-x_ieeg.nwb", np.zeros((10, 2)))
    (ieeg / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\nA1\tSEEG\tV\nA2\tSEEG\tV\n"
    )
    (ieeg / "sub-01_space-ACPC_electrodes.tsv").write_text(
        "name\tx\ty\tz\tsize\nA1\t10\t-20\t30\tn/a\nA2\tn/a\tn/a\tn/a\tn/a\n"
    )
    (ieeg / "sub-01_space-ACPC_coordsystem.json").write_text(
        '{"iEEGCoordinateSystem": "ACPC", "iEEGCoordinateUnits": "mm"}'
    )
    raw = _read_nwb_with_channels_tsv(path)
    np.testing.assert_allclose(raw.info["chs"][0]["loc"][:3], [0.01, -0.02, 0.03])
    assert np.isnan(raw.info["chs"][1]["loc"][:3]).all()


def _write_timeseries(path, data, *, unit, rate=None, timestamps=None, extra=()):
    """A generic TimeSeries in acquisition, no electrode table (nm000369, nm000371)."""
    with h5py.File(path, "w") as f:
        for name in extra:  # 1-D, unitless companions (nm000371: Audio, Stimulus)
            ts = f.create_group(f"acquisition/{name}")
            ts.attrs["neurodata_type"] = "TimeSeries"
            ts.create_dataset("data", data=np.zeros(data.shape[0])).attrs["unit"] = ""
        ts = f.create_group("acquisition/iEEG")
        ts.attrs["neurodata_type"] = "TimeSeries"
        d = ts.create_dataset("data", data=data)
        d.attrs["unit"] = unit
        d.attrs["conversion"] = 1.0
        if rate is not None:
            ts.create_dataset("starting_time", data=0.0).attrs["rate"] = rate
        else:
            ts.create_dataset("timestamps", data=timestamps)
    return path


def test_timeseries_microvolts_at_rate(tmp_path):
    """nm000369: ``acquisition/ECoG`` is a TimeSeries in microvolts at 512 Hz."""
    data = np.arange(40, dtype=float).reshape(20, 2)
    raw = read_raw_nwb(
        _write_timeseries(tmp_path / "a.nwb", data, unit="microvolts", rate=512.0)
    )
    assert (raw.info["sfreq"], raw.ch_names) == (512.0, ["0", "1"])
    np.testing.assert_allclose(raw.get_data(), data.T * 1e-6)


@pytest.mark.parametrize("stray", [32, 33])
def test_native_clock_is_strict_during_another_threads_read(tmp_path, stray):
    ts = np.arange(256) / 256.0
    ts[64] += stray / 256.0
    path = _write_timeseries(
        tmp_path / "clock.nwb", ts[:, None], unit="V", timestamps=ts
    )
    with ThreadPoolExecutor(1) as pool, tolerant():
        if stray == 32:
            assert read_raw_nwb(path).info["sfreq"] == 256
        else:
            with pytest.raises(ValueError, match="Irregular"):
                read_raw_nwb(path)
        with pytest.raises(ValueError, match="nonuniform timestamps"):
            pool.submit(mne.io.read_raw_nwb, path).result(timeout=10)
    with pytest.raises(ValueError, match="nonuniform timestamps"):
        mne.io.read_raw_nwb(path)


def test_timeseries_jittered_timestamps_nominal_rate(tmp_path):
    """nm000371: "µV", 1024 Hz LSL timestamps that jitter (even backwards).

    The deposit's iEEG timestamps stray up to 17 samples from a 1024 Hz clock.
    The start is the median offset, not the jittered first timestamp.
    """
    n = 2048
    ts = 100.0 + np.arange(n) / 1024.0
    ts[[0, 10, 500]] += [-0.0005, 0.013, -0.012]  # out of order, as in the deposit
    data = np.ones((n, 3))
    path = _write_timeseries(
        tmp_path / "b.nwb", data, unit="µV", timestamps=ts, extra=("Audio",)
    )
    with h5py.File(path, "a") as f:
        f["timestamps_reference_time"] = "2020-01-01T12:00:00+00:00"
    raw = read_raw_nwb(path)
    assert raw.info["sfreq"] == 1024.0
    assert raw.info["meas_date"] == datetime(2020, 1, 1, 12, 1, 40, tzinfo=timezone.utc)
    np.testing.assert_allclose(raw.get_data(start=n - 5), 1e-6)


@pytest.mark.parametrize(
    "ts, match",
    [
        # the rate changes halfway
        (np.cumsum(np.r_[np.full(50, 0.001), np.full(50, 0.004)]), "Irregular"),
        # 100 s at 1 kHz with a 50 ms gap: the rates agree to 5e-4, the clock does not
        (
            np.r_[np.arange(25_000), np.arange(25_000, 100_000) + 50] / 1000.0,
            "Irregular",
        ),
        # chunked clock (four samples per stamp): the median step is 0
        (np.repeat(np.arange(25) * 0.004, 4), "nonuniform timestamps"),
        # decreasing clock, jittered
        (
            np.r_[0.0003, np.zeros(99)] - np.arange(100) / 1000.0,
            "nonuniform timestamps",
        ),
    ],
)
def test_timeseries_irregular_timestamps_refused(tmp_path, ts, match):
    with pytest.raises(ValueError, match=match):
        read_raw_nwb(
            _write_timeseries(
                tmp_path / "c.nwb", np.ones((len(ts), 1)), unit="V", timestamps=ts
            )
        )


def test_timeseries_not_voltage_is_not_picked(tmp_path):
    with pytest.raises(ValueError, match="found 0"):
        read_raw_nwb(
            _write_timeseries(tmp_path / "d.nwb", np.ones((10, 2)), unit="", rate=10.0)
        )


def test_nwb_electrode_location_labels_surfaced_no_positions(tmp_path):
    """on008610: NWB electrodes ``location`` is a label, x/y/z stay absent."""
    import h5py as _h5py

    from eegdash.dataset.base import electrode_labels

    ieeg = tmp_path / "sub-01" / "ieeg"
    ieeg.mkdir(parents=True)
    path = _write(ieeg / "sub-01_task-x_ieeg.nwb", np.zeros((10, 2)))
    with _h5py.File(path, "a") as f:
        tab = f["general/extracellular_ephys/electrodes"]
        tab.create_dataset("location", data=np.array([b"VPL", b"insula"], dtype="S8"))
    (ieeg / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\nch01\tSEEG\tV\nch02\tSEEG\tV\n"
    )
    labels = electrode_labels(path)
    assert set(labels["location"]) == {"VPL", "insula"}

    raw = _read_nwb_with_channels_tsv(path)
    assert "electrode_labels" in raw.info["temp"]
    assert set(raw.info["temp"]["electrode_labels"]["location"]) == {"VPL", "insula"}
    assert np.isnan([ch["loc"][0] for ch in raw.info["chs"]]).all()
